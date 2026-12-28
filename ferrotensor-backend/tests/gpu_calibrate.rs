//! GPU integration tests for the four-probe hardware calibrator and cache.
//!
//! Run on hardware GPUs or software Vulkan (lavapipe) with:
//!
//! ```text
//! WGPU_BACKEND=vulkan FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test --release -p ferrotensor-backend --test gpu_calibrate -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::calibrate::{
    calibrate_hardware, load_calibration_cache, probe_attention_and_fusion, probe_decode_skinny,
    probe_matrix_cores, probe_memory_roofline, save_calibration_cache, CalibrateOptions,
    CalibrationKey, CALIBRATION_SCHEMA_VERSION, FUSION_ROW_BUCKETS, MATRIX_CORE_ROW_BUCKETS,
};
use ferrotensor_backend::{ComputeEngine, KernelTiming, WgpuContext};
use std::path::PathBuf;
use std::sync::Arc;

fn temp_cache_path(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "ferrotensor-gpu-calibrate-{tag}-{}-{nanos}.txt",
        std::process::id()
    ))
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn probes_one_through_four_verify_bandwidth_f64_parity_and_cache_roundtrip() {
    let _lock = gpu_lock::lock();
    let ctx = Arc::new(
        pollster::block_on(WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            KernelTiming::Off,
        ))
        .expect("open GPU context"),
    );
    let engine = Arc::new(ComputeEngine::new_uncalibrated(&ctx));

    let roofline = probe_memory_roofline(&ctx, &engine).expect("probe 1 memory roofline");
    assert!(roofline.vram_gbps.is_finite() && roofline.vram_gbps > 0.0);
    assert!(roofline.l2_gbps.is_finite() && roofline.l2_gbps > 0.0);
    assert!(roofline.reduction_gbps.is_finite() && roofline.reduction_gbps > 0.0);
    assert!(roofline.reduction_gelem_per_s.is_finite() && roofline.reduction_gelem_per_s > 0.0);

    let matrix = probe_matrix_cores(&ctx, &engine, &roofline).expect("probe 2 matrix cores");
    assert_eq!(matrix.buckets.len(), MATRIX_CORE_ROW_BUCKETS.len());
    assert!(matrix.peak_tflops.is_finite() && matrix.peak_tflops > 0.0);
    for (bucket, &expected_m) in matrix.buckets.iter().zip(&MATRIX_CORE_ROW_BUCKETS) {
        assert_eq!(bucket.m_bucket, expected_m);
        assert!(bucket.verified, "bucket M={expected_m} not verified");
        assert!(bucket.max_abs_err.is_finite() && bucket.max_abs_err <= 2e-2);
        assert!(bucket.time_us > 0.0 && bucket.achieved_tflops > 0.0);
        assert!(bucket.candidates_timed >= 1);
    }

    let decode = probe_decode_skinny(&ctx, &engine).expect("probe 3 decode skinny");
    assert_eq!(decode.buckets.len(), 3);
    assert!(decode.preferred_m1_f16_mode == "wide" || decode.preferred_m1_f16_mode == "single");
    for (bucket, &expected_m) in decode.buckets.iter().zip(&[1u32, 4, 16]) {
        assert_eq!(bucket.m, expected_m);
        assert!(bucket.effective_gbps.is_finite() && bucket.effective_gbps > 0.0);
        assert!(bucket
            .candidates
            .iter()
            .any(|c| c.dtype == "f16" && c.mode == bucket.winning_f16_mode));
    }

    engine.set_flash_rows(64);
    let prev_flash_rows = engine.flash_rows_override();
    let fusion = probe_attention_and_fusion(&ctx, &engine).expect("probe 4 attention & fusion");
    assert_eq!(engine.flash_rows_override(), prev_flash_rows);
    engine.set_flash_rows(0);
    assert_eq!(fusion.buckets.len(), FUSION_ROW_BUCKETS.len());
    for bucket in &fusion.buckets {
        assert!(bucket.flash_standard_us > 0.0);
        assert!(bucket.qkv_fused_us > 0.0 && bucket.qkv_separate_us > 0.0);
        assert_eq!(
            fusion
                .gate_up_fuse_max_width_by_rows
                .contains_key(&bucket.rows),
            bucket.gate_up_spoilt_widths.is_empty(),
        );
    }

    let cache_path = temp_cache_path("probes14");
    let options = CalibrateOptions {
        retune: true,
        cache_path: Some(cache_path.clone()),
    };
    let first = calibrate_hardware(&ctx, &engine, &options).expect("calibrate first run");
    assert!(!first.from_cache);
    assert_eq!(first.calibration.schema_version, CALIBRATION_SCHEMA_VERSION);
    assert!(cache_path.is_file());

    let key = CalibrationKey::from_context(&ctx);
    let loaded = load_calibration_cache(&cache_path, &key).expect("load saved cache");
    assert_eq!(loaded, first.calibration);

    let copy_path = temp_cache_path("probes14-copy");
    save_calibration_cache(&copy_path, &loaded).expect("save calibration copy");
    assert_eq!(
        load_calibration_cache(&copy_path, &key),
        Some(loaded.clone())
    );

    let second = calibrate_hardware(
        &ctx,
        &engine,
        &CalibrateOptions {
            retune: false,
            cache_path: Some(cache_path.clone()),
        },
    )
    .expect("calibrate cached run");
    assert!(second.from_cache);
    assert_eq!(second.calibration, loaded);

    std::fs::remove_file(&cache_path).expect("remove temp cache file");
    std::fs::remove_file(&copy_path).expect("remove temp cache copy");
}
