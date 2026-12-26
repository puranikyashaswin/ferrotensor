//! GPU integration tests for the five-probe hardware calibrator and cache.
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
    probe_matrix_cores, probe_memory_roofline, probe_multi_card_exchange,
    probe_multi_card_exchange_with_mode, save_calibration_cache, CalibrateOptions, CalibrationKey,
    ParallelMode, CALIBRATION_SCHEMA_VERSION, DEFAULT_EXCHANGE_ITERS, FUSION_ROW_BUCKETS,
    MATRIX_CORE_ROW_BUCKETS,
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
            KernelTiming::On,
        ))
        .expect("open GPU context"),
    );
    let engine = Arc::new(ComputeEngine::new_uncalibrated(&ctx));

    // Probe 1: memory roofline.
    let roofline = probe_memory_roofline(&ctx, &engine).expect("probe 1 memory roofline");
    assert!(roofline.vram_gbps.is_finite() && roofline.vram_gbps > 0.0);
    assert!(roofline.l2_gbps.is_finite() && roofline.l2_gbps > 0.0);
    assert!(roofline.reduction_gbps.is_finite() && roofline.reduction_gbps > 0.0);
    assert!(roofline.reduction_gelem_per_s.is_finite() && roofline.reduction_gelem_per_s > 0.0);

    // Probe 2: matrix cores across [64, 256, 512, 1024] with exact f64 parity gate.
    let matrix = probe_matrix_cores(&ctx, &engine, &roofline).expect("probe 2 matrix cores");
    assert_eq!(matrix.buckets.len(), MATRIX_CORE_ROW_BUCKETS.len());
    assert!(matrix.peak_tflops.is_finite() && matrix.peak_tflops > 0.0);
    for (bucket, &expected_m) in matrix.buckets.iter().zip(&MATRIX_CORE_ROW_BUCKETS) {
        assert_eq!(bucket.m_bucket, expected_m);
        assert!(bucket.verified, "bucket M={expected_m} not verified");
        assert!(
            bucket.max_abs_err.is_finite() && bucket.max_abs_err <= 2e-2,
            "bucket M={expected_m} unexpected error {}",
            bucket.max_abs_err
        );
        assert!(bucket.time_us > 0.0 && bucket.achieved_tflops > 0.0);
        assert!(bucket.candidates_timed >= 1);
        assert_eq!(bucket.candidates_pruned, 0);
    }

    // Probe 3: decode / skinny matvec (M = 1, 4, 16).
    let decode = probe_decode_skinny(&ctx, &engine).expect("probe 3 decode skinny");
    assert_eq!(decode.buckets.len(), 3);
    assert!(
        decode.preferred_m1_f16_mode == "wide" || decode.preferred_m1_f16_mode == "single",
        "unexpected preferred M=1 f16 mode: {}",
        decode.preferred_m1_f16_mode
    );
    for (bucket, &expected_m) in decode.buckets.iter().zip(&[1u32, 4, 16]) {
        assert_eq!(bucket.m, expected_m);
        assert!(bucket.effective_gbps.is_finite() && bucket.effective_gbps > 0.0);
        assert!(!bucket.candidates.is_empty());
        assert!(bucket
            .candidates
            .iter()
            .any(|c| c.dtype == "f16" && c.mode == bucket.winning_f16_mode));
    }

    // Probe 4: attention and QKV / GateUp fusion across [256, 512, 1024].
    engine.set_flash_rows(64);
    let prev_flash_rows = engine.flash_rows_override();
    let fusion = probe_attention_and_fusion(&ctx, &engine).expect("probe 4 attention & fusion");
    assert_eq!(engine.flash_rows_override(), prev_flash_rows);
    engine.set_flash_rows(0);
    assert_eq!(fusion.buckets.len(), FUSION_ROW_BUCKETS.len());
    assert!(
        fusion.gate_up_fuse_max_width_by_rows.len() <= FUSION_ROW_BUCKETS.len(),
        "{fusion:?}"
    );
    for bucket in &fusion.buckets {
        assert!(bucket.flash_standard_us > 0.0);
        assert!(bucket.qkv_fused_us > 0.0 && bucket.qkv_separate_us > 0.0);
        assert_eq!(
            fusion
                .gate_up_fuse_max_width_by_rows
                .contains_key(&bucket.rows),
            bucket.gate_up_spoilt_widths.is_empty(),
            "spoilt bucket inclusion mismatch: {bucket:?}"
        );
    }

    // Full calibrate_hardware + cache save/load round-trip.
    let cache_path = temp_cache_path("probes14");
    let options = CalibrateOptions {
        retune: true,
        cache_path: Some(cache_path.clone()),
        exchange_iters: 10,
        bidirectional_exchange: false,
    };
    let first = calibrate_hardware((&ctx, &engine), None, &options).expect("calibrate first run");
    assert!(!first.from_cache);
    assert_eq!(first.calibration.schema_version, CALIBRATION_SCHEMA_VERSION);
    assert!(cache_path.is_file());

    let key = CalibrationKey::from_context(&ctx);
    let loaded = load_calibration_cache(&cache_path, &key).expect("load saved cache");
    assert_eq!(loaded.schema_version, first.calibration.schema_version);
    assert_eq!(loaded.cache_key(), first.calibration.cache_key());
    assert_eq!(
        loaded.matrix_cores.buckets.len(),
        first.calibration.matrix_cores.buckets.len()
    );
    assert_eq!(
        loaded.decode_skinny.preferred_m1_f16_mode,
        first.calibration.decode_skinny.preferred_m1_f16_mode
    );
    assert_eq!(
        loaded.attention_fusion.qkv_fuse_min_rows,
        first.calibration.attention_fusion.qkv_fuse_min_rows
    );
    assert_eq!(
        loaded.attention_fusion.gate_up_fuse_max_width_by_rows,
        first
            .calibration
            .attention_fusion
            .gate_up_fuse_max_width_by_rows
    );
    assert_eq!(
        loaded.attention_fusion.flash_rows,
        first.calibration.attention_fusion.flash_rows
    );
    assert!(
        (loaded.memory_roofline.vram_gbps - first.calibration.memory_roofline.vram_gbps).abs()
            <= 1e-12 * first.calibration.memory_roofline.vram_gbps.max(1.0)
    );
    assert!(
        (loaded.matrix_cores.peak_tflops - first.calibration.matrix_cores.peak_tflops).abs()
            <= 1e-12 * first.calibration.matrix_cores.peak_tflops.max(1.0)
    );

    // Explicit save/load round-trip check.
    let copy_path = temp_cache_path("probes14-copy");
    save_calibration_cache(&copy_path, &loaded).expect("save calibration copy");
    assert_eq!(
        load_calibration_cache(&copy_path, &key),
        Some(loaded.clone())
    );

    // Second call with retune=false hits the cache immediately.
    let second = calibrate_hardware(
        (&ctx, &engine),
        None,
        &CalibrateOptions {
            retune: false,
            cache_path: Some(cache_path.clone()),
            exchange_iters: 10,
            bidirectional_exchange: false,
        },
    )
    .expect("calibrate cached run");
    assert!(second.from_cache);
    assert_eq!(second.calibration, loaded);

    std::fs::remove_file(&cache_path).expect("remove temp cache file");
    std::fs::remove_file(&copy_path).expect("remove temp cache copy");
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn probe_five_multi_card_exchange_verifies_payloads_stats_and_tp_viability() {
    let _lock = gpu_lock::lock();
    let (ctx_a, ctx_b) = pollster::block_on(WgpuContext::try_open_pair(true, KernelTiming::Off))
        .expect("open pair of independent GPU devices");
    let engine_a = Arc::new(ComputeEngine::new(&ctx_a));
    let engine_b = Arc::new(ComputeEngine::new(&ctx_b));

    // Verify fast configurable iteration count (20) across both 12 KB and 1 MB.
    let exchange = probe_multi_card_exchange((&ctx_a, &engine_a), (&ctx_b, &engine_b), 20)
        .expect("probe 5 exchange (20 iters)");
    assert!(exchange.verified);
    assert_eq!(exchange.iterations, 20);
    assert!(exchange.exchange_12kb_min_us > 0.0);
    assert!(exchange.exchange_12kb_min_us <= exchange.exchange_12kb_median_us);
    assert!(exchange.exchange_12kb_median_us <= exchange.exchange_12kb_p95_us);
    assert!(exchange.exchange_12kb_p95_us <= exchange.exchange_12kb_max_us);
    assert!(exchange.exchange_1mb_min_us > 0.0);
    assert!(exchange.exchange_1mb_min_us <= exchange.exchange_1mb_median_us);
    assert!(exchange.exchange_1mb_median_us <= exchange.exchange_1mb_p95_us);
    assert!(exchange.exchange_1mb_p95_us <= exchange.exchange_1mb_max_us);
    assert!(exchange.exchange_1mb_gbps.is_finite() && exchange.exchange_1mb_gbps > 0.0);

    // Evaluate TP viability on both 106-layer (GLM-5.4) and 40-layer (Qwen4/DeepSeek) shapes.
    let glm = exchange.evaluate_tp_viability(106, 20.0, 2);
    assert_eq!(glm.layer_passes, 106);
    assert_eq!(glm.cards, 2);
    assert!((glm.max_compute_savings_ms - 10.0).abs() < 1e-9);
    assert!(glm.tp_comm_overhead_ms > 0.0);
    assert!(matches!(
        glm.recommended,
        ParallelMode::DataParallel | ParallelMode::PipelineParallel | ParallelMode::TensorParallel
    ));

    let qwen = exchange.evaluate_tp_viability(40, 10.0, 2);
    assert_eq!(qwen.layer_passes, 40);
    assert!((qwen.max_compute_savings_ms - 5.0).abs() < 1e-9);
    assert!((qwen.max_viable_exchange_us - 62.5).abs() < 1e-6);

    // Also verify default 1000-iteration count works cleanly with exact Card B parity.
    let full = probe_multi_card_exchange(
        (&ctx_a, &engine_a),
        (&ctx_b, &engine_b),
        DEFAULT_EXCHANGE_ITERS,
    )
    .expect("probe 5 exchange (1000 iters)");
    assert!(full.verified);
    assert!(!full.bidirectional);
    assert_eq!(full.spin_poll_us, None);
    assert_eq!(full.iterations, DEFAULT_EXCHANGE_ITERS);
    assert!(full.exchange_12kb_median_us > 0.0);
    assert!(full.exchange_1mb_median_us > 0.0);
    assert!(full.exchange_1mb_gbps > 0.0);
}

#[test]
#[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
fn probe_five_bidirectional_exchange_verifies_both_cards() {
    let _lock = gpu_lock::lock();
    let (ctx_a, ctx_b) = pollster::block_on(WgpuContext::try_open_pair(true, KernelTiming::Off))
        .expect("open pair of independent GPU devices with KernelTiming::Off");
    let engine_a = Arc::new(ComputeEngine::new(&ctx_a));
    let engine_b = Arc::new(ComputeEngine::new(&ctx_b));

    let exchange =
        probe_multi_card_exchange_with_mode((&ctx_a, &engine_a), (&ctx_b, &engine_b), 20, true)
            .expect("probe 5 bidirectional exchange (20 iters)");
    assert!(exchange.verified);
    assert!(exchange.bidirectional);
    assert_eq!(exchange.iterations, 20);
    assert!(
        exchange
            .spin_poll_us
            .is_some_and(|v| v.is_finite() && v >= 0.0),
        "expected valid spin_poll_us: {exchange:?}"
    );
    assert!(exchange.exchange_12kb_min_us > 0.0);
    assert!(exchange.exchange_12kb_min_us <= exchange.exchange_12kb_median_us);
    assert!(exchange.exchange_12kb_median_us <= exchange.exchange_12kb_p95_us);
    assert!(exchange.exchange_12kb_p95_us <= exchange.exchange_12kb_max_us);
    assert!(exchange.exchange_1mb_min_us > 0.0);
    assert!(exchange.exchange_1mb_min_us <= exchange.exchange_1mb_median_us);
    assert!(exchange.exchange_1mb_median_us <= exchange.exchange_1mb_p95_us);
    assert!(exchange.exchange_1mb_p95_us <= exchange.exchange_1mb_max_us);
    assert!(exchange.exchange_1mb_gbps.is_finite() && exchange.exchange_1mb_gbps > 0.0);
}
