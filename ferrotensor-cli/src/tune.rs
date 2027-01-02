//! `ferrotensor tune` hardware calibration command, JSON views, and cached
//! fusion/attention routing helpers.

use crate::{unmet, Exit, Result, MIB};
use clap::Args;
use ferrotensor_backend::adapters;
use ferrotensor_backend::calibrate::{
    calibrate_hardware, AttentionFusionCalibration, CalibrateOptions, HardwareCalibration,
};
use ferrotensor_backend::machine::{machine_state, MachineState, PowerMode, PowerSource, Thermal};
use ferrotensor_backend::{
    ComputeEngine, KernelTiming, WgpuContext, FLASH_COOP_ENV, FLASH_ROWS_ENV,
};
use ferrotensor_graph::{FuseChoice, FuseSwitch, FUSE_GATEUP_ENV, FUSE_QKV_ENV};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

/// Timing mode used when `ferrotensor tune` opens a GPU context.
pub(crate) const TUNE_KERNEL_TIMING: KernelTiming = KernelTiming::Off;

/// Options for `ferrotensor tune`.
#[derive(Args, Debug)]
pub struct TuneArgs {
    /// Print one JSON object with all probe results to stdout.
    #[arg(long)]
    pub json: bool,
    /// Accept a software rasteriser (device type Cpu, such as lavapipe).
    #[arg(long)]
    pub allow_software: bool,
    /// Ignore any cached calibration file and re-run all probes from scratch.
    #[arg(long)]
    pub retune: bool,
    /// Override the calibration cache file path.
    #[arg(long, value_name = "PATH")]
    pub cache: Option<PathBuf>,
}

/// Resolved flash-attention setting honoring self-check first, env overrides
/// second, and shape-scoped calibration third.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FlashChoice {
    pub(crate) coop: bool,
    /// Explicit row override from `FERROTENSOR_FLASH_ROWS` only (`0` = per-call/calibrated).
    pub(crate) rows: u32,
    /// Shape-scoped calibration applied when `rows == 0` and `coop` is active.
    pub(crate) calibrated: Option<AttentionFusionCalibration>,
}

pub(crate) fn power_source_json(s: PowerSource) -> Value {
    match s {
        PowerSource::Mains => json!("mains"),
        PowerSource::Battery => json!("battery"),
        PowerSource::Unknown(why) => json!({ "unknown": why }),
    }
}

pub(crate) fn power_mode_json(m: PowerMode) -> Value {
    match m {
        PowerMode::Normal => json!("normal"),
        PowerMode::Low => json!("low"),
        PowerMode::Unknown(why) => json!({ "unknown": why }),
    }
}

pub(crate) fn thermal_json(t: Thermal) -> Value {
    match t {
        Thermal::Nominal => json!("nominal"),
        Thermal::Fair => json!("fair"),
        Thermal::Serious => json!("serious"),
        Thermal::Critical => json!("critical"),
        Thermal::Unknown(why) => json!({ "unknown": why }),
    }
}

pub(crate) fn machine_state_json(s: MachineState) -> Value {
    json!({
        "power_source": power_source_json(s.power_source),
        "power_mode": power_mode_json(s.power_mode),
        "thermal": thermal_json(s.thermal),
        "gpu_clock_mhz": s.gpu_clock_mhz,
    })
}

pub(crate) fn calibration_json(cal: &HardwareCalibration) -> Value {
    let (r, mc, ds, af) = (
        &cal.memory_roofline,
        &cal.matrix_cores,
        &cal.decode_skinny,
        &cal.attention_fusion,
    );
    json!({
        "schema_version": cal.schema_version, "ferrotensor_version": cal.ferrotensor_version,
        "adapter_name": cal.adapter_name, "vendor_id": cal.vendor_id, "device_id": cal.device_id,
        "driver": cal.driver, "backend": cal.backend, "calibration_seconds": cal.calibration_seconds,
        "memory_roofline": {
            "vram_gbps": r.vram_gbps, "l2_gbps": r.l2_gbps, "reduction_gbps": r.reduction_gbps,
            "reduction_gelem_per_s": r.reduction_gelem_per_s, "subgroup_size": r.subgroup_size,
            "large_buffer_bytes": r.large_buffer_bytes, "l2_buffer_bytes": r.l2_buffer_bytes,
        },
        "matrix_cores": {
            "coop_available": mc.coop_available, "peak_tflops": mc.peak_tflops,
            "buckets": mc.buckets.iter().map(|b| json!({
                "m_bucket": b.m_bucket, "k": b.k, "n": b.n, "winning_kernel": b.winning_kernel,
                "winning_split": b.winning_split, "time_us": b.time_us, "achieved_tflops": b.achieved_tflops,
                "sol_lower_bound_us": b.sol_lower_bound_us, "candidates_timed": b.candidates_timed,
                "max_abs_err": b.max_abs_err, "verified": b.verified, "spoilt": b.spoilt,
            })).collect::<Vec<_>>(),
        },
        "decode_skinny": {
            "preferred_m1_f16_mode": ds.preferred_m1_f16_mode,
            "buckets": ds.buckets.iter().map(|b| json!({
                "m": b.m, "k": b.k, "n": b.n, "winning_mode": b.winning_mode,
                "winning_f16_mode": b.winning_f16_mode, "effective_gbps": b.effective_gbps,
                "f16_effective_gbps": b.f16_effective_gbps,
                "candidates": b.candidates.iter().map(|c| json!({
                    "mode": c.mode, "dtype": c.dtype, "time_us": c.time_us,
                    "effective_gbps": c.effective_gbps, "spoilt": c.spoilt,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        },
        "attention_fusion": {
            "qkv_fuse_min_rows": af.qkv_fuse_min_rows,
            "gate_up_fuse_max_width_by_rows": af.gate_up_fuse_max_width_by_rows,
            "flash_rows": af.flash_rows, "flash_coop_preferred": af.flash_coop_preferred,
            "flash_coop_wrong_rows": af.flash_coop_wrong_rows,
            "buckets": af.buckets.iter().map(|b| {
                let mut obj = json!({
                    "rows": b.rows, "attn_heads": b.attn_heads, "flash_standard_us": b.flash_standard_us,
                    "flash_coop_32_us": b.flash_coop_32_us, "flash_coop_64_us": b.flash_coop_64_us,
                    "winning_flash_rows": b.winning_flash_rows, "qkv_fused_us": b.qkv_fused_us,
                    "qkv_separate_us": b.qkv_separate_us, "qkv_fused_wins": b.qkv_fused_wins,
                    "gate_up_narrow": b.gate_up_narrow, "gate_up_wide": b.gate_up_wide,
                    "gate_up_max_fuse_width": b.gate_up_max_fuse_width, "flash_spoilt": b.flash_spoilt,
                    "qkv_spoilt": b.qkv_spoilt, "gate_up_spoilt_widths": b.gate_up_spoilt_widths,
                });
                if let (Some(xw), Some(m)) = (b.gate_up_xwide, obj.as_object_mut()) {
                    m.insert("gate_up_xwide".into(), json!(xw));
                }
                obj
            }).collect::<Vec<_>>(),
        },
    })
}

pub(crate) fn env_lookup(name: &str) -> Option<String> {
    std::env::var_os(name).and_then(|v| v.into_string().ok())
}

pub(crate) fn env_is_set(get_env: &dyn Fn(&str) -> Option<String>, name: &str) -> bool {
    get_env(name).is_some_and(|v| !v.trim().is_empty())
}

#[must_use]
pub(crate) fn resolve_default_fuse_choice(
    get_env: &dyn Fn(&str) -> Option<String>,
    rows: usize,
    gate_up_width: usize,
    calibration: Option<&HardwareCalibration>,
) -> FuseChoice {
    let env_choice = FuseChoice::from_vars(get_env);
    let to_sw = |r: Option<bool>| match r {
        Some(true) => FuseSwitch::On,
        Some(false) => FuseSwitch::Off,
        None => FuseSwitch::Auto,
    };
    let qkv = if env_is_set(get_env, FUSE_QKV_ENV) {
        env_choice.qkv
    } else {
        to_sw(calibration.and_then(|c| {
            u32::try_from(rows)
                .ok()
                .and_then(|r| c.recommends_fuse_qkv(r))
        }))
    };
    let gate_up = if env_is_set(get_env, FUSE_GATEUP_ENV) {
        env_choice.gate_up
    } else {
        to_sw(calibration.and_then(
            |c| match (u32::try_from(rows), u32::try_from(gate_up_width)) {
                (Ok(r), Ok(w)) if w > 0 => c.recommends_fuse_gate_up(r, w),
                _ => None,
            },
        ))
    };
    FuseChoice { qkv, gate_up }
}

#[must_use]
pub(crate) fn default_fuse_choice(
    rows: usize,
    gate_up_width: usize,
    calibration: Option<&HardwareCalibration>,
) -> FuseChoice {
    resolve_default_fuse_choice(&env_lookup, rows, gate_up_width, calibration)
}

#[must_use]
pub(crate) fn resolve_default_flash_choice(
    get_env: &dyn Fn(&str) -> Option<String>,
    default_on: bool,
    coop_refused: bool,
    calibration: Option<&HardwareCalibration>,
) -> FlashChoice {
    if coop_refused
        || calibration.is_some_and(|c| {
            c.attention_fusion.is_flash_row_wrong(32) && c.attention_fusion.is_flash_row_wrong(64)
        })
    {
        return FlashChoice {
            coop: false,
            rows: 0,
            calibrated: None,
        };
    }
    let env_coop = get_env(FLASH_COOP_ENV)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let env_rows = get_env(FLASH_ROWS_ENV)
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let coop = match env_coop.as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ if matches!(env_rows.as_deref(), Some("32" | "64")) => default_on,
        _ => match calibration.and_then(|c| c.attention_fusion.flash_coop_preferred) {
            Some(false) => false,
            Some(true) | None => default_on,
        },
    };
    let rows = if !coop {
        0
    } else if let Some(val) = env_rows.as_deref() {
        match val {
            "32" if !calibration.is_some_and(|c| c.attention_fusion.is_flash_row_wrong(32)) => 32,
            "64" if !calibration.is_some_and(|c| c.attention_fusion.is_flash_row_wrong(64)) => 64,
            _ => 0,
        }
    } else {
        0
    };
    let calibrated = coop
        .then(|| calibration.map(|c| c.attention_fusion.clone()))
        .flatten();
    FlashChoice {
        coop,
        rows,
        calibrated,
    }
}

pub(crate) fn apply_flash_choice(engine: &ComputeEngine, choice: &FlashChoice) {
    let frag = engine.flash_coop_fragment();
    if engine.coop_refused()
        || choice
            .calibrated
            .as_ref()
            .is_some_and(|af| af.all_flash_coop_wrong_for_fragment(frag))
    {
        engine.set_calibrated_attention(None);
        engine.set_flash_coop(false);
        engine.set_flash_rows(0);
        return;
    }
    engine.set_calibrated_attention(choice.calibrated.as_ref());
    engine.set_flash_coop(choice.coop);
    engine.set_flash_rows(choice.rows);
}

/// What of `cal` binds the attention of heads of `head_dim` values: probe 4 runs heads of 64 and
/// says nothing about others.
pub(crate) fn flash_calibration(
    cal: Option<&HardwareCalibration>,
    head_dim: usize,
) -> Option<&HardwareCalibration> {
    cal.filter(|_| head_dim == 64)
}

pub(crate) fn apply_calibrated_flash(engine: &ComputeEngine, cal: Option<&HardwareCalibration>) {
    if engine.coop_refused() {
        engine.set_calibrated_attention(None);
        engine.set_flash_coop(false);
        engine.set_flash_rows(0);
        return;
    }
    if cal.is_some()
        || env_is_set(&env_lookup, FLASH_COOP_ENV)
        || env_is_set(&env_lookup, FLASH_ROWS_ENV)
    {
        let choice =
            resolve_default_flash_choice(&env_lookup, engine.flash_coop_available(), false, cal);
        apply_flash_choice(engine, &choice);
    }
}

pub(crate) fn open_tune_context() -> Result<Arc<WgpuContext>> {
    Ok(Arc::new(pollster::block_on(
        WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            TUNE_KERNEL_TIMING,
        ),
    )?))
}

/// Runs `ferrotensor tune`: executes Probes 1 to 4, updates the cache, and prints results.
pub fn run_tune(args: TuneArgs) -> Result<Exit> {
    let listed = adapters::list_adapters();
    let Some(selected) = listed.iter().find(|a| a.selected) else {
        return Err(unmet("no GPU adapter found"));
    };
    if selected.device_type == "Cpu" && !args.allow_software {
        return Err(unmet(format!(
            "the adapter Ferrotensor would use, {}, is a software rasteriser (device type Cpu), \
             not a GPU; pass --allow-software to calibrate it",
            selected.name
        )));
    }
    let options = CalibrateOptions {
        retune: args.retune,
        cache_path: args.cache,
    };
    if let (Some(cal_p), Some(at_p)) = (
        options.cache_path.as_deref(),
        env_lookup("FERROTENSOR_AUTOTUNE_CACHE")
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from),
    ) {
        if cal_p == at_p.as_path() {
            return Err(unmet("--cache must not match FERROTENSOR_AUTOTUNE_CACHE"));
        }
    }
    let ctx = open_tune_context()?;
    let engine = Arc::new(ComputeEngine::new_uncalibrated(&ctx));
    let outcome = calibrate_hardware(&ctx, &engine, &options)?;
    let machine = machine_state();

    if args.json {
        let mut out = calibration_json(&outcome.calibration);
        if let Some(m) = out.as_object_mut() {
            m.insert("from_cache".into(), json!(outcome.from_cache));
            m.insert("cache_path".into(), json!(outcome.cache_path));
            m.insert("machine_state".into(), machine_state_json(machine));
        }
        crate::print_json(&out)?;
    } else {
        print_tune_summary(
            &outcome.calibration,
            outcome.from_cache,
            &outcome.cache_path,
            &machine,
        );
    }
    Ok(Exit::Success)
}

fn format_flash_label(af: &AttentionFusionCalibration) -> String {
    let w32 = af.is_flash_row_wrong(32);
    let w64 = af.is_flash_row_wrong(64);
    if w32 && w64 {
        return "standard (found wrong)".into();
    }
    match af.flash_coop_preferred {
        Some(false) => "standard".into(),
        Some(true) | None if w32 => "64 (32 found wrong)".into(),
        Some(true) | None if w64 => "32 (64 found wrong)".into(),
        None => "not available".into(),
        Some(true) if af.flash_rows == 0 => "auto (32/64)".into(),
        Some(true) => format!("{} (timed shapes; auto elsewhere)", af.flash_rows),
    }
}

fn format_qkv_min_label(af: &AttentionFusionCalibration) -> String {
    if let Some(rows) = af.qkv_fuse_min_rows {
        format!("{rows} rows")
    } else if af.qkv_all_separate_wins() {
        "off".into()
    } else {
        "auto (tie)".into()
    }
}

fn print_tune_summary(
    cal: &HardwareCalibration,
    from_cache: bool,
    cache_path: &Option<PathBuf>,
    m: &MachineState,
) {
    let drv = if cal.driver.trim().is_empty() {
        "unknown"
    } else {
        cal.driver.as_str()
    };
    let clk = m
        .gpu_clock_mhz
        .map_or_else(|| "unavailable".into(), |c| format!("{c} MHz"));
    println!(
        "adapter:  {} ({}, vendor {:#06x}, driver {drv})",
        cal.adapter_name, cal.backend, cal.vendor_id
    );
    println!(
        "source:   {} ({:.2}s)",
        if from_cache { "cached" } else { "measured" },
        cal.calibration_seconds
    );
    if let Some(p) = cache_path {
        println!("cache:    {}", p.display());
    }
    println!(
        "machine:  power={}, mode={}, thermal={}, gpu_clock={clk}",
        m.power_source, m.power_mode, m.thermal
    );

    let r = &cal.memory_roofline;
    let sg = r
        .subgroup_size
        .map_or_else(|| "variable".into(), |s| s.to_string());
    println!("\nProbe 1: Memory Roofline\n  VRAM streaming: {:.2} GB/s ({} MiB/buf)\n  L2 streaming:   {:.2} GB/s ({} KiB/buf)\n  Reduction rate: {:.2} GB/s ({:.3} Gelem/s, subgroup {sg})",
        r.vram_gbps, r.large_buffer_bytes / MIB, r.l2_gbps, r.l2_buffer_bytes / 1024, r.reduction_gbps, r.reduction_gelem_per_s);

    println!(
        "\nProbe 2: Matrix Cores (coop={}, peak {:.2} TFLOP/s)",
        if cal.matrix_cores.coop_available {
            "yes"
        } else {
            "no"
        },
        cal.matrix_cores.peak_tflops
    );
    for b in &cal.matrix_cores.buckets {
        println!("  M={:<4} ({}x{}) winner={} split={} {:.1} us ({:.2} TFLOP/s, SoL {:.1} us, f64 err {:.1e})",
            b.m_bucket, b.k, b.n, b.winning_kernel, b.winning_split, b.time_us, b.achieved_tflops, b.sol_lower_bound_us, b.max_abs_err);
    }

    println!(
        "\nProbe 3: Decode / Skinny Matvec (preferred M=1 f16 mode: {})",
        cal.decode_skinny.preferred_m1_f16_mode
    );
    for b in &cal.decode_skinny.buckets {
        println!(
            "  M={:<2} ({}x{}) winner={} ({:.2} GB/s), best f16={} ({:.2} GB/s)",
            b.m,
            b.k,
            b.n,
            b.winning_mode,
            b.effective_gbps,
            b.winning_f16_mode,
            b.f16_effective_gbps
        );
    }

    let af = &cal.attention_fusion;
    let flash_label = format_flash_label(af);
    let coop_pref = match af.flash_coop_preferred {
        Some(true) => "true",
        Some(false) => "false",
        None => "not available",
    };
    let qkv_min = format_qkv_min_label(af);
    let gu = format_gate_up_labels(af);
    println!("\nProbe 4: Attention & Projection Fusion\n  flash_rows:     {flash_label} (heads of 64, coop preferred: {coop_pref})\n  qkv_fuse_min:   {qkv_min}\n  gate_up_max_w:  {}",
        gu.join(", "));
}

fn format_gate_up_labels(af: &AttentionFusionCalibration) -> Vec<String> {
    if af.buckets.is_empty() {
        return af
            .gate_up_fuse_max_width_by_rows
            .iter()
            .map(|(rows, &w)| {
                if w > 0 {
                    format!("M={rows}:max_w={w}")
                } else {
                    format!("M={rows}:off")
                }
            })
            .collect();
    }
    af.buckets
        .iter()
        .map(|b| {
            if b.gate_up_max_fuse_width > 0 {
                format!("M={}:max_w={}", b.rows, b.gate_up_max_fuse_width)
            } else if af.gate_up_all_separate_wins(b.rows) {
                format!("M={}:off", b.rows)
            } else if !b.gate_up_spoilt_widths.is_empty() {
                format!("M={}:auto", b.rows)
            } else {
                format!("M={}:auto (tie)", b.rows)
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::expect_used)]
pub(crate) mod tests {
    use super::*;
    use ferrotensor_backend::calibrate::{
        AttentionFusionBucket, AttentionFusionCalibration, DecodeSkinnyCalibration,
        MatrixCoresCalibration, MemoryRoofline, CALIBRATION_SCHEMA_VERSION,
    };
    use std::collections::BTreeMap;

    pub(crate) fn test_calibration() -> HardwareCalibration {
        let mut gu = BTreeMap::new();
        for rows in [256u32, 512, 1024] {
            gu.insert(rows, 4096);
        }
        HardwareCalibration {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").into(),
            adapter_name: "Test GPU".into(),
            vendor_id: 0x10de,
            device_id: 1,
            driver: "drv 1.0".into(),
            backend: "Vulkan".into(),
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
                preferred_m1_f16_mode: "wide".into(),
                buckets: Vec::new(),
            },
            attention_fusion: AttentionFusionCalibration {
                qkv_fuse_min_rows: Some(256),
                gate_up_fuse_max_width_by_rows: gu,
                flash_rows: 32,
                flash_coop_preferred: Some(true),
                flash_coop_wrong_rows: Vec::new(),
                buckets: Vec::new(),
            },
            calibration_seconds: 1.0,
        }
    }

    #[test]
    fn machine_state_json_matches_expected_fields() {
        let v = machine_state_json(MachineState {
            power_source: PowerSource::Mains,
            power_mode: PowerMode::Unknown("power profile service unavailable"),
            thermal: Thermal::Nominal,
            gpu_clock_mhz: Some(1950),
        });
        assert_eq!(v["power_source"], "mains");
        assert_eq!(
            v["power_mode"],
            json!({ "unknown": "power profile service unavailable" })
        );
        assert_eq!(v["thermal"], "nominal");
        assert_eq!(v["gpu_clock_mhz"], 1950);
    }

    #[test]
    fn default_fuse_and_flash_choice_use_calibration_and_yield_to_env_overrides() {
        let cal = test_calibration();
        let none = |_: &str| None;
        assert_eq!(
            resolve_default_fuse_choice(&none, 256, 3072, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::On,
                gate_up: FuseSwitch::On
            }
        );
        assert_eq!(
            resolve_default_flash_choice(&none, true, false, Some(&cal)),
            FlashChoice {
                coop: true,
                rows: 0,
                calibrated: Some(cal.attention_fusion.clone()),
            }
        );

        let mut std_cal = cal.clone();
        std_cal.attention_fusion.flash_coop_preferred = Some(false);
        std_cal.attention_fusion.flash_rows = 0;
        assert_eq!(
            resolve_default_flash_choice(&none, true, false, Some(&std_cal)),
            FlashChoice {
                coop: false,
                rows: 0,
                calibrated: None,
            }
        );

        // "Not available" (None) preserves default_on instead of acting like "standard wins".
        let mut na_cal = cal.clone();
        na_cal.attention_fusion.flash_coop_preferred = None;
        na_cal.attention_fusion.flash_rows = 0;
        assert!(resolve_default_flash_choice(&none, true, false, Some(&na_cal)).coop);
        assert_eq!(
            format_flash_label(&na_cal.attention_fusion),
            "not available"
        );

        // Self-check refusal overrules calibration and explicit env overrides alike.
        let env = |name: &str| match name {
            FUSE_QKV_ENV => Some("off".into()),
            FUSE_GATEUP_ENV => Some("on".into()),
            FLASH_COOP_ENV => Some("1".into()),
            FLASH_ROWS_ENV => Some("64".into()),
            _ => None,
        };
        assert_eq!(
            resolve_default_flash_choice(&env, true, true, Some(&cal)),
            FlashChoice {
                coop: false,
                rows: 0,
                calibrated: None,
            }
        );
        assert_eq!(
            resolve_default_fuse_choice(&env, 512, 16384, Some(&std_cal)),
            FuseChoice {
                qkv: FuseSwitch::Off,
                gate_up: FuseSwitch::On
            }
        );
        assert_eq!(
            resolve_default_flash_choice(&env, true, false, Some(&std_cal)),
            FlashChoice {
                coop: true,
                rows: 64,
                calibrated: Some(std_cal.attention_fusion.clone()),
            }
        );
    }

    #[test]
    fn fusion_tie_within_three_percent_preserves_builtin_auto_defaults() {
        let mut cal = test_calibration();
        cal.attention_fusion.qkv_fuse_min_rows = None;
        cal.attention_fusion.buckets = vec![AttentionFusionBucket {
            rows: 256,
            attn_heads: 32,
            flash_standard_us: 100.0,
            flash_coop_32_us: Some(40.0),
            flash_coop_64_us: Some(50.0),
            winning_flash_rows: 32,
            qkv_fused_us: 100.0,
            qkv_separate_us: 101.0,
            qkv_fused_wins: false,
            gate_up_narrow: (3072, 100.0, 101.0),
            gate_up_wide: (8192, 200.0, 202.0),
            gate_up_xwide: Some((16384, 500.0, 505.0)),
            gate_up_max_fuse_width: 0,
            flash_spoilt: false,
            qkv_spoilt: false,
            gate_up_spoilt_widths: Vec::new(),
        }];
        assert_eq!(format_qkv_min_label(&cal.attention_fusion), "auto (tie)");
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 256, 3072, Some(&cal)),
            FuseChoice::AUTO
        );
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 256, 8192, Some(&cal)),
            FuseChoice::AUTO
        );
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 256, 16384, Some(&cal)),
            FuseChoice::AUTO
        );
        cal.attention_fusion.buckets[0].qkv_fused_us = 110.0;
        cal.attention_fusion.buckets[0].qkv_separate_us = 100.0;
        assert_eq!(format_qkv_min_label(&cal.attention_fusion), "off");
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 256, 3072, Some(&cal)).qkv,
            FuseSwitch::Off
        );
        cal.attention_fusion.gate_up_fuse_max_width_by_rows.clear();
        cal.attention_fusion
            .gate_up_fuse_max_width_by_rows
            .insert(256, 0);
        assert_eq!(
            format_gate_up_labels(&cal.attention_fusion),
            vec!["M=256:auto (tie)"]
        );
        // When separate beats fused at every width, print off instead of auto.
        cal.attention_fusion.buckets[0].gate_up_narrow = (3072, 120.0, 100.0);
        cal.attention_fusion.buckets[0].gate_up_wide = (8192, 240.0, 200.0);
        cal.attention_fusion.buckets[0].gate_up_xwide = Some((16384, 600.0, 500.0));
        assert_eq!(
            format_gate_up_labels(&cal.attention_fusion),
            vec!["M=256:off"]
        );
    }

    #[test]
    fn found_wrong_flash_coop_sizes_control_training_choice_and_tune_label() {
        use ferrotensor_backend::calibrate::{
            check_flash_coop_output, finalize_attention_fusion_with_wrong, FlashCoopCheck,
        };
        let ref_out = [1.0f32, -0.5, 0.25, 0.75];
        let bad_out = [1.0f32, 2.5, 0.25, 0.75];
        let none = |_: &str| None;
        let mk_bucket = |c32, c64| AttentionFusionBucket {
            rows: 256,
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

        let eval = |r32: (bool, &[f32]), r64: (bool, &[f32])| {
            let mut wrong = Vec::new();
            let (c32, _) = check_flash_coop_output(r32.0, r32.1, &ref_out);
            let (c64, _) = check_flash_coop_output(r64.0, r64.1, &ref_out);
            if c32 == FlashCoopCheck::FoundWrong {
                wrong.push(32);
            }
            if c64 == FlashCoopCheck::FoundWrong {
                wrong.push(64);
            }
            let mut cal = test_calibration();
            cal.attention_fusion = finalize_attention_fusion_with_wrong(
                vec![mk_bucket(
                    (c32 == FlashCoopCheck::Verified).then_some(45.0),
                    (c64 == FlashCoopCheck::Verified).then_some(50.0),
                )],
                wrong,
            );
            cal
        };

        // 1) Only 32 wrong: training chooses 64 even on small shapes (< 160 groups).
        let cal_w32 = eval((true, &bad_out), (true, &ref_out));
        let ch_w32 = resolve_default_flash_choice(&none, true, false, Some(&cal_w32));
        assert!(ch_w32.coop);
        let af_w32 = ch_w32.calibrated.as_ref().expect("calibrated");
        assert_eq!(af_w32.recommended_flash_rows(1, 4, 64, 64), Some(64));
        assert_eq!(af_w32.recommended_flash_rows(8, 32, 1024, 1024), Some(64));
        assert_eq!(format_flash_label(af_w32), "64 (32 found wrong)");
        assert_eq!(
            calibration_json(&cal_w32)["attention_fusion"]["flash_coop_wrong_rows"],
            json!([32])
        );

        // 2) Only 64 wrong: training chooses 32 even on large shapes.
        let cal_w64 = eval((true, &ref_out), (true, &bad_out));
        let ch_w64 = resolve_default_flash_choice(&none, true, false, Some(&cal_w64));
        assert!(ch_w64.coop);
        let af_w64 = ch_w64.calibrated.as_ref().expect("calibrated");
        assert_eq!(af_w64.recommended_flash_rows(1, 4, 64, 64), Some(32));
        assert_eq!(af_w64.recommended_flash_rows(8, 32, 1024, 1024), Some(32));
        assert_eq!(format_flash_label(af_w64), "32 (64 found wrong)");

        // 3) Both sizes wrong: training uses standard kernel (coop = false).
        let cal_both = eval((true, &bad_out), (true, &bad_out));
        let ch_both = resolve_default_flash_choice(&none, true, false, Some(&cal_both));
        assert!(!ch_both.coop);
        assert_eq!(ch_both.rows, 0);
        assert!(ch_both.calibrated.is_none());
        assert_eq!(
            format_flash_label(&cal_both.attention_fusion),
            "standard (found wrong)"
        );

        // 4) Neither routed (routed = false): stays "not measured" and preserves default_on.
        let cal_nm = eval((false, &bad_out), (false, &bad_out));
        let ch_nm = resolve_default_flash_choice(&none, true, false, Some(&cal_nm));
        assert!(ch_nm.coop);
        assert_eq!(
            format_flash_label(&cal_nm.attention_fusion),
            "not available"
        );
    }

    #[test]
    fn tune_leaves_kernel_timers_off() {
        assert!(matches!(TUNE_KERNEL_TIMING, KernelTiming::Off));
    }

    #[test]
    #[ignore = "needs a GPU or lavapipe; run with --ignored --test-threads=1"]
    fn open_tune_context_leaves_kernel_timers_off() {
        let ctx = open_tune_context().expect("open tune context");
        assert_eq!(ctx.kernel_timing_mode(), None);
    }
}
