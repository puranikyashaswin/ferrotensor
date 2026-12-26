//! `ferrotensor tune` hardware calibration command and trial-step whole-plan
//! auto-optimizer for `ferrotensor finetune --autotune-plan`.

use crate::plan::{self, Checkpointing, LengthProfile, ModelShape, Pinned, TrainConfig};
use crate::{unmet, Exit, Result, TrainArgs, MIB};
use clap::Args;
use ferrotensor_autograd::AdamW;
use ferrotensor_backend::adapters;
use ferrotensor_backend::calibrate::{
    calibrate_hardware, AttentionFusionBucket, AttentionFusionCalibration, CalibrateOptions,
    DecodeBucketResult, DecodeKernelTiming, DecodeSkinnyCalibration, HardwareCalibration,
    MatmulBucketResult, MatrixCoresCalibration, MemoryRoofline, MultiCardExchange, ParallelMode,
    TpViability, DEFAULT_EXCHANGE_ITERS,
};
use ferrotensor_backend::machine::{machine_state, MachineState, PowerMode, PowerSource, Thermal};
use ferrotensor_backend::{
    ComputeEngine, KernelTiming, MemoryCategory, WgpuContext, FLASH_ROWS_ENV,
};
use ferrotensor_graph::lfm::legacy_llama_name;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::{
    FuseChoice, FuseKind, FuseShape, FuseSwitch, FusedMode, FUSE_GATEUP_ENV, FUSE_QKV_ENV,
};
use ferrotensor_loader::WeightsContext;
use ferrotensor_trainer::{Dataset, TextDataset};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Maximum wall-clock seconds allowed for trial-step whole-plan search.
pub const MAX_PLAN_SEARCH_BUDGET_SECS: f64 = 300.0;

/// Minimum relative speedup over the default plan required to replace it (`> 3%`).
pub const PLAN_IMPROVEMENT_MARGIN: f64 = 0.03;

/// Number of consecutive optimizer steps timed after one full warmup step per trial candidate.
pub const TRIAL_TIMED_STEPS: usize = 2;

/// Candidate batch sizes explored by the whole-plan searcher.
const SEARCH_BATCH_SIZES: [usize; 4] = [1, 2, 4, 8];

/// Options for `ferrotensor tune`.
#[derive(Args, Debug)]
pub struct TuneArgs {
    /// Print one JSON object with all probe results to stdout.
    #[arg(long)]
    pub json: bool,
    /// Run the two-card exchange probe even on single-GPU or software hosts
    /// (opens two independent logical devices when fewer than two physical GPUs exist).
    #[arg(long)]
    pub multi_card: bool,
    /// Accept a software rasteriser (device type Cpu, such as lavapipe).
    /// Without this flag, `tune` exits with code 2 on a software adapter.
    #[arg(long)]
    pub allow_software: bool,
    /// Ignore any cached calibration file and re-run all probes from scratch.
    #[arg(long)]
    pub retune: bool,
    /// Measured sequential end-to-end inter-card iterations for the multi-card exchange probe.
    #[arg(long, default_value_t = DEFAULT_EXCHANGE_ITERS)]
    pub exchange_iters: usize,
    /// Run Probe 5 in simultaneous bidirectional `A <-> B` mode without trailing
    /// per-round `try_synchronize()` calls (opens contexts with `KernelTiming::Off`).
    #[arg(long)]
    pub bidirectional: bool,
    /// Override the calibration cache file path.
    #[arg(long, value_name = "PATH")]
    pub cache: Option<PathBuf>,
}

// ---------------------------------------------------------------------------
// Thin CLI JSON views (keeping serde strictly out of ferrotensor-backend)
// ---------------------------------------------------------------------------

pub(crate) fn power_source_json(source: PowerSource) -> Value {
    match source {
        PowerSource::Mains => json!("mains"),
        PowerSource::Battery => json!("battery"),
        PowerSource::Unknown(why) => json!({ "unknown": why }),
    }
}

pub(crate) fn power_mode_json(mode: PowerMode) -> Value {
    match mode {
        PowerMode::Normal => json!("normal"),
        PowerMode::Low => json!("low"),
        PowerMode::Unknown(why) => json!({ "unknown": why }),
    }
}

pub(crate) fn thermal_json(thermal: Thermal) -> Value {
    match thermal {
        Thermal::Nominal => json!("nominal"),
        Thermal::Fair => json!("fair"),
        Thermal::Serious => json!("serious"),
        Thermal::Critical => json!("critical"),
        Thermal::Unknown(why) => json!({ "unknown": why }),
    }
}

#[derive(Serialize, Debug)]
pub(crate) struct MachineStateJson {
    power_source: Value,
    power_mode: Value,
    thermal: Value,
    gpu_clock_mhz: Option<u32>,
}

impl MachineStateJson {
    pub(crate) fn from_state(state: MachineState) -> Self {
        Self {
            power_source: power_source_json(state.power_source),
            power_mode: power_mode_json(state.power_mode),
            thermal: thermal_json(state.thermal),
            gpu_clock_mhz: state.gpu_clock_mhz,
        }
    }
}

#[derive(Serialize, Debug)]
struct MemoryRooflineJson {
    vram_gbps: f64,
    l2_gbps: f64,
    reduction_gbps: f64,
    reduction_gelem_per_s: f64,
    subgroup_size: Option<u32>,
    large_buffer_bytes: u64,
    l2_buffer_bytes: u64,
}

impl From<&MemoryRoofline> for MemoryRooflineJson {
    fn from(r: &MemoryRoofline) -> Self {
        Self {
            vram_gbps: r.vram_gbps,
            l2_gbps: r.l2_gbps,
            reduction_gbps: r.reduction_gbps,
            reduction_gelem_per_s: r.reduction_gelem_per_s,
            subgroup_size: r.subgroup_size,
            large_buffer_bytes: r.large_buffer_bytes,
            l2_buffer_bytes: r.l2_buffer_bytes,
        }
    }
}

#[derive(Serialize, Debug)]
struct MatmulBucketJson {
    m_bucket: u32,
    k: u32,
    n: u32,
    winning_kernel: String,
    winning_split: u32,
    time_us: f64,
    achieved_tflops: f64,
    sol_lower_bound_us: f64,
    candidates_timed: usize,
    candidates_pruned: usize,
    max_abs_err: f64,
    verified: bool,
    spoilt: bool,
}

impl From<&MatmulBucketResult> for MatmulBucketJson {
    fn from(b: &MatmulBucketResult) -> Self {
        Self {
            m_bucket: b.m_bucket,
            k: b.k,
            n: b.n,
            winning_kernel: b.winning_kernel.clone(),
            winning_split: b.winning_split,
            time_us: b.time_us,
            achieved_tflops: b.achieved_tflops,
            sol_lower_bound_us: b.sol_lower_bound_us,
            candidates_timed: b.candidates_timed,
            candidates_pruned: b.candidates_pruned,
            max_abs_err: b.max_abs_err,
            verified: b.verified,
            spoilt: b.spoilt,
        }
    }
}

#[derive(Serialize, Debug)]
struct MatrixCoresJson {
    coop_available: bool,
    peak_tflops: f64,
    buckets: Vec<MatmulBucketJson>,
}

impl From<&MatrixCoresCalibration> for MatrixCoresJson {
    fn from(m: &MatrixCoresCalibration) -> Self {
        Self {
            coop_available: m.coop_available,
            peak_tflops: m.peak_tflops,
            buckets: m.buckets.iter().map(MatmulBucketJson::from).collect(),
        }
    }
}

#[derive(Serialize, Debug)]
struct DecodeKernelTimingJson {
    mode: String,
    dtype: String,
    time_us: f64,
    effective_gbps: f64,
    spoilt: bool,
}

impl From<&DecodeKernelTiming> for DecodeKernelTimingJson {
    fn from(c: &DecodeKernelTiming) -> Self {
        Self {
            mode: c.mode.clone(),
            dtype: c.dtype.clone(),
            time_us: c.time_us,
            effective_gbps: c.effective_gbps,
            spoilt: c.spoilt,
        }
    }
}

#[derive(Serialize, Debug)]
struct DecodeBucketJson {
    m: u32,
    k: u32,
    n: u32,
    winning_mode: String,
    winning_f16_mode: String,
    effective_gbps: f64,
    f16_effective_gbps: f64,
    candidates: Vec<DecodeKernelTimingJson>,
}

impl From<&DecodeBucketResult> for DecodeBucketJson {
    fn from(b: &DecodeBucketResult) -> Self {
        Self {
            m: b.m,
            k: b.k,
            n: b.n,
            winning_mode: b.winning_mode.clone(),
            winning_f16_mode: b.winning_f16_mode.clone(),
            effective_gbps: b.effective_gbps,
            f16_effective_gbps: b.f16_effective_gbps,
            candidates: b
                .candidates
                .iter()
                .map(DecodeKernelTimingJson::from)
                .collect(),
        }
    }
}

#[derive(Serialize, Debug)]
struct DecodeSkinnyJson {
    preferred_m1_f16_mode: String,
    buckets: Vec<DecodeBucketJson>,
}

impl From<&DecodeSkinnyCalibration> for DecodeSkinnyJson {
    fn from(d: &DecodeSkinnyCalibration) -> Self {
        Self {
            preferred_m1_f16_mode: d.preferred_m1_f16_mode.clone(),
            buckets: d.buckets.iter().map(DecodeBucketJson::from).collect(),
        }
    }
}

#[derive(Serialize, Debug)]
struct AttentionFusionBucketJson {
    rows: u32,
    flash_standard_us: f64,
    flash_coop_32_us: Option<f64>,
    flash_coop_64_us: Option<f64>,
    winning_flash_rows: u32,
    qkv_fused_us: f64,
    qkv_separate_us: f64,
    qkv_fused_wins: bool,
    gate_up_narrow: (u32, f64, f64),
    gate_up_wide: (u32, f64, f64),
    #[serde(skip_serializing_if = "Option::is_none")]
    gate_up_xwide: Option<(u32, f64, f64)>,
    gate_up_max_fuse_width: u32,
    flash_spoilt: bool,
    qkv_spoilt: bool,
    gate_up_spoilt_widths: Vec<u32>,
}

impl From<&AttentionFusionBucket> for AttentionFusionBucketJson {
    fn from(b: &AttentionFusionBucket) -> Self {
        Self {
            rows: b.rows,
            flash_standard_us: b.flash_standard_us,
            flash_coop_32_us: b.flash_coop_32_us,
            flash_coop_64_us: b.flash_coop_64_us,
            winning_flash_rows: b.winning_flash_rows,
            qkv_fused_us: b.qkv_fused_us,
            qkv_separate_us: b.qkv_separate_us,
            qkv_fused_wins: b.qkv_fused_wins,
            gate_up_narrow: b.gate_up_narrow,
            gate_up_wide: b.gate_up_wide,
            gate_up_xwide: b.gate_up_xwide,
            gate_up_max_fuse_width: b.gate_up_max_fuse_width,
            flash_spoilt: b.flash_spoilt,
            qkv_spoilt: b.qkv_spoilt,
            gate_up_spoilt_widths: b.gate_up_spoilt_widths.clone(),
        }
    }
}

#[derive(Serialize, Debug)]
struct AttentionFusionJson {
    qkv_fuse_min_rows: Option<u32>,
    gate_up_fuse_max_width_by_rows: BTreeMap<u32, u32>,
    flash_rows: u32,
    flash_coop_preferred: bool,
    buckets: Vec<AttentionFusionBucketJson>,
}

impl From<&AttentionFusionCalibration> for AttentionFusionJson {
    fn from(a: &AttentionFusionCalibration) -> Self {
        Self {
            qkv_fuse_min_rows: a.qkv_fuse_min_rows,
            gate_up_fuse_max_width_by_rows: a.gate_up_fuse_max_width_by_rows.clone(),
            flash_rows: a.flash_rows,
            flash_coop_preferred: a.flash_coop_preferred,
            buckets: a
                .buckets
                .iter()
                .map(AttentionFusionBucketJson::from)
                .collect(),
        }
    }
}

#[derive(Serialize, Debug)]
struct MultiCardExchangeJson {
    card_a: String,
    card_b: String,
    distinct_devices: bool,
    iterations: usize,
    warmup_iterations: usize,
    exchange_12kb_median_us: f64,
    exchange_12kb_min_us: f64,
    exchange_12kb_p95_us: f64,
    exchange_12kb_max_us: f64,
    exchange_1mb_median_us: f64,
    exchange_1mb_min_us: f64,
    exchange_1mb_p95_us: f64,
    exchange_1mb_max_us: f64,
    exchange_1mb_gbps: f64,
    verified: bool,
    bidirectional: bool,
    mappable_primary_buffers: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    spin_poll_us: Option<f64>,
}

impl From<&MultiCardExchange> for MultiCardExchangeJson {
    fn from(e: &MultiCardExchange) -> Self {
        Self {
            card_a: e.card_a.clone(),
            card_b: e.card_b.clone(),
            distinct_devices: e.distinct_devices,
            iterations: e.iterations,
            warmup_iterations: e.warmup_iterations,
            exchange_12kb_median_us: e.exchange_12kb_median_us,
            exchange_12kb_min_us: e.exchange_12kb_min_us,
            exchange_12kb_p95_us: e.exchange_12kb_p95_us,
            exchange_12kb_max_us: e.exchange_12kb_max_us,
            exchange_1mb_median_us: e.exchange_1mb_median_us,
            exchange_1mb_min_us: e.exchange_1mb_min_us,
            exchange_1mb_p95_us: e.exchange_1mb_p95_us,
            exchange_1mb_max_us: e.exchange_1mb_max_us,
            exchange_1mb_gbps: e.exchange_1mb_gbps,
            verified: e.verified,
            bidirectional: e.bidirectional,
            mappable_primary_buffers: e.mappable_primary_buffers,
            spin_poll_us: e.spin_poll_us,
        }
    }
}

#[derive(Serialize, Debug)]
pub(crate) struct CalibrationJson {
    schema_version: u32,
    ferrotensor_version: String,
    adapter_name: String,
    vendor_id: u32,
    device_id: u32,
    driver: String,
    backend: String,
    memory_roofline: MemoryRooflineJson,
    matrix_cores: MatrixCoresJson,
    decode_skinny: DecodeSkinnyJson,
    attention_fusion: AttentionFusionJson,
    #[serde(skip_serializing_if = "Option::is_none")]
    multi_card_exchange: Option<MultiCardExchangeJson>,
    calibration_seconds: f64,
}

impl CalibrationJson {
    pub(crate) fn from_calibration(cal: &HardwareCalibration) -> Self {
        Self {
            schema_version: cal.schema_version,
            ferrotensor_version: cal.ferrotensor_version.clone(),
            adapter_name: cal.adapter_name.clone(),
            vendor_id: cal.vendor_id,
            device_id: cal.device_id,
            driver: cal.driver.clone(),
            backend: cal.backend.clone(),
            memory_roofline: MemoryRooflineJson::from(&cal.memory_roofline),
            matrix_cores: MatrixCoresJson::from(&cal.matrix_cores),
            decode_skinny: DecodeSkinnyJson::from(&cal.decode_skinny),
            attention_fusion: AttentionFusionJson::from(&cal.attention_fusion),
            multi_card_exchange: cal
                .multi_card_exchange
                .as_ref()
                .map(MultiCardExchangeJson::from),
            calibration_seconds: cal.calibration_seconds,
        }
    }
}

fn parallel_mode_str(mode: ParallelMode) -> &'static str {
    match mode {
        ParallelMode::DataParallel => "data_parallel",
        ParallelMode::PipelineParallel => "pipeline_parallel",
        ParallelMode::TensorParallel => "tensor_parallel",
    }
}

#[derive(Serialize, Debug)]
struct TpViabilityJson {
    layer_passes: u32,
    cards: u32,
    single_card_token_ms: f64,
    exchange_median_us: f64,
    tp_comm_overhead_ms: f64,
    max_compute_savings_ms: f64,
    max_viable_exchange_us: f64,
    estimated_tp_token_ms: f64,
    estimated_tp_speedup: f64,
    pp_comm_overhead_ms: f64,
    tp_viable: bool,
    recommended: &'static str,
}

impl From<&TpViability> for TpViabilityJson {
    fn from(v: &TpViability) -> Self {
        Self {
            layer_passes: v.layer_passes,
            cards: v.cards,
            single_card_token_ms: v.single_card_token_ms,
            exchange_median_us: v.exchange_median_us,
            tp_comm_overhead_ms: v.tp_comm_overhead_ms,
            max_compute_savings_ms: v.max_compute_savings_ms,
            max_viable_exchange_us: v.max_viable_exchange_us,
            estimated_tp_token_ms: v.estimated_tp_token_ms,
            estimated_tp_speedup: v.estimated_tp_speedup,
            pp_comm_overhead_ms: v.pp_comm_overhead_ms,
            tp_viable: v.tp_viable,
            recommended: parallel_mode_str(v.recommended),
        }
    }
}

/// JSON summary printed by `ferrotensor tune --json`.
#[derive(Serialize, Debug)]
struct TuneJsonOutput {
    from_cache: bool,
    cache_path: Option<PathBuf>,
    machine_state: MachineStateJson,
    #[serde(flatten)]
    calibration: CalibrationJson,
    #[serde(skip_serializing_if = "Option::is_none")]
    tp_viability: Option<Vec<TpViabilityJson>>,
}

/// Representative TP crossover scenarios evaluated when Probe 5 runs.
fn crossover_scenarios(exchange: &ferrotensor_backend::MultiCardExchange) -> Vec<TpViability> {
    vec![
        exchange.evaluate_tp_viability(106, 20.0, 2),
        exchange.evaluate_tp_viability(106, 20.0, 4),
        exchange.evaluate_tp_viability(40, 10.0, 2),
        exchange.evaluate_tp_viability(40, 10.0, 4),
    ]
}

/// Runs `ferrotensor tune`: executes Probes 1 to 4 (and Probe 5 when multi-card
/// is requested or multiple GPUs are present), persists the calibration cache,
/// and prints either JSON or a human-readable roofline summary.
pub fn run_tune(args: TuneArgs) -> Result<Exit> {
    if args.exchange_iters == 0 {
        return Err(unmet("--exchange-iters must be positive"));
    }
    let listed = adapters::list_adapters();
    let Some(selected) = listed.iter().find(|a| a.selected) else {
        return Err(unmet("no GPU adapter found"));
    };
    let is_software = selected.device_type == "Cpu";
    if is_software && !args.allow_software {
        return Err(unmet(format!(
            "the adapter Ferrotensor would use, {}, is a software rasteriser (device type Cpu), \
             not a GPU; pass --allow-software to calibrate it",
            selected.name
        )));
    }

    let hardware_gpus = adapters::count_hardware_adapters();
    let run_multi_card = args.multi_card || hardware_gpus >= 2;
    if args.bidirectional && !run_multi_card {
        return Err(unmet(
            "--bidirectional requires --multi-card or multiple hardware GPUs",
        ));
    }
    let options = CalibrateOptions {
        retune: args.retune,
        cache_path: args.cache,
        exchange_iters: args.exchange_iters,
        bidirectional_exchange: args.bidirectional,
    };

    if let (Some(cal_override), Some(at_override)) = (
        options.cache_path.as_deref(),
        std::env::var_os("FERROTENSOR_AUTOTUNE_CACHE")
            .filter(|v| !v.to_string_lossy().trim().is_empty())
            .map(PathBuf::from),
    ) {
        if cal_override == at_override.as_path() {
            return Err(unmet("--cache must not match FERROTENSOR_AUTOTUNE_CACHE"));
        }
    }

    let outcome = if run_multi_card {
        let timing = if args.bidirectional {
            KernelTiming::Off
        } else {
            KernelTiming::On
        };
        let (ctx_a, ctx_b) =
            pollster::block_on(WgpuContext::try_open_pair(args.allow_software, timing))?;
        let engine_a = Arc::new(ComputeEngine::new_uncalibrated(&ctx_a));
        let engine_b = Arc::new(ComputeEngine::new_uncalibrated(&ctx_b));
        calibrate_hardware((&ctx_a, &engine_a), Some((&ctx_b, &engine_b)), &options)?
    } else {
        let ctx_a = Arc::new(pollster::block_on(WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            KernelTiming::On,
        ))?);
        let engine_a = Arc::new(ComputeEngine::new_uncalibrated(&ctx_a));
        calibrate_hardware((&ctx_a, &engine_a), None, &options)?
    };

    let mut calibration = outcome.calibration;
    // Omit multi-card exchange and TP crossover output unless `--multi-card`
    // was explicitly requested or multiple hardware GPUs were detected.
    if !run_multi_card {
        calibration.multi_card_exchange = None;
    }

    let tp_viability = calibration
        .multi_card_exchange
        .as_ref()
        .filter(|ex| ex.distinct_devices && ex.verified)
        .map(crossover_scenarios);
    let machine = machine_state();

    if args.json {
        let out = TuneJsonOutput {
            from_cache: outcome.from_cache,
            cache_path: outcome.cache_path,
            machine_state: MachineStateJson::from_state(machine),
            calibration: CalibrationJson::from_calibration(&calibration),
            tp_viability: tp_viability
                .as_ref()
                .map(|rows| rows.iter().map(TpViabilityJson::from).collect()),
        };
        crate::print_json(&out)?;
    } else {
        print_tune_summary(
            &calibration,
            outcome.from_cache,
            &outcome.cache_path,
            &machine,
            tp_viability.as_deref(),
        );
    }

    Ok(Exit::Success)
}

fn print_tune_summary(
    cal: &HardwareCalibration,
    from_cache: bool,
    cache_path: &Option<PathBuf>,
    machine: &MachineState,
    tp_viability: Option<&[TpViability]>,
) {
    println!(
        "adapter:  {} ({}, vendor {:#06x}, driver {})",
        cal.adapter_name,
        cal.backend,
        cal.vendor_id,
        if cal.driver.is_empty() {
            "unknown"
        } else {
            cal.driver.as_str()
        }
    );
    println!(
        "source:   {} ({:.2}s)",
        if from_cache { "cached" } else { "measured" },
        cal.calibration_seconds
    );
    if let Some(path) = cache_path {
        println!("cache:    {}", path.display());
    }
    println!(
        "machine:  power={}, mode={}, thermal={}, gpu_clock={}",
        machine.power_source,
        machine.power_mode,
        machine.thermal,
        machine
            .gpu_clock_mhz
            .map_or_else(|| "unavailable".to_owned(), |m| format!("{m} MHz"))
    );

    let r = &cal.memory_roofline;
    println!("\nProbe 1: Memory Roofline");
    println!(
        "  VRAM streaming: {:.2} GB/s ({} MiB/buf)",
        r.vram_gbps,
        r.large_buffer_bytes / MIB
    );
    println!(
        "  L2 streaming:   {:.2} GB/s ({} KiB/buf)",
        r.l2_gbps,
        r.l2_buffer_bytes / 1024
    );
    println!(
        "  Reduction rate: {:.2} GB/s ({:.3} Gelem/s, subgroup {})",
        r.reduction_gbps,
        r.reduction_gelem_per_s,
        r.subgroup_size
            .map_or_else(|| "variable".to_owned(), |s| s.to_string())
    );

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
        println!(
            "  M={:<4} ({}x{}) winner={} split={} {:.1} us ({:.2} TFLOP/s, SoL {:.1} us, pruned {}, f64 err {:.1e})",
            b.m_bucket,
            b.k,
            b.n,
            b.winning_kernel,
            b.winning_split,
            b.time_us,
            b.achieved_tflops,
            b.sol_lower_bound_us,
            b.candidates_pruned,
            b.max_abs_err
        );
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
    println!("\nProbe 4: Attention & Projection Fusion");
    println!(
        "  flash_rows:     {} (coop preferred: {})",
        if af.flash_rows == 0 {
            "standard".to_owned()
        } else {
            af.flash_rows.to_string()
        },
        af.flash_coop_preferred
    );
    println!(
        "  qkv_fuse_min:   {}",
        af.qkv_fuse_min_rows
            .map_or_else(|| "off".to_owned(), |r| format!("{r} rows"))
    );
    let gu_rules: Vec<String> = af
        .gate_up_fuse_max_width_by_rows
        .iter()
        .map(|(rows, width)| format!("M={rows}:max_w={width}"))
        .collect();
    println!("  gate_up_max_w:  {}", gu_rules.join(", "));

    if let Some(ex) = &cal.multi_card_exchange {
        let dir = if ex.bidirectional { "<->" } else { "->" };
        println!(
            "\nProbe 5: Multi-Card Exchange ({} {dir} {}, distinct_devices={}, bidirectional={}, mappable_primary_buffers={}, {} iters, verified={})",
            ex.card_a,
            ex.card_b,
            ex.distinct_devices,
            ex.bidirectional,
            ex.mappable_primary_buffers,
            ex.iterations,
            ex.verified
        );
        if let Some(spin_us) = ex.spin_poll_us {
            println!("  spin_poll_us: {spin_us:.1} us");
        }
        println!(
            "  12 KB: median {:.1} us (min {:.1}, p95 {:.1}, max {:.1})",
            ex.exchange_12kb_median_us,
            ex.exchange_12kb_min_us,
            ex.exchange_12kb_p95_us,
            ex.exchange_12kb_max_us
        );
        println!(
            "  1 MB:  median {:.1} us (min {:.1}, p95 {:.1}, max {:.1}, {:.3} GB/s)",
            ex.exchange_1mb_median_us,
            ex.exchange_1mb_min_us,
            ex.exchange_1mb_p95_us,
            ex.exchange_1mb_max_us,
            ex.exchange_1mb_gbps
        );
        if let Some(rows) = tp_viability {
            println!("  Parallelism crossovers (2*L*E vs T*(1 - 1/cards)):");
            for v in rows {
                println!(
                    "    L={:<3} T={:.1}ms cards={}: 2*L*E={:.2}ms vs savings={:.2}ms (crossover E<{:.1}us) => {}",
                    v.layer_passes,
                    v.single_card_token_ms,
                    v.cards,
                    v.tp_comm_overhead_ms,
                    v.max_compute_savings_ms,
                    v.max_viable_exchange_us,
                    v.recommended
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Trial-step whole-plan auto-optimizer for `ferrotensor finetune --autotune-plan`
// ---------------------------------------------------------------------------

/// One concrete candidate plan explored by the trial-step whole-plan searcher.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PlanCandidate {
    /// Micro-batch sequences per forward pass.
    pub batch_size: usize,
    /// Gradient accumulation passes per optimizer step (holds effective tokens fixed).
    pub grad_accum: usize,
    /// Whether decoder block checkpointing is active.
    pub checkpoint_blocks: bool,
    /// Whether fused QKV projections are enabled.
    pub fuse_qkv: bool,
    /// Whether fused GateUp projections are enabled.
    pub fuse_gate_up: bool,
    /// Cooperative flash attention row override (`0` = auto, `32`, or `64`).
    pub flash_rows: u32,
    /// Analytical peak GPU memory estimate in MiB.
    pub estimated_peak_mib: u64,
}

impl PlanCandidate {
    /// True when two candidates share identical execution settings, ignoring
    /// analytical memory estimates.
    #[must_use]
    pub fn same_execution_config(&self, other: &Self) -> bool {
        self.batch_size == other.batch_size
            && self.grad_accum == other.grad_accum
            && self.checkpoint_blocks == other.checkpoint_blocks
            && self.fuse_qkv == other.fuse_qkv
            && self.fuse_gate_up == other.fuse_gate_up
            && self.flash_rows == other.flash_rows
    }

    /// Converts this candidate's fusion flags into a [`FuseChoice`].
    #[must_use]
    pub fn fuse_choice(&self) -> FuseChoice {
        FuseChoice {
            qkv: if self.fuse_qkv {
                FuseSwitch::On
            } else {
                FuseSwitch::Off
            },
            gate_up: if self.fuse_gate_up {
                FuseSwitch::On
            } else {
                FuseSwitch::Off
            },
        }
    }
}

/// Measured timing and memory footprint of one trial candidate.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CandidateTrialResult {
    /// The candidate configuration tested.
    pub candidate: PlanCandidate,
    /// Measured wall seconds for one complete optimizer step.
    pub step_seconds: f64,
    /// Effective supervised/padded tokens processed per second.
    pub tokens_per_second: f64,
    /// Peak tracked GPU memory during the trial step, in MiB.
    pub measured_peak_mib: u64,
    /// Whether `measured_peak_mib <= budget_mib`.
    pub fits_budget: bool,
}

/// Summary of the whole-plan trial search recorded in `finetune --json`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PlanSearchReport {
    /// True when at least one non-default candidate was timed.
    pub searched: bool,
    /// Reason the search was skipped or shortened, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
    /// Baseline configuration selected by the analytical planner.
    pub default_plan: PlanCandidate,
    /// Final winning configuration used for training.
    pub selected_plan: PlanCandidate,
    /// Relative speedup percentage of `selected_plan` over `default_plan` (`0.0` when default stays).
    pub improvement_pct: f64,
    /// Total candidates timed (including the default baseline).
    pub trials_run: usize,
    /// Wall-clock seconds spent running trial steps.
    pub search_seconds: f64,
    /// Individual candidate trial timings.
    pub trials: Vec<CandidateTrialResult>,
}

/// Resolves default projection fusion choices for `(rows, gate_up_width)`:
/// explicit `FERROTENSOR_FUSE_QKV` / `FERROTENSOR_FUSE_GATEUP` env overrides
/// win per kind; unset kinds take cached Probe 4 calibration rules when
/// available, or `FuseSwitch::Auto` otherwise.
#[must_use]
pub(crate) fn resolve_default_fuse_choice(
    get_env: &dyn Fn(&str) -> Option<String>,
    rows: usize,
    gate_up_width: usize,
    calibration: Option<&HardwareCalibration>,
) -> FuseChoice {
    let env_choice = FuseChoice::from_vars(get_env);
    let qkv_set = get_env(FUSE_QKV_ENV).is_some_and(|v| !v.trim().is_empty());
    let gu_set = get_env(FUSE_GATEUP_ENV).is_some_and(|v| !v.trim().is_empty());

    let qkv = if qkv_set {
        env_choice.qkv
    } else if let Some(cal) = calibration {
        match u32::try_from(rows)
            .ok()
            .and_then(|r| cal.recommends_fuse_qkv(r))
        {
            Some(true) => FuseSwitch::On,
            Some(false) => FuseSwitch::Off,
            None => FuseSwitch::Auto,
        }
    } else {
        FuseSwitch::Auto
    };

    let gate_up = if gu_set {
        env_choice.gate_up
    } else if let Some(cal) = calibration {
        match (u32::try_from(rows), u32::try_from(gate_up_width)) {
            (Ok(r), Ok(w)) if w > 0 => match cal.recommends_fuse_gate_up(r, w) {
                Some(true) => FuseSwitch::On,
                Some(false) => FuseSwitch::Off,
                None => FuseSwitch::Auto,
            },
            _ => FuseSwitch::Auto,
        }
    } else {
        FuseSwitch::Auto
    };

    FuseChoice { qkv, gate_up }
}

/// Process-environment wrapper around [`resolve_default_fuse_choice`].
#[must_use]
pub(crate) fn default_fuse_choice(
    rows: usize,
    gate_up_width: usize,
    calibration: Option<&HardwareCalibration>,
) -> FuseChoice {
    resolve_default_fuse_choice(
        &|name| std::env::var_os(name).and_then(|v| v.into_string().ok()),
        rows,
        gate_up_width,
        calibration,
    )
}

/// Resolves default cooperative flash-attention row size from
/// `FERROTENSOR_FLASH_ROWS`, falling back to cached Probe 4 `flash_rows` when
/// unset.
#[must_use]
pub(crate) fn resolve_default_flash_rows(
    get_env: &dyn Fn(&str) -> Option<String>,
    calibration: Option<&HardwareCalibration>,
) -> u32 {
    if let Some(val) = get_env(FLASH_ROWS_ENV).filter(|v| !v.trim().is_empty()) {
        return match val.trim() {
            "32" => 32,
            "64" => 64,
            _ => 0,
        };
    }
    if let Some(cal) = calibration {
        return match cal.attention_fusion.flash_rows {
            32 => 32,
            64 => 64,
            _ => 0,
        };
    }
    0
}

/// Generates memory-feasible candidate plans holding effective sequences per
/// optimizer update fixed at `effective_seqs`. Candidate 0 is always the
/// analytical default plan (honoring `FERROTENSOR_FUSE_*` /
/// `FERROTENSOR_FLASH_ROWS` env overrides and calibration cache defaults).
#[must_use]
pub fn build_plan_candidates(
    shape: &ModelShape,
    default_config: &TrainConfig,
    budget_mib: u64,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
    calibration: &HardwareCalibration,
    effective_seqs: usize,
) -> Vec<PlanCandidate> {
    build_plan_candidates_with_env(
        shape,
        default_config,
        budget_mib,
        pinned,
        lengths,
        calibration,
        effective_seqs,
        &|name| std::env::var_os(name).and_then(|v| v.into_string().ok()),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "pure testable candidate builder taking explicit environment lookup"
)]
fn build_plan_candidates_with_env(
    shape: &ModelShape,
    default_config: &TrainConfig,
    budget_mib: u64,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
    calibration: &HardwareCalibration,
    effective_seqs: usize,
    get_env: &dyn Fn(&str) -> Option<String>,
) -> Vec<PlanCandidate> {
    if effective_seqs == 0
        || default_config
            .batch_size
            .checked_mul(default_config.grad_accum)
            != Some(effective_seqs)
    {
        return Vec::new();
    }
    let Some(gate_up_width) = shape.ffn.checked_mul(2).and_then(|w| u32::try_from(w).ok()) else {
        return Vec::new();
    };
    let Some(qkv_width) = shape
        .n_kv_heads
        .checked_mul(2)
        .and_then(|kv| shape.n_heads.checked_add(kv))
        .and_then(|heads| heads.checked_mul(shape.head_dim))
    else {
        return Vec::new();
    };
    let Some(default_rows) = default_config
        .batch_size
        .checked_mul(default_config.seq_len)
    else {
        return Vec::new();
    };
    if u32::try_from(default_rows).is_err() {
        return Vec::new();
    }
    let default_est = plan::estimate_peak_mib(shape, default_config).peak_mib;
    let default_fuse = resolve_default_fuse_choice(
        get_env,
        default_rows,
        gate_up_width as usize,
        Some(calibration),
    );
    let default_qkv_shape = FuseShape {
        rows: default_rows,
        hidden: shape.hidden,
        width: qkv_width,
    };
    let default_gu_shape = FuseShape {
        rows: default_rows,
        hidden: shape.hidden,
        width: gate_up_width as usize,
    };
    let default_candidate = PlanCandidate {
        batch_size: default_config.batch_size,
        grad_accum: default_config.grad_accum,
        checkpoint_blocks: default_config.checkpointing == Checkpointing::Blocks,
        fuse_qkv: default_fuse.wants(FuseKind::Qkv, default_qkv_shape),
        fuse_gate_up: default_fuse.wants(FuseKind::GateUp, default_gu_shape),
        flash_rows: resolve_default_flash_rows(get_env, Some(calibration)),
        estimated_peak_mib: default_est,
    };

    let usable = plan::usable_mib(budget_mib);
    let default_longest = TrainConfig {
        padded_len: lengths.map_or(default_config.seq_len, |p| {
            p.longest_len(default_config.seq_len)
        }),
        ..*default_config
    };
    let default_longest_est = plan::estimate_peak_mib(shape, &default_longest)
        .peak_mib
        .max(default_est);
    let mut candidates = Vec::new();
    if default_est <= usable && default_longest_est <= budget_mib {
        candidates.push(default_candidate);
    }

    let batch_options: Vec<usize> = match (pinned.batch_size, pinned.grad_accum) {
        (Some(b), _) => vec![b.get()],
        (None, Some(g)) => {
            if effective_seqs.is_multiple_of(g.get()) {
                vec![effective_seqs / g]
            } else {
                Vec::new()
            }
        }
        (None, None) => SEARCH_BATCH_SIZES
            .into_iter()
            .filter(|&b| b <= effective_seqs && effective_seqs.is_multiple_of(b))
            .collect(),
    };
    let ckpt_options: &[bool] = match pinned.checkpointing {
        Some(Checkpointing::Blocks) => &[true],
        Some(Checkpointing::Off) => &[false],
        None => &[false, true],
    };

    for &batch_size in &batch_options {
        let grad_accum = match pinned.grad_accum {
            Some(g) => g.get(),
            None => {
                if batch_size == 0 || !effective_seqs.is_multiple_of(batch_size) {
                    continue;
                }
                effective_seqs / batch_size
            }
        };
        if batch_size.checked_mul(grad_accum) != Some(effective_seqs) {
            continue;
        }
        for &checkpoint_blocks in ckpt_options {
            let cfg = TrainConfig {
                batch_size,
                grad_accum,
                seq_len: default_config.seq_len,
                padded_len: lengths.map_or(default_config.seq_len, |p| {
                    p.planning_len(default_config.seq_len)
                }),
                lora_rank: default_config.lora_rank,
                precision: default_config.precision,
                checkpointing: if checkpoint_blocks {
                    Checkpointing::Blocks
                } else {
                    Checkpointing::Off
                },
            };
            let est = plan::estimate_peak_mib(shape, &cfg).peak_mib;
            let longest_cfg = TrainConfig {
                padded_len: lengths.map_or(default_config.seq_len, |p| {
                    p.longest_len(default_config.seq_len)
                }),
                ..cfg
            };
            let longest_est = plan::estimate_peak_mib(shape, &longest_cfg)
                .peak_mib
                .max(est);
            if est > usable || longest_est > budget_mib {
                continue;
            }

            let Some(rows) = batch_size.checked_mul(default_config.seq_len) else {
                continue;
            };
            if u32::try_from(rows).is_err() {
                continue;
            }
            let fuse = resolve_default_fuse_choice(
                get_env,
                rows,
                gate_up_width as usize,
                Some(calibration),
            );
            let cal_cand = PlanCandidate {
                batch_size,
                grad_accum,
                checkpoint_blocks,
                fuse_qkv: fuse.wants(
                    FuseKind::Qkv,
                    FuseShape {
                        rows,
                        hidden: shape.hidden,
                        width: qkv_width,
                    },
                ),
                fuse_gate_up: fuse.wants(
                    FuseKind::GateUp,
                    FuseShape {
                        rows,
                        hidden: shape.hidden,
                        width: gate_up_width as usize,
                    },
                ),
                flash_rows: resolve_default_flash_rows(get_env, Some(calibration)),
                estimated_peak_mib: est,
            };
            if !candidates
                .iter()
                .any(|c| c.same_execution_config(&cal_cand))
            {
                candidates.push(cal_cand);
            }
        }
    }

    candidates
}

/// Decides whether whole-plan trial search should be skipped because the
/// estimated total training time is smaller than the estimated search cost.
#[must_use]
pub fn should_skip_plan_search(
    default_step_secs: f64,
    total_steps: usize,
    remaining_candidates: usize,
    trial_steps_per_candidate: usize,
    budget_secs: f64,
) -> Option<String> {
    if remaining_candidates == 0 {
        return Some("only one candidate fits the memory budget".to_owned());
    }
    if !default_step_secs.is_finite() || default_step_secs <= 0.0 {
        return Some("baseline step duration could not be measured".to_owned());
    }
    if !budget_secs.is_finite() || budget_secs <= 0.0 {
        return Some("no valid trial-search budget remains".to_owned());
    }
    if total_steps == 0 {
        return Some("no training steps remain".to_owned());
    }
    let est_train_secs = default_step_secs * (total_steps as f64);
    let est_search_secs = (default_step_secs
        * (remaining_candidates as f64)
        * (trial_steps_per_candidate.max(1) as f64))
        .min(budget_secs.min(MAX_PLAN_SEARCH_BUDGET_SECS));
    if est_train_secs < est_search_secs {
        return Some(format!(
            "estimated training time ({est_train_secs:.2}s) is below estimated search cost ({est_search_secs:.2}s)"
        ));
    }
    None
}

/// Selects the fastest in-budget candidate that beats `default_trial` by
/// strictly more than `margin` (default `3%`), otherwise keeps the default plan.
/// When `default_trial` exceeds `budget_mib`, fails `fits_budget`, or has an
/// invalid duration, selects the fastest valid in-budget candidate preserving
/// the effective batch size.
#[must_use]
pub fn select_winning_plan(
    default_trial: &CandidateTrialResult,
    trials: &[CandidateTrialResult],
    budget_mib: u64,
    margin: f64,
) -> (PlanCandidate, f64) {
    let base_secs = default_trial.step_seconds;
    let default_invalid = !base_secs.is_finite()
        || base_secs <= 0.0
        || !default_trial.fits_budget
        || default_trial.measured_peak_mib > budget_mib;
    let default_effective = default_trial
        .candidate
        .batch_size
        .checked_mul(default_trial.candidate.grad_accum);
    let best = trials
        .iter()
        .filter(|t| {
            t.fits_budget
                && t.measured_peak_mib <= budget_mib
                && t.step_seconds.is_finite()
                && t.step_seconds > 0.0
                && default_effective.is_some()
                && t.candidate.batch_size.checked_mul(t.candidate.grad_accum) == default_effective
        })
        .min_by(|a, b| a.step_seconds.total_cmp(&b.step_seconds));

    if default_invalid {
        if let Some(winner) = best {
            return (winner.candidate.clone(), 0.0);
        }
        return (default_trial.candidate.clone(), 0.0);
    }

    if let Some(winner) = best {
        let improvement = (base_secs - winner.step_seconds) / base_secs;
        if improvement > margin {
            return (winner.candidate.clone(), improvement * 100.0);
        }
    }
    (default_trial.candidate.clone(), 0.0)
}

/// Runs hardware calibration (cached) and trial-step whole-plan search for
/// `ferrotensor finetune --autotune-plan`. Falls back cleanly to the analytical
/// default plan if hardware calibration fails.
///
/// # Errors
/// Returns an error if the model, dataset, or baseline trial fails.
pub fn search_finetune_plan(
    train_args: &TrainArgs,
    shape: &ModelShape,
    default_config: &TrainConfig,
    budget_mib: u64,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
    budget_secs: f64,
) -> Result<(PlanSearchReport, Option<HardwareCalibration>)> {
    let clamped_budget = budget_secs.clamp(1.0, MAX_PLAN_SEARCH_BUDGET_SECS);
    let base = pollster::block_on(crate::load_base(&train_args.model, KernelTiming::Off))?;
    let dataset = crate::load_dataset(&train_args.data, &base.tokenizer, &base.config)?;
    let weights = base
        .weights
        .take()
        .ok_or("checkpoint weights unavailable for trial-step plan search")?;

    let search_start = Instant::now();
    let cal_outcome = match calibrate_hardware(
        (&base.ctx, &base.engine),
        None,
        &CalibrateOptions::default(),
    ) {
        Ok(outcome) => outcome,
        Err(err) => {
            eprintln!("autotune-plan: hardware calibration failed ({err}); keeping default plan");
            let env_fn = |name: &str| std::env::var_os(name).and_then(|v| v.into_string().ok());
            let default_rows = default_config
                .batch_size
                .saturating_mul(default_config.seq_len);
            let qkv_width = shape.n_heads.saturating_mul(shape.head_dim).saturating_add(
                shape
                    .n_kv_heads
                    .saturating_mul(2)
                    .saturating_mul(shape.head_dim),
            );
            let gu_width = shape.ffn.saturating_mul(2);
            let fuse = resolve_default_fuse_choice(&env_fn, default_rows, gu_width, None);
            let fallback = PlanCandidate {
                batch_size: default_config.batch_size,
                grad_accum: default_config.grad_accum,
                checkpoint_blocks: default_config.checkpointing == Checkpointing::Blocks,
                fuse_qkv: fuse.wants(
                    FuseKind::Qkv,
                    FuseShape {
                        rows: default_rows,
                        hidden: shape.hidden,
                        width: qkv_width,
                    },
                ),
                fuse_gate_up: fuse.wants(
                    FuseKind::GateUp,
                    FuseShape {
                        rows: default_rows,
                        hidden: shape.hidden,
                        width: gu_width,
                    },
                ),
                flash_rows: resolve_default_flash_rows(&env_fn, None),
                estimated_peak_mib: plan::estimate_peak_mib(shape, default_config).peak_mib,
            };
            let report = PlanSearchReport {
                searched: false,
                skipped_reason: Some(format!("hardware calibration failed: {err}")),
                default_plan: fallback.clone(),
                selected_plan: fallback,
                improvement_pct: 0.0,
                trials_run: 0,
                search_seconds: search_start.elapsed().as_secs_f64(),
                trials: Vec::new(),
            };
            return Ok((report, None));
        }
    };
    let calibration = cal_outcome.calibration;

    let effective_seqs = train_args
        .batch_size
        .checked_mul(train_args.grad_accum)
        .filter(|&n| n > 0)
        .ok_or_else(|| unmet("batch_size * grad_accum must be positive and fit in usize"))?;
    let steps_per_epoch = dataset.len().div_ceil(effective_seqs).max(1);
    let total_steps = train_args
        .max_steps
        .unwrap_or(steps_per_epoch * train_args.epochs.max(1))
        .max(1);

    let candidates = build_plan_candidates(
        shape,
        default_config,
        budget_mib,
        pinned,
        lengths,
        &calibration,
        effective_seqs,
    );
    let default_candidate = candidates
        .first()
        .cloned()
        .ok_or_else(|| unmet("no feasible default plan candidate available"))?;

    let default_trial = run_candidate_trial(
        &base,
        &weights,
        &dataset,
        train_args,
        &default_candidate,
        budget_mib,
    )?;

    let remaining = candidates.len().saturating_sub(1);
    let remaining_budget = (clamped_budget - search_start.elapsed().as_secs_f64()).max(0.0);
    // Each candidate runs 1 full warmup optimizer step + TRIAL_TIMED_STEPS timed steps.
    if let Some(reason) = should_skip_plan_search(
        default_trial.step_seconds,
        total_steps,
        remaining,
        1 + TRIAL_TIMED_STEPS,
        remaining_budget,
    ) {
        eprintln!("autotune-plan: skipping search ({reason}); keeping default plan");
        let report = PlanSearchReport {
            searched: false,
            skipped_reason: Some(reason),
            default_plan: default_candidate.clone(),
            selected_plan: default_candidate,
            improvement_pct: 0.0,
            trials_run: 1,
            search_seconds: search_start.elapsed().as_secs_f64(),
            trials: vec![default_trial],
        };
        return Ok((report, Some(calibration)));
    }

    let mut trials = vec![default_trial.clone()];
    for cand in candidates.iter().skip(1) {
        if search_start.elapsed().as_secs_f64() >= clamped_budget {
            eprintln!(
                "autotune-plan: reached {:.1}s time budget after {} trials",
                clamped_budget,
                trials.len()
            );
            break;
        }
        match run_candidate_trial(&base, &weights, &dataset, train_args, cand, budget_mib) {
            Ok(res) => {
                eprintln!(
                    "autotune-plan: trial batch={} accum={} ckpt={} qkv={} gu={} flash={} => {:.3}s/step, {} MiB (fits={})",
                    cand.batch_size,
                    cand.grad_accum,
                    cand.checkpoint_blocks,
                    cand.fuse_qkv,
                    cand.fuse_gate_up,
                    cand.flash_rows,
                    res.step_seconds,
                    res.measured_peak_mib,
                    res.fits_budget
                );
                trials.push(res);
            }
            Err(err) => {
                eprintln!(
                    "autotune-plan: skipping candidate batch={} accum={} ckpt={}: {err}",
                    cand.batch_size, cand.grad_accum, cand.checkpoint_blocks
                );
            }
        }
    }

    let (selected_plan, improvement_pct) =
        select_winning_plan(&default_trial, &trials, budget_mib, PLAN_IMPROVEMENT_MARGIN);
    if selected_plan != default_candidate {
        eprintln!(
            "autotune-plan: selected batch={} accum={} ckpt={} ({:+.1}% faster than default)",
            selected_plan.batch_size,
            selected_plan.grad_accum,
            selected_plan.checkpoint_blocks,
            improvement_pct
        );
    } else {
        eprintln!("autotune-plan: default plan was already optimal on this device (0.0% gain)");
    }

    let report = PlanSearchReport {
        searched: trials.len() > 1,
        skipped_reason: None,
        default_plan: default_candidate,
        selected_plan,
        improvement_pct,
        trials_run: trials.len(),
        search_seconds: search_start.elapsed().as_secs_f64(),
        trials,
    };
    Ok((report, Some(calibration)))
}

struct TrialFlashRowsGuard<'a> {
    engine: &'a ComputeEngine,
    was_rows: u32,
}

impl Drop for TrialFlashRowsGuard<'_> {
    fn drop(&mut self) {
        self.engine.set_flash_rows(self.was_rows);
    }
}

/// Runs one warmup optimizer step and one timed optimizer step for `candidate`
/// without writing any checkpoints or metrics.
fn run_candidate_trial(
    base: &crate::Loaded,
    weights: &WeightsContext,
    dataset: &TextDataset,
    train_args: &TrainArgs,
    candidate: &PlanCandidate,
    budget_mib: u64,
) -> Result<CandidateTrialResult> {
    let lora_on = train_args.train_modules.eq_ignore_ascii_case("lora");
    let stored_alpha = crate::lora_variants::stored_alpha(
        train_args.lora_alpha,
        train_args.lora_rank,
        train_args.rslora,
    );
    let mut builder = Lfm2ModelBuilder::new(
        base.ctx.clone(),
        base.engine.clone(),
        weights,
        base.config.clone(),
    )
    .with_trainable_base(!lora_on)
    .with_f16_weights(base.f16_weights);
    if let Some(q4) = base.q4.clone() {
        builder = builder.with_q4_selection(q4);
    }
    builder = builder.with_q8_weights(base.q8);
    if lora_on {
        builder = builder.with_lora(LoRaConfig {
            rank: train_args.lora_rank,
            alpha: stored_alpha,
            target_modules: train_args.lora_targets.clone(),
        });
    }

    base.ctx.try_synchronize()?;
    base.ctx.memory().reset_peak();
    let model = {
        let _tag = base.ctx.memory().scope(MemoryCategory::BaseWeights);
        builder.build().map_err(|e| unmet(e.to_string()))?
    };
    let named_params = crate::select_train_params(&model, &train_args.train_modules)?;
    let model = if lora_on {
        model
    } else {
        model.with_trainable_base_weights(|name| named_params.contains_key(name))?
    };
    let train_params: Vec<_> = {
        let mut names: Vec<&String> = named_params.keys().collect();
        names.sort_by_cached_key(|n| legacy_llama_name(n).unwrap_or_else(|| n.to_string()));
        names.into_iter().map(|n| named_params[n].clone()).collect()
    };
    ferrotensor_trainer::memory::tag_trainable(&train_params);

    let mut model = model.with_block_checkpointing(candidate.checkpoint_blocks);
    let mixed = train_args.precision == crate::pretrain::Precision::F16Mixed;
    if mixed {
        let made = model.enable_half_weights(&base.engine).map_err(unmet)?;
        if made == 0 {
            return Err(unmet(
                "--precision f16-mixed found no trainable f32 weight to keep an f16 copy of",
            ));
        }
    }
    let _flash_guard = TrialFlashRowsGuard {
        engine: &base.engine,
        was_rows: base.engine.flash_rows_override(),
    };
    base.engine.set_flash_rows(candidate.flash_rows);
    if lora_on {
        let rows = candidate.batch_size * train_args.data.seq_len;
        let _groups = model.enable_fused_projections_with(
            &base.engine,
            FusedMode::Auto,
            candidate.fuse_choice(),
            rows,
        )?;
    }

    let micro_per_step = candidate.batch_size * candidate.grad_accum;
    let steps_per_epoch = dataset.len().div_ceil(micro_per_step).max(1);
    let total_steps = train_args
        .max_steps
        .unwrap_or(steps_per_epoch * train_args.epochs.max(1))
        .max(1);
    let optimizer: Box<dyn ferrotensor_autograd::Optimizer> = if let Some(ratio) =
        train_args.lora_plus_ratio
    {
        let b_params: Vec<_> = named_params
            .iter()
            .filter(|(name, _)| crate::lora_variants::is_lora_b(name))
            .map(|(_, t)| t.clone())
            .collect();
        if b_params.is_empty() {
            return Err(unmet(
                    "--lora-plus-ratio is set, but no lora_B matrix is among the parameters that train \
                     (check --lora-targets)",
                ));
        }
        let mut adamw = AdamW::new(base.engine.clone(), train_args.lr);
        adamw.weight_decay = train_args.weight_decay;
        adamw.beta2 = train_args.adam_beta2;
        adamw.set_lr_scale(&b_params, ratio).map_err(unmet)?;
        Box::new(adamw)
    } else {
        crate::pretrain::build_optimizer(
            train_args.optimizer,
            base.engine.clone(),
            train_args.lr,
            train_args.weight_decay,
            train_args.adam_beta2,
            &named_params,
        )?
    };
    let mut trainer = crate::configure_trainer(
        model,
        optimizer,
        base.ctx.clone(),
        base.engine.clone(),
        train_args,
        micro_per_step,
        total_steps,
        mixed,
    );

    let mut loader = crate::build_sft_loader(
        dataset.clone(),
        candidate.batch_size,
        base.tokenizer.pad_token_id,
        train_args,
        false,
    );
    let mut epoch = 0u64;
    loader.set_epoch(epoch);
    loader.reset();

    // Warm up one complete optimizer step so AdamW pipelines compile, `m`/`v`
    // moment buffers allocate, gradients are zeroed, and `step_in_accum`
    // returns to 0 before the timed window begins. Do NOT reset the loader
    // after warmup so the timed window covers consecutive length-bucketed
    // shuffled batches matching real training.
    let warmup_max_micros = micro_per_step.saturating_mul(2).max(candidate.grad_accum);
    let mut warmup_micros = 0usize;
    while warmup_micros < warmup_max_micros {
        let batch = match loader.next() {
            Some(b) => b,
            None => {
                epoch += 1;
                loader.set_epoch(epoch);
                loader.reset();
                match loader.next() {
                    Some(b) => b,
                    None => break,
                }
            }
        };
        let stats = trainer.train_batch(&batch, &train_params)?;
        warmup_micros += 1;
        if stats.iter().any(|s| s.optimizer_step) {
            break;
        }
    }
    base.ctx.try_synchronize()?;
    base.ctx.memory().reset_peak();

    // Continue through the same length-bucketed shuffled loader for
    // `TRIAL_TIMED_STEPS` consecutive optimizer steps.
    let timed_max_micros = micro_per_step.saturating_mul(TRIAL_TIMED_STEPS).max(1);
    let step_start = Instant::now();
    let mut micros_run = 0usize;
    let mut steps_done = 0usize;
    let mut tokens_seen = 0usize;
    while micros_run < timed_max_micros && steps_done < TRIAL_TIMED_STEPS {
        let batch = match loader.next() {
            Some(b) => b,
            None => {
                epoch += 1;
                loader.set_epoch(epoch);
                loader.reset();
                match loader.next() {
                    Some(b) => b,
                    None => break,
                }
            }
        };
        let stats = trainer.train_batch(&batch, &train_params)?;
        for s in stats {
            tokens_seen += s.tokens;
            if s.optimizer_step {
                steps_done += 1;
            }
        }
        micros_run += 1;
    }
    base.ctx.try_synchronize()?;
    if steps_done == 0 {
        return Err(unmet(format!(
            "autotune-plan candidate (batch_size={}, grad_accum={}) completed 0 optimizer steps (dataset produced no full batch)",
            candidate.batch_size, candidate.grad_accum
        )));
    }
    let elapsed = step_start.elapsed().as_secs_f64().max(1e-6);
    let step_seconds = elapsed / steps_done as f64;
    let measured_peak_mib = base.ctx.memory().peak_total_bytes().div_ceil(MIB);

    Ok(CandidateTrialResult {
        candidate: candidate.clone(),
        step_seconds,
        tokens_per_second: tokens_seen as f64 / elapsed,
        measured_peak_mib,
        fits_budget: measured_peak_mib <= budget_mib,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use crate::plan::Precision;
    use ferrotensor_backend::calibrate::{
        AttentionFusionCalibration, DecodeSkinnyCalibration, MatrixCoresCalibration,
        MemoryRoofline, CALIBRATION_SCHEMA_VERSION,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;

    fn mock_calibration() -> HardwareCalibration {
        let mut gu = BTreeMap::new();
        gu.insert(256, 4096);
        gu.insert(512, 4096);
        gu.insert(1024, 4096);
        HardwareCalibration {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            ferrotensor_version: env!("CARGO_PKG_VERSION").to_owned(),
            adapter_name: "Test GPU".to_owned(),
            vendor_id: 0x10de,
            device_id: 0x2bb1,
            driver: "Test".to_owned(),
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
                gate_up_fuse_max_width_by_rows: gu,
                flash_rows: 32,
                flash_coop_preferred: true,
                buckets: Vec::new(),
            },
            multi_card_exchange: None,
            calibration_seconds: 1.0,
        }
    }

    fn candidate(batch: usize, accum: usize, ckpt: bool) -> PlanCandidate {
        PlanCandidate {
            batch_size: batch,
            grad_accum: accum,
            checkpoint_blocks: ckpt,
            fuse_qkv: true,
            fuse_gate_up: true,
            flash_rows: 32,
            estimated_peak_mib: 2500,
        }
    }

    #[test]
    fn build_plan_candidates_holds_effective_sequences_fixed_and_respects_budget() {
        let shape = ModelShape::documented()[0].clone();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
        };
        let cal = mock_calibration();
        let cands = build_plan_candidates(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            &cal,
            8,
        );
        assert!(
            cands.len() >= 4,
            "expected multiple fitting candidates: {cands:?}"
        );
        for c in &cands {
            assert_eq!(
                c.batch_size * c.grad_accum,
                8,
                "effective batch drifted: {c:?}"
            );
            assert!(c.estimated_peak_mib <= plan::usable_mib(16_000));
        }
    }

    #[test]
    fn skip_check_skips_when_total_training_is_shorter_than_search_cost() {
        // 3 training steps * 0.5 s = 1.5 s < 5 candidates * 0.5 s = 2.5 s -> skip.
        assert!(should_skip_plan_search(0.5, 3, 5, 1, 300.0).is_some());
        // 40 training steps * 0.5 s = 20 s > 5 candidates * 0.5 s = 2.5 s -> search.
        assert!(should_skip_plan_search(0.5, 40, 5, 1, 300.0).is_none());
        // Zero remaining candidates -> skip.
        assert!(should_skip_plan_search(0.5, 100, 0, 1, 300.0).is_some());
    }

    #[test]
    fn selection_requires_over_three_percent_speedup_and_in_budget_memory() {
        let default = CandidateTrialResult {
            candidate: candidate(4, 2, false),
            step_seconds: 1.000,
            tokens_per_second: 1000.0,
            measured_peak_mib: 3000,
            fits_budget: true,
        };
        // 2.5% faster is NOT enough; default plan must be kept.
        let marginal = CandidateTrialResult {
            candidate: candidate(8, 1, false),
            step_seconds: 0.975,
            tokens_per_second: 1025.6,
            measured_peak_mib: 3500,
            fits_budget: true,
        };
        let (picked, pct) = select_winning_plan(
            &default,
            &[default.clone(), marginal.clone()],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, default.candidate);
        assert_eq!(pct, 0.0);

        // 10% faster but over memory budget -> rejected.
        let oom_fast = CandidateTrialResult {
            candidate: candidate(8, 1, false),
            step_seconds: 0.900,
            tokens_per_second: 1111.1,
            measured_peak_mib: 5000,
            fits_budget: false,
        };
        let (picked, _) = select_winning_plan(
            &default,
            &[default.clone(), oom_fast],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, default.candidate);

        // 5% faster and within memory budget -> selected.
        let valid_fast = CandidateTrialResult {
            candidate: candidate(2, 4, true),
            step_seconds: 0.950,
            tokens_per_second: 1052.6,
            measured_peak_mib: 2600,
            fits_budget: true,
        };
        let (picked, pct) = select_winning_plan(
            &default,
            &[default.clone(), marginal, valid_fast.clone()],
            4096,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, valid_fast.candidate);
        assert!((pct - 5.0).abs() < 1e-6);
    }

    #[test]
    fn machine_state_json_matches_expected_fields() {
        let state = MachineState {
            power_source: PowerSource::Mains,
            power_mode: PowerMode::Unknown("power profile service unavailable"),
            thermal: Thermal::Nominal,
            gpu_clock_mhz: Some(1950),
        };
        let value =
            serde_json::to_value(MachineStateJson::from_state(state)).expect("serialize state");
        assert_eq!(value["power_source"], "mains");
        assert_eq!(
            value["power_mode"],
            serde_json::json!({ "unknown": "power profile service unavailable" })
        );
        assert_eq!(value["thermal"], "nominal");
        assert_eq!(value["gpu_clock_mhz"], 1950);
    }

    #[test]
    fn pinned_grad_accum_keeps_grad_accum_and_batch_size_fixed() {
        let shape = ModelShape::documented()[0].clone();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
        };
        let cal = mock_calibration();
        let pins = Pinned {
            grad_accum: NonZeroUsize::new(2),
            ..Pinned::default()
        };
        let cands = build_plan_candidates_with_env(
            &shape,
            &default_cfg,
            16_000,
            pins,
            None,
            &cal,
            8,
            &|_| None,
        );
        assert!(!cands.is_empty());
        for c in &cands {
            assert_eq!(c.grad_accum, 2, "pinned grad_accum drifted: {c:?}");
            assert_eq!(c.batch_size, 4, "matching batch_size drifted: {c:?}");
        }
    }

    #[test]
    fn default_fuse_and_flash_rows_use_calibration_and_yield_to_env_overrides() {
        let cal = mock_calibration();
        let none = |_: &str| None;
        // Calibration has qkv_fuse_min_rows=Some(256), gate_up max_w=4096, flash_rows=32.
        assert_eq!(
            resolve_default_fuse_choice(&none, 256, 3072, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::On,
                gate_up: FuseSwitch::On,
            }
        );
        assert_eq!(
            resolve_default_fuse_choice(&none, 128, 8192, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::Off,
                gate_up: FuseSwitch::Off,
            }
        );
        assert_eq!(resolve_default_flash_rows(&none, Some(&cal)), 32);

        // Explicit env overrides beat cached calibration.
        let env_override = |name: &str| match name {
            FUSE_QKV_ENV => Some("off".to_owned()),
            FUSE_GATEUP_ENV => Some("on".to_owned()),
            FLASH_ROWS_ENV => Some("64".to_owned()),
            _ => None,
        };
        assert_eq!(
            resolve_default_fuse_choice(&env_override, 512, 16384, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::Off,
                gate_up: FuseSwitch::On,
            }
        );
        assert_eq!(resolve_default_flash_rows(&env_override, Some(&cal)), 64);

        // Default candidate in build_plan_candidates reflects those env overrides too.
        let shape = ModelShape::documented()[0].clone();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
        };
        let cands = build_plan_candidates_with_env(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            &cal,
            8,
            &env_override,
        );
        let base = &cands[0];
        assert!(!base.fuse_qkv);
        assert!(base.fuse_gate_up);
        assert_eq!(base.flash_rows, 64);
        // Every non-default candidate also respects explicit env overrides.
        for c in &cands {
            assert!(!c.fuse_qkv, "env override clobbered: {c:?}");
            assert!(c.fuse_gate_up, "env override clobbered: {c:?}");
            assert_eq!(c.flash_rows, 64, "env override clobbered: {c:?}");
        }
    }

    #[test]
    fn candidate_builder_enforces_exact_effective_batch_overflow_dedup_and_over_budget_default() {
        let mut shape = ModelShape::documented()[0].clone();
        let cal = mock_calibration();
        let default_cfg = TrainConfig {
            batch_size: 4,
            grad_accum: 2,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
        };

        // Pinned batch size that does not divide effective_seqs yields no candidate.
        let bad_pin = Pinned {
            batch_size: NonZeroUsize::new(4),
            ..Pinned::default()
        };
        assert!(build_plan_candidates_with_env(
            &shape,
            &default_cfg,
            16_000,
            bad_pin,
            None,
            &cal,
            10,
            &|_| None,
        )
        .is_empty());

        // Overflowing ffn dimension yields no candidate instead of wrapping to u32.
        shape.ffn = 1usize << 31;
        assert!(build_plan_candidates_with_env(
            &shape,
            &default_cfg,
            16_000,
            Pinned::default(),
            None,
            &cal,
            8,
            &|_| None,
        )
        .is_empty());

        // Deduplicates execution configs even when padded_len changes estimated_peak_mib.
        let shape = ModelShape::documented()[0].clone();
        let lengths = LengthProfile::new(vec![128; 16]);
        let cands = build_plan_candidates_with_env(
            &shape,
            &default_cfg,
            16_000,
            Pinned {
                batch_size: NonZeroUsize::new(4),
                grad_accum: NonZeroUsize::new(2),
                checkpointing: Some(Checkpointing::Off),
                seq_len: None,
            },
            lengths.as_ref(),
            &cal,
            8,
            &|_| None,
        );
        assert_eq!(cands.len(), 1);

        // When default exceeds budget, feasible non-default candidates are still returned.
        let tight_default = TrainConfig {
            batch_size: 8,
            grad_accum: 1,
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing: Checkpointing::Off,
        };
        let b8_est = plan::estimate_peak_mib(&shape, &tight_default).peak_mib;
        let b1_cfg = TrainConfig {
            batch_size: 1,
            grad_accum: 8,
            checkpointing: Checkpointing::Blocks,
            ..tight_default
        };
        let b1_est = plan::estimate_peak_mib(&shape, &b1_cfg).peak_mib;
        if b1_est < b8_est {
            let tight_budget = (b8_est - 1).max(b1_est + 500);
            let feasible = build_plan_candidates_with_env(
                &shape,
                &tight_default,
                tight_budget,
                Pinned::default(),
                None,
                &cal,
                8,
                &|_| None,
            );
            assert!(
                feasible.iter().all(|c| c.batch_size * c.grad_accum == 8),
                "{feasible:?}"
            );
            assert!(
                !feasible
                    .iter()
                    .any(|c| c.same_execution_config(&PlanCandidate {
                        batch_size: 8,
                        grad_accum: 1,
                        checkpoint_blocks: false,
                        fuse_qkv: feasible.first().is_some_and(|f| f.fuse_qkv),
                        fuse_gate_up: feasible.first().is_some_and(|f| f.fuse_gate_up),
                        flash_rows: feasible.first().map_or(0, |f| f.flash_rows),
                        estimated_peak_mib: b8_est,
                    }))
                    || b8_est <= plan::usable_mib(tight_budget),
                "{feasible:?}"
            );
        }

        // Skip-search guards against usize overflow, zero budget, and zero steps.
        assert!(should_skip_plan_search(1.0, 100, usize::MAX, 2, 300.0).is_some());
        assert!(should_skip_plan_search(1.0, 400, usize::MAX, 2, 300.0).is_none());
        assert!(should_skip_plan_search(1.0, 100, 4, 1, 0.0).is_some());
        assert!(should_skip_plan_search(1.0, 100, 4, 1, f64::NAN).is_some());
        assert!(should_skip_plan_search(1.0, 0, 4, 1, 300.0).is_some());

        // Invalid or over-budget default trial yields fastest valid matching candidate.
        let invalid_default = CandidateTrialResult {
            candidate: candidate(4, 2, false),
            step_seconds: f64::NAN,
            tokens_per_second: 0.0,
            measured_peak_mib: 12_000,
            fits_budget: false,
        };
        let valid_alt = CandidateTrialResult {
            candidate: candidate(2, 4, true),
            step_seconds: 1.2,
            tokens_per_second: 800.0,
            measured_peak_mib: 7_000,
            fits_budget: true,
        };
        let wrong_eff = CandidateTrialResult {
            candidate: candidate(1, 4, true),
            step_seconds: 0.5,
            tokens_per_second: 900.0,
            measured_peak_mib: 6_000,
            fits_budget: true,
        };
        let (picked, _) = select_winning_plan(
            &invalid_default,
            &[invalid_default.clone(), valid_alt.clone(), wrong_eff],
            8_192,
            PLAN_IMPROVEMENT_MARGIN,
        );
        assert_eq!(picked, valid_alt.candidate);
    }

    #[test]
    fn trial_loader_matches_train_length_buckets_and_spoilt_calibration_falls_back_to_auto() {
        use clap::Parser;
        use ferrotensor_backend::calibrate::{AttentionFusionBucket, CALIBRATION_SCHEMA_VERSION};
        use ferrotensor_trainer::DataLoader;

        // Build a synthetic dataset with strongly varied sequence lengths so
        // length bucketing and shuffling produce a distinct batch order from
        // plain unshuffled iteration.
        let seqs_in: Vec<Vec<u32>> = (0..16usize)
            .map(|i| {
                let len = 4 + (i * 5 % 25);
                (0..len).map(|t| (t + i) as u32 + 1).collect()
            })
            .collect();
        let ds = TextDataset::from_sequences(seqs_in);

        let cli = crate::Cli::try_parse_from([
            "ferrotensor",
            "train",
            "--model",
            "m",
            "--data",
            "d.jsonl",
            "--seed",
            "7",
        ])
        .expect("parse train args");
        let args = match cli.command {
            crate::Command::Train(args) => Some(args),
            _ => None,
        }
        .expect("expected train subcommand");
        assert!(crate::length_buckets_on(&args, false));

        let mut trial_loader = crate::build_sft_loader(ds.clone(), 4, 0, &args, false);
        let mut ref_loader = DataLoader::new_with_pad_token(ds.clone(), 4, true, 0)
            .with_seed(7)
            .with_length_buckets();
        let mut unshuffled_loader = DataLoader::new_with_pad_token(ds, 4, false, 0).with_seed(7);

        trial_loader.set_epoch(0);
        trial_loader.reset();
        ref_loader.set_epoch(0);
        ref_loader.reset();
        unshuffled_loader.set_epoch(0);
        unshuffled_loader.reset();

        let seqs = |loader: &mut DataLoader<TextDataset>| -> Vec<Vec<u32>> {
            loader.flat_map(|b| b.input_ids).collect()
        };
        let trial_seqs = seqs(&mut trial_loader);
        let ref_seqs = seqs(&mut ref_loader);
        let plain_seqs = seqs(&mut unshuffled_loader);
        assert_eq!(trial_seqs, ref_seqs);
        assert_ne!(trial_seqs, plain_seqs);

        // Spoilt QKV/GateUp calibration entries fall back to FuseSwitch::Auto.
        let mut cal = mock_calibration();
        cal.schema_version = CALIBRATION_SCHEMA_VERSION;
        cal.attention_fusion.qkv_fuse_min_rows = None;
        cal.attention_fusion
            .gate_up_fuse_max_width_by_rows
            .remove(&512);
        cal.attention_fusion.buckets = vec![AttentionFusionBucket {
            rows: 512,
            flash_standard_us: 100.0,
            flash_coop_32_us: None,
            flash_coop_64_us: None,
            winning_flash_rows: 0,
            qkv_fused_us: 6000.0,
            qkv_separate_us: 4000.0,
            qkv_fused_wins: false,
            gate_up_narrow: (3072, 100.0, 120.0),
            gate_up_wide: (8192, 6467.9, 4255.7),
            gate_up_xwide: None,
            gate_up_max_fuse_width: 3072,
            flash_spoilt: false,
            qkv_spoilt: true,
            gate_up_spoilt_widths: vec![8192],
        }];
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 512, 8192, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::Auto,
                gate_up: FuseSwitch::Auto,
            }
        );
        assert_eq!(
            resolve_default_fuse_choice(&|_| None, 512, 3072, Some(&cal)),
            FuseChoice {
                qkv: FuseSwitch::Auto,
                gate_up: FuseSwitch::On,
            }
        );
    }
}
