//! Five-minute Qwen4 paged prefill speed and 5,000-place cross-entropy loss check.
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example qwen4_check -- MODEL \
//!     [--corpus FILE] [--pieces 8] [--len 640] [--runs 5] \
//!     [--profile] [--speed-only] [--save-ref FILE] [--load-ref FILE] \
//!     [--out JSON] [--quick] [--allow-software]
//! ```
//!
//! Measures uncached `len`-token prefill wall time (`Wanted::Last`, matching the
//! server prefill path) and compares `Qwen4PagedModel` (`chunk = len`) against
//! single-sequence `Qwen4Model` (`chunk = 16`) across `pieces * (len - 1)` next-token
//! positions (`5,112` places by default). Exits non-zero if `coop_f16_overflows > 0`,
//! `|delta| > 0.005`, or `|delta| > 2 * SE` across pieces.

use ferrotensor_backend::{
    wgpu, ComputeEngine, DType, KernelTiming, TopAsk, UnifiedTensor, WgpuContext,
};
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_graph::qwen4::{
    DirSource, PackSource, Qwen4Model, Qwen4Options, Qwen4PagedModel, Qwen4PagedOptions,
    Qwen4Source,
};
use ferrotensor_loader::q4pack::Q4Pack;
use ferrotensor_loader::qwen4_config::Qwen4Config;
use ferrotensor_loader::tokenizer::Tokenizer;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: qwen4_check MODEL [--corpus FILE] [--pieces 8] [--len 640] [--runs 5] [--profile] [--speed-only] [--save-ref FILE] [--load-ref FILE] [--out JSON] [--quick] [--allow-software]";

const DEFAULT_CORPUS: &str = "\
Storage engines trade write amplification against read amplification. A B-tree updates fixed-size \
pages in place, keeping point lookups bounded by tree height while forcing random disk writes on \
unsorted inserts. A log-structured merge tree buffers mutations in an in-memory sorted map, \
appends sequentially to an immutable write-ahead log, and flushes sorted runs to disk. Background \
compaction merges runs across levels so space remains bounded, at the cost of checking bloom \
filters and multiple runs during reads.\n\n\
In Rust, ownership and borrowing prevent data races at compile time. A value has a single owner \
and is dropped deterministically when that owner leaves scope. Shared references allow arbitrary \
concurrent readers, while a mutable reference guarantees exclusive access. When threads share \
state across task boundaries, Send marks types safe to transfer and Sync marks types safe to \
reference concurrently, letting Mutex and RwLock enforce mutual exclusion without garbage \
collection pauses.\n\n\
Numerical linear algebra in reduced precision requires tracking both rounding error and dynamic \
range. IEEE 754 binary16 represents finite values up to 65504 with ten significand bits, whereas \
binary32 carries twenty-three significand bits and exponents up to 127. Matrix multiplications \
accumulate inner products in binary32 to avoid catastrophic cancellation, yet changing the tile \
size or reduction order shifts the last bits of each sum. In sparse mixture-of-experts layers \
with hundreds of experts, two near-tied gate scores can swap ranks under a small perturbation.\n\n\
A paged key-value cache divides sequence history into fixed-length blocks indexed by a per-request \
page table. Multiple conversations sharing a common prefix point to the same read-only pages until \
their tokens diverge, eliminating redundant prefill compute and reducing device memory footprint. \
Copy-on-write semantics apply only when a branch appends into a partially filled tail page, while \
full pages stay immutable and reference-counted until every active sequence releases them.\n\n\
SQL query planners translate declarative joins and filters into physical operator trees. Cost \
models estimate cardinality from column histograms and distinct-value sketches, selecting hash \
joins for large unsorted inputs, merge joins when both inputs already satisfy the required sort \
order, and nested-loop index probes for selective lookups. Predicate pushdown moves filters below \
joins to shrink intermediate hash tables before aggregation.\n\n\
Modern GPU compute shaders organize threads into subgroups that execute in lockstep and exchange \
registers through shuffle instructions without touching shared memory. Workgroups load contiguous \
tiles of activations and weights into on-chip scratchpad memory, synchronize at a barrier, and \
issue matrix multiply-accumulate instructions across tensor cores. Keeping occupancy balanced \
against register pressure hides global memory latency during both compute-bound prompt reading \
and bandwidth-bound single-token decoding.\n\n";

struct Args {
    model: PathBuf,
    corpus: Option<PathBuf>,
    pieces: usize,
    len: usize,
    runs: usize,
    profile: bool,
    speed_only: bool,
    save_ref: Option<PathBuf>,
    load_ref: Option<PathBuf>,
    out: Option<PathBuf>,
    quick: bool,
    allow_software: bool,
}

#[derive(Debug)]
enum CliError {
    Help(String),
    BadArg(String),
}

fn parse_args_from<I: IntoIterator<Item = String>>(args: I) -> Result<Args, CliError> {
    let mut it = args.into_iter();
    let first = it
        .next()
        .ok_or_else(|| CliError::BadArg(USAGE.to_string()))?;
    if first == "-h" || first == "--help" {
        return Err(CliError::Help(USAGE.to_string()));
    }
    if first.starts_with('-') {
        return Err(CliError::BadArg(format!("unknown flag {first}\n{USAGE}")));
    }
    let model = PathBuf::from(first);
    let mut quick = false;
    let mut pieces = None;
    let mut len = None;
    let mut runs = None;
    let mut corpus = None;
    let mut profile = false;
    let mut speed_only = false;
    let mut save_ref = None;
    let mut load_ref = None;
    let mut out = None;
    let mut allow_software = false;

    while let Some(flag) = it.next() {
        let mut next_val = || {
            it.next()
                .ok_or_else(|| CliError::BadArg(format!("{flag} requires a value")))
        };
        match flag.as_str() {
            "--corpus" => corpus = Some(PathBuf::from(next_val()?)),
            "--pieces" => {
                pieces = Some(
                    next_val()?
                        .parse()
                        .map_err(|e| CliError::BadArg(format!("pieces: {e}")))?,
                )
            }
            "--len" => {
                len = Some(
                    next_val()?
                        .parse()
                        .map_err(|e| CliError::BadArg(format!("len: {e}")))?,
                )
            }
            "--runs" => {
                runs = Some(
                    next_val()?
                        .parse()
                        .map_err(|e| CliError::BadArg(format!("runs: {e}")))?,
                )
            }
            "--profile" => profile = true,
            "--speed-only" => speed_only = true,
            "--save-ref" => save_ref = Some(PathBuf::from(next_val()?)),
            "--load-ref" => load_ref = Some(PathBuf::from(next_val()?)),
            "--out" => out = Some(PathBuf::from(next_val()?)),
            "--quick" => quick = true,
            "--allow-software" => allow_software = true,
            "-h" | "--help" => return Err(CliError::Help(USAGE.to_string())),
            other => return Err(CliError::BadArg(format!("unknown flag {other}\n{USAGE}"))),
        }
    }

    let pieces: usize = pieces.unwrap_or(if quick { 2 } else { 8 });
    let len: usize = len.unwrap_or(if quick { 64 } else { 640 });
    let runs: usize = runs.unwrap_or(if quick { 2 } else { 5 });
    if pieces == 0 {
        return Err(CliError::BadArg("--pieces must be at least 1".to_string()));
    }
    if runs == 0 {
        return Err(CliError::BadArg("--runs must be at least 1".to_string()));
    }
    let min_len = if speed_only { 1 } else { 2 };
    if len < min_len {
        return Err(CliError::BadArg(format!(
            "--len must be at least {min_len}"
        )));
    }
    if pieces.checked_mul(len).is_none() {
        return Err(CliError::BadArg("pieces * len overflows".to_string()));
    }

    Ok(Args {
        model,
        corpus,
        pieces,
        len,
        runs,
        profile,
        speed_only,
        save_ref,
        load_ref,
        out,
        quick,
        allow_software,
    })
}

fn parse_args() -> Result<Args, CliError> {
    parse_args_from(std::env::args().skip(1))
}

fn load_model_files(path: &Path) -> Result<(Qwen4Config, Tokenizer, Arc<dyn Qwen4Source>), String> {
    if path.is_file() {
        let pack = Q4Pack::open(path).map_err(|e| format!("open pack: {e}"))?;
        let cfg_bytes = pack
            .blob("config.json")
            .map_err(|e| e.to_string())?
            .ok_or("pack lacks config.json")?;
        let cfg_text = std::str::from_utf8(cfg_bytes).map_err(|e| e.to_string())?;
        let config = Qwen4Config::from_json(cfg_text).map_err(|e| e.to_string())?;
        let mut tdir_os = path.as_os_str().to_os_string();
        tdir_os.push(".tokenizer");
        let tdir = PathBuf::from(tdir_os);
        let blob_or_file = |name: &str| -> Result<Option<String>, String> {
            if let Some(b) = pack.blob(name).map_err(|e| e.to_string())? {
                return String::from_utf8(b.to_vec())
                    .map(Some)
                    .map_err(|e| e.to_string());
            }
            let f = tdir.join(name);
            if f.is_file() {
                return std::fs::read_to_string(&f)
                    .map(Some)
                    .map_err(|e| e.to_string());
            }
            Ok(None)
        };
        let tok_json = blob_or_file("tokenizer.json")?.ok_or("missing tokenizer.json")?;
        let tok_cfg = blob_or_file("tokenizer_config.json")?;
        let tokenizer = Tokenizer::from_json_text(path, &tok_json, tok_cfg.as_deref())
            .map_err(|e| format!("tokenizer: {e}"))?;
        let source: Arc<dyn Qwen4Source> =
            Arc::new(PackSource::open(path).map_err(|e| e.to_string())?);
        Ok((config, tokenizer, source))
    } else {
        let cfg_text = std::fs::read_to_string(path.join("config.json"))
            .map_err(|e| format!("config.json: {e}"))?;
        let config = Qwen4Config::from_json(&cfg_text).map_err(|e| e.to_string())?;
        let compat = path.join("tokenizer-compat").join("tokenizer.json");
        let tok_path = if compat.is_file() {
            compat
        } else {
            path.join("tokenizer.json")
        };
        let tok_json = std::fs::read_to_string(&tok_path).map_err(|e| e.to_string())?;
        let tok_cfg_path = path.join("tokenizer_config.json");
        let tok_cfg = tok_cfg_path
            .is_file()
            .then(|| std::fs::read_to_string(&tok_cfg_path))
            .transpose()
            .map_err(|e| e.to_string())?;
        let tokenizer = Tokenizer::from_json_text(&tok_path, &tok_json, tok_cfg.as_deref())
            .map_err(|e| format!("tokenizer: {e}"))?;
        let source: Arc<dyn Qwen4Source> =
            Arc::new(DirSource::open(path).map_err(|e| e.to_string())?);
        Ok((config, tokenizer, source))
    }
}

fn build_pieces(
    tokenizer: &Tokenizer,
    corpus: Option<&Path>,
    pieces: usize,
    len: usize,
) -> Result<Vec<Vec<u32>>, String> {
    let text = match corpus {
        Some(p) => std::fs::read_to_string(p).map_err(|e| format!("read {}: {e}", p.display()))?,
        None => DEFAULT_CORPUS.to_string(),
    };
    let mut ids = tokenizer
        .encode_continuation(&text)
        .map_err(|e| format!("encode corpus: {e}"))?;
    if ids.is_empty() {
        return Err("corpus encoded to zero tokens".to_string());
    }
    if pieces == 0 || len == 0 {
        return Err("pieces and len must be positive".to_string());
    }
    let need = pieces
        .checked_mul(len)
        .ok_or_else(|| format!("pieces ({pieces}) * len ({len}) overflows"))?;
    let base = ids.clone();
    while ids.len() < need {
        ids.extend_from_slice(&base);
    }
    Ok((0..pieces)
        .map(|i| ids[i * len..(i + 1) * len].to_vec())
        .collect())
}

fn save_ref_tsv(path: &Path, series: &[Vec<(f64, u32)>]) -> Result<(), String> {
    let mut buf = String::new();
    for (pi, piece) in series.iter().enumerate() {
        for (pos, &(nll, top1)) in piece.iter().enumerate() {
            use std::fmt::Write as _;
            writeln!(buf, "{pi}\t{pos}\t{:016x}\t{top1}", nll.to_bits())
                .map_err(|e| format!("format {}: {e}", path.display()))?;
        }
    }
    std::fs::write(path, buf).map_err(|e| format!("write {}: {e}", path.display()))
}

fn load_ref_tsv(
    path: &Path,
    pieces: usize,
    per_piece: usize,
) -> Result<Vec<Vec<(f64, u32)>>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut out = vec![Vec::with_capacity(per_piece); pieces];
    for (line_no, line) in raw.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            return Err(format!(
                "{}:{}: expected 4 columns",
                path.display(),
                line_no + 1
            ));
        }
        let pi: usize = cols[0]
            .parse()
            .map_err(|e| format!("{}:{}: piece: {e}", path.display(), line_no + 1))?;
        let pos: usize = cols[1]
            .parse()
            .map_err(|e| format!("{}:{}: pos: {e}", path.display(), line_no + 1))?;
        let bits = u64::from_str_radix(cols[2], 16)
            .map_err(|e| format!("{}:{}: nll hex: {e}", path.display(), line_no + 1))?;
        let top1: u32 = cols[3]
            .parse()
            .map_err(|e| format!("{}:{}: top1: {e}", path.display(), line_no + 1))?;
        if pi >= pieces {
            return Err(format!(
                "{}:{}: piece {pi} >= {pieces}",
                path.display(),
                line_no + 1
            ));
        }
        let want_pos = out[pi].len();
        if pos != want_pos {
            return Err(format!(
                "{}:{}: piece {pi} expected position {want_pos}, got {pos}",
                path.display(),
                line_no + 1
            ));
        }
        let nll = f64::from_bits(bits);
        if !nll.is_finite() {
            return Err(format!(
                "{}:{}: non-finite nll {nll}",
                path.display(),
                line_no + 1
            ));
        }
        out[pi].push((nll, top1));
    }
    for (pi, v) in out.iter().enumerate() {
        if v.len() != per_piece {
            return Err(format!(
                "{}: piece {pi} has {} positions, expected {per_piece}",
                path.display(),
                v.len()
            ));
        }
    }
    Ok(out)
}

fn run_prefill_once(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    model: &Qwen4PagedModel,
    cache: &mut Conversations,
    tokens: &[u32],
) -> Result<f64, String> {
    let ask = [TopAsk {
        values: 1,
        temperature: 1.0,
    }];
    let begin = cache
        .begin(engine, tokens, tokens.len() + 2)
        .map_err(|e| format!("begin: {e:?}"))?;
    let mut seq = begin.sequence;
    let t0 = Instant::now();
    let mut parts = [Part {
        sequence: &mut seq,
        ids: tokens,
        logits: Wanted::Last,
    }];
    let logits = cache
        .run(model, engine, &mut parts)?
        .ok_or("missing prefill logits")?;
    let top = engine.top_logits(ctx, &logits.data, &ask, None)?;
    let _ =
        pollster::block_on(UnifiedTensor::read_many(ctx, &[&top])).map_err(|e| e.to_string())?;
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    cache.advance(&mut seq, tokens)?;
    cache.finish(seq);
    Ok(ms)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateVerdict {
    Pass,
    Fail,
    NotJudged,
}

impl GateVerdict {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::NotJudged => "not judged",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct GateOutcome {
    se: f64,
    abs_delta_over_se: Option<f64>,
    within_0_005: bool,
    within_2_se: bool,
    verdict: GateVerdict,
}

fn evaluate_nll_gate(
    piece_deltas: &[f64],
    delta: f64,
    speed_overflows: u64,
    nll_overflows: u64,
) -> GateOutcome {
    let se = if piece_deltas.len() >= 2 {
        let m = piece_deltas.iter().sum::<f64>() / piece_deltas.len() as f64;
        let var = piece_deltas.iter().map(|&x| (x - m) * (x - m)).sum::<f64>()
            / (piece_deltas.len() - 1) as f64;
        (var / piece_deltas.len() as f64).sqrt()
    } else {
        0.0
    };
    let within_0_005 = delta.is_finite() && delta.abs() <= 0.005;
    let within_2_se = piece_deltas.len() >= 4
        && delta.is_finite()
        && se.is_finite()
        && delta.abs() <= (2.0 * se).max(1e-7);
    let abs_delta_over_se = (se > 0.0 && delta.is_finite()).then(|| delta.abs() / se);
    let hard_fail = !delta.is_finite() || speed_overflows > 0 || nll_overflows > 0;
    let verdict = if hard_fail {
        GateVerdict::Fail
    } else if piece_deltas.len() < 4 {
        GateVerdict::NotJudged
    } else if within_0_005 && within_2_se {
        GateVerdict::Pass
    } else {
        GateVerdict::Fail
    };
    GateOutcome {
        se,
        abs_delta_over_se,
        within_0_005,
        within_2_se,
        verdict,
    }
}

fn main() {
    let args = match parse_args() {
        Ok(args) => args,
        Err(CliError::Help(msg)) => {
            println!("{msg}");
            return;
        }
        Err(CliError::BadArg(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
    };
    if let Err(err) = run(args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let (config, tokenizer, source) = load_model_files(&args.model)?;
    let pieces = build_pieces(&tokenizer, args.corpus.as_deref(), args.pieces, args.len)?;
    let ctx_len = if args.quick {
        768.max(args.len + 16)
    } else {
        4096.max(args.len + 16)
    };
    let f16_weights = !args.quick;
    let kv_dtype = if args.quick { DType::FP32 } else { DType::FP16 };
    let cache_bytes = if args.quick { 100 << 20 } else { 4_000_000_000 };
    let timing = if args.profile {
        KernelTiming::On
    } else {
        KernelTiming::Off
    };

    let ctx = Arc::new(pollster::block_on(WgpuContext::try_new_with_timing(
        wgpu::PowerPreference::HighPerformance,
        args.allow_software,
        timing,
    ))?);
    let engine = ComputeEngine::new(&ctx);
    engine.enable_inference_coop_quant();
    let coop_quant = engine.coop_quant_active();
    println!(
        "adapter={} coop_matmul={} coop_quant={} flash_coop={} timing={:?}",
        ctx.adapter_info(),
        engine.coop_matmul_active(),
        coop_quant,
        engine.flash_coop_active(),
        ctx.kernel_timing_mode(),
    );

    let limits = CacheLimits {
        bytes: cache_bytes,
        context: ctx_len,
        chunk: args.len.max(1024),
        dtype: kv_dtype,
        max_states: Some(4),
    };

    let mut run_times_ms = Vec::with_capacity(args.runs);
    let mut kernel_rows = Vec::new();
    let timed_gpu_ms: f64;
    let speed_overflows: u64;
    let mut paged_nll = Vec::with_capacity(args.pieces);
    let mut nll_overflows = 0u64;

    {
        let paged = Qwen4PagedModel::load(
            ctx.clone(),
            &engine,
            config.clone(),
            source.clone(),
            Qwen4PagedOptions {
                f16_weights,
                positions: ctx_len,
                q4_hyper: false,
                draft: false,
                ..Qwen4PagedOptions::default()
            },
        )?;
        let mut cache = Conversations::new(&paged, &engine, limits)?;

        // Warm up pipelines before measuring wall time.
        let _ = run_prefill_once(&ctx, &engine, &paged, &mut cache, &pieces[0])?;
        ctx.synchronize();

        let ov0 = pollster::block_on(engine.coop_f16_overflows(&ctx))
            .map_err(|e| format!("cannot read coop_f16_overflows: {e}"))?;
        let kt0 = ctx.kernel_times();
        for _ in 0..args.runs {
            let ms = run_prefill_once(&ctx, &engine, &paged, &mut cache, &pieces[0])?;
            run_times_ms.push(ms);
        }
        let kt_diff = ctx.kernel_times().since(&kt0);
        let ov1 = pollster::block_on(engine.coop_f16_overflows(&ctx))
            .map_err(|e| format!("cannot read coop_f16_overflows: {e}"))?;
        speed_overflows = ov1.saturating_sub(ov0);
        timed_gpu_ms = kt_diff.total().as_secs_f64() * 1e3;

        if args.profile {
            let runs_f = args.runs.max(1) as f64;
            for (name, stat) in kt_diff.by_gpu_time().into_iter().take(25) {
                let ms = stat.gpu_time.as_secs_f64() * 1e3;
                let pct = if timed_gpu_ms > 0.0 {
                    100.0 * ms / timed_gpu_ms
                } else {
                    0.0
                };
                kernel_rows.push(json!({
                    "name": name,
                    "gpu_ms": ms,
                    "pct_of_timed": pct,
                    "ms_per_step": ms / runs_f,
                    "dispatches": stat.dispatches,
                    "dispatches_per_step": stat.dispatches as f64 / runs_f,
                }));
            }
        }

        if !args.speed_only {
            let nov0 = pollster::block_on(engine.coop_f16_overflows(&ctx))
                .map_err(|e| format!("cannot read coop_f16_overflows: {e}"))?;
            for piece in &pieces {
                let scores = paged.prefill_nll(&engine, &mut cache, piece, piece.len())?;
                paged_nll.push(scores);
            }
            let nov1 = pollster::block_on(engine.coop_f16_overflows(&ctx))
                .map_err(|e| format!("cannot read coop_f16_overflows: {e}"))?;
            nll_overflows = nov1.saturating_sub(nov0);
        }
    }

    let med_ms = median(&run_times_ms);
    let mean_ms = run_times_ms.iter().sum::<f64>() / run_times_ms.len().max(1) as f64;
    let tok_per_s = if med_ms > 0.0 {
        args.len as f64 * 1e3 / med_ms
    } else {
        0.0
    };
    let gpu_timed = args.profile && ctx.kernel_timing_mode().is_some();
    let timed_gpu_per_step = gpu_timed.then_some(timed_gpu_ms / args.runs as f64);
    let timed_gpu_str = timed_gpu_per_step.map_or_else(
        || "not measured".to_string(),
        |ms| format!("{ms:.2}ms/step"),
    );
    println!(
        "prefill {} tok ({} runs): median={:.2}ms mean={:.2}ms tok/s={:.1} timed_gpu={} overflows={}",
        args.len,
        args.runs,
        med_ms,
        mean_ms,
        tok_per_s,
        timed_gpu_str,
        speed_overflows,
    );
    if args.profile {
        for row in kernel_rows.iter().take(12) {
            println!(
                "  {:<42} {:>7.2}ms ({:>5.1}%) {:>7.2}ms/step {:>7.1} disp/step",
                row["name"].as_str().unwrap_or(""),
                row["gpu_ms"].as_f64().unwrap_or(0.0),
                row["pct_of_timed"].as_f64().unwrap_or(0.0),
                row["ms_per_step"].as_f64().unwrap_or(0.0),
                row["dispatches_per_step"].as_f64().unwrap_or(0.0),
            );
        }
    }

    let mut report = json!({
        "adapter": ctx.adapter_info().to_string(),
        "coop_matmul_active": engine.coop_matmul_active(),
        "coop_quant_active": coop_quant,
        "flash_coop_active": engine.flash_coop_active(),
        "len": args.len,
        "runs": args.runs,
        "prefill_ms_runs": run_times_ms,
        "prefill_ms_median": med_ms,
        "prefill_ms_mean": mean_ms,
        "prefill_tok_per_s": tok_per_s,
        "timed_gpu_ms_total": gpu_timed.then_some(timed_gpu_ms),
        "timed_gpu_ms_per_step": timed_gpu_per_step,
        "speed_coop_f16_overflows": speed_overflows,
        "top_kernels": kernel_rows,
    });

    if args.speed_only {
        if let Some(out) = &args.out {
            std::fs::write(out, serde_json::to_string_pretty(&report)?)?;
        }
        if speed_overflows > 0 {
            return Err(format!("coop_f16_overflows={speed_overflows} during prefill").into());
        }
        return Ok(());
    }

    ctx.synchronize();
    ctx.pool.clear();

    let per_piece = args.len - 1;
    let ref_nll = if let Some(ref_path) = &args.load_ref {
        load_ref_tsv(ref_path, args.pieces, per_piece)?
    } else {
        let mut ref_model = Qwen4Model::build(
            &ctx,
            config,
            source,
            Qwen4Options {
                f16_weights,
                positions: ctx_len,
                expert_slots: 0,
                q4_experts: true,
                ..Qwen4Options::default()
            },
        )?;
        let mut series = Vec::with_capacity(args.pieces);
        for piece in &pieces {
            ref_model.reset(&ctx);
            series.push(ref_model.prefill_nll(&ctx, &engine, piece, 16)?);
        }
        if let Some(save_path) = &args.save_ref {
            save_ref_tsv(save_path, &series)?;
        }
        series
    };

    let mut per_piece_json = Vec::with_capacity(args.pieces);
    let mut piece_deltas = Vec::with_capacity(args.pieces);
    let mut total_pos = 0usize;
    let mut sum_ref = 0.0f64;
    let mut sum_paged = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut top1_agree = 0usize;

    for (pi, (r_piece, p_piece)) in ref_nll.iter().zip(&paged_nll).enumerate() {
        let n = r_piece.len();
        let mut r_sum = 0.0f64;
        let mut p_sum = 0.0f64;
        let mut agree = 0usize;
        for (&(rn, rt), &(pn, pt)) in r_piece.iter().zip(p_piece) {
            r_sum += rn;
            p_sum += pn;
            sum_abs += (pn - rn).abs();
            if rt == pt {
                agree += 1;
            }
        }
        let r_mean = r_sum / n as f64;
        let p_mean = p_sum / n as f64;
        let d = p_mean - r_mean;
        piece_deltas.push(d);
        total_pos += n;
        sum_ref += r_sum;
        sum_paged += p_sum;
        top1_agree += agree;
        per_piece_json.push(json!({
            "piece": pi,
            "positions": n,
            "mean_nll_ref": r_mean,
            "mean_nll_paged": p_mean,
            "delta_mean_nll": d,
            "top1_agree_pct": 100.0 * agree as f64 / n as f64,
        }));
    }

    if total_pos == 0 {
        return Err("no scored positions".into());
    }
    let mean_ref = sum_ref / total_pos as f64;
    let mean_paged = sum_paged / total_pos as f64;
    let delta = mean_paged - mean_ref;
    let gate = evaluate_nll_gate(&piece_deltas, delta, speed_overflows, nll_overflows);
    let mean_abs_place = sum_abs / total_pos as f64;
    let top1_pct = 100.0 * top1_agree as f64 / total_pos as f64;

    let passed_json: Option<bool> = match gate.verdict {
        GateVerdict::Pass => Some(true),
        GateVerdict::Fail => Some(false),
        GateVerdict::NotJudged => None,
    };
    println!(
        "loss ({total_pos} places, {} pieces): ref={mean_ref:.6} paged={mean_paged:.6} delta={delta:+.6} se={:.6} mean_abs_place={mean_abs_place:.5} top1={top1_pct:.2}% overflows={nll_overflows} verdict={}",
        args.pieces,
        gate.se,
        gate.verdict.as_str(),
    );

    report["nll"] = json!({
        "positions": total_pos,
        "pieces": args.pieces,
        "mean_nll_ref": mean_ref,
        "mean_nll_paged": mean_paged,
        "delta_mean_nll": delta,
        "se_over_pieces": gate.se,
        "abs_delta_over_se": gate.abs_delta_over_se,
        "mean_abs_place_diff": mean_abs_place,
        "top1_agree": top1_agree,
        "top1_agree_pct": top1_pct,
        "nll_coop_f16_overflows": nll_overflows,
        "within_0_005": gate.within_0_005,
        "within_2_se": gate.within_2_se,
        "verdict": gate.verdict.as_str(),
        "passed": passed_json,
        "per_piece": per_piece_json,
    });

    if let Some(out) = &args.out {
        std::fs::write(out, serde_json::to_string_pretty(&report)?)?;
    }

    if gate.verdict == GateVerdict::Fail {
        return Err(format!(
            "check failed: delta={delta:+.6} se={:.6} pieces={} within_2_se={} speed_ov={speed_overflows} nll_ov={nll_overflows}",
            gate.se,
            piece_deltas.len(),
            gate.within_2_se,
        )
        .into());
    }
    Ok(())
}
