//! `ferrotensor generate` for `qwen4_moe` models: a checkpoint directory or a
//! Qwen4 FerroPack, run one token at a time with the experts in a pool of
//! slots sized to the memory the machine has free.

use crate::plan::{BudgetArgs, BudgetSource};
use crate::qwen4_fast::{self, FastReply, FastReport};
use crate::reply_text::ReplyThread;
use crate::{unmet, GenerateArgs, Result};
use ferrotensor_backend::adapters::AdapterReport;
use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{
    system_sampler, tensor_stats, DirSource, LayerEvent, Layout, PackSource, Qwen4Model,
    Qwen4Options, Qwen4Source, ReadAheadMode, SidecarSource, Trace, TraceConfig, TraceSummary,
};
use ferrotensor_loader::admission::{self, Demand, Governor, Policy};
use ferrotensor_loader::q4pack::{Encoding, Q4Pack};
use ferrotensor_loader::q8side::Q8Sidecar;
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::gguf::is_qwen4_model;
use std::fs::File;
use std::io::{BufRead as _, BufWriter, IsTerminal as _, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
/// Bytes kept for the activations, the head scratch and the staging buffers.
const RUN_OVERHEAD_BYTES: u64 = 768 * MIB;

/// What `--model` names, when it is a Qwen4 model.
pub enum Qwen4Input {
    /// A checkpoint directory.
    Dir(PathBuf),
    /// A Qwen4 FerroPack file.
    Pack(PathBuf),
}

/// Whether `arg` is a Qwen4 checkpoint directory (or cached model id) or a
/// Qwen4 FerroPack; `Ok(None)` for any other valid model directory or
/// FerroPack, which the Llama-style path handles.
///
/// # Errors
/// [`crate::Unmet`] when `arg` does not exist or is a damaged or unreadable GGUF or
/// FerroPack file, so missing or cut-short paths report the file error before
/// Qwen4-only flag checks run.
pub fn detect(arg: &Path) -> Result<Option<Qwen4Input>> {
    if arg.is_file() {
        return match Q4Pack::open(arg) {
            Ok(_) => Ok(Some(Qwen4Input::Pack(arg.to_path_buf()))),
            Err(q4_err) => match ferrotensor_loader::pack::PackFile::open(arg) {
                Ok(_) => Ok(None),
                Err(pack_err)
                    if ferrotensor_loader::pack::PackFile::looks_like_gguf(arg)
                        || crate::model_id::has_gguf_extension(arg) =>
                {
                    let q4_msg = q4_err.to_string();
                    let pack_msg = pack_err.to_string();
                    let detail = if (q4_msg.contains("is not a Qwen4 pack")
                        || q4_msg.contains("which a Qwen4 pack does not use")
                        || q4_msg.contains("layout f16_kn"))
                        && !pack_msg.contains("this is a Qwen4 pack")
                    {
                        pack_msg
                    } else {
                        q4_msg
                    };
                    let path_text = arg.display().to_string();
                    let message = if detail.contains(&path_text) {
                        format!("cannot open {detail}")
                    } else {
                        format!("cannot open {path_text}: {detail}")
                    };
                    Err(unmet(message))
                }
                Err(_) => Err(unmet(format!(
                    "{} is not a model directory or FerroPack file",
                    arg.display()
                ))),
            },
        };
    }
    let dir = crate::resolve_model(arg)?;
    Ok(is_qwen4_model(&dir).then_some(Qwen4Input::Dir(dir)))
}

/// What `generate --json` prints for a Qwen4 model.
#[derive(serde::Serialize, Debug)]
struct Qwen4Summary {
    text: String,
    prompt_tokens: usize,
    new_tokens: usize,
    /// Ids of the generated tokens, the stop token left out.
    token_ids: Vec<u32>,
    /// Decode speed after the prompt; NaN (null) when no decode step ran.
    tokens_per_second: f32,
    prefill_seconds: f32,
    /// Prompt tokens that went through a layer together; 1 is token by token.
    prefill_chunk: usize,
    /// Expert slots per layer on the GPU when the run ended.
    expert_slots: usize,
    /// How often the pool changed its size while the model ran.
    slot_resizes: usize,
    /// The slots per layer of the pool in order, the size of the start first.
    slot_sizes: Vec<usize>,
    /// Experts per layer in the model.
    experts: usize,
    /// Expert uses served from a slot.
    expert_hits: u64,
    /// Expert uses that loaded the expert into a slot first.
    expert_misses: u64,
    /// Routed experts one token used in one layer on average, the prompt
    /// tokens included: 8 without `--skip-experts`.
    experts_per_token: Option<f64>,
    /// The always-on runtime trace of the run.
    trace: TraceReport,
    /// How often the draft head guessed the next token; with
    /// `--speculate mtp` only.
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp: Option<MtpReport>,
    /// With `--profile`: the GPU work of the prompt and of a decode step.
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<serde_json::Value>,
    /// How `--fast` wrote the reply.
    #[serde(skip_serializing_if = "Option::is_none")]
    fast: Option<FastReport>,
}

/// The guesses of the draft head against the tokens the model then chose.
#[derive(serde::Serialize, Debug, Default)]
struct MtpReport {
    /// Guesses compared with a chosen token.
    drafts: usize,
    /// Guesses equal to the chosen token.
    accepted: usize,
    /// `accepted / drafts`.
    acceptance: f32,
}

/// The `trace` object of `generate --json`: sums over every token the model
/// ran, the prompt included.
#[derive(serde::Serialize, Debug)]
struct TraceReport {
    /// Tokens the model ran.
    tokens: u64,
    /// Expert picks served from a slot over all picks; null before any.
    hit_rate: Option<f64>,
    /// Reads from the pack or checkpoint (one per expert loaded).
    ssd_reads: u64,
    /// Megabytes (10^6 bytes) of expert data read per token.
    mb_read_per_token: Option<f64>,
    /// Longest single read, in milliseconds.
    ssd_read_ms_max: f64,
    /// Mean milliseconds per token, split into the wait for the GPU, the
    /// reads from the source and the rest.
    ms_per_token: Option<MsSplit>,
    /// Resident memory of the process at the last sample, in megabytes.
    rss_mb: Option<f64>,
    /// Largest resident memory of any sample, in megabytes.
    peak_rss_mb: Option<f64>,
    /// Swap in use at the first and the last sample, in megabytes.
    swap_mb_start: Option<f64>,
    swap_mb_end: Option<f64>,
    /// Pages paged in by the last sample: major faults of the process on
    /// Linux, the machine-wide `vm_stat` counter on macOS.
    page_ins: Option<u64>,
    /// Memory pressure at the last sample.
    pressure: Option<&'static str>,
    /// System samples taken.
    samples: u64,
    /// Experts read ahead of the layer that needed them, how many of those
    /// the layer took, and the bytes of the ones it did not (read for
    /// nothing, and not in `mb_read_per_token`); null without
    /// `--read-ahead predict`.
    prefetch: Option<PrefetchReport>,
    /// Draft tokens proposed and accepted: null, the run has no draft model.
    draft: Option<()>,
    /// Records the ring took, and the ones it dropped for lack of room.
    records: u64,
    dropped_records: u64,
    /// The `--trace` file, when given; the per-layer taps ran then.
    file: Option<String>,
}

/// What the read-ahead guess did over a run.
#[derive(serde::Serialize, Debug)]
struct PrefetchReport {
    issued: u64,
    used: u64,
    /// Used over issued.
    precision: Option<f64>,
    /// Megabytes read for guesses that no layer took.
    wasted_mb: f64,
}

/// Mean milliseconds of one token.
#[derive(serde::Serialize, Debug)]
struct MsSplit {
    total: f64,
    gpu_wait: f64,
    ssd_wait: f64,
    other: f64,
}

impl TraceReport {
    fn new(summary: &TraceSummary, file: Option<&Path>, entry_bytes: u64) -> Self {
        let t = &summary.totals;
        let mb = |bytes: u64| bytes as f64 / 1e6;
        let samples = &summary.samples;
        Self {
            tokens: t.tokens,
            hit_rate: summary.hit_rate(),
            ssd_reads: t.ssd_reads,
            mb_read_per_token: summary.mb_read_per_token(),
            ssd_read_ms_max: f64::from(t.ssd_max_ns) / 1e6,
            ms_per_token: summary.split().map(|s| MsSplit {
                total: s.total_ms,
                gpu_wait: s.gpu_wait_ms,
                ssd_wait: s.ssd_wait_ms,
                other: s.other_ms,
            }),
            rss_mb: samples.last.map(|s| mb(s.rss_bytes)),
            peak_rss_mb: (samples.count > 0).then(|| mb(samples.peak_rss)),
            swap_mb_start: samples.first.map(|s| mb(s.swap_used)),
            swap_mb_end: samples.last.map(|s| mb(s.swap_used)),
            page_ins: samples.last.map(|s| s.page_ins),
            pressure: samples.last.map(|s| match s.pressure {
                0 => "normal",
                1 => "warn",
                2 => "critical",
                _ => "unknown",
            }),
            samples: samples.count,
            prefetch: (t.prefetch_tokens > 0).then(|| PrefetchReport {
                issued: t.prefetch_issued,
                used: t.prefetch_used,
                precision: (t.prefetch_issued > 0)
                    .then_some(t.prefetch_used as f64 / t.prefetch_issued as f64),
                wasted_mb: mb(t.prefetch_issued.saturating_sub(t.prefetch_used) * entry_bytes),
            }),
            draft: None,
            records: t.records,
            dropped_records: t.dropped,
            file: file.map(|p| p.display().to_string()),
        }
    }
}

pub(crate) fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| unmet(format!("cannot read {}: {e}", path.display())))
}

/// The tokenizer: `tokenizer-compat/tokenizer.json` of a directory when it
/// has one (the Qwen4 repository ships the BPE file there), else its
/// `tokenizer.json`; a pack carries the file in its tail.
pub(crate) fn load_tokenizer(input: &Qwen4Input) -> Result<Tokenizer> {
    match input {
        Qwen4Input::Dir(dir) => {
            let compat = dir.join("tokenizer-compat").join("tokenizer.json");
            let path = if compat.is_file() {
                compat
            } else {
                dir.join("tokenizer.json")
            };
            let json = read_text(&path)?;
            let config = dir.join("tokenizer_config.json");
            let config = config.is_file().then(|| read_text(&config)).transpose()?;
            Tokenizer::from_json_text(&path, &json, config.as_deref())
                .map_err(|e| unmet(format!("cannot load the tokenizer: {e}")))
        }
        Qwen4Input::Pack(path) => {
            let (json, config) = pack_tokenizer_texts(path)?;
            Tokenizer::from_json_text(path, &json, config.as_deref()).map_err(|e| {
                unmet(format!(
                    "cannot load the tokenizer of {}: {e}",
                    path.display()
                ))
            })
        }
    }
}

/// The folder next to a pack that stands in for the tokenizer files the pack
/// lacks: `<pack file name>.tokenizer/`, holding `tokenizer.json` and
/// optionally `tokenizer_config.json`. A pack made before the writer read
/// `tokenizer-compat/` has no `tokenizer.json` of its own.
pub(crate) fn pack_tokenizer_dir(pack: &Path) -> PathBuf {
    let mut name = pack.as_os_str().to_os_string();
    name.push(".tokenizer");
    PathBuf::from(name)
}

/// The text of `tokenizer.json` and of `tokenizer_config.json` for a pack:
/// the files in its tail, else those of [`pack_tokenizer_dir`].
fn pack_tokenizer_texts(path: &Path) -> Result<(String, Option<String>)> {
    let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
    let dir = pack_tokenizer_dir(path);
    let text = |name: &str| -> Result<Option<String>> {
        if let Some(b) = pack
            .blob(name)
            .map_err(|e| unmet(format!("{}: {e}", path.display())))?
        {
            return String::from_utf8(b.to_vec())
                .map(Some)
                .map_err(|e| unmet(format!("{}: {name}: {e}", path.display())));
        }
        let file = dir.join(name);
        file.is_file().then(|| read_text(&file)).transpose()
    };
    let json = text("tokenizer.json")?.ok_or_else(|| {
        unmet(format!(
            "{} holds no tokenizer.json and {} has none: copy tokenizer-compat/tokenizer.json of the model repository there",
            path.display(),
            dir.display()
        ))
    })?;
    Ok((json, text("tokenizer_config.json")?))
}

pub(crate) fn load_config(input: &Qwen4Input) -> Result<Qwen4Config> {
    let (origin, text) = match input {
        Qwen4Input::Dir(dir) => {
            let path = dir.join("config.json");
            let text = read_text(&path)?;
            (path, text)
        }
        Qwen4Input::Pack(path) => {
            let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
            let bytes = pack
                .blob("config.json")
                .map_err(|e| unmet(format!("{}: {e}", path.display())))?
                .ok_or_else(|| unmet(format!("{} holds no config.json", path.display())))?;
            let text = String::from_utf8(bytes.to_vec())
                .map_err(|e| unmet(format!("{}: config.json: {e}", path.display())))?;
            (path.clone(), text)
        }
    };
    Qwen4Config::from_json(&text).map_err(|e| unmet(format!("{}: {e}", origin.display())))
}

/// What the selected GPU may hold, and whether it shares the memory of the
/// CPU. The pool of a run is sized from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GpuMemory {
    /// Bytes the GPU may hold.
    pub(crate) bytes: u64,
    /// The GPU uses the memory of the CPU: Apple silicon, or an integrated
    /// GPU such as the ones of Intel and AMD processors.
    pub(crate) shared: bool,
    /// Whether the size is a guess, because wgpu cannot read the memory of
    /// this card and neither `--vram-mib` nor `nvidia-smi` gave it.
    pub(crate) assumed: bool,
}

/// The GPU memory the way `ferrotensor plan` reads it: `--vram-mib`, the
/// system RAM of a GPU that shares it, `nvidia-smi` for an NVIDIA card,
/// or else an assumed default.
fn gpu_memory(
    vram_mib: Option<u64>,
    adapter: Option<&AdapterReport>,
    total_ram_mib: std::result::Result<u64, String>,
    nvidia_smi_mib: impl FnOnce() -> std::result::Result<u64, String>,
) -> GpuMemory {
    let budget = crate::plan::budget(
        &BudgetArgs {
            memory_mib: None,
            vram_mib,
        },
        adapter,
        total_ram_mib,
        nvidia_smi_mib,
    );
    GpuMemory {
        bytes: budget.mib * MIB,
        shared: adapter.is_some_and(crate::plan::shares_system_memory),
        assumed: budget.source == BudgetSource::Assumed,
    }
}

/// The memory of the selected adapter.
pub(crate) fn selected_gpu_memory(flags: &Qwen4RunArgs) -> GpuMemory {
    let adapter = ferrotensor_backend::adapters::list_adapters()
        .into_iter()
        .find(|a| a.selected);
    gpu_memory(
        flags.vram_mib,
        adapter.as_ref(),
        crate::plan::total_ram_mib(),
        crate::plan::nvidia_smi_total_mib,
    )
}

/// Reads the machine now and sets what the GPU may hold, and whether it
/// shares the memory, from `gpu`.
fn read_probe(gpu: GpuMemory) -> Option<admission::MemoryProbe> {
    let probe = admission::probe(Some(gpu.bytes))?;
    Some(admission::MemoryProbe {
        unified: gpu.shared,
        gpu_budget: Some(gpu.bytes),
        ..probe
    })
}

/// Prompt tokens per chunk without `--prefill-chunk` when routed experts
/// stream through a partial slot pool.
// On an Apple M2 Air (8 GB) a chunk of 16 ran a 274-token prompt of
// Qwen4-35B-A3B in 31.1 s against 54.8 s token by token, and a 1,008-token
// prompt in 181.8 s against 214.4 s. A chunk of 32 read fewer bytes than that
// and still took longer before the few-row 4-bit kernel (68.8 s against
// 50.3 s).
const DEFAULT_PREFILL_CHUNK: usize = 16;

/// Prompt tokens per chunk without `--prefill-chunk` when every routed expert
/// already sits resident in GPU memory (matching `serve`'s prompt chunk).
const RESIDENT_PREFILL_CHUNK: usize = 1024;

/// Tokens between two looks at the swap and the memory pressure.
pub(crate) const GOVERN_EVERY: usize = 8;

/// The longest the run goes without a look while tokens come slower than
/// that: a shrink should not wait for eight slow tokens.
const GOVERN_SECONDS: Duration = Duration::from_secs(1);

/// Expert slots of the draft head of `--speculate mtp`: the experts of one token.
const MTP_SLOTS: usize = 8;

/// The value of `--expert-slots`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotsArg {
    /// The memory of the machine sizes the pool, while the model runs too.
    Auto,
    /// This many slots per layer from start to end.
    Fixed(usize),
}

impl std::str::FromStr for SlotsArg {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, String> {
        if text == "auto" {
            return Ok(Self::Auto);
        }
        text.parse()
            .map(Self::Fixed)
            .map_err(|_| format!("`{text}` is neither `auto` nor a number of slots"))
    }
}

/// The slots a run starts with, and the governor that watches the machine
/// while it runs. There is no governor when `--expert-slots` fixed the pool.
pub(crate) struct Sizing {
    /// Slots per layer; 0 means every expert is resident.
    pub(crate) slots: usize,
    pub(crate) governor: Option<Governor>,
    /// What the GPU may hold, read once for the later probes; `None` when
    /// `--expert-slots N` fixed the pool.
    pub(crate) gpu: Option<GpuMemory>,
}

/// Bytes `--hyper-q4` takes off the dense core of `pack`: the low-rank
/// matrices of the hyper-connections go from 16 bits a value to 4.5 (a
/// 4-bit code, and an f16 scale and minimum per 64 values).
pub(crate) fn hyper_q4_saving(pack: &Q4Pack) -> u64 {
    pack.tensor_names()
        .filter(|name| {
            name.ends_with("input_mix_weight_down.weight")
                || name.ends_with("input_mix_weight_up.weight")
        })
        .filter_map(|name| pack.tensor(name))
        .filter(|tensor| tensor.encoding == Encoding::F16)
        .map(|tensor| tensor.bytes / 32 * 23)
        .sum()
}

/// What the KV cache of a run of `positions` tokens costs on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvCost {
    /// Full-attention layers, the only ones that keep a cache.
    pub(crate) layers: usize,
    /// Keys and values of those layers, f16.
    pub(crate) kv_bytes: u64,
    /// The key cache and the scratch of the sparse indexer, which exists only
    /// when `positions` pass the dense limit.
    pub(crate) indexer_bytes: u64,
}

impl KvCost {
    /// Both parts together.
    pub(crate) fn total(&self) -> u64 {
        self.kv_bytes + self.indexer_bytes
    }
}

/// The GPU memory of the KV cache of `positions` tokens: per full-attention
/// layer `kv_heads * head_dim` f16 values for the key and for the value of
/// each position, plus the indexer's tensors when it is loaded (f32 group
/// keys and scores, the raw keys of one group, the queries and the list of
/// kept positions).
pub(crate) fn kv_cost(config: &Qwen4Config, positions: usize) -> KvCost {
    let layers = config
        .layer_kinds
        .iter()
        .filter(|kind| **kind == Qwen4LayerKind::Attention)
        .count();
    let per_layer = (positions * config.kv_heads * config.head_dim * 2 * 2) as u64;
    let ix = config.indexer;
    let indexer_layer = if positions > config.dense_tokens() {
        let groups = positions.div_ceil(ix.group);
        let kept = (ix.budget / ix.group + 1) * ix.group - 1;
        ((groups * (ix.head_dim + 1) + ix.group * ix.head_dim + ix.heads * ix.head_dim + kept) * 4)
            as u64
    } else {
        0
    };
    KvCost {
        layers,
        kv_bytes: layers as u64 * per_layer,
        indexer_bytes: layers as u64 * indexer_layer,
    }
}

/// Expert slots per layer: the number of `--expert-slots`, or for `auto`
/// what the memory of the machine allows now, from the memory that is free,
/// inactive, purgeable or speculative, with a governor that grows and
/// shrinks the pool while the model runs. Swap that other programs hold
/// does not refuse the run, and free memory that is short of the smallest
/// pool does not either, as long as the machine itself can hold it.
pub(crate) fn choose_slots(
    flags: &Qwen4RunArgs,
    input: &Qwen4Input,
    config: &Qwen4Config,
    positions: usize,
    sidecar: Option<&Path>,
) -> Result<Sizing> {
    let machine = match flags.expert_slots {
        SlotsArg::Auto => {
            let gpu = selected_gpu_memory(flags);
            read_probe(gpu).map(|probe| (probe, gpu))
        }
        SlotsArg::Fixed(_) => None,
    };
    size_pool(
        flags.expert_slots,
        input,
        config,
        positions,
        flags.hyper_q4,
        sidecar,
        machine,
    )
}

/// Returns `(dense_bytes, entry_bytes, embed_bytes)` for a Q4Pack checkpoint.
pub(crate) fn pack_weight_sizes(
    path: &Path,
    config: &Qwen4Config,
    hyper_q4: bool,
    sidecar: Option<&Path>,
) -> Result<(u64, u64, u64)> {
    let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
    let entry = match pack.geometry().encoding {
        Encoding::Q4 { .. } => pack.geometry().entry_bytes as u64,
        _ => (3 * config.moe_inter * config.hidden * 2) as u64,
    };
    let saved = if hyper_q4 { hyper_q4_saving(&pack) } else { 0 };
    let added = match sidecar {
        Some(file) => {
            sidecar_extra_bytes(&Q8Sidecar::open(file).map_err(|e| unmet(e.to_string()))?)
        }
        None => 0,
    };
    let embed = pack
        .tensor("model.embed_tokens.weight")
        .map_or(0, |t| t.bytes);
    Ok((
        pack.resident_bytes()
            .saturating_add(added)
            .saturating_sub(saved),
        entry,
        embed,
    ))
}

/// Opens a Qwen4 weight source (directory or pack), wrapping an optional Q8 sidecar.
pub(crate) fn open_source(
    input: &Qwen4Input,
    sidecar: Option<&Path>,
) -> Result<Arc<dyn Qwen4Source>> {
    let source: Arc<dyn Qwen4Source> = match input {
        Qwen4Input::Dir(dir) => Arc::new(DirSource::open(dir)?),
        Qwen4Input::Pack(path) => Arc::new(PackSource::open(path)?),
    };
    match sidecar {
        Some(path) => {
            let with = SidecarSource::open(source, path).map_err(|e| unmet(e.to_string()))?;
            eprintln!(
                "q8 sidecar: {} ({} matrices at 8 bits, {} MiB)",
                path.display(),
                with.tensors(),
                with.bytes() >> 20
            );
            Ok(Arc::new(with))
        }
        None => Ok(source),
    }
}

/// [`choose_slots`] for a machine that was read already: its state, and
/// what its GPU may hold. `None` when the machine could not be read.
fn size_pool(
    expert_slots: SlotsArg,
    input: &Qwen4Input,
    config: &Qwen4Config,
    positions: usize,
    hyper_q4: bool,
    sidecar: Option<&Path>,
    machine: Option<(admission::MemoryProbe, GpuMemory)>,
) -> Result<Sizing> {
    if let SlotsArg::Fixed(slots) = expert_slots {
        if slots < config.top_k || slots > config.experts {
            return Err(unmet(format!(
                "--expert-slots {slots} is outside {}..={}: a token needs {} experts in one layer and a layer has {}",
                config.top_k, config.experts, config.top_k, config.experts
            )));
        }
        return Ok(Sizing {
            slots,
            governor: None,
            gpu: None,
        });
    }
    // Slots 0 would keep every expert resident, which runs a large model
    // out of memory: without a reading of the machine the pool is the
    // caller's to size.
    let Some((probe, gpu)) = machine else {
        return Err(unmet(
            "cannot read the memory of this machine, so `--expert-slots auto` cannot size the pool: pass `--expert-slots N`",
        ));
    };
    let kv_bytes = kv_cost(config, positions).total();
    // A slot holds the 4-bit entry of a pack as it is; a checkpoint
    // directory's experts are f16 in the slots.
    let (dense_bytes, entry_bytes) = match input {
        Qwen4Input::Pack(path) => {
            let (dense, entry, _) = pack_weight_sizes(path, config, hyper_q4, sidecar)?;
            (dense, entry)
        }
        Qwen4Input::Dir(_) => (0, (3 * config.moe_inter * config.hidden * 2) as u64),
    };
    let demand = Demand {
        dense_bytes,
        entry_bytes,
        layers: config.layers,
        experts: config.experts,
        top_k: config.top_k,
        overhead_bytes: RUN_OVERHEAD_BYTES + kv_bytes,
    };
    let policy = Policy::default();
    let plan = admission::plan_elastic(&probe, &demand, &policy).map_err(|e| {
        unmet(if gpu.assumed {
            format!(
                "{e}; the GPU memory is assumed to be {} MiB, not measured: pass --vram-mib",
                gpu.bytes / MIB
            )
        } else {
            e.to_string()
        })
    })?;
    let start = plan.start.slots_per_layer;
    if plan.squeezed {
        eprintln!(
            "memory: {} MiB are free and the smallest pool of {start} experts per layer needs {} MiB: starting with it, other programs give memory up",
            plan.start.budget_bytes / MIB,
            plan.start.total_bytes.div_ceil(MIB),
        );
    } else {
        eprintln!(
            "memory: starting with {start} of {} experts per layer, {} MiB planned of {} MiB free",
            config.experts,
            plan.start.total_bytes / MIB,
            plan.start.budget_bytes / MIB,
        );
    }
    eprintln!(
        "memory: swap in use at the start is {} MiB; the pool grows to at most {} experts per layer while the machine is calm (normal pressure, or a warning with flat swap) and shrinks when swap rises or the pressure is critical",
        probe.swap_used / MIB,
        plan.ceiling,
    );
    Ok(Sizing {
        slots: start,
        governor: Some(Governor::elastic(&plan, &demand, &policy, &probe)),
        gpu: Some(gpu),
    })
}

/// Gives the pool of `model` the size `governor` advises for the machine in
/// `probe`, read `at` this long after the run began. Returns the new slots
/// per layer, or `None` when the pool stays.
pub(crate) fn govern(
    ctx: &WgpuContext,
    model: &mut Qwen4Model,
    governor: &mut Governor,
    probe: &admission::MemoryProbe,
    at: Duration,
) -> Result<Option<usize>> {
    let Some(slots) = governor.advise(probe, at) else {
        return Ok(None);
    };
    model.resize_expert_slots(ctx, slots)?;
    Ok(Some(slots))
}

/// Looks at the machine between tokens and gives the pool of the model the
/// size its governor advises.
pub(crate) struct Watcher {
    /// Absent when `--expert-slots N` fixed the pool.
    governor: Option<Governor>,
    gpu: Option<GpuMemory>,
    started: Instant,
    looked: Duration,
    /// Tokens since the last look.
    tokens: usize,
    /// The slots per layer of the pool in order, the size of the start first.
    sizes: Vec<usize>,
}

impl Watcher {
    fn new(governor: Option<Governor>, gpu: Option<GpuMemory>, slots: usize) -> Self {
        Self {
            governor,
            gpu,
            started: Instant::now(),
            looked: Duration::ZERO,
            tokens: 0,
            sizes: vec![slots],
        }
    }

    /// How often the pool changed its size.
    fn resizes(&self) -> usize {
        self.sizes.len() - 1
    }

    /// Looks at the machine now, resizes the pool when the governor says so
    /// and names the resize on stderr, on a line of its own when the reply
    /// is `mid_text`.
    pub(crate) fn look(
        &mut self,
        ctx: &WgpuContext,
        model: &mut Qwen4Model,
        mid_text: bool,
    ) -> Result<()> {
        let Some(governor) = self.governor.as_mut() else {
            return Ok(());
        };
        let at = self.started.elapsed();
        self.looked = at;
        self.tokens = 0;
        let Some(gpu) = self.gpu else {
            return Ok(());
        };
        let Some(probe) = read_probe(gpu) else {
            return Ok(());
        };
        let before = model.expert_slots();
        let began = Instant::now();
        let Some(slots) = govern(ctx, model, governor, &probe, at)? else {
            return Ok(());
        };
        self.sizes.push(slots);
        let pressure = match probe.pressure {
            admission::Pressure::Normal => "normal",
            admission::Pressure::Warn => "warn",
            admission::Pressure::Critical => "critical",
        };
        eprintln!(
            "{}memory: pressure {pressure}, swap {} MiB, {} MiB free: {before} -> {slots} experts per layer in {:.2} s",
            if mid_text { "\n" } else { "" },
            probe.swap_used / MIB,
            probe.available_ram / MIB,
            began.elapsed().as_secs_f64(),
        );
        Ok(())
    }

    /// Counts one token and looks when `GOVERN_EVERY` tokens or
    /// `GOVERN_SECONDS` have passed since the last look. No token is running,
    /// so no expert is being read or used while the pool changes.
    pub(crate) fn after_token(
        &mut self,
        ctx: &WgpuContext,
        model: &mut Qwen4Model,
        mid_text: bool,
    ) -> Result<()> {
        self.after_tokens(ctx, model, 1, mid_text)
    }

    /// Tokens since the last look, for rollback snapshots.
    pub(crate) fn tokens_since_look(&self) -> usize {
        self.tokens
    }

    /// Restores the token count since the last look after a chunked rollback.
    pub(crate) fn restore_tokens_since_look(&mut self, saved: usize) {
        self.tokens = saved;
    }

    /// As [`after_token`](Self::after_token) for the `count` tokens of a
    /// prompt chunk that has ended.
    pub(crate) fn after_tokens(
        &mut self,
        ctx: &WgpuContext,
        model: &mut Qwen4Model,
        count: usize,
        mid_text: bool,
    ) -> Result<()> {
        if self.governor.is_none() {
            return Ok(());
        }
        self.tokens += count;
        if self.tokens >= GOVERN_EVERY
            || self.started.elapsed().saturating_sub(self.looked) >= GOVERN_SECONDS
        {
            self.look(ctx, model, mid_text)?;
        }
        Ok(())
    }
}

/// Runs the prompt tokens `tokens` in chunks of `chunk` and returns the
/// logits after the last one. With `draft_head` the head takes in each chunk
/// too. The watcher looks at the machine between chunks, when no expert is
/// being read or used.
fn chunked_prompt(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    model: &mut Qwen4Model,
    watcher: &mut Watcher,
    tokens: &[u32],
    (chunk, draft_head): (usize, bool),
) -> Result<Vec<f32>> {
    if !draft_head {
        let saved_tokens = watcher.tokens_since_look();
        let logits = model.prefill_chunked_with(ctx, engine, tokens, chunk, |m, ev| match ev {
            ferrotensor_graph::qwen4::ChunkEvent::Ran(n) => {
                watcher
                    .after_tokens(ctx, m, n, false)
                    .map_err(|e| ferrotensor_graph::qwen4::Qwen4Error(e.to_string()))?;
                Ok(ferrotensor_graph::qwen4::ChunkStep::Continue)
            }
            ferrotensor_graph::qwen4::ChunkEvent::Rollback => {
                watcher.restore_tokens_since_look(saved_tokens);
                Ok(ferrotensor_graph::qwen4::ChunkStep::Continue)
            }
        })?;
        let grown = model.take_coop_overflows();
        if grown > 0 {
            crate::coop_overflowed(engine, grown);
        }
        return Ok(logits);
    }
    let mut logits = Vec::new();
    let mut rest = tokens;
    while !rest.is_empty() {
        let (part, after) = rest.split_at(chunk.min(rest.len()));
        if after.is_empty() {
            logits = model.prefill_chunked(ctx, engine, part, chunk)?;
        } else {
            model.advance_chunked(ctx, engine, part, chunk)?;
        }
        let grown = model.take_coop_overflows();
        if grown > 0 {
            crate::coop_overflowed(engine, grown);
        }
        // The token after each of the part; the last of the prompt has
        // none yet.
        let known = rest.len().min(part.len() + 1);
        model.mtp_fill(ctx, engine, &rest[1..known])?;
        watcher.after_tokens(ctx, model, part.len(), false)?;
        rest = after;
    }
    Ok(logits)
}

/// FNV-1a 64 of the size, the first MiB and the last MiB of the pack at
/// `path`: it names a pack file in the trace header without reading all of
/// it. A pack with another weight in the middle keeps its hash; the header
/// says what the hash covers.
fn pack_hash(path: &Path) -> Result<String> {
    use ferrotensor_graph::qwen4::{fnv1a, FNV_OFFSET};
    let io = |e: std::io::Error| unmet(format!("{}: {e}", path.display()));
    let mut file = File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    let mut hash = fnv1a(FNV_OFFSET, &len.to_le_bytes());
    let mut buf = vec![0u8; MIB as usize];
    for start in [0, len.saturating_sub(MIB)] {
        file.seek(SeekFrom::Start(start)).map_err(io)?;
        let n = file.read(&mut buf).map_err(io)?;
        hash = fnv1a(hash, &buf[..n]);
    }
    Ok(format!("fnv1a64:{hash:016x}"))
}

/// FNV-1a 64 of the text of a file or blob, as `fnv1a64:...`.
fn text_hash(text: &str) -> String {
    use ferrotensor_graph::qwen4::{fnv1a, FNV_OFFSET};
    format!("fnv1a64:{:016x}", fnv1a(FNV_OFFSET, text.as_bytes()))
}

/// The header of a trace file, as JSON text.
fn trace_header(
    input: &Qwen4Input,
    config: &Qwen4Config,
    options: &Qwen4Options,
    layout: &Layout,
    device: &str,
    taps: bool,
) -> Result<String> {
    let (kind, path, pack) = match input {
        Qwen4Input::Dir(dir) => ("checkpoint directory", dir, None),
        Qwen4Input::Pack(path) => ("FerroPack", path, Some(pack_hash(path)?)),
    };
    let config_text = match input {
        Qwen4Input::Dir(dir) => read_text(&dir.join("config.json"))?,
        Qwen4Input::Pack(path) => {
            let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
            let bytes = pack
                .blob("config.json")
                .map_err(|e| unmet(e.to_string()))?
                .unwrap_or_default();
            String::from_utf8_lossy(bytes).into_owned()
        }
    };
    let tokenizer_text = match input {
        Qwen4Input::Dir(dir) => {
            let compat = dir.join("tokenizer-compat").join("tokenizer.json");
            read_text(&if compat.is_file() {
                compat
            } else {
                dir.join("tokenizer.json")
            })?
        }
        Qwen4Input::Pack(path) => pack_tokenizer_texts(path)?.0,
    };
    Ok(serde_json::to_string(&serde_json::json!({
        "format": "ferrotensor runtime trace, version 1",
        "ferrotensor": env!("CARGO_PKG_VERSION"),
        "commit": env!("FERROTENSOR_COMMIT"),
        "model": {
            "kind": kind,
            "path": path.display().to_string(),
            "pack_hash": pack,
            "pack_hash_covers": "file size, first MiB and last MiB",
            "config_hash": text_hash(&config_text),
        },
        "tokenizer": {"hash": text_hash(&tokenizer_text), "vocab": config.vocab, "eos": config.eos},
        "device": device,
        "config": {
            "layers": config.layers,
            "hidden": config.hidden,
            "hc_streams": config.hc_streams,
            "experts": config.experts,
            "top_k": config.top_k,
            "moe_inter": config.moe_inter,
            "vocab": config.vocab,
        },
        "run": {
            "f16_weights": options.f16_weights,
            "positions": options.positions,
            "expert_slots": options.expert_slots,
            "q4_experts": options.q4_experts,
            "read_ahead": format!("{:?}", options.read_ahead).to_lowercase(),
            "read_threads": options.read_threads,
            "skip_experts": options.skip_experts,
            "experts_per_token": options.experts_per_token.unwrap_or(config.top_k),
            "layer_taps": taps,
        },
        "records": {
            "record_bytes": layout.record_bytes,
            "expert_id_bytes": layout.id_width,
            "token_kind": 1,
            "layer_kind": 2,
            "sample_kind": 3,
            "prefetch": if options.read_ahead == ReadAheadMode::Predict { "next-layer router on this layer's input" } else { "none" },
            "draft": "none",
        },
    }))?)
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// The files of `--dump-layers`: one per layer, written as the prompt runs.
struct LayerDump {
    dir: PathBuf,
    files: Vec<BufWriter<File>>,
}

impl LayerDump {
    fn create(dir: &Path, layers: usize) -> Result<Self> {
        let io = |e: std::io::Error| unmet(format!("{}: {e}", dir.display()));
        std::fs::create_dir_all(dir).map_err(io)?;
        let files = (0..layers)
            .map(|l| File::create(dir.join(format!("layer_{l:02}.f32"))).map(BufWriter::new))
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(io)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            files,
        })
    }

    fn write(&mut self, layer: usize, values: &[f32]) -> std::io::Result<()> {
        let Some(file) = self.files.get_mut(layer) else {
            return Ok(());
        };
        for v in values {
            file.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// Flushes the layer files and writes `logits_last.f32` and the manifest.
    fn finish(mut self, manifest: &serde_json::Value, logits: &[f32]) -> Result<()> {
        let io = |e: std::io::Error| unmet(format!("{}: {e}", self.dir.display()));
        for file in &mut self.files {
            file.flush().map_err(io)?;
        }
        let mut last = BufWriter::new(File::create(self.dir.join("logits_last.f32")).map_err(io)?);
        for v in logits {
            last.write_all(&v.to_le_bytes()).map_err(io)?;
        }
        last.flush().map_err(io)?;
        std::fs::write(
            self.dir.join("manifest.json"),
            serde_json::to_string_pretty(manifest)?,
        )
        .map_err(io)?;
        Ok(())
    }
}

/// The taps on the layers of a step: the per-layer records of `--trace` and
/// the files of `--dump-layers`. Without either, a step is a plain step.
struct Taps {
    /// Receives layer records; set with `--trace`.
    trace: Option<Arc<Trace>>,
    dump: Option<LayerDump>,
    prev_gpu: Duration,
    prev_untimed: u64,
}

impl Taps {
    /// Runs one token; `prefill` is whether it is a prompt token (the dump
    /// takes those only). Without `head` a plain step returns no logits.
    fn step(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        model: &mut Qwen4Model,
        token: u32,
        prefill: bool,
        head: bool,
    ) -> Result<Vec<f32>> {
        let tapping = self.trace.is_some();
        let dumping = prefill && self.dump.is_some();
        if !tapping && !dumping {
            if head {
                return Ok(model.step(ctx, engine, token)?);
            }
            model.advance(ctx, engine, token)?;
            return Ok(Vec::new());
        }
        if tapping {
            ctx.synchronize();
            self.prev_gpu = ctx.kernel_times().total();
            self.prev_untimed = ctx.untimed_dispatches();
        }
        let pos = u32::try_from(model.position()).unwrap_or(u32::MAX);
        let mut failed: Option<String> = None;
        let logits = model.step_probe(ctx, engine, token, &mut |layer, x| {
            if failed.is_some() {
                return;
            }
            if tapping {
                // The layer's kernels must have finished before their times
                // are read.
                ctx.synchronize();
            }
            let values = match pollster::block_on(x.to_vec(ctx)) {
                Ok(values) => values,
                Err(e) => {
                    failed = Some(format!("cannot read the streams after layer {layer}: {e}"));
                    return;
                }
            };
            if let Some(trace) = &self.trace {
                let total = ctx.kernel_times().total();
                let untimed = ctx.untimed_dispatches();
                let (checksum, l2, max_abs) = tensor_stats(&values);
                trace.layer(&LayerEvent {
                    pos,
                    layer: u16::try_from(layer).unwrap_or(u16::MAX),
                    gpu_ns: nanos(total.saturating_sub(self.prev_gpu)),
                    checksum,
                    l2,
                    max_abs,
                    untimed: u32::try_from(untimed.saturating_sub(self.prev_untimed))
                        .unwrap_or(u32::MAX),
                });
                self.prev_gpu = total;
                self.prev_untimed = untimed;
            }
            if dumping {
                if let Some(dump) = self.dump.as_mut() {
                    if let Err(e) = dump.write(layer, &values) {
                        failed = Some(format!("cannot write the dump of layer {layer}: {e}"));
                    }
                }
            }
        })?;
        match failed {
            Some(message) => Err(message.into()),
            None => Ok(logits),
        }
    }
}

/// The flags of `generate` and `chat` that size and feed a Qwen4 run.
#[derive(clap::Args, Debug, Clone)]
pub(crate) struct Qwen4RunArgs {
    /// `generate` and `chat` with a Qwen4 mixture-of-experts model from a
    /// 4-bit pack only: write replies several times faster and less exactly.
    /// A layer runs without the experts that are not in memory: up to 8 of
    /// them are read while the next layer runs and added late, and those that
    /// the router gave little weight are left out. A pass of the model takes up to 4 tokens, with
    /// guesses from the conversation and from the draft head of the model.
    /// The prompt runs with all its experts. Sets --hyper-q4 and
    /// --no-q8-sidecar and, where you give no value of your own,
    /// --expert-slots 32, --read-ahead layer, --prefill-chunk 256 and
    /// --temperature 0. On macOS 15 and newer the model stays in memory while
    /// it writes. `chat` replies with up to half of --context.
    #[arg(
        long,
        conflicts_with_all = ["q8_sidecar", "skip_experts", "experts_per_token"]
    )]
    pub(crate) fast: bool,
    /// With --fast: a missing expert is read when it has at least this share
    /// of the routing weight of its layer, in a pass of one token. A pass of
    /// several tokens adds up the squares of its shares. Lower is closer to the exact model
    /// and slower; 0 reads up to 8 for a layer.
    #[arg(
        long,
        default_value_t = qwen4_fast::FLOOR,
        value_name = "SHARE",
        value_parser = parse_share,
        requires = "fast"
    )]
    pub(crate) fast_floor: f32,
    /// Qwen4 mixture-of-experts models only: routed experts kept on the GPU
    /// per layer. `auto` starts with what the memory of the machine has
    /// free, adds slots while the machine is calm (normal pressure with memory
    /// left over, or a warning with flat swap), and gives them back when swap
    /// rises or the pressure is critical. A machine that cannot hold the
    /// smallest pool, or whose memory the program cannot read (Windows),
    /// refuses the run (exit code 2). A number keeps that many slots from
    /// start to end.
    #[arg(long, value_name = "auto|N", default_value = "auto")]
    pub(crate) expert_slots: SlotsArg,
    /// Qwen4 mixture-of-experts models only: the memory of the GPU in MiB,
    /// for `--expert-slots auto` on a card with its own memory that
    /// `nvidia-smi` cannot read (wgpu does not report it). The pool takes at
    /// most seven eighths of it. As for `ferrotensor plan`, an integrated GPU
    /// uses 60% of the system RAM and an NVIDIA card its `nvidia-smi` total.
    #[arg(long, value_name = "MIB")]
    pub(crate) vram_mib: Option<u64>,
    /// Qwen4 mixture-of-experts models only: the longest sequence of the run,
    /// in tokens (the prompt and the reply, or the whole conversation of
    /// `chat` and `serve`). The KV cache is sized from it and its cost is
    /// printed at the start: 20 KiB per token for the 10 full-attention
    /// layers of Qwen4-35B-A3B, 1.3 KiB more per token past 2,051 tokens for
    /// the keys of the sparse indexer, which scores the groups of 4 tokens
    /// and keeps the best 512 for each new token.
    #[arg(long, value_name = "TOKENS", default_value_t = 8192)]
    pub(crate) context: usize,
    /// Qwen4 mixture-of-experts models from a 4-bit pack only: how the
    /// experts that miss a slot are read. `off` (the default) reads them one
    /// at a time; `layer` reads all misses of a layer at once on reader
    /// threads, around the page cache on macOS; `predict` also guesses the
    /// next layer's experts from this layer's input and reads them while this
    /// layer computes. Routing stays exact in all three.
    #[arg(long, value_enum, value_name = "MODE")]
    pub(crate) read_ahead: Option<crate::ReadAheadArg>,
    /// Reader threads of --read-ahead layer and predict (4 gave the most
    /// SSD throughput on an M2 Air; 8 added latency).
    #[arg(long, default_value_t = 4, value_name = "N")]
    pub(crate) read_threads: usize,
    /// Qwen4 mixture-of-experts models only: hold the low-rank matrices of
    /// the hyper-connections (f16 in the pack, 655 MiB on the GPU) as 4 bits,
    /// quantized at load. Saves about 490 MiB of GPU memory; the logits move
    /// slightly.
    #[arg(long)]
    pub(crate) hyper_q4: bool,
    /// Qwen4 mixture-of-experts models only: dynamic expert skipping. After
    /// the router's top-8, a token drops every routed expert whose weight is
    /// below BETA times its largest weight and rescales the others to the
    /// same sum. A dropped expert is not read from the SSD and not run, so a
    /// token moves fewer bytes; the output changes. 0 keeps all experts.
    #[arg(long, default_value_t = 0.0, value_name = "BETA")]
    pub(crate) skip_experts: f32,
    /// Qwen4 mixture-of-experts models only: routed experts per token and
    /// layer, 1 to the model's top-k (8). The router keeps its K largest
    /// weights and rescales them to sum to 1; the other experts are not read
    /// and not run, so a token moves fewer bytes and the output changes.
    /// Default: all 8. With `--skip-experts` the skipping applies to these K.
    #[arg(long, value_name = "K")]
    pub(crate) experts_per_token: Option<usize>,
    /// Qwen4 models from a 4-bit pack only: the 8-bit sidecar of the pack,
    /// written by `ferrotensor pack --q8-sidecar`. Its matrices (the Gated
    /// DeltaNet projections of layers 20 to 38, the attention projections
    /// and the shared experts) replace the 4-bit ones of the pack. Default:
    /// the file `PACK.q8` when it exists.
    #[arg(long, value_name = "FILE", conflicts_with = "no_q8_sidecar")]
    pub(crate) q8_sidecar: Option<PathBuf>,
    /// Run the pack as it is, also when its `PACK.q8` file exists.
    #[arg(long)]
    pub(crate) no_q8_sidecar: bool,
    /// Qwen4 models only (experimental): prompt tokens that go through a
    /// layer together. Above 1, the experts of a layer are read once for all
    /// tokens of the chunk that pick them, so a prompt moves fewer bytes; the
    /// sums are taken in another order, so the logits move in their last
    /// bits, and a router choice that was a near-tie can go the other way.
    /// The default is 1024 when all routed experts fit in GPU memory and 16
    /// otherwise; 1 runs the prompt token by token, as do `--speculate mtp`,
    /// `--trace` and `--dump-layers`.
    #[arg(long, value_name = "N")]
    pub(crate) prefill_chunk: Option<usize>,
}

impl Qwen4RunArgs {
    pub(crate) fn read_ahead(&self) -> crate::ReadAheadArg {
        self.read_ahead.unwrap_or(crate::ReadAheadArg::Off)
    }

    pub(crate) fn prefill_chunk(&self) -> usize {
        self.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK)
    }

    /// Prompt chunk size for a loaded model: explicit `--prefill-chunk` (or
    /// `--fast`), else [`RESIDENT_PREFILL_CHUNK`] when all routed experts fit
    /// in GPU slots, else [`DEFAULT_PREFILL_CHUNK`].
    pub(crate) fn effective_prefill_chunk(
        &self,
        expert_slots: usize,
        total_experts: usize,
    ) -> usize {
        self.prefill_chunk
            .unwrap_or(if total_experts > 0 && expert_slots >= total_experts {
                RESIDENT_PREFILL_CHUNK
            } else {
                DEFAULT_PREFILL_CHUNK
            })
    }
}

/// A number from 0 to 1.
fn parse_share(text: &str) -> std::result::Result<f32, String> {
    match text.parse() {
        Ok(share) if (0.0..=1.0).contains(&share) => Ok(share),
        _ => Err("give a number from 0 to 1".to_owned()),
    }
}

/// The 8-bit sidecar a run uses: the file of `--q8-sidecar`, or for a pack
/// the file next to it with the suffix `.q8` when there is one.
pub(crate) fn sidecar_path(input: &Qwen4Input, flags: &Qwen4RunArgs) -> Option<PathBuf> {
    if flags.no_q8_sidecar {
        return None;
    }
    if let Some(path) = &flags.q8_sidecar {
        return Some(path.clone());
    }
    let Qwen4Input::Pack(pack) = input else {
        return None;
    };
    let mut name = pack.as_os_str().to_owned();
    name.push(ferrotensor_loader::q8side::SUFFIX);
    let path = PathBuf::from(name);
    path.is_file().then_some(path)
}

/// Bytes the dense core grows by with `sidecar`: its matrices at 8.5 bits a
/// weight in place of 4.5. A shared expert is held as f16, because the
/// expert kernel reads 4-bit and f16 slots only.
pub(crate) fn sidecar_extra_bytes(sidecar: &Q8Sidecar) -> u64 {
    sidecar
        .tensor_names()
        .filter_map(|name| {
            let (rows, cols) = sidecar.shape(name)?;
            let weights = (rows * cols) as u64;
            let held = if name.contains(".shared_expert.") {
                weights * 2
            } else {
                ferrotensor_loader::q8side::matrix_bytes(rows, cols)? as u64
            };
            Some(held.saturating_sub(weights * 9 / 16))
        })
        .sum()
}

/// These models open the GPU that `ferrotensor info` marks and no other.
///
/// # Errors
/// When `--gpu` names one.
pub(crate) fn refuse_gpu_number(args: &crate::ModelArgs) -> Result<()> {
    if args.gpu.is_empty() {
        return Ok(());
    }
    Err(unmet("--gpu is not supported for qwen4_moe models yet"))
}

/// What `build_run` hands back: the device, the built model and the pieces
/// that watch it.
pub(crate) struct Run {
    pub(crate) ctx: Arc<WgpuContext>,
    pub(crate) engine: ComputeEngine,
    pub(crate) model: Qwen4Model,
    /// Resizes the pool between tokens when the memory of the machine, not
    /// a number of `--expert-slots`, sizes it.
    pub(crate) watcher: Watcher,
    pub(crate) trace: Arc<Trace>,
    /// Bytes of one expert in a 4-bit pack; 0 for a checkpoint directory.
    pub(crate) entry_bytes: u64,
}

/// Sizes the expert pool, opens the device and the trace, and builds the
/// model for a sequence of up to `positions` tokens; `generate` and `chat`
/// both start here.
pub(crate) async fn build_run(
    input: &Qwen4Input,
    config: &Qwen4Config,
    positions: usize,
    flags: &Qwen4RunArgs,
    f16_weights: bool,
    trace_file: Option<&Path>,
    profile: bool,
) -> Result<Run> {
    if flags.fast {
        qwen4_fast::check(flags, input, config)?;
    }
    let sidecar = sidecar_path(input, flags);
    if sidecar.is_some() && matches!(input, Qwen4Input::Dir(_)) {
        return Err(unmet(
            "--q8-sidecar goes with a 4-bit pack; a checkpoint directory has its weights in full",
        ));
    }
    let Sizing {
        slots: expert_slots,
        governor,
        gpu,
    } = choose_slots(flags, input, config, positions, sidecar.as_deref())?;
    let ctx = Arc::new(
        WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            crate::profile_report::kernel_timing(trace_file.is_some() || profile),
        )
        .await?,
    );
    if flags.fast {
        qwen4_fast::hold_machine(&ctx);
    }
    // While the model loads, so that the first weights are not compressed
    // while the last ones are read.
    let _loading = ctx.hold_pins();
    let engine = ComputeEngine::new(&ctx);
    eprintln!("device: {}", ctx.adapter_info());
    let kv = kv_cost(config, positions);
    let mib = |bytes: u64| bytes as f64 / MIB as f64;
    eprintln!(
        "context: {positions} tokens, KV cache {:.1} MiB on the GPU ({} full-attention layers{})",
        mib(kv.total()),
        kv.layers,
        if kv.indexer_bytes > 0 {
            format!(
                ", {:.1} MiB of it for the sparse indexer",
                mib(kv.indexer_bytes)
            )
        } else {
            ", dense attention: no indexer".to_string()
        }
    );
    let source = open_source(input, sidecar.as_deref())?;
    let options = Qwen4Options {
        f16_weights,
        positions,
        expert_slots,
        q4_experts: true,
        read_ahead: match flags.read_ahead() {
            crate::ReadAheadArg::Off => ReadAheadMode::Off,
            crate::ReadAheadArg::Layer => ReadAheadMode::Layer,
            crate::ReadAheadArg::Predict => ReadAheadMode::Predict,
        },
        read_threads: flags.read_threads,
        q4_hyper: flags.hyper_q4,
        skip_experts: flags.skip_experts,
        experts_per_token: flags.experts_per_token,
        resident: flags.resident(),
        ..Qwen4Options::default()
    };
    let layout = Layout::new(config.layers, config.top_k, config.experts);
    let header = trace_header(
        input,
        config,
        &options,
        &layout,
        &ctx.adapter_info(),
        trace_file.is_some(),
    )?;
    let sink: Box<dyn Write + Send> = match trace_file {
        Some(path) => {
            Box::new(BufWriter::new(File::create(path).map_err(|e| {
                unmet(format!("cannot create {}: {e}", path.display()))
            })?))
        }
        None => Box::new(std::io::sink()),
    };
    let trace = Arc::new(Trace::start(
        TraceConfig {
            header_json: header,
            layout,
            ring_records: 4096,
            sample_every: Duration::from_secs(1),
        },
        sink,
        system_sampler(),
    )?);
    let entry_bytes = source.raw_experts().map_or(0, |raw| raw.entry_bytes as u64);
    if options.read_ahead != ReadAheadMode::Off && entry_bytes == 0 {
        return Err(unmet(
            "--read-ahead needs a 4-bit pack: this model holds its experts in safetensors",
        ));
    }
    if options.read_threads == 0 {
        return Err(unmet("--read-threads must be at least 1"));
    }
    if let Some(k) = flags.experts_per_token {
        if k == 0 || k > config.top_k {
            return Err(unmet(format!(
                "--experts-per-token {k} is outside 1..={}",
                config.top_k
            )));
        }
    }
    if !(0.0..1.0).contains(&flags.skip_experts) {
        return Err(unmet(format!(
            "--skip-experts {} is outside 0 <= BETA < 1",
            flags.skip_experts
        )));
    }
    if flags.prefill_chunk() == 0 {
        return Err(unmet("--prefill-chunk must be at least 1"));
    }
    let mut model = Qwen4Model::build(&ctx, config.clone(), source, options)?;
    qwen4_fast::report_pins(&ctx);
    // The records of a trace are steps of one token.
    model.set_trace((!flags.fast).then(|| trace.clone()));
    let watcher = Watcher::new(governor, gpu, model.expert_slots());
    Ok(Run {
        ctx,
        engine,
        model,
        watcher,
        trace,
        entry_bytes,
    })
}

/// Rejects `ModelArgs` flags that `qwen4_moe` runs ignore.
pub(crate) fn reject_unsupported_model_only(model: &crate::ModelArgs) -> Result<()> {
    if model.device == crate::Device::Cpu {
        return Err(unmet("--device cpu is not supported for qwen4_moe models"));
    }
    if model.q8_weights {
        return Err(unmet("--q8-weights is not supported for qwen4_moe models"));
    }
    if model.q4_weights {
        return Err(unmet("--q4-weights is not supported for qwen4_moe models"));
    }
    Ok(())
}

/// Rejects `ModelArgs` and `KvCacheArgs` flags that `qwen4_moe` runs ignore.
pub(crate) fn reject_unsupported_model_flags(
    model: &crate::ModelArgs,
    kv_cache: &crate::KvCacheArgs,
) -> Result<()> {
    reject_unsupported_model_only(model)?;
    if kv_cache.f32_kv_cache {
        return Err(unmet(
            "--f32-kv-cache is not supported for qwen4_moe models",
        ));
    }
    Ok(())
}

/// Runs `generate` for a Qwen4 model.
pub async fn generate(mut args: GenerateArgs, input: Qwen4Input) -> Result<()> {
    if !args.raw {
        return Err(unmet(
            "generate runs qwen4_moe with --raw only: use `ferrotensor chat` for the chat template",
        ));
    }
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for qwen4_moe models"));
    }
    reject_unsupported_model_flags(&args.model, &args.kv_cache)?;
    if args.no_kv_cache {
        return Err(unmet("--no-kv-cache is not supported for qwen4_moe models"));
    }
    args.qwen4.apply_fast(&mut args.sampling);
    let fast = args.qwen4.fast;
    if fast && (args.speculate.is_set() || args.trace.is_some() || args.dump_layers.is_some()) {
        return Err(unmet(
            "--fast does not run with --speculate, --trace or --dump-layers",
        ));
    }
    args.speculate.explain_unused_qwen4();
    let config = load_config(&input)?;
    let tokenizer = Arc::new(load_tokenizer(&input)?);
    let prompt = tokenizer.encode(&args.prompt)?;
    if prompt.is_empty() {
        return Err(unmet("the prompt encodes to no tokens"));
    }
    let limit = args.qwen4.context;
    let max_new = args.sampling.max_new();
    if prompt.len() + max_new > limit {
        return Err(unmet(format!(
            "{} prompt tokens and up to {max_new} new ones pass --context {limit}: raise --context or lower --max-new-tokens",
            prompt.len()
        )));
    }
    let positions = prompt.len() + max_new;
    let mut sampler = args.sampling.sampler()?;
    let dump_layers = args.dump_layers.clone();
    let dump_config = dump_layers
        .as_deref()
        .map(|dir| LayerDump::create(dir, config.layers))
        .transpose()?;
    let (layers, streams, hidden) = (config.layers, config.hc_streams, config.hidden);
    let (experts, eos, vocab) = (config.experts, config.eos, config.vocab);
    let Run {
        ctx,
        engine,
        mut model,
        mut watcher,
        trace,
        entry_bytes,
    } = build_run(
        &input,
        &config,
        positions,
        &args.qwen4,
        !args.model.f32_weights,
        args.trace.as_deref(),
        args.profile,
    )
    .await?;
    let _pins = ctx.hold_pins();
    let mut taps = Taps {
        trace: args.trace.is_some().then(|| trace.clone()),
        dump: dump_config,
        prev_gpu: Duration::ZERO,
        prev_untimed: 0,
    };

    let mtp = args.speculate.mtp();
    if mtp {
        model.enable_mtp(&ctx, MTP_SLOTS, args.qwen4.hyper_q4)?;
    }
    if fast {
        qwen4_fast::load_draft_head(&ctx, &mut model, &tokenizer, vocab)?;
    }
    let mut report = MtpReport::default();
    let start = Instant::now();
    let gpu_start = crate::profile_report::GpuMark::now(&ctx);
    // The guesses of --speculate and the per-layer taps and dumps need every
    // token by itself.
    let prefill_chunk = if mtp || taps.trace.is_some() || taps.dump.is_some() {
        1
    } else {
        args.qwen4
            .effective_prefill_chunk(model.expert_slots(), experts)
    };
    if fast || mtp {
        engine.disable_coop_quant();
    } else if prefill_chunk > 1 {
        engine.enable_inference_coop_quant();
    }
    let mut logits = Vec::new();
    if fast || prefill_chunk > 1 {
        logits = chunked_prompt(
            &ctx,
            &engine,
            &mut model,
            &mut watcher,
            &prompt,
            (prefill_chunk, fast),
        )?;
    } else {
        for (i, &token) in prompt.iter().enumerate() {
            // Only the last prompt token needs logits.
            let head = i + 1 == prompt.len();
            logits = taps.step(&ctx, &engine, &mut model, token, true, head)?;
            // The head keeps a key and a value for every position, which the
            // token after it gives.
            if let (true, Some(&after)) = (mtp, prompt.get(i + 1)) {
                model.mtp_next(&ctx, &engine, after, false)?;
            }
            watcher.after_token(&ctx, &mut model, false)?;
        }
    }
    if args.profile {
        // The kernels of the last prompt token must have finished before
        // their times are read.
        ctx.synchronize();
    }
    let prefill = start.elapsed();
    let gpu_prefill = crate::profile_report::GpuMark::now(&ctx);
    if let (Some(dump), Some(dir)) = (taps.dump.take(), dump_layers.as_deref()) {
        let manifest = serde_json::json!({
            "tokens": prompt,
            "layers": layers,
            "hc_streams": streams,
            "hidden": hidden,
            "dtype": "f32 little-endian",
            "layer_files": "layer_NN.f32 holds [token][stream][hidden] after layer NN: the attention block, its hyper-connection combine, the MoE block and its combine",
            "logits_last": "logits_last.f32 holds the logits after the last prompt token",
            "f16_weights": !args.model.f32_weights,
            "model": args.model.model.display().to_string(),
            "commit": env!("FERROTENSOR_COMMIT"),
            "directory": dir.display().to_string(),
        });
        dump.finish(&manifest, &logits)?;
    }
    if fast {
        model.start_resident_routing(&ctx)?;
    }
    let decode_start = Instant::now();
    let mut ids = Vec::new();
    let reply = ReplyThread::start(tokenizer.clone(), args.json)?;
    let mut decode_steps = 0usize;
    let mut guess: Option<u32> = None;
    let mut fast_report = None;
    if fast {
        let writer = FastReply {
            ctx: &ctx,
            engine: &engine,
            said: &prompt,
            max_new,
            ends: &[eos],
        };
        let (written, done) =
            writer.write(&mut model, &mut watcher, &mut sampler, &logits, &reply)?;
        ids = written.ids;
        decode_steps = written.report.tokens;
        fast_report = Some(done);
    }
    while !fast && ids.len() < max_new {
        let next = sampler.sample(&logits);
        if next == eos {
            break;
        }
        if let Some(g) = guess.take() {
            report.drafts += 1;
            report.accepted += usize::from(g == next);
        }
        if mtp {
            guess = model.mtp_next(&ctx, &engine, next, true)?;
        }
        ids.push(next);
        if !reply.push(next) || ids.len() == max_new {
            break;
        }
        logits = taps.step(&ctx, &engine, &mut model, next, false, true)?;
        decode_steps += 1;
        watcher.after_token(&ctx, &mut model, true)?;
    }
    let text = reply.finish()?;
    crate::stream_text("\n", args.json)?;
    let stats = model.expert_stats();
    model.set_trace(None);
    let trace_summary = trace
        .finish()
        .map_err(|e| unmet(format!("cannot finish the trace: {e}")))?;
    let tokens_per_second = if decode_steps == 0 {
        f32::NAN
    } else {
        decode_steps as f32 / decode_start.elapsed().as_secs_f32().max(1e-6)
    };
    report.acceptance = if report.drafts == 0 {
        f32::NAN
    } else {
        report.accepted as f32 / report.drafts as f32
    };
    if mtp {
        eprintln!(
            "draft head: {} of {} guesses equal the chosen token ({:.3})",
            report.accepted, report.drafts, report.acceptance
        );
    }
    let profile = args.profile.then(|| {
        crate::profile_report::generate_report(&ctx, &gpu_start, &gpu_prefill, decode_steps)
    });
    let summary = Qwen4Summary {
        text,
        prompt_tokens: prompt.len(),
        new_tokens: ids.len(),
        token_ids: ids,
        tokens_per_second,
        prefill_seconds: prefill.as_secs_f32(),
        prefill_chunk,
        expert_slots: model.expert_slots(),
        slot_resizes: watcher.resizes(),
        slot_sizes: watcher.sizes,
        experts,
        expert_hits: stats.hits,
        expert_misses: stats.misses,
        experts_per_token: stats.experts_per_token(),
        trace: TraceReport::new(&trace_summary, args.trace.as_deref(), entry_bytes),
        mtp: mtp.then_some(report),
        profile,
        fast: fast_report,
    };
    if let Some(fast) = &summary.fast {
        eprintln!("fast: {}", fast.line());
    }
    eprintln!(
        "{} prompt tokens in {:.2}s, {} new tokens at {:.2} tokens/s, experts: {} slots of {} after {} resizes, {} hits, {} misses, {} experts per token per layer",
        summary.prompt_tokens,
        summary.prefill_seconds,
        summary.new_tokens,
        summary.tokens_per_second,
        summary.expert_slots,
        summary.experts,
        summary.slot_resizes,
        summary.expert_hits,
        summary.expert_misses,
        summary
            .experts_per_token
            .map_or_else(|| "n/a".to_owned(), |e| format!("{e:.3}"))
    );
    if args.json {
        crate::print_json(&summary)?;
    }
    Ok(())
}

/// Tokens the end of a reply adds to the state: `<|im_end|>` and the newline
/// after it.
pub(crate) const CLOSING_TOKENS: usize = 2;

/// The ids a ChatML turn needs that are not part of the text of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChatIds {
    pub(crate) im_end: u32,
    pub(crate) newline: u32,
}

/// The id of `text` when the tokenizer encodes it to one token.
pub(crate) fn single_token(tokenizer: &Tokenizer, text: &str) -> Result<u32> {
    let ids = tokenizer.encode_continuation(text)?;
    match ids[..] {
        [id] => Ok(id),
        _ => Err(unmet(format!(
            "the tokenizer encodes {text:?} to {} tokens, not one: chat cannot step the turns of a conversation without it",
            ids.len()
        ))),
    }
}

/// Checks that the four marker tokens of a chat turn each encode to one id,
/// and returns the two ids the loop steps by hand.
pub(crate) fn chat_ids(tokenizer: &Tokenizer) -> Result<ChatIds> {
    for marker in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        single_token(tokenizer, marker)?;
    }
    Ok(ChatIds {
        im_end: single_token(tokenizer, "<|im_end|>")?,
        newline: single_token(tokenizer, "\n")?,
    })
}

/// The system block that opens a conversation: the template of the model
/// with `reasoning_effort="off"`, followed by the user's system message in its
/// own block when given.
fn system_block(system: Option<&str>) -> String {
    let mut text = String::from("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    if let Some(system) = system.filter(|s| !s.trim().is_empty()) {
        text.push_str("<|im_start|>system\n");
        text.push_str(system);
        text.push_str("<|im_end|>\n");
    }
    text
}

/// One user message and the start of the reply, with the empty think block
/// the template adds when reasoning is off.
fn user_turn(message: &str) -> String {
    format!("<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think></think>")
}

/// Runs `chat` for a Qwen4 model: the conversation stays in the model (the
/// DeltaNet states and the KV cache), so each turn runs only its new tokens.
pub async fn chat(mut args: crate::chat::ChatArgs, input: Qwen4Input) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for qwen4_moe models"));
    }
    reject_unsupported_model_flags(&args.model, &args.kv_cache)?;
    if args.speculate.is_set() {
        return Err(unmet(
            "--speculate is not supported by chat for qwen4_moe models",
        ));
    }
    if args.rerun_conversation {
        return Err(unmet(
            "--rerun-conversation is not supported for qwen4_moe models",
        ));
    }
    args.qwen4.apply_fast(&mut args.sampling);
    let fast = args.qwen4.fast;
    let config = load_config(&input)?;
    let tokenizer = Arc::new(load_tokenizer(&input)?);
    let ids = chat_ids(&tokenizer)?;
    let eos = config.eos;
    // The whole conversation shares one sequence of at most `--context`
    // tokens. Its KV cache is small: only the full-attention layers keep one
    // (2 KV heads of 256 values per position), and `build_run` prints it.
    let positions = args.qwen4.context;
    let max_new = chat_reply_limit(&args.sampling, positions, fast);
    let mut sampler = args.sampling.sampler()?;
    let Run {
        ctx,
        engine,
        mut model,
        mut watcher,
        trace,
        ..
    } = build_run(
        &input,
        &config,
        positions,
        &args.qwen4,
        !args.model.f32_weights,
        None,
        false,
    )
    .await?;
    if fast {
        engine.disable_coop_quant();
        qwen4_fast::load_draft_head(&ctx, &mut model, &tokenizer, config.vocab)?;
    }
    if std::io::stdin().is_terminal() {
        eprintln!("/reset clears the conversation, /exit ends it");
    }
    let mut fresh = true;
    // Every token of the conversation, for the guesses copied from it.
    let mut said: Vec<u32> = Vec::new();
    let mut lines = std::io::stdin().lock().lines();
    loop {
        if !args.json {
            eprint!("> ");
        }
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        let message = line.trim();
        match message {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                model.reset(&ctx);
                fresh = true;
                said.clear();
                continue;
            }
            _ => {}
        }
        let mut text = if fresh {
            system_block(args.system.as_deref())
        } else {
            String::new()
        };
        text.push_str(&user_turn(message));
        let turn = tokenizer.encode_continuation(&text)?;
        let cached = model.position();
        // The reply needs room for one token, and the end of the turn for two.
        if cached + turn.len() + 1 + CLOSING_TOKENS > positions {
            let why = no_room(cached, turn.len(), positions);
            if args.json {
                return Err(unmet(why));
            }
            // The conversation stays as it is, for a shorter message or /reset.
            eprintln!("{why}");
            continue;
        }
        fresh = false;
        // Until some time after this reply, the weights stay in memory.
        let _pins = ctx.hold_pins();
        let stats_before = model.expert_stats();
        let resizes_before = watcher.resizes();
        // The machine may have changed while the user wrote.
        watcher.look(&ctx, &mut model, false)?;
        let prefill_start = Instant::now();
        let mut logits = Vec::new();
        if fast {
            if let (true, Some(&first)) = (cached > 0, turn.first()) {
                // The draft head waits for the token after the last reply.
                model.mtp_next(&ctx, &engine, first, false)?;
            }
            said.extend(&turn);
        }
        let turn_chunk = args
            .qwen4
            .effective_prefill_chunk(model.expert_slots(), config.experts);
        if !fast && turn_chunk > 1 {
            engine.enable_inference_coop_quant();
        }
        if fast || turn_chunk > 1 {
            logits = chunked_prompt(
                &ctx,
                &engine,
                &mut model,
                &mut watcher,
                &turn,
                (turn_chunk, fast),
            )?;
        } else {
            for (i, &token) in turn.iter().enumerate() {
                // Only the last token of the turn needs logits.
                if i + 1 == turn.len() {
                    logits = model.step(&ctx, &engine, token)?;
                } else {
                    model.advance(&ctx, &engine, token)?;
                }
                watcher.after_token(&ctx, &mut model, false)?;
            }
        }
        if fast {
            // The reads that fill the slots for the reply count as prompt time.
            model.start_resident_routing(&ctx)?;
        }
        let prefill = prefill_start.elapsed();
        let prompt_tokens = model.position();
        // Room left for the reply once the end of the turn is reserved.
        let room = positions - prompt_tokens - CLOSING_TOKENS;
        let limit = max_new.min(room);
        let decode_start = Instant::now();
        let mut reply_ids = Vec::new();
        let reply = ReplyThread::start(tokenizer.clone(), args.json)?;
        let mut steps = 0usize;
        let mut fast_report = None;
        let mut fast_written = None;
        if fast {
            let writer = FastReply {
                ctx: &ctx,
                engine: &engine,
                said: &said,
                max_new: limit,
                ends: &[ids.im_end, eos],
            };
            let (written, done) =
                writer.write(&mut model, &mut watcher, &mut sampler, &logits, &reply)?;
            steps = done.tokens();
            fast_report = Some(done);
            fast_written = Some(written);
        }
        while !fast && reply_ids.len() < limit {
            let next = sampler.sample(&logits);
            if next == ids.im_end || next == eos {
                break;
            }
            reply_ids.push(next);
            if !reply.push(next) {
                break;
            }
            // Every token is stepped, the last one too, so that the state
            // holds the whole reply when the turn ends.
            logits = model.step(&ctx, &engine, next)?;
            steps += 1;
            watcher.after_token(&ctx, &mut model, true)?;
        }
        let decode = decode_start.elapsed();
        let reply = reply.finish()?;
        crate::stream_text("\n", args.json)?;
        if let Some(written) = fast_written {
            written.settle((&ctx, &engine), &mut model, ids.im_end)?;
            reply_ids = written.ids;
        }
        if fast {
            // The end of the turn and the next message run every expert.
            model.stop_resident_routing();
        }
        // The template ends a reply with `<|im_end|>` and a newline whether
        // the model stopped by itself or ran out of tokens.
        model.advance(&ctx, &engine, ids.im_end)?;
        if fast {
            model.mtp_next(&ctx, &engine, ids.newline, false)?;
            said.extend(&reply_ids);
            said.extend([ids.im_end, ids.newline]);
        }
        model.advance(&ctx, &engine, ids.newline)?;
        if reply_ids.len() == limit && limit < max_new {
            eprintln!("the reply was cut at the {positions} tokens a qwen4_moe sequence may hold");
        }
        let tokens_per_second = (steps > 0).then(|| steps as f32 / decode.as_secs_f32().max(1e-6));
        let experts_per_token = model.expert_stats().since(stats_before).experts_per_token();
        eprintln!(
            "{} tokens, {} tok/s, prefill {:.2} s, {}",
            reply_ids.len(),
            tokens_per_second.map_or_else(|| "n/a".to_owned(), |t| format!("{t:.2}")),
            prefill.as_secs_f32(),
            match (&fast_report, experts_per_token) {
                (Some(fast), _) => fast.line(),
                (None, Some(e)) => format!("{e:.3} experts per token per layer"),
                (None, None) => "n/a experts per token per layer".to_owned(),
            }
        );
        if args.json {
            let mut line = serde_json::json!({
                "reply": reply,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached,
                "new_tokens": reply_ids.len(),
                "tokens_per_second": tokens_per_second,
                "prefill_seconds": prefill.as_secs_f32(),
                "prefill_chunk": turn_chunk,
                "experts_per_token": experts_per_token,
                "expert_slots": model.expert_slots(),
                "slot_resizes": watcher.resizes() - resizes_before,
            });
            if let Some(fast) = &fast_report {
                line["fast"] = serde_json::to_value(fast)?;
            }
            crate::print_json_line(&line)?;
        }
    }
    model.set_trace(None);
    trace
        .finish()
        .map_err(|e| unmet(format!("cannot finish the trace: {e}")))?;
    Ok(())
}

/// What the chat says when a message of `added` tokens does not fit after a
/// conversation of `cached`.
fn no_room(cached: usize, added: usize, positions: usize) -> String {
    if cached == 0 {
        return format!(
            "this message has {added} tokens, and a conversation may hold {positions} with its replies: send a shorter one, or start the chat with a larger --context"
        );
    }
    format!(
        "the conversation has {cached} tokens and this message adds {added}: that passes the {positions} tokens it may hold. /reset starts a new one; --context sets a larger limit when the chat starts"
    )
}

/// The reply length of a qwen4_moe chat: the rule of every other chat path,
/// or with `--fast` and no length of the user half of the positions.
fn chat_reply_limit(sampling: &crate::SamplingArgs, positions: usize, fast: bool) -> usize {
    match sampling.max_new_tokens {
        None if fast => (positions / 2).max(1),
        _ => sampling.chat_max_new(Some(positions)),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use super::*;
    use crate::Unmet;
    use ferrotensor_loader::admission::{plan_elastic, MemoryProbe, Pressure};

    const GIB: u64 = 1 << 30;

    fn reply_limit(flags: &[&str], positions: usize) -> usize {
        use clap::Parser as _;
        let args = ["ferrotensor", "chat", "--model", "m"].into_iter();
        let cli =
            crate::Cli::try_parse_from(args.chain(flags.iter().copied())).expect("the flags parse");
        let limit = match cli.command {
            crate::Command::Chat(c) => Some(chat_reply_limit(&c.sampling, positions, c.qwen4.fast)),
            _ => None,
        };
        limit.expect("chat parses as the chat command")
    }

    #[test]
    fn a_qwen4_chat_takes_the_default_reply_length_of_every_chat() {
        assert_eq!(reply_limit(&[], 200), 100, "half of a 200-token context");
        assert_eq!(reply_limit(&[], 256), 128);
        assert_eq!(reply_limit(&[], 8192), 128);
        assert_eq!(reply_limit(&[], 1), 1);
        // A given length stays as it is, whatever the context.
        assert_eq!(reply_limit(&["--max-new-tokens", "150"], 200), 150);
        assert_eq!(reply_limit(&["--max-new-tokens", "9"], 200), 9);
    }

    #[test]
    fn a_message_without_room_is_told_what_helps() {
        let full = no_room(8000, 300, 8192);
        for part in ["8000", "300", "8192", "/reset", "--context"] {
            assert!(full.contains(part), "{part}: {full}");
        }
        // Clearing an empty conversation would not help.
        let long = no_room(0, 9000, 8192);
        assert!(long.contains("9000") && long.contains("--context"));
        assert!(!long.contains("/reset"), "{long}");
    }

    #[test]
    fn a_fast_chat_may_reply_with_half_of_its_context() {
        assert_eq!(reply_limit(&["--fast"], 8192), 4096);
        assert_eq!(reply_limit(&["--fast"], 1), 1);
        assert_eq!(
            reply_limit(&["--fast", "--max-new-tokens", "128"], 8192),
            128
        );
    }

    #[test]
    fn the_tokenizer_folder_of_a_pack_sits_next_to_it_under_its_full_name() {
        assert_eq!(
            pack_tokenizer_dir(Path::new("/m/qwen4-q4.ft.gguf")),
            PathBuf::from("/m/qwen4-q4.ft.gguf.tokenizer")
        );
    }

    #[test]
    fn expert_slots_takes_auto_or_a_number() {
        assert_eq!("auto".parse(), Ok(SlotsArg::Auto));
        assert_eq!("32".parse(), Ok(SlotsArg::Fixed(32)));
        for bad in ["", "Auto", "-1", "8.5", "many"] {
            let err = bad.parse::<SlotsArg>().unwrap_err();
            assert_eq!(
                err,
                format!("`{bad}` is neither `auto` nor a number of slots")
            );
        }
    }

    fn real_config() -> Qwen4Config {
        Qwen4Config::from_json(include_str!(
            "../../ferrotensor-loader/tests/data/qwen4_real_config.json"
        ))
        .expect("config")
    }

    #[test]
    fn a_machine_that_cannot_be_read_refuses_auto_and_names_expert_slots() {
        let config = real_config();
        let input = Qwen4Input::Dir(PathBuf::from("unused"));
        let err = size_pool(SlotsArg::Auto, &input, &config, 8192, false, None, None)
            .err()
            .expect("a pool of 0 slots would keep every expert resident");
        assert!(err.downcast_ref::<Unmet>().is_some(), "exit code 2");
        assert!(err.to_string().contains("--expert-slots N"), "{err}");
    }

    fn adapter(vendor: &str, device_type: &str) -> AdapterReport {
        AdapterReport {
            name: "test".into(),
            vendor: vendor.into(),
            device_type: device_type.into(),
            backend: "Vulkan".into(),
            driver: String::new(),
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 27,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_storage_size: 16384,
            shader_f16: false,
            kernel_timing: None,
            cooperative_matrix: Vec::new(),
            selected: true,
        }
    }

    fn no_nvidia_smi() -> std::result::Result<u64, String> {
        Err("cannot run nvidia-smi: not found".into())
    }

    #[test]
    fn the_gpu_memory_follows_the_adapter_as_plan_does() {
        let integrated = gpu_memory(
            None,
            Some(&adapter("Intel", "IntegratedGpu")),
            Ok(16384),
            no_nvidia_smi,
        );
        assert_eq!(
            integrated,
            GpuMemory {
                bytes: 9830 * MIB,
                shared: true,
                assumed: false
            }
        );
        let nvidia = gpu_memory(
            None,
            Some(&adapter("NVIDIA", "DiscreteGpu")),
            Ok(65536),
            || Ok(23028),
        );
        assert_eq!(
            nvidia,
            GpuMemory {
                bytes: 23028 * MIB,
                shared: false,
                assumed: false
            }
        );
        let amd = adapter("AMD", "DiscreteGpu");
        let flagged = gpu_memory(Some(16384), Some(&amd), Ok(65536), no_nvidia_smi);
        assert_eq!(
            flagged,
            GpuMemory {
                bytes: 16384 * MIB,
                shared: false,
                assumed: false
            }
        );
        let guessed = gpu_memory(None, Some(&amd), Ok(65536), no_nvidia_smi);
        assert_eq!(
            guessed,
            GpuMemory {
                bytes: 4096 * MIB,
                shared: false,
                assumed: true
            }
        );
    }

    /// A Linux host with `ram` bytes free and the GPU `gpu`.
    fn linux_host(ram: u64, gpu: GpuMemory) -> MemoryProbe {
        MemoryProbe {
            total_ram: ram,
            available_ram: ram,
            swap_used: 0,
            pressure: Pressure::Normal,
            unified: gpu.shared,
            gpu_budget: Some(gpu.bytes),
        }
    }

    #[test]
    fn a_card_with_its_own_memory_is_sized_from_that_memory_not_from_host_ram() {
        let config = real_config();
        let input = Qwen4Input::Dir(PathBuf::from("unused"));
        let vram = GpuMemory {
            bytes: 16 * GIB,
            shared: false,
            assumed: false,
        };
        let sizing = size_pool(
            SlotsArg::Auto,
            &input,
            &config,
            8192,
            false,
            None,
            Some((linux_host(128 * GIB, vram), vram)),
        )
        .expect("a 16 GiB card holds a pool");
        let per_slot = (3 * config.moe_inter * config.hidden * 2 * config.layers) as u64;
        let pool = per_slot * sizing.slots as u64;
        assert!(sizing.slots >= config.top_k);
        assert!(pool <= vram.bytes - vram.bytes / 8, "{pool} bytes of slots");
        // Sized from the 128 GiB of host RAM, as before, the pool would be
        // every expert and far past the card.
        let old = MemoryProbe {
            unified: false,
            gpu_budget: None,
            ..linux_host(128 * GIB, vram)
        };
        let old = size_pool(
            SlotsArg::Auto,
            &input,
            &config,
            8192,
            false,
            None,
            Some((old, vram)),
        )
        .expect("host RAM holds a pool");
        assert!(per_slot * old.slots as u64 > vram.bytes);
    }

    #[test]
    fn an_integrated_gpu_takes_at_most_its_share_of_free_memory() {
        let config = real_config();
        let input = Qwen4Input::Dir(PathBuf::from("unused"));
        let shared = GpuMemory {
            bytes: 60 * GIB / 100 * 32,
            shared: true,
            assumed: false,
        };
        let host = MemoryProbe {
            available_ram: 6 * GIB,
            ..linux_host(32 * GIB, shared)
        };
        let sizing = size_pool(
            SlotsArg::Auto,
            &input,
            &config,
            8192,
            false,
            None,
            Some((host, shared)),
        )
        .expect("6 GiB free hold the smallest pool");
        let per_slot = (3 * config.moe_inter * config.hidden * 2 * config.layers) as u64;
        assert!(per_slot * sizing.slots as u64 <= 6 * GIB);
    }

    #[test]
    fn a_guessed_gpu_memory_that_is_too_small_names_vram_mib() {
        let config = real_config();
        let input = Qwen4Input::Dir(PathBuf::from("unused"));
        let guess = GpuMemory {
            bytes: GIB,
            shared: false,
            assumed: true,
        };
        let err = size_pool(
            SlotsArg::Auto,
            &input,
            &config,
            8192,
            false,
            None,
            Some((linux_host(64 * GIB, guess), guess)),
        )
        .err()
        .expect("1 GiB holds no pool");
        assert!(err.downcast_ref::<Unmet>().is_some());
        assert!(err.to_string().contains("--vram-mib"), "{err}");
    }

    #[test]
    fn a_fixed_pool_needs_no_reading_of_the_machine() {
        let config = real_config();
        let input = Qwen4Input::Dir(PathBuf::from("unused"));
        let sizing = size_pool(
            SlotsArg::Fixed(16),
            &input,
            &config,
            8192,
            false,
            None,
            None,
        )
        .expect("fixed");
        assert_eq!(sizing.slots, 16);
        assert!(sizing.governor.is_none());
    }

    fn probe(swap_used: u64, pressure: Pressure) -> MemoryProbe {
        MemoryProbe {
            total_ram: 8 * GIB,
            available_ram: 6 * GIB,
            swap_used,
            pressure,
            unified: true,
            gpu_budget: None,
        }
    }

    /// The governor of a run grows the pool of a tiny model from 4 slots to
    /// 6 and 8 while the machine is calm, takes it to 6 when swap grows past
    /// its margin and to 3 under critical pressure; the logits it then gives
    /// are those of a run with every expert resident, bit for bit.
    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
    fn a_calm_machine_grows_and_swap_and_pressure_shrink_the_pool_of_a_running_model() {
        let Some(dir) = std::env::var_os("FERROTENSOR_QWEN4_TINY_MODEL").map(PathBuf::from) else {
            return;
        };
        let config = load_config(&Qwen4Input::Dir(dir.clone())).expect("config");
        let source: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&dir).expect("source"));
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let options = Qwen4Options {
            f16_weights: false,
            positions: 64,
            expert_slots: 0,
            ..Qwen4Options::default()
        };
        let mut model = Qwen4Model::build(
            &ctx,
            config.clone(),
            source.clone(),
            Qwen4Options {
                expert_slots: 4,
                ..options
            },
        )
        .expect("build");
        let mut reference =
            Qwen4Model::build(&ctx, config.clone(), source, options).expect("build");
        let policy = Policy {
            min_slots: 3,
            grow_step: 2,
            ..Policy::default()
        };
        let demand = Demand {
            dense_bytes: 0,
            entry_bytes: 4096,
            layers: config.layers,
            experts: config.experts,
            top_k: config.top_k,
            overhead_bytes: 0,
        };
        // 5.5 GB of swap held by other programs at the start is admitted.
        // Past the 1 GiB margin the free memory holds 4 slots per layer.
        let slot_bytes = 4096 * config.layers as u64;
        let start = MemoryProbe {
            available_ram: GIB + 4 * slot_bytes,
            ..probe(5 * GIB + GIB / 2, Pressure::Normal)
        };
        let plan = plan_elastic(&start, &demand, &policy).expect("plan");
        assert_eq!(
            (plan.start.slots_per_layer, plan.ceiling),
            (4, config.experts)
        );
        assert_eq!(config.experts, 8);
        let mut governor = Governor::elastic(&plan, &demand, &policy, &start);
        assert_eq!(model.expert_slots(), 4);

        let mut seen = Vec::new();
        let mut token = 1u32;
        for step in 0..24 {
            let want = reference.step(&ctx, &engine, token).expect("step");
            let got = model.step(&ctx, &engine, token).expect("step");
            let same = got
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(
                same && got.len() == want.len(),
                "step {step}: the logits differ"
            );
            token = (want
                .iter()
                .enumerate()
                .fold(
                    (0, f32::MIN),
                    |m, (i, v)| if *v > m.1 { (i, *v) } else { m },
                )
                .0) as u32;
            let now = match step {
                // The swap of the start and 6 GiB free: room to grow.
                0..=11 => probe(5 * GIB + GIB / 2, Pressure::Normal),
                // 1 GiB more swap than at the start: past the margin.
                12..=15 => probe(6 * GIB + GIB / 2, Pressure::Normal),
                _ => probe(6 * GIB + GIB / 2, Pressure::Critical),
            };
            // One look every four tokens, a token a second.
            if step % 4 == 3 {
                let at = Duration::from_secs(step);
                if let Some(slots) =
                    govern(&ctx, &mut model, &mut governor, &now, at).expect("govern")
                {
                    seen.push((step, slots));
                }
            }
        }
        // The first look starts the 2 s of calm; the next two grow.
        assert_eq!(seen, vec![(7, 6), (11, 8), (15, 6), (19, 3)]);
        assert_eq!(model.expert_slots(), 3);
    }

    /// A byte-level BPE `tokenizer.json` that holds the newline and the
    /// special tokens of a Qwen4 chat at their ids in the real vocabulary.
    fn chat_tokenizer_json() -> String {
        let special = |id: u32, content: &str| {
            serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            })
        };
        let byte_level = serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
            "use_regex": false
        });
        serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                special(248044, "<|endoftext|>"),
                special(248045, "<|im_start|>"),
                special(248046, "<|im_end|>"),
                special(248068, "<think>"),
                special(248069, "</think>")
            ],
            "normalizer": null,
            "pre_tokenizer": byte_level,
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": "", "end_of_word_suffix": "",
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": { "\u{010A}": 198, "a": 64 }, "merges": []
            }
        })
        .to_string()
    }

    #[test]
    fn the_marker_tokens_of_a_chat_turn_encode_to_one_id_each() {
        let json = chat_tokenizer_json();
        let tokenizer =
            Tokenizer::from_json_text(Path::new("chat.json"), &json, None).expect("tokenizer");
        let ids = chat_ids(&tokenizer).expect("ids");
        // The Hugging Face reader numbers added tokens after the vocabulary
        // here; the real ids are checked against the real file below.
        let one = |text: &str| single_token(&tokenizer, text).expect("one id");
        assert_eq!(ids.im_end, one("<|im_end|>"));
        assert_eq!(ids.newline, 198);
        let (start, end) = (one("<|im_start|>"), ids.im_end);
        let (open, close) = (one("<think>"), one("</think>"));
        // A first turn is the system block, the user turn and the empty think
        // block, with the markers as single ids.
        let text = format!("{}{}", system_block(None), user_turn("a"));
        let encoded = tokenizer.encode_continuation(&text).expect("encode");
        let markers: Vec<u32> = encoded
            .iter()
            .copied()
            .filter(|i| [start, end, open, close].contains(i))
            .collect();
        assert_eq!(markers, [start, end, start, end, start, open, close]);
        assert_eq!(encoded.last(), Some(&close));
    }

    #[test]
    fn a_tokenizer_that_splits_a_marker_is_refused() {
        let json = chat_tokenizer_json().replace("<think>", "<thinks>");
        let tokenizer =
            Tokenizer::from_json_text(Path::new("chat.json"), &json, None).expect("tokenizer");
        let err = chat_ids(&tokenizer).expect_err("a split marker");
        assert!(err.to_string().contains("<think>"), "{err}");
    }

    /// The real tokenizer of a pack, when `FERROTENSOR_QWEN4_TOKENIZER_JSON` names it.
    #[test]
    fn the_real_tokenizer_gives_the_ids_of_the_chat_template() {
        let Some(path) = std::env::var_os("FERROTENSOR_QWEN4_TOKENIZER_JSON").map(PathBuf::from)
        else {
            return;
        };
        let json = read_text(&path).expect("read");
        let tokenizer = Tokenizer::from_json_text(&path, &json, None).expect("tokenizer");
        let ids = chat_ids(&tokenizer).expect("ids");
        assert_eq!(ids.im_end, 248046);
        for (marker, id) in [
            ("<|im_start|>", 248045),
            ("<think>", 248068),
            ("</think>", 248069),
        ] {
            assert_eq!(single_token(&tokenizer, marker).expect("one id"), id);
        }
        eprintln!("newline id {}", ids.newline);
    }

    #[test]
    fn effective_prefill_chunk_uses_full_segment_when_all_experts_resident() {
        use clap::Parser as _;
        let parse = |extra: &[&str]| {
            let cli = crate::Cli::try_parse_from(
                ["ferrotensor", "generate", "--model", "m", "--prompt", "hi"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
            .expect("parse");
            let Some(mut g) = (match cli.command {
                crate::Command::Generate(g) => Some(g),
                _ => None,
            }) else {
                unreachable!("generate parses as the generate command");
            };
            g.qwen4.apply_fast(&mut g.sampling);
            g.qwen4
        };
        let default_args = parse(&[]);
        assert_eq!(
            default_args.effective_prefill_chunk(32, 256),
            DEFAULT_PREFILL_CHUNK
        );
        assert_eq!(
            default_args.effective_prefill_chunk(256, 256),
            RESIDENT_PREFILL_CHUNK
        );
        assert_eq!(
            default_args.effective_prefill_chunk(0, 0),
            DEFAULT_PREFILL_CHUNK
        );
        let fast_args = parse(&["--fast"]);
        assert_eq!(fast_args.effective_prefill_chunk(256, 256), 256);
        let explicit_args = parse(&["--prefill-chunk", "64"]);
        assert_eq!(explicit_args.effective_prefill_chunk(256, 256), 64);
    }

    #[test]
    fn the_system_block_follows_the_template_with_reasoning_off() {
        assert_eq!(
            system_block(None),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        );
        assert_eq!(
            system_block(Some("Be terse.  extra")),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe terse.  extra<|im_end|>\n"
        );
        assert_eq!(system_block(Some("  ")), system_block(None));
        assert_eq!(
            user_turn("hi"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
    }

    #[test]
    fn detect_reports_missing_and_truncated_gguf_paths() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-qwen4-detect-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean dir");
        }
        std::fs::create_dir_all(&dir).expect("create dir");

        for missing in [
            PathBuf::from("none.ft.gguf"),
            PathBuf::from("qwen4/typo.ft.gguf"),
        ] {
            let err = detect(&missing).err().expect("missing file must error");
            let msg = err.to_string();
            assert!(
                msg.contains(&missing.display().to_string()),
                "missing path not named: {msg}"
            );
            assert!(msg.contains("does not exist"), "{msg}");
        }

        let truncated = dir.join("cut.ft.gguf");
        std::fs::write(&truncated, b"GGUF\x03\x00\x00\x00").expect("write truncated");
        let err = detect(&truncated).err().expect("truncated pack must error");
        let msg = err.to_string();
        assert!(msg.contains("cut.ft.gguf"), "damaged path not named: {msg}");
        assert!(
            !msg.contains("qwen4_moe models only"),
            "unexpected flag error: {msg}"
        );

        std::fs::remove_dir_all(&dir).expect("remove dir");
    }
}
