//! `ferrotensor-cli`: LoRA fine-tuning, evaluation and text generation for small
//! Llama-style (and LFM2) models on consumer GPUs.
//!
//! ```text
//! ferrotensor-cli finetune --model DIR --data train.jsonl --out runs/sft
//! ferrotensor-cli train    --model DIR --data train.jsonl --out runs/sft
//! ferrotensor-cli eval     --model DIR --data val.jsonl --lora runs/sft/lora_adapters.safetensors
//! ferrotensor-cli generate --model DIR --lora runs/sft/lora_adapters.safetensors --prompt "Hi"
//! ferrotensor-cli chat     --model DIR --lora runs/sft/lora_adapters.safetensors
//! ferrotensor-cli serve    --model DIR --lora runs/sft/lora_adapters.safetensors --port 8080
//! ferrotensor-cli classify-train   --model DIR --data train.jsonl --output runs/cls
//! ferrotensor-cli classify-predict --model DIR --classifier runs/cls --data test.jsonl --output probs.jsonl
//! ferrotensor-cli info --check
//! ferrotensor-cli plan --model DIR --json
//! ferrotensor-cli pretrain --data corpus.txt --out runs/tiny
//! ferrotensor-cli export-adapter --lora runs/sft/lora_adapters.safetensors --model DIR --output runs/sft/peft
//! ferrotensor-cli export-gguf --model DIR --out model.gguf
//! ferrotensor-cli pack --model DIR --out model.ft.gguf
//! ```

mod autotune;
mod chat;
mod chat_tui;
mod checkpointing;
mod classify;
mod csv_rows;
mod disk_room;
mod dpo;
mod eval_generate;
mod eval_tasks;
mod export_gguf;
mod finetune;
mod fused_optim;
mod hold_out;
mod http;
mod hub_download;
mod info;
mod keep_best;
mod lora_variants;
mod memory_report;
mod merge;
mod model_card;
mod model_id;
mod pack;
mod plan;
mod pretrain;
mod pretrain_plan;
mod profile_report;
mod q4_report;
mod qwen4_drafts;
mod qwen4_fast;
mod qwen4_run;
mod reply_text;
mod serve;
mod sha256;
mod speculate;
mod tune;

use checkpointing::{Position, Preempted, Preemption, RunShape, Saver};
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use ferrotensor_autograd::{no_grad, OptimizerLoad, WarmupCosineScheduler};
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{
    ComputeEngine, ContextError, DType, KernelTiming, MemoryCategory, PendingReadback,
    UnifiedTensor, WgpuContext,
};
use ferrotensor_graph::family::{family_spec, FamilySpec};
use ferrotensor_graph::lfm::{legacy_llama_name, Lfm2Model};
use ferrotensor_graph::model_builder::{
    module_matches, unmatched_lora_targets, BuildError, Lfm2ModelBuilder, LoRaConfig, Q4Selection,
};
use ferrotensor_graph::{FuseChoice, FusedMode, KVCache, KVCacheLayer, KvCacheDtype};
use ferrotensor_loader::{Lfm2Config, Sampler, Tokenizer, WeightsContext};
use ferrotensor_trainer::checkpoint::{
    apply_checkpoint, load_lora_checkpoint, moments_path, read_kept_best, save_lora_checkpoint,
    upgrade_optimizer_names, KeepBestState, KeptBest, LoraCheckpoint, LoraMetadata, Q4Record,
    TrainingCheckpoint, TrainingState,
};
use ferrotensor_trainer::digest::Digest;
use ferrotensor_trainer::peft::{export_peft_adapter, is_peft_adapter_dir, load_peft_adapter};
use ferrotensor_trainer::pissa;
use ferrotensor_trainer::snapshot::{read_state, CheckpointTarget};
use ferrotensor_trainer::{
    default_head_memory_limit, supervised_head_loss, DataLoader, Dataset, FileGradSyncConfig,
    GradScaler, PreferencePair, SftRow, TextDataset, Trainer, SFT_ROW_SHAPE,
};
use model_id::{open_model, resolve_model};
use speculate::{decode_speculative, Drafter, NgramDrafter, Plan, SpeculateArgs};
use std::collections::HashMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const MIB: u64 = 1024 * 1024;

/// Process exit codes, the same for every command. clap's usage errors also
/// exit with 2.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Exit {
    /// The command did what was asked, or a training run saved and stopped on
    /// SIGTERM or SIGUSR1.
    Success = 0,
    /// It failed while running: I/O, the GPU, a kernel out of tolerance.
    RuntimeError = 1,
    /// The input is invalid, or this machine cannot meet the request.
    Unmet = 2,
    /// A first Ctrl-C stopped `train` after it saved; the shell's 128 + SIGINT.
    Interrupted = 130,
}

impl Exit {
    /// The code for a command that failed with `error`.
    fn for_error(error: &(dyn std::error::Error + 'static)) -> Self {
        // No adapter is this machine, as in `info` and `plan`; a device the
        // adapter refused is a runtime failure.
        let no_adapter = matches!(
            error.downcast_ref::<ContextError>(),
            Some(ContextError::NoAdapter { .. })
        );
        let unsupported_model_type = matches!(
            error.downcast_ref::<BuildError>(),
            Some(BuildError::UnsupportedModelType { .. })
        );
        if error.is::<checkpointing::Preempted>() {
            Self::Success
        } else if error.is::<Interrupted>() {
            Self::Interrupted
        } else if no_adapter || error.is::<Unmet>() || unsupported_model_type {
            Self::Unmet
        } else {
            Self::RuntimeError
        }
    }
}

/// An error the caller fixes by changing the request; exits with
/// [`Exit::Unmet`].
#[derive(Debug)]
struct Unmet(String);

impl std::fmt::Display for Unmet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unmet {}

fn unmet(message: impl Into<String>) -> Box<dyn std::error::Error> {
    Box::new(Unmet(message.into()))
}

/// A training run that a first Ctrl-C stopped after the current optimizer
/// step, once it had saved the adapter and its state; exits with
/// [`Exit::Interrupted`].
#[derive(Debug)]
struct Interrupted {
    /// Optimizer steps done, as saved in the state file.
    step: usize,
    /// The file that was saved, the one `--resume` takes.
    saved: PathBuf,
    /// The flag that continues this run; `pretrain` has its own.
    resume: String,
}

impl Interrupted {
    fn new(step: usize, saved: PathBuf) -> Self {
        let resume = format!("--resume {}", saved.display());
        Self {
            step,
            saved,
            resume,
        }
    }

    /// The one line `main` writes to stderr.
    fn hint(&self) -> String {
        format!(
            "interrupted at step {}: saved {}; continue with {}",
            self.step,
            self.saved.display(),
            self.resume
        )
    }
}

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "interrupted at step {}", self.step)
    }
}

impl std::error::Error for Interrupted {}

/// Makes a first SIGINT set `flag` and a second end the process at once with
/// the code of [`Exit::Interrupted`].
fn catch_interrupt(flag: &std::sync::Arc<std::sync::atomic::AtomicBool>) -> std::io::Result<()> {
    // The shutdown is registered first: it ends the process only when the
    // flag is already set, so the first SIGINT passes it and sets the flag.
    signal_hook::flag::register_conditional_shutdown(
        signal_hook::consts::SIGINT,
        Exit::Interrupted as i32,
        std::sync::Arc::clone(flag),
    )?;
    signal_hook::flag::register(signal_hook::consts::SIGINT, std::sync::Arc::clone(flag))?;
    Ok(())
}

/// Writes `text` and flushes `out`, skipping empty chunks.
fn write_stream_text(out: &mut impl std::io::Write, text: &str) -> std::io::Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    out.write_all(text.as_bytes())?;
    out.flush()
}

/// Writes `value` as one pretty JSON object followed by a newline and flushes.
fn write_json_pretty(out: &mut impl std::io::Write, value: &impl serde::Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    writeln!(out, "{text}")?;
    out.flush()?;
    Ok(())
}

/// Writes `value` as one compact JSON line followed by a newline and flushes.
fn write_json_line(out: &mut impl std::io::Write, value: &impl serde::Serialize) -> Result<()> {
    let text = serde_json::to_string(value)?;
    writeln!(out, "{text}")?;
    out.flush()?;
    Ok(())
}

/// Prints `value` as the one JSON object a `--json` run writes to stdout.
fn print_json(value: &impl serde::Serialize) -> Result<()> {
    let mut out = std::io::stdout().lock();
    write_json_pretty(&mut out, value)
}

/// Prints `value` as one JSON line on stdout (`chat --json`).
pub(crate) fn print_json_line(value: &impl serde::Serialize) -> Result<()> {
    let mut out = std::io::stdout().lock();
    write_json_line(&mut out, value)
}

/// Writes generated text as it arrives: to stdout, or to stderr when stdout
/// carries `--json` output.
fn stream_text(text: &str, json: bool) -> std::io::Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    if json {
        let mut err = std::io::stderr().lock();
        let _ = write_stream_text(&mut err, text);
        return Ok(());
    }
    let mut out = std::io::stdout().lock();
    write_stream_text(&mut out, text)
}

/// Fine-tune, evaluate and sample from small language models on the GPU
/// (Metal, Vulkan or DX12 through wgpu).
///
/// Models are Hugging Face checkpoint directories with config.json,
/// tokenizer.json and safetensors weights (Llama-style models such as
/// SmolLM2 or TinyLlama).
#[derive(Parser, Debug)]
#[command(name = "ferrotensor-cli", version, propagate_version = true)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// From a model id and a data file to a fine-tuned model, in one command.
    ///
    /// Downloads the model with the `hf` program when the Hugging Face cache
    /// does not have it, checks model and data, trains a LoRA adapter with the
    /// batch size, sequence length, gradient accumulation and block
    /// checkpointing that `plan` picks for this machine (except those given on
    /// the command line), merges the adapter into OUT/merged and writes a model
    /// card there as README.md. A second run downloads nothing.
    #[command(mut_arg("model", |model| model.help(finetune::MODEL_HELP).long_help(None)))]
    Finetune(Box<finetune::FinetuneArgs>),
    /// LoRA fine-tuning (SFT with response-only loss) or LM pretraining.
    Train(Box<TrainArgs>),
    /// Mean loss and perplexity of a model (plus optional adapter) on a dataset.
    Eval(EvalArgs),
    /// Generate text from a prompt (top-k / top-p / temperature sampling).
    #[command(visible_alias = "infer")]
    Generate(GenerateArgs),
    /// A multi-turn conversation with a chat model, one user message per
    /// line of stdin.
    Chat(chat::ChatArgs),
    /// A local HTTP server with the OpenAI chat completions API, for editors,
    /// agents and curl.
    Serve(serve::ServeArgs),
    /// LoRA fine-tuning of a decoder as a text classifier, from JSONL
    /// {"text", "label"} lines.
    ClassifyTrain(Box<classify::ClassifyTrainArgs>),
    /// Class probabilities for every JSONL line, from a classify-train output.
    ClassifyPredict(classify::ClassifyPredictArgs),
    /// Simulated training UI (does not train anything).
    #[command(long_flag = "demo")]
    Demo,
    /// Terminal dashboard that follows a run's training_state.json.
    #[command(long_flag = "monitor")]
    Monitor,
    /// Show the GPUs wgpu can use and, with --check, test the kernels on one.
    Info(info::InfoArgs),
    /// Run the four hardware calibration probes and cache the measured GPU profile.
    Tune(tune::TuneArgs),
    /// Pick the largest LoRA batch size, sequence length and checkpointing
    /// setting expected to fit this machine's GPU memory.
    Plan(plan::PlanArgs),
    /// Convert a LoRA adapter to another format (PEFT, for PyTorch).
    ExportAdapter(ExportAdapterArgs),
    /// Write a model directory with a LoRA adapter folded into the weights.
    Merge(merge::MergeArgs),
    /// Write a Llama-style model as one GGUF file for llama.cpp and Ollama.
    ExportGguf(export_gguf::ExportGgufArgs),
    /// Write a Llama-style model as one FerroPack file: a GGUF file for
    /// llama.cpp and Ollama with a Ferrotensor tail after its data. A Qwen4
    /// mixture-of-experts model becomes a 4-bit pack that only Ferrotensor runs.
    Pack(pack::PackArgs),
    /// How much 4-bit storage (--q4-weights) changes each weight matrix of
    /// a checkpoint, measured on the host without a GPU.
    Q4Report(q4_report::Q4ReportArgs),
    /// Train a small byte-level Llama-style model from random weights on a
    /// text file, into a model directory that generate loads.
    Pretrain(Box<pretrain::PretrainArgs>),
    /// Print how to run the kernel benchmarks.
    #[command(long_flag = "benchmark")]
    Benchmark,
}

/// The values of `generate --read-ahead`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ReadAheadArg {
    Off,
    Layer,
    Predict,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Task {
    /// Instruction tuning: JSON/JSONL `{prompt, response[, system]}`; loss
    /// on response tokens only.
    Sft,
    /// Next-token prediction on .txt lines, .json text/token arrays or
    /// packed little-endian u32 .bin tokens.
    Pretrain,
    /// Direct Preference Optimization of a LoRA adapter: JSON/JSONL
    /// `{prompt, chosen, rejected[, system]}`; the reference is the base
    /// model with the adapter off.
    Dpo,
    /// `eval` only: score given answers. JSONL `{id, context, choices}`; per
    /// choice, its log probability after the context and whether it is the
    /// greedy one. No chat template; --seq-len is not used.
    Choices,
    /// `eval` only: write a greedy answer to each prompt. JSONL
    /// `{id, context, until, max_new_tokens}`. No chat template; --seq-len is
    /// not used.
    Generate,
}

impl Task {
    fn as_str(self) -> &'static str {
        match self {
            Self::Sft => "sft",
            Self::Pretrain => "pretrain",
            Self::Dpo => "dpo",
            Self::Choices => "choices",
            Self::Generate => "generate",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Device {
    /// High-performance GPU.
    Auto,
    /// Same as auto.
    Gpu,
    /// wgpu's software fallback adapter (slow; for machines without a GPU).
    Cpu,
}

#[derive(Args, Debug, Clone)]
struct ModelArgs {
    /// Model directory (config.json, tokenizer.json, *.safetensors), a file
    /// written by `pack`, or a Hugging Face model id already in the local cache.
    #[arg(long, value_name = "DIR_OR_ID")]
    model: PathBuf,
    /// Compute device.
    #[arg(long, value_enum, default_value_t = Device::Auto)]
    device: Device,
    /// Store frozen base weights as f32 instead of the default f16. f16 halves
    /// their memory and computation stays f32; on SmolLM2-1.7B the held-out
    /// loss after LoRA differs by under 0.002. Weights that train are always f32.
    #[arg(long)]
    f32_weights: bool,
    /// Frozen base weights are already f16 by default; kept for compatibility.
    #[arg(long, hide = true, conflicts_with = "f32_weights")]
    f16_weights: bool,
    /// Store the frozen weights of the decoder blocks at 4 bits (affine,
    /// groups of 64, about 4.5 bits per weight; computation stays f32).
    /// This changes the model's outputs: it computes with the decoded
    /// weights. lm_head and the frozen embedding table stay f16; norms and
    /// LoRA adapters stay f32. Not allowed when base weights train. Use the
    /// same setting to evaluate or generate with an adapter trained this way. Experimental:
    /// held-out loss is worse than with f16; --q4-modules, --q4-skip and
    /// --q4-group exist to find out why.
    #[arg(long, conflicts_with = "f32_weights")]
    q4_weights: bool,
    /// Store every frozen linear weight, lm_head included, at 8 bits
    /// (symmetric int8 codes with one f16 scale per 32 weights, about 8.5
    /// bits per weight; computation stays f32). This changes the model's
    /// outputs: it computes with the decoded weights. The frozen embedding
    /// table stays f16; norms and LoRA adapters stay f32. Works for
    /// inference (eval, generate, chat, classify-predict) and for training
    /// LoRA adapters (train, finetune, classify-train; the gradient passes
    /// through the 8-bit weights to the adapters). Not allowed when base
    /// weights train. Use the same setting to evaluate or generate with an
    /// adapter trained this way.
    #[arg(long, conflicts_with_all = ["f32_weights", "q4_weights"])]
    q8_weights: bool,
    #[command(flatten)]
    q4: Q4Args,
}

/// The KV cache type of the commands that decode with a cache.
#[derive(Args, Debug, Clone, Default)]
struct KvCacheArgs {
    /// Keep the KV cache in f32 instead of the default f16 (`train` uses it
    /// for `--sample-prompt`). f16 halves the cache and attention still adds
    /// in f32; each cached key and value is rounded to f16, so logits differ
    /// slightly from an f32 cache. A layer the split decode kernel cannot
    /// read (a head size off a multiple of 4 or above 128, or a query head
    /// count not divisible by the KV head count), or a device without the
    /// adapter flag that the f16 loads need, keeps f32 either way; groups
    /// with more than 8 query heads per KV head are split into equal parts
    /// of at most 8 query heads.
    #[arg(long)]
    f32_kv_cache: bool,
}

impl KvCacheArgs {
    /// The stored type of the KV caches this run makes.
    fn dtype(&self) -> KvCacheDtype {
        if self.f32_kv_cache {
            KvCacheDtype::F32
        } else {
            KvCacheDtype::F16
        }
    }
}

/// Which weights `--q4-weights` stores at 4 bits, and in what groups.
#[derive(Args, Debug, Clone, Default)]
struct Q4Args {
    /// With --q4-weights: the linear weights stored at 4 bits, as
    /// comma-separated keys matched like --train-modules: attn, mlp, head
    /// (lm_head, also when tied to the embedding), all, layers.N,
    /// layers.A-B, or a name part such as q_proj. Default: layers, every
    /// decoder-block projection. The other linear weights stay f16.
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "KEYS",
        requires = "q4_weights"
    )]
    q4_modules: Option<Vec<String>>,
    /// With --q4-weights: keys (as --q4-modules) of weights kept out of
    /// 4-bit storage even when --q4-modules selects them.
    #[arg(
        long,
        value_delimiter = ',',
        value_name = "KEYS",
        requires = "q4_weights"
    )]
    q4_skip: Vec<String>,
    /// With --q4-weights: weights per scale and minimum: 16, 32, 64, 128 or 256
    /// (4 + 32 / N bits per weight). Default 64. Larger groups (128, 256) trade
    /// higher decode speed for higher quantization loss than group 64.
    #[arg(long, value_name = "N", value_parser = parse_q4_group, requires = "q4_weights")]
    q4_group: Option<Q4Group>,
}

/// Parses `--q4-group`.
fn parse_q4_group(value: &str) -> std::result::Result<Q4Group, String> {
    let size = value
        .parse::<usize>()
        .map_err(|e| format!("{value:?} is not a group size: {e}"))?;
    Q4Group::new(size).map_err(|e| e.to_string())
}

impl ModelArgs {
    /// The 4-bit selection `--q4-weights` asks for, if it is given.
    pub(crate) fn q4_selection(&self) -> Option<Q4Selection> {
        self.q4_weights.then(|| {
            let default = Q4Selection::default();
            Q4Selection {
                modules: self.q4.q4_modules.clone().unwrap_or(default.modules),
                skip: self.q4.q4_skip.clone(),
                group: self.q4.q4_group.unwrap_or(default.group),
            }
        })
    }
}

#[derive(Args, Debug, Clone)]
struct DataArgs {
    /// Dataset file (see --task for formats).
    #[arg(long, alias = "dataset", value_name = "FILE")]
    data: PathBuf,
    /// Training objective.
    #[arg(long, value_enum, default_value_t = Task::Sft)]
    task: Task,
    /// Maximum tokens per example. SFT examples are cut at the end; examples
    /// whose prompt does not fit are skipped.
    #[arg(long, default_value_t = 256)]
    seq_len: usize,
    /// Use only the first N examples.
    #[arg(long)]
    max_samples: Option<usize>,
    /// Do not wrap SFT prompts in the tokenizer's chat template.
    #[arg(long)]
    no_chat_template: bool,
    /// For a packed `.bin` with --task pretrain: a file of one byte per token, nonzero where the
    /// loss predicts that token.
    #[arg(long, value_name = "FILE")]
    loss_mask: Option<PathBuf>,
    /// Temperature of the DPO loss (--task dpo): how strongly the policy is
    /// held to the reference.
    #[arg(long, default_value_t = ferrotensor_trainer::dpo::DEFAULT_BETA, value_name = "BETA")]
    dpo_beta: f32,
}

#[derive(Args, Debug)]
struct TrainArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Set by `pretrain`; `train` has no flag for it. The head of a model with
    /// no `lm_head.weight` trains as one tensor with the embedding table.
    #[arg(skip)]
    shared_head: bool,
    #[command(flatten)]
    kv_cache: KvCacheArgs,
    #[command(flatten)]
    data: DataArgs,
    /// Output directory for the adapter, checkpoints and metrics.jsonl.
    #[arg(
        long,
        alias = "output-dir",
        value_name = "DIR",
        default_value = "outputs/run"
    )]
    out: PathBuf,
    /// Where to write the adapter, or the trained weights when --train-modules
    /// is not lora [default: OUT/lora_adapters.safetensors, or
    /// OUT/trained_weights.safetensors].
    #[arg(long, value_name = "FILE")]
    save_lora: Option<PathBuf>,
    /// Resume from the adapter (or trained weights) written by a previous run
    /// with the same --train-modules (its .state.json and .state.safetensors
    /// next to it restore the step counter and optimizer state). After a
    /// --keep-best run the adapter and its state files are one checkpoint of
    /// the best step, so the run continues from the best step; to continue an
    /// interrupted run from its last step, resume from the .last file of its
    /// --save-every, Ctrl-C, SIGTERM or SIGUSR1 save. With --keep-best again,
    /// the adapter file brings back the best step and its held-out loss (it
    /// carries them in its metadata; the state file adds the count for
    /// --patience), so the run keeps the best of all its parts (use the same
    /// --eval-data and the same output folder); an adapter without them starts
    /// that record empty and says so.
    #[arg(long, value_name = "FILE")]
    resume: Option<PathBuf>,
    /// Peak learning rate. With --optimizer muon it is that of the AdamW side,
    /// and its default is then 3e-4.
    #[arg(
        long,
        default_value_t = 2e-4,
        default_value_if("optimizer", "muon", pretrain::MUON_ADAMW_LR)
    )]
    lr: f32,
    /// Linear warmup steps before cosine decay to lr/10.
    #[arg(long, default_value_t = 10)]
    warmup_steps: usize,
    /// Passes over the data (ignored when --max-steps is reached first).
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    /// Stop after this many optimizer steps.
    #[arg(long)]
    max_steps: Option<usize>,
    /// Sequences per batch. Llama-style models run a batch through the GPU
    /// together (padded to the longest); the result matches training them
    /// one at a time.
    #[arg(long, default_value_t = 1)]
    batch_size: usize,
    /// Batch SFT examples in the order of their length, as MLX-LM does: each
    /// epoch sorts the shuffled examples by token count, cuts them into
    /// batches of --batch-size and shuffles the order of the batches, so a
    /// batch has little padding. This flag keeps the plain shuffle instead.
    #[arg(long)]
    no_length_buckets: bool,
    /// Batches per optimizer step.
    #[arg(long, default_value_t = 4)]
    grad_accum: usize,
    #[command(flatten)]
    fused: fused_optim::FusedOptimArgs,
    /// Clip the global gradient norm.
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    /// AdamW weight decay, applied to the tensors of two or more dimensions
    /// (LoRA matrices, weight matrices, the embedding). One-dimensional
    /// tensors (norm scales, biases) are no longer decayed.
    #[arg(long, default_value_t = 0.0)]
    weight_decay: f32,
    /// AdamW's decay of the second moment, above 0 and below 1. --resume
    /// takes the value saved with the optimizer state.
    #[arg(long, default_value_t = pretrain::DEFAULT_ADAM_BETA2, allow_negative_numbers = true)]
    adam_beta2: f32,
    /// Optimizer of the trainable weights. `muon` updates the 2-D hidden
    /// matrices with Muon at --muon-lr and every other parameter with AdamW at
    /// --lr. A LoRA run has no such matrix (its factors stay with AdamW), so
    /// `muon` needs --train-modules other than lora, such as all. --resume
    /// needs the optimizer of the first run.
    #[arg(
        long,
        value_enum,
        default_value_t = pretrain::OptimizerKind::Adamw,
        visible_alias = "optim"
    )]
    optimizer: pretrain::OptimizerKind,
    #[command(flatten)]
    muon: pretrain::MuonArgs,
    /// The number format of the matmuls; `pretrain` sets it, every other
    /// command trains in f32.
    #[arg(skip)]
    precision: pretrain::Precision,
    /// Optional fused projection override supplied by whole-plan search.
    #[arg(skip)]
    pub(crate) fuse_override: Option<FuseChoice>,
    /// Optional cooperative flash-attention override supplied by whole-plan search.
    #[arg(skip)]
    pub(crate) flash_override: Option<tune::FlashChoice>,
    /// LoRA rank.
    #[arg(long, default_value_t = 8)]
    lora_rank: usize,
    /// LoRA alpha (updates are scaled by alpha / rank, or by alpha / sqrt(rank)
    /// with --rslora).
    #[arg(long, default_value_t = 16.0)]
    lora_alpha: f32,
    /// Comma-separated projections that get LoRA adapters. Default: q_proj,
    /// k_proj, v_proj and the output projection of attention under the name
    /// that the model family gives it; with --resume, the targets of the
    /// resumed file.
    #[arg(long, value_delimiter = ',')]
    lora_targets: Option<Vec<String>>,
    /// rsLoRA: scale the adapter by alpha / sqrt(rank) instead of alpha / rank.
    /// The adapter file stores alpha * sqrt(rank), so merge, export, eval and
    /// generate apply the same scale; a resume must pass the same flag.
    #[arg(long)]
    rslora: bool,
    /// LoRA+: train each B matrix with this many times the learning rate of
    /// the A matrices. Default off (1). Steps one tensor at a time, not in one
    /// flat update; a resume must pass the same value.
    #[arg(long, value_name = "RATIO")]
    lora_plus_ratio: Option<f32>,
    /// How the adapters start: `default` (random A, zero B) or `pissa` (Meng,
    /// Wang and Zhang, arXiv 2404.02948): A and B start as the top singular
    /// components of each targeted base weight, and the weight becomes the
    /// rest, so the model at step 0 is the base model. The residual weights
    /// (f32, the targeted modules only) are written next to the adapter as
    /// `<adapter>.pissa_base.safetensors`, and every command that loads the
    /// adapter reads them instead of the checkpoint's own weights. Needs f16
    /// or f32 base weights and --train-modules lora; not for GPT-2, a tied
    /// lm_head, --task dpo or --world-size above 1. A resume must pass the
    /// same value.
    #[arg(long, value_enum, default_value_t = lora_variants::LoraInit::Default)]
    lora_init: lora_variants::LoraInit,
    /// What to train: lora, or base weights by group (all, attn, mlp, norm,
    /// lm_head, embed, layers.N, layers.A-B, or another name part such as
    /// q_proj). `all` is every base weight but the token embedding,
    /// `embed` only the embedding, `full` both. With tied embeddings lm_head
    /// is a separate copy: training one does not change the other. Trained
    /// base weights are saved in f32, only the tensors that trained, and load
    /// with --lora in eval and generate or with --resume.
    #[arg(long, default_value = "lora")]
    train_modules: String,
    /// Log every N optimizer steps.
    #[arg(long, default_value_t = 10)]
    log_every: usize,
    /// Save adapter and checkpoint every N optimizer steps (0 = only at the
    /// end). With --keep-best these saves go to a second checkpoint, the
    /// adapter path with .last before the extension, because the adapter path
    /// holds the best step.
    #[arg(long, default_value_t = 0)]
    save_every: usize,
    /// Held-out dataset evaluated before and after training (and every
    /// --eval-every steps).
    #[arg(long, value_name = "FILE")]
    eval_data: Option<PathBuf>,
    /// Take this many rows out of --data, spread evenly over the file, do not
    /// train on them, and use them as --eval-data, all of them. Without this and
    /// --eval-data every usable row (up to --max-samples) is trained on and no
    /// held-out loss is measured.
    #[arg(long, value_name = "ROWS", conflicts_with_all = ["eval_data", "eval_samples"])]
    hold_out: Option<std::num::NonZeroUsize>,
    /// Evaluate on --eval-data every N optimizer steps (0 = start and end only).
    #[arg(long, default_value_t = 0)]
    eval_every: usize,
    /// Keep the adapter of the step with the lowest held-out loss, and save
    /// that one at the end instead of the last. Needs --eval-data and
    /// --eval-every above 0. The adapter file and its .state.json and
    /// .state.safetensors are then one checkpoint of the best step.
    #[arg(long)]
    keep_best: bool,
    /// With --keep-best, stop when this many evaluations in a row did not
    /// give a new lowest held-out loss.
    #[arg(long, value_name = "K")]
    patience: Option<usize>,
    /// Cap on evaluation examples.
    #[arg(long, default_value_t = 64)]
    eval_samples: usize,
    /// Data-order seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Generate from this prompt after training (a quick sanity check).
    #[arg(long)]
    sample_prompt: Option<String>,
    /// Consumer-hardware preset: seq-len 128, rank 4 (alpha 8), grad-accum 8 unless set.
    #[arg(long)]
    lite: bool,
    /// Which `--lite`-managed flags were explicitly given on the command line.
    #[arg(skip)]
    pub(crate) lite_given: LiteGiven,
    /// Recompute each decoder block during backward instead of keeping its
    /// activations: less GPU memory for a second forward pass through every
    /// block per step. Printed losses and gradient norms are unchanged in the
    /// measured runs.
    #[arg(long)]
    checkpoint_blocks: bool,
    /// Most GPU memory for the logits of lm_head and their gradient. A
    /// micro-batch that needs more runs the head and the loss in chunks, with
    /// the same loss and gradients. It also bounds the --eval-data loss
    /// [default: 128, and never less than 256 rows of logits].
    #[arg(long, value_name = "MIB", value_parser = clap::value_parser!(u64).range(1..))]
    head_memory_mib: Option<u64>,
    /// Pad each micro-batch to a multiple of this many tokens (the padding is
    /// left out of the loss) [default: 32 for a micro-batch of up to two
    /// sequences, the longest sequence for a larger one].
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u64).range(1..))]
    length_bucket: Option<u64>,
    /// Number of processes in file-based data-parallel training (prototype).
    #[arg(long, default_value_t = 1)]
    world_size: usize,
    /// This process's rank in 0..world-size.
    #[arg(long, default_value_t = 0)]
    rank: usize,
    /// Shared directory for gradient exchange [default: OUT/grad_sync].
    #[arg(long, value_name = "DIR")]
    sync_dir: Option<PathBuf>,
    /// Print GPU memory by category after the model loads and after each of
    /// the first STEPS optimizer steps, and write OUT/memory_report.json.
    /// Synchronizes and trims the buffer pool to its base cap before each
    /// sample, so active-cycle idle memory is not shown.
    #[arg(
        long,
        value_name = "STEPS",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "3"
    )]
    memory_report: Option<usize>,
    /// Count GPU work per optimizer step, and time each kernel on the GPU
    /// when the adapter has timestamp queries; after the run, print the step
    /// with the median wall time and write OUT/profile.json.
    #[arg(long)]
    profile: bool,
    /// Print one JSON summary to stdout when the run ends; everything else
    /// goes to stderr.
    #[arg(long)]
    json: bool,
}

/// Which `--lite`-managed `train` flags were explicitly passed on the command
/// line.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct LiteGiven {
    pub(crate) tracked: bool,
    pub(crate) seq_len: bool,
    pub(crate) lora_rank: bool,
    pub(crate) lora_alpha: bool,
    pub(crate) grad_accum: bool,
}

impl LiteGiven {
    fn from_matches(matches: Option<&clap::ArgMatches>) -> Self {
        use clap::parser::ValueSource;
        let given = |id: &str| {
            matches
                .and_then(|m| m.value_source(id))
                .is_some_and(|src| src == ValueSource::CommandLine)
        };
        Self {
            tracked: matches.is_some(),
            seq_len: given("seq_len"),
            lora_rank: given("lora_rank"),
            lora_alpha: given("lora_alpha"),
            grad_accum: given("grad_accum"),
        }
    }
}

impl TrainArgs {
    /// Applies the `--lite` preset to any setting the user did not explicitly
    /// pass on the command line.
    fn apply_lite(&mut self) {
        if !self.lite {
            return;
        }
        let (seq_set, rank_set, alpha_set, accum_set) = if self.lite_given.tracked {
            (
                self.lite_given.seq_len,
                self.lite_given.lora_rank,
                self.lite_given.lora_alpha,
                self.lite_given.grad_accum,
            )
        } else {
            (
                self.data.seq_len != 256,
                self.lora_rank != 8,
                (self.lora_alpha - 16.0).abs() > f32::EPSILON,
                self.grad_accum != 4,
            )
        };
        if !seq_set {
            self.data.seq_len = 128;
        }
        if !rank_set {
            self.lora_rank = 4;
            if !alpha_set {
                self.lora_alpha = 8.0;
            }
        }
        if !accum_set {
            self.grad_accum = 8;
        }
    }
}

#[derive(Args, Debug)]
struct EvalArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    data: DataArgs,
    /// LoRA adapter to apply: a Ferrotensor file or a PEFT adapter directory.
    /// A file of trained base weights (from --train-modules other than lora)
    /// also works; the model then loads in f32.
    #[arg(long, value_name = "FILE")]
    lora: Option<PathBuf>,
    /// Most GPU memory for the logits of lm_head, counted with a gradient of
    /// their size as in training. An example that needs more runs the head and
    /// the loss in chunks, with the same loss [default: 128, and never less
    /// than 256 rows of logits].
    #[arg(long, value_name = "MIB", value_parser = clap::value_parser!(u64).range(1..))]
    head_memory_mib: Option<u64>,
    /// Print the result as one JSON object.
    #[arg(long)]
    json: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum AdapterFormat {
    /// Hugging Face PEFT: adapter_model.safetensors + adapter_config.json,
    /// loadable with `peft.PeftModel.from_pretrained`.
    Peft,
}

#[derive(Args, Debug)]
struct ExportAdapterArgs {
    /// Adapter written by `train`.
    #[arg(long, alias = "adapter", value_name = "FILE")]
    lora: PathBuf,
    /// Base model directory or cached Hugging Face model id the adapter was
    /// trained on (only config.json is read).
    #[arg(long, value_name = "DIR_OR_ID")]
    model: PathBuf,
    /// Output directory.
    #[arg(long, alias = "out", value_name = "DIR")]
    output: PathBuf,
    /// Output format.
    #[arg(long, value_enum, default_value_t = AdapterFormat::Peft)]
    format: AdapterFormat,
    /// Value of base_model_name_or_path in adapter_config.json (a Hub id
    /// such as HuggingFaceTB/SmolLM2-135M) [default: the --model path].
    #[arg(long, value_name = "NAME")]
    base_model: Option<String>,
}

#[derive(Args, Debug)]
struct GenerateArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    kv_cache: KvCacheArgs,
    /// LoRA adapter to apply: a Ferrotensor file (rank, alpha and targets are
    /// read from it) or a PEFT adapter directory. A file of trained base
    /// weights (from --train-modules other than lora) also works; the model
    /// then loads in f32.
    #[arg(long, value_name = "FILE")]
    lora: Option<PathBuf>,
    /// The user message (wrapped in the tokenizer's chat template unless --raw).
    #[arg(long, default_value = "Hello!")]
    prompt: String,
    /// Optional system message.
    #[arg(long)]
    system: Option<String>,
    /// Feed the prompt to the model verbatim.
    #[arg(long)]
    raw: bool,
    #[command(flatten)]
    sampling: SamplingArgs,
    #[command(flatten)]
    speculate: SpeculateArgs,
    /// Recompute the whole sequence every token instead of using the KV cache.
    #[arg(long)]
    no_kv_cache: bool,
    #[command(flatten)]
    qwen4: qwen4_run::Qwen4RunArgs,
    /// Print the GPU work of the prefill and of a mean decode step, with the
    /// GPU time of each kernel when the adapter has timestamp queries; with
    /// --json also under `profile`.
    #[arg(long)]
    profile: bool,
    /// Qwen4 mixture-of-experts models only: write the runtime trace to FILE
    /// (binary records, see ferrotensor-graph's qwen4 trace module) and add
    /// the per-layer taps: GPU time of each layer from timestamp queries
    /// and a checksum of its hidden state. The taps wait for the GPU after
    /// every layer, so a run with --trace gives no speed numbers.
    #[arg(long, value_name = "FILE")]
    trace: Option<PathBuf>,
    /// Qwen4 mixture-of-experts models only: write the hidden states (the
    /// four streams) after every layer for every prompt token to DIR, as
    /// `layer_NN.f32` files of little-endian f32 laid out `[token][stream][hidden]`,
    /// with `manifest.json` and `logits_last.f32`, to compare with
    /// transformers. Use --f32-weights for a close comparison.
    #[arg(long, value_name = "DIR")]
    dump_layers: Option<PathBuf>,
    /// Stream the text to stderr and print one JSON object with it to stdout.
    #[arg(long)]
    json: bool,
}

/// Sampling flags shared by `generate` and `chat`.
#[derive(Args, Debug)]
struct SamplingArgs {
    /// Maximum tokens to generate (default 128; `chat` takes half of the
    /// model's positions when that is fewer).
    #[arg(long)]
    max_new_tokens: Option<usize>,
    /// Sampling temperature, 0 for greedy (default 0.7, or 0 with `--fast`).
    #[arg(long)]
    temperature: Option<f32>,
    /// Sample from the K most likely tokens (0 = no limit).
    #[arg(long, default_value_t = 50)]
    top_k: usize,
    /// Nucleus sampling threshold (1 = off).
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    /// Seed for reproducible sampling.
    #[arg(long)]
    seed: Option<u64>,
}

/// Reply length when `--max-new-tokens` is not given.
const DEFAULT_MAX_NEW_TOKENS: usize = 128;

/// Sampling temperature when `--temperature` is not given.
const DEFAULT_TEMPERATURE: f32 = 0.7;

/// The reply length `chat` uses when the user gave none: 128, or half of the
/// model's positions when that is fewer, so that a model trained from scratch
/// with a short context still has room for a question next to its reply.
fn default_chat_max_new(limit: Option<usize>) -> usize {
    match limit {
        Some(limit) => DEFAULT_MAX_NEW_TOKENS.min((limit / 2).max(1)),
        None => DEFAULT_MAX_NEW_TOKENS,
    }
}

impl SamplingArgs {
    /// `--max-new-tokens`, or 128 when it was not given.
    fn max_new(&self) -> usize {
        self.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS)
    }

    /// The reply length of `chat` for a model with `limit` positions.
    // A value the user gave is used as it is, and the caller refuses it when it does not fit.
    fn chat_max_new(&self, limit: Option<usize>) -> usize {
        self.max_new_tokens
            .unwrap_or_else(|| default_chat_max_new(limit))
    }

    /// `--temperature`, or 0.7 when it was not given.
    fn temperature(&self) -> f32 {
        self.temperature.unwrap_or(DEFAULT_TEMPERATURE)
    }

    fn sampler(&self) -> Result<Sampler> {
        let temperature = self.temperature();
        if !(0.0..=1.0).contains(&self.top_p) || temperature < 0.0 {
            return Err(unmet("--top-p must be in [0, 1] and --temperature >= 0"));
        }
        Ok(Sampler::new(temperature, self.top_k, self.top_p, self.seed))
    }
}

/// Hint printed after a panic that looks like the GPU running out of memory.
/// wgpu reports an out-of-memory GPU as a lost device on the next submission,
/// which panics inside wgpu with no mention of memory.
const GPU_MEMORY_HINT: &str =
    "\nhint: the GPU device was lost, most often because it ran out of memory. \
Try a smaller --batch-size (with a larger --grad-accum for the same sequences per step), \
a shorter --seq-len, or --lite; keep the default f16 base weights (no --f32-weights). \
If memory is not the cause, FERROTENSOR_EXPERIMENTAL=0 turns off the f16 cooperative-matrix \
kernels this run may have used.";

/// Whether a panic message means the GPU device was lost or ran out of memory.
fn looks_like_gpu_memory_loss(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    m.contains("device is lost") || m.contains("out of memory") || m.contains("outofmemory")
}

/// The error printed, with exit code 1, when a wait for the GPU ran past its
/// limit and a readback inside the training or inference code panicked.
const GPU_STALL_ERROR: &str = "the GPU did not finish its work within the wait limit; \
the driver may be stuck. Check it (nvidia-smi, dmesg), or raise the limit with \
FERROTENSOR_GPU_TIMEOUT_SECS (seconds; 0 waits without a limit)";

/// The text of a panic payload, or "" when it is neither a `String` nor a `&str`.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("")
}

/// Turns a panic that follows a stalled GPU wait into an error, so the run
/// exits with code 1 and a message instead of 101; any other panic goes on
/// unwinding. The readbacks inside the model code `expect` the wait, so a
/// stall reaches here as a panic, and `gpu_stalled` says it was one.
fn gpu_stall_or_resume(payload: Box<dyn std::any::Any + Send>) -> Result<Exit> {
    if ferrotensor_backend::gpu_stalled() {
        Err(GPU_STALL_ERROR.into())
    } else {
        std::panic::resume_unwind(payload)
    }
}

fn install_gpu_memory_hint() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        default_hook(info);
        let message = panic_message(info.payload());
        if looks_like_gpu_memory_loss(message) {
            eprintln!("{GPU_MEMORY_HINT}");
        }
    }));
}

fn main() {
    // The tokenizers library warns about each special token of a file that it
    // has not added yet, 33 lines for Qwen4, and then adds them.
    let filter = env_logger::Env::default().default_filter_or("warn,tokenizers=error");
    env_logger::Builder::from_env(filter).init();
    install_gpu_memory_hint();
    // Parsed through ArgMatches so `finetune` can tell flags given on the
    // command line from defaults.
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let json = match &cli.command {
        Command::Finetune(args) => args.train.json,
        Command::Train(args) => args.json,
        Command::Eval(args) => args.json,
        Command::Generate(args) => args.json,
        Command::Chat(args) => args.json,
        Command::Info(args) => args.json,
        Command::Tune(args) => args.json,
        Command::Plan(args) => args.json,
        Command::Merge(args) => args.json,
        Command::ExportGguf(args) => args.json,
        Command::Pack(args) => args.json,
        Command::Q4Report(args) => args.json,
        Command::Pretrain(args) => args.json,
        _ => false,
    };
    // `chat --json` writes one object per line, so its error is one line too.
    let one_line = matches!(cli.command, Command::Chat(_));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(cli.command, &matches, json)
    }));
    let code = match outcome.unwrap_or_else(gpu_stall_or_resume) {
        Ok(code) => code,
        Err(e) if e.is::<checkpointing::Preempted>() => {
            if let Some(preempted) = e.downcast_ref::<checkpointing::Preempted>() {
                preempted.report(json);
            }
            Exit::for_error(e.as_ref())
        }
        Err(e) => {
            let interrupted = e.downcast_ref::<Interrupted>();
            if let Some(i) = interrupted {
                eprintln!("{}", i.hint());
            }
            if json {
                let mut error = serde_json::json!({ "error": e.to_string() });
                if let Some(i) = interrupted {
                    error["step"] = serde_json::json!(i.step);
                    error["saved"] = serde_json::json!(i.saved);
                    error["resume"] = serde_json::json!(i.resume);
                }
                let wrote = {
                    let mut out = std::io::stdout().lock();
                    let res = if one_line {
                        writeln!(out, "{error}")
                    } else {
                        writeln!(out, "{error:#}")
                    };
                    res.and_then(|()| out.flush())
                };
                if wrote.is_err() && interrupted.is_none() {
                    let _ = writeln!(std::io::stderr(), "error: {e}");
                }
            } else if interrupted.is_none() {
                let _ = writeln!(std::io::stderr(), "error: {e}");
            }
            Exit::for_error(e.as_ref())
        }
    };
    std::process::exit(code as i32);
}

fn run(command: Command, matches: &clap::ArgMatches, json: bool) -> Result<Exit> {
    match command {
        Command::Finetune(args) => {
            let user_set = matches
                .subcommand_matches("finetune")
                .map_or_else(finetune::UserSet::default, finetune::UserSet::from_matches);
            finetune::run(*args, user_set)?;
        }
        Command::Train(mut args) => {
            args.lite_given = LiteGiven::from_matches(matches.subcommand_matches("train"));
            let summary = pollster::block_on(train(*args))?;
            if json {
                print_json(&summary)?;
            }
        }
        Command::Eval(args) => pollster::block_on(eval(args))?,
        Command::Generate(args) => pollster::block_on(generate(args))?,
        Command::Chat(args) => pollster::block_on(chat::run(args))?,
        Command::Serve(mut args) => {
            args.max_context_set = matches
                .subcommand_matches("serve")
                .and_then(|m| m.value_source("max_context"))
                .is_some_and(|src| src == clap::parser::ValueSource::CommandLine);
            pollster::block_on(serve::run(args))?;
        }
        Command::ClassifyTrain(args) => pollster::block_on(classify::classify_train(*args))?,
        Command::ClassifyPredict(args) => pollster::block_on(classify::classify_predict(args))?,
        Command::Demo => ferrotensor_trainer::run_demo(ferrotensor_trainer::DemoConfig::default()),
        Command::Info(args) => return info::run(args),
        Command::Tune(args) => return tune::run_tune(args),
        Command::Plan(args) => {
            let given = plan::given_flags(matches.subcommand_matches("plan"));
            return plan::run(args, &given);
        }
        Command::ExportAdapter(args) => export_adapter(args)?,
        Command::Merge(args) => merge::run(args, json)?,
        Command::ExportGguf(args) => export_gguf::run(args, json)?,
        Command::Pack(args) => pack::run(args, json)?,
        Command::Q4Report(args) => q4_report::run(args, json)?,
        Command::Pretrain(args) => pollster::block_on(pretrain::run(*args))?,
        Command::Monitor => ferrotensor_monitor::run().map_err(|e| format!("monitor: {e}"))?,
        Command::Benchmark => {
            println!(
                "Run the kernel benchmarks with: cargo run -p ferrotensor-benchmarks --release"
            );
        }
    }
    Ok(Exit::Success)
}

// ---------------------------------------------------------------------------
// Model loading

/// `--head-memory-mib` in bytes.
pub(crate) fn head_memory_bytes(mib: u64) -> u64 {
    mib.saturating_mul(1 << 20)
}

pub(crate) struct Loaded {
    pub(crate) ctx: Arc<WgpuContext>,
    pub(crate) engine: Arc<ComputeEngine>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) config: Lfm2Config,
    family: FamilySpec,
    /// The memory-mapped checkpoint, until `build_model` takes it.
    pub(crate) weights: std::cell::Cell<Option<WeightsContext>>,
    /// The adapter in the tail of a FerroPack file, which `eval`, `generate`,
    /// `chat` and `serve` apply when no `--lora` is given.
    packed_adapter: Option<LoraCheckpoint>,
    /// Whether the model was loaded from a `.ft.gguf` FerroPack file.
    is_pack: bool,
    pub(crate) f16_weights: bool,
    /// The weights `--q4-weights` stores at 4 bits; `None` without it.
    pub(crate) q4: Option<Q4Selection>,
    /// Whether `--q8-weights` stores the linear weights at 8 bits.
    pub(crate) q8: bool,
    /// Most bytes for the logits of `lm_head` and their gradient, from
    /// `--head-memory-mib`; `None` for the trainer's default.
    pub(crate) head_memory: Option<u64>,
}

/// Writes one stderr note when `assumed` is `Some` and `quiet` is false.
pub(crate) fn emit_assumed_model_type(assumed: Option<&'static str>, quiet: bool) {
    if !quiet {
        if let Some(kind) = assumed {
            eprintln!("note: config.json has no model_type; assuming {kind}");
        }
    }
}

/// Writes one stderr note when `spec` assumed a fallback `model_type` and
/// `quiet` is false.
pub(crate) fn note_assumed_model_type(spec: &FamilySpec, quiet: bool) {
    emit_assumed_model_type(spec.assumed_model_type, quiet);
}

/// Opens `--model`, parses `config.json`, and checks `model_type` via
/// [`family_spec`] before reading datasets.
fn preflight_model_family(args: &ModelArgs) -> Result<()> {
    let source = open_model(&args.model)?;
    let config = source.config()?;
    family_spec(&config).map_err(|e| unmet(format!("{}: {e}", source.config_label().display())))?;
    Ok(())
}

pub(crate) async fn load_base(args: &ModelArgs, timing: KernelTiming) -> Result<Loaded> {
    load_base_with(args, timing, false).await
}

/// [`load_base`]; with `quiet` it prints nothing to stderr, for a load while a
/// full-screen chat owns the terminal.
async fn load_base_with(args: &ModelArgs, timing: KernelTiming, quiet: bool) -> Result<Loaded> {
    let base = load_base_opts(args, timing, quiet, !quiet).await?;
    // wgpu panics at the first token otherwise.
    let limits = base.ctx.device.limits();
    finetune::check_frozen_binding(args, &base.config, limits.max_storage_buffer_binding_size)?;
    Ok(base)
}

/// [`load_base`] for a classifier, which never multiplies by `lm_head` and so
/// runs where that weight is too large to bind.
pub(crate) async fn load_classifier_base(args: &ModelArgs) -> Result<Loaded> {
    load_base_opts(args, KernelTiming::Off, false, true).await
}

/// [`load_base_with`], with separate control over the omitted-`model_type`
/// stderr note so `finetune` does not emit it twice when calling `train`.
async fn load_base_opts(
    args: &ModelArgs,
    timing: KernelTiming,
    quiet: bool,
    note_model_type: bool,
) -> Result<Loaded> {
    let source = open_model(&args.model)?;
    let is_pack = matches!(source, model_id::ModelSource::Pack(_));
    let config = source.config()?;
    source.check_not_pre_quantized(&config)?;
    let family = family_spec(&config)
        .map_err(|e| unmet(format!("{}: {e}", source.config_label().display())))?;
    note_assumed_model_type(&family, quiet || !note_model_type);
    let tokenizer = source.tokenizer()?;
    // The adapter in the tail of a pack, read before the pack moves into the
    // weights.
    let packed_adapter = match &source {
        model_id::ModelSource::Pack(pack) => {
            ferrotensor_trainer::checkpoint::lora_checkpoint_from_pack(pack).map_err(unmet)?
        }
        model_id::ModelSource::Dir(_) => None,
    };
    let dir = &source.path().to_path_buf();
    let weights = source.into_weights()?;

    let (power, fallback) = match args.device {
        Device::Auto | Device::Gpu => (
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
        ),
        Device::Cpu => (ferrotensor_backend::wgpu::PowerPreference::LowPower, true),
    };
    let ctx = Arc::new(WgpuContext::try_new_with_timing(power, fallback, timing).await?);
    let engine = Arc::new(ComputeEngine::new(&ctx));
    if !quiet {
        eprintln!("device: {}", ctx.adapter_info());
        eprintln!(
            "model:  {} ({} layers, hidden {}, vocab {})",
            dir.display(),
            config.num_hidden_layers,
            config.hidden_size,
            config.vocab_size
        );
    }
    let q4 = args.q4_selection();
    if let Some(q4) = q4.as_ref().filter(|_| !quiet) {
        eprintln!(
            "weights: 4-bit {} (skip {}) in groups of {}, other linear weights f16",
            q4.modules.join(","),
            if q4.skip.is_empty() {
                "none".to_string()
            } else {
                q4.skip.join(",")
            },
            q4.group.size()
        );
    }
    if args.q8_weights && !quiet {
        eprintln!(
            "weights: 8-bit (groups of 32) for every linear weight, lm_head included; embedding table f16"
        );
    }
    Ok(Loaded {
        ctx,
        engine,
        tokenizer,
        config,
        family,
        weights: std::cell::Cell::new(Some(weights)),
        packed_adapter,
        is_pack,
        f16_weights: !args.f32_weights,
        q4,
        q8: args.q8_weights,
        head_memory: None,
    })
}

/// What a run of `base` stored at 8 bits in `model`, for its records.
fn q8_record(base: &Loaded, model: &Lfm2Model) -> Option<Q8Record> {
    base.q8.then(|| Q8Record {
        tensors: model
            .named_params()
            .values()
            .filter(|t| t.data.dtype == DType::Q8)
            .count(),
    })
}

/// What a run of `base` stored at 4 bits in `model`, for its records.
fn q4_record(base: &Loaded, model: &Lfm2Model) -> Option<Q4Record> {
    base.q4.as_ref().map(|q4| Q4Record {
        modules: q4.modules.clone(),
        skip: q4.skip.clone(),
        group: q4.group.size(),
        tensors: model
            .named_params()
            .values()
            .filter(|t| t.data.dtype == DType::Q4)
            .count(),
    })
}

/// Runs `f` on the index of the checkpoint without using it up, so the model
/// can still be built from it afterwards.
pub(crate) fn with_weights<R>(base: &Loaded, f: impl FnOnce(&WeightsContext) -> R) -> Result<R> {
    let weights = base
        .weights
        .take()
        .ok_or("the checkpoint was already used to build a model")?;
    let result = f(&weights);
    base.weights.set(Some(weights));
    Ok(result)
}

/// Default LoRA targets of `train`.
pub(crate) const TRAIN_LORA_TARGETS: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];

/// Returns the LoRA targets of a run: the asked targets when they all select
/// a layer of the model, else the targets of the resumed file when it lists
/// some, else `default` with `o_proj` replaced by `output`. Fails when an
/// asked target selects no layer.
pub(crate) fn pick_lora_targets(
    asked: Option<&[String]>,
    resumed: Option<&LoraMetadata>,
    default: &[&str],
    output: &str,
    names: &[String],
) -> std::result::Result<Vec<String>, String> {
    if let Some(asked) = asked {
        let unmatched = unmatched_lora_targets(asked, names);
        if !unmatched.is_empty() {
            let fit = names
                .iter()
                .map(|name| {
                    name.rsplit('.')
                        .next()
                        .filter(|_| {
                            name.starts_with("qkv_proj.") || name.starts_with("gate_up_proj.")
                        })
                        .unwrap_or(name)
                })
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "--lora-targets {} matches no layer of this model; names that fit: {fit}",
                unmatched
                    .iter()
                    .map(|target| if target.is_empty() {
                        "\"\""
                    } else {
                        target.as_str()
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        return Ok(asked.to_vec());
    }
    if let Some(targets) = resumed
        .map(|meta| &meta.target_modules)
        .filter(|targets| !targets.is_empty())
    {
        return Ok(targets.clone());
    }
    Ok(default
        .iter()
        .map(|target| {
            if *target == "o_proj" {
                output.to_string()
            } else {
                (*target).to_string()
            }
        })
        .collect())
}

/// The LoRA targets of a run for `base`: the names the user gave, the targets
/// of the resumed file, or `default` with `o_proj` replaced by the attention
/// output of the model family.
pub(crate) fn lora_targets(
    base: &Loaded,
    weights: &WeightsContext,
    asked: Option<&[String]>,
    resumed: Option<&LoraMetadata>,
    default: &[&str],
) -> Result<Vec<String>> {
    let builder = Lfm2ModelBuilder::new(
        base.ctx.clone(),
        base.engine.clone(),
        weights,
        base.config.clone(),
    );
    let names = match asked {
        Some(_) => builder
            .lora_module_names()
            .map_err(|e| unmet(e.to_string()))?,
        None => Vec::new(),
    };
    let output = family_spec(&base.config)
        .map_err(|e| unmet(e.to_string()))?
        .attention_output_target();
    pick_lora_targets(asked, resumed, default, &output, &names).map_err(unmet)
}

/// Refuses `--lora-init pissa` for a model family it does not handle, before
/// any GPU is opened.
fn refuse_pissa_family(args: &ModelArgs) -> Result<()> {
    let source = open_model(&args.model)?;
    let config = source.config()?;
    pissa::check_family(&config)
        .map_err(|e| unmet(format!("{}: {e}", source.config_label().display())))
}

/// Copies the residual base weights of a resumed PiSSA adapter to the place
/// next to the adapter this run writes. The copy goes through a temporary
/// name, so a file is never copied onto itself.
fn copy_residual(from: &Path, to: &Path) -> Result<()> {
    if from == to {
        return Ok(());
    }
    let mut tmp = to.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::copy(from, &tmp).map_err(|e| {
        format!(
            "cannot copy the residual base weights {} to {}: {e}",
            from.display(),
            tmp.display()
        )
    })?;
    fs::rename(&tmp, to)
        .map_err(|e| format!("cannot move {} to {}: {e}", tmp.display(), to.display()))?;
    Ok(())
}

/// Removes a residual file of a run that failed before it could use it.
fn remove_residual(path: &Path) {
    if let Err(e) = fs::remove_file(path) {
        eprintln!("warning: cannot remove {}: {e}", path.display());
    }
}

/// Build the model. `saved` is the metadata of the file the model will load,
/// if any: LoRA settings give the model adapters of that shape (and, with a
/// `pissa_base`, the residual weights that adapter was made for); trained base
/// weights give it none and store every weight as f32 (what the file holds,
/// and what training used), whatever `--f32-weights` or `--q4-weights` says.
fn build_model(
    base: &Loaded,
    saved: Option<&LoraMetadata>,
    trainable_base: bool,
) -> Result<Lfm2Model> {
    build_model_sharing(base, saved, trainable_base, false)
}

/// [`build_model`], with `shared_head` as in
/// [`Lfm2ModelBuilder::with_shared_head`].
fn build_model_sharing(
    base: &Loaded,
    saved: Option<&LoraMetadata>,
    trainable_base: bool,
    shared_head: bool,
) -> Result<Lfm2Model> {
    // Taken, so the checkpoint is unmapped when the model is built: the
    // model holds its own copies of the weights, and nothing reads the file
    // afterwards.
    let mut weights = base
        .weights
        .take()
        .ok_or("the checkpoint was already used to build a model")?;
    let weights_file = saved.is_some_and(|m| m.trained_modules.is_some());
    // A PiSSA adapter was made for residual weights, which replace the
    // checkpoint's weights of the modules it adapts.
    if let Some(path) = saved.and_then(|m| m.pissa_base.as_deref()) {
        weights.load_file(path).map_err(|e| {
            unmet(format!(
                "cannot read {}, the residual base weights of this PiSSA adapter: {e}",
                path.display()
            ))
        })?;
    }
    if weights_file && base.q8 {
        return Err(unmet(
            "--q8-weights cannot be used with a file of trained base weights: \
             that file holds f32 weights and the model loads them as they are",
        ));
    }
    if weights_file && base.q4.is_some() {
        eprintln!(
            "note: the file holds trained base weights, so the model loads them as f32 and --q4-weights is not applied"
        );
    }
    build_model_from_weights(base, &weights, saved, trainable_base, shared_head)
}

/// Builds a model from an open [`WeightsContext`] without consuming `base.weights`,
/// shared by normal loading and `--autotune-plan` trials.
pub(crate) fn build_model_from_weights(
    base: &Loaded,
    weights: &WeightsContext,
    saved: Option<&LoraMetadata>,
    trainable_base: bool,
    shared_head: bool,
) -> Result<Lfm2Model> {
    let weights_file = saved.is_some_and(|m| m.trained_modules.is_some());
    let mut builder = Lfm2ModelBuilder::new(
        base.ctx.clone(),
        base.engine.clone(),
        weights,
        base.config.clone(),
    )
    .with_trainable_base(trainable_base)
    .with_shared_head(shared_head)
    .with_f16_weights(base.f16_weights && !weights_file);
    if let Some(q4) = base.q4.clone().filter(|_| !weights_file) {
        builder = builder.with_q4_selection(q4);
    }
    builder = builder.with_q8_weights(base.q8 && !weights_file);
    if let Some(meta) = saved.filter(|m| m.trained_modules.is_none()) {
        builder = builder.with_lora(LoRaConfig {
            rank: meta.rank,
            alpha: meta.alpha,
            target_modules: meta.target_modules.clone(),
        });
    }
    builder.build().map_err(|e| unmet(e.to_string()))
}

/// Builds the model for `eval`, `generate`, `chat` and `serve` with the adapter
/// of `--lora`; without one, with the adapter in the tail of a FerroPack file,
/// if it holds one.
pub(crate) fn build_with_adapter(base: &Loaded, lora: Option<&Path>) -> Result<Lfm2Model> {
    if let Some(path) = lora {
        let meta = adapter_metadata(path)?;
        let model = build_model(base, Some(&meta), false)?;
        let n = restore_adapter(base, &model, path)?;
        eprintln!("{}", loaded_line(path, n, Some(&meta)));
        return Ok(model);
    }
    let Some(packed) = &base.packed_adapter else {
        return build_model(base, None, false);
    };
    let model = build_model(base, packed.metadata.as_ref(), false)?;
    let label = Path::new("the adapter in the FerroPack file");
    let n = restore_checkpoint(base, &model, packed, label)?;
    eprintln!("{}", loaded_line(label, n, packed.metadata.as_ref()));
    Ok(model)
}

/// Read an adapter: a Ferrotensor safetensors file or a PEFT directory.
fn read_adapter(path: &Path) -> Result<LoraCheckpoint> {
    if is_peft_adapter_dir(path) {
        load_peft_adapter(path)
    } else {
        load_lora_checkpoint(path)
    }
}

/// The tensors of `model` that a file with this metadata holds: the base
/// weights selected by `trained_modules` for a file of trained weights, the
/// LoRA adapters otherwise.
fn restorable_params(
    model: &Lfm2Model,
    meta: Option<&LoraMetadata>,
) -> Result<HashMap<String, ferrotensor_autograd::Tensor>> {
    match meta.and_then(|m| m.trained_modules.as_deref()) {
        Some(modules) => select_train_params(model, modules),
        None => Ok(model.named_lora_params()),
    }
}

/// Whether `ckpt` holds trained base weights whose embedding table was also
/// the output head, as `pretrain` ties them: a `full` run that saved no
/// `lm_head.weight`. Training a downloaded tied model gives the head a tensor
/// of its own first, so the `full` file of such a run has one.
fn saved_with_shared_head(ckpt: &LoraCheckpoint) -> bool {
    ckpt.metadata
        .as_ref()
        .and_then(|m| m.trained_modules.as_deref())
        == Some("full")
        && ckpt.tensors.contains_key(EMBED_TOKENS)
        && !ckpt.tensors.contains_key(LM_HEAD)
}

/// The `lm_head.weight` (`[hidden, vocab]`) of a file that
/// [`saved_with_shared_head`]: the transpose of its embedding table.
fn head_from_table(ckpt: &LoraCheckpoint) -> Result<LoraCheckpoint> {
    let (shape, table) = ckpt
        .tensors
        .get(EMBED_TOKENS)
        .ok_or("the checkpoint has no embedding table")?;
    let &[vocab, hidden] = shape.as_slice() else {
        return Err(format!("{EMBED_TOKENS} must be 2-D, got {shape:?}").into());
    };
    let mut head = vec![0.0; table.len()];
    for (row, values) in table.chunks_exact(hidden).enumerate() {
        for (column, &value) in values.iter().enumerate() {
            head[column * vocab + row] = value;
        }
    }
    Ok(LoraCheckpoint {
        tensors: HashMap::from([(LM_HEAD.to_string(), (vec![hidden, vocab], head))]),
        metadata: None,
    })
}

/// Load `path` and copy it into the model: its LoRA tensors, or the trained
/// base weights the file holds.
fn restore_adapter(base: &Loaded, model: &Lfm2Model, path: &Path) -> Result<usize> {
    restore_checkpoint(base, model, &read_adapter(path)?, path)
}

/// Copy the tensors of `ckpt` (read from `path`) into the model.
fn restore_checkpoint(
    base: &Loaded,
    model: &Lfm2Model,
    ckpt: &LoraCheckpoint,
    path: &Path,
) -> Result<usize> {
    ensure_not_empty(ckpt, path)?;
    let mut params = restorable_params(model, ckpt.metadata.as_ref())?;
    // A file of a shared head holds the table once, so a model with a head of
    // its own takes that head from the table.
    let own_head = saved_with_shared_head(ckpt)
        .then(|| params.remove_entry(LM_HEAD))
        .flatten();
    let mut restored = apply_checkpoint(&base.ctx, ckpt, &params)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(head) = own_head {
        restored += apply_checkpoint(&base.ctx, &head_from_table(ckpt)?, &HashMap::from([head]))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    if params.contains_key(EMBED_TOKENS) {
        // The lookup of a frozen table reads a host copy made at build time.
        model.clear_host_embeddings();
    }
    // A fused projection reads an f16 copy of each LoRA `A`.
    model
        .refresh_lora_mirrors(&base.engine)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // Under `--precision f16-mixed` the weights just loaded need new f16 copies.
    model
        .refresh_half_weights(&base.engine)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(restored)
}

/// The environment variable that turns the fused decode projections off
/// (`off`, `0` or `false`), to compare a run with and without them.
const FUSE_DECODE_ENV: &str = "FERROTENSOR_FUSE_DECODE";

/// Whether the value of [`FUSE_DECODE_ENV`] leaves the fused decode
/// projections on: it does unless it names one of the off values.
fn fuse_decode_enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("off" | "0" | "false")
    )
}

/// Stores the q, k and v and the gate and up weights of `model` as one matrix
/// each, so decoding runs fewer kernels. Only `generate`, `chat` and `serve` call it,
/// after the adapter is loaded: `train`, `finetune`, `merge`, `export-gguf`,
/// `export-adapter` and `eval` keep the separate weights.
fn fuse_for_decode(base: &Loaded, model: &mut Lfm2Model) -> Result<()> {
    let value = std::env::var_os(FUSE_DECODE_ENV);
    if !fuse_decode_enabled(value.as_deref().and_then(std::ffi::OsStr::to_str)) {
        return Ok(());
    }
    model
        .enable_fused_decode(&base.engine)
        .map_err(|e| format!("fusing the projections for decoding: {e}"))?;
    // `--profile` lists the time of each kernel by name. The folds remove the
    // `add`, copy and packing rows, so a profiled run keeps them.
    if base.ctx.kernel_timing_mode().is_some() {
        model.set_decode_folds(false, false);
    }
    Ok(())
}

/// Reject a file without tensors. Versions before trained base weights were
/// saved wrote such a file when training with `--train-modules` other than
/// `lora`; nothing in it can be loaded.
fn ensure_not_empty(ckpt: &LoraCheckpoint, path: &Path) -> Result<()> {
    if ckpt.is_empty() {
        return Err(format!(
            "{} holds no tensors (older versions wrote an empty file when training base weights with --train-modules; that run's weights were not saved)",
            path.display()
        )
        .into());
    }
    Ok(())
}

/// The line `eval` and `generate` print after loading `path`.
fn loaded_line(path: &Path, tensors: usize, meta: Option<&LoraMetadata>) -> String {
    match meta.and_then(|m| m.trained_modules.as_deref()) {
        Some(modules) => format!(
            "weights: {} ({tensors} tensors trained with --train-modules {modules})",
            path.display()
        ),
        None => format!("lora:   {} ({tensors} tensors)", path.display()),
    }
}

/// Whether `--resume` can continue a run of `train_modules` from a file with
/// this metadata: a LoRA run needs an adapter file, a run that trains base
/// weights needs the weights of the same modules.
fn check_resume_file(meta: Option<&LoraMetadata>, train_modules: &str) -> Result<()> {
    let lora_run = train_modules.eq_ignore_ascii_case("lora");
    match (meta.and_then(|m| m.trained_modules.as_deref()), lora_run) {
        (None, true) => Ok(()),
        (Some(saved), false) if saved.eq_ignore_ascii_case(train_modules) => Ok(()),
        (Some(saved), true) => Err(format!(
            "it holds base weights trained with --train-modules {saved}, not a LoRA adapter; resume with --train-modules {saved}"
        )
        .into()),
        (Some(saved), false) => Err(format!(
            "it holds base weights trained with --train-modules {saved}, but this run trains {train_modules}"
        )
        .into()),
        (None, false) => Err(format!(
            "it is a LoRA adapter, but --train-modules {train_modules} trains base weights; resume with --train-modules lora"
        )
        .into()),
    }
}

/// What `--resume` makes of the optimizer state it loaded at `step`: an error
/// when no saved moment fits a parameter, a warning when only some do.
fn check_optimizer_load(load: OptimizerLoad, step: usize) -> Result<Option<String>> {
    if load.matched == 0 {
        if step == 0 && load.unused == 0 {
            // Saved before the first optimizer step: there is nothing to restore.
            return Ok(None);
        }
        return Err(format!(
            "none of the {} saved optimizer entries belongs to one of the {} trainable parameters; the state was saved for a different model or --train-modules",
            load.unused, load.missing
        )
        .into());
    }
    if load.is_complete() {
        return Ok(None);
    }
    Ok(Some(format!(
        "optimizer state matched {} parameters; {} start with empty moments and {} saved entries were not used",
        load.matched, load.missing, load.unused
    )))
}

/// The metadata `train` writes next to the tensors it saves: the LoRA
/// settings, or, when base weights train, the modules that trained.
fn saved_metadata(lora: &LoraMetadata, train_modules: &str) -> LoraMetadata {
    if train_modules.eq_ignore_ascii_case("lora") {
        lora.clone()
    } else {
        let mut meta = LoraMetadata::trained_weights(&train_modules.to_ascii_lowercase());
        meta.chat_template = lora.chat_template.clone();
        meta
    }
}

/// The settings stored in an adapter or trained-weights file.
fn adapter_metadata(path: &Path) -> Result<LoraMetadata> {
    read_adapter(path)?.metadata.ok_or_else(|| {
        format!(
            "{} has no LoRA metadata (rank/alpha/targets); it was not written by ferrotensor-cli",
            path.display()
        )
        .into()
    })
}

// ---------------------------------------------------------------------------
// export-adapter

/// Convert an adapter file without loading the model's weights or a GPU.
fn export_adapter(args: ExportAdapterArgs) -> Result<()> {
    let source = open_model(&args.model)?;
    let config = source.config()?;
    // The refusal is the builder's, so the exit code is 2 as for every other
    // command; `export_peft_adapter` repeats it for library callers.
    let family = family_spec(&config)
        .map_err(|e| unmet(format!("{}: {e}", source.config_label().display())))?;
    note_assumed_model_type(&family, false);
    let ckpt = load_lora_checkpoint(&args.lora)?;
    if let Some(modules) = ckpt
        .metadata
        .as_ref()
        .and_then(|m| m.trained_modules.as_deref())
    {
        return Err(format!(
            "{} holds base weights trained with --train-modules {modules}, not a LoRA adapter; there is nothing to export to PEFT",
            args.lora.display()
        )
        .into());
    }
    if ckpt
        .metadata
        .as_ref()
        .is_some_and(|m| m.pissa_base.is_some())
    {
        return Err(unmet(format!(
            "{}: {}",
            args.lora.display(),
            ferrotensor_trainer::peft::PISSA_REFUSAL
        )));
    }
    let base_model = args
        .base_model
        .unwrap_or_else(|| args.model.display().to_string());
    match args.format {
        AdapterFormat::Peft => {
            let export =
                export_peft_adapter(&ckpt, &config, &base_model, &args.output).map_err(|e| {
                    if e.is::<std::io::Error>() || e.is::<serde_json::Error>() {
                        e
                    } else {
                        let msg = e.to_string();
                        let out_prefix = args.output.display().to_string();
                        if msg.starts_with(&out_prefix) {
                            unmet(msg)
                        } else {
                            unmet(format!("{}: {msg}", args.lora.display()))
                        }
                    }
                })?;
            println!(
                "wrote {} ({} tensors, r {}, lora_alpha {}, targets {})",
                args.output.display(),
                export.tensors,
                export.rank,
                export.alpha,
                export.target_modules.join(",")
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Data

pub(crate) fn load_dataset(
    args: &DataArgs,
    tokenizer: &Tokenizer,
    config: &Lfm2Config,
) -> Result<TextDataset> {
    let family = family_spec(config).map_err(|e| unmet(e.to_string()))?;
    load_dataset_with_family(args, tokenizer, config, &family)
}

fn load_dataset_with_family(
    args: &DataArgs,
    tokenizer: &Tokenizer,
    config: &Lfm2Config,
    family: &FamilySpec,
) -> Result<TextDataset> {
    let path = &args.data;
    if !path.is_file() {
        return Err(unmet(format!(
            "dataset file {} does not exist",
            path.display()
        )));
    }
    if args.seq_len < 2 {
        return Err(unmet("--seq-len must be at least 2"));
    }
    // A checkpoint with learned positions (GPT-2) cannot run past its table.
    family
        .check_positions(config, args.seq_len, "--seq-len")
        .map_err(|e| unmet(e.to_string()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if args.loss_mask.is_some() && (args.task != Task::Pretrain || ext != "bin") {
        return Err(unmet(
            "--loss-mask goes with --task pretrain and a packed .bin --data",
        ));
    }
    let chat = !args.no_chat_template;
    let seq = args.seq_len;
    let ds = match (args.task, ext.as_str()) {
        (Task::Sft, "json") => load_json_sft(path, tokenizer, chat, seq)?,
        (Task::Sft, "csv") => csv_rows::load(path, tokenizer, chat, seq)?,
        (Task::Sft, "txt" | "bin") => {
            return Err(unmet(
                "SFT expects .jsonl, .json or .csv with prompt and response; use --task pretrain for .txt/.bin",
            ))
        }
        (Task::Sft, _) => {
            TextDataset::from_jsonl_sft(path, tokenizer, chat, seq).map_err(|e| {
                let message = format!("{}: {e}", path.display());
                // The reader marks a line that does not parse as InvalidData;
                // the caller fixes that file, so it is not a runtime failure.
                if e.kind() == std::io::ErrorKind::InvalidData {
                    unmet(message)
                } else {
                    message.into()
                }
            })?
        }
        (Task::Dpo, _) => {
            return Err(unmet(
                "--task dpo reads preference pairs, not text examples",
            ))
        }
        (Task::Choices, _) => {
            return Err(unmet(CHOICES_IS_EVAL_ONLY))
        }
        (Task::Generate, _) => {
            return Err(unmet(GENERATE_IS_EVAL_ONLY))
        }
        (Task::Pretrain, "bin") => match &args.loss_mask {
            Some(mask_path) => {
                let tokens = TextDataset::read_token_bin(path)?;
                let mask = fs::read(mask_path)
                    .map_err(|e| format!("cannot read {}: {e}", mask_path.display()))?;
                TextDataset::from_packed_tokens_masked(tokens, mask, seq)
                    .map_err(|e| unmet(format!("{}: {e}", mask_path.display())))?
            }
            None => TextDataset::from_token_bin(path, seq)?,
        },
        (Task::Pretrain, "json") => {
            let content = fs::read_to_string(path)?;
            if let Ok(tokens) = serde_json::from_str::<Vec<u32>>(&content) {
                TextDataset::from_packed_tokens(tokens, seq)
            } else if let Ok(lines) = serde_json::from_str::<Vec<String>>(&content) {
                let seqs = lines
                    .iter()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| tokenizer.encode(l))
                    .collect::<std::result::Result<_, _>>()?;
                TextDataset::pack_sequences(seqs, seq)
            } else {
                return Err(unmet(
                    "pretrain .json must be [token ids] or [\"text\", ...]",
                ));
            }
        }
        (Task::Pretrain, _) => {
            let text = fs::read_to_string(path)?;
            let seqs = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| tokenizer.encode(l))
                .collect::<std::result::Result<_, _>>()?;
            TextDataset::pack_sequences(seqs, seq)
        }
    };
    let ds = match args.max_samples {
        Some(n) => ds.truncated(n),
        None => ds,
    };
    if ds.is_empty() {
        let why = if ds.dropped_empty() > 0 && ds.dropped_long() == 0 {
            "every row was empty, or only one token".to_string()
        } else {
            format!("empty, or every prompt is longer than --seq-len {seq}")
        };
        return Err(unmet(format!(
            "{} produced no usable examples ({why})",
            path.display()
        )));
    }
    Ok(ds)
}

/// Why `train` and `finetune` refuse `--task choices`.
const CHOICES_IS_EVAL_ONLY: &str = "--task choices scores answers and is for eval only";

/// Why `train` and `finetune` refuse `--task generate`.
const GENERATE_IS_EVAL_ONLY: &str = "--task generate writes answers and is for eval only";

fn load_json_sft(
    path: &Path,
    tokenizer: &Tokenizer,
    chat: bool,
    seq: usize,
) -> Result<TextDataset> {
    let content = fs::read_to_string(path)?;
    let rows: Vec<SftRow> = serde_json::from_str(&content).map_err(|e| {
        unmet(format!(
            "{}: expected a JSON array of {SFT_ROW_SHAPE} objects: {e}",
            path.display()
        ))
    })?;
    let numbered: Vec<(usize, SftRow)> = rows
        .into_iter()
        .enumerate()
        .map(|(i, row)| (i + 1, row))
        .collect();
    TextDataset::from_sft_rows(numbered, tokenizer, chat, seq)
        .map_err(|e| format!("{}: {e}", path.display()).into())
}

// ---------------------------------------------------------------------------
// eval

/// Token-weighted mean loss over (at most `limit`) examples of `ds`.
async fn evaluate(
    base: &Loaded,
    model: &Lfm2Model,
    ds: &TextDataset,
    limit: usize,
) -> Result<(f32, usize)> {
    let (loss, tokens, _) = evaluate_counted(base, model, ds, limit).await?;
    Ok((loss, tokens))
}

/// Fewest rows of a pass whose projections can run on the cooperative-matrix
/// matmul (the backend's minimum). f16 weights take that kernel, and 4-bit and
/// 8-bit ones with `FERROTENSOR_COOP_QUANT=1`.
const COOP_MIN_ROWS: usize = ferrotensor_backend::COOP_MIN_ROWS as usize;

/// Fewest rows of a pass whose attention can run on the cooperative-matrix
/// flash kernels, whatever the weight type (`FLASH_MIN_ROWS` in the backend).
const FLASH_COOP_MIN_ROWS: usize = 32;

/// Whether a pass of `rows` rows can reach a cooperative-matrix kernel, so its
/// overflow counter is worth reading. A shorter pass with f32 weights runs on
/// the f32 kernels and needs no check or counter readback.
fn coop_may_run(base: &Loaded, rows: usize) -> bool {
    rows >= FLASH_COOP_MIN_ROWS
        || (rows >= COOP_MIN_ROWS && (base.f16_weights || base.engine.coop_quant_active()))
}

/// Whether a coop-fallback warning has been printed in this process.
static COOP_FALLBACK_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The f16 overflow count before a forward that may run on the cooperative-
/// matrix kernels, or `None` when none of them is routed (nothing to guard).
async fn coop_overflows_before(base: &Loaded) -> Result<Option<u64>> {
    if base.engine.coop_matmul_active() || base.engine.flash_coop_active() {
        Ok(Some(base.engine.coop_f16_overflows(&base.ctx).await?))
    } else {
        Ok(None)
    }
}

/// Checks the overflow counter after a forward whose result the host has
/// already read. When the count grew past `before`, the staged f16 values
/// left the f16 range and the cooperative-matrix kernels gave NaN or clamped
/// results for them: this turns those kernels off for the rest of the process,
/// warns once on stderr and returns how many staging threads overflowed, so
/// the caller runs the forward again on the f32 kernels. `None` when nothing
/// overflowed or the kernels were not routed.
async fn coop_overflow_fallback(base: &Loaded, before: Option<u64>) -> Result<Option<u64>> {
    let Some(before) = before else {
        return Ok(None);
    };
    if !(base.engine.coop_matmul_active() || base.engine.flash_coop_active()) {
        return Ok(None);
    }
    let now = base.engine.coop_f16_overflows(&base.ctx).await?;
    let grown = now.saturating_sub(before);
    if grown == 0 {
        return Ok(None);
    }
    base.engine.disable_coop();
    if !COOP_FALLBACK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "warning: {grown} values went past the f16 range in the cooperative-matrix \
             kernels; they are off for the rest of this run and the forward pass is \
             run again on the f32 kernels (set FERROTENSOR_EXPERIMENTAL=0 to start \
             without them)"
        );
    }
    Ok(Some(grown))
}

/// The loss and token count of [`evaluate`], and how many f16 overflows made
/// an example run again on the f32 kernels.
async fn evaluate_counted(
    base: &Loaded,
    model: &Lfm2Model,
    ds: &TextDataset,
    limit: usize,
) -> Result<(f32, usize, u64)> {
    let mut loss_sum = 0.0f64;
    let mut tokens = 0usize;
    let mut overflows = 0u64;
    for ex in ds.iter_examples().take(limit) {
        let before = coop_overflows_before(base).await?;
        let scored = loop {
            let scored = score_example(base, model, &ex).await?;
            match coop_overflow_fallback(base, before).await? {
                Some(grown) => overflows += grown,
                None => break scored,
            }
        };
        if let Some((loss, n)) = scored {
            loss_sum += loss as f64 * n as f64;
            tokens += n;
        }
    }
    if tokens == 0 {
        Ok((f32::NAN, 0, overflows))
    } else {
        Ok(((loss_sum / tokens as f64) as f32, tokens, overflows))
    }
}

/// The summed loss and the token count of one example.
async fn score_example(
    base: &Loaded,
    model: &Lfm2Model,
    ex: &ferrotensor_trainer::TrainingExample,
) -> Result<Option<(f32, usize)>> {
    // As in training, only the supervised positions reach the head, in chunks
    // within the head memory bound, so no example holds its whole logits on
    // the GPU or reads them to the host.
    Ok(supervised_head_loss(
        model,
        &base.engine,
        &ex.input_ids,
        &ex.target_ids,
        &ex.loss_mask,
        base.head_memory
            .unwrap_or_else(|| default_head_memory_limit(model.lm_head.out_features())),
    )?)
}

/// Scores held-out preference pairs during `train --task dpo`, prints the
/// means, appends them to `metrics.jsonl` and returns the DPO loss.
#[expect(
    clippy::too_many_arguments,
    reason = "one call site per eval moment, each a plain value of the run"
)]
fn dpo_eval_line(
    base: &Loaded,
    model: &Lfm2Model,
    pairs: &[PreferencePair],
    beta: f32,
    limit: usize,
    step: usize,
    when: &str,
    metrics: Option<&mut fs::File>,
) -> Result<f32> {
    let (means, tokens) = dpo::eval_means(base, model, pairs, beta, limit)?;
    eprintln!(
        "eval {when}: dpo loss {:.4} accuracy {:.3} rewards {:+.4} / {:+.4} ({tokens} tokens)",
        means.loss, means.reward_accuracy, means.rewards_chosen, means.rewards_rejected
    );
    if let Some(metrics) = metrics {
        writeln!(
            metrics,
            "{}",
            serde_json::json!({
                "step": step, "eval_loss": means.loss,
                "eval_rewards_chosen": means.rewards_chosen,
                "eval_rewards_rejected": means.rewards_rejected,
                "eval_reward_accuracy": means.reward_accuracy,
            })
        )?;
    }
    Ok(means.loss as f32)
}

async fn eval(args: EvalArgs) -> Result<()> {
    if args.data.task == Task::Generate {
        return eval_generate::eval(&args).await;
    }
    if args.data.task == Task::Choices {
        return eval_tasks::eval(&args).await;
    }
    // A preference file is read before the model loads, so a bad one fails
    // without a GPU.
    let preferences = if args.data.task == Task::Dpo {
        preflight_model_family(&args.model)?;
        Some(dpo::read_records(&args.data)?)
    } else {
        None
    };
    let mut base = load_base(&args.model, KernelTiming::Off).await?;
    base.head_memory = args.head_memory_mib.map(head_memory_bytes);
    if let Some(records) = &preferences {
        return dpo::eval(&args, &base, records);
    }
    let ds = load_dataset_with_family(&args.data, &base.tokenizer, &base.config, &base.family)?;
    let model = build_with_adapter(&base, args.lora.as_deref())?;
    let t = Instant::now();
    let (loss, tokens, f16_overflows) = evaluate_counted(&base, &model, &ds, usize::MAX).await?;
    let summary = EvalSummary {
        examples: ds.len(),
        tokens,
        loss,
        perplexity: Some(loss.exp()),
        seconds: t.elapsed().as_secs_f32(),
        f16_overflows: Some(f16_overflows),
        dpo: None,
    };
    if args.json {
        return print_json(&summary);
    }
    println!(
        "eval: {} examples, {tokens} tokens, loss {loss:.4}, perplexity {:.3} ({:.1}s)",
        summary.examples,
        loss.exp(),
        summary.seconds
    );
    Ok(())
}

/// What `eval --json` prints. With no supervised tokens the loss is NaN,
/// which serializes as null.
#[derive(serde::Serialize, Debug)]
struct EvalSummary {
    examples: usize,
    tokens: usize,
    loss: f32,
    /// Left out for `--task dpo`, whose loss is not a perplexity.
    #[serde(skip_serializing_if = "Option::is_none")]
    perplexity: Option<f32>,
    seconds: f32,
    /// Staging threads that went past the f16 range in the cooperative-matrix
    /// kernels, which made an example run again on the f32 kernels; 0 when
    /// none did. Left out for `--task dpo`, which has no such guard.
    #[serde(skip_serializing_if = "Option::is_none")]
    f16_overflows: Option<u64>,
    /// The reward means of `--task dpo`; left out for other tasks.
    #[serde(flatten)]
    dpo: Option<dpo::DpoRecord>,
}

// ---------------------------------------------------------------------------
// generate

async fn generate(args: GenerateArgs) -> Result<()> {
    if let Some(input) = qwen4_run::detect(&args.model.model)? {
        return qwen4_run::generate(args, input).await;
    }
    if args.qwen4.read_ahead() != ReadAheadArg::Off {
        return Err(unmet("--read-ahead is for qwen4_moe models only"));
    }
    if args.qwen4.fast {
        return Err(unmet("--fast is for qwen4_moe models only"));
    }
    if args.trace.is_some() || args.dump_layers.is_some() {
        return Err(unmet(
            "--trace and --dump-layers are for qwen4_moe models only",
        ));
    }
    let base = load_base(&args.model, profile_report::kernel_timing(args.profile)).await?;
    let mut model = build_with_adapter(&base, args.lora.as_deref())?;
    if !args.no_kv_cache {
        fuse_for_decode(&base, &mut model)?;
    }
    let mut sampler = args.sampling.sampler()?;
    let (mut prompt, fallback_note) = build_generate_prompt(
        &base.tokenizer,
        &base.config,
        args.raw,
        args.system.as_deref(),
        &args.prompt,
    )?;
    if let Some(note) = fallback_note {
        eprintln!("{note}");
    }
    let mut max_new = args.sampling.max_new();
    if let Some(limit) = base.config.max_position_embeddings {
        let fits = new_tokens_within(limit, prompt.ids.len(), max_new).ok_or_else(|| {
            unmet(format!(
                "the prompt is {} tokens, longer than the model's {limit} positions",
                prompt.ids.len()
            ))
        })?;
        if fits < max_new {
            eprintln!(
                "lowered --max-new-tokens from {max_new} to {fits} to fit the model's {limit} positions"
            );
            max_new = fits;
        }
    }
    let mut cache = if args.no_kv_cache {
        None
    } else {
        DecodeCache::new(
            &base,
            &model,
            prompt.ids.len().saturating_add(max_new),
            args.kv_cache.dtype(),
        )
    };
    let kv_cache = cache.is_some();
    args.speculate.explain_unused(sampler.is_greedy(), kv_cache);
    let mut text = String::new();
    if args.profile {
        // Kernels from loading the model are timed by this wait, not the prefill.
        base.ctx.try_synchronize()?;
    }
    let start = profile_report::GpuMark::now(&base.ctx);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    prompt.cancel = Some(Arc::clone(&cancel));
    let mut write_err: Option<std::io::Error> = None;
    let decoded = generate_tokens(
        &base,
        &model,
        &prompt,
        max_new,
        &mut sampler,
        cache.as_mut(),
        args.speculate.max_draft(),
        |delta| {
            text.push_str(delta);
            if write_err.is_none() {
                if let Err(err) = stream_text(delta, args.json) {
                    write_err = Some(err);
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        },
    )
    .await?;
    if let Some(err) = write_err {
        return Err(err.into());
    }
    stream_text("\n", args.json)?;
    let mut summary = GenerateSummary::new(text, prompt.ids.len(), &decoded, kv_cache);
    eprintln!("{}", summary.stats_line());
    if args.profile {
        summary.profile = Some(profile_report::generate_report(
            &base.ctx,
            &start,
            &decoded.after_prefill,
            decoded.decode_steps,
        ));
    }
    if args.json {
        print_json(&summary)?;
    }
    Ok(())
}

/// What `generate --json` prints.
#[derive(serde::Serialize, Debug)]
struct GenerateSummary {
    text: String,
    prompt_tokens: usize,
    new_tokens: usize,
    /// Decode speed after the prompt; NaN (null) when no decode step ran.
    tokens_per_second: f32,
    prefill_seconds: f32,
    kv_cache: bool,
    /// Staging threads that went past the f16 range in the cooperative-matrix
    /// kernels of the prompt's pass, which then ran again on the f32 kernels;
    /// 0 when none did.
    f16_overflows: u64,
    /// Guessed tokens that went into a pass of `--speculate`; 0 without it.
    draft_tokens_proposed: usize,
    /// Guessed tokens that were the model's own pick.
    draft_tokens_accepted: usize,
    /// With `--profile`: the GPU work of the prefill and of a decode step.
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<serde_json::Value>,
}

impl GenerateSummary {
    fn new(text: String, prompt_tokens: usize, decoded: &Decoded, kv_cache: bool) -> Self {
        let tokens_per_second = if decoded.decode_steps == 0 {
            f32::NAN
        } else {
            decoded.decode_steps as f32 / decoded.decode.as_secs_f32().max(1e-6)
        };
        Self {
            text,
            prompt_tokens,
            new_tokens: decoded.new_tokens,
            tokens_per_second,
            prefill_seconds: decoded.prefill.as_secs_f32(),
            kv_cache,
            f16_overflows: decoded.f16_overflows,
            draft_tokens_proposed: decoded.draft_proposed,
            draft_tokens_accepted: decoded.draft_accepted,
            profile: None,
        }
    }

    /// The line `generate` and `chat` print to stderr after a reply.
    fn stats_line(&self) -> String {
        let speed = if self.tokens_per_second.is_nan() {
            "no decode step".to_string()
        } else {
            format!("{:.1} tok/s", self.tokens_per_second)
        };
        let drafts = if self.draft_tokens_proposed == 0 {
            String::new()
        } else {
            format!(
                ", {} of {} draft tokens accepted",
                self.draft_tokens_accepted, self.draft_tokens_proposed
            )
        };
        format!(
            "[{} prompt + {} new tokens, prefill {:.2}s, {speed}, kv cache {}{drafts}]",
            self.prompt_tokens,
            self.new_tokens,
            self.prefill_seconds,
            if self.kv_cache { "on" } else { "off" }
        )
    }
}

/// How many of `max_new` tokens fit after a prompt of `prompt_len` tokens in
/// a context of `limit` positions; `None` when the prompt alone is longer
/// than `limit`.
fn new_tokens_within(limit: usize, prompt_len: usize, max_new: usize) -> Option<usize> {
    limit.checked_sub(prompt_len).map(|room| room.min(max_new))
}

/// A KV cache and the token ids whose keys and values it holds, at positions
/// `0..ids.len()`.
struct DecodeCache {
    kv: KVCache,
    capacity: usize,
    max_capacity: Option<usize>,
    ids: Vec<u32>,
}

impl DecodeCache {
    /// An empty cache for `capacity` positions, stored as `dtype` where the
    /// device and the layer shape allow it; `None` when the model has conv
    /// blocks.
    fn new(base: &Loaded, model: &Lfm2Model, capacity: usize, dtype: KvCacheDtype) -> Option<Self> {
        model
            .new_kv_cache_with(&base.engine, capacity, dtype)
            .map(|kv| Self {
                kv,
                capacity,
                max_capacity: None,
                ids: Vec::new(),
            })
    }

    /// How many tokens of `prompt` the cache holds, at most all but the last, whose logits a
    /// reply needs.
    fn holds(&self, prompt: &[u32]) -> usize {
        // Keys and values at a position depend only on the tokens up to it,
        // so they stay valid for any prompt with the same prefix.
        let common = self.ids.iter().zip(prompt).take_while(|(a, b)| a == b);
        common.count().min(prompt.len().saturating_sub(1))
    }

    /// Keeps the cached ids that `prompt` starts with, leaving at least the
    /// last prompt token to run for its logits, and makes room for `len`
    /// positions. Returns how many prompt tokens the cache holds.
    fn reuse(&mut self, base: &Loaded, prompt: &[u32], len: usize) -> usize {
        let keep = self.holds(prompt);
        self.ids.truncate(keep);
        if len > self.capacity {
            let doubled = 2 * self.capacity;
            let max_pos = base.config.max_position_embeddings;
            let limit = max_pos.into_iter().chain(self.max_capacity).min();
            let capacity = limit.map_or(doubled, |l| doubled.min(l)).max(len);
            let grow = |old: &UnifiedTensor| {
                // The new tensor keeps the stored type; the copy is of bytes.
                let shape = [1, capacity, old.shape[2]];
                let new = if old.dtype == DType::FP16 {
                    UnifiedTensor::zeros_f16(&base.ctx, &shape)
                } else {
                    UnifiedTensor::zeros(&base.ctx, &shape)
                };
                base.engine.copy_tensor(&base.ctx, old, &new, 0);
                new
            };
            for layer in &mut self.kv.layers {
                *layer = KVCacheLayer {
                    key: grow(&layer.key),
                    value: grow(&layer.value),
                };
            }
            self.capacity = capacity;
        }
        keep
    }

    /// Logits of the last of `ids`, which follow the cached ids; the keys and
    /// values of all of `ids` join the cache. `ids` must not be empty.
    fn feed(
        &mut self,
        base: &Loaded,
        model: &Lfm2Model,
        ids: &[u32],
    ) -> ferrotensor_autograd::Tensor {
        let pos = self.ids.len();
        let logits = model.forward_last_row(&base.engine, ids, pos, Some(&mut self.kv));
        self.ids.extend_from_slice(ids);
        logits
    }
}

/// Prompt token ids and the token ids that end the reply to them.
#[derive(Default)]
struct Prompt {
    ids: Vec<u32>,
    stop: Vec<u32>,
    /// Strings that end the reply once the text streamed so far holds one,
    /// as the stop sequences of `serve` do. The token that completes the
    /// string is the last one decoded, and the caller drops the string.
    stop_text: Vec<String>,
    /// A flag the caller sets to end the reply early, as `serve` does when
    /// the client goes away.
    cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// Builds the prompt for `ferrotensor generate`, returning an optional stderr
/// note when formatting fell back to ChatML because the tokenizer neither
/// provided a released Jinja template nor contained recognized markers.
fn build_generate_prompt(
    tokenizer: &Tokenizer,
    config: &Lfm2Config,
    raw: bool,
    system: Option<&str>,
    text: &str,
) -> Result<(Prompt, Option<&'static str>)> {
    if raw {
        let ids = tokenizer.encode(text)?;
        return Ok((Prompt::raw(tokenizer, config, ids), None));
    }
    let note = (!tokenizer.has_any_chat_template()).then_some(
        "note: tokenizer defines no chat template; formatting prompt as ChatML (pass --raw to send the prompt unchanged)",
    );
    let ids = tokenizer.encode_conversation(system, &[text])?;
    Ok((Prompt::for_model_chat(tokenizer, config, ids), note))
}

impl Prompt {
    /// A prompt used as is: the reply ends at the tokenizer's EOS, an
    /// `eos_token_id` of the config or `<|endoftext|>`.
    fn raw(tokenizer: &Tokenizer, config: &Lfm2Config, ids: Vec<u32>) -> Self {
        let mut stop = vec![tokenizer.eos_token_id];
        stop.extend(&config.eos_token_ids);
        stop.extend(
            tokenizer
                .hf_tokenizer
                .as_ref()
                .and_then(|t| t.token_to_id("<|endoftext|>")),
        );
        Self {
            ids,
            stop,
            stop_text: Vec::new(),
            cancel: None,
        }
    }

    /// A prompt in the ChatML template, as [`Prompt::for_template`] makes it.
    #[cfg(test)]
    fn chatml(tokenizer: &Tokenizer, config: &Lfm2Config, ids: Vec<u32>) -> Self {
        Self::for_template(
            tokenizer,
            config,
            ferrotensor_loader::ChatTemplate::ChatMl,
            ids,
        )
    }

    /// A prompt in a chat template: the reply also ends at the template's
    /// stop token, which closes the assistant turn even when the config names
    /// another EOS.
    fn for_template(
        tokenizer: &Tokenizer,
        config: &Lfm2Config,
        template: ferrotensor_loader::ChatTemplate,
        ids: Vec<u32>,
    ) -> Self {
        let mut prompt = Self::raw(tokenizer, config, ids);
        prompt
            .stop
            .extend(tokenizer.vocab.get(template.stop_token()));
        prompt
    }

    /// A prompt formatted with the model's released Jinja chat template when
    /// present, otherwise with the tokenizer's detected template (or ChatML).
    fn for_model_chat(tokenizer: &Tokenizer, config: &Lfm2Config, ids: Vec<u32>) -> Self {
        if tokenizer.has_released_chat_template() {
            let mut prompt = Self::raw(tokenizer, config, ids);
            for id in tokenizer.released_chat_stop_tokens() {
                if !prompt.stop.contains(&id) {
                    prompt.stop.push(id);
                }
            }
            if let Some(builtin) = tokenizer.chat_template() {
                if let Some(&id) = tokenizer.vocab.get(builtin.stop_token()) {
                    if !prompt.stop.contains(&id) {
                        prompt.stop.push(id);
                    }
                }
            }
            prompt
        } else {
            Self::for_template(tokenizer, config, tokenizer.chat_template_or_chatml(), ids)
        }
    }

    /// Whether the caller set the cancel flag.
    fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether the reply ends after the text `emitted` so far: it holds a
    /// stop string, or the caller set the cancel flag.
    #[cfg(test)]
    fn halted(&self, emitted: &str) -> bool {
        earliest_stop_text(emitted, &self.stop_text).is_some() || self.cancelled()
    }
}

/// The byte index where the first of the `stops` strings starts in `text`;
/// an empty string never matches.
fn earliest_stop_text(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop.as_str()))
        .min()
}

/// What [`generate_tokens`] did.
#[derive(Default)]
struct Decoded {
    new_tokens: usize,
    /// Prompt tokens taken from the cache rather than run.
    cached_tokens: usize,
    /// Time to run the prompt and read back its logits.
    prefill: Duration,
    /// GPU work totals when the prefill's logits were read.
    after_prefill: profile_report::GpuMark,
    /// Tokens picked after the first: one-token forward passes after the
    /// prompt, or with `--speculate` the picks of passes of several rows.
    decode_steps: usize,
    /// Time from the end of the prefill to the last new token.
    decode: Duration,
    /// Guessed tokens that went into a pass; 0 without `--speculate`.
    draft_proposed: usize,
    /// Guessed tokens that were the model's own pick.
    draft_accepted: usize,
    /// Staging threads of the prompt's pass that went past the f16 range, so
    /// the pass ran again on the f32 kernels; 0 when none did.
    f16_overflows: u64,
}

/// Sample up to `max_new` tokens after `prompt`, streaming decoded text to
/// `emit`. With `cache`, only the prompt tokens it does not already hold are
/// run.
///
/// Greedy decoding with a cache and `draft_tokens` above 0 runs
/// [`decode_speculative`], which checks guessed tokens with one pass each and
/// keeps the ones the model would have picked. Without it, greedy decoding
/// with a cache on a model whose next token can be looked up on the GPU runs
/// [`decode_ahead`], which records each step before the id of the step before
/// it is read. Sampling with a temperature, a run without a cache and every
/// other model take the loop below, which reads each id before it records the
/// next step. The speculative loop does not record steps ahead: it reads the
/// ids of every pass before it builds the next one, because the guesses of
/// that pass depend on them.
///
/// # Errors
/// [`Unmet`] when `prompt` is empty.
#[expect(
    clippy::too_many_arguments,
    reason = "the model, the prompt, the sampler, the cache, the draft length and the output each need an argument"
)]
async fn generate_tokens(
    base: &Loaded,
    model: &Lfm2Model,
    prompt: &Prompt,
    max_new: usize,
    sampler: &mut Sampler,
    cache: Option<&mut DecodeCache>,
    draft_tokens: usize,
    emit: impl FnMut(&str),
) -> Result<Decoded> {
    let d = draft_tokens;
    let fut = generate_with(
        base, model, prompt, max_new, sampler, cache, d, None, emit, None,
    );
    fut.await
}

type StepHook<'a> = Option<&'a mut dyn FnMut(Option<u32>) -> bool>;

#[expect(clippy::too_many_arguments, reason = "generation inputs and step hook")]
async fn generate_with(
    base: &Loaded,
    model: &Lfm2Model,
    prompt: &Prompt,
    max_new: usize,
    sampler: &mut Sampler,
    mut cache: Option<&mut DecodeCache>,
    draft_tokens: usize,
    prefill_chunk: Option<usize>,
    mut emit: impl FnMut(&str),
    mut on_step: StepHook<'_>,
) -> Result<Decoded> {
    if prompt.ids.is_empty() {
        return Err(unmet("the prompt encodes to no tokens"));
    }
    let mut tokens = prompt.ids.clone();
    let mut generated: Vec<u32> = Vec::new();
    let start = Instant::now();
    let cached_tokens = cache.as_deref_mut().map_or(0, |c| {
        c.reuse(base, &prompt.ids, prompt.ids.len().saturating_add(max_new))
    });
    let mut f16_overflows = 0u64;
    if let (Some(chunk), Some(c)) = (prefill_chunk.filter(|&n| n > 0), cache.as_deref_mut()) {
        while prompt.ids.len().saturating_sub(c.ids.len()) > chunk {
            let from = c.ids.len();
            let cb = if coop_may_run(base, chunk) {
                coop_overflows_before(base).await?
            } else {
                None
            };
            loop {
                drop(no_grad(|| {
                    c.feed(base, model, &prompt.ids[from..from + chunk])
                }));
                base.ctx.try_synchronize()?;
                let Some(g) = coop_overflow_fallback(base, cb).await? else {
                    break;
                };
                f16_overflows += g;
                c.ids.truncate(from);
            }
            if on_step.as_deref_mut().is_some_and(|f| !f(None)) {
                return Ok(Decoded {
                    cached_tokens,
                    prefill: start.elapsed(),
                    after_prefill: profile_report::GpuMark::now(&base.ctx),
                    f16_overflows,
                    ..Default::default()
                });
            }
        }
    }
    let prompt_from = cache.as_deref().map_or(0, |c| c.ids.len());
    // A prompt pass of fewer rows than the coop kernels take runs on the f32
    // kernels, so it needs no overflow check and no counter readbacks.
    let prompt_rows = if cache.is_some() {
        prompt.ids.len() - prompt_from
    } else {
        tokens.len()
    };
    let coop_before = if coop_may_run(base, prompt_rows) {
        coop_overflows_before(base).await?
    } else {
        None
    };
    let speculate = draft_tokens > 0 && cache.is_some() && sampler.is_greedy();
    let ahead = !speculate
        && cache.is_some()
        && sampler.is_greedy()
        && model.supports_token_buffer(&base.engine);
    // The prompt's pass is the one that can run on the cooperative-matrix
    // kernels (one-token passes are too short for them). When their f16
    // staging overflowed, the pass runs again on the f32 kernels.
    let (mut next, first_picks) = loop {
        let logits = no_grad(|| match cache.as_deref_mut() {
            Some(c) => c.feed(base, model, &prompt.ids[prompt_from..]),
            None => last_row_logits(base, model, &tokens),
        });
        let (next, first_picks) = if ahead {
            let picks = argmax_buffer(base, &logits.data);
            let ids = picks.to_vec(&base.ctx).await?;
            (ids.last().map_or(0, |id| id.to_bits()), Some(picks))
        } else {
            (sample_last_row(base, sampler, &logits.data).await?, None)
        };
        match coop_overflow_fallback(base, coop_before).await? {
            Some(grown) => {
                f16_overflows += grown;
                if let Some(c) = cache.as_deref_mut() {
                    // The keys and values of the rerun overwrite the same positions.
                    c.ids.truncate(prompt_from);
                }
            }
            None => break (next, first_picks),
        }
    };
    let prefill = start.elapsed();
    let after_prefill = profile_report::GpuMark::now(&base.ctx);
    let decode_start = Instant::now();
    if let Some(c) = cache.as_deref_mut().filter(|_| speculate) {
        let mut drafter = NgramDrafter::default();
        for &token in &prompt.ids {
            drafter.push(token);
        }
        let plan = Plan {
            max_new,
            max_draft: draft_tokens,
        };
        let run = decode_speculative(
            base,
            model,
            prompt,
            plan,
            c,
            (&mut drafter, next),
            &mut emit,
        )
        .await?;
        return Ok(Decoded {
            new_tokens: run.new_tokens,
            cached_tokens,
            prefill,
            after_prefill,
            decode_steps: run.decode_steps,
            decode: decode_start.elapsed(),
            draft_proposed: run.proposed,
            draft_accepted: run.accepted,
            f16_overflows: f16_overflows + run.f16_overflows,
        });
    }
    if let (Some(picks), Some(c)) = (first_picks, cache.as_deref_mut()) {
        let first = (picks, next);
        let (new_tokens, decode_steps) =
            decode_ahead(base, model, prompt, max_new, c, first, &mut emit, on_step)?;
        return Ok(Decoded {
            new_tokens,
            cached_tokens,
            prefill,
            after_prefill,
            decode_steps,
            decode: decode_start.elapsed(),
            draft_proposed: 0,
            draft_accepted: 0,
            f16_overflows,
        });
    }
    let mut chars = reply_text::ReplyChars::default();
    let mut decode_steps = 0;
    while generated.len() < max_new {
        if prompt.stop.contains(&next) {
            break;
        }
        generated.push(next);
        tokens.push(next);
        let halted = match on_step.as_deref_mut() {
            Some(f) => !f(Some(next)),
            None => chars.step(&base.tokenizer.decode(&generated)?, prompt, &mut emit),
        };
        // Nothing would sample from the logits after the last token, or
        // after a stop string or a cancel: the token is not fed, as at
        // `max_new`.
        if generated.len() == max_new || halted {
            break;
        }
        let logits = no_grad(|| match cache.as_deref_mut() {
            Some(c) => c.feed(base, model, &[next]),
            None => last_row_logits(base, model, &tokens),
        });
        next = sample_last_row(base, sampler, &logits.data).await?;
        decode_steps += 1;
    }
    if on_step.is_none() {
        chars.finish(&mut emit);
    }
    Ok(Decoded {
        new_tokens: generated.len(),
        cached_tokens,
        prefill,
        after_prefill,
        decode_steps,
        decode: decode_start.elapsed(),
        draft_proposed: 0,
        draft_accepted: 0,
        f16_overflows,
    })
}

/// A decode step that has been recorded and submitted: the GPU buffer that
/// holds the id it picks, and the copy of that id to the host.
struct AheadStep {
    picks: UnifiedTensor,
    read: PendingReadback,
}

/// Records and submits the one-token pass of the token whose id is in the GPU
/// buffer `token`, at position `pos`, then the argmax of its logits and the
/// copy of the picked id to the host. The id never reaches the host before the
/// pass: the embedding row is gathered on the GPU.
fn issue_step(
    base: &Loaded,
    model: &Lfm2Model,
    kv: &mut KVCache,
    pos: usize,
    token: &UnifiedTensor,
) -> Result<AheadStep> {
    let logits = no_grad(|| model.forward_token_buffer(&base.engine, token, pos, Some(kv)))?;
    let picks = argmax_buffer(base, &logits.data);
    let read = picks.start_readback(&base.ctx);
    Ok(AheadStep { picks, read })
}

/// The greedy loop of [`generate_tokens`] for a cache: the step after token
/// `k` is recorded and submitted before the id of token `k` is read, so the
/// GPU has the next step queued while the host waits for an id and reads it a
/// step behind. `first` is the GPU buffer and the host value of the id the
/// prompt's pass picked, which the caller has already read. Returns the
/// number of tokens streamed and the number of ids read after the first.
///
/// A stop token is seen one step late, after the step that fed it was
/// recorded. That step is dropped: `cache` keeps the ids the loop that reads
/// every id first would leave, the prompt and the generated tokens it fed,
/// and the slot the extra step wrote lies past them, where the next step
/// writes again. A step is recorded only while a token is still to come, so a
/// run that reaches `max_new` records the steps of the other loop and no more.
///
/// # Errors
/// When the tokenizer cannot decode the reply, a readback fails, or the pass
/// cannot gather its embedding.
#[expect(clippy::too_many_arguments, reason = "greedy decode and step hook")]
fn decode_ahead(
    base: &Loaded,
    model: &Lfm2Model,
    prompt: &Prompt,
    max_new: usize,
    cache: &mut DecodeCache,
    first: (UnifiedTensor, u32),
    emit: &mut impl FnMut(&str),
    mut on_step: StepHook<'_>,
) -> Result<(usize, usize)> {
    let (mut token, mut next) = first;
    let held = cache.ids.len();
    // Steps recorded so far; the next one writes position `held + issued`.
    let mut issued = 0;
    let mut generated: Vec<u32> = Vec::new();
    let mut chars = reply_text::ReplyChars::default();
    let mut decode_steps = 0;
    let mut recorded: Option<AheadStep> = None;
    let mut stopped = false;
    while generated.len() < max_new {
        if prompt.stop.contains(&next) {
            stopped = true;
            break;
        }
        generated.push(next);
        let halted = match on_step.as_deref_mut() {
            Some(f) => !f(Some(next)),
            None => chars.step(&base.tokenizer.decode(&generated)?, prompt, emit),
        };
        // Nothing would pick a token after the last one, or after a stop
        // string or a cancel. The loop ends as at `max_new`: the step that
        // fed this token wrote a slot past the cache ids, which the next
        // step writes again.
        if generated.len() == max_new || halted {
            break;
        }
        // The step that picks the token after `next`: recorded by the last
        // turn, except in the first.
        let step = match recorded.take() {
            Some(step) => step,
            None => {
                let pos = held + issued;
                issued += 1;
                issue_step(base, model, &mut cache.kv, pos, &token)?
            }
        };
        // The step after that, recorded before the id of this one is read.
        if generated.len() + 1 < max_new {
            let pos = held + issued;
            issued += 1;
            recorded = Some(issue_step(base, model, &mut cache.kv, pos, &step.picks)?);
        }
        let ids = step.read.finish(&base.ctx)?;
        next = ids.last().map_or(0, |id| id.to_bits());
        token = step.picks;
        decode_steps += 1;
    }
    if on_step.is_none() {
        chars.finish(emit);
    }
    // The tokens a step fed: all of them after a stop token, which the loop
    // that reads first feeds before it samples the stop, and all but the last
    // at `max_new`.
    let fed = if stopped {
        generated.len()
    } else {
        generated.len().saturating_sub(1)
    };
    cache.ids.extend_from_slice(&generated[..fed]);
    Ok((generated.len(), decode_steps))
}

/// Logits of the last of `tokens`, a whole pass without a KV cache, with the
/// head run on that position alone. `tokens` must not be empty.
fn last_row_logits(
    base: &Loaded,
    model: &Lfm2Model,
    tokens: &[u32],
) -> ferrotensor_autograd::Tensor {
    let last = tokens.len().saturating_sub(1) as u32;
    model.forward_head_rows(&base.engine, tokens, None, &[last])
}

/// A GPU buffer with the index of the largest value of every row of `logits`
/// `[.., vocab]`, one `u32` per row.
fn argmax_buffer(base: &Loaded, logits: &UnifiedTensor) -> UnifiedTensor {
    let rows = logits.shape.iter().product::<usize>() / base.config.vocab_size;
    let picks = UnifiedTensor::empty(&base.ctx, &[rows]);
    base.engine.argmax_rows(&base.ctx, logits, &picks);
    picks
}

/// The token `sampler` picks from the last row of `logits` `[.., vocab]`.
/// Greedy decoding takes the argmax on the GPU and reads back token ids, not
/// the logits.
async fn sample_last_row(
    base: &Loaded,
    sampler: &mut Sampler,
    logits: &UnifiedTensor,
) -> Result<u32> {
    let vocab = base.config.vocab_size;
    if sampler.is_greedy() {
        let picks = argmax_buffer(base, logits).to_vec(&base.ctx).await?;
        return Ok(picks.last().map_or(0, |id| id.to_bits()));
    }
    let host = logits.to_vec(&base.ctx).await?;
    Ok(sampler.sample(&host[host.len() - vocab..]))
}

// ---------------------------------------------------------------------------
// train

/// Parameter name of the token embedding table.
const EMBED_TOKENS: &str = "model.embed_tokens.weight";

/// Parameter name of the output head's weight.
const LM_HEAD: &str = "lm_head.weight";

pub(crate) fn select_train_params(
    model: &Lfm2Model,
    modules: &str,
) -> Result<HashMap<String, ferrotensor_autograd::Tensor>> {
    let mode = modules.to_ascii_lowercase();
    let params: HashMap<_, _> = if mode == "lora" {
        model.named_lora_params()
    } else {
        model
            .named_params()
            .into_iter()
            .filter(|(n, _)| module_matches(&mode, n))
            .collect()
    };
    if params.is_empty() {
        return Err(format!("--train-modules {modules} selects no parameters").into());
    }
    Ok(params)
}

fn param_count(params: &HashMap<String, ferrotensor_autograd::Tensor>) -> usize {
    params
        .values()
        .map(|t| t.data.shape.iter().product::<usize>())
        .sum()
}

fn state_path_for(adapter: &Path) -> PathBuf {
    let name = adapter
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lora_adapters.safetensors");
    adapter.with_file_name(format!("{name}.state.json"))
}

/// Which frozen base weights a run stored at 8 bits. `--q8-weights` takes
/// every linear weight, so there is no selection to record.
#[derive(serde::Serialize, Debug, Clone, PartialEq, Eq)]
struct Q8Record {
    /// Number of weight tensors stored at 8 bits.
    tensors: usize,
}

/// What `train --json` prints at the end of a run. A loss that was never
/// measured is NaN, which serializes as null.
#[derive(serde::Serialize, Debug)]
struct TrainSummary {
    steps: usize,
    first_loss: Option<f32>,
    final_loss: f32,
    eval_loss_before: Option<f32>,
    eval_loss_after: Option<f32>,
    /// Peak of the GPU buffers Ferrotensor tracks, without the driver context.
    measured_peak_mib: u64,
    seconds: f32,
    out_dir: PathBuf,
    /// `None` on ranks other than 0, which save nothing.
    adapter: Option<PathBuf>,
    /// The base weights stored at 4 bits; left out without `--q4-weights`.
    #[serde(skip_serializing_if = "Option::is_none")]
    q4_weights: Option<Q4Record>,
    /// The base weights stored at 8 bits; left out without `--q8-weights`.
    #[serde(skip_serializing_if = "Option::is_none")]
    q8_weights: Option<Q8Record>,
    /// The dynamic loss scaler; left out unless matmuls ran on f16
    /// cooperative matrices.
    #[serde(skip_serializing_if = "Option::is_none")]
    loss_scaler: Option<LossScalerRecord>,
    /// Weights that kept an f16 copy under `--precision f16-mixed`; left out
    /// in f32.
    #[serde(skip_serializing_if = "Option::is_none")]
    f16_tensors: Option<usize>,
    /// What the matmul autotuner did; left out unless `FERROTENSOR_AUTOTUNE`
    /// turned it on for this run.
    #[serde(skip_serializing_if = "Option::is_none")]
    autotune: Option<AutotuneRecord>,
    /// The reward means of the last logged window of `--task dpo`; left out
    /// for other tasks.
    #[serde(flatten)]
    dpo: Option<dpo::DpoRecord>,
    /// The step that was kept and whether `--patience` ended the run; left
    /// out without `--keep-best`.
    #[serde(flatten)]
    keep_best: Option<keep_best::Record>,
    /// What the run used, for the model card of `finetune`.
    #[serde(skip)]
    used: model_card::RunUsed,
}

/// What the cooperative-matrix autotuner did during a run.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct AutotuneRecord {
    /// `"on"` or `"retune"`.
    mode: &'static str,
    /// Time spent on trials: the host time compiling their kernels plus the
    /// GPU time of their dispatches, which also did the step's work.
    seconds: f64,
    /// Products timed and settled in this run.
    shapes_tuned: usize,
    /// Products that took their choice from the cache file.
    shapes_cached: usize,
    /// Products whose trial had not settled by the end of the run.
    shapes_open: usize,
    /// Products whose trial was still open at the end of the run and settled
    /// then on the candidates timed so far.
    shapes_settled_at_end: usize,
    /// Whether the time budget stopped a product from starting a trial.
    budget_exhausted: bool,
    /// The cache file; null when no location is known.
    cache_file: Option<PathBuf>,
}

impl From<ferrotensor_backend::AutotuneReport> for AutotuneRecord {
    fn from(report: ferrotensor_backend::AutotuneReport) -> Self {
        Self {
            mode: report.mode,
            seconds: report.seconds,
            shapes_tuned: report.shapes_tuned,
            shapes_cached: report.shapes_cached,
            shapes_open: report.shapes_open,
            shapes_settled_at_end: report.shapes_settled_at_end,
            budget_exhausted: report.budget_exhausted,
            cache_file: report.cache_file,
        }
    }
}

/// Where dynamic loss scaling ended up at the end of a run.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
struct LossScalerRecord {
    /// The final loss scale.
    scale: f32,
    /// Optimizer steps skipped because a gradient overflowed.
    skipped_steps: u64,
    /// Staging threads (per workgroup) that met an input past the f16 range.
    f16_overflows: u64,
}

/// Whether the batches of an SFT run are cut from examples sorted by length.
/// Other tasks keep the plain shuffle: packed pretraining rows have one
/// length, and a run of several processes does not shuffle.
pub(crate) fn length_buckets_on(args: &TrainArgs, distributed: bool) -> bool {
    !args.no_length_buckets && args.data.task == Task::Sft && !distributed
}

/// Selects trainable parameters, freezes unselected base weights, sorts them
/// in deterministic legacy order, and tags them in the memory tracker.
pub(crate) fn prepare_train_params(
    model: Lfm2Model,
    train_modules: &str,
    lora_on: bool,
) -> Result<(
    Lfm2Model,
    HashMap<String, ferrotensor_autograd::Tensor>,
    Vec<ferrotensor_autograd::Tensor>,
)> {
    let named_params = select_train_params(&model, train_modules)?;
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
    Ok((model, named_params, train_params))
}

/// Builds the configured optimizer (including LoRA+ scaling when requested),
/// shared between `train_with_flag` and `--autotune-plan` trials.
pub(crate) fn build_training_optimizer(
    args: &TrainArgs,
    engine: Arc<ComputeEngine>,
    named_params: &HashMap<String, ferrotensor_autograd::Tensor>,
    quiet: bool,
) -> Result<Box<dyn ferrotensor_autograd::Optimizer>> {
    if let Some(ratio) = args.lora_plus_ratio {
        if args.optimizer != pretrain::OptimizerKind::Adamw {
            return Err(unmet(format!(
                "--lora-plus-ratio needs the adamw optimizer, not {}",
                args.optimizer.state_kind()
            )));
        }
        let b_params: Vec<_> = named_params
            .iter()
            .filter(|(name, _)| lora_variants::is_lora_b(name))
            .map(|(_, t)| t.clone())
            .collect();
        if b_params.is_empty() {
            return Err(unmet(
                "--lora-plus-ratio is set, but no lora_B matrix is among the parameters that train \
                 (check --lora-targets)",
            ));
        }
        let mut adamw = ferrotensor_autograd::AdamW::new(engine, args.lr);
        adamw.weight_decay = args.weight_decay;
        adamw.beta2 = args.adam_beta2;
        adamw.set_lr_scale(&b_params, ratio).map_err(unmet)?;
        if !quiet {
            eprintln!(
                "lora+:  {} B matrices train at {ratio} x the learning rate",
                b_params.len()
            );
        }
        Ok(Box::new(adamw))
    } else {
        pretrain::build_optimizer(
            args.optimizer,
            engine,
            args.lr,
            &args.muon,
            args.weight_decay,
            args.adam_beta2,
            named_params,
        )
    }
}

/// Builds the SFT [`DataLoader`] with the exact shuffle, seed, and
/// length-bucketing configuration used by training.
pub(crate) fn build_sft_loader(
    dataset: TextDataset,
    batch_size: usize,
    pad_token_id: u32,
    args: &TrainArgs,
    distributed: bool,
) -> DataLoader<TextDataset> {
    let mut loader =
        DataLoader::new_with_pad_token(dataset, batch_size, !distributed, pad_token_id)
            .with_seed(args.seed);
    if length_buckets_on(args, distributed) {
        loader = loader.with_length_buckets();
    }
    loader
}

/// The optimizer steps a run plans: `--max-steps`, or those that the sequences
/// of all its epochs fill, the last one with what is left. Processes share the
/// `examples`, and each plans for the largest share, that of rank 0, so that
/// all of them follow one schedule.
///
/// `unfilled` sequences were missing in the steps of a finished run that goes
/// on with more epochs.
pub(crate) fn planned_steps(
    args: &TrainArgs,
    examples: usize,
    micro_per_step: usize,
    unfilled: usize,
) -> usize {
    let whole_epochs = || {
        let share = examples.div_ceil(args.world_size.max(1));
        let sequences = share.saturating_mul(args.epochs.max(1));
        sequences.saturating_add(unfilled).div_ceil(micro_per_step)
    };
    args.max_steps.unwrap_or_else(whole_epochs).max(1)
}

/// The warmup steps and the learning-rate schedule of a run of `total_steps`,
/// which ends at a tenth of `--lr`. A run of one step has all of `--lr`: the
/// cosine would start at its end.
fn lr_schedule(args: &TrainArgs, total_steps: usize) -> (usize, Box<WarmupCosineScheduler>) {
    let warmup = args.warmup_steps.min(total_steps.saturating_sub(1));
    let last = if total_steps == 1 { 1.0 } else { 0.1 };
    let schedule = WarmupCosineScheduler::new(args.lr, args.lr * last, warmup, total_steps);
    (warmup, Box::new(schedule))
}

/// Configures a [`Trainer`] with the scheduler, clipping, length-bucket padding,
/// deferred loss readback, dynamic loss scaler, and dropout seed used by training.
#[expect(
    clippy::too_many_arguments,
    reason = "shared Trainer constructor ensuring exact parity between train_with_flag and autotune trials"
)]
pub(crate) fn configure_trainer(
    model: Lfm2Model,
    optimizer: Box<dyn ferrotensor_autograd::Optimizer>,
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
    args: &TrainArgs,
    grad_accum: usize,
    micro_per_step: usize,
    total_steps: usize,
    mixed: bool,
    head_memory: Option<u64>,
) -> Trainer {
    let mut trainer = Trainer::new(model, optimizer, ctx, engine.clone())
        .with_grad_accum_steps(micro_per_step)
        .with_fused_optim(args.fused.enabled(grad_accum))
        .with_clip_grad_norm(args.grad_clip)
        .with_lr_scheduler(lr_schedule(args, total_steps).1)
        .with_deferred_loss_readback();
    trainer.head_memory_limit = head_memory;
    if let Some(tokens) = args.length_bucket {
        trainer = trainer.with_length_bucket(usize::try_from(tokens).unwrap_or(usize::MAX));
    }
    if mixed {
        trainer = trainer.with_grad_scaler(GradScaler::new());
    }
    trainer.dropout_seed = args.seed;
    trainer
}

/// Whether the loss scaler skipped every step so far, for gradients that
/// overflowed. Its scale is lower now, so such a run goes over its data once
/// more: with few rows it has no later step that would learn from them.
fn only_skipped(step: usize, trainer: &Trainer) -> bool {
    step == 0 && trainer.scaler.is_some() && trainer.stall_guard.skipped() > 0
}

/// Runs `train` and returns its summary.
async fn train(args: TrainArgs) -> Result<TrainSummary> {
    let interrupted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let summary =
        train_with_options(args, &interrupted, true, &Preemption::default(), true).await?;
    print_next(&summary.used.next);
    Ok(summary)
}

/// Prints the commands a run ends with, none for a run that has no advice.
pub(crate) fn print_next(commands: &[String]) {
    if !commands.is_empty() {
        eprintln!("next:");
    }
    for command in commands {
        eprintln!("  {command}");
    }
}

/// Runs `train` after the caller (`finetune`) has already emitted any
/// omitted-`model_type` note.
pub(crate) async fn train_without_family_note(args: TrainArgs) -> Result<TrainSummary> {
    let interrupted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    train_with_options(args, &interrupted, true, &Preemption::default(), false).await
}

/// [`train`] with the flag its loop reads after every optimizer step: when it
/// is set, the loop saves as `--save-every` does and ends with
/// [`Interrupted`]. `catch_signals` makes a SIGINT set it, once the model is
/// loaded and the loop is about to start, and SIGTERM and SIGUSR1 set
/// `preemption`, after which the loop saves at the end of the next
/// micro-batch and ends with [`Preempted`].
#[cfg(test)]
async fn train_with_flag(
    args: TrainArgs,
    interrupted: &Arc<std::sync::atomic::AtomicBool>,
    catch_signals: bool,
    preemption: &Preemption,
) -> Result<TrainSummary> {
    train_with_options(args, interrupted, catch_signals, preemption, true).await
}

async fn train_with_options(
    mut args: TrainArgs,
    interrupted: &Arc<std::sync::atomic::AtomicBool>,
    catch_signals: bool,
    preemption: &Preemption,
    note_model_type: bool,
) -> Result<TrainSummary> {
    args.apply_lite();
    hold_out::validate(args.hold_out, args.data.task)?;
    if let Some(rows) = args.hold_out {
        args.eval_samples = rows.get();
    }
    keep_best::validate(
        args.keep_best,
        args.patience,
        args.eval_data.is_some() || args.hold_out.is_some(),
        args.eval_every,
        args.world_size,
    )?;
    if args.batch_size == 0 || args.grad_accum == 0 || args.lora_rank == 0 {
        return Err(unmet(
            "--batch-size, --grad-accum and --lora-rank must be positive",
        ));
    }
    if args.data.task == Task::Choices {
        return Err(unmet(CHOICES_IS_EVAL_ONLY));
    }
    if args.data.task == Task::Generate {
        return Err(unmet(GENERATE_IS_EVAL_ONLY));
    }
    pretrain::check_adam_beta2(args.adam_beta2)?;
    pretrain::check_muon(args.optimizer, &args.muon, args.lr)?;
    lora_variants::validate(
        args.rslora,
        args.lora_plus_ratio,
        args.train_modules.eq_ignore_ascii_case("lora"),
    )?;
    lora_variants::validate_init(
        args.lora_init,
        args.train_modules.eq_ignore_ascii_case("lora"),
        args.model.q4_weights,
        args.model.q8_weights,
        args.data.task == Task::Dpo,
        args.world_size,
    )?;
    if args.lora_init == lora_variants::LoraInit::Pissa {
        refuse_pissa_family(&args.model)?;
    }
    if args.world_size == 0 || args.rank >= args.world_size {
        return Err(unmet(format!(
            "--rank {} must be below --world-size {}",
            args.rank, args.world_size
        )));
    }
    let distributed = args.world_size > 1;
    if distributed && args.resume.is_some() {
        return Err(unmet("--resume is not supported with --world-size > 1 yet"));
    }
    let is_root = args.rank == 0;
    // Taken over before the model loads, so that a preemption during the load
    // stops the run after its first micro-batch instead of killing it.
    // Several processes cannot resume, so they keep the default.
    if catch_signals && !distributed {
        preemption.listen()?;
    }

    // Preference files are read before the model loads, so a bad file or an
    // unsupported flag fails without a GPU.
    let dpo_task = args.data.task == Task::Dpo;
    let dpo_beta = args.data.dpo_beta;
    let (dpo_records, dpo_eval_records) = if dpo_task {
        if args.model.q8_weights {
            return Err(unmet(
                "--task dpo does not run on --q8-weights base weights yet: use f16 or f32 base weights",
            ));
        }
        dpo::check_train(
            args.train_modules.eq_ignore_ascii_case("lora"),
            args.world_size,
        )?;
        preflight_model_family(&args.model)?;
        let eval_records = match &args.eval_data {
            Some(path) => {
                let mut eval_args = args.data.clone();
                eval_args.data = path.clone();
                eval_args.max_samples = Some(args.eval_samples);
                Some(dpo::read_records(&eval_args)?)
            }
            None => None,
        };
        (Some(dpo::read_records(&args.data)?), eval_records)
    } else {
        (None, None)
    };

    let mut base = load_base_opts(
        &args.model,
        profile_report::kernel_timing(args.profile),
        false,
        note_model_type,
    )
    .await?;
    base.head_memory = args.head_memory_mib.map(head_memory_bytes);
    let limits = base.ctx.device.limits();
    finetune::check_binding(&args, &base.config, limits.max_storage_buffer_binding_size)?;
    let (mut dataset, dropped_long, dropped_empty, pairs, eval_ds, eval_pairs) = if dpo_task {
        let pairs = match &dpo_records {
            Some(records) => dpo::build_pairs(
                records,
                &args.data,
                &base.tokenizer,
                &base.config,
                &base.family,
            )?,
            None => Vec::new(),
        };
        let eval_pairs = match &dpo_eval_records {
            Some(records) => {
                let mut eval_args = args.data.clone();
                if let Some(path) = &args.eval_data {
                    eval_args.data = path.clone();
                }
                eval_args.max_samples = Some(args.eval_samples);
                Some(dpo::build_pairs(
                    records,
                    &eval_args,
                    &base.tokenizer,
                    &base.config,
                    &base.family,
                )?)
            }
            None => None,
        };
        (TextDataset::new(), 0, 0, pairs, None, eval_pairs)
    } else {
        let dataset =
            load_dataset_with_family(&args.data, &base.tokenizer, &base.config, &base.family)?;
        let dropped_long = dataset.dropped_long();
        let dropped_empty = dataset.dropped_empty();
        if dropped_long > 0 {
            let noun = if dropped_long == 1 { "row" } else { "rows" };
            eprintln!(
                "note:   skipped {dropped_long} {noun} from {} whose prompt did not fit --seq-len {}",
                args.data.data.display(),
                args.data.seq_len
            );
        }
        if dropped_empty > 0 {
            let noun = if dropped_empty == 1 { "row" } else { "rows" };
            eprintln!(
                "note:   skipped {dropped_empty} {noun} from {} (empty, or only one token)",
                args.data.data.display()
            );
        }
        let eval_ds = match &args.eval_data {
            Some(path) => {
                let mut eval_args = args.data.clone();
                eval_args.data = path.clone();
                eval_args.max_samples = Some(args.eval_samples);
                let ds = load_dataset_with_family(
                    &eval_args,
                    &base.tokenizer,
                    &base.config,
                    &base.family,
                )?;
                let eval_dropped = ds.dropped_long();
                if eval_dropped > 0 {
                    let noun = if eval_dropped == 1 { "row" } else { "rows" };
                    eprintln!(
                        "note:   skipped {eval_dropped} {noun} from {} whose prompt did not fit --seq-len {}",
                        path.display(),
                        eval_args.seq_len
                    );
                }
                let eval_empty = ds.dropped_empty();
                if eval_empty > 0 {
                    let noun = if eval_empty == 1 { "row" } else { "rows" };
                    eprintln!(
                        "note:   skipped {eval_empty} {noun} from {} (empty, or only one token)",
                        path.display()
                    );
                }
                Some(ds)
            }
            None => None,
        };
        let (dataset, eval_ds) = match args.hold_out {
            Some(rows) => {
                let (rest, held_out) = hold_out::split(&dataset, rows)?;
                (rest, Some(held_out))
            }
            None => (dataset, eval_ds),
        };
        (
            dataset,
            dropped_long,
            dropped_empty,
            Vec::new(),
            eval_ds,
            None,
        )
    };
    // Sequences (SFT) or preference pairs (DPO) of one pass over the data.
    let examples = if dpo_task { pairs.len() } else { dataset.len() };

    let lora_on = args.train_modules.eq_ignore_ascii_case("lora");
    let adapter_path = args.save_lora.clone().unwrap_or_else(|| {
        args.out.join(if lora_on {
            "lora_adapters.safetensors"
        } else {
            "trained_weights.safetensors"
        })
    });
    let last_path = keep_best::last_path_for(&adapter_path);
    let pissa_on = args.lora_init == lora_variants::LoraInit::Pissa;
    // The file to resume is read now: a PiSSA adapter says which residual
    // base weights it was trained on, and the model must be built on them.
    if let Some(asked) = args.resume.clone() {
        let asks_adapter = same_checkpoint_path(&asked, &adapter_path);
        let asks_last = args.keep_best && same_checkpoint_path(&asked, &last_path);
        checkpointing::finish_save(&asked)?;
        if args.keep_best && (asks_adapter || asks_last) {
            if !asks_adapter {
                checkpointing::finish_save(&adapter_path)?;
            }
            if !asks_last {
                checkpointing::finish_save(&last_path)?;
            }
        }
        if !asked.exists() {
            if asks_last && adapter_path.is_file() {
                eprintln!(
                    "note:   {} was not saved yet; continuing from {}",
                    asked.display(),
                    adapter_path.display()
                );
                args.resume = Some(adapter_path.clone());
            } else if args.keep_best && asks_adapter && last_path.is_file() {
                eprintln!(
                    "note:   {} was not saved yet; continuing from {}",
                    asked.display(),
                    last_path.display()
                );
                args.resume = Some(last_path.clone());
            } else if asks_adapter || asks_last {
                eprintln!(
                    "note:   {} was not saved yet; starting from step 0",
                    asked.display()
                );
                args.resume = None;
            }
        }
    }
    let resume_file = match &args.resume {
        Some(path) => Some(read_adapter(path)?),
        None => None,
    };
    let resumed_pissa_base = resume_file
        .as_ref()
        .and_then(|f| f.metadata.as_ref())
        .and_then(|m| m.pissa_base.clone());
    let targets = if lora_on {
        with_weights(&base, |weights| {
            lora_targets(
                &base,
                weights,
                args.lora_targets.as_deref(),
                resume_file.as_ref().and_then(|f| f.metadata.as_ref()),
                &TRAIN_LORA_TARGETS,
            )
        })??
    } else {
        Vec::new()
    };
    if let (Some(path), Some(_)) = (&args.resume, &resume_file) {
        if let Some(why) =
            lora_variants::resume_init_error(args.lora_init, resumed_pissa_base.is_some())
        {
            return Err(unmet(format!("{}: {why}", path.display())));
        }
    }
    let adapter_text = adapter_path.to_string_lossy();
    let ends_with_dot_dir =
        adapter_text == "." || adapter_text.ends_with("/.") || adapter_text.ends_with("\\.");
    if adapter_path.as_os_str().is_empty()
        || adapter_text.ends_with(std::path::is_separator)
        || ends_with_dot_dir
        || adapter_path.file_name().is_none()
        || adapter_path.is_dir()
    {
        return Err(unmet(format!(
            "cannot write {}: path must name a file, not a directory",
            adapter_path.display()
        )));
    }
    let adapter_parent = adapter_path.parent().filter(|d| !d.as_os_str().is_empty());
    let check_creatable = |dir: &Path| -> Result<()> {
        if dir.as_os_str().is_empty() {
            return Err(unmet("cannot create output directory: path is empty"));
        }
        if let Some(anc) = dir
            .ancestors()
            .find(|p| !p.as_os_str().is_empty() && p.exists())
        {
            if !anc.is_dir() {
                return Err(unmet(format!(
                    "cannot create {}: {} is not a directory",
                    dir.display(),
                    anc.display()
                )));
            }
        }
        Ok(())
    };
    if let Some(dir) = adapter_parent {
        check_creatable(dir)?;
    }
    check_creatable(&args.out)?;
    if let Some(dir) = adapter_parent {
        fs::create_dir_all(dir)
            .map_err(|e| unmet(format!("cannot create {}: {e}", dir.display())))?;
    }
    fs::create_dir_all(&args.out)
        .map_err(|e| unmet(format!("cannot create {}: {e}", args.out.display())))?;
    let residual_path = pissa_on.then(|| lora_variants::residual_path_for(&adapter_path));
    let trained_chat_template = if args.data.task != Task::Pretrain && !args.data.no_chat_template {
        Some(base.tokenizer.chat_template_or_chatml().slug().to_string())
    } else {
        Some("none".to_string())
    };
    let meta = LoraMetadata {
        rank: args.lora_rank,
        alpha: lora_variants::stored_alpha(args.lora_alpha, args.lora_rank, args.rslora),
        target_modules: targets.clone(),
        trained_modules: None,
        pissa_base: residual_path.clone(),
        chat_template: trained_chat_template,
    };
    // PiSSA: factor the targeted weights, or take the residual weights of the
    // adapter that is resumed. `fresh_residual` is the file to remove when
    // the run fails before it can use it.
    let mut pissa_init = None;
    let mut fresh_residual = None;
    if let Some(residual) = &residual_path {
        if let Some(saved) = &resumed_pissa_base {
            copy_residual(saved, residual)?;
        } else {
            // The state of an earlier run in the same place goes first: a
            // resume of this run must not load it over the new residual.
            let state = state_path_for(&adapter_path);
            for stale in [moments_path(&state), state] {
                if stale.is_file() {
                    fs::remove_file(&stale)
                        .map_err(|e| format!("cannot remove {}: {e}", stale.display()))?;
                }
            }
            let started = Instant::now();
            let prepared = with_weights(&base, |weights| {
                pissa::prepare(weights, &targets, args.lora_rank, meta.alpha, residual)
            })?
            .map_err(unmet)?;
            eprintln!(
                "pissa:  {} weights factored at rank {} in {:.1} s, residual base weights in {}",
                prepared.modules,
                args.lora_rank,
                started.elapsed().as_secs_f32(),
                residual.display()
            );
            pissa_init = Some(prepared.tensors);
            fresh_residual = Some(residual.clone());
        }
    }
    let mut memory = args.memory_report.map(|steps| {
        let json = is_root.then(|| args.out.join(memory_report::FILE_NAME));
        memory_report::MemoryReportRun::start(&base.ctx, steps, json)
    });
    let model = {
        let _tag = base.ctx.memory().scope(MemoryCategory::BaseWeights);
        // A resumed run keeps the one table it was trained with.
        let shared_head = !lora_on
            && (args.shared_head || resume_file.as_ref().is_some_and(saved_with_shared_head));
        let saved = lora_on.then_some(&meta);
        let built = build_model_sharing(&base, saved, !lora_on, shared_head).and_then(|model| {
            if let (Some(tensors), Some(residual)) = (pissa_init.take(), &residual_path) {
                let init = LoraCheckpoint {
                    tensors,
                    metadata: None,
                };
                restore_checkpoint(&base, &model, &init, residual)
                    .map_err(|e| unmet(format!("--lora-init pissa: {e}")))?;
                // The adapter file that pairs with the new residual file is
                // written at once, so an older adapter in the same place never
                // meets a residual it was not trained on.
                pollster::block_on(save_lora_checkpoint(
                    &base.ctx,
                    &adapter_path,
                    &model.named_lora_params(),
                    Some(&meta),
                ))?;
            }
            Ok(model)
        });
        match built {
            Ok(model) => model,
            Err(e) => {
                if let Some(path) = &fresh_residual {
                    remove_residual(path);
                }
                return Err(e);
            }
        }
    };
    let q4_weights = q4_record(&base, &model);
    let q8_weights = q8_record(&base, &model);
    let (model, named_params, train_params) =
        prepare_train_params(model, &args.train_modules, lora_on)?;

    if let Some(m) = memory.as_mut() {
        m.after_load()?;
    }
    let saved_meta = saved_metadata(&meta, &args.train_modules);
    let state_path = state_path_for(&adapter_path);

    // Data-parallel sharding: each rank trains on a disjoint slice.
    if distributed {
        let idx = ferrotensor_trainer::distributed::shard_indices(
            dataset.len(),
            args.rank,
            args.world_size,
        );
        dataset = dataset.select(&idx);
    }

    let micro_per_step = args.batch_size * args.grad_accum;
    let total_steps = planned_steps(&args, examples, micro_per_step, 0);

    let mut model = model.with_block_checkpointing(args.checkpoint_blocks);
    if args.checkpoint_blocks {
        eprintln!("block checkpointing: on");
    }
    let mixed = args.precision == pretrain::Precision::F16Mixed;
    let mut f16_tensors = None;
    if mixed {
        // The f32 weights stay the masters: the optimizer, the checkpoints
        // and the gradients are f32, and only the matmuls read the copies.
        let made = model.enable_half_weights(&base.engine).map_err(unmet)?;
        if made == 0 {
            return Err(unmet(
                "--precision f16-mixed found no trainable f32 weight to keep an f16 copy of",
            ));
        }
        eprintln!(
            "precision: f16-mixed, {made} weights have an f16 copy (f32 master weights, f32 accumulation), dynamic loss scaling on"
        );
        f16_tensors = Some(made);
    }
    let cached_cal = ferrotensor_backend::load_default_calibration_cache(&base.ctx);
    if let Some(flash) = args.flash_override.as_ref() {
        tune::apply_flash_choice(&base.engine, flash);
    } else {
        tune::apply_calibrated_flash(&base.engine, cached_cal.as_ref());
    }
    if lora_on {
        // The switches are read here, once, for the whole run, honoring explicit
        // env overrides first and calibrated Probe 4 rules when unset.
        let rows = args.batch_size * args.data.seq_len;
        let gate_up_width = 2 * base.config.intermediate_size;
        let fuse_choice = args
            .fuse_override
            .unwrap_or_else(|| tune::default_fuse_choice(rows, gate_up_width, cached_cal.as_ref()));
        let (qkv, gate_up) = model.enable_fused_projections_with(
            &base.engine,
            FusedMode::Auto,
            fuse_choice,
            rows,
        )?;
        if qkv + gate_up > 0 {
            eprintln!(
                "fused projections: {} groups (q/k/v {qkv}, gate/up {gate_up})",
                qkv + gate_up
            );
        }
    }
    let optimizer = build_training_optimizer(&args, base.engine.clone(), &named_params, false)?;
    if args.rslora {
        eprintln!(
            "rslora: scale alpha / sqrt(rank) = {} (stored alpha {})",
            lora_variants::file_scale(meta.alpha, meta.rank),
            meta.alpha
        );
    }
    let mut trainer = configure_trainer(
        model,
        optimizer,
        base.ctx.clone(),
        base.engine.clone(),
        &args,
        args.grad_accum,
        micro_per_step,
        total_steps,
        mixed,
        base.head_memory,
    );
    if base.engine.coop_matmul_active() {
        // The matmuls round activations and gradients to f16, so small
        // gradients need the loss scaled up to stay representable.
        eprintln!(
            "matmuls: f16 cooperative matrices ({}=0 turns them off), dynamic loss scaling on",
            ferrotensor_backend::adapters::EXPERIMENTAL_ENV
        );
    }
    if distributed {
        let sync_dir = args
            .sync_dir
            .clone()
            .unwrap_or_else(|| args.out.join("grad_sync"));
        let cfg = FileGradSyncConfig::new(args.world_size, args.rank, sync_dir)?
            .with_max_wait(Duration::from_secs(600));
        trainer = trainer.with_file_grad_sync(cfg);
    }

    let sup = if dpo_task {
        pairs
            .iter()
            .map(PreferencePair::supervised_tokens)
            .sum::<usize>()
    } else {
        dataset.supervised_tokens()
    };
    // What fixes the micro-batches and their order: a checkpoint's position in
    // the data is taken up only by a run with the same one.
    let mut data_digest = Digest::default();
    if dpo_task {
        pairs.iter().for_each(|pair| pair.digest(&mut data_digest));
    } else {
        dataset.digest(&mut data_digest);
    }
    let hold_out_rows = args.hold_out.map(std::num::NonZeroUsize::get);
    let hold_out_digest = hold_out_rows.and_then(|_| {
        eval_ds.as_ref().map(|ds| {
            let mut digest = Digest::default();
            ds.digest(&mut digest);
            digest.finish()
        })
    });
    let shape = RunShape {
        task: args.data.task.as_str().to_string(),
        batch_size: args.batch_size,
        sequences_per_step: micro_per_step,
        length_buckets: length_buckets_on(&args, distributed),
        examples,
        supervised_tokens: sup,
        data_digest: data_digest.finish(),
    };
    // The tensors a checkpoint holds: the adapters of a LoRA run, or exactly
    // the base weights that train.
    let saved_params = |trainer: &Trainer| {
        if lora_on {
            trainer.model.named_lora_params()
        } else {
            named_params.clone()
        }
    };

    // Resume: adapter or trained base weights, optimizer moments, step counter,
    // position in the data and open accumulation window.
    let mut start_step = 0usize;
    let mut resumed_state_step: Option<usize> = None;
    let mut resumed_position: Option<Position> = None;
    // What --keep-best had found when the resumed checkpoint was written.
    let mut resumed_keep: Option<KeepBestState> = None;
    if let (Some(resume), Some(file)) = (&args.resume, &resume_file) {
        ensure_not_empty(file, resume)?;
        check_resume_file(file.metadata.as_ref(), &args.train_modules)
            .map_err(|e| format!("{}: {e}", resume.display()))?;
        if let Some(saved) = file.metadata.as_ref().filter(|m| m.rank > 0) {
            if lora_on {
                if let Some(message) = lora_variants::resume_scale_error(
                    saved.alpha,
                    saved.rank,
                    args.lora_alpha,
                    args.lora_rank,
                    args.rslora,
                ) {
                    return Err(unmet(format!("{}: {message}", resume.display())));
                }
                let (was, now) = (
                    lora_variants::file_scale(saved.alpha, saved.rank),
                    lora_variants::file_scale(meta.alpha, meta.rank),
                );
                if (was - now).abs() > 1e-5 * was.abs().max(now.abs()) {
                    eprintln!(
                        "warning: {} was trained at scale {was}, this run uses {now} \
                         (--lora-alpha or --lora-rank differ)",
                        resume.display()
                    );
                }
            }
        }
        let n = restore_checkpoint(&base, &trainer.model, file, resume)?;
        let resume_state = state_path_for(resume);
        if resume_state.is_file() {
            let ckpt = TrainingCheckpoint::load(&resume_state)?;
            ckpt.training_state.validate_resume(
                &args.train_modules,
                args.data.task.as_str(),
                args.data.seq_len,
                &args.model.model.display().to_string(),
            )?;
            if let Some(saved) = &ckpt.optimizer_state {
                if saved.kind() != args.optimizer.state_kind() {
                    return Err(unmet(format!(
                        "{} holds the state of {}, and this run uses --optimizer {}; \
                         pass the optimizer of the first run",
                        resume_state.display(),
                        saved.kind(),
                        args.optimizer.state_kind()
                    )));
                }
            }
            lora_variants::check_resume_ratio(
                ckpt.training_state.lora_plus_ratio,
                args.lora_plus_ratio,
            )
            .map_err(|e| unmet(format!("{}: {e}", resume_state.display())))?;
            pretrain::check_resume_precision(&ckpt.training_state.precision, args.precision)
                .map_err(|e| unmet(format!("{}: {e}", resume_state.display())))?;
            hold_out::check_resume(
                ckpt.training_state.hold_out,
                ckpt.training_state.hold_out_digest,
                hold_out_rows,
                hold_out_digest,
            )
            .map_err(|e| unmet(format!("{}: {e}", resume_state.display())))?;
            if let Some(mut opt) = ckpt.optimizer_state.clone() {
                upgrade_optimizer_names(&mut opt, &named_params);
                let _tag = base.ctx.memory().scope(MemoryCategory::OptimizerState);
                let load = trainer
                    .optimizer
                    .load_state(&base.ctx, &named_params, &opt)
                    .map_err(|e| format!("optimizer state in {}: {e}", resume_state.display()))?;
                let verdict = check_optimizer_load(load, ckpt.training_state.step)
                    .map_err(|e| format!("optimizer state in {}: {e}", resume_state.display()))?;
                if let Some(warning) = verdict {
                    log::warn!("{}: {warning}", resume_state.display());
                }
            }
            if let (Some(scaler), Some(saved)) =
                (trainer.scaler.as_mut(), ckpt.grad_scaler_state.as_ref())
            {
                scaler.load_checkpoint(saved);
            }
            resumed_keep = ckpt.keep_best;
            start_step = ckpt.training_state.step;
            resumed_state_step = Some(start_step);
            args.seed = ckpt.training_state.seed;
            trainer.set_optimizer_steps(start_step);
            let run = read_state(&resume_state)?;
            let position = match &run {
                Some(run) => serde_json::from_value::<Option<Position>>(run.position.clone())
                    .map_err(|e| format!("position in {}: {e}", resume_state.display()))?,
                None => None,
            };
            match (run, position) {
                (Some(run), Some(position)) if position.shape == shape => {
                    let params = saved_params(&trainer);
                    trainer.restore(&run.trainer, &run.gradients, &params)?;
                    resumed_position = Some(position);
                }
                _ => eprintln!(
                    "warning: {} has no position in the data that this run can use (it was saved \
                     by 0.7.6 or earlier, or with other data or batch settings), so the run goes on \
                     at step {start_step} by skipping the data of those steps, not bit for bit like \
                     an uninterrupted run",
                    resume.display()
                ),
            }
        } else {
            hold_out::check_resume(None, None, hold_out_rows, hold_out_digest)
                .map_err(|e| unmet(format!("{}: {e}", resume.display())))?;
            if trainer.model.layers.iter().any(|l| {
                matches!(&l.op, ferrotensor_graph::lfm::Lfm2LayerOp::Attention(a) if a.dropout_prob > 0.0)
            }) {
                eprintln!(
                    "warning: no training state at {}, so the step counter is not restored: \
                     attention-dropout masks restart from step 0 (seeded by --seed {}) \
                     instead of continuing the original run's sequence",
                    resume_state.display(),
                    args.seed
                );
            }
        }
        eprintln!(
            "resume: {} ({n} tensors), continuing at step {start_step}",
            resume.display()
        );
    }
    // A finished run that goes on with more epochs has a smaller step behind
    // it, so it takes more steps than its sequences fill. Past the last epoch
    // a run repeats its data and keeps its plan.
    let unfilled = resumed_position
        .as_ref()
        .filter(|p| p.epoch < args.epochs.max(1))
        .map_or(0, |p| {
            let taken = p.epoch * examples + (p.batches * args.batch_size).min(examples);
            let steps = usize::try_from(trainer.stall_guard.windows()).unwrap_or(usize::MAX);
            let filled = steps.saturating_mul(micro_per_step) + trainer.step_in_accum;
            filled.saturating_sub(taken)
        });
    let total_steps = planned_steps(&args, examples, micro_per_step, unfilled);
    let (warmup, schedule) = lr_schedule(&args, total_steps);
    if unfilled > 0 {
        trainer.lr_scheduler = Some(schedule);
        trainer.set_optimizer_steps(start_step);
    }
    // Attention-dropout masks follow the run seed (restored on resume).
    trainer.dropout_seed = args.seed;

    if dpo_task {
        eprintln!("dpo:    beta {dpo_beta}, the reference is the base model with the adapter off");
    }
    eprintln!(
        "data:   {} examples ({} task), {} supervised tokens, seq-len {}",
        examples,
        args.data.task.as_str(),
        sup,
        args.data.seq_len
    );
    eprintln!(
        "train:  {} ({} trainable params), lr {} warmup {} cosine, {} steps x {} sequences",
        args.train_modules,
        param_count(&named_params),
        args.lr,
        warmup,
        total_steps,
        micro_per_step
    );

    let metrics_path = args.out.join("metrics.jsonl");
    let mut metrics = open_training_metrics(
        &metrics_path,
        is_root,
        args.resume.is_some(),
        resumed_state_step,
    )?;
    if is_root && args.resume.is_none() && args.memory_report.is_none() {
        memory_report::remove_old(&args.out)?;
    }

    let eval_loss_before = match (&eval_ds, &eval_pairs) {
        (Some(ds), _) => {
            let (loss, tokens) = evaluate(&base, &trainer.model, ds, args.eval_samples).await?;
            eprintln!(
                "eval before: loss {loss:.4} ppl {:.3} ({tokens} tokens)",
                loss.exp()
            );
            if let Some(metrics) = metrics.as_mut() {
                writeln!(
                    metrics,
                    "{}",
                    serde_json::json!({"step": start_step, "eval_loss": loss})
                )?;
            }
            Some(loss)
        }
        (None, Some(held_out)) => Some(dpo_eval_line(
            &base,
            &trainer.model,
            held_out,
            dpo_beta,
            args.eval_samples,
            start_step,
            "before",
            metrics.as_mut(),
        )?),
        (None, None) => None,
    };

    let share = examples.div_ceil(args.world_size);
    let epochs_done = |step: usize| {
        let taken = (step * micro_per_step).saturating_sub(unfilled);
        // The last step of a run of whole epochs can have taken fewer.
        let all = args.max_steps.map_or(args.epochs.max(1), |_| usize::MAX);
        (taken / share).min(all)
    };
    // The progress record `monitor` follows, and the first part of a checkpoint.
    let training_state = |step: usize, best: Option<f32>| TrainingState {
        step,
        total_steps,
        best_loss: best,
        lr: args.lr,
        epoch: epochs_done(step),
        batch_size: args.batch_size,
        grad_accum_steps: args.grad_accum,
        sequence_length: args.data.seq_len,
        fp16: false,
        train_modules: args.train_modules.clone(),
        task: args.data.task.as_str().to_string(),
        model_path: args.model.model.display().to_string(),
        dataset_path: args.data.data.display().to_string(),
        seed: args.seed,
        q4_weights: q4_weights.clone(),
        lora_plus_ratio: args.lora_plus_ratio.unwrap_or(1.0),
        precision: args.precision.as_str().to_string(),
        hold_out: hold_out_rows,
        hold_out_digest,
    };
    // The files of one checkpoint: the adapter (or trained weights) at
    // `adapter` with its state files, and the progress record.
    let target = |adapter: &Path,
                  step: usize,
                  best: Option<f32>,
                  keep: Option<KeepBestState>,
                  kept: Option<KeptBest>,
                  position: &Option<Position>|
     -> Result<CheckpointTarget> {
        Ok(CheckpointTarget {
            adapter: adapter.to_path_buf(),
            state: state_path_for(adapter),
            metadata: saved_meta.clone(),
            kept,
            training_state: training_state(step, best),
            keep_best: keep,
            position: serde_json::to_value(position)?,
            progress: Some(args.out.join("training_state.json")),
        })
    };
    let mut saver = Saver::new(preemption, args.save_every);

    // A run of several processes cannot resume, so it keeps Ctrl-C as it was.
    if catch_signals && !distributed {
        catch_interrupt(interrupted)?;
    }

    eprintln!("  step |   loss | grad norm |       lr | tok/s | s/step");
    let mut loader = build_sft_loader(
        dataset.clone(),
        args.batch_size,
        base.tokenizer.pad_token_id,
        &args,
        distributed,
    );
    let mut step = start_step;
    // With a position, the data goes on where the run stopped; without one the
    // sequences of the steps done are skipped again.
    let resumed = resumed_position.as_ref();
    let (first_epoch, taken) = resumed.map_or((0, 0), |p| (p.epoch, p.batches));
    let skip_micro = if resumed.is_some() {
        0
    } else {
        start_step * micro_per_step
    };
    let mut micro_seen = 0usize;
    // The epoch and the micro-batches of it taken, for the next checkpoint. A
    // resume without a position knows them once it has taken a micro-batch.
    let mut cursor = match resumed {
        Some(p) => Some((p.epoch, p.batches)),
        None => args.resume.is_none().then_some((0, 0)),
    };
    let (mut win_loss, mut win_tok, mut win_seq) = resumed.map_or((0.0f64, 0, 0), Position::window);
    let mut win_start = Instant::now();
    let run_start = Instant::now();
    let mut best: Option<f32> = resumed.and_then(Position::best);
    // --keep-best: the tracker of held-out losses; the adapter path holds the
    // best step, so --save-every and Ctrl-C write the last step beside it.
    let mut keep = if args.keep_best {
        Some(match &args.resume {
            // The best loss and step of the run so far come back with the
            // resume, so a later step has to beat the best of the whole run.
            Some(resume) => {
                let (tracker, line) = keep_best::tracker_after_resume(
                    args.patience,
                    &state_path_for(resume),
                    resumed_keep.as_ref(),
                    &adapter_path,
                    read_kept_best(&adapter_path)?,
                );
                eprintln!("{line}");
                tracker
            }
            None => keep_best::Tracker::new(args.patience),
        })
    } else {
        None
    };
    let periodic_path = if keep.is_some() {
        &last_path
    } else {
        &adapter_path
    };
    let mut last_eval: Option<(usize, f32)> = None;
    let mut stopped_early = false;
    let mut first_loss: Option<f32> = None;
    let mut last_loss = f32::NAN;
    let mut dpo_window = dpo::Window::default();
    if let Some(p) = resumed {
        p.pairs().for_each(|pair| dpo_window.push(pair));
    }
    let mut last_dpo: Option<dpo::DpoRecord> = None;
    let mut last_norm = 0.0f32;
    let mut last_lr = 0.0f32;
    if let Some(m) = &memory {
        m.begin_steps();
    }
    let mut profile = args
        .profile
        .then(|| profile_report::ProfileRun::start(&base.ctx));

    // Accumulation windows run on from one epoch into the next, so only the
    // last one of a run of whole epochs can be left unfilled.
    let whole_epochs = args.max_steps.is_none();
    let batches_per_epoch = if dpo_task { pairs.len() } else { dataset.len() };
    let batches_per_epoch = batches_per_epoch.div_ceil(args.batch_size);
    // The message of a run that trained nothing. What PiSSA wrote before the
    // first step goes, so that no untrained adapter is left.
    let untrained = |why: &str| {
        if let Some(path) = &fresh_residual {
            remove_residual(path);
            remove_residual(&adapter_path);
        }
        format!("{why} (nothing was trained and no adapter is saved)")
    };
    let no_row = || {
        let data = args.data.data.display();
        let why = format!("no optimizer step was taken: {data} has no row of three tokens or more");
        unmet(untrained(&why))
    };

    #[cfg(test)]
    let mut trained = 0;
    'outer: for epoch in first_epoch.. {
        // A resume at or past --max-steps, or past the last epoch, trains
        // nothing and only saves. Only --max-steps ends a run by its steps.
        let past_last = whole_epochs && epoch >= args.epochs.max(1);
        let all_steps = !whole_epochs && step >= total_steps;
        if all_steps || past_last && !only_skipped(step, &trainer) {
            break;
        }
        let last_epoch = whole_epochs && epoch + 1 >= args.epochs.max(1);
        loader.set_epoch(epoch as u64);
        loader.reset();
        // What moves when a sequence is trained on.
        let progress = |t: &Trainer| (t.stall_guard.windows(), t.step_in_accum);
        let at_start = progress(&trainer);
        let mut skipping = false;
        let micro_batches: Box<dyn Iterator<Item = dpo::Micro> + '_> = if dpo_task {
            Box::new(
                dpo::epoch_batches(&pairs, args.batch_size, args.seed, epoch as u64)
                    .map(dpo::Micro::Pairs),
            )
        } else {
            Box::new((&mut loader).map(|b| dpo::Micro::Text(Box::new(b))))
        };
        let rest = std::iter::repeat_with(|| dpo::Micro::Rest).take_while(|_| last_epoch);
        for (index, micro) in micro_batches.chain(rest).enumerate() {
            let size = match &micro {
                dpo::Micro::Text(batch) => batch.batch_size,
                dpo::Micro::Pairs(chunk) => chunk.len(),
                dpo::Micro::Rest => 0,
            };
            if size > 0 {
                cursor = Some((epoch, index + 1));
                if epoch == first_epoch && index < taken {
                    skipping = true;
                    continue;
                }
                if micro_seen < skip_micro {
                    micro_seen += size;
                    skipping = true;
                    continue;
                }
                micro_seen += size;
            }
            let trained_on = match micro {
                dpo::Micro::Text(batch) => trainer.train_batch(&batch, &train_params),
                dpo::Micro::Pairs(chunk) => {
                    let stats = trainer.train_dpo(&chunk, dpo_beta, &train_params);
                    stats.map(|stats| {
                        stats.iter().for_each(|s| dpo_window.push(*s));
                        stats.iter().map(dpo::step_stats).collect()
                    })
                }
                dpo::Micro::Rest => trainer.flush(&train_params),
            };
            let stats = match trained_on {
                Ok(stats) => stats,
                Err(e) if step == 0 => return Err(untrained(&e.to_string()).into()),
                Err(e) => return Err(e.into()),
            };
            if size == 0 && stats.is_empty() {
                break;
            }
            let data_ended =
                last_epoch && index + 1 >= batches_per_epoch && trainer.step_in_accum == 0;
            // A run of whole epochs ends with its data: its plan can have more
            // steps. Another process can have sequences left when this one has
            // none, so there the plan tells the last step, and the run goes on
            // until `flush` finds no more.
            let by_data = whole_epochs && !distributed;
            let is_last = |step: usize| {
                if by_data {
                    data_ended
                } else {
                    step >= total_steps
                }
            };
            // What this micro-batch made due; it is saved from one copy of
            // the state once its last sequence is counted.
            let mut best_save = None;
            let mut periodic = false;
            let mut stepped = false;
            let mut done = false;
            for s in stats {
                win_loss += s.loss as f64 * s.tokens as f64;
                win_tok += s.tokens;
                win_seq += 1;
                if let Some(n) = s.grad_norm {
                    last_norm = n;
                }
                if let Some(lr) = s.lr {
                    last_lr = lr;
                }
                if !s.optimizer_step {
                    continue;
                }
                step += 1;
                stepped = true;
                let last_step = is_last(step);
                if let Some(p) = profile.as_mut() {
                    p.after_step();
                }
                if let Some(m) = memory.as_mut() {
                    m.after_step(step, step - start_step)?;
                }
                if data_ended {
                    // A last window with fewer sequences is a whole step.
                    win_seq = win_seq.next_multiple_of(micro_per_step);
                }
                let log_due = step.is_multiple_of(args.log_every.max(1)) || last_step || data_ended;
                // A process can take a step with the sequences of others alone.
                if log_due && win_tok > 0 {
                    let dpo_means = dpo_window.take();
                    let loss = match &dpo_means {
                        Some(m) => m.loss as f32,
                        None => (win_loss / win_tok.max(1) as f64) as f32,
                    };
                    let secs = win_start.elapsed().as_secs_f32();
                    let steps_in_win = win_seq as f32 / micro_per_step as f32;
                    eprintln!(
                        "{step:6} | {loss:6.4} | {last_norm:9.3} | {last_lr:8.2e} | {:5.0} | {:6.2}",
                        win_tok as f32 / secs.max(1e-6),
                        secs / steps_in_win.max(1e-6)
                    );
                    let mut row = serde_json::json!({
                        "step": step, "loss": loss, "grad_norm": last_norm, "lr": last_lr,
                        "tokens": win_tok, "seconds": secs,
                        "elapsed": run_start.elapsed().as_secs_f32(),
                    });
                    if let Some(m) = &dpo_means {
                        eprintln!(
                            "       rewards: chosen {:+.4} rejected {:+.4} accuracy {:.3}",
                            m.rewards_chosen, m.rewards_rejected, m.reward_accuracy
                        );
                        dpo::add_metrics(&mut row, m, dpo_beta);
                        last_dpo = Some(dpo::DpoRecord::new(m, dpo_beta));
                    }
                    if let Some(metrics) = metrics.as_mut() {
                        writeln!(metrics, "{row}")?;
                    }
                    first_loss.get_or_insert(loss);
                    last_loss = loss;
                    best = Some(best.map_or(loss, |b: f32| b.min(loss)));
                    (win_loss, win_tok, win_seq) = (0.0, 0, 0);
                    win_start = Instant::now();
                }
                let mut eval_now = None;
                if let Some(ds) = &eval_ds {
                    if args.eval_every > 0 && step.is_multiple_of(args.eval_every) && !last_step {
                        let (loss, _) =
                            evaluate(&base, &trainer.model, ds, args.eval_samples).await?;
                        eprintln!("eval @ {step}: loss {loss:.4} ppl {:.3}", loss.exp());
                        if let Some(metrics) = metrics.as_mut() {
                            writeln!(
                                metrics,
                                "{}",
                                serde_json::json!({"step": step, "eval_loss": loss})
                            )?;
                        }
                        eval_now = Some(loss);
                    }
                }
                if let Some(held_out) = &eval_pairs {
                    if args.eval_every > 0 && step.is_multiple_of(args.eval_every) && !last_step {
                        eval_now = Some(dpo_eval_line(
                            &base,
                            &trainer.model,
                            held_out,
                            dpo_beta,
                            args.eval_samples,
                            step,
                            &format!("@ {step}"),
                            metrics.as_mut(),
                        )?);
                    }
                }
                if let (Some(tracker), Some(loss)) = (keep.as_mut(), eval_now) {
                    last_eval = Some((step, loss));
                    if tracker.observe(step, loss) {
                        let kept = KeptBest {
                            step,
                            eval_loss: loss,
                        };
                        best_save = Some((tracker.state(), kept));
                    }
                }
                // After the evaluation, so that the state file of this step
                // carries the record of this step.
                periodic |=
                    args.save_every > 0 && step.is_multiple_of(args.save_every) && !last_step;
                if let Some(tracker) = keep.as_ref().filter(|t| t.should_stop()) {
                    stopped_early = true;
                    done = true;
                    eprintln!(
                        "stop:   {} evaluations in a row without a new best (step {}); ended at step {step}",
                        args.patience.unwrap_or(0),
                        tracker.best().map_or(0, |(s, _)| s)
                    );
                }
            }
            // Also when the loss scaler skipped the last step.
            let can_end = by_data || !whole_epochs;
            done |= can_end && is_last(step) && !only_skipped(step, &trainer);
            #[cfg(test)]
            {
                trained += 1;
                preemption.micro_batch_done(trained);
            }
            // A write that failed in the background ends the run here.
            saver.poll()?;
            let stop_for_sigint = stepped && interrupted.load(std::sync::atomic::Ordering::SeqCst);
            // A run that is done anyway ends as it would have.
            let signal = preemption.requested().filter(|_| !done);
            let save_due = periodic || stop_for_sigint || signal.is_some();
            if is_root && (best_save.is_some() || save_due) {
                let position = cursor.map(|at| {
                    let window = (win_loss, win_tok, win_seq);
                    Position::new(&shape, at, window, dpo_window.pairs(), best)
                });
                let mut targets = Vec::new();
                if let Some((state, kept)) = best_save {
                    targets.push(target(
                        &adapter_path,
                        step,
                        best,
                        Some(state),
                        Some(kept),
                        &position,
                    )?);
                }
                if save_due {
                    let keep = keep.as_ref().map(keep_best::Tracker::state);
                    targets.push(target(periodic_path, step, best, keep, None, &position)?);
                }
                let params = saved_params(&trainer);
                saver.save(&trainer, &params, targets)?;
            }
            if let Some((_, kept)) = best_save {
                eprintln!(
                    "best:   step {}, eval loss {:.4}, saving",
                    kept.step, kept.eval_loss
                );
            }
            if stop_for_sigint {
                saver.wait()?;
                return Err(Box::new(Interrupted::new(step, periodic_path.clone())));
            }
            if let Some(signal) = signal {
                saver.wait()?;
                return Err(Box::new(Preempted {
                    signal,
                    step,
                    sequences: trainer.step_in_accum,
                    window: micro_per_step,
                    saved: periodic_path.clone(),
                    resume: format!("--resume {}", periodic_path.display()),
                }));
            }
            if done {
                break 'outer;
            }
        }
        // A whole pass over the data without one sequence to train on: the next
        // ones would be the same, and --max-steps would never be reached.
        if !whole_epochs && !skipping && progress(&trainer) == at_start {
            return Err(no_row());
        }
    }
    if step == 0 && trainer.stall_guard.skipped() == 0 {
        return Err(no_row());
    }
    if step == 0 {
        let why = "every optimizer step was skipped, because its gradients were not finite. \
                   Check the data and the weights of the model for huge values.";
        return Err(untrained(why).into());
    }

    let elapsed = run_start.elapsed();
    // The tracker's counters are always on; --memory-report resets its peak
    // at every phase it records, so take the larger of the two.
    let peak_bytes = base.ctx.memory().peak_total_bytes().max(
        memory
            .as_ref()
            .map_or(0, memory_report::MemoryReportRun::overall_peak_total_bytes),
    );
    if let Some(p) = profile {
        let json = is_root.then(|| args.out.join(profile_report::FILE_NAME));
        p.finish(json.as_deref())?;
    }
    // Where a later resume of this run would go on.
    let position = cursor.map(|at| {
        let window = (win_loss, win_tok, win_seq);
        Position::new(&shape, at, window, dpo_window.pairs(), best)
    });
    // --keep-best: the last step is the last candidate. The adapter path keeps
    // the best step; the last step is saved there only when it is the best, or
    // when no evaluation gave a finite loss.
    let mut kept_eval_after = None;
    if let Some(tracker) = keep.as_mut() {
        let loss = match last_eval {
            Some((at, loss)) if at == step => Some(loss),
            _ => {
                let loss = eval_after(
                    &base,
                    &trainer.model,
                    (&eval_ds, &eval_pairs),
                    dpo_beta,
                    args.eval_samples,
                    step,
                    metrics.as_mut(),
                )
                .await?;
                if let Some(loss) = loss {
                    if tracker.observe(step, loss) && is_root {
                        let kept = KeptBest {
                            step,
                            eval_loss: loss,
                        };
                        let keep = Some(tracker.state());
                        let file = target(&adapter_path, step, best, keep, Some(kept), &position)?;
                        let params = saved_params(&trainer);
                        saver.save(&trainer, &params, vec![file])?;
                    }
                }
                loss
            }
        };
        if tracker.best().is_none() {
            if is_root {
                let keep = Some(tracker.state());
                let file = target(&adapter_path, step, best, keep, None, &position)?;
                let params = saved_params(&trainer);
                saver.save(&trainer, &params, vec![file])?;
            }
            eprintln!("warning: no evaluation gave a finite held-out loss, so the adapter of the last step is saved");
        }
        // The progress record follows the run to its last step.
        if is_root {
            saver.wait()?;
            training_state(step, best).save(args.out.join("training_state.json"))?;
        }
        kept_eval_after = Some(loss);
    } else if is_root {
        let file = target(&adapter_path, step, best, None, None, &position)?;
        let params = saved_params(&trainer);
        saver.save(&trainer, &params, vec![file])?;
    }
    saver.wait()?;
    eprintln!(
        "done:   {step} steps in {:.1}s; train loss {} -> {last_loss:.4}",
        elapsed.as_secs_f32(),
        first_loss.map_or("n/a".to_string(), |l| format!("{l:.4}")),
    );
    if let Some(warning) = trainer.stall_guard.warning() {
        eprintln!("{warning}");
    }
    if is_root {
        eprintln!(
            "saved:  {} (+ {})",
            adapter_path.display(),
            state_path.display()
        );
        eprintln!("metrics: {}", metrics_path.display());
    }

    let eval_loss_after = match kept_eval_after {
        Some(loss) => loss,
        None => {
            eval_after(
                &base,
                &trainer.model,
                (&eval_ds, &eval_pairs),
                dpo_beta,
                args.eval_samples,
                step,
                metrics.as_mut(),
            )
            .await?
        }
    };
    if let Some(tracker) = &keep {
        match tracker.best() {
            Some((best_step, best_loss)) => {
                eprintln!(
                    "kept:   step {best_step} (eval loss {best_loss:.4}) as {}",
                    adapter_path.display()
                );
                if let Some(before) = eval_loss_before.filter(|before| best_loss >= *before) {
                    eprintln!(
                        "warning: no step gave a lower held-out loss than before training ({before:.4})"
                    );
                }
            }
            None => eprintln!("kept:   the last step (step {step}), no finite held-out loss"),
        }
    }

    if let Some(prompt) = &args.sample_prompt {
        let template = base.tokenizer.chat_template_or_chatml();
        let ids = base
            .tokenizer
            .encode_conversation_with(template, None, &[prompt])?;
        let mut sample_prompt = Prompt::for_template(&base.tokenizer, &base.config, template, ids);
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        sample_prompt.cancel = Some(Arc::clone(&cancel));
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        eprintln!("sample ({prompt:?}):");
        let mut cache = DecodeCache::new(
            &base,
            &trainer.model,
            sample_prompt.ids.len() + 96,
            args.kv_cache.dtype(),
        );
        let mut write_err: Option<std::io::Error> = None;
        generate_tokens(
            &base,
            &trainer.model,
            &sample_prompt,
            96,
            &mut sampler,
            cache.as_mut(),
            0,
            |t| {
                if write_err.is_none() {
                    if let Err(err) = stream_text(t, args.json) {
                        write_err = Some(err);
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            },
        )
        .await?;
        if let Some(err) = write_err {
            return Err(err.into());
        }
        stream_text("\n", args.json)?;
    }
    let chat = base.tokenizer.chat_template().is_some();
    let hint_model = model_id::hint_model(&args.model.model);
    let next = if is_root && lora_on && !args.json {
        next_hints(hint_model, &adapter_path, &args.out, base.is_pack, chat)
    } else {
        Vec::new()
    };
    let used = model_card::RunUsed {
        gpu: base.ctx.adapter_info(),
        examples,
        held_out_examples: match (&eval_ds, &eval_pairs) {
            (Some(ds), _) => Some(ds.len()),
            (None, Some(pairs)) => Some(pairs.len()),
            (None, None) => None,
        },
        dropped_long,
        dropped_empty,
        settings: model_card::RunUsed::settings_of(
            &args,
            &training_state(step, best),
            &meta,
            warmup,
            examples,
            &model_card::Steps {
                taken: step,
                skipped: trainer.stall_guard.skipped(),
                planned: total_steps,
                stopped_early,
            },
        ),
        chat,
        next,
    };
    let mut loss_scaler = None;
    if let Some(scaler) = trainer.scaler.as_ref() {
        loss_scaler = Some(LossScalerRecord {
            scale: scaler.scale_factor(),
            skipped_steps: scaler.skipped_steps(),
            f16_overflows: base.engine.coop_f16_overflows(&base.ctx).await?,
        });
    }
    // The loss readbacks above waited for the GPU, so the last timings are in.
    let autotune = base
        .engine
        .autotune_finish(&base.ctx)
        .map(AutotuneRecord::from);
    if let Some(record) = &autotune {
        eprintln!(
            "autotune: {} shapes tuned, {} from the cache, {:.2} s spent tuning",
            record.shapes_tuned, record.shapes_cached, record.seconds
        );
    }
    Ok(TrainSummary {
        steps: step,
        first_loss,
        final_loss: last_loss,
        eval_loss_before,
        eval_loss_after,
        measured_peak_mib: peak_bytes.div_ceil(MIB),
        seconds: elapsed.as_secs_f32(),
        out_dir: args.out,
        adapter: is_root.then_some(adapter_path),
        q4_weights,
        q8_weights,
        loss_scaler,
        f16_tensors,
        autotune,
        dpo: last_dpo,
        keep_best: keep.as_ref().map(|t| t.record(stopped_early)),
        used,
    })
}

/// The held-out loss after the last step, printed and logged to
/// metrics.jsonl: `None` without `--eval-data`.
async fn eval_after(
    base: &Loaded,
    model: &Lfm2Model,
    held_out: (&Option<TextDataset>, &Option<Vec<PreferencePair>>),
    dpo_beta: f32,
    limit: usize,
    step: usize,
    metrics: Option<&mut fs::File>,
) -> Result<Option<f32>> {
    match held_out {
        (Some(ds), _) => {
            let (loss, tokens) = evaluate(base, model, ds, limit).await?;
            eprintln!(
                "eval after: loss {loss:.4} ppl {:.3} ({tokens} tokens)",
                loss.exp()
            );
            if let Some(metrics) = metrics {
                writeln!(
                    metrics,
                    "{}",
                    serde_json::json!({"step": step, "eval_loss": loss})
                )?;
            }
            Ok(Some(loss))
        }
        (None, Some(pairs)) => Ok(Some(dpo_eval_line(
            base, model, pairs, dpo_beta, limit, step, "after", metrics,
        )?)),
        (None, None) => Ok(None),
    }
}

/// Resolves `path` to a clean absolute path with `.`/`..` collapsed and its
/// deepest existing ancestor canonicalized, so both existing and non-existent
/// paths can be compared across symlinks and relative forms.
pub(crate) fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let base = if path.is_absolute() {
        PathBuf::new()
    } else {
        match std::env::current_dir() {
            Ok(dir) => dir,
            Err(_) => PathBuf::new(),
        }
    };
    let mut clean = PathBuf::new();
    let mut normal_depth = 0usize;
    for comp in base.join(path).components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if normal_depth > 0 {
                    clean.pop();
                    normal_depth -= 1;
                } else if !clean.has_root() {
                    clean.push(comp.as_os_str());
                }
            }
            std::path::Component::Normal(part) => {
                clean.push(part);
                normal_depth += 1;
            }
            other => {
                clean.push(other.as_os_str());
                normal_depth = 0;
            }
        }
    }
    let mut cur = clean.as_path();
    let mut tail = Vec::new();
    loop {
        if let Ok(mut canon) = fs::canonicalize(cur) {
            for part in tail.into_iter().rev() {
                canon.push(part);
            }
            return canon;
        }
        let Some(name) = cur.file_name() else {
            return clean;
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return clean;
        };
        cur = parent;
    }
}

fn same_checkpoint_path(a: &Path, b: &Path) -> bool {
    a == b || normalize_path(a) == normalize_path(b)
}

fn replace_metrics_jsonl(path: &Path, kept: &[u8]) -> Result<()> {
    static NEXT_TMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    let seq = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_file_name(format!("metrics.jsonl.{}.{seq}.tmp", std::process::id()));
    let write_and_rename = || -> std::io::Result<()> {
        let mut file = fs::File::create(&tmp)?;
        file.write_all(kept)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    };
    if let Err(e) = write_and_rename() {
        match fs::remove_file(&tmp) {
            Err(left) if left.kind() != std::io::ErrorKind::NotFound => {
                log::warn!("cannot remove {}: {left}", tmp.display());
            }
            _ => {}
        }
        return Err(e.into());
    }
    #[cfg(unix)]
    {
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        if let Err(e) = fs::File::open(parent).and_then(|d| d.sync_all()) {
            log::warn!("cannot sync the directory {}: {e}", parent.display());
        }
    }
    Ok(())
}

/// Trims only a trailing partial line (bytes after the last `\n`, or the whole
/// file when it holds no `\n`) from `path`, keeping every complete line intact.
///
/// # Errors
/// An I/O error reading `path` or replacing it via a sibling temporary file.
fn trim_partial_last_line_jsonl(path: &Path) -> Result<()> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || bytes.ends_with(b"\n") {
        return Ok(());
    }
    let keep_len = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    replace_metrics_jsonl(path, &bytes[..keep_len])
}

/// Prepares and opens `metrics_path` for a training run on rank 0; non-root
/// ranks return `Ok(None)` without touching the file so distributed runs sharing
/// `--out` do not truncate or interleave each other's `metrics.jsonl`.
///
/// A fresh run (`!resuming`) truncates `metrics_path`. When resuming, rows are
/// rolled back to `start_step` only if a `.state.json` file was loaded
/// (`resumed_state_step` is `Some(start_step)`); in every other resume case
/// only a trailing partial line without `\n` is trimmed.
fn open_training_metrics(
    metrics_path: &Path,
    is_root: bool,
    resuming: bool,
    resumed_state_step: Option<usize>,
) -> Result<Option<fs::File>> {
    if !is_root {
        return Ok(None);
    }
    if resuming {
        if metrics_path.is_file() {
            match resumed_state_step {
                Some(start_step) => rollback_metrics_jsonl(metrics_path, start_step)?,
                None => trim_partial_last_line_jsonl(metrics_path)?,
            }
        }
        Ok(Some(
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(metrics_path)?,
        ))
    } else {
        Ok(Some(
            fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(metrics_path)?,
        ))
    }
}

/// Keeps every `\n`-terminated JSON object line in `path` whose `"step"` is
/// absent or at most `start_step`, keeping training steps strictly increasing
/// (dropping superseded attempts and duplicate killed-resume eval lines),
/// dropping trailing partial or unparseable lines and rows past `start_step`,
/// and replacing `path` atomically when anything is removed.
///
/// # Errors
/// An I/O error reading `path` or replacing it via a sibling temporary file.
fn rollback_metrics_jsonl(path: &Path, start_step: usize) -> Result<()> {
    let bytes = fs::read(path)?;
    let max_step = start_step as u64;
    let mut kept_rows: Vec<(Option<u64>, &[u8])> = Vec::new();
    let mut last_train_step: Option<u64> = None;
    let mut last_eval_step: Option<u64> = None;

    for line in bytes.split_inclusive(|&b| b == b'\n') {
        if !line.ends_with(b"\n") {
            break;
        }
        let Ok(serde_json::Value::Object(obj)) = serde_json::from_slice::<serde_json::Value>(line)
        else {
            continue;
        };
        match obj.get("step") {
            None => kept_rows.push((None, line)),
            Some(value) => {
                let Some(step) = value.as_u64().filter(|&s| s <= max_step) else {
                    continue;
                };
                let is_train = obj.contains_key("loss");
                let is_eval = obj.contains_key("eval_loss");
                if is_train {
                    if step == 0 {
                        continue;
                    }
                    if last_train_step.is_some_and(|prev| step <= prev) {
                        kept_rows.retain(|&(s, _)| match s {
                            None => true,
                            Some(0) => step > 1,
                            Some(prev_s) => prev_s < step,
                        });
                        last_eval_step = if step <= 1 {
                            None
                        } else {
                            last_eval_step.filter(|&e| e < step)
                        };
                    }
                    last_train_step = Some(step);
                    kept_rows.push((Some(step), line));
                } else if is_eval {
                    if step == 0 && last_train_step.is_some() {
                        kept_rows.retain(|&(s, _)| s.is_none());
                        last_train_step = None;
                        last_eval_step = Some(0);
                        kept_rows.push((Some(0), line));
                    } else if last_eval_step.is_some_and(|prev| step <= prev) {
                        if step == 0 {
                            kept_rows.retain(|&(s, _)| s != Some(0));
                            kept_rows.push((Some(0), line));
                        }
                    } else {
                        last_eval_step = Some(step);
                        kept_rows.push((Some(step), line));
                    }
                } else {
                    kept_rows.push((Some(step), line));
                }
            }
        }
    }
    let total_len: usize = kept_rows.iter().map(|(_, line)| line.len()).sum();
    let mut kept = Vec::with_capacity(total_len);
    for (_, line) in kept_rows {
        kept.extend_from_slice(line);
    }
    if kept == bytes {
        return Ok(());
    }
    replace_metrics_jsonl(path, &kept)
}

/// Post-training `next:` command hints for a LoRA run.
///
/// Omits `merge` for `.ft.gguf` inputs (which `merge` refuses) and omits
/// `chat` when the tokenizer has no supported chat template.
fn next_hints(
    model: &Path,
    adapter: &Path,
    out: &Path,
    is_pack: bool,
    has_chat_template: bool,
) -> Vec<String> {
    let model_display = model.display();
    let adapter_display = adapter.display();
    let mut lines = Vec::new();
    if has_chat_template {
        lines.push(format!(
            "ferrotensor chat --model {model_display} --lora {adapter_display}"
        ));
    } else {
        lines.push(format!(
            "ferrotensor generate --model {model_display} --lora {adapter_display} --raw --prompt \"Hello\""
        ));
    }
    if !is_pack {
        lines.push(format!(
            "ferrotensor merge --model {model_display} --lora {adapter_display} --out {}-merged",
            out.display()
        ));
    }
    lines
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::speculate::Speculated;
    use ferrotensor_autograd::AdamW;

    fn parse(args: &[&str]) -> std::result::Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("ferrotensor-cli").chain(args.iter().copied()))
    }

    #[test]
    fn metrics_jsonl_rollback_drops_steps_past_start_and_truncated_eof() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-metrics-rollback-{}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metrics.jsonl");

        // Case 1: valid rows up to step 4, rows past step 4, a row without a
        // step key, and a mid-line truncated JSON fragment with no newline.
        let initial = concat!(
            "{\"event\":\"start\"}\n",
            "{\"step\":0,\"eval_loss\":4.0}\n",
            "{\"step\":2,\"loss\":3.1}\n",
            "{\"step\":4,\"loss\":2.8}\n",
            "{\"step\":5,\"loss\":2.6}\n",
            "{\"step\":6,\"eval_loss\":2.9}\n",
            "{\"step\":7,\"lo",
        );
        fs::write(&path, initial).unwrap();
        rollback_metrics_jsonl(&path, 4).unwrap();
        let after = fs::read_to_string(&path).unwrap();
        assert_eq!(
            after,
            concat!(
                "{\"event\":\"start\"}\n",
                "{\"step\":0,\"eval_loss\":4.0}\n",
                "{\"step\":2,\"loss\":3.1}\n",
                "{\"step\":4,\"loss\":2.8}\n",
            )
        );
        // No temporary file left behind.
        let entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("metrics.jsonl")]);

        // Case 2: malformed step values and trailing unparseable `\n`-terminated
        // lines at EOF are dropped while valid rows at or below start_step stay.
        let with_broken_line = concat!(
            "{\"step\":1,\"loss\":3.5}\n",
            "{\"step\":\"bad\",\"loss\":3.2}\n",
            "{\"step\":2,\"loss\":3.0}\n",
            "{\"step\":2,\"broken\n",
        );
        fs::write(&path, with_broken_line).unwrap();
        rollback_metrics_jsonl(&path, 2).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            concat!("{\"step\":1,\"loss\":3.5}\n", "{\"step\":2,\"loss\":3.0}\n",)
        );

        // Case 3: already clean file is unchanged.
        let clean = "{\"step\":1,\"loss\":3.5}\n{\"step\":2,\"loss\":3.0}\n";
        fs::write(&path, clean).unwrap();
        rollback_metrics_jsonl(&path, 2).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), clean);

        // Case 4: restarted pre-save duplicate steps and repeated killed-resume
        // eval rows at start_step collapse to the active strictly increasing lineage,
        // while step-absent metadata rows remain preserved.
        let restarted = concat!(
            "{\"event\":\"start\"}\n",
            "{\"step\":0,\"eval_loss\":4.2}\n",
            "{\"step\":1,\"loss\":3.9}\n",
            "{\"step\":0,\"eval_loss\":4.1}\n",
            "{\"step\":1,\"loss\":3.5}\n",
            "{\"step\":2,\"loss\":3.2}\n",
            "{\"step\":2,\"eval_loss\":3.3}\n",
            "{\"step\":2,\"eval_loss\":3.3}\n",
            "{\"step\":3,\"loss\":2.9}\n",
        );
        fs::write(&path, restarted).unwrap();
        rollback_metrics_jsonl(&path, 2).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            concat!(
                "{\"event\":\"start\"}\n",
                "{\"step\":0,\"eval_loss\":4.1}\n",
                "{\"step\":1,\"loss\":3.5}\n",
                "{\"step\":2,\"loss\":3.2}\n",
                "{\"step\":2,\"eval_loss\":3.3}\n",
            )
        );

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resume_without_state_file_keeps_earlier_metrics_and_trims_only_partial_last_line() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-metrics-weights-only-resume-{}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir).unwrap();
        }
        fs::create_dir_all(&dir).unwrap();

        // Write a weights-only adapter with no sibling `.state.json`.
        let adapter_path = dir.join("lora_adapters.safetensors");
        let data = [0.25f32, -0.5, 1.0, 0.0];
        let raw_bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2, 2], &raw_bytes)
                .unwrap();
        let mut meta = std::collections::HashMap::new();
        meta.insert("lora_rank".to_string(), "2".to_string());
        meta.insert("lora_alpha".to_string(), "4".to_string());
        meta.insert("target_modules".to_string(), "q_proj".to_string());
        safetensors::serialize_to_file(
            [("layers.0.attn.q_proj.lora_A.weight", tensor)],
            &Some(meta),
            &adapter_path,
        )
        .unwrap();
        assert!(read_adapter(&adapter_path).is_ok());
        assert!(!state_path_for(&adapter_path).is_file());

        let metrics_path = dir.join("metrics.jsonl");
        let loaded_state_step = state_path_for(&adapter_path).is_file().then_some(2);
        assert_eq!(loaded_state_step, None);

        // Case 1: earlier step rows and a non-JSON middle line stay byte for byte;
        // only the trailing partial line without `\n` is trimmed before appending.
        let initial = concat!(
            "{\"step\":1,\"loss\":3.8}\n",
            "not-json-in-middle\n",
            "{\"step\":5,\"loss\":3.1}\n",
            "{\"step\":6,\"lo",
        );
        fs::write(&metrics_path, initial).unwrap();
        {
            let mut f = open_training_metrics(&metrics_path, true, true, loaded_state_step)
                .unwrap()
                .unwrap();
            writeln!(f, "{{\"step\":1,\"loss\":2.9}}").unwrap();
        }
        assert_eq!(
            fs::read_to_string(&metrics_path).unwrap(),
            concat!(
                "{\"step\":1,\"loss\":3.8}\n",
                "not-json-in-middle\n",
                "{\"step\":5,\"loss\":3.1}\n",
                "{\"step\":1,\"loss\":2.9}\n",
            )
        );
        let mut entries: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(entries, vec!["lora_adapters.safetensors", "metrics.jsonl"]);

        // Case 2: a clean `\n`-terminated file is preserved verbatim before appending.
        let clean = "{\"step\":1,\"loss\":3.8}\n{\"step\":2,\"loss\":3.4}\n";
        fs::write(&metrics_path, clean).unwrap();
        {
            let mut f = open_training_metrics(&metrics_path, true, true, None)
                .unwrap()
                .unwrap();
            writeln!(f, "{{\"step\":1,\"loss\":3.0}}").unwrap();
        }
        assert_eq!(
            fs::read_to_string(&metrics_path).unwrap(),
            concat!(
                "{\"step\":1,\"loss\":3.8}\n",
                "{\"step\":2,\"loss\":3.4}\n",
                "{\"step\":1,\"loss\":3.0}\n",
            )
        );

        // Case 3: a single partial line with no `\n` is trimmed to empty before appending.
        fs::write(&metrics_path, "{\"step\":1,\"partial").unwrap();
        {
            let mut f = open_training_metrics(&metrics_path, true, true, None)
                .unwrap()
                .unwrap();
            writeln!(f, "{{\"step\":1,\"loss\":2.5}}").unwrap();
        }
        assert_eq!(
            fs::read_to_string(&metrics_path).unwrap(),
            "{\"step\":1,\"loss\":2.5}\n"
        );

        // Contrast: when a state file WAS loaded (`Some(2)`), steps past 2 roll back.
        fs::write(
            &metrics_path,
            "{\"step\":1,\"loss\":3.8}\n{\"step\":2,\"loss\":3.4}\n{\"step\":5,\"loss\":2.9}\n",
        )
        .unwrap();
        {
            let mut f = open_training_metrics(&metrics_path, true, true, Some(2))
                .unwrap()
                .unwrap();
            writeln!(f, "{{\"step\":3,\"loss\":2.7}}").unwrap();
        }
        assert_eq!(
            fs::read_to_string(&metrics_path).unwrap(),
            concat!(
                "{\"step\":1,\"loss\":3.8}\n",
                "{\"step\":2,\"loss\":3.4}\n",
                "{\"step\":3,\"loss\":2.7}\n",
            )
        );

        // Non-root ranks must not open, truncate, or modify metrics.jsonl.
        let before_non_root = fs::read_to_string(&metrics_path).unwrap();
        assert!(open_training_metrics(&metrics_path, false, false, None)
            .unwrap()
            .is_none());
        assert_eq!(fs::read_to_string(&metrics_path).unwrap(), before_non_root);

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn same_checkpoint_path_matches_normalized_relative_and_absolute_paths() {
        assert!(same_checkpoint_path(
            Path::new("./parts/lora_adapters.safetensors"),
            Path::new("parts/lora_adapters.safetensors"),
        ));
        assert!(same_checkpoint_path(
            Path::new("lora_adapters.safetensors"),
            Path::new("./lora_adapters.safetensors"),
        ));
        assert!(same_checkpoint_path(
            Path::new("parts/sub/../lora_adapters.safetensors"),
            Path::new("parts/lora_adapters.safetensors"),
        ));
        assert_eq!(normalize_path(Path::new("/../foo")), Path::new("/foo"));
        assert!(!same_checkpoint_path(
            Path::new("other/lora_adapters.safetensors"),
            Path::new("parts/lora_adapters.safetensors"),
        ));
    }

    #[test]
    fn post_training_next_hints_skip_unsupported_commands() {
        let dir = Path::new("models/smol");
        let pack = Path::new("models/smol.ft.gguf");
        let adapter = Path::new("outputs/run/lora_adapters.safetensors");
        let out = Path::new("outputs/run");

        let both = next_hints(dir, adapter, out, false, true);
        assert_eq!(both.len(), 2);
        assert!(both[0].starts_with("ferrotensor chat "));
        assert!(both[1].starts_with("ferrotensor merge "));

        let pack_with_chat = next_hints(pack, adapter, out, true, true);
        assert!(pack_with_chat
            .iter()
            .any(|l| l.starts_with("ferrotensor chat ")));
        assert!(
            !pack_with_chat.iter().any(|l| l.contains(" merge ")),
            "pack must not suggest merge: {pack_with_chat:?}"
        );

        let dir_no_chat = next_hints(dir, adapter, out, false, false);
        assert!(
            !dir_no_chat.iter().any(|l| l.contains(" chat ")),
            "tokenizer without chat template must not suggest chat: {dir_no_chat:?}"
        );
        assert!(dir_no_chat
            .iter()
            .any(|l| l.starts_with("ferrotensor generate ")));
        assert!(dir_no_chat
            .iter()
            .any(|l| l.starts_with("ferrotensor merge ")));

        let pack_no_chat = next_hints(pack, adapter, out, true, false);
        assert!(!pack_no_chat.iter().any(|l| l.contains(" chat ")));
        assert!(!pack_no_chat.iter().any(|l| l.contains(" merge ")));
        assert!(pack_no_chat
            .iter()
            .any(|l| l.starts_with("ferrotensor generate ")));
    }

    #[test]
    fn gpu_memory_loss_is_recognised() {
        assert!(looks_like_gpu_memory_loss(
            "Error in Queue::submit: Validation Error\n\nCaused by:\n    Parent device is lost"
        ));
        assert!(looks_like_gpu_memory_loss(
            "Not enough memory left: OutOfMemory"
        ));
        assert!(!looks_like_gpu_memory_loss("expected train"));
    }

    #[test]
    fn gpu_stall_panic_becomes_a_runtime_error_with_exit_code_1() {
        // A stall sets the process-wide flag; the panic text does not matter.
        ferrotensor_backend::record_gpu_stall();
        assert!(ferrotensor_backend::gpu_stalled());
        let message = "any text from a readback that panicked".to_string();
        let payload: Box<dyn std::any::Any + Send> = Box::new(message);
        let err = gpu_stall_or_resume(payload).expect_err("a stall is an error");
        assert_eq!(Exit::for_error(err.as_ref()), Exit::RuntimeError);
        let text = err.to_string();
        assert!(text.contains("FERROTENSOR_GPU_TIMEOUT_SECS"), "{text}");
        assert!(
            text.contains("nvidia-smi") && text.contains("dmesg"),
            "{text}"
        );
    }

    #[test]
    fn cli_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn train_parses_flags() {
        let cli = parse(&[
            "train",
            "--model",
            "m",
            "--data",
            "d.jsonl",
            "--task",
            "pretrain",
            "--lr",
            "1e-3",
            "--lora-targets",
            "q_proj,v_proj",
            "--max-steps",
            "5",
        ])
        .expect("parse");
        let Command::Train(t) = cli.command else {
            panic!("expected train");
        };
        assert_eq!(t.data.task, Task::Pretrain);
        assert_eq!(
            t.lora_targets,
            Some(vec!["q_proj".to_string(), "v_proj".to_string()])
        );
        assert_eq!(t.max_steps, Some(5));
        assert!((t.lr - 1e-3).abs() < 1e-9);
        assert_eq!(t.memory_report, None);
    }

    #[test]
    fn train_without_lora_targets_leaves_them_none() {
        let cli = parse(&["train", "--model", "m", "--data", "d.jsonl"]).expect("parse");
        let Command::Train(t) = cli.command else {
            panic!("expected train");
        };
        assert_eq!(t.lora_targets, None);
    }

    #[test]
    fn pick_lora_targets_uses_asked_resumed_or_family_default() {
        let strings = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let names = vec![
            "q_proj".to_string(),
            "k_proj".to_string(),
            "v_proj".to_string(),
            "self_attn.out_proj".to_string(),
            "in_proj".to_string(),
            "gate_proj".to_string(),
        ];
        let asked = vec!["v_proj".to_string(), "q_proj".to_string()];
        let default = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"];
        assert_eq!(
            pick_lora_targets(Some(&asked), None, &default, "self_attn.out_proj", &names),
            Ok(asked)
        );
        let wrong = vec!["missing".to_string()];
        assert_eq!(
            pick_lora_targets(Some(&wrong), None, &default, "self_attn.out_proj", &names),
            Err(
                "--lora-targets missing matches no layer of this model; names that fit: q_proj, k_proj, v_proj, self_attn.out_proj, in_proj, gate_proj".to_string()
            )
        );
        let two = vec!["missing".to_string(), "bad".to_string()];
        assert_eq!(
            pick_lora_targets(Some(&two), None, &default, "self_attn.out_proj", &names),
            Err(
                "--lora-targets missing, bad matches no layer of this model; names that fit: q_proj, k_proj, v_proj, self_attn.out_proj, in_proj, gate_proj".to_string()
            )
        );
        let empty = vec!["q_proj".to_string(), String::new()];
        assert_eq!(
            pick_lora_targets(Some(&empty), None, &default, "self_attn.out_proj", &names),
            Err(
                "--lora-targets \"\" matches no layer of this model; names that fit: q_proj, k_proj, v_proj, self_attn.out_proj, in_proj, gate_proj".to_string()
            )
        );
        let meta = |targets: &[&str]| LoraMetadata {
            target_modules: strings(targets),
            ..lora_meta()
        };
        let old = meta(&["q_proj", "k_proj", "v_proj", "o_proj"]);
        assert_eq!(
            pick_lora_targets(None, Some(&old), &default, "self_attn.out_proj", &names),
            Ok(old.target_modules.clone())
        );
        let empty_meta = meta(&[]);
        assert_eq!(
            pick_lora_targets(
                None,
                Some(&empty_meta),
                &default,
                "self_attn.out_proj",
                &names
            ),
            Ok(vec![
                "q_proj".to_string(),
                "k_proj".to_string(),
                "v_proj".to_string(),
                "self_attn.out_proj".to_string(),
                "gate_proj".to_string()
            ])
        );
        for (output, want) in [
            ("o_proj", "o_proj"),
            ("out_proj", "out_proj"),
            ("attn.c_proj", "attn.c_proj"),
            ("self_attn.out_proj", "self_attn.out_proj"),
        ] {
            assert_eq!(
                pick_lora_targets(None, None, &default, output, &names),
                Ok(vec![
                    "q_proj".to_string(),
                    "k_proj".to_string(),
                    "v_proj".to_string(),
                    want.to_string(),
                    "gate_proj".to_string()
                ])
            );
        }
    }

    #[test]
    fn every_printed_name_is_accepted_as_a_target() {
        let strings = |items: &[&str]| items.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let fused = strings(&[
            "qkv_proj.q_proj",
            "qkv_proj.k_proj",
            "qkv_proj.v_proj",
            "o_proj",
            "gate_up_proj.gate_proj",
            "gate_up_proj.up_proj",
        ]);
        let error = pick_lora_targets(
            Some(&strings(&["missing"])),
            None,
            &TRAIN_LORA_TARGETS,
            "o_proj",
            &fused,
        )
        .expect_err("missing is not a layer");
        let printed = error
            .split_once("names that fit: ")
            .expect("names that fit")
            .1;
        assert_eq!(
            printed.split(", ").collect::<Vec<_>>(),
            [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj"
            ]
        );
        for name in printed.split(", ") {
            let target = strings(&[name]);
            assert_eq!(
                pick_lora_targets(Some(&target), None, &TRAIN_LORA_TARGETS, "o_proj", &fused),
                Ok(target)
            );
        }
    }

    #[test]
    fn memory_report_takes_an_optional_step_count() {
        let steps = |extra: &[&str]| {
            let mut args = vec!["train", "--model", "m", "--data", "d.jsonl"];
            args.extend_from_slice(extra);
            match parse(&args).expect("parse").command {
                Command::Train(t) => t.memory_report,
                _ => panic!("expected train"),
            }
        };
        assert_eq!(steps(&["--memory-report"]), Some(3));
        assert_eq!(steps(&["--memory-report=5"]), Some(5));
        assert_eq!(steps(&["--memory-report", "--lite"]), Some(3));
        assert_eq!(steps(&[]), None);
    }

    #[test]
    fn train_parses_checkpoint_blocks() {
        let checkpoint_blocks = |extra: &[&str]| {
            let mut args = vec!["train", "--model", "m", "--data", "d.jsonl"];
            args.extend_from_slice(extra);
            match parse(&args).expect("parse").command {
                Command::Train(t) => t.checkpoint_blocks,
                _ => panic!("expected train"),
            }
        };
        assert!(checkpoint_blocks(&["--checkpoint-blocks"]));
        assert!(!checkpoint_blocks(&[]));
    }

    #[test]
    fn train_parses_length_bucket() {
        let bucket = |extra: &[&str]| {
            let mut args = vec!["train", "--model", "m", "--data", "d.jsonl"];
            args.extend_from_slice(extra);
            parse(&args).map(|cli| match cli.command {
                Command::Train(t) => t.length_bucket,
                _ => panic!("expected train"),
            })
        };
        assert_eq!(bucket(&[]).expect("parse"), None);
        assert_eq!(bucket(&["--length-bucket", "16"]).expect("parse"), Some(16));
        assert!(bucket(&["--length-bucket", "0"]).is_err());
    }

    #[test]
    fn train_requires_model_and_data() {
        assert!(parse(&["train", "--data", "d.jsonl"]).is_err());
        assert!(parse(&["train", "--model", "m"]).is_err());
    }

    #[test]
    fn bad_numbers_are_errors_not_panics() {
        let err = parse(&["train", "--model", "m", "--data", "d", "--seq-len", "abc"])
            .expect_err("should fail");
        assert!(err.to_string().contains("seq-len"));
    }

    #[test]
    fn infer_is_an_alias_of_generate() {
        let cli =
            parse(&["infer", "--model", "m", "--prompt", "hi", "--top-k", "5"]).expect("parse");
        let Command::Generate(g) = cli.command else {
            panic!("expected generate");
        };
        assert_eq!(g.sampling.top_k, 5);
        assert_eq!(g.prompt, "hi");
    }

    #[test]
    fn the_kv_cache_is_f16_unless_the_flag_says_f32() {
        let dtype = |flags: &[&str]| {
            let args: Vec<&str> = ["generate", "--model", "m"]
                .iter()
                .chain(flags)
                .copied()
                .collect();
            let Command::Generate(g) = parse(&args).expect("parse").command else {
                panic!("expected generate");
            };
            g.kv_cache.dtype()
        };
        assert_eq!(dtype(&[]), KvCacheDtype::F16);
        assert_eq!(dtype(&["--f32-kv-cache"]), KvCacheDtype::F32);
        // The weights flags do not touch the cache.
        assert_eq!(dtype(&["--f32-weights"]), KvCacheDtype::F16);
    }

    #[test]
    fn info_parses_its_flags() {
        let Command::Info(i) = parse(&["info", "--check", "--json"])
            .expect("parse")
            .command
        else {
            panic!("expected info");
        };
        assert!(i.check && i.json && !i.allow_software);
        let Command::Info(i) = parse(&["info"]).expect("parse").command else {
            panic!("expected info");
        };
        assert!(!i.check && !i.json);
        let Command::Info(i) = parse(&["info", "--check", "--allow-software"])
            .expect("parse")
            .command
        else {
            panic!("expected info");
        };
        assert!(i.check && i.allow_software);
    }

    #[test]
    fn export_adapter_parses_its_flags() {
        let cli = parse(&[
            "export-adapter",
            "--adapter",
            "a.safetensors",
            "--model",
            "m",
            "--output",
            "out",
            "--format",
            "peft",
        ])
        .expect("parse");
        let Command::ExportAdapter(e) = cli.command else {
            panic!("expected export-adapter");
        };
        assert_eq!(e.lora, PathBuf::from("a.safetensors"));
        assert_eq!(e.output, PathBuf::from("out"));
        assert_eq!(e.format, AdapterFormat::Peft);
        assert!(e.base_model.is_none());
        assert!(parse(&["export-adapter", "--lora", "a", "--model", "m"]).is_err());
    }

    #[test]
    fn legacy_demo_flag_still_works() {
        assert!(matches!(
            parse(&["--demo"]).expect("parse").command,
            Command::Demo
        ));
    }

    #[test]
    fn classify_train_has_the_documented_defaults() {
        let cli = parse(&[
            "classify-train",
            "--model",
            "m",
            "--data",
            "d.jsonl",
            "--output",
            "out",
        ])
        .expect("parse");
        let Command::ClassifyTrain(t) = cli.command else {
            panic!("expected classify-train");
        };
        assert_eq!(t.taps, None);
        assert_eq!(t.max_len, 384);
        assert_eq!((t.rank, t.alpha), (16, 32.0));
        assert_eq!(t.lora_targets, None);
        assert!((t.lr - 1e-4).abs() < 1e-12 && (t.head_lr - 1e-3).abs() < 1e-12);
        assert_eq!((t.epochs, t.batch_size, t.grad_accum), (2, 8, 2));
        assert_eq!((t.clip_grad_norm, t.warmup_steps, t.seed), (1.0, 0, 0));
        assert_eq!(t.log_every, 10);
        assert!(
            !t.no_skip_first_token,
            "the first token is skipped by default"
        );
        assert!(t.batches.is_none() && t.eval.is_none());
        assert!(!t.model.f32_weights, "f16 base weights by default");
    }

    #[test]
    fn classify_train_parses_flags() {
        let cli = parse(&[
            "classify-train",
            "--model",
            "m",
            "--data",
            "d.jsonl",
            "--output",
            "out",
            "--taps",
            "4,8",
            "--lora-targets",
            "q_proj,v_proj",
            "--no-skip-first-token",
            "--batches",
            "plan.jsonl",
            "--eval",
            "val.jsonl",
            "--f32-weights",
        ])
        .expect("parse");
        let Command::ClassifyTrain(t) = cli.command else {
            panic!("expected classify-train");
        };
        assert_eq!(t.taps, Some(vec![4, 8]));
        assert_eq!(
            t.lora_targets,
            Some(vec!["q_proj".to_string(), "v_proj".to_string()])
        );
        assert!(t.no_skip_first_token);
        assert_eq!(t.batches, Some(PathBuf::from("plan.jsonl")));
        assert_eq!(t.eval, Some(PathBuf::from("val.jsonl")));
        assert!(t.model.f32_weights);

        // The last of the two skip flags wins.
        let base = [
            "classify-train",
            "--model",
            "m",
            "--data",
            "d",
            "--output",
            "o",
        ];
        let last = |flags: &[&str]| {
            let args: Vec<&str> = base.iter().chain(flags).copied().collect();
            match parse(&args).expect("parse").command {
                Command::ClassifyTrain(t) => !t.no_skip_first_token,
                _ => panic!("expected classify-train"),
            }
        };
        assert!(last(&["--no-skip-first-token", "--skip-first-token"]));
        assert!(!last(&["--skip-first-token", "--no-skip-first-token"]));

        assert!(parse(&["classify-train", "--model", "m", "--data", "d"]).is_err());
        assert!(parse(&[
            "classify-train",
            "--model",
            "m",
            "--data",
            "d",
            "--output",
            "o",
            "--taps",
            "x"
        ])
        .is_err());
    }

    #[test]
    fn classify_predict_parses_flags() {
        let cli = parse(&[
            "classify-predict",
            "--model",
            "m",
            "--classifier",
            "runs/cls",
            "--data",
            "test.jsonl",
            "--output",
            "probs.jsonl",
        ])
        .expect("parse");
        let Command::ClassifyPredict(p) = cli.command else {
            panic!("expected classify-predict");
        };
        assert_eq!(p.classifier, PathBuf::from("runs/cls"));
        assert_eq!(p.output, PathBuf::from("probs.jsonl"));
        assert_eq!(p.batch_size, 8);
        assert!(parse(&[
            "classify-predict",
            "--model",
            "m",
            "--data",
            "d",
            "--output",
            "o"
        ])
        .is_err());
    }

    #[test]
    fn taps_must_be_distinct_blocks_of_the_model() {
        assert!(classify::check_taps(&[2, 4], 4).is_ok());
        assert!(classify::check_taps(&[], 4).is_err());
        assert!(classify::check_taps(&[0], 4).is_err());
        assert!(classify::check_taps(&[5], 4).is_err());
        assert!(classify::check_taps(&[3, 3], 4)
            .expect_err("duplicate")
            .contains("twice"));
    }

    #[test]
    fn q4_weights_parse_on_every_command() {
        let model = |args: &[&str]| match parse(args).expect("parse").command {
            Command::Train(t) => t.model,
            Command::Eval(e) => e.model,
            Command::Generate(g) => g.model,
            _ => panic!("expected train, eval or generate"),
        };
        let train = ["train", "--model", "m", "--data", "d.jsonl"];
        let eval = ["eval", "--model", "m", "--data", "d.jsonl"];
        let generate = ["generate", "--model", "m"];
        for cmd in [&train[..], &eval[..], &generate[..]] {
            assert!(!model(cmd).q4_weights, "{cmd:?}: off by default");
            let mut with = cmd.to_vec();
            with.push("--q4-weights");
            let m = model(&with);
            assert!(m.q4_weights, "{with:?}");
            assert!(!m.f32_weights, "{with:?}: lm_head stays f16");
        }
        assert!(
            parse(&[
                "train",
                "--model",
                "m",
                "--data",
                "d",
                "--q4-weights",
                "--f32-weights"
            ])
            .is_err(),
            "--q4-weights keeps lm_head f16, so it conflicts with --f32-weights"
        );
    }

    #[test]
    fn q8_weights_parse_on_the_inference_commands_and_conflict_with_the_others() {
        let model = |args: &[&str]| match parse(args).expect("parse").command {
            Command::Train(t) => t.model,
            Command::Eval(e) => e.model,
            Command::Generate(g) => g.model,
            _ => panic!("expected train, eval or generate"),
        };
        let eval = ["eval", "--model", "m", "--data", "d.jsonl"];
        let generate = ["generate", "--model", "m"];
        for cmd in [&eval[..], &generate[..]] {
            assert!(!model(cmd).q8_weights, "{cmd:?}: off by default");
            let mut with = cmd.to_vec();
            with.push("--q8-weights");
            let m = model(&with);
            assert!(m.q8_weights && !m.q4_weights && !m.f32_weights, "{with:?}");
            for other in ["--q4-weights", "--f32-weights"] {
                let mut both = with.clone();
                both.push(other);
                assert!(parse(&both).is_err(), "{both:?}");
            }
        }
        // Training takes it too: the gradient passes through the 8-bit
        // weights to the LoRA adapters.
        let train = ["train", "--model", "m", "--data", "d.jsonl", "--q8-weights"];
        let t = model(&train);
        assert!(t.q8_weights && !t.q4_weights && !t.f32_weights);
        for other in ["--q4-weights", "--f32-weights"] {
            let mut both = train.to_vec();
            both.push(other);
            assert!(parse(&both).is_err(), "{both:?}");
        }
    }

    #[test]
    fn q4_selection_flags_parse_on_every_command_and_need_q4_weights() {
        let model = |args: &[&str]| match parse(args).expect("parse").command {
            Command::Train(t) => t.model,
            Command::Eval(e) => e.model,
            Command::Generate(g) => g.model,
            _ => panic!("expected train, eval or generate"),
        };
        let train = ["train", "--model", "m", "--data", "d.jsonl"];
        let eval = ["eval", "--model", "m", "--data", "d.jsonl"];
        let generate = ["generate", "--model", "m"];
        let flags = [
            "--q4-weights",
            "--q4-modules",
            "attn,head",
            "--q4-skip",
            "layers.0",
            "--q4-group",
            "32",
        ];
        for cmd in [&train[..], &eval[..], &generate[..]] {
            assert_eq!(model(cmd).q4_selection(), None, "{cmd:?}");
            let with = |extra: &[&'static str]| [cmd, extra].concat();
            assert_eq!(
                model(&with(&["--q4-weights"])).q4_selection(),
                Some(Q4Selection::default()),
                "{cmd:?}: the default is every decoder-block projection in groups of 64"
            );
            assert_eq!(
                model(&with(&flags)).q4_selection(),
                Some(Q4Selection {
                    modules: vec!["attn".to_string(), "head".to_string()],
                    skip: vec!["layers.0".to_string()],
                    group: Q4Group::new(32).unwrap(),
                }),
                "{cmd:?}"
            );
            for alone in [&flags[1..3], &flags[3..5], &flags[5..]] {
                assert!(parse(&with(alone)).is_err(), "{alone:?} needs --q4-weights");
            }
            for bad in ["48", "512", "x"] {
                let err = parse(&with(&["--q4-weights", "--q4-group", bad]))
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("--q4-group"), "{err}");
            }
            assert_eq!(
                model(&with(&["--q4-weights", "--q4-group", "256"])).q4_selection(),
                Some(Q4Selection {
                    group: Q4Group::new(256).unwrap(),
                    ..Q4Selection::default()
                }),
                "{cmd:?}"
            );
        }
    }

    #[test]
    fn state_path_sits_next_to_adapter() {
        assert_eq!(
            state_path_for(Path::new("out/a.safetensors")),
            PathBuf::from("out/a.safetensors.state.json")
        );
    }

    fn lora_meta() -> LoraMetadata {
        LoraMetadata {
            rank: 8,
            alpha: 16.0,
            target_modules: vec!["q_proj".into()],
            trained_modules: None,
            pissa_base: None,
            chat_template: None,
        }
    }

    #[test]
    fn lora_runs_save_their_lora_settings_and_base_runs_the_trained_modules() {
        assert_eq!(saved_metadata(&lora_meta(), "lora"), lora_meta());
        assert_eq!(saved_metadata(&lora_meta(), "LoRA"), lora_meta());
        let weights = saved_metadata(&lora_meta(), "Attn");
        assert_eq!(weights, LoraMetadata::trained_weights("attn"));
        assert_eq!(weights.trained_modules.as_deref(), Some("attn"));
        assert!(weights.target_modules.is_empty());
    }

    #[test]
    fn resume_needs_a_file_of_the_same_kind() {
        let weights = LoraMetadata::trained_weights("attn");
        let ok = |meta: Option<&LoraMetadata>, modules: &str| check_resume_file(meta, modules);
        assert!(ok(Some(&lora_meta()), "lora").is_ok());
        assert!(ok(None, "lora").is_ok());
        assert!(ok(Some(&weights), "attn").is_ok());
        assert!(ok(Some(&weights), "ATTN").is_ok());

        let err = ok(Some(&weights), "lora").unwrap_err().to_string();
        assert!(
            err.contains("not a LoRA adapter") && err.contains("attn"),
            "{err}"
        );
        let err = ok(Some(&weights), "mlp").unwrap_err().to_string();
        assert!(err.contains("attn") && err.contains("mlp"), "{err}");
        let err = ok(Some(&lora_meta()), "all").unwrap_err().to_string();
        assert!(
            err.contains("LoRA adapter") && err.contains("--train-modules lora"),
            "{err}"
        );
        assert!(ok(None, "all").is_err());
    }

    #[test]
    fn train_modules_select_the_embedding_only_when_asked() {
        let names = [
            EMBED_TOKENS,
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        ];
        let selected = |modules: &str| -> Vec<&str> {
            let cli = parse(&[
                "train",
                "--model",
                "m",
                "--data",
                "d",
                "--train-modules",
                modules,
            ])
            .unwrap();
            let Command::Train(args) = cli.command else {
                panic!("not a train command");
            };
            names
                .into_iter()
                .filter(|n| module_matches(&args.train_modules, n))
                .collect()
        };
        assert_eq!(selected("all"), &names[1..]);
        assert_eq!(selected("embed"), [EMBED_TOKENS]);
        assert_eq!(selected("Embedding"), [EMBED_TOKENS]);
        assert_eq!(selected("full"), names);
        assert_eq!(selected("FULL"), names);
        assert_eq!(selected("attn"), [names[1]]);
        assert_eq!(selected("head"), ["lm_head.weight"]);
        assert_eq!(
            saved_metadata(&lora_meta(), "Full"),
            LoraMetadata::trained_weights("full")
        );
        let weights = LoraMetadata::trained_weights("embed");
        assert!(check_resume_file(Some(&weights), "embed").is_ok());
        assert!(check_resume_file(Some(&weights), "full").is_err());
    }

    #[test]
    fn optimizer_state_that_fits_nothing_is_an_error() {
        let load = |matched, missing, unused| OptimizerLoad {
            matched,
            missing,
            unused,
        };
        assert_eq!(check_optimizer_load(load(4, 0, 0), 10).unwrap(), None);

        let err = check_optimizer_load(load(0, 4, 8), 10)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("none") && err.contains('8') && err.contains('4'),
            "{err}"
        );

        let warning = check_optimizer_load(load(3, 1, 2), 10)
            .unwrap()
            .expect("warning");
        assert!(
            warning.contains("matched 3")
                && warning.contains("1 start")
                && warning.contains("2 saved"),
            "{warning}"
        );

        // Saved before the first optimizer step: no moments to restore.
        assert_eq!(check_optimizer_load(load(0, 4, 0), 0).unwrap(), None);
        assert!(check_optimizer_load(load(0, 4, 0), 5).is_err());
        assert!(check_optimizer_load(load(0, 4, 2), 0).is_err());
    }

    #[test]
    fn loaded_line_names_what_was_loaded() {
        let p = Path::new("out/x.safetensors");
        let line = loaded_line(p, 8, Some(&LoraMetadata::trained_weights("mlp")));
        assert!(
            line.starts_with("weights:") && line.contains("--train-modules mlp"),
            "{line}"
        );
        assert_eq!(
            loaded_line(p, 8, Some(&lora_meta())),
            "lora:   out/x.safetensors (8 tensors)"
        );
    }

    #[test]
    fn exit_codes_are_0_1_2_and_unmet_errors_exit_with_2() {
        assert_eq!(
            [
                Exit::Success as i32,
                Exit::RuntimeError as i32,
                Exit::Unmet as i32
            ],
            [0, 1, 2]
        );
        let invalid = unmet("--seq-len must be at least 2");
        assert_eq!(Exit::for_error(invalid.as_ref()), Exit::Unmet);
        assert_eq!(invalid.to_string(), "--seq-len must be at least 2");
        let runtime: Box<dyn std::error::Error> = "the GPU device was lost".into();
        assert_eq!(Exit::for_error(runtime.as_ref()), Exit::RuntimeError);
        let no_adapter: Box<dyn std::error::Error> = Box::new(ContextError::NoAdapter {
            backends: ferrotensor_backend::wgpu::Backends::VULKAN,
            force_fallback_adapter: false,
        });
        assert_eq!(Exit::for_error(no_adapter.as_ref()), Exit::Unmet);
        let unsupported: Box<dyn std::error::Error> = Box::new(BuildError::UnsupportedModelType {
            model_type: "made_up_type".to_string(),
        });
        assert_eq!(Exit::for_error(unsupported.as_ref()), Exit::Unmet);
    }

    /// What `load_dataset` needs to read an SFT file: the byte-level
    /// tokenizer and a Llama-style config; no GPU.
    fn dataset_fixture(tag: &str) -> (PathBuf, Tokenizer, Lfm2Config) {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-data-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let tokenizer_path = dir.join("tokenizer.json");
        let tokenizer_json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        fs::write(&tokenizer_path, tokenizer_json.to_string()).unwrap();
        let tokenizer = Tokenizer::from_file(&tokenizer_path).unwrap();
        let config: Lfm2Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 259,
        }))
        .unwrap();
        (dir, tokenizer, config)
    }

    fn sft_args(data: PathBuf) -> DataArgs {
        DataArgs {
            data,
            task: Task::Sft,
            seq_len: 64,
            max_samples: None,
            no_chat_template: false,
            loss_mask: None,
            dpo_beta: ferrotensor_trainer::dpo::DEFAULT_BETA,
        }
    }

    #[test]
    fn a_jsonl_line_that_does_not_parse_exits_with_2_and_names_the_line() {
        let (dir, tokenizer, config) = dataset_fixture("jsonl");
        let path = dir.join("bad.jsonl");
        fs::write(
            &path,
            "{\"prompt\": \"a\", \"response\": \"b\"}\n{\"prompt\": \"x\", \"response\":\n",
        )
        .unwrap();
        let error = load_dataset(&sft_args(path), &tokenizer, &config)
            .err()
            .expect("line 2 is broken JSON");
        assert_eq!(Exit::for_error(error.as_ref()), Exit::Unmet);
        let message = error.to_string();
        assert!(message.contains("bad.jsonl: line 2: expected"), "{message}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_json_array_that_does_not_parse_exits_with_2() {
        let (dir, tokenizer, config) = dataset_fixture("json");
        let path = dir.join("bad.json");
        fs::write(&path, "[{\"prompt\": \"x\", \"response\":").unwrap();
        let error = load_dataset(&sft_args(path), &tokenizer, &config)
            .err()
            .expect("the array is cut off");
        assert_eq!(Exit::for_error(error.as_ref()), Exit::Unmet);
        let message = error.to_string();
        assert!(
            message.contains("bad.json: expected a JSON array of"),
            "{message}"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_plan_has_the_steps_that_the_sequences_fill() {
        let parsed = |extra: &[&str]| -> TrainArgs {
            let args = [&["train", "--model", "m", "--data", "d"], extra].concat();
            let Command::Train(args) = parse(&args).unwrap().command else {
                panic!("not a train command");
            };
            *args
        };
        for (examples, epochs, window) in (1..=33)
            .flat_map(|n| (1..=4).map(move |e| (n, e)))
            .flat_map(|(n, e)| [1, 3, 4, 8, 64].map(|w| (n, e, w)))
        {
            let label = format!("{examples} examples, {epochs} epochs, window {window}");
            let mut args = parsed(&["--epochs", &epochs.to_string()]);
            let steps = planned_steps(&args, examples, window, 0);
            let mut left = examples * epochs;
            let mut taken = 0;
            while left > 0 {
                left = left.saturating_sub(window);
                taken += 1;
            }
            assert_eq!(steps, taken, "{label}");
            // The rule before this one rounded every epoch up.
            if epochs == 1 || examples.is_multiple_of(window) {
                assert_eq!(steps, examples.div_ceil(window) * epochs, "{label}");
            }
            // Processes take steps until the one with the most has no more.
            for world in 1..=4 {
                args.world_size = world;
                let of_rank = |rank| {
                    args.rank = rank;
                    planned_steps(&args, examples, window, 0)
                };
                let plans: Vec<usize> = (0..world).map(of_rank).collect();
                let shard = ferrotensor_trainer::distributed::shard_indices;
                let most = (0..world).map(|rank| shard(examples, rank, world).len());
                let steps = (most.max().unwrap() * epochs).div_ceil(window);
                assert_eq!(plans, vec![steps; world], "{label}, {world} processes");
            }
        }
        let args = parsed(&["--max-steps", "5", "--epochs", "3"]);
        assert_eq!(planned_steps(&args, 9, 8, 7), 5);
    }

    #[test]
    fn an_interrupted_run_exits_with_130_and_names_the_step_and_the_resume_file() {
        assert_eq!(Exit::Interrupted as i32, 130);
        let saved = PathBuf::from("out/lora_adapters.safetensors");
        let error: Box<dyn std::error::Error> = Box::new(Interrupted::new(7, saved));
        assert_eq!(Exit::for_error(error.as_ref()), Exit::Interrupted);
        assert_eq!(error.to_string(), "interrupted at step 7");
        let interrupted = error.downcast_ref::<Interrupted>().unwrap();
        assert_eq!(interrupted.resume, "--resume out/lora_adapters.safetensors");
        assert_eq!(
            interrupted.hint(),
            "interrupted at step 7: saved out/lora_adapters.safetensors; \
             continue with --resume out/lora_adapters.safetensors"
        );
    }

    /// The flag is set before the loop's first check, so the first optimizer
    /// step is the last: the adapter and its state are saved as `--save-every`
    /// saves them, and the error reports step 1 and the file to resume.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_set_interrupt_flag_saves_after_the_current_step_and_reports_it() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-sigint-{}", std::process::id()));
        drop(tiny_base(&dir));
        let corpus = dir.join("corpus.txt");
        fs::write(
            &corpus,
            "the quick brown fox jumps over the lazy dog\n".repeat(16),
        )
        .unwrap();
        let out = dir.join("out");
        let cli = parse(&[
            "train",
            "--model",
            dir.to_str().unwrap(),
            "--data",
            corpus.to_str().unwrap(),
            "--task",
            "pretrain",
            "--seq-len",
            "16",
            "--out",
            out.to_str().unwrap(),
            "--max-steps",
            "3",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--warmup-steps",
            "0",
            "--f32-weights",
        ])
        .unwrap();
        let Command::Train(args) = cli.command else {
            panic!("not a train command");
        };
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let error =
            pollster::block_on(train_with_flag(*args, &flag, false, &Preemption::default()))
                .expect_err("the flag is set, so the run stops");
        let interrupted = error.downcast_ref::<Interrupted>().expect("Interrupted");
        let adapter = out.join("lora_adapters.safetensors");
        assert_eq!(interrupted.step, 1);
        assert_eq!(interrupted.saved, adapter);
        assert_eq!(
            interrupted.resume,
            format!("--resume {}", adapter.display())
        );
        assert_eq!(Exit::for_error(error.as_ref()), Exit::Interrupted);
        assert!(adapter.is_file());
        assert!(state_path_for(&adapter).is_file());
        let state = TrainingState::load(out.join("training_state.json")).unwrap();
        assert_eq!((state.step, state.total_steps), (1, 3));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn train_summary_json_has_every_field_and_nan_as_null() {
        let summary = TrainSummary {
            steps: 2,
            first_loss: Some(4.5),
            final_loss: f32::NAN,
            eval_loss_before: None,
            eval_loss_after: Some(3.25),
            measured_peak_mib: 1400,
            seconds: 1.5,
            out_dir: PathBuf::from("runs/a"),
            adapter: Some(PathBuf::from("runs/a/lora_adapters.safetensors")),
            q4_weights: None,
            q8_weights: None,
            loss_scaler: None,
            f16_tensors: None,
            autotune: None,
            dpo: None,
            keep_best: None,
            used: model_card::RunUsed::default(),
        };
        assert_eq!(
            serde_json::to_value(&summary).unwrap(),
            serde_json::json!({
                "steps": 2,
                "first_loss": 4.5,
                "final_loss": null,
                "eval_loss_before": null,
                "eval_loss_after": 3.25,
                "measured_peak_mib": 1400,
                "seconds": 1.5,
                "out_dir": "runs/a",
                "adapter": "runs/a/lora_adapters.safetensors",
            })
        );
        let scaled = TrainSummary {
            loss_scaler: Some(LossScalerRecord {
                scale: 32768.0,
                skipped_steps: 1,
                f16_overflows: 4,
            }),
            ..summary
        };
        assert_eq!(
            serde_json::to_value(&scaled).unwrap()["loss_scaler"],
            serde_json::json!({ "scale": 32768.0, "skipped_steps": 1, "f16_overflows": 4 })
        );
        let tuned = TrainSummary {
            autotune: Some(AutotuneRecord {
                mode: "on",
                seconds: 1.25,
                shapes_tuned: 7,
                shapes_cached: 2,
                shapes_open: 1,
                shapes_settled_at_end: 3,
                budget_exhausted: false,
                cache_file: Some(PathBuf::from("cache/autotune.txt")),
            }),
            ..scaled
        };
        assert_eq!(
            serde_json::to_value(&tuned).unwrap()["autotune"],
            serde_json::json!({
                "mode": "on", "seconds": 1.25, "shapes_tuned": 7, "shapes_cached": 2,
                "shapes_open": 1, "shapes_settled_at_end": 3, "budget_exhausted": false,
                "cache_file": "cache/autotune.txt",
            })
        );
        let kept = TrainSummary {
            keep_best: Some(keep_best::Record {
                best_step: Some(40),
                best_eval_loss: Some(2.25),
                stopped_early: true,
            }),
            ..tuned
        };
        let json = serde_json::to_value(&kept).unwrap();
        assert_eq!(
            (
                &json["best_step"],
                &json["best_eval_loss"],
                &json["stopped_early"]
            ),
            (
                &serde_json::json!(40),
                &serde_json::json!(2.25),
                &serde_json::json!(true)
            )
        );
        assert_eq!(json["steps"], 2, "the other keys keep their place: {json}");
    }

    #[test]
    fn the_fuse_decode_variable_turns_fusion_off_only_by_name() {
        assert!(fuse_decode_enabled(None));
        assert!(fuse_decode_enabled(Some("on")));
        assert!(fuse_decode_enabled(Some("auto")));
        for off in ["off", "OFF", " off ", "0", "false"] {
            assert!(!fuse_decode_enabled(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn eval_and_generate_summaries_serialize_their_fields() {
        let eval = EvalSummary {
            examples: 3,
            tokens: 40,
            loss: 2.0,
            perplexity: Some(7.5),
            seconds: 0.25,
            f16_overflows: Some(0),
            dpo: None,
        };
        assert_eq!(
            serde_json::to_value(&eval).unwrap(),
            serde_json::json!({
                "examples": 3, "tokens": 40, "loss": 2.0, "perplexity": 7.5, "seconds": 0.25,
                "f16_overflows": 0,
            })
        );
        let generate = GenerateSummary {
            text: "w5 w6".to_string(),
            prompt_tokens: 3,
            new_tokens: 2,
            tokens_per_second: 8.0,
            prefill_seconds: 0.5,
            kv_cache: true,
            f16_overflows: 0,
            draft_tokens_proposed: 5,
            draft_tokens_accepted: 3,
            profile: None,
        };
        assert_eq!(
            serde_json::to_value(&generate).unwrap(),
            serde_json::json!({
                "text": "w5 w6", "prompt_tokens": 3, "new_tokens": 2,
                "tokens_per_second": 8.0, "prefill_seconds": 0.5, "kv_cache": true,
                "f16_overflows": 0, "draft_tokens_proposed": 5, "draft_tokens_accepted": 3,
            })
        );
        assert!(generate
            .stats_line()
            .ends_with("kv cache on, 3 of 5 draft tokens accepted]"));
    }

    #[test]
    fn a_chatml_prompt_also_stops_at_im_end() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-stop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokenizer.json");
        let vocab = serde_json::json!({
            "<unk>": 0, "</s>": 1, "<|im_start|>": 2, "<|im_end|>": 3, "<|endoftext|>": 4,
        });
        let tokenizer_json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null, "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
        });
        std::fs::write(&path, tokenizer_json.to_string()).unwrap();
        let mut tokenizer = Tokenizer::from_file(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        // A base model's tokenizer can name `</s>` as its EOS.
        tokenizer.eos_token_id = 1;
        let config: Lfm2Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 5, "eos_token_id": [1, 4],
        }))
        .unwrap();
        assert_eq!(Prompt::raw(&tokenizer, &config, vec![2]).stop, [1, 1, 4, 4]);
        assert_eq!(
            Prompt::chatml(&tokenizer, &config, vec![2]).stop,
            [1, 1, 4, 4, 3]
        );
    }

    #[test]
    fn training_ends_a_reply_as_the_template_of_the_model_does_and_chat_stops_there() {
        let marks = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
        let phi = ["<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"];
        // The templates of OLMo 2 and Phi-3, that of Qwen without tools, and one whose end no list
        // of known ends holds.
        let cases: [(&[&str], &str, &str, &str); 4] = [
            (
                &marks,
                "<|endoftext|>",
                "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\n' + message['content'] + '\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}{% elif message['role'] == 'assistant' %}{% if not loop.last %}{{ '<|assistant|>\n'  + message['content'] + eos_token + '\n' }}{% else %}{{ '<|assistant|>\n'  + message['content'] + eos_token }}{% endif %}{% endif %}{% if loop.last and add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}{% endfor %}",
                "<|endoftext|>",
            ),
            (
                &phi,
                "<|endoftext|>",
                "{% for message in messages %}{% if message['role'] == 'system' %}{{'<|system|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'user' %}{{'<|user|>\n' + message['content'] + '<|end|>\n'}}{% elif message['role'] == 'assistant' %}{{'<|assistant|>\n' + message['content'] + '<|end|>\n'}}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% else %}{{ eos_token }}{% endif %}",
                "<|end|>",
            ),
            (
                &marks,
                "<|im_end|>",
                "{% for message in messages %}{{ '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}",
                "<|im_end|>",
            ),
            (
                &["<|done|>"],
                "</s>",
                "{% for message in messages %}{{ message.role + ': ' + message.content + '<|done|>' }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}",
                "<|done|>",
            ),
        ];
        let config: Lfm2Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 263, "eos_token_id": 0,
        }))
        .unwrap();
        for (marks, eos, template, end) in cases {
            let mut json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
            for (id, mark) in (259u32..).zip(marks) {
                json["model"]["vocab"][*mark] = id.into();
                json["added_tokens"]
                    .as_array_mut()
                    .unwrap()
                    .push(serde_json::json!({
                        "id": id, "content": mark, "single_word": false, "lstrip": false,
                        "rstrip": false, "normalized": false, "special": true,
                    }));
            }
            let own = serde_json::json!({
                "bos_token": "<s>", "eos_token": eos, "add_bos_token": false,
                "chat_template": template,
            });
            let path = Path::new("tokenizer.json");
            let tokenizer =
                Tokenizer::from_json_text(path, &json.to_string(), Some(&own.to_string())).unwrap();
            let end = tokenizer.vocab[end];
            // `train` and `finetune` make a row with this.
            let row =
                ferrotensor_trainer::build_sft_example(&tokenizer, "hi", "yo", None, true, 512)
                    .unwrap()
                    .unwrap();
            assert_eq!(row.target_ids.last(), Some(&end), "{template}");
            // `generate` stops at these; `chat` and `serve` take them from the same place.
            let (prompt, _) =
                build_generate_prompt(&tokenizer, &config, false, None, "hi").unwrap();
            assert!(prompt.stop.contains(&end), "{template}");
        }
    }

    #[test]
    fn prompt_raw_for_gpt2_style_tokenizer_does_not_stop_at_token_2() {
        let vocab = serde_json::json!({"!": 0, "\"": 1, "#": 2, "Notes:": 3, "<|endoftext|>": 4});
        let tokenizer_json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null, "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<|endoftext|>" },
        });
        let tokenizer = Tokenizer::from_json_text(
            Path::new("gpt2.json"),
            &tokenizer_json.to_string(),
            Some(r#"{"eos_token": "<|endoftext|>"}"#),
        )
        .unwrap();
        let config: Lfm2Config = serde_json::from_value(serde_json::json!({
            "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 5, "eos_token_id": 4,
        }))
        .unwrap();
        let prompt = Prompt::raw(&tokenizer, &config, vec![3]);
        assert!(prompt.stop.contains(&4));
        assert!(
            !prompt.stop.contains(&2),
            "token 2 is '#' in GPT-2, not an end token: {:?}",
            prompt.stop
        );
    }

    fn decoded(new_tokens: usize, decode_steps: usize, decode_ms: u64) -> Decoded {
        Decoded {
            new_tokens,
            cached_tokens: 0,
            prefill: Duration::from_millis(250),
            after_prefill: profile_report::GpuMark::default(),
            decode_steps,
            decode: Duration::from_millis(decode_ms),
            draft_proposed: 0,
            draft_accepted: 0,
            f16_overflows: 0,
        }
    }

    #[test]
    fn decode_speed_leaves_out_the_prefill() {
        // 4 tokens with max_new 4: the first comes from the prefill logits and
        // 3 one-token passes give the rest.
        let summary = GenerateSummary::new(String::new(), 7, &decoded(4, 3, 1500), true);
        assert_eq!(summary.tokens_per_second, 2.0);
        assert_eq!(summary.prefill_seconds, 0.25);
        assert_eq!(
            summary.stats_line(),
            "[7 prompt + 4 new tokens, prefill 0.25s, 2.0 tok/s, kv cache on]"
        );
    }

    #[test]
    fn decode_speed_is_null_without_a_decode_step() {
        let summary = GenerateSummary::new(String::new(), 7, &decoded(1, 0, 3), false);
        assert!(summary.tokens_per_second.is_nan());
        let json = serde_json::to_value(&summary).unwrap();
        assert_eq!(json["tokens_per_second"], serde_json::Value::Null);
        assert_eq!(json["new_tokens"], 1);
        assert_eq!(
            summary.stats_line(),
            "[7 prompt + 1 new tokens, prefill 0.25s, no decode step, kv cache off]"
        );
    }

    #[test]
    fn json_flag_parses_on_every_command_that_takes_it() {
        for command in ["train", "finetune", "eval"] {
            let cli = parse(&[command, "--model", "m", "--data", "d.jsonl", "--json"]).unwrap();
            let json = match cli.command {
                Command::Train(args) => args.json,
                Command::Finetune(args) => args.train.json,
                Command::Eval(args) => args.json,
                _ => false,
            };
            assert!(json, "{command}");
        }
        let cli = parse(&["generate", "--model", "m", "--json"]).unwrap();
        assert!(matches!(cli.command, Command::Generate(args) if args.json));
    }

    #[test]
    fn new_tokens_are_clipped_to_the_context() {
        assert_eq!(new_tokens_within(2048, 100, 128), Some(128));
        assert_eq!(new_tokens_within(2048, 1920, 128), Some(128));
        assert_eq!(new_tokens_within(2048, 1921, 128), Some(127));
        assert_eq!(new_tokens_within(10, 3, 20), Some(7));
        assert_eq!(new_tokens_within(10, 10, 20), Some(0));
    }

    #[test]
    fn a_prompt_longer_than_the_context_has_no_room() {
        assert_eq!(new_tokens_within(10, 11, 20), None);
        assert_eq!(new_tokens_within(0, 1, 0), None);
    }

    const INPUT: [u32; 7] = [5, 9, 5, 12, 9, 5, 20];
    const TARGET: [u32; 7] = [9, 5, 12, 9, 5, 20, 3];

    /// A random one-block byte-level model in `dir`, loaded as `train` loads
    /// a base whose weights train.
    fn tiny_base(dir: &Path) -> Loaded {
        tiny_base_with(dir, true)
    }

    /// [`tiny_base`] with the frozen weights stored as f32 or, by default, f16.
    fn tiny_base_with(dir: &Path, f32_weights: bool) -> Loaded {
        tiny_base_ctx(dir, f32_weights, 64)
    }

    pub(crate) fn tiny_base_ctx(dir: &Path, f32_weights: bool, context: usize) -> Loaded {
        let size = ferrotensor_trainer::pretrain::LlamaSize {
            layers: 1,
            hidden: 16,
            heads: 2,
            mlp_hidden: 32,
            // Room for the trainer's padding to 32 tokens.
            context,
            vocab: ferrotensor_loader::tokenizer::BYTE_LEVEL_VOCAB_SIZE,
        };
        fs::create_dir_all(dir).unwrap();
        ferrotensor_trainer::pretrain::write_random_llama(dir, &size, 0).unwrap();
        let tokenizer = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        pollster::block_on(load_base(
            &ModelArgs {
                model: dir.to_path_buf(),
                device: Device::Auto,
                f32_weights,
                f16_weights: false,
                q4_weights: false,
                q8_weights: false,
                q4: Q4Args::default(),
            },
            KernelTiming::Off,
        ))
        .unwrap()
    }

    /// The model `train --train-modules mode` builds, and the parameters it
    /// hands the optimizer.
    fn partial_model(
        base: &Loaded,
        dir: &Path,
        mode: &str,
    ) -> (Lfm2Model, HashMap<String, ferrotensor_autograd::Tensor>) {
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).unwrap();
        base.weights.set(Some(weights));
        let model = build_model(base, None, true).unwrap();
        let selected = select_train_params(&model, mode).unwrap();
        let model = model
            .with_trainable_base_weights(|name| selected.contains_key(name))
            .unwrap();
        (model, selected)
    }

    fn backward(base: &Loaded, model: &Lfm2Model) {
        let logits = model.forward(&base.engine, &INPUT, 0, None, None);
        ferrotensor_trainer::masked_cross_entropy(&logits, &TARGET, &[1; 7], &base.engine)
            .unwrap()
            .tensor
            .backward(&base.engine);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn only_the_selected_base_weights_get_a_gradient() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-frozen-{}", std::process::id()));
        let base = tiny_base(&dir);
        let names = [
            EMBED_TOKENS,
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
            "lm_head.weight",
        ];
        for (mode, expected) in [
            ("attn", &names[2..6]),
            ("mlp", &names[7..10]),
            ("head", &names[11..]),
            ("embed", &names[..1]),
            ("all", &names[1..]),
            ("full", &names[..]),
        ] {
            let (model, selected) = partial_model(&base, &dir, mode);
            backward(&base, &model);
            let mut with_grad: Vec<String> = model
                .named_params()
                .into_iter()
                .filter(|(_, tensor)| tensor.grad.borrow().is_some())
                .map(|(name, _)| name)
                .collect();
            with_grad.sort();
            let mut expected = expected.to_vec();
            expected.sort_unstable();
            assert_eq!(with_grad, expected, "--train-modules {mode}");
            let mut optimized: Vec<String> = selected.into_keys().collect();
            optimized.sort();
            assert_eq!(optimized, expected, "--train-modules {mode}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// One step with `--train-modules attn`: the attention weights move,
    /// every other weight keeps its bits, and the clipped norm is the norm of
    /// the attention gradients alone, summed by hand.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_partial_step_moves_and_measures_only_the_selected_weights() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-step-{}", std::process::id()));
        let base = tiny_base(&dir);
        let host = |data: &ferrotensor_backend::UnifiedTensor| {
            pollster::block_on(data.to_vec(&base.ctx)).expect("GPU readback")
        };
        let (model, selected) = partial_model(&base, &dir, "attn");
        let params: Vec<_> = selected.values().cloned().collect();
        backward(&base, &model);
        let by_hand = params
            .iter()
            .flat_map(|p| host(p.grad.borrow().as_ref().unwrap()))
            .map(|g| f64::from(g).powi(2))
            .sum::<f64>()
            .sqrt();
        let before: HashMap<String, Vec<f32>> = model
            .named_params()
            .into_iter()
            .map(|(name, tensor)| {
                tensor.zero_grad();
                (name, host(tensor.data.as_ref()))
            })
            .collect();

        let mut trainer = Trainer::new(
            model,
            Box::new(AdamW::new(base.engine.clone(), 1e-2)),
            base.ctx.clone(),
            base.engine.clone(),
        )
        .with_clip_grad_norm(1.0);
        let stats = trainer.train_step(&INPUT, &TARGET, &params).unwrap();
        let norm = f64::from(stats.grad_norm.unwrap());
        assert!(
            (norm - by_hand).abs() <= 1e-4 * by_hand,
            "step norm {norm}, by hand {by_hand}"
        );
        for (name, tensor) in trainer.model.named_params() {
            let after = host(tensor.data.as_ref());
            if selected.contains_key(&name) {
                assert_ne!(after, before[&name], "{name} did not move");
            } else {
                assert_eq!(after, before[&name], "{name} moved");
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Greedy decoding with the KV cache reads back one token id per step.
    /// Runs of 1 and 9 new tokens share the prefill, so their difference is
    /// 8 decode steps.
    #[test]
    #[ignore = "needs a GPU"]
    fn greedy_decoding_reads_back_one_token_id_per_step() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-decode-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let prompt = Prompt {
            ids: INPUT.to_vec(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        let work = |max_new: usize| {
            let mut sampler = Sampler::new(0.0, 0, 1.0, None);
            let mut cache =
                DecodeCache::new(&base, &model, INPUT.len() + max_new, KvCacheDtype::F32);
            assert!(cache.is_some());
            let before = base.ctx.gpu_counters();
            let decoded = pollster::block_on(generate_tokens(
                &base,
                &model,
                &prompt,
                max_new,
                &mut sampler,
                cache.as_mut(),
                0,
                |_| {},
            ))
            .unwrap();
            assert_eq!(decoded.new_tokens, max_new);
            base.ctx.gpu_counters().since(&before)
        };
        let (one, nine) = (work(1), work(9));
        let steps = 8;
        let dispatches = (nine.dispatches - one.dispatches) / steps;
        let readback_bytes = (nine.readback_bytes - one.readback_bytes) / steps;
        let logits_row = 4 * base.config.vocab_size as u64;
        eprintln!(
            "per decode step: {dispatches} dispatches, {readback_bytes} readback bytes \
             (reading the logits row back took {logits_row})"
        );
        assert_eq!(nine.readbacks - one.readbacks, steps);
        assert_eq!(readback_bytes, 4);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Index of the largest value: the host reference for greedy decoding.
    fn host_argmax(row: &[f32]) -> u32 {
        let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
        best.map_or(0, |(index, _)| index as u32)
    }

    /// Prefill with the head on the last row only, then single-token steps:
    /// every returned row equals the last row of the full forward over the
    /// same ids, and the greedy token (host argmax, and the GPU argmax of
    /// `sample_last_row`) is the host argmax of that full row.
    #[test]
    #[ignore = "needs a GPU"]
    fn cached_steps_give_the_last_row_of_the_full_forward() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-lastrow-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let vocab = base.config.vocab_size;
        let host = |t: &ferrotensor_autograd::Tensor| {
            pollster::block_on(t.data.to_vec(&base.ctx)).expect("GPU readback")
        };
        let steps = 9;
        let mut cache =
            DecodeCache::new(&base, &model, INPUT.len() + steps, KvCacheDtype::F32).unwrap();
        assert_eq!(cache.reuse(&base, &INPUT, INPUT.len() + steps), 0);
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        let mut tokens = INPUT.to_vec();
        let mut fed = INPUT.to_vec();
        for step in 0..steps {
            let cached = no_grad(|| cache.feed(&base, &model, &fed));
            let cached_row = host(&cached);
            assert_eq!(cached_row.len(), vocab, "step {step}: one row of logits");
            let full = host(&no_grad(|| {
                model.forward(&base.engine, &tokens, 0, None, None)
            }));
            let full_row = &full[full.len() - vocab..];
            for (i, (a, b)) in cached_row.iter().zip(full_row).enumerate() {
                assert!((a - b).abs() <= 1e-3, "step {step}, logit {i}: {a} vs {b}");
            }
            let expected = host_argmax(full_row);
            assert_eq!(host_argmax(&cached_row), expected, "step {step}");
            let picked =
                pollster::block_on(sample_last_row(&base, &mut sampler, &cached.data)).unwrap();
            assert_eq!(picked, expected, "step {step}: GPU argmax");
            tokens.push(expected);
            fed = vec![expected];
        }
        assert_eq!(cache.ids.len(), INPUT.len() + steps - 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The tokens greedy decoding picks after `prompt`, from a pass over every
    /// prefix with no cache, a host embedding lookup and a host argmax.
    fn full_forward_greedy(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &[u32],
        count: usize,
    ) -> Vec<u32> {
        let vocab = base.config.vocab_size;
        let mut tokens = prompt.to_vec();
        let mut picked = Vec::new();
        for _ in 0..count {
            let logits = no_grad(|| model.forward(&base.engine, &tokens, 0, None, None));
            let full = pollster::block_on(logits.data.to_vec(&base.ctx)).expect("GPU readback");
            let next = host_argmax(&full[full.len() - vocab..]);
            tokens.push(next);
            picked.push(next);
        }
        picked
    }

    /// The loop `generate_tokens` ran for greedy decoding with a cache before
    /// ids were read a step behind: every id is read before the next step is
    /// recorded, and the lookup of its embedding is on the host. Returns the
    /// tokens and the number of steps after the prompt's; `cache.ids` is left
    /// as that loop leaves it.
    fn read_first_decode(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &Prompt,
        max_new: usize,
        cache: &mut DecodeCache,
    ) -> (Vec<u32>, usize) {
        let vocab = base.config.vocab_size;
        let held = cache.reuse(base, &prompt.ids, prompt.ids.len() + max_new);
        let pick = |logits: &ferrotensor_autograd::Tensor| {
            let row = pollster::block_on(logits.data.to_vec(&base.ctx)).expect("GPU readback");
            host_argmax(&row[row.len() - vocab..])
        };
        let logits = no_grad(|| cache.feed(base, model, &prompt.ids[held..]));
        let mut next = pick(&logits);
        let mut generated = Vec::new();
        let mut steps = 0;
        while generated.len() < max_new {
            if prompt.stop.contains(&next) {
                break;
            }
            generated.push(next);
            if generated.len() == max_new {
                break;
            }
            let logits = no_grad(|| cache.feed(base, model, &[next]));
            next = pick(&logits);
            steps += 1;
        }
        (generated, steps)
    }

    /// `generate_tokens` with a greedy sampler: the text it streams and what
    /// it reports.
    fn greedy_run(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &Prompt,
        max_new: usize,
        cache: Option<&mut DecodeCache>,
    ) -> (String, Decoded) {
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        let mut text = String::new();
        let decoded = pollster::block_on(generate_tokens(
            base,
            model,
            prompt,
            max_new,
            &mut sampler,
            cache,
            0,
            |delta| text.push_str(delta),
        ))
        .unwrap();
        (text, decoded)
    }

    /// The keys and values a cache holds at its first `rows` positions.
    fn cached_rows(base: &Loaded, cache: &DecodeCache, rows: usize) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        for layer in &cache.kv.layers {
            for tensor in [&layer.key, &layer.value] {
                let all =
                    pollster::block_on(tensor.to_vec_widened(&base.ctx)).expect("GPU readback");
                out.push(all[..rows * tensor.shape[2]].to_vec());
            }
        }
        out
    }

    /// Reading ids a step behind gives the tokens, the text, the step count
    /// and the cache of the loop that reads each id first, and the tokens of a
    /// pass over every prefix, for 24 steps. The runs end at `max_new`, at a
    /// stop token in the middle, and at a stop token that is the first pick;
    /// a second turn then reuses the cache the first one left.
    fn check_ahead_parity(base: &Loaded) {
        // The counts below are of ids read. A pass of 2 rows or more with f16
        // weights also reads the overflow counter around it when the coop
        // kernels are routed, so they are off here, as the kernels were for
        // these short passes before.
        base.engine.set_coop_routed(false);
        base.engine.set_flash_coop(false);
        let model = build_model(base, None, false).unwrap();
        assert!(model.supports_token_buffer(&base.engine));
        let count = 24;
        let reference = full_forward_greedy(base, &model, &INPUT, count);
        // A stop token that first appears late in the reference run.
        let mid = (1..count - 1)
            .filter(|&i| !reference[..i].contains(&reference[i]))
            .max()
            .unwrap_or(0);
        let mut saw_dropped_step = false;
        eprintln!("mid-run stop token {} at step {mid}", reference[mid]);
        let cases = [
            (Vec::new(), count),
            (vec![reference[mid]], count),
            (vec![reference[0]], count),
            (Vec::new(), 1),
            (Vec::new(), 2),
        ];
        for (stop, max_new) in cases {
            let label = format!("stop {stop:?}, max_new {max_new}");
            let prompt = Prompt {
                ids: INPUT.to_vec(),
                stop: stop.clone(),
                stop_text: Vec::new(),
                cancel: None,
            };
            let expected = stop
                .iter()
                .filter_map(|s| reference.iter().position(|r| r == s))
                .min()
                .map_or(max_new, |p| p.min(max_new));
            let capacity = INPUT.len() + max_new;
            let mut old = DecodeCache::new(base, &model, capacity, KvCacheDtype::F32).unwrap();
            let (old_tokens, old_steps) =
                read_first_decode(base, &model, &prompt, max_new, &mut old);
            assert_eq!(
                old_tokens,
                reference[..expected],
                "{label}: read-first loop"
            );

            let before = base.ctx.gpu_counters();
            let (plain_text, plain) = greedy_run(base, &model, &prompt, max_new, None);
            let plain_counted = base.ctx.gpu_counters().since(&before);
            let mut cache = DecodeCache::new(base, &model, capacity, KvCacheDtype::F32).unwrap();
            let before = base.ctx.gpu_counters();
            let (text, decoded) = greedy_run(base, &model, &prompt, max_new, Some(&mut cache));
            let counted = base.ctx.gpu_counters().since(&before);
            // Readbacks of the loop that reads each id first: one for the
            // prompt and one per step. The new loop starts one readback per
            // step it records, and a step is recorded before the id of the
            // step before it is read, so after the last id is read (the stop
            // token, read in turn `i` of `i` generated tokens) the step that
            // would pick the token after it has been recorded too: `i + 1`
            // steps for `i` read ids, while a step is recorded only if a
            // token can still follow it (`i + 1 < max_new`). That step is the
            // dropped one, and with it the new loop has one readback more
            // than the old one. With no stop token, or a stop token that is
            // the first pick or the last token that fits, nothing is dropped.
            let dropped = usize::from(expected >= 1 && expected + 1 < max_new);
            saw_dropped_step |= dropped == 1;
            assert_eq!(
                plain_counted.readbacks,
                plain.decode_steps as u64 + 1,
                "{label}: readbacks of the read-first loop"
            );
            assert_eq!(
                counted.readbacks,
                (decoded.decode_steps + 1 + dropped) as u64,
                "{label}: readbacks of the loop that reads a step behind"
            );
            assert_eq!(
                counted.readback_bytes,
                4 * counted.readbacks,
                "{label}: only ids"
            );
            assert_eq!(decoded.new_tokens, expected, "{label}");
            assert_eq!(decoded.new_tokens, plain.new_tokens, "{label}");
            assert_eq!(text, plain_text, "{label}: streamed text");
            assert_eq!(decoded.decode_steps, old_steps, "{label}: steps");
            assert_eq!(decoded.decode_steps, plain.decode_steps, "{label}: steps");
            assert_eq!(cache.ids, old.ids, "{label}: ids in the cache");
            assert_eq!(
                cached_rows(base, &cache, cache.ids.len()),
                cached_rows(base, &old, old.ids.len()),
                "{label}: keys and values"
            );

            // The next chat turn: the reply, the stop token if there was
            // one, and a new message. The slot the dropped step wrote lies
            // inside the new prompt and is written again.
            let mut ids = INPUT.to_vec();
            ids.extend(&old_tokens);
            ids.extend(stop.iter().take(usize::from(expected < max_new)));
            ids.extend([40, 41]);
            let second = Prompt {
                ids,
                stop: Vec::new(),
                stop_text: Vec::new(),
                cancel: None,
            };
            let keep = cache
                .ids
                .iter()
                .zip(&second.ids)
                .take_while(|(a, b)| a == b)
                .count()
                .min(second.ids.len() - 1);
            let (again_tokens, _) = read_first_decode(base, &model, &second, 8, &mut old);
            let (again_plain, plain_second) = greedy_run(base, &model, &second, 8, None);
            let (again_text, again) = greedy_run(base, &model, &second, 8, Some(&mut cache));
            assert_eq!(again.cached_tokens, keep, "{label}: cached tokens");
            assert_eq!(again.new_tokens, 8, "{label}");
            assert_eq!(again.new_tokens, plain_second.new_tokens, "{label}");
            assert_eq!(again_text, again_plain, "{label}: second turn text");
            let second_reference = full_forward_greedy(base, &model, &second.ids, 8);
            assert_eq!(again_tokens, second_reference, "{label}: second turn");
            assert_eq!(cache.ids, old.ids, "{label}: ids after the second turn");
            assert_eq!(
                cached_rows(base, &cache, cache.ids.len()),
                cached_rows(base, &old, old.ids.len()),
                "{label}: keys and values after the second turn"
            );
        }
        if mid >= 1 {
            assert!(
                saw_dropped_step,
                "the mid-run stop token must drop a recorded step"
            );
        }
        check_f16_cache(base, &model);
    }

    /// The default f16 KV cache, where the device keeps it: the loop that
    /// reads a step behind and the loop that reads each id first run the same
    /// kernels over it, so tokens, ids, keys and values are equal, for a run
    /// to `max_new` and for a stop token in the middle.
    fn check_f16_cache(base: &Loaded, model: &Lfm2Model) {
        let max_new = 24;
        let capacity = INPUT.len() + max_new;
        let new_cache = || DecodeCache::new(base, model, capacity, KvCacheDtype::F16).unwrap();
        if new_cache().kv.layers[0].key.dtype != DType::FP16 {
            eprintln!("skipped: this device keeps the KV cache in f32");
            return;
        }
        let free = Prompt {
            ids: INPUT.to_vec(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        let (tokens, _) = read_first_decode(base, model, &free, max_new, &mut new_cache());
        let mid = (1..tokens.len() - 1)
            .filter(|&i| !tokens[..i].contains(&tokens[i]))
            .max()
            .unwrap_or(0);
        for stop in [Vec::new(), vec![tokens[mid]]] {
            let label = format!("f16 cache, stop {stop:?}");
            let prompt = Prompt {
                ids: INPUT.to_vec(),
                stop: stop.clone(),
                stop_text: Vec::new(),
                cancel: None,
            };
            let mut old = new_cache();
            let (old_tokens, old_steps) =
                read_first_decode(base, model, &prompt, max_new, &mut old);
            let mut cache = new_cache();
            let (_, decoded) = greedy_run(base, model, &prompt, max_new, Some(&mut cache));
            let expected = if stop.is_empty() { max_new } else { mid };
            assert_eq!(old_tokens.len(), expected, "{label}");
            assert_eq!(decoded.new_tokens, expected, "{label}");
            assert_eq!(decoded.decode_steps, old_steps, "{label}");
            assert_eq!(cache.ids, old.ids, "{label}: ids");
            assert_eq!(
                cached_rows(base, &cache, cache.ids.len()),
                cached_rows(base, &old, old.ids.len()),
                "{label}: keys and values"
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn reading_ids_a_step_behind_decodes_what_the_read_first_loop_decodes() {
        for (name, f32_weights) in [("f32", true), ("f16", false)] {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-ahead-{name}-{}", std::process::id()));
            let base = tiny_base_with(&dir, f32_weights);
            check_ahead_parity(&base);
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// Step `n + 1` is recorded before step `n` is read: after two
    /// `issue_step` calls, both steps are in the counters while neither id has
    /// been read, each step has started one 4-byte readback, and the ids they
    /// give are those of a pass over every prefix.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_next_step_is_recorded_before_the_last_id_is_read() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-order-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let mut cache =
            DecodeCache::new(&base, &model, INPUT.len() + 4, KvCacheDtype::F32).unwrap();
        let logits = no_grad(|| cache.feed(&base, &model, &INPUT));
        let first = argmax_buffer(&base, &logits.data);
        let first_id = pollster::block_on(first.to_vec(&base.ctx)).unwrap()[0].to_bits();
        let before = base.ctx.gpu_counters();
        let a = issue_step(&base, &model, &mut cache.kv, INPUT.len(), &first).unwrap();
        let one = base.ctx.gpu_counters().since(&before);
        let b = issue_step(&base, &model, &mut cache.kv, INPUT.len() + 1, &a.picks).unwrap();
        let two = base.ctx.gpu_counters().since(&before);
        assert!(one.dispatches > 0);
        assert_eq!(
            two.dispatches,
            2 * one.dispatches,
            "step 2 is recorded before step 1 is read"
        );
        assert_eq!((one.readbacks, two.readbacks), (1, 2));
        assert_eq!((one.readback_bytes, two.readback_bytes), (4, 8));
        let a_id = a.read.finish(&base.ctx).unwrap()[0].to_bits();
        let b_id = b.read.finish(&base.ctx).unwrap()[0].to_bits();
        let mut tokens = INPUT.to_vec();
        tokens.push(first_id);
        let expected = full_forward_greedy(&base, &model, &tokens, 2);
        assert_eq!([a_id, b_id], [expected[0], expected[1]]);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// An f16 cache holds half the bytes of an f32 one, stays f16 when it
    /// grows, and gives the last row of the full forward within the rounding
    /// of its keys and values.
    // Each stored key and value differs from its f32 value by at most 2^-11
    // of its size (these values are in the normal f16 range). The model is
    // one layer of small random weights, so the logits are of order 1 or
    // less and the error reaches them as a small fraction of that; 5e-3 is a
    // bound set by argument, not measured, and is far below the spread
    // of logits that would change a decoded token. The tokens fed are those
    // of the full forward, so a near tie in the logits cannot split the runs.
    #[test]
    #[ignore = "needs a GPU; run with --ignored --test-threads=1"]
    fn an_f16_cache_halves_the_bytes_and_matches_the_full_forward_within_rounding() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-kv16-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let vocab = base.config.vocab_size;
        let host = |t: &ferrotensor_autograd::Tensor| {
            pollster::block_on(t.data.to_vec(&base.ctx)).expect("GPU readback")
        };
        let steps = 6;
        let capacity = INPUT.len() + 3;
        let mut cache = DecodeCache::new(&base, &model, capacity, KvCacheDtype::F16).unwrap();
        let wide = DecodeCache::new(&base, &model, capacity, KvCacheDtype::F32).unwrap();
        for (half, full) in cache.kv.layers.iter().zip(&wide.kv.layers) {
            for (h, f) in [(&half.key, &full.key), (&half.value, &full.value)] {
                assert_eq!(h.dtype, DType::FP16);
                assert_eq!(f.dtype, DType::FP32);
                assert_eq!(h.shape, f.shape);
                assert_eq!(2 * h.size_in_bytes(), f.size_in_bytes());
            }
        }
        let mut tokens = INPUT.to_vec();
        let mut fed = INPUT.to_vec();
        for step in 0..steps {
            if step == 4 {
                // The cache holds 10 positions and the next step needs an 11th:
                // it doubles, as the model's 64 positions allow.
                let keep = cache.reuse(&base, &tokens, tokens.len() + 1);
                assert_eq!(keep, tokens.len() - 1);
                assert_eq!(cache.capacity, 2 * capacity);
                for layer in &cache.kv.layers {
                    assert_eq!(layer.key.dtype, DType::FP16);
                    assert_eq!(layer.value.dtype, DType::FP16);
                    assert_eq!(layer.key.shape[1], 2 * capacity);
                }
            }
            let cached_row = host(&no_grad(|| cache.feed(&base, &model, &fed)));
            assert_eq!(cached_row.len(), vocab, "step {step}: one row of logits");
            let full = host(&no_grad(|| {
                model.forward(&base.engine, &tokens, 0, None, None)
            }));
            let full_row = &full[full.len() - vocab..];
            for (i, (a, b)) in cached_row.iter().zip(full_row).enumerate() {
                assert!((a - b).abs() <= 5e-3, "step {step}, logit {i}: {a} vs {b}");
            }
            let next = host_argmax(full_row);
            tokens.push(next);
            fed = vec![next];
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The pass without a cache runs the head on the last row too, and
    /// decodes the same text as the pass with one.
    #[test]
    #[ignore = "needs a GPU"]
    fn decoding_without_a_cache_matches_decoding_with_one() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-nocache-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let vocab = base.config.vocab_size;
        let host = |t: &ferrotensor_autograd::Tensor| {
            pollster::block_on(t.data.to_vec(&base.ctx)).expect("GPU readback")
        };
        let single = host(&no_grad(|| last_row_logits(&base, &model, &INPUT)));
        let full = host(&no_grad(|| {
            model.forward(&base.engine, &INPUT, 0, None, None)
        }));
        assert_eq!(single.len(), vocab);
        for (i, (a, b)) in single.iter().zip(&full[full.len() - vocab..]).enumerate() {
            assert!((a - b).abs() <= 1e-3, "logit {i}: {a} vs {b}");
        }
        let prompt = Prompt {
            ids: INPUT.to_vec(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        let max_new = 9;
        let run = |cached: bool| {
            let mut sampler = Sampler::new(0.0, 0, 1.0, None);
            let mut cache =
                DecodeCache::new(&base, &model, INPUT.len() + max_new, KvCacheDtype::F32)
                    .filter(|_| cached);
            assert_eq!(cache.is_some(), cached);
            let mut text = String::new();
            let decoded = pollster::block_on(generate_tokens(
                &base,
                &model,
                &prompt,
                max_new,
                &mut sampler,
                cache.as_mut(),
                0,
                |delta| text.push_str(delta),
            ))
            .unwrap();
            (text, decoded.new_tokens)
        };
        let (with_cache, without_cache) = (run(true), run(false));
        assert_eq!(with_cache.1, max_new);
        assert_eq!(with_cache, without_cache);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// `reuse` always leaves the last prompt token to run, so `feed` never
    /// gets an empty slice: an identical prompt, a prompt that is a prefix of
    /// the cached ids, a one-token prompt and an empty one.
    #[test]
    #[ignore = "needs a GPU"]
    fn reuse_never_caches_the_whole_prompt() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-reuse-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let prompt = Prompt {
            ids: INPUT.to_vec(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        let max_new = 2;
        let mut cache = DecodeCache::new(&base, &model, 16, KvCacheDtype::F32).unwrap();
        let run = |cache: &mut DecodeCache, prompt: &Prompt| {
            let mut sampler = Sampler::new(0.0, 0, 1.0, None);
            let mut text = String::new();
            let decoded = pollster::block_on(generate_tokens(
                &base,
                &model,
                prompt,
                max_new,
                &mut sampler,
                Some(cache),
                0,
                |delta| text.push_str(delta),
            ))
            .unwrap();
            (decoded.cached_tokens, text)
        };
        let (first_cached, first_text) = run(&mut cache, &prompt);
        assert_eq!(first_cached, 0);
        // The cache now holds the prompt and one generated token; the same
        // prompt again reuses all but its last token and decodes the same.
        let (again_cached, again_text) = run(&mut cache, &prompt);
        assert_eq!(again_cached, INPUT.len() - 1);
        assert_eq!(again_text, first_text);

        let total = INPUT.len() + max_new;
        assert_eq!(cache.reuse(&base, &INPUT, total), INPUT.len() - 1);
        assert_eq!(cache.reuse(&base, &INPUT[..3], total), 2);
        assert_eq!(cache.reuse(&base, &INPUT[..1], total), 0);
        assert_eq!(cache.reuse(&base, &[], total), 0);
        cache.feed(&base, &model, &INPUT);
        assert_eq!(cache.reuse(&base, &INPUT, total), INPUT.len() - 1);

        let empty = Prompt {
            ids: Vec::new(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        let refused = pollster::block_on(generate_tokens(
            &base,
            &model,
            &empty,
            max_new,
            &mut sampler,
            Some(&mut cache),
            0,
            |_| {},
        ));
        assert!(refused.is_err(), "an empty prompt must be refused");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A cached prefill of 64 ids under `no_grad`: with the head on the last
    /// row, the logits that stay alive are one row `[1, vocab]` instead of 64
    /// rows `[1, 64, vocab]`, and the peak of live GPU bytes is lower by at
    /// least 8 rows of logits.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_last_row_head_lowers_the_prefill_memory() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-prefill-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let ids: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 250).collect();
        let row = 4 * base.config.vocab_size as u64;
        let memory = base.ctx.memory();
        let measure = |last_row_only: bool| {
            let mut cache = DecodeCache::new(&base, &model, ids.len(), KvCacheDtype::F32).unwrap();
            let before = memory.live_bytes();
            memory.reset_peak();
            let logits = no_grad(|| {
                if last_row_only {
                    cache.feed(&base, &model, &ids)
                } else {
                    model.forward(&base.engine, &ids, 0, Some(&mut cache.kv), None)
                }
            });
            let live = memory.live_bytes().saturating_sub(before);
            let peak = memory.peak_live_bytes().saturating_sub(before);
            drop(logits);
            (live, peak)
        };
        // One pass of each first, so buffers made once (and the pool) are in
        // place on both sides.
        measure(false);
        measure(true);
        let (full_live, full_peak) = measure(false);
        let (last_live, last_peak) = measure(true);
        eprintln!(
            "prefill of 64 ids: live after {full_live} B full, {last_live} B last row; \
             peak {full_peak} B full, {last_peak} B last row"
        );
        assert!(full_live >= 64 * row, "the full pass keeps 64 rows");
        assert!(last_live <= 4 * row, "the last-row pass keeps one row");
        assert!(
            last_peak + 8 * row <= full_peak,
            "peak {last_peak} B is not 8 rows ({} B) below {full_peak} B",
            8 * row
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    // ----- speculative decoding -----

    /// `generate_tokens` with a greedy sampler and `draft_tokens` guesses per
    /// pass: the text it streams and what it reports.
    fn run_with_drafts(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &Prompt,
        max_new: usize,
        cache: Option<&mut DecodeCache>,
        draft_tokens: usize,
    ) -> (String, Decoded) {
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        let mut text = String::new();
        let decoded = pollster::block_on(generate_tokens(
            base,
            model,
            prompt,
            max_new,
            &mut sampler,
            cache,
            draft_tokens,
            |delta| text.push_str(delta),
        ))
        .unwrap();
        (text, decoded)
    }

    /// What a speculative run reported and how many readbacks it took.
    struct SpecRun {
        text: String,
        run: Speculated,
        readbacks: u64,
        readback_bytes: u64,
    }

    /// `generate_tokens` with `draft_tokens` guesses per pass, as a [`SpecRun`].
    fn counted_generate(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &Prompt,
        max_new: usize,
        cache: &mut DecodeCache,
        draft_tokens: usize,
    ) -> SpecRun {
        let before = base.ctx.gpu_counters();
        let (text, decoded) =
            run_with_drafts(base, model, prompt, max_new, Some(cache), draft_tokens);
        let counted = base.ctx.gpu_counters().since(&before);
        SpecRun {
            text,
            run: Speculated {
                new_tokens: decoded.new_tokens,
                decode_steps: decoded.decode_steps,
                proposed: decoded.draft_proposed,
                accepted: decoded.draft_accepted,
                f16_overflows: decoded.f16_overflows,
            },
            readbacks: counted.readbacks,
            readback_bytes: counted.readback_bytes,
        }
    }

    /// [`decode_speculative`] with `drafter` after a prompt pass, as a
    /// [`SpecRun`]: the entry for drafters that do not read the text.
    fn counted_drafts(
        base: &Loaded,
        model: &Lfm2Model,
        prompt: &Prompt,
        max_new: usize,
        cache: &mut DecodeCache,
        drafter: &mut impl Drafter,
    ) -> SpecRun {
        let before = base.ctx.gpu_counters();
        let held = cache.reuse(base, &prompt.ids, prompt.ids.len() + max_new);
        let logits = no_grad(|| cache.feed(base, model, &prompt.ids[held..]));
        let mut sampler = Sampler::new(0.0, 0, 1.0, None);
        let first = pollster::block_on(sample_last_row(base, &mut sampler, &logits.data)).unwrap();
        let mut text = String::new();
        let plan = Plan {
            max_new,
            max_draft: 8,
        };
        let run = pollster::block_on(decode_speculative(
            base,
            model,
            prompt,
            plan,
            cache,
            (drafter, first),
            &mut |delta: &str| text.push_str(delta),
        ))
        .unwrap();
        let counted = base.ctx.gpu_counters().since(&before);
        SpecRun {
            text,
            run,
            readbacks: counted.readbacks,
            readback_bytes: counted.readback_bytes,
        }
    }

    /// A drafter that proposes the tokens of `table` after the ones pushed,
    /// whatever the text is: with the model's own tokens in `table` every
    /// guess is right, and a changed entry makes the guess that reaches it
    /// wrong.
    struct Oracle {
        table: Vec<u32>,
        pushed: usize,
    }

    impl Oracle {
        fn new(table: &[u32]) -> Self {
            Self {
                table: table.to_vec(),
                pushed: 0,
            }
        }

        /// The table with entry `at` changed to another id.
        fn wrong_at(table: &[u32], at: usize) -> Self {
            let mut oracle = Self::new(table);
            oracle.table[at] = (oracle.table[at] + 1) % 250;
            oracle
        }
    }

    impl Drafter for Oracle {
        fn push(&mut self, _token: u32) {
            self.pushed += 1;
        }

        fn draft(&self, max: usize) -> &[u32] {
            let from = self.pushed.min(self.table.len());
            &self.table[from..self.table.len().min(from + max)]
        }
    }

    /// What the speculative loop does, by its definition, when the model's
    /// greedy picks are `reference`: `reference[i]` is the pick after the
    /// prompt and `reference[..i]`. Nothing here reads a model, so it is the
    /// host mirror of the loop.
    #[derive(Debug, PartialEq)]
    struct Sim {
        tokens: Vec<u32>,
        passes: usize,
        proposed: usize,
        accepted: usize,
    }

    fn simulate(
        drafter: &mut impl Drafter,
        reference: &[u32],
        stop: &[u32],
        max_new: usize,
        max_draft: usize,
    ) -> Sim {
        let mut sim = Sim {
            tokens: Vec::new(),
            passes: 0,
            proposed: 0,
            accepted: 0,
        };
        // `next` is `reference[at]`.
        let mut at = 0;
        while sim.tokens.len() < max_new {
            let next = reference[at];
            if stop.contains(&next) {
                break;
            }
            sim.tokens.push(next);
            drafter.push(next);
            let room = max_new - sim.tokens.len();
            if room == 0 {
                break;
            }
            let drafts = drafter.draft(max_draft.min(room - 1)).to_vec();
            sim.passes += 1;
            sim.proposed += drafts.len();
            // The pass picks `reference[at + 1 + i]` after the guess `i`.
            let mut kept = 0;
            while kept < drafts.len() && drafts[kept] == reference[at + 1 + kept] {
                kept += 1;
            }
            sim.accepted += kept;
            let mut stopped = false;
            for &guess in &drafts[..kept] {
                if stop.contains(&guess) {
                    stopped = true;
                    break;
                }
                sim.tokens.push(guess);
                drafter.push(guess);
            }
            if stopped {
                break;
            }
            at += 1 + kept;
        }
        sim
    }

    /// A speculative run to compare with plain greedy decoding.
    struct Case<'a> {
        label: String,
        prompt: Prompt,
        /// The greedy picks after the prompt from a pass over every prefix.
        reference: &'a [u32],
        max_new: usize,
        kv: KvCacheDtype,
    }

    /// Runs `speculative` on a new cache and checks it against `sim` and
    /// against plain decoding of the same case, which runs one token per
    /// pass: the same tokens, text, count of passes and ids in the cache, and
    /// the readbacks of `sim.passes` passes (each reads one id per row).
    /// Returns what the run did.
    fn check_speculation_case(
        base: &Loaded,
        model: &Lfm2Model,
        case: &Case<'_>,
        sim: &Sim,
        speculative: impl FnOnce(&mut DecodeCache) -> SpecRun,
    ) -> Speculated {
        let Case {
            label,
            prompt,
            reference,
            max_new,
            kv,
        } = case;
        let capacity = prompt.ids.len() + max_new;
        let mut plain_cache = DecodeCache::new(base, model, capacity, *kv).unwrap();
        let (plain_text, plain) =
            run_with_drafts(base, model, prompt, *max_new, Some(&mut plain_cache), 0);
        let mut cache = DecodeCache::new(base, model, capacity, *kv).unwrap();
        let spec = speculative(&mut cache);
        let tokens = &sim.tokens;
        assert_eq!(
            tokens[..],
            reference[..tokens.len()],
            "{label}: simulated tokens"
        );
        assert_eq!(spec.run.new_tokens, tokens.len(), "{label}: new tokens");
        assert_eq!(
            spec.run.new_tokens, plain.new_tokens,
            "{label}: plain count"
        );
        assert_eq!(spec.text, plain_text, "{label}: streamed text");
        assert_eq!(spec.run.decode_steps, plain.decode_steps, "{label}: steps");
        assert_eq!(cache.ids, plain_cache.ids, "{label}: ids in the cache");
        let fed = cache.ids.len() - prompt.ids.len();
        assert_eq!(
            cache.ids[prompt.ids.len()..],
            reference[..fed],
            "{label}: fed tokens"
        );
        assert_eq!(spec.run.proposed, sim.proposed, "{label}: proposed");
        assert_eq!(spec.run.accepted, sim.accepted, "{label}: accepted");
        assert_eq!(spec.readbacks, 1 + sim.passes as u64, "{label}: passes");
        assert_eq!(
            spec.readback_bytes,
            4 * (1 + sim.passes + sim.proposed) as u64,
            "{label}: only the picked ids"
        );
        spec.run
    }

    /// Prompts of one repeated token, pair or triple, in the order that
    /// `repetitive_prompt` tries them.
    fn repeating_prompts() -> Vec<Vec<u32>> {
        let mut prompts = Vec::new();
        for a in [3u32, 17, 40, 66, 100, 150, 201] {
            prompts.push([a].repeat(8));
            prompts.push([a, a + 1].repeat(5));
            prompts.push([a, a + 2, a + 1].repeat(4));
        }
        prompts
    }

    /// The first of `repeating_prompts` after which the n-gram drafter saves
    /// at least a third of the passes over `count` tokens when the model
    /// picks `reference`, with the model's greedy picks after it.
    fn repetitive_prompt(base: &Loaded, model: &Lfm2Model, count: usize) -> (Vec<u32>, Vec<u32>) {
        for ids in repeating_prompts() {
            let reference = full_forward_greedy(base, model, &ids, count);
            let mut drafter = NgramDrafter::default();
            for &token in &ids {
                drafter.push(token);
            }
            let sim = simulate(&mut drafter, &reference, &[], count, 8);
            eprintln!("prompt {ids:?}: {} passes for {count} tokens", sim.passes);
            if 3 * sim.passes <= 2 * count {
                return (ids, reference);
            }
        }
        panic!("no repeating prompt gives the drafter a repeating reply");
    }

    /// Index of the last pick in `reference[1..count - 1]` that no pick before
    /// it equals: a stop token that ends a run in the middle.
    fn late_new_pick(reference: &[u32]) -> usize {
        (1..reference.len() - 1)
            .filter(|&i| !reference[..i].contains(&reference[i]))
            .max()
            .unwrap_or(0)
    }

    /// The runs that end at `max_new`, at a stop token in the middle, at a
    /// stop token that is the first pick, and after one or two tokens.
    fn speculation_cases(reference: &[u32]) -> Vec<(Vec<u32>, usize)> {
        let count = reference.len();
        let mid = late_new_pick(reference);
        vec![
            (Vec::new(), count),
            (vec![reference[mid]], count),
            (vec![reference[0]], count),
            (Vec::new(), 1),
            (Vec::new(), 2),
            (Vec::new(), 5),
            (Vec::new(), 13),
        ]
    }

    /// Tokens before `max_new` or the first stop token.
    fn expected_new(reference: &[u32], stop: &[u32], max_new: usize) -> usize {
        stop.iter()
            .filter_map(|s| reference.iter().position(|r| r == s))
            .min()
            .map_or(max_new, |p| p.min(max_new))
    }

    /// The n-gram drafter, through `generate_tokens`, decodes what plain greedy
    /// decoding decodes for a prompt the reply does not repeat and for one it
    /// does; on the repeating one it runs fewer passes than tokens.
    fn check_ngram_speculation(base: &Loaded, model: &Lfm2Model, kv: KvCacheDtype) {
        let count = 24;
        let (repeat_ids, repeat_reference) = repetitive_prompt(base, model, count);
        let plain_ids = vec![10, 20, 30, 40, 50, 60, 70];
        let plain_reference = full_forward_greedy(base, model, &plain_ids, count);
        let mut saved_passes = false;
        for (name, ids, reference) in [
            ("plain", plain_ids, plain_reference),
            ("repeating", repeat_ids, repeat_reference),
        ] {
            for (stop, max_new) in speculation_cases(&reference) {
                let label = format!("{name} prompt, stop {stop:?}, max_new {max_new}, {kv:?}");
                let prompt = Prompt {
                    ids: ids.clone(),
                    stop: stop.clone(),
                    stop_text: Vec::new(),
                    cancel: None,
                };
                let mut drafter = NgramDrafter::default();
                for &token in &ids {
                    drafter.push(token);
                }
                let sim = simulate(&mut drafter, &reference, &stop, max_new, 8);
                assert_eq!(sim.tokens.len(), expected_new(&reference, &stop, max_new));
                let case = Case {
                    label: label.clone(),
                    prompt,
                    reference: &reference,
                    max_new,
                    kv,
                };
                let run = check_speculation_case(base, model, &case, &sim, |cache| {
                    counted_generate(base, model, &case.prompt, max_new, cache, 8)
                });
                if name == "repeating" && stop.is_empty() && max_new == count {
                    // Every pass after the prompt's gives at least one token,
                    // and the first token comes with the prompt.
                    assert!(run.accepted > 0, "{label}: no guess was kept");
                    assert!(sim.passes + 1 < run.new_tokens, "{label}: no pass saved");
                    saved_passes = true;
                }
            }
        }
        assert!(saved_passes);
        check_speculation_over_turns(base, model, kv);
    }

    /// A chat on the kept cache: a second turn that starts with the first
    /// turn's prompt and reply reuses its cache and decodes what plain
    /// decoding decodes, and the cache ends with the ids plain decoding
    /// leaves. The first turn rejected guesses, so the cache holds keys and
    /// values past its ids, which the second turn writes over.
    fn check_speculation_over_turns(base: &Loaded, model: &Lfm2Model, kv: KvCacheDtype) {
        let count = 24;
        let (ids, reference) = repetitive_prompt(base, model, count);
        let mid = late_new_pick(&reference);
        for (stop, max_new) in [(Vec::new(), count), (vec![reference[mid]], count)] {
            let label = format!("two turns, stop {stop:?}, {kv:?}");
            let first = Prompt {
                ids: ids.clone(),
                stop: stop.clone(),
                stop_text: Vec::new(),
                cancel: None,
            };
            let expected = expected_new(&reference, &stop, max_new);
            let capacity = ids.len() + max_new;
            let mut kept = DecodeCache::new(base, model, capacity, kv).unwrap();
            let mut plain = DecodeCache::new(base, model, capacity, kv).unwrap();
            let (_, kept_run) = run_with_drafts(base, model, &first, max_new, Some(&mut kept), 8);
            let (_, plain_first) =
                run_with_drafts(base, model, &first, max_new, Some(&mut plain), 0);
            assert_eq!(kept_run.new_tokens, expected, "{label}");
            assert_eq!(plain_first.new_tokens, expected, "{label}");
            assert_eq!(kept.ids, plain.ids, "{label}: ids after the first turn");

            // The reply, the stop token if one ended it, and a new message.
            let mut second_ids = ids.clone();
            second_ids.extend(&reference[..expected]);
            second_ids.extend(stop.iter().take(usize::from(expected < max_new)));
            second_ids.extend([40, 41]);
            let second = Prompt {
                ids: second_ids,
                stop: Vec::new(),
                stop_text: Vec::new(),
                cancel: None,
            };
            let held = kept
                .ids
                .iter()
                .zip(&second.ids)
                .take_while(|(a, b)| a == b)
                .count()
                .min(second.ids.len() - 1);
            let (spec_text, spec) = run_with_drafts(base, model, &second, 8, Some(&mut kept), 8);
            let (plain_text, plain_second) =
                run_with_drafts(base, model, &second, 8, Some(&mut plain), 0);
            assert_eq!(spec.cached_tokens, held, "{label}: cached tokens");
            assert_eq!(spec.cached_tokens, plain_second.cached_tokens, "{label}");
            assert_eq!(spec.new_tokens, 8, "{label}");
            assert_eq!(spec.new_tokens, plain_second.new_tokens, "{label}");
            assert_eq!(spec_text, plain_text, "{label}: second turn text");
            assert_eq!(kept.ids, plain.ids, "{label}: ids after the second turn");
            let second_reference = full_forward_greedy(base, model, &second.ids, 8);
            assert_eq!(
                kept.ids[second.ids.len()..],
                second_reference[..7],
                "{label}: second turn tokens"
            );
        }
    }

    /// Guesses that are the model's own tokens, wrong at one place, and cut
    /// off by a stop token or by `max_new`: the tokens, the cache and the
    /// counts are those of plain decoding in each case.
    fn check_oracle_speculation(base: &Loaded, model: &Lfm2Model, kv: KvCacheDtype) {
        let count = 24;
        let ids = INPUT.to_vec();
        let reference = full_forward_greedy(base, model, &ids, count);
        let mid = late_new_pick(&reference);
        let cases: [(&str, Vec<u32>, usize, Option<usize>); 6] = [
            ("all right", Vec::new(), count, None),
            ("stop in a run", vec![reference[mid]], count, None),
            ("max_new in a run", Vec::new(), 5, None),
            ("wrong at 3", Vec::new(), count, Some(3)),
            ("wrong at 12", Vec::new(), count, Some(12)),
            ("wrong at 20", Vec::new(), count, Some(20)),
        ];
        for (name, stop, max_new, wrong) in cases {
            let label = format!("{name}, {kv:?}");
            let make = || match wrong {
                Some(at) => Oracle::wrong_at(&reference, at),
                None => Oracle::new(&reference),
            };
            let sim = simulate(&mut make(), &reference, &stop, max_new, 8);
            let case = Case {
                label: label.clone(),
                prompt: Prompt {
                    ids: ids.clone(),
                    stop: stop.clone(),
                    stop_text: Vec::new(),
                    cancel: None,
                },
                reference: &reference,
                max_new,
                kv,
            };
            let run = check_speculation_case(base, model, &case, &sim, |cache| {
                counted_drafts(base, model, &case.prompt, max_new, cache, &mut make())
            });
            match name {
                "all right" => {
                    // Passes of 9, 9 and 5 tokens: 8 + 8 + 4 guesses, all kept.
                    assert_eq!(
                        (sim.passes, run.proposed, run.accepted),
                        (3, 20, 20),
                        "{label}"
                    );
                    assert_eq!(run.new_tokens, count, "{label}");
                }
                "max_new in a run" => {
                    // The guesses stop one short of max_new: 3 of them.
                    assert_eq!(
                        (sim.passes, run.proposed, run.accepted),
                        (1, 3, 3),
                        "{label}"
                    );
                }
                "stop in a run" => {
                    assert_eq!(run.new_tokens, mid, "{label}");
                    // The guesses begin at the second token, so a stop token
                    // after the first one is a guess or the pick after one.
                    if mid >= 1 {
                        assert!(run.accepted > 0, "{label}");
                    }
                }
                _ => assert!(run.accepted < run.proposed, "{label}: a guess was wrong"),
            }
        }
    }

    /// With a stop string or a set cancel flag, speculation ends at the token
    /// where plain decoding ends: the same text, tokens and cache ids.
    fn check_stop_text_and_cancel(base: &Loaded, model: &Lfm2Model, kv: KvCacheDtype) {
        let count = 24;
        let (ids, reference) = repetitive_prompt(base, model, count);
        let capacity = ids.len() + count;
        let run = |stop_text: Vec<String>,
                   cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
                   drafts: usize| {
            let prompt = Prompt {
                ids: ids.clone(),
                stop: Vec::new(),
                stop_text,
                cancel,
            };
            let mut cache = DecodeCache::new(base, model, capacity, kv).unwrap();
            let (text, decoded) =
                run_with_drafts(base, model, &prompt, count, Some(&mut cache), drafts);
            (text, decoded, cache.ids.clone())
        };
        // The last two characters of the text up to a middle token.
        let tail = (count / 2..count)
            .find_map(|end| {
                let text = base.tokenizer.decode(&reference[..=end]).unwrap();
                let chars: Vec<char> = text.chars().collect();
                (chars.len() >= 2).then(|| chars[chars.len() - 2..].iter().collect::<String>())
            })
            .expect("a stop string");
        let (plain_text, plain, plain_ids) = run(vec![tail.clone()], None, 0);
        let (spec_text, spec, spec_ids) = run(vec![tail.clone()], None, 8);
        let label = format!("stop string {tail:?}, {kv:?}");
        assert!(plain.new_tokens < count, "{label}: plain run stopped");
        assert_eq!(spec.new_tokens, plain.new_tokens, "{label}: new tokens");
        assert_eq!(spec_text, plain_text, "{label}: text");
        assert_eq!(spec_ids, plain_ids, "{label}: cache ids");
        assert_eq!(spec.decode_steps, plain.decode_steps, "{label}: steps");
        // A flag that is set from the start ends the run after one token.
        let flag = || Some(Arc::new(std::sync::atomic::AtomicBool::new(true)));
        let (plain_text, plain, plain_ids) = run(Vec::new(), flag(), 0);
        let (spec_text, spec, spec_ids) = run(Vec::new(), flag(), 8);
        let label = format!("cancel, {kv:?}");
        assert_eq!(plain.new_tokens, 1, "{label}: plain run stopped");
        assert_eq!(spec.new_tokens, 1, "{label}: new tokens");
        assert_eq!(spec_text, plain_text, "{label}: text");
        assert_eq!(spec_ids, plain_ids, "{label}: cache ids");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn speculation_decodes_what_plain_decoding_decodes() {
        for (name, f32_weights) in [("f32", true), ("f16", false)] {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-spec-{name}-{}", std::process::id()));
            let base = tiny_base_with(&dir, f32_weights);
            // The readback counts are of ids; keep the overflow counter out of
            // them (see `check_ahead_parity`).
            base.engine.set_coop_routed(false);
            base.engine.set_flash_coop(false);
            // The build takes the checkpoint, so one model serves both KV types.
            let model = build_model(&base, None, false).unwrap();
            for kv in [KvCacheDtype::F32, KvCacheDtype::F16] {
                check_oracle_speculation(&base, &model, kv);
                check_ngram_speculation(&base, &model, kv);
                check_stop_text_and_cancel(&base, &model, kv);
            }
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn speculation_only_runs_for_greedy_decoding_with_a_cache() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-spec-off-{}", std::process::id()));
        let base = tiny_base(&dir);
        let model = build_model(&base, None, false).unwrap();
        let (ids, _) = repetitive_prompt(&base, &model, 24);
        let prompt = Prompt {
            ids,
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: None,
        };
        // No cache: the loop that runs a whole pass per token.
        let (_, no_cache) = run_with_drafts(&base, &model, &prompt, 12, None, 8);
        assert_eq!((no_cache.draft_proposed, no_cache.draft_accepted), (0, 0));
        assert_eq!(no_cache.new_tokens, 12);
        // Sampling with a temperature.
        let mut cache = DecodeCache::new(&base, &model, prompt.ids.len() + 12, KvCacheDtype::F32);
        let mut sampler = Sampler::new(0.8, 0, 1.0, Some(1));
        let sampled = pollster::block_on(generate_tokens(
            &base,
            &model,
            &prompt,
            12,
            &mut sampler,
            cache.as_mut(),
            8,
            |_| {},
        ))
        .unwrap();
        assert_eq!((sampled.draft_proposed, sampled.draft_accepted), (0, 0));
        assert_eq!(sampled.new_tokens, 12);
        // Speculation on, but no guess to give: the run is plain decoding.
        let mut cache = DecodeCache::new(&base, &model, prompt.ids.len() + 12, KvCacheDtype::F32);
        let (_, off) = run_with_drafts(&base, &model, &prompt, 12, cache.as_mut(), 0);
        assert_eq!((off.draft_proposed, off.draft_accepted), (0, 0));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn generate_names_chatml_fallback_when_tokenizer_has_no_template() -> Result<()> {
        let tok_json = r#"{"model":{"vocab":{"<unk>":0,"<s>":1,"</s>":2,"hi":3}}}"#;
        let tok = Tokenizer::from_json_text(Path::new("tokenizer.json"), tok_json, None)?;
        let config: Lfm2Config = serde_json::from_str(
            r#"{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":4}"#,
        )?;

        let (_, note) = build_generate_prompt(&tok, &config, false, None, "hi")?;
        let Some(note) = note else {
            return Err("must warn when falling back to ChatML".into());
        };
        assert!(note.contains("ChatML"), "{note}");

        let (_, raw_note) = build_generate_prompt(&tok, &config, true, None, "hi")?;
        assert!(raw_note.is_none());

        let with_tpl = Tokenizer::from_json_text(
            Path::new("tokenizer.json"),
            tok_json,
            Some(
                r#"{"chat_template":"{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant: "}"#,
            ),
        )?;
        let (_, tpl_note) = build_generate_prompt(&with_tpl, &config, false, None, "hi")?;
        assert!(
            tpl_note.is_none(),
            "no fallback note when model has a Jinja template"
        );
        Ok(())
    }

    #[test]
    fn write_stream_and_json_propagate_storage_full_as_runtime_error() {
        struct FailWriter {
            fail_on_flush: bool,
        }
        impl std::io::Write for FailWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.fail_on_flush {
                    Ok(buf.len())
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::StorageFull,
                        "no space left on device",
                    ))
                }
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "no space left on device",
                ))
            }
        }

        let mut on_write = FailWriter {
            fail_on_flush: false,
        };
        assert!(write_stream_text(&mut on_write, "").is_ok());
        let err = write_stream_text(&mut on_write, "hi").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(Exit::for_error(&err), Exit::RuntimeError);

        let mut on_flush = FailWriter {
            fail_on_flush: true,
        };
        let flush_err = write_stream_text(&mut on_flush, "hi").unwrap_err();
        assert_eq!(flush_err.kind(), std::io::ErrorKind::StorageFull);

        let payload = serde_json::json!({ "ok": true });
        let pretty_err = write_json_pretty(&mut on_write, &payload).unwrap_err();
        assert_eq!(Exit::for_error(pretty_err.as_ref()), Exit::RuntimeError);
        let line_err = write_json_line(&mut on_flush, &payload).unwrap_err();
        assert_eq!(Exit::for_error(line_err.as_ref()), Exit::RuntimeError);
    }

    #[test]
    fn lite_preset_respects_explicit_flags_even_when_matching_defaults() {
        let parse_train = |extra: &[&str]| {
            let mut argv = vec!["ferrotensor", "train", "--model", "m", "--data", "d"];
            argv.extend_from_slice(extra);
            let matches = Cli::command().try_get_matches_from(argv).unwrap();
            let cli = Cli::from_arg_matches(&matches).unwrap();
            let Command::Train(mut args) = cli.command else {
                panic!("expected train command");
            };
            args.lite_given = LiteGiven::from_matches(matches.subcommand_matches("train"));
            args.apply_lite();
            args
        };

        let plain = parse_train(&["--lite"]);
        assert_eq!(
            (
                plain.data.seq_len,
                plain.lora_rank,
                plain.lora_alpha,
                plain.grad_accum
            ),
            (128, 4, 8.0, 8)
        );

        let rank8 = parse_train(&["--lite", "--lora-rank", "8"]);
        assert_eq!(
            (
                rank8.data.seq_len,
                rank8.lora_rank,
                rank8.lora_alpha,
                rank8.grad_accum
            ),
            (128, 8, 16.0, 8)
        );

        let rank16 = parse_train(&["--lite", "--lora-rank", "16"]);
        assert_eq!((rank16.lora_rank, rank16.lora_alpha), (16, 16.0));

        let alpha32 = parse_train(&["--lite", "--lora-alpha", "32"]);
        assert_eq!((alpha32.lora_rank, alpha32.lora_alpha), (4, 32.0));

        let alpha16 = parse_train(&["--lite", "--lora-alpha", "16"]);
        assert_eq!((alpha16.lora_rank, alpha16.lora_alpha), (4, 16.0));

        let explicit_defaults = parse_train(&[
            "--lite",
            "--seq-len",
            "256",
            "--lora-rank",
            "8",
            "--lora-alpha",
            "16",
            "--grad-accum",
            "4",
        ]);
        assert_eq!(
            (
                explicit_defaults.data.seq_len,
                explicit_defaults.lora_rank,
                explicit_defaults.lora_alpha,
                explicit_defaults.grad_accum
            ),
            (256, 8, 16.0, 4)
        );

        // Untracked fallback when TrainArgs is built without ArgMatches.
        let cli = parse(&[
            "train",
            "--model",
            "m",
            "--data",
            "d",
            "--lite",
            "--lora-alpha",
            "32",
        ])
        .unwrap();
        let Command::Train(mut untracked) = cli.command else {
            panic!("expected train command");
        };
        untracked.apply_lite();
        assert_eq!((untracked.lora_rank, untracked.lora_alpha), (4, 32.0));
    }
}
