//! `ferrotensor plan`: the largest LoRA training configuration that is
//! expected to fit this machine's GPU memory, from a first-principles
//! estimate calibrated on measured peaks.

use crate::model_id::ModelSource;
use crate::Exit;
use clap::parser::ValueSource;
use clap::{ArgMatches, Args, ValueEnum};
use ferrotensor_backend::adapters::{self, AdapterReport};
use ferrotensor_backend::q4::{self, Q4Group};
use ferrotensor_graph::family::{family_spec, Architecture, FamilySpec};
use ferrotensor_loader::Lfm2Config;
use serde_json::{json, Map, Value};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use crate::pretrain::{OptimizerKind, Precision as PretrainPrecision, TokenizerKind};
use crate::pretrain_plan::{margin_for, Decision, PlanSummary, PretrainPlan, Request, Setup};

const MIB: f64 = 1024.0 * 1024.0;

/// Fixed GPU memory every run holds: the driver context, the buffer pool's
/// idle buffers and allocator slack. Fitted to peaks measured with a pool cap
/// of 512 MiB; the default is now 128 MiB and this was not fitted again.
const OVERHEAD_MIB: u64 = 1600;
/// Measured activation bytes over 4 bytes per value that
/// [`estimate_peak_mib`] counts. Fitted to the measured peaks.
const ACTIVATION_SCALE: f64 = 0.92;
/// Values per token and block, per unit of key/value width, kept beyond
/// the counted ones. Ferrotensor's own count of its buffers shows
/// SmolLM2-1.7B, the one measured model whose keys and values are as wide
/// as its queries, holding about 1.25 times the counted activations and
/// the other models 0.8 to 0.9 times; which buffers these are is not known.
const UNCOUNTED_PER_KV_WIDTH: f64 = 13.0;
/// Extra activations once a run that accumulates several forward passes
/// per optimizer step reaches its steady peak. Each pass is padded to its
/// longest sequence, so consecutive passes ask for buffers of different
/// sizes, and nothing waits for the GPU between them; the peak keeps
/// growing for more than 30 steps. Fitted to the 250-step peaks.
const ACCUMULATION_OVERLAP: f64 = 0.20;
/// The logits and their gradient, both f32 and vocab-sized per token.
const LOGIT_FLOATS_PER_VOCAB: f64 = 2.0;
/// Fraction of the budget a plan leaves free; above the estimator's largest
/// underestimate of the measured peaks (4.6%).
const SAFETY_MARGIN: f64 = 0.15;
/// Share of system RAM budgeted for a GPU that shares it (the training
/// process itself needs the rest).
const UNIFIED_RAM_PERCENT: u64 = 60;
/// Budget when nothing better is known.
const ASSUMED_BUDGET_MIB: u64 = 4096;
/// Sequences per optimizer step, as in the measured runs.
const SEQUENCES_PER_STEP: usize = 8;
const BATCH_SIZES: [usize; 4] = [8, 4, 2, 1];
const SEQ_LENS: [usize; 2] = [256, 128];
const CHECKPOINTINGS: [Checkpointing; 2] = [Checkpointing::Off, Checkpointing::Blocks];

/// Options for `ferrotensor plan`.
#[derive(Args, Debug)]
pub struct PlanArgs {
    /// Model directory or cached Hugging Face model id (only config.json is
    /// read). Without it, the documented SmolLM2 sizes are listed.
    #[arg(long, value_name = "DIR_OR_ID")]
    pub model: Option<PathBuf>,
    #[command(flatten)]
    pub budget: BudgetArgs,
    /// Frozen base weight precision to plan for.
    #[arg(long, value_enum, default_value_t = Precision::F16)]
    pub weights: Precision,
    /// LoRA rank.
    #[arg(long, default_value_t = 8)]
    pub lora_rank: usize,
    /// Plan for this sequence length only; without it `--task sft` tries 256, then 128, and
    /// `--task pretrain` uses `--context`.
    #[arg(long)]
    pub seq_len: Option<NonZeroUsize>,
    /// Print one JSON object.
    #[arg(long)]
    pub json: bool,
    /// What to plan: `sft` (fine-tuning a model, the default) or `pretrain`
    /// (what `ferrotensor pretrain` would choose for a shape and a budget,
    /// without a GPU run). The flags below are for `--task pretrain`.
    #[arg(long, value_enum, default_value_t = Task::Sft)]
    pub task: Task,
    /// `--task pretrain`: the model size, as for `pretrain`: 100m, 1b, 1.5b
    /// or a whole number; conflicts with --layers, --hidden, --heads and
    /// --mlp-hidden.
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = crate::pretrain::parse_params,
        conflicts_with_all = ["layers", "hidden", "heads", "mlp_hidden"]
    )]
    pub params: Option<usize>,
    /// `--task pretrain`: decoder blocks.
    #[arg(long, default_value_t = 4)]
    pub layers: usize,
    /// `--task pretrain`: width of the residual stream.
    #[arg(long, default_value_t = 128)]
    pub hidden: usize,
    /// `--task pretrain`: attention heads.
    #[arg(long, default_value_t = 4)]
    pub heads: usize,
    /// `--task pretrain`: width of the MLP hidden layer [default: 4 x --hidden].
    #[arg(long)]
    pub mlp_hidden: Option<usize>,
    /// `--task pretrain`: longest sequence in tokens.
    #[arg(long, default_value_t = 256)]
    pub context: usize,
    /// `--task pretrain`: how the corpus is tokenized.
    #[arg(long, value_enum, default_value_t = TokenizerKind::Byte)]
    pub tokenizer: TokenizerKind,
    /// `--task pretrain`: vocabulary size of `--tokenizer bpe` [default: 4096].
    #[arg(long)]
    pub vocab_size: Option<usize>,
    /// `--task pretrain`: windows per batch [default: 8]. Given, it is kept.
    #[arg(long)]
    pub batch_size: Option<usize>,
    /// `--task pretrain`: batches per optimizer step [default: 1]. Given, it
    /// is kept.
    #[arg(long)]
    pub grad_accum: Option<usize>,
    /// `--task pretrain`: keep block checkpointing on.
    #[arg(long)]
    pub checkpoint_blocks: bool,
    /// `--task pretrain`: the number format of the matmuls.
    #[arg(long, value_enum, default_value_t = PretrainPrecision::F32)]
    pub precision: PretrainPrecision,
    /// `--task pretrain`: the optimizer.
    #[arg(long, value_enum, default_value_t = OptimizerKind::Adamw)]
    pub optimizer: OptimizerKind,
    /// `--task pretrain`: plan an output head with a weight table of its own,
    /// as `pretrain --no-tie-embeddings` builds it. By default the head and
    /// the token embedding are one table.
    #[arg(long)]
    pub no_tie_embeddings: bool,
}

/// What `ferrotensor plan` plans.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Task {
    /// Fine-tuning a model with LoRA.
    Sft,
    /// Training a model from random weights with `ferrotensor pretrain`.
    Pretrain,
}

/// Flags that set the GPU memory budget.
#[derive(Args, Debug)]
pub struct BudgetArgs {
    /// GPU memory budget in MiB; overrides everything else.
    #[arg(long, value_name = "MIB")]
    pub memory_mib: Option<u64>,
    /// Memory of a discrete GPU in MiB (wgpu cannot read it).
    #[arg(long, value_name = "MIB")]
    pub vram_mib: Option<u64>,
}

/// Storage of the frozen base weights.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum Precision {
    /// f16 decoder and lm_head weights (the `train` default).
    F16,
    /// Every weight in f32 (`--f32-weights`).
    F32,
    /// 4-bit decoder weights, f16 lm_head (`--q4-weights`, experimental).
    Q4,
    /// 8-bit decoder weights and lm_head, f16 embedding table (`--q8-weights`).
    Q8,
}

impl Precision {
    /// The name `plan` prints.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Q4 => "q4",
            Self::Q8 => "q8",
        }
    }

    fn decoder_bytes_per_weight(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::F32 => 4.0,
            // 4 bits plus an f16 scale and bias per group of 64.
            Self::Q4 => 4.5 / 8.0,
            // One int8 code per weight plus an f16 scale per block of 32.
            Self::Q8 => 1.0 + 2.0 / 32.0,
        }
    }

    fn lm_head_bytes_per_weight(self) -> f64 {
        match self {
            Self::F16 | Self::Q4 => 2.0,
            Self::F32 => 4.0,
            // `--q8-weights` stores lm_head at 8 bits too.
            Self::Q8 => 1.0 + 2.0 / 32.0,
        }
    }

    /// The frozen embedding table is stored at the same type as `lm_head`,
    /// since a LoRA run looks it up from a host copy only; with 8-bit
    /// weights `lm_head` is 8-bit and the table stays f16.
    fn embedding_bytes_per_weight(self) -> f64 {
        match self {
            Self::Q8 => 2.0,
            Self::F16 | Self::F32 | Self::Q4 => self.lm_head_bytes_per_weight(),
        }
    }

    fn train_flag(self) -> &'static str {
        match self {
            Self::F16 => "",
            Self::F32 => " --f32-weights",
            Self::Q4 => " --q4-weights",
            Self::Q8 => " --q8-weights",
        }
    }
}

/// Whether decoder blocks are recomputed during backward.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Checkpointing {
    /// Keep every block's activations.
    Off,
    /// `--checkpoint-blocks`: keep only block inputs.
    Blocks,
}

/// Sizes of a Llama-style decoder that decide its memory.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelShape {
    /// Name shown in the output.
    pub name: String,
    /// Width of the residual stream.
    pub hidden: usize,
    /// Width of the MLP hidden layer.
    pub ffn: usize,
    /// Decoder blocks.
    pub n_layers: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads.
    pub n_kv_heads: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// Whether lm_head shares the embedding in the checkpoint.
    pub tied_embeddings: bool,
}

impl ModelShape {
    pub(crate) fn from_config(name: String, config: &Lfm2Config) -> Self {
        Self {
            name,
            hidden: config.hidden_size,
            ffn: config.intermediate_size,
            n_layers: config.num_hidden_layers,
            n_heads: config.num_attention_heads,
            n_kv_heads: config
                .num_key_value_heads
                .unwrap_or(config.num_attention_heads),
            head_dim: config
                .head_dim
                .unwrap_or(config.hidden_size / config.num_attention_heads),
            vocab: config.vocab_size,
            tied_embeddings: config.tie_word_embeddings.unwrap_or(false),
        }
    }

    fn smollm2(name: &str, hidden: usize, ffn: usize, layers: usize, heads: [usize; 2]) -> Self {
        Self {
            name: name.into(),
            hidden,
            ffn,
            n_layers: layers,
            n_heads: heads[0],
            n_kv_heads: heads[1],
            head_dim: 64,
            vocab: 49152,
            tied_embeddings: true,
        }
    }

    /// The SmolLM2 sizes whose peaks are measured in the docs.
    pub fn documented() -> [Self; 3] {
        [
            Self::smollm2("SmolLM2-135M", 576, 1536, 30, [9, 3]),
            Self::smollm2("SmolLM2-360M", 960, 2560, 32, [15, 5]),
            Self::smollm2("SmolLM2-1.7B", 2048, 8192, 24, [32, 32]),
        ]
    }

    fn decoder_weights(&self) -> u64 {
        let q_width = (self.n_heads * self.head_dim) as u64;
        let kv_width = (self.n_kv_heads * self.head_dim) as u64;
        let h = self.hidden as u64;
        let per_layer = 2 * h * q_width + 2 * h * kv_width + 3 * h * self.ffn as u64;
        self.n_layers as u64 * per_layer
    }

    /// MiB the weights take on the GPU at f16, with the embedding table and
    /// its own copy for lm_head, as [`estimate_peak_mib`] counts them.
    pub(crate) fn f16_weights_mib(&self) -> u64 {
        let embedding = self.vocab as f64 * self.hidden as f64;
        ceil_mib(self.decoder_weights() as f64 * 2.0 + embedding * 4.0)
    }

    /// Parameter count, including norms, counting lm_head once when tied.
    pub fn parameters(&self) -> u64 {
        let h = self.hidden as u64;
        let embedding = self.vocab as u64 * h;
        let norms = (2 * self.n_layers as u64 + 1) * h;
        let lm_head = if self.tied_embeddings { 0 } else { embedding };
        self.decoder_weights() + embedding + norms + lm_head
    }
}

/// How a user of `plan` asks for f16 weights.
const TO_F16: &str = "use --weights f16";

/// Why a model of `shape` cannot run on a GPU whose shaders read at most
/// `limit` bytes of one buffer (`max_storage_buffer_binding_size`), or `None`
/// when it can. `lm_head` multiplies by its whole weight in one binding, in
/// training and in decoding, and it is the largest weight of a decoder: the
/// vocabulary is wider than the MLP. With a 4-bit `lm_head` its largest buffer
/// holds the codes and one `u32` per group (scale and minimum), and the frozen
/// embedding table of the same size is looked up on the host. The device is
/// opened with the limit its adapter reports and wgpu refuses a larger binding,
/// so nothing that would run is refused here. `to_f16` says how the caller's
/// user gets f16 weights, for a head that is too large only in f32.
pub(crate) fn too_large_to_bind(
    shape: &ModelShape,
    precision: Precision,
    q4_head: Option<Q4Group>,
    limit: u64,
    to_f16: &str,
) -> Option<String> {
    let bytes = |shape: &ModelShape, precision: Precision, q4_head: Option<Q4Group>| {
        if precision == Precision::Q4 {
            if let Some(group) = q4_head {
                return q4::packed_words(shape.hidden, shape.vocab, group) as u64 * 4;
            }
        }
        let weights = shape.vocab as f64 * shape.hidden as f64;
        let per_weight = precision.lm_head_bytes_per_weight();
        (weights * per_weight).ceil() as u64
    };
    let needs = bytes(shape, precision, q4_head);
    if needs <= limit {
        return None;
    }
    let mut advice = Vec::new();
    if precision == Precision::F32 && bytes(shape, Precision::F16, None) <= limit {
        advice.push(to_f16.to_string());
    }
    if let Some(smaller) = ModelShape::documented()
        .iter()
        .rfind(|smaller| bytes(smaller, precision, q4_head) <= limit)
    {
        advice.push(format!(
            "use a model with a smaller vocabulary or width, such as HuggingFaceTB/{}",
            smaller.name
        ));
    }
    advice.push("use another GPU".to_string());
    Some(format!(
        "{} cannot run on this GPU: its lm_head.weight ({} x {}, {}) takes {needs} bytes, and a \
         shader here reads at most {limit} bytes of one buffer; {}",
        shape.name,
        shape.vocab,
        shape.hidden,
        precision.as_str(),
        advice.join(", or ")
    ))
}

/// One training configuration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TrainConfig {
    /// Sequences per forward pass.
    pub batch_size: usize,
    /// Forward passes per optimizer step.
    pub grad_accum: usize,
    /// Tokens per sequence, the cut `--seq-len` makes.
    pub seq_len: usize,
    /// Rows per sequence the memory estimate plans for: `seq_len` when the
    /// data is not known, else what [`LengthProfile::planning_len`] gives.
    pub padded_len: usize,
    /// LoRA rank (adapters on q, k, v and o projections).
    pub lora_rank: usize,
    /// Frozen base weight storage.
    pub precision: Precision,
    /// Block checkpointing.
    pub checkpointing: Checkpointing,
    /// Most bytes for the logits of lm_head and their gradient (see
    /// `--head-memory-mib`).
    pub head_bytes: u64,
}

/// Estimated GPU memory of a training run, by part, in MiB.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Estimate {
    /// Frozen base weights (embedding and lm_head at the chosen precision,
    /// f32 only with `--f32-weights`; decoder blocks at the chosen precision).
    pub weights_mib: u64,
    /// LoRA adapters, their gradients and AdamW moments.
    pub adapters_mib: u64,
    /// Activations kept for backward.
    pub activations_mib: u64,
    /// Logits and their gradient.
    pub logits_mib: u64,
    /// Driver context and buffer pool.
    pub overhead_mib: u64,
    /// Sum of the parts.
    pub peak_mib: u64,
}

fn ceil_mib(bytes: f64) -> u64 {
    (bytes / MIB).ceil() as u64
}

/// Estimated peak GPU memory of LoRA training `shape` with `config`.
pub fn estimate_peak_mib(shape: &ModelShape, config: &TrainConfig) -> Estimate {
    estimate_with_embedding(shape, config, config.precision.embedding_bytes_per_weight())
}

/// [`estimate_peak_mib`] with the frozen embedding table at
/// `embedding_bytes` per weight.
fn estimate_with_embedding(
    shape: &ModelShape,
    config: &TrainConfig,
    embedding_bytes: f64,
) -> Estimate {
    let h = shape.hidden as f64;
    let vocab = shape.vocab as f64;
    let layers = shape.n_layers as f64;
    let tokens = (config.batch_size * config.padded_len) as f64;
    let precision = config.precision;

    // The embedding is stored at the lm_head precision and lm_head gets its
    // own copy even when the checkpoint ties them. Norms are under 1 MiB and
    // left out. The frozen table was f32 before it was stored at the weight
    // type, which gave the 3,648 MiB of base weights `--memory-report` showed
    // for SmolLM2-1.7B; the f16 table takes 192 MiB less.
    let weights = shape.decoder_weights() as f64 * precision.decoder_bytes_per_weight()
        + vocab * h * (embedding_bytes + precision.lm_head_bytes_per_weight());

    let q_width = (shape.n_heads * shape.head_dim) as f64;
    let kv_width = (shape.n_kv_heads * shape.head_dim) as f64;
    let adapter_weights =
        layers * config.lora_rank as f64 * (2.0 * (h + q_width) + 2.0 * (h + kv_width));
    // f32 weight, gradient and the two AdamW moments.
    let adapters = adapter_weights * 4.0 * 4.0;

    // Each op output stays alive until backward, held by the node that
    // reads it. Per token: the two norms, the two residual sums and the down
    // projection; q, k, v and o each as base output, LoRA output, scaled
    // LoRA output and their sum; RoPE of q and k; the attention output
    // (flash attention keeps no scores); gate, up and their product.
    let values_per_block = 9.0 * h
        + 6.0 * q_width
        + (9.0 + UNCOUNTED_PER_KV_WIDTH) * kv_width
        + 3.0 * shape.ffn as f64;
    let values_per_token = match config.checkpointing {
        Checkpointing::Off => layers * values_per_block,
        // Every block's input, plus one block's activations while it is
        // recomputed.
        Checkpointing::Blocks => layers * h + values_per_block,
    };
    let overlap = if config.grad_accum > 1 {
        1.0 + ACCUMULATION_OVERLAP
    } else {
        1.0
    };
    let activations = tokens * values_per_token * 4.0 * ACTIVATION_SCALE * overlap;
    // The trainer runs lm_head and the loss over row chunks when the logits
    // and their gradient would pass the head memory bound. It counts the
    // rows of the head itself: the supervised rows of the micro-batch, which
    // the planner cannot know, at most every padded token. So the planner
    // counts the most rows the bound holds, or every token when there are
    // fewer.
    let most_rows = ferrotensor_trainer::max_whole_head_rows_within(shape.vocab, config.head_bytes);
    let logit_rows = tokens.min(most_rows as f64);
    let logits = LOGIT_FLOATS_PER_VOCAB * logit_rows * vocab * 4.0;

    let parts = [
        ceil_mib(weights),
        ceil_mib(adapters),
        ceil_mib(activations),
        ceil_mib(logits),
        OVERHEAD_MIB,
    ];
    Estimate {
        weights_mib: parts[0],
        adapters_mib: parts[1],
        activations_mib: parts[2],
        logits_mib: parts[3],
        overhead_mib: parts[4],
        peak_mib: parts.iter().sum(),
    }
}

/// Share of a dataset's sequences that fit the rows the estimate plans for.
/// A micro-batch is padded to its longest sequence, so the longest ones set
/// the peak. The margin is judged at this length; the longest sequence of
/// the data must also fit the budget without the margin (see [`Plan::fits`]).
const PLANNING_PERCENT: usize = 99;

/// Token counts of a dataset's examples, as the planner needs them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LengthProfile {
    /// Ascending.
    lengths: Vec<usize>,
}

impl LengthProfile {
    /// The profile of `lengths`; `None` when there are none.
    pub fn new(mut lengths: Vec<usize>) -> Option<Self> {
        if lengths.is_empty() {
            return None;
        }
        lengths.sort_unstable();
        Some(Self { lengths })
    }

    /// Number of examples.
    pub fn examples(&self) -> usize {
        self.lengths.len()
    }

    /// Rows per sequence to plan memory for when examples are cut at `cap`
    /// tokens: the [`PLANNING_PERCENT`]th percentile of the cut lengths, nearest rank,
    /// and at least 1.
    pub fn planning_len(&self, cap: usize) -> usize {
        let rank = (PLANNING_PERCENT * self.lengths.len()).div_ceil(100);
        let index = rank.clamp(1, self.lengths.len()) - 1;
        self.lengths[index].min(cap).max(1)
    }

    /// Rows per sequence of the longest batch the data can make when examples
    /// are cut at `cap` tokens, and at least 1.
    pub fn longest_len(&self, cap: usize) -> usize {
        self.lengths.last().copied().unwrap_or(1).min(cap).max(1)
    }
}

/// Values the chooser keeps instead of trying its own; `None` tries them.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Pinned {
    /// Tokens per sequence [tried: 256, then 128].
    pub seq_len: Option<NonZeroUsize>,
    /// Sequences per forward pass [tried: 8, 4, 2, 1].
    pub batch_size: Option<NonZeroUsize>,
    /// Gradient accumulation passes per optimizer step [default: `grad_accum_for(batch_size)`].
    pub grad_accum: Option<NonZeroUsize>,
    /// Block checkpointing [tried: off, then on].
    pub checkpointing: Option<Checkpointing>,
    /// `--head-memory-mib` in bytes [the trainer's default].
    pub head_bytes: Option<u64>,
    /// The group size when `lm_head` is stored at 4 bits.
    pub q4_head: Option<Q4Group>,
}

/// A chosen configuration and whether it fits the budget.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The configuration.
    pub config: TrainConfig,
    /// Its estimated memory.
    pub estimate: Estimate,
    /// Whether the estimate plus the safety margin fits the budget, and the
    /// estimate for a batch of the data's longest sequences fits it without
    /// the margin.
    pub fits: bool,
    /// The estimate for a batch whose sequences are all as long as the longest
    /// one of the data (the same as `estimate` without data).
    pub longest_peak_mib: u64,
}

/// MiB of `budget_mib` that a plan may fill: the budget less the safety margin.
pub(crate) fn usable_mib(budget_mib: u64) -> u64 {
    (budget_mib as f64 * (1.0 - SAFETY_MARGIN)) as u64
}

/// The first configuration that fits `budget_mib` with the safety margin:
/// longer sequence first (cutting examples changes what is trained, batch
/// size only changes speed), then no checkpointing before checkpointing,
/// then larger batch, trying only the `pinned` value where there is one.
/// When none fits, the smallest one, with `fits` false.
pub fn choose(
    shape: &ModelShape,
    budget_mib: u64,
    precision: Precision,
    lora_rank: usize,
    pinned: Pinned,
) -> Plan {
    choose_for(shape, budget_mib, precision, lora_rank, pinned, None)
}

/// [`choose`] with the memory estimated for the rows `lengths` says the
/// data pads to, instead of `--seq-len` rows for every sequence.
pub fn choose_for(
    shape: &ModelShape,
    budget_mib: u64,
    precision: Precision,
    lora_rank: usize,
    pinned: Pinned,
    lengths: Option<&LengthProfile>,
) -> Plan {
    let seq_pin = pinned.seq_len.map(NonZeroUsize::get);
    let seq_lens: &[usize] = match &seq_pin {
        Some(n) => std::slice::from_ref(n),
        None => &SEQ_LENS,
    };
    let batch_pin = pinned.batch_size.map(NonZeroUsize::get);
    let batch_sizes: &[usize] = match &batch_pin {
        Some(n) => std::slice::from_ref(n),
        None => &BATCH_SIZES,
    };
    let checkpointings: &[Checkpointing] = match &pinned.checkpointing {
        Some(c) => std::slice::from_ref(c),
        None => &CHECKPOINTINGS,
    };
    let usable_mib = budget_mib as f64 * (1.0 - SAFETY_MARGIN);
    let plan_for = |checkpointing, batch_size, seq_len| {
        let config = TrainConfig {
            batch_size,
            grad_accum: pinned
                .grad_accum
                .map_or_else(|| grad_accum_for(batch_size), NonZeroUsize::get),
            seq_len,
            padded_len: lengths.map_or(seq_len, |profile| profile.planning_len(seq_len)),
            lora_rank,
            precision,
            checkpointing,
            head_bytes: pinned
                .head_bytes
                .unwrap_or_else(|| ferrotensor_trainer::default_head_memory_limit(shape.vocab)),
        };
        let estimate = estimate_peak_mib(shape, &config);
        // The margin covers the rare batch that is longer than the planning
        // length, but not a data set whose longest batch would overflow the
        // GPU: that one has to fit the budget itself.
        let longest = TrainConfig {
            padded_len: lengths.map_or(seq_len, |profile| profile.longest_len(seq_len)),
            ..config
        };
        let longest_peak_mib = estimate_peak_mib(shape, &longest)
            .peak_mib
            .max(estimate.peak_mib);
        Plan {
            config,
            estimate,
            fits: estimate.peak_mib as f64 <= usable_mib && longest_peak_mib <= budget_mib,
            longest_peak_mib,
        }
    };
    for &seq_len in seq_lens {
        for &checkpointing in checkpointings {
            for &batch_size in batch_sizes {
                let plan = plan_for(checkpointing, batch_size, seq_len);
                if plan.fits {
                    return plan;
                }
            }
        }
    }
    let shortest = seq_lens.iter().copied().fold(usize::MAX, usize::min);
    let smallest_batch = batch_sizes.iter().copied().fold(usize::MAX, usize::min);
    plan_for(
        pinned.checkpointing.unwrap_or(Checkpointing::Blocks),
        smallest_batch,
        shortest,
    )
}

/// Where the memory budget came from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BudgetSource {
    /// Derived from what the machine reports (system RAM of a unified GPU,
    /// or nvidia-smi).
    Measured,
    /// A conservative default, not measured.
    Assumed,
    /// Given on the command line.
    User,
}

impl BudgetSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Assumed => "assumed",
            Self::User => "user",
        }
    }
}

/// GPU memory a plan may use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Size in MiB.
    pub mib: u64,
    /// Where it came from.
    pub source: BudgetSource,
    /// How it was worked out, for the output.
    pub reason: String,
}

/// Whether the GPU of `adapter` uses the memory of the CPU. Apple silicon
/// GPUs share system RAM whatever device type Metal reports.
pub(crate) fn shares_system_memory(adapter: &AdapterReport) -> bool {
    adapter.device_type == "IntegratedGpu" || adapter.vendor == "Apple"
}

/// The budget from `--memory-mib`, `--vram-mib`, the system RAM of a GPU
/// that shares it, `nvidia_smi_mib` for an NVIDIA GPU, or else an assumed
/// default, in that order.
pub fn budget(
    args: &BudgetArgs,
    adapter: Option<&AdapterReport>,
    total_ram_mib: Result<u64, String>,
    nvidia_smi_mib: impl FnOnce() -> Result<u64, String>,
) -> Budget {
    let user = |mib, flag: &str| Budget {
        mib,
        source: BudgetSource::User,
        reason: format!("set with {flag}"),
    };
    if let Some(mib) = args.memory_mib {
        return user(mib, "--memory-mib");
    }
    if let Some(mib) = args.vram_mib {
        return user(mib, "--vram-mib");
    }
    let assumed = |why: String| Budget {
        mib: ASSUMED_BUDGET_MIB,
        source: BudgetSource::Assumed,
        reason: format!("assumed, not measured: {why}; pass --vram-mib or --memory-mib"),
    };
    match adapter {
        Some(a) if shares_system_memory(a) => match total_ram_mib {
            Ok(ram) => Budget {
                mib: ram * UNIFIED_RAM_PERCENT / 100,
                source: BudgetSource::Measured,
                reason: format!(
                    "{UNIFIED_RAM_PERCENT}% of {ram} MiB system RAM, which this GPU shares"
                ),
            },
            Err(e) => assumed(format!("cannot read system RAM ({e})")),
        },
        Some(a) if a.vendor == "NVIDIA" => match nvidia_smi_mib() {
            Ok(mib) => Budget {
                mib,
                source: BudgetSource::Measured,
                reason: "memory.total from nvidia-smi (the smallest GPU listed)".into(),
            },
            Err(e) => assumed(format!(
                "wgpu does not report the memory of a discrete GPU and nvidia-smi failed ({e})"
            )),
        },
        Some(_) => assumed("wgpu does not report the memory of a discrete GPU".into()),
        None => assumed("no GPU adapter found".into()),
    }
}

/// The smallest `memory.total` in the output of `nvidia-smi
/// --query-gpu=memory.total --format=csv,noheader,nounits`, in MiB.
///
/// # Errors
///
/// When the output lists no GPU or a line is not a number.
pub fn parse_nvidia_smi_total_mib(output: &str) -> Result<u64, String> {
    let mut smallest: Option<u64> = None;
    for line in output.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mib: u64 = line
            .parse()
            .map_err(|e| format!("nvidia-smi line {line:?}: {e}"))?;
        smallest = Some(smallest.map_or(mib, |s| s.min(mib)));
    }
    smallest.ok_or_else(|| "nvidia-smi listed no GPU".into())
}

/// Parses `nvidia-smi --query-gpu=name,memory.free,memory.total` into `(total_mib, free_mib)`.
pub(crate) fn parse_nvidia_smi_for(
    out: &str,
    ad: Option<&str>,
) -> Result<(u64, Option<u64>), String> {
    let want = ad.map_or("", str::trim).to_ascii_lowercase();
    let (mut all, mut hits) = (Vec::new(), Vec::new());
    for line in out.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mut it = line.split(',').map(str::trim);
        let (Some(n), Some(f), Some(t), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return Err(format!("nvidia-smi {line:?}"));
        };
        let p = |s: &str| s.parse().map_err(|e| format!("nvidia-smi {s:?}: {e}"));
        let card = (p(f)?, p(t)?);
        all.push(card);
        let lo = n.to_ascii_lowercase();
        if !want.is_empty() && (lo == want || lo.contains(&want) || want.contains(&lo)) {
            hits.push(card);
        }
    }
    if all.is_empty() {
        return Err("nvidia-smi listed no GPU".into());
    }
    let g = if hits.is_empty() { &all } else { &hits };
    let tot = g.iter().map(|c| c.1).min().unwrap_or(0);
    Ok((tot, (g.len() == 1).then_some(g[0].0)))
}

fn run_nvidia_smi(q: &str) -> Result<String, String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([q, "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("cannot run nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi exited with {}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub(crate) fn nvidia_smi_total_mib() -> Result<u64, String> {
    parse_nvidia_smi_total_mib(&run_nvidia_smi("--query-gpu=memory.total")?)
}

pub(crate) fn nvidia_smi_memory_for(ad: Option<&str>) -> Result<(u64, Option<u64>), String> {
    let out = run_nvidia_smi("--query-gpu=name,memory.free,memory.total")?;
    parse_nvidia_smi_for(&out, ad)
}

/// `MemTotal` from the text of /proc/meminfo, in MiB.
///
/// # Errors
///
/// When there is no `MemTotal` line or its value is not a number.
pub fn parse_meminfo_total_mib(meminfo: &str) -> Result<u64, String> {
    let line = meminfo
        .lines()
        .find(|l| l.starts_with("MemTotal:"))
        .ok_or("no MemTotal line in /proc/meminfo")?;
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .parse()
        .map_err(|e| format!("/proc/meminfo {line:?}: {e}"))?;
    Ok(kib / 1024)
}

pub(crate) fn total_ram_mib() -> Result<u64, String> {
    if cfg!(target_os = "linux") {
        let meminfo =
            std::fs::read_to_string("/proc/meminfo").map_err(|e| format!("/proc/meminfo: {e}"))?;
        parse_meminfo_total_mib(&meminfo)
    } else if cfg!(target_os = "macos") {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .map_err(|e| format!("sysctl: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let bytes: u64 = text
            .trim()
            .parse()
            .map_err(|e| format!("sysctl hw.memsize {:?}: {e}", text.trim()))?;
        Ok(bytes / (1024 * 1024))
    } else {
        Err(format!("not implemented on {}", std::env::consts::OS))
    }
}

/// Batches per optimizer step that keep 8 sequences per step.
pub fn grad_accum_for(batch_size: usize) -> usize {
    (SEQUENCES_PER_STEP / batch_size).max(1)
}

/// The `ferrotensor train` line for a plan.
pub fn train_command(model: &str, config: &TrainConfig) -> String {
    let checkpoint = match config.checkpointing {
        Checkpointing::Off => "",
        Checkpointing::Blocks => " --checkpoint-blocks",
    };
    format!(
        "ferrotensor train --model {model} --data train.jsonl --batch-size {} \
         --grad-accum {} --seq-len {} --lora-rank {}{checkpoint}{}",
        config.batch_size,
        config.grad_accum,
        config.seq_len,
        config.lora_rank,
        config.precision.train_flag()
    )
}

/// The `chosen` object of `plan --json`, which `finetune --json` repeats.
pub fn chosen_json(config: &TrainConfig) -> Value {
    json!({
        "batch_size": config.batch_size,
        "seq_len": config.seq_len,
        "rank": config.lora_rank,
        "precision": config.precision.as_str(),
        "checkpoint_blocks": config.checkpointing == Checkpointing::Blocks,
    })
}

fn plan_json(shape: &ModelShape, model_arg: &str, plan: &Plan) -> Map<String, Value> {
    let mut fields = Map::new();
    fields.insert("model".into(), json!(shape.name));
    fields.insert("parameters".into(), json!(shape.parameters()));
    fields.insert("chosen".into(), chosen_json(&plan.config));
    fields.insert("estimated_peak_mib".into(), json!(plan.estimate.peak_mib));
    fields.insert("margin".into(), json!(SAFETY_MARGIN));
    fields.insert("fits".into(), json!(plan.fits));
    fields.insert(
        "train_command".into(),
        json!(train_command(model_arg, &plan.config)),
    );
    fields
}

fn describe(config: &TrainConfig) -> String {
    let checkpoint = match config.checkpointing {
        Checkpointing::Off => "no checkpointing",
        Checkpointing::Blocks => "--checkpoint-blocks",
    };
    format!(
        "batch {}, seq {}, rank {}, {} weights, {checkpoint}",
        config.batch_size,
        config.seq_len,
        config.lora_rank,
        config.precision.as_str()
    )
}

/// The note for a plan below the preferred sequence length, which cuts data.
fn short_seq_note(model: &str, seq_len: usize) -> Option<String> {
    (seq_len < SEQ_LENS[0]).then(|| {
        format!(
            "{model}: seq {seq_len} cuts every example longer than {seq_len} tokens; \
             pass --seq-len N to plan and train to keep a length"
        )
    })
}

fn millions(parameters: u64) -> String {
    format!("{:.1}M", parameters as f64 / 1e6)
}

/// What one run of `plan` prints besides the adapter and budget.
struct Report {
    /// [`Exit::Success`] when a plan fits, [`Exit::Unmet`] when none does.
    exit: Exit,
    fields: Map<String, Value>,
    lines: Vec<String>,
    notes: Vec<String>,
}

/// Runs `ferrotensor plan`.
///
/// # Errors
///
/// When no GPU adapter is found and no budget is given, or `--model` has
/// no readable config.json.
/// Flags that only `--task sft` reads: the argument id and the flag.
const SFT_FLAGS: [(&str, &str); 3] = [
    ("model", "--model"),
    ("weights", "--weights"),
    ("lora_rank", "--lora-rank"),
];

/// Flags that only `--task pretrain` reads: the argument id and the flag.
const PRETRAIN_FLAGS: [(&str, &str); 14] = [
    ("params", "--params"),
    ("layers", "--layers"),
    ("hidden", "--hidden"),
    ("heads", "--heads"),
    ("mlp_hidden", "--mlp-hidden"),
    ("context", "--context"),
    ("tokenizer", "--tokenizer"),
    ("vocab_size", "--vocab-size"),
    ("batch_size", "--batch-size"),
    ("grad_accum", "--grad-accum"),
    ("checkpoint_blocks", "--checkpoint-blocks"),
    ("precision", "--precision"),
    ("optimizer", "--optimizer"),
    ("no_tie_embeddings", "--no-tie-embeddings"),
];

/// The ids of the flags of `plan` that the command line gave, as opposed to
/// their defaults.
pub fn given_flags(matches: Option<&ArgMatches>) -> Vec<String> {
    let Some(matches) = matches else {
        return Vec::new();
    };
    SFT_FLAGS
        .iter()
        .chain(PRETRAIN_FLAGS.iter())
        .filter(|(id, _)| matches.value_source(id) == Some(ValueSource::CommandLine))
        .map(|(id, _)| (*id).to_string())
        .collect()
}

/// Refuses a flag of the other task.
///
/// # Errors
/// An exit-code-2 error that names the flag and the task it belongs to.
fn check_task_flags(task: Task, given: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let (foreign, owner, this) = match task {
        Task::Sft => (PRETRAIN_FLAGS.as_slice(), "pretrain", "sft"),
        Task::Pretrain => (SFT_FLAGS.as_slice(), "sft", "pretrain"),
    };
    match foreign.iter().find(|(id, _)| given.iter().any(|g| g == id)) {
        Some((_, flag)) => Err(crate::unmet(format!(
            "{flag} is a flag of --task {owner}, and this plan is --task {this}; \
             add --task {owner} or drop {flag}"
        ))),
        None => Ok(()),
    }
}

pub fn run(args: PlanArgs, given: &[String]) -> Result<Exit, Box<dyn std::error::Error>> {
    check_task_flags(args.task, given)?;
    if args.task == Task::Pretrain {
        let (adapter, budget) = machine_budget(&args.budget)?;
        return run_pretrain(&args, adapter, budget);
    }
    let validated = args
        .model
        .as_deref()
        .map(load_validated_checkpoint)
        .transpose()?;
    if let Some(ckpt) = &validated {
        crate::note_assumed_model_type(&ckpt.family, false);
        check_lfm2_conv_plan(ckpt)?;
    }
    let (adapter, budget) = machine_budget(&args.budget)?;
    // --memory-mib plans for another machine, whose limits are not known here.
    let limit = adapter
        .as_ref()
        .filter(|_| args.budget.memory_mib.is_none())
        .map(|a| a.max_storage_buffer_binding_size);
    let pinned = Pinned {
        seq_len: args.seq_len,
        ..Pinned::default()
    };
    let mut report = match validated {
        Some(ckpt) => {
            plan_model(
                &ckpt,
                budget.mib,
                args.weights,
                args.lora_rank,
                pinned,
                None,
                limit,
            )
            .1
        }
        None => {
            // --vram-mib asks what a card of that size takes, not this one.
            let limit = limit.filter(|_| args.budget.vram_mib.is_none());
            plan_documented(&args, budget.mib, pinned, limit)
        }
    };
    push_common_notes(&mut report.notes, &budget);

    if args.json {
        let (adapter_name, backend, device_type) = adapter_fields(adapter.as_ref());
        let mut out = Map::new();
        out.insert("adapter".into(), json!(adapter_name));
        out.insert("backend".into(), json!(backend));
        out.insert("device_type".into(), json!(device_type));
        out.insert("budget_mib".into(), json!(budget.mib));
        out.insert("budget_source".into(), json!(budget.source.as_str()));
        out.extend(report.fields);
        out.insert("notes".into(), json!(report.notes));
        crate::print_json(&out)?;
    } else {
        for line in human_lines(adapter.as_ref(), &budget, &report) {
            println!("{line}");
        }
    }
    Ok(report.exit)
}

fn check_lfm2_conv_plan(ckpt: &ValidatedCheckpoint) -> Result<(), Box<dyn std::error::Error>> {
    if ckpt.family.architecture == Architecture::Lfm2
        && ckpt.config.layer_types.iter().any(|kind| kind == "conv")
    {
        return Err(crate::unmet(format!(
            "{}: plan does not support lfm2 models with conv layers yet (their convolution layers are not modeled); use train with --batch-size, --grad-accum and --seq-len",
            ckpt.source.config_label().display()
        )));
    }
    Ok(())
}

/// A plan for training one model, as `ferrotensor finetune` uses it.
pub struct TrainingPlan {
    /// The chosen configuration.
    pub plan: Plan,
    /// The budget it was chosen for, in MiB.
    pub budget_mib: u64,
    /// The smallest budget the configuration fits with the safety margin.
    pub needed_budget_mib: u64,
    /// What `plan --model` prints for it, line by line.
    pub lines: Vec<String>,
}

/// A checkpoint source whose `config.json` has been parsed and accepted by
/// [`family_spec`].
pub(crate) struct ValidatedCheckpoint {
    pub(crate) source: ModelSource,
    pub(crate) config: Lfm2Config,
    pub(crate) family: FamilySpec,
    pub(crate) model_arg: String,
}

/// Opens `dir`, parses `config.json`, and validates its architecture before
/// reading any weight files or inspecting GPU adapters.
pub(crate) fn load_validated_checkpoint(
    dir: &Path,
) -> Result<ValidatedCheckpoint, Box<dyn std::error::Error>> {
    let source = crate::model_id::open_model(dir)?;
    let config = source.config()?;
    source.check_not_pre_quantized(&config)?;
    let family = family_spec(&config)
        .map_err(|e| crate::unmet(format!("{}: {e}", source.config_label().display())))?;
    if matches!(
        family.architecture,
        Architecture::Bloom
            | Architecture::Falcon
            | Architecture::GptNeo
            | Architecture::GptNeoX
            | Architecture::Olmo2
            | Architecture::Opt
            | Architecture::Phi
            | Architecture::StableLm
            | Architecture::Starcoder2
    ) {
        let name = match family.architecture {
            Architecture::Bloom => "bloom",
            Architecture::Falcon => "falcon",
            Architecture::GptNeo => "gpt_neo",
            Architecture::GptNeoX => "gpt_neox",
            Architecture::Opt => "opt",
            Architecture::Phi => "phi",
            Architecture::StableLm => "stablelm",
            Architecture::Olmo2 => "olmo2",
            _ => "starcoder2",
        };
        let reason = if family.architecture == Architecture::StableLm {
            "their LayerNorm, partial RoPE, optional QKV biases and parallel residuals are not modeled"
        } else if family.architecture == Architecture::Olmo2 {
            "their norms after attention and MLP, full-width q and k norms and optional attention biases are not modeled"
        } else {
            "their plain two-matrix MLP is not modeled"
        };
        return Err(crate::unmet(format!(
            "{}: plan and finetune do not support {name} models yet ({reason}); use train with --batch-size, --grad-accum and --seq-len",
            source.config_label().display()
        )));
    }
    Ok(ValidatedCheckpoint {
        source,
        config,
        family,
        model_arg: dir.display().to_string(),
    })
}

/// Plans training for a previously validated checkpoint at `precision` and
/// `lora_rank`, keeping the `pinned` values, with memory estimated for the
/// rows `lengths` says the data pads to (`--seq-len` rows when it is `None`).
///
/// # Errors
///
/// When no GPU adapter is found and no budget is given.
pub(crate) fn plan_training_validated(
    flags: &BudgetArgs,
    ckpt: &ValidatedCheckpoint,
    precision: Precision,
    lora_rank: usize,
    mut pinned: Pinned,
    lengths: Option<&LengthProfile>,
) -> Result<TrainingPlan, Box<dyn std::error::Error>> {
    let (adapter, budget) = machine_budget(flags)?;
    // The run trains on this GPU, where the trainer caps the head bound.
    let head_bytes = pinned
        .head_bytes
        .unwrap_or_else(|| ferrotensor_trainer::default_head_memory_limit(ckpt.config.vocab_size));
    pinned.head_bytes = Some(head_bytes_on(adapter.as_ref(), head_bytes));
    let (plan, mut report) = plan_model(
        ckpt,
        budget.mib,
        precision,
        lora_rank,
        pinned,
        lengths,
        adapter.as_ref().map(|a| a.max_storage_buffer_binding_size),
    );
    push_common_notes(&mut report.notes, &budget);
    Ok(TrainingPlan {
        plan,
        budget_mib: budget.mib,
        needed_budget_mib: ((plan.estimate.peak_mib as f64 / (1.0 - SAFETY_MARGIN)).ceil() as u64)
            .max(plan.longest_peak_mib),
        lines: human_lines(adapter.as_ref(), &budget, &report),
    })
}

/// The head memory bound `limit` as the trainer applies it on `adapter`.
pub(crate) fn head_bytes_on(adapter: Option<&AdapterReport>, limit: u64) -> u64 {
    adapter.map_or(limit, |a| {
        ferrotensor_trainer::head_bytes_within_binding(limit, a.max_storage_buffer_binding_size)
    })
}

/// The most bytes of one buffer that a shader of the selected GPU reads, for
/// [`too_large_to_bind`]; `None` without a GPU.
pub(crate) fn binding_limit() -> Option<u64> {
    let adapter = adapters::list_adapters().into_iter().find(|a| a.selected);
    adapter.map(|a| a.max_storage_buffer_binding_size)
}

/// The selected GPU adapter and the memory budget for it, or `None` when
/// there is no adapter and no budget flag to take a budget from.
pub(crate) fn known_budget(flags: &BudgetArgs) -> Option<(Option<AdapterReport>, Budget)> {
    let adapter = adapters::list_adapters().into_iter().find(|a| a.selected);
    if adapter.is_none() && flags.memory_mib.is_none() && flags.vram_mib.is_none() {
        return None;
    }
    let budget = budget(
        flags,
        adapter.as_ref(),
        total_ram_mib(),
        nvidia_smi_total_mib,
    );
    Some((adapter, budget))
}

/// The selected GPU adapter and the memory budget for it.
fn machine_budget(
    flags: &BudgetArgs,
) -> Result<(Option<AdapterReport>, Budget), Box<dyn std::error::Error>> {
    known_budget(flags).ok_or_else(|| {
        crate::unmet("no GPU adapter found; pass --memory-mib to plan for another machine")
    })
}

fn push_common_notes(notes: &mut Vec<String>, budget: &Budget) {
    notes.push(
        "the estimate is fitted to 24 measured peaks (SmolLM2 135M, 360M and 1.7B, \
         Qwen2.5-0.5B, f16 weights, 8 sequences per step, an A10G and a T4); it is at \
         most 4.6% below them, at most 12% above the 250-step and single-pass peaks, \
         and up to 35% above the shorter runs that accumulate passes, which have not \
         reached their peak; the trainer keeps the logits of lm_head and their gradient \
         within --head-memory-mib (by default 128 MiB, or 256 rows of logits where those \
         are larger) and the estimate counts one chunk of them at most, which no run has \
         measured"
            .into(),
    );
    notes.push("replace train.jsonl in the train command with your dataset".into());
    if budget.source == BudgetSource::Assumed {
        notes.push(format!("budget {} MiB is {}", budget.mib, budget.reason));
    }
}

/// Runs `ferrotensor plan --task pretrain`: the settings `pretrain` would
/// choose for the shape and the budget, with no GPU run.
fn run_pretrain(
    args: &PlanArgs,
    adapter: Option<AdapterReport>,
    budget: Budget,
) -> Result<Exit, Box<dyn std::error::Error>> {
    let vocab = crate::pretrain::vocab_for(args.tokenizer, args.vocab_size, false)?;
    let size = crate::pretrain::shape_of(
        args.params,
        [args.layers, args.hidden, args.heads],
        args.mlp_hidden,
        args.context,
        vocab,
        !args.no_tie_embeddings,
    )?;
    let seq_len = args.seq_len.map_or(args.context, NonZeroUsize::get);
    if !(2..=args.context).contains(&seq_len) {
        return Err(crate::unmet(format!(
            "--seq-len must be between 2 and --context {}",
            args.context
        )));
    }
    for (flag, value) in [
        ("--batch-size", args.batch_size),
        ("--grad-accum", args.grad_accum),
    ] {
        if value == Some(0) {
            return Err(crate::unmet(format!("{flag} must be positive")));
        }
    }
    let tied = !args.no_tie_embeddings;
    let parameters = crate::pretrain::parameter_count(&size, tied);
    let margin = margin_for(adapter.as_ref());
    let setup = Setup {
        size: &size,
        tied,
        params: args.params,
        seq_len,
        precision: args.precision,
        optimizer: args.optimizer,
        budget: &budget,
        margin,
        head_bytes: ferrotensor_trainer::default_head_memory_limit(size.vocab),
    };
    let request = Request {
        batch_size: args.batch_size.unwrap_or(8),
        grad_accum: args.grad_accum.unwrap_or(1),
        checkpoint_blocks: args.checkpoint_blocks,
        batch_given: args.batch_size.is_some(),
        accum_given: args.grad_accum.is_some(),
    };
    let mut notes = Vec::new();
    let plan = match setup.decide(&request) {
        Decision::Run { plan, note } => {
            notes.extend(note);
            plan
        }
        Decision::Assumed { plan, note } => {
            notes.push(note);
            plan
        }
        Decision::Refuse { message } => {
            notes.push(message);
            setup.plan(&request)
        }
    };
    notes.push(
        "the estimate is fitted to 13 measured peaks of five shapes at 512 tokens, f32 and \
         f16-mixed, AdamW, on one NVIDIA A10G; other lengths, GPUs, Muon and the other \
         backends are not measured"
            .into(),
    );
    if tied {
        notes.push(
            "those runs had an output head of their own; the fit holds no run with tied embeddings"
                .into(),
        );
    }
    if seq_len != crate::pretrain_plan::MEASURED_SEQ_LEN {
        notes.push(format!(
            "--seq-len {seq_len} is not {}, the only length the estimate was measured at",
            crate::pretrain_plan::MEASURED_SEQ_LEN
        ));
    }
    if margin > crate::pretrain_plan::MARGIN {
        notes.push(format!(
            "the margin is {:.0}% instead of {:.0}%: this backend, or a GPU that shares system \
             memory, has not been measured",
            margin * 100.0,
            crate::pretrain_plan::MARGIN * 100.0
        ));
    }
    notes.push("replace corpus.txt in the train command with your data".into());
    let command = pretrain_command(args, &plan, seq_len);
    let summary = PlanSummary::new(&setup, &plan);
    // A guess about the memory is no ground for exit 2.
    let exit = if plan.fits || budget.source == BudgetSource::Assumed {
        Exit::Success
    } else {
        Exit::Unmet
    };

    if args.json {
        let (adapter_name, backend, device_type) = adapter_fields(adapter.as_ref());
        let mut out = Map::new();
        out.insert("adapter".into(), json!(adapter_name));
        out.insert("backend".into(), json!(backend));
        out.insert("device_type".into(), json!(device_type));
        out.insert("budget_source".into(), json!(budget.source.as_str()));
        out.insert("task".into(), json!("pretrain"));
        out.insert("parameters".into(), json!(parameters));
        out.insert(
            "shape".into(),
            json!({
                "layers": size.layers,
                "hidden": size.hidden,
                "heads": size.heads,
                "mlp_hidden": size.mlp_hidden,
                "context": size.context,
                "vocab_size": size.vocab,
            }),
        );
        if let Value::Object(fields) = serde_json::to_value(&summary)? {
            out.extend(fields);
        }
        out.insert("needed_budget_mib".into(), json!(plan.needed_budget_mib));
        out.insert("margin".into(), json!(margin));
        out.insert("train_command".into(), json!(command));
        out.insert("notes".into(), json!(notes));
        crate::print_json(&out)?;
    } else {
        let (adapter_name, backend, device_type) = adapter_fields(adapter.as_ref());
        println!("adapter   {adapter_name} ({device_type}, {backend})");
        println!(
            "budget    {} MiB ({}: {})",
            budget.mib,
            budget.source.as_str(),
            budget.reason
        );
        println!(
            "model     {} parameters: {} layers, hidden {}, {} heads, MLP {}, vocabulary {}",
            crate::pretrain::with_commas(parameters),
            size.layers,
            size.hidden,
            size.heads,
            size.mlp_hidden,
            size.vocab
        );
        println!(
            "chosen    micro-batch {} x accumulation {}, seq-len {seq_len}, checkpoint-blocks {}",
            plan.batch_size,
            plan.grad_accum,
            if plan.checkpoint_blocks { "on" } else { "off" }
        );
        println!(
            "estimate  {} MiB peak; the budget must be {} MiB or more (margin {:.0}%); fits: {}",
            plan.estimate_mib,
            plan.needed_budget_mib,
            margin * 100.0,
            if plan.fits { "yes" } else { "no" }
        );
        println!("command   {command}");
        for note in &notes {
            println!("note: {note}");
        }
    }
    Ok(exit)
}

/// The `ferrotensor pretrain` command that runs the plan.
fn pretrain_command(args: &PlanArgs, plan: &PretrainPlan, seq_len: usize) -> String {
    let mut command = String::from("ferrotensor pretrain --data corpus.txt --out outputs/run");
    if let Some(params) = args.params {
        command.push_str(&format!(" --params {params}"));
    } else {
        command.push_str(&format!(
            " --layers {} --hidden {} --heads {}",
            args.layers, args.hidden, args.heads
        ));
        if let Some(mlp) = args.mlp_hidden {
            command.push_str(&format!(" --mlp-hidden {mlp}"));
        }
    }
    if args.tokenizer == TokenizerKind::Bpe {
        command.push_str(" --tokenizer bpe");
        if let Some(size) = args.vocab_size {
            command.push_str(&format!(" --vocab-size {size}"));
        }
    }
    command.push_str(&format!(
        " --context {} --seq-len {seq_len} --batch-size {} --grad-accum {}",
        args.context, plan.batch_size, plan.grad_accum
    ));
    if plan.checkpoint_blocks {
        command.push_str(" --checkpoint-blocks");
    }
    if args.precision != PretrainPrecision::F32 {
        command.push_str(&format!(" --precision {}", args.precision.as_str()));
    }
    if args.optimizer != OptimizerKind::Adamw {
        command.push_str(&format!(" --optimizer {}", args.optimizer.state_kind()));
    }
    if args.no_tie_embeddings {
        command.push_str(" --no-tie-embeddings");
    }
    command.push_str(" --json");
    command
}

/// Name, backend and device type of the adapter, or "none".
fn adapter_fields(adapter: Option<&AdapterReport>) -> (&str, &str, &str) {
    adapter.map_or(("none", "none", "none"), |a| {
        (a.name.as_str(), a.backend.as_str(), a.device_type.as_str())
    })
}

/// The lines `plan` prints without `--json`.
fn human_lines(adapter: Option<&AdapterReport>, budget: &Budget, report: &Report) -> Vec<String> {
    let (adapter_name, backend, device_type) = adapter_fields(adapter);
    let mut lines = vec![
        format!("adapter   {adapter_name} ({device_type}, {backend})"),
        format!(
            "budget    {} MiB ({}: {})",
            budget.mib,
            budget.source.as_str(),
            budget.reason
        ),
    ];
    lines.extend(report.lines.iter().cloned());
    lines.extend(report.notes.iter().map(|note| format!("note: {note}")));
    lines
}

fn plan_model(
    ckpt: &ValidatedCheckpoint,
    budget_mib: u64,
    precision: Precision,
    lora_rank: usize,
    mut pinned: Pinned,
    lengths: Option<&LengthProfile>,
    limit: Option<u64>,
) -> (Plan, Report) {
    let model_arg = ckpt.model_arg.clone();
    let shape = ModelShape::from_config(model_arg.clone(), &ckpt.config);
    let head_bytes = pinned
        .head_bytes
        .unwrap_or_else(|| ferrotensor_trainer::default_head_memory_limit(shape.vocab));
    pinned.head_bytes = Some(head_bytes);
    let mut plan = choose_for(&shape, budget_mib, precision, lora_rank, pinned, lengths);
    let mut notes: Vec<String> = short_seq_note(&shape.name, plan.config.seq_len)
        .into_iter()
        .collect();
    if ckpt.family.architecture == Architecture::Lfm2 {
        notes.push("LFM2 blocks are estimated as Llama blocks; not calibrated".into());
    }
    if ckpt.config.model_type.as_deref() == Some("granite") {
        notes.push(
            "Granite memory estimate is calibrated on Llama-style models without Granite scaling ops"
                .into(),
        );
    }
    if let Some(profile) = lengths.filter(|_| plan.config.padded_len < plan.config.seq_len) {
        notes.push(format!(
            "memory is estimated for {} rows per sequence, the {}th percentile of the \
             {} tokenized examples, not for --seq-len {}; a batch of the longest sequences \
             ({} rows each) is estimated at {} MiB and has to fit the budget without the margin",
            plan.config.padded_len,
            PLANNING_PERCENT,
            profile.examples(),
            plan.config.seq_len,
            profile.longest_len(plan.config.seq_len),
            plan.longest_peak_mib
        ));
    }
    if plan.config.checkpointing == Checkpointing::Blocks {
        notes.push(
            "--checkpoint-blocks took 19% to 39% more time per step in the measured runs".into(),
        );
    }
    let too_large = |precision| {
        limit.and_then(|limit| too_large_to_bind(&shape, precision, pinned.q4_head, limit, TO_F16))
    };
    let unbindable = too_large(precision);
    if !plan.fits && precision == Precision::F16 {
        let q8 = choose_for(
            &shape,
            budget_mib,
            Precision::Q8,
            lora_rank,
            pinned,
            lengths,
        );
        if q8.fits && too_large(Precision::Q8).is_none() {
            notes.push(format!(
                "with --weights q8 (the estimate is not calibrated for 8-bit weights) this fits: {}, {} MiB",
                describe(&q8.config),
                q8.estimate.peak_mib
            ));
        }
        let q4 = choose_for(
            &shape,
            budget_mib,
            Precision::Q4,
            lora_rank,
            pinned,
            lengths,
        );
        if q4.fits && too_large(Precision::Q4).is_none() {
            notes.push(format!(
                "with --weights q4 (experimental, worse held-out loss) this fits: {}, {} MiB",
                describe(&q4.config),
                q4.estimate.peak_mib
            ));
        }
    }
    if let Some(why) = &unbindable {
        plan.fits = false;
        notes.insert(0, why.clone());
    }
    let e = &plan.estimate;
    let verdict = match (&unbindable, plan.fits) {
        (Some(_), _) => "cannot run on this GPU",
        (None, true) => "fits",
        (None, false) => "does not fit",
    };
    let lines = vec![
        format!(
            "model     {} ({} parameters)",
            shape.name,
            millions(shape.parameters())
        ),
        format!("plan      {} ({verdict})", describe(&plan.config)),
        format!(
            "estimate  {} MiB peak: weights {}, adapters {}, activations {}, logits {}, \
             overhead {}; a plan keeps {:.0}% of the budget free",
            e.peak_mib,
            e.weights_mib,
            e.adapters_mib,
            e.activations_mib,
            e.logits_mib,
            e.overhead_mib,
            SAFETY_MARGIN * 100.0
        ),
        format!("command   {}", train_command(&model_arg, &plan.config)),
    ];
    let report = Report {
        exit: if plan.fits {
            Exit::Success
        } else {
            Exit::Unmet
        },
        fields: plan_json(&shape, &model_arg, &plan),
        lines,
        notes,
    };
    (plan, report)
}

fn plan_documented(args: &PlanArgs, budget_mib: u64, pinned: Pinned, limit: Option<u64>) -> Report {
    let mut models = Vec::new();
    let mut lines = vec![format!(
        "\n{:<14} {:>10}  {:<58} {:>10}  fits",
        "model", "parameters", "plan", "estimate"
    )];
    let mut any_fits = false;
    let mut notes = Vec::new();
    for shape in ModelShape::documented() {
        let mut plan = choose(&shape, budget_mib, args.weights, args.lora_rank, pinned);
        let unbindable =
            limit.and_then(|limit| too_large_to_bind(&shape, args.weights, None, limit, TO_F16));
        plan.fits &= unbindable.is_none();
        notes.extend(unbindable);
        any_fits |= plan.fits;
        notes.extend(short_seq_note(&shape.name, plan.config.seq_len));
        let model_arg = format!("path/to/{}", shape.name);
        models.push(Value::Object(plan_json(&shape, &model_arg, &plan)));
        lines.push(format!(
            "{:<14} {:>10}  {:<58} {:>6} MiB  {}",
            shape.name,
            millions(shape.parameters()),
            describe(&plan.config),
            plan.estimate.peak_mib,
            if plan.fits { "yes" } else { "no" }
        ));
    }
    let mut fields = Map::new();
    fields.insert("models".into(), Value::Array(models));
    Report {
        exit: if any_fits { Exit::Success } else { Exit::Unmet },
        fields,
        lines,
        notes,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use self::Peak::{AtLeast, Steady};
    use super::Checkpointing::{Blocks, Off};
    use super::*;

    fn smollm2(name: &str) -> ModelShape {
        ModelShape::documented()
            .into_iter()
            .find(|s| s.name == name)
            .expect("documented shape")
    }

    /// A documented SmolLM2 size, or a measured model given here.
    fn shape(name: &str) -> ModelShape {
        match name {
            "Qwen2.5-0.5B-Instruct" => ModelShape {
                name: name.into(),
                hidden: 896,
                ffn: 4864,
                n_layers: 24,
                n_heads: 14,
                n_kv_heads: 2,
                head_dim: 64,
                vocab: 151_936,
                tied_embeddings: true,
            },
            _ => smollm2(name),
        }
    }

    fn config(batch_size: usize, checkpointing: Checkpointing) -> TrainConfig {
        TrainConfig {
            batch_size,
            grad_accum: grad_accum_for(batch_size),
            seq_len: 256,
            padded_len: 256,
            lora_rank: 8,
            precision: Precision::F16,
            checkpointing,
            head_bytes: ferrotensor_trainer::HEAD_CHUNK_MIN_BYTES,
        }
    }

    /// The head bound of the measured runs, which formed up to 1 GiB of
    /// logits and gradient whole.
    const MEASURED_HEAD_BYTES: u64 = 1 << 30;

    /// A measured peak, or one below the steady peak of its configuration:
    /// a run of 30 steps that accumulates passes has not reached it (see
    /// [`ACCUMULATION_OVERLAP`]), and a peak at the card's whole memory
    /// hides the rest.
    #[derive(Copy, Clone, Debug)]
    enum Peak {
        Steady(u64),
        AtLeast(u64),
    }

    /// Peak GPU memory (MiB, largest `nvidia-smi` sample at 200 ms) of
    /// LoRA training, f16 weights, rank 8: card, model, batch size,
    /// gradient accumulation, sequence length, checkpointing, peak. A new
    /// run adds a row; a new model also goes into [`shape`].
    const MEASURED: [(&str, &str, usize, usize, usize, Checkpointing, Peak); 26] = [
        // 30 steps of `train` on main at af41068, 15 Nov:
        // docs/examples/lora-sft.md, "Confirmation run of merged main".
        ("A10G", "SmolLM2-135M", 1, 8, 256, Off, AtLeast(2306)),
        ("A10G", "SmolLM2-135M", 1, 8, 256, Blocks, AtLeast(1890)),
        ("A10G", "SmolLM2-360M", 1, 8, 256, Off, AtLeast(3579)),
        ("A10G", "SmolLM2-360M", 1, 8, 256, Blocks, AtLeast(2783)),
        ("A10G", "SmolLM2-1.7B", 1, 8, 256, Off, AtLeast(8142)),
        ("A10G", "SmolLM2-1.7B", 1, 8, 256, Blocks, AtLeast(5313)),
        ("A10G", "SmolLM2-135M", 8, 8, 256, Off, AtLeast(9441)),
        ("A10G", "SmolLM2-135M", 8, 8, 256, Blocks, AtLeast(2767)),
        // Main at ca9630a, 16 Nov: 30 steps of `finetune`, then 250 steps,
        // then 30 steps of `train --profile`.
        ("A10G", "SmolLM2-135M", 8, 1, 256, Off, Steady(6331)),
        ("A10G", "SmolLM2-360M", 8, 1, 256, Off, Steady(9104)),
        ("A10G", "SmolLM2-360M", 4, 2, 256, Off, AtLeast(7220)),
        ("A10G", "SmolLM2-1.7B", 4, 2, 256, Off, AtLeast(15064)),
        ("A10G", "SmolLM2-1.7B", 8, 1, 128, Off, Steady(14196)),
        (
            "A10G",
            "Qwen2.5-0.5B-Instruct",
            8,
            1,
            256,
            Off,
            Steady(11197),
        ),
        ("A10G", "SmolLM2-1.7B", 4, 2, 256, Off, Steady(15128)),
        ("A10G", "SmolLM2-135M", 1, 8, 256, Off, AtLeast(2146)),
        ("A10G", "SmolLM2-1.7B", 1, 8, 256, Off, AtLeast(7710)),
        // T4 (15,360 MiB), main at c7a0131, 16 Nov: the same runs. 1.7B at
        // seq 128 filled the card; Ferrotensor counted 16,354 MiB of
        // buffers.
        ("T4", "SmolLM2-135M", 8, 1, 256, Off, Steady(6146)),
        ("T4", "SmolLM2-360M", 8, 1, 256, Off, Steady(8920)),
        ("T4", "SmolLM2-360M", 4, 2, 256, Off, AtLeast(7002)),
        ("T4", "SmolLM2-1.7B", 2, 4, 256, Off, AtLeast(9541)),
        ("T4", "SmolLM2-1.7B", 2, 4, 256, Off, Steady(11138)),
        ("T4", "SmolLM2-1.7B", 8, 1, 128, Off, AtLeast(14913)),
        ("T4", "Qwen2.5-0.5B-Instruct", 8, 1, 256, Off, Steady(11012)),
        ("T4", "SmolLM2-135M", 1, 8, 256, Off, AtLeast(1953)),
        ("T4", "SmolLM2-1.7B", 1, 8, 256, Off, AtLeast(7520)),
    ];

    /// Every peak of a configuration `plan` can choose (8 sequences per
    /// step) is estimated at most 5% low, and every steady peak at most
    /// 12% high. The two 64-sequence rows are data only: 135M at batch
    /// 8 x 8 measured 9,441 MiB on af41068, against 6,331 MiB at batch
    /// 8 x 1 on ca9630a. Every measured run kept a frozen f32 embedding
    /// table on the GPU, so it is estimated with the f32 term.
    #[test]
    fn estimate_error_on_every_measured_peak() {
        let (mut lowest, mut highest_steady, mut highest) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (card, name, batch_size, grad_accum, seq_len, checkpointing, peak) in MEASURED {
            if batch_size * grad_accum != SEQUENCES_PER_STEP {
                continue;
            }
            // The two Qwen2.5-0.5B peaks (2,048 rows over 151,936 classes)
            // were measured with the whole logits, which that bound does
            // not hold.
            let rows = batch_size * seq_len;
            let vocab = shape(name).vocab;
            if ferrotensor_trainer::head_chunk_rows_within(rows, vocab, MEASURED_HEAD_BYTES)
                .is_some()
            {
                continue;
            }
            let config = TrainConfig {
                batch_size,
                grad_accum,
                seq_len,
                padded_len: seq_len,
                lora_rank: 8,
                precision: Precision::F16,
                checkpointing,
                head_bytes: MEASURED_HEAD_BYTES,
            };
            let estimate = estimate_with_embedding(&shape(name), &config, 4.0).peak_mib;
            let (Steady(measured) | AtLeast(measured)) = peak;
            let error = (estimate as f64 - measured as f64) / measured as f64;
            let context = format!(
                "{card} {name} {batch_size} x {grad_accum} seq {seq_len} {checkpointing:?}: \
                 estimate {estimate} MiB, measured {measured} MiB"
            );
            assert!(error >= -0.05, "{context}");
            if let Steady(_) = peak {
                assert!(error <= 0.12, "{context}");
                highest_steady = highest_steady.max(error);
            }
            lowest = lowest.min(error);
            highest = highest.max(error);
        }
        // A10G 360M with --checkpoint-blocks: 2,656 against 2,783 MiB.
        assert!((lowest + 0.0456).abs() < 1e-3, "lowest error {lowest}");
        assert!(-lowest < SAFETY_MARGIN);
        // T4 360M at batch 8: 9,961 against 8,920 MiB.
        assert!(
            (highest_steady - 0.1167).abs() < 1e-3,
            "highest steady error {highest_steady}"
        );
        // T4 135M at batch 1 x 8 with --profile: 2,642 against 1,953 MiB.
        assert!((highest - 0.3528).abs() < 1e-3, "highest error {highest}");
    }

    #[test]
    fn estimate_parts_for_smollm2_360m_at_batch_4() {
        // Activations by hand: 24,960 counted values per token and block,
        // plus 13 x 320 for the key/value width, x 32 blocks x 1,024 tokens
        // x 4 bytes = 3,640 MiB, x 0.92, x 1.20 for the two accumulated
        // passes. Logits: 128 MiB hold 341 of the 1,024 rows, 2 x 341 x
        // 49,152 x 4 bytes.
        let estimate = estimate_peak_mib(&smollm2("SmolLM2-360M"), &config(4, Checkpointing::Off));
        assert_eq!(
            (
                estimate.weights_mib,
                estimate.adapters_mib,
                estimate.activations_mib,
                estimate.logits_mib,
                estimate.overhead_mib,
                estimate.peak_mib
            ),
            (780, 25, 4019, 128, 1600, 6552)
        );
    }

    #[test]
    fn the_frozen_embedding_is_stored_at_the_weight_type() {
        // SmolLM2-360M: 49,152 x 960 weights. The embedding took 4 bytes
        // before (180 MiB) and takes 2 bytes at f16 and 4-bit (90 MiB); with
        // f32 weights it is still 4 bytes.
        let shape = smollm2("SmolLM2-360M");
        let table_weights = 49_152.0 * 960.0;
        let mut c = config(1, Checkpointing::Off);
        for (precision, decoder_bytes, table_bytes) in [
            (Precision::F16, 2.0, 2.0),
            (Precision::Q4, 4.5 / 8.0, 2.0),
            (Precision::F32, 4.0, 4.0),
        ] {
            c.precision = precision;
            // lm_head is a second table at the same type.
            let by_hand = (shape.decoder_weights() as f64 * decoder_bytes
                + 2.0 * table_weights * table_bytes)
                / MIB;
            assert_eq!(
                estimate_peak_mib(&shape, &c).weights_mib,
                by_hand.ceil() as u64,
                "{precision:?}"
            );
        }
        c.precision = Precision::F16;
        assert_eq!(
            estimate_with_embedding(&shape, &c, 4.0).weights_mib
                - estimate_peak_mib(&shape, &c).weights_mib,
            90
        );
    }

    #[test]
    fn logits_use_the_model_vocabulary() {
        // Within the bound the whole logits count, whatever the vocabulary.
        let qwen = shape("Qwen2.5-0.5B-Instruct");
        let mut c = config(1, Checkpointing::Off);
        c.padded_len = 96;
        // 96 tokens: 2 x 96 x 151,936 x 4 bytes.
        assert_eq!(estimate_peak_mib(&qwen, &c).logits_mib, 112);
    }

    #[test]
    fn the_logits_count_the_most_rows_the_trainer_forms_whole() {
        // By default the trainer chunks the head above 128 MiB of logits and
        // gradient, in no fewer than 256 rows, counted over the supervised
        // rows it gathers. The planner does not know how many those are, so
        // for Qwen's 151,936 classes it counts 256 rows: 2 x 256 x 151,936
        // x 4 bytes.
        let qwen = shape("Qwen2.5-0.5B-Instruct");
        let by_default = |shape: &ModelShape, batch| {
            let mut c = config(batch, Checkpointing::Off);
            c.head_bytes = ferrotensor_trainer::default_head_memory_limit(shape.vocab);
            c
        };
        let whole = estimate_peak_mib(&qwen, &by_default(&qwen, 8)).logits_mib;
        assert_eq!(whole, 297);
        // 8 x 256 tokens with about 850 supervised rows: the trainer forms
        // chunks of 256 rows, the rows counted here.
        assert_eq!(
            ferrotensor_trainer::head_chunk_rows(850, qwen.vocab),
            Some(256)
        );
        // A longer pass counts the same rows.
        let mut long = by_default(&qwen, 1);
        long.padded_len = 4096;
        assert_eq!(estimate_peak_mib(&qwen, &long).logits_mib, 297);
        // Gemma's 262,208 classes: 256 rows, 2 x 256 x 262,208 x 4 bytes.
        let mut gemma = qwen.clone();
        gemma.vocab = 262_208;
        assert_eq!(
            estimate_peak_mib(&gemma, &by_default(&gemma, 8)).logits_mib,
            513
        );
        // A bound of the user's own counts the rows that fit it: 110 of
        // Qwen's in 128 MiB, and 883 in 1 GiB.
        let mut own = config(8, Checkpointing::Off);
        assert_eq!(estimate_peak_mib(&qwen, &own).logits_mib, 128);
        own.head_bytes = MEASURED_HEAD_BYTES;
        assert_eq!(estimate_peak_mib(&qwen, &own).logits_mib, 1024);
    }

    #[test]
    fn smollm2_counts_one_chunk_of_logits_past_the_bound() {
        // 2,048 tokens over 49,152 classes are 768 MiB of logits and
        // gradient; the trainer forms at most 341 rows of them at once, 128
        // MiB. A pass of 256 tokens is within the bound and needs 96 MiB.
        for name in ["SmolLM2-135M", "SmolLM2-360M", "SmolLM2-1.7B"] {
            for batch in [1, 8] {
                assert_eq!(
                    estimate_peak_mib(&smollm2(name), &config(batch, Checkpointing::Off))
                        .logits_mib,
                    if batch == 8 { 128 } else { 96 },
                    "{name} batch {batch}"
                );
            }
        }
    }

    #[test]
    fn base_weights_match_the_memory_report_for_smollm2_1_7b() {
        // `train --memory-report` showed 3,648 MiB of frozen base weights
        // and under 50 MiB for adapters, gradients and AdamW state, with an
        // f32 embedding table. The f16 table is 49,152 x 2,048 x 2 bytes =
        // 192 MiB smaller.
        let estimate = estimate_peak_mib(&smollm2("SmolLM2-1.7B"), &config(1, Checkpointing::Off));
        assert_eq!(estimate.weights_mib, 3648 - 192);
        assert_eq!(estimate.adapters_mib, 48);
    }

    #[test]
    fn weight_precision_changes_only_the_weights() {
        let shape = smollm2("SmolLM2-1.7B");
        let mut c = config(1, Checkpointing::Off);
        c.precision = Precision::F32;
        assert_eq!(estimate_peak_mib(&shape, &c).weights_mib, 6912);
        c.precision = Precision::Q4;
        assert_eq!(estimate_peak_mib(&shape, &c).weights_mib, 1440 - 192);
        assert_eq!(estimate_peak_mib(&shape, &c).activations_mib, 2597);
    }

    /// The sizes that wgpu named when it refused the binding on llvmpipe, whose
    /// limit is 128 MiB, and the limit an H100 reports.
    #[test]
    fn a_head_over_the_binding_limit_is_refused_and_one_at_it_is_not() {
        let shape = |name: &str, hidden: usize, vocab: usize| ModelShape {
            name: name.to_string(),
            hidden,
            vocab,
            ..smollm2("SmolLM2-135M")
        };
        let qwen = shape("Qwen/Qwen2.5-0.5B-Instruct", 896, 151_936);
        let llama = shape("llama", 2048, 128_256);
        let (llvmpipe, h100) = (134_217_728, 2_147_483_644);
        assert_eq!(
            too_large_to_bind(&qwen, Precision::F16, None, llvmpipe, "").as_deref(),
            Some(
                "Qwen/Qwen2.5-0.5B-Instruct cannot run on this GPU: its lm_head.weight (151936 x \
                 896, f16) takes 272269312 bytes, and a shader here reads at most 134217728 bytes \
                 of one buffer; use a model with a smaller vocabulary or width, such as \
                 HuggingFaceTB/SmolLM2-360M, or use another GPU"
            )
        );
        let refused = |shape: &ModelShape, precision, limit| {
            too_large_to_bind(shape, precision, None, limit, "").is_some()
        };
        assert!(refused(&llama, Precision::Q4, 525_336_575));
        assert!(!refused(&llama, Precision::Q4, 525_336_576));
        for precision in [Precision::F16, Precision::F32, Precision::Q4, Precision::Q8] {
            assert!(!refused(&qwen, precision, h100));
            assert!(!refused(&llama, precision, h100));
        }
        // 8-bit codes and their f16 scales are one buffer: 17 bytes for 16
        // weights.
        assert!(refused(&qwen, Precision::Q8, 144_643_071));
        assert!(!refused(&qwen, Precision::Q8, 144_643_072));
        // SmolLM2-360M takes 94 MB in f16 and 189 MB in f32.
        let small = smollm2("SmolLM2-360M");
        assert!(!refused(&small, Precision::F16, llvmpipe));
        let why = too_large_to_bind(&small, Precision::F32, None, llvmpipe, "do so");
        assert!(why.is_some_and(|w| w.contains("; do so, or use a model")));
    }

    #[test]
    fn a_q4_head_needs_its_packed_buffer_bound_not_its_f16_size() {
        let shape = ModelShape {
            name: "qwen".to_string(),
            hidden: 896,
            vocab: 151_936,
            ..smollm2("SmolLM2-135M")
        };
        let head = 151_936 * 896;
        let f16 = head * 2;
        // 136,134,656 weights in 2,127,104 groups of 64: each group has 32 code
        // bytes and one 4-byte scale/minimum word, so 76,575,744 bytes.
        let group_64 = 2_127_104 * (32 + 4);
        // 4,254,208 groups of 32: each group has 16 code bytes and one 4-byte
        // scale/minimum word, so 85,084,160 bytes.
        let group_32 = 4_254_208 * (16 + 4);
        let g64 = Q4Group::new(64).expect("group 64");
        let g32 = Q4Group::new(32).expect("group 32");
        assert!(too_large_to_bind(&shape, Precision::Q4, None, group_64, "").is_some());
        assert!(too_large_to_bind(&shape, Precision::Q4, Some(g64), group_64, "").is_none());
        assert!(too_large_to_bind(&shape, Precision::Q4, Some(g64), group_64 - 1, "").is_some());
        assert!(too_large_to_bind(&shape, Precision::Q4, Some(g32), group_32, "").is_none());
        assert!(too_large_to_bind(&shape, Precision::Q4, Some(g32), group_32 - 1, "").is_some());
        assert!(f16 > group_64);
    }

    #[test]
    fn a_q4_head_whose_codes_alone_fit_128_mib_is_refused() {
        let limit = 134_217_728;
        let refused = |vocab, group| {
            let shape = ModelShape {
                name: "llama".to_string(),
                hidden: 2048,
                vocab,
                ..smollm2("SmolLM2-135M")
            };
            let group = Q4Group::new(group).expect("group");
            too_large_to_bind(&shape, Precision::Q4, Some(group), limit, "")
        };
        // The codes take 131,334,144 bytes, and each group 4 bytes more.
        for (group, bytes) in [(32, 164_167_680), (64, 147_750_912), (256, 135_438_336)] {
            let why = refused(128_256, group).expect("refused");
            assert!(why.contains(&format!("takes {bytes} bytes")), "{why}");
        }
        // 134,217,216 bytes, and with one more token 134,218,368.
        assert!(refused(116_508, 64).is_none());
        assert!(refused(116_509, 64).is_some());
    }

    #[test]
    fn parameter_counts_match_the_published_models() {
        assert_eq!(smollm2("SmolLM2-135M").parameters(), 134_515_008);
        assert_eq!(smollm2("SmolLM2-360M").parameters(), 361_821_120);
        assert_eq!(smollm2("SmolLM2-1.7B").parameters(), 1_711_376_384);
    }

    #[test]
    fn chooser_prefers_the_longer_sequence_then_no_checkpointing_then_batch() {
        // Batch 8 at seq 128 (3,938 MiB) also fits, but seq 256 wins.
        let p = choose(
            &smollm2("SmolLM2-135M"),
            6000,
            Precision::F16,
            8,
            Pinned::default(),
        );
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib,
                p.fits
            ),
            (Checkpointing::Off, 4, 256, 4315, true)
        );
        assert_eq!(short_seq_note("m", p.config.seq_len), None);
    }

    #[test]
    fn chooser_drops_to_seq_128_only_when_256_fails_with_checkpointing() {
        // Seq 256 needs 5,362 MiB even with checkpointing at batch 1; 6,200
        // MiB leaves 5,270 usable.
        let p = choose(
            &smollm2("SmolLM2-1.7B"),
            6200,
            Precision::F16,
            8,
            Pinned::default(),
        );
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib,
                p.fits
            ),
            (Checkpointing::Blocks, 1, 128, 5233, true)
        );
        assert_eq!(
            short_seq_note("SmolLM2-1.7B", p.config.seq_len).as_deref(),
            Some(
                "SmolLM2-1.7B: seq 128 cuts every example longer than 128 tokens; \
                 pass --seq-len N to plan and train to keep a length"
            )
        );
    }

    /// An instruction-tuning set like the one the A10G runs train on: 990
    /// examples of 20 to 160 tokens and 10 longer ones up to 224.
    fn alpaca_like_lengths() -> LengthProfile {
        let mut lengths: Vec<usize> = (0..990).map(|i| 20 + i * 140 / 989).collect();
        lengths.extend((0..10).map(|i| 161 + i * 7));
        LengthProfile::new(lengths).expect("lengths")
    }

    #[test]
    fn planning_len_is_the_nearest_rank_percentile_cut_at_the_cap() {
        assert_eq!(LengthProfile::new(Vec::new()), None);
        let three = LengthProfile::new(vec![5, 1, 3]).expect("lengths");
        assert_eq!((three.examples(), three.planning_len(256)), (3, 5));
        assert_eq!(three.planning_len(4), 4);
        let hundred = LengthProfile::new((1..=100).rev().collect()).expect("lengths");
        // The 99th of 100 sorted lengths, not the longest.
        assert_eq!(hundred.planning_len(256), 99);
        assert_eq!(hundred.planning_len(50), 50);
        assert_eq!(hundred.planning_len(0), 1);
        let alpaca = alpaca_like_lengths();
        assert_eq!((alpaca.examples(), alpaca.planning_len(256)), (1000, 160));
        assert_eq!(alpaca.planning_len(128), 128);
    }

    #[test]
    fn short_data_plans_batch_8_without_checkpointing_for_1_7b_on_24_gb() {
        let shape = smollm2("SmolLM2-1.7B");
        let lengths = alpaca_like_lengths();
        let batch_8 = Pinned {
            batch_size: NonZeroUsize::new(8),
            ..Pinned::default()
        };
        // 8 x 160 rows: 16,052 MiB, under the 19,573 MiB an A10G's 23,028
        // MiB leaves after the margin.
        let with_data = choose_for(&shape, 23028, Precision::F16, 8, batch_8, Some(&lengths));
        assert_eq!(
            (
                with_data.config.checkpointing,
                with_data.config.batch_size,
                with_data.config.seq_len,
                with_data.config.padded_len,
                with_data.estimate.peak_mib,
                with_data.fits
            ),
            (Checkpointing::Off, 8, 256, 160, 16052, true)
        );
        // A batch of the longest sequences, 8 x 224 rows, is 20,379 MiB and
        // fits the 23,028 MiB budget itself.
        assert_eq!(with_data.longest_peak_mib, 20379);
        // On a 20,000 MiB budget 16,052 MiB is under the margin (17,000 MiB),
        // but the longest batch does not fit, so the planner checkpoints.
        let tight = choose_for(&shape, 20000, Precision::F16, 8, batch_8, Some(&lengths));
        assert_eq!(
            (
                tight.config.checkpointing,
                tight.longest_peak_mib < 20000,
                tight.fits
            ),
            (Checkpointing::Blocks, true, true)
        );
        // 8 x 256 rows (22,543 MiB) do not fit, so without the data the
        // planner checkpoints.
        let blind = choose(&shape, 23028, Precision::F16, 8, batch_8);
        assert_eq!(
            (
                blind.config.checkpointing,
                blind.config.padded_len,
                blind.estimate.peak_mib
            ),
            (Checkpointing::Blocks, 256, 6307)
        );
        // Unpinned, the data lets batch 8 win over batch 4 x 2.
        let unpinned = choose_for(
            &shape,
            23028,
            Precision::F16,
            8,
            Pinned::default(),
            Some(&lengths),
        );
        assert_eq!(
            (unpinned.config.checkpointing, unpinned.config.batch_size),
            (Checkpointing::Off, 8)
        );
        let unpinned_blind = choose(&shape, 23028, Precision::F16, 8, Pinned::default());
        assert_eq!(
            (
                unpinned_blind.config.checkpointing,
                unpinned_blind.config.batch_size
            ),
            (Checkpointing::Off, 4)
        );
    }

    #[test]
    fn the_smaller_models_plan_the_same_with_or_without_the_data() {
        let lengths = alpaca_like_lengths();
        for name in ["SmolLM2-135M", "SmolLM2-360M"] {
            let shape = smollm2(name);
            let pick = |profile| {
                let plan = choose_for(&shape, 23028, Precision::F16, 8, Pinned::default(), profile);
                (plan.config.checkpointing, plan.config.batch_size)
            };
            assert_eq!(pick(None), (Checkpointing::Off, 8), "{name}");
            assert_eq!(pick(Some(&lengths)), (Checkpointing::Off, 8), "{name}");
        }
    }

    #[test]
    fn chooser_falls_back_to_checkpointing_on_a_small_budget() {
        let p = choose(
            &smollm2("SmolLM2-360M"),
            3200,
            Precision::F16,
            8,
            Pinned::default(),
        );
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib,
                p.fits
            ),
            (Checkpointing::Blocks, 2, 256, 2663, true)
        );
    }

    #[test]
    fn chooser_keeps_a_fixed_sequence_length() {
        let shape = smollm2("SmolLM2-1.7B");
        let p = choose(&shape, 8000, Precision::F16, 8, Pinned::default());
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib
            ),
            (Checkpointing::Blocks, 8, 256, 6307)
        );
        let seq = Pinned {
            seq_len: NonZeroUsize::new(128),
            ..Pinned::default()
        };
        let p = choose(&shape, 8000, Precision::F16, 8, seq);
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib
            ),
            (Checkpointing::Off, 1, 128, 6451)
        );
    }

    #[test]
    fn chooser_keeps_a_pinned_batch_size_and_checkpointing() {
        let shape = smollm2("SmolLM2-135M");
        let summary = |p: Plan| {
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib,
                p.fits,
            )
        };
        // Unpinned this is batch 8 at 5,822 MiB. Batch 2 by hand: weights
        // 311 + adapters 15 + activations 1,131 + logits 128 (341 of the 512
        // rows, the most that stay whole) + overhead 1,600.
        let batch_2 = Pinned {
            batch_size: NonZeroUsize::new(2),
            ..Pinned::default()
        };
        assert_eq!(
            summary(choose(&shape, 8000, Precision::F16, 8, batch_2)),
            (Checkpointing::Off, 2, 256, 3185, true)
        );
        let blocks = Pinned {
            checkpointing: Some(Checkpointing::Blocks),
            ..Pinned::default()
        };
        assert_eq!(
            summary(choose(&shape, 8000, Precision::F16, 8, blocks)),
            (Checkpointing::Blocks, 8, 256, 2304, true)
        );
        // Nothing fits 500 MiB: the smallest plan keeps the pinned batch.
        // Activations 75 and logits 128 at 512 tokens of seq 128.
        let batch_4 = Pinned {
            batch_size: NonZeroUsize::new(4),
            ..Pinned::default()
        };
        assert_eq!(
            summary(choose(&shape, 500, Precision::F16, 8, batch_4)),
            (Checkpointing::Blocks, 4, 128, 2129, false)
        );
    }

    #[test]
    fn chooser_reports_the_smallest_plan_when_nothing_fits() {
        let p = choose(
            &smollm2("SmolLM2-135M"),
            500,
            Precision::F16,
            8,
            Pinned::default(),
        );
        assert_eq!(
            (
                p.config.checkpointing,
                p.config.batch_size,
                p.config.seq_len,
                p.estimate.peak_mib,
                p.fits
            ),
            (Checkpointing::Blocks, 1, 128, 1993, false)
        );
        // 1.7B on 6,000 MiB: f16 needs 5,233 MiB plus the margin; 4-bit fits.
        let shape = smollm2("SmolLM2-1.7B");
        assert!(!choose(&shape, 6000, Precision::F16, 8, Pinned::default()).fits);
        let q4 = choose(&shape, 6000, Precision::Q4, 8, Pinned::default());
        assert_eq!(
            (
                q4.config.checkpointing,
                q4.config.batch_size,
                q4.config.seq_len,
                q4.estimate.peak_mib,
                q4.fits
            ),
            (Checkpointing::Blocks, 8, 256, 4099, true)
        );
    }

    fn args(memory_mib: Option<u64>, vram_mib: Option<u64>) -> BudgetArgs {
        BudgetArgs {
            memory_mib,
            vram_mib,
        }
    }

    /// `finetune` runs on this machine, so its plan counts the head bound as
    /// the trainer applies it here: at most two of the largest buffers the
    /// device binds.
    /// Without --head-memory-mib the plan counts the trainer's default, 256
    /// rows of a large vocabulary; a bound of the user's own is counted as it
    /// is.
    #[test]
    fn the_default_head_bound_counts_256_rows_of_a_large_vocabulary() {
        let qwen = shape("Qwen2.5-0.5B-Instruct");
        let pinned = Pinned {
            seq_len: NonZeroUsize::new(2048),
            batch_size: NonZeroUsize::new(8),
            ..Pinned::default()
        };
        let by_default = choose(&qwen, 100_000, Precision::F16, 8, pinned);
        assert_eq!(by_default.config.head_bytes, 256 * 151_936 * 8);
        let own = Pinned {
            head_bytes: Some(128 << 20),
            ..pinned
        };
        let by_bound = choose(&qwen, 100_000, Precision::F16, 8, own);
        assert_eq!(by_bound.config.head_bytes, 128 << 20);
        assert!(by_bound.estimate.logits_mib < by_default.estimate.logits_mib);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn plan_training_counts_the_head_bound_the_device_binds() {
        let bindable = adapters::list_adapters()
            .into_iter()
            .find(|a| a.selected)
            .expect("an adapter")
            .max_storage_buffer_binding_size;
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-plan-head-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":576,"intermediate_size":1536,"num_hidden_layers":30,"num_attention_heads":9,"num_key_value_heads":3,"vocab_size":151936,"max_position_embeddings":8192,"tie_word_embeddings":true}"#,
        )
        .expect("write config");
        // 8 x 2,048 rows of 151,936 classes need 18.5 GiB whole, more than
        // two bindings of any device.
        let ckpt = load_validated_checkpoint(&dir).expect("validated checkpoint");
        let peak = |head_bytes: u64| {
            let pinned = Pinned {
                seq_len: NonZeroUsize::new(2048),
                batch_size: NonZeroUsize::new(8),
                head_bytes: Some(head_bytes),
                ..Pinned::default()
            };
            let budget = args(Some(24_000), None);
            plan_training_validated(&budget, &ckpt, Precision::F16, 8, pinned, None)
                .expect("a plan")
                .plan
                .estimate
                .peak_mib
        };
        let two_bindings = bindable.saturating_mul(2);
        assert_eq!(peak(u64::MAX), peak(two_bindings));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    /// `finetune` and `plan --model` read the vocabulary from the model and
    /// count the trainer's default bound for it.
    #[test]
    fn a_model_is_planned_with_the_default_head_bound_of_its_vocabulary() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-default-head-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":576,"intermediate_size":1536,"num_hidden_layers":30,"num_attention_heads":9,"num_key_value_heads":3,"vocab_size":151936,"max_position_embeddings":8192,"tie_word_embeddings":true}"#,
        )
        .expect("write config");
        let ckpt = load_validated_checkpoint(&dir).expect("validated checkpoint");
        let logits = |head_bytes: Option<u64>| {
            let pinned = Pinned {
                seq_len: NonZeroUsize::new(2048),
                batch_size: NonZeroUsize::new(8),
                head_bytes,
                ..Pinned::default()
            };
            let (plan, _) = plan_model(&ckpt, 24_000, Precision::F16, 8, pinned, None, None);
            plan.estimate.logits_mib
        };
        // 2 x 256 x 151,936 x 4 bytes, and the 110 rows that 128 MiB hold.
        assert_eq!(logits(None), 297);
        assert_eq!(logits(Some(128 << 20)), 128);
        std::fs::remove_dir_all(&dir).expect("clean up");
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

    fn no_nvidia_smi() -> Result<u64, String> {
        Err("cannot run nvidia-smi: not found".into())
    }

    #[test]
    fn budget_flags_win_over_the_adapter() {
        let nvidia = adapter("NVIDIA", "DiscreteGpu");
        let b = budget(
            &args(Some(3000), Some(9000)),
            Some(&nvidia),
            Ok(8192),
            || Ok(24000),
        );
        assert_eq!((b.mib, b.source), (3000, BudgetSource::User));
        let b = budget(&args(None, Some(9000)), Some(&nvidia), Ok(8192), || {
            Ok(24000)
        });
        assert_eq!((b.mib, b.source), (9000, BudgetSource::User));
    }

    #[test]
    fn unified_memory_budgets_a_share_of_system_ram() {
        let b = budget(
            &args(None, None),
            Some(&adapter("Apple", "DiscreteGpu")),
            Ok(8192),
            no_nvidia_smi,
        );
        assert_eq!((b.mib, b.source), (4915, BudgetSource::Measured));
        let b = budget(
            &args(None, None),
            Some(&adapter("Intel", "IntegratedGpu")),
            Ok(16384),
            no_nvidia_smi,
        );
        assert_eq!((b.mib, b.source), (9830, BudgetSource::Measured));
        let b = budget(
            &args(None, None),
            Some(&adapter("Intel", "IntegratedGpu")),
            Err("no /proc".into()),
            no_nvidia_smi,
        );
        assert_eq!((b.mib, b.source), (4096, BudgetSource::Assumed));
    }

    #[test]
    fn nvidia_budget_comes_from_nvidia_smi() {
        let b = budget(
            &args(None, None),
            Some(&adapter("NVIDIA", "DiscreteGpu")),
            Ok(65536),
            || Ok(23028),
        );
        assert_eq!((b.mib, b.source), (23028, BudgetSource::Measured));
        assert!(b.reason.contains("nvidia-smi"), "{}", b.reason);
    }

    #[test]
    fn discrete_gpu_budget_is_assumed_without_nvidia_smi() {
        let b = budget(
            &args(None, None),
            Some(&adapter("NVIDIA", "DiscreteGpu")),
            Ok(65536),
            no_nvidia_smi,
        );
        assert_eq!((b.mib, b.source), (4096, BudgetSource::Assumed));
        assert!(
            b.reason.starts_with("assumed, not measured"),
            "{}",
            b.reason
        );
        // nvidia-smi is only asked about NVIDIA adapters.
        let b = budget(
            &args(None, None),
            Some(&adapter("AMD", "DiscreteGpu")),
            Ok(65536),
            || Ok(23028),
        );
        assert_eq!((b.mib, b.source), (4096, BudgetSource::Assumed));
    }

    #[test]
    fn nvidia_smi_output_gives_the_smallest_total() {
        assert_eq!(parse_nvidia_smi_total_mib("23028\n"), Ok(23028));
        assert_eq!(parse_nvidia_smi_total_mib("24576\n 8192 \n"), Ok(8192));
        assert_eq!(
            parse_nvidia_smi_total_mib(""),
            Err("nvidia-smi listed no GPU".to_string())
        );
        assert_eq!(
            parse_nvidia_smi_total_mib("NVIDIA-SMI has failed\n"),
            Err(
                "nvidia-smi line \"NVIDIA-SMI has failed\": invalid digit found in string"
                    .to_string()
            )
        );
    }

    #[test]
    fn nvidia_smi_multi_gpu_selects_running_card_or_falls_back_to_total() {
        let f = |s, a| parse_nvidia_smi_for(s, Some(a));
        assert_eq!(f("H100, 80000, 95830\n", "H100"), Ok((95830, Some(80000))));
        let two = "GT, 100, 2048\nRTX 4090, 22000, 24576\n";
        assert_eq!(f(two, "RTX 4090"), Ok((24576, Some(22000))));
        let same = "H100, 100, 95830\nH100, 92000, 95830\n";
        assert_eq!(f(same, "H100"), Ok((95830, None)));
    }

    #[test]
    fn meminfo_total_is_read_in_mib() {
        let meminfo = "MemTotal:       16303624 kB\nMemFree:         1234 kB\n";
        assert_eq!(parse_meminfo_total_mib(meminfo), Ok(15921));
        assert_eq!(
            parse_meminfo_total_mib("MemFree: 1 kB\n"),
            Err("no MemTotal line in /proc/meminfo".to_string())
        );
    }

    #[test]
    fn train_command_uses_the_train_flags() {
        let mut c = config(2, Checkpointing::Blocks);
        c.precision = Precision::Q4;
        assert_eq!(
            train_command("models/m", &c),
            "ferrotensor train --model models/m --data train.jsonl --batch-size 2 \
             --grad-accum 4 --seq-len 256 --lora-rank 8 --checkpoint-blocks --q4-weights"
        );
        c.precision = Precision::Q8;
        assert_eq!(
            train_command("models/m", &c),
            "ferrotensor train --model models/m --data train.jsonl --batch-size 2 \
             --grad-accum 4 --seq-len 256 --lora-rank 8 --checkpoint-blocks --q8-weights"
        );
    }

    #[test]
    fn eight_bit_weights_take_a_code_byte_and_a_scale_per_block_of_32() {
        // SmolLM2-360M: the decoder blocks and lm_head hold one byte per
        // weight plus an f16 scale per 32 weights (1.0625 bytes); the
        // frozen embedding table stays f16 (2 bytes).
        let shape = smollm2("SmolLM2-360M");
        let table_weights = 49_152.0 * 960.0;
        let mut c = config(1, Checkpointing::Off);
        c.precision = Precision::Q8;
        let by_hand =
            (shape.decoder_weights() as f64 * 1.0625 + table_weights * (2.0 + 1.0625)) / MIB;
        assert_eq!(
            estimate_peak_mib(&shape, &c).weights_mib,
            by_hand.ceil() as u64
        );
        let q8 = estimate_peak_mib(&shape, &c).weights_mib;
        c.precision = Precision::F16;
        assert!(q8 < estimate_peak_mib(&shape, &c).weights_mib);
        assert_eq!(Precision::Q8.as_str(), "q8");
    }

    fn plan_args(flags: &[&str]) -> PlanArgs {
        use clap::Parser;
        let args = ["ferrotensor", "plan"].into_iter();
        let cli = crate::Cli::try_parse_from(args.chain(flags.iter().copied())).expect("parse");
        match cli.command {
            crate::Command::Plan(args) => args,
            _ => panic!("plan parsed as another command"),
        }
    }

    fn assumed_budget() -> Budget {
        Budget {
            mib: 4096,
            source: BudgetSource::Assumed,
            reason: "assumed, not measured: wgpu does not report the memory of a discrete GPU; \
                     pass --vram-mib or --memory-mib"
                .to_string(),
        }
    }

    #[test]
    fn plan_task_pretrain_on_an_assumed_budget_exits_0_even_when_the_shape_does_not_fit() {
        let args = plan_args(&["--task", "pretrain", "--params", "1b", "--json"]);
        let exit = run_pretrain(&args, None, assumed_budget()).expect("plan runs");
        assert_eq!(exit as i32, 0);
    }

    #[test]
    fn plan_task_pretrain_on_a_known_budget_that_does_not_fit_still_exits_2() {
        let args = plan_args(&["--task", "pretrain", "--params", "1b", "--json"]);
        let mut budget = assumed_budget();
        budget.source = BudgetSource::User;
        let exit = run_pretrain(&args, None, budget).expect("plan runs");
        assert_eq!(exit as i32, 2);
    }

    #[test]
    fn only_the_flags_on_the_command_line_count_as_given() {
        use clap::CommandFactory;
        let matches = crate::Cli::command()
            .try_get_matches_from([
                "ferrotensor",
                "plan",
                "--task",
                "pretrain",
                "--params",
                "1b",
            ])
            .expect("parse");
        assert_eq!(given_flags(matches.subcommand_matches("plan")), ["params"]);
        let matches = crate::Cli::command()
            .try_get_matches_from(["ferrotensor", "plan", "--memory-mib", "8000"])
            .expect("parse");
        assert!(given_flags(matches.subcommand_matches("plan")).is_empty());
    }

    #[test]
    fn a_flag_of_the_other_task_is_refused_with_its_name_and_the_task() {
        let given = |ids: &[&str]| ids.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let error = check_task_flags(Task::Sft, &given(&["lora_rank", "mlp_hidden"]))
            .expect_err("--mlp-hidden is for pretrain")
            .to_string();
        assert!(
            error.starts_with("--mlp-hidden is a flag of --task pretrain"),
            "{error}"
        );
        let error = check_task_flags(Task::Pretrain, &given(&["weights"]))
            .expect_err("--weights is for sft")
            .to_string();
        assert!(
            error.starts_with("--weights is a flag of --task sft"),
            "{error}"
        );
        assert!(check_task_flags(Task::Sft, &given(&["model", "weights"])).is_ok());
        assert!(check_task_flags(Task::Pretrain, &given(&["params", "optimizer"])).is_ok());
    }

    #[test]
    fn a_zero_batch_size_or_accumulation_of_plan_pretrain_is_refused() {
        for flag in ["--batch-size", "--grad-accum"] {
            let args = plan_args(&["--task", "pretrain", flag, "0"]);
            let error = run_pretrain(&args, None, assumed_budget())
                .expect_err("zero is refused")
                .to_string();
            assert_eq!(error, format!("{flag} must be positive"));
        }
    }

    #[test]
    fn opt_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-opt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "opt",
                "hidden_size": 16,
                "ffn_dim": 32,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "max_position_embeddings": 64,
                "vocab_size": 32
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("opt must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("opt"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpt_neo_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-gpt-neo-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "gpt_neo",
                "hidden_size": 16,
                "intermediate_size": null,
                "num_heads": 4,
                "num_layers": 2,
                "max_position_embeddings": 64,
                "attention_types": [[["global", "local"], 1]],
                "attention_layers": ["global", "local"],
                "window_size": 4,
                "vocab_size": 32
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("gpt_neo must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("gpt_neo"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpt_neox_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-gpt-neox-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "gpt_neox",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "max_position_embeddings": 64,
                "rotary_pct": 0.5,
                "vocab_size": 32
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("gpt_neox must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("gpt_neox"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bloom_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-bloom-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "bloom",
                "n_embed": 16,
                "n_head": 4,
                "n_layer": 2,
                "n_inner": null,
                "vocab_size": 32
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("bloom must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("bloom"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn starcoder2_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-starcoder2-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "starcoder2",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "max_position_embeddings": 64,
                "hidden_act": "gelu_pytorch_tanh",
                "norm_epsilon": 1e-5,
                "rope_theta": 100000.0,
                "sliding_window": 4,
                "use_bias": true,
                "tie_word_embeddings": true,
                "norm_type": "layer_norm",
                "mlp_type": "default",
                "vocab_size": 64
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("starcoder2 must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("starcoder2"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phi_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-phi-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "phi",
                "hidden_size": 40,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "max_position_embeddings": 64,
                "hidden_act": "gelu_new",
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.4,
                "qk_layernorm": false,
                "tie_word_embeddings": false,
                "vocab_size": 64
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("phi must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("phi"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn falcon_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-falcon-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "falcon",
                "hidden_size": 32,
                "ffn_hidden_size": 128,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "max_position_embeddings": 64,
                "activation": "gelu",
                "layer_norm_epsilon": 1e-5,
                "rope_theta": 10000.0,
                "multi_query": true,
                "parallel_attn": true,
                "new_decoder_architecture": false,
                "alibi": false,
                "bias": false,
                "tie_word_embeddings": true,
                "vocab_size": 64
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("falcon must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("falcon"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stablelm_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-stablelm-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "stablelm",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "max_position_embeddings": 128,
                "hidden_act": "silu",
                "layer_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "use_qkv_bias": true,
                "qk_layernorm": false,
                "use_parallel_residual": false,
                "tie_word_embeddings": false,
                "vocab_size": 96
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("stablelm must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("stablelm"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn olmo2_checkpoint_is_refused_by_plan() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-plan-refuse-olmo2-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "olmo2",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 2,
                "max_position_embeddings": 128,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "rope_theta": 500000.0,
                "tie_word_embeddings": false,
                "vocab_size": 96
            })
            .to_string(),
        )
        .expect("write config");
        let err = load_validated_checkpoint(&dir)
            .err()
            .expect("olmo2 must be refused");
        assert!(err.is::<crate::Unmet>(), "{err}");
        assert!(err.to_string().contains("olmo2"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
