//! `ferrotensor pretrain`: train a small Llama-style model from random
//! initialisation on a text file, with a byte-level tokenizer or a BPE one
//! learned from the same file, leaving a model directory that `generate`
//! loads. Given SFT rows (`.jsonl` or `.json`) it trains a chat model: the
//! tokenizer also holds the ChatML tokens, the rows are rendered as `finetune`
//! renders them, and the directory works with `chat`, `finetune` and `eval`.

use crate::checkpointing::{self, Preempted};
use crate::plan::{Budget, BudgetArgs};
use crate::pretrain_plan::{margin_for, settings_line, Decision, PlanSummary, Request, Setup};
use crate::{
    print_json, train, unmet, DataArgs, Device, Interrupted, KvCacheArgs, ModelArgs, Q4Args,
    Result, Task, TrainArgs, TrainSummary,
};
use clap::{Args, ValueEnum};
use ferrotensor_autograd::{is_muon_param, AdamW, Muon, Optimizer, Tensor, MUON_LR};
use ferrotensor_backend::adapters::AdapterReport;
use ferrotensor_backend::par::try_map;
use ferrotensor_backend::ComputeEngine;
use ferrotensor_loader::tokenizer::{
    byte_level_tokenizer_json, train_byte_level_bpe, with_chatml_tokens, BpeCorpus, Tokenizer,
    BYTE_LEVEL_FIRST_BYTE_ID, BYTE_LEVEL_VOCAB_SIZE,
};
use ferrotensor_trainer::checkpoint::load_lora_checkpoint;
use ferrotensor_trainer::data::{
    append_chat_row, for_each_chat_row, skip_byte_order_mark, ChatLoss, ChatRow, DataFileError,
    BYTE_ORDER_MARK,
};
use ferrotensor_trainer::merge::MERGED_WEIGHTS_FILE;
use ferrotensor_trainer::pretrain::{
    write_hf_weights, write_random_llama, write_random_tied_llama, LlamaSize,
};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead as _, BufReader, BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Subdirectory of `--out` that holds the random initial model training
/// starts from, so `--out` holds `model.safetensors` only once trained
/// weights are exported into it.
pub(crate) const INIT_DIR: &str = "init";

/// How `pretrain` turns the corpus into tokens.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum TokenizerKind {
    /// One token per byte, 259 tokens in all.
    Byte,
    /// Byte-level BPE learned from --data, of --vocab-size tokens.
    Bpe,
}

/// Where the loss falls when `--data` holds chat rows.
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum LossOn {
    /// The response tokens and the closing `<|im_end|>` of each row, as
    /// `finetune` does.
    Response,
    /// Every token of every row, the prompt turns included.
    All,
}

impl From<LossOn> for ChatLoss {
    fn from(loss: LossOn) -> Self {
        match loss {
            LossOn::Response => Self::Response,
            LossOn::All => Self::All,
        }
    }
}

/// The ChatML tokens `pretrain` adds to a tokenizer for chat rows.
const CHATML_TOKEN_COUNT: usize = 2;

/// File of `--out` that holds one mask byte per token of `tokens.bin` for
/// chat rows.
const LOSS_MASK_FILE: &str = "loss_mask.bin";

/// Which optimizer updates the weights.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum OptimizerKind {
    /// AdamW on every weight.
    #[default]
    Adamw,
    /// Muon on the 2-D hidden matrices, AdamW on every other parameter.
    Muon,
}

impl OptimizerKind {
    /// The name `OptimizerCheckpoint::kind` gives the state this optimizer
    /// saves.
    pub(crate) fn state_kind(self) -> &'static str {
        match self {
            Self::Adamw => "adamw",
            Self::Muon => "muon",
        }
    }
}

/// The settings of `--optimizer muon`, for `train`, `finetune` and
/// `pretrain`. The optimizer state saves the momentum; the others come from
/// the flags of each run.
#[derive(Args, Clone, Copy, Debug, Default)]
pub(crate) struct MuonArgs {
    /// Learning rate of the hidden matrices with --optimizer muon [default:
    /// 0.02, that of Muon's reference]. It follows the schedule of --lr. It is
    /// not saved: pass it again with --resume.
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) muon_lr: Option<f32>,
    /// Decay of the momentum of the hidden matrices with --optimizer muon, at
    /// least 0 and below 1 [default: 0.95]. --resume takes the value saved
    /// with the optimizer state.
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) muon_momentum: Option<f32>,
    /// Update the hidden matrices with --optimizer muon along the momentum
    /// itself, without Nesterov's look ahead, which is the default. It is not
    /// saved: pass it again with --resume.
    #[arg(long)]
    pub(crate) no_muon_nesterov: bool,
    /// Weight decay of the hidden matrices with --optimizer muon [default:
    /// that of --weight-decay, which the other parameters keep]. It is not
    /// saved: pass it again with --resume.
    #[arg(long, allow_negative_numbers = true)]
    pub(crate) muon_weight_decay: Option<f32>,
}

/// The number format of the forward and backward matmuls.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum, serde::Serialize)]
pub(crate) enum Precision {
    /// f32 weights in every matmul.
    #[default]
    #[value(name = "f32")]
    #[serde(rename = "f32")]
    F32,
    /// f32 master weights, optimizer state and gradients, with an f16 copy of
    /// each projection weight that the matmuls read, refreshed after every
    /// optimizer step, and dynamic loss scaling. Products and sums are f32.
    #[value(name = "f16-mixed")]
    #[serde(rename = "f16-mixed")]
    F16Mixed,
}

impl Precision {
    /// The name the flag, the training state and the JSON summary use.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16Mixed => "f16-mixed",
        }
    }
}

/// Whether a resume under `requested` can continue a run that saved `saved`.
///
/// # Errors
///
/// A message when the two differ.
pub(crate) fn check_resume_precision(
    saved: &str,
    requested: Precision,
) -> std::result::Result<(), String> {
    if saved == requested.as_str() {
        Ok(())
    } else {
        Err(format!(
            "the run used --precision {saved}, this run asks for {}; resume with --precision {saved}",
            requested.as_str()
        ))
    }
}

/// The default second-moment decay of AdamW.
pub(crate) const DEFAULT_ADAM_BETA2: f32 = 0.999;

/// The default `--lr` with `--optimizer muon`: the rate of the parameters
/// Muon leaves to AdamW in Muon's reference implementation.
pub(crate) const MUON_ADAMW_LR: &str = "3e-4";

/// Refuses a Muon setting that is outside its range or comes without
/// `--optimizer muon`, and with it an `--lr` that is not a positive number:
/// the matrices follow the schedule of `--lr` as a share of it.
///
/// # Errors
///
/// An exit-code-2 error.
pub(crate) fn check_muon(kind: OptimizerKind, muon: &MuonArgs, lr: f32) -> Result<()> {
    if kind != OptimizerKind::Muon {
        let flags = [
            ("--muon-lr", muon.muon_lr.is_some()),
            ("--muon-momentum", muon.muon_momentum.is_some()),
            ("--no-muon-nesterov", muon.no_muon_nesterov),
            ("--muon-weight-decay", muon.muon_weight_decay.is_some()),
        ];
        return match flags.iter().find(|(_, given)| *given) {
            Some((flag, _)) => Err(unmet(format!("{flag} needs --optimizer muon"))),
            None => Ok(()),
        };
    }
    let positive = |rate: f32| rate > 0.0 && rate.is_finite();
    if let Some(rate) = muon.muon_lr.filter(|&rate| !positive(rate)) {
        return Err(unmet(format!("--muon-lr must be above 0, got {rate}")));
    }
    if let Some(momentum) = muon.muon_momentum.filter(|m| !(0.0..1.0).contains(m)) {
        return Err(unmet(format!(
            "--muon-momentum must be at least 0 and below 1, got {momentum}"
        )));
    }
    let not_a_decay = |decay: &f32| *decay < 0.0 || !decay.is_finite();
    if let Some(decay) = muon.muon_weight_decay.filter(not_a_decay) {
        return Err(unmet(format!(
            "--muon-weight-decay must be 0 or more, got {decay}"
        )));
    }
    if !positive(lr) {
        return Err(unmet(format!(
            "--optimizer muon needs --lr above 0, got {lr}: it is the AdamW rate, and \
             the matrices follow its schedule at --muon-lr"
        )));
    }
    Ok(())
}

/// Refuses an `--adam-beta2` outside the open interval from 0 to 1.
///
/// # Errors
///
/// When `beta2` is 0 or less, 1 or more, or not a number.
pub(crate) fn check_adam_beta2(beta2: f32) -> Result<()> {
    if beta2 > 0.0 && (0.0..1.0).contains(&beta2) {
        Ok(())
    } else {
        Err(unmet(format!(
            "--adam-beta2 must be above 0 and below 1, got {beta2}"
        )))
    }
}

/// The optimizer `kind` for the trainable `params`, at learning rate `lr` (for
/// Muon, the rate of the AdamW side; `muon` holds the settings of the matrices),
/// decoupled weight decay `weight_decay` (AdamW applies it to the tensors of
/// two or more dimensions only) and AdamW's second-moment decay `adam_beta2`.
///
/// # Errors
///
/// When `kind` is Muon and `params` holds no 2-D hidden matrix.
pub(crate) fn build_optimizer(
    kind: OptimizerKind,
    engine: Arc<ComputeEngine>,
    lr: f32,
    muon: &MuonArgs,
    weight_decay: f32,
    adam_beta2: f32,
    params: &HashMap<String, Tensor>,
) -> Result<Box<dyn Optimizer>> {
    match kind {
        OptimizerKind::Adamw => {
            let mut optimizer = AdamW::new(engine, lr);
            optimizer.weight_decay = weight_decay;
            optimizer.beta2 = adam_beta2;
            Ok(Box::new(optimizer))
        }
        OptimizerKind::Muon => {
            let mut optimizer = Muon::new(engine, lr, params);
            if optimizer.matrix_count() == 0 {
                return Err(unmet(
                    "--optimizer muon needs 2-D hidden matrices to train, and this run trains none \
                     (LoRA factors stay with AdamW; pass --train-modules all to train the weights)",
                ));
            }
            let muon_lr = muon.muon_lr.unwrap_or(MUON_LR);
            optimizer.set_muon_lr(muon_lr);
            if let Some(momentum) = muon.muon_momentum {
                optimizer.momentum = momentum;
            }
            optimizer.nesterov = !muon.no_muon_nesterov;
            optimizer.set_weight_decay(weight_decay);
            if let Some(decay) = muon.muon_weight_decay {
                optimizer.set_muon_weight_decay(decay);
            }
            optimizer.set_adam_beta2(adam_beta2);
            let matrices = optimizer.matrix_count();
            eprintln!(
                "optimizer: muon on {matrices} projection matrices, adamw on {} other tensors \
                 (muon lr {muon_lr}, adamw lr {lr})",
                params.len() - matrices
            );
            Ok(Box::new(optimizer))
        }
    }
}

/// Options for `ferrotensor pretrain`. The training defaults are
/// conservative and not tuned.
#[derive(Args, Debug)]
pub struct PretrainArgs {
    /// Text file to train on; newlines and other whitespace are kept.
    /// The samples hold 4 bytes of host memory per token (5 with chat rows,
    /// which add the loss mask): the token ids once, shared by every copy of
    /// the data set. A `.jsonl`
    /// file (one {"prompt": ..., "response": ...} object per line, with an
    /// optional "system", or {"messages": [{"role": ..., "content": ...}]}
    /// for a conversation of several turns) or a `.json` array of such
    /// objects trains a chat model instead: see --loss-on. Rows are
    /// recognised by the first record, an object with "prompt" or
    /// "messages"; any other file is read as text, whatever its extension.
    /// A `.jsonl` file is read line by line, in two passes; a `.json` array
    /// is read whole, on both passes.
    #[arg(long, value_name = "FILE")]
    data: PathBuf,
    /// Tokenizer written to --out. `bpe` needs UTF-8 text and is learned
    /// before training; --resume reuses the saved one. With chat rows the
    /// tokenizer also holds `<|im_start|>` and `<|im_end|>` as single ids,
    /// the last two, and `bpe` learns its merges from the row texts.
    #[arg(long, value_enum, default_value_t = TokenizerKind::Byte)]
    tokenizer: TokenizerKind,
    /// Tokens of the `bpe` tokenizer: the 259 byte-level ones plus one per
    /// merge learned [default: 4096]. With chat rows the count includes the
    /// two ChatML tokens, and the byte-level tokenizer has 261.
    #[arg(long)]
    vocab_size: Option<usize>,
    /// Chat rows only: where the loss falls. `response` (the default) is
    /// the response tokens and the closing `<|im_end|>` of each row, as
    /// `finetune` does (every assistant turn of a `messages` row); `all` is
    /// every token. Each row is rendered as
    /// `finetune` renders it, and the rows are packed one after the other
    /// into the training windows.
    #[arg(long, value_enum)]
    loss_on: Option<LossOn>,
    /// Model directory to write: config.json, tokenizer.json, tokens.bin,
    /// the initial model in init/ and the training state, and
    /// model.safetensors when training ends.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Continue the run in --out from its trained_weights.safetensors and
    /// training state. Pass the flags of the first run; --max-steps counts
    /// the steps before the resume too, and at or below the saved step
    /// exports the saved weights without training.
    #[arg(long)]
    resume: bool,
    /// Train a model of about this many parameters: 100m, 1b, 350M, 1.5b or a
    /// plain integer (k, m and b suffixes, any case), from 1m to 2b. Picks
    /// --layers, --hidden, --heads and --mlp-hidden for the vocabulary (head
    /// size 64, MLP 8/3 of the width, the layer count that lands closest) and
    /// prints the result; conflicts with those four flags. The count includes
    /// the embedding table (and the head's own with --no-tie-embeddings) and
    /// is kept within 5 percent of SIZE; when
    /// the vocabulary makes that impossible the run exits with 2 and the
    /// message names the smallest count, which a smaller --vocab-size lowers.
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_params,
        conflicts_with_all = ["layers", "hidden", "heads", "mlp_hidden"]
    )]
    params: Option<usize>,
    /// Give the output head a weight table of its own. By default the head
    /// and the token embedding are one table: it trains on the sum of both
    /// gradients, takes one optimizer state, is saved once, and config.json
    /// says `tie_word_embeddings`. --resume keeps what the run it continues
    /// was started with.
    #[arg(long)]
    no_tie_embeddings: bool,
    /// Decoder blocks.
    #[arg(long, default_value_t = 4)]
    layers: usize,
    /// Width of the residual stream; a multiple of --heads.
    #[arg(long, default_value_t = 128)]
    hidden: usize,
    /// Attention heads. The head size --hidden / --heads must be even (RoPE)
    /// and at most 256 (the attention kernel).
    #[arg(long, default_value_t = 4)]
    heads: usize,
    /// Width of the MLP hidden layer [default: 4 x --hidden].
    #[arg(long)]
    mlp_hidden: Option<usize>,
    /// Longest sequence in tokens, written as max_position_embeddings.
    #[arg(long, default_value_t = 256)]
    context: usize,
    /// Tokens per training window, at most --context [default: --context].
    #[arg(long)]
    seq_len: Option<usize>,
    /// Peak learning rate (`train` defaults to 2e-4 for fine-tuning). With
    /// --optimizer muon it is that of the AdamW side, and its default is then
    /// 3e-4.
    #[arg(
        long,
        default_value_t = 1e-3,
        default_value_if("optimizer", "muon", MUON_ADAMW_LR)
    )]
    lr: f32,
    /// Linear warmup steps before cosine decay to lr/10.
    #[arg(long, default_value_t = 100)]
    warmup_steps: usize,
    /// Optimizer steps of the whole run.
    #[arg(long, default_value_t = 2000)]
    max_steps: usize,
    /// Windows per batch [default: 8]. Without this flag and --grad-accum,
    /// a run that does not fit the memory budget gets a smaller batch and a
    /// larger accumulation, with the same windows per optimizer step.
    #[arg(long)]
    batch_size: Option<usize>,
    /// Batches per optimizer step [default: 1].
    #[arg(long)]
    grad_accum: Option<usize>,
    #[command(flatten)]
    fused: crate::fused_optim::FusedOptimArgs,
    /// Clip the global gradient norm.
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    /// Weight decay, decoupled from the gradient step; applied to the tensors
    /// of two or more dimensions (weight matrices and the embedding). The
    /// norm scales, which have one dimension, are no longer decayed.
    #[arg(long, default_value_t = 0.0)]
    weight_decay: f32,
    /// AdamW's decay of the second moment, above 0 and below 1. Recipes for
    /// language models often use 0.95. --resume takes the value saved with
    /// the optimizer state.
    #[arg(long, default_value_t = DEFAULT_ADAM_BETA2, allow_negative_numbers = true)]
    adam_beta2: f32,
    /// Optimizer. `muon` updates the 2-D hidden matrices with orthogonalised
    /// momentum (Muon: Newton-Schulz, 5 steps) at --muon-lr, and every other
    /// parameter (embedding, output head, norms) with AdamW at --lr. --resume
    /// needs the optimizer of the first run.
    #[arg(
        long,
        value_enum,
        default_value_t = OptimizerKind::Adamw,
        visible_alias = "optim"
    )]
    optimizer: OptimizerKind,
    #[command(flatten)]
    muon: MuonArgs,
    /// Number format of the matmuls. `f16-mixed` keeps f32 master weights,
    /// optimizer state and gradients, runs the forward and backward matmuls
    /// on an f16 copy of each projection weight (the copy is refreshed after
    /// every optimizer step), accumulates in f32 everywhere and scales the
    /// loss dynamically: a step with a non-finite gradient is skipped and the
    /// scale halves. --resume needs the precision of the first run.
    #[arg(long, value_enum, default_value_t = Precision::F32)]
    precision: Precision,
    /// Log every N optimizer steps.
    #[arg(long, default_value_t = 50)]
    log_every: usize,
    /// Save the trained weights and training state every N optimizer steps,
    /// for --resume (0 = only at the end).
    #[arg(long, default_value_t = 500)]
    save_every: usize,
    /// Seed of the initial weights and of the data order.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Compute device.
    #[arg(long, value_enum, default_value_t = Device::Auto)]
    device: Device,
    /// Recompute each decoder block during backward instead of keeping its
    /// activations. Without it, a run that does not fit the memory budget
    /// turns it on.
    #[arg(long)]
    checkpoint_blocks: bool,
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
    /// Most GPU memory for the logits of lm_head and their gradient. A
    /// micro-batch that needs more runs the head and the loss in chunks, with
    /// the same loss and gradients [default: 128, and never less than 256
    /// rows of logits].
    #[arg(long, value_name = "MIB", value_parser = clap::value_parser!(u64).range(1..))]
    head_memory_mib: Option<u64>,
    #[command(flatten)]
    budget: BudgetArgs,
    /// Train although the weights, gradients and optimizer state of the model
    /// alone (16 bytes per weight with AdamW) are larger than the memory
    /// budget, which --memory-mib and --vram-mib set; without --force that
    /// run exits with 2 before it reads --data. A budget that is only assumed
    /// (no flag, no measurement) prints a note and never refuses. The run is expected to fail
    /// when the GPU runs out of memory.
    #[arg(long)]
    force: bool,
    /// Print one JSON summary to stdout when the run ends; everything else
    /// goes to stderr.
    #[arg(long)]
    pub json: bool,
    /// How `--data` is read, decided once by [`run`].
    #[arg(skip)]
    mode: Option<DataMode>,
}

/// What `pretrain --json` prints: every `train` key, plus the model's
/// parameter count, vocabulary size, tokenizer and optimizer.
#[derive(serde::Serialize, Debug)]
struct PretrainSummary {
    #[serde(flatten)]
    train: TrainSummary,
    parameters: usize,
    vocab_size: usize,
    tokenizer: TokenizerKind,
    optimizer: OptimizerKind,
    precision: Precision,
    shape: ShapeSummary,
    /// What the memory plan chose; left out when no budget is known.
    #[serde(flatten)]
    plan: Option<PlanSummary>,
    /// Present for chat rows only.
    #[serde(skip_serializing_if = "Option::is_none")]
    loss_on: Option<LossOn>,
}

/// The `shape` key of the `--json` summary: the model that was built, however
/// its sizes were chosen.
#[derive(serde::Serialize, Debug, PartialEq, Eq)]
struct ShapeSummary {
    layers: usize,
    hidden: usize,
    heads: usize,
    mlp_hidden: usize,
    context: usize,
}

impl From<&LlamaSize> for ShapeSummary {
    fn from(size: &LlamaSize) -> Self {
        Self {
            layers: size.layers,
            hidden: size.hidden,
            heads: size.heads,
            mlp_hidden: size.mlp_hidden,
            context: size.context,
        }
    }
}

/// Head size of the model `--params` builds; the attention kernel allows up to
/// 256 and RoPE needs an even one.
const PARAMS_HEAD_SIZE: usize = 64;
/// The smallest and the largest `--params`.
const PARAMS_RANGE: std::ops::RangeInclusive<usize> = 1_000_000..=2_000_000_000;
/// The widths `--params` picks from, in multiples of [`PARAMS_HEAD_SIZE`].
const PARAMS_HIDDEN_RANGE: std::ops::RangeInclusive<usize> = 128..=2048;
/// The width is cbrt(target / this).
// A block holds about 12 x hidden^2 weights, so with this constant the blocks take the target at a
// depth of about hidden / 64 layers; the embedding and the head then pull the real depth a little
// lower.
const PARAMS_WIDTH_DIVISOR: f64 = 0.1875;
/// How far the count of the shape may be from the target, in percent.
const PARAMS_TOLERANCE_PERCENT: usize = 5;
/// The fewest decoder blocks `--params` builds.
const MIN_LAYERS: usize = 2;

/// The four sizes `--params` chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) mlp_hidden: usize,
}

impl Shape {
    /// The model of this shape for a context and a vocabulary.
    pub(crate) fn size(self, context: usize, vocab: usize) -> LlamaSize {
        LlamaSize {
            layers: self.layers,
            hidden: self.hidden,
            heads: self.heads,
            mlp_hidden: self.mlp_hidden,
            context,
            vocab,
        }
    }
}

/// The shape of about `target` weights for `vocab` tokens, within [`PARAMS_TOLERANCE_PERCENT`]
/// percent of it.
///
/// # Errors
/// When no width lands within the tolerance. That happens when the tables of
/// `vocab` tokens alone are above the target, and also when the target sits
/// between two layer counts of the narrowest widths. The message names the
/// nearest count and the smallest count that can be built.
// The count is [`LlamaSize::parameters`], which holds the embedding and the output head (2 x vocab
// x hidden) before any layer; with tied embeddings it is [`LlamaSize::tied_parameters`], which
// holds one table. The widths are the multiples of 64 from 128 to 2048, tried from the
// one nearest to cbrt(target / 0.1875) outwards (the smaller on a tie). At each width the MLP is
// 8/3 of it, rounded to a multiple of 64, and the layer count (at least 2) is the one whose count
// is nearest to `target`, the smaller on a tie. The first width whose count is within the tolerance
// wins.
pub(crate) fn shape_for(
    target: usize,
    vocab: usize,
    tied: bool,
) -> std::result::Result<Shape, String> {
    let unit = PARAMS_HEAD_SIZE as f64;
    let ideal = (target as f64 / PARAMS_WIDTH_DIVISOR).cbrt();
    let shape_at = |hidden: usize, layers: usize| Shape {
        layers,
        hidden,
        heads: hidden / PARAMS_HEAD_SIZE,
        mlp_hidden: ((hidden as f64 * 8.0 / 3.0 / unit).round() as usize) * PARAMS_HEAD_SIZE,
    };
    let count = |shape: Shape| parameter_count(&shape.size(1, vocab), tied);
    let mut widths: Vec<usize> = PARAMS_HIDDEN_RANGE.step_by(PARAMS_HEAD_SIZE).collect();
    widths.sort_by(|a, b| {
        let distance = |w: &usize| (*w as f64 - ideal).abs();
        distance(a).total_cmp(&distance(b)).then_with(|| a.cmp(b))
    });
    let mut nearest: Option<(usize, Shape)> = None;
    for hidden in widths {
        // The count is the tables and the norm (no layers) plus `layers`
        // times the weights of one layer, so the nearest layer count follows
        // from two counts.
        let fixed = count(shape_at(hidden, 0));
        let per_layer = count(shape_at(hidden, 1)) - fixed;
        let below = (target.saturating_sub(fixed) / per_layer).max(MIN_LAYERS);
        let layers = if count(shape_at(hidden, below + 1)).abs_diff(target)
            < count(shape_at(hidden, below)).abs_diff(target)
        {
            below + 1
        } else {
            below
        };
        let shape = shape_at(hidden, layers);
        let gap = count(shape).abs_diff(target);
        if gap * 100 <= target * PARAMS_TOLERANCE_PERCENT {
            return Ok(shape);
        }
        if nearest.is_none_or(|(best, _)| gap < best) {
            nearest = Some((gap, shape));
        }
    }
    let smallest = shape_at(*PARAMS_HIDDEN_RANGE.start(), MIN_LAYERS);
    let nearest = nearest.map_or(smallest, |(_, shape)| shape);
    Err(format!(
        "--params {} cannot be reached with a vocabulary of {} tokens: no shape lands within \
         {PARAMS_TOLERANCE_PERCENT} percent of it. The nearest model has {} parameters ({} layers, \
         hidden {}) and the smallest that can be built has {} ({} layers, hidden {}); a smaller \
         --vocab-size lowers every count",
        with_commas(target),
        with_commas(vocab),
        with_commas(count(nearest)),
        nearest.layers,
        nearest.hidden,
        with_commas(count(smallest)),
        smallest.layers,
        smallest.hidden,
    ))
}

/// Reads a `--params` value: an integer, or a number with a `k`, `m` or `b`
/// suffix in either case (`1.5b`), between 1 million and 2 billion.
pub(crate) fn parse_params(text: &str) -> std::result::Result<usize, String> {
    let not_a_size = || format!("{text:?} is not a size; write 100m, 1.5b or a whole number");
    let (number, scale): (&str, u128) = match text.chars().last() {
        Some('k' | 'K') => (&text[..text.len() - 1], 1_000),
        Some('m' | 'M') => (&text[..text.len() - 1], 1_000_000),
        Some('b' | 'B') => (&text[..text.len() - 1], 1_000_000_000),
        _ => (text, 1),
    };
    let (whole, fraction) = match number.split_once('.') {
        Some(_) if scale == 1 => return Err(not_a_size()),
        Some((whole, fraction)) => (whole, fraction),
        None => (number, ""),
    };
    let digits = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
    if whole.is_empty() || whole.len() > 12 || fraction.len() > 9 {
        return Err(not_a_size());
    }
    if !digits(whole) || !digits(fraction) {
        return Err(not_a_size());
    }
    let whole: u128 = whole.parse().map_err(|_| not_a_size())?;
    let fraction_value: u128 = if fraction.is_empty() {
        0
    } else {
        fraction.parse().map_err(|_| not_a_size())?
    };
    let fraction_scale = 10u128.pow(fraction.len() as u32);
    let value = whole * scale + fraction_value * scale / fraction_scale;
    match usize::try_from(value) {
        Ok(value) if PARAMS_RANGE.contains(&value) => Ok(value),
        _ => Err(format!(
            "--params {text} is outside the range this command builds, between 1m and 2b"
        )),
    }
}

/// `n` with a comma between each group of three digits.
pub(crate) fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// How `--data` is read.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum DataMode {
    /// Chat rows: the first record has `prompt` or `messages`.
    Rows,
    /// Plain text, as on develop: every byte of the file is corpus.
    Text,
    /// Plain text too, but the first record is an object that has neither
    /// key, so the user may have meant something else.
    OtherObject,
}

/// Reads the first element of a JSON array and skips the rest.
struct FirstElement;

impl<'de> serde::de::Visitor<'de> for FirstElement {
    type Value = Option<serde_json::Value>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON array")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let first = seq.next_element::<serde_json::Value>()?;
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(first)
    }
}

/// Rows when `record` is an object with `prompt` or `messages`, else the
/// text mode that fits it.
fn classify(record: &serde_json::Value) -> DataMode {
    match record {
        serde_json::Value::Object(keys)
            if keys.contains_key("prompt") || keys.contains_key("messages") =>
        {
            DataMode::Rows
        }
        serde_json::Value::Object(_) => DataMode::OtherObject,
        _ => DataMode::Text,
    }
}

/// Decides how `path` is read: as chat rows or as text.
///
/// # Errors
///
/// A [`DataFileError::Read`] if the file cannot be opened or read, else a
/// [`DataFileError::Invalid`] for a `.json` file that does not parse and for a
/// `.json` or `.jsonl` file with no record.
fn data_mode(path: &Path) -> std::result::Result<DataMode, DataFileError> {
    // Only a `.json` or `.jsonl` file whose first record is an object with
    // `prompt` or `messages` holds chat rows. A first record that starts with
    // `{` but is no JSON also goes to the row reader, which names the line.
    // Every other file is text, as it is on develop.
    let json = match path.extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("json") => true,
        Some(e) if e.eq_ignore_ascii_case("jsonl") => false,
        _ => return Ok(DataMode::Text),
    };
    let file = File::open(path).map_err(|e| DataFileError::from_io(&e))?;
    let mut reader = BufReader::new(file);
    skip_byte_order_mark(&mut reader).map_err(|e| DataFileError::from_io(&e))?;
    let no_rows = || DataFileError::Invalid("holds no usable examples".to_string());
    if !json {
        let mut line = Vec::new();
        loop {
            line.clear();
            if reader
                .read_until(b'\n', &mut line)
                .map_err(|e| DataFileError::from_io(&e))?
                == 0
            {
                return Err(no_rows());
            }
            let record = line.trim_ascii();
            let Some(first) = record.first() else {
                continue;
            };
            if *first != b'{' {
                return Ok(DataMode::Text);
            }
            return Ok(
                serde_json::from_slice(record).map_or(DataMode::Rows, |value| classify(&value))
            );
        }
    }
    let first_byte = loop {
        let buffer = reader.fill_buf().map_err(|e| DataFileError::from_io(&e))?;
        match buffer.first() {
            Some(byte) if byte.is_ascii_whitespace() => reader.consume(1),
            other => break other.copied(),
        }
    };
    let json_failure = |e: serde_json::Error| DataFileError::from_json(&e, e.to_string());
    let mut parser = serde_json::Deserializer::from_reader(reader);
    let mode = match first_byte {
        Some(b'[') => {
            use serde::Deserializer as _;
            match (&mut parser)
                .deserialize_seq(FirstElement)
                .map_err(json_failure)?
            {
                Some(first) => classify(&first),
                None => return Err(no_rows()),
            }
        }
        Some(b'{') => {
            use serde::Deserialize as _;
            classify(&serde_json::Value::deserialize(&mut parser).map_err(json_failure)?)
        }
        _ => {
            use serde::Deserialize as _;
            serde::de::IgnoredAny::deserialize(&mut parser).map_err(json_failure)?;
            DataMode::Text
        }
    };
    parser.end().map_err(json_failure)?;
    Ok(mode)
}

/// The error `pretrain` exits with when `--data` at `path` failed with `error`.
// A missing file and bad content are invalid input (exit code 2); any other read failure is a
// runtime failure (exit code 1).
fn data_failure(path: &Path, error: DataFileError) -> Box<dyn std::error::Error> {
    match error {
        DataFileError::Read {
            kind: std::io::ErrorKind::NotFound,
            ..
        } => unmet(format!("dataset file {} does not exist", path.display())),
        DataFileError::Read { message, .. } => format!("{}: {message}", path.display()).into(),
        DataFileError::Invalid(message) => unmet(format!("{}: {message}", path.display())),
    }
}

/// The note for a `.json` or `.jsonl` file that starts with an object that
/// is no chat row: it is read as plain text.
fn plain_text_note(path: &Path, mode: DataMode) -> Option<String> {
    (mode == DataMode::OtherObject).then(|| {
        format!(
            "note:   {} starts with an object that has no \"prompt\" or \"messages\"; it is read as plain text",
            path.display()
        )
    })
}

/// How `args.data` is read: the mode that [`run`] decided, else the one the
/// file gives.
fn mode_of(args: &PretrainArgs) -> Result<DataMode> {
    match args.mode {
        Some(mode) => Ok(mode),
        None => data_mode(&args.data).map_err(|e| data_failure(&args.data, e)),
    }
}

/// The vocabulary size `args` asks for with `--data` read in `mode`, or the
/// flag that is out of range.
fn vocab_size(args: &PretrainArgs, mode: DataMode) -> Result<usize> {
    vocab_for(args.tokenizer, args.vocab_size, mode == DataMode::Rows)
}

/// The vocabulary size of `tokenizer` and `size`, for chat `rows` or text.
pub(crate) fn vocab_for(
    tokenizer: TokenizerKind,
    size: Option<usize>,
    rows: bool,
) -> Result<usize> {
    // Chat rows add the two ChatML tokens to the byte-level ones.
    let (floor, what) = if rows {
        (
            BYTE_LEVEL_VOCAB_SIZE + CHATML_TOKEN_COUNT,
            "byte-level and ChatML",
        )
    } else {
        (BYTE_LEVEL_VOCAB_SIZE, "byte-level")
    };
    match (tokenizer, size) {
        (TokenizerKind::Byte, None) => Ok(floor),
        (TokenizerKind::Byte, Some(_)) => Err(unmet("--vocab-size needs --tokenizer bpe")),
        (TokenizerKind::Bpe, size) => match size.unwrap_or(4096) {
            size if size > floor => Ok(size),
            size => Err(unmet(format!(
                "--vocab-size {size} leaves no token to learn; it must be above the {floor} {what} tokens"
            ))),
        },
    }
}

/// The GPU memory that the weights, the gradients and the optimizer moments of `size` take, and no
/// activation, batch or temporary buffer: a run needs at least this much. With `tied` the embedding
/// table is also the output head and is held once.
// Every value has an f32 weight and an f32 gradient (8 bytes) and AdamW's two f32 moments (8
// bytes); Muon keeps one moment (4 bytes) for each block projection, as [`is_muon_param`] selects
// them. `--precision f16-mixed` adds an f16 copy (2 bytes) of each block projection and of the
// output head; a tied table is that head, so the copy is of the table.
pub(crate) fn training_floor_bytes(
    size: &LlamaSize,
    tied: bool,
    optimizer: OptimizerKind,
    precision: Precision,
) -> u64 {
    let head = if tied {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    size.tensor_shapes()
        .iter()
        .filter(|(name, _)| !(tied && name == "lm_head.weight"))
        .map(|(name, shape)| {
            let values = shape.iter().product::<usize>() as u64;
            let projection = is_muon_param(name, shape);
            let moments = if projection && optimizer == OptimizerKind::Muon {
                4
            } else {
                8
            };
            let half_copy = if precision == Precision::F16Mixed && (projection || name == head) {
                2
            } else {
                0
            };
            values * (8 + moments + half_copy)
        })
        .sum()
}

/// Whether `hidden` split into `heads` heads gives a head size that RoPE
/// (even) and the attention kernel (at most 256) accept.
fn check_head_size(hidden: usize, heads: usize) -> Result<()> {
    if !hidden.is_multiple_of(heads) {
        return Err(unmet(format!(
            "--hidden {hidden} is not a multiple of --heads {heads}"
        )));
    }
    let head_size = hidden / heads;
    if !head_size.is_multiple_of(2) || head_size > 256 {
        return Err(unmet(format!(
            "the head size --hidden / --heads is {head_size}; RoPE needs it even and the attention kernel at most 256"
        )));
    }
    Ok(())
}

/// The weights of a model of `size`, the embedding table counted once when
/// it is also the head.
pub(crate) fn parameter_count(size: &LlamaSize, tied: bool) -> usize {
    if tied {
        size.tied_parameters()
    } else {
        size.parameters()
    }
}

/// The model `args` asks for with `--data` read in `mode`, or the flag that is
/// out of range.
fn model_size(args: &PretrainArgs, mode: DataMode) -> Result<LlamaSize> {
    let vocab = vocab_size(args, mode)?;
    shape_of(
        args.params,
        [args.layers, args.hidden, args.heads],
        args.mlp_hidden,
        args.context,
        vocab,
        !args.no_tie_embeddings,
    )
}

/// The model that `--params`, or `--layers`, `--hidden`, `--heads` and
/// `--mlp-hidden`, ask for at `vocab` tokens. `--params` counts the embedding
/// table once when `tied`, that is when it is also the head.
pub(crate) fn shape_of(
    params: Option<usize>,
    [layers, hidden, heads]: [usize; 3],
    mlp_hidden: Option<usize>,
    context: usize,
    vocab: usize,
    tied: bool,
) -> Result<LlamaSize> {
    if let Some(target) = params {
        if context == 0 {
            return Err(unmet("--context must be positive"));
        }
        let shape = shape_for(target, vocab, tied).map_err(unmet)?;
        check_head_size(shape.hidden, shape.heads)?;
        return Ok(shape.size(context, vocab));
    }
    let mlp_hidden = mlp_hidden.unwrap_or(4 * hidden);
    if [layers, hidden, heads, mlp_hidden, context].contains(&0) {
        return Err(unmet(
            "--layers, --hidden, --heads, --mlp-hidden and --context must be positive",
        ));
    }
    check_head_size(hidden, heads)?;
    Ok(LlamaSize {
        layers,
        hidden,
        heads,
        mlp_hidden,
        context,
        vocab,
    })
}

/// Micro-batch, accumulation and checkpointing that the run uses.
#[derive(Debug)]
struct Settings {
    batch_size: usize,
    grad_accum: usize,
    checkpoint_blocks: bool,
    /// The plan behind them; `None` when no memory budget is known.
    summary: Option<PlanSummary>,
}

/// Micro-batch of a run that gives no `--batch-size`.
const DEFAULT_BATCH_SIZE: usize = 8;
/// Accumulation of a run that gives no `--grad-accum`.
const DEFAULT_GRAD_ACCUM: usize = 1;

impl Settings {
    /// The settings the flags and defaults give.
    fn asked(args: &PretrainArgs) -> Self {
        Self {
            batch_size: args.batch_size.unwrap_or(DEFAULT_BATCH_SIZE),
            grad_accum: args.grad_accum.unwrap_or(DEFAULT_GRAD_ACCUM),
            checkpoint_blocks: args.checkpoint_blocks,
            summary: None,
        }
    }
}

/// What the flags and defaults ask for.
fn request_of(args: &PretrainArgs) -> Request {
    let asked = Settings::asked(args);
    Request {
        batch_size: asked.batch_size,
        grad_accum: asked.grad_accum,
        checkpoint_blocks: asked.checkpoint_blocks,
        batch_given: args.batch_size.is_some(),
        accum_given: args.grad_accum.is_some(),
    }
}

/// The estimated and the measured peak, for the line after a run.
fn memory_line(estimated_mib: u64, measured_mib: u64) -> String {
    let difference = if estimated_mib == 0 {
        String::new()
    } else {
        format!(
            " ({:+.1}%)",
            (measured_mib as f64 / estimated_mib as f64 - 1.0) * 100.0
        )
    };
    format!(
        "estimated peak {} MiB, measured {} MiB{difference}; measured counts the GPU buffers Ferrotensor tracks, not the driver context",
        with_commas(estimated_mib as usize),
        with_commas(measured_mib as usize),
    )
}

/// The settings for a known budget: the flags and defaults when they fit,
/// else a plan, or the refusal with exit code 2.
fn plan_settings(
    args: &PretrainArgs,
    size: &LlamaSize,
    seq_len: usize,
    adapter: Option<&AdapterReport>,
    budget: &Budget,
) -> Result<Settings> {
    let setup = Setup {
        size,
        seq_len,
        precision: args.precision,
        optimizer: args.optimizer,
        budget,
        margin: margin_for(adapter),
        tied: !args.no_tie_embeddings,
        head_bytes: crate::plan::head_bytes_on(
            adapter,
            args.head_memory_mib.map_or_else(
                || ferrotensor_trainer::default_head_memory_limit(size.vocab),
                crate::head_memory_bytes,
            ),
        ),
        // A resume keeps the saved run's embeddings, so it is offered no switch.
        params: args.params.filter(|_| !args.resume),
    };
    let request = request_of(args);
    // A zero batch or accumulation is for `train` to refuse, as before; only
    // the floor of the memory is checked here.
    if args.batch_size == Some(0) || args.grad_accum == Some(0) {
        match setup.floor_refusal(&request) {
            Some(message) if args.force => {
                eprintln!("pretrain: {message}; training anyway (--force)")
            }
            Some(message) => return Err(unmet(message)),
            None => {}
        }
        return Ok(Settings::asked(args));
    }
    let plan = match setup.decide(&request) {
        Decision::Run { plan, note } => {
            if let Some(note) = note {
                eprintln!("note: {note}");
            }
            plan
        }
        Decision::Assumed { note, .. } => {
            eprintln!("pretrain: {note}");
            return Ok(Settings::asked(args));
        }
        Decision::Refuse { message } if args.force => {
            eprintln!("pretrain: {message}; training anyway (--force)");
            setup.plan(&request)
        }
        Decision::Refuse { message } => return Err(unmet(message)),
    };
    eprintln!(
        "pretrain: {}",
        settings_line(&setup, &request, &plan, setup.needed_for(&request))
    );
    Ok(Settings {
        batch_size: plan.batch_size,
        grad_accum: plan.grad_accum,
        checkpoint_blocks: plan.checkpoint_blocks,
        summary: Some(PlanSummary::new(&setup, &plan)),
    })
}

/// The `train` run on `--out` from the model in [`INIT_DIR`]: every base
/// weight and the embedding train in f32 on the packed tokens. Every field
/// is named, so a new `train` flag must be decided here.
fn train_args(args: &PretrainArgs, seq_len: usize, settings: &Settings) -> TrainArgs {
    TrainArgs {
        kv_cache: KvCacheArgs::default(),
        model: ModelArgs {
            model: args.out.join(INIT_DIR),
            device: args.device,
            f32_weights: true,
            f16_weights: false,
            q4_weights: false,
            q8_weights: false,
            q4: Q4Args::default(),
        },
        data: DataArgs {
            data: args.out.join("tokens.bin"),
            task: Task::Pretrain,
            seq_len,
            max_samples: None,
            no_chat_template: true,
            loss_mask: (args.mode == Some(DataMode::Rows)).then(|| args.out.join(LOSS_MASK_FILE)),
            dpo_beta: ferrotensor_trainer::dpo::DEFAULT_BETA,
        },
        out: args.out.clone(),
        save_lora: None,
        resume: args
            .resume
            .then(|| args.out.join("trained_weights.safetensors")),
        lr: args.lr,
        warmup_steps: args.warmup_steps,
        epochs: 1,
        max_steps: Some(args.max_steps),
        batch_size: settings.batch_size,
        no_length_buckets: true,
        grad_accum: settings.grad_accum,
        fused: args.fused,
        grad_clip: args.grad_clip,
        weight_decay: args.weight_decay,
        adam_beta2: args.adam_beta2,
        optimizer: args.optimizer,
        muon: args.muon,
        precision: args.precision,
        fuse_override: None,
        flash_override: None,
        lora_rank: 8,
        lora_alpha: 16.0,
        lora_targets: Vec::new(),
        rslora: false,
        lora_plus_ratio: None,
        lora_init: crate::lora_variants::LoraInit::Default,
        train_modules: "full".to_string(),
        log_every: args.log_every,
        save_every: args.save_every,
        eval_data: None,
        hold_out: None,
        eval_every: 0,
        keep_best: false,
        patience: None,
        eval_samples: 64,
        seed: args.seed,
        sample_prompt: None,
        lite: false,
        lite_given: crate::LiteGiven::default(),
        checkpoint_blocks: settings.checkpoint_blocks,
        head_memory_mib: args.head_memory_mib,
        length_bucket: None,
        world_size: 1,
        rank: 0,
        sync_dir: None,
        memory_report: args.memory_report,
        profile: args.profile,
        json: args.json,
        // The builder shares the head only when `init/` holds none.
        shared_head: true,
    }
}

/// The settings for the run, from the memory budget when one is known.
///
/// # Errors
/// An exit-code-2 error when the weights, gradients and optimizer state of
/// `size` do not fit the budget, or when no configuration fits it.
fn check_memory(args: &PretrainArgs, size: &LlamaSize, seq_len: usize) -> Result<Settings> {
    // The decision needs only the shape and the budget, so it runs before
    // `--data` is opened. `size` is the one of a text run: chat rows add the
    // two ChatML tokens, so for them the floor is a little low.
    // The budget is only known with an adapter or a budget flag; without
    // either, `train` reports the missing GPU.
    match crate::plan::known_budget(&args.budget) {
        Some((adapter, budget)) => plan_settings(args, size, seq_len, adapter.as_ref(), &budget),
        None => Ok(Settings::asked(args)),
    }
}

/// Whether the run whose first model is in `init_dir` ties its embeddings;
/// `None` when there is no `config.json` to say.
///
/// # Errors
/// When `config.json` is there and cannot be read or parsed.
fn saved_tie(init_dir: &Path) -> Result<Option<bool>> {
    let path = init_dir.join("config.json");
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read {}: {e}", path.display()).into()),
    };
    let config: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    // A config without the key is untied, as every reader of it takes it.
    Ok(Some(
        config["tie_word_embeddings"].as_bool().unwrap_or(false),
    ))
}

/// Runs `ferrotensor pretrain`: writes the tokenizer, `config.json` and a
/// random model in [`INIT_DIR`] (unless resuming), encodes the corpus,
/// trains, and exports the trained weights as `model.safetensors`.
pub async fn run(mut args: PretrainArgs) -> Result<()> {
    check_adam_beta2(args.adam_beta2)?;
    check_muon(args.optimizer, &args.muon, args.lr)?;
    // A resume keeps the tie of the run it continues, which also decides what
    // `--params` builds.
    if args.resume {
        if let Some(tied) = saved_tie(&args.out.join(INIT_DIR))? {
            if tied == args.no_tie_embeddings {
                eprintln!(
                    "note: --resume keeps the saved run's embeddings, which are {}",
                    if tied { "tied" } else { "not tied" }
                );
            }
            args.no_tie_embeddings = !tied;
        }
    }
    // Everything up to the memory decision comes from the flags alone.
    let flag_size = model_size(&args, DataMode::Text)?;
    let seq_len = args.seq_len.unwrap_or(args.context);
    if !(2..=args.context).contains(&seq_len) {
        return Err(unmet(format!(
            "--seq-len must be between 2 and --context {}",
            args.context
        )));
    }
    let weights_path = args.out.join(MERGED_WEIGHTS_FILE);
    let trained_path = args.out.join("trained_weights.safetensors");
    let init_dir = args.out.join(INIT_DIR);
    if args.resume {
        checkpointing::finish_save(&trained_path)?;
    }
    if args.resume && !trained_path.is_file() {
        return Err(unmet(format!(
            "{} does not exist; --resume continues a run that saved it",
            trained_path.display()
        )));
    }
    if !args.resume && (weights_path.exists() || init_dir.exists()) {
        return Err(unmet(format!(
            "{} already holds a model; pass --resume to continue it, or choose a new --out",
            args.out.display()
        )));
    }
    let settings = check_memory(&args, &flag_size, seq_len)?;
    // Only now is `--data` opened.
    match fs::metadata(&args.data) {
        Ok(meta) if meta.is_file() => {}
        Ok(_) => {
            return Err(unmet(format!("{} is not a file", args.data.display())));
        }
        Err(e) => return Err(data_failure(&args.data, DataFileError::from_io(&e))),
    }
    let mode = mode_of(&args)?;
    args.mode = Some(mode);
    let size = model_size(&args, mode)?;
    if args.params.is_some() {
        eprintln!(
            "{} parameters: {} layers, hidden {}, {} heads, MLP {}",
            with_commas(parameter_count(&size, !args.no_tie_embeddings)),
            size.layers,
            size.hidden,
            size.heads,
            size.mlp_hidden
        );
    }
    if args.loss_on.is_some() && mode != DataMode::Rows {
        return Err(unmet(
            "--loss-on needs rows in --data: a .jsonl file or a .json array whose first record is an object with \"prompt\" or \"messages\"",
        ));
    }
    if let Some(note) = plain_text_note(&args.data, mode) {
        eprintln!("{note}");
    }
    tokenize_corpus(&args, &size)?;

    let summary = train(train_args(&args, seq_len, &settings)).await.map_err(
        |e| -> Box<dyn std::error::Error> {
            // `pretrain` resumes by its own flag, not by the file.
            let resume = || "pretrain --resume with the same flags".to_string();
            let e = match e.downcast::<Interrupted>() {
                Ok(mut interrupted) => {
                    interrupted.resume = resume();
                    return interrupted;
                }
                Err(other) => other,
            };
            match e.downcast::<Preempted>() {
                Ok(mut preempted) => {
                    preempted.resume = resume();
                    preempted
                }
                Err(other) => other,
            }
        },
    )?;
    if let Some(plan) = &settings.summary {
        eprintln!(
            "memory: {}",
            memory_line(plan.estimated_peak_mib, summary.measured_peak_mib)
        );
    }
    let trained = load_lora_checkpoint(&trained_path)?;
    let parameters = trained
        .tensors
        .values()
        .map(|(_, values)| values.len())
        .sum();
    write_hf_weights(trained, &weights_path)?;
    eprintln!(
        "export: {} ({parameters} parameters, Hugging Face Llama layout)",
        weights_path.display()
    );
    if args.json {
        return print_json(&PretrainSummary {
            train: summary,
            parameters,
            vocab_size: size.vocab,
            tokenizer: args.tokenizer,
            optimizer: args.optimizer,
            precision: args.precision,
            shape: ShapeSummary::from(&size),
            plan: settings.summary,
            loss_on: (mode == DataMode::Rows).then(|| args.loss_on.unwrap_or(LossOn::Response)),
        });
    }
    eprintln!("next:");
    eprintln!(
        "  ferrotensor generate --model {} --raw --prompt \"...\"",
        args.out.display()
    );
    Ok(())
}

/// Reads the corpus, writes the tokenizer and the initial model unless
/// resuming (a resume checks the saved tokenizer against the flags instead),
/// and encodes the corpus into `tokens.bin`; chat rows also write
/// `loss_mask.bin`.
fn tokenize_corpus(args: &PretrainArgs, size: &LlamaSize) -> Result<()> {
    if mode_of(args)? == DataMode::Rows {
        return tokenize_rows(args, size);
    }
    let corpus =
        fs::read(&args.data).map_err(|e| data_failure(&args.data, DataFileError::from_io(&e)))?;
    // An editor on Windows may write a byte order mark: it is no text.
    let corpus = corpus.strip_prefix(&BYTE_ORDER_MARK).unwrap_or(&corpus);
    let bpe_text = match args.tokenizer {
        TokenizerKind::Byte => None,
        TokenizerKind::Bpe => Some(std::str::from_utf8(corpus).map_err(|e| {
            unmet(format!(
                "{} is not UTF-8 text (byte {}); --tokenizer bpe needs UTF-8",
                args.data.display(),
                e.valid_up_to()
            ))
        })?),
    };
    if !args.resume {
        let tokenizer = match bpe_text {
            None => byte_level_tokenizer_json(),
            Some(text) => {
                let learned = train_byte_level_bpe(text, size.vocab)
                    .map_err(|e| unmet(format!("--vocab-size {}: {e}", size.vocab)))?;
                eprintln!(
                    "bpe:    {} tokens learned from {}",
                    size.vocab,
                    args.data.display()
                );
                learned
            }
        };
        write_initial_model(args, size, &tokenizer.to_string())?;
    }
    let tokenizer_path = args.out.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)?;
    if tokenizer.vocab.len() != size.vocab {
        return Err(unmet(format!(
            "{} has {} tokens and the flags ask for {}; pass the --tokenizer and --vocab-size of the first run",
            tokenizer_path.display(),
            tokenizer.vocab.len(),
            size.vocab
        )));
    }

    let tokens_path = args.out.join("tokens.bin");
    let token_count = match bpe_text {
        None => {
            let mut file = BufWriter::new(File::create(&tokens_path)?);
            let mut buf = [0u32; 1024];
            for chunk in corpus.chunks(buf.len()) {
                for (dst, &byte) in buf.iter_mut().zip(chunk) {
                    *dst = u32::from(byte) + BYTE_LEVEL_FIRST_BYTE_ID;
                }
                write_u32_le(&mut file, &buf[..chunk.len()])?;
            }
            sync_writer(file)?;
            corpus.len()
        }
        Some(text) => {
            let mut file = BufWriter::new(File::create(&tokens_path)?);
            let count =
                write_line_ids(&mut file, text, |line| tokenizer.encode_continuation(line))?;
            sync_writer(file)?;
            count
        }
    };
    eprintln!(
        "tokens: {token_count} from {} bytes of {} -> {}",
        corpus.len(),
        args.data.display(),
        tokens_path.display()
    );
    Ok(())
}

/// Adds the words of `row` to `corpus`, as the encoder meets them: each turn is the segment
/// `role\ntext` between ChatML tokens, and the line break after each closing token is a segment of
/// its own.
// The ChatML tokens are left out, but the role words and the line breaks are counted, so that the
// merges make them cheap.
fn count_row_words(corpus: &mut BpeCorpus, row: &ChatRow) -> std::result::Result<(), String> {
    let turns = row.turns();
    for (role, text) in &turns {
        corpus.add_segment(&format!("{role}\n{text}"), 1)?;
    }
    corpus.add_segment("\n", turns.len() as u64)
}

/// The chat-rows half of [`tokenize_corpus`]: reads the rows, writes the tokenizer with the ChatML
/// tokens and the initial model unless resuming, and writes the rendered, packed rows to
/// `tokens.bin` and their loss mask to `loss_mask.bin`.
// The file is read a line at a time, twice at most (once to check the rows and learn the BPE
// merges, once to render them), so a `.jsonl` file is never held in memory. A `.json` array is
// different: it is read whole, on both passes. Naming the line of a row that does not encode
// reads the file once more.
fn tokenize_rows(args: &PretrainArgs, size: &LlamaSize) -> Result<()> {
    let json_array = args
        .data
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let read_error = |e: DataFileError| data_failure(&args.data, e);
    if !args.resume {
        let learn = args.tokenizer == TokenizerKind::Bpe;
        let mut corpus = BpeCorpus::default();
        let started = Instant::now();
        let rows = for_each_chat_row(&args.data, json_array, |row| {
            if learn {
                count_row_words(&mut corpus, &row)?;
            }
            Ok(())
        })
        .map_err(read_error)?;
        if rows == 0 {
            return Err(unmet(format!(
                "{} holds no rows; give one {{\"prompt\": ..., \"response\": ...}} or {{\"messages\": [...]}} object per line (.jsonl) or in an array (.json)",
                args.data.display()
            )));
        }
        eprintln!(
            "read:   {rows} rows checked{} in {:.1}s",
            if learn {
                " and their words counted"
            } else {
                ""
            },
            started.elapsed().as_secs_f64()
        );
        let base = if learn {
            let merged = size.vocab - CHATML_TOKEN_COUNT;
            let started = Instant::now();
            let learned = corpus.train(merged).map_err(|e| {
                unmet(format!(
                    "--vocab-size {}, of which the last {CHATML_TOKEN_COUNT} are the ChatML tokens: {e}",
                    size.vocab
                ))
            })?;
            eprintln!(
                "bpe:    {merged} tokens learned from the text of {rows} rows, plus the 2 ChatML tokens, in {:.1}s",
                started.elapsed().as_secs_f64()
            );
            learned
        } else {
            byte_level_tokenizer_json()
        };
        let tokenizer = with_chatml_tokens(base).map_err(unmet)?;
        write_initial_model(args, size, &tokenizer.to_string())?;
    }
    let tokenizer_path = args.out.join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)?;
    if tokenizer.vocab.len() != size.vocab {
        return Err(unmet(format!(
            "{} has {} tokens and the flags ask for {}; pass the --tokenizer and --vocab-size of the first run",
            tokenizer_path.display(),
            tokenizer.vocab.len(),
            size.vocab
        )));
    }
    let loss = args.loss_on.unwrap_or(LossOn::Response);
    let tokens_path = args.out.join("tokens.bin");
    let mask_path = args.out.join(LOSS_MASK_FILE);
    let mut token_file = BufWriter::new(File::create(&tokens_path)?);
    let mut mask_file = BufWriter::new(File::create(&mask_path)?);
    let (mut total, mut supervised) = (0usize, 0usize);
    let started = Instant::now();
    const ROW_BATCH: usize = 512;
    let mut batch: Vec<ChatRow> = Vec::with_capacity(ROW_BATCH);
    // Rows written so far: the place in the file of the first row of `batch`.
    let mut written = 0;
    let mut flush = |batch: &mut Vec<ChatRow>| -> Result<()> {
        let encoded = try_map(batch.iter().enumerate().collect(), |(at, row)| {
            let (mut tokens, mut mask) = (Vec::new(), Vec::new());
            append_chat_row(&tokenizer, row, loss.into(), &mut tokens, &mut mask)
                .map_err(|e| (at, e))?;
            Ok((tokens, mask))
        })
        .map_err(|(at, e)| row_error(&args.data, json_array, written + at, e))?;
        for (tokens, mask) in &encoded {
            write_u32_le(&mut token_file, tokens)?;
            mask_file.write_all(mask)?;
            total += tokens.len();
            supervised += mask.iter().filter(|&&m| m == 1).count();
        }
        written += batch.len();
        batch.clear();
        Ok(())
    };
    // The error of a batch is kept here: the reader would put the line of the
    // last row it gave in front of it.
    let mut failed = None;
    let read = for_each_chat_row(&args.data, json_array, |row| {
        batch.push(row);
        if batch.len() >= ROW_BATCH {
            if let Err(e) = flush(&mut batch) {
                failed = Some(e);
                return Err("stop".to_string());
            }
        }
        Ok(())
    });
    if let Some(e) = failed {
        return Err(e);
    }
    // The rows still held come before whatever stopped the reader.
    flush(&mut batch)?;
    let rows = read.map_err(read_error)?;
    sync_writer(token_file)?;
    sync_writer(mask_file)?;
    if rows == 0 {
        return Err(unmet(format!("{} holds no rows", args.data.display())));
    }
    let loss_name = match loss {
        LossOn::Response => "assistant turns",
        LossOn::All => "all",
    };
    eprintln!(
        "tokens: {total} from {rows} rows of {} -> {}; loss on {supervised} tokens ({loss_name}), mask {}, in {:.1}s",
        args.data.display(),
        tokens_path.display(),
        mask_path.display(),
        started.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// Writes `tokenizer` into `--out` and [`INIT_DIR`], and a random model of
/// `size` with its `config.json` into [`INIT_DIR`], copying the config to
/// `--out`.
fn write_initial_model(args: &PretrainArgs, size: &LlamaSize, tokenizer: &str) -> Result<()> {
    let init_dir = args.out.join(INIT_DIR);
    fs::create_dir_all(&init_dir)
        .map_err(|e| format!("cannot create {}: {e}", init_dir.display()))?;
    for dir in [&args.out, &init_dir] {
        fs::write(dir.join("tokenizer.json"), tokenizer)?;
    }
    let tied = !args.no_tie_embeddings;
    if tied {
        write_random_tied_llama(&init_dir, size, args.seed)?;
    } else {
        write_random_llama(&init_dir, size, args.seed)?;
    }
    fs::copy(init_dir.join("config.json"), args.out.join("config.json"))?;
    eprintln!(
        "init:   {} parameters ({} layers, hidden {}, {} heads, mlp {}, context {}, vocab {}{}), seed {}",
        with_commas(parameter_count(size, tied)),
        size.layers,
        size.hidden,
        size.heads,
        size.mlp_hidden,
        size.context,
        size.vocab,
        if tied { ", tied embeddings" } else { "" },
        args.seed
    );
    Ok(())
}

/// Writes `ids` as packed little-endian `u32` values in 4 KB chunks.
fn write_u32_le(writer: &mut impl std::io::Write, ids: &[u32]) -> std::io::Result<()> {
    let mut buf = [0u8; 4096];
    for chunk in ids.chunks(buf.len() / 4) {
        for (dst, &id) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *dst = id.to_le_bytes();
        }
        writer.write_all(&buf[..chunk.len() * 4])?;
    }
    Ok(())
}

/// The error for the chat row at place `at` (from 0) of the file at `path`,
/// which did not encode. Reads the file again, so that the line or the row is
/// named as for the reader's own errors.
fn row_error(
    path: &Path,
    json_array: bool,
    at: usize,
    message: String,
) -> Box<dyn std::error::Error> {
    let mut place = 0;
    let read = for_each_chat_row(path, json_array, |_| {
        if place == at {
            return Err(message.clone());
        }
        place += 1;
        Ok(())
    });
    match read {
        Err(e) => data_failure(path, e),
        // The file lost the row since it was read.
        Ok(_) => unmet(format!("{}: {message}", path.display())),
    }
}

/// Bytes of text one thread encodes at a time.
const PIECE_BYTES: usize = 16 * 1024;

/// Pieces whose ids are held before they are written.
const PIECE_BATCH: usize = 64;

/// `text` cut into pieces of whole lines, each of [`PIECE_BYTES`] or more but
/// the last.
fn line_pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let from = PIECE_BYTES.min(rest.len()) - 1;
        let end = rest.as_bytes()[from..]
            .iter()
            .position(|&byte| byte == b'\n')
            .map_or(rest.len(), |at| from + at + 1);
        let (piece, tail) = rest.split_at(end);
        rest = tail;
        Some(piece)
    })
}

/// Encodes `text` a line at a time, as the BPE tokenizer learned it, across the
/// cores, and writes the ids to `writer` in the order of the lines. Returns how
/// many there were. Only the ids of a few pieces are held at once.
fn write_line_ids(
    writer: &mut impl std::io::Write,
    text: &str,
    encode: impl Fn(&str) -> std::result::Result<Vec<u32>, String> + Sync,
) -> Result<usize> {
    let mut pieces = line_pieces(text);
    let mut count = 0;
    loop {
        let batch: Vec<&str> = pieces.by_ref().take(PIECE_BATCH).collect();
        if batch.is_empty() {
            return Ok(count);
        }
        let encoded = try_map(batch, |piece| {
            let mut ids = Vec::new();
            for line in piece.split_inclusive('\n') {
                ids.extend(encode(line)?);
            }
            Ok::<_, String>(ids)
        })?;
        for ids in &encoded {
            write_u32_le(writer, ids)?;
            count += ids.len();
        }
    }
}

/// Flushes `writer` and syncs its file to disk.
fn sync_writer(writer: BufWriter<File>) -> std::io::Result<()> {
    writer.into_inner().map_err(|e| e.into_error())?.sync_all()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// [`shape_for`] for a model with a head of its own.
    fn shape_for_params(target: usize, vocab: usize) -> std::result::Result<Shape, String> {
        shape_for(target, vocab, false)
    }
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn precision_names_match_the_flag_and_the_saved_state() {
        assert_eq!(Precision::default(), Precision::F32);
        assert_eq!(Precision::F32.as_str(), "f32");
        assert_eq!(Precision::F16Mixed.as_str(), "f16-mixed");
        for precision in [Precision::F32, Precision::F16Mixed] {
            let value = precision.to_possible_value();
            assert_eq!(
                value.map(|v| v.get_name().to_string()),
                Some(precision.as_str().to_string())
            );
        }
    }

    #[test]
    fn a_resume_must_keep_the_precision() {
        assert!(check_resume_precision("f32", Precision::F32).is_ok());
        assert!(check_resume_precision("f16-mixed", Precision::F16Mixed).is_ok());
        assert!(matches!(
            check_resume_precision("f32", Precision::F16Mixed),
            Err(message) if message.contains("--precision f32")
        ));
        assert!(check_resume_precision("f16-mixed", Precision::F32).is_err());
    }

    #[test]
    fn adam_beta2_must_lie_above_zero_and_below_one() {
        for ok in [0.5, 0.9, 0.95, 0.999, 0.999_999] {
            assert!(check_adam_beta2(ok).is_ok(), "{ok}");
        }
        for bad in [
            0.0,
            1.0,
            -0.1,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(
                matches!(
                    check_adam_beta2(bad),
                    Err(message) if message.to_string().contains("--adam-beta2 must be above 0 and below 1")
                ),
                "{bad}"
            );
        }
        assert_eq!(DEFAULT_ADAM_BETA2, 0.999);
    }

    #[test]
    fn a_learning_rate_of_zero_is_refused_with_muon_only() {
        let none = MuonArgs::default();
        let rate = MuonArgs {
            muon_lr: Some(0.02),
            ..none
        };
        assert!(check_muon(OptimizerKind::Adamw, &none, 0.0).is_ok());
        assert!(check_muon(OptimizerKind::Muon, &none, 3e-4).is_ok());
        assert!(check_muon(OptimizerKind::Muon, &rate, 3e-4).is_ok());
        for bad in [0.0, -3e-4, f32::NAN, f32::INFINITY] {
            assert!(
                check_muon(OptimizerKind::Muon, &none, bad).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn each_muon_setting_needs_muon_and_stays_in_its_range() {
        let none = MuonArgs::default();
        let momentum = |m| MuonArgs {
            muon_momentum: Some(m),
            ..none
        };
        let decay = |d| MuonArgs {
            muon_weight_decay: Some(d),
            ..none
        };
        let plain = MuonArgs {
            no_muon_nesterov: true,
            ..none
        };
        for args in [momentum(0.5), decay(0.1), plain] {
            assert!(check_muon(OptimizerKind::Muon, &args, 3e-4).is_ok());
            assert!(check_muon(OptimizerKind::Adamw, &args, 3e-4).is_err());
        }
        for good in [momentum(0.0), decay(0.0)] {
            assert!(check_muon(OptimizerKind::Muon, &good, 3e-4).is_ok());
        }
        for bad in [1.0, -0.1, 1.5, f32::NAN] {
            assert!(
                check_muon(OptimizerKind::Muon, &momentum(bad), 3e-4).is_err(),
                "{bad}"
            );
        }
        for bad in [-0.1, f32::NAN, f32::INFINITY] {
            assert!(
                check_muon(OptimizerKind::Muon, &decay(bad), 3e-4).is_err(),
                "{bad}"
            );
        }
    }

    /// `shape_for_params` at vocabulary 8192, with the shape and the count worked out by hand.
    // The count is 2 x 8192 x h (embedding and head) + h (final norm) + layers x (4 h^2 + 3 h m + 2
    // h): an untied head, as `LlamaSize` counts it. The hidden size is the multiple of 64 nearest
    // to cbrt(target / 0.1875) and m is 8/3 of it rounded to a multiple of 64.
    #[test]
    fn the_shape_for_each_target_is_the_hand_computed_one() {
        // (target, layers, hidden, heads, mlp_hidden, real count)
        let cases = [
            // cbrt(53.3e6) = 376.5 -> 384; m = 1024; one layer is 1,770,240
            // weights and the two tables with the norm are 6,291,840.
            (10_000_000, 2, 384, 6, 1024, 9_832_320),
            // cbrt(533.3e6) = 811.0 -> 832; m = 2218.7 -> 2240; a layer is
            // 8,361,600 and the tables 13,632,320, so 10 layers.
            (100_000_000, 10, 832, 13, 2240, 97_248_320),
            // cbrt(1.867e9) = 1231.6 -> 1216; m = 3242.7 -> 3264.
            (350_000_000, 19, 1216, 19, 3264, 358_582_592),
            // cbrt(5.333e9) = 1747.0 -> 1728; m = 4608.
            (1_000_000_000, 27, 1728, 27, 4608, 995_865_408),
        ];
        for (target, layers, hidden, heads, mlp_hidden, count) in cases {
            let shape = shape_for_params(target, 8192).expect("a preset is reachable");
            assert_eq!(
                shape,
                Shape {
                    layers,
                    hidden,
                    heads,
                    mlp_hidden
                },
                "target {target}"
            );
            let real = shape.size(256, 8192).parameters();
            assert_eq!(real, count, "target {target}");
            assert!(real.abs_diff(target) * 20 <= target, "target {target}");
        }
    }

    /// The parameter count of a model, written out from the architecture and not taken from
    /// `LlamaSize`: the embedding table (vocab x hidden), per layer the four attention projections
    /// (4 h^2), the three MLP projections (3 h m) and the two norm scales (2 h), the final norm
    /// (h), and the output head (vocab x hidden).
    // The head is its own matrix: the model builder writes `lm_head.weight` and
    // `tie_word_embeddings` is false.
    fn architecture_count(shape: Shape, vocab: usize) -> usize {
        let (h, m, layers) = (shape.hidden, shape.mlp_hidden, shape.layers);
        let embedding = vocab * h;
        let per_layer = 4 * h * h + 3 * h * m + 2 * h;
        let head = vocab * h;
        embedding + layers * per_layer + h + head
    }

    /// The fewest weights any shape of `--params` can have at `vocab`: two
    /// layers at the narrowest width, 128, with an MLP of 320.
    fn smallest_count(vocab: usize) -> usize {
        architecture_count(
            Shape {
                layers: 2,
                hidden: 128,
                heads: 2,
                mlp_hidden: 320,
            },
            vocab,
        )
    }

    fn within_five_percent(count: usize, target: usize) -> bool {
        count.abs_diff(target) * 20 <= target
    }

    /// Whether any width from 128 to 2048 (multiples of 64, MLP 8/3 of the
    /// width rounded to 64) and any layer count from 2 up has a count within
    /// 5 percent of `target`: a search over every shape, with no rule.
    fn some_shape_is_within_five_percent(target: usize, vocab: usize) -> bool {
        (128..=2048).step_by(64).any(|hidden| {
            let mlp_hidden = ((hidden as f64 * 8.0 / 3.0 / 64.0).round() as usize) * 64;
            (2..)
                .map(|layers| {
                    architecture_count(
                        Shape {
                            layers,
                            hidden,
                            heads: hidden / 64,
                            mlp_hidden,
                        },
                        vocab,
                    )
                })
                .take_while(|&count| count <= target * 2)
                .any(|count| within_five_percent(count, target))
        })
    }

    #[test]
    fn the_architecture_count_agrees_with_the_model_builder() {
        let shape = Shape {
            layers: 10,
            hidden: 832,
            heads: 13,
            mlp_hidden: 2240,
        };
        assert_eq!(architecture_count(shape, 8192), 97_248_320);
        assert_eq!(shape.size(256, 8192).parameters(), 97_248_320);
        assert_eq!(smallest_count(32_000), 8_569_472);
    }

    /// Every preset at every vocabulary the docs and the tests use: the solved
    /// shape has the target's count within 5 percent, or the solver refuses
    /// because a search over every width and depth finds none.
    #[test]
    fn every_preset_at_every_vocabulary_is_within_five_percent_or_refused() {
        for preset in ["10m", "100m", "350m", "1b", "2b"] {
            let target = parse_params(preset).expect("a preset parses");
            for vocab in [259, 2048, 8192, 32_000] {
                match shape_for_params(target, vocab) {
                    Ok(shape) => {
                        let count = architecture_count(shape, vocab);
                        assert!(
                            within_five_percent(count, target),
                            "{preset} at vocabulary {vocab}: {shape:?} has {count} parameters"
                        );
                    }
                    Err(_) => assert!(
                        !some_shape_is_within_five_percent(target, vocab),
                        "{preset} at vocabulary {vocab} was refused, but a shape fits"
                    ),
                }
            }
        }
    }

    #[test]
    fn small_and_odd_targets_are_within_five_percent_or_refused_at_every_vocabulary() {
        for target in [
            1_000_000,
            1_500_000,
            3_000_000,
            6_000_000,
            25_000_000,
            50_000_000,
            135_000_000,
            700_000_000,
            1_500_000_000,
        ] {
            for vocab in [259, 2048, 8192, 32_000] {
                match shape_for_params(target, vocab) {
                    Ok(shape) => {
                        let count = architecture_count(shape, vocab);
                        assert!(
                            within_five_percent(count, target),
                            "{target} at vocabulary {vocab}: {shape:?} has {count} parameters"
                        );
                    }
                    Err(_) => assert!(
                        !some_shape_is_within_five_percent(target, vocab),
                        "{target} at vocabulary {vocab} was refused, but a shape fits"
                    ),
                }
            }
        }
    }

    /// The reviewer's first case.
    // At vocabulary 32,000 the embedding and the head alone are 8,192,000 weights at the narrowest
    // width, so one million cannot be reached: the smallest model has 8,569,472 (2 layers, hidden
    // 128, MLP 320: 2 x 32,000 x 128 + 128 + 2 x 188,672).
    #[test]
    fn a_target_below_the_embedding_is_refused_with_the_smallest_count() {
        let message =
            shape_for_params(1_000_000, 32_000).expect_err("1m cannot hold a 32,000 vocabulary");
        assert!(message.contains("8,569,472"), "{message}");
        assert!(message.contains("--vocab-size"), "{message}");
    }

    /// The reviewer's second case, `--params 10m` at vocabulary 32,000: the
    /// tables are 8,192,128 weights, a layer at hidden 128 (MLP 320) is
    /// 4 x 16,384 + 3 x 128 x 320 + 256 = 188,672, and 10 layers give
    /// 10,078,848 (0.8 percent over; 9 layers would be 1.1 percent under).
    #[test]
    fn ten_million_at_a_32000_vocabulary_is_the_narrow_deep_model() {
        let shape = shape_for_params(10_000_000, 32_000).expect("10m is reachable at 32,000");
        assert_eq!(
            shape,
            Shape {
                layers: 10,
                hidden: 128,
                heads: 2,
                mlp_hidden: 320
            }
        );
        assert_eq!(architecture_count(shape, 32_000), 10_078_848);
    }

    #[test]
    fn the_largest_target_keeps_the_hidden_size_at_2048() {
        // cbrt(2e9 / 0.1875) = 2200 clamps to 2048; m = 5440; 39 layers.
        let shape = shape_for_params(2_000_000_000, 8192).expect("2b is reachable");
        assert_eq!(
            shape,
            Shape {
                layers: 39,
                hidden: 2048,
                heads: 32,
                mlp_hidden: 5440
            }
        );
        assert_eq!(shape.size(512, 8192).parameters(), 1_991_538_688);
    }

    #[test]
    fn every_picked_shape_passes_the_size_rules_of_pretrain() {
        for target in [1_000_000, 3_000_000, 25_000_000, 135_000_000, 700_000_000] {
            for vocab in [259, 4096, 32_000] {
                // A target below the tables of a large vocabulary is refused.
                let Ok(shape) = shape_for_params(target, vocab) else {
                    assert!(
                        !some_shape_is_within_five_percent(target, vocab),
                        "{target} {vocab}"
                    );
                    continue;
                };
                assert!(shape.layers >= 2, "{target} {vocab}");
                assert!((128..=2048).contains(&shape.hidden), "{target} {vocab}");
                assert_eq!(shape.hidden % 64, 0);
                assert_eq!(shape.heads * 64, shape.hidden);
                assert_eq!(shape.mlp_hidden % 64, 0);
                assert!(check_head_size(shape.hidden, shape.heads).is_ok());
            }
        }
    }

    #[test]
    fn the_size_parser_takes_suffixes_in_any_case_and_plain_integers() {
        assert_eq!(parse_params("100m"), Ok(100_000_000));
        assert_eq!(parse_params("100M"), Ok(100_000_000));
        assert_eq!(parse_params("1B"), Ok(1_000_000_000));
        assert_eq!(parse_params("350M"), Ok(350_000_000));
        assert_eq!(parse_params("1.5b"), Ok(1_500_000_000));
        assert_eq!(parse_params("2500k"), Ok(2_500_000));
        assert_eq!(parse_params("250000000"), Ok(250_000_000));
        assert_eq!(parse_params("2b"), Ok(2_000_000_000));
        assert_eq!(parse_params("1m"), Ok(1_000_000));
    }

    #[test]
    fn the_size_parser_refuses_text_zero_and_sizes_out_of_range() {
        for bad in [
            "abc", "", "m", "0", "0m", "3b", "999k", "2.1b", "-5m", "1.5", "1e9", "1..5m", "100mb",
        ] {
            assert!(parse_params(bad).is_err(), "{bad:?} must be refused");
        }
        assert!(matches!(
            parse_params("3b"),
            Err(message) if message.contains("between 1m and 2b")
        ));
    }

    #[test]
    fn the_count_with_commas_groups_digits_in_threes() {
        assert_eq!(with_commas(0), "0");
        assert_eq!(with_commas(999), "999");
        assert_eq!(with_commas(1_000), "1,000");
        assert_eq!(with_commas(97_248_320), "97,248,320");
    }

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: PretrainArgs,
    }

    fn parse(flags: &[&str]) -> PretrainArgs {
        use clap::Parser as _;
        Cli::try_parse_from(std::iter::once("pretrain").chain(flags.iter().copied()))
            .expect("valid flags")
            .args
    }

    /// A fresh directory holding `data` as `name`, and the flags that train
    /// into `out/` there.
    fn workdir(tag: &str, name: &str, data: &str) -> (PathBuf, Vec<String>) {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-pretrain-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create dir");
        fs::write(dir.join(name), data).expect("write data");
        let flags = vec![
            "--data".to_string(),
            dir.join(name).display().to_string(),
            "--out".to_string(),
            dir.join("out").display().to_string(),
        ];
        (dir, flags)
    }

    fn run_tokenize(flags: &[String], extra: &[&str]) -> (PretrainArgs, LlamaSize) {
        let all: Vec<&str> = flags
            .iter()
            .map(String::as_str)
            .chain(extra.iter().copied())
            .collect();
        let args = parse(&all);
        let size = model_size(&args, mode_of(&args).expect("mode")).expect("size");
        tokenize_corpus(&args, &size).expect("tokenize");
        (args, size)
    }

    fn read_ids(path: &Path) -> Vec<u32> {
        let bytes = fs::read(path).expect("read tokens");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    }

    const TWO_ROWS: &str = "{\"prompt\": \"hi\", \"response\": \"yo\"}\n\
                            {\"prompt\": \"a\", \"response\": \"b\"}\n";

    #[test]
    fn byte_rows_write_both_chatml_ids_and_the_masked_stream() {
        let (dir, flags) = workdir("byte-rows", "rows.jsonl", TWO_ROWS);
        let (args, size) = run_tokenize(&flags, &[]);
        assert_eq!(size.vocab, 261);
        let tokenizer = Tokenizer::from_file(args.out.join("tokenizer.json")).expect("load");
        assert_eq!(tokenizer.vocab.len(), 261);
        assert_eq!(tokenizer.vocab["<|im_start|>"], 259);
        assert_eq!(tokenizer.vocab["<|im_end|>"], 260);
        assert_eq!(
            fs::read(args.out.join("tokenizer.json")).expect("tokenizer"),
            fs::read(args.out.join(INIT_DIR).join("tokenizer.json")).expect("init tokenizer"),
        );
        let config: serde_json::Value =
            serde_json::from_slice(&fs::read(args.out.join("config.json")).expect("config"))
                .expect("json");
        assert_eq!(config["vocab_size"], 261);
        // Hand-worked in `the_chat_stream_masks_the_response_and_the_closing_token`:
        // 21 prompt tokens and "yo" + closing for the first row, 20 and "b" +
        // closing for the second, one after the other.
        let tokens = read_ids(&args.out.join("tokens.bin"));
        assert_eq!(tokens.len(), 46);
        assert_eq!(&tokens[..2], &[259, 120]);
        assert_eq!(&tokens[21..25], &[124, 114, 260, 259]);
        assert_eq!(&tokens[44..], &[101, 260]);
        let mask = fs::read(args.out.join("loss_mask.bin")).expect("mask");
        let expected: Vec<u8> = [vec![0; 21], vec![1; 3], vec![0; 20], vec![1; 2]].concat();
        assert_eq!(mask, expected);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn loss_on_all_writes_a_mask_of_ones_and_the_same_tokens() {
        let (dir, flags) = workdir("loss-all", "rows.jsonl", TWO_ROWS);
        let (args, _) = run_tokenize(&flags, &["--loss-on", "all"]);
        assert_eq!(
            fs::read(args.out.join("loss_mask.bin")).expect("mask"),
            vec![1u8; 46]
        );
        assert_eq!(read_ids(&args.out.join("tokens.bin")).len(), 46);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_json_array_of_rows_gives_the_same_stream_as_jsonl() {
        let array = "[{\"prompt\": \"hi\", \"response\": \"yo\"}, {\"prompt\": \"a\", \"response\": \"b\"}]";
        let (dir, flags) = workdir("array-rows", "rows.json", array);
        let (args, _) = run_tokenize(&flags, &[]);
        let tokens = read_ids(&args.out.join("tokens.bin"));
        assert_eq!(&tokens[21..25], &[124, 114, 260, 259]);
        assert_eq!(tokens.len(), 46);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn bpe_learns_from_the_row_texts_and_adds_the_markers_last() {
        let sentences = [
            "good morning to you all",
            "the weather is nice today",
            "i like green tea",
            "what time is it now",
            "see you tomorrow morning",
            "this is a small test",
            "tell me about the sea",
            "where is the nearest shop",
            "thank you very much",
            "have a nice weekend",
            "the dog is on the mat",
            "i am learning to cook",
        ];
        let rows: String = sentences
            .iter()
            .map(|t| format!("{{\"prompt\": \"{t}\", \"response\": \"ok, {t}\"}}\n"))
            .collect();
        let (dir, flags) = workdir("bpe-rows", "rows.jsonl", &rows);
        let (args, size) = run_tokenize(&flags, &["--tokenizer", "bpe", "--vocab-size", "300"]);
        assert_eq!(size.vocab, 300);
        let tokenizer = Tokenizer::from_file(args.out.join("tokenizer.json")).expect("load");
        assert_eq!(tokenizer.vocab.len(), 300);
        assert_eq!(tokenizer.vocab["<|im_start|>"], 298);
        assert_eq!(tokenizer.vocab["<|im_end|>"], 299);
        // 300 - 2 markers - 259 byte-level tokens: 39 merges, none made of the markers.
        let json: serde_json::Value =
            serde_json::from_slice(&fs::read(args.out.join("tokenizer.json")).expect("file"))
                .expect("json");
        assert_eq!(json["model"]["merges"].as_array().map(Vec::len), Some(39));
        // The marker characters '<' and '|' are byte tokens, but no merge holds them.
        for merge in json["model"]["merges"].as_array().expect("merges") {
            let merge = merge.as_str().expect("a merge is a string");
            assert!(!merge.contains(['<', '|']), "{merge}");
        }
        // The first row is what `finetune` renders, token for token.
        let tokens = read_ids(&args.out.join("tokens.bin"));
        let prompt = tokenizer.encode_chat(None, sentences[0]).expect("prompt");
        let mut response = tokenizer
            .encode_continuation(&format!("ok, {}", sentences[0]))
            .expect("response");
        response.push(299);
        let first = [prompt.clone(), response.clone()].concat();
        assert_eq!(&tokens[..first.len()], &first[..]);
        let mask = fs::read(args.out.join("loss_mask.bin")).expect("mask");
        assert_eq!(mask.len(), tokens.len());
        assert!(mask[..prompt.len()].iter().all(|&m| m == 0));
        assert!(mask[prompt.len()..first.len()].iter().all(|&m| m == 1));
        fs::remove_dir_all(&dir).expect("clean up");
    }

    fn sentence_rows(repeat: usize) -> (Vec<&'static str>, String) {
        let sentences = vec![
            "good morning to you all",
            "the weather is nice today",
            "i like green tea",
            "what time is it now",
            "see you tomorrow morning",
            "this is a small test",
            "tell me about the sea",
            "where is the nearest shop",
            "thank you very much",
            "have a nice weekend",
            "the dog is on the mat",
            "i am learning to cook",
        ];
        let rows = (0..repeat)
            .flat_map(|_| sentences.iter())
            .map(|t| format!("{{\"prompt\": \"{t}\", \"response\": \"ok, {t}\"}}\n"))
            .collect();
        (sentences, rows)
    }

    #[test]
    fn the_bpe_merges_come_from_the_rendered_text_with_the_roles_and_no_markers() {
        let (sentences, rows) = sentence_rows(1);
        let (dir, flags) = workdir("bpe-text", "rows.jsonl", &rows);
        let (args, _) = run_tokenize(&flags, &["--tokenizer", "bpe", "--vocab-size", "300"]);
        let learned: serde_json::Value =
            serde_json::from_slice(&fs::read(args.out.join("tokenizer.json")).expect("file"))
                .expect("json");
        // The rendered text of the rows with both markers cut out: the role
        // word and the line break after it stay.
        let text: String = sentences
            .iter()
            .map(|t| format!("user\n{t}\nassistant\nok, {t}\n"))
            .collect();
        let by_hand =
            with_chatml_tokens(train_byte_level_bpe(&text, 298).expect("train")).expect("markers");
        assert_eq!(learned, by_hand);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn the_role_words_are_single_tokens_once_the_rows_repeat_them() {
        let (_, rows) = sentence_rows(200);
        let (dir, flags) = workdir("bpe-roles", "rows.jsonl", &rows);
        let (args, _) = run_tokenize(&flags, &["--tokenizer", "bpe", "--vocab-size", "385"]);
        let tokenizer = Tokenizer::from_file(args.out.join("tokenizer.json")).expect("load");
        for word in ["user", "assistant", "\n"] {
            let ids = tokenizer.encode_continuation(word).expect("encode");
            assert_eq!(ids.len(), 1, "{word:?} is {ids:?}");
        }
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn conversation_rows_stream_with_the_loss_on_the_assistant_turns() {
        let rows = "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}, \
                    {\"role\": \"assistant\", \"content\": \"yo\"}, \
                    {\"role\": \"user\", \"content\": \"a\"}, \
                    {\"role\": \"assistant\", \"content\": \"b\"}]}\n";
        let (dir, flags) = workdir("messages", "train.messages.jsonl", rows);
        let (args, _) = run_tokenize(&flags, &[]);
        // Hand-worked in
        // `a_conversation_is_rendered_as_chat_renders_it_and_masks_the_assistant_turns`.
        let tokens = read_ids(&args.out.join("tokens.bin"));
        assert_eq!(tokens.len(), 48);
        assert_eq!(&tokens[21..25], &[124, 114, 260, 13]);
        let mask = fs::read(args.out.join("loss_mask.bin")).expect("mask");
        let expected: Vec<u8> = [
            vec![0; 10],
            vec![0; 11],
            vec![1; 3],
            vec![0; 1],
            vec![0; 9],
            vec![0; 11],
            vec![1; 2],
            vec![0; 1],
        ]
        .concat();
        assert_eq!(mask, expected);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_text_corpus_is_encoded_as_before_and_writes_no_mask() {
        let (dir, flags) = workdir("text", "corpus.txt", "hi\nyo\n");
        let (args, size) = run_tokenize(&flags, &[]);
        assert_eq!(size.vocab, 259);
        assert_eq!(
            read_ids(&args.out.join("tokens.bin")),
            [107, 108, 13, 124, 114, 13]
        );
        assert!(!args.out.join("loss_mask.bin").exists());
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_resume_of_a_chat_run_keeps_the_tokenizer_and_rewrites_the_stream() {
        let (dir, flags) = workdir("resume-rows", "rows.jsonl", TWO_ROWS);
        let (args, _) = run_tokenize(&flags, &[]);
        let before = fs::read(args.out.join("tokenizer.json")).expect("tokenizer");
        let (args, _) = run_tokenize(&flags, &["--resume"]);
        assert_eq!(
            fs::read(args.out.join("tokenizer.json")).expect("tokenizer"),
            before
        );
        assert_eq!(read_ids(&args.out.join("tokens.bin")).len(), 46);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    /// The 1b preset shape at vocabulary 8192: 27 layers, hidden 1728, MLP
    /// 4608, 995,865,408 parameters (counted by hand in the shape test above).
    fn one_billion() -> LlamaSize {
        Shape {
            layers: 27,
            hidden: 1728,
            heads: 27,
            mlp_hidden: 4608,
        }
        .size(512, 8192)
    }

    fn in_mib(bytes: u64) -> u64 {
        bytes.div_ceil(1024 * 1024)
    }

    /// Four f32 copies of every weight: the weight, its gradient and the two AdamW moments, 16
    /// bytes each.
    // 995,865,408 x 16 = 15,933,846,528 bytes, which is 15,195.7 MiB and rounds up to 15,196 MiB.
    #[test]
    fn the_floor_of_the_1b_shape_is_four_f32_copies() {
        let bytes =
            training_floor_bytes(&one_billion(), false, OptimizerKind::Adamw, Precision::F32);
        assert_eq!(bytes, 15_933_846_528);
        assert_eq!(in_mib(bytes), 15_196);
    }

    /// `--precision f16-mixed` keeps an f16 copy (2 bytes) of every block
    /// projection and of the output head, and none of the embedding or the
    /// norms: 27 x (4 x 1728^2 + 3 x 1728 x 4608) = 967,458,816 block weights
    /// plus 8192 x 1728 = 14,155,776 head weights, 981,614,592 in all, so
    /// 1,963,229,184 bytes on top of the f32 floor: 17,897,075,712 bytes,
    /// 17,068.0 MiB, rounded up to 17,068.
    #[test]
    fn f16_mixed_adds_two_bytes_for_every_projection_and_the_head() {
        let bytes = training_floor_bytes(
            &one_billion(),
            false,
            OptimizerKind::Adamw,
            Precision::F16Mixed,
        );
        assert_eq!(bytes, 15_933_846_528 + 1_963_229_184);
        assert_eq!(in_mib(bytes), 17_068);
    }

    /// Muon keeps one momentum buffer for each of the 967,458,816 block
    /// projection weights (12 bytes each with the weight and the gradient)
    /// and AdamW's two for the other 28,406,592 (16 bytes each):
    /// 11,609,505,792 + 454,505,472 = 12,064,011,264 bytes, 11,505.1 MiB.
    #[test]
    fn muon_needs_one_moment_less_on_the_projections() {
        let bytes =
            training_floor_bytes(&one_billion(), false, OptimizerKind::Muon, Precision::F32);
        assert_eq!(bytes, 12_064_011_264);
        assert_eq!(in_mib(bytes), 11_506);
    }

    /// The tied 1b shape is 28 layers, 1,017,544,896 parameters. f32 AdamW:
    /// 16 bytes each, 16,280,718,336 (15,526.5 MiB). Its block projections
    /// are 28 x (4 x 1728^2 + 3 x 1728 x 4608) = 1,003,290,624, and the
    /// table that is also the head 8192 x 1728 = 14,155,776. f16-mixed adds 2
    /// bytes to both, 2,034,892,800, giving 18,315,611,136 (17,467.1 MiB).
    /// Muon takes 4 bytes off each projection, 4,013,162,496, giving
    /// 12,267,555,840 (11,699.2 MiB).
    #[test]
    fn a_tied_table_is_counted_once_and_copied_once_in_f16() {
        let size = model_size(&parse(&params_flags("1b", &[])), DataMode::Text).expect("shape");
        assert_eq!(parameter_count(&size, true), 1_017_544_896);
        for (optimizer, precision, bytes, mib) in [
            (OptimizerKind::Adamw, Precision::F32, 16_280_718_336, 15_527),
            (
                OptimizerKind::Adamw,
                Precision::F16Mixed,
                18_315_611_136,
                17_468,
            ),
            (OptimizerKind::Muon, Precision::F32, 12_267_555_840, 11_700),
        ] {
            let floor = training_floor_bytes(&size, true, optimizer, precision);
            assert_eq!((floor, in_mib(floor)), (bytes, mib));
        }
    }

    fn user_budget(mib: u64) -> crate::plan::Budget {
        crate::plan::Budget {
            mib,
            source: crate::plan::BudgetSource::User,
            reason: "set with --memory-mib".to_string(),
        }
    }

    #[test]
    fn memory_report_and_profile_reach_the_train_run() {
        let diagnostics = |extra: &[&str]| {
            let flags = params_flags("100m", extra);
            let settings = settings_for(&flags, &user_budget(24_000)).expect("fits");
            let run = train_args(&parse(&flags), 512, &settings);
            (run.memory_report, run.profile)
        };
        assert_eq!(diagnostics(&[]), (None, false));
        assert_eq!(diagnostics(&["--memory-report"]), (Some(3), false));
        assert_eq!(
            diagnostics(&["--memory-report=2", "--profile"]),
            (Some(2), true)
        );
    }

    /// Flags for a `--params` model with a BPE vocabulary of 8,192 tokens.
    fn params_flags<'a>(params: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
        let mut flags = vec![
            "--data",
            "x",
            "--out",
            "o",
            "--params",
            params,
            "--tokenizer",
            "bpe",
            "--vocab-size",
            "8192",
            "--context",
            "512",
        ];
        flags.extend_from_slice(extra);
        flags
    }

    fn settings_for(flags: &[&str], budget: &crate::plan::Budget) -> Result<Settings> {
        let args = parse(flags);
        let size = model_size(&args, DataMode::Text).expect("shape");
        plan_settings(&args, &size, 512, None, budget)
    }

    /// The trainer lowers `--head-memory-mib` to two of the largest buffers
    /// the device binds, and the planner counts the lowered bound.
    #[test]
    fn the_planner_counts_the_head_bound_the_device_binds() {
        let adapter = AdapterReport {
            name: "test".into(),
            vendor: "0x10de".into(),
            device_type: "DiscreteGpu".into(),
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
        };
        let peak = |head_memory_mib: &str| {
            let mut flags = params_flags("350m", &["--head-memory-mib", head_memory_mib]);
            // At 32,768 classes two bindings, 256 MiB, hold 1,024 of the
            // 4,096 rows of a micro-batch.
            let vocab = flags.iter().position(|&f| f == "8192").expect("vocab");
            flags[vocab] = "32768";
            let args = parse(&flags);
            let size = model_size(&args, DataMode::Text).expect("shape");
            let budget = user_budget(24_000);
            let settings =
                plan_settings(&args, &size, 512, Some(&adapter), &budget).expect("it fits");
            settings.summary.expect("a plan").estimated_peak_mib
        };
        assert!(peak("128") < peak("256"), "the estimate counts the bound");
        assert_eq!(peak("4096"), peak("256"));
    }

    /// Without --head-memory-mib the planner counts the trainer's default,
    /// which holds 256 rows of a large vocabulary, more than 128 MiB do.
    #[test]
    fn the_planner_counts_256_rows_of_a_large_vocabulary_by_default() {
        let peak = |bound: &[&'static str]| {
            let mut flags = params_flags("350m", bound);
            let vocab = flags.iter().position(|&f| f == "8192").expect("vocab");
            flags[vocab] = "151936";
            let args = parse(&flags);
            let size = model_size(&args, DataMode::Text).expect("shape");
            let budget = user_budget(24_000);
            let settings = plan_settings(&args, &size, 512, None, &budget).expect("it fits");
            settings.summary.expect("a plan").estimated_peak_mib
        };
        assert!(peak(&[]) > peak(&["--head-memory-mib", "128"]));
    }

    /// Tied, the default, `--params` picks one block more at 1b and at 2b than
    /// with a head of its own. 1b: 28 x (4 x 1728^2 + 3 x 1728 x 4608 + 2 x
    /// 1728) + 8192 x 1728 + 1728. 2b: 40 x (4 x 2048^2 + 3 x 2048 x 5440 + 2 x
    /// 2048) + 8192 x 2048 + 2048.
    #[test]
    fn a_params_size_counts_the_tied_table_once() {
        for (params, layers, parameters) in [("1b", 28, 1_017_544_896), ("2b", 40, 2_024_966_144)] {
            let tied = parse(&params_flags(params, &[]));
            let size = model_size(&tied, DataMode::Text).expect("shape");
            assert_eq!(size.layers, layers, "{params}");
            assert_eq!(parameter_count(&size, true), parameters, "{params}");
            let untied = parse(&params_flags(params, &["--no-tie-embeddings"]));
            let size = model_size(&untied, DataMode::Text).expect("shape");
            assert_eq!(size.layers, layers - 1, "{params}");
        }
    }

    /// The 2b shape at vocabulary 8192 has 1,991,538,688 parameters: 31,864,619,008
    /// bytes, 30,388.5 MiB, against a budget of 24,000.
    #[test]
    fn a_floor_over_the_budget_is_refused_with_the_need_the_budget_its_source_and_a_shape() {
        let flags = params_flags("2b", &["--no-tie-embeddings"]);
        let error = settings_for(&flags, &user_budget(24_000))
            .expect_err("30,389 MiB does not fit 24,000 MiB")
            .to_string();
        for part in [
            "1,991,538,688 parameters",
            "30,389 MiB",
            "24,000 MiB",
            "set with --memory-mib",
            "the largest shape that fits is --params 1b",
            "--force",
        ] {
            assert!(error.contains(part), "{part:?} missing from: {error}");
        }
    }

    #[test]
    fn a_floor_over_the_budget_and_a_zero_batch_still_refuse_the_floor_first() {
        let error = settings_for(
            &params_flags("2b", &["--no-tie-embeddings", "--batch-size", "0"]),
            &user_budget(24_000),
        )
        .expect_err("the floor does not fit")
        .to_string();
        assert!(error.contains("30,389 MiB"), "{error}");
    }

    #[test]
    fn a_floor_under_the_budget_passes_and_force_passes_a_refusal() {
        let untied = params_flags("1b", &["--no-tie-embeddings"]);
        let fits = settings_for(&untied, &user_budget(24_000)).expect("fits");
        // No adapter here, so the wider margin of an unmeasured backend: the
        // run fits with checkpointing and the whole batch.
        assert_eq!(
            (fits.batch_size, fits.grad_accum, fits.checkpoint_blocks),
            (8, 1, true)
        );
        let flags = params_flags("2b", &["--no-tie-embeddings", "--force"]);
        let forced = settings_for(&flags, &user_budget(24_000)).expect("--force goes on");
        assert_eq!(
            (
                forced.batch_size,
                forced.grad_accum,
                forced.checkpoint_blocks
            ),
            (1, 8, true)
        );
    }

    fn budget_of(mib: u64, source: crate::plan::BudgetSource) -> crate::plan::Budget {
        crate::plan::Budget {
            mib,
            source,
            reason: "assumed, not measured: wgpu does not report the memory of a discrete GPU; \
                     pass --vram-mib or --memory-mib"
                .to_string(),
        }
    }

    /// The 350m shape at vocabulary 8192, tied, is 19 layers of 1216 (MLP 3264):
    /// 19 x (4 x 1216^2 + 3 x 1216 x 3264 + 2 x 1216) + 8192 x 1216 + 1216 =
    /// 348,621,120 parameters, 16 bytes each, 5,577,937,920 bytes, 5,319.5 MiB.
    /// That is over the assumed 4,096 MiB of a discrete GPU whose memory wgpu
    /// does not report.
    #[test]
    fn an_assumed_budget_never_refuses_the_floor() {
        let budget = budget_of(4096, crate::plan::BudgetSource::Assumed);
        assert!(settings_for(&params_flags("350m", &[]), &budget).is_ok());
    }

    /// A guess about the memory never changes a run: the settings stay as
    /// asked and the JSON gets no plan keys.
    #[test]
    fn an_assumed_budget_keeps_the_asked_settings_and_leaves_the_plan_keys_out() {
        let budget = budget_of(4096, crate::plan::BudgetSource::Assumed);
        for flags in [
            vec![
                "--data",
                "x",
                "--out",
                "o",
                "--params",
                "1b",
                "--context",
                "512",
            ],
            vec![
                "--data",
                "x",
                "--out",
                "o",
                "--params",
                "1b",
                "--context",
                "512",
                "--batch-size",
                "4",
                "--grad-accum",
                "2",
            ],
            vec![
                "--data",
                "x",
                "--out",
                "o",
                "--params",
                "1b",
                "--context",
                "512",
                "--checkpoint-blocks",
            ],
        ] {
            let args = parse(&flags);
            let size = model_size(&args, DataMode::Text).expect("shape");
            let settings = plan_settings(&args, &size, 512, None, &budget).expect("no refusal");
            let asked = Settings::asked(&args);
            assert_eq!(
                (
                    settings.batch_size,
                    settings.grad_accum,
                    settings.checkpoint_blocks
                ),
                (asked.batch_size, asked.grad_accum, asked.checkpoint_blocks),
                "{flags:?}"
            );
            assert!(settings.summary.is_none(), "{flags:?}");
        }
    }

    #[test]
    fn the_same_model_over_a_known_budget_is_still_refused() {
        for source in [
            crate::plan::BudgetSource::Measured,
            crate::plan::BudgetSource::User,
        ] {
            let error = settings_for(&params_flags("350m", &[]), &budget_of(4096, source))
                .expect_err("5,320 MiB does not fit a known 4,096 MiB")
                .to_string();
            assert!(error.contains("5,320 MiB"), "{error}");
            assert!(error.contains("4,096 MiB"), "{error}");
        }
    }

    /// The byte-level ids of `text`, as `pretrain` writes a text corpus.
    fn byte_ids(text: &str) -> Vec<u32> {
        text.bytes().map(|b| u32::from(b) + 3).collect()
    }

    #[test]
    fn a_json_array_of_strings_is_read_as_text_as_on_develop() {
        let (dir, flags) = workdir("json-strings", "a.json", "[\"hello\"]");
        let (args, size) = run_tokenize(&flags, &[]);
        assert_eq!(size.vocab, 259, "no ChatML tokens for text");
        // Develop reads every file as bytes: `[`, `"`, hello, `"`, `]`.
        assert_eq!(
            read_ids(&args.out.join("tokens.bin")),
            [94, 37, 107, 104, 111, 111, 114, 37, 96]
        );
        assert!(!args.out.join(LOSS_MASK_FILE).exists());
        let tokenizer = Tokenizer::from_file(args.out.join("tokenizer.json")).expect("load");
        assert_eq!(tokenizer.vocab.len(), 259);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn an_object_with_other_keys_is_text_and_gets_one_note() {
        let (dir, flags) = workdir("other-keys", "notes.jsonl", "{\"text\": \"hi\"}\n");
        let (args, size) = run_tokenize(&flags, &[]);
        assert_eq!(size.vocab, 259);
        assert_eq!(
            read_ids(&args.out.join("tokens.bin")),
            byte_ids("{\"text\": \"hi\"}\n")
        );
        assert!(!args.out.join(LOSS_MASK_FILE).exists());
        let mode = data_mode(&args.data).expect("a mode");
        let note = plain_text_note(&args.data, mode).expect("a note");
        assert!(
            note.contains("notes.jsonl")
                && note.contains("\"prompt\" or \"messages\"")
                && note.contains("plain text"),
            "{note}"
        );
        assert_eq!(plain_text_note(&args.data, DataMode::Rows), None);
        assert_eq!(plain_text_note(&args.data, DataMode::Text), None);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    /// What `data_mode` makes of a file: a mode, or the words of an error.
    enum Expect {
        Mode(DataMode),
        Error(&'static str),
    }

    #[test]
    fn only_a_first_record_with_prompt_or_messages_makes_rows() {
        use DataMode::{OtherObject, Rows, Text};
        use Expect::{Error, Mode};
        let row = "{\"prompt\": \"a\", \"response\": \"b\"}";
        let conversation = "{\"messages\": []}";
        let cases: Vec<(&str, String, Expect)> = vec![
            ("a.json", "[\"hello\"]".into(), Mode(Text)),
            ("a.json", "[1, 2, 3]".into(), Mode(Text)),
            ("a.json", "\"hello\"".into(), Mode(Text)),
            ("a.json", format!("[{row}]"), Mode(Rows)),
            ("a.json", format!("  \n[ {conversation}, 5]"), Mode(Rows)),
            ("a.json", row.into(), Mode(Rows)),
            ("a.json", "[{\"a\": 1}]".into(), Mode(OtherObject)),
            // A file that does not parse is an error, never text.
            ("a.json", format!("[{row},]"), Error("trailing comma")),
            ("a.json", "[\"hello\",]".into(), Error("trailing comma")),
            ("a.json", "hello".into(), Error("expected value")),
            ("a.json", String::new(), Error("EOF while parsing")),
            ("a.json", "[]".into(), Error("holds no usable examples")),
            ("a.json", " [ ] ".into(), Error("holds no usable examples")),
            ("a.jsonl", format!("{row}\n"), Mode(Rows)),
            ("a.jsonl", format!("\n \n{conversation}\n"), Mode(Rows)),
            ("a.jsonl", "{\"a\": 1}\n".into(), Mode(OtherObject)),
            ("a.jsonl", "hello\n".into(), Mode(Text)),
            ("a.jsonl", "[1, 2]\n".into(), Mode(Text)),
            // A first line that starts with `{` but is no JSON goes to the
            // row reader, which names the line.
            ("a.jsonl", "{\"prompt\": \"a\", \"resp\n".into(), Mode(Rows)),
            ("a.jsonl", "{\"a\": 1,\n".into(), Mode(Rows)),
            ("a.jsonl", "\n\n".into(), Error("holds no usable examples")),
            ("a.jsonl", String::new(), Error("holds no usable examples")),
            ("a.txt", format!("{row}\n"), Mode(Text)),
        ];
        for (index, (name, content, expected)) in cases.into_iter().enumerate() {
            let (dir, flags) = workdir(&format!("mode{index}"), name, &content);
            let got = data_mode(Path::new(&flags[1]));
            match expected {
                Mode(mode) => assert_eq!(got, Ok(mode), "{name}: {content:?}"),
                Error(words) => {
                    let failure = got.expect_err(&format!("{name}: {content:?}"));
                    let error = data_failure(Path::new(&flags[1]), failure).to_string();
                    assert!(
                        error.contains(words) && error.contains(name),
                        "{name}: {content:?}: {error}"
                    );
                }
            }
            fs::remove_dir_all(&dir).expect("clean up");
        }
    }

    /// The path, the I/O error and the exit code `pretrain` gives it.
    fn exit_of(kind: std::io::ErrorKind) -> (String, crate::Exit) {
        let error = data_failure(
            Path::new("/data/corpus.txt"),
            DataFileError::from_io(&std::io::Error::from(kind)),
        );
        (error.to_string(), crate::Exit::for_error(&*error))
    }

    #[test]
    fn a_missing_data_file_exits_with_2_and_any_other_read_failure_with_1() {
        let (message, exit) = exit_of(std::io::ErrorKind::NotFound);
        assert_eq!(message, "dataset file /data/corpus.txt does not exist");
        assert_eq!(exit, crate::Exit::Unmet);
        let (message, exit) = exit_of(std::io::ErrorKind::PermissionDenied);
        assert_eq!(message, "/data/corpus.txt: permission denied");
        assert_eq!(exit, crate::Exit::RuntimeError);
        let (_, exit) = exit_of(std::io::ErrorKind::UnexpectedEof);
        assert_eq!(exit, crate::Exit::RuntimeError);
        // Content that is not UTF-8 or not JSON is the caller's to fix.
        let invalid = DataFileError::Invalid("line 2: cannot read it".to_string());
        let error = data_failure(Path::new("/data/corpus.jsonl"), invalid);
        assert_eq!(
            error.to_string(),
            "/data/corpus.jsonl: line 2: cannot read it"
        );
        assert_eq!(crate::Exit::for_error(&*error), crate::Exit::Unmet);
    }

    #[test]
    fn a_data_file_that_cannot_be_opened_is_not_read_as_text() {
        let (dir, flags) = workdir("no-open", "rows.jsonl", TWO_ROWS);
        fs::remove_file(&flags[1]).expect("remove");
        let error = data_mode(Path::new(&flags[1])).expect_err("no file");
        assert!(
            matches!(&error, DataFileError::Read { kind, .. } if *kind == std::io::ErrorKind::NotFound),
            "{error:?}"
        );
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_first_line_that_is_not_utf8_goes_to_the_row_reader() {
        let (dir, flags) = workdir("latin-first", "rows.jsonl", "");
        let mut bytes = b"{\"prompt\": \"caf\xe9\", \"response\": \"b\"}\n".to_vec();
        bytes.extend_from_slice(TWO_ROWS.as_bytes());
        fs::write(&flags[1], bytes).expect("write");
        assert_eq!(data_mode(Path::new(&flags[1])), Ok(DataMode::Rows));
        let all: Vec<&str> = flags.iter().map(String::as_str).collect();
        let args = parse(&all);
        let size = model_size(&args, DataMode::Rows).expect("size");
        let error = tokenize_corpus(&args, &size)
            .expect_err("a line that is not UTF-8 trained")
            .to_string();
        assert!(
            error.ends_with(
                "rows.jsonl: line 1: cannot read it: stream did not contain valid UTF-8"
            ),
            "{error}"
        );
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_json_array_of_rows_still_trains_as_rows() {
        let (dir, flags) = workdir(
            "json-rows",
            "rows.json",
            "[{\"prompt\": \"hi\", \"response\": \"yo\"}, {\"prompt\": \"a\", \"response\": \"b\"}]",
        );
        let (args, size) = run_tokenize(&flags, &[]);
        assert_eq!(size.vocab, 261);
        assert_eq!(read_ids(&args.out.join("tokens.bin")).len(), 46);
        assert!(args.out.join(LOSS_MASK_FILE).is_file());
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn a_byte_order_mark_changes_no_token() {
        const MARK: &str = "\u{feff}";
        // Rows, as .jsonl and as .json: the same tokens and mask as without.
        let array = "[{\"prompt\": \"hi\", \"response\": \"yo\"}, {\"prompt\": \"a\", \"response\": \"b\"}]";
        for (name, plain) in [("rows.jsonl", TWO_ROWS), ("rows.json", array)] {
            let (dir, flags) = workdir("bom-rows-plain", name, plain);
            let (args, _) = run_tokenize(&flags, &[]);
            let tokens = read_ids(&args.out.join("tokens.bin"));
            let mask = fs::read(args.out.join(LOSS_MASK_FILE)).expect("mask");
            fs::remove_dir_all(&dir).expect("clean up");
            let (dir, flags) = workdir("bom-rows", name, &format!("{MARK}{plain}"));
            assert_eq!(
                data_mode(Path::new(&flags[1])),
                Ok(DataMode::Rows),
                "{name}"
            );
            let (args, size) = run_tokenize(&flags, &[]);
            assert_eq!(size.vocab, 261);
            assert_eq!(tokens.len(), 46);
            assert_eq!(read_ids(&args.out.join("tokens.bin")), tokens, "{name}");
            assert_eq!(
                fs::read(args.out.join(LOSS_MASK_FILE)).expect("mask"),
                mask,
                "{name}"
            );
            fs::remove_dir_all(&dir).expect("clean up");
        }
        // Text: the mark is not part of the corpus, for bytes and for BPE.
        for extra in [&[][..], &["--tokenizer", "bpe", "--vocab-size", "261"][..]] {
            let corpus = "abab abab\nabab\n";
            let (dir, flags) = workdir("bom-text-plain", "corpus.txt", corpus);
            let (args, _) = run_tokenize(&flags, extra);
            let tokens = read_ids(&args.out.join("tokens.bin"));
            let tokenizer = fs::read(args.out.join("tokenizer.json")).expect("tokenizer");
            fs::remove_dir_all(&dir).expect("clean up");
            let (dir, flags) = workdir("bom-text", "corpus.txt", &format!("{MARK}{corpus}"));
            let (args, _) = run_tokenize(&flags, extra);
            assert_eq!(read_ids(&args.out.join("tokens.bin")), tokens, "{extra:?}");
            assert_eq!(
                fs::read(args.out.join("tokenizer.json")).expect("tokenizer"),
                tokenizer,
                "{extra:?}"
            );
            fs::remove_dir_all(&dir).expect("clean up");
        }
        // The mark in front of `["hello"]` is also dropped.
        let (dir, flags) = workdir("bom-json-text", "a.json", &format!("{MARK}[\"hello\"]"));
        let (args, _) = run_tokenize(&flags, &[]);
        assert_eq!(
            read_ids(&args.out.join("tokens.bin")),
            [94, 37, 107, 104, 111, 111, 114, 37, 96]
        );
        fs::remove_dir_all(&dir).expect("clean up");
    }

    /// Keeps what is written and how many lines were encoded at the first write.
    struct Written<'a> {
        bytes: Vec<u8>,
        encoded: &'a AtomicUsize,
        at_first_write: Option<usize>,
    }

    impl std::io::Write for Written<'_> {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.at_first_write
                .get_or_insert(self.encoded.load(Ordering::Relaxed));
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn plain_text_is_written_before_all_of_it_is_encoded() {
        // Four batches of lines that hold their own number.
        let lines = 4 * PIECE_BATCH * PIECE_BYTES / 8;
        let text: String = (0..lines).map(|i| format!("{i:07}\n")).collect();
        let encoded = AtomicUsize::new(0);
        let mut out = Written {
            bytes: Vec::new(),
            encoded: &encoded,
            at_first_write: None,
        };
        let count = write_line_ids(&mut out, &text, |line| {
            encoded.fetch_add(1, Ordering::Relaxed);
            let number = line.strip_suffix('\n').ok_or("not one line")?;
            Ok(vec![number
                .parse()
                .map_err(|e| format!("{line:?}: {e}"))?])
        })
        .expect("encode and write");
        assert_eq!(count, lines);
        assert!(
            out.at_first_write.is_some_and(|n| n <= lines / 4),
            "{:?} of {lines} lines were encoded before the first write",
            out.at_first_write
        );
        let ids: Vec<u8> = (0..lines as u32).flat_map(u32::to_le_bytes).collect();
        assert!(
            out.bytes == ids,
            "the ids are not in the order of the lines"
        );
    }

    /// The byte-level chat tokenizer with the line break left out of its
    /// vocabulary. It drops line breaks, so a `messages` row, which needs one
    /// after `<|im_end|>`, does not encode and a `prompt` row does.
    fn tokenizer_without_line_breaks() -> String {
        let mut json = with_chatml_tokens(byte_level_tokenizer_json()).expect("chatml");
        let vocab = json["model"]["vocab"].as_object_mut().expect("vocab");
        let id = vocab.remove("\u{10a}").expect("the line break");
        vocab.insert("\u{2603}".to_string(), id);
        json.to_string()
    }

    const PROMPT_ROW: &str = r#"{"prompt": "a", "response": "b"}"#;
    const MESSAGES_ROW: &str = r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}"#;

    /// The error of tokenizing `data` with the tokenizer above already saved.
    fn resumed_error(tag: &str, name: &str, data: &str) -> String {
        let (dir, flags) = workdir(tag, name, data);
        let flags: Vec<&str> = flags
            .iter()
            .map(String::as_str)
            .chain(["--resume"])
            .collect();
        let args = parse(&flags);
        fs::create_dir_all(&args.out).expect("create out");
        fs::write(
            args.out.join("tokenizer.json"),
            tokenizer_without_line_breaks(),
        )
        .expect("write tokenizer");
        let size = model_size(&args, mode_of(&args).expect("mode")).expect("size");
        let error = tokenize_corpus(&args, &size).expect_err("a row must fail");
        fs::remove_dir_all(&dir).expect("clean up");
        error.to_string()
    }

    #[test]
    fn a_row_that_does_not_encode_is_named_by_its_line() {
        // A blank line before every row: row `i`, from 0, is on line `2 i + 2`.
        // Row 9 goes out with the first batch of 512, row 599 with the last.
        for bad in [9, 599] {
            let data: String = (0..700)
                .map(|i| if i == bad { MESSAGES_ROW } else { PROMPT_ROW })
                .map(|row| format!("\n{row}\n"))
                .collect();
            let e = resumed_error(&format!("bad-line-{bad}"), "rows.jsonl", &data);
            let want = format!(
                "rows.jsonl: line {}: the tokenizer does not turn",
                2 * bad + 2
            );
            assert!(e.contains(&want), "{e}");
        }
        let mut rows = vec![PROMPT_ROW; 700];
        rows[599] = MESSAGES_ROW;
        let e = resumed_error("bad-row", "rows.json", &format!("[{}]", rows.join(",")));
        assert!(e.contains("rows.json: row 600: the tokenizer"), "{e}");
    }

    #[test]
    fn the_first_bad_line_is_reported_whatever_is_wrong_with_it() {
        // Line 2 does not encode and line 4 does not parse.
        let data = format!("{PROMPT_ROW}\n{MESSAGES_ROW}\n{PROMPT_ROW}\nnot json\n");
        let e = resumed_error("encode-then-parse", "rows.jsonl", &data);
        assert!(e.contains("line 2: the tokenizer does not turn"), "{e}");
        let data = format!("{PROMPT_ROW}\nnot json\n{MESSAGES_ROW}\n");
        let e = resumed_error("parse-then-encode", "rows.jsonl", &data);
        assert!(e.contains("line 2: ") && !e.contains("tokenizer"), "{e}");
    }

    #[test]
    fn rows_of_several_batches_are_written_in_the_order_of_the_file() {
        let data: String = (0..1100)
            .map(|i| format!("{{\"prompt\": \"q{i}\", \"response\": \"r{i}\"}}\n"))
            .collect();
        let (dir, flags) = workdir("row-order", "rows.jsonl", &data);
        let (args, _) = run_tokenize(&flags, &[]);
        let tokenizer = Tokenizer::from_file(args.out.join("tokenizer.json")).expect("load");
        let (mut tokens, mut mask) = (Vec::new(), Vec::new());
        for_each_chat_row(&args.data, false, |row| {
            append_chat_row(&tokenizer, &row, ChatLoss::Response, &mut tokens, &mut mask)
        })
        .expect("render");
        assert_eq!(read_ids(&args.out.join("tokens.bin")), tokens);
        assert_eq!(fs::read(args.out.join(LOSS_MASK_FILE)).expect("mask"), mask);
        fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn check_head_size_accepts_up_to_256() {
        for (hidden, heads) in [(128, 1), (264, 2), (384, 2), (256, 1)] {
            assert!(check_head_size(hidden, heads).is_ok(), "{hidden} / {heads}");
        }
        assert!(check_head_size(258, 1).is_err());
        assert!(check_head_size(130, 2).is_err());
        assert!(check_head_size(131, 1).is_err());
    }
}
