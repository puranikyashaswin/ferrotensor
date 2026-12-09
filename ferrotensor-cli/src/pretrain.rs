//! `ferrotensor pretrain`: train a small Llama-style model from random
//! initialisation on a text file, with a byte-level tokenizer or a BPE one
//! learned from the same file, leaving a model directory that `generate`
//! loads. Given SFT rows (`.jsonl` or `.json`) it trains a chat model: the
//! tokenizer also holds the ChatML tokens, the rows are rendered as `finetune`
//! renders them, and the directory works with `chat`, `finetune` and `eval`.

use crate::{
    print_json, train, unmet, DataArgs, Device, Interrupted, KvCacheArgs, ModelArgs, Q4Args,
    Result, Task, TrainArgs, TrainSummary,
};
use clap::{Args, ValueEnum};
use ferrotensor_autograd::{AdamW, Muon, Optimizer, Tensor};
use ferrotensor_backend::ComputeEngine;
use ferrotensor_loader::tokenizer::{
    byte_level_tokenizer_json, train_byte_level_bpe, with_chatml_tokens, BpeCorpus, Tokenizer,
    BYTE_LEVEL_FIRST_BYTE_ID, BYTE_LEVEL_VOCAB_SIZE,
};
use ferrotensor_trainer::checkpoint::load_lora_checkpoint;
use ferrotensor_trainer::data::{
    append_chat_row, for_each_chat_row, skip_byte_order_mark, ChatLoss, ChatRow, BYTE_ORDER_MARK,
};
use ferrotensor_trainer::merge::MERGED_WEIGHTS_FILE;
use ferrotensor_trainer::pretrain::{write_hf_weights, write_random_llama, LlamaSize};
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
enum TokenizerKind {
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
    /// Muon on the 2-D projection weights of the decoder blocks, AdamW on
    /// the embedding, the output head and the norm scales.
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

/// The optimizer `kind` for the trainable `params`, at learning rate `lr`
/// and decoupled weight decay `weight_decay`.
///
/// # Errors
///
/// When `kind` is Muon and `params` holds no 2-D projection weight.
pub(crate) fn build_optimizer(
    kind: OptimizerKind,
    engine: Arc<ComputeEngine>,
    lr: f32,
    weight_decay: f32,
    params: &HashMap<String, Tensor>,
) -> Result<Box<dyn Optimizer>> {
    match kind {
        OptimizerKind::Adamw => {
            let mut optimizer = AdamW::new(engine, lr);
            optimizer.weight_decay = weight_decay;
            Ok(Box::new(optimizer))
        }
        OptimizerKind::Muon => {
            let mut optimizer = Muon::new(engine, lr, params);
            if optimizer.matrix_count() == 0 {
                return Err(unmet(
                    "--optimizer muon needs 2-D projection weights to train, and this run trains none",
                ));
            }
            optimizer.set_weight_decay(weight_decay);
            let matrices = optimizer.matrix_count();
            eprintln!(
                "optimizer: muon on {matrices} projection matrices, adamw on {} other tensors",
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
    /// Training holds about 20 bytes of host memory per token. A `.jsonl`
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
    /// Decoder blocks.
    #[arg(long, default_value_t = 4)]
    layers: usize,
    /// Width of the residual stream; a multiple of --heads.
    #[arg(long, default_value_t = 128)]
    hidden: usize,
    /// Attention heads. The head size --hidden / --heads must be even (RoPE)
    /// and at most 128 (the attention kernel).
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
    /// Peak learning rate (`train` defaults to 2e-4 for fine-tuning).
    #[arg(long, default_value_t = 1e-3)]
    lr: f32,
    /// Linear warmup steps before cosine decay to lr/10.
    #[arg(long, default_value_t = 100)]
    warmup_steps: usize,
    /// Optimizer steps of the whole run.
    #[arg(long, default_value_t = 2000)]
    max_steps: usize,
    /// Windows per batch.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Batches per optimizer step.
    #[arg(long, default_value_t = 1)]
    grad_accum: usize,
    /// Clip the global gradient norm.
    #[arg(long, default_value_t = 1.0)]
    grad_clip: f32,
    /// Weight decay, decoupled from the gradient step; AdamW applies it to
    /// every weight, also the norm scales and the embedding.
    #[arg(long, default_value_t = 0.0)]
    weight_decay: f32,
    /// Optimizer. `muon` updates the 2-D projection weights of the decoder
    /// blocks with orthogonalised momentum (Newton-Schulz, 5 steps, scaled
    /// to the update size of AdamW, so --lr and --weight-decay mean the same
    /// for both) and everything else with AdamW. --resume needs the
    /// optimizer of the first run.
    #[arg(long, value_enum, default_value_t = OptimizerKind::Adamw)]
    optimizer: OptimizerKind,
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
    /// activations.
    #[arg(long)]
    checkpoint_blocks: bool,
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
    /// Present for chat rows only.
    #[serde(skip_serializing_if = "Option::is_none")]
    loss_on: Option<LossOn>,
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

/// Decides how `path` is read. Only a `.json` or `.jsonl` file whose first
/// record is an object with `prompt` or `messages` holds chat rows. A first
/// record that starts with `{` but is no JSON also goes to the row reader,
/// which names the line. A `.json` file that does not parse, and a `.json`
/// or `.jsonl` file with no record, are errors. Every other file is text, as
/// it is on develop, and so is a file that cannot be opened (the run names
/// it later).
fn data_mode(path: &Path) -> std::result::Result<DataMode, String> {
    let json = match path.extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("json") => true,
        Some(e) if e.eq_ignore_ascii_case("jsonl") => false,
        _ => return Ok(DataMode::Text),
    };
    let name = path.display();
    let Ok(file) = File::open(path) else {
        return Ok(DataMode::Text);
    };
    let mut reader = BufReader::new(file);
    skip_byte_order_mark(&mut reader).map_err(|e| format!("{name}: {e}"))?;
    let no_rows = || format!("{name}: holds no usable examples");
    if !json {
        let mut line = Vec::new();
        loop {
            line.clear();
            if reader
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("{name}: {e}"))?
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
        let buffer = reader.fill_buf().map_err(|e| format!("{name}: {e}"))?;
        match buffer.first() {
            Some(byte) if byte.is_ascii_whitespace() => reader.consume(1),
            other => break other.copied(),
        }
    };
    let mut parser = serde_json::Deserializer::from_reader(reader);
    let mode = match first_byte {
        Some(b'[') => {
            use serde::Deserializer as _;
            match (&mut parser)
                .deserialize_seq(FirstElement)
                .map_err(|e| format!("{name}: {e}"))?
            {
                Some(first) => classify(&first),
                None => return Err(no_rows()),
            }
        }
        Some(b'{') => {
            use serde::Deserialize as _;
            classify(
                &serde_json::Value::deserialize(&mut parser).map_err(|e| format!("{name}: {e}"))?,
            )
        }
        _ => {
            use serde::Deserialize as _;
            serde::de::IgnoredAny::deserialize(&mut parser).map_err(|e| format!("{name}: {e}"))?;
            DataMode::Text
        }
    };
    parser.end().map_err(|e| format!("{name}: {e}"))?;
    Ok(mode)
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
        None => data_mode(&args.data).map_err(unmet),
    }
}

/// The vocabulary size `args` asks for, or the flag that is out of range.
fn vocab_size(args: &PretrainArgs) -> Result<usize> {
    // Chat rows add the two ChatML tokens to the byte-level ones.
    let (floor, what) = if mode_of(args)? == DataMode::Rows {
        (
            BYTE_LEVEL_VOCAB_SIZE + CHATML_TOKEN_COUNT,
            "byte-level and ChatML",
        )
    } else {
        (BYTE_LEVEL_VOCAB_SIZE, "byte-level")
    };
    match (args.tokenizer, args.vocab_size) {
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

/// The model `args` asks for, or the flag that is out of range.
fn model_size(args: &PretrainArgs) -> Result<LlamaSize> {
    let mlp_hidden = args.mlp_hidden.unwrap_or(4 * args.hidden);
    if [
        args.layers,
        args.hidden,
        args.heads,
        mlp_hidden,
        args.context,
    ]
    .contains(&0)
    {
        return Err(unmet(
            "--layers, --hidden, --heads, --mlp-hidden and --context must be positive",
        ));
    }
    if !args.hidden.is_multiple_of(args.heads) {
        return Err(unmet(format!(
            "--hidden {} is not a multiple of --heads {}",
            args.hidden, args.heads
        )));
    }
    let head_size = args.hidden / args.heads;
    if !head_size.is_multiple_of(2) || head_size > 128 {
        return Err(unmet(format!(
            "the head size --hidden / --heads is {head_size}; RoPE needs it even and the attention kernel at most 128"
        )));
    }
    Ok(LlamaSize {
        layers: args.layers,
        hidden: args.hidden,
        heads: args.heads,
        mlp_hidden,
        context: args.context,
        vocab: vocab_size(args)?,
    })
}

/// The `train` run on `--out` from the model in [`INIT_DIR`]: every base
/// weight and the embedding train in f32 on the packed tokens. Every field
/// is named, so a new `train` flag must be decided here.
fn train_args(args: &PretrainArgs, seq_len: usize) -> TrainArgs {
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
        batch_size: args.batch_size,
        no_length_buckets: true,
        grad_accum: args.grad_accum,
        grad_clip: args.grad_clip,
        weight_decay: args.weight_decay,
        optimizer: args.optimizer,
        precision: args.precision,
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
        eval_every: 0,
        eval_samples: 64,
        seed: args.seed,
        sample_prompt: None,
        lite: false,
        checkpoint_blocks: args.checkpoint_blocks,
        length_bucket: None,
        world_size: 1,
        rank: 0,
        sync_dir: None,
        memory_report: None,
        profile: false,
        json: args.json,
    }
}

/// Runs `ferrotensor pretrain`: writes the tokenizer, `config.json` and a
/// random model in [`INIT_DIR`] (unless resuming), encodes the corpus,
/// trains, and exports the trained weights as `model.safetensors`.
pub async fn run(mut args: PretrainArgs) -> Result<()> {
    let mode = mode_of(&args)?;
    args.mode = Some(mode);
    let size = model_size(&args)?;
    if args.loss_on.is_some() && mode != DataMode::Rows {
        return Err(unmet(
            "--loss-on needs rows in --data: a .jsonl file or a .json array whose first record is an object with \"prompt\" or \"messages\"",
        ));
    }
    let seq_len = args.seq_len.unwrap_or(args.context);
    if !(2..=args.context).contains(&seq_len) {
        return Err(unmet(format!(
            "--seq-len must be between 2 and --context {}",
            args.context
        )));
    }
    if !args.data.is_file() {
        return Err(unmet(format!(
            "dataset file {} does not exist",
            args.data.display()
        )));
    }
    if let Some(note) = plain_text_note(&args.data, mode) {
        eprintln!("{note}");
    }
    let weights_path = args.out.join(MERGED_WEIGHTS_FILE);
    let trained_path = args.out.join("trained_weights.safetensors");
    let init_dir = args.out.join(INIT_DIR);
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
    tokenize_corpus(&args, &size)?;

    let summary =
        train(train_args(&args, seq_len))
            .await
            .map_err(|e| -> Box<dyn std::error::Error> {
                match e.downcast::<Interrupted>() {
                    // `pretrain` resumes by its own flag, not by the file.
                    Ok(mut interrupted) => {
                        interrupted.resume = "pretrain --resume with the same flags".to_string();
                        interrupted as Box<dyn std::error::Error>
                    }
                    Err(other) => other,
                }
            })?;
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
        fs::read(&args.data).map_err(|e| format!("cannot read {}: {e}", args.data.display()))?;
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
    // Lines are encoded one at a time, as the BPE tokenizer learned them.
    let ids: Box<dyn Iterator<Item = std::result::Result<u32, String>> + '_> = match bpe_text {
        None => Box::new(
            corpus
                .iter()
                .map(|&byte| Ok::<_, String>(u32::from(byte) + BYTE_LEVEL_FIRST_BYTE_ID)),
        ),
        Some(text) => Box::new(text.split_inclusive('\n').flat_map(|line| {
            match tokenizer.encode_continuation(line) {
                Ok(ids) => ids.into_iter().map(Ok).collect(),
                Err(e) => vec![Err(e)],
            }
        })),
    };
    let token_count = write_tokens(ids, &tokens_path)?;
    eprintln!(
        "tokens: {token_count} from {} bytes of {} -> {}",
        corpus.len(),
        args.data.display(),
        tokens_path.display()
    );
    Ok(())
}

/// Adds the words of `row` to `corpus`, as the encoder meets them: each turn
/// is the segment `role\ntext` between ChatML tokens, and the line break after
/// each closing token is a segment of its own. The ChatML tokens are left
/// out, but the role words and the line breaks are counted, so that the
/// merges make them cheap.
fn count_row_words(corpus: &mut BpeCorpus, row: &ChatRow) -> std::result::Result<(), String> {
    let turns = row.turns();
    for (role, text) in &turns {
        corpus.add_segment(&format!("{role}\n{text}"), 1)?;
    }
    corpus.add_segment("\n", turns.len() as u64)
}

/// The chat-rows half of [`tokenize_corpus`]: reads the rows, writes the
/// tokenizer with the ChatML tokens and the initial model unless resuming,
/// and writes the rendered, packed rows to `tokens.bin` and their loss mask
/// to `loss_mask.bin`. The file is read a line at a time, twice at most (once
/// to check the rows and learn the BPE merges, once to render them), so
/// a `.jsonl` file is never held in memory. A `.json` array is different: it
/// is read whole, on both passes.
fn tokenize_rows(args: &PretrainArgs, size: &LlamaSize) -> Result<()> {
    let json_array = args
        .data
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let read_error = |e: String| unmet(format!("{}: {e}", args.data.display()));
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
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    let (mut total, mut supervised) = (0usize, 0usize);
    let started = Instant::now();
    let write_error = |e: std::io::Error| e.to_string();
    let rows = for_each_chat_row(&args.data, json_array, |row| {
        tokens.clear();
        mask.clear();
        append_chat_row(&tokenizer, &row, loss.into(), &mut tokens, &mut mask)?;
        for id in &tokens {
            token_file
                .write_all(&id.to_le_bytes())
                .map_err(write_error)?;
        }
        mask_file.write_all(&mask).map_err(write_error)?;
        total += tokens.len();
        supervised += mask.iter().filter(|&&m| m == 1).count();
        Ok(())
    })
    .map_err(read_error)?;
    token_file.flush()?;
    mask_file.flush()?;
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
    write_random_llama(&init_dir, size, args.seed)?;
    fs::copy(init_dir.join("config.json"), args.out.join("config.json"))?;
    eprintln!(
        "init:   {} parameters ({} layers, hidden {}, {} heads, mlp {}, context {}, vocab {}), seed {}",
        size.parameters(),
        size.layers,
        size.hidden,
        size.heads,
        size.mlp_hidden,
        size.context,
        size.vocab,
        args.seed
    );
    Ok(())
}

/// Writes `ids` to `path` as packed little-endian `u32`, returning how many;
/// stops at the first id that is an encoding error.
fn write_tokens(
    ids: impl Iterator<Item = std::result::Result<u32, String>>,
    path: &Path,
) -> Result<usize> {
    let mut tokens = BufWriter::new(File::create(path)?);
    let mut count = 0;
    for id in ids {
        tokens.write_all(&id?.to_le_bytes())?;
        count += 1;
    }
    tokens
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    Ok(count)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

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
        let size = model_size(&args).expect("size");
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
                    let error = got.expect_err(&format!("{name}: {content:?}"));
                    assert!(
                        error.contains(words) && error.contains(name),
                        "{name}: {content:?}: {error}"
                    );
                }
            }
            fs::remove_dir_all(&dir).expect("clean up");
        }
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
        let size = model_size(&args).expect("size");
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
}
