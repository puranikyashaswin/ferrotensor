//! Model loading for Ferrotensor: Hugging Face `config.json` parsing
//! ([`Lfm2Config`]), memory-mapped safetensors weights (single file or
//! sharded, F32/F16/BF16 read as F32) through [`WeightsContext`], and a
//! [`Tokenizer`] / [`Sampler`] pair for text in and out.
//! [`WeightsContext::upload_quantized`] uploads a `.weight` / `.scales` /
//! `.biases` triple as one quantized GPU tensor, but the model builder in
//! `ferrotensor-graph` rejects pre-quantized checkpoints.

use memmap2::MmapOptions;
use safetensors::SafeTensors;
use serde::de::Error as _;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Component, Path};
use std::sync::{Arc, Mutex, PoisonError};
use thiserror::Error;

pub mod admission;
pub mod expert_store;
pub mod nocache;
pub mod pack;
pub mod q4pack;
pub mod q8side;
pub mod qwen4_config;
pub mod qwen4_names;
mod release;
pub mod tokenizer;
pub use tokenizer::{argmax, EncoderTokenizer, Sampler, Tokenizer};

use ferrotensor_backend::UnifiedTensor;

/// Errors returned while loading model configs, weights and tensors.
#[derive(Error, Debug)]
pub enum LoaderError {
    /// Underlying I/O failure.
    #[error("IO Error: {0}")]
    Io(#[from] std::io::Error),
    /// Failure parsing a safetensors file.
    #[error("Safetensors Error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),
    /// Failure parsing a JSON file.
    #[error("JSON Error: {0}")]
    Json(#[from] serde_json::Error),
    /// A FerroPack file that is damaged, changed or not understood.
    #[error("{0}")]
    Pack(#[from] pack::PackError),
    /// A requested tensor name is not present in any loaded file.
    #[error("Weight not found: {0}")]
    MissingWeight(String),
    /// The tensor uses a dtype this loader cannot convert to f32.
    #[error("Unsupported dtype for tensor {name}: {dtype}")]
    UnsupportedDtype {
        /// Tensor name.
        name: String,
        /// Dtype name as reported by safetensors.
        dtype: String,
    },
    /// The tensor byte length does not match its shape and dtype.
    #[error("Invalid tensor byte length for {name}: expected {expected} bytes, got {actual}")]
    InvalidTensorLength {
        /// Tensor name.
        name: String,
        /// Byte length implied by shape and dtype.
        expected: usize,
        /// Byte length found in the file.
        actual: usize,
    },
}

/// Quantization settings from the model config.
#[derive(Debug, Deserialize, Clone)]
pub struct QuantizationConfig {
    /// Number of weights that share one scale and bias.
    pub group_size: usize,
    /// Bits per quantized weight.
    pub bits: usize,
    /// Quantization scheme name, e.g. `"affine"`.
    pub mode: String,
}

/// Model hyperparameters read from `config.json` (Llama and LFM2 layouts).
#[derive(Debug, Deserialize, Clone)]
pub struct Lfm2Config {
    /// Width of the residual stream (`n_embd` in GPT-2 configs).
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    /// Width of the feed-forward (MLP) hidden layer. GPT-2 calls it `n_inner`
    /// and leaves it `null` for four times the hidden size;
    /// [`ModelLoader::load_config`] fills that in, so a config parsed any
    /// other way has 0 here. Another family without the key fails validation.
    #[serde(default, alias = "n_inner", deserialize_with = "zero_if_null")]
    pub intermediate_size: usize,
    /// Number of attention heads (`n_head` in GPT-2 configs).
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    /// Number of transformer layers (`n_layer` in GPT-2 configs).
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Epsilon added inside RMSNorm, or inside LayerNorm for GPT-2
    /// (`layer_norm_epsilon`) and for BERT-style encoders (`layer_norm_eps`);
    /// defaults to 1e-5. [`ModelLoader::load_config`] and
    /// [`ModelLoader::config_from_bytes`] give a `bert`, `roberta` or
    /// `xlm-roberta` config without the key 1e-12, the default of
    /// `transformers`.
    #[serde(
        default = "default_norm_eps",
        alias = "rms_norm_eps",
        alias = "layer_norm_epsilon",
        alias = "layer_norm_eps"
    )]
    pub norm_eps: f32,
    /// Hidden width used by LFM2 blocks, if set.
    #[serde(default)]
    pub block_dim: Option<usize>,
    /// Feed-forward width used by LFM2 blocks, if set.
    #[serde(default)]
    pub block_ff_dim: Option<usize>,
    /// Per-layer block type names (LFM2); empty when not given.
    #[serde(default)]
    pub layer_types: Vec<String>,
    /// Number of key/value heads for grouped-query attention, if set.
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// RoPE base frequency, if set.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Quantization settings, present for quantized checkpoints.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Beginning-of-sequence token id, if set.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// End-of-sequence token ids: `eos_token_id` may be one id or a list.
    #[serde(default, rename = "eos_token_id", deserialize_with = "one_or_more_ids")]
    pub eos_token_ids: Vec<u32>,
    /// Attention dropout probability, if set.
    #[serde(default)]
    pub attention_dropout: Option<f32>,
    /// Hugging Face `model_type`, e.g. `"llama"` or `"lfm2"`.
    #[serde(default)]
    pub model_type: Option<String>,
    /// Whether `lm_head` shares the token-embedding matrix.
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    /// Per-head dimension when it is not `hidden_size / num_attention_heads`.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Longest sequence, in tokens, the model was trained on, if set
    /// (`n_positions` in GPT-2 configs, where it is also the size of the
    /// learned position table).
    #[serde(default, alias = "n_positions")]
    pub max_position_embeddings: Option<usize>,
    /// Top-level `original_max_position_embeddings`, which a Llama 3 RoPE
    /// object without its own value falls back to.
    #[serde(default)]
    pub original_max_position_embeddings: Option<f64>,
    /// MLP activation, e.g. `"silu"` (`activation_function` in GPT-2
    /// configs, e.g. `"gelu_new"`).
    #[serde(default, alias = "activation_function")]
    pub hidden_act: Option<String>,
    /// RoPE scaling (`transformers` 4 layout); `null` means none.
    #[serde(default)]
    pub rope_scaling: Option<RopeConfig>,
    /// RoPE type and base (`transformers` 5 layout).
    #[serde(default)]
    pub rope_parameters: Option<RopeConfig>,
    /// Attention window of sliding-window layers, in tokens. Mistral applies
    /// it to every layer; Qwen2 only with `use_sliding_window`. A config
    /// without the key has 4096, the default of `MistralConfig` and
    /// `Qwen2Config` in `transformers`; `null` means no window.
    #[serde(default = "default_sliding_window")]
    pub sliding_window: Option<usize>,
    /// Whether `sliding_window` applies (Qwen2 sets it to `false`).
    #[serde(default)]
    pub use_sliding_window: Option<bool>,
    /// Qwen2: the first layer that uses `sliding_window` when the config has
    /// no `layer_types` (layers before it attend to the whole sequence).
    #[serde(default)]
    pub max_window_layers: Option<usize>,
    /// GPT-2: divide the attention scores of layer `i` by `i + 1` as well
    /// (a stability option of some large checkpoints). Not computed.
    #[serde(default)]
    pub scale_attn_by_inverse_layer_idx: Option<bool>,
    /// GPT-2: compute the attention scores in f32 with the scaling folded
    /// into the matrix product. Not computed.
    #[serde(default)]
    pub reorder_and_upcast_attn: Option<bool>,
    /// GPT-2: divide the attention scores by the square root of the head
    /// size; `transformers` defaults to `true`, and `false` is not computed.
    #[serde(default)]
    pub scale_attn_weights: Option<bool>,
    /// Encoders: the id that pads a batch, and the base of the RoBERTa
    /// position ids; a config without the key gets 0 for `bert` and 1 for
    /// `roberta` and `xlm-roberta` when the model is built.
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    /// Encoders: rows in the token-type table; a config without the key
    /// gets 2 when the model is built, as in `transformers`.
    #[serde(default)]
    pub type_vocab_size: Option<usize>,
    /// Encoders: `"absolute"` or a relative scheme; absent means absolute.
    #[serde(default)]
    pub position_embedding_type: Option<String>,
    /// Encoders: whether the model is a causal decoder with a language-model head.
    #[serde(default)]
    pub is_decoder: Option<bool>,
    /// Encoders: whether each layer also attends to a second input sequence.
    #[serde(default)]
    pub add_cross_attention: Option<bool>,
}

/// `sliding_window` of a config that does not have the key (`transformers`
/// 5.20.2: `MistralConfig` and `Qwen2Config` both default to 4096).
fn default_sliding_window() -> Option<usize> {
    Some(4096)
}

/// A `rope_scaling` or `rope_parameters` object of `config.json`.
#[derive(Debug, Deserialize, Clone)]
pub struct RopeConfig {
    /// `"default"` for unscaled RoPE, else a scaling scheme such as `"llama3"`.
    #[serde(default)]
    pub rope_type: Option<String>,
    /// The older name of `rope_type`; some configs carry both.
    #[serde(default, rename = "type")]
    pub legacy_type: Option<String>,
    /// RoPE base frequency, if given here.
    #[serde(default)]
    pub rope_theta: Option<f64>,
    /// Scaling factor of a scaled RoPE, if any.
    #[serde(default)]
    pub factor: Option<f64>,
    /// Llama 3 scaling: the wavelength ratio below which a frequency is
    /// divided by `factor`.
    #[serde(default)]
    pub low_freq_factor: Option<f64>,
    /// Llama 3 scaling: the wavelength ratio above which a frequency is kept.
    #[serde(default)]
    pub high_freq_factor: Option<f64>,
    /// Llama 3 scaling: the context length the model was first trained on.
    #[serde(default)]
    pub original_max_position_embeddings: Option<f64>,
}

impl RopeConfig {
    /// `rope_type`, or else the older `type`.
    pub fn kind(&self) -> Option<&str> {
        self.rope_type.as_deref().or(self.legacy_type.as_deref())
    }
}

fn default_norm_eps() -> f32 {
    1e-5
}

/// `layer_norm_eps` of a `transformers` encoder config that does not set it.
const ENCODER_NORM_EPS: f32 = 1e-12;

/// Gives an encoder config that has none of the keys behind `norm_eps` the
/// epsilon `transformers` uses for it. The serde default cannot do this: it
/// does not see the `model_type`.
fn default_encoder_norm_eps(raw: &serde_json::Value, config: &mut LlamaConfig) {
    let encoder = matches!(
        config.model_type.as_deref(),
        Some("bert" | "roberta" | "xlm-roberta")
    );
    let has_key = ["rms_norm_eps", "layer_norm_epsilon", "layer_norm_eps"]
        .iter()
        .any(|key| raw.get(key).is_some());
    if encoder && !has_key {
        config.norm_eps = ENCODER_NORM_EPS;
    }
}

/// A `usize` that may be `null`, as 0: GPT-2 writes `"n_inner": null`.
fn zero_if_null<'de, D: serde::Deserializer<'de>>(de: D) -> Result<usize, D::Error> {
    Ok(Option::<usize>::deserialize(de)?.unwrap_or(0))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMoreIds {
    One(u32),
    More(Vec<u32>),
}

fn one_or_more_ids<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Vec<u32>, D::Error> {
    Ok(match Option::<OneOrMoreIds>::deserialize(de)? {
        None => Vec::new(),
        Some(OneOrMoreIds::One(id)) => vec![id],
        Some(OneOrMoreIds::More(ids)) => ids,
    })
}

/// Largest `config.json` or shard index file the loader will read.
const MAX_JSON_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Upper bounds for config sizes; real models are far below all of them.
const MAX_HIDDEN_SIZE: usize = 1 << 20;
const MAX_INTERMEDIATE_SIZE: usize = 1 << 22;
const MAX_VOCAB_SIZE: usize = 1 << 24;
const MAX_ATTENTION_HEADS: usize = 1 << 16;
const MAX_HIDDEN_LAYERS: usize = 1 << 14;

/// Opens `path` for reading after checking that it is a regular file (so a
/// directory or a named pipe cannot hang or confuse the loader) and, when
/// `max_len` is set, not larger than that. Errors name the path.
pub(crate) fn open_regular_file(path: &Path, max_len: Option<u64>) -> Result<File, LoaderError> {
    let with_path = |e: std::io::Error| {
        LoaderError::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {}", path.display(), e),
        ))
    };
    let meta = std::fs::metadata(path).map_err(with_path)?;
    if !meta.is_file() {
        return Err(LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{}: not a regular file", path.display()),
        )));
    }
    if let Some(max) = max_len {
        if meta.len() > max {
            return Err(LoaderError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{}: file is {} bytes, more than the {} byte limit",
                    path.display(),
                    meta.len(),
                    max
                ),
            )));
        }
    }
    File::open(path).map_err(with_path)
}

/// A JSON error whose message starts with the file it came from.
fn json_error(path: &Path, detail: impl std::fmt::Display) -> LoaderError {
    LoaderError::Json(serde_json::Error::custom(format!(
        "{}: {}",
        path.display(),
        detail
    )))
}

/// Reads and parses a JSON file; errors name the file.
fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, LoaderError> {
    let file = open_regular_file(path, Some(MAX_JSON_FILE_BYTES))?;
    serde_json::from_reader(BufReader::new(file)).map_err(|e| json_error(path, e))
}

fn check_range(
    path: &Path,
    field: &str,
    value: usize,
    min: usize,
    max: usize,
) -> Result<(), LoaderError> {
    if value < min || value > max {
        return Err(json_error(
            path,
            format!("invalid {field}: {value} (expected {min} to {max})"),
        ));
    }
    Ok(())
}

/// Whether `divisor` divides `n` exactly (false for a zero divisor).
fn divides(divisor: usize, n: usize) -> bool {
    n.checked_rem(divisor) == Some(0)
}

/// Rejects configs whose sizes are zero, absurdly large, or inconsistent.
fn validate_config(path: &Path, c: &Lfm2Config) -> Result<(), LoaderError> {
    check_range(path, "hidden_size", c.hidden_size, 1, MAX_HIDDEN_SIZE)?;
    check_range(
        path,
        "intermediate_size",
        c.intermediate_size,
        1,
        MAX_INTERMEDIATE_SIZE,
    )?;
    check_range(
        path,
        "num_attention_heads",
        c.num_attention_heads,
        1,
        MAX_ATTENTION_HEADS,
    )?;
    check_range(
        path,
        "num_hidden_layers",
        c.num_hidden_layers,
        1,
        MAX_HIDDEN_LAYERS,
    )?;
    check_range(path, "vocab_size", c.vocab_size, 1, MAX_VOCAB_SIZE)?;
    for (field, value, max) in [
        ("head_dim", c.head_dim, MAX_HIDDEN_SIZE),
        ("block_dim", c.block_dim, MAX_HIDDEN_SIZE),
        ("block_ff_dim", c.block_ff_dim, MAX_INTERMEDIATE_SIZE),
    ] {
        if let Some(v) = value {
            check_range(path, field, v, 1, max)?;
        }
    }
    if c.head_dim.is_none() && !divides(c.num_attention_heads, c.hidden_size) {
        return Err(json_error(
            path,
            format!(
                "hidden_size ({}) is not divisible by num_attention_heads ({}) and head_dim is not set",
                c.hidden_size, c.num_attention_heads
            ),
        ));
    }
    if let Some(kv) = c.num_key_value_heads {
        check_range(path, "num_key_value_heads", kv, 1, c.num_attention_heads)?;
        if !divides(kv, c.num_attention_heads) {
            return Err(json_error(
                path,
                format!(
                    "num_attention_heads ({}) is not a multiple of num_key_value_heads ({kv})",
                    c.num_attention_heads
                ),
            ));
        }
    }
    if let Some(q) = &c.quantization {
        check_range(
            path,
            "quantization.group_size",
            q.group_size,
            1,
            MAX_HIDDEN_SIZE,
        )?;
        check_range(path, "quantization.bits", q.bits, 1, 32)?;
    }
    Ok(())
}

// Backwards compat alias
/// Alias kept for older code that used the Llama-specific config name.
pub type LlamaConfig = Lfm2Config;

/// The checks both ways of reading a config share.
fn finish_config(path: &Path, mut config: LlamaConfig) -> Result<LlamaConfig, LoaderError> {
    // GPT-2 leaves `n_inner` out or null for four times the hidden size.
    if config.intermediate_size == 0 && config.model_type.as_deref() == Some("gpt2") {
        config.intermediate_size = config.hidden_size.saturating_mul(4);
    }
    validate_config(path, &config)?;
    Ok(config)
}

/// Reads model config files and raw safetensors files.
pub struct ModelLoader {
    // Map weight name -> (mmap_index, tensor_view) logic
    // For MVP, simplified to single file or manual lookup
}

impl ModelLoader {
    /// Reads and parses a `config.json` file, rejecting zero, absurdly large
    /// or inconsistent sizes. Error messages name the file and the field.
    pub fn load_config<P: AsRef<Path>>(path: P) -> Result<LlamaConfig, LoaderError> {
        let path = path.as_ref();
        let mut bytes = Vec::new();
        open_regular_file(path, Some(MAX_JSON_FILE_BYTES))?
            .read_to_end(&mut bytes)
            .map_err(|e| json_error(path, e))?;
        Self::config_from_bytes(path, &bytes)
    }

    /// Parses and checks the bytes of a `config.json` that `origin` names,
    /// as [`load_config`](Self::load_config) does for a file.
    ///
    /// # Errors
    ///
    /// If the bytes are not a config or a size is zero, absurdly large or
    /// inconsistent; the message names `origin`.
    pub fn config_from_bytes(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
        let mut config: LlamaConfig =
            serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
        let raw: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
        default_encoder_norm_eps(&raw, &mut config);
        finish_config(origin, config)
    }

    // Helper to load a single safetensors file
    /// Memory-maps a single safetensors file.
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<memmap2::Mmap, LoaderError> {
        let path = path.as_ref();
        let file = open_regular_file(path, None)?;
        // SAFETY: the file is opened read-only and the mapping is only read.
        // The one hazard is another process truncating the file while it is
        // mapped; `open_regular_file` has already ruled out directories and pipes.
        #[expect(unsafe_code, reason = "memory-mapping a file is unsafe in memmap2")]
        let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {}", path.display(), e),
            ))
        })?;
        Ok(mmap)
    }
}

// A wrapper to hold the loaded SafeTensors views
// Since SafeTensors borrows from Mmap, we need a struct that holds the Mmap owner
// and provides access. This is tricky with self-referential structs in Rust.
//
// Solution: "WeightsContext" that holds the Mmaps, and we pass `&WeightsContext`
// to a function that extracts views on demand.

/// Values per thread below which [`widen_to_f32`] stays on the calling
/// thread: a norm weight or a bias is not worth a thread.
const WIDEN_PER_THREAD: usize = 1 << 18;

/// The `numel` little-endian F32, F16 or BF16 values of `bytes` as `f32`,
/// or `None` when `bytes` does not hold exactly that many values of
/// `dtype` (or `dtype` is another type). A large tensor is split into one
/// run of values per core, and the calling thread and helper threads widen
/// the runs as they take them, so a helper that cannot start leaves its run
/// to the others. Each value is widened exactly, as one at a time.
fn widen_to_f32(bytes: &[u8], dtype: safetensors::Dtype, numel: usize) -> Option<Vec<f32>> {
    let width = match dtype {
        safetensors::Dtype::F32 => 4,
        safetensors::Dtype::F16 | safetensors::Dtype::BF16 => 2,
        _ => return None,
    };
    if bytes.len() != numel * width {
        return None;
    }
    let mut out = vec![0f32; numel];
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(numel / WIDEN_PER_THREAD)
        .max(1);
    let run = numel.div_ceil(threads).max(1);
    let queue = Mutex::new(out.chunks_mut(run).zip(bytes.chunks(run * width)));
    let drain = || loop {
        // The queue is only read under the lock, so a poisoned lock still
        // holds a consistent iterator.
        let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
        let Some((dst, src)) = next else {
            return;
        };
        widen_into(dst, src, dtype);
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            if std::thread::Builder::new()
                .spawn_scoped(scope, drain)
                .is_err()
            {
                break;
            }
        }
        drain();
    });
    Some(out)
}

/// Widens the little-endian values of `src` into `dst`, one per slot.
fn widen_into(dst: &mut [f32], src: &[u8], dtype: safetensors::Dtype) {
    match dtype {
        safetensors::Dtype::F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        safetensors::Dtype::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::f16::from_le_bytes(*c).to_f32();
            }
        }
        safetensors::Dtype::BF16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = half::bf16::from_le_bytes(*c).to_f32();
            }
        }
        _ => {}
    }
}

/// Reinterprets little-endian bytes as `f32` values; the length must be a
/// multiple of 4.
fn le_bytes_to_f32(name: &str, bytes: &[u8]) -> Result<Vec<f32>, LoaderError> {
    let (chunks, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(LoaderError::InvalidTensorLength {
            name: name.to_string(),
            expected: bytes.len().next_multiple_of(4),
            actual: bytes.len(),
        });
    }
    Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Memory-mapped safetensors files and an index from tensor name to file.
pub struct WeightsContext {
    mmaps: HashMap<String, memmap2::Mmap>, // filename -> mmap
    // We can also parse the index.json if it exists to know which file has which weight
    weight_map: HashMap<String, String>, // weight_name -> filename
    // Names handed to `read_bytes`, for `tensors_read`.
    read: Mutex<BTreeSet<String>>,
    // A FerroPack file, whose tensors are read when no safetensors file
    // holds the name.
    pack: Option<pack::PackFile>,
}

#[derive(Debug, Deserialize)]
struct SafetensorIndex {
    weight_map: HashMap<String, String>,
}

/// Shape and dtype of a stored tensor.
#[derive(Debug, Clone)]
pub struct TensorMetadata {
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Stored element type.
    pub dtype: safetensors::Dtype,
}

impl Default for WeightsContext {
    fn default() -> Self {
        Self::new()
    }
}

impl WeightsContext {
    /// Creates an empty context with no files loaded.
    pub fn new() -> Self {
        Self {
            mmaps: HashMap::new(),
            weight_map: HashMap::new(),
            read: Mutex::new(BTreeSet::new()),
            pack: None,
        }
    }

    /// Adds the tensors of a FerroPack file. A name that a loaded
    /// safetensors file holds is read from that file instead.
    pub fn load_pack(&mut self, pack: pack::PackFile) {
        self.pack = Some(pack);
    }

    /// The FerroPack file this context reads from, if any.
    pub fn pack(&self) -> Option<&pack::PackFile> {
        self.pack.as_ref()
    }

    fn note_read(&self, name: &str) {
        self.read
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(name.to_string());
    }

    /// Calls `callback` with the f16 bytes of the linear weight `name` as
    /// the GPU stores it, `[in, out]` row-major, and that shape, when the
    /// weight comes from a FerroPack file. Returns `false` without calling
    /// it otherwise: no pack, a name a safetensors file overrides, or no
    /// such weight.
    ///
    /// # Errors
    ///
    /// If the kernel refuses to release the pages afterwards.
    pub fn read_packed_linear<F>(&self, name: &str, callback: F) -> Result<bool, LoaderError>
    where
        F: FnOnce(&[u8], &[usize]),
    {
        let Some(pack) = self
            .pack
            .as_ref()
            .filter(|_| !self.weight_map.contains_key(name))
        else {
            return Ok(false);
        };
        let found = pack.read_linear(name, callback)?;
        if found {
            self.note_read(name);
        }
        Ok(found)
    }

    /// Maps one safetensors file and indexes its tensor names.
    pub fn load_file<P: AsRef<Path>>(&mut self, path: P) -> Result<(), LoaderError> {
        let path = path.as_ref();
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or_else(|| {
                LoaderError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("{} is not a file path", path.display()),
                ))
            })?;
        let mmap = ModelLoader::load_safetensors(path)?;

        // Pre-scan to populate weight_map
        let tensors = SafeTensors::deserialize(&mmap)?;
        for name in tensors.names() {
            self.weight_map.insert(name.to_string(), filename.clone());
        }

        self.mmaps.insert(filename, mmap);
        Ok(())
    }

    /// Loads a model directory: sharded files via the index, else `model.safetensors`, else `consolidated.safetensors`.
    pub fn load_model_dir<P: AsRef<Path>>(&mut self, model_dir: P) -> Result<(), LoaderError> {
        let model_dir = model_dir.as_ref();
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let index: SafetensorIndex = read_json(&index_path)?;
            let mut shard_files: Vec<String> = index.weight_map.values().cloned().collect();
            shard_files.sort();
            shard_files.dedup();
            if shard_files.is_empty() {
                return Err(json_error(&index_path, "weight_map lists no weights"));
            }

            // Shard names come from a file the user downloaded: they must stay
            // inside the model directory.
            for shard in &shard_files {
                let relative = Path::new(shard);
                let inside = relative.components().next().is_some()
                    && relative
                        .components()
                        .all(|c| matches!(c, Component::Normal(_)));
                if !inside {
                    return Err(json_error(
                        &index_path,
                        format!(
                            "shard path {shard:?} is not a relative path inside the model directory"
                        ),
                    ));
                }
            }

            for shard in shard_files {
                self.load_file(model_dir.join(&shard))?;
            }
            return Ok(());
        }

        let primary = model_dir.join("model.safetensors");
        if primary.exists() {
            return self.load_file(primary);
        }

        let consolidated = model_dir.join("consolidated.safetensors");
        if consolidated.exists() {
            return self.load_file(consolidated);
        }

        Err(LoaderError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "no model.safetensors, consolidated.safetensors, or model.safetensors.index.json found",
        )))
    }

    /// Names of every tensor in the loaded files, in no particular order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        let packed = self
            .pack
            .iter()
            .flat_map(pack::PackFile::tensor_names)
            .filter(|name| !self.weight_map.contains_key(*name));
        self.weight_map.keys().map(String::as_str).chain(packed)
    }

    /// The names of the tensors read so far, sorted: a test checks with it
    /// that a model build uses every weight of a checkpoint.
    pub fn tensors_read(&self) -> Vec<String> {
        let read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        read.iter().cloned().collect()
    }

    /// Returns the shape and dtype of a tensor, or `None` when no loaded file
    /// holds it; use it to probe for optional tensors.
    ///
    /// # Errors
    ///
    /// If the file that holds the tensor no longer parses.
    pub fn get_tensor_info(&self, name: &str) -> Result<Option<TensorMetadata>, LoaderError> {
        let Some(filename) = self.weight_map.get(name) else {
            return Ok(self.pack.as_ref().and_then(|pack| pack.info(name)).map(
                |(shape, dtype)| TensorMetadata {
                    shape: shape.to_vec(),
                    dtype,
                },
            ));
        };
        let mmap = self
            .mmaps
            .get(filename)
            .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))?;
        let st = SafeTensors::deserialize(mmap)?;
        let view = st.tensor(name)?;
        Ok(Some(TensorMetadata {
            shape: view.shape().to_vec(),
            dtype: view.dtype(),
        }))
    }

    /// Returns the shape and dtype of a tensor.
    ///
    /// # Errors
    ///
    /// [`LoaderError::MissingWeight`] when no loaded file holds it, or the
    /// parse error of the file that does.
    pub fn get_tensor_metadata(&self, name: &str) -> Result<TensorMetadata, LoaderError> {
        self.get_tensor_info(name)?
            .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))
    }

    // We can't return TensorView because it borrows from local mmap variable inside function
    // We must pass a closure or return raw data copy.
    // For our usage: We want to upload to GPU immediately.
    /// Calls `callback` with the raw bytes and shape of a tensor.
    ///
    /// Afterwards the memory pages that hold only this tensor's bytes are
    /// released from the process (on Unix), so a model load does not keep
    /// the whole file resident; reading the tensor again faults them back
    /// in from the file.
    ///
    /// # Errors
    ///
    /// If no loaded file holds the tensor, the file no longer parses, or the
    /// kernel refuses to release the pages.
    pub fn read_bytes<F>(&self, name: &str, callback: F) -> Result<(), LoaderError>
    where
        F: FnOnce(&[u8], &[usize]),
    {
        if let Some(filename) = self.weight_map.get(name) {
            self.note_read(name);
            let mmap = self
                .mmaps
                .get(filename)
                .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))?;
            let st = SafeTensors::deserialize(mmap)?;
            let view = st.tensor(name)?;
            callback(view.data(), view.shape());
            release::release(mmap, view.data()).map_err(|e| {
                LoaderError::Io(std::io::Error::new(
                    e.kind(),
                    format!("cannot release the pages of {name} ({filename}): {e}"),
                ))
            })
        } else if let Some(pack) = &self.pack {
            self.note_read(name);
            pack.read_shared(name, callback)
        } else {
            Err(LoaderError::MissingWeight(name.to_string()))
        }
    }

    /// Reads `count` elements of an F32, F16 or BF16 tensor, starting at the
    /// element `first` of its row-major order, as `f32`. A large tensor, such
    /// as the fused experts of a layer, is read in part and not whole.
    ///
    /// # Errors
    ///
    /// If the tensor is missing, has another dtype, or has fewer elements.
    pub fn read_f32_range(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Vec<f32>, LoaderError> {
        let meta = self.get_tensor_metadata(name)?;
        let width = match meta.dtype {
            safetensors::Dtype::F32 => 4,
            safetensors::Dtype::F16 | safetensors::Dtype::BF16 => 2,
            other => {
                return Err(LoaderError::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: format!("{other:?}"),
                })
            }
        };
        let total: usize = meta.shape.iter().product();
        let end = first.checked_add(count).filter(|end| *end <= total);
        let Some(end) = end else {
            return Err(LoaderError::InvalidTensorLength {
                name: name.to_string(),
                expected: first.saturating_add(count).saturating_mul(width),
                actual: total * width,
            });
        };
        let mut out = Vec::new();
        self.read_bytes(name, |bytes, _| {
            let Some(part) = bytes.get(first * width..end * width) else {
                return;
            };
            out = match meta.dtype {
                safetensors::Dtype::F32 => part
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect(),
                safetensors::Dtype::F16 => part
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
                    .collect(),
                _ => part
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                    .collect(),
            };
        })?;
        if out.len() != count {
            return Err(LoaderError::InvalidTensorLength {
                name: name.to_string(),
                expected: count * width,
                actual: out.len() * width,
            });
        }
        Ok(out)
    }

    /// Reads an F32, F16 or BF16 tensor as `f32` values plus its shape.
    pub fn read_f32_tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), LoaderError> {
        // A linear weight of a pack is stored as f16 `[in, out]`: widen it
        // and put it back in the `[out, in]` order every other source has.
        if let Some(pack) = self
            .pack
            .as_ref()
            .filter(|pack| pack.is_linear(name) && !self.weight_map.contains_key(name))
        {
            let mut result = None;
            let found = pack.read_linear(name, |bytes, shape| {
                if let [inner, outer] = shape[..] {
                    let mut out = vec![0.0f32; bytes.len() / 2];
                    for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        let value = half::f16::from_bits(u16::from_le_bytes(*chunk)).to_f32();
                        if let (Some(row), Some(col)) = (i.checked_div(outer), i.checked_rem(outer))
                        {
                            if let Some(slot) = out.get_mut(col * inner + row) {
                                *slot = value;
                            }
                        }
                    }
                    result = Some((out, vec![outer, inner]));
                }
            })?;
            if found {
                self.note_read(name);
            }
            return result.ok_or_else(|| LoaderError::MissingWeight(name.to_string()));
        }
        let meta = self.get_tensor_metadata(name)?;
        // Check the dtype before allocating: a large tensor of an unsupported
        // dtype must not reserve memory only to be rejected.
        if !matches!(
            meta.dtype,
            safetensors::Dtype::F32 | safetensors::Dtype::F16 | safetensors::Dtype::BF16
        ) {
            return Err(LoaderError::UnsupportedDtype {
                name: name.to_string(),
                dtype: format!("{:?}", meta.dtype),
            });
        }
        let numel: usize = meta.shape.iter().product();
        let mut out = Vec::new();
        let mut actual_len = 0usize;

        self.read_bytes(name, |bytes, shape| {
            debug_assert_eq!(shape, meta.shape.as_slice());
            actual_len = bytes.len();
            if let Some(values) = widen_to_f32(bytes, meta.dtype, numel) {
                out = values;
            }
        })?;

        let expected_len = match meta.dtype {
            safetensors::Dtype::F32 => numel * 4,
            safetensors::Dtype::F16 | safetensors::Dtype::BF16 => numel * 2,
            _ => {
                return Err(LoaderError::UnsupportedDtype {
                    name: name.to_string(),
                    dtype: format!("{:?}", meta.dtype),
                })
            }
        };

        if out.len() != numel {
            let actual = match meta.dtype {
                safetensors::Dtype::F32 => actual_len,
                safetensors::Dtype::F16 | safetensors::Dtype::BF16 => actual_len,
                _ => 0,
            };
            return Err(LoaderError::InvalidTensorLength {
                name: name.to_string(),
                expected: expected_len,
                actual,
            });
        }

        Ok((out, meta.shape))
    }

    /// Reads `<name>.weight`, `.scales` and `.biases` and uploads them as one quantized GPU tensor.
    pub fn upload_quantized(
        &self,
        name: &str,
        ctx: &Arc<ferrotensor_backend::WgpuContext>,
        engine: &ferrotensor_backend::ComputeEngine,
    ) -> Result<UnifiedTensor, LoaderError> {
        let weight_name = format!("{}.weight", name);
        let scales_name = format!("{}.scales", name);
        let biases_name = format!("{}.biases", name);

        if !self.weight_map.contains_key(&weight_name) {
            return Err(LoaderError::MissingWeight(weight_name));
        }

        // 1. Get Host Data
        let mut q_data: Vec<u8> = Vec::new();
        let mut q_shape: Vec<usize> = Vec::new();
        self.read_bytes(&weight_name, |data, shape| {
            q_data = data.to_vec();
            q_shape = shape.to_vec();
        })?;

        let mut s_data: Vec<u8> = Vec::new();
        self.read_bytes(&scales_name, |data, _| s_data = data.to_vec())?;

        let mut b_data: Vec<u8> = Vec::new();
        self.read_bytes(&biases_name, |data, _| b_data = data.to_vec())?;

        // 2. Upload to GPU buffers using UnifiedTensor (or raw create using backend's re-exported wgpu)
        // For simplicity, we'll convert to f32 slices where appropriate
        // Here we assume scales and biases are f32 already in safetensors
        let s_floats = le_bytes_to_f32(&scales_name, &s_data)?;
        let b_floats = le_bytes_to_f32(&biases_name, &b_data)?;

        let s_tensor = UnifiedTensor::new(ctx, &s_floats, &[s_floats.len()]);
        let b_tensor = UnifiedTensor::new(ctx, &b_floats, &[b_floats.len()]);

        // For quantized weights, we need a u8 buffer. The dequant kernel reads u32 (4 u8s packed).
        // For now, let's just wrap it in a storage buffer.
        let q_buf = ctx
            .device
            .create_buffer(&ferrotensor_backend::wgpu::BufferDescriptor {
                label: Some("Q Weight"),
                size: q_data.len() as u64,
                usage: ferrotensor_backend::wgpu::BufferUsages::STORAGE
                    | ferrotensor_backend::wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        ctx.queue.write_buffer(&q_buf, 0, &q_data);
        ctx.note_upload(q_data.len() as u64);
        // Dropped once the dequantize dispatch below is recorded.
        ctx.memory().count_dispatch_buffer(q_buf.size());

        // 3. Output Tensor (FP32)
        let out_tensor = UnifiedTensor::empty(ctx, &q_shape);

        // 4. Dispatch Dequant
        engine.affine_dequantize(
            ctx,
            &q_buf,
            s_tensor.buffer(),
            b_tensor.buffer(),
            &out_tensor,
        );

        Ok(out_tensor)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn le_bytes_to_f32_reads_whole_values() {
        let bytes: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(le_bytes_to_f32("s", &bytes).unwrap(), vec![1.5, -2.0]);
        assert!(le_bytes_to_f32("s", &[]).unwrap().is_empty());
    }

    /// A safetensors file holding one F32 tensor `a` of shape `[1]`.
    fn one_tensor_file() -> Vec<u8> {
        let header = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        bytes
    }

    #[test]
    fn a_probe_tells_an_absent_tensor_from_a_corrupt_file() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-probe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("model.safetensors");
        let corrupt = dir.join("corrupt.safetensors");
        let full = one_tensor_file();
        std::fs::write(&good, &full).unwrap();
        // The header length still says the whole header, but the file ends
        // halfway through it.
        std::fs::write(&corrupt, &full[..20]).unwrap();

        let mut weights = WeightsContext::new();
        weights.load_file(&good).unwrap();
        let a = weights.get_tensor_info("a").unwrap().unwrap();
        assert_eq!((a.shape, a.dtype), (vec![1], safetensors::Dtype::F32));
        assert!(weights.get_tensor_info("a.bias").unwrap().is_none());
        assert!(matches!(
            weights.get_tensor_metadata("a.bias"),
            Err(LoaderError::MissingWeight(name)) if name == "a.bias"
        ));

        let load = WeightsContext::new().load_file(&corrupt);
        assert!(matches!(load, Err(LoaderError::Safetensors(_))), "{load:?}");
        // The indexed file is replaced by the corrupt one, as when a
        // checkpoint changes on disk after it was loaded.
        let corrupt_map = ModelLoader::load_safetensors(&corrupt).unwrap();
        weights
            .mmaps
            .insert("model.safetensors".to_string(), corrupt_map);
        let probe = weights.get_tensor_info("a");
        assert!(
            matches!(probe, Err(LoaderError::Safetensors(_))),
            "{probe:?}"
        );
        assert!(matches!(
            weights.get_tensor_metadata("a"),
            Err(LoaderError::Safetensors(_))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eos_token_id_reads_one_id_a_list_or_nothing() {
        let sizes = r#""hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 32"#;
        for (eos, want) in [
            (r#", "eos_token_id": 2"#, vec![2]),
            (r#", "eos_token_id": [2, 7]"#, vec![2, 7]),
            (r#", "eos_token_id": null"#, vec![]),
            ("", vec![]),
        ] {
            let config: Lfm2Config = serde_json::from_str(&format!("{{{sizes}{eos}}}")).unwrap();
            assert_eq!(config.eos_token_ids, want, "{eos}");
        }
        let bad = format!(r#"{{{sizes}, "eos_token_id": "</s>"}}"#);
        assert!(serde_json::from_str::<Lfm2Config>(&bad).is_err());
    }

    #[test]
    fn widening_on_cores_gives_every_value_as_the_one_at_a_time_reading() {
        use super::{widen_to_f32, WIDEN_PER_THREAD};
        use safetensors::Dtype;
        // Several runs with a ragged end; an odd step visits every 16-bit
        // pattern (NaN payloads, subnormals, infinities) many times.
        let n = 3 * WIDEN_PER_THREAD + 7;
        let halves: Vec<u8> = (0..n)
            .flat_map(|i| ((i * 40_503) as u16).to_le_bytes())
            .collect();
        let f16 = widen_to_f32(&halves, Dtype::F16, n).unwrap();
        let bf16 = widen_to_f32(&halves, Dtype::BF16, n).unwrap();
        for (i, c) in halves.as_chunks::<2>().0.iter().enumerate() {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            assert_eq!(
                f16[i].to_bits(),
                half::f16::from_bits(bits).to_f32().to_bits(),
                "f16 value {i}"
            );
            assert_eq!(
                bf16[i].to_bits(),
                half::bf16::from_bits(bits).to_f32().to_bits(),
                "bf16 value {i}"
            );
        }
        let words: Vec<u8> = (0..n as u64)
            .flat_map(|i| ((i.wrapping_mul(2_654_435_761) >> 3) as u32).to_le_bytes())
            .collect();
        let f32s = widen_to_f32(&words, Dtype::F32, n).unwrap();
        for (i, c) in words.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(f32s[i].to_bits(), u32::from_le_bytes(*c), "f32 value {i}");
        }
        // One thread for a small tensor, nothing for none.
        assert_eq!(
            widen_to_f32(&[0x00, 0x3c, 0x00, 0xc0], Dtype::F16, 2),
            Some(vec![1.0, -2.0])
        );
        assert_eq!(widen_to_f32(&[], Dtype::BF16, 0), Some(vec![]));
        // A partial or extra value, or another type, gives nothing.
        assert_eq!(widen_to_f32(&[0u8; 6], Dtype::F16, 4), None);
        assert_eq!(widen_to_f32(&[0u8; 8], Dtype::F32, 1), None);
        assert_eq!(widen_to_f32(&[0u8; 4], Dtype::I32, 1), None);
    }

    /// The `config.json` of the small XLM-RoBERTa test model.
    const XLMR_TINY_CONFIG: &str = r#"{
        "add_cross_attention": false,
        "architectures": ["XLMRobertaModel"],
        "attention_probs_dropout_prob": 0.0,
        "bos_token_id": 0,
        "classifier_dropout": null,
        "dtype": "float32",
        "eos_token_id": 2,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.0,
        "hidden_size": 32,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "is_decoder": false,
        "layer_norm_eps": 1e-05,
        "max_position_embeddings": 66,
        "model_type": "xlm-roberta",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "pad_token_id": 1,
        "tie_word_embeddings": true,
        "transformers_version": "5.20.2",
        "type_vocab_size": 1,
        "use_cache": true,
        "vocab_size": 120
    }"#;

    /// The `config.json` of BAAI/bge-m3.
    const BGE_M3_CONFIG: &str = r#"{
        "architectures": ["XLMRobertaModel"],
        "attention_probs_dropout_prob": 0.1,
        "bos_token_id": 0,
        "classifier_dropout": null,
        "eos_token_id": 2,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": 1024,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "layer_norm_eps": 1e-05,
        "max_position_embeddings": 8194,
        "model_type": "xlm-roberta",
        "num_attention_heads": 16,
        "num_hidden_layers": 24,
        "output_past": true,
        "pad_token_id": 1,
        "position_embedding_type": "absolute",
        "torch_dtype": "float32",
        "transformers_version": "4.33.0",
        "type_vocab_size": 1,
        "use_cache": true,
        "vocab_size": 250002
    }"#;

    #[test]
    fn the_small_xlmr_config_gives_its_encoder_keys() {
        let origin = Path::new("xlmr-tiny/config.json");
        let c = ModelLoader::config_from_bytes(origin, XLMR_TINY_CONFIG.as_bytes()).unwrap();
        assert_eq!(c.model_type.as_deref(), Some("xlm-roberta"));
        assert_eq!(
            (c.hidden_size, c.intermediate_size, c.num_attention_heads),
            (32, 64, 4)
        );
        assert_eq!((c.num_hidden_layers, c.vocab_size), (2, 120));
        assert_eq!(c.max_position_embeddings, Some(66));
        assert_eq!(c.norm_eps, 1e-5);
        assert_eq!(c.pad_token_id, Some(1));
        assert_eq!(c.type_vocab_size, Some(1));
        assert_eq!(c.position_embedding_type, None);
        assert_eq!(c.is_decoder, Some(false));
        assert_eq!(c.add_cross_attention, Some(false));
        assert_eq!(c.hidden_act.as_deref(), Some("gelu"));
        assert_eq!(c.num_key_value_heads, None);
        assert_eq!(c.tie_word_embeddings, Some(true));
    }

    #[test]
    fn the_bge_m3_config_gives_its_encoder_keys() {
        let origin = Path::new("bge-m3/config.json");
        let c = ModelLoader::config_from_bytes(origin, BGE_M3_CONFIG.as_bytes()).unwrap();
        assert_eq!(c.model_type.as_deref(), Some("xlm-roberta"));
        assert_eq!(
            (c.hidden_size, c.intermediate_size, c.num_attention_heads),
            (1024, 4096, 16)
        );
        assert_eq!((c.num_hidden_layers, c.vocab_size), (24, 250_002));
        assert_eq!(c.max_position_embeddings, Some(8194));
        assert_eq!(c.norm_eps, 1e-5);
        assert_eq!(c.pad_token_id, Some(1));
        assert_eq!(c.type_vocab_size, Some(1));
        assert_eq!(c.position_embedding_type.as_deref(), Some("absolute"));
        assert_eq!(c.is_decoder, None);
        assert_eq!(c.add_cross_attention, None);
    }

    #[test]
    fn an_encoder_config_without_layer_norm_eps_gets_1e_minus_12() {
        let origin = Path::new("model/config.json");
        let sizes = r#""hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 32"#;
        let read = |extra: &str| {
            let text = format!("{{{sizes}, {extra}}}");
            ModelLoader::config_from_bytes(origin, text.as_bytes())
                .unwrap()
                .norm_eps
        };
        for model_type in ["bert", "roberta", "xlm-roberta"] {
            let kind = format!(r#""model_type": "{model_type}""#);
            assert_eq!(read(&kind), 1e-12_f32, "{model_type}");
            assert_eq!(
                read(&format!(r#"{kind}, "layer_norm_eps": 3e-7"#)),
                3e-7_f32,
                "{model_type}"
            );
        }
        // A decoder keeps the old default of 1e-5, with the key or without.
        assert_eq!(read(r#""model_type": "llama""#), 1e-5_f32);
        assert_eq!(read(r#""model_type": "gpt2""#), 1e-5_f32);
        assert_eq!(read(r#""rope_theta": 10000.0"#), 1e-5_f32);
        assert_eq!(
            read(r#""model_type": "llama", "rms_norm_eps": 2e-6"#),
            2e-6_f32
        );
    }

    #[test]
    fn bert_layer_norm_eps_lands_in_norm_eps() {
        let sizes = r#""hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 32"#;
        let bert: Lfm2Config =
            serde_json::from_str(&format!(r#"{{{sizes}, "layer_norm_eps": 1e-12}}"#)).unwrap();
        assert_eq!(bert.norm_eps, 1e-12_f32);
        // Without the key the default stays 1e-5, and the older names still work.
        let none: Lfm2Config = serde_json::from_str(&format!("{{{sizes}}}")).unwrap();
        assert_eq!(none.norm_eps, 1e-5);
        let gpt2: Lfm2Config =
            serde_json::from_str(&format!(r#"{{{sizes}, "layer_norm_epsilon": 1e-6}}"#)).unwrap();
        assert_eq!(gpt2.norm_eps, 1e-6_f32);
        let rms: Lfm2Config =
            serde_json::from_str(&format!(r#"{{{sizes}, "rms_norm_eps": 2e-6}}"#)).unwrap();
        assert_eq!(rms.norm_eps, 2e-6_f32);
        // An absent encoder key stays None.
        assert_eq!(
            (none.pad_token_id, none.type_vocab_size, none.is_decoder),
            (None, None, None)
        );
    }

    #[test]
    fn le_bytes_to_f32_rejects_a_partial_value() {
        let err = le_bytes_to_f32("layer.scales", &[0u8; 6]).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidTensorLength { .. }));
        assert!(err.to_string().contains("layer.scales"), "{err}");
    }
}
