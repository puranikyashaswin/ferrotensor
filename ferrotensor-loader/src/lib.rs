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
use std::io::BufReader;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use thiserror::Error;

pub mod admission;
pub mod chat_template;
pub mod draft_config;
pub mod expert_store;
pub mod muse_config;
pub mod nocache;
pub mod pack;
pub mod q4pack;
pub mod q8side;
pub mod qwen4_config;
pub mod qwen4_names;
mod release;
pub mod tokenizer;
pub use tokenizer::{argmax, ChatTemplate, Sampler, Tokenizer};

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
    /// A safetensors file (single or sharded) is damaged or truncated.
    #[error("damaged or truncated safetensors file {}: {source}; download it again", path.display())]
    CorruptSafetensors {
        /// Path of the damaged file.
        path: PathBuf,
        /// Underlying safetensors parse error.
        #[source]
        source: safetensors::SafeTensorError,
    },
    /// Failure parsing a JSON file.
    #[error("JSON Error: {0}")]
    Json(#[from] serde_json::Error),
    /// A FerroPack file that is damaged, changed or not understood.
    #[error("{0}")]
    Pack(#[from] pack::PackError),
    /// A chat template that could not be parsed or run.
    #[error("Chat template error: {0}")]
    Template(#[from] chat_template::TemplateError),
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
    #[serde(default)]
    pub mode: Option<String>,
}

/// Model hyperparameters read from `config.json` (Llama and LFM2 layouts).
#[derive(Debug, Deserialize, Clone)]
pub struct Lfm2Config {
    /// Width of the residual stream (`n_embd` in GPT-2 configs).
    #[serde(alias = "n_embd")]
    pub hidden_size: usize,
    /// Width of the feed-forward (MLP) hidden layer. GPT-2 calls it `n_inner`
    /// and leaves it `null` for four times the hidden size; GPT-Neo leaves
    /// `intermediate_size` absent or `null` for four times the hidden size;
    /// OPT calls it `ffn_dim` and defaults to 3072.
    /// [`ModelLoader::load_config`] fills those in, so a config parsed any
    /// other way has 0 here. Another family without the key fails validation.
    #[serde(
        default,
        alias = "n_inner",
        alias = "ffn_dim",
        deserialize_with = "zero_if_null"
    )]
    pub intermediate_size: usize,
    /// Number of attention heads (`n_head` in GPT-2; `num_heads` in GPT-Neo,
    /// mapped by [`ModelLoader::config_from_bytes`]).
    #[serde(alias = "n_head")]
    pub num_attention_heads: usize,
    /// Number of transformer layers (`n_layer` in GPT-2; `num_layers` in
    /// GPT-Neo, mapped by [`ModelLoader::config_from_bytes`]).
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: usize,
    /// Number of tokens in the vocabulary.
    pub vocab_size: usize,
    /// Epsilon added inside RMSNorm, or inside LayerNorm for GPT-2
    /// (`layer_norm_epsilon`); defaults to 1e-5.
    #[serde(
        default = "default_norm_eps",
        alias = "rms_norm_eps",
        alias = "layer_norm_epsilon"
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
    /// Quantization settings, present for MLX quantized checkpoints.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Quantization settings from Hugging Face configs (GPTQ, AWQ,
    /// bitsandbytes, FP8, and similar pre-quantized checkpoints).
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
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
    /// Granite: multiplier applied to token embeddings (`1.0` when absent).
    #[serde(default)]
    pub embedding_multiplier: Option<f32>,
    /// Granite: multiplier applied to attention and MLP outputs before adding
    /// to the residual stream (`1.0` when absent).
    #[serde(default)]
    pub residual_multiplier: Option<f32>,
    /// Granite: attention score scale replacing `1 / sqrt(head_dim)` (`1.0`
    /// when absent in `GraniteConfig`).
    #[serde(default)]
    pub attention_multiplier: Option<f32>,
    /// Granite: divisor applied to `lm_head` logits (`1.0` when absent).
    #[serde(default)]
    pub logits_scaling: Option<f32>,
    /// SmolLM3: per-layer RoPE flags (`1` = RoPE, `0` = NoPE).
    #[serde(default)]
    pub no_rope_layers: Option<Vec<i64>>,
    /// SmolLM3: interval used to derive `no_rope_layers` when omitted (`4` in
    /// `transformers`).
    #[serde(default)]
    pub no_rope_layer_interval: Option<usize>,
    /// OPT: whether to apply LayerNorm before attention and MLP (default
    /// `true`; `false` is post-LN and is refused).
    #[serde(default)]
    pub do_layer_norm_before: Option<bool>,
    /// OPT: word embedding projection width (defaults to `hidden_size`; a
    /// different value is refused).
    #[serde(default)]
    pub word_embed_proj_dim: Option<usize>,
    /// OPT: whether attention and MLP linear layers carry a bias (default
    /// `true`).
    #[serde(default)]
    pub enable_bias: Option<bool>,
    /// OPT: whether LayerNorm has learnable weight and bias (default `true`;
    /// `false` is refused).
    #[serde(default)]
    pub layer_norm_elementwise_affine: Option<bool>,
    /// OPT: whether the final LayerNorm is omitted (default `false`; `true`
    /// is refused).
    #[serde(default, rename = "_remove_final_layer_norm")]
    pub remove_final_layer_norm: Option<bool>,
    /// OPT: layer drop probability (default `0.0`; non-zero values are
    /// refused).
    #[serde(default)]
    pub layerdrop: Option<f32>,
    /// GPT-Neo: sliding window size for `"local"` attention layers (default
    /// `256`). Filled by [`ModelLoader::config_from_bytes`] for `gpt_neo`
    /// only so other families ignore the key regardless of type.
    #[serde(skip)]
    pub window_size: Option<usize>,
    /// GPT-Neo: grouped attention layout such as
    /// `[[["global", "local"], 12]]`. `transformers` derives
    /// `attention_layers` from it.
    #[serde(default)]
    pub attention_types: Option<serde_json::Value>,
    /// GPT-NeoX: fraction of each head rotated by RoPE (`rotary_pct`, default
    /// `0.25`). Filled by [`ModelLoader::config_from_bytes`] for `gpt_neox`
    /// only so other families ignore the key.
    #[serde(skip)]
    pub rotary_pct: Option<f64>,
    /// GPT-NeoX: legacy RoPE base frequency (`rotary_emb_base`, default
    /// `10000.0`). Filled by [`ModelLoader::config_from_bytes`] for `gpt_neox`
    /// only so other families ignore the key.
    #[serde(skip)]
    pub rotary_emb_base: Option<f64>,
    /// GPT-NeoX and StableLM: whether attention and MLP run in parallel from
    /// the same residual input (default `true` for `gpt_neox`, `false` for
    /// `stablelm`). Filled by [`ModelLoader::config_from_bytes`] for
    /// `gpt_neox` and `stablelm` only.
    #[serde(skip)]
    pub use_parallel_residual: Option<bool>,
    /// GPT-NeoX and OLMo 2: whether attention projections carry a bias
    /// (default `true` for `gpt_neox`, `false` for `olmo2`). Filled by
    /// [`ModelLoader::config_from_bytes`] for `gpt_neox` and `olmo2` only.
    #[serde(skip)]
    pub attention_bias: Option<bool>,
    /// BLOOM: whether to add the residual connection after LayerNorm (default
    /// `false`; `true` is refused). Filled by
    /// [`ModelLoader::config_from_bytes`] for `bloom` only.
    #[serde(skip)]
    pub apply_residual_connection_post_layernorm: Option<bool>,
    /// StarCoder2: whether attention and MLP linear layers carry a bias
    /// (default `true`). Filled by [`ModelLoader::config_from_bytes`] for
    /// `starcoder2` only so other families ignore the key.
    #[serde(skip)]
    pub use_bias: Option<bool>,
    /// StarCoder2: optional `norm_type` field found in released checkpoints
    /// (`"layer_norm"`). Filled by [`ModelLoader::config_from_bytes`] for
    /// `starcoder2` only.
    #[serde(skip)]
    pub norm_type: Option<String>,
    /// StarCoder2: optional `mlp_type` field found in released checkpoints
    /// (`"default"`). Filled by [`ModelLoader::config_from_bytes`] for
    /// `starcoder2` only.
    #[serde(skip)]
    pub mlp_type: Option<String>,
    /// Phi and StableLM: fraction of each head rotated by RoPE
    /// (`partial_rotary_factor`, default `0.5` for `phi`, `0.25` for
    /// `stablelm`). Filled by [`ModelLoader::config_from_bytes`] for `phi`
    /// and `stablelm` only so other families ignore the key.
    #[serde(skip)]
    pub partial_rotary_factor: Option<f64>,
    /// Phi and StableLM: whether per-head LayerNorm is applied to queries and
    /// keys (`qk_layernorm`, default `false`). Filled by
    /// [`ModelLoader::config_from_bytes`] for `phi` and `stablelm` only.
    #[serde(skip)]
    pub qk_layernorm: Option<bool>,
    /// StableLM: whether `q_proj`, `k_proj` and `v_proj` carry a bias
    /// (`use_qkv_bias`, default `false`). Filled by
    /// [`ModelLoader::config_from_bytes`] for `stablelm` only so other
    /// families ignore the key.
    #[serde(skip)]
    pub use_qkv_bias: Option<bool>,
    /// Falcon: whether keys and values share one head (`multi_query`, default
    /// `true`). Filled by [`ModelLoader::config_from_bytes`] for `falcon`
    /// only so other families ignore the key.
    #[serde(skip)]
    pub multi_query: Option<bool>,
    /// Falcon: whether attention and MLP run in parallel from the same input
    /// residual (`parallel_attn`, default `true`). Filled by
    /// [`ModelLoader::config_from_bytes`] for `falcon` only.
    #[serde(skip)]
    pub parallel_attn: Option<bool>,
    /// Falcon: whether the checkpoint uses the 40B/180B decoder architecture
    /// (`new_decoder_architecture`, default `false`). Filled by
    /// [`ModelLoader::config_from_bytes`] for `falcon` only.
    #[serde(skip)]
    pub new_decoder_architecture: Option<bool>,
    /// Falcon: whether attention uses Falcon ALiBi position biases (`alibi`,
    /// default `false`). Filled by [`ModelLoader::config_from_bytes`] for
    /// `falcon` only.
    #[serde(skip)]
    pub alibi: Option<bool>,
    /// Falcon: whether linear layers carry a bias (`bias`, default `false`).
    /// Filled by [`ModelLoader::config_from_bytes`] for `falcon` only so
    /// other families ignore the key.
    #[serde(skip)]
    pub bias: Option<bool>,
    /// Falcon: number of LayerNorms in a parallel attention block
    /// (`num_ln_in_parallel_attn`, absent/null means 1 for the 7b form).
    /// Filled by [`ModelLoader::config_from_bytes`] for `falcon` only.
    #[serde(skip)]
    pub num_ln_in_parallel_attn: Option<usize>,
}

impl Lfm2Config {
    /// Adds the end tokens that the text of a `generation_config.json` names
    /// and that [`eos_token_ids`](Self::eos_token_ids) does not hold yet.
    ///
    /// # Errors
    ///
    /// If the text is not JSON or its `eos_token_id` is no id or list of ids.
    pub fn add_end_tokens(&mut self, generation_config: &[u8]) -> Result<(), serde_json::Error> {
        #[derive(Deserialize)]
        struct EndTokens {
            #[serde(default, deserialize_with = "one_or_more_ids")]
            eos_token_id: Vec<u32>,
        }
        let more: EndTokens = serde_json::from_slice(generation_config)?;
        for id in more.eos_token_id {
            if !self.eos_token_ids.contains(&id) {
                self.eos_token_ids.push(id);
            }
        }
        Ok(())
    }

    /// Short description of a pre-quantized checkpoint's quantization settings
    /// from `quantization` or `quantization_config`, or `None` for an
    /// unquantized checkpoint.
    #[must_use]
    pub fn pre_quantized_description(&self) -> Option<String> {
        if let Some(q) = &self.quantization {
            return Some(match &q.mode {
                Some(mode) => format!("{}-bit {mode} (group_size {})", q.bits, q.group_size),
                None => format!("{}-bit (group_size {})", q.bits, q.group_size),
            });
        }
        let qc = self.quantization_config.as_ref().filter(|v| !v.is_null())?;
        let Some(obj) = qc.as_object() else {
            return Some("quantization_config".to_string());
        };
        let method = obj
            .get("quant_method")
            .and_then(serde_json::Value::as_str)
            .or_else(|| obj.get("mode").and_then(serde_json::Value::as_str));
        let bits = obj
            .get("bits")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                obj.get("load_in_4bit")
                    .and_then(serde_json::Value::as_bool)
                    .filter(|&b| b)
                    .map(|_| 4)
            })
            .or_else(|| {
                obj.get("load_in_8bit")
                    .and_then(serde_json::Value::as_bool)
                    .filter(|&b| b)
                    .map(|_| 8)
            });
        Some(match (method, bits) {
            (Some(method), Some(bits)) => format!("{method} ({bits}-bit)"),
            (Some(method), None) => method.to_string(),
            (None, Some(bits)) => format!("{bits}-bit"),
            (None, None) => "quantization_config".to_string(),
        })
    }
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
    /// Fraction of each attention head rotated by RoPE (GPT-NeoX).
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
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
    // GPT-Neo leaves `intermediate_size` out or null for four times the hidden
    // size and defaults `max_position_embeddings` to 2048.
    // OPT defaults `ffn_dim` to 3072 and `max_position_embeddings` to 2048.
    match config.model_type.as_deref() {
        Some("gpt2") if config.intermediate_size == 0 => {
            config.intermediate_size = config.hidden_size.saturating_mul(4);
        }
        Some("gpt_neo") => {
            if config.intermediate_size == 0 {
                config.intermediate_size = config.hidden_size.saturating_mul(4);
            }
            if config.max_position_embeddings.is_none() {
                config.max_position_embeddings = Some(2048);
            }
        }
        Some("gpt_neox") => {
            if config.intermediate_size == 0 {
                config.intermediate_size = 24576;
            }
            if config.max_position_embeddings.is_none() {
                config.max_position_embeddings = Some(2048);
            }
        }
        Some("opt") => {
            if config.intermediate_size == 0 {
                config.intermediate_size = 3072;
            }
            if config.max_position_embeddings.is_none() {
                config.max_position_embeddings = Some(2048);
            }
        }
        Some("bloom") => {
            if config.intermediate_size == 0 {
                config.intermediate_size = config.hidden_size.saturating_mul(4);
            }
            if config.tie_word_embeddings.is_none() {
                config.tie_word_embeddings = Some(true);
            }
        }
        _ => {}
    }
    validate_config(path, &config)?;
    Ok(config)
}

#[derive(Deserialize)]
struct ModelTypePeek {
    #[serde(default)]
    model_type: Option<String>,
}

fn model_type_of_bytes(bytes: &[u8]) -> Option<String> {
    serde_json::from_slice::<ModelTypePeek>(bytes)
        .ok()
        .and_then(|p| p.model_type)
}

fn json_values_equal(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

fn rename_alias(
    origin: &Path,
    obj: &mut serde_json::Map<String, serde_json::Value>,
    alias: &str,
    canonical: &str,
) -> Result<(), LoaderError> {
    if let Some(alias_val) = obj.remove(alias) {
        match obj.get(canonical) {
            Some(canon_val) if !json_values_equal(canon_val, &alias_val) => {
                return Err(json_error(
                    origin,
                    format!("{alias} ({alias_val}) conflicts with {canonical} ({canon_val})"),
                ));
            }
            Some(_) => {}
            None => {
                obj.insert(canonical.to_string(), alias_val);
            }
        }
    }
    Ok(())
}

/// Drops the names of a setting that `transformers` 5.27.1 ignores for the
/// family, where the file also has the name it reads, and says whether there
/// were any. StarCoder2 7B gives `hidden_act` and `activation_function` with
/// different values. A setting that has one name is left as it is.
fn drop_ignored_names(obj: &mut serde_json::Map<String, serde_json::Value>) -> bool {
    let model_type = obj.get("model_type").and_then(serde_json::Value::as_str);
    let (activation, width) = match model_type {
        Some("gpt2") => ("activation_function", "n_inner"),
        Some("opt") => ("activation_function", "ffn_dim"),
        Some("gpt_neo") => ("activation_function", "intermediate_size"),
        Some("falcon") => ("activation", "ffn_hidden_size"),
        _ => ("hidden_act", "intermediate_size"),
    };
    let before = obj.len();
    for (read, names) in [
        (activation, &["hidden_act", "activation_function"][..]),
        (width, &["intermediate_size", "n_inner", "ffn_dim"][..]),
    ] {
        if obj.contains_key(read) {
            obj.retain(|name, _| name == read || !names.contains(&name.as_str()));
        }
    }
    obj.len() < before
}

fn parse_opt_f64(
    origin: &Path,
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<f64>, LoaderError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value.as_f64().map(Some).ok_or_else(|| {
            json_error(
                origin,
                format!("invalid {key}: {value} (expected a number)"),
            )
        }),
    }
}

fn parse_opt_bool(
    origin: &Path,
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<bool>, LoaderError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) => value.as_bool().map(Some).ok_or_else(|| {
            json_error(
                origin,
                format!("invalid {key}: {value} (expected a boolean)"),
            )
        }),
    }
}

fn parse_opt_string(
    origin: &Path,
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Result<Option<String>, LoaderError> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => Ok(Some(s.clone())),
        Some(value) => Err(json_error(
            origin,
            format!("invalid {key}: {value} (expected a string)"),
        )),
    }
}

/// Renames GPT-Neo's `num_heads` and `num_layers` to the canonical keys and
/// reads `window_size` before the shared struct is parsed.
fn parse_gpt_neo_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    for (alias, canonical) in [
        ("num_heads", "num_attention_heads"),
        ("num_layers", "num_hidden_layers"),
    ] {
        rename_alias(origin, obj, alias, canonical)?;
    }
    drop_ignored_names(obj);
    let window_size = match obj.get("window_size") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    json_error(
                        origin,
                        format!("invalid window_size: {value} (expected a non-negative integer)"),
                    )
                })?,
        ),
    };
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    config.window_size = window_size;
    Ok(config)
}

/// Reads GPT-NeoX-specific keys (`layer_norm_eps`, `rotary_pct`,
/// `rotary_emb_base`, `use_parallel_residual`, `attention_bias`) without
/// affecting other model families, refusing conflicting spellings by name.
fn parse_gpt_neox_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    drop_ignored_names(obj);
    if let Some(ln_val) = obj.remove("layer_norm_eps") {
        if !ln_val.is_null() {
            if ln_val.as_f64().is_none() {
                return Err(json_error(
                    origin,
                    format!("invalid layer_norm_eps: {ln_val} (expected a number)"),
                ));
            }
            let mut has_canonical = false;
            for other in ["norm_eps", "rms_norm_eps", "layer_norm_epsilon"] {
                if let Some(other_val) = obj.get(other) {
                    if !json_values_equal(other_val, &ln_val) {
                        return Err(json_error(
                            origin,
                            format!(
                                "layer_norm_eps ({ln_val}) conflicts with {other} ({other_val})"
                            ),
                        ));
                    }
                    has_canonical = true;
                }
            }
            if !has_canonical {
                obj.insert("norm_eps".to_string(), ln_val);
            }
        }
    }
    let rotary_pct = parse_opt_f64(origin, obj, "rotary_pct")?;
    let rotary_emb_base = parse_opt_f64(origin, obj, "rotary_emb_base")?;
    if let (Some(base), Some(theta_val)) = (rotary_emb_base, obj.get("rope_theta")) {
        if !theta_val.is_null() && theta_val.as_f64() != Some(base) {
            return Err(json_error(
                origin,
                format!("rotary_emb_base ({base}) conflicts with rope_theta ({theta_val})"),
            ));
        }
    }
    let use_parallel_residual = parse_opt_bool(origin, obj, "use_parallel_residual")?;
    let attention_bias = parse_opt_bool(origin, obj, "attention_bias")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    config.rotary_pct = rotary_pct;
    config.rotary_emb_base = rotary_emb_base;
    config.use_parallel_residual = use_parallel_residual;
    config.attention_bias = attention_bias;
    Ok(config)
}

/// Reads BLOOM-specific keys (`n_embed`,
/// `apply_residual_connection_post_layernorm`) and fills the `transformers`
/// 5.27.1 `vocab_size` default without affecting other model families.
fn parse_bloom_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    rename_alias(origin, obj, "n_embed", "hidden_size")?;
    if obj.get("vocab_size").is_none_or(serde_json::Value::is_null) {
        obj.insert("vocab_size".to_string(), serde_json::json!(250_880));
    }
    if obj.get("n_inner").and_then(serde_json::Value::as_u64) == Some(0) {
        return Err(json_error(
            origin,
            "invalid n_inner: 0 (BLOOM always uses 4 * hidden_size)",
        ));
    }
    let apply_residual_connection_post_layernorm =
        parse_opt_bool(origin, obj, "apply_residual_connection_post_layernorm")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    config.apply_residual_connection_post_layernorm = apply_residual_connection_post_layernorm;
    Ok(config)
}

/// Reads Falcon-specific keys (`n_embed`, `n_layer`, `n_head`,
/// `ffn_hidden_size`, `activation`, `multi_query`, `parallel_attn`,
/// `new_decoder_architecture`, `alibi`, `bias`, `num_ln_in_parallel_attn`,
/// `apply_residual_connection_post_layernorm`) and fills the `transformers`
/// 5.27.1 defaults without affecting other model families, refusing
/// conflicting spellings by name.
fn parse_falcon_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    if obj
        .get("ffn_hidden_size")
        .and_then(serde_json::Value::as_u64)
        == Some(0)
    {
        return Err(json_error(
            origin,
            "invalid ffn_hidden_size: 0 (must be positive)",
        ));
    }
    if obj
        .get("intermediate_size")
        .and_then(serde_json::Value::as_u64)
        == Some(0)
    {
        return Err(json_error(
            origin,
            "invalid intermediate_size: 0 (must be positive)",
        ));
    }
    for (alias, canonical) in [
        ("n_embed", "hidden_size"),
        ("n_layer", "num_hidden_layers"),
        ("n_head", "num_attention_heads"),
    ] {
        rename_alias(origin, obj, alias, canonical)?;
    }
    for key in ["activation", "ffn_hidden_size"] {
        if obj.get(key).is_some_and(serde_json::Value::is_null) {
            obj.remove(key);
        }
    }
    drop_ignored_names(obj);
    rename_alias(origin, obj, "ffn_hidden_size", "intermediate_size")?;
    if let Some(act_val) = obj.get("activation").filter(|v| !v.is_string()) {
        return Err(json_error(
            origin,
            format!("invalid activation: {act_val} (expected a string)"),
        ));
    }
    rename_alias(origin, obj, "activation", "hidden_act")?;
    for (key, default) in [
        ("vocab_size", 65_024),
        ("hidden_size", 4_544),
        ("num_hidden_layers", 32),
        ("num_attention_heads", 71),
        ("max_position_embeddings", 2_048),
    ] {
        if obj.get(key).is_none_or(serde_json::Value::is_null) {
            obj.insert(key.to_string(), serde_json::json!(default));
        }
    }
    let multi_query = parse_opt_bool(origin, obj, "multi_query")?;
    let parallel_attn = parse_opt_bool(origin, obj, "parallel_attn")?;
    let new_decoder_architecture = parse_opt_bool(origin, obj, "new_decoder_architecture")?;
    let alibi = parse_opt_bool(origin, obj, "alibi")?;
    let bias = parse_opt_bool(origin, obj, "bias")?;
    let num_ln_in_parallel_attn = match obj.get("num_ln_in_parallel_attn") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    json_error(
                        origin,
                        format!(
                            "invalid num_ln_in_parallel_attn: {value} (expected a non-negative integer)"
                        ),
                    )
                })?,
        ),
    };
    let apply_residual_connection_post_layernorm =
        parse_opt_bool(origin, obj, "apply_residual_connection_post_layernorm")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    if config.intermediate_size == 0 {
        config.intermediate_size = config.hidden_size.saturating_mul(4);
    }
    if config.tie_word_embeddings.is_none() {
        config.tie_word_embeddings = Some(true);
    }
    if multi_query.unwrap_or(true) && !new_decoder_architecture.unwrap_or(false) {
        config.num_key_value_heads = Some(1);
    }
    config.multi_query = multi_query;
    config.parallel_attn = parallel_attn;
    config.new_decoder_architecture = new_decoder_architecture;
    config.alibi = alibi;
    config.bias = bias;
    config.num_ln_in_parallel_attn = num_ln_in_parallel_attn;
    config.apply_residual_connection_post_layernorm = apply_residual_connection_post_layernorm;
    Ok(config)
}

/// Reads StarCoder2-specific keys (`norm_epsilon`, `use_bias`, `norm_type`,
/// `mlp_type`), clears an omitted `sliding_window`, and fills the
/// `transformers` 5.27.1 defaults without affecting other model families.
fn parse_starcoder2_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    drop_ignored_names(obj);
    if let Some(eps_val) = obj.remove("norm_epsilon").filter(|v| !v.is_null()) {
        if eps_val.as_f64().is_none() {
            return Err(json_error(
                origin,
                format!("invalid norm_epsilon: {eps_val} (expected a number)"),
            ));
        }
        let mut has_canonical = false;
        for other in ["norm_eps", "rms_norm_eps", "layer_norm_epsilon"] {
            if let Some(other_val) = obj.get(other) {
                if !json_values_equal(other_val, &eps_val) {
                    return Err(json_error(
                        origin,
                        format!("norm_epsilon ({eps_val}) conflicts with {other} ({other_val})"),
                    ));
                }
                has_canonical = true;
            }
        }
        if !has_canonical {
            obj.insert("norm_eps".to_string(), eps_val);
        }
    }
    for (key, default) in [
        ("vocab_size", 49_152),
        ("hidden_size", 3_072),
        ("intermediate_size", 12_288),
        ("num_hidden_layers", 30),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 2),
        ("max_position_embeddings", 4_096),
    ] {
        if obj.get(key).is_none_or(serde_json::Value::is_null) {
            obj.insert(key.to_string(), serde_json::json!(default));
        }
    }
    let has_sliding_window = obj.contains_key("sliding_window");
    let use_bias = parse_opt_bool(origin, obj, "use_bias")?;
    let norm_type = parse_opt_string(origin, obj, "norm_type")?;
    let mlp_type = parse_opt_string(origin, obj, "mlp_type")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    if !has_sliding_window {
        config.sliding_window = None;
    }
    if config.tie_word_embeddings.is_none() {
        config.tie_word_embeddings = Some(true);
    }
    config.use_bias = use_bias;
    config.norm_type = norm_type;
    config.mlp_type = mlp_type;
    Ok(config)
}

/// Reads Phi-specific keys (`layer_norm_eps`, `partial_rotary_factor`,
/// `qk_layernorm`) and fills the `transformers` 5.27.1 defaults without
/// affecting other model families, refusing conflicting spellings by name.
fn parse_phi_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    drop_ignored_names(obj);
    if let Some(ln_val) = obj.remove("layer_norm_eps").filter(|v| !v.is_null()) {
        if ln_val.as_f64().is_none() {
            return Err(json_error(
                origin,
                format!("invalid layer_norm_eps: {ln_val} (expected a number)"),
            ));
        }
        let mut has_canonical = false;
        for other in ["norm_eps", "rms_norm_eps", "layer_norm_epsilon"] {
            if let Some(other_val) = obj.get(other) {
                if !json_values_equal(other_val, &ln_val) {
                    return Err(json_error(
                        origin,
                        format!("layer_norm_eps ({ln_val}) conflicts with {other} ({other_val})"),
                    ));
                }
                has_canonical = true;
            }
        }
        if !has_canonical {
            obj.insert("norm_eps".to_string(), ln_val);
        }
    }
    for (key, default) in [
        ("vocab_size", 51_200),
        ("hidden_size", 2_048),
        ("intermediate_size", 8_192),
        ("num_hidden_layers", 24),
        ("num_attention_heads", 32),
        ("max_position_embeddings", 2_048),
    ] {
        if obj.get(key).is_none_or(serde_json::Value::is_null) {
            obj.insert(key.to_string(), serde_json::json!(default));
        }
    }
    let partial_rotary_factor = parse_opt_f64(origin, obj, "partial_rotary_factor")?;
    let qk_layernorm = parse_opt_bool(origin, obj, "qk_layernorm")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    if let Some(top) = partial_rotary_factor {
        for (source, rope_opt) in [
            ("rope_scaling", &config.rope_scaling),
            ("rope_parameters", &config.rope_parameters),
        ] {
            if let Some(nested) = rope_opt.as_ref().and_then(|r| r.partial_rotary_factor) {
                if nested != top {
                    return Err(json_error(
                        origin,
                        format!(
                            "partial_rotary_factor ({top}) conflicts with {source}.partial_rotary_factor ({nested})"
                        ),
                    ));
                }
            }
        }
    }
    if config.tie_word_embeddings.is_none() {
        config.tie_word_embeddings = Some(false);
    }
    config.partial_rotary_factor = partial_rotary_factor;
    config.qk_layernorm = qk_layernorm;
    Ok(config)
}

/// Reads StableLM-specific keys (`layer_norm_eps`, `partial_rotary_factor`,
/// `use_qkv_bias`, `qk_layernorm`, `use_parallel_residual`) and fills the
/// `transformers` 5.27.1 defaults without affecting other model families,
/// refusing conflicting spellings by name.
fn parse_stablelm_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    drop_ignored_names(obj);
    if let Some(ln_val) = obj.remove("layer_norm_eps").filter(|v| !v.is_null()) {
        if ln_val.as_f64().is_none() {
            return Err(json_error(
                origin,
                format!("invalid layer_norm_eps: {ln_val} (expected a number)"),
            ));
        }
        let mut has_canonical = false;
        for other in ["norm_eps", "rms_norm_eps", "layer_norm_epsilon"] {
            if let Some(other_val) = obj.get(other) {
                if !json_values_equal(other_val, &ln_val) {
                    return Err(json_error(
                        origin,
                        format!("layer_norm_eps ({ln_val}) conflicts with {other} ({other_val})"),
                    ));
                }
                has_canonical = true;
            }
        }
        if !has_canonical {
            obj.insert("norm_eps".to_string(), ln_val);
        }
    }
    for (key, default) in [
        ("vocab_size", 50_304),
        ("hidden_size", 2_560),
        ("intermediate_size", 6_912),
        ("num_hidden_layers", 32),
        ("num_attention_heads", 32),
        ("num_key_value_heads", 32),
        ("max_position_embeddings", 4_096),
    ] {
        if obj.get(key).is_none_or(serde_json::Value::is_null) {
            obj.insert(key.to_string(), serde_json::json!(default));
        }
    }
    let partial_rotary_factor = parse_opt_f64(origin, obj, "partial_rotary_factor")?;
    let use_qkv_bias = parse_opt_bool(origin, obj, "use_qkv_bias")?;
    let qk_layernorm = parse_opt_bool(origin, obj, "qk_layernorm")?;
    let use_parallel_residual = parse_opt_bool(origin, obj, "use_parallel_residual")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    if let Some(top) = partial_rotary_factor {
        for (source, rope_opt) in [
            ("rope_scaling", &config.rope_scaling),
            ("rope_parameters", &config.rope_parameters),
        ] {
            if let Some(nested) = rope_opt.as_ref().and_then(|r| r.partial_rotary_factor) {
                if nested != top {
                    return Err(json_error(
                        origin,
                        format!(
                            "partial_rotary_factor ({top}) conflicts with {source}.partial_rotary_factor ({nested})"
                        ),
                    ));
                }
            }
        }
    }
    if config.tie_word_embeddings.is_none() {
        config.tie_word_embeddings = Some(false);
    }
    config.partial_rotary_factor = partial_rotary_factor;
    config.use_qkv_bias = use_qkv_bias;
    config.qk_layernorm = qk_layernorm;
    config.use_parallel_residual = use_parallel_residual;
    Ok(config)
}

/// Reads OLMo 2-specific keys (`attention_bias`) and fills the
/// `transformers` 5.27.1 defaults without affecting other model families.
fn parse_olmo2_config(origin: &Path, bytes: &[u8]) -> Result<LlamaConfig, LoaderError> {
    let mut raw: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
    let Some(obj) = raw.as_object_mut() else {
        return Err(json_error(origin, "expected a JSON object"));
    };
    drop_ignored_names(obj);
    for (key, default) in [
        ("vocab_size", 50_304),
        ("hidden_size", 4_096),
        ("intermediate_size", 11_008),
        ("num_hidden_layers", 32),
        ("num_attention_heads", 32),
        ("max_position_embeddings", 2_048),
    ] {
        if obj.get(key).is_none_or(serde_json::Value::is_null) {
            obj.insert(key.to_string(), serde_json::json!(default));
        }
    }
    let attention_bias = parse_opt_bool(origin, obj, "attention_bias")?;
    let mut config: LlamaConfig = serde_json::from_value(raw).map_err(|e| json_error(origin, e))?;
    if config.tie_word_embeddings.is_none() {
        config.tie_word_embeddings = Some(false);
    }
    config.attention_bias = attention_bias;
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
        let mut file = open_regular_file(path, Some(MAX_JSON_FILE_BYTES))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut bytes).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            ))
        })?;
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
        match model_type_of_bytes(bytes).as_deref() {
            Some("bloom") => {
                let config = parse_bloom_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("falcon") => {
                let config = parse_falcon_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("gpt_neo") => {
                let config = parse_gpt_neo_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("gpt_neox") => {
                let config = parse_gpt_neox_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("olmo2") => {
                let config = parse_olmo2_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("phi") => {
                let config = parse_phi_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("stablelm") => {
                let config = parse_stablelm_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            Some("starcoder2") => {
                let config = parse_starcoder2_config(origin, bytes)?;
                return finish_config(origin, config);
            }
            _ => {}
        }
        let mut raw: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| json_error(origin, e))?;
        // `sliding_window` defaults to 4096 for Mistral and Qwen2, but SmolLM3
        // defaults it to None when the key is absent.
        let no_window = raw.get("sliding_window").is_none();
        let mut config: LlamaConfig = if raw.as_object_mut().is_some_and(drop_ignored_names) {
            serde_json::from_value(raw)
        } else {
            serde_json::from_slice(bytes)
        }
        .map_err(|e| json_error(origin, e))?;
        if no_window && config.model_type.as_deref() == Some("smollm3") {
            config.sliding_window = None;
        }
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
        let meta = std::fs::metadata(path).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {}", path.display(), e),
            ))
        })?;
        if meta.is_file() && meta.len() == 0 {
            return Err(LoaderError::CorruptSafetensors {
                path: path.to_path_buf(),
                source: safetensors::SafeTensorError::HeaderTooSmall,
            });
        }
        let mmap = ModelLoader::load_safetensors(path)?;

        // Pre-scan to populate weight_map
        let tensors =
            SafeTensors::deserialize(&mmap).map_err(|source| LoaderError::CorruptSafetensors {
                path: path.to_path_buf(),
                source,
            })?;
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
        let load_err = load.unwrap_err();
        assert!(
            matches!(load_err, LoaderError::CorruptSafetensors { .. }),
            "{load_err:?}"
        );
        assert!(
            load_err.to_string().contains("corrupt.safetensors")
                && load_err.to_string().contains("download it again"),
            "{load_err}"
        );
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

    #[test]
    fn le_bytes_to_f32_rejects_a_partial_value() {
        let err = le_bytes_to_f32("layer.scales", &[0u8; 6]).unwrap_err();
        assert!(matches!(err, LoaderError::InvalidTensorLength { .. }));
        assert!(err.to_string().contains("layer.scales"), "{err}");
    }

    #[test]
    fn a_damaged_shard_names_the_shard_and_suggests_redownloading() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-sharded-corrupt-{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();

        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        let full = one_tensor_file();
        std::fs::write(dir.join(shard1), &full).unwrap();
        std::fs::write(dir.join(shard2), &full[..16]).unwrap();
        let index = serde_json::json!({
            "weight_map": {
                "a": shard1,
                "b": shard2,
            }
        });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();

        let err = WeightsContext::new().load_model_dir(&dir).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(shard2), "error must name damaged shard: {msg}");
        assert!(
            msg.contains("download it again"),
            "error must suggest downloading again: {msg}"
        );

        // An empty (0-byte) truncated shard also names the shard.
        std::fs::write(dir.join(shard2), b"").unwrap();
        let empty_err = WeightsContext::new().load_model_dir(&dir).unwrap_err();
        let empty_msg = empty_err.to_string();
        assert!(empty_msg.contains(shard2), "{empty_msg}");
        assert!(empty_msg.contains("download it again"), "{empty_msg}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn quantization_config_parses_mlx_without_mode_and_hf_formats() {
        let base = r#""hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 1, "vocab_size": 32"#;
        let cases = [
            (
                r#""quantization": {"group_size": 64, "bits": 4}"#,
                "4-bit (group_size 64)",
            ),
            (
                r#""quantization": {"group_size": 64, "bits": 4, "mode": "affine"}"#,
                "4-bit affine (group_size 64)",
            ),
            (
                r#""quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": -1}"#,
                "gptq (4-bit)",
            ),
            (
                r#""quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}"#,
                "awq (4-bit)",
            ),
            (
                r#""quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": true}"#,
                "bitsandbytes (4-bit)",
            ),
        ];
        for (extra, want) in cases {
            let text = format!("{{{base}, {extra}}}");
            let cfg =
                ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes()).unwrap();
            assert_eq!(
                cfg.pre_quantized_description().as_deref(),
                Some(want),
                "{extra}"
            );
        }
        let plain = format!("{{{base}}}");
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), plain.as_bytes()).unwrap();
        assert_eq!(cfg.pre_quantized_description(), None);
    }

    #[test]
    fn the_end_tokens_of_a_generation_config_are_added_once() {
        let config = |ids: &str| {
            let text = format!(
                r#"{{"model_type": "llama", "hidden_size": 8, "intermediate_size": 16,
                "num_attention_heads": 2, "num_hidden_layers": 1, "vocab_size": 32, "eos_token_id": {ids}}}"#
            );
            ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes()).unwrap()
        };
        // The two files of Llama-3.2-1B-Instruct, with ids that fit.
        for (own, more, want) in [
            (
                "9",
                r#"{"eos_token_id": [1, 8, 9], "top_p": 0.9}"#,
                vec![9, 1, 8],
            ),
            ("null", r#"{"eos_token_id": 7}"#, vec![7]),
            ("9", r#"{"eos_token_id": null}"#, vec![9]),
            ("9", "{}", vec![9]),
        ] {
            let mut config = config(own);
            config.add_end_tokens(more.as_bytes()).unwrap();
            assert_eq!(config.eos_token_ids, want, "{own} and {more}");
        }
        for broken in [
            "",
            r#"{"eos_token_id": "</s>"}"#,
            r#"{"eos_token_id": [-1]}"#,
        ] {
            let mut config = config("9");
            assert!(
                config.add_end_tokens(broken.as_bytes()).is_err(),
                "{broken}"
            );
            assert_eq!(config.eos_token_ids, [9], "{broken}");
        }
    }

    #[test]
    fn granite_multipliers_deserialize_and_default_to_none() {
        let base = r#""model_type": "granite", "hidden_size": 8, "intermediate_size": 16,
            "num_attention_heads": 2, "num_hidden_layers": 1, "vocab_size": 32"#;
        let defaults = ModelLoader::config_from_bytes(
            Path::new("config.json"),
            format!("{{{base}}}").as_bytes(),
        )
        .unwrap();
        assert_eq!(defaults.embedding_multiplier, None);
        assert_eq!(defaults.residual_multiplier, None);
        assert_eq!(defaults.attention_multiplier, None);
        assert_eq!(defaults.logits_scaling, None);

        let with_scales = format!(
            "{{{base}, \"embedding_multiplier\": 12.0, \"residual_multiplier\": 0.22, \
             \"attention_multiplier\": 0.015625, \"logits_scaling\": 16.0}}"
        );
        let cfg = ModelLoader::config_from_bytes(Path::new("config.json"), with_scales.as_bytes())
            .unwrap();
        assert_eq!(cfg.embedding_multiplier, Some(12.0));
        assert_eq!(cfg.residual_multiplier, Some(0.22));
        assert_eq!(cfg.attention_multiplier, Some(0.015625));
        assert_eq!(cfg.logits_scaling, Some(16.0));
    }

    #[test]
    fn smollm3_omitted_sliding_window_is_none_while_other_families_keep_4096() {
        let base = r#""hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
            "num_hidden_layers": 2, "vocab_size": 32"#;
        let parse = |extra: &str| {
            let text = format!("{{{base}, {extra}}}");
            ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes()).unwrap()
        };
        assert_eq!(parse(r#""model_type": "smollm3""#).sliding_window, None);
        assert_eq!(
            parse(r#""model_type": "smollm3", "sliding_window": null"#).sliding_window,
            None
        );
        assert_eq!(
            parse(r#""model_type": "smollm3", "sliding_window": 4096"#).sliding_window,
            Some(4096)
        );
        assert_eq!(
            parse(r#""model_type": "smollm3", "sliding_window": 128"#).sliding_window,
            Some(128)
        );
        assert_eq!(
            parse(r#""model_type": "mistral""#).sliding_window,
            Some(4096)
        );
        assert_eq!(parse(r#""model_type": "llama""#).sliding_window, Some(4096));
        let smol = parse(
            r#""model_type": "smollm3", "no_rope_layers": [1, -1], "no_rope_layer_interval": 0"#,
        );
        assert_eq!(smol.no_rope_layers, Some(vec![1, -1]));
        assert_eq!(smol.no_rope_layer_interval, Some(0));
    }

    #[test]
    fn opt_config_reads_aliases_and_fills_defaults() {
        let minimal = r#"{
            "model_type": "opt",
            "hidden_size": 768,
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "vocab_size": 50272
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 3072);
        assert_eq!(cfg.max_position_embeddings, Some(2048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.do_layer_norm_before, None);
        assert_eq!(cfg.word_embed_proj_dim, None);
        assert_eq!(cfg.enable_bias, None);
        assert_eq!(cfg.layer_norm_elementwise_affine, None);
        assert_eq!(cfg.remove_final_layer_norm, None);
        assert_eq!(cfg.layerdrop, None);

        let full = r#"{
            "model_type": "opt",
            "hidden_size": 16,
            "ffn_dim": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 96,
            "max_position_embeddings": 128,
            "activation_function": "relu",
            "do_layer_norm_before": false,
            "word_embed_proj_dim": 8,
            "enable_bias": false,
            "layer_norm_elementwise_affine": false,
            "_remove_final_layer_norm": true,
            "layerdrop": 0.1
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 64);
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.hidden_act.as_deref(), Some("relu"));
        assert_eq!(cfg.do_layer_norm_before, Some(false));
        assert_eq!(cfg.word_embed_proj_dim, Some(8));
        assert_eq!(cfg.enable_bias, Some(false));
        assert_eq!(cfg.layer_norm_elementwise_affine, Some(false));
        assert_eq!(cfg.remove_final_layer_norm, Some(true));
        assert_eq!(cfg.layerdrop, Some(0.1));
    }

    #[test]
    fn gpt_neo_config_reads_aliases_and_fills_defaults() {
        let minimal = r#"{
            "model_type": "gpt_neo",
            "hidden_size": 2048,
            "num_heads": 16,
            "num_layers": 24,
            "vocab_size": 50257
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 8192);
        assert_eq!(cfg.max_position_embeddings, Some(2048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.window_size, None);
        assert_eq!(cfg.attention_types, None);

        let full = r#"{
            "model_type": "gpt_neo",
            "hidden_size": 16,
            "intermediate_size": null,
            "num_heads": 4,
            "num_layers": 2,
            "vocab_size": 96,
            "max_position_embeddings": 128,
            "activation_function": "gelu_new",
            "layer_norm_epsilon": 1e-6,
            "window_size": 4,
            "attention_types": [[["global", "local"], 1]],
            "attention_layers": ["global", "local"]
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 64);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu_new"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.window_size, Some(4));
        assert_eq!(
            cfg.attention_types,
            Some(serde_json::json!([[["global", "local"], 1]]))
        );

        let llama_null = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": null,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32
        }"#;
        assert!(
            ModelLoader::config_from_bytes(Path::new("config.json"), llama_null.as_bytes())
                .is_err()
        );
    }

    #[test]
    fn llama_config_ignores_gpt_neo_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_heads": 99,
            "num_hidden_layers": 2,
            "num_layers": 99,
            "window_size": -1,
            "attention_layers": 3,
            "vocab_size": 32
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.window_size, None);

        let bad_llama = "{\n  \"model_type\": \"llama\",\n  \"hidden_size\": \"nope\"\n}";
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), bad_llama.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 3") && err.contains("column"), "{err}");
    }

    #[test]
    fn gpt_neo_config_checks_alias_conflicts_and_window_size() {
        let conflict_layers = r#"{
            "model_type": "gpt_neo",
            "hidden_size": 16,
            "num_heads": 4,
            "num_layers": 2,
            "num_hidden_layers": 3,
            "vocab_size": 32
        }"#;
        let err =
            ModelLoader::config_from_bytes(Path::new("config.json"), conflict_layers.as_bytes())
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("num_layers") && err.contains("num_hidden_layers"),
            "{err}"
        );

        let conflict_heads = r#"{
            "model_type": "gpt_neo",
            "hidden_size": 16,
            "num_heads": 4,
            "num_attention_heads": 8,
            "num_layers": 2,
            "vocab_size": 32
        }"#;
        let err =
            ModelLoader::config_from_bytes(Path::new("config.json"), conflict_heads.as_bytes())
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("num_heads") && err.contains("num_attention_heads"),
            "{err}"
        );

        let equal = r#"{
            "model_type": "gpt_neo",
            "hidden_size": 16,
            "num_heads": 4,
            "num_attention_heads": 4,
            "num_layers": 2,
            "num_hidden_layers": 2,
            "vocab_size": 32
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), equal.as_bytes()).unwrap();
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_hidden_layers, 2);

        for bad_window in ["-1", "\"4\"", "1.5"] {
            let text = format!(
                r#"{{
                    "model_type": "gpt_neo",
                    "hidden_size": 16,
                    "num_heads": 4,
                    "num_layers": 2,
                    "window_size": {bad_window},
                    "vocab_size": 32
                }}"#
            );
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(err.contains("window_size"), "{bad_window}: {err}");
        }
    }

    #[test]
    fn gpt_neox_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{
            "model_type": "gpt_neox",
            "hidden_size": 6144,
            "num_attention_heads": 64,
            "num_hidden_layers": 44,
            "vocab_size": 50432
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 24576);
        assert_eq!(cfg.max_position_embeddings, Some(2048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.rotary_pct, None);
        assert_eq!(cfg.rotary_emb_base, None);
        assert_eq!(cfg.use_parallel_residual, None);
        assert_eq!(cfg.attention_bias, None);

        let full = r#"{
            "model_type": "gpt_neox",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 96,
            "max_position_embeddings": 128,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            "rotary_pct": 0.5,
            "rotary_emb_base": 50000,
            "use_parallel_residual": false,
            "attention_bias": false,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25
            }
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 128);
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rotary_pct, Some(0.5));
        assert_eq!(cfg.rotary_emb_base, Some(50000.0));
        assert_eq!(cfg.use_parallel_residual, Some(false));
        assert_eq!(cfg.attention_bias, Some(false));
        let rope = cfg.rope_parameters.unwrap();
        assert_eq!(rope.rope_theta, Some(10000.0));
        assert_eq!(rope.partial_rotary_factor, Some(0.25));
    }

    #[test]
    fn gpt_neox_config_refuses_conflicts_and_bad_types() {
        let conflict_eps = r#"{
            "model_type": "gpt_neox",
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "layer_norm_eps": 1e-5,
            "rms_norm_eps": 1e-6
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), conflict_eps.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_norm_eps") && err.contains("rms_norm_eps"),
            "{err}"
        );

        let equal_eps = r#"{
            "model_type": "gpt_neox",
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "layer_norm_eps": 1e-5,
            "norm_eps": 0.00001
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), equal_eps.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-5);

        let conflict_theta = r#"{
            "model_type": "gpt_neox",
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rotary_emb_base": 10000,
            "rope_theta": 50000
        }"#;
        let err =
            ModelLoader::config_from_bytes(Path::new("config.json"), conflict_theta.as_bytes())
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("rotary_emb_base") && err.contains("rope_theta"),
            "{err}"
        );

        for (field, value) in [
            ("layer_norm_eps", "\"1e-5\""),
            ("rotary_pct", "\"0.25\""),
            ("rotary_emb_base", "true"),
            ("use_parallel_residual", "1"),
            ("attention_bias", "\"true\""),
        ] {
            let text = format!(
                r#"{{
                    "model_type": "gpt_neox",
                    "hidden_size": 16,
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "vocab_size": 32,
                    "{field}": {value}
                }}"#
            );
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn other_families_ignore_gpt_neox_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "layer_norm_eps": 1e-5,
            "rotary_pct": "ignored",
            "rotary_emb_base": "ignored",
            "use_parallel_residual": "ignored",
            "attention_bias": "ignored"
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rotary_pct, None);
        assert_eq!(cfg.rotary_emb_base, None);
        assert_eq!(cfg.use_parallel_residual, None);
        assert_eq!(cfg.attention_bias, None);
    }

    #[test]
    fn bloom_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{
            "model_type": "bloom",
            "n_embed": 64,
            "n_head": 4,
            "n_layer": 2
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.hidden_size, 64);
        assert_eq!(cfg.intermediate_size, 256);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.vocab_size, 250_880);
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.tie_word_embeddings, Some(true));
        assert_eq!(cfg.apply_residual_connection_post_layernorm, None);
        assert_eq!(cfg.attention_dropout, None);
        assert_eq!(cfg.max_position_embeddings, None);

        let full = r#"{
            "model_type": "bloom",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 100,
            "layer_norm_epsilon": 1e-6,
            "tie_word_embeddings": false,
            "apply_residual_connection_post_layernorm": false,
            "attention_dropout": 0.1,
            "hidden_dropout": 0.2,
            "seq_length": 2048,
            "n_inner": null
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.hidden_size, 32);
        assert_eq!(cfg.intermediate_size, 128);
        assert_eq!(cfg.vocab_size, 100);
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.tie_word_embeddings, Some(false));
        assert_eq!(cfg.apply_residual_connection_post_layernorm, Some(false));
        assert_eq!(cfg.attention_dropout, Some(0.1));
        assert_eq!(cfg.max_position_embeddings, None);
    }

    #[test]
    fn bloom_config_refuses_conflicts_and_bad_types() {
        let conflict = r#"{
            "model_type": "bloom",
            "n_embed": 64,
            "hidden_size": 32,
            "n_head": 4,
            "n_layer": 2
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), conflict.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("n_embed") && err.contains("hidden_size"),
            "{err}"
        );

        let zero_inner = r#"{
            "model_type": "bloom",
            "n_embed": 64,
            "n_head": 4,
            "n_layer": 2,
            "n_inner": 0
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), zero_inner.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("n_inner"), "{err}");

        let bad_post_ln = r#"{
            "model_type": "bloom",
            "n_embed": 64,
            "n_head": 4,
            "n_layer": 2,
            "apply_residual_connection_post_layernorm": "true"
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), bad_post_ln.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("apply_residual_connection_post_layernorm"),
            "{err}"
        );
    }

    #[test]
    fn other_families_ignore_bloom_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "apply_residual_connection_post_layernorm": "ignored"
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.apply_residual_connection_post_layernorm, None);
    }

    #[test]
    fn starcoder2_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{"model_type": "starcoder2"}"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 49_152);
        assert_eq!(cfg.hidden_size, 3_072);
        assert_eq!(cfg.intermediate_size, 12_288);
        assert_eq!(cfg.num_hidden_layers, 30);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.max_position_embeddings, Some(4_096));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.sliding_window, None);
        assert_eq!(cfg.tie_word_embeddings, Some(true));
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.use_bias, None);
        assert_eq!(cfg.norm_type, None);
        assert_eq!(cfg.mlp_type, None);

        let full = r#"{
            "model_type": "starcoder2",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "hidden_act": "gelu",
            "norm_epsilon": 1e-6,
            "rope_theta": 100000.0,
            "sliding_window": 4,
            "use_bias": false,
            "tie_word_embeddings": false,
            "norm_type": "layer_norm",
            "mlp_type": "default"
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 64);
        assert_eq!(cfg.hidden_size, 32);
        assert_eq!(cfg.intermediate_size, 64);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.max_position_embeddings, Some(64));
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rope_theta, Some(100_000.0));
        assert_eq!(cfg.sliding_window, Some(4));
        assert_eq!(cfg.use_bias, Some(false));
        assert_eq!(cfg.tie_word_embeddings, Some(false));
        assert_eq!(cfg.norm_type.as_deref(), Some("layer_norm"));
        assert_eq!(cfg.mlp_type.as_deref(), Some("default"));
    }

    #[test]
    fn starcoder2_config_refuses_conflicts_and_bad_types() {
        let conflict_eps = r#"{
            "model_type": "starcoder2",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "norm_epsilon": 1e-5,
            "rms_norm_eps": 1e-6
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), conflict_eps.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("norm_epsilon") && err.contains("rms_norm_eps"),
            "{err}"
        );

        let equal_eps = r#"{
            "model_type": "starcoder2",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "norm_epsilon": 1e-5,
            "norm_eps": 0.00001
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), equal_eps.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-5);

        let zero_inter = r#"{
            "model_type": "starcoder2",
            "intermediate_size": 0
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), zero_inter.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("intermediate_size"), "{err}");

        for (field, value) in [
            ("norm_epsilon", "\"1e-5\""),
            ("use_bias", "1"),
            ("norm_type", "123"),
            ("mlp_type", "true"),
        ] {
            let text = format!(
                r#"{{
                    "model_type": "starcoder2",
                    "{field}": {value}
                }}"#
            );
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    /// The lines of published files that give a setting twice, and what
    /// `transformers` 5.27.1 reads from them.
    #[test]
    fn a_setting_with_two_names_is_read_as_transformers_reads_it() {
        let read = |json: &str| {
            ModelLoader::config_from_bytes(Path::new("config.json"), json.as_bytes()).unwrap()
        };
        // bigcode/starcoder2-7b
        let cfg = read(
            r#"{"activation_function": "gelu", "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 4608, "intermediate_size": 18432, "layer_norm_epsilon": 1e-05,
                "max_position_embeddings": 16384, "mlp_type": "default",
                "model_type": "starcoder2", "norm_epsilon": 1e-05, "norm_type": "layer_norm",
                "num_attention_heads": 36, "num_hidden_layers": 32, "num_key_value_heads": 4,
                "rope_theta": 1000000, "sliding_window": 4096, "use_bias": true,
                "vocab_size": 49152}"#,
        );
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu_pytorch_tanh"));
        assert_eq!(cfg.intermediate_size, 18432);
        // joaogante/tiny-random-gpt2-with-generation-config
        let cfg = read(
            r#"{"activation_function": "gelu_new", "hidden_act": "gelu", "intermediate_size": 37,
                "layer_norm_epsilon": 1e-05, "model_type": "gpt2", "n_ctx": 512, "n_embd": 32,
                "n_head": 4, "n_inner": null, "n_layer": 5, "n_positions": 512,
                "vocab_size": 1000}"#,
        );
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu_new"));
        assert_eq!(cfg.intermediate_size, 4 * 32);
    }

    #[test]
    fn each_family_reads_its_own_name_of_a_setting() {
        let names = ["hidden_act", "activation_function"];
        let widths = ["intermediate_size", "n_inner", "ffn_dim"];
        for (family, act, width) in [
            ("gpt2", "activation_function", "n_inner"),
            ("opt", "activation_function", "ffn_dim"),
            ("gpt_neo", "activation_function", "intermediate_size"),
            ("gpt_neox", "hidden_act", "intermediate_size"),
            ("starcoder2", "hidden_act", "intermediate_size"),
            ("phi", "hidden_act", "intermediate_size"),
            ("stablelm", "hidden_act", "intermediate_size"),
            ("olmo2", "hidden_act", "intermediate_size"),
            ("llama", "hidden_act", "intermediate_size"),
        ] {
            let config = |settings: &[(&str, serde_json::Value)]| {
                let mut json = serde_json::json!({
                    "model_type": family, "hidden_size": 32, "num_attention_heads": 4,
                    "num_key_value_heads": 4, "num_hidden_layers": 2, "vocab_size": 100
                });
                for (name, value) in settings {
                    json[*name] = value.clone();
                }
                let bytes = json.to_string().into_bytes();
                ModelLoader::config_from_bytes(Path::new("config.json"), &bytes).unwrap()
            };
            let (relu, silu) = (serde_json::json!("relu"), serde_json::json!("silu"));
            let all: Vec<_> = (names.map(|n| (n, if n == act { &relu } else { &silu }.clone())))
                .into_iter()
                .chain(widths.map(|n| (n, serde_json::json!(if n == width { 48 } else { 37 }))))
                .collect();
            let cfg = config(&all);
            assert_eq!(cfg.hidden_act.as_deref(), Some("relu"), "{family}");
            assert_eq!(cfg.intermediate_size, 48, "{family}");
            // With one name, whichever it is, the file is read as before.
            for name in names {
                let cfg = config(&[(name, silu.clone()), ("intermediate_size", 37.into())]);
                assert_eq!(cfg.hidden_act.as_deref(), Some("silu"), "{family} {name}");
                assert_eq!(cfg.intermediate_size, 37, "{family}");
            }
            for width in widths
                .into_iter()
                .filter(|_| !matches!(family, "starcoder2" | "phi" | "stablelm" | "olmo2"))
            {
                assert_eq!(
                    config(&[(width, 37.into())]).intermediate_size,
                    37,
                    "{family}"
                );
            }
        }
    }

    #[test]
    fn other_families_ignore_starcoder2_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "norm_epsilon": "ignored",
            "use_bias": "ignored",
            "norm_type": 123,
            "mlp_type": 456
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.sliding_window, Some(4096));
        assert_eq!(cfg.use_bias, None);
        assert_eq!(cfg.norm_type, None);
        assert_eq!(cfg.mlp_type, None);
    }

    #[test]
    fn phi_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{"model_type": "phi"}"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 51_200);
        assert_eq!(cfg.hidden_size, 2_048);
        assert_eq!(cfg.intermediate_size, 8_192);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, None);
        assert_eq!(cfg.max_position_embeddings, Some(2_048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.tie_word_embeddings, Some(false));
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.partial_rotary_factor, None);
        assert_eq!(cfg.qk_layernorm, None);

        let full = r#"{
            "model_type": "phi",
            "vocab_size": 64,
            "hidden_size": 40,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 64,
            "hidden_act": "gelu_new",
            "layer_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.4,
            "qk_layernorm": true,
            "tie_word_embeddings": false
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 64);
        assert_eq!(cfg.hidden_size, 40);
        assert_eq!(cfg.intermediate_size, 64);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.num_attention_heads, 2);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.max_position_embeddings, Some(64));
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu_new"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rope_theta, Some(10_000.0));
        assert_eq!(cfg.partial_rotary_factor, Some(0.4));
        assert_eq!(cfg.qk_layernorm, Some(true));
        assert_eq!(cfg.tie_word_embeddings, Some(false));
    }

    #[test]
    fn phi_config_refuses_conflicts_and_bad_types() {
        let conflict_eps = r#"{
            "model_type": "phi",
            "vocab_size": 64,
            "hidden_size": 40,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "layer_norm_eps": 1e-5,
            "rms_norm_eps": 1e-6
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), conflict_eps.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_norm_eps") && err.contains("rms_norm_eps"),
            "{err}"
        );

        let equal_eps = r#"{
            "model_type": "phi",
            "vocab_size": 64,
            "hidden_size": 40,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "layer_norm_eps": 1e-5,
            "norm_eps": 0.00001
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), equal_eps.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-5);

        let conflict_rotary = r#"{
            "model_type": "phi",
            "vocab_size": 64,
            "hidden_size": 40,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "partial_rotary_factor": 0.4,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}
        }"#;
        let err =
            ModelLoader::config_from_bytes(Path::new("config.json"), conflict_rotary.as_bytes())
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("partial_rotary_factor") && err.contains("rope_parameters"),
            "{err}"
        );

        let equal_rotary = r#"{
            "model_type": "phi",
            "vocab_size": 64,
            "hidden_size": 40,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "partial_rotary_factor": 0.4,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.4}
        }"#;
        let cfg = ModelLoader::config_from_bytes(Path::new("config.json"), equal_rotary.as_bytes())
            .unwrap();
        assert_eq!(cfg.partial_rotary_factor, Some(0.4));

        for (field, value) in [
            ("layer_norm_eps", "\"1e-5\""),
            ("partial_rotary_factor", "\"0.5\""),
            ("qk_layernorm", "1"),
        ] {
            let text = format!(
                r#"{{
                    "model_type": "phi",
                    "vocab_size": 64,
                    "hidden_size": 40,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "{field}": {value}
                }}"#
            );
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn other_families_ignore_phi_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "layer_norm_eps": "ignored",
            "partial_rotary_factor": "ignored",
            "qk_layernorm": "ignored"
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.partial_rotary_factor, None);
        assert_eq!(cfg.qk_layernorm, None);
    }

    #[test]
    fn falcon_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{"model_type": "falcon"}"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 65_024);
        assert_eq!(cfg.hidden_size, 4_544);
        assert_eq!(cfg.intermediate_size, 18_176);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 71);
        assert_eq!(cfg.num_key_value_heads, Some(1));
        assert_eq!(cfg.max_position_embeddings, Some(2_048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.tie_word_embeddings, Some(true));
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.multi_query, None);
        assert_eq!(cfg.parallel_attn, None);
        assert_eq!(cfg.new_decoder_architecture, None);
        assert_eq!(cfg.alibi, None);
        assert_eq!(cfg.bias, None);
        assert_eq!(cfg.num_ln_in_parallel_attn, None);
        assert_eq!(cfg.apply_residual_connection_post_layernorm, None);

        let full = r#"{
            "model_type": "falcon",
            "vocab_size": 64,
            "n_embed": 32,
            "n_layer": 2,
            "n_head": 4,
            "ffn_hidden_size": 48,
            "max_position_embeddings": 128,
            "layer_norm_epsilon": 1e-6,
            "activation": "gelu",
            "rope_theta": 50000.0,
            "multi_query": true,
            "parallel_attn": true,
            "new_decoder_architecture": false,
            "alibi": false,
            "bias": false,
            "num_ln_in_parallel_attn": 1,
            "num_kv_heads": 8,
            "num_key_value_heads": 4,
            "apply_residual_connection_post_layernorm": false,
            "tie_word_embeddings": false
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 64);
        assert_eq!(cfg.hidden_size, 32);
        assert_eq!(cfg.intermediate_size, 48);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_key_value_heads, Some(1));
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu"));
        assert_eq!(cfg.rope_theta, Some(50_000.0));
        assert_eq!(cfg.multi_query, Some(true));
        assert_eq!(cfg.parallel_attn, Some(true));
        assert_eq!(cfg.new_decoder_architecture, Some(false));
        assert_eq!(cfg.alibi, Some(false));
        assert_eq!(cfg.bias, Some(false));
        assert_eq!(cfg.num_ln_in_parallel_attn, Some(1));
        assert_eq!(cfg.apply_residual_connection_post_layernorm, Some(false));
        assert_eq!(cfg.tie_word_embeddings, Some(false));

        // Null ffn_hidden_size keeps explicit intermediate_size; without it,
        // defaults to 4 * hidden_size.
        let null_ffn = r#"{
            "model_type": "falcon",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "ffn_hidden_size": null,
            "intermediate_size": 48
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), null_ffn.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 48);

        let omitted_ffn = r#"{
            "model_type": "falcon",
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "ffn_hidden_size": null
        }"#;
        let cfg = ModelLoader::config_from_bytes(Path::new("config.json"), omitted_ffn.as_bytes())
            .unwrap();
        assert_eq!(cfg.intermediate_size, 128);
    }

    #[test]
    fn falcon_reads_activation_and_ffn_hidden_size_first() {
        let read = |body: &str| {
            let text = format!(
                r#"{{"model_type": "falcon", "hidden_size": 32, "num_attention_heads": 4, {body}}}"#
            );
            ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes()).unwrap()
        };
        let cfg = read(
            r#""activation": "gelu", "hidden_act": "relu", "activation_function": "silu",
               "ffn_hidden_size": 48, "intermediate_size": 64, "n_inner": 65, "ffn_dim": 66"#,
        );
        assert_eq!(cfg.hidden_act.as_deref(), Some("gelu"));
        assert_eq!(cfg.intermediate_size, 48);

        let cfg = read(
            r#""activation": null, "hidden_act": "relu",
               "ffn_hidden_size": null, "intermediate_size": 64"#,
        );
        assert_eq!(cfg.hidden_act.as_deref(), Some("relu"));
        assert_eq!(cfg.intermediate_size, 64);
    }

    #[test]
    fn falcon_config_refuses_conflicts_and_bad_types() {
        for (body, needles) in [
            (
                r#""n_embed": 32, "hidden_size": 64"#,
                &["n_embed", "hidden_size"][..],
            ),
            (
                r#""n_layer": 2, "num_hidden_layers": 4"#,
                &["n_layer", "num_hidden_layers"][..],
            ),
            (
                r#""n_head": 4, "num_attention_heads": 8"#,
                &["n_head", "num_attention_heads"][..],
            ),
            (r#""ffn_hidden_size": 0"#, &["ffn_hidden_size"][..]),
            (r#""intermediate_size": 0"#, &["intermediate_size"][..]),
            (r#""activation": 123"#, &["activation"][..]),
            (r#""multi_query": "true""#, &["multi_query"][..]),
            (r#""parallel_attn": 1"#, &["parallel_attn"][..]),
            (
                r#""new_decoder_architecture": 0"#,
                &["new_decoder_architecture"][..],
            ),
            (r#""alibi": "false""#, &["alibi"][..]),
            (r#""bias": "false""#, &["bias"][..]),
            (
                r#""num_ln_in_parallel_attn": "1""#,
                &["num_ln_in_parallel_attn"][..],
            ),
            (
                r#""num_ln_in_parallel_attn": -1"#,
                &["num_ln_in_parallel_attn"][..],
            ),
            (
                r#""apply_residual_connection_post_layernorm": "false""#,
                &["apply_residual_connection_post_layernorm"][..],
            ),
        ] {
            let text = format!(r#"{{"model_type": "falcon", {body}}}"#);
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            for needle in needles {
                assert!(err.contains(needle), "{body}: {err}");
            }
        }
    }

    #[test]
    fn other_families_ignore_falcon_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "multi_query": "ignored",
            "parallel_attn": "ignored",
            "new_decoder_architecture": "ignored",
            "alibi": "ignored",
            "bias": "ignored",
            "num_ln_in_parallel_attn": "ignored",
            "apply_residual_connection_post_layernorm": "ignored",
            "ffn_hidden_size": 0,
            "activation": 123
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.intermediate_size, 32);
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.multi_query, None);
        assert_eq!(cfg.parallel_attn, None);
        assert_eq!(cfg.new_decoder_architecture, None);
        assert_eq!(cfg.alibi, None);
        assert_eq!(cfg.bias, None);
        assert_eq!(cfg.num_ln_in_parallel_attn, None);
        assert_eq!(cfg.apply_residual_connection_post_layernorm, None);
    }

    #[test]
    fn stablelm_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{"model_type": "stablelm"}"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 50_304);
        assert_eq!(cfg.hidden_size, 2_560);
        assert_eq!(cfg.intermediate_size, 6_912);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, Some(32));
        assert_eq!(cfg.max_position_embeddings, Some(4_096));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.tie_word_embeddings, Some(false));
        assert_eq!(cfg.hidden_act, None);
        assert_eq!(cfg.partial_rotary_factor, None);
        assert_eq!(cfg.use_qkv_bias, None);
        assert_eq!(cfg.qk_layernorm, None);
        assert_eq!(cfg.use_parallel_residual, None);

        let full = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "hidden_act": "silu",
            "layer_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "use_qkv_bias": true,
            "qk_layernorm": false,
            "use_parallel_residual": true,
            "tie_word_embeddings": true
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 96);
        assert_eq!(cfg.hidden_size, 64);
        assert_eq!(cfg.intermediate_size, 128);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.hidden_act.as_deref(), Some("silu"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rope_theta, Some(10_000.0));
        assert_eq!(cfg.partial_rotary_factor, Some(0.25));
        assert_eq!(cfg.use_qkv_bias, Some(true));
        assert_eq!(cfg.qk_layernorm, Some(false));
        assert_eq!(cfg.use_parallel_residual, Some(true));
        assert_eq!(cfg.tie_word_embeddings, Some(true));
    }

    #[test]
    fn stablelm_config_refuses_conflicts_and_bad_types() {
        let conflict_eps = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_norm_eps": 1e-5,
            "rms_norm_eps": 1e-6
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), conflict_eps.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer_norm_eps") && err.contains("rms_norm_eps"),
            "{err}"
        );

        let equal_eps = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_norm_eps": 1e-5,
            "norm_eps": 0.00001
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), equal_eps.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-5);

        let conflict_rotary = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5}
        }"#;
        let err =
            ModelLoader::config_from_bytes(Path::new("config.json"), conflict_rotary.as_bytes())
                .unwrap_err()
                .to_string();
        assert!(
            err.contains("partial_rotary_factor") && err.contains("rope_parameters"),
            "{err}"
        );

        let equal_rotary = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25}
        }"#;
        let cfg = ModelLoader::config_from_bytes(Path::new("config.json"), equal_rotary.as_bytes())
            .unwrap();
        assert_eq!(cfg.partial_rotary_factor, Some(0.25));

        let zero_inter = r#"{
            "model_type": "stablelm",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 0,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), zero_inter.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("intermediate_size"), "{err}");

        for (field, value) in [
            ("layer_norm_eps", "\"1e-5\""),
            ("partial_rotary_factor", "\"0.25\""),
            ("use_qkv_bias", "1"),
            ("qk_layernorm", "1"),
            ("use_parallel_residual", "\"true\""),
        ] {
            let text = format!(
                r#"{{
                    "model_type": "stablelm",
                    "vocab_size": 96,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "{field}": {value}
                }}"#
            );
            let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
                .unwrap_err()
                .to_string();
            assert!(err.contains(field), "{field}: {err}");
        }
    }

    #[test]
    fn other_families_ignore_stablelm_keys() {
        let llama = r#"{
            "model_type": "llama",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "layer_norm_eps": "ignored",
            "partial_rotary_factor": "ignored",
            "use_qkv_bias": "ignored",
            "qk_layernorm": "ignored",
            "use_parallel_residual": "ignored"
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), llama.as_bytes()).unwrap();
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.partial_rotary_factor, None);
        assert_eq!(cfg.use_qkv_bias, None);
        assert_eq!(cfg.qk_layernorm, None);
        assert_eq!(cfg.use_parallel_residual, None);
    }

    #[test]
    fn olmo2_config_reads_keys_and_fills_defaults() {
        let minimal = r#"{"model_type": "olmo2"}"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), minimal.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 50_304);
        assert_eq!(cfg.hidden_size, 4_096);
        assert_eq!(cfg.intermediate_size, 11_008);
        assert_eq!(cfg.num_hidden_layers, 32);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, None);
        assert_eq!(cfg.max_position_embeddings, Some(2_048));
        assert_eq!(cfg.norm_eps, 1e-5);
        assert_eq!(cfg.tie_word_embeddings, Some(false));
        assert_eq!(cfg.attention_bias, None);

        let full = r#"{
            "model_type": "olmo2",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "attention_bias": true,
            "tie_word_embeddings": true
        }"#;
        let cfg =
            ModelLoader::config_from_bytes(Path::new("config.json"), full.as_bytes()).unwrap();
        assert_eq!(cfg.vocab_size, 96);
        assert_eq!(cfg.hidden_size, 64);
        assert_eq!(cfg.intermediate_size, 128);
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.num_attention_heads, 4);
        assert_eq!(cfg.num_key_value_heads, Some(2));
        assert_eq!(cfg.max_position_embeddings, Some(128));
        assert_eq!(cfg.hidden_act.as_deref(), Some("silu"));
        assert_eq!(cfg.norm_eps, 1e-6);
        assert_eq!(cfg.rope_theta, Some(10_000.0));
        assert_eq!(cfg.attention_bias, Some(true));
        assert_eq!(cfg.tie_word_embeddings, Some(true));
    }

    #[test]
    fn olmo2_config_refuses_bad_types() {
        let text = r#"{
            "model_type": "olmo2",
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "attention_bias": "true"
        }"#;
        let err = ModelLoader::config_from_bytes(Path::new("config.json"), text.as_bytes())
            .unwrap_err()
            .to_string();
        assert!(err.contains("attention_bias"), "{err}");
    }
}
