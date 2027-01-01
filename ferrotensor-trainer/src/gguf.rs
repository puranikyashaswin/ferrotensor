//! Writing a model as a GGUF file for llama.cpp and Ollama.
//!
//! [`export_gguf`] writes GGUF version 3 (ggml `docs/gguf.md`) with the
//! metadata keys, tensor names and conventions of llama.cpp's
//! `convert_hf_to_gguf.py`: dimensions are listed innermost first, and for
//! the `llama` architecture the rows of the query and key projections are
//! reordered from the Hugging Face rotary layout (the two halves of each
//! head) to llama.cpp's (adjacent pairs). llama.cpp rotates `qwen2` and
//! `qwen3` in the Hugging Face layout, so those rows stay as they are;
//! `qwen2` writes query, key and value biases next to the weights, and
//! `qwen3` writes per-head query and key norms. A Mistral model is a `llama`
//! model to llama.cpp. `phi3` keeps its fused projections, and `gpt2` keeps
//! its fused query, key and value but stores each projection transposed.
//! `scripts/check_gguf.py` compares a file with Ferrotensor in both programs.
//! Like [`merge`](crate::merge) the export streams: one row of one tensor is in
//! memory at a time (one whole tensor for `gpt2`), plus the adapter and the
//! tokenizer.
//!
//! [`export_gguf_adapter`] writes a LoRA adapter alone, as llama.cpp's
//! `convert_lora_to_gguf.py` does, for `llama.cpp --lora` over the model's GGUF.

use crate::checkpoint::LoraCheckpoint;
use crate::merge::{
    adapters_by_target, check_float_values, check_output_parent, check_raw_finite, is_conv1d,
    write_through_temp_file_checked, Float, FusedSizes, LowRank, WriteError,
};
use ferrotensor_graph::family::{family_spec, validate_model_type, Act};
use ferrotensor_loader::{Lfm2Config, ModelLoader, Tokenizer, WeightsContext};
use serde_json::Value as Json;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod converter_tests;
mod pack;
mod qwen4;
pub use pack::{
    pack, read_pack_index, IndexEntry, PackError, PackIndex, PackReport, PACK_ALIGNMENT,
};
pub use qwen4::{
    is_qwen4_model, pack_qwen4, pack_qwen4_q8_sidecar, Q8SidecarReport, Qwen4PackReport,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Default byte alignment of the tensor data, also written as
/// `general.alignment`; a FerroPack file uses a larger one.
const ALIGNMENT: usize = 32;

/// `tokenizer.ggml.token_type` values (llama.cpp's `TokenType`).
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

/// Element type of the 2-D weights in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufPrecision {
    /// f16, with 1-D tensors and norms in f32 (`general.file_type` 1).
    F16,
    /// f32 for every tensor (`general.file_type` 0).
    F32,
}

/// The llama.cpp architecture a checkpoint is written as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arch {
    /// `model_type` `llama` or `mistral`: no biases, query and key rows
    /// reordered.
    Llama,
    /// `model_type` `qwen2`: query, key and value biases, rows as stored.
    Qwen2,
    /// `model_type` `qwen3`: per-head query and key norms, no biases, rows as stored.
    Qwen3,
    /// `model_type` `phi3`: one tensor for query, key and value and one for
    /// gate and up, no biases, rows as stored.
    Phi3,
    /// `model_type` `gpt2`: LayerNorm, learned positions, biases everywhere,
    /// one tensor for query, key and value.
    Gpt2,
}

impl Arch {
    /// The architecture of the model that `config`, read from `path`, describes.
    fn of(config: &Lfm2Config, path: &Path) -> Result<Self> {
        match config.model_type.as_deref() {
            Some("llama" | "mistral") => Ok(Self::Llama),
            Some("qwen2") => Ok(Self::Qwen2),
            Some("qwen3") => Ok(Self::Qwen3),
            Some("phi3") => Ok(Self::Phi3),
            Some("gpt2") => Ok(Self::Gpt2),
            Some(raw) if raw.eq_ignore_ascii_case("lfm2") => Err(format!(
                "{} has model_type {raw}: llama.cpp's lfm2 norms each query and key head, and the \
                 LFM2 models that load here have no such norms, so it cannot run them",
                path.display()
            )
            .into()),
            other => Err(format!(
                "{} has model_type {}; export-gguf writes gpt2, llama, mistral, phi3, qwen2 and \
                 qwen3 models only",
                path.display(),
                other.unwrap_or("(none)")
            )
            .into()),
        }
    }

    /// `general.architecture`, which is also the prefix of the model's keys.
    fn name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Phi3 => "phi3",
            Self::Gpt2 => "gpt2",
        }
    }
}

/// What [`export_gguf`] or [`export_gguf_adapter`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufReport {
    /// Tensors in the file.
    pub tensors: usize,
    /// Tensors with an adapter added; for [`export_gguf_adapter`], the
    /// weights the adapter changes.
    pub merged: usize,
    /// Whether the GGUF metadata carries `tokenizer.chat_template`.
    pub has_chat_template: bool,
    /// The context length in the file. It is below the model's when the model
    /// has a sliding attention window, which llama.cpp does not apply to any
    /// architecture written here: up to the window both attend to every token.
    /// 0 for an adapter, which has none.
    pub context_length: usize,
}

/// A metadata value, of the GGUF types this writer uses.
#[derive(Clone, Debug, PartialEq)]
enum MetaValue {
    U32(u32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

impl MetaValue {
    /// Appends the GGUF value type, then the value.
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::U32(v) => {
                out.extend(4u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Self::U64(v) => {
                out.extend(10u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Self::F32(v) => {
                out.extend(6u32.to_le_bytes());
                out.extend(v.to_le_bytes());
            }
            Self::Bool(v) => {
                out.extend(7u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            Self::Str(text) => {
                out.extend(8u32.to_le_bytes());
                put_str(out, text);
            }
            Self::Strs(items) => {
                out.extend(9u32.to_le_bytes());
                out.extend(8u32.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    put_str(out, item);
                }
            }
            Self::I32s(items) => {
                out.extend(9u32.to_le_bytes());
                out.extend(5u32.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    out.extend(item.to_le_bytes());
                }
            }
            Self::F32s(items) => {
                out.extend(9u32.to_le_bytes());
                out.extend(6u32.to_le_bytes());
                out.extend((items.len() as u64).to_le_bytes());
                for item in items {
                    out.extend(item.to_le_bytes());
                }
            }
        }
    }
}

/// A tensor of the output file and where its rows come from.
struct GgufTensor<'a> {
    name: String,
    /// Base tensor read for it (the embeddings for an `lm_head` tied to them);
    /// empty when `values` holds the tensor.
    source: String,
    /// The tensor itself where the checkpoint has none, such as the rotary
    /// factors llama.cpp reads from the file.
    values: Option<Vec<f32>>,
    /// Shape in PyTorch order, outermost first.
    shape: Vec<usize>,
    stored: Float,
    target: Float,
    /// Head count of a query or key projection, whose rows are reordered.
    rope_heads: Option<usize>,
    /// Whether the checkpoint stores the tensor transposed, `[in, out]`;
    /// `shape` is `[out, in]` all the same.
    transposed: bool,
    low_ranks: Vec<LowRank<'a>>,
}

impl GgufTensor<'_> {
    fn cols(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }

    fn byte_len(&self) -> usize {
        self.shape.iter().product::<usize>() * self.target.width()
    }
}

/// llama.cpp's name for the Hugging Face tensor `hf_name` of an `arch` model.
fn gguf_tensor_name(hf_name: &str, arch: Arch) -> Option<String> {
    let (hf_name, layers) = match arch {
        Arch::Gpt2 => (
            hf_name.strip_prefix("transformer.").unwrap_or(hf_name),
            "h.",
        ),
        _ => (hf_name, "model.layers."),
    };
    let fixed = match (arch, hf_name) {
        (_, "lm_head.weight") => Some("output.weight"),
        (Arch::Gpt2, "wte.weight") => Some("token_embd.weight"),
        (Arch::Gpt2, "wpe.weight") => Some("position_embd.weight"),
        (Arch::Gpt2, "ln_f.weight") => Some("output_norm.weight"),
        (Arch::Gpt2, "ln_f.bias") => Some("output_norm.bias"),
        (Arch::Gpt2, _) => None,
        (_, "model.embed_tokens.weight") => Some("token_embd.weight"),
        (_, "model.norm.weight") => Some("output_norm.weight"),
        _ => None,
    };
    if let Some(name) = fixed {
        return Some(name.to_string());
    }
    let (block, module) = hf_name.strip_prefix(layers)?.split_once('.')?;
    if block.is_empty() || !block.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let short = match (arch, module) {
        (Arch::Gpt2, "ln_1.weight") => "attn_norm.weight",
        (Arch::Gpt2, "ln_1.bias") => "attn_norm.bias",
        (Arch::Gpt2, "attn.c_attn.weight") => "attn_qkv.weight",
        (Arch::Gpt2, "attn.c_attn.bias") => "attn_qkv.bias",
        (Arch::Gpt2, "attn.c_proj.weight") => "attn_output.weight",
        (Arch::Gpt2, "attn.c_proj.bias") => "attn_output.bias",
        (Arch::Gpt2, "ln_2.weight") => "ffn_norm.weight",
        (Arch::Gpt2, "ln_2.bias") => "ffn_norm.bias",
        (Arch::Gpt2, "mlp.c_fc.weight") => "ffn_up.weight",
        (Arch::Gpt2, "mlp.c_fc.bias") => "ffn_up.bias",
        (Arch::Gpt2, "mlp.c_proj.weight") => "ffn_down.weight",
        (Arch::Gpt2, "mlp.c_proj.bias") => "ffn_down.bias",
        (Arch::Gpt2, _) => return None,
        (Arch::Phi3, "self_attn.qkv_proj.weight") => "attn_qkv.weight",
        (Arch::Phi3, "mlp.gate_up_proj.weight") => "ffn_up.weight",
        (_, "input_layernorm.weight") => "attn_norm.weight",
        (_, "self_attn.o_proj.weight") => "attn_output.weight",
        (_, "post_attention_layernorm.weight") => "ffn_norm.weight",
        (_, "mlp.down_proj.weight") => "ffn_down.weight",
        (Arch::Phi3, _) => return None,
        (_, "self_attn.q_proj.weight") => "attn_q.weight",
        (_, "self_attn.k_proj.weight") => "attn_k.weight",
        (_, "self_attn.v_proj.weight") => "attn_v.weight",
        (_, "mlp.gate_proj.weight") => "ffn_gate.weight",
        (_, "mlp.up_proj.weight") => "ffn_up.weight",
        (Arch::Qwen2, "self_attn.q_proj.bias") => "attn_q.bias",
        (Arch::Qwen2, "self_attn.k_proj.bias") => "attn_k.bias",
        (Arch::Qwen2, "self_attn.v_proj.bias") => "attn_v.bias",
        (Arch::Qwen3, "self_attn.q_norm.weight") => "attn_q_norm.weight",
        (Arch::Qwen3, "self_attn.k_norm.weight") => "attn_k_norm.weight",
        _ => return None,
    };
    Some(format!("blk.{block}.{short}"))
}

/// The output tensor for the Hugging Face tensor `hf_name`, read from
/// `source` with `low_ranks` added.
fn describe_tensor<'a>(
    weights: &WeightsContext,
    hf_name: &str,
    source: String,
    low_ranks: Vec<LowRank<'a>>,
    config: &Lfm2Config,
    arch: Arch,
    precision: GgufPrecision,
) -> Result<GgufTensor<'a>> {
    let name = gguf_tensor_name(hf_name, arch).ok_or_else(|| {
        if hf_name.ends_with(".bias") {
            format!(
                "tensor {hf_name} is a bias; the only biases export-gguf writes are the query, \
                 key and value biases of model_type qwen2 and those of gpt2"
            )
        } else {
            format!(
                "tensor {hf_name} has no llama.cpp name in a {} model",
                arch.name()
            )
        }
    })?;
    let meta = weights.get_tensor_metadata(&source)?;
    let stored = Float::of(meta.dtype).ok_or_else(|| {
        format!(
            "{source} is {:?}: the base is quantized; export-gguf needs an F32, F16 or BF16 checkpoint",
            meta.dtype
        )
    })?;
    let transposed = arch == Arch::Gpt2 && is_conv1d(&source);
    let mut shape = meta.shape;
    if shape.is_empty() || shape.contains(&0) {
        return Err(
            format!("{source} has invalid shape {shape:?}: dimensions must be non-zero").into(),
        );
    }
    if transposed && shape.len() != 2 {
        return Err(
            format!("{source} has shape {shape:?}; a GPT-2 Conv1D weight must be 2-D").into(),
        );
    }
    if transposed {
        shape.reverse();
    }
    // As llama.cpp's converter: 1-D tensors, norms and learned positions stay
    // f32.
    let target = if precision == GgufPrecision::F32
        || shape.len() < 2
        || name.ends_with("_norm.weight")
        || name == "position_embd.weight"
    {
        Float::F32
    } else {
        Float::F16
    };
    // llama.cpp rotates adjacent pairs for `llama` and the two halves of a
    // head, as Hugging Face stores them, for `qwen2` and `qwen3`.
    let heads = config.num_attention_heads;
    let rope_heads = if arch != Arch::Llama {
        None
    } else if hf_name.ends_with(".self_attn.q_proj.weight") {
        Some(heads)
    } else if hf_name.ends_with(".self_attn.k_proj.weight") {
        Some(config.num_key_value_heads.unwrap_or(heads))
    } else {
        None
    };
    if let Some(heads) = rope_heads {
        let rows = shape.first().copied().unwrap_or(0);
        if shape.len() != 2 || rows % (2 * heads) != 0 {
            return Err(format!(
                "{hf_name} has shape {shape:?}; its rows must split into {heads} heads of even size"
            )
            .into());
        }
    }
    Ok(GgufTensor {
        name,
        source,
        values: None,
        shape,
        stored,
        target,
        rope_heads,
        transposed,
        low_ranks,
    })
}

fn read_json(path: &Path) -> Result<Json> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?)
}

/// The split of Qwen2's pre-tokenizer in `tokenizer.json`. llama.cpp's
/// `qwen2` pre-tokenizer is this expression with the case-insensitive group
/// spelled out.
const QWEN2_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// The split of Llama 3's pre-tokenizer in `tokenizer.json`: Qwen2's with up
/// to three digits in one piece. llama.cpp's `llama-bpe` pre-tokenizer is this
/// expression with the case-insensitive group spelled out.
const LLAMA3_SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// llama.cpp's name for a byte-level pre-tokenizer it implements: `gpt-2`
/// for GPT-2's split, `smollm` for single digits split off first, `qwen2`
/// and `llama-bpe` for Qwen2's and Llama 3's own split followed by a
/// byte-level step without one.
fn pre_tokenizer_name(pre: &Json) -> Option<&'static str> {
    let byte_level = |p: &Json| {
        p["type"] == "ByteLevel" && p["use_regex"] != false && p["add_prefix_space"] != true
    };
    if byte_level(pre) {
        return Some("gpt-2");
    }
    match pre["pretokenizers"].as_array()?.as_slice() {
        [digits, split]
            if pre["type"] == "Sequence"
                && digits["type"] == "Digits"
                && digits["individual_digits"] == true
                && byte_level(split) =>
        {
            Some("smollm")
        }
        [split, bytes]
            if pre["type"] == "Sequence"
                && split["type"] == "Split"
                && split["behavior"] == "Isolated"
                && split["invert"] != true
                && bytes["type"] == "ByteLevel"
                && bytes["use_regex"] == false
                && bytes["add_prefix_space"] != true =>
        {
            match split["pattern"]["Regex"].as_str()? {
                QWEN2_SPLIT => Some("qwen2"),
                LLAMA3_SPLIT => Some("llama-bpe"),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether a BPE `tokenizer.json` is a SentencePiece tokenizer in one of the
/// two forms llama.cpp's `llama` tokenizer reproduces, both with byte fallback
/// and no `ignore_merges`. TinyLlama's has no pre-tokenizer and a normalizer
/// that puts `▁` in front of every piece of text between special tokens and
/// turns each space into `▁`. Mistral v0.3's has no normalizer and a Metaspace
/// pre-tokenizer of `prepend_scheme` `first`, which puts `▁` only in front of
/// a prompt that starts with neither a space nor a special token
/// ([`prepends_first_only`]). The scheme `always` does not count: it leaves
/// out the leading `▁` when the text starts with a space, where llama.cpp puts
/// it in.
fn is_sentencepiece(tokenizer: &Json) -> bool {
    let model = &tokenizer["model"];
    let normalizer = &tokenizer["normalizer"];
    let steps = normalizer["normalizers"].as_array().map(Vec::as_slice);
    let every_piece = tokenizer["pre_tokenizer"].is_null()
        && normalizer["type"] == "Sequence"
        && matches!(steps, Some([prepend, replace])
            if prepend["type"] == "Prepend"
                && prepend["prepend"] == "\u{2581}"
                && replace["type"] == "Replace"
                && replace["pattern"]["String"] == " "
                && replace["content"] == "\u{2581}");
    model["byte_fallback"] == true
        && model["ignore_merges"] != true
        && (every_piece || prepends_first_only(tokenizer))
}

/// Whether `tokenizer.json` has the Metaspace pre-tokenizer of Mistral v0.3.
fn prepends_first_only(tokenizer: &Json) -> bool {
    let pre = &tokenizer["pre_tokenizer"];
    tokenizer["normalizer"].is_null()
        && pre["type"] == "Metaspace"
        && pre["replacement"] == "\u{2581}"
        && pre["prepend_scheme"] == "first"
        && pre["split"] == false
}

/// The `general.name` of a file whose model is called `name`. llama.cpp reads
/// from it which special tokens swallow the white space behind them: in a name
/// with `phi-3` or `phi3` all but `<unk>`, `<s>` and `<|endoftext|>`, in any
/// other none. The name is changed where it would say otherwise than the
/// `rstrip` of the added tokens.
fn name_for_llama_cpp(name: &str, tokenizer: &Json) -> Result<String> {
    let kept = ["<unk>", "<s>", "<|endoftext|>"];
    let added = || tokenizer["added_tokens"].as_array().into_iter().flatten();
    let lower = name.to_ascii_lowercase();
    let says_phi3 = lower.contains("phi-3") || lower.contains("phi3");
    if let Some(token) =
        added().find(|token| token["lstrip"] == true || token["single_word"] == true)
    {
        return Err(format!(
            "tokenizer.json has the added token {} with lstrip or single_word, which llama.cpp \
             does not apply",
            token["content"]
        )
        .into());
    }
    if added().all(|token| token["rstrip"] != true) {
        if !says_phi3 {
            return Ok(name.to_string());
        }
        // The space keeps the name readable and out of llama.cpp's search.
        let mut spaced = name.to_string();
        for end in ["-3", "3"] {
            while let Some(at) = spaced.to_ascii_lowercase().find(&format!("phi{end}")) {
                spaced.insert(at + "phi".len(), ' ');
            }
        }
        return Ok(spaced);
    }
    let as_phi3 = added().all(|token| {
        let keeps = kept.iter().any(|kept| token["content"] == *kept);
        (token["rstrip"] == true) != keeps
    });
    // llama.cpp looks these up when the name says Phi-3.
    let has = |wanted: &str| added().any(|token| token["content"] == wanted);
    if !as_phi3 || !has("</s>") || !kept.iter().all(|kept| has(kept)) {
        return Err(
            "tokenizer.json has added tokens with rstrip that are not those of Phi-3; llama.cpp \
             knows no other set of tokens that swallow the white space behind them"
                .into(),
        );
    }
    Ok(if says_phi3 {
        name.to_string()
    } else {
        format!("Phi-3 {name}")
    })
}

/// Whether `token` is a byte token of a SentencePiece vocabulary, `<0x41>`.
fn is_byte_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 6
        && token.starts_with("<0x")
        && token.ends_with('>')
        && bytes[3..5].iter().all(u8::is_ascii_hexdigit)
}

/// The text a merge of `tokenizer.json` makes: `"a b"` or `["a", "b"]` give
/// `ab`.
fn merged_text(merge: &Json) -> Option<String> {
    match merge {
        Json::String(pair) => pair
            .split_once(' ')
            .map(|(left, right)| left.to_string() + right),
        Json::Array(pair) => match pair.as_slice() {
            [Json::String(left), Json::String(right)] => Some(left.clone() + right),
            _ => None,
        },
        _ => None,
    }
}

/// `tokenizer.ggml.scores` of a SentencePiece vocabulary. `tokenizer.json`
/// keeps no scores, but its merges are listed from the highest SentencePiece
/// score down, so a normal token scores minus one more than the rank of the
/// first merge that makes it. llama.cpp merges the pair whose token scores
/// highest first, so it merges in the order of the list. A normal token no
/// merge makes, a single character, scores below all of them. Byte tokens
/// and the unknown token score 0, added tokens -1000 and padding -10000, the
/// numbers llama.cpp's converter writes for them.
fn sentencepiece_scores(tokens: &[String], token_types: &[i32], merges: &[Json]) -> Vec<f32> {
    let ids: HashMap<&str, usize> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id))
        .collect();
    let mut from_merges = vec![None; tokens.len()];
    for (rank, merge) in merges.iter().enumerate() {
        if let Some(&id) = merged_text(merge).and_then(|text| ids.get(text.as_str())) {
            from_merges[id].get_or_insert(-((rank + 1) as f32));
        }
    }
    let unmerged = -((merges.len() + 1) as f32);
    token_types
        .iter()
        .zip(from_merges)
        .map(|(&token_type, score)| match token_type {
            NORMAL => score.unwrap_or(unmerged),
            CONTROL | USER_DEFINED => -1000.0,
            UNUSED => -10_000.0,
            _ => 0.0,
        })
        .collect()
}

/// Whether the `normalizer` of a `tokenizer.json` applies NFC, alone or as a
/// step of a sequence.
fn normalizes_nfc(normalizer: &Json) -> bool {
    normalizer["type"] == "NFC"
        || (normalizer["type"] == "Sequence"
            && normalizer["normalizers"]
                .as_array()
                .is_some_and(|steps| steps.iter().any(normalizes_nfc)))
}

/// Goes in front of every chat template in a file. Ollama compares the template
/// with those it knows and, when fewer than 100 characters differ, runs its own
/// version of the nearest one, which has no default system message for
/// instance. With this many characters more, no template is near one of
/// Ollama's. Jinja drops the comment and, as chat templates are rendered
/// (`trim_blocks`), the line end behind it, so what the template prints stays
/// the same.
const TEMPLATE_COMMENT: &str = concat!(
    "{# This is the chat template of the model, as Ferrotensor exported it. Ollama puts a template ",
    "of its own in place of one that differs from it in fewer than 100 characters, which can drop a ",
    "default system message; this comment is long enough to keep the template of the model. #}\n",
);

/// The `tokenizer.*` metadata of the byte-level BPE or SentencePiece
/// tokenizer in `model_dir`, padded with unused tokens to the `n_vocab`
/// embedding rows, and the `general.name` that goes with it for the model
/// `name`.
fn tokenizer_metadata(
    model_dir: &Path,
    name: &str,
    config: &Lfm2Config,
    n_vocab: usize,
    adapter: Option<&LoraCheckpoint>,
) -> Result<(Vec<(String, MetaValue)>, String)> {
    let tokenizer = read_json(&model_dir.join("tokenizer.json"))?;
    let config_path = model_dir.join("tokenizer_config.json");
    let tokenizer_config_text = if config_path.is_file() {
        Some(
            std::fs::read_to_string(&config_path)
                .map_err(|e| format!("cannot read {}: {e}", config_path.display()))?,
        )
    } else {
        None
    };
    let tokenizer_config = match tokenizer_config_text.as_deref() {
        Some(text) => serde_json::from_str::<Json>(text)
            .map_err(|e| format!("{}: {e}", config_path.display()))?,
        None => Json::Null,
    };
    let model = &tokenizer["model"];
    // Files as old as GPT-2's name no type; only BPE has merges.
    if model["type"] != "BPE" && !(model["type"].is_null() && model["merges"].is_array()) {
        return Err(format!(
            "tokenizer.json has a {} model; export-gguf writes only BPE tokenizers, byte-level \
             or SentencePiece BPE with byte fallback such as TinyLlama's",
            model["type"]
        )
        .into());
    }
    let pre = pre_tokenizer_name(&tokenizer["pre_tokenizer"]);
    let sentencepiece = pre.is_none() && is_sentencepiece(&tokenizer);
    if pre.is_none() && !sentencepiece {
        return Err(format!(
            "tokenizer.json has the pre-tokenizer {} and the normalizer {}; export-gguf knows the \
             byte-level ones of GPT-2, SmolLM, Qwen2 and Llama 3 (llama.cpp `gpt-2`, `smollm`, \
             `qwen2` and `llama-bpe`) and SentencePiece with byte fallback (llama.cpp `llama`) in \
             the forms of TinyLlama, a normalizer that puts \u{2581} in front and turns spaces into \
             \u{2581}, and of Mistral v0.3, a Metaspace step with prepend_scheme \"first\"",
            tokenizer["pre_tokenizer"], tokenizer["normalizer"]
        )
        .into());
    }
    // llama.cpp takes a word that is itself a token without looking at the
    // merges for `llama-bpe`, and for no other name written here.
    if (model["ignore_merges"] == true) != (pre == Some("llama-bpe")) {
        return Err(format!(
            "tokenizer.json has model.ignore_merges {}, but llama.cpp's `{}` tokenizer {}, so it \
             would split some words into other tokens",
            model["ignore_merges"],
            pre.unwrap_or("llama"),
            if pre == Some("llama-bpe") {
                "ignores the merges of a word that is a token"
            } else {
                "always merges"
            }
        )
        .into());
    }

    let mut slots: Vec<Option<(String, i32)>> = vec![None; n_vocab];
    let mut place = |token: &str, id: &Json, token_type: i32| -> Result<()> {
        let slot = id
            .as_u64()
            .and_then(|id| slots.get_mut(usize::try_from(id).ok()?))
            .ok_or_else(|| {
                format!(
                    "tokenizer.json gives {token:?} the id {id}, outside the {n_vocab} rows of \
                     the embeddings"
                )
            })?;
        *slot = Some((token.to_string(), token_type));
        Ok(())
    };
    let vocab = model["vocab"]
        .as_object()
        .ok_or("tokenizer.json has no model.vocab")?;
    for (token, id) in vocab {
        let token_type = if !sentencepiece {
            NORMAL
        } else if is_byte_token(token) {
            BYTE
        } else if model["unk_token"] == token.as_str() {
            UNKNOWN
        } else {
            NORMAL
        };
        place(token, id, token_type)?;
    }
    for added in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        let token = added["content"]
            .as_str()
            .ok_or("tokenizer.json has an added token without content")?;
        let control =
            added["special"] == true || (token.starts_with("<|") && token.ends_with("|>"));
        place(
            token,
            &added["id"],
            if control { CONTROL } else { USER_DEFINED },
        )?;
    }
    let (tokens, token_types): (Vec<String>, Vec<i32>) = slots
        .into_iter()
        .enumerate()
        .map(|(id, slot)| slot.unwrap_or_else(|| (format!("[PAD{id}]"), UNUSED)))
        .unzip();

    let merge_list = model["merges"]
        .as_array()
        .ok_or("tokenizer.json has no model.merges")?;
    let merges = merge_list
        .iter()
        .map(|merge| match merge {
            Json::String(pair) => Some(pair.clone()),
            Json::Array(pair) => match pair.as_slice() {
                [Json::String(left), Json::String(right)] => Some(format!("{left} {right}")),
                _ => None,
            },
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("tokenizer.json has a merge that is neither \"a b\" nor [\"a\", \"b\"]")?;

    let ids: HashMap<&str, u32> = tokens
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), id as u32))
        .collect();
    let mut special_ids = Vec::new();
    for (kind, key, from_config) in [
        ("bos", "bos_token_id", config.bos_token_id),
        ("eos", "eos_token_id", config.eos_token_ids.first().copied()),
        ("unk", "unknown_token_id", None),
        ("pad", "padding_token_id", None),
    ] {
        let named = &tokenizer_config[format!("{kind}_token")];
        let id = match named.as_str().or_else(|| named["content"].as_str()) {
            Some(content) => Some(*ids.get(content).ok_or_else(|| {
                format!("tokenizer_config.json names {kind}_token {content:?}, which tokenizer.json does not have")
            })?),
            None => from_config,
        };
        if let Some(id) = id {
            special_ids.push((format!("tokenizer.ggml.{key}"), MetaValue::U32(id)));
        }
    }
    // llama.cpp's SentencePiece tokenizer reads scores and no merges.
    let scores = sentencepiece.then(|| sentencepiece_scores(&tokens, &token_types, merge_list));
    let mut metadata = vec![
        (
            "tokenizer.ggml.model".to_string(),
            MetaValue::Str(if sentencepiece { "llama" } else { "gpt2" }.to_string()),
        ),
        (
            "tokenizer.ggml.pre".to_string(),
            MetaValue::Str(pre.unwrap_or("default").to_string()),
        ),
        ("tokenizer.ggml.tokens".to_string(), MetaValue::Strs(tokens)),
    ];
    if let Some(scores) = scores {
        metadata.push(("tokenizer.ggml.scores".to_string(), MetaValue::F32s(scores)));
    }
    metadata.push((
        "tokenizer.ggml.token_type".to_string(),
        MetaValue::I32s(token_types),
    ));
    if !sentencepiece {
        metadata.push(("tokenizer.ggml.merges".to_string(), MetaValue::Strs(merges)));
    } else if prepends_first_only(&tokenizer) {
        metadata.push((
            "tokenizer.ggml.metaspace.prepend_scheme".to_string(),
            MetaValue::Str("first".to_string()),
        ));
    }
    metadata.extend(special_ids);
    // Always write `add_bos_token`: when `tokenizer_config.json` omits it,
    // follow the tokenizer's post-processor (as Ferrotensor and llama.cpp's
    // converter do) so llama.cpp and Ollama do not fall back to a different
    // default for this tokenizer type. When `add_bos_token` is true and neither
    // config named `bos_token` / `bos_token_id`, emit the post-processor's BOS
    // id so the file never asks for a BOS without naming one.
    let mut prepended_bos_cache: Option<Option<(u32, String)>> = None;
    let mut load_prepended_bos = || -> Result<Option<(u32, String)>> {
        if let Some(cached) = &prepended_bos_cache {
            return Ok(cached.clone());
        }
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))?;
        let bos = tokenizer
            .prepended_bos_token()
            .map(|(id, s)| (id, s.to_string()));
        prepended_bos_cache = Some(bos.clone());
        Ok(bos)
    };
    let adds_bos = match tokenizer_config["add_bos_token"].as_bool() {
        Some(declared) => declared,
        None => load_prepended_bos()?.is_some(),
    };
    if adds_bos
        && !metadata
            .iter()
            .any(|(k, _)| k == "tokenizer.ggml.bos_token_id")
    {
        let Some((bos_id, _)) = load_prepended_bos()? else {
            return Err(
                "tokenizer_config.json sets add_bos_token true, but neither \
                 tokenizer_config.json, config.json, nor the tokenizer post-processor \
                 names a bos_token"
                    .into(),
            );
        };
        metadata.push((
            "tokenizer.ggml.bos_token_id".to_string(),
            MetaValue::U32(bos_id),
        ));
    }
    for (key, add) in [
        ("add_bos_token", Some(adds_bos)),
        ("add_eos_token", tokenizer_config["add_eos_token"].as_bool()),
    ] {
        if let Some(add) = add {
            metadata.push((format!("tokenizer.ggml.{key}"), MetaValue::Bool(add)));
        }
    }
    // For these two llama.cpp takes the space before punctuation out of the
    // text it prints unless the file says otherwise.
    let cleans = matches!(pre, Some("llama-bpe" | "gpt-2"));
    if cleans && tokenizer_config["clean_up_tokenization_spaces"] == false {
        metadata.push((
            "tokenizer.ggml.clean_spaces".to_string(),
            MetaValue::Bool(false),
        ));
    }
    // Written as convert_hf_to_gguf.py writes it. llama.cpp reads the key only
    // for UGM tokenizers today, so it does not normalize a BPE `qwen2` prompt.
    if normalizes_nfc(&tokenizer["normalizer"]) {
        metadata.push((
            "tokenizer.ggml.normalizer.nfc".to_string(),
            MetaValue::Bool(true),
        ));
    }
    let jinja = model_dir.join("chat_template.jinja");
    let jinja_text = if jinja.is_file() {
        Some(
            std::fs::read_to_string(&jinja)
                .map_err(|e| format!("cannot read {}: {e}", jinja.display()))?,
        )
    } else {
        None
    };
    // Uses the loader's lookup (`chat_template.jinja`, else `tokenizer_config.json`),
    // falling back to `chat_template.json` when no trained template is recorded.
    let loader_template =
        ferrotensor_loader::chat_template::ChatTemplate::primary_source_from_texts(
            jinja_text.as_deref(),
            tokenizer_config_text.as_deref(),
        )
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    let base_has_template = loader_template.is_some();
    let bos_info = if base_has_template {
        None
    } else if let Some(cached) = prepended_bos_cache {
        cached
    } else {
        crate::merge::base_tokenizer_bos(model_dir)
    };
    let prepend_bos = bos_info.is_some();
    let training_template =
        crate::merge::resolve_training_chat_template(adapter, base_has_template, prepend_bos);
    if training_template.is_some() {
        let has_bos_meta = metadata
            .iter()
            .any(|(k, _)| k == "tokenizer.ggml.bos_token_id");
        if !has_bos_meta {
            if let Some((bos_id, _)) = bos_info {
                metadata.push((
                    "tokenizer.ggml.bos_token_id".to_string(),
                    MetaValue::U32(bos_id),
                ));
            }
        }
    }
    let mut template = training_template.map(str::to_string).or(loader_template);
    if template.is_none() {
        let template_json = model_dir.join("chat_template.json");
        if template_json.is_file() {
            let text = std::fs::read_to_string(&template_json)
                .map_err(|e| format!("cannot read {}: {e}", template_json.display()))?;
            let value: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| format!("{}: {e}", template_json.display()))?;
            template = value
                .get("chat_template")
                .and_then(extract_chat_template_str)
                .or_else(|| extract_chat_template_str(&value));
        }
    }
    if let Some(template) = template {
        metadata.push((
            "tokenizer.chat_template".to_string(),
            MetaValue::Str(TEMPLATE_COMMENT.to_string() + &template),
        ));
    }
    Ok((metadata, name_for_llama_cpp(name, &tokenizer)?))
}

fn extract_chat_template_str(value: &serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        serde_json::Value::Array(items) => {
            if let Some(default_item) = items.iter().find(|item| {
                item.get("name").and_then(serde_json::Value::as_str) == Some("default")
            }) {
                return default_item
                    .get("template")
                    .and_then(serde_json::Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string);
            }
            items
                .iter()
                .find_map(|item| {
                    item.get("template")
                        .and_then(serde_json::Value::as_str)
                        .or_else(|| item.as_str())
                        .filter(|s| !s.trim().is_empty())
                })
                .map(str::to_string)
        }
        serde_json::Value::Object(map) => map
            .get("default")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string),
        _ => None,
    }
}

/// Everything before the tensor data: magic, version, counts, metadata and
/// tensor infos, padded with zeros to `alignment`.
fn gguf_header(
    metadata: &[(String, MetaValue)],
    tensors: &[GgufTensor<'_>],
    alignment: usize,
) -> Vec<u8> {
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend((metadata.len() as u64).to_le_bytes());
    for (key, value) in metadata {
        put_str(&mut header, key);
        value.write(&mut header);
    }
    let mut offset = 0;
    for tensor in tensors {
        put_str(&mut header, &tensor.name);
        header.extend((tensor.shape.len() as u32).to_le_bytes());
        for dim in tensor.shape.iter().rev() {
            header.extend((*dim as u64).to_le_bytes());
        }
        let ggml_type: u32 = match tensor.target {
            Float::F32 => 0,
            Float::F16 => 1,
            Float::Bf16 => 30,
        };
        header.extend(ggml_type.to_le_bytes());
        header.extend((offset as u64).to_le_bytes());
        offset += tensor.byte_len().next_multiple_of(alignment);
    }
    header.resize(header.len().next_multiple_of(alignment), 0);
    header
}

/// The Hugging Face row that row `r` of a `llama` query or key projection of
/// `rows` rows and `heads` heads comes from: row 2k + j of a head is row
/// k + j * head_dim / 2 in Hugging Face, which rotates the two halves of a
/// head where llama.cpp rotates adjacent pairs.
fn rope_source_row(r: usize, rows: usize, heads: usize) -> usize {
    let head_dim = rows / heads;
    let (head, i) = (r / head_dim, r % head_dim);
    head * head_dim + (i % 2) * (head_dim / 2) + i / 2
}

/// Writes `count` zero bytes.
fn write_zeros(out: &mut impl Write, mut count: usize) -> std::io::Result<()> {
    const ZEROS: [u8; 4096] = [0; 4096];
    while count > 0 {
        let chunk = count.min(ZEROS.len());
        out.write_all(&ZEROS[..chunk])?;
        count -= chunk;
    }
    Ok(())
}

/// Writes `tensor`, read from `weights` unless it holds its own values, then
/// zeros up to `alignment`.
fn write_tensor(
    weights: &WeightsContext,
    tensor: &GgufTensor<'_>,
    out: &mut impl Write,
    alignment: usize,
) -> std::result::Result<(), WriteError> {
    if let Some(values) = &tensor.values {
        check_float_values(
            &tensor.name,
            values,
            tensor.target,
            "export-gguf stores f16 weights",
        )?;
        let mut bytes = Vec::with_capacity(tensor.byte_len());
        tensor.target.encode(values, &mut bytes);
        out.write_all(&bytes)?;
        write_zeros(out, bytes.len().next_multiple_of(alignment) - bytes.len())?;
        return Ok(());
    }
    let mut written: std::result::Result<(), WriteError> = Ok(());
    weights
        .read_bytes(&tensor.source, |bytes, _| {
            written = write_rows(tensor, bytes, &mut *out, alignment);
        })
        .map_err(|e| WriteError::Io(std::io::Error::other(e)))?;
    written
}

/// Writes the rows of `tensor` from its source `bytes`, with the adapter
/// added, in the target type, then zeros up to `alignment`.
fn write_rows(
    tensor: &GgufTensor<'_>,
    bytes: &[u8],
    out: &mut impl Write,
    alignment: usize,
) -> std::result::Result<(), WriteError> {
    let cols = tensor.cols();
    let rows = tensor.shape.iter().product::<usize>() / cols;
    if tensor.transposed {
        return write_transposed(tensor, bytes, out, alignment);
    }
    let row_bytes = cols * tensor.stored.width();
    if tensor.stored == tensor.target && tensor.low_ranks.is_empty() {
        for r in 0..rows {
            let source_row = match tensor.rope_heads {
                Some(heads) => rope_source_row(r, rows, heads),
                None => r,
            };
            let slice = &bytes[source_row * row_bytes..(source_row + 1) * row_bytes];
            check_raw_finite(&tensor.source, tensor.stored, slice)?;
            out.write_all(slice)?;
        }
        let len = tensor.byte_len();
        write_zeros(out, len.next_multiple_of(alignment) - len)?;
        return Ok(());
    }
    let mut row = vec![0.0; cols];
    let mut encoded = Vec::with_capacity(cols * tensor.target.width());
    for r in 0..rows {
        let source_row = match tensor.rope_heads {
            Some(heads) => rope_source_row(r, rows, heads),
            None => r,
        };
        let start = source_row * row_bytes;
        tensor
            .stored
            .decode(&bytes[start..start + row_bytes], &mut row);
        for low_rank in &tensor.low_ranks {
            low_rank.add_to_row(source_row, &mut row);
        }
        check_float_values(
            &tensor.source,
            &row,
            tensor.target,
            "export-gguf stores f16 weights",
        )?;
        encoded.clear();
        tensor.target.encode(&row, &mut encoded);
        out.write_all(&encoded)?;
    }
    let len = tensor.byte_len();
    write_zeros(out, len.next_multiple_of(alignment) - len)?;
    Ok(())
}

/// [`write_rows`] for a tensor the checkpoint stores `[in, out]`, which goes
/// through memory whole: a row of the file is a column of the source.
fn write_transposed(
    tensor: &GgufTensor<'_>,
    bytes: &[u8],
    out: &mut impl Write,
    alignment: usize,
) -> std::result::Result<(), WriteError> {
    let (outputs, inputs) = (tensor.shape[0], tensor.cols());
    let mut values = vec![0.0; inputs * outputs];
    tensor.stored.decode(bytes, &mut values);
    for (input, row) in values.chunks_exact_mut(outputs).enumerate() {
        for low_rank in &tensor.low_ranks {
            low_rank.add_to_row(input, row);
        }
    }
    check_float_values(
        &tensor.source,
        &values,
        tensor.target,
        "export-gguf stores f16 weights",
    )?;
    let mut encoded = Vec::with_capacity(inputs * tensor.target.width());
    for output in 0..outputs {
        let column: Vec<f32> = (0..inputs).map(|i| values[i * outputs + output]).collect();
        encoded.clear();
        tensor.target.encode(&column, &mut encoded);
        out.write_all(&encoded)?;
    }
    let len = tensor.byte_len();
    write_zeros(out, len.next_multiple_of(alignment) - len)?;
    Ok(())
}

/// The tensors and metadata of an export, before any byte is written.
struct PreparedExport<'a> {
    arch: Arch,
    weights: WeightsContext,
    tensors: Vec<GgufTensor<'a>>,
    metadata: Vec<(String, MetaValue)>,
    context_length: usize,
    fused: FusedSizes,
}

/// Reads the model in `model_dir` and decides what an export writes: checks
/// that llama.cpp can run it, lists the tensors in file order and builds the
/// metadata with `general.alignment` set to `alignment`. The arguments and
/// refusals are those of [`export_gguf`].
fn prepare_export<'a>(
    model_dir: &Path,
    name: &str,
    adapter: Option<&'a LoraCheckpoint>,
    precision: GgufPrecision,
    alignment: usize,
) -> Result<PreparedExport<'a>> {
    let config_path = model_dir.join("config.json");
    let config = ModelLoader::load_config(&config_path)?;
    if let Some(raw) = config.model_type.as_deref() {
        validate_model_type(raw).map_err(|e| format!("{}: {e}", config_path.display()))?;
    }
    let arch = Arch::of(&config, &config_path)?;
    let spec = family_spec(&config).map_err(|e| format!("{}: {e}", config_path.display()))?;
    // `family_spec` accepts every activation that the forward pass runs, but
    // the file names none: llama.cpp runs a GPT-2 MLP with the tanh form of
    // GELU and the others with SiLU, so another one would load and give wrong
    // logits.
    let (act, act_name) = match arch {
        Arch::Gpt2 => (Act::GeluTanh, "gelu_new"),
        _ => (Act::Silu, "silu"),
    };
    if spec.act != act {
        return Err(format!(
            "{}: the activation \"{}\" is not supported: llama.cpp runs a {} MLP with {act_name}",
            config_path.display(),
            config.hidden_act.as_deref().unwrap_or(act_name),
            arch.name()
        )
        .into());
    }
    // A Qwen3 config can name a sliding layer and set no window. `family_spec`
    // leaves it to the model build, so ask for every layer here.
    for layer in 0..config.num_hidden_layers {
        spec.layer(layer)
            .map_err(|e| format!("{}: {e}", config_path.display()))?;
    }
    // llama.cpp reads the factors of a scaled RoPE for `llama` only; for the
    // other architectures it would run plain RoPE and give wrong logits.
    if spec.rope.is_some() && arch != Arch::Llama {
        return Err(format!(
            "{}: scaled RoPE (rope_type \"llama3\") is not supported for model_type {}: llama.cpp \
             reads its factors for llama models only",
            config_path.display(),
            arch.name()
        )
        .into());
    }
    if config.quantization.is_some() {
        return Err(format!(
            "{} has quantization: the base is quantized; export-gguf needs an F32, F16 or BF16 checkpoint",
            config_path.display()
        )
        .into());
    }
    if let Some(desc) = config.pre_quantized_description() {
        return Err(format!(
            "{} is already quantized (pre-quantized {desc}); export-gguf needs an F32, F16 or BF16 checkpoint",
            config_path.display()
        )
        .into());
    }
    // llama.cpp attends to the whole sequence in every architecture written
    // here. Up to the window that is what the model does too, so the file
    // ends there.
    let positions = config
        .max_position_embeddings
        .ok_or_else(|| format!("{} has no max_position_embeddings", config_path.display()))?;
    let context_length = (0..config.num_hidden_layers)
        .filter_map(|layer| spec.window(layer))
        .fold(positions, |length, window| length.min(window as usize));
    let heads = config.num_attention_heads;
    let head_dim = config.head_dim.unwrap_or(config.hidden_size / heads);

    if arch == Arch::Phi3 && heads * head_dim != config.hidden_size {
        return Err(format!(
            "{}: {heads} heads of {head_dim} values are not the hidden size {}, as llama.cpp's \
             phi3 needs them to be",
            config_path.display(),
            config.hidden_size
        )
        .into());
    }

    let mut weights = WeightsContext::new();
    weights.load_model_dir(model_dir)?;
    // A PiSSA adapter was trained on residual weights; they replace the
    // checkpoint's weights of the modules it adapts.
    if let Some(adapter) = adapter {
        crate::pissa::overlay_residual(&mut weights, adapter)?;
    }
    // Without `head_dim` it is hidden_size / heads here. Another reader may
    // take another default, so the weights have to agree with it.
    if let Ok(q) = weights.get_tensor_metadata("model.layers.0.self_attn.q_proj.weight") {
        if q.shape.first() != Some(&(heads * head_dim)) {
            return Err(format!(
                "{}: q_proj has shape {:?}, which does not fit {heads} heads of {head_dim} values; check head_dim",
                config_path.display(),
                q.shape
            )
            .into());
        }
    }
    let mut hf_names: Vec<&str> = weights.tensor_names().collect();
    hf_names.sort_unstable();
    if let Some(scales) = hf_names.iter().find(|n| n.ends_with(".scales")) {
        return Err(format!(
            "the base is pre-quantized ({scales} found); export-gguf needs an F32, F16 or BF16 checkpoint"
        )
        .into());
    }
    let fused = FusedSizes::from_config(&config);
    let mut adapters = match adapter {
        Some(adapter) => adapters_by_target(adapter, &weights, Ok(&fused))?,
        None => HashMap::new(),
    };
    let mut tensors = Vec::with_capacity(hf_names.len() + 2);
    if let Some(scaling) = &spec.rope {
        let factors = scaling.freq_factors(head_dim, spec.rope_theta);
        tensors.push(GgufTensor {
            name: "rope_freqs.weight".to_string(),
            source: String::new(),
            shape: vec![factors.len()],
            values: Some(factors),
            stored: Float::F32,
            target: Float::F32,
            rope_heads: None,
            transposed: false,
            low_ranks: Vec::new(),
        });
    }
    for hf_name in hf_names {
        // llama.cpp computes the rotary frequencies and the causal mask itself.
        let mask = [".attn.bias", ".attn.masked_bias"];
        if hf_name.ends_with(".rotary_emb.inv_freq")
            || (arch == Arch::Gpt2 && mask.iter().any(|end| hf_name.ends_with(end)))
        {
            continue;
        }
        let low_ranks = adapters
            .remove(hf_name)
            .map(|(_, low_ranks)| low_ranks)
            .unwrap_or_default();
        tensors.push(describe_tensor(
            &weights,
            hf_name,
            hf_name.to_string(),
            low_ranks,
            &config,
            arch,
            precision,
        )?);
    }
    // What is left is an lm_head tied to the embeddings.
    for (target, (source, low_ranks)) in adapters {
        tensors.push(describe_tensor(
            &weights, &target, source, low_ranks, &config, arch, precision,
        )?);
    }

    check_tensors_against_config(&config, arch, positions, head_dim, &tensors, &config_path)?;
    let n_vocab = config.vocab_size;
    let (tokenizer, name) = tokenizer_metadata(model_dir, name, &config, n_vocab, adapter)?;
    let u32_of = |key: &str, value: usize| -> Result<(String, MetaValue)> {
        let v = u32::try_from(value)
            .map_err(|_| format!("{key} is {value}, which exceeds u32::MAX"))?;
        Ok((key.to_string(), MetaValue::U32(v)))
    };
    // The model's keys carry the architecture name as their prefix.
    let key = |suffix: &str| format!("{}.{suffix}", arch.name());
    let mut metadata = vec![
        (
            "general.architecture".to_string(),
            MetaValue::Str(arch.name().to_string()),
        ),
        ("general.name".to_string(), MetaValue::Str(name)),
        u32_of("general.alignment", alignment)?,
        u32_of(
            "general.file_type",
            usize::from(precision == GgufPrecision::F16),
        )?,
        u32_of(&key("context_length"), context_length)?,
        u32_of(&key("embedding_length"), config.hidden_size)?,
        u32_of(&key("block_count"), config.num_hidden_layers)?,
        u32_of(&key("feed_forward_length"), config.intermediate_size)?,
        u32_of(&key("attention.head_count"), heads)?,
    ];
    if arch == Arch::Gpt2 {
        metadata.push((
            key("attention.layer_norm_epsilon"),
            MetaValue::F32(config.norm_eps),
        ));
    } else {
        metadata.extend([
            u32_of(
                &key("attention.head_count_kv"),
                config.num_key_value_heads.unwrap_or(heads),
            )?,
            u32_of(&key("attention.key_length"), head_dim)?,
            u32_of(&key("attention.value_length"), head_dim)?,
            (
                key("attention.layer_norm_rms_epsilon"),
                MetaValue::F32(config.norm_eps),
            ),
            (
                key("rope.freq_base"),
                MetaValue::F32(spec.rope_theta as f32),
            ),
            u32_of(&key("rope.dimension_count"), head_dim)?,
            u32_of(&key("vocab_size"), n_vocab)?,
        ]);
    }
    metadata.extend(tokenizer);
    Ok(PreparedExport {
        arch,
        weights,
        tensors,
        metadata,
        context_length,
        fused,
    })
}

/// Checks before the first byte is written that every tensor required by
/// `arch` for layers `0..config.num_hidden_layers` is present with the exact
/// shape `config` gives, and that no extra or duplicate tensor disagrees with
/// `config`.
fn check_tensors_against_config(
    config: &Lfm2Config,
    arch: Arch,
    positions: usize,
    head_dim: usize,
    tensors: &[GgufTensor<'_>],
    config_path: &Path,
) -> Result<()> {
    let mut by_name: HashMap<&str, &GgufTensor<'_>> = HashMap::with_capacity(tensors.len());
    for tensor in tensors {
        if by_name.insert(tensor.name.as_str(), tensor).is_some() {
            return Err(format!(
                "the checkpoint has more than one tensor mapping to {}",
                tensor.name
            )
            .into());
        }
    }
    let (hidden, vocab, inter) = (
        config.hidden_size,
        config.vocab_size,
        config.intermediate_size,
    );
    let heads = config.num_attention_heads;
    let kv_heads = config.num_key_value_heads.unwrap_or(heads);
    let q_rows = heads.saturating_mul(head_dim);
    let kv_rows = kv_heads.saturating_mul(head_dim);

    let mut required: Vec<(String, Vec<usize>)> = vec![
        ("token_embd.weight".into(), vec![vocab, hidden]),
        ("output_norm.weight".into(), vec![hidden]),
    ];
    let mut optional: Vec<(String, Vec<usize>)> =
        vec![("rope_freqs.weight".into(), vec![head_dim / 2])];
    if config.tie_word_embeddings == Some(false) {
        required.push(("output.weight".into(), vec![vocab, hidden]));
    } else {
        optional.push(("output.weight".into(), vec![vocab, hidden]));
    }
    if arch == Arch::Gpt2 {
        required.push(("position_embd.weight".into(), vec![positions, hidden]));
        required.push(("output_norm.bias".into(), vec![hidden]));
    }
    for layer in 0..config.num_hidden_layers {
        let p = format!("blk.{layer}");
        match arch {
            Arch::Gpt2 => {
                for (suffix, shape) in [
                    ("attn_norm.weight", vec![hidden]),
                    ("attn_norm.bias", vec![hidden]),
                    ("attn_qkv.weight", vec![3 * hidden, hidden]),
                    ("attn_qkv.bias", vec![3 * hidden]),
                    ("attn_output.weight", vec![hidden, hidden]),
                    ("attn_output.bias", vec![hidden]),
                    ("ffn_norm.weight", vec![hidden]),
                    ("ffn_norm.bias", vec![hidden]),
                    ("ffn_up.weight", vec![inter, hidden]),
                    ("ffn_up.bias", vec![inter]),
                    ("ffn_down.weight", vec![hidden, inter]),
                    ("ffn_down.bias", vec![hidden]),
                ] {
                    required.push((format!("{p}.{suffix}"), shape));
                }
            }
            Arch::Phi3 => {
                for (suffix, shape) in [
                    ("attn_norm.weight", vec![hidden]),
                    ("attn_qkv.weight", vec![q_rows + 2 * kv_rows, hidden]),
                    ("attn_output.weight", vec![hidden, q_rows]),
                    ("ffn_norm.weight", vec![hidden]),
                    ("ffn_up.weight", vec![2 * inter, hidden]),
                    ("ffn_down.weight", vec![hidden, inter]),
                ] {
                    required.push((format!("{p}.{suffix}"), shape));
                }
            }
            Arch::Llama | Arch::Qwen2 | Arch::Qwen3 => {
                for (suffix, shape) in [
                    ("attn_norm.weight", vec![hidden]),
                    ("attn_q.weight", vec![q_rows, hidden]),
                    ("attn_k.weight", vec![kv_rows, hidden]),
                    ("attn_v.weight", vec![kv_rows, hidden]),
                    ("attn_output.weight", vec![hidden, q_rows]),
                    ("ffn_norm.weight", vec![hidden]),
                    ("ffn_gate.weight", vec![inter, hidden]),
                    ("ffn_up.weight", vec![inter, hidden]),
                    ("ffn_down.weight", vec![hidden, inter]),
                ] {
                    required.push((format!("{p}.{suffix}"), shape));
                }
                if arch == Arch::Qwen2 {
                    for (suffix, shape) in [
                        ("attn_q.bias", vec![q_rows]),
                        ("attn_k.bias", vec![kv_rows]),
                        ("attn_v.bias", vec![kv_rows]),
                    ] {
                        required.push((format!("{p}.{suffix}"), shape));
                    }
                }
                if arch == Arch::Qwen3 {
                    for suffix in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                        required.push((format!("{p}.{suffix}"), vec![head_dim]));
                    }
                }
            }
        }
    }

    let mut known = std::collections::HashSet::with_capacity(required.len() + optional.len());
    for (name, wanted) in &required {
        known.insert(name.as_str());
        let tensor = by_name.get(name.as_str()).ok_or_else(|| {
            format!(
                "{}: the checkpoint is missing required {} tensor {name}",
                config_path.display(),
                arch.name()
            )
        })?;
        if tensor.shape != *wanted {
            return Err(format!(
                "{}: tensor {} ({name}) has shape {:?}, which disagrees with config.json ({wanted:?})",
                config_path.display(),
                tensor.source,
                tensor.shape
            )
            .into());
        }
    }
    for (name, wanted) in &optional {
        known.insert(name.as_str());
        if let Some(tensor) = by_name.get(name.as_str()) {
            if tensor.shape != *wanted {
                return Err(format!(
                    "{}: tensor {} ({name}) has shape {:?}, which disagrees with config.json ({wanted:?})",
                    config_path.display(),
                    tensor.source,
                    tensor.shape
                )
                .into());
            }
        }
    }
    if let Some(extra) = tensors.iter().find(|t| !known.contains(t.name.as_str())) {
        return Err(format!(
            "{}: checkpoint holds tensor {} ({}), which config.json does not describe",
            config_path.display(),
            extra.source,
            extra.name
        )
        .into());
    }
    Ok(())
}

/// Write the model in `model_dir`, with `adapter` added to its weights when
/// given, to the new GGUF file `out`, named `name`.
///
/// # Errors
///
/// Fails, before writing, when `out` exists, when `config.json` is not
/// `model_type` `gpt2`, `llama`, `mistral`, `phi3`, `qwen2` or `qwen3` or has no
/// `max_position_embeddings`, when llama.cpp cannot run its settings, when
/// the base is quantized (`quantization` in `config.json`, `.scales` tensors
/// or a tensor that is not F32, F16 or BF16), when a tensor is missing or
/// disagrees in shape with `config.json`, when a tensor is not one the
/// export writes for that architecture (a projection bias in a `llama`
/// model, say), when the tokenizer is neither byte-level BPE with a
/// pre-tokenizer llama.cpp knows nor SentencePiece BPE with byte fallback in a
/// form llama.cpp reproduces, or when the adapter does not match the base. A
/// non-finite weight value or a value that overflows f16 is found while
/// writing, and the unfinished temporary file is removed. I/O errors while
/// writing are returned as they occur, as `std::io::Error`.
pub fn export_gguf(
    model_dir: &Path,
    name: &str,
    adapter: Option<&LoraCheckpoint>,
    out: &Path,
    precision: GgufPrecision,
) -> Result<GgufReport> {
    if out.exists() {
        return Err(format!("{} exists; export-gguf writes a new file", out.display()).into());
    }
    check_output_parent(out)?;
    let PreparedExport {
        weights,
        tensors,
        metadata,
        context_length,
        ..
    } = prepare_export(model_dir, name, adapter, precision, ALIGNMENT)?;
    let has_chat_template = metadata.iter().any(|(k, _)| k == "tokenizer.chat_template");
    let header = gguf_header(&metadata, &tensors, ALIGNMENT);

    write_through_temp_file_checked(out, |file| {
        file.write_all(&header)?;
        for tensor in &tensors {
            write_tensor(&weights, tensor, file, ALIGNMENT)?;
        }
        Ok(())
    })?;
    Ok(GgufReport {
        tensors: tensors.len(),
        merged: tensors.iter().filter(|t| !t.low_ranks.is_empty()).count(),
        has_chat_template,
        context_length,
    })
}

/// The refusal of an adapter that llama.cpp could only apply to a whole weight.
fn part_of_fused(target: &str) -> Box<dyn std::error::Error> {
    format!(
        "the adapter adapts projections that {target} holds together, and llama.cpp applies an \
         adapter to a whole weight; export it merged (without --adapter-only)"
    )
    .into()
}

/// Write the LoRA `adapter` of the model in `model_dir` on its own to the new GGUF file `out` named `name`, in the layout of
/// llama.cpp's `convert_lora_to_gguf.py`, so that `llama.cpp --lora` adds to
/// the model's GGUF what [`export_gguf`] with the adapter adds.
///
/// # Errors
///
/// Fails, before writing, when `out` exists, when `config.json` is not
/// `model_type` `gpt2`, `llama`, `mistral`, `phi3`, `qwen2` or `qwen3`, when the
/// adapter has no LoRA metadata, holds trained base weights, does not match the
/// base, has alpha 0 or is a PiSSA adapter, and when it adapts the embeddings,
/// an `lm_head` tied to them or one projection of a fused weight. I/O errors while writing are returned as they occur, as
/// `std::io::Error`.
pub fn export_gguf_adapter(
    model_dir: &Path,
    name: &str,
    adapter: &LoraCheckpoint,
    out: &Path,
) -> Result<GgufReport> {
    if out.exists() {
        return Err(format!("{} exists; export-gguf writes a new file", out.display()).into());
    }
    check_output_parent(out)?;
    let config_path = model_dir.join("config.json");
    let config = ModelLoader::load_config(&config_path)?;
    if let Some(raw) = config.model_type.as_deref() {
        validate_model_type(raw).map_err(|e| format!("{}: {e}", config_path.display()))?;
    }
    let arch = Arch::of(&config, &config_path)?;
    // No check of the config's family or window, as `export_gguf` makes: the
    // adapter holds no positions, activation, or RoPE table, and applies over
    // any base GGUF of the same architecture.
    let meta = adapter.metadata.as_ref().ok_or(
        "the adapter has no LoRA metadata (rank/alpha); it was not written by Ferrotensor",
    )?;
    if meta.pissa_base.is_some() {
        return Err(
            "the adapter is a PiSSA adapter, trained on residual weights that the base \
                    model's GGUF does not hold; export it merged (without --adapter-only)"
                .into(),
        );
    }
    // llama.cpp applies an adapter whose alpha is 0 at scale 1, where the
    // merged export adds nothing.
    if meta.alpha == 0.0 {
        return Err(
            "the adapter has alpha 0, which llama.cpp reads as scale 1 where the merged \
             export adds nothing; export it merged (without --adapter-only)"
                .into(),
        );
    }
    let mut weights = WeightsContext::new();
    weights.load_model_dir(model_dir)?;
    let fused = FusedSizes::from_config(&config);
    let mut adapted: Vec<(String, (String, Vec<LowRank<'_>>))> =
        adapters_by_target(adapter, &weights, Ok(&fused))?
            .into_iter()
            .collect();
    adapted.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let heads = config.num_attention_heads;
    let mut tensors = Vec::with_capacity(2 * adapted.len());
    for (target, (source, low_ranks)) in &adapted {
        if target != source {
            return Err(format!(
                "the adapter adapts {target}, which this model ties to {source}; llama.cpp has \
                 no separate output weight to apply it to, so export it merged (without \
                 --adapter-only)"
            )
            .into());
        }
        let tensor = gguf_tensor_name(target, arch)
            .filter(|t| t != "token_embd.weight")
            .ok_or_else(|| {
                format!(
                    "the adapter adapts {target}; --adapter-only writes adapters of the \
                     attention and MLP projections and of an untied lm_head"
                )
            })?;
        let [low_rank] = low_ranks.as_slice() else {
            return Err(part_of_fused(target));
        };
        if !low_rank.is_whole() {
            return Err(part_of_fused(target));
        }
        let (rank, in_dim, out_dim) = low_rank.dims();
        // llama.cpp's converter reorders the rows of a llama query or key
        // projection within each head (for the key, each key/value head), and
        // the rows of their lora_b the same way.
        let rope_heads = if arch != Arch::Llama {
            None
        } else if target.ends_with(".self_attn.q_proj.weight") {
            Some(heads)
        } else if target.ends_with(".self_attn.k_proj.weight") {
            Some(config.num_key_value_heads.unwrap_or(heads))
        } else {
            None
        };
        if let Some(heads) = rope_heads {
            if out_dim % (2 * heads) != 0 {
                return Err(format!(
                    "{target} has {out_dim} rows; they must split into {heads} heads of even size"
                )
                .into());
            }
        }
        let (a, b) = low_rank.factors(|o| match rope_heads {
            Some(heads) => rope_source_row(o, out_dim, heads),
            None => o,
        });
        for (suffix, shape, values) in [
            ("lora_a", vec![rank, in_dim], a),
            ("lora_b", vec![out_dim, rank], b),
        ] {
            tensors.push(GgufTensor {
                name: format!("{tensor}.{suffix}"),
                source: String::new(),
                values: Some(values),
                shape,
                stored: Float::F32,
                target: Float::F32,
                rope_heads: None,
                transposed: false,
                low_ranks: Vec::new(),
            });
        }
    }
    if tensors.is_empty() {
        return Err("the adapter holds no LoRA tensors".into());
    }
    // The keys `convert_lora_to_gguf.py` writes; llama.cpp adds
    // `alpha / rank * lora_b lora_a` to each weight named in the file.
    let metadata = vec![
        (
            "general.architecture".to_string(),
            MetaValue::Str(arch.name().to_string()),
        ),
        (
            "general.type".to_string(),
            MetaValue::Str("adapter".to_string()),
        ),
        ("general.name".to_string(), MetaValue::Str(name.to_string())),
        (
            "general.alignment".to_string(),
            MetaValue::U32(ALIGNMENT as u32),
        ),
        (
            "adapter.type".to_string(),
            MetaValue::Str("lora".to_string()),
        ),
        ("adapter.lora.alpha".to_string(), MetaValue::F32(meta.alpha)),
    ];
    let header = gguf_header(&metadata, &tensors, ALIGNMENT);
    write_through_temp_file_checked(out, |file| {
        file.write_all(&header)?;
        for tensor in &tensors {
            write_tensor(&weights, tensor, file, ALIGNMENT)?;
        }
        Ok(())
    })?;
    Ok(GgufReport {
        tensors: tensors.len(),
        merged: adapted.len(),
        has_chat_template: false,
        context_length: 0,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::checkpoint::LoraMetadata;
    use crate::merge::temp_files_of;
    use std::path::PathBuf;

    /// The value of `tokenizer.chat_template` for a model with `template`.
    fn exported_template(template: &str) -> MetaValue {
        MetaValue::Str(TEMPLATE_COMMENT.to_string() + template)
    }

    /// Reads GGUF bytes back: metadata, tensor infos (name, dims, ggml type,
    /// offset) and where the tensor data starts.
    struct Cursor<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl Cursor<'_> {
        fn take<const N: usize>(&mut self) -> [u8; N] {
            let taken = self.bytes[self.at..self.at + N].try_into().unwrap();
            self.at += N;
            taken
        }

        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take())
        }

        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.take())
        }

        fn string(&mut self) -> String {
            let len = self.u64() as usize;
            let text = String::from_utf8(self.bytes[self.at..self.at + len].to_vec()).unwrap();
            self.at += len;
            text
        }

        fn value(&mut self) -> MetaValue {
            match self.u32() {
                4 => MetaValue::U32(self.u32()),
                10 => MetaValue::U64(self.u64()),
                6 => MetaValue::F32(f32::from_le_bytes(self.take())),
                7 => MetaValue::Bool(self.take::<1>()[0] == 1),
                8 => MetaValue::Str(self.string()),
                9 => {
                    let item_type = self.u32();
                    let len = self.u64();
                    match item_type {
                        8 => MetaValue::Strs((0..len).map(|_| self.string()).collect()),
                        5 => MetaValue::I32s(
                            (0..len).map(|_| i32::from_le_bytes(self.take())).collect(),
                        ),
                        6 => MetaValue::F32s(
                            (0..len).map(|_| f32::from_le_bytes(self.take())).collect(),
                        ),
                        other => panic!("array of value type {other}"),
                    }
                }
                other => panic!("value type {other}"),
            }
        }
    }

    pub(super) struct Parsed {
        pub(super) metadata: Vec<(String, MetaValue)>,
        pub(super) tensors: Vec<(String, Vec<u64>, u32, u64)>,
        pub(super) data_start: usize,
    }

    pub(super) fn parse(bytes: &[u8]) -> Parsed {
        let mut cursor = Cursor { bytes, at: 0 };
        assert_eq!(&cursor.take::<4>(), b"GGUF");
        assert_eq!(cursor.u32(), 3, "version");
        let n_tensors = cursor.u64();
        let n_metadata = cursor.u64();
        let metadata: Vec<(String, MetaValue)> = (0..n_metadata)
            .map(|_| (cursor.string(), cursor.value()))
            .collect();
        let tensors = (0..n_tensors)
            .map(|_| {
                let name = cursor.string();
                let n_dims = cursor.u32();
                let dims = (0..n_dims).map(|_| cursor.u64()).collect();
                (name, dims, cursor.u32(), cursor.u64())
            })
            .collect();
        let alignment = metadata
            .iter()
            .find_map(|(key, value)| match (key.as_str(), value) {
                ("general.alignment", MetaValue::U32(a)) => Some(*a as usize),
                _ => None,
            })
            .unwrap_or(ALIGNMENT);
        Parsed {
            metadata,
            tensors,
            data_start: cursor.at.next_multiple_of(alignment),
        }
    }

    pub(super) fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_gguf_{}_{tag}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(super) fn write_json(path: &Path, value: &Json) {
        std::fs::write(path, value.to_string()).unwrap();
    }

    /// A byte-level BPE tokenizer with 4 words, 3 added tokens and both
    /// merge formats, and its config.
    fn write_tiny_tokenizer(dir: &Path) {
        write_json(
            &dir.join("tokenizer.json"),
            &serde_json::json!({
                "added_tokens": [
                    { "id": 4, "content": "<|endoftext|>", "special": true },
                    { "id": 5, "content": "<|im_end|>", "special": true },
                    { "id": 6, "content": "<x>", "special": false }
                ],
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        { "type": "Digits", "individual_digits": true },
                        { "type": "ByteLevel", "add_prefix_space": false, "use_regex": true }
                    ]
                },
                "model": {
                    "type": "BPE",
                    "vocab": { "a": 0, "b": 1, "ab": 2, "abb": 3 },
                    "merges": ["a b", ["ab", "b"]]
                }
            }),
        );
        write_json(
            &dir.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<|endoftext|>",
                "eos_token": { "content": "<|im_end|>" },
                "add_bos_token": false,
                "chat_template": "{{ messages }}"
            }),
        );
    }

    /// The tokenizer metadata of [`write_tiny_tokenizer`] for 8 embedding rows,
    /// written out by hand.
    fn tiny_tokenizer_metadata() -> Vec<(String, MetaValue)> {
        let strs = |items: &[&str]| MetaValue::Strs(items.iter().map(|s| s.to_string()).collect());
        vec![
            ("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), MetaValue::Str("smollm".into())),
            (
                "tokenizer.ggml.tokens".into(),
                strs(&[
                    "a",
                    "b",
                    "ab",
                    "abb",
                    "<|endoftext|>",
                    "<|im_end|>",
                    "<x>",
                    "[PAD7]",
                ]),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::I32s(vec![1, 1, 1, 1, 3, 3, 4, 5]),
            ),
            ("tokenizer.ggml.merges".into(), strs(&["a b", "ab b"])),
            ("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(4)),
            ("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(5)),
            (
                "tokenizer.ggml.add_bos_token".into(),
                MetaValue::Bool(false),
            ),
            (
                "tokenizer.chat_template".into(),
                exported_template("{{ messages }}"),
            ),
        ]
    }

    /// Tensors of the tiny model: 8 tokens, width 8, 2 query heads of size
    /// 4, 1 key/value head, feed-forward width 4, one block, untied output.
    /// Values are multiples of 0.25 in [-5, 5], exact in f16.
    pub(super) fn tiny_tensors() -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("lm_head.weight", vec![8, 8]),
            ("model.embed_tokens.weight", vec![8, 8]),
            ("model.layers.0.input_layernorm.weight", vec![8]),
            ("model.layers.0.mlp.down_proj.weight", vec![8, 4]),
            ("model.layers.0.mlp.gate_proj.weight", vec![4, 8]),
            ("model.layers.0.mlp.up_proj.weight", vec![4, 8]),
            ("model.layers.0.post_attention_layernorm.weight", vec![8]),
            ("model.layers.0.self_attn.k_proj.weight", vec![4, 8]),
            ("model.layers.0.self_attn.o_proj.weight", vec![8, 8]),
            ("model.layers.0.self_attn.q_proj.weight", vec![8, 8]),
            ("model.layers.0.self_attn.rotary_emb.inv_freq", vec![2]),
            ("model.layers.0.self_attn.v_proj.weight", vec![4, 8]),
            ("model.norm.weight", vec![8]),
        ]
    }

    pub(super) fn tiny_values(tensor_idx: usize, len: usize) -> Vec<f32> {
        (0..len)
            .map(|e| ((e + 3 * tensor_idx) % 41) as f32 * 0.25 - 5.0)
            .collect()
    }

    fn tiny_config() -> Json {
        serde_json::json!({
            "model_type": "llama",
            "hidden_size": 8,
            "intermediate_size": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "vocab_size": 8,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false
        })
    }

    pub(super) fn write_tiny_model(tag: &str) -> PathBuf {
        write_model(tag, &tiny_config(), tiny_tensors(), write_tiny_tokenizer)
    }

    /// A model directory with `config`, `tensors` filled by [`tiny_values`]
    /// in f32, and the tokenizer files `write_tokenizer` writes.
    fn write_model(
        tag: &str,
        config: &Json,
        tensors: Vec<(&'static str, Vec<usize>)>,
        write_tokenizer: fn(&Path),
    ) -> PathBuf {
        let dir = temp_dir(tag);
        write_json(&dir.join("config.json"), config);
        let bytes: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
            .into_iter()
            .enumerate()
            .map(|(idx, (name, shape))| {
                let values = tiny_values(idx, shape.iter().product());
                (
                    name,
                    shape,
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            })
            .collect();
        let views = bytes.iter().map(|(name, shape, bytes)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .unwrap();
            (name.to_string(), view)
        });
        let file = safetensors::tensor::serialize(views, &None).unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        write_tokenizer(&dir);
        dir
    }

    /// `values` (`[rows, cols]`) with the rows in `row_order`, encoded as f16
    /// or f32.
    fn expected_bytes(values: &[f32], cols: usize, row_order: &[usize], f16: bool) -> Vec<u8> {
        row_order
            .iter()
            .flat_map(|&r| &values[r * cols..(r + 1) * cols])
            .flat_map(|&v| {
                if f16 {
                    half::f16::from_f32(v).to_le_bytes().to_vec()
                } else {
                    v.to_le_bytes().to_vec()
                }
            })
            .collect()
    }

    /// Checks an export of the tiny Llama model; see [`check_tensors`]. The
    /// row order is hand-written for llama.cpp: per head of 4 rows, 0 2 1 3.
    fn check_export(file: &Path, f16: bool, q_row0_delta: f32) -> Vec<(String, MetaValue)> {
        let gguf_names = [
            "output.weight",
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_output.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_v.weight",
            "output_norm.weight",
        ];
        let row_order = |hf_name: &str| match hf_name {
            "model.layers.0.self_attn.q_proj.weight" => Some(vec![0, 2, 1, 3, 4, 6, 5, 7]),
            "model.layers.0.self_attn.k_proj.weight" => Some(vec![0, 2, 1, 3]),
            _ => None,
        };
        check_tensors(
            file,
            f16,
            tiny_tensors(),
            &gguf_names,
            row_order,
            q_row0_delta,
        )
    }

    /// Reads the exported file and checks the tensor table against the
    /// source `tensors`: names, reversed dims, types, aligned back-to-back
    /// offsets and bytes. `row_order` gives the source row of each output
    /// row for the tensors whose rows move. Returns the metadata.
    /// `q_row0_delta` is added to the first row of the query weight in the
    /// expectation.
    fn check_tensors(
        file: &Path,
        f16: bool,
        tensors: Vec<(&'static str, Vec<usize>)>,
        gguf_names: &[&str],
        row_order: impl Fn(&str) -> Option<Vec<usize>>,
        q_row0_delta: f32,
    ) -> Vec<(String, MetaValue)> {
        let bytes = std::fs::read(file).unwrap();
        let parsed = parse(&bytes);
        let sources: Vec<(usize, (&str, Vec<usize>))> = tensors
            .into_iter()
            .enumerate()
            .filter(|(_, (name, _))| !name.ends_with("inv_freq"))
            .collect();
        assert_eq!(parsed.tensors.len(), gguf_names.len());
        let mut offset = 0;
        for ((name, dims, ggml_type, tensor_offset), (gguf_name, (idx, (hf_name, shape)))) in
            parsed.tensors.iter().zip(gguf_names.iter().zip(sources))
        {
            assert_eq!(name, gguf_name);
            let reversed: Vec<u64> = shape.iter().rev().map(|&d| d as u64).collect();
            assert_eq!(dims, &reversed, "{name}");
            let half = f16 && shape.len() == 2;
            assert_eq!(*ggml_type, u32::from(half), "{name}");
            assert_eq!(*tensor_offset, offset, "{name}");
            assert_eq!(tensor_offset % ALIGNMENT as u64, 0);

            let mut values = tiny_values(idx, shape.iter().product());
            let cols = *shape.last().unwrap();
            let rows = values.len() / cols;
            if hf_name == "model.layers.0.self_attn.q_proj.weight" {
                values[..cols].iter_mut().for_each(|v| *v += q_row0_delta);
            }
            let order = row_order(hf_name).unwrap_or_else(|| (0..rows).collect());
            let expected = expected_bytes(&values, cols, &order, half);
            let start = parsed.data_start + *tensor_offset as usize;
            assert_eq!(&bytes[start..start + expected.len()], expected, "{name}");
            offset += expected.len().next_multiple_of(ALIGNMENT) as u64;
        }
        assert_eq!(bytes.len(), parsed.data_start + offset as usize);
        parsed.metadata
    }

    fn expected_metadata(file_type: u32) -> Vec<(String, MetaValue)> {
        let u32_of = |key: &str, v: u32| (key.to_string(), MetaValue::U32(v));
        let mut metadata = vec![
            (
                "general.architecture".to_string(),
                MetaValue::Str("llama".into()),
            ),
            ("general.name".to_string(), MetaValue::Str("tiny".into())),
            u32_of("general.alignment", 32),
            u32_of("general.file_type", file_type),
            u32_of("llama.context_length", 64),
            u32_of("llama.embedding_length", 8),
            u32_of("llama.block_count", 1),
            u32_of("llama.feed_forward_length", 4),
            u32_of("llama.attention.head_count", 2),
            u32_of("llama.attention.head_count_kv", 1),
            u32_of("llama.attention.key_length", 4),
            u32_of("llama.attention.value_length", 4),
            (
                "llama.attention.layer_norm_rms_epsilon".to_string(),
                MetaValue::F32(1e-5),
            ),
            ("llama.rope.freq_base".to_string(), MetaValue::F32(10000.0)),
            u32_of("llama.rope.dimension_count", 4),
            u32_of("llama.vocab_size", 8),
        ];
        metadata.extend(tiny_tokenizer_metadata());
        metadata
    }

    #[test]
    fn gpt_neo_gpt_neox_and_opt_are_refused_by_gguf_arch_lookup() {
        let arch_of = |model_type: &str| {
            let mut cfg = tiny_config();
            cfg["model_type"] = model_type.into();
            let parsed = ModelLoader::config_from_bytes(
                Path::new("config.json"),
                cfg.to_string().as_bytes(),
            )
            .unwrap();
            Arch::of(&parsed, Path::new("config.json"))
        };
        assert!(arch_of("bloom").is_err());
        assert!(arch_of("gpt_neo").is_err());
        assert!(arch_of("gpt_neox").is_err());
        assert!(arch_of("opt").is_err());
        assert!(arch_of("starcoder2").is_err());
        assert!(arch_of("granite").is_err());
        assert!(arch_of("smollm3").is_err());
        assert!(arch_of("lfm2").is_err());
        assert_eq!(arch_of("gpt2").unwrap(), Arch::Gpt2);
        assert_eq!(arch_of("llama").unwrap(), Arch::Llama);
    }

    #[test]
    fn f16_export_has_every_key_tensor_and_byte() {
        let dir = write_tiny_model("f16");
        let out = dir.join("tiny.gguf");
        let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        assert_eq!(
            report,
            GgufReport {
                tensors: 12,
                merged: 0,
                has_chat_template: true,
                context_length: 64,
            }
        );
        assert_eq!(check_export(&out, true, 0.0), expected_metadata(1));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn f32_export_keeps_every_tensor_in_f32() {
        let dir = write_tiny_model("f32");
        let out = dir.join("tiny.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F32).unwrap();
        assert_eq!(check_export(&out, false, 0.0), expected_metadata(0));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_adapter_is_added_before_the_rows_are_reordered() {
        let dir = write_tiny_model("lora");
        // Rank 1, alpha 1: the delta (A B)^T has B[o] * A[i] at row o, so
        // only row 0 of q_proj changes, by 0.25 everywhere.
        let mut b = vec![0.0; 8];
        b[0] = 1.0;
        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], vec![0.25; 8]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 8], b),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        let out = dir.join("tiny.gguf");
        let report = export_gguf(&dir, "tiny", Some(&adapter), &out, GgufPrecision::F16).unwrap();
        assert_eq!(
            report,
            GgufReport {
                tensors: 12,
                merged: 1,
                has_chat_template: true,
                context_length: 64,
            }
        );
        check_export(&out, true, 0.25);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The f32 values of tensor `name` of a parsed GGUF file, with its dims.
    fn tensor_f32(bytes: &[u8], parsed: &Parsed, name: &str) -> (Vec<u64>, Vec<f32>) {
        let (_, dims, ggml_type, offset) = parsed
            .tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("no tensor {name}"));
        assert_eq!(*ggml_type, 0, "{name} is f32");
        let len = dims.iter().product::<u64>() as usize;
        let start = parsed.data_start + *offset as usize;
        let values = bytes[start..start + 4 * len]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        (dims.clone(), values)
    }

    /// A rank-2, alpha-3 adapter on each of `modules` (name, in, out), with
    /// different values in every tensor.
    pub(super) fn rank2_adapter(modules: &[(&str, usize, usize)]) -> LoraCheckpoint {
        let rank = 2;
        let mut tensors = HashMap::new();
        for (m, &(module, in_dim, out_dim)) in modules.iter().enumerate() {
            let a = (0..in_dim * rank)
                .map(|e| ((e + 5 * m) % 7) as f32 * 0.125 - 0.375)
                .collect();
            let b = (0..rank * out_dim)
                .map(|e| ((e + 3 * m) % 5) as f32 * 0.25 - 0.5)
                .collect();
            tensors.insert(format!("{module}.lora_A.weight"), (vec![in_dim, rank], a));
            tensors.insert(format!("{module}.lora_B.weight"), (vec![rank, out_dim], b));
        }
        LoraCheckpoint {
            tensors,
            metadata: Some(LoraMetadata {
                rank,
                alpha: 3.0,
                target_modules: modules.iter().map(|m| m.0.to_string()).collect(),
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        }
    }

    /// What [`check_adapter_alone`] read from the adapter file.
    struct AdapterFile {
        metadata: Vec<(String, MetaValue)>,
        names: Vec<String>,
        /// `lora_b` of each checked weight, in order.
        lora_bs: Vec<Vec<f32>>,
    }

    /// Exports the model in `dir` without and with `adapter` and the adapter
    /// alone, all in f32, and checks that what llama.cpp adds for the adapter,
    /// `alpha / rank * lora_b lora_a` with its shape checks, is what the merged
    /// export added to each of `weights`.
    fn check_adapter_alone(dir: &Path, adapter: &LoraCheckpoint, weights: &[&str]) -> AdapterFile {
        let (base, merged, alone) = (
            dir.join("base.gguf"),
            dir.join("merged.gguf"),
            dir.join("adapter.gguf"),
        );
        export_gguf(dir, "tiny", None, &base, GgufPrecision::F32).unwrap();
        export_gguf(dir, "tiny", Some(adapter), &merged, GgufPrecision::F32).unwrap();
        let report = export_gguf_adapter(dir, "tiny", adapter, &alone).unwrap();
        assert_eq!(
            report,
            GgufReport {
                tensors: 2 * weights.len(),
                merged: weights.len(),
                has_chat_template: false,
                context_length: 0,
            }
        );
        let read = |path: &Path| {
            let bytes = std::fs::read(path).unwrap();
            let parsed = parse(&bytes);
            (bytes, parsed)
        };
        let ((base_bytes, base), (merged_bytes, merged), (bytes, parsed)) =
            (read(&base), read(&merged), read(&alone));
        let mut lora_bs = Vec::new();
        for weight in weights {
            let (dims, w0) = tensor_f32(&base_bytes, &base, weight);
            let (_, w1) = tensor_f32(&merged_bytes, &merged, weight);
            let (a_dims, a) = tensor_f32(&bytes, &parsed, &format!("{weight}.lora_a"));
            let (b_dims, b) = tensor_f32(&bytes, &parsed, &format!("{weight}.lora_b"));
            // llama.cpp: a is [in, rank] and b [rank, out], innermost first.
            assert_eq!(
                (a_dims[0], b_dims[1], a_dims[1]),
                (dims[0], dims[1], b_dims[0]),
                "{weight}"
            );
            let (cols, rows, rank) = (dims[0] as usize, dims[1] as usize, a_dims[1] as usize);
            for o in 0..rows {
                for i in 0..cols {
                    let delta = (0..rank)
                        .map(|r| b[o * rank + r] * a[r * cols + i])
                        .sum::<f32>()
                        * 3.0
                        / rank as f32;
                    let added = w1[o * cols + i] - w0[o * cols + i];
                    assert!(
                        (added - delta).abs() < 1e-5,
                        "{weight}[{o}][{i}]: the merged export adds {added}, the adapter {delta}"
                    );
                }
            }
            lora_bs.push(b);
        }
        AdapterFile {
            names: parsed.tensors.iter().map(|t| t.0.clone()).collect(),
            metadata: parsed.metadata,
            lora_bs,
        }
    }

    fn adapter_metadata(arch: &str) -> Vec<(String, MetaValue)> {
        [
            ("general.architecture", MetaValue::Str(arch.to_string())),
            ("general.type", MetaValue::Str("adapter".to_string())),
            ("general.name", MetaValue::Str("tiny".to_string())),
            ("general.alignment", MetaValue::U32(32)),
            ("adapter.type", MetaValue::Str("lora".to_string())),
            ("adapter.lora.alpha", MetaValue::F32(3.0)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
    }

    #[test]
    fn an_adapter_alone_adds_over_the_base_what_the_merged_export_adds() {
        let dir = write_tiny_model("adapter");
        let adapter = rank2_adapter(&[
            ("model.layers.0.self_attn.q_proj", 8, 8),
            ("model.layers.0.self_attn.k_proj", 8, 4),
            ("model.layers.0.mlp.down_proj", 4, 8),
            ("lm_head", 8, 8),
        ]);
        let weights = [
            "output.weight",
            "blk.0.ffn_down.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_q.weight",
        ];
        let AdapterFile {
            metadata,
            names,
            lora_bs,
        } = check_adapter_alone(&dir, &adapter, &weights);
        assert_eq!(metadata, adapter_metadata("llama"));
        let expected: Vec<String> = weights
            .iter()
            .flat_map(|w| [format!("{w}.lora_a"), format!("{w}.lora_b")])
            .collect();
        assert_eq!(names, expected);
        // The query's lora_b rows move as the weight's: row 1 of the file is
        // row 2 of the adapter's B transposed (heads of 4 rows, pairs 0 2 1 3).
        let b = &adapter.tensors["model.layers.0.self_attn.q_proj.lora_B.weight"].1;
        assert_eq!(lora_bs[3][2..4], [b[2], b[8 + 2]]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_qwen2_adapter_alone_keeps_the_rows_of_lora_b_as_stored() {
        let dir = write_model(
            "adapter_qwen2",
            &qwen2_config(),
            qwen2_tensors(),
            write_qwen2_tokenizer,
        );
        let adapter = rank2_adapter(&[("model.layers.0.self_attn.q_proj", 8, 8)]);
        let file = check_adapter_alone(&dir, &adapter, &["blk.0.attn_q.weight"]);
        assert_eq!(file.metadata, adapter_metadata("qwen2"));
        let b = &adapter.tensors["model.layers.0.self_attn.q_proj.lora_B.weight"].1;
        let transposed: Vec<f32> = (0..8).flat_map(|o| [b[o], b[8 + o]]).collect();
        assert_eq!(file.lora_bs[0], transposed);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Tensors of a tiny grouped-query Llama model: 8 tokens, width 16, 4
    /// query heads and 2 key/value heads of size 4, feed-forward width 4, one
    /// block, untied output.
    fn gqa_tensors() -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("lm_head.weight", vec![8, 16]),
            ("model.embed_tokens.weight", vec![8, 16]),
            ("model.layers.0.input_layernorm.weight", vec![16]),
            ("model.layers.0.mlp.down_proj.weight", vec![16, 4]),
            ("model.layers.0.mlp.gate_proj.weight", vec![4, 16]),
            ("model.layers.0.mlp.up_proj.weight", vec![4, 16]),
            ("model.layers.0.post_attention_layernorm.weight", vec![16]),
            ("model.layers.0.self_attn.k_proj.weight", vec![8, 16]),
            ("model.layers.0.self_attn.o_proj.weight", vec![16, 16]),
            ("model.layers.0.self_attn.q_proj.weight", vec![16, 16]),
            ("model.layers.0.self_attn.v_proj.weight", vec![8, 16]),
            ("model.norm.weight", vec![16]),
        ]
    }

    #[test]
    fn a_grouped_query_adapter_alone_reorders_the_key_rows_per_key_value_head() {
        let mut config = tiny_config();
        config["hidden_size"] = 16.into();
        config["num_attention_heads"] = 4.into();
        config["num_key_value_heads"] = 2.into();
        let tensors = gqa_tensors();
        let k_index = tensors
            .iter()
            .position(|t| t.0 == "model.layers.0.self_attn.k_proj.weight")
            .unwrap();
        let dir = write_model("adapter_gqa", &config, tensors, write_tiny_tokenizer);
        let adapter = rank2_adapter(&[
            ("model.layers.0.self_attn.k_proj", 16, 8),
            ("model.layers.0.self_attn.q_proj", 16, 16),
        ]);
        let file = check_adapter_alone(
            &dir,
            &adapter,
            &["blk.0.attn_k.weight", "blk.0.attn_q.weight"],
        );
        // Written by hand for llama.cpp: in a head of 4 rows, row 2i + j of
        // the file is row i + 2j of the checkpoint, so 0 2 1 3. The key has 2
        // heads (the key/value heads), the query 4.
        let key_order: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
        let query_order: [usize; 16] = [0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15];
        for (lora_b, module, order) in [
            (&file.lora_bs[0], "k_proj", &key_order[..]),
            (&file.lora_bs[1], "q_proj", &query_order[..]),
        ] {
            let b = &adapter.tensors[&format!("model.layers.0.self_attn.{module}.lora_B.weight")].1;
            let out = order.len();
            let expected: Vec<f32> = order.iter().flat_map(|&o| [b[o], b[out + o]]).collect();
            assert_eq!(lora_b, &expected, "{module}");
        }
        // The base export moves the rows of the key weight the same way.
        let bytes = std::fs::read(dir.join("base.gguf")).unwrap();
        let (_, k) = tensor_f32(&bytes, &parse(&bytes), "blk.0.attn_k.weight");
        let hf = tiny_values(k_index, 8 * 16);
        let expected: Vec<f32> = key_order
            .iter()
            .flat_map(|&r| hf[r * 16..(r + 1) * 16].iter().copied())
            .collect();
        assert_eq!(k, expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_adapter_alone_is_refused_where_llama_cpp_cannot_apply_it() {
        let dir = write_tiny_model("adapter_refused");
        let q = [("model.layers.0.self_attn.q_proj", 8, 8)];
        let mut pissa = rank2_adapter(&q);
        pissa.metadata.as_mut().unwrap().pissa_base = Some(dir.join("residual.safetensors"));
        let err = export_gguf_adapter(&dir, "tiny", &pissa, &dir.join("p.gguf"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("PiSSA"), "{err}");
        std::fs::write(dir.join("taken.gguf"), b"").unwrap();
        let err = export_gguf_adapter(&dir, "tiny", &rank2_adapter(&q), &dir.join("taken.gguf"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("exists"), "{err}");
        let mut zero = rank2_adapter(&q);
        zero.metadata.as_mut().unwrap().alpha = 0.0;
        let err = export_gguf_adapter(&dir, "tiny", &zero, &dir.join("z.gguf"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("alpha 0"), "{err}");
        let embeddings = rank2_adapter(&[("model.embed_tokens", 8, 8)]);
        let err = export_gguf_adapter(&dir, "tiny", &embeddings, &dir.join("e.gguf"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("adapts model.embed_tokens.weight"), "{err}");
        assert!(!dir.join("z.gguf").exists() && !dir.join("e.gguf").exists());
        std::fs::remove_dir_all(dir).unwrap();

        // Qwen2's fixture ties lm_head to the embeddings.
        let tied = write_model(
            "adapter_tied",
            &qwen2_config(),
            qwen2_tensors(),
            write_qwen2_tokenizer,
        );
        let err = export_gguf_adapter(
            &tied,
            "tiny",
            &rank2_adapter(&[("lm_head", 8, 8)]),
            &tied.join("t.gguf"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("ties"), "{err}");
        assert!(!tied.join("t.gguf").exists());
        std::fs::remove_dir_all(tied).unwrap();
    }

    #[test]
    fn reads_the_tokenizer_section_of_a_tiny_tokenizer() {
        let dir = temp_dir("tokenizer");
        write_tiny_tokenizer(&dir);
        let config: Lfm2Config = serde_json::from_value(tiny_config()).unwrap();
        assert_eq!(
            tokenizer_metadata(&dir, "tiny", &config, 8, None)
                .unwrap()
                .0,
            tiny_tokenizer_metadata()
        );
        let err = tokenizer_metadata(&dir, "tiny", &config, 6, None)
            .unwrap_err()
            .to_string();
        assert_eq!(
            err,
            "tokenizer.json gives \"<x>\" the id 6, outside the 6 rows of the embeddings"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The pre-tokenizer of Qwen2.5-0.5B-Instruct's `tokenizer.json`, as it
    /// is spelled there.
    fn qwen2_pre_tokenizer() -> Json {
        serde_json::from_str(
            r#"{"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                 "use_regex": false}]}"#,
        )
        .unwrap()
    }

    /// The pre-tokenizer of Llama-3.2-1B-Instruct's `tokenizer.json`, as it is
    /// spelled there.
    fn llama3_pre_tokenizer() -> Json {
        serde_json::from_str(
            r#"{"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                 "use_regex": false}]}"#,
        )
        .unwrap()
    }

    #[test]
    fn names_the_four_pre_tokenizers_and_no_other() {
        let byte_level = serde_json::json!({ "type": "ByteLevel", "add_prefix_space": false });
        assert_eq!(pre_tokenizer_name(&byte_level), Some("gpt-2"));
        let metaspace = serde_json::json!({ "type": "Metaspace", "replacement": "▁" });
        assert_eq!(pre_tokenizer_name(&metaspace), None);
        let no_regex = serde_json::json!({ "type": "ByteLevel", "use_regex": false });
        assert_eq!(pre_tokenizer_name(&no_regex), None);

        assert_eq!(pre_tokenizer_name(&qwen2_pre_tokenizer()), Some("qwen2"));
        assert_eq!(
            pre_tokenizer_name(&llama3_pre_tokenizer()),
            Some("llama-bpe")
        );
        // Another split, or a byte-level step that splits again, is not Qwen2's.
        let mut other_split = qwen2_pre_tokenizer();
        other_split["pretokenizers"][0]["pattern"]["Regex"] = "\\s+".into();
        assert_eq!(pre_tokenizer_name(&other_split), None);
        let mut splits_twice = qwen2_pre_tokenizer();
        splits_twice["pretokenizers"][1]["use_regex"] = true.into();
        assert_eq!(pre_tokenizer_name(&splits_twice), None);
    }

    /// Ollama 0.40.26 takes its own template when fewer than 100 characters
    /// differ (`template.Named`). None of the 37 it knows is nearer than 220 to
    /// one of them with this comment in front.
    #[test]
    fn the_comment_on_a_template_is_long_and_prints_nothing() {
        assert!(TEMPLATE_COMMENT.chars().count() > 200);
        let block = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}";
        let rendered = |template: &str| {
            Tokenizer::from_json_text_with_templates(
                Path::new("tokenizer.json"),
                &ferrotensor_loader::tokenizer::byte_level_tokenizer_json().to_string(),
                None,
                Some(template),
                None,
                None,
            )
            .unwrap()
            .render_released_messages(&[("system", "S"), ("user", " hi \n")])
            .unwrap()
            .unwrap()
        };
        for template in [
            block.to_string(),
            format!("\n{block}"),
            format!("   {block}"),
            format!("  x{block}\n"),
            format!("{{# a #}}\n{block}\n   "),
            format!("{{%- set a = 1 %}}\n  {block}"),
        ] {
            let with_comment = rendered(&(TEMPLATE_COMMENT.to_string() + &template));
            assert_eq!(with_comment, rendered(&template), "{template:?}");
            assert!(with_comment.contains("<user> hi \n"), "{with_comment:?}");
        }
    }

    /// llama.cpp lets special tokens swallow the white space behind them when
    /// the name of the model says Phi-3, and only then.
    #[test]
    fn the_name_says_phi_3_when_the_tokenizer_strips_as_phi_3_does() {
        let tokenizer = |strips: &[&str], keeps: &[&str]| {
            let all = strips
                .iter()
                .map(|t| (t, true))
                .chain(keeps.iter().map(|t| (t, false)));
            let added: Vec<Json> = all
                .map(|(t, rstrip)| serde_json::json!({ "content": t, "rstrip": rstrip }))
                .collect();
            serde_json::json!({ "added_tokens": added })
        };
        let keeps = ["<unk>", "<s>", "<|endoftext|>"];
        let phi3 = tokenizer(&["</s>", "<|user|>", "<|end|>"], &keeps);
        let name = |name: &str, tokenizer: &Json| name_for_llama_cpp(name, tokenizer).unwrap();
        assert_eq!(name("merged", &phi3), "Phi-3 merged");
        assert_eq!(name("my-phi3-tune", &phi3), "my-phi3-tune");
        let plain = tokenizer(&[], &["<s>", "</s>"]);
        assert_eq!(name("merged", &plain), "merged");
        assert_eq!(name("Phi-3-like", &plain), "Phi -3-like");
        assert_eq!(name("tinyphi3-PHI-3", &plain), "tinyphi 3-PHI -3");

        // `</s>` keeps its space here, or one more token strips.
        for other in [
            tokenizer(&["<|user|>"], &["</s>", "<unk>", "<s>", "<|endoftext|>"]),
            tokenizer(&["</s>", "<|endoftext|>"], &["<unk>", "<s>"]),
            tokenizer(&["<|user|>"], &keeps),
        ] {
            let err = name_for_llama_cpp("m", &other).unwrap_err().to_string();
            assert!(err.contains("rstrip that are not those of Phi-3"), "{err}");
        }
        let lstrip = serde_json::json!({ "added_tokens": [
            { "content": "<mask>", "lstrip": true }
        ] });
        let err = name_for_llama_cpp("m", &lstrip).unwrap_err().to_string();
        assert!(
            err.contains("\"<mask>\" with lstrip or single_word"),
            "{err}"
        );
    }

    #[test]
    fn finds_nfc_alone_or_in_a_sequence_of_normalizers() {
        assert!(normalizes_nfc(&serde_json::json!({ "type": "NFC" })));
        assert!(normalizes_nfc(&serde_json::json!({
            "type": "Sequence",
            "normalizers": [{ "type": "Replace" }, { "type": "NFC" }]
        })));
        assert!(!normalizes_nfc(&Json::Null));
        assert!(!normalizes_nfc(&serde_json::json!({ "type": "NFKC" })));
        assert!(!normalizes_nfc(&serde_json::json!({
            "type": "Sequence",
            "normalizers": [{ "type": "Lowercase" }]
        })));
    }

    /// Exports after `change` edits the tiny model and returns the error;
    /// checks that no file was written.
    fn refusal(tag: &str, change: impl FnOnce(&Path)) -> String {
        let dir = write_tiny_model(tag);
        change(&dir);
        let out = dir.join("refused.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert!(!err.is::<std::io::Error>(), "{err}");
        assert!(!out.exists() || std::fs::read(&out).unwrap() == b"keep");
        let left = temp_files_of(&out);
        assert!(left.is_empty(), "temporary files left: {left:?}");
        std::fs::remove_dir_all(dir).unwrap();
        err.to_string()
    }

    #[test]
    fn refuses_an_existing_file_another_model_a_word_level_tokenizer_and_a_quantized_base() {
        let err = refusal("exists", |dir| {
            std::fs::write(dir.join("refused.gguf"), b"keep").unwrap();
        });
        assert!(
            err.ends_with("refused.gguf exists; export-gguf writes a new file"),
            "{err}"
        );

        let err = refusal("lfm2", |dir| {
            let mut config = tiny_config();
            config["model_type"] = "lfm2".into();
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "has model_type lfm2: llama.cpp's lfm2 norms each query and key head, and the LFM2 \
                 models that load here have no such norms, so it cannot run them"
            ),
            "{err}"
        );

        let err = refusal("granite", |dir| {
            let mut config = tiny_config();
            config["model_type"] = "granite".into();
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "has model_type granite; export-gguf writes gpt2, llama, mistral, phi3, qwen2 and qwen3 models only"
            ),
            "{err}"
        );

        let err = refusal("smollm3", |dir| {
            let mut config = tiny_config();
            config["model_type"] = "smollm3".into();
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "has model_type smollm3; export-gguf writes gpt2, llama, mistral, phi3, qwen2 and qwen3 models only"
            ),
            "{err}"
        );

        let err = refusal("wordlevel", |dir| {
            let path = dir.join("tokenizer.json");
            let mut tokenizer = read_json(&path).unwrap();
            tokenizer["model"]["type"] = "WordLevel".into();
            write_json(&path, &tokenizer);
        });
        assert_eq!(
            err,
            "tokenizer.json has a \"WordLevel\" model; export-gguf writes only BPE tokenizers, \
             byte-level or SentencePiece BPE with byte fallback such as TinyLlama's"
        );

        let err = refusal("quantized", |dir| {
            let mut config = tiny_config();
            config["quantization"] =
                serde_json::json!({ "group_size": 32, "bits": 4, "mode": "affine" });
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "has quantization: the base is quantized; export-gguf needs an F32, F16 or BF16 checkpoint"
            ),
            "{err}"
        );
    }

    /// The `rope_scaling` of Llama-3.2-1B with another factor and original
    /// context.
    fn llama3_scaling(factor: f64, original: usize) -> Json {
        serde_json::json!({
            "rope_type": "llama3", "factor": factor, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": original
        })
    }

    /// Makes the tokenizer of [`write_tiny_tokenizer`] one of Llama 3, whose
    /// post-processor puts `<|endoftext|>` in front when `bos` is set.
    fn write_llama3_tokenizer(dir: &Path, bos: bool) {
        let path = dir.join("tokenizer.json");
        let mut tokenizer = read_json(&path).unwrap();
        tokenizer["pre_tokenizer"] = llama3_pre_tokenizer();
        tokenizer["model"]["ignore_merges"] = true.into();
        tokenizer["model"]["merges"] = serde_json::json!(["a b", "ab b"]);
        for added in tokenizer["added_tokens"].as_array_mut().unwrap() {
            for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                added[flag] = false.into();
            }
        }
        if bos {
            tokenizer["post_processor"] = serde_json::json!({
                "type": "TemplateProcessing",
                "single": [
                    { "SpecialToken": { "id": "<|endoftext|>", "type_id": 0 } },
                    { "Sequence": { "id": "A", "type_id": 0 } }
                ],
                "pair": [
                    { "Sequence": { "id": "A", "type_id": 0 } },
                    { "Sequence": { "id": "B", "type_id": 1 } }
                ],
                "special_tokens": { "<|endoftext|>": {
                    "id": "<|endoftext|>", "ids": [4], "tokens": ["<|endoftext|>"]
                } }
            });
        }
        write_json(&path, &tokenizer);
        let path = dir.join("tokenizer_config.json");
        let mut config = read_json(&path).unwrap();
        config.as_object_mut().unwrap().remove("add_bos_token");
        write_json(&path, &config);
    }

    pub(super) fn write_tiny_llama3(tag: &str, bos: bool) -> PathBuf {
        let dir = write_tiny_model(tag);
        let mut config = tiny_config();
        config["rope_scaling"] = llama3_scaling(8.0, 1024);
        write_json(&dir.join("config.json"), &config);
        write_llama3_tokenizer(&dir, bos);
        dir
    }

    /// The factors `LlamaModel.generate_extra_tensors` of llama.cpp's
    /// converter (commit 7b923e60) gives for base 500000, low factor 1, high
    /// factor 4 and original context 8192: head size 64 with factor 32
    /// (Llama 3.2 1B) and head size 128 with factor 8 (Llama 3.1 8B). It works
    /// in f32 where we round once, so the blended ones differ in the last bits.
    #[test]
    fn rope_factors_are_those_of_llama_cpps_converter() {
        let blended_1b: [f32; 3] = [1.651_329_3, 3.292_262_8, 9.666_731];
        let blended_8b: [f32; 6] = [
            1.207_483_9,
            1.553_414_6,
            2.026_313,
            2.694_53,
            3.684_253_2,
            5.257_327,
        ];
        for (head_dim, factor, kept, blended) in [
            (64, 32.0, 15, blended_1b.as_slice()),
            (128, 8.0, 29, blended_8b.as_slice()),
        ] {
            let scaling = ferrotensor_graph::rope::Llama3Scaling {
                factor,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192.0,
            };
            let mut expected = vec![1.0; kept];
            expected.extend(blended);
            expected.resize(head_dim / 2, factor as f32);
            let got = scaling.freq_factors(head_dim, 500_000.0);
            assert_eq!(got.len(), expected.len());
            for (pair, (got, want)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (got - want).abs() <= 1e-6 * want,
                    "head size {head_dim}, pair {pair}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn a_llama_3_export_has_the_rope_factors_first_and_says_whether_it_adds_a_bos() {
        for bos in [true, false] {
            let dir = write_tiny_llama3(&format!("llama3-{bos}"), bos);
            let out = dir.join("tiny.gguf");
            let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
            assert_eq!(report.tensors, 13);
            let bytes = std::fs::read(&out).unwrap();
            let parsed = parse(&bytes);
            assert_eq!(parsed.tensors[0].0, "rope_freqs.weight");
            let (dims, factors) = tensor_f32(&bytes, &parsed, "rope_freqs.weight");
            assert_eq!(dims, [2]);
            // The same function of the converter for this config.
            assert_eq!(factors[0], 1.0);
            assert!((factors[1] - 3.239_642_1).abs() <= 1e-6 * 3.239_642_1);

            let mut expected = expected_metadata(1);
            for (key, value) in &mut expected {
                match key.as_str() {
                    "tokenizer.ggml.pre" => *value = MetaValue::Str("llama-bpe".into()),
                    "tokenizer.ggml.add_bos_token" => *value = MetaValue::Bool(bos),
                    _ => {}
                }
            }
            assert_eq!(parsed.metadata, expected);

            // A tokenizer that keeps the space before punctuation says so.
            let path = dir.join("tokenizer_config.json");
            let mut config = read_json(&path).unwrap();
            for (cleans, written) in [(true, None), (false, Some(MetaValue::Bool(false)))] {
                config["clean_up_tokenization_spaces"] = cleans.into();
                write_json(&path, &config);
                std::fs::remove_file(&out).unwrap();
                export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
                let metadata = parse(&std::fs::read(&out).unwrap()).metadata;
                let mut found = metadata.into_iter();
                let found = found.find(|(key, _)| key == "tokenizer.ggml.clean_spaces");
                assert_eq!(found.map(|(_, value)| value), written);
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// The fixture of `kind` in a folder of its own with `change` made to its
    /// config.
    fn changed_fixture(tag: &str, kind: &str, change: impl FnOnce(&mut Json)) -> PathBuf {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf")
            .join(kind);
        let dir = temp_dir(&format!("{tag}_{kind}"));
        for file in std::fs::read_dir(fixture).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), dir.join(file.file_name())).unwrap();
        }
        let path = dir.join("config.json");
        let mut config = read_json(&path).unwrap();
        change(&mut config);
        write_json(&path, &config);
        dir
    }

    /// The refusal of the fixture of `kind` with `change` made to its config.
    fn fixture_refusal(kind: &str, change: impl FnOnce(&mut Json)) -> String {
        let dir = changed_fixture("refused", kind, change);
        let out = dir.join("refused.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert!(!err.is::<std::io::Error>(), "{err}");
        assert!(!out.exists());
        assert!(temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
        err.to_string()
    }

    #[test]
    fn a_phi3_window_is_the_context_length_of_the_file() {
        for (window, expected) in [(Json::from(100), 100), (128.into(), 128), (Json::Null, 128)] {
            let dir = changed_fixture("window", "phi3", |config| config["sliding_window"] = window);
            let out = dir.join("phi3.gguf");
            let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
            assert_eq!(report.context_length, expected);
            let parsed = parse(&std::fs::read(&out).unwrap());
            let written = (
                "phi3.context_length".to_string(),
                MetaValue::U32(expected as u32),
            );
            assert!(parsed.metadata.contains(&written));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn refuses_what_llama_cpp_computes_otherwise_for_gpt2_and_phi3() {
        for act in ["gelu", "relu", "silu"] {
            let err = fixture_refusal("gpt2", |config| config["activation_function"] = act.into());
            let expected = format!(
                "the activation \"{act}\" is not supported: llama.cpp runs a gpt2 MLP with gelu_new"
            );
            assert!(err.ends_with(&expected), "{err}");
        }
        let err = fixture_refusal("gpt2", |config| config["n_positions"] = 100.into());
        assert!(
            err.contains("wpe.weight")
                && err.contains("position_embd.weight")
                && err.contains("[100,"),
            "{err}"
        );
        let err = fixture_refusal("phi3", |config| config["hidden_act"] = "gelu".into());
        assert!(
            err.ends_with("llama.cpp runs a phi3 MLP with silu"),
            "{err}"
        );
        let err = fixture_refusal("phi3", |config| config["head_dim"] = 6.into());
        assert!(
            err.ends_with(
                "2 heads of 6 values are not the hidden size 8, as llama.cpp's phi3 needs them to be"
            ),
            "{err}"
        );
        let err = fixture_refusal("phi3", |config| {
            config["rope_scaling"] = llama3_scaling(8.0, 64);
        });
        assert!(
            err.contains("scaled RoPE (rope_type \"llama3\") is not supported for model_type phi3"),
            "{err}"
        );
    }

    #[test]
    fn a_pack_and_an_adapter_alone_refuse_gpt2_and_phi3_by_name() {
        for kind in ["gpt2", "phi3"] {
            let dir = changed_fixture("alone", kind, |_| {});
            let out = dir.join("model.ft.gguf");
            let err = pack(&dir, "tiny", None, &out).unwrap_err().to_string();
            let expected = format!(
                "has model_type {kind}; pack writes llama, mistral, qwen2 and qwen3 models only \
                 (and qwen4_moe); export-gguf writes this one"
            );
            assert!(err.ends_with(&expected), "{err}");
            assert!(!out.exists());
            let adapter = rank2_adapter(&[("model.layers.0.self_attn.q_proj", 8, 8)]);
            let err = export_gguf_adapter(&dir, "tiny", &adapter, &out)
                .unwrap_err()
                .to_string();
            assert!(
                err.ends_with(
                    "holds together, and llama.cpp applies an adapter to a whole weight; export \
                     it merged (without --adapter-only)"
                ),
                "{err}"
            );
            assert!(!out.exists());
            // A projection with a tensor of its own can go alone.
            let (module, inputs) = match kind {
                "gpt2" => ("model.layers.0.mlp.c_proj", 32),
                _ => ("model.layers.0.mlp.down_proj", 12),
            };
            let adapter = rank2_adapter(&[(module, inputs, 8)]);
            export_gguf_adapter(&dir, "tiny", &adapter, &out).unwrap();
            let names: Vec<String> = parse(&std::fs::read(&out).unwrap())
                .tensors
                .into_iter()
                .map(|t| t.0)
                .collect();
            assert_eq!(
                names,
                [
                    "blk.0.ffn_down.weight.lora_a",
                    "blk.0.ffn_down.weight.lora_b"
                ]
            );
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    /// The merged export of a kind that fuses its projections is the export of
    /// the merged model.
    #[test]
    fn adapters_of_fused_projections_are_added_while_writing() {
        for (kind, modules) in [
            (
                "phi3",
                [
                    ("model.layers.0.self_attn.q_proj", 8, 8),
                    ("model.layers.0.self_attn.v_proj", 8, 4),
                    ("model.layers.1.mlp.up_proj", 8, 12),
                ],
            ),
            (
                "gpt2",
                [
                    ("model.layers.0.self_attn.k_proj", 8, 8),
                    ("model.layers.0.self_attn.c_proj", 8, 8),
                    ("model.layers.1.mlp.c_fc", 8, 32),
                ],
            ),
        ] {
            let dir = changed_fixture("fused", kind, |_| {});
            let adapter = rank2_adapter(&modules);
            let merged = dir.join("merged");
            crate::merge::merge_adapter(&dir, &adapter, &merged).unwrap();
            let (at_once, after) = (dir.join("a.gguf"), dir.join("b.gguf"));
            let report =
                export_gguf(&dir, "tiny", Some(&adapter), &at_once, GgufPrecision::F32).unwrap();
            // Query and value of one layer share a tensor in phi3.
            assert_eq!(report.merged, if kind == "phi3" { 2 } else { 3 });
            export_gguf(&merged, "tiny", None, &after, GgufPrecision::F32).unwrap();
            assert!(std::fs::read(&at_once).unwrap() == std::fs::read(&after).unwrap());
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn refuses_merges_that_llama_cpp_reads_otherwise() {
        let err = refusal("merges-kept", |dir| {
            write_llama3_tokenizer(dir, true);
            let path = dir.join("tokenizer.json");
            let mut tokenizer = read_json(&path).unwrap();
            tokenizer["model"]["ignore_merges"] = false.into();
            write_json(&path, &tokenizer);
        });
        assert_eq!(
            err,
            "tokenizer.json has model.ignore_merges false, but llama.cpp's `llama-bpe` tokenizer \
             ignores the merges of a word that is a token, so it would split some words into \
             other tokens"
        );
        let err = refusal("merges-ignored", |dir| {
            let path = dir.join("tokenizer.json");
            let mut tokenizer = read_json(&path).unwrap();
            tokenizer["model"]["ignore_merges"] = true.into();
            write_json(&path, &tokenizer);
        });
        assert_eq!(
            err,
            "tokenizer.json has model.ignore_merges true, but llama.cpp's `smollm` tokenizer \
             always merges, so it would split some words into other tokens"
        );
    }

    #[test]
    fn refuses_scaled_rope_of_another_family_and_qwen2_style_biases() {
        let err = refusal("rope-scaling", |dir| {
            let mut config = tiny_config();
            config["model_type"] = "qwen2".into();
            config["rope_scaling"] = llama3_scaling(8.0, 8192);
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "config.json: scaled RoPE (rope_type \"llama3\") is not supported for model_type \
                 qwen2: llama.cpp reads its factors for llama models only"
            ),
            "{err}"
        );

        // A second shard, listed in the index, adds a bias to the Llama model.
        let err = refusal("bias", |dir| {
            let bias = [0u8; 32];
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![8], &bias)
                    .unwrap();
            let name = "model.layers.0.self_attn.q_proj.bias";
            let file = safetensors::tensor::serialize([(name, view)], &None).unwrap();
            std::fs::write(dir.join("bias.safetensors"), file).unwrap();
            write_json(
                &dir.join("model.safetensors.index.json"),
                &serde_json::json!({ "weight_map": {
                    "model.embed_tokens.weight": "model.safetensors",
                    "model.layers.0.self_attn.q_proj.bias": "bias.safetensors"
                } }),
            );
        });
        assert_eq!(
            err,
            "tensor model.layers.0.self_attn.q_proj.bias is a bias; the only biases export-gguf \
             writes are the query, key and value biases of model_type qwen2 and those of gpt2"
        );
    }

    #[test]
    fn refuses_an_activation_other_than_silu() {
        // The forward pass runs these gates, but llama.cpp would run SiLU.
        for act in ["gelu_pytorch_tanh", "gelu", "relu"] {
            let err = refusal("act", |dir| {
                let mut config = tiny_config();
                config["hidden_act"] = act.into();
                write_json(&dir.join("config.json"), &config);
            });
            let expected = format!(
                "config.json: the activation \"{act}\" is not supported: llama.cpp runs a llama MLP with silu"
            );
            assert!(err.ends_with(&expected), "{err}");
        }
    }

    #[test]
    fn exports_the_explicit_silu_activation() {
        let dir = write_tiny_model("silu");
        let mut config = tiny_config();
        config["hidden_act"] = "silu".into();
        write_json(&dir.join("config.json"), &config);
        let out = dir.join("silu.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        assert!(out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_a_head_dim_that_does_not_fit_the_weights() {
        let err = refusal("head_dim", |dir| {
            let mut config = tiny_config();
            config["head_dim"] = 6.into();
            write_json(&dir.join("config.json"), &config);
        });
        assert!(
            err.ends_with(
                "q_proj has shape [8, 8], which does not fit 2 heads of 6 values; check head_dim"
            ),
            "{err}"
        );
    }

    /// The context length in the export of the tiny model with `change` made to
    /// its config, once in the report and once in the file.
    fn exported_context(tag: &str, arch: &str, change: impl FnOnce(&mut Json)) -> usize {
        let mut config = if arch == "qwen2" {
            qwen2_config()
        } else {
            tiny_config()
        };
        change(&mut config);
        let dir = if arch == "qwen2" {
            write_model(tag, &config, qwen2_tensors(), write_qwen2_tokenizer)
        } else {
            let dir = write_tiny_model(tag);
            write_json(&dir.join("config.json"), &config);
            dir
        };
        let out = dir.join("window.gguf");
        let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        let parsed = parse(&std::fs::read(&out).unwrap());
        let written = MetaValue::U32(report.context_length as u32);
        assert!(parsed
            .metadata
            .contains(&(format!("{arch}.context_length"), written)));
        std::fs::remove_dir_all(dir).unwrap();
        report.context_length
    }

    /// llama.cpp attends to the whole sequence, so the file ends where the
    /// window begins to hide a token. The tiny model has 64 positions.
    #[test]
    fn a_sliding_window_is_the_context_length_of_the_file() {
        let mistral = |window: Json| {
            exported_context("window-mistral", "llama", |config| {
                config["model_type"] = "mistral".into();
                config["sliding_window"] = window;
            })
        };
        assert_eq!(mistral(16.into()), 16);
        assert_eq!(mistral(63.into()), 63);
        for no_cut in [Json::Null, 64.into(), 4096.into()] {
            assert_eq!(mistral(no_cut), 64);
        }
        // Qwen2 uses its window only when told to, on the layers from
        // `max_window_layers` on.
        let qwen2 = |used: bool, from: usize| {
            exported_context("window-qwen2", "qwen2", |config| {
                config["model_type"] = "qwen2".into();
                config["use_sliding_window"] = used.into();
                config["sliding_window"] = 16.into();
                config["max_window_layers"] = from.into();
            })
        };
        assert_eq!(qwen2(true, 0), 16);
        assert_eq!(qwen2(true, 1), 64);
        assert_eq!(qwen2(false, 0), 64);
    }

    /// The tiny model as a Qwen2 checkpoint: query, key and value biases,
    /// the output tied to the embeddings (no `lm_head.weight`).
    fn qwen2_tensors() -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("model.embed_tokens.weight", vec![8, 8]),
            ("model.layers.0.input_layernorm.weight", vec![8]),
            ("model.layers.0.mlp.down_proj.weight", vec![8, 4]),
            ("model.layers.0.mlp.gate_proj.weight", vec![4, 8]),
            ("model.layers.0.mlp.up_proj.weight", vec![4, 8]),
            ("model.layers.0.post_attention_layernorm.weight", vec![8]),
            ("model.layers.0.self_attn.k_proj.bias", vec![4]),
            ("model.layers.0.self_attn.k_proj.weight", vec![4, 8]),
            ("model.layers.0.self_attn.o_proj.weight", vec![8, 8]),
            ("model.layers.0.self_attn.q_proj.bias", vec![8]),
            ("model.layers.0.self_attn.q_proj.weight", vec![8, 8]),
            ("model.layers.0.self_attn.v_proj.bias", vec![4]),
            ("model.layers.0.self_attn.v_proj.weight", vec![4, 8]),
            ("model.norm.weight", vec![8]),
        ]
    }

    fn qwen2_config() -> Json {
        let mut config = tiny_config();
        config["model_type"] = "qwen2".into();
        config["tie_word_embeddings"] = true.into();
        config["rope_theta"] = 1_000_000.0.into();
        config
    }

    /// [`write_tiny_tokenizer`] with Qwen2's NFC normalizer and pre-tokenizer.
    fn write_qwen2_tokenizer(dir: &Path) {
        write_tiny_tokenizer(dir);
        let path = dir.join("tokenizer.json");
        let mut tokenizer = read_json(&path).unwrap();
        tokenizer["normalizer"] = serde_json::json!({ "type": "NFC" });
        tokenizer["pre_tokenizer"] = qwen2_pre_tokenizer();
        write_json(&path, &tokenizer);
    }

    /// The metadata of the tiny Qwen2 model in f16, written out by hand.
    fn expected_qwen2_metadata() -> Vec<(String, MetaValue)> {
        let u32_of = |key: &str, v: u32| (key.to_string(), MetaValue::U32(v));
        let mut metadata = vec![
            (
                "general.architecture".to_string(),
                MetaValue::Str("qwen2".into()),
            ),
            ("general.name".to_string(), MetaValue::Str("tiny".into())),
            u32_of("general.alignment", 32),
            u32_of("general.file_type", 1),
            u32_of("qwen2.context_length", 64),
            u32_of("qwen2.embedding_length", 8),
            u32_of("qwen2.block_count", 1),
            u32_of("qwen2.feed_forward_length", 4),
            u32_of("qwen2.attention.head_count", 2),
            u32_of("qwen2.attention.head_count_kv", 1),
            u32_of("qwen2.attention.key_length", 4),
            u32_of("qwen2.attention.value_length", 4),
            (
                "qwen2.attention.layer_norm_rms_epsilon".to_string(),
                MetaValue::F32(1e-5),
            ),
            (
                "qwen2.rope.freq_base".to_string(),
                MetaValue::F32(1_000_000.0),
            ),
            u32_of("qwen2.rope.dimension_count", 4),
            u32_of("qwen2.vocab_size", 8),
        ];
        // The tiny tokenizer's entries, with Qwen2's pre-tokenizer name and
        // the NFC flag after `add_bos_token`.
        for (key, value) in tiny_tokenizer_metadata() {
            let nfc_next = key == "tokenizer.ggml.add_bos_token";
            if key == "tokenizer.ggml.pre" {
                metadata.push((key, MetaValue::Str("qwen2".into())));
            } else {
                metadata.push((key, value));
            }
            if nfc_next {
                metadata.push((
                    "tokenizer.ggml.normalizer.nfc".into(),
                    MetaValue::Bool(true),
                ));
            }
        }
        metadata
    }

    #[test]
    fn qwen2_export_has_its_keys_its_biases_and_the_rows_as_stored() {
        let gguf_names = [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_k.bias",
            "blk.0.attn_k.weight",
            "blk.0.attn_output.weight",
            "blk.0.attn_q.bias",
            "blk.0.attn_q.weight",
            "blk.0.attn_v.bias",
            "blk.0.attn_v.weight",
            "output_norm.weight",
        ];
        let dir = write_model(
            "qwen2",
            &qwen2_config(),
            qwen2_tensors(),
            write_qwen2_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        assert_eq!(
            report,
            GgufReport {
                tensors: 14,
                merged: 0,
                has_chat_template: true,
                context_length: 64,
            }
        );
        // No row moves: llama.cpp rotates qwen2 in the Hugging Face layout.
        let metadata = check_tensors(&out, true, qwen2_tensors(), &gguf_names, |_| None, 0.0);
        assert_eq!(metadata, expected_qwen2_metadata());

        // Each bias is the checkpoint's own bytes: a 1-D tensor stays in f32.
        let checkpoint = std::fs::read(dir.join("model.safetensors")).unwrap();
        let checkpoint = safetensors::SafeTensors::deserialize(&checkpoint).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let parsed = parse(&bytes);
        for (proj, len) in [("q", 8), ("k", 4), ("v", 4)] {
            let hf_name = format!("model.layers.0.self_attn.{proj}_proj.bias");
            let gguf_name = format!("blk.0.attn_{proj}.bias");
            let stored = checkpoint.tensor(&hf_name).unwrap();
            assert_eq!(stored.shape(), [len], "{hf_name}");
            let (_, dims, ggml_type, offset) = parsed
                .tensors
                .iter()
                .find(|(name, ..)| *name == gguf_name)
                .unwrap();
            assert_eq!(dims, &[len as u64], "{gguf_name}");
            assert_eq!(*ggml_type, 0, "{gguf_name}");
            let start = parsed.data_start + *offset as usize;
            assert_eq!(&bytes[start..start + 4 * len], stored.data(), "{gguf_name}");
        }

        // An adapter on the query projection lands on the same, unmoved rows.
        let mut b = vec![0.0; 8];
        b[0] = 1.0;
        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], vec![0.25; 8]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 8], b),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        let merged = dir.join("merged.gguf");
        let report =
            export_gguf(&dir, "tiny", Some(&adapter), &merged, GgufPrecision::F16).unwrap();
        assert_eq!(report.merged, 1);
        check_tensors(&merged, true, qwen2_tensors(), &gguf_names, |_| None, 0.25);
        std::fs::remove_dir_all(dir).unwrap();

        // Any other bias is refused in a Qwen2 model too.
        let mut tensors = qwen2_tensors();
        tensors.push(("model.layers.0.self_attn.o_proj.bias", vec![8]));
        let dir = write_model(
            "qwen2-o-bias",
            &qwen2_config(),
            tensors,
            write_qwen2_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert_eq!(
            err.to_string(),
            "tensor model.layers.0.self_attn.o_proj.bias is a bias; the only biases export-gguf \
             writes are the query, key and value biases of model_type qwen2 and those of gpt2"
        );
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Tiny Qwen3 checkpoint: per-head q_norm and k_norm, decoupled head_dim (6 != 8 / 2),
    /// no QKV biases, and output tied to embeddings.
    fn qwen3_tensors() -> Vec<(&'static str, Vec<usize>)> {
        vec![
            ("model.embed_tokens.weight", vec![8, 8]),
            ("model.layers.0.input_layernorm.weight", vec![8]),
            ("model.layers.0.mlp.down_proj.weight", vec![8, 4]),
            ("model.layers.0.mlp.gate_proj.weight", vec![4, 8]),
            ("model.layers.0.mlp.up_proj.weight", vec![4, 8]),
            ("model.layers.0.post_attention_layernorm.weight", vec![8]),
            ("model.layers.0.self_attn.k_norm.weight", vec![6]),
            ("model.layers.0.self_attn.k_proj.weight", vec![6, 8]),
            ("model.layers.0.self_attn.o_proj.weight", vec![8, 12]),
            ("model.layers.0.self_attn.q_norm.weight", vec![6]),
            ("model.layers.0.self_attn.q_proj.weight", vec![12, 8]),
            ("model.layers.0.self_attn.v_proj.weight", vec![6, 8]),
            ("model.norm.weight", vec![8]),
        ]
    }

    fn qwen3_config() -> Json {
        let mut config = tiny_config();
        config["model_type"] = "qwen3".into();
        config["head_dim"] = 6.into();
        config["tie_word_embeddings"] = true.into();
        config["rope_theta"] = 1_000_000.0.into();
        config
    }

    fn expected_qwen3_metadata() -> Vec<(String, MetaValue)> {
        let u32_of = |key: &str, v: u32| (key.to_string(), MetaValue::U32(v));
        let mut metadata = vec![
            (
                "general.architecture".to_string(),
                MetaValue::Str("qwen3".into()),
            ),
            ("general.name".to_string(), MetaValue::Str("tiny".into())),
            u32_of("general.alignment", 32),
            u32_of("general.file_type", 1),
            u32_of("qwen3.context_length", 64),
            u32_of("qwen3.embedding_length", 8),
            u32_of("qwen3.block_count", 1),
            u32_of("qwen3.feed_forward_length", 4),
            u32_of("qwen3.attention.head_count", 2),
            u32_of("qwen3.attention.head_count_kv", 1),
            u32_of("qwen3.attention.key_length", 6),
            u32_of("qwen3.attention.value_length", 6),
            (
                "qwen3.attention.layer_norm_rms_epsilon".to_string(),
                MetaValue::F32(1e-5),
            ),
            (
                "qwen3.rope.freq_base".to_string(),
                MetaValue::F32(1_000_000.0),
            ),
            u32_of("qwen3.rope.dimension_count", 6),
            u32_of("qwen3.vocab_size", 8),
        ];
        for (key, value) in tiny_tokenizer_metadata() {
            let nfc_next = key == "tokenizer.ggml.add_bos_token";
            if key == "tokenizer.ggml.pre" {
                metadata.push((key, MetaValue::Str("qwen2".into())));
            } else {
                metadata.push((key, value));
            }
            if nfc_next {
                metadata.push((
                    "tokenizer.ggml.normalizer.nfc".into(),
                    MetaValue::Bool(true),
                ));
            }
        }
        metadata
    }

    #[test]
    fn qwen3_export_writes_keys_head_norms_adapters_and_pack() {
        let gguf_names = [
            "token_embd.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_output.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_v.weight",
            "output_norm.weight",
        ];
        let dir = write_model(
            "qwen3",
            &qwen3_config(),
            qwen3_tensors(),
            write_qwen2_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let report = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        assert_eq!(
            report,
            GgufReport {
                tensors: 13,
                merged: 0,
                has_chat_template: true,
                context_length: 64,
            }
        );
        let metadata = check_tensors(&out, true, qwen3_tensors(), &gguf_names, |_| None, 0.0);
        assert_eq!(metadata, expected_qwen3_metadata());

        // Per-head q_norm and k_norm stay f32 and preserve the checkpoint bytes verbatim.
        let checkpoint = std::fs::read(dir.join("model.safetensors")).unwrap();
        let checkpoint = safetensors::SafeTensors::deserialize(&checkpoint).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let parsed = parse(&bytes);
        for norm in ["q_norm", "k_norm"] {
            let hf_name = format!("model.layers.0.self_attn.{norm}.weight");
            let gguf_name = format!("blk.0.attn_{norm}.weight");
            let stored = checkpoint.tensor(&hf_name).unwrap();
            assert_eq!(stored.shape(), [6], "{hf_name}");
            let (_, dims, ggml_type, offset) = parsed
                .tensors
                .iter()
                .find(|(name, ..)| *name == gguf_name)
                .unwrap();
            assert_eq!(dims, &[6], "{gguf_name}");
            assert_eq!(*ggml_type, 0, "{gguf_name} must stay F32");
            let start = parsed.data_start + *offset as usize;
            assert_eq!(&bytes[start..start + 4 * 6], stored.data(), "{gguf_name}");
        }

        // Merged and standalone LoRA adapters keep q_proj rows unmoved (NEOX RoPE).
        let mut b = vec![0.0; 12];
        b[0] = 1.0;
        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], vec![0.25; 8]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 12], b),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 3.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        let merged = dir.join("merged.gguf");
        let report =
            export_gguf(&dir, "tiny", Some(&adapter), &merged, GgufPrecision::F16).unwrap();
        assert_eq!(report.merged, 1);
        check_tensors(&merged, true, qwen3_tensors(), &gguf_names, |_| None, 0.75);

        let adapter_out = dir.join("adapter.gguf");
        let adapter_report = export_gguf_adapter(&dir, "tiny", &adapter, &adapter_out).unwrap();
        assert_eq!(
            adapter_report,
            GgufReport {
                tensors: 2,
                merged: 1,
                has_chat_template: false,
                context_length: 0,
            }
        );
        let adapter_bytes = std::fs::read(&adapter_out).unwrap();
        let adapter_parsed = parse(&adapter_bytes);
        assert_eq!(adapter_parsed.metadata, adapter_metadata("qwen3"));

        // FerroPack writes q_norm and k_norm as f32 base tensors with no own copy.
        let pack_out = dir.join("tiny.ft.gguf");
        let pack_report = pack::pack(&dir, "tiny", None, &pack_out).unwrap();
        assert_eq!(pack_report.gguf_tensors, 13);
        let pack_bytes = std::fs::read(&pack_out).unwrap();
        let index = pack::read_pack_index(&pack_bytes).unwrap();
        for gguf_name in ["blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"] {
            let entry = index
                .entries
                .iter()
                .find(|e| e.name == gguf_name && e.store == "gguf")
                .unwrap();
            assert_eq!(entry.dtype, "f32");
            assert_eq!(entry.shape, vec![6]);
            assert!(!index
                .entries
                .iter()
                .any(|e| e.name == gguf_name && e.store == "tail"));
        }
        // Ferrotensor opens the pack it wrote: the config check knows the head norms.
        let opened = ferrotensor_loader::pack::PackFile::open(&pack_out).unwrap();
        let tail = opened.blob("config.json").unwrap().unwrap();
        let config = ModelLoader::config_from_bytes(&pack_out, tail).unwrap();
        opened.check_config(&config).unwrap();
        std::fs::remove_dir_all(dir).unwrap();

        // A sliding layer would be written as full attention.
        let mut sliding = qwen3_config();
        sliding["layer_types"] = serde_json::json!(["sliding_attention"]);
        let dir = write_model(
            "qwen3-sliding",
            &sliding,
            qwen3_tensors(),
            write_qwen2_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "{}: layer 0 is \"sliding_attention\"; only full attention is supported",
                dir.join("config.json").display()
            )
        );
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();

        // Qwen3 refuses QKV biases.
        let mut with_bias = qwen3_tensors();
        with_bias.push(("model.layers.0.self_attn.q_proj.bias", vec![12]));
        let dir = write_model(
            "qwen3-q-bias",
            &qwen3_config(),
            with_bias,
            write_qwen2_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert_eq!(
            err.to_string(),
            "tensor model.layers.0.self_attn.q_proj.bias is a bias; the only biases export-gguf \
             writes are the query, key and value biases of model_type qwen2 and those of gpt2"
        );
        std::fs::remove_dir_all(dir).unwrap();

        // Llama refuses Qwen3 head norms.
        let mut llama_with_norm = tiny_tensors();
        llama_with_norm.push(("model.layers.0.self_attn.q_norm.weight", vec![4]));
        let dir = write_model(
            "llama-q-norm",
            &tiny_config(),
            llama_with_norm,
            write_tiny_tokenizer,
        );
        let out = dir.join("tiny.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        assert_eq!(
            err.to_string(),
            "tensor model.layers.0.self_attn.q_norm.weight has no llama.cpp name in a \
             llama model"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A SentencePiece tokenizer in TinyLlama's form, with `<unk>` known to
    /// the model only, `<s>` and `</s>` added, one byte token, and `▁▁` with
    /// a small id but the last merge, as Llama 2's runs of `▁` have.
    fn sentencepiece_tokenizer() -> Json {
        serde_json::json!({
            "added_tokens": [
                {
                    "id": 1, "content": "<s>", "special": true,
                    "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
                },
                {
                    "id": 2, "content": "</s>", "special": true,
                    "single_word": false, "lstrip": false, "rstrip": false, "normalized": false
                }
            ],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    { "type": "Prepend", "prepend": "\u{2581}" },
                    { "type": "Replace", "pattern": { "String": " " }, "content": "\u{2581}" }
                ]
            },
            "pre_tokenizer": null,
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "byte_fallback": true,
                "vocab": {
                    "<unk>": 0, "<s>": 1, "</s>": 2, "<0x0A>": 3,
                    "\u{2581}\u{2581}": 4, "\u{2581}t": 5, "\u{2581}": 6, "t": 7
                },
                "merges": ["\u{2581} t", "\u{2581} \u{2581}"]
            }
        })
    }

    fn write_sentencepiece_tokenizer(dir: &Path) {
        write_json(&dir.join("tokenizer.json"), &sentencepiece_tokenizer());
        write_json(
            &dir.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<s>",
                "eos_token": "</s>",
                "unk_token": "<unk>",
                "chat_template": "{{ messages }}"
            }),
        );
    }

    /// The tokenizer metadata of [`write_sentencepiece_tokenizer`] for
    /// `n_vocab` embedding rows (8 or 9), written out by hand.
    fn sentencepiece_metadata(n_vocab: usize) -> Vec<(String, MetaValue)> {
        let mut tokens: Vec<String> = ["<unk>", "<s>", "</s>", "<0x0A>", "\u{2581}\u{2581}"]
            .into_iter()
            .chain(["\u{2581}t", "\u{2581}", "t", "[PAD8]"])
            .map(String::from)
            .collect();
        // `▁t` is made by merge 0 and `▁▁` by merge 1; `▁` and `t` by none.
        let mut scores = vec![
            0.0, -1000.0, -1000.0, 0.0, -2.0, -1.0, -3.0, -3.0, -10_000.0,
        ];
        let mut token_types = vec![
            UNKNOWN, CONTROL, CONTROL, BYTE, NORMAL, NORMAL, NORMAL, NORMAL,
        ];
        token_types.push(UNUSED);
        tokens.truncate(n_vocab);
        scores.truncate(n_vocab);
        token_types.truncate(n_vocab);
        vec![
            (
                "tokenizer.ggml.model".into(),
                MetaValue::Str("llama".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::Str("default".into()),
            ),
            ("tokenizer.ggml.tokens".into(), MetaValue::Strs(tokens)),
            ("tokenizer.ggml.scores".into(), MetaValue::F32s(scores)),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::I32s(token_types),
            ),
            ("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(1)),
            ("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(2)),
            ("tokenizer.ggml.unknown_token_id".into(), MetaValue::U32(0)),
            (
                "tokenizer.ggml.add_bos_token".into(),
                MetaValue::Bool(false),
            ),
            (
                "tokenizer.chat_template".into(),
                exported_template("{{ messages }}"),
            ),
        ]
    }

    #[test]
    fn writes_a_sentencepiece_vocabulary_with_scores_from_the_merges() {
        let dir = write_model(
            "sentencepiece",
            &tiny_config(),
            tiny_tensors(),
            write_sentencepiece_tokenizer,
        );
        let config: Lfm2Config = serde_json::from_value(tiny_config()).unwrap();
        assert_eq!(
            tokenizer_metadata(&dir, "tiny", &config, 9, None)
                .unwrap()
                .0,
            sentencepiece_metadata(9)
        );

        let out = dir.join("tiny.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        let metadata = check_export(&out, true, 0.0);
        let mut expected = expected_metadata(1);
        expected.retain(|(key, _)| !key.starts_with("tokenizer."));
        expected.extend(sentencepiece_metadata(8));
        assert_eq!(metadata, expected);

        // Every written token is the one tokenizer.json gives that id.
        let tokenizer = read_json(&dir.join("tokenizer.json")).unwrap();
        let tokens = match &metadata
            .iter()
            .find(|(key, _)| key == "tokenizer.ggml.tokens")
        {
            Some((_, MetaValue::Strs(tokens))) => tokens.clone(),
            other => panic!("{other:?}"),
        };
        for (token, id) in tokenizer["model"]["vocab"].as_object().unwrap() {
            assert_eq!(&tokens[id.as_u64().unwrap() as usize], token);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_a_metaspace_pre_tokenizer_and_bpe_without_byte_fallback() {
        let refused = |tag: &str, change: fn(&mut Json)| {
            refusal(tag, |dir| {
                write_sentencepiece_tokenizer(dir);
                let mut tokenizer = sentencepiece_tokenizer();
                change(&mut tokenizer);
                write_json(&dir.join("tokenizer.json"), &tokenizer);
            })
        };
        let tail = "export-gguf knows the byte-level ones of GPT-2, SmolLM, Qwen2 and Llama 3 \
                    (llama.cpp `gpt-2`, `smollm`, `qwen2` and `llama-bpe`) and SentencePiece with \
                    byte fallback (llama.cpp `llama`) in the forms of TinyLlama, a normalizer that \
                    puts \u{2581} in front and turns spaces into \u{2581}, and of Mistral v0.3, a \
                    Metaspace step with prepend_scheme \"first\"";
        // A Metaspace pre-tokenizer leaves out the `▁` that llama.cpp puts
        // in front of " Hello".
        let err = refused("metaspace", |tokenizer| {
            tokenizer["normalizer"] = Json::Null;
            tokenizer["pre_tokenizer"] = serde_json::json!({
                "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always",
                "split": false
            });
        });
        assert!(
            err.starts_with("tokenizer.json has the pre-tokenizer {"),
            "{err}"
        );
        assert!(err.ends_with(tail), "{err}");
        let err = refused("no-byte-fallback", |tokenizer| {
            tokenizer["model"]["byte_fallback"] = false.into();
        });
        assert!(err.ends_with(tail), "{err}");
        let err = refused("no-prepend", |tokenizer| {
            let steps = tokenizer["normalizer"]["normalizers"]
                .as_array_mut()
                .unwrap();
            steps.remove(0);
        });
        assert!(err.ends_with(tail), "{err}");
    }

    #[test]
    fn export_gguf_preserves_training_chat_template_or_reports_missing() {
        let chatml_adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], vec![0.1; 8]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 8], vec![0.1; 8]),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: Some("chatml".to_string()),
            }),
        };

        // 1. Base model with no chat_template: bare export reports has_chat_template=false;
        // exporting with a ChatML-trained adapter writes ChatML into tokenizer.chat_template.
        let bare = write_tiny_model("chat-tpl-bare");
        write_json(
            &bare.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<|endoftext|>",
                "eos_token": { "content": "<|im_end|>" },
                "add_bos_token": false
            }),
        );
        let bare_gguf = bare.join("bare.gguf");
        let bare_report = export_gguf(&bare, "bare", None, &bare_gguf, GgufPrecision::F16).unwrap();
        assert!(!bare_report.has_chat_template);
        let bare_meta = parse(&std::fs::read(&bare_gguf).unwrap()).metadata;
        assert!(!bare_meta
            .iter()
            .any(|(k, _)| k == "tokenizer.chat_template"));

        let adapted_gguf = bare.join("adapted.gguf");
        let adapted_report = export_gguf(
            &bare,
            "bare",
            Some(&chatml_adapter),
            &adapted_gguf,
            GgufPrecision::F16,
        )
        .unwrap();
        assert!(adapted_report.has_chat_template);
        let adapted_meta = parse(&std::fs::read(&adapted_gguf).unwrap()).metadata;
        assert_eq!(
            adapted_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.chat_template"),
            Some(&(
                "tokenizer.chat_template".to_string(),
                exported_template(ferrotensor_loader::ChatTemplate::ChatMl.jinja())
            ))
        );
        let no_tpl_adapter = crate::checkpoint::LoraCheckpoint {
            tensors: chatml_adapter.tensors.clone(),
            metadata: Some(crate::checkpoint::LoraMetadata {
                chat_template: Some("none".to_string()),
                ..chatml_adapter.metadata.clone().unwrap()
            }),
        };
        let no_tpl_gguf = bare.join("no-tpl.gguf");
        let no_tpl_report = export_gguf(
            &bare,
            "bare",
            Some(&no_tpl_adapter),
            &no_tpl_gguf,
            GgufPrecision::F16,
        )
        .unwrap();
        assert!(!no_tpl_report.has_chat_template);
        std::fs::remove_dir_all(&bare).unwrap();

        // 2. Base with an existing chat_template (even of another kind) keeps its own template.
        let existing_str = "{% for m in messages %}<|user|>{{ m['content'] }}{% endfor %}";
        let existing = write_tiny_model("chat-tpl-existing");
        write_json(
            &existing.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<|endoftext|>",
                "eos_token": { "content": "<|im_end|>" },
                "add_bos_token": false,
                "chat_template": existing_str
            }),
        );
        let existing_gguf = existing.join("existing.gguf");
        let existing_report = export_gguf(
            &existing,
            "existing",
            Some(&chatml_adapter),
            &existing_gguf,
            GgufPrecision::F16,
        )
        .unwrap();
        assert!(existing_report.has_chat_template);
        let existing_meta = parse(&std::fs::read(&existing_gguf).unwrap()).metadata;
        assert_eq!(
            existing_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.chat_template"),
            Some(&(
                "tokenizer.chat_template".to_string(),
                exported_template(existing_str)
            ))
        );
        std::fs::remove_dir_all(&existing).unwrap();

        // 3. Base with a list chat_template keeps its default entry and does not write ChatML.
        let list_base = write_tiny_model("chat-tpl-list");
        let default_entry = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}";
        write_json(
            &list_base.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<|endoftext|>",
                "eos_token": { "content": "<|im_end|>" },
                "add_bos_token": false,
                "chat_template": [
                    { "name": "tool_use", "template": "{{ tools }}" },
                    { "name": "default", "template": default_entry }
                ]
            }),
        );
        let list_gguf = list_base.join("list.gguf");
        let list_report = export_gguf(
            &list_base,
            "list",
            Some(&chatml_adapter),
            &list_gguf,
            GgufPrecision::F16,
        )
        .unwrap();
        assert!(list_report.has_chat_template);
        let list_meta = parse(&std::fs::read(&list_gguf).unwrap()).metadata;
        assert_eq!(
            list_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.chat_template"),
            Some(&(
                "tokenizer.chat_template".to_string(),
                exported_template(default_entry)
            ))
        );
        std::fs::remove_dir_all(&list_base).unwrap();
    }

    #[test]
    fn export_gguf_into_missing_parent_directory_names_the_output_path() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-gguf-missing-parent-{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("missing").join("nested").join("model.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&out.display().to_string()),
            "error must name output path: {msg}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gguf_chat_template_precedence_list_default_and_chatml_bos_match_loader() {
        let bl = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
        let valid_tok_json = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
            "pre_tokenizer": bl, "post_processor": bl, "decoder": bl,
            "added_tokens": [
                {"id": 4, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false, "vocab": {"a": 0, "b": 1, "ab": 2, "abb": 3}, "merges": ["a b", "ab b"]}
        });

        // 1. chat_template.jinja wins over tokenizer_config.json (verified against Tokenizer).
        let prec = write_tiny_model("chat-tpl-prec");
        write_json(&prec.join("tokenizer.json"), &valid_tok_json);
        let jinja_tpl = "JINJA_WINS:{{ messages[0]['content'] }}";
        std::fs::write(prec.join("chat_template.jinja"), jinja_tpl).unwrap();
        write_json(
            &prec.join("tokenizer_config.json"),
            &serde_json::json!({
                "bos_token": "<|endoftext|>",
                "eos_token": "<|im_end|>",
                "chat_template": "CONFIG_LOSES:{{ messages[0]['content'] }}"
            }),
        );
        let loaded_prec =
            ferrotensor_loader::Tokenizer::from_file(prec.join("tokenizer.json")).unwrap();
        assert!(loaded_prec.has_released_chat_template());
        assert_eq!(
            loaded_prec
                .render_released_messages(&[("user", "hi")])
                .unwrap()
                .as_deref(),
            Some("JINJA_WINS:hi")
        );
        let prec_gguf = prec.join("prec.gguf");
        let prec_report = export_gguf(&prec, "prec", None, &prec_gguf, GgufPrecision::F16).unwrap();
        assert!(prec_report.has_chat_template);
        let prec_meta = parse(&std::fs::read(&prec_gguf).unwrap()).metadata;
        assert_eq!(
            prec_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.chat_template"),
            Some(&(
                "tokenizer.chat_template".to_string(),
                exported_template(jinja_tpl)
            ))
        );
        std::fs::remove_dir_all(&prec).unwrap();

        // 2. List without `default` and object `{"default": ...}` are both ignored by loader
        // AND by GGUF export, blank `default` is kept by both, and blank `chat_template.jinja`
        // counts as no file in both loader and GGUF export.
        for (tag, cfg_val, jinja_file, expect_has, expect_tpl) in [
            (
                "chat-tpl-no-default",
                serde_json::json!([{ "name": "tool_use", "template": "{{ tools }}" }]),
                None,
                false,
                None,
            ),
            (
                "chat-tpl-object-rejected",
                serde_json::json!({ "default": "{{ messages[0]['content'] }}" }),
                None,
                false,
                None,
            ),
            (
                "chat-tpl-blank-default",
                serde_json::json!([
                    { "name": "default", "template": "   " },
                    { "name": "tool_use", "template": "{{ tools }}" }
                ]),
                None,
                true,
                Some("   "),
            ),
            (
                "chat-tpl-blank-jinja-fallback",
                serde_json::json!("CONFIG_WINS"),
                Some("   \n"),
                true,
                Some("CONFIG_WINS"),
            ),
            (
                "chat-tpl-blank-jinja-only",
                serde_json::Value::Null,
                Some("   \n"),
                false,
                None,
            ),
        ] {
            let dir = write_tiny_model(tag);
            write_json(&dir.join("tokenizer.json"), &valid_tok_json);
            write_json(
                &dir.join("tokenizer_config.json"),
                &serde_json::json!({
                    "bos_token": "<|endoftext|>",
                    "eos_token": "<|im_end|>",
                    "chat_template": cfg_val
                }),
            );
            if let Some(j) = jinja_file {
                std::fs::write(dir.join("chat_template.jinja"), j).unwrap();
            }
            let loader_tok =
                ferrotensor_loader::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
            assert_eq!(
                loader_tok.has_released_chat_template(),
                expect_has,
                "{tag}: loader expectation mismatch"
            );
            let out = dir.join("out.gguf");
            let report = export_gguf(&dir, tag, None, &out, GgufPrecision::F16).unwrap();
            assert_eq!(
                report.has_chat_template, expect_has,
                "{tag}: GGUF export must match ferrotensor-loader"
            );
            let meta = parse(&std::fs::read(&out).unwrap()).metadata;
            let got = meta.iter().find(|(k, _)| k == "tokenizer.chat_template");
            assert_eq!(
                got,
                expect_tpl
                    .map(|s| ("tokenizer.chat_template".to_string(), exported_template(s)))
                    .as_ref(),
                "{tag}: exported tokenizer.chat_template mismatch"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }

        // 3. Bare ChatML model with BOS post-processor exports `{{ bos_token }}` ChatML.
        let bos_dir = write_tiny_model("chat-tpl-bos-post");
        let mut tok_json = valid_tok_json.clone();
        tok_json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [4], "tokens": ["<|endoftext|>"]}}
        });
        write_json(&bos_dir.join("tokenizer.json"), &tok_json);
        let mut cfg_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(bos_dir.join("tokenizer_config.json")).unwrap(),
        )
        .unwrap();
        cfg_json.as_object_mut().unwrap().remove("add_bos_token");
        cfg_json.as_object_mut().unwrap().remove("bos_token");
        cfg_json.as_object_mut().unwrap().remove("chat_template");
        write_json(&bos_dir.join("tokenizer_config.json"), &cfg_json);
        let chatml_adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], vec![0.1; 8]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 8], vec![0.1; 8]),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: Some("chatml".to_string()),
            }),
        };
        let bos_gguf = bos_dir.join("bos.gguf");
        let bos_report = export_gguf(
            &bos_dir,
            "bos",
            Some(&chatml_adapter),
            &bos_gguf,
            GgufPrecision::F16,
        )
        .unwrap();
        assert!(bos_report.has_chat_template);
        let bos_meta = parse(&std::fs::read(&bos_gguf).unwrap()).metadata;
        assert_eq!(
            bos_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.chat_template"),
            Some(&(
                "tokenizer.chat_template".to_string(),
                exported_template(ferrotensor_loader::ChatTemplate::ChatMl.jinja_with_bos(true),),
            ))
        );
        assert_eq!(
            bos_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.ggml.bos_token_id"),
            Some(&("tokenizer.ggml.bos_token_id".to_string(), MetaValue::U32(4)))
        );
        assert_eq!(
            bos_meta
                .iter()
                .find(|(k, _)| k == "tokenizer.ggml.add_bos_token"),
            Some(&(
                "tokenizer.ggml.add_bos_token".to_string(),
                MetaValue::Bool(true)
            ))
        );
        std::fs::remove_dir_all(&bos_dir).unwrap();
    }

    #[test]
    fn refuses_gpt2_checkpoint_without_position_table() {
        let dir = changed_fixture("no_wpe", "gpt2", |_| {});
        let weights_path = dir.join("model.safetensors");
        let raw = std::fs::read(&weights_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .tensors()
            .into_iter()
            .filter(|(name, _)| name != "wpe.weight" && name != "transformer.wpe.weight")
            .collect();
        let bytes = safetensors::tensor::serialize(views, &None).unwrap();
        std::fs::write(&weights_path, bytes).unwrap();

        let out = dir.join("no_wpe.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("position_embd.weight"), "{err}");
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_zero_dimension_tensors_without_panicking() {
        // Non-transposed tensor with zero dimension.
        let dir = write_tiny_model("zero_dim_llama");
        let weights_path = dir.join("model.safetensors");
        let raw = std::fs::read(&weights_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        let empty: [u8; 0] = [];
        let mut views = Vec::new();
        for (name, view) in st.tensors() {
            if name == "model.layers.0.mlp.down_proj.weight" {
                views.push((
                    name,
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        vec![8, 0],
                        &empty,
                    )
                    .unwrap(),
                ));
            } else {
                views.push((name, view));
            }
        }
        std::fs::write(
            &weights_path,
            safetensors::tensor::serialize(views, &None).unwrap(),
        )
        .unwrap();
        let out = dir.join("zero.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-zero"), "{err}");
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();

        // Transposed GPT-2 Conv1D tensor with zero dimension (would panic in write_transposed).
        let dir = changed_fixture("zero_dim_gpt2", "gpt2", |_| {});
        let weights_path = dir.join("model.safetensors");
        let raw = std::fs::read(&weights_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        let mut views = Vec::new();
        for (name, view) in st.tensors() {
            if name.ends_with(".attn.c_attn.weight") {
                views.push((
                    name,
                    safetensors::tensor::TensorView::new(
                        safetensors::Dtype::F32,
                        vec![8, 0],
                        &empty,
                    )
                    .unwrap(),
                ));
            } else {
                views.push((name, view));
            }
        }
        std::fs::write(
            &weights_path,
            safetensors::tensor::serialize(views, &None).unwrap(),
        )
        .unwrap();
        let out = dir.join("zero_gpt2.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("non-zero"), "{err}");
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_metadata_usize_overflowing_u32() {
        let dir = changed_fixture("u32_overflow", "smollm", |config| {
            config["max_position_embeddings"] = serde_json::json!(u64::from(u32::MAX) + 1);
        });
        let out = dir.join("overflow.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("context_length") && err.contains("u32::MAX"),
            "{err}"
        );
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn writes_add_bos_token_from_post_processor_for_non_llama3_tokenizers() {
        // SentencePiece fixture with add_bos_token omitted from tokenizer_config.json:
        // its post-processor prepends <s>, so export must write add_bos_token = true.
        let dir = changed_fixture("spm_bos_omitted", "mistral", |_| {});
        let tc_path = dir.join("tokenizer_config.json");
        let mut tc = read_json(&tc_path).unwrap();
        tc.as_object_mut().unwrap().remove("add_bos_token");
        write_json(&tc_path, &tc);
        let out = dir.join("spm.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        let meta = parse(&std::fs::read(&out).unwrap()).metadata;
        assert_eq!(
            meta.iter()
                .find(|(k, _)| k == "tokenizer.ggml.add_bos_token"),
            Some(&(
                "tokenizer.ggml.add_bos_token".to_string(),
                MetaValue::Bool(true)
            ))
        );
        std::fs::remove_dir_all(dir).unwrap();

        // Qwen2 fixture with add_bos_token omitted and no BOS post-processor -> false.
        let dir = changed_fixture("qwen2_bos_omitted", "qwen2", |_| {});
        let tc_path = dir.join("tokenizer_config.json");
        let mut tc = read_json(&tc_path).unwrap();
        tc.as_object_mut().unwrap().remove("add_bos_token");
        write_json(&tc_path, &tc);
        let out = dir.join("qwen2.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        let meta = parse(&std::fs::read(&out).unwrap()).metadata;
        assert_eq!(
            meta.iter()
                .find(|(k, _)| k == "tokenizer.ggml.add_bos_token"),
            Some(&(
                "tokenizer.ggml.add_bos_token".to_string(),
                MetaValue::Bool(false)
            ))
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_f16_overflow_non_finite_and_post_adapter_overflow() {
        let replace_tensor_f32 = |dir: &Path, target: &str, value: f32| {
            let weights_path = dir.join("model.safetensors");
            let raw = std::fs::read(&weights_path).unwrap();
            let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
            let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = st
                .tensors()
                .into_iter()
                .map(|(n, v)| (n, v.dtype(), v.shape().to_vec(), v.data().to_vec()))
                .collect();
            for (name, dtype, _, data) in &mut owned {
                if name == target {
                    match *dtype {
                        safetensors::Dtype::F32 => data[..4].copy_from_slice(&value.to_le_bytes()),
                        safetensors::Dtype::F16 => {
                            data[..2].copy_from_slice(&half::f16::from_f32(value).to_le_bytes())
                        }
                        safetensors::Dtype::BF16 => {
                            data[..2].copy_from_slice(&half::bf16::from_f32(value).to_le_bytes())
                        }
                        other => panic!("unexpected dtype {other:?}"),
                    }
                }
            }
            let views = owned.iter().map(|(n, dt, sh, d)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap(),
                )
            });
            std::fs::write(
                &weights_path,
                safetensors::tensor::serialize(views, &None).unwrap(),
            )
            .unwrap();
        };

        // 1. f32 weight 70000 overflows f16 in standard write_rows.
        let dir = write_tiny_model("overflow_f32");
        replace_tensor_f32(&dir, "model.layers.0.mlp.up_proj.weight", 70_000.0);
        let out = dir.join("out.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.mlp.up_proj.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();

        // 1b. bf16 weight 70000 overflows f16 in standard write_rows.
        let dir = write_tiny_model("overflow_bf16");
        {
            let weights_path = dir.join("model.safetensors");
            let raw = std::fs::read(&weights_path).unwrap();
            let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
            let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for (name, view) in st.tensors() {
                if name == "model.layers.0.mlp.up_proj.weight" {
                    let count = view.shape().iter().product::<usize>();
                    let mut vals = vec![0.0f32; count];
                    vals[0] = 70_000.0;
                    let mut bf16_bytes = Vec::with_capacity(count * 2);
                    Float::Bf16.encode(&vals, &mut bf16_bytes);
                    owned.push((
                        name,
                        safetensors::Dtype::BF16,
                        view.shape().to_vec(),
                        bf16_bytes,
                    ));
                } else {
                    owned.push((
                        name,
                        view.dtype(),
                        view.shape().to_vec(),
                        view.data().to_vec(),
                    ));
                }
            }
            let views = owned.iter().map(|(n, dt, sh, d)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap(),
                )
            });
            std::fs::write(
                &weights_path,
                safetensors::tensor::serialize(views, &None).unwrap(),
            )
            .unwrap();
        }
        let out = dir.join("out.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.mlp.up_proj.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();

        // 2. GPT-2 transposed weight 70000 overflows f16 in write_transposed.
        let dir = changed_fixture("overflow_gpt2", "gpt2", |_| {});
        replace_tensor_f32(&dir, "transformer.h.0.attn.c_attn.weight", 70_000.0);
        let out = dir.join("out.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("transformer.h.0.attn.c_attn.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();

        // 3. Source NaN and +inf are refused in both F16 and F32 export, naming the tensor.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for prec in [GgufPrecision::F16, GgufPrecision::F32] {
                let dir = write_tiny_model("nonfinite_src");
                replace_tensor_f32(&dir, "model.layers.0.self_attn.q_proj.weight", bad);
                let out = dir.join("out.gguf");
                let err = export_gguf(&dir, "tiny", None, &out, prec)
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains("model.layers.0.self_attn.q_proj.weight")
                        && err.contains("non-finite"),
                    "{bad} {prec:?}: {err}"
                );
                assert!(!out.exists() && temp_files_of(&out).is_empty());
                std::fs::remove_dir_all(dir).unwrap();
            }
        }

        // 4. Post-adapter overflow: base value 60000 is within f16, adapter adds +10000 -> 70000.
        let dir = write_tiny_model("overflow_post_adapter");
        replace_tensor_f32(&dir, "model.layers.0.self_attn.q_proj.weight", 60_000.0);
        let mut a_vals = vec![0.0f32; 8];
        a_vals[0] = 1.0;
        let mut b_vals = vec![0.0f32; 8];
        b_vals[0] = 10_000.0;
        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![8, 1], a_vals),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 8], b_vals),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        let out = dir.join("out.gguf");
        let err = export_gguf(&dir, "tiny", Some(&adapter), &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.self_attn.q_proj.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();

        // 5. Post-adapter overflow in GPT-2 transposed write_transposed.
        let dir = changed_fixture("overflow_gpt2_post_adapter", "gpt2", |_| {});
        replace_tensor_f32(&dir, "transformer.h.0.attn.c_proj.weight", 60_000.0);
        let mut a_vals = vec![0.0f32; 8];
        a_vals[0] = 1.0;
        let mut b_vals = vec![0.0f32; 8];
        b_vals[0] = 10_000.0;
        let gpt2_adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.c_proj.lora_A.weight".to_string(),
                    (vec![8, 1], a_vals),
                ),
                (
                    "model.layers.0.self_attn.c_proj.lora_B.weight".to_string(),
                    (vec![1, 8], b_vals),
                ),
            ]),
            metadata: Some(LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["c_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };
        let out = dir.join("out.gguf");
        let err = export_gguf(&dir, "tiny", Some(&gpt2_adapter), &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("transformer.h.0.attn.c_proj.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn writes_bos_token_id_when_post_processor_adds_bos_without_config_bos() {
        let dir = changed_fixture("bos_id_from_postproc", "mistral", |config| {
            config.as_object_mut().unwrap().remove("bos_token_id");
        });
        let tc_path = dir.join("tokenizer_config.json");
        let mut tc = read_json(&tc_path).unwrap();
        let obj = tc.as_object_mut().unwrap();
        obj.remove("bos_token");
        obj.remove("add_bos_token");
        write_json(&tc_path, &tc);

        let out = dir.join("bos.gguf");
        export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16).unwrap();
        let meta = parse(&std::fs::read(&out).unwrap()).metadata;
        assert_eq!(
            meta.iter()
                .find(|(k, _)| k == "tokenizer.ggml.add_bos_token"),
            Some(&(
                "tokenizer.ggml.add_bos_token".to_string(),
                MetaValue::Bool(true)
            ))
        );
        assert_eq!(
            meta.iter()
                .find(|(k, _)| k == "tokenizer.ggml.bos_token_id"),
            Some(&("tokenizer.ggml.bos_token_id".to_string(), MetaValue::U32(1)))
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_incomplete_or_shape_mismatched_checkpoints() {
        // 1. GPT-2 without ln_f.bias must fail before writing.
        let dir = changed_fixture("gpt2_no_ln_f_bias", "gpt2", |_| {});
        let weights_path = dir.join("model.safetensors");
        let raw = std::fs::read(&weights_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = st
            .tensors()
            .into_iter()
            .filter(|(n, _)| !n.ends_with("ln_f.bias"))
            .collect();
        std::fs::write(
            &weights_path,
            safetensors::tensor::serialize(views, &None).unwrap(),
        )
        .unwrap();
        let out = dir.join("gpt2.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("output_norm.bias"), "{err}");
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();

        // 2. config.json naming one more layer than the weights must fail naming the missing tensor.
        let dir = write_tiny_model("extra_layer_config");
        let mut cfg = tiny_config();
        cfg["num_hidden_layers"] = 2.into();
        write_json(&dir.join("config.json"), &cfg);
        let out = dir.join("llama.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("blk.1."), "{err}");
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();

        // 3. Phi-3 with config intermediate_size disagreeing with gate_up_proj must fail naming it.
        let dir = changed_fixture("phi3_bad_inter", "phi3", |config| {
            config["intermediate_size"] = 16.into();
        });
        let out = dir.join("phi3.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("gate_up_proj") || err.contains("ffn_up.weight"),
            "{err}"
        );
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();

        // 4. GPT-2 with config n_inner disagreeing with c_fc must fail naming it.
        let dir = changed_fixture("gpt2_bad_inner", "gpt2", |config| {
            config["n_inner"] = 16.into();
        });
        let out = dir.join("gpt2.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("c_fc") || err.contains("ffn_up.weight"),
            "{err}"
        );
        assert!(!out.exists());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn refuses_missing_output_weight_when_untied_and_missing_qwen2_biases() {
        let no_lm: Vec<_> = tiny_tensors()
            .into_iter()
            .filter(|(n, _)| *n != "lm_head.weight")
            .collect();
        let dir = write_model("untied_no_lm", &tiny_config(), no_lm, write_tiny_tokenizer);
        let out = dir.join("llama.gguf");
        let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
            .unwrap_err()
            .to_string();
        assert!(err.contains("output.weight") && !out.exists(), "{err}");
        std::fs::remove_dir_all(dir).unwrap();

        for (hf, gguf) in [
            ("model.layers.0.self_attn.q_proj.bias", "blk.0.attn_q.bias"),
            ("model.layers.0.self_attn.k_proj.bias", "blk.0.attn_k.bias"),
            ("model.layers.0.self_attn.v_proj.bias", "blk.0.attn_v.bias"),
        ] {
            let kept: Vec<_> = qwen2_tensors()
                .into_iter()
                .filter(|(n, _)| *n != hf)
                .collect();
            let dir = write_model(
                &format!("q2_{gguf}"),
                &qwen2_config(),
                kept,
                write_qwen2_tokenizer,
            );
            let out = dir.join("qwen2.gguf");
            let err = export_gguf(&dir, "tiny", None, &out, GgufPrecision::F16)
                .unwrap_err()
                .to_string();
            assert!(err.contains(gguf) && !out.exists(), "{hf}: {err}");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}
