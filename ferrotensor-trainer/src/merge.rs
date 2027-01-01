//! Folding a LoRA adapter into the base weights.
//!
//! [`merge_adapter`] writes a model directory whose weights are those of the
//! base with every adapter added in: for a PyTorch `Linear.weight` `W`
//! (`[out, in]`) and an adapter with `lora_A` `[in, rank]` and `lora_B`
//! `[rank, out]` (the Ferrotensor layout, see [`peft`](crate::peft)), the
//! merged weight is `W + alpha / rank * (A B)^T`. The result loads as an
//! ordinary checkpoint, with no adapter.
//!
//! The merge streams: each base tensor is read from the memory-mapped
//! checkpoint, changed one row at a time if it carries an adapter, written
//! and released before the next, so the process holds about one row plus
//! the adapter, not the model.

use crate::checkpoint::LoraCheckpoint;
use crate::peft::transpose;
use ferrotensor_graph::lfm::llama_name_from_legacy;
use ferrotensor_loader::{ChatTemplate, Lfm2Config, ModelLoader, Tokenizer, WeightsContext};
use safetensors::tensor::TensorInfo;
use safetensors::Dtype;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Validates the `model_type` field of a parsed `config.json` value.
///
/// Returns `Ok(Some(assumed))` when `model_type` is absent or `null`
/// (`"lfm2"` when `layer_types` is a non-empty array, else `"llama"`), or
/// `Ok(None)` when `model_type` is a supported string.
///
/// # Errors
/// Returns an error naming `config_path` when `model_type` is neither a string
/// nor null/absent, or when its string value is not in
/// [`ferrotensor_graph::family::SUPPORTED_MODEL_TYPES`].
pub fn validate_config_model_type(
    config: &serde_json::Value,
    config_path: &Path,
) -> Result<Option<&'static str>> {
    match config.get("model_type") {
        None | Some(serde_json::Value::Null) => {
            let has_layer_types = config
                .get("layer_types")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|layers| !layers.is_empty());
            Ok(Some(if has_layer_types { "lfm2" } else { "llama" }))
        }
        Some(serde_json::Value::String(raw)) => {
            ferrotensor_graph::family::validate_model_type(raw)
                .map_err(|e| format!("{}: {e}", config_path.display()))?;
            Ok(None)
        }
        Some(other) => Err(format!(
            "{}: model_type must be a string, got {other}",
            config_path.display()
        )
        .into()),
    }
}

/// Returns the `(bos_token_id, bos_token_str)` prepended by the base model's
/// tokenizer post-processor on `encode`, if any.
pub(crate) fn base_tokenizer_bos(model_dir: &Path) -> Option<(u32, String)> {
    let Ok(tok) = Tokenizer::from_file(model_dir.join("tokenizer.json")) else {
        return None;
    };
    tok.prepended_bos_token().map(|(id, s)| (id, s.to_string()))
}

/// Returns the Jinja chat template to supply when the base model has no chat
/// template of its own and `adapter` records a built-in template used in
/// training.
///
/// When `base_has_template` is `true`, returns `None` so an existing base
/// template is preserved unchanged.
pub(crate) fn resolve_training_chat_template(
    adapter: Option<&LoraCheckpoint>,
    base_has_template: bool,
    prepend_bos: bool,
) -> Option<&'static str> {
    if base_has_template {
        return None;
    }
    adapter
        .and_then(|a| a.metadata.as_ref())
        .and_then(|m| m.chat_template.as_deref())
        .and_then(ChatTemplate::from_slug)
        .map(|t| t.jinja_with_bos(prepend_bos))
}

/// Whether `model_dir` already ships a chat template in any form, including
/// non-blank (or non-UTF-8) `chat_template.jinja`, `chat_template.json` (even
/// broken JSON or named-only), an unreadable/broken `tokenizer_config.json`, or
/// a non-null `"chat_template"` key in `tokenizer_config.json` (including a
/// `tool_use`-only list, object, or empty string). A blank `chat_template.jinja`
/// counts as no file.
///
/// When this returns `true`, `merge_adapter` preserves every base template file
/// byte-for-byte.
pub(crate) fn base_dir_has_chat_template(model_dir: &Path) -> bool {
    let jinja = model_dir.join("chat_template.jinja");
    if (jinja.exists() && !std::fs::read_to_string(&jinja).is_ok_and(|s| s.trim().is_empty()))
        || model_dir.join("chat_template.json").exists()
    {
        return true;
    }
    let cfg_path = model_dir.join("tokenizer_config.json");
    if !cfg_path.exists() {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(&cfg_path) else {
        return true;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return true;
    };
    v.get("chat_template").is_some_and(|val| !val.is_null())
}

/// Name of the weights file [`merge_adapter`] writes.
pub const MERGED_WEIGHTS_FILE: &str = "model.safetensors";

/// Files copied from the base model directory when they exist.
pub const COPIED_FILES: [&str; 11] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
];

/// What [`merge_adapter`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeReport {
    /// The merged weights file.
    pub weights: PathBuf,
    /// Tensors with an adapter added.
    pub merged: usize,
    /// Tensors copied byte for byte.
    pub copied: usize,
}

/// The element types an adapter can be added to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Float {
    F32,
    F16,
    Bf16,
}

impl Float {
    pub(crate) fn of(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::F32 => Some(Self::F32),
            Dtype::F16 => Some(Self::F16),
            Dtype::BF16 => Some(Self::Bf16),
            _ => None,
        }
    }

    pub(crate) fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    pub(crate) fn decode(self, bytes: &[u8], values: &mut [f32]) {
        use half::slice::HalfFloatSliceExt;
        const STRIP: usize = 1024;
        match self {
            Self::F32 => {
                #[cfg(target_endian = "little")]
                if let Ok(src) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                    let n = values.len().min(src.len());
                    values[..n].copy_from_slice(&src[..n]);
                    return;
                }
                for (v, c) in values.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*c);
                }
            }
            Self::F16 => {
                let mut buf = [half::f16::ZERO; STRIP];
                for (dst, raw) in values.chunks_mut(STRIP).zip(bytes.chunks(STRIP * 2)) {
                    let pairs = raw.as_chunks::<2>().0;
                    let n = dst.len().min(pairs.len());
                    let h = &mut buf[..n];
                    for (slot, pair) in h.iter_mut().zip(&pairs[..n]) {
                        *slot = half::f16::from_le_bytes(*pair);
                    }
                    h.convert_to_f32_slice(&mut dst[..n]);
                }
            }
            Self::Bf16 => {
                let mut buf = [half::bf16::ZERO; STRIP];
                for (dst, raw) in values.chunks_mut(STRIP).zip(bytes.chunks(STRIP * 2)) {
                    let pairs = raw.as_chunks::<2>().0;
                    let n = dst.len().min(pairs.len());
                    let h = &mut buf[..n];
                    for (slot, pair) in h.iter_mut().zip(&pairs[..n]) {
                        *slot = half::bf16::from_le_bytes(*pair);
                    }
                    h.convert_to_f32_slice(&mut dst[..n]);
                }
            }
        }
    }

    pub(crate) fn encode(self, values: &[f32], bytes: &mut Vec<u8>) {
        use half::slice::HalfFloatSliceExt;
        const STRIP: usize = 1024;
        match self {
            Self::F32 => {
                #[cfg(target_endian = "little")]
                {
                    bytes.extend_from_slice(bytemuck::cast_slice(values));
                }
                #[cfg(not(target_endian = "little"))]
                {
                    bytes.reserve(values.len() * 4);
                    for &v in values {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Self::F16 => {
                bytes.reserve(values.len() * 2);
                let mut buf = [half::f16::ZERO; STRIP];
                for src in values.chunks(STRIP) {
                    let h = &mut buf[..src.len()];
                    h.convert_from_f32_slice(src);
                    for &val in h.iter() {
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
            Self::Bf16 => {
                bytes.reserve(values.len() * 2);
                let mut buf = [half::bf16::ZERO; STRIP];
                for src in values.chunks(STRIP) {
                    let h = &mut buf[..src.len()];
                    h.convert_from_f32_slice(src);
                    for &val in h.iter() {
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
    }
}

/// One adapter, checked against the base weight it is added to.
pub(crate) struct LowRank<'a> {
    /// `lora_A` transposed to `[rank, in]`, so a row of the delta reads it
    /// contiguously.
    a_t: Vec<f32>,
    /// `lora_B`, `[rank, out]`.
    b: &'a [f32],
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    /// Element type of the base weight, kept in the output.
    float: Float,
    /// Outputs of the base weight before the first one the adapter changes: a
    /// fused weight holds several projections.
    first: usize,
    /// Whether the adapter changes all outputs of the base weight.
    whole: bool,
    /// Whether the base weight is stored `[in, out]`, as GPT-2's are.
    conv1d: bool,
}

impl LowRank<'_> {
    /// Whether the adapter belongs to the whole base weight and not to one
    /// projection of a fused one.
    pub(crate) fn is_whole(&self) -> bool {
        self.whole
    }

    /// The unscaled factors `lora_A` (`[rank, in]`) and `lora_B`
    /// (`[out, rank]`, row `o` from row `source_row(o)` of the adapter's) in
    /// the layout of a PEFT adapter, which llama.cpp reads.
    pub(crate) fn factors(&self, source_row: impl Fn(usize) -> usize) -> (Vec<f32>, Vec<f32>) {
        let rank = self.a_t.len() / self.in_dim.max(1);
        let mut b = Vec::with_capacity(self.out_dim * rank);
        for o in 0..self.out_dim {
            let from = source_row(o);
            b.extend((0..rank).map(|r| self.b[r * self.out_dim + from]));
        }
        (self.a_t.clone(), b)
    }

    /// `(rank, in, out)`.
    pub(crate) fn dims(&self) -> (usize, usize, usize) {
        (
            self.a_t.len() / self.in_dim.max(1),
            self.in_dim,
            self.out_dim,
        )
    }

    /// Adds to `row`, row `index` of the base weight as it is stored, what
    /// `scale * (A B)^T` has there.
    pub(crate) fn add_to_row(&self, index: usize, row: &mut [f32]) {
        if self.conv1d {
            let outputs = &mut row[self.first..self.first + self.out_dim];
            let a_rows = self.a_t.chunks_exact(self.in_dim);
            for (a_row, b_row) in a_rows.zip(self.b.chunks_exact(self.out_dim)) {
                let coeff = self.scale * a_row[index];
                for (w, b) in outputs.iter_mut().zip(b_row) {
                    *w += coeff * b;
                }
            }
            return;
        }
        let Some(o) = index.checked_sub(self.first).filter(|o| *o < self.out_dim) else {
            return;
        };
        for (r, a_row) in self.a_t.chunks_exact(self.in_dim).enumerate() {
            let coeff = self.scale * self.b[r * self.out_dim + o];
            for (w, a) in row.iter_mut().zip(a_row) {
                *w += coeff * a;
            }
        }
    }
}

/// Error returned while streaming tensor bytes to an output file: either an
/// underlying I/O failure or an invalid tensor value (such as NaN, infinity,
/// or f16 overflow) that names the offending tensor.
#[derive(Debug)]
pub(crate) enum WriteError {
    Io(std::io::Error),
    Data(String),
}

impl From<std::io::Error> for WriteError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Fails when any value in `values` is non-finite (NaN or infinity) or would
/// overflow `target` to infinity (such as a value above 65504 written as f16).
pub(crate) fn check_float_values(
    tensor_name: &str,
    values: &[f32],
    target: Float,
    context: &str,
) -> std::result::Result<(), WriteError> {
    for &v in values {
        if !v.is_finite() {
            return Err(WriteError::Data(format!(
                "{tensor_name} has a non-finite value ({v}); refusing to write it"
            )));
        }
        if target == Float::F16 && v.abs() >= 65504.0 && !half::f16::from_f32(v).is_finite() {
            return Err(WriteError::Data(format!(
                "{tensor_name} has the value {v}, which is above the f16 range; {context}"
            )));
        }
    }
    Ok(())
}

/// Fails when raw encoded `bytes` of dtype `float` contain a NaN or infinity.
pub(crate) fn check_raw_finite(
    tensor_name: &str,
    float: Float,
    bytes: &[u8],
) -> std::result::Result<(), WriteError> {
    match float {
        Float::F32 => {
            if bytes.as_chunks::<4>().0.chunks(256).all(|chunk| {
                chunk
                    .iter()
                    .fold(true, |ok, c| ok & f32::from_le_bytes(*c).is_finite())
            }) {
                return Ok(());
            }
            for c in bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return Err(WriteError::Data(format!(
                        "{tensor_name} has a non-finite value ({v}); refusing to write it"
                    )));
                }
            }
        }
        Float::F16 => {
            if bytes.as_chunks::<2>().0.chunks(256).all(|chunk| {
                chunk.iter().fold(true, |ok, c| {
                    ok & ((u16::from_le_bytes(*c) & 0x7c00) != 0x7c00)
                })
            }) {
                return Ok(());
            }
            for c in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*c);
                if (bits & 0x7c00) == 0x7c00 {
                    let v = half::f16::from_bits(bits).to_f32();
                    return Err(WriteError::Data(format!(
                        "{tensor_name} has a non-finite value ({v}); refusing to write it"
                    )));
                }
            }
        }
        Float::Bf16 => {
            for c in bytes.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(*c);
                if (bits & 0x7f80) == 0x7f80 {
                    let v = half::bf16::from_bits(bits).to_f32();
                    return Err(WriteError::Data(format!(
                        "{tensor_name} has a non-finite value ({v}); refusing to write it"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Writes the base weight `bytes` of rows of `cols` values with `adapters`
/// added, one row at a time, computed in f32 and stored in the base's type.
fn write_merged(
    name: &str,
    adapters: &[LowRank<'_>],
    float: Float,
    cols: usize,
    bytes: &[u8],
    out: &mut impl Write,
) -> std::result::Result<(), WriteError> {
    if cols == 0 {
        return Err(WriteError::Data(format!(
            "{name} has a zero dimension; dimensions must be non-zero"
        )));
    }
    let mut row = vec![0.0; cols];
    let mut encoded = Vec::with_capacity(cols * float.width());
    for (index, base_row) in bytes.chunks_exact(cols * float.width()).enumerate() {
        float.decode(base_row, &mut row);
        for adapter in adapters {
            adapter.add_to_row(index, &mut row);
        }
        check_float_values(name, &row, float, "the base weight is f16")?;
        encoded.clear();
        float.encode(&row, &mut encoded);
        out.write_all(&encoded)?;
    }
    Ok(())
}

/// Where the weight of an adapted module is in the checkpoint.
struct Target {
    /// The tensor that holds it.
    tensor: String,
    /// Which part of the tensor it is.
    part: Part,
}

/// Output widths of the individual projections packed into fused base weights
/// (`qkv_proj`, `c_attn`, `gate_up_proj`), read from the base model's
/// `config.json`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FusedSizes {
    /// `(q_out, kv_out)` from `num_attention_heads`, `num_key_value_heads`,
    /// `head_dim`, and `hidden_size`.
    pub(crate) qkv: Option<(usize, usize)>,
    /// `intermediate_size` (the width of each half of `gate_up_proj`).
    pub(crate) intermediate: Option<usize>,
}

impl FusedSizes {
    /// Projection widths derived from a validated [`Lfm2Config`].
    pub(crate) fn from_config(config: &Lfm2Config) -> Self {
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads.unwrap_or(heads);
        let head_dim = config.head_dim.or_else(|| {
            (heads > 0 && config.hidden_size.is_multiple_of(heads))
                .then(|| config.hidden_size / heads)
        });
        let qkv = head_dim.and_then(|d| {
            if d == 0
                || heads == 0
                || kv_heads == 0
                || kv_heads > heads
                || !heads.is_multiple_of(kv_heads)
            {
                return None;
            }
            Some((heads.checked_mul(d)?, kv_heads.checked_mul(d)?))
        });
        let intermediate = (config.intermediate_size > 0).then_some(config.intermediate_size);
        Self { qkv, intermediate }
    }
}

/// A projection of a fused weight.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The tensor is the module's own weight.
    Whole,
    /// Query, key or value (0, 1, 2) of `[query, key, value]`, where key and
    /// value are of one size.
    Qkv(usize),
    /// Gate or up (0, 1) of `[gate, up]`.
    GateUp(usize),
}

impl Part {
    /// The first of the `total` outputs of the tensor that a part of `size`
    /// outputs covers, using `fused` from the base model's `config.json`, or
    /// `None` when the adapter or base tensor sizes disagree with the config.
    fn first(self, size: usize, total: usize, fused: &FusedSizes) -> Option<usize> {
        match self {
            Self::Whole => (size == total).then_some(0),
            Self::Qkv(index) => {
                let (q_out, kv_out) = fused.qkv?;
                let expected_total = q_out.checked_add(kv_out.checked_mul(2)?)?;
                if total != expected_total {
                    return None;
                }
                match index {
                    0 => (size == q_out).then_some(0),
                    1 => (size == kv_out).then_some(q_out),
                    2 => (size == kv_out).then_some(q_out + kv_out),
                    _ => None,
                }
            }
            Self::GateUp(index) => {
                let inter = fused.intermediate?;
                let expected_total = inter.checked_mul(2)?;
                if total != expected_total || size != inter {
                    return None;
                }
                match index {
                    0 => Some(0),
                    1 => Some(inter),
                    _ => None,
                }
            }
        }
    }
}

/// The checkpoint tensors that can hold the weight of the adapted `module`,
/// the first that exists being the one: under its own name, the name earlier
/// releases gave it, inside a fused weight as Phi-3 stores it, or under
/// GPT-2's names, which the model does not keep.
fn target_candidates(module: &str) -> Vec<Target> {
    let whole = |tensor: String| Target {
        tensor,
        part: Part::Whole,
    };
    let mut found = vec![whole(format!("{module}.weight"))];
    found.extend(llama_name_from_legacy(module).map(|m| whole(format!("{m}.weight"))));
    let Some((parent, name)) = module.rsplit_once('.') else {
        return found;
    };
    let (fused, part) = match name {
        "q_proj" => ("qkv_proj", Part::Qkv(0)),
        "k_proj" => ("qkv_proj", Part::Qkv(1)),
        "v_proj" => ("qkv_proj", Part::Qkv(2)),
        "gate_proj" => ("gate_up_proj", Part::GateUp(0)),
        "up_proj" => ("gate_up_proj", Part::GateUp(1)),
        _ => ("", Part::Whole),
    };
    if !fused.is_empty() {
        found.push(Target {
            tensor: format!("{parent}.{fused}.weight"),
            part,
        });
    }
    let gpt2 = module
        .strip_prefix("model.layers.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(layer, module)| {
            let (name, part) = match module {
                "self_attn.q_proj" => ("attn.c_attn", Part::Qkv(0)),
                "self_attn.k_proj" => ("attn.c_attn", Part::Qkv(1)),
                "self_attn.v_proj" => ("attn.c_attn", Part::Qkv(2)),
                "self_attn.c_proj" => ("attn.c_proj", Part::Whole),
                "mlp.c_fc" => ("mlp.c_fc", Part::Whole),
                "mlp.c_proj" => ("mlp.c_proj", Part::Whole),
                _ => return None,
            };
            Some((format!("h.{layer}.{name}.weight"), part))
        });
    if let Some((tensor, part)) = gpt2 {
        for prefix in ["transformer.", ""] {
            found.push(Target {
                tensor: format!("{prefix}{tensor}"),
                part,
            });
        }
    }
    found
}

/// Whether `tensor` is a projection of GPT-2, which stores them `[in, out]`.
pub(crate) fn is_conv1d(tensor: &str) -> bool {
    let name = tensor.strip_prefix("transformer.").unwrap_or(tensor);
    name.starts_with("h.")
        && [".c_attn.weight", ".c_proj.weight", ".c_fc.weight"]
            .iter()
            .any(|end| name.ends_with(end))
}

/// The names of the token embeddings, which a tied `lm_head` reads.
const EMBEDDINGS: [&str; 3] = [
    "model.embed_tokens.weight",
    "transformer.wte.weight",
    "wte.weight",
];

/// A tensor of the output file and where its bytes come from.
struct Entry<'a> {
    name: String,
    /// Base tensor read for it (the embeddings for an untied `lm_head`).
    source: String,
    dtype: Dtype,
    shape: Vec<usize>,
    low_ranks: Vec<LowRank<'a>>,
}

/// The adapters of `adapter` keyed by the output tensor they change, each
/// with the tensor of `weights` they are added to. A fused weight takes one
/// for each of its projections, located from `fused` (the base model's
/// `config.json`).
pub(crate) fn adapters_by_target<'a>(
    adapter: &'a LoraCheckpoint,
    weights: &WeightsContext,
    fused: std::result::Result<&FusedSizes, &str>,
) -> Result<HashMap<String, (String, Vec<LowRank<'a>>)>> {
    let meta = adapter.metadata.as_ref().ok_or(
        "the adapter has no LoRA metadata (rank/alpha); it was not written by Ferrotensor",
    )?;
    if let Some(modules) = &meta.trained_modules {
        return Err(format!(
            "the file holds base weights trained with --train-modules {modules}, not a LoRA adapter"
        )
        .into());
    }
    if meta.rank == 0 {
        return Err("the adapter metadata says rank 0".into());
    }
    let scale = meta.alpha / meta.rank as f32;

    let mut names: Vec<&String> = adapter.tensors.keys().collect();
    names.sort();
    let mut out: HashMap<String, (String, Vec<LowRank<'a>>)> = HashMap::new();
    for name in names {
        if name.ends_with(".lora_B.weight") {
            let a_name = name.replace(".lora_B.weight", ".lora_A.weight");
            if !adapter.tensors.contains_key(&a_name) {
                return Err(format!("{name} has no matching {a_name}").into());
            }
            continue;
        }
        let module = name.strip_suffix(".lora_A.weight").ok_or_else(|| {
            format!("tensor {name} is not a LoRA tensor (.lora_A.weight or .lora_B.weight)")
        })?;
        let b_name = format!("{module}.lora_B.weight");
        let (b_shape, b) = adapter
            .tensors
            .get(&b_name)
            .ok_or_else(|| format!("{name} has no matching {b_name}"))?;
        let (a_shape, a) = &adapter.tensors[name];
        let (&[in_dim, rank], &[rank_b, out_dim]) = (a_shape.as_slice(), b_shape.as_slice()) else {
            return Err(format!(
                "{name} has shape {a_shape:?} and {b_name} {b_shape:?}; both must be 2-D"
            )
            .into());
        };
        if a.len() != in_dim * rank || b.len() != rank_b * out_dim {
            return Err(
                format!("{name} or {b_name} has fewer or more values than its shape").into(),
            );
        }
        if rank != meta.rank || rank_b != meta.rank {
            return Err(format!(
                "{name} has rank {rank} and {b_name} rank {rank_b}; the adapter metadata says {}",
                meta.rank
            )
            .into());
        }

        let mut found = None;
        for candidate in target_candidates(module) {
            if weights.get_tensor_info(&candidate.tensor)?.is_some() {
                found = Some(candidate);
                break;
            }
        }
        let Target {
            tensor: target,
            part,
        } = found.unwrap_or_else(|| Target {
            tensor: format!("{module}.weight"),
            part: Part::Whole,
        });
        // A tied lm_head reads the embeddings.
        let mut source = target.clone();
        if target == "lm_head.weight" && weights.get_tensor_info(&target)?.is_none() {
            for name in EMBEDDINGS {
                if weights.get_tensor_info(name)?.is_some() {
                    source = name.to_string();
                    break;
                }
            }
        }
        let base = weights
            .get_tensor_info(&source)?
            .ok_or_else(|| format!("{name}: the base model has no tensor {target}"))?;
        let empty = FusedSizes::default();
        let fused = if part == Part::Whole {
            &empty
        } else {
            fused.map_err(|err| {
                format!(
                    "{name}: cannot merge into fused weight {source} because config.json could \
                     not be loaded: {err}"
                )
            })?
        };
        let conv1d = is_conv1d(&source);
        let first = match *base.shape.as_slice() {
            [inputs, outputs] if conv1d && inputs == in_dim => part.first(out_dim, outputs, fused),
            [outputs, inputs] if !conv1d && inputs == in_dim => part.first(out_dim, outputs, fused),
            _ => None,
        };
        let Some(first) = first else {
            return Err(format!(
                "{name}: the adapter changes a [{out_dim}, {in_dim}] weight, which does not match \
                 {source} ({:?}) for the base model's config.json",
                base.shape
            )
            .into());
        };
        let float = Float::of(base.dtype).ok_or_else(|| {
            format!(
                "{source} is {:?}; only F32, F16 and BF16 weights can take an adapter",
                base.dtype
            )
        })?;
        let low_rank = LowRank {
            a_t: transpose(a, in_dim, rank),
            b,
            in_dim,
            out_dim,
            scale,
            float,
            first,
            whole: part == Part::Whole,
            conv1d,
        };
        let (_, others) = out
            .entry(target.clone())
            .or_insert_with(|| (source, Vec::new()));
        if low_rank.whole && !others.is_empty()
            || others.iter().any(|o| o.whole || o.first == low_rank.first)
        {
            return Err(format!(
                "the adapter has two adapters for {target} (under its old and its new name)"
            )
            .into());
        }
        others.push(low_rank);
    }
    if out.is_empty() {
        return Err("the adapter has no LoRA tensors".into());
    }
    Ok(out)
}

/// The safetensors header of tensors stored back to back in this order,
/// with `{"format": "pt"}` as metadata, padded with spaces to a multiple of
/// 8 bytes.
pub(crate) fn safetensors_header<'a>(
    tensors: impl IntoIterator<Item = (&'a str, Dtype, &'a [usize])>,
) -> Result<Vec<u8>> {
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_string(),
        serde_json::json!({ "format": "pt" }),
    );
    let mut offset = 0;
    for (name, dtype, shape) in tensors {
        let len = shape.iter().product::<usize>() * dtype.size();
        let info = TensorInfo {
            dtype,
            shape: shape.to_vec(),
            data_offsets: (offset, offset + len),
        };
        header.insert(name.to_string(), serde_json::to_value(info)?);
        offset += len;
    }
    let mut header = serde_json::to_vec(&header)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    Ok(header)
}

/// Fails early when the parent directory of `path` does not exist, naming
/// `path` in the error.
pub(crate) fn check_output_parent(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if !parent.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "cannot create {}: parent directory {} does not exist",
                    path.display(),
                    parent.display()
                ),
            ));
        }
    }
    Ok(())
}

/// Writes `path` through an exclusive temporary file `<path>.tmp.<pid>.<seq>`:
/// `write` fills the temporary file, which is synced and renamed to `path`.
/// On an error the temporary file is removed, `path` is left as it was, and
/// the error keeps its kind and names the path.
pub(crate) fn write_through_temp_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    static NEXT_TEMP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let pid = std::process::id();
    let (tmp, file) = loop {
        let seq = NEXT_TEMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut raw = path.as_os_str().to_owned();
        raw.push(format!(".tmp.{pid}.{seq}"));
        let candidate = PathBuf::from(raw);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(std::io::Error::new(
                    err.kind(),
                    format!("cannot create {}: {err}", path.display()),
                ));
            }
        }
    };
    let mut writer = BufWriter::new(file);
    let finished = write(&mut writer)
        .and_then(|()| writer.into_inner().map_err(|e| e.into_error()))
        .and_then(|file| file.sync_all())
        .and_then(|()| std::fs::rename(&tmp, path));
    if let Err(err) = finished {
        if let Err(remove_err) = std::fs::remove_file(&tmp) {
            log::warn!("cannot remove {}: {remove_err}", tmp.display());
        }
        return Err(std::io::Error::new(
            err.kind(),
            format!("cannot write {}: {err}", tmp.display()),
        ));
    }
    Ok(())
}

/// Like [`write_through_temp_file`], but returns [`WriteError::Data`] as a
/// non-I/O error (without wrapping it as an I/O failure) while still removing
/// the temporary file on any error.
pub(crate) fn write_through_temp_file_checked(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> std::result::Result<(), WriteError>,
) -> Result<()> {
    let mut data_err: Option<String> = None;
    let io_res = write_through_temp_file(path, |file| match write(file) {
        Ok(()) => Ok(()),
        Err(WriteError::Io(err)) => Err(err),
        Err(WriteError::Data(msg)) => {
            data_err = Some(msg);
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid tensor values",
            ))
        }
    });
    if let Some(msg) = data_err {
        return Err(msg.into());
    }
    io_res?;
    Ok(())
}

/// The entries beside `path` whose file name starts with `<file name>.tmp`,
/// sorted: the temporary files a writer of `path` left behind.
#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) fn temp_files_of(path: &Path) -> Vec<PathBuf> {
    let mut prefix = path.file_name().unwrap().to_owned();
    prefix.push(".tmp");
    let mut found: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap())
        .filter(|entry| {
            let name = entry.file_name();
            name.as_encoded_bytes()
                .starts_with(prefix.as_encoded_bytes())
        })
        .map(|entry| entry.path())
        .collect();
    found.sort();
    found
}

/// Writes the safetensors file: the header length, the header, then the
/// bytes of each entry in order.
fn write_weights(
    out: &mut impl Write,
    header: &[u8],
    entries: &[Entry<'_>],
    weights: &WeightsContext,
) -> std::result::Result<(), WriteError> {
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header)?;
    for e in entries {
        let mut written: std::result::Result<(), WriteError> = Ok(());
        weights
            .read_bytes(&e.source, |bytes, _| {
                written = match e.low_ranks.first() {
                    Some(LowRank { float, .. }) => {
                        let cols = e.shape.last().copied().unwrap_or(1);
                        write_merged(&e.name, &e.low_ranks, *float, cols, bytes, &mut *out)
                    }
                    None => {
                        if let Some(float) = Float::of(e.dtype) {
                            if let Err(err) = check_raw_finite(&e.name, float, bytes) {
                                written = Err(err);
                                return;
                            }
                        }
                        out.write_all(bytes).map_err(WriteError::from)
                    }
                };
            })
            .map_err(|e| WriteError::Io(std::io::Error::other(e)))?;
        written?;
    }
    Ok(())
}

/// Write the base model in `model_dir` with `adapter` added to its weights
/// into `out_dir`, as `model.safetensors` (one file, also for a sharded
/// base) plus the base's `config.json`, generation config and tokenizer
/// files.
///
/// Each weight keeps its dtype; the sum is computed in f32. Tensors without
/// an adapter are copied byte for byte. An adapter on `lm_head` of a model
/// with tied embeddings writes a separate `lm_head.weight` and sets
/// `tie_word_embeddings` to false in the copied `config.json`, since the
/// embeddings themselves stay unchanged.
///
/// A PiSSA adapter (`pissa_base` in its metadata) is added to the residual
/// weights it names, which replace the checkpoint's weights of the modules it
/// adapts, so the merged tensors of those modules are F32; the file must hold
/// tensors of the base with their shapes.
///
/// # Errors
///
/// Fails, before writing any weights, when `out_dir` exists and is not
/// empty (so it is never the model directory), when the base is quantized
/// (`quantization` or `quantization_config` in `config.json`, or
/// `.scales` tensors), when the adapter has no LoRA metadata or holds
/// trained base weights, or when an adapter tensor has no matching base
/// weight of the right shape and a float dtype; the message names the
/// tensor. I/O errors while writing are returned as they occur.
pub fn merge_adapter(
    model_dir: &Path,
    adapter: &LoraCheckpoint,
    out_dir: &Path,
) -> Result<MergeReport> {
    let not_empty = out_dir.exists()
        && std::fs::read_dir(out_dir)
            .map_err(|e| format!("cannot read {}: {e}", out_dir.display()))?
            .next()
            .is_some();
    if not_empty {
        return Err(format!(
            "{} is not empty; merge writes into a new or empty directory",
            out_dir.display()
        )
        .into());
    }
    let config_path = model_dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("cannot read {}: {e}", config_path.display()))?;
    let mut config: serde_json::Value = serde_json::from_str(&config_text)
        .map_err(|e| format!("{}: {e}", config_path.display()))?;
    for key in ["quantization", "quantization_config"] {
        if config.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!(
                "{} has {key}: the base is quantized; merge needs an F32, F16 or BF16 checkpoint",
                config_path.display()
            )
            .into());
        }
    }
    validate_config_model_type(&config, &config_path)?;
    match config.get("model_type").and_then(serde_json::Value::as_str) {
        Some("bloom") => {
            return Err(format!(
                "{}: merge does not support BLOOM checkpoints: their tensor names \
                 (transformer.h.N.self_attention.query_key_value.*) differ from the model's \
                 internal names (model.layers.N.self_attn.*)",
                config_path.display()
            )
            .into());
        }
        Some("gpt_neo") => {
            return Err(format!(
                "{}: merge does not support GPT-Neo checkpoints: their tensor names \
                 (transformer.h.N.attn.attention.*) differ from the model's internal names \
                 (model.layers.N.self_attn.*)",
                config_path.display()
            )
            .into());
        }
        Some("gpt_neox") => {
            return Err(format!(
                "{}: merge does not support GPT-NeoX checkpoints: their tensor names \
                 (gpt_neox.layers.N.attention.query_key_value.*) differ from the model's internal \
                 names (model.layers.N.self_attn.*)",
                config_path.display()
            )
            .into());
        }
        Some("opt") => {
            return Err(format!(
                "{}: merge does not support OPT checkpoints: their tensor names \
                 (model.decoder.layers.N.*) differ from the model's internal names \
                 (model.layers.N.*)",
                config_path.display()
            )
            .into());
        }
        Some("starcoder2") => {
            return Err(format!(
                "{}: merge does not support StarCoder2 checkpoints (starcoder2): \
                 their plain two-matrix MLP (mlp.c_fc, mlp.c_proj) and optional biases are not \
                 supported",
                config_path.display()
            )
            .into());
        }
        _ => {}
    }

    let mut weights = WeightsContext::new();
    weights.load_model_dir(model_dir)?;
    // A PiSSA adapter was trained on residual weights; they replace the
    // checkpoint's weights of the modules it adapts.
    crate::pissa::overlay_residual(&mut weights, adapter)?;
    let mut base_names: Vec<&str> = weights.tensor_names().collect();
    base_names.sort_unstable();
    if let Some(name) = base_names.iter().find(|n| n.ends_with(".scales")) {
        return Err(format!(
            "the base is pre-quantized ({name} found); merge needs an F32, F16 or BF16 checkpoint"
        )
        .into());
    }
    // Minimal unit-test stubs (such as `{}`) only merge whole weights; any real
    // config parses as `Lfm2Config` and supplies fused slice bounds, while
    // fused projections surface the config load error.
    let fused = ModelLoader::config_from_bytes(&config_path, config_text.as_bytes())
        .map(|parsed| FusedSizes::from_config(&parsed))
        .map_err(|err| err.to_string());
    let mut adapters =
        adapters_by_target(adapter, &weights, fused.as_ref().map_err(String::as_str))?;

    let mut entries = Vec::with_capacity(base_names.len() + 1);
    for name in base_names {
        let meta = weights.get_tensor_metadata(name)?;
        entries.push(Entry {
            name: name.to_string(),
            source: name.to_string(),
            dtype: meta.dtype,
            shape: meta.shape,
            low_ranks: adapters
                .remove(name)
                .map(|(_, low_ranks)| low_ranks)
                .unwrap_or_default(),
        });
    }
    // What is left is an lm_head tied to the embeddings.
    let untie = !adapters.is_empty();
    for (name, (source, low_ranks)) in adapters {
        let meta = weights.get_tensor_metadata(&source)?;
        entries.push(Entry {
            name,
            source,
            dtype: meta.dtype,
            shape: meta.shape,
            low_ranks,
        });
    }
    // Widest dtype first, as the safetensors crate orders tensors, so every
    // tensor starts at a multiple of its element size.
    entries.sort_by(|x, y| y.dtype.cmp(&x.dtype).then_with(|| x.name.cmp(&y.name)));
    let header = safetensors_header(
        entries
            .iter()
            .map(|e| (e.name.as_str(), e.dtype, e.shape.as_slice())),
    )?;

    // I/O errors keep their type, so callers can tell them from bad input.
    let created_dir = !out_dir.exists();
    std::fs::create_dir_all(out_dir).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!("cannot create {}: {e}", out_dir.display()),
        )
    })?;
    let path = out_dir.join(MERGED_WEIGHTS_FILE);
    if let Err(err) = write_through_temp_file_checked(&path, |file| {
        write_weights(file, &header, &entries, &weights)
    }) {
        if created_dir {
            if let Err(remove_err) = std::fs::remove_dir(out_dir) {
                log::warn!("cannot remove {}: {remove_err}", out_dir.display());
            }
        }
        return Err(err);
    }

    let base_has_template = base_dir_has_chat_template(model_dir);
    let bos_info = if base_has_template {
        None
    } else {
        base_tokenizer_bos(model_dir)
    };
    let prepend_bos = bos_info.is_some();
    let override_jinja =
        resolve_training_chat_template(Some(adapter), base_has_template, prepend_bos);

    for name in COPIED_FILES {
        let from = model_dir.join(name);
        if name == "config.json" && untie {
            config["tie_word_embeddings"] = serde_json::Value::Bool(false);
            std::fs::write(out_dir.join(name), serde_json::to_string_pretty(&config)?)?;
        } else if let Some(jinja) = override_jinja.filter(|_| name == "tokenizer_config.json") {
            let mut tok_cfg = if from.is_file() {
                let text = std::fs::read_to_string(&from)
                    .map_err(|e| format!("cannot read {}: {e}", from.display()))?;
                serde_json::from_str::<serde_json::Value>(&text)
                    .map_err(|e| format!("{}: {e}", from.display()))?
            } else {
                serde_json::json!({})
            };
            let Some(obj) = tok_cfg.as_object_mut() else {
                return Err(format!("{}: expected a JSON object", from.display()).into());
            };
            obj.insert(
                "chat_template".to_string(),
                serde_json::Value::String(jinja.to_string()),
            );
            if obj.get("bos_token").is_none_or(serde_json::Value::is_null) {
                if let Some((_, bos_str)) = &bos_info {
                    obj.insert(
                        "bos_token".to_string(),
                        serde_json::Value::String(bos_str.clone()),
                    );
                }
            }
            std::fs::write(out_dir.join(name), serde_json::to_string_pretty(&tok_cfg)?)?;
        } else if name == "chat_template.jinja" && override_jinja.is_some() {
            continue;
        } else if from.is_file() {
            std::fs::copy(&from, out_dir.join(name))?;
        }
    }

    let merged = entries.iter().filter(|e| !e.low_ranks.is_empty()).count();
    Ok(MergeReport {
        weights: path,
        merged,
        copied: entries.len() - merged,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A context holding the U8 tensor `a` (`[4]`, bytes 1 to 4), the file it
    /// maps, and the entry that writes it; the caller drops the context, then
    /// removes the file.
    fn weights_with_tensor_a(file_name: &str) -> (WeightsContext, PathBuf, Vec<Entry<'static>>) {
        let path = std::env::temp_dir().join(format!("{}-{file_name}", std::process::id()));
        let mut header = br#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#.to_vec();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&[1, 2, 3, 4]);
        std::fs::write(&path, file).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_file(&path).unwrap();
        let entries = vec![Entry {
            name: "a".to_string(),
            source: "a".to_string(),
            dtype: Dtype::U8,
            shape: vec![4],
            low_ranks: Vec::new(),
        }];
        (weights, path, entries)
    }

    /// Accepts `room` bytes, then fails like a full disk.
    struct FullAfter {
        room: usize,
    }

    impl Write for FullAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.room == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "disk full",
                ));
            }
            let n = buf.len().min(self.room);
            self.room -= n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn write_weights_writes_the_length_the_header_and_the_tensor_bytes() {
        let (weights, path, entries) = weights_with_tensor_a("write-ok.safetensors");
        let mut out = Vec::new();
        write_weights(&mut out, b"12345678", &entries, &weights).unwrap();
        let mut expected = 8u64.to_le_bytes().to_vec();
        expected.extend_from_slice(b"12345678");
        expected.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(out, expected);
        drop(weights);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn write_weights_returns_the_writers_error_in_the_middle_of_a_tensor() {
        let (weights, path, entries) = weights_with_tensor_a("write-full.safetensors");
        // 8 bytes of length and 8 of header leave room for 2 of the 4 tensor bytes.
        let mut out = FullAfter { room: 18 };
        let err = write_weights(&mut out, b"12345678", &entries, &weights).unwrap_err();
        assert!(
            matches!(
                &err,
                WriteError::Io(io)
                    if io.kind() == std::io::ErrorKind::StorageFull
                        && io.to_string() == "disk full"
            ),
            "expected StorageFull disk full, got {err:?}"
        );
        drop(weights);
        std::fs::remove_file(path).unwrap();
    }

    /// `W` is `[2, 3]`, `A` `[3, 2]`, `B` `[2, 2]`, scale 0.5. By hand,
    /// `A B` is `[[1, 2], [3, 4], [4, 6]]`, so
    /// `W' = W + 0.5 * (A B)^T = [[1.5, 3.5, 5], [5, 7, 9]]`.
    fn merged(float: Float) -> Vec<f32> {
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let a = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let b = [1.0, 2.0, 3.0, 4.0];
        let low_rank = LowRank {
            a_t: transpose(&a, 3, 2),
            b: &b,
            in_dim: 3,
            out_dim: 2,
            scale: 0.5,
            float,
            first: 0,
            whole: true,
            conv1d: false,
        };
        let mut base = Vec::new();
        float.encode(&w, &mut base);
        let mut out = Vec::new();
        write_merged("test.weight", &[low_rank], float, 3, &base, &mut out).unwrap();
        assert_eq!(out.len(), base.len(), "the dtype is kept");
        let mut values = vec![0.0; 6];
        float.decode(&out, &mut values);
        values
    }

    #[test]
    fn adds_the_scaled_transposed_product_in_f32_f16_and_bf16() {
        let expected = vec![1.5, 3.5, 5.0, 5.0, 7.0, 9.0];
        assert_eq!(merged(Float::F32), expected);
        assert_eq!(merged(Float::F16), expected);
        assert_eq!(merged(Float::Bf16), expected);
    }

    /// An adapter of rank 1 and scale 1: `B[o] * A[i]` at output `o`, input `i`.
    fn rank1<'a>(a: &[f32], b: &'a [f32], first: usize, conv1d: bool) -> LowRank<'a> {
        LowRank {
            a_t: a.to_vec(),
            b,
            in_dim: a.len(),
            out_dim: b.len(),
            scale: 1.0,
            float: Float::F32,
            first,
            whole: false,
            conv1d,
        }
    }

    fn merged_f32(base: &[f32], cols: usize, adapters: &[LowRank<'_>]) -> Vec<f32> {
        let mut bytes = Vec::new();
        Float::F32.encode(base, &mut bytes);
        let mut out = Vec::new();
        write_merged("test.weight", adapters, Float::F32, cols, &bytes, &mut out).unwrap();
        let mut values = vec![0.0; base.len()];
        Float::F32.decode(&out, &mut values);
        values
    }

    #[test]
    fn adapters_change_their_own_rows_of_a_fused_weight() {
        // `[query, key, value]` with 2, 1 and 1 outputs of 2 inputs.
        let (q, v) = ([1.0, 2.0], [5.0]);
        let adapters = [
            rank1(&[1.0, 10.0], &q, 0, false),
            rank1(&[2.0, 3.0], &v, 3, false),
        ];
        assert_eq!(
            merged_f32(&[0.5; 8], 2, &adapters),
            [1.5, 10.5, 2.5, 20.5, 0.5, 0.5, 10.5, 15.5]
        );
    }

    #[test]
    fn adapters_change_their_own_columns_of_a_conv1d_weight() {
        // The same weight and adapters stored `[in, out]`, as GPT-2 does.
        let (q, v) = ([1.0, 2.0], [5.0]);
        let adapters = [
            rank1(&[1.0, 10.0], &q, 0, true),
            rank1(&[2.0, 3.0], &v, 3, true),
        ];
        assert_eq!(
            merged_f32(&[0.5; 8], 4, &adapters),
            [1.5, 2.5, 0.5, 10.5, 10.5, 20.5, 0.5, 15.5]
        );
    }

    #[test]
    fn a_part_of_a_fused_weight_starts_behind_the_parts_before_it() {
        // 6 query outputs, 2 key and 2 value; intermediate size 4.
        let fused = FusedSizes {
            qkv: Some((6, 2)),
            intermediate: Some(4),
        };
        assert_eq!(Part::Qkv(0).first(6, 10, &fused), Some(0));
        assert_eq!(Part::Qkv(1).first(2, 10, &fused), Some(6));
        assert_eq!(Part::Qkv(2).first(2, 10, &fused), Some(8));
        assert_eq!(Part::GateUp(0).first(4, 8, &fused), Some(0));
        assert_eq!(Part::GateUp(1).first(4, 8, &fused), Some(4));
        assert_eq!(Part::Whole.first(10, 10, &fused), Some(0));
        // Adapter sizes that disagree with the base config are refused even when
        // arithmetic on the adapter size alone would fit inside `total`.
        assert_eq!(Part::Qkv(0).first(4, 10, &fused), None);
        assert_eq!(Part::Qkv(0).first(7, 10, &fused), None);
        assert_eq!(Part::Qkv(1).first(3, 10, &fused), None);
        assert_eq!(Part::Qkv(1).first(5, 10, &fused), None);
        assert_eq!(Part::Qkv(2).first(3, 10, &fused), None);
        assert_eq!(Part::Qkv(2).first(5, 10, &fused), None);
        assert_eq!(Part::GateUp(1).first(3, 8, &fused), None);
        assert_eq!(Part::Whole.first(9, 10, &fused), None);
        // Base tensor total disagreeing with config is also refused.
        assert_eq!(Part::Qkv(0).first(6, 12, &fused), None);
        assert_eq!(Part::GateUp(0).first(4, 10, &fused), None);
        // Concrete regression case: Llama-3.2-3B adapter (kv_out=1024) against
        // Phi-3-mini-4k base config (q_out=3072, kv_out=3072, total=9216).
        let phi3_mini = FusedSizes {
            qkv: Some((3072, 3072)),
            intermediate: Some(8192),
        };
        assert_eq!(Part::Qkv(0).first(3072, 9216, &phi3_mini), Some(0));
        assert_eq!(Part::Qkv(1).first(3072, 9216, &phi3_mini), Some(3072));
        assert_eq!(Part::Qkv(2).first(3072, 9216, &phi3_mini), Some(6144));
        assert_eq!(Part::Qkv(1).first(1024, 9216, &phi3_mini), None);
        assert_eq!(Part::Qkv(2).first(1024, 9216, &phi3_mini), None);
        // Missing config dimensions refuse fused projections but still allow Whole.
        let empty = FusedSizes::default();
        assert_eq!(Part::Whole.first(10, 10, &empty), Some(0));
        assert_eq!(Part::Qkv(0).first(6, 10, &empty), None);
        assert_eq!(Part::GateUp(0).first(4, 8, &empty), None);
    }

    #[test]
    fn merge_refuses_llama3_3b_adapter_on_phi3_mini_4k_fused_qkv() {
        // Phi-3-mini-4k has hidden_size=3072, 32 Q heads and 32 KV heads
        // (qkv_proj [9216, 3072]); Llama-3.2-3B has the same hidden_size=3072
        // but 8 KV heads of dim 128 (k_proj and v_proj [1024, 3072]).
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_llama3_on_phi3_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = serde_json::json!({
            "model_type": "phi3",
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "num_hidden_layers": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "vocab_size": 32064,
            "max_position_embeddings": 4096
        });
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

        // Sparse safetensors file holding one [9216, 3072] F16 fused qkv_proj.
        let shape = [9216usize, 3072];
        let header = safetensors_header([(
            "model.layers.0.self_attn.qkv_proj.weight",
            Dtype::F16,
            shape.as_slice(),
        )])
        .unwrap();
        let data_bytes = (9216usize * 3072 * 2) as u64;
        let weights_path = dir.join("model.safetensors");
        let mut f = File::create(&weights_path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header).unwrap();
        f.set_len(8 + header.len() as u64 + data_bytes).unwrap();
        drop(f);

        let make_adapter = |module: &str, in_dim: usize, out_dim: usize| LoraCheckpoint {
            tensors: HashMap::from([
                (
                    format!("{module}.lora_A.weight"),
                    (vec![in_dim, 2], vec![0.0; in_dim * 2]),
                ),
                (
                    format!("{module}.lora_B.weight"),
                    (vec![2, out_dim], vec![0.0; 2 * out_dim]),
                ),
            ]),
            metadata: Some(crate::checkpoint::LoraMetadata {
                rank: 2,
                alpha: 4.0,
                target_modules: vec![module.to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };

        let out = dir.join("merged");
        for module in [
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
        ] {
            let wrong = make_adapter(module, 3072, 1024);
            let err = merge_adapter(&dir, &wrong, &out).unwrap_err().to_string();
            assert!(
                err.contains("does not match") && err.contains("config.json"),
                "{module}: {err}"
            );
            assert!(!out.exists(), "{module}: nothing written on refusal");
        }
        // Wrong Q width with the same input size (e.g., 2048 instead of 3072)
        // must also be refused.
        let wrong_q = make_adapter("model.layers.0.self_attn.q_proj", 3072, 2048);
        let err = merge_adapter(&dir, &wrong_q, &out).unwrap_err().to_string();
        assert!(err.contains("does not match"), "q_proj: {err}");
        assert!(!out.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn f16_rounds_the_f32_sum_to_nearest() {
        // 1 + 2^-11 lies halfway between the f16 neighbours 1 and 1 + 2^-10;
        // round to nearest even gives 1. 1 + 0.75 * 2^-10 rounds up.
        let w = [1.0f32];
        let mut base = Vec::new();
        Float::F16.encode(&w, &mut base);
        for (delta, expected) in [
            (2f32.powi(-11), 1.0),
            (0.75 * 2f32.powi(-10), 1.0 + 2f32.powi(-10)),
        ] {
            let b = [delta];
            let low_rank = LowRank {
                a_t: vec![1.0],
                b: &b,
                in_dim: 1,
                out_dim: 1,
                scale: 1.0,
                float: Float::F16,
                first: 0,
                whole: true,
                conv1d: false,
            };
            let mut out = Vec::new();
            write_merged("test.weight", &[low_rank], Float::F16, 1, &base, &mut out).unwrap();
            let mut value = [0.0];
            Float::F16.decode(&out, &mut value);
            assert_eq!(value[0], expected, "delta {delta}");
        }
    }

    #[test]
    fn batched_encode_and_decode_match_scalar_across_strip_and_unaligned_slices() {
        let values: Vec<f32> = (0..2_503)
            .map(|i| ((i as f32) * 0.0137 - 17.5).sin() * 12.25)
            .collect();
        for float in [Float::F32, Float::F16, Float::Bf16] {
            let mut got_bytes = Vec::new();
            float.encode(&values, &mut got_bytes);
            let want_bytes: Vec<u8> = match float {
                Float::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                Float::F16 => values
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                    .collect(),
                Float::Bf16 => values
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                    .collect(),
            };
            assert_eq!(got_bytes, want_bytes, "encode {float:?}");

            // Aligned decode.
            let mut decoded = vec![0.0f32; values.len()];
            float.decode(&got_bytes, &mut decoded);
            // Unaligned decode (1-byte shifted slice).
            let mut shifted = Vec::with_capacity(got_bytes.len() + 1);
            shifted.push(0xAA);
            shifted.extend_from_slice(&got_bytes);
            let mut decoded_unaligned = vec![0.0f32; values.len()];
            float.decode(&shifted[1..], &mut decoded_unaligned);
            assert_eq!(decoded, decoded_unaligned, "unaligned decode {float:?}");

            let want_vals: Vec<f32> = match float {
                Float::F32 => values.clone(),
                Float::F16 => values
                    .iter()
                    .map(|v| half::f16::from_f32(*v).to_f32())
                    .collect(),
                Float::Bf16 => values
                    .iter()
                    .map(|v| half::bf16::from_f32(*v).to_f32())
                    .collect(),
            };
            assert_eq!(decoded, want_vals, "decode {float:?}");
        }
    }

    #[test]
    fn concurrent_write_through_temp_file_calls_do_not_share_temp_file() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_tmp_overlap_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("model.gguf");

        // Start a second write inside the first write's callback and abort it mid-way.
        write_through_temp_file(&out, |outer| {
            outer.write_all(b"FIRST-HALF-")?;
            outer.flush()?;
            let inner_err = write_through_temp_file(&out, |inner| {
                inner.write_all(b"CORRUPT")?;
                inner.flush()?;
                Err(std::io::Error::other("simulated interrupt"))
            });
            assert!(inner_err.is_err());
            outer.write_all(b"SECOND-HALF")?;
            Ok(())
        })
        .unwrap();

        assert_eq!(
            std::fs::read(&out).unwrap(),
            b"FIRST-HALF-SECOND-HALF",
            "aborted overlapping writer must not truncate or remove the first writer's temp file"
        );
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("model.gguf")]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn temp_files_of_reports_a_temporary_file_and_nothing_else() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_merge_tmp_list_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("model.gguf");
        std::fs::write(&out, b"done").unwrap();
        assert_eq!(temp_files_of(&out), Vec::<PathBuf>::new());

        let left = dir.join("model.gguf.tmp.1.0");
        std::fs::write(&left, b"half").unwrap();
        assert_eq!(temp_files_of(&out), vec![left]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_f16_overflow_and_non_finite_values() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_f16_overflow_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        let write_f16 = |values: &[f32]| {
            let mut bytes = Vec::new();
            Float::F16.encode(values, &mut bytes);
            let view =
                safetensors::tensor::TensorView::new(Dtype::F16, vec![2, 2], &bytes).unwrap();
            let file = safetensors::tensor::serialize(
                [("model.layers.0.self_attn.q_proj.weight", view)],
                &None,
            )
            .unwrap();
            std::fs::write(dir.join("model.safetensors"), file).unwrap();
        };

        let make_adapter = |b0: f32| LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![2, 1], vec![1.0, 0.0]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 2], vec![b0, 0.0]),
                ),
            ]),
            metadata: Some(crate::checkpoint::LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };

        let out = dir.join("merged");
        // Post-adapter overflow: 60000 + 10000 = 70000 > f16 max (65504).
        write_f16(&[60_000.0, 0.0, 0.0, 0.0]);
        let err = merge_adapter(&dir, &make_adapter(10_000.0), &out)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.self_attn.q_proj.weight") && err.contains("f16 range"),
            "{err}"
        );
        assert!(!out.exists(), "must not leave output directory on overflow");

        // Source NaN in f16 weight.
        write_f16(&[f32::NAN, 0.0, 0.0, 0.0]);
        let err = merge_adapter(&dir, &make_adapter(0.0), &out)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.self_attn.q_proj.weight") && err.contains("non-finite"),
            "{err}"
        );
        assert!(!out.exists());

        // Source infinity in f16 weight.
        write_f16(&[f32::INFINITY, 0.0, 0.0, 0.0]);
        let err = merge_adapter(&dir, &make_adapter(0.0), &out)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.self_attn.q_proj.weight") && err.contains("non-finite"),
            "{err}"
        );
        assert!(!out.exists());

        // Unadapted f16 tensor carrying a source NaN is also refused by name.
        let mut q_bytes = Vec::new();
        Float::F16.encode(&[1.0, 0.0, 0.0, 0.0], &mut q_bytes);
        let mut k_bytes = Vec::new();
        Float::F16.encode(&[0.0, f32::NAN, 0.0, 0.0], &mut k_bytes);
        let file = safetensors::tensor::serialize(
            [
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    safetensors::tensor::TensorView::new(Dtype::F16, vec![2, 2], &q_bytes).unwrap(),
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    safetensors::tensor::TensorView::new(Dtype::F16, vec![2, 2], &k_bytes).unwrap(),
                ),
            ],
            &None,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let err = merge_adapter(&dir, &make_adapter(0.0), &out)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.layers.0.self_attn.k_proj.weight") && err.contains("non-finite"),
            "{err}"
        );
        assert!(!out.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_zero_dimension_weights_without_panicking() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_merge_zero_dim_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();

        let empty: [u8; 0] = [];
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![8, 0], &empty).unwrap();
        let file = safetensors::tensor::serialize(
            [("model.layers.0.self_attn.q_proj.weight", view)],
            &None,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();

        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![0, 2], Vec::new()),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![2, 8], vec![0.0; 16]),
                ),
            ]),
            metadata: Some(crate::checkpoint::LoraMetadata {
                rank: 2,
                alpha: 4.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };

        let out = dir.join("merged");
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(
            err.contains("model.layers.0.self_attn.q_proj.weight")
                && err.contains("zero dimension"),
            "{err}"
        );
        assert!(!out.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn null_quantization_config_counts_as_unquantized_while_non_null_is_refused() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_null_quant_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let base = dir.join("base");
        std::fs::create_dir_all(&base).unwrap();

        let weight = [1.0f32, 2.0, 3.0, 4.0];
        let weight_bytes: Vec<u8> = weight.iter().flat_map(|v| v.to_le_bytes()).collect();
        let view =
            safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 2], &weight_bytes).unwrap();
        let data = safetensors::tensor::serialize(
            HashMap::from([("model.layers.0.self_attn.q_proj.weight", view)]),
            &None,
        )
        .unwrap();
        std::fs::write(base.join("model.safetensors"), data).unwrap();

        let adapter = LoraCheckpoint {
            tensors: HashMap::from([
                (
                    "model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                    (vec![2, 1], vec![1.0, 0.0]),
                ),
                (
                    "model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
                    (vec![1, 2], vec![0.5, 0.25]),
                ),
            ]),
            metadata: Some(crate::checkpoint::LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec!["q_proj".to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        };

        // Null quantization_config and quantization must merge cleanly.
        std::fs::write(
            base.join("config.json"),
            r#"{"model_type":"llama","quantization":null,"quantization_config":null}"#,
        )
        .unwrap();
        let out_ok = dir.join("merged-ok");
        let report = merge_adapter(&base, &adapter, &out_ok).unwrap();
        assert_eq!(report.merged, 1);
        assert!(out_ok.join("model.safetensors").is_file());

        // Non-null quantization_config is still refused.
        std::fs::write(
            base.join("config.json"),
            r#"{"model_type":"llama","quantization_config":{"quant_method":"gptq"}}"#,
        )
        .unwrap();
        let out_err = dir.join("merged-err");
        let err = merge_adapter(&base, &adapter, &out_err)
            .unwrap_err()
            .to_string();
        assert!(err.contains("quantization_config"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_opt_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_opt_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "opt",
                "hidden_size": 16,
                "ffn_dim": 32,
                "num_attention_heads": 4,
                "num_hidden_layers": 1,
                "vocab_size": 32
            })
            .to_string(),
        )
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("OPT"), "{err}");
        assert!(err.contains("model.decoder.layers.N.*"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_gpt_neo_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_gpt_neo_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "gpt_neo",
                "hidden_size": 16,
                "intermediate_size": null,
                "num_heads": 4,
                "num_layers": 2,
                "attention_types": [[["global", "local"], 1]],
                "attention_layers": ["global", "local"],
                "window_size": 4,
                "vocab_size": 32
            })
            .to_string(),
        )
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("GPT-Neo"), "{err}");
        assert!(err.contains("transformer.h.N.attn.attention.*"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_gpt_neox_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_gpt_neox_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "gpt_neox",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "vocab_size": 32
            })
            .to_string(),
        )
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("GPT-NeoX"), "{err}");
        assert!(
            err.contains("gpt_neox.layers.N.attention.query_key_value.*"),
            "{err}"
        );
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn rank1_checkpoint(module: &str, in_dim: usize, out_dim: usize) -> LoraCheckpoint {
        LoraCheckpoint {
            tensors: HashMap::from([
                (
                    format!("{module}.lora_A.weight"),
                    (vec![in_dim, 1], vec![0.0; in_dim]),
                ),
                (
                    format!("{module}.lora_B.weight"),
                    (vec![1, out_dim], vec![0.0; out_dim]),
                ),
            ]),
            metadata: Some(crate::checkpoint::LoraMetadata {
                rank: 1,
                alpha: 1.0,
                target_modules: vec![module.to_string()],
                trained_modules: None,
                pissa_base: None,
                chat_template: None,
            }),
        }
    }

    #[test]
    fn merge_copies_gpt2_scalar_masked_bias() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_gpt2_scalar_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"gpt2","n_embd":4,"n_head":2,"n_layer":1,"n_positions":8,"vocab_size":8}"#,
        )
        .unwrap();
        let c_attn = vec![0u8; 4 * 12 * 4];
        let masked_bias = (-1e4f32).to_le_bytes();
        let file = safetensors::tensor::serialize(
            [
                (
                    "h.0.attn.c_attn.weight",
                    safetensors::tensor::TensorView::new(Dtype::F32, vec![4, 12], &c_attn).unwrap(),
                ),
                (
                    "h.0.attn.masked_bias",
                    safetensors::tensor::TensorView::new(Dtype::F32, vec![], &masked_bias).unwrap(),
                ),
            ],
            &None,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();

        let out = dir.join("merged");
        let report = merge_adapter(
            &dir,
            &rank1_checkpoint("model.layers.0.self_attn.q_proj", 4, 4),
            &out,
        )
        .unwrap();
        assert_eq!((report.merged, report.copied), (1, 1));
        let bytes = std::fs::read(out.join(MERGED_WEIGHTS_FILE)).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let scalar = st.tensor("h.0.attn.masked_bias").unwrap();
        assert!(scalar.shape().is_empty() && scalar.data() == masked_bias);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_surfaces_config_error_for_fused_projection() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_merge_cfg_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"phi3","hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"vocab_size":16,"max_position_embeddings":32,"partial_rotary_factor":0.5}"#,
        )
        .unwrap();
        let qkv = vec![0u8; 24 * 8 * 4];
        let file = safetensors::tensor::serialize(
            [(
                "model.layers.0.self_attn.qkv_proj.weight",
                safetensors::tensor::TensorView::new(Dtype::F32, vec![24, 8], &qkv).unwrap(),
            )],
            &None,
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), file).unwrap();

        let out = dir.join("merged");
        let err = merge_adapter(
            &dir,
            &rank1_checkpoint("model.layers.0.self_attn.k_proj", 8, 8),
            &out,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("partial_rotary_factor") && err.contains("phi3"),
            "{err}"
        );
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_bloom_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_bloom_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "bloom",
                "n_embed": 16,
                "n_head": 4,
                "n_layer": 2,
                "vocab_size": 32
            })
            .to_string(),
        )
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("BLOOM"), "{err}");
        assert!(
            err.contains("transformer.h.N.self_attention.query_key_value.*"),
            "{err}"
        );
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_starcoder2_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_starcoder2_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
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
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("StarCoder2"), "{err}");
        assert!(err.contains("starcoder2"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
