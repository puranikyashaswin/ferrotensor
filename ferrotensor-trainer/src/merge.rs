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
use ferrotensor_loader::{ChatTemplate, WeightsContext};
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

/// Returns the Jinja chat template to supply when the base model has no chat
/// template of its own and `adapter` records a built-in template used in
/// training.
///
/// When `base_has_template` is `true`, returns `None` so an existing base
/// template is preserved unchanged.
pub(crate) fn resolve_training_chat_template(
    adapter: Option<&LoraCheckpoint>,
    base_has_template: bool,
) -> Option<&'static str> {
    if base_has_template {
        return None;
    }
    adapter
        .and_then(|a| a.metadata.as_ref())
        .and_then(|m| m.chat_template.as_deref())
        .and_then(ChatTemplate::from_slug)
        .map(ChatTemplate::jinja)
}

fn value_has_chat_template(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(s) => !s.trim().is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            false
        }
    }
}

pub(crate) fn base_dir_has_chat_template(model_dir: &Path) -> bool {
    if let Ok(bytes) = std::fs::read(model_dir.join("chat_template.jinja")) {
        let has_content = match std::str::from_utf8(&bytes) {
            Ok(s) => !s.trim().is_empty(),
            Err(_) => !bytes.is_empty(),
        };
        if has_content {
            return true;
        }
    }
    if let Ok(bytes) = std::fs::read(model_dir.join("chat_template.json")) {
        if !bytes.iter().all(u8::is_ascii_whitespace) {
            let has_template = match serde_json::from_slice::<serde_json::Value>(&bytes) {
                Ok(v) => v
                    .get("chat_template")
                    .map_or_else(|| value_has_chat_template(&v), value_has_chat_template),
                Err(_) => true,
            };
            if has_template {
                return true;
            }
        }
    }
    let cfg_path = model_dir.join("tokenizer_config.json");
    let Ok(text) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|v| v.get("chat_template").map(value_has_chat_template))
        .unwrap_or(false)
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
}

impl LowRank<'_> {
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

    /// Adds row `o` of `scale * (A B)^T` to `row` (`[in]`).
    pub(crate) fn add_to_row(&self, o: usize, row: &mut [f32]) {
        for (r, a_row) in self.a_t.chunks_exact(self.in_dim).enumerate() {
            let coeff = self.scale * self.b[r * self.out_dim + o];
            for (w, a) in row.iter_mut().zip(a_row) {
                *w += coeff * a;
            }
        }
    }

    /// Writes the base weight `bytes` (`[out, in]`) with the adapter added,
    /// one row at a time, computed in f32 and stored in the base's type.
    fn write_merged(&self, bytes: &[u8], out: &mut impl Write) -> std::io::Result<()> {
        let mut row = vec![0.0; self.in_dim];
        let mut encoded = Vec::with_capacity(self.in_dim * self.float.width());
        for (o, base_row) in bytes
            .chunks_exact(self.in_dim * self.float.width())
            .enumerate()
        {
            self.float.decode(base_row, &mut row);
            self.add_to_row(o, &mut row);
            encoded.clear();
            self.float.encode(&row, &mut encoded);
            out.write_all(&encoded)?;
        }
        Ok(())
    }
}

/// A tensor of the output file and where its bytes come from.
struct Entry<'a> {
    name: String,
    /// Base tensor read for it (the embeddings for an untied `lm_head`).
    source: String,
    dtype: Dtype,
    shape: Vec<usize>,
    low_rank: Option<LowRank<'a>>,
}

/// The adapters of `adapter` keyed by the output tensor they change, each
/// with the tensor of `weights` it is added to.
pub(crate) fn adapters_by_target<'a>(
    adapter: &'a LoraCheckpoint,
    weights: &WeightsContext,
) -> Result<HashMap<String, (String, LowRank<'a>)>> {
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
    let mut out = HashMap::new();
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

        // Adapters saved before Llama blocks used Hugging Face names carry
        // the old names; a tied lm_head reads the embeddings.
        let target = [Some(module.to_string()), llama_name_from_legacy(module)]
            .into_iter()
            .flatten()
            .map(|m| format!("{m}.weight"))
            .find_map(|t| {
                weights
                    .get_tensor_info(&t)
                    .map(|m| m.map(|_| t))
                    .transpose()
            })
            .transpose()?
            .unwrap_or_else(|| format!("{module}.weight"));
        let source = if target == "lm_head.weight" && weights.get_tensor_info(&target)?.is_none() {
            "model.embed_tokens.weight".to_string()
        } else {
            target.clone()
        };
        let base = weights
            .get_tensor_info(&source)?
            .ok_or_else(|| format!("{name}: the base model has no tensor {target}"))?;
        if base.shape != [out_dim, in_dim] {
            return Err(format!(
                "{name}: the adapter changes a [{out_dim}, {in_dim}] weight, but {source} is {:?}",
                base.shape
            )
            .into());
        }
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
        };
        if out.insert(target.clone(), (source, low_rank)).is_some() {
            return Err(format!(
                "the adapter has two adapters for {target} (under its old and its new name)"
            )
            .into());
        }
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
) -> std::io::Result<()> {
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header)?;
    for e in entries {
        let mut written = Ok(());
        weights
            .read_bytes(&e.source, |bytes, _| {
                written = match &e.low_rank {
                    Some(low_rank) => low_rank.write_merged(bytes, &mut *out),
                    None => out.write_all(bytes),
                };
            })
            .map_err(std::io::Error::other)?;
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
        Some("falcon") => {
            return Err(format!(
                "{}: merge does not support Falcon checkpoints (falcon): \
                 their fused query_key_value weight and tensor names \
                 (transformer.h.N.self_attention.*) differ from the model's internal names \
                 (model.layers.N.self_attn.*)",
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
        Some("phi") => {
            return Err(format!(
                "{}: merge does not support Phi checkpoints (phi): \
                 their plain two-matrix MLP (mlp.fc1, mlp.fc2), shared LayerNorm and biases are \
                 not supported",
                config_path.display()
            )
            .into());
        }
        Some("stablelm") => {
            return Err(format!(
                "{}: merge does not support StableLM checkpoints (stablelm): \
                 their LayerNorm, partial RoPE, optional QKV biases and parallel residuals are not \
                 supported",
                config_path.display()
            )
            .into());
        }
        Some("olmo2") => {
            return Err(format!(
                "{}: merge does not support OLMo 2 checkpoints (olmo2): \
                 their norms after attention and MLP, full-width q and k norms and optional \
                 attention biases are not supported",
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
    let mut adapters = adapters_by_target(adapter, &weights)?;

    let mut entries = Vec::with_capacity(base_names.len() + 1);
    for name in base_names {
        let meta = weights.get_tensor_metadata(name)?;
        entries.push(Entry {
            name: name.to_string(),
            source: name.to_string(),
            dtype: meta.dtype,
            shape: meta.shape,
            low_rank: adapters.remove(name).map(|(_, low_rank)| low_rank),
        });
    }
    // What is left is an lm_head tied to the embeddings.
    let untie = !adapters.is_empty();
    for (name, (source, low_rank)) in adapters {
        let meta = weights.get_tensor_metadata(&source)?;
        entries.push(Entry {
            name,
            source,
            dtype: meta.dtype,
            shape: meta.shape,
            low_rank: Some(low_rank),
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
    std::fs::create_dir_all(out_dir).map_err(|e| {
        std::io::Error::new(
            e.kind(),
            format!("cannot create {}: {e}", out_dir.display()),
        )
    })?;
    let path = out_dir.join(MERGED_WEIGHTS_FILE);
    write_through_temp_file(&path, |file| {
        write_weights(file, &header, &entries, &weights)
    })?;

    let base_has_template = base_dir_has_chat_template(model_dir);
    let override_jinja = resolve_training_chat_template(Some(adapter), base_has_template);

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
            std::fs::write(out_dir.join(name), serde_json::to_string_pretty(&tok_cfg)?)?;
        } else if matches!(name, "chat_template.jinja" | "chat_template.json")
            && override_jinja.is_some()
        {
            // Omit stale base chat template files when writing the training template.
        } else if from.is_file() {
            std::fs::copy(&from, out_dir.join(name))?;
        }
    }

    let merged = entries.iter().filter(|e| e.low_rank.is_some()).count();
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
            low_rank: None,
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
        assert_eq!(err.kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(err.to_string(), "disk full");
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
        };
        let mut base = Vec::new();
        float.encode(&w, &mut base);
        let mut out = Vec::new();
        low_rank.write_merged(&base, &mut out).unwrap();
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
            };
            let mut out = Vec::new();
            low_rank.write_merged(&base, &mut out).unwrap();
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

    #[test]
    fn merge_refuses_phi_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_phi_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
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
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("Phi"), "{err}");
        assert!(err.contains("phi"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_falcon_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_falcon_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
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
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("Falcon"), "{err}");
        assert!(err.contains("falcon"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_stablelm_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_stablelm_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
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
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("StableLM"), "{err}");
        assert!(err.contains("stablelm"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merge_refuses_olmo2_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_merge_refuse_olmo2_{}",
            std::process::id()
        ));
        let out = dir.join("merged");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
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
        .unwrap();
        let adapter = LoraCheckpoint {
            tensors: HashMap::new(),
            metadata: None,
        };
        let err = merge_adapter(&dir, &adapter, &out).unwrap_err().to_string();
        assert!(err.contains("OLMo 2"), "{err}");
        assert!(err.contains("olmo2"), "{err}");
        assert!(!out.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
