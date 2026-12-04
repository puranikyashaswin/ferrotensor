//! FerroPack: a GGUF file that carries a Ferrotensor tail.
//!
//! [`pack`] writes the same GGUF version 3 file as [`export_gguf`](super::export_gguf),
//! with every tensor start on a 16 KiB boundary (`general.alignment`
//! 16384) and the `ferrotensor.*` keys added, and then, after the end of the
//! GGUF data region, a tail that llama.cpp and Ollama never read: a 64-byte
//! header, a JSON index, and blobs that each start on a 16 KiB boundary. The
//! tail holds an own `f16_kn` copy of every linear weight (the `[in, out]`
//! layout the kernels read today, which is the transpose of the `[out, in]`
//! rows the GGUF part shares with llama.cpp), the optional LoRA adapter, and
//! the tokenizer and config files. [`read_pack_index`] checks a file and
//! returns its index. The layout is described in `notes/format-2026-12-04`.

use super::{
    gguf_header, prepare_export, write_tensor, write_zeros, GgufPrecision, GgufTensor, MetaValue,
    PreparedExport, Result,
};
use crate::checkpoint::LoraCheckpoint;
use crate::merge::{adapters_by_target, write_through_temp_file};
use serde::{Deserialize, Serialize};
use std::io::{Seek, Write};
use std::path::Path;

/// Byte alignment of every tensor, the tail and every blob.
pub const PACK_ALIGNMENT: usize = 16_384;

/// Value of `ferrotensor.format`.
const FORMAT: &str = "ferropack";
/// Value of `ferrotensor.version` and `ferrotensor.min_reader` written now.
const VERSION: u32 = 1;
/// Magic at the start of the tail.
const TAIL_MAGIC: &[u8; 4] = b"FTPK";
/// The `tail_version` field of the tail header.
const TAIL_VERSION: u32 = 1;
/// Size of the tail header, which the index follows.
const TAIL_HEADER_LEN: usize = 64;
/// `hash_alg` 0: no hash is stored, and readers ignore the hash fields.
const HASH_ALG_NONE: u32 = 0;
/// A reader refuses an index bigger than this.
const MAX_INDEX_BYTES: u64 = 16 * 1024 * 1024;
/// A reader refuses an index with more entries than this.
const MAX_ENTRIES: usize = 100_000;
/// Layout codes of the entries a reader of version 1 understands.
const KNOWN_LAYOUTS: [&str; 5] = ["f32", "f16_nk", "f16_nk+rows_llama_pairs", "f16_kn", "raw"];
/// The GGUF tensor that is shared and never copied to the tail.
const EMBEDDING: &str = "token_embd.weight";

/// What [`pack`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackReport {
    /// Tensors in the GGUF part.
    pub gguf_tensors: usize,
    /// Tensors in the tail: own copies and adapter tensors, not the blobs.
    pub tail_tensors: usize,
    /// Bytes from the start of the tail to the end of the file.
    pub tail_bytes: u64,
    /// Bytes of the whole file.
    pub file_bytes: u64,
}

/// One tensor or blob of a FerroPack file, as the index lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexEntry {
    /// The GGUF name for a base tensor, else the name of the blob or adapter tensor.
    pub name: String,
    /// `base`, `lora` or `blob`.
    pub role: String,
    /// `gguf` (an offset inside the data region) or `tail`.
    pub store: String,
    /// Absolute offset from the start of the file.
    pub offset: u64,
    /// Length in bytes, without the padding after it.
    pub bytes: u64,
    /// `f32`, `f16_nk`, `f16_nk+rows_llama_pairs`, `f16_kn` or `raw`.
    pub layout: String,
    /// `f32`, `f16` or `u8`.
    pub dtype: String,
    /// Dimensions in the order the bytes are laid out, outermost first.
    pub shape: Vec<usize>,
    /// The Hugging Face tensor name of a base tensor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_name: Option<String>,
    /// Whether a reader that does not know the layout must refuse the file.
    #[serde(default = "yes")]
    pub required: bool,
    /// Reserved for the content hash; `null` while `hash_alg` is 0.
    #[serde(default)]
    pub hash: Option<String>,
}

fn yes() -> bool {
    true
}

#[derive(Serialize, Deserialize)]
struct IndexFile {
    entries: Vec<IndexEntry>,
}

/// Where the bytes of a tail item come from.
enum TailSource<'a> {
    /// The transposed f16 copy of a linear weight.
    Own(&'a GgufTensor<'a>),
    /// An adapter tensor, as f32.
    Lora(&'a [f32]),
    /// Bytes held in memory.
    Bytes(Vec<u8>),
}

struct TailItem<'a> {
    entry: IndexEntry,
    source: TailSource<'a>,
}

/// The index entry of a tensor of the GGUF part, which starts at `offset`.
fn gguf_entry(tensor: &GgufTensor<'_>, offset: u64) -> IndexEntry {
    let f16 = tensor.target == super::Float::F16;
    let layout = if !f16 {
        "f32"
    } else if tensor.rope_heads.is_some() {
        "f16_nk+rows_llama_pairs"
    } else {
        "f16_nk"
    };
    IndexEntry {
        name: tensor.name.clone(),
        role: "base".into(),
        store: "gguf".into(),
        offset,
        bytes: tensor.byte_len() as u64,
        layout: layout.into(),
        dtype: if f16 { "f16" } else { "f32" }.into(),
        shape: tensor.shape.clone(),
        hf_name: Some(tensor.source.clone()),
        required: true,
        hash: None,
    }
}

/// Whether a linear weight gets an own copy: every 2-D tensor but the
/// embedding, which the kernels read as it is stored.
fn has_own_copy(tensor: &GgufTensor<'_>) -> bool {
    tensor.shape.len() == 2 && tensor.name != EMBEDDING
}

/// A blob entry, with the bytes it holds.
fn blob(role: &str, name: &str, bytes: Vec<u8>) -> TailItem<'static> {
    TailItem {
        entry: IndexEntry {
            name: name.into(),
            role: role.into(),
            store: "tail".into(),
            offset: 0,
            bytes: bytes.len() as u64,
            layout: "raw".into(),
            dtype: "u8".into(),
            shape: vec![bytes.len()],
            hf_name: None,
            required: false,
            hash: None,
        },
        source: TailSource::Bytes(bytes),
    }
}

/// The index as JSON for the tail items placed from `first_blob` on, each
/// start rounded up to the alignment, and the offset each item got.
fn build_index(
    gguf_entries: &[IndexEntry],
    items: &mut [TailItem<'_>],
    first_blob: u64,
) -> Result<Vec<u8>> {
    let mut at = first_blob;
    for item in items.iter_mut() {
        at = at.next_multiple_of(PACK_ALIGNMENT as u64);
        item.entry.offset = at;
        at += item.entry.bytes;
    }
    let entries = gguf_entries
        .iter()
        .chain(items.iter().map(|i| &i.entry))
        .cloned()
        .collect();
    Ok(serde_json::to_vec(&IndexFile { entries })?)
}

/// Writes the own copy of a linear weight: the transpose of the `[out, in]`
/// rows `bytes` as f16, in `[in, out]` order, with the rounding the loader
/// applies when it uploads the weight (`half::f16::from_f32`).
fn write_own(tensor: &GgufTensor<'_>, bytes: &[u8], out: &mut impl Write) -> std::io::Result<()> {
    let (n, k) = (tensor.shape[0], tensor.shape[1]);
    let mut values = vec![0.0f32; n * k];
    tensor.stored.decode(bytes, &mut values);
    let mut row = Vec::with_capacity(n * 2);
    for col in 0..k {
        row.clear();
        row.extend((0..n).flat_map(|r| half::f16::from_f32(values[r * k + col]).to_le_bytes()));
        out.write_all(&row)?;
    }
    Ok(())
}

/// Fails when an f16 write of `tensor` would turn a finite value into
/// infinity, which a bf16 or f32 checkpoint can hold above 65504.
fn check_f16_range(
    weights: &ferrotensor_loader::WeightsContext,
    tensor: &GgufTensor<'_>,
) -> Result<()> {
    if tensor.target != super::Float::F16 || tensor.stored == super::Float::F16 {
        return Ok(());
    }
    let mut overflow = None;
    weights.read_bytes(&tensor.source, |bytes, _| {
        let mut values = vec![0.0f32; bytes.len() / tensor.stored.width()];
        tensor.stored.decode(bytes, &mut values);
        overflow = values
            .iter()
            .find(|v| v.is_finite() && !half::f16::from_f32(**v).is_finite())
            .copied();
    })?;
    match overflow {
        Some(value) => Err(format!(
            "{} has the value {value}, which is above the f16 range; pack stores f16 weights",
            tensor.source
        )
        .into()),
        None => Ok(()),
    }
}

/// Write the Llama or Qwen2 model in `model_dir` to the new FerroPack file
/// `out`, named `name`: the GGUF part [`export_gguf`](super::export_gguf)
/// writes, 16 KiB aligned, then the tail. With `adapter`, its tensors go in
/// the tail unmerged, so llama.cpp runs the base model.
///
/// # Errors
///
/// Fails, before writing, for every input [`export_gguf`](super::export_gguf) refuses, when
/// `out` exists, when the adapter is a PiSSA adapter, holds base weights or
/// does not match the base, and when a bf16 or f32 weight holds a value above
/// the f16 range. I/O errors while writing are returned as they occur, as
/// `std::io::Error`.
pub fn pack(
    model_dir: &Path,
    name: &str,
    adapter: Option<&LoraCheckpoint>,
    out: &Path,
) -> Result<PackReport> {
    if out.exists() {
        return Err(format!("{} exists; pack writes a new file", out.display()).into());
    }
    let PreparedExport {
        weights,
        tensors,
        mut metadata,
    } = prepare_export(model_dir, name, None, GgufPrecision::F16, PACK_ALIGNMENT)?;
    if let Some(adapter) = adapter {
        if adapter
            .metadata
            .as_ref()
            .is_some_and(|m| m.pissa_base.is_some())
        {
            return Err(
                "the adapter is a PiSSA adapter, which was trained on residual weights \
                        and cannot ride unmerged on the base model"
                    .to_string()
                    .into(),
            );
        }
        // The same checks as a merge: LoRA metadata, no trained base weights,
        // every target present with the shape the adapter expects.
        adapters_by_target(adapter, &weights)?;
    }
    for tensor in &tensors {
        check_f16_range(&weights, tensor)?;
    }
    // Fixed-width placeholders, so the header has its final length before the
    // offsets it carries are known.
    let placeholder = [
        ("ferrotensor.format", MetaValue::Str(FORMAT.into())),
        ("ferrotensor.version", MetaValue::U32(VERSION)),
        ("ferrotensor.min_reader", MetaValue::U32(VERSION)),
        ("ferrotensor.tail.offset", MetaValue::U64(0)),
        ("ferrotensor.tail.size", MetaValue::U64(0)),
        ("ferrotensor.tail.hash", MetaValue::Str("0".repeat(64))),
    ];
    let first_key = metadata.len();
    metadata.extend(placeholder.map(|(key, value)| (key.to_string(), value)));
    let header_len = gguf_header(&metadata, &tensors, PACK_ALIGNMENT).len();

    let data_offset = header_len as u64;
    let mut gguf_entries = Vec::with_capacity(tensors.len());
    let mut data_len = 0u64;
    for tensor in &tensors {
        gguf_entries.push(gguf_entry(tensor, data_offset + data_len));
        data_len += tensor.byte_len().next_multiple_of(PACK_ALIGNMENT) as u64;
    }
    // Each tensor is padded to the alignment, so the data region ends on a
    // boundary and the tail starts right after it, with no gap llama.cpp
    // could trip over.
    let tail_offset = data_offset + data_len;

    let mut items: Vec<TailItem<'_>> = Vec::new();
    for tensor in tensors.iter().filter(|t| has_own_copy(t)) {
        let mut entry = gguf_entry(tensor, 0);
        entry.store = "tail".into();
        entry.layout = "f16_kn".into();
        entry.bytes = (tensor.shape[0] * tensor.shape[1] * 2) as u64;
        entry.shape = vec![tensor.shape[1], tensor.shape[0]];
        entry.required = false;
        items.push(TailItem {
            entry,
            source: TailSource::Own(tensor),
        });
    }
    if let Some(adapter) = adapter {
        let mut names: Vec<&String> = adapter.tensors.keys().collect();
        names.sort_unstable();
        for key in names {
            let (shape, values) = &adapter.tensors[key];
            items.push(TailItem {
                entry: IndexEntry {
                    name: key.clone(),
                    role: "lora".into(),
                    store: "tail".into(),
                    offset: 0,
                    bytes: (values.len() * 4) as u64,
                    layout: "f32".into(),
                    dtype: "f32".into(),
                    shape: shape.clone(),
                    hf_name: None,
                    required: false,
                    hash: None,
                },
                source: TailSource::Lora(values),
            });
        }
    }
    // The adapter's settings are a blob, not a tensor.
    let tail_tensors = items.len();
    if let Some(adapter) = adapter {
        if let Some(meta) = &adapter.metadata {
            let text = serde_json::json!({
                "rank": meta.rank,
                "alpha": meta.alpha,
                "target_modules": meta.target_modules,
            });
            items.push(blob("lora", "lora.json", serde_json::to_vec(&text)?));
        }
    }
    for file in ["tokenizer.json", "config.json", "generation_config.json"] {
        let path = model_dir.join(file);
        if path.is_file() {
            let bytes =
                std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            items.push(blob("blob", file, bytes));
        }
    }

    // The index holds the offsets of the blobs and the blobs start after the
    // index, so the two settle together: the start only moves up, and stops
    // when the index fits before it.
    let align = PACK_ALIGNMENT as u64;
    let mut first_blob = tail_offset + align;
    let index = loop {
        let index = build_index(&gguf_entries, &mut items, first_blob)?;
        let after =
            (tail_offset + TAIL_HEADER_LEN as u64 + index.len() as u64).next_multiple_of(align);
        if after == first_blob {
            break index;
        }
        first_blob = after;
    };
    if index.len() as u64 > MAX_INDEX_BYTES || gguf_entries.len() + items.len() > MAX_ENTRIES {
        return Err("the index is too big for a FerroPack file"
            .to_string()
            .into());
    }
    let file_end = items
        .last()
        .map_or(first_blob, |item| item.entry.offset + item.entry.bytes);
    let tail_size = file_end - tail_offset;

    let patch = |metadata: &mut [(String, MetaValue)]| {
        metadata[first_key + 3].1 = MetaValue::U64(tail_offset);
        metadata[first_key + 4].1 = MetaValue::U64(tail_size);
    };
    patch(&mut metadata);
    let header = gguf_header(&metadata, &tensors, PACK_ALIGNMENT);
    if header.len() != header_len {
        return Err(
            "internal error: the header length changed when the offsets were set"
                .to_string()
                .into(),
        );
    }

    let mut tail_header = Vec::with_capacity(TAIL_HEADER_LEN);
    tail_header.extend(TAIL_MAGIC);
    tail_header.extend(TAIL_VERSION.to_le_bytes());
    tail_header.extend(0u32.to_le_bytes());
    tail_header.extend(HASH_ALG_NONE.to_le_bytes());
    tail_header.extend((TAIL_HEADER_LEN as u64).to_le_bytes());
    tail_header.extend((index.len() as u64).to_le_bytes());
    tail_header.extend(data_offset.to_le_bytes());
    tail_header.extend(data_len.to_le_bytes());
    tail_header.resize(TAIL_HEADER_LEN, 0);

    write_through_temp_file(out, |file| {
        file.write_all(&header)?;
        for tensor in &tensors {
            let mut written = Ok(());
            weights
                .read_bytes(&tensor.source, |bytes, _| {
                    written = write_tensor(tensor, bytes, &mut *file, PACK_ALIGNMENT);
                })
                .map_err(std::io::Error::other)?;
            written?;
        }
        if file.stream_position()? != tail_offset {
            return Err(std::io::Error::other(
                "internal error: the data region does not end where the tail starts",
            ));
        }
        file.write_all(&tail_header)?;
        file.write_all(&index)?;
        let mut at = tail_offset + (TAIL_HEADER_LEN + index.len()) as u64;
        for item in &items {
            write_zeros(&mut *file, (item.entry.offset - at) as usize)?;
            match &item.source {
                TailSource::Own(tensor) => {
                    let mut written = Ok(());
                    weights
                        .read_bytes(&tensor.source, |bytes, _| {
                            written = write_own(tensor, bytes, &mut *file);
                        })
                        .map_err(std::io::Error::other)?;
                    written?;
                }
                TailSource::Lora(values) => {
                    for value in *values {
                        file.write_all(&value.to_le_bytes())?;
                    }
                }
                TailSource::Bytes(bytes) => file.write_all(bytes)?,
            }
            at = item.entry.offset + item.entry.bytes;
        }
        Ok(())
    })?;
    Ok(PackReport {
        gguf_tensors: tensors.len(),
        tail_tensors,
        tail_bytes: tail_size,
        file_bytes: file_end,
    })
}

/// A file [`read_pack_index`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackError(String);

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PackError {}

fn refuse<T>(message: impl Into<String>) -> std::result::Result<T, PackError> {
    Err(PackError(message.into()))
}

/// What [`read_pack_index`] found in a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackIndex {
    /// `general.alignment` of the GGUF part.
    pub alignment: u64,
    /// Where the GGUF data region starts.
    pub data_offset: u64,
    /// Where the tail starts (`ferrotensor.tail.offset`).
    pub tail_offset: u64,
    /// Bytes from the start of the tail to the end of the file.
    pub tail_size: u64,
    /// The entries a reader of this version understands.
    pub entries: Vec<IndexEntry>,
    /// Entries left out because they are not required and have a layout or
    /// store this reader does not know.
    pub skipped: usize,
}

/// A cursor over the bytes of a file that never reads past the end.
struct Bytes<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: u64) -> std::result::Result<&'a [u8], PackError> {
        let end = usize::try_from(n)
            .ok()
            .and_then(|n| self.at.checked_add(n))
            .filter(|end| *end <= self.data.len());
        let Some(end) = end else {
            return refuse(format!(
                "the file ends inside its GGUF header at byte {} ({} bytes)",
                self.at,
                self.data.len()
            ));
        };
        let taken = &self.data[self.at..end];
        self.at = end;
        Ok(taken)
    }

    fn u32(&mut self) -> std::result::Result<u32, PackError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> std::result::Result<u64, PackError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> std::result::Result<String, PackError> {
        let len = self.u64()?;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec()).or_else(|_| refuse("a GGUF string is not UTF-8"))
    }

    /// Skips a metadata value of GGUF type `kind`.
    fn skip(&mut self, kind: u32, depth: u32) -> std::result::Result<(), PackError> {
        let fixed = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                self.string()?;
                return Ok(());
            }
            9 if depth < 2 => {
                let item = self.u32()?;
                let len = self.u64()?;
                if matches!(item, 8 | 9) {
                    for _ in 0..len {
                        self.skip(item, depth + 1)?;
                    }
                    return Ok(());
                }
                self.skip_fixed(item, len)?;
                return Ok(());
            }
            other => return refuse(format!("a GGUF metadata value has the type {other}")),
        };
        self.take(fixed)?;
        Ok(())
    }

    fn skip_fixed(&mut self, kind: u32, count: u64) -> std::result::Result<(), PackError> {
        let width: u64 = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            other => return refuse(format!("a GGUF array has the element type {other}")),
        };
        match width.checked_mul(count) {
            Some(total) => self.take(total).map(|_| ()),
            None => refuse("a GGUF array is longer than the file"),
        }
    }
}

/// The values of the keys the reader looks at.
#[derive(Default)]
struct Keys {
    alignment: Option<u64>,
    format: Option<String>,
    version: Option<u32>,
    min_reader: Option<u32>,
    tail_offset: Option<u64>,
    tail_size: Option<u64>,
}

/// Parses the GGUF header of `bytes` with the rules of llama.cpp b12633
/// (magic, version 3, unique keys, power-of-two alignment) and returns the
/// keys that matter and the offset where the data region starts.
fn read_gguf_header(bytes: &[u8]) -> std::result::Result<(Keys, u64), PackError> {
    let mut cursor = Bytes { data: bytes, at: 0 };
    match cursor.take(4)? {
        b"GGUF" => {}
        b"FUGG" => return refuse(
            "the file starts with FUGG: a big-endian GGUF file; FerroPack is little-endian only",
        ),
        _ => return refuse("the file does not start with the GGUF magic"),
    }
    let version = cursor.u32()?;
    if version != 3 {
        return refuse(format!(
            "GGUF version {version}: only version 3 is supported"
        ));
    }
    let n_tensors = cursor.u64()?;
    let n_keys = cursor.u64()?;
    let mut keys = Keys::default();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..n_keys {
        let key = cursor.string()?;
        let kind = cursor.u32()?;
        if !seen.insert(key.clone()) {
            return refuse(format!("the GGUF key {key} appears twice"));
        }
        let wrong = |expected: &str| refuse(format!("{key} must be a {expected}"));
        match key.as_str() {
            "general.alignment" if kind == 4 => keys.alignment = Some(u64::from(cursor.u32()?)),
            "general.alignment" => return wrong("u32"),
            "ferrotensor.format" if kind == 8 => keys.format = Some(cursor.string()?),
            "ferrotensor.format" => return wrong("string"),
            "ferrotensor.version" if kind == 4 => keys.version = Some(cursor.u32()?),
            "ferrotensor.version" => return wrong("u32"),
            "ferrotensor.min_reader" if kind == 4 => keys.min_reader = Some(cursor.u32()?),
            "ferrotensor.min_reader" => return wrong("u32"),
            "ferrotensor.tail.offset" if kind == 10 => keys.tail_offset = Some(cursor.u64()?),
            "ferrotensor.tail.offset" => return wrong("u64"),
            "ferrotensor.tail.size" if kind == 10 => keys.tail_size = Some(cursor.u64()?),
            "ferrotensor.tail.size" => return wrong("u64"),
            _ => cursor.skip(kind, 0)?,
        }
    }
    let alignment = keys.alignment.unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() {
        return refuse(format!("general.alignment {alignment} is not a power of 2"));
    }
    keys.alignment = Some(alignment);
    for _ in 0..n_tensors {
        cursor.string()?;
        let dims = cursor.u32()?;
        if dims > 4 {
            return refuse(format!("a GGUF tensor has {dims} dimensions"));
        }
        for _ in 0..dims {
            cursor.u64()?;
        }
        cursor.u32()?;
        cursor.u64()?;
    }
    let data = (cursor.at as u64).next_multiple_of(alignment);
    Ok((keys, data))
}

/// Checks the FerroPack file in `bytes` and returns its index.
///
/// The checks: the GGUF header as llama.cpp reads it, the `ferrotensor.*`
/// keys, the tail header, and every offset and length of the index against
/// the size of the file, with no overlap between entries. The hash fields are
/// ignored: `hash_alg` is 0 until a later format step fills them.
///
/// # Errors
///
/// A [`PackError`] naming the first fault: a magic other than `GGUF` (`FUGG`
/// is a big-endian file), a GGUF version other than 3, a truncated file, a
/// tail that disagrees with the keys, an index over 16 MiB, an entry outside
/// its region or overlapping another, or a required entry whose layout this
/// reader does not know.
pub fn read_pack_index(bytes: &[u8]) -> std::result::Result<PackIndex, PackError> {
    let file_len = bytes.len() as u64;
    let (keys, data_offset) = read_gguf_header(bytes)?;
    if keys.format.as_deref() != Some(FORMAT) {
        return refuse("the file is a GGUF file without ferrotensor.format \"ferropack\"");
    }
    let (Some(_), Some(min_reader), Some(tail_offset), Some(tail_size)) = (
        keys.version,
        keys.min_reader,
        keys.tail_offset,
        keys.tail_size,
    ) else {
        return refuse("ferrotensor.version, min_reader, tail.offset or tail.size is missing");
    };
    if min_reader > VERSION {
        return refuse(format!(
            "the file needs a reader of FerroPack version {min_reader}, this one reads version {VERSION}; update ferrotensor"
        ));
    }
    let tail_end = tail_offset.checked_add(tail_size);
    if tail_end != Some(file_len) || tail_offset < data_offset {
        return refuse(format!(
            "the file is truncated or changed: the tail starts at {tail_offset} and is {tail_size} bytes, but the file has {file_len} bytes"
        ));
    }
    let header_start = usize::try_from(tail_offset).or_else(|_| refuse("tail offset too big"))?;
    let mut tail = Bytes {
        data: bytes,
        at: header_start,
    };
    if tail.take(4)? != TAIL_MAGIC {
        return refuse(format!("no FTPK tail header at offset {tail_offset}"));
    }
    let tail_version = tail.u32()?;
    let _flags = tail.u32()?;
    let hash_alg = tail.u32()?;
    let index_offset = tail.u64()?;
    let index_len = tail.u64()?;
    let gguf_data_offset = tail.u64()?;
    let gguf_data_len = tail.u64()?;
    if tail_version > TAIL_VERSION {
        return refuse(format!(
            "tail version {tail_version} is newer than this reader"
        ));
    }
    // A hash_alg other than 0 would need a hash this reader does not have.
    if hash_alg != HASH_ALG_NONE {
        return refuse(format!("hash_alg {hash_alg} is not known to this reader"));
    }
    if gguf_data_offset != data_offset
        || gguf_data_offset.checked_add(gguf_data_len) != Some(tail_offset)
    {
        return refuse("the tail header disagrees with the GGUF header about the data region");
    }
    if index_len > MAX_INDEX_BYTES {
        return refuse(format!(
            "the index is {index_len} bytes, over the limit of {MAX_INDEX_BYTES}"
        ));
    }
    let index_start = tail_offset
        .checked_add(index_offset)
        .filter(|start| start.checked_add(index_len).is_some_and(|e| e <= file_len));
    let Some(index_start) = index_start else {
        return refuse("the index lies past the end of the file");
    };
    let index_end = index_start + index_len;
    let json = &bytes[index_start as usize..index_end as usize];
    let parsed: IndexFile = serde_json::from_slice(json).map_err(|e| {
        PackError(format!(
            "the index is not valid JSON of the expected shape: {e}"
        ))
    })?;
    if parsed.entries.len() > MAX_ENTRIES {
        return refuse(format!("the index has {} entries", parsed.entries.len()));
    }

    let mut entries = Vec::with_capacity(parsed.entries.len());
    let mut skipped = 0;
    for entry in parsed.entries {
        let known = KNOWN_LAYOUTS.contains(&entry.layout.as_str())
            && matches!(entry.store.as_str(), "gguf" | "tail");
        if !known {
            if entry.required {
                return refuse(format!(
                    "index entry {} has the layout {} in the store {}, which this reader does not know; rewrite the file with ferrotensor pack",
                    entry.name, entry.layout, entry.store
                ));
            }
            skipped += 1;
            continue;
        }
        let Some(end) = entry.offset.checked_add(entry.bytes) else {
            return refuse(format!("index entry {} overflows", entry.name));
        };
        if end > file_len {
            return refuse(format!(
                "index entry {} ends at {end}, past the end of the file ({file_len} bytes)",
                entry.name
            ));
        }
        let (low, high) = if entry.store == "gguf" {
            (data_offset, tail_offset)
        } else {
            (index_end, file_len)
        };
        if entry.offset < low || end > high {
            return refuse(format!(
                "index entry {} lies outside the {} region ({low} to {high})",
                entry.name, entry.store
            ));
        }
        entries.push(entry);
    }
    let mut spans: Vec<(&str, u64, u64, &str)> = entries
        .iter()
        .filter(|e| e.bytes > 0)
        .map(|e| {
            (
                e.store.as_str(),
                e.offset,
                e.offset + e.bytes,
                e.name.as_str(),
            )
        })
        .collect();
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[0].0 == pair[1].0 && pair[0].2 > pair[1].1 {
            return refuse(format!(
                "index entries {} and {} overlap",
                pair[0].3, pair[1].3
            ));
        }
    }
    Ok(PackIndex {
        alignment: keys.alignment.unwrap_or(32),
        data_offset,
        tail_offset,
        tail_size,
        entries,
        skipped,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::gguf::tests::{parse, rank2_adapter, tiny_values, write_tiny_model, Parsed};
    use crate::gguf::{export_gguf, GgufPrecision};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// A packed tiny model: its directory, the pack's bytes and the report.
    fn packed(tag: &str, adapter: Option<&LoraCheckpoint>) -> (PathBuf, Vec<u8>, PackReport) {
        let dir = write_tiny_model(tag);
        let out = dir.join("tiny.ft.gguf");
        let report = pack(&dir, "tiny", adapter, &out).unwrap();
        (dir.clone(), std::fs::read(&out).unwrap(), report)
    }

    /// The source tensors, read through the `safetensors` crate: name to
    /// shape and f32 values.
    fn source(dir: &Path) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let file = std::fs::read(dir.join("model.safetensors")).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
        tensors
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                let values = view
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                (name, (view.shape().to_vec(), values))
            })
            .collect()
    }

    /// `values` as little-endian bytes: f16 when `f16`, else f32.
    fn encoded(values: impl Iterator<Item = f32>, f16: bool) -> Vec<u8> {
        values
            .flat_map(|v| {
                if f16 {
                    half::f16::from_f32(v).to_le_bytes().to_vec()
                } else {
                    v.to_le_bytes().to_vec()
                }
            })
            .collect()
    }

    /// The rows llama.cpp wants first, per head of 4 rows: 0 2 1 3.
    fn gguf_row_order(hf_name: &str, rows: usize) -> Vec<usize> {
        if hf_name.ends_with("q_proj.weight") || hf_name.ends_with("k_proj.weight") {
            (0..rows).map(|r| r / 4 * 4 + [0, 2, 1, 3][r % 4]).collect()
        } else {
            (0..rows).collect()
        }
    }

    const ARCH_TENSORS: [&str; 12] = [
        "blk.0.attn_k.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_output.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_v.weight",
        "blk.0.ffn_down.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_up.weight",
        "output.weight",
        "output_norm.weight",
        "token_embd.weight",
    ];

    /// T1: every entry of the pack read back equals the source tensor after
    /// the defined f16 rounding, in the layout the index names.
    #[test]
    fn t1_every_entry_reads_back_as_the_source_bytes() {
        let (dir, bytes, report) = packed("pack_t1", None);
        let index = read_pack_index(&bytes).unwrap();
        // 12 llama.cpp tensors; 7 projections and the output are linears.
        assert_eq!(report.gguf_tensors, 12);
        assert_eq!(report.tail_tensors, 8);
        assert_eq!(report.file_bytes, bytes.len() as u64);
        assert_eq!(report.tail_bytes, bytes.len() as u64 - index.tail_offset);
        assert_eq!((index.alignment, index.skipped), (16_384, 0));
        // 12 shared + 8 own + tokenizer.json + config.json.
        assert_eq!(index.entries.len(), 22);

        let source = source(&dir);
        let (mut shared, mut own, mut blobs) = (0, 0, 0);
        for entry in &index.entries {
            assert_eq!(entry.offset % 16_384, 0, "{} start", entry.name);
            let data = &bytes[entry.offset as usize..(entry.offset + entry.bytes) as usize];
            if entry.role == "blob" {
                assert_eq!(data, std::fs::read(dir.join(&entry.name)).unwrap());
                blobs += 1;
                continue;
            }
            let hf_name = entry.hf_name.as_deref().unwrap();
            let (shape, values) = &source[hf_name];
            let cols = *shape.last().unwrap();
            let rows = values.len() / cols;
            if entry.store == "tail" {
                assert_eq!(entry.layout, "f16_kn");
                assert_eq!(entry.shape, vec![shape[1], shape[0]], "{hf_name}");
                // [in, out]: element (k, n) is source (n, k).
                let expected = encoded(
                    (0..cols)
                        .flat_map(|k| (0..rows).map(move |n| (n, k)))
                        .map(|(n, k)| values[n * cols + k]),
                    true,
                );
                assert_eq!(data, expected, "own copy of {hf_name}");
                own += 1;
            } else {
                let f16 = shape.len() == 2 && !hf_name.ends_with("norm.weight");
                let order = gguf_row_order(hf_name, rows);
                let expected = encoded(
                    order
                        .iter()
                        .flat_map(|&r| values[r * cols..(r + 1) * cols].iter().copied()),
                    f16,
                );
                assert_eq!(data, expected, "shared {hf_name}");
                assert_eq!(entry.shape, *shape);
                shared += 1;
            }
        }
        assert_eq!((shared, own, blobs), (12, 8, 2));

        // Two values worked out by hand from `tiny_values`. down_proj is the
        // fourth tensor: element e is (e + 9) % 41 * 0.25 - 5, so source
        // (n = 1, k = 0), e = 4, is 13 * 0.25 - 5 = -1.75, which sits at
        // position k * 8 + n = 1 of the own [4, 8] copy; f16 of -1.75 is
        // 0xBF00.
        assert_eq!(tiny_values(3, 32)[4], -1.75);
        let own_down = index
            .entries
            .iter()
            .find(|e| e.name == "blk.0.ffn_down.weight" && e.store == "tail")
            .unwrap();
        let at = own_down.offset as usize + 2;
        assert_eq!(u16::from_le_bytes([bytes[at], bytes[at + 1]]), 0xBF00);
        // q_proj is the tenth: source row 2 is GGUF row 1, e = 16 gives
        // (16 + 27) % 41 * 0.25 - 5 = -4.5, f16 0xC480.
        let shared_q = index
            .entries
            .iter()
            .find(|e| e.name == "blk.0.attn_q.weight" && e.store == "gguf")
            .unwrap();
        assert_eq!(shared_q.layout, "f16_nk+rows_llama_pairs");
        let at = shared_q.offset as usize + 8 * 2;
        assert_eq!(u16::from_le_bytes([bytes[at], bytes[at + 1]]), 0xC480);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// T3: the GGUF part of the pack is the export's file with the alignment
    /// key changed, the `ferrotensor.*` keys added and larger padding.
    #[test]
    fn t3_the_gguf_part_equals_the_export_apart_from_keys_and_padding() {
        let (dir, packed_bytes, _) = packed("pack_t3", None);
        let plain = dir.join("plain.gguf");
        export_gguf(&dir, "tiny", None, &plain, GgufPrecision::F16).unwrap();
        let plain_bytes = std::fs::read(&plain).unwrap();
        let (a, b) = (parse(&plain_bytes), parse(&packed_bytes));
        let index = read_pack_index(&packed_bytes).unwrap();
        assert_eq!(b.data_start as u64, index.data_offset);

        // Keys: the export's, with the alignment 16384, then the six new ones.
        let mut expected = a.metadata.clone();
        for (key, value) in &mut expected {
            if key == "general.alignment" {
                *value = MetaValue::U32(16_384);
            }
        }
        assert_eq!(b.metadata[..expected.len()], expected[..]);
        assert_eq!(
            b.metadata[expected.len()..],
            [
                (
                    "ferrotensor.format".to_string(),
                    MetaValue::Str("ferropack".into())
                ),
                ("ferrotensor.version".to_string(), MetaValue::U32(1)),
                ("ferrotensor.min_reader".to_string(), MetaValue::U32(1)),
                (
                    "ferrotensor.tail.offset".to_string(),
                    MetaValue::U64(index.tail_offset)
                ),
                (
                    "ferrotensor.tail.size".to_string(),
                    MetaValue::U64(index.tail_size)
                ),
                (
                    "ferrotensor.tail.hash".to_string(),
                    MetaValue::Str("0".repeat(64))
                ),
            ]
        );

        // Tensors: same names, dims and types; the bytes of each equal, and
        // the padding after each is zeros in both files.
        assert_eq!(a.tensors.len(), b.tensors.len());
        for (ta, tb) in a.tensors.iter().zip(&b.tensors) {
            assert_eq!((&ta.0, &ta.1, ta.2), (&tb.0, &tb.1, tb.2));
            let len = ta.1.iter().product::<u64>() as usize * if ta.2 == 0 { 4 } else { 2 };
            let from_a = a.data_start + ta.3 as usize;
            let from_b = b.data_start + tb.3 as usize;
            assert_eq!(
                plain_bytes[from_a..from_a + len],
                packed_bytes[from_b..from_b + len],
                "{}",
                ta.0
            );
            assert!(plain_bytes[from_a + len..from_a + len.next_multiple_of(32)]
                .iter()
                .all(|&x| x == 0));
            assert!(packed_bytes[from_b + len..from_b + 16_384]
                .iter()
                .all(|&x| x == 0));
            assert_eq!(tb.3 % 16_384, 0);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The rules of Section 3 of the design, each with the llama.cpp b12633
    /// line that sets it, applied to `bytes`. `Parsed` is read by the test
    /// reader of the export tests, not by `read_pack_index`.
    fn check_llama_cpp_rules(bytes: &[u8], arch_tensors: &[&str]) {
        // gguf.cpp:477-482 magic and :515-517 version are asserted in `parse`.
        let Parsed {
            metadata,
            tensors,
            data_start,
        } = parse(bytes);
        // gguf.cpp:576: duplicate keys are refused.
        let mut keys: Vec<&String> = metadata.iter().map(|m| &m.0).collect();
        keys.sort();
        assert!(keys.windows(2).all(|w| w[0] != w[1]), "duplicate key");
        // gguf.cpp:622-633: general.alignment is u32 and a power of 2.
        let alignment = metadata
            .iter()
            .find_map(|(k, v)| match (k.as_str(), v) {
                ("general.alignment", MetaValue::U32(a)) => Some(*a as usize),
                _ => None,
            })
            .unwrap();
        assert!(alignment.is_power_of_two());
        assert_eq!(data_start % alignment, 0);
        // gguf.cpp:664-666 unique names; llama-model-loader.cpp:1487-1497 no
        // tensor beyond the architecture's list.
        let mut names: Vec<&str> = tensors.iter().map(|t| t.0.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, arch_tensors);
        // gguf.cpp:790-818: each offset is the running size padded to the
        // alignment, with no gap and no overlap.
        let mut running = 0usize;
        for (name, dims, ggml_type, offset) in &tensors {
            assert!(dims.len() <= 4, "{name}");
            // Types 0 (f32) and 1 (f16) have block size 1, so ne[0] is
            // always a multiple of it (gguf.cpp:~739-743).
            assert!(*ggml_type <= 1, "{name}");
            assert_eq!(*offset as usize, running, "{name}");
            let size = dims.iter().product::<u64>() as usize * if *ggml_type == 0 { 4 } else { 2 };
            running += size.next_multiple_of(alignment);
        }
        // gguf.cpp:830, :885 and llama-model-loader.h:44-46: the file holds at
        // least the data region; bytes after it are never read.
        assert!(bytes.len() >= data_start + running);
    }

    /// T4: llama.cpp's rules accept the pack, with and without an adapter in
    /// the tail, and the tail is outside the region those rules measure.
    #[test]
    fn t4_a_reader_with_the_llama_cpp_rules_accepts_every_pack() {
        let (dir, bytes, _) = packed("pack_t4", None);
        check_llama_cpp_rules(&bytes, &ARCH_TENSORS);
        let index = read_pack_index(&bytes).unwrap();
        assert!(bytes.len() as u64 > index.tail_offset);

        let adapter = rank2_adapter(&[("model.layers.0.self_attn.q_proj", 8, 8)]);
        let (dir2, with_lora, report) = packed("pack_t4_lora", Some(&adapter));
        check_llama_cpp_rules(&with_lora, &ARCH_TENSORS);
        // 8 own copies, lora_A, lora_B; lora.json is a blob.
        assert_eq!(report.tail_tensors, 10);
        let lora_index = read_pack_index(&with_lora).unwrap();
        assert_eq!(lora_index.entries.len(), 22 + 3);
        let a = lora_index
            .entries
            .iter()
            .find(|e| e.name == "model.layers.0.self_attn.q_proj.lora_A.weight")
            .unwrap();
        assert_eq!(
            (a.role.as_str(), a.layout.as_str(), a.shape.clone()),
            ("lora", "f32", vec![8, 2])
        );
        let values = &adapter.tensors["model.layers.0.self_attn.q_proj.lora_A.weight"].1;
        assert_eq!(
            &with_lora[a.offset as usize..(a.offset + a.bytes) as usize],
            encoded(values.iter().copied(), false)
        );
        // The GGUF data region is the same bytes with and without the tail's adapter.
        let region = |bytes: &[u8], i: &PackIndex| {
            bytes[i.data_offset as usize..i.tail_offset as usize].to_vec()
        };
        assert_eq!(region(&bytes, &index), region(&with_lora, &lora_index));
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(dir2).unwrap();
    }

    /// Rewrites the index of the pack `bytes` with `change`, in the space
    /// before the first blob, and sets the index length in the tail header.
    fn with_index(bytes: &[u8], change: impl FnOnce(&mut Vec<IndexEntry>)) -> Vec<u8> {
        let index = read_pack_index(bytes).unwrap();
        let tail = index.tail_offset as usize;
        let len = u64::from_le_bytes(bytes[tail + 24..tail + 32].try_into().unwrap()) as usize;
        let mut file: IndexFile =
            serde_json::from_slice(&bytes[tail + 64..tail + 64 + len]).unwrap();
        let first_blob = file
            .entries
            .iter()
            .filter(|e| e.store == "tail")
            .map(|e| e.offset)
            .min()
            .unwrap() as usize;
        change(&mut file.entries);
        let json = serde_json::to_vec(&file).unwrap();
        assert!(
            tail + 64 + json.len() <= first_blob,
            "the new index must fit"
        );
        let mut out = bytes.to_vec();
        out[tail + 64..first_blob].fill(0);
        out[tail + 64..tail + 64 + json.len()].copy_from_slice(&json);
        out[tail + 24..tail + 32].copy_from_slice(&(json.len() as u64).to_le_bytes());
        out
    }

    fn refusal(bytes: &[u8]) -> String {
        read_pack_index(bytes).unwrap_err().to_string()
    }

    /// T7: a damaged or hostile file is refused with a message, not a panic.
    #[test]
    fn t7_refusals_name_the_fault() {
        let (dir, bytes, _) = packed("pack_t7", None);
        let index = read_pack_index(&bytes).unwrap();
        let len = bytes.len();

        let message = refusal(&bytes[..len - 1]);
        assert!(message.contains("truncated or changed"), "{message}");
        assert!(
            message.contains(&format!("the file has {} bytes", len - 1)),
            "{message}"
        );
        assert!(refusal(&bytes[..100]).contains("ends inside its GGUF header"));

        let mut fugg = bytes.clone();
        fugg[..4].copy_from_slice(b"FUGG");
        assert!(refusal(&fugg).contains("FUGG"));
        let mut four = bytes.clone();
        four[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            refusal(&four),
            "GGUF version 4: only version 3 is supported"
        );
        let mut not_gguf = bytes.clone();
        not_gguf[..4].copy_from_slice(b"GGUX");
        assert!(refusal(&not_gguf).contains("GGUF magic"));

        // Two tail entries on the same bytes.
        let overlap = with_index(&bytes, |entries| {
            let tail: Vec<usize> = (0..entries.len())
                .filter(|&i| entries[i].store == "tail")
                .collect();
            entries[tail[1]].offset = entries[tail[0]].offset;
        });
        let message = refusal(&overlap);
        assert!(message.contains("overlap"), "{message}");

        // An entry that starts at the end of the file.
        let past = with_index(&bytes, |entries| {
            let last = entries.len() - 1;
            entries[last].offset = len as u64;
        });
        let message = refusal(&past);
        assert!(message.contains("past the end of the file"), "{message}");

        // A tail entry inside the header and index.
        let inside = with_index(&bytes, |entries| {
            let at = entries.iter().position(|e| e.store == "tail").unwrap();
            entries[at].offset = index.tail_offset;
        });
        assert!(refusal(&inside).contains("outside the tail region"));

        // An unknown layout stops the reader when required and is skipped
        // when not.
        let unknown = |required: bool| {
            with_index(&bytes, |entries| {
                let at = entries.iter().position(|e| e.store == "tail").unwrap();
                entries[at].layout = "q4_1_aos".into();
                entries[at].required = required;
            })
        };
        let message = refusal(&unknown(true));
        assert!(message.contains("layout q4_1_aos"), "{message}");
        assert!(
            message.contains("rewrite the file with ferrotensor pack"),
            "{message}"
        );
        let skipped = read_pack_index(&unknown(false)).unwrap();
        assert_eq!((skipped.skipped, skipped.entries.len()), (1, 21));

        // A hash algorithm this reader lacks, and an index over the cap.
        let tail = index.tail_offset as usize;
        let mut hashed = bytes.clone();
        hashed[tail + 12..tail + 16].copy_from_slice(&1u32.to_le_bytes());
        assert!(refusal(&hashed).contains("hash_alg 1"));
        let mut huge = bytes.clone();
        huge[tail + 24..tail + 32].copy_from_slice(&(17u64 << 20).to_le_bytes());
        assert!(refusal(&huge).contains("over the limit"));

        // No panic for any cut of the header, nor for a byte set to 0xFF
        // anywhere in the header and the tail header.
        for cut in 0..4_096 {
            assert!(read_pack_index(&bytes[..cut]).is_err());
        }
        let mut damaged = bytes.clone();
        for at in (0..4_096).chain(tail..tail + 64) {
            let kept = damaged[at];
            damaged[at] = 0xFF;
            let _outcome = read_pack_index(&damaged);
            damaged[at] = kept;
        }
        assert_eq!(read_pack_index(&damaged).unwrap(), index);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pack_refuses_what_it_cannot_write() {
        let dir = write_tiny_model("pack_refusals");
        let out = dir.join("tiny.ft.gguf");
        std::fs::write(&out, b"keep").unwrap();
        let message = pack(&dir, "tiny", None, &out).unwrap_err().to_string();
        assert!(
            message.ends_with("tiny.ft.gguf exists; pack writes a new file"),
            "{message}"
        );
        assert_eq!(std::fs::read(&out).unwrap(), b"keep");
        std::fs::remove_file(&out).unwrap();

        // A PiSSA adapter was trained on other base weights.
        let mut adapter = rank2_adapter(&[("model.layers.0.self_attn.q_proj", 8, 8)]);
        adapter.metadata.as_mut().unwrap().pissa_base = Some(dir.join("residual.safetensors"));
        let message = pack(&dir, "tiny", Some(&adapter), &out)
            .unwrap_err()
            .to_string();
        assert!(message.contains("PiSSA adapter"), "{message}");
        assert!(!out.exists());

        // A value above the f16 range would become infinity in the f16 copy.
        let file = std::fs::read(dir.join("model.safetensors")).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .tensors()
            .into_iter()
            .map(|(n, v)| (n, v.shape().to_vec(), v.data().to_vec()))
            .collect();
        for (name, _, data) in &mut owned {
            if name == "model.layers.0.mlp.up_proj.weight" {
                data[..4].copy_from_slice(&70_000.0f32.to_le_bytes());
            }
        }
        let views = owned.iter().map(|(n, s, d)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), d)
                    .unwrap(),
            )
        });
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors::tensor::serialize(views, &None).unwrap(),
        )
        .unwrap();
        let message = pack(&dir, "tiny", None, &out).unwrap_err().to_string();
        assert_eq!(
            message,
            "model.layers.0.mlp.up_proj.weight has the value 70000, which is above the f16 range; pack stores f16 weights"
        );
        assert!(!out.exists() && !dir.join("tiny.ft.gguf.tmp").exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
