//! Reading a FerroPack file: a GGUF version 3 file with a Ferrotensor tail.
//!
//! [`read_pack_index`] checks the bytes of a file and returns its index.
//! [`PackFile`] maps a file, checks that its entries agree with each other
//! and gives out the tensors and blobs of the tail. The writer is
//! `ferrotensor_trainer::gguf::pack`. The tail starts with a 64-byte header
//! (magic `FTPK`) that the JSON index follows, and every blob of the tail
//! starts on a 16 KiB boundary.

use crate::{Lfm2Config, LoaderError, ModelLoader};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Byte alignment of every tensor, the tail and every blob.
pub const PACK_ALIGNMENT: usize = 16_384;

/// Value of `ferrotensor.format`.
pub const FORMAT: &str = "ferropack";
/// Value of `ferrotensor.version` and `ferrotensor.min_reader` written now.
pub const VERSION: u32 = 1;
/// Magic at the start of the tail.
pub const TAIL_MAGIC: &[u8; 4] = b"FTPK";
/// The `tail_version` field of the tail header.
pub const TAIL_VERSION: u32 = 1;
/// Size of the tail header, which the index follows.
pub const TAIL_HEADER_LEN: usize = 64;
/// `hash_alg` 0: no hash is stored, and readers ignore the hash fields.
pub const HASH_ALG_NONE: u32 = 0;
/// A reader refuses an index bigger than this.
pub const MAX_INDEX_BYTES: u64 = 16 * 1024 * 1024;
/// A reader refuses an index with more entries than this.
pub const MAX_ENTRIES: usize = 100_000;
/// Layout codes of the entries a reader of version 1 understands (the q4 and
/// expert layouts of a Qwen4 pack are in [`crate::q4pack`], the 8-bit layout
/// of its sidecar in [`crate::q8side`]).
pub const KNOWN_LAYOUTS: [&str; 5] = ["f32", "f16_nk", "f16_nk+rows_llama_pairs", "f16_kn", "raw"];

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

/// The JSON object of the index.
#[derive(Serialize, Deserialize)]
pub struct IndexFile {
    /// Every entry, GGUF tensors first.
    pub entries: Vec<IndexEntry>,
}

/// A file [`read_pack_index`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackError(pub(crate) String);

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
    /// `tokenizer.chat_template` from the GGUF header, when present.
    pub chat_template: Option<String>,
    /// `tokenizer.ggml.add_bos_token` from the GGUF header, when present.
    pub add_bos_token: Option<bool>,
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

    fn u8(&mut self) -> std::result::Result<u8, PackError> {
        Ok(self.take(1)?[0])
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
    chat_template: Option<String>,
    add_bos_token: Option<bool>,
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
            "tokenizer.chat_template" if kind == 8 => keys.chat_template = Some(cursor.string()?),
            "tokenizer.ggml.add_bos_token" if kind == 7 => {
                keys.add_bos_token = Some(cursor.u8()? != 0);
            }
            "tokenizer.ggml.add_bos_token" => return wrong("bool"),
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
        return refuse("the file is a GGUF file without ferrotensor.format \"ferropack\"; ferrotensor pack makes a FerroPack file from a model directory");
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
        let known = (KNOWN_LAYOUTS.contains(&entry.layout.as_str())
            || crate::q4pack::is_q4_pack_layout(&entry.layout)
            || entry.layout == crate::q8side::LAYOUT)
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
        chat_template: keys.chat_template,
        add_bos_token: keys.add_bos_token,
    })
}

/// The GGUF tensor that is shared and never copied to the tail.
const EMBEDDING: &str = "token_embd.weight";

/// A byte range of the mapped file.
#[derive(Clone, Copy, Debug)]
struct Span {
    offset: usize,
    len: usize,
}

/// A base tensor of a pack, by its Hugging Face name.
#[derive(Debug)]
struct PackedTensor {
    /// Dimensions as Hugging Face stores them: `[out, in]` for a linear.
    shape: Vec<usize>,
    dtype: safetensors::Dtype,
    /// The tensor in the GGUF region.
    shared: Span,
    /// The own `f16_kn` copy of a linear weight: `[in, out]` f16.
    own: Option<Span>,
}

/// An adapter tensor of the tail.
#[derive(Debug)]
struct LoraTensor {
    name: String,
    shape: Vec<usize>,
    span: Span,
}

/// A FerroPack file mapped into memory, with the entries of its index
/// checked against each other.
///
/// Embedding, norms and biases are read from the GGUF region as they are
/// stored. A linear weight is read from its own `f16_kn` copy in the tail:
/// the `[in, out]` f16 bytes the GPU buffer holds, so loading it is one copy.
#[derive(Debug)]
pub struct PackFile {
    path: PathBuf,
    mmap: Mmap,
    tensors: HashMap<String, PackedTensor>,
    blobs: HashMap<String, Span>,
    lora: Vec<LoraTensor>,
    chat_template: Option<String>,
    add_bos_token: Option<bool>,
}

/// The width in bytes of a stored element and its safetensors type.
fn element(dtype: &str) -> Option<(usize, safetensors::Dtype)> {
    match dtype {
        "f16" => Some((2, safetensors::Dtype::F16)),
        "f32" => Some((4, safetensors::Dtype::F32)),
        _ => None,
    }
}

/// The element count of `shape`, or `None` when it overflows.
fn numel(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d))
}

/// Checks that `entry` holds exactly the bytes its shape and `width` say.
fn check_bytes(entry: &IndexEntry, width: usize) -> Result<Span, PackError> {
    let expected = numel(&entry.shape).and_then(|n| n.checked_mul(width));
    let offset = usize::try_from(entry.offset).ok();
    let len = usize::try_from(entry.bytes).ok();
    match (expected, offset, len) {
        (Some(expected), Some(offset), Some(len)) if expected == len => Ok(Span { offset, len }),
        _ => refuse(format!(
            "index entry {} holds {} bytes but its shape {:?} of {width}-byte values needs another count",
            entry.name, entry.bytes, entry.shape
        )),
    }
}

impl PackFile {
    /// Maps the file at `path` and checks it.
    ///
    /// # Errors
    ///
    /// An I/O error, or [`LoaderError::Pack`] naming the first fault: what
    /// [`read_pack_index`] refuses, and a tensor whose bytes do not match its
    /// shape, a linear weight without an own `f16_kn` copy of the reversed
    /// shape, a name that appears twice, or adapter tensors without
    /// `lora.json`.
    pub fn open(path: &Path) -> Result<Self, LoaderError> {
        let mmap = ModelLoader::load_safetensors(path)?;
        let index =
            read_pack_index(&mmap).map_err(|e| PackError(format!("{}: {e}", path.display())))?;
        let (tensors, blobs, lora) =
            classify(&index.entries).map_err(|e| PackError(format!("{}: {e}", path.display())))?;
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            tensors,
            blobs,
            lora,
            chat_template: index.chat_template,
            add_bos_token: index.add_bos_token,
        })
    }

    /// Whether the first bytes of the file at `path` are the GGUF magic.
    /// A file that cannot be read is not one.
    pub fn looks_like_gguf(path: &Path) -> bool {
        use std::io::Read;
        let mut magic = [0u8; 4];
        File::open(path)
            .and_then(|mut file| file.read_exact(&mut magic))
            .is_ok_and(|()| &magic == b"GGUF")
    }

    /// The path the pack was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn slice(&self, span: Span) -> Result<&[u8], LoaderError> {
        span.offset
            .checked_add(span.len)
            .and_then(|end| self.mmap.get(span.offset..end))
            .ok_or_else(|| {
                LoaderError::Pack(PackError("an entry lies outside the file".to_string()))
            })
    }

    /// The bytes of the blob `name` of the tail (`config.json`,
    /// `tokenizer.json`, `tokenizer_config.json`, `lora.json`), or `None`.
    ///
    /// # Errors
    ///
    /// If the blob lies outside the file, which `open` has ruled out.
    pub fn blob(&self, name: &str) -> Result<Option<&[u8]>, LoaderError> {
        self.blobs
            .get(name)
            .map(|span| self.slice(*span))
            .transpose()
    }

    /// The `tokenizer.chat_template` metadata stored in the GGUF header, if any.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// The `tokenizer.ggml.add_bos_token` metadata stored in the GGUF header, if any.
    pub fn add_bos_token(&self) -> Option<bool> {
        self.add_bos_token
    }

    /// Whether the tail holds an adapter.
    pub fn has_lora(&self) -> bool {
        !self.lora.is_empty()
    }

    /// The adapter tensors of the tail as `(name, shape, values)`, sorted by
    /// name.
    ///
    /// # Errors
    ///
    /// If a tensor lies outside the file, which `open` has ruled out.
    #[allow(clippy::type_complexity)]
    pub fn lora_tensors(&self) -> Result<Vec<(String, Vec<usize>, Vec<f32>)>, LoaderError> {
        self.lora
            .iter()
            .map(|t| {
                let values = self
                    .slice(t.span)?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok((t.name.clone(), t.shape.clone(), values))
            })
            .collect()
    }

    /// The Hugging Face names of the base tensors, in no particular order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Shape (as Hugging Face stores it) and dtype of the base tensor `name`.
    pub(crate) fn info(&self, name: &str) -> Option<(&[usize], safetensors::Dtype)> {
        self.tensors
            .get(name)
            .map(|t| (t.shape.as_slice(), t.dtype))
    }

    /// Whether `name` is a linear weight, which has an own copy.
    pub(crate) fn is_linear(&self, name: &str) -> bool {
        self.tensors.get(name).is_some_and(|t| t.own.is_some())
    }

    /// Calls `callback` with the bytes and shape of a tensor kept in the GGUF
    /// region, then releases its pages. Not for a linear weight, whose bytes
    /// there are in the order llama.cpp reads.
    pub(crate) fn read_shared<F>(&self, name: &str, callback: F) -> Result<(), LoaderError>
    where
        F: FnOnce(&[u8], &[usize]),
    {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))?;
        if tensor.own.is_some() {
            return Err(LoaderError::Pack(PackError(format!(
                "{name} is a linear weight: a pack keeps it as f16 [in, out], read it with read_packed_linear"
            ))));
        }
        let bytes = self.slice(tensor.shared)?;
        callback(bytes, &tensor.shape);
        self.release(name, bytes)
    }

    /// Calls `callback` with the own `f16_kn` bytes of the linear weight
    /// `name` and its shape `[in, out]`, then releases their pages. Returns
    /// `false`, without calling it, when the pack has no such weight.
    pub(crate) fn read_linear<F>(&self, name: &str, callback: F) -> Result<bool, LoaderError>
    where
        F: FnOnce(&[u8], &[usize]),
    {
        let Some((tensor, own)) = self
            .tensors
            .get(name)
            .and_then(|t| t.own.map(|own| (t, own)))
        else {
            return Ok(false);
        };
        let bytes = self.slice(own)?;
        let shape = [tensor.shape[1], tensor.shape[0]];
        callback(bytes, &shape);
        self.release(name, bytes)?;
        Ok(true)
    }

    fn release(&self, name: &str, bytes: &[u8]) -> Result<(), LoaderError> {
        crate::release::release(&self.mmap, bytes).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "cannot release the pages of {name} ({}): {e}",
                    self.path.display()
                ),
            ))
        })
    }

    /// Checks every tensor of the pack against the shape `config` gives it.
    ///
    /// # Errors
    ///
    /// [`LoaderError::Pack`] for a missing tensor, a tensor the config does
    /// not describe, or a shape that differs from the config's.
    pub fn check_config(&self, config: &Lfm2Config) -> Result<(), LoaderError> {
        let (hidden, vocab, inter) = (
            config.hidden_size,
            config.vocab_size,
            config.intermediate_size,
        );
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads.unwrap_or(heads);
        let head_dim = config.head_dim.unwrap_or(hidden / heads.max(1));
        let (q_rows, kv_rows) = (
            heads.saturating_mul(head_dim),
            kv_heads.saturating_mul(head_dim),
        );
        let mut required: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![vocab, hidden]),
            ("model.norm.weight".into(), vec![hidden]),
        ];
        let mut optional: Vec<(String, Vec<usize>)> =
            vec![("lm_head.weight".into(), vec![vocab, hidden])];
        for layer in 0..config.num_hidden_layers {
            let p = format!("model.layers.{layer}");
            let attn = [
                ("q_proj", vec![q_rows, hidden]),
                ("k_proj", vec![kv_rows, hidden]),
                ("v_proj", vec![kv_rows, hidden]),
                ("o_proj", vec![hidden, q_rows]),
            ];
            for (name, shape) in attn {
                required.push((format!("{p}.self_attn.{name}.weight"), shape));
            }
            for name in ["q_proj", "k_proj", "v_proj"] {
                let rows = if name == "q_proj" { q_rows } else { kv_rows };
                optional.push((format!("{p}.self_attn.{name}.bias"), vec![rows]));
            }
            // Qwen3 normalises each head's query and key.
            for name in ["q_norm", "k_norm"] {
                optional.push((format!("{p}.self_attn.{name}.weight"), vec![head_dim]));
            }
            for (name, shape) in [
                ("gate_proj", vec![inter, hidden]),
                ("up_proj", vec![inter, hidden]),
                ("down_proj", vec![hidden, inter]),
            ] {
                required.push((format!("{p}.mlp.{name}.weight"), shape));
            }
            for name in ["input_layernorm", "post_attention_layernorm"] {
                required.push((format!("{p}.{name}.weight"), vec![hidden]));
            }
        }
        let disagree = |name: &str, found: &[usize], wanted: &[usize]| {
            LoaderError::Pack(PackError(format!(
                "{}: {name} has the shape {found:?}, but config.json gives {wanted:?}; the pack and its config disagree",
                self.path.display()
            )))
        };
        let mut known = std::collections::HashSet::new();
        for (name, shape) in &required {
            known.insert(name.as_str());
            let t = self.tensors.get(name).ok_or_else(|| {
                LoaderError::Pack(PackError(format!(
                    "{}: the pack has no tensor {name}, which config.json needs",
                    self.path.display()
                )))
            })?;
            if t.shape != *shape {
                return Err(disagree(name, &t.shape, shape));
            }
        }
        for (name, shape) in &optional {
            known.insert(name.as_str());
            if let Some(t) = self.tensors.get(name).filter(|t| t.shape != *shape) {
                return Err(disagree(name, &t.shape, shape));
            }
        }
        if let Some(extra) = self.tensors.keys().find(|n| !known.contains(n.as_str())) {
            return Err(LoaderError::Pack(PackError(format!(
                "{}: the pack holds {extra}, which config.json does not describe",
                self.path.display()
            ))));
        }
        Ok(())
    }
}

type Classified = (
    HashMap<String, PackedTensor>,
    HashMap<String, Span>,
    Vec<LoraTensor>,
);

/// Sorts the index entries into base tensors, blobs and adapter tensors and
/// checks each against its shape and against its partner entry.
fn classify(entries: &[IndexEntry]) -> Result<Classified, PackError> {
    let mut tensors: HashMap<String, PackedTensor> = HashMap::new();
    let mut gguf_names: HashMap<String, String> = HashMap::new();
    let mut owns: Vec<(&IndexEntry, Span)> = Vec::new();
    let mut blobs = HashMap::new();
    let mut lora = Vec::new();
    for entry in entries {
        let width = element(&entry.dtype);
        match (entry.role.as_str(), entry.store.as_str()) {
            ("base", "gguf") => {
                let hf_name = entry.hf_name.clone().ok_or_else(|| {
                    PackError(format!("index entry {} has no hf_name", entry.name))
                })?;
                let (width, dtype) = width.ok_or_else(|| {
                    PackError(format!(
                        "index entry {} has the dtype {}",
                        entry.name, entry.dtype
                    ))
                })?;
                let consistent = matches!(
                    (entry.layout.as_str(), dtype),
                    ("f32", safetensors::Dtype::F32)
                        | (
                            "f16_nk" | "f16_nk+rows_llama_pairs",
                            safetensors::Dtype::F16
                        )
                );
                if !consistent {
                    return refuse(format!(
                        "index entry {} has the layout {} with the dtype {}",
                        entry.name, entry.layout, entry.dtype
                    ));
                }
                let shared = check_bytes(entry, width)?;
                gguf_names.insert(hf_name.clone(), entry.name.clone());
                let tensor = PackedTensor {
                    shape: entry.shape.clone(),
                    dtype,
                    shared,
                    own: None,
                };
                if tensors.insert(hf_name.clone(), tensor).is_some() {
                    return refuse(format!("the index holds {hf_name} twice"));
                }
            }
            ("base", "tail") if entry.layout == "f16_kn" => {
                if entry.dtype != "f16" {
                    return refuse(format!(
                        "index entry {} is f16_kn with the dtype {}",
                        entry.name, entry.dtype
                    ));
                }
                owns.push((entry, check_bytes(entry, 2)?));
            }
            ("lora", "tail") if entry.layout == "f32" && entry.dtype == "f32" => {
                lora.push(LoraTensor {
                    name: entry.name.clone(),
                    shape: entry.shape.clone(),
                    span: check_bytes(entry, 4)?,
                });
            }
            // `lora.json` has the role lora, since the S1 writer; the rest of
            // the blobs have the role blob.
            ("blob" | "lora", "tail") if entry.layout == "raw" => {
                let span = check_bytes(entry, 1)?;
                if blobs.insert(entry.name.clone(), span).is_some() {
                    return refuse(format!("the index holds the blob {} twice", entry.name));
                }
            }
            _ if crate::q4pack::is_q4_pack_layout(&entry.layout) => {
                return refuse(format!(
                    "index entry {} has the layout {}: this is a Qwen4 pack, which q4pack::Q4Pack opens",
                    entry.name, entry.layout
                ));
            }
            _ if !entry.required => {}
            (role, store) => {
                return refuse(format!(
                    "index entry {} has the role {role} in the store {store} with the layout {}, which this reader does not know",
                    entry.name, entry.layout
                ));
            }
        }
    }
    for (entry, span) in owns {
        let hf_name = entry
            .hf_name
            .as_deref()
            .ok_or_else(|| PackError(format!("index entry {} has no hf_name", entry.name)))?;
        let tensor = tensors.get_mut(hf_name).ok_or_else(|| {
            PackError(format!(
                "the own copy {} has no tensor in the GGUF region",
                entry.name
            ))
        })?;
        let mut reversed = tensor.shape.clone();
        reversed.reverse();
        if tensor.shape.len() != 2 || entry.shape != reversed || tensor.own.is_some() {
            return refuse(format!(
                "the own copy {} has the shape {:?}, which is not the reverse of {:?}, or it appears twice",
                entry.name, entry.shape, tensor.shape
            ));
        }
        tensor.own = Some(span);
    }
    for (hf_name, tensor) in &tensors {
        let is_linear = tensor.shape.len() == 2
            && gguf_names.get(hf_name).map(String::as_str) != Some(EMBEDDING);
        if is_linear && tensor.own.is_none() {
            return refuse(format!(
                "the linear weight {hf_name} has no f16_kn copy; rewrite the file with ferrotensor pack"
            ));
        }
    }
    if !lora.is_empty() && !blobs.contains_key("lora.json") {
        return refuse("the tail holds adapter tensors but no lora.json");
    }
    lora.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    Ok((tensors, blobs, lora))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn entry(
        name: &str,
        (role, store, layout, dtype): (&str, &str, &str, &str),
        shape: &[usize],
        bytes: u64,
        hf_name: Option<&str>,
    ) -> IndexEntry {
        IndexEntry {
            name: name.into(),
            role: role.into(),
            store: store.into(),
            offset: 0,
            bytes,
            layout: layout.into(),
            dtype: dtype.into(),
            shape: shape.to_vec(),
            hf_name: hf_name.map(str::to_string),
            required: role == "base" && store == "gguf" || layout == "unknown",
            hash: None,
        }
    }

    /// A linear weight of 2 x 3 with both of its copies, and a norm of 3.
    fn good() -> Vec<IndexEntry> {
        vec![
            entry(
                "blk.0.ffn_down.weight",
                ("base", "gguf", "f16_nk", "f16"),
                &[2, 3],
                12,
                Some("model.layers.0.mlp.down_proj.weight"),
            ),
            entry(
                "blk.0.attn_norm.weight",
                ("base", "gguf", "f32", "f32"),
                &[3],
                12,
                Some("model.layers.0.input_layernorm.weight"),
            ),
            entry(
                "own.0",
                ("base", "tail", "f16_kn", "f16"),
                &[3, 2],
                12,
                Some("model.layers.0.mlp.down_proj.weight"),
            ),
        ]
    }

    fn refusal(entries: &[IndexEntry]) -> String {
        match classify(entries) {
            Ok(_) => panic!("the index was accepted"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn a_consistent_index_is_accepted() {
        let (tensors, blobs, lora) = classify(&good()).unwrap();
        assert_eq!(tensors.len(), 2);
        assert!(blobs.is_empty() && lora.is_empty());
        let linear = &tensors["model.layers.0.mlp.down_proj.weight"];
        assert_eq!(linear.shape, vec![2, 3]);
        assert!(linear.own.is_some());
        assert!(tensors["model.layers.0.input_layernorm.weight"]
            .own
            .is_none());
    }

    #[test]
    fn bytes_that_do_not_fill_the_shape_are_refused() {
        let mut entries = good();
        entries[1].bytes = 8;
        assert!(refusal(&entries).contains("needs another count"));
        let mut entries = good();
        entries[2].bytes = 8;
        assert!(refusal(&entries).contains("needs another count"));
    }

    #[test]
    fn an_own_copy_must_be_the_reverse_of_the_shape_and_appear_once() {
        let mut entries = good();
        entries[2].shape = vec![2, 3];
        assert!(refusal(&entries).contains("not the reverse"));
        let mut entries = good();
        let again = entries[2].clone();
        entries.push(again);
        assert!(refusal(&entries).contains("appears twice"));
    }

    #[test]
    fn a_linear_without_an_own_copy_is_refused() {
        let mut entries = good();
        entries.pop();
        assert!(refusal(&entries).contains("has no f16_kn copy"));
    }

    #[test]
    fn a_name_twice_and_a_layout_that_does_not_fit_the_dtype_are_refused() {
        let mut entries = good();
        let again = entries[1].clone();
        entries.push(again);
        assert!(refusal(&entries).contains("twice"));
        let mut entries = good();
        entries[1].layout = "f16_nk".into();
        assert!(refusal(&entries).contains("has the layout f16_nk with the dtype f32"));
    }

    #[test]
    fn adapter_tensors_need_lora_json_and_an_unknown_required_entry_is_refused() {
        let lora = entry(
            "q.lora_A.weight",
            ("lora", "tail", "f32", "f32"),
            &[2, 2],
            16,
            None,
        );
        let mut entries = good();
        entries.push(lora.clone());
        assert!(refusal(&entries).contains("no lora.json"));
        // lora.json has the role lora, as the writer gives it.
        entries.push(entry(
            "lora.json",
            ("lora", "tail", "raw", "u8"),
            &[2],
            2,
            None,
        ));
        let (_, blobs, adapter) = classify(&entries).unwrap();
        assert!(blobs.contains_key("lora.json"));
        assert_eq!(adapter.len(), 1);

        let mut entries = good();
        entries.push(entry(
            "x",
            ("base", "tail", "unknown", "f16"),
            &[1],
            2,
            None,
        ));
        assert!(refusal(&entries).contains("does not know"));
    }
}
