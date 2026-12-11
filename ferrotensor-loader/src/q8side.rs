//! Reading a Qwen4 Q8 sidecar: a small FerroPack file next to a Qwen4 pack
//! that holds some of its dense matrices again, at 8 bits instead of 4.
//!
//! The file is the GGUF header and tail of [`crate::pack`], with no tensor in
//! the GGUF region. Every weight is an entry of the tail with the name it has
//! in the pack, the shape `[rows, cols]` in the Hugging Face order
//! (`[out, in]`) and the layout [`LAYOUT`]: the words of
//! `ferrotensor_backend::q8` for the logical `[cols, rows]` weight (int8
//! codes, one f16 scale per 32 consecutive inputs of an output row). The
//! blob [`INFO_BLOB`] marks the file.
//!
//! [`selected`] names the matrices a sidecar is written for.

use crate::pack::{read_pack_index, IndexEntry, PackError};
use crate::q4pack::bad;
use crate::{LoaderError, ModelLoader};
use ferrotensor_backend::q8::{code_words, packed_words, padded_k, BLOCK};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The `layout` field of an 8-bit entry; its `dtype` is `u32`.
pub const LAYOUT: &str = "q8_b32";
/// Name of the blob that marks a Q8 sidecar.
pub const INFO_BLOB: &str = "qwen4.q8.json";
/// Value of [`SidecarInfo::format`].
pub const INFO_FORMAT: &str = "qwen4-q8-sidecar";
/// Value of [`SidecarInfo::version`] written now.
pub const INFO_VERSION: u32 = 1;
/// What a sidecar is called when it lies next to its pack: the name of the
/// pack with this added.
pub const SUFFIX: &str = ".q8";

/// The first and last layer whose Gated DeltaNet projections are selected.
const DELTA_NET_LAYERS: std::ops::RangeInclusive<usize> = 20..=38;

/// What the blob [`INFO_BLOB`] holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SidecarInfo {
    /// [`INFO_FORMAT`].
    pub format: String,
    /// [`INFO_VERSION`].
    pub version: u32,
    /// How many matrices the file holds.
    pub tensors: usize,
}

/// Whether the pack tensor `name` belongs in a sidecar: the `in_proj_qkv`,
/// `in_proj_z` and `out_proj` of the Gated DeltaNet layers 20 to 38, the
/// `q`, `k`, `v` and `o` projections of every full-attention layer, and the
/// three matrices of every shared expert. With these at 8 bits the model
/// kept 0.95 of its tool-call score (0.90 with 4 bits everywhere). The draft
/// head (`mtp.*`) is not selected.
pub fn selected(name: &str) -> bool {
    let Some((layer, rest)) = name
        .strip_prefix("model.layers.")
        .and_then(|rest| rest.split_once('.'))
    else {
        return false;
    };
    let Ok(layer) = layer.parse::<usize>() else {
        return false;
    };
    match rest {
        "linear_attn.in_proj_qkv.weight"
        | "linear_attn.in_proj_z.weight"
        | "linear_attn.out_proj.weight" => DELTA_NET_LAYERS.contains(&layer),
        "self_attn.q_proj.weight"
        | "self_attn.k_proj.weight"
        | "self_attn.v_proj.weight"
        | "self_attn.o_proj.weight"
        | "mlp.shared_expert.gate_proj.weight"
        | "mlp.shared_expert.up_proj.weight"
        | "mlp.shared_expert.down_proj.weight" => true,
        _ => false,
    }
}

/// Bytes of a `[rows, cols]` matrix in the layout [`LAYOUT`], or `None` when
/// the matrix is empty.
pub fn matrix_bytes(rows: usize, cols: usize) -> Option<usize> {
    rows.checked_mul(cols)
        .filter(|n| *n > 0)
        .map(|_| packed_words(cols, rows) * 4)
}

/// Rows of an 8-bit matrix in the words of `ferrotensor_backend::q8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q8Rows {
    /// The code words, then the scale words, for a `[cols, rows]` weight.
    pub words: Vec<u32>,
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
}

/// Where one matrix lies in the file.
#[derive(Clone, Copy, Debug)]
struct Entry {
    rows: usize,
    cols: usize,
    offset: usize,
    bytes: usize,
}

/// An open Q8 sidecar, mapped; the pages of a matrix are let go after it is
/// read.
#[derive(Debug)]
pub struct Q8Sidecar {
    path: PathBuf,
    mmap: Mmap,
    tensors: HashMap<String, Entry>,
}

fn refuse<T>(message: String) -> Result<T, PackError> {
    Err(PackError(message))
}

/// Reads the [`INFO_BLOB`].
fn parse_info(json: &[u8]) -> Result<SidecarInfo, PackError> {
    serde_json::from_slice(json).map_err(|e| PackError(format!("{INFO_BLOB} is not valid: {e}")))
}

/// Sorts the index entries into matrices and the info blob and checks each.
fn classify(entries: &[IndexEntry], mmap: &Mmap) -> Result<HashMap<String, Entry>, PackError> {
    let mut tensors = HashMap::new();
    let mut info: Option<SidecarInfo> = None;
    for entry in entries {
        let range = usize::try_from(entry.offset)
            .ok()
            .zip(usize::try_from(entry.bytes).ok())
            .filter(|(offset, len)| {
                offset
                    .checked_add(*len)
                    .is_some_and(|end| end <= mmap.len())
            });
        let Some((offset, bytes)) = range.filter(|_| entry.store == "tail") else {
            return refuse(format!(
                "index entry {} lies outside the tail of the file",
                entry.name
            ));
        };
        if entry.role == "blob" {
            if entry.name == INFO_BLOB {
                info = Some(parse_info(&mmap[offset..offset + bytes])?);
            }
            continue;
        }
        let &[rows, cols] = &entry.shape[..] else {
            return refuse(format!("{} is not a matrix", entry.name));
        };
        if entry.role != "base" || entry.layout != LAYOUT || entry.dtype != "u32" {
            return refuse(format!(
                "index entry {} has the layout {}, which a Q8 sidecar does not use",
                entry.name, entry.layout
            ));
        }
        if matrix_bytes(rows, cols) != Some(bytes) {
            return refuse(format!(
                "index entry {} holds {} bytes, which its shape {:?} does not give",
                entry.name, entry.bytes, entry.shape
            ));
        }
        let entry_at = Entry {
            rows,
            cols,
            offset,
            bytes,
        };
        if tensors.insert(entry.name.clone(), entry_at).is_some() {
            return refuse(format!("the index holds {} twice", entry.name));
        }
    }
    match info {
        Some(info)
            if info.format == INFO_FORMAT
                && info.version <= INFO_VERSION
                && info.tensors == tensors.len() =>
        {
            Ok(tensors)
        }
        Some(info) => refuse(format!(
            "{INFO_BLOB} says {} version {} with {} tensors; this reader reads {INFO_FORMAT} version {INFO_VERSION}, and the index holds {}",
            info.format,
            info.version,
            info.tensors,
            tensors.len()
        )),
        None => refuse(format!(
            "the file has no {INFO_BLOB} blob: it is not a Q8 sidecar"
        )),
    }
}

impl Q8Sidecar {
    /// Opens the sidecar at `path` and checks its index.
    ///
    /// # Errors
    ///
    /// An I/O error, or [`LoaderError::Pack`] naming the first fault: what
    /// [`read_pack_index`] refuses, a missing or foreign [`INFO_BLOB`], or an
    /// entry that is not an 8-bit matrix of the length its shape gives.
    pub fn open(path: &Path) -> Result<Self, LoaderError> {
        let mmap = ModelLoader::load_safetensors(path)?;
        let index = read_pack_index(&mmap).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let tensors =
            classify(&index.entries, &mmap).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            tensors,
        })
    }

    /// The path the sidecar was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The names of the matrices, in no particular order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Rows and columns of the matrix `name`, or `None` when the sidecar
    /// does not hold it.
    pub fn shape(&self, name: &str) -> Option<(usize, usize)> {
        self.tensors.get(name).map(|e| (e.rows, e.cols))
    }

    /// Bytes of all matrices together.
    pub fn bytes(&self) -> u64 {
        self.tensors.values().map(|e| e.bytes as u64).sum()
    }

    /// Calls `read` with the stored words of rows `first..first + count` of
    /// `name` (codes, then the bytes of every scale of the matrix) and
    /// releases the pages of the matrix afterwards.
    fn with_rows<R>(
        &self,
        name: &str,
        first: usize,
        count: usize,
        read: impl FnOnce(&Entry, &[u8], &[u8]) -> R,
    ) -> Result<R, LoaderError> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))?;
        if first.checked_add(count).is_none_or(|end| end > entry.rows) {
            return Err(bad(format!(
                "rows {first}..{} of {name} are past its {} rows",
                first.saturating_add(count),
                entry.rows
            )));
        }
        // `classify` checked that the entry lies inside the file.
        let bytes = &self.mmap[entry.offset..entry.offset + entry.bytes];
        let kp = padded_k(entry.cols);
        let (codes, scales) = bytes.split_at(code_words(entry.cols, entry.rows) * 4);
        let result = read(entry, &codes[first * kp..(first + count) * kp], scales);
        crate::release::release(&self.mmap, bytes).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!("cannot release the pages of {name}: {e}"),
            ))
        })?;
        Ok(result)
    }

    /// Rows `first..first + count` of the matrix `name` as the words the GPU
    /// kernels read for a `[cols, count]` weight (see
    /// `ferrotensor_backend::q8`).
    ///
    /// # Errors
    ///
    /// [`LoaderError::MissingWeight`], [`LoaderError::Pack`] for rows past
    /// the end, or an I/O error if the pages cannot be released.
    pub fn read_q8_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Q8Rows, LoaderError> {
        self.with_rows(name, first, count, |entry, codes, scales| {
            let per_row = padded_k(entry.cols) / BLOCK;
            let mut words = vec![0u32; packed_words(entry.cols, count)];
            let code_count = codes.len() / 4;
            #[cfg(target_endian = "little")]
            if let Ok(src) = bytemuck::try_cast_slice::<u8, u32>(codes) {
                words[..code_count].copy_from_slice(src);
            } else {
                for (word, quad) in words.iter_mut().zip(codes.as_chunks::<4>().0) {
                    *word = u32::from_le_bytes(*quad);
                }
            }
            #[cfg(not(target_endian = "little"))]
            for (word, quad) in words.iter_mut().zip(codes.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(*quad);
            }
            // The scales of a row range are repacked two per word from the
            // first: the range may start on the high half of a stored word.
            let base = code_words(entry.cols, count);
            let range = &scales[first * per_row * 2..(first + count) * per_row * 2];
            for (b, pair) in range.as_chunks::<2>().0.iter().enumerate() {
                words[base + b / 2] |= u32::from(u16::from_le_bytes(*pair)) << (16 * (b % 2));
            }
            Q8Rows {
                words,
                rows: count,
                cols: entry.cols,
            }
        })
    }

    /// Rows `first..first + count` of the matrix `name` as f32, row-major:
    /// each code times the scale of its block.
    ///
    /// # Errors
    ///
    /// As [`read_q8_rows`](Self::read_q8_rows).
    pub fn read_rows_f32(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Vec<f32>, LoaderError> {
        self.with_rows(name, first, count, |entry, codes, scales| {
            let kp = padded_k(entry.cols);
            let per_row = kp / BLOCK;
            let scales = &scales[first * per_row * 2..(first + count) * per_row * 2];
            let mut out = Vec::with_capacity(count * entry.cols);
            for (row, row_scales) in codes.chunks_exact(kp).zip(scales.chunks_exact(per_row * 2)) {
                for (i, code) in row[..entry.cols].iter().enumerate() {
                    let b = i / BLOCK;
                    let scale =
                        half::f16::from_le_bytes([row_scales[2 * b], row_scales[2 * b + 1]]);
                    out.push(f32::from(*code as i8) * scale.to_f32());
                }
            }
            out
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_selection_is_the_gate_arm() {
        for name in [
            "model.layers.20.linear_attn.in_proj_qkv.weight",
            "model.layers.38.linear_attn.out_proj.weight",
            "model.layers.24.linear_attn.in_proj_z.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.39.self_attn.o_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.17.mlp.shared_expert.down_proj.weight",
        ] {
            assert!(selected(name), "{name}");
        }
        for name in [
            "model.layers.19.linear_attn.in_proj_qkv.weight",
            "model.layers.39.linear_attn.out_proj.weight",
            "model.layers.21.linear_attn.in_proj_a.weight",
            "model.layers.3.self_attn.q_norm.weight",
            "model.layers.3.mlp.shared_expert_gate.weight",
            "model.layers.3.mlp.gate.weight",
            "model.layers.3.mlp.experts.7",
            "mtp.layers.0.self_attn.q_proj.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            assert!(!selected(name), "{name}");
        }
    }

    #[test]
    fn an_info_blob_that_is_not_json_names_the_parse_error() {
        let err = parse_info(b"{\"format\": ").unwrap_err().to_string();
        assert!(
            err.starts_with(&format!("{INFO_BLOB} is not valid: EOF while parsing")),
            "{err}"
        );
        let ok = format!("{{\"format\":\"{INFO_FORMAT}\",\"version\":1,\"tensors\":3}}");
        assert_eq!(parse_info(ok.as_bytes()).unwrap().tensors, 3);
    }

    #[test]
    fn the_size_of_a_matrix_is_that_of_the_backend_words() {
        // 3 rows of 40 inputs: 64 stored codes a row (192 bytes = 48 words),
        // 6 blocks (3 scale words), padded to 52 words.
        assert_eq!(matrix_bytes(3, 40), Some(52 * 4));
        assert_eq!(matrix_bytes(0, 40), None);
    }
}
