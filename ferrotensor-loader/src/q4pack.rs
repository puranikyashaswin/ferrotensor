//! Reading a Qwen4 FerroPack: a FerroPack file whose index lists 4-bit
//! (or f16) weights and one entry per (layer, expert).
//!
//! The file is the GGUF header and tail of [`crate::pack`], with no tensor in
//! the GGUF region. Every weight is an entry of the tail:
//!
//! - a 2-D weight is a matrix of `[rows, cols]` in the Hugging Face order
//!   (`[out, in]`), as `q4_g{G}` (the format of `ferrotensor_backend::q4`
//!   for the logical `[cols, rows]` weight: all code words, then one scale
//!   word per group of `G` consecutive storage elements, so a group never
//!   leaves a row), as `f16_nk` or as `f32`; a row is read on its own with
//!   [`Q4Pack::read_rows_f32`];
//! - an expert is one entry `model.layers.L.mlp.experts.E` of layout
//!   `q4_g{G}_expert` or `f16_expert`: the gate (`[inter, hidden]`), the up
//!   (`[inter, hidden]`) and the down (`[hidden, inter]`) matrix in that
//!   order, each in the encoding above and padded to [`SECTION_ALIGN`], the
//!   entry starting on a 16 KiB boundary, so one
//!   `pread` brings an expert in;
//! - the entries of a layer follow each other in rank order when the pack was
//!   written with a hot map, so the experts that are used most sit together
//!   ([`Q4Pack::expert_order`]);
//! - a tensor of three or more dimensions is `f32` (a 1-D tensor too), except
//!   the fused experts of the draft head (`mtp.layers.L.mlp.experts.*`),
//!   which are `q4_g{G}` as a matrix of `[product of the leading
//!   dimensions, last dimension]`; integer tensors are `raw` with the dtype
//!   `i64`;
//! - names are the text-only names of the model (`model.layers.L...`): the
//!   `model.language_model.` prefix of a multimodal checkpoint is dropped by
//!   [`crate::qwen4_names::pack_name`], and `model.visual.*` is not stored.
//!
//! The blob [`INFO_BLOB`] says which of these the file holds.

use crate::nocache::StagingBuf;
use crate::pack::{read_pack_index, IndexEntry, PackError, PACK_ALIGNMENT};
use crate::{LoaderError, ModelLoader};
use ferrotensor_backend::q4::{packed_words, Q4Group};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Name of the blob that marks a Qwen4 pack and describes its experts.
pub const INFO_BLOB: &str = "qwen4.pack.json";
/// Value of [`PackInfo::format`].
pub const INFO_FORMAT: &str = "qwen4-ferro";
/// Value of [`PackInfo::version`] written now.
pub const INFO_VERSION: u32 = 1;
/// Each matrix of an expert entry starts on a multiple of this many bytes,
/// and so does the end of the entry, so a matrix can be bound to a kernel as
/// a range of a slot buffer (wgpu's offset alignment for storage buffers is
/// at most this).
pub const SECTION_ALIGN: usize = 256;
/// The q4 group sizes a pack may use, largest first: the writer takes the
/// first that divides the width of a row.
pub const GROUPS: [usize; 3] = [64, 32, 16];

/// What the blob [`INFO_BLOB`] holds.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackInfo {
    /// [`INFO_FORMAT`].
    pub format: String,
    /// [`INFO_VERSION`].
    pub version: u32,
    /// `q4` or `f16`: the encoding of the matrices.
    pub quant: String,
    /// Layers that have experts.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Width of the residual stream a matrix of an expert reads.
    pub hidden: usize,
    /// Width of an expert.
    pub inter: usize,
    /// Whether the experts of a layer are in the order of a hot map.
    pub hot_ordered: bool,
    /// Tensors of the checkpoint that the pack does not hold, with the
    /// reason, in groups of one name prefix.
    #[serde(default)]
    pub skipped: Vec<SkippedTensors>,
    /// Tensors of the draft head (`mtp.*`) that the pack holds and the
    /// decode loop does not read.
    #[serde(default)]
    pub mtp_tensors: usize,
}

/// A group of checkpoint tensors left out of a pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedTensors {
    /// Name prefix shared by the tensors, such as `model.visual.`.
    pub prefix: String,
    /// How many tensors the group has.
    pub count: usize,
    /// Why they are not stored.
    pub reason: String,
}

/// How the values of an entry are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// 4-bit codes with an f16 scale and minimum per `group` elements.
    Q4 {
        /// Elements per scale: 16, 32, 64, 128 or 256.
        group: usize,
    },
    /// f16 values, row-major.
    F16,
    /// f32 values, row-major.
    F32,
    /// i64 values, row-major.
    I64,
}

impl Encoding {
    /// The `layout` field of an index entry holding a tensor.
    pub fn layout(self) -> String {
        match self {
            Self::Q4 { group } => format!("q4_g{group}"),
            Self::F16 => "f16_nk".into(),
            Self::F32 => "f32".into(),
            Self::I64 => "raw".into(),
        }
    }

    /// The `layout` field of an index entry holding an expert.
    pub fn expert_layout(self) -> Option<String> {
        match self {
            Self::Q4 { group } => Some(format!("q4_g{group}_expert")),
            Self::F16 => Some("f16_expert".into()),
            Self::F32 | Self::I64 => None,
        }
    }

    /// The `dtype` field of an index entry.
    pub fn dtype(self) -> &'static str {
        match self {
            Self::Q4 { .. } => "u32",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::I64 => "i64",
        }
    }

    /// The encoding of a tensor entry with this layout and dtype.
    pub fn of_tensor(layout: &str, dtype: &str) -> Option<Self> {
        match (layout, dtype) {
            ("f16_nk", "f16") => Some(Self::F16),
            ("f32", "f32") => Some(Self::F32),
            ("raw", "i64") => Some(Self::I64),
            (layout, "u32") => Self::q4_group(layout.strip_prefix("q4_g")?),
            _ => None,
        }
    }

    /// The encoding of an expert entry with this layout.
    pub fn of_expert(layout: &str) -> Option<Self> {
        if layout == "f16_expert" {
            return Some(Self::F16);
        }
        Self::q4_group(layout.strip_prefix("q4_g")?.strip_suffix("_expert")?)
    }

    fn q4_group(digits: &str) -> Option<Self> {
        let group: usize = digits.parse().ok()?;
        Q4Group::new(group).ok()?;
        Some(Self::Q4 { group })
    }

    /// Bytes of a `[rows, cols]` matrix in this encoding, or `None` when the
    /// matrix is empty or, for q4, a group would cross a row.
    pub fn matrix_bytes(self, rows: usize, cols: usize) -> Option<usize> {
        let numel = rows.checked_mul(cols).filter(|n| *n > 0)?;
        match self {
            Self::Q4 { group } => {
                let g = Q4Group::new(group).ok()?;
                cols.is_multiple_of(group)
                    .then(|| packed_words(cols, rows, g) * 4)
            }
            Self::F16 => numel.checked_mul(2),
            Self::F32 => numel.checked_mul(4),
            Self::I64 => numel.checked_mul(8),
        }
    }
}

/// Whether `layout` is one that only a Qwen4 pack uses.
pub fn is_q4_pack_layout(layout: &str) -> bool {
    layout == "f16_expert"
        || Encoding::of_expert(layout).is_some()
        || (layout.starts_with("q4_g") && Encoding::of_tensor(layout, "u32").is_some())
}

/// The index name of the expert `expert` of layer `layer`.
pub fn expert_name(layer: usize, expert: usize) -> String {
    format!("model.layers.{layer}.mlp.experts.{expert}")
}

/// The layer and expert of an index name made by [`expert_name`].
pub fn parse_expert_name(name: &str) -> Option<(usize, usize)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (layer, rest) = rest.split_once(".mlp.experts.")?;
    Some((layer.parse().ok()?, rest.parse().ok()?))
}

/// Whether the tensor `name` is read by rows from the file when needed (the
/// embedding and the n-gram table) instead of living on the GPU.
pub fn is_streamed(name: &str) -> bool {
    name == "model.embed_tokens.weight" || name.contains("ngram_embedding")
}

/// A tensor of the pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    /// Hugging Face name.
    pub name: String,
    /// Dimensions as Hugging Face stores them.
    pub shape: Vec<usize>,
    /// How the values are stored.
    pub encoding: Encoding,
    /// Offset from the start of the file.
    pub offset: u64,
    /// Length in bytes.
    pub bytes: u64,
}

impl TensorEntry {
    fn matrix(&self) -> Result<(usize, usize), LoaderError> {
        match self.shape[..] {
            [rows, cols] => Ok((rows, cols)),
            _ => Err(bad(format!(
                "{} has the shape {:?}, which is not a matrix",
                self.name, self.shape
            ))),
        }
    }

    /// Rows and columns of the stored matrix: a q4 tensor of three or more
    /// dimensions is its leading dimensions folded into rows.
    fn stored_matrix(&self) -> Result<(usize, usize), LoaderError> {
        match (self.encoding, &self.shape[..]) {
            (Encoding::Q4 { .. }, [lead @ .., cols]) if !lead.is_empty() => {
                Ok((lead.iter().product(), *cols))
            }
            (_, [_, _]) => self.matrix(),
            _ => Ok((1, self.shape.iter().product())),
        }
    }
}

/// Rows of a 4-bit matrix in the words of `ferrotensor_backend::q4`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q4Rows {
    /// The code words, then the scale words.
    pub words: Vec<u32>,
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
    /// Weights per scale and minimum.
    pub group: usize,
}

/// One of the three matrices of an expert entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertSection {
    /// Output rows.
    pub rows: usize,
    /// Input columns.
    pub cols: usize,
    /// Offset from the start of the expert entry.
    pub offset: usize,
    /// Length in bytes.
    pub bytes: usize,
}

/// What every expert entry of a pack looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGeometry {
    /// Layers that have experts.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Input width of the gate and up matrices.
    pub hidden: usize,
    /// Output width of the gate and up matrices.
    pub inter: usize,
    /// Encoding of the three matrices.
    pub encoding: Encoding,
    /// Bytes of one expert entry.
    pub entry_bytes: usize,
}

impl ExpertGeometry {
    /// The gate, up and down matrices of an entry, in that order.
    pub fn sections(&self) -> Option<[ExpertSection; 3]> {
        let shapes = [
            (self.inter, self.hidden),
            (self.inter, self.hidden),
            (self.hidden, self.inter),
        ];
        let mut offset = 0usize;
        let mut out = [ExpertSection {
            rows: 0,
            cols: 0,
            offset: 0,
            bytes: 0,
        }; 3];
        for (slot, (rows, cols)) in out.iter_mut().zip(shapes) {
            let bytes = self.encoding.matrix_bytes(rows, cols)?;
            *slot = ExpertSection {
                rows,
                cols,
                offset,
                bytes,
            };
            offset = offset
                .checked_add(bytes)?
                .checked_next_multiple_of(SECTION_ALIGN)?;
        }
        (offset == self.entry_bytes).then_some(out)
    }

    /// The values of matrix `which` (0 gate, 1 up, 2 down) of the expert
    /// entry `entry`, row-major `[rows, cols]`: the host reference of what
    /// the expert kernels read.
    pub fn decode_section(&self, entry: &[u8], which: usize) -> Option<Vec<f32>> {
        let section = *self.sections()?.get(which)?;
        let bytes = entry.get(section.offset..section.offset.checked_add(section.bytes)?)?;
        Some(decode_matrix(
            self.encoding,
            bytes,
            section.rows,
            section.cols,
        ))
    }
}

/// Where the experts are.
#[derive(Debug)]
struct ExpertTable {
    geometry: ExpertGeometry,
    /// `offsets[layer][expert]`.
    offsets: Vec<Vec<u64>>,
    /// The experts of each layer, ordered by their place in the file.
    order: Vec<Vec<u32>>,
}

/// A Qwen4 FerroPack, opened.
///
/// The file is mapped for its index and for the entries that are read whole
/// (the weights that stay on the GPU); experts, the embedding and the n-gram
/// table are read with `pread`, so no copy of them stays in memory.
#[derive(Debug)]
pub struct Q4Pack {
    path: PathBuf,
    file: File,
    /// A second handle for staged expert reads, with the page cache off on
    /// systems that can do that.
    expert_file: File,
    uncached: bool,
    mmap: Mmap,
    tensors: HashMap<String, TensorEntry>,
    blobs: HashMap<String, (usize, usize)>,
    experts: ExpertTable,
    info: PackInfo,
}

pub(crate) fn bad(message: String) -> LoaderError {
    LoaderError::Pack(PackError(message))
}

/// Fills `buf` from `file` at `offset` without moving a file cursor.
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        let mut done = 0usize;
        while done < buf.len() {
            let n = std::os::windows::fs::FileExt::seek_read(
                file,
                &mut buf[done..],
                offset + done as u64,
            )?;
            if n == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional reads are not implemented on this platform",
        ))
    }
}

/// One positional read into `buf`, without moving a file cursor; returns the
/// bytes read.
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        std::os::windows::fs::FileExt::seek_read(file, buf, offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "positional reads are not implemented on this platform",
        ))
    }
}

/// Decodes little-endian `u32` bytes into `dst`, using a direct slice copy on
/// aligned little-endian inputs.
fn extend_u32_le(dst: &mut Vec<u32>, bytes: &[u8]) {
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, u32>(bytes) {
        dst.extend_from_slice(slice);
        return;
    }
    dst.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w)),
    );
}

/// The values of storage elements `0..elems` of a q4 run: `codes` holds 8
/// codes per little-endian word, `scales` one word per `group` elements (the
/// f16 scale in the low half, the minimum in the high half). The arithmetic
/// is that of `ferrotensor_backend::q4::dequantize`.
pub fn dequantize_run(codes: &[u8], scales: &[u8], group: usize, elems: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(elems);
    if elems == 0 {
        return out;
    }
    let words = codes.as_chunks::<4>().0;
    let scale_words = scales.as_chunks::<4>().0;
    if group > 0 && group.is_multiple_of(8) {
        let mut s = 0usize;
        let mut g = 0usize;
        while s < elems {
            let sm = scale_words.get(g).map_or(0, |w| u32::from_le_bytes(*w));
            let scale = half::f16::from_bits(sm as u16).to_f32();
            let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
            let group_end = (s + group).min(elems);
            while s + 8 <= group_end {
                let word = words.get(s / 8).map_or(0, |w| u32::from_le_bytes(*w));
                for lane in 0..8u32 {
                    let q = (word >> (4 * lane)) & 15;
                    out.push((q as f32) * scale + min);
                }
                s += 8;
            }
            if s < group_end {
                let word = words.get(s / 8).map_or(0, |w| u32::from_le_bytes(*w));
                for lane in 0..(group_end - s) as u32 {
                    let q = (word >> (4 * lane)) & 15;
                    out.push((q as f32) * scale + min);
                }
                s = group_end;
            }
            g += 1;
        }
        return out;
    }
    for s in 0..elems {
        let word = words.get(s / 8).map_or(0, |w| u32::from_le_bytes(*w));
        let q = (word >> (4 * (s % 8))) & 15;
        let sm = scale_words
            .get(s / group)
            .map_or(0, |w| u32::from_le_bytes(*w));
        let scale = half::f16::from_bits(sm as u16).to_f32();
        let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
        out.push((q as f32) * scale + min);
    }
    out
}

/// Decodes `bytes`, a whole `[rows, cols]` matrix in `encoding`, to f32,
/// row-major. An integer matrix is widened to f32.
pub fn decode_matrix(encoding: Encoding, bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    use half::slice::HalfFloatSliceExt;
    const STRIP: usize = 1024;
    let numel = rows * cols;
    match encoding {
        Encoding::Q4 { group } => {
            let nib = numel / 8 * 4;
            let (codes, scales) = bytes.split_at(nib.min(bytes.len()));
            dequantize_run(codes, scales, group, numel)
        }
        Encoding::F16 => {
            let pairs = bytes.as_chunks::<2>().0;
            let mut out = vec![0.0f32; pairs.len()];
            let mut buf = [half::f16::ZERO; STRIP];
            for (src, dst) in pairs.chunks(STRIP).zip(out.chunks_mut(STRIP)) {
                let h = &mut buf[..src.len()];
                for (slot, pair) in h.iter_mut().zip(src) {
                    *slot = half::f16::from_le_bytes(*pair);
                }
                h.convert_to_f32_slice(dst);
            }
            out
        }
        Encoding::F32 => {
            #[cfg(target_endian = "little")]
            if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
                return slice.to_vec();
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        }
        Encoding::I64 => {
            #[cfg(target_endian = "little")]
            if let Ok(slice) = bytemuck::try_cast_slice::<u8, i64>(bytes) {
                return slice.iter().map(|&v| v as f32).collect();
            }
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as f32)
                .collect()
        }
    }
}

impl Q4Pack {
    /// Opens the pack at `path` and checks its index.
    ///
    /// # Errors
    ///
    /// An I/O error, or [`LoaderError::Pack`] naming the first fault: what
    /// [`read_pack_index`] refuses, a missing or foreign [`INFO_BLOB`], an
    /// entry whose length does not match its shape and encoding, an expert
    /// entry that is not 16 KiB aligned, or experts that are not the same
    /// size in every layer or do not number `0..experts` in layers
    /// `0..layers`.
    pub fn open(path: &Path) -> Result<Self, LoaderError> {
        let mmap = ModelLoader::load_safetensors(path)?;
        let index = read_pack_index(&mmap).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let file = crate::open_regular_file(path, None)?;
        let expert_file = crate::open_regular_file(path, None)?;
        let uncached = crate::nocache::disable_cache(&expert_file).map_err(LoaderError::Io)?;
        let (tensors, blobs, experts, info) =
            classify(&index.entries, &mmap).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        Ok(Self {
            path: path.to_path_buf(),
            file,
            expert_file,
            uncached,
            mmap,
            tensors,
            blobs,
            experts,
            info,
        })
    }

    /// The path the pack was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What the blob [`INFO_BLOB`] says.
    pub fn info(&self) -> &PackInfo {
        &self.info
    }

    /// The shape of every expert entry and how many there are.
    pub fn geometry(&self) -> &ExpertGeometry {
        &self.experts.geometry
    }

    /// The entry of the tensor `name`.
    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    /// The names of the tensors (not the experts), in no particular order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Bytes of the tensors that live on the GPU while the model runs: every
    /// tensor but the experts, the embedding and the n-gram table.
    pub fn resident_bytes(&self) -> u64 {
        self.tensors
            .values()
            .filter(|t| !is_streamed(&t.name))
            .map(|t| t.bytes)
            .sum()
    }

    /// The bytes of the blob `name` (`config.json`, `tokenizer.json`, ...).
    ///
    /// # Errors
    ///
    /// If the blob lies outside the file, which `open` has ruled out.
    pub fn blob(&self, name: &str) -> Result<Option<&[u8]>, LoaderError> {
        self.blobs
            .get(name)
            .map(|(offset, len)| self.slice(*offset as u64, *len as u64))
            .transpose()
    }

    fn slice(&self, offset: u64, len: u64) -> Result<&[u8], LoaderError> {
        let range = usize::try_from(offset)
            .ok()
            .zip(usize::try_from(len).ok())
            .and_then(|(start, len)| Some(start..start.checked_add(len)?));
        range
            .and_then(|r| self.mmap.get(r))
            .ok_or_else(|| bad("an entry lies outside the file".to_string()))
    }

    fn entry(&self, name: &str) -> Result<&TensorEntry, LoaderError> {
        self.tensors
            .get(name)
            .ok_or_else(|| LoaderError::MissingWeight(name.to_string()))
    }

    /// Calls `callback` with the stored bytes of the tensor `name` (for q4,
    /// the words the GPU kernels read) and its entry, then releases their
    /// pages. For the tensors that stay on the GPU; an expert, the embedding
    /// and the n-gram table have their own readers.
    ///
    /// # Errors
    ///
    /// [`LoaderError::MissingWeight`], or an I/O error if the pages cannot
    /// be released.
    pub fn read_raw<R>(
        &self,
        name: &str,
        callback: impl FnOnce(&[u8], &TensorEntry) -> R,
    ) -> Result<R, LoaderError> {
        let entry = self.entry(name)?;
        let bytes = self.slice(entry.offset, entry.bytes)?;
        let result = callback(bytes, entry);
        crate::release::release(&self.mmap, bytes).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!("cannot release the pages of {name}: {e}"),
            ))
        })?;
        Ok(result)
    }

    /// The whole tensor `name` as f32 in the Hugging Face order, with its
    /// shape. An integer tensor is widened to f32.
    ///
    /// # Errors
    ///
    /// As [`read_raw`](Self::read_raw), or a shape that is not a matrix for
    /// a q4 tensor.
    pub fn read_tensor_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), LoaderError> {
        self.read_raw(name, |bytes, entry| {
            let (rows, cols) = entry.stored_matrix()?;
            Ok((
                decode_matrix(entry.encoding, bytes, rows, cols),
                entry.shape.clone(),
            ))
        })?
    }

    /// Rows `first..first + count` of the 4-bit matrix `name` as the words
    /// the GPU kernels read for a `[cols, count]` weight (see
    /// `ferrotensor_backend::q4`): the code words of those rows, then their
    /// scale words. `None` when the tensor is not a 4-bit matrix. The pages
    /// of the tensor are released afterwards, as for [`read_raw`](Self::read_raw).
    ///
    /// # Errors
    ///
    /// As [`read_raw`](Self::read_raw), or [`LoaderError::Pack`] for rows
    /// past the end.
    pub fn read_q4_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q4Rows>, LoaderError> {
        self.read_raw(name, |bytes, entry| {
            let Encoding::Q4 { group } = entry.encoding else {
                return Ok(None);
            };
            let (rows, cols) = entry.stored_matrix()?;
            if first.checked_add(count).is_none_or(|end| end > rows) {
                return Err(bad(format!(
                    "rows {first}..{} of {name} are past its {rows} rows",
                    first.saturating_add(count)
                )));
            }
            // `matrix_bytes` was checked at open: the group divides `cols`.
            let nib_bytes = rows * cols / 8 * 4;
            let codes = &bytes[first * cols / 8 * 4..(first + count) * cols / 8 * 4];
            let scales = &bytes[nib_bytes + first * cols / group * 4
                ..nib_bytes + (first + count) * cols / group * 4];
            let mut words = Vec::with_capacity((codes.len() + scales.len()) / 4);
            extend_u32_le(&mut words, codes);
            extend_u32_le(&mut words, scales);
            Ok(Some(Q4Rows {
                words,
                rows: count,
                cols,
                group,
            }))
        })?
    }

    /// The bytes of [`read_q4_rows`](Self::read_q4_rows) at the start of
    /// `buf`, the rest of it zero, with two `pread`s on the handle of the
    /// experts and not through the map: for a small part of a large matrix
    /// that is read while a token waits. `None` when the tensor is not a 4-bit
    /// matrix, else its group.
    ///
    /// # Errors
    ///
    /// As [`read_q4_rows`](Self::read_q4_rows), or [`LoaderError::Pack`] for a
    /// `buf` that is too short.
    pub fn read_q4_rows_into(
        &self,
        name: &str,
        first: usize,
        count: usize,
        buf: &mut [u8],
    ) -> Result<Option<usize>, LoaderError> {
        let entry = self.entry(name)?;
        let Encoding::Q4 { group } = entry.encoding else {
            return Ok(None);
        };
        let (rows, cols) = entry.stored_matrix()?;
        // `matrix_bytes` was checked at open: the group divides `cols`.
        let (code_bytes, scale_bytes) = (cols / 8 * 4, cols / group * 4);
        if first.checked_add(count).is_none_or(|end| end > rows)
            || count * (code_bytes + scale_bytes) > buf.len()
        {
            return Err(bad(format!(
                "rows {first}+{count} of the {rows} rows of {name} into {} bytes",
                buf.len()
            )));
        }
        let (codes, rest) = buf.split_at_mut(count * code_bytes);
        let (scales, rest) = rest.split_at_mut(count * scale_bytes);
        rest.fill(0);
        let scales_at = rows * code_bytes + first * scale_bytes;
        for (part, at) in [(codes, first * code_bytes), (scales, scales_at)] {
            read_exact_at(&self.expert_file, part, entry.offset + at as u64).map_err(|e| {
                LoaderError::Io(std::io::Error::new(
                    e.kind(),
                    format!("{}: {name}: {e}", self.path.display()),
                ))
            })?;
        }
        Ok(Some(group))
    }

    /// The values of an `i64` tensor.
    ///
    /// # Errors
    ///
    /// As [`read_raw`](Self::read_raw), or [`LoaderError::Pack`] when the
    /// tensor is not stored as `i64`.
    pub fn read_i64(&self, name: &str) -> Result<Vec<i64>, LoaderError> {
        self.read_raw(name, |bytes, entry| {
            if entry.encoding != Encoding::I64 {
                return Err(bad(format!("{name} is not an i64 tensor")));
            }
            #[cfg(target_endian = "little")]
            if let Ok(slice) = bytemuck::try_cast_slice::<u8, i64>(bytes) {
                return Ok(slice.to_vec());
            }
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect())
        })?
    }

    /// Rows `first..first + count` of the matrix `name` as f32, row-major,
    /// read with `pread` (one read for the codes and one for the scales of a
    /// q4 matrix): the way the embedding and the n-gram table are used.
    ///
    /// # Errors
    ///
    /// [`LoaderError::MissingWeight`], [`LoaderError::Pack`] for a tensor
    /// that is not a matrix or rows past its end, or an I/O error.
    pub fn read_rows_f32(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Vec<f32>, LoaderError> {
        let entry = self.entry(name)?;
        let (rows, cols) = entry.matrix()?;
        if first.checked_add(count).is_none_or(|end| end > rows) {
            return Err(bad(format!(
                "rows {first}..{} of {name} are past its {rows} rows",
                first.saturating_add(count)
            )));
        }
        let elems = count * cols;
        let read = |offset: u64, len: usize| -> Result<Vec<u8>, LoaderError> {
            let mut buf = vec![0u8; len];
            read_exact_at(&self.file, &mut buf, offset).map_err(|e| {
                LoaderError::Io(std::io::Error::new(
                    e.kind(),
                    format!("{}: {name}: {e}", self.path.display()),
                ))
            })?;
            Ok(buf)
        };
        let values = match entry.encoding {
            Encoding::Q4 { group } => {
                // `matrix_bytes` was checked at open: the group divides `cols`.
                let nib_bytes = rows * cols / 8 * 4;
                let codes = read(entry.offset + (first * cols / 8 * 4) as u64, elems / 8 * 4)?;
                let scales = read(
                    entry.offset + (nib_bytes + first * cols / group * 4) as u64,
                    elems / group * 4,
                )?;
                dequantize_run(&codes, &scales, group, elems)
            }
            other => {
                let width = (entry.bytes as usize) / (rows * cols);
                let bytes = read(entry.offset + (first * cols * width) as u64, elems * width)?;
                decode_matrix(other, &bytes, count, cols)
            }
        };
        Ok(values)
    }

    /// The experts of layer `layer`, in the order of their entries in the
    /// file: with a hot map, the most used first.
    pub fn expert_order(&self, layer: usize) -> Option<&[u32]> {
        self.experts.order.get(layer).map(Vec::as_slice)
    }

    /// Offset in the file of an expert entry.
    pub fn expert_offset(&self, layer: usize, expert: usize) -> Option<u64> {
        self.experts.offsets.get(layer)?.get(expert).copied()
    }

    /// Whether [`read_expert_staged`](Self::read_expert_staged) bypasses the
    /// page cache (macOS only).
    pub fn staged_reads_are_uncached(&self) -> bool {
        self.uncached
    }

    /// A buffer for [`read_expert_staged`](Self::read_expert_staged).
    pub fn staging_buffer(&self) -> StagingBuf {
        StagingBuf::new(self.experts.geometry.entry_bytes)
    }

    /// Reads the entry of an expert into `staging` with one `pread` of a
    /// length rounded up to 16 KiB into the aligned buffer, on a handle that
    /// skips the page cache where the system allows it. Safe to call from
    /// several threads.
    ///
    /// # Errors
    ///
    /// [`LoaderError::Pack`] for an expert the pack does not have or a buffer
    /// made for another entry size, or an I/O error.
    pub fn read_expert_staged(
        &self,
        layer: usize,
        expert: usize,
        staging: &mut StagingBuf,
    ) -> Result<(), LoaderError> {
        let entry = self.experts.geometry.entry_bytes;
        if staging.entry_bytes() != entry {
            return Err(bad(format!(
                "an expert entry is {entry} bytes, the staging buffer holds {}",
                staging.entry_bytes()
            )));
        }
        self.read_around_cache(layer, expert, staging.region_mut())
    }

    /// [`read_expert_staged`](Self::read_expert_staged) into memory of the
    /// caller, as long as the entry. The read goes around the page cache only
    /// when `buf` is aligned to a page and a whole number of pages long.
    ///
    /// # Errors
    ///
    /// As [`read_expert`](Self::read_expert). After an error `buf` holds any
    /// bytes.
    pub fn read_expert_into(
        &self,
        layer: usize,
        expert: usize,
        buf: &mut [u8],
    ) -> Result<(), LoaderError> {
        let entry = self.experts.geometry.entry_bytes;
        if buf.len() != entry {
            return Err(bad(format!(
                "an expert entry is {entry} bytes, the buffer {}",
                buf.len()
            )));
        }
        self.read_around_cache(layer, expert, buf)
    }

    /// Reads the entry of an expert to the start of `region`, which is at
    /// least as long, through the handle that skips the page cache.
    fn read_around_cache(
        &self,
        layer: usize,
        expert: usize,
        region: &mut [u8],
    ) -> Result<(), LoaderError> {
        let offset = self
            .expert_offset(layer, expert)
            .ok_or_else(|| bad(format!("the pack has no expert {expert} in layer {layer}")))?;
        let entry = self.experts.geometry.entry_bytes;
        let io = |e: std::io::Error| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "{}: expert {expert} of layer {layer}: {e}",
                    self.path.display()
                ),
            ))
        };
        // The rounded length can pass the end of the file for the last
        // entry: read what is there and ask for the entry's own bytes only.
        let mut done = 0usize;
        while done < entry {
            let n = read_at(&self.expert_file, &mut region[done..], offset + done as u64)
                .map_err(io)?;
            if n == 0 {
                return Err(io(std::io::ErrorKind::UnexpectedEof.into()));
            }
            done += n;
        }
        Ok(())
    }

    /// Reads the entry of an expert into `buf` with one `pread`.
    ///
    /// # Errors
    ///
    /// [`LoaderError::Pack`] for an expert the pack does not have or a `buf`
    /// that is not [`ExpertGeometry::entry_bytes`] long, or an I/O error.
    pub fn read_expert(
        &self,
        layer: usize,
        expert: usize,
        buf: &mut [u8],
    ) -> Result<(), LoaderError> {
        let offset = self
            .expert_offset(layer, expert)
            .ok_or_else(|| bad(format!("the pack has no expert {expert} in layer {layer}")))?;
        if buf.len() != self.experts.geometry.entry_bytes {
            return Err(bad(format!(
                "an expert entry is {} bytes, the buffer {}",
                self.experts.geometry.entry_bytes,
                buf.len()
            )));
        }
        read_exact_at(&self.file, buf, offset).map_err(|e| {
            LoaderError::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "{}: expert {expert} of layer {layer}: {e}",
                    self.path.display()
                ),
            ))
        })
    }
}

type Classified = (
    HashMap<String, TensorEntry>,
    HashMap<String, (usize, usize)>,
    ExpertTable,
    PackInfo,
);

fn refuse<T>(message: String) -> Result<T, PackError> {
    Err(PackError(message))
}

/// Sorts the index entries into tensors, experts and blobs and checks each.
fn classify(entries: &[IndexEntry], mmap: &Mmap) -> Result<Classified, PackError> {
    let mut tensors = HashMap::new();
    let mut blobs = HashMap::new();
    let mut experts: Vec<(usize, usize, &IndexEntry, Encoding)> = Vec::new();
    for entry in entries {
        if entry.store != "tail" {
            return refuse(format!(
                "index entry {} is in the GGUF region: this is not a Qwen4 pack",
                entry.name
            ));
        }
        let offset = usize::try_from(entry.offset).or_else(|_| refuse("offset too big".into()))?;
        let len = usize::try_from(entry.bytes).or_else(|_| refuse("length too big".into()))?;
        if entry.role == "blob" && entry.layout == "raw" {
            blobs.insert(entry.name.clone(), (offset, len));
            continue;
        }
        if entry.role != "base" {
            return refuse(format!(
                "index entry {} has the role {}, which a Qwen4 pack does not use",
                entry.name, entry.role
            ));
        }
        if let Some(encoding) = Encoding::of_expert(&entry.layout) {
            let Some((layer, expert)) = parse_expert_name(&entry.name) else {
                return refuse(format!("{} is not the name of an expert", entry.name));
            };
            if entry.offset % PACK_ALIGNMENT as u64 != 0 {
                return refuse(format!(
                    "expert entry {} starts at {}, which is not a multiple of {PACK_ALIGNMENT}",
                    entry.name, entry.offset
                ));
            }
            experts.push((layer, expert, entry, encoding));
            continue;
        }
        let Some(encoding) = Encoding::of_tensor(&entry.layout, &entry.dtype) else {
            return refuse(format!(
                "index entry {} has the layout {} with the dtype {}, which this reader does not know",
                entry.name, entry.layout, entry.dtype
            ));
        };
        let expected = match (encoding, entry.shape.len()) {
            (Encoding::Q4 { .. }, 0 | 1) => None,
            (Encoding::Q4 { .. }, n) => {
                let lead: usize = entry.shape[..n - 1].iter().product();
                encoding.matrix_bytes(lead, entry.shape[n - 1])
            }
            (_, _) => {
                let numel = entry
                    .shape
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d));
                numel.and_then(|n| n.checked_mul(encoding.matrix_bytes(1, 1)?))
            }
        };
        if expected != Some(len) {
            return refuse(format!(
                "index entry {} holds {} bytes, which its shape {:?} in the layout {} does not give",
                entry.name, entry.bytes, entry.shape, entry.layout
            ));
        }
        let tensor = TensorEntry {
            name: entry.name.clone(),
            shape: entry.shape.clone(),
            encoding,
            offset: entry.offset,
            bytes: entry.bytes,
        };
        if tensors.insert(entry.name.clone(), tensor).is_some() {
            return refuse(format!("the index holds {} twice", entry.name));
        }
    }
    let Some(&(start, len)) = blobs.get(INFO_BLOB) else {
        return refuse(format!(
            "the file has no {INFO_BLOB} blob: it is not a Qwen4 pack"
        ));
    };
    let json = mmap
        .get(start..start + len)
        .ok_or_else(|| PackError(format!("{INFO_BLOB} lies outside the file")))?;
    let info = parse_info(json)?;
    if info.format != INFO_FORMAT || info.version > INFO_VERSION {
        return refuse(format!(
            "{INFO_BLOB} says {} version {}; this reader reads {INFO_FORMAT} version {INFO_VERSION}",
            info.format, info.version
        ));
    }
    let table = expert_table(&experts, &info)?;
    Ok((tensors, blobs, table, info))
}

/// Reads the [`INFO_BLOB`].
fn parse_info(json: &[u8]) -> Result<PackInfo, PackError> {
    serde_json::from_slice(json).map_err(|e| PackError(format!("{INFO_BLOB} is not valid: {e}")))
}

/// Checks that the expert entries are the same everywhere and number
/// `0..experts` in each of the layers `0..layers`, and builds the table.
fn expert_table(
    found: &[(usize, usize, &IndexEntry, Encoding)],
    info: &PackInfo,
) -> Result<ExpertTable, PackError> {
    let Some(&(_, _, first, encoding)) = found.first() else {
        return refuse("the pack holds no expert".into());
    };
    let &[inter, hidden] = &first.shape[..] else {
        return refuse(format!(
            "expert entry {} has the shape {:?}",
            first.name, first.shape
        ));
    };
    let geometry = ExpertGeometry {
        layers: info.layers,
        experts: info.experts,
        hidden,
        inter,
        encoding,
        entry_bytes: usize::try_from(first.bytes).or_else(|_| refuse("length too big".into()))?,
    };
    if geometry.sections().is_none() {
        return refuse(format!(
            "expert entry {} of {} bytes does not hold the three matrices of {inter} x {hidden}",
            first.name, first.bytes
        ));
    }
    if (info.hidden, info.inter) != (hidden, inter) || found.len() != info.layers * info.experts {
        return refuse(format!(
            "{INFO_BLOB} says {} layers of {} experts ({} x {}), the index holds {} experts ({inter} x {hidden})",
            info.layers, info.experts, info.inter, info.hidden, found.len()
        ));
    }
    let mut offsets = vec![vec![u64::MAX; info.experts]; info.layers];
    for &(layer, expert, entry, enc) in found {
        if enc != encoding || entry.shape != first.shape || entry.bytes != first.bytes {
            return refuse(format!(
                "expert entry {} differs from {} in layout, shape or length",
                entry.name, first.name
            ));
        }
        let slot = offsets
            .get_mut(layer)
            .and_then(|l| l.get_mut(expert))
            .ok_or_else(|| {
                PackError(format!(
                    "expert entry {} is outside {} layers of {} experts",
                    entry.name, info.layers, info.experts
                ))
            })?;
        if *slot != u64::MAX {
            return refuse(format!("the index holds {} twice", entry.name));
        }
        *slot = entry.offset;
    }
    let order = offsets
        .iter()
        .map(|layer| {
            let mut ids: Vec<u32> = (0..layer.len()).map(|e| e as u32).collect();
            ids.sort_by_key(|e| layer[*e as usize]);
            ids
        })
        .collect();
    Ok(ExpertTable {
        geometry,
        offsets,
        order,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_backend::q4::{dequantize, quantize_rows};

    #[test]
    fn an_info_blob_that_is_not_json_names_the_parse_error() {
        let err = parse_info(b"{\"format\": ").unwrap_err().to_string();
        assert!(
            err.starts_with(&format!("{INFO_BLOB} is not valid: EOF while parsing")),
            "{err}"
        );
    }

    #[test]
    fn layouts_name_their_encoding_and_back() {
        for (encoding, layout, expert, dtype) in [
            (
                Encoding::Q4 { group: 64 },
                "q4_g64",
                Some("q4_g64_expert"),
                "u32",
            ),
            (
                Encoding::Q4 { group: 16 },
                "q4_g16",
                Some("q4_g16_expert"),
                "u32",
            ),
            (Encoding::F16, "f16_nk", Some("f16_expert"), "f16"),
            (Encoding::F32, "f32", None, "f32"),
            (Encoding::I64, "raw", None, "i64"),
        ] {
            assert_eq!(encoding.layout(), layout);
            assert_eq!(encoding.expert_layout().as_deref(), expert);
            assert_eq!(encoding.dtype(), dtype);
            assert_eq!(Encoding::of_tensor(layout, dtype), Some(encoding));
            if let Some(expert) = expert {
                assert_eq!(Encoding::of_expert(expert), Some(encoding));
            }
        }
        // A group the q4 format has no kernel for is not a layout.
        assert_eq!(Encoding::of_tensor("q4_g48", "u32"), None);
        assert_eq!(Encoding::of_tensor("q4_g64", "f16"), None);
        assert_eq!(Encoding::of_expert("q4_g64"), None);
        assert_eq!(Encoding::of_expert("q4_gx_expert"), None);
    }

    #[test]
    fn only_pack_layouts_are_told_from_the_llama_ones() {
        for yes in ["q4_g64", "q4_g16_expert", "f16_expert"] {
            assert!(is_q4_pack_layout(yes), "{yes}");
        }
        for no in ["f16_kn", "f32", "raw", "q4_g7", "q4_g7_expert", ""] {
            assert!(!is_q4_pack_layout(no), "{no}");
        }
    }

    #[test]
    fn expert_names_round_trip() {
        assert_eq!(expert_name(3, 255), "model.layers.3.mlp.experts.255");
        assert_eq!(parse_expert_name(&expert_name(39, 255)), Some((39, 255)));
        for no in [
            "model.layers.3.mlp.experts.x",
            "model.layers.3.mlp.experts.",
            "model.layers.3.mlp.gate.weight",
            "layers.3.mlp.experts.1",
        ] {
            assert_eq!(parse_expert_name(no), None, "{no}");
        }
    }

    #[test]
    fn the_embedding_and_the_n_gram_table_are_streamed() {
        assert!(is_streamed("model.embed_tokens.weight"));
        assert!(is_streamed(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_9.weight"
        ));
        assert!(!is_streamed("lm_head.weight"));
        assert!(!is_streamed("model.layers.1.mlp.gate.weight"));
    }

    #[test]
    fn matrix_sizes_follow_the_encoding() {
        // 64 x 128 at g64: 1024 code words, 128 scale words.
        assert_eq!(Encoding::Q4 { group: 64 }.matrix_bytes(64, 128), Some(4608));
        assert_eq!(Encoding::F16.matrix_bytes(3, 5), Some(30));
        assert_eq!(Encoding::F32.matrix_bytes(3, 5), Some(60));
        assert_eq!(Encoding::I64.matrix_bytes(3, 5), Some(120));
        // A group of 64 would cross the end of a row of 96.
        assert_eq!(Encoding::Q4 { group: 64 }.matrix_bytes(4, 96), None);
        assert!(Encoding::Q4 { group: 32 }.matrix_bytes(4, 96).is_some());
        assert_eq!(Encoding::F16.matrix_bytes(0, 5), None);
        assert_eq!(Encoding::F32.matrix_bytes(usize::MAX, 2), None);
    }

    fn values(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect()
    }

    /// `dequantize_run` is the arithmetic of `q4::dequantize` over the
    /// storage order of the matrix.
    #[test]
    fn a_run_decodes_as_the_host_dequantization() {
        let (rows, cols) = (6, 64);
        for group in [16, 32, 64] {
            let g = Q4Group::new(group).unwrap();
            let words = quantize_rows(&values(rows * cols), rows, cols, g).unwrap();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let logical = dequantize(&words, cols, rows, g);
            let want: Vec<f32> = (0..rows * cols)
                .map(|i| logical[(i % cols) * rows + i / cols])
                .collect();
            let nib = rows * cols / 8 * 4;
            let (codes, scales) = bytes.split_at(nib);
            assert_eq!(
                dequantize_run(codes, scales, group, rows * cols),
                want,
                "g{group}"
            );
            assert_eq!(
                decode_matrix(Encoding::Q4 { group }, &bytes, rows, cols),
                want,
                "g{group}"
            );
            // A run that starts at a row: its codes and scales start there.
            let from = 2 * cols;
            let codes = &codes[from / 8 * 4..(from + cols) / 8 * 4];
            let scales = &scales[from / group * 4..(from + cols) / group * 4];
            assert_eq!(
                dequantize_run(codes, scales, group, cols),
                want[from..from + cols],
                "g{group} row"
            );
        }
    }

    #[test]
    fn dequantize_run_matches_scalar_reference_for_partial_groups() {
        let scalar_ref = |codes: &[u8], scales: &[u8], group: usize, elems: usize| -> Vec<f32> {
            let words = codes.as_chunks::<4>().0;
            let scale_words = scales.as_chunks::<4>().0;
            let mut out = Vec::with_capacity(elems);
            for s in 0..elems {
                let word = words.get(s / 8).map_or(0, |w| u32::from_le_bytes(*w));
                let q = (word >> (4 * (s % 8))) & 15;
                let sm = scale_words
                    .get(s / group)
                    .map_or(0, |w| u32::from_le_bytes(*w));
                let scale = half::f16::from_bits(sm as u16).to_f32();
                let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
                out.push((q as f32) * scale + min);
            }
            out
        };
        let words = quantize_rows(&values(4 * 64), 4, 64, Q4Group::new(16).unwrap()).unwrap();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (codes, scales) = bytes.split_at(4 * 64 / 8 * 4);
        for group in [16, 32, 64] {
            for elems in [0, 1, 7, 8, 13, 16, 31, 64, 131, 256] {
                let got = dequantize_run(codes, scales, group, elems);
                let want = scalar_ref(codes, scales, group, elems);
                assert_eq!(got, want, "group={group}, elems={elems}");
            }
        }
    }

    #[test]
    fn plain_encodings_decode_exactly() {
        let f16: Vec<u8> = [1.5f32, -2.0, 0.25]
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        assert_eq!(decode_matrix(Encoding::F16, &f16, 1, 3), [1.5, -2.0, 0.25]);
        let mut unaligned_f32 = vec![0u8; 1];
        for v in [0.1f32, -7.0] {
            unaligned_f32.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            decode_matrix(Encoding::F32, &unaligned_f32[1..], 2, 1),
            [0.1, -7.0]
        );
        let f32s: Vec<u8> = [0.1f32, -7.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(decode_matrix(Encoding::F32, &f32s, 2, 1), [0.1, -7.0]);
        let ints: Vec<u8> = [5i64, -3].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode_matrix(Encoding::I64, &ints, 1, 2), [5.0, -3.0]);
        let mut unaligned_i64 = vec![0u8; 1];
        for v in [5i64, -3] {
            unaligned_i64.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(
            decode_matrix(Encoding::I64, &unaligned_i64[1..], 1, 2),
            [5.0, -3.0]
        );
    }

    /// The matrices of an entry start on 256 bytes and the entry ends on 256.
    #[test]
    fn the_sections_of_an_entry_are_padded() {
        let geometry = |hidden, inter, encoding: Encoding| {
            let mut end = 0usize;
            for (r, c) in [(inter, hidden), (inter, hidden), (hidden, inter)] {
                end = (end + encoding.matrix_bytes(r, c).unwrap()).next_multiple_of(SECTION_ALIGN);
            }
            ExpertGeometry {
                layers: 1,
                experts: 1,
                hidden,
                inter,
                encoding,
                entry_bytes: end,
            }
        };
        let g = geometry(128, 16, Encoding::Q4 { group: 16 });
        let sections = g.sections().unwrap();
        assert_eq!(
            sections.map(|s| (s.rows, s.cols)),
            [(16, 128), (16, 128), (128, 16)]
        );
        for s in sections {
            assert_eq!(s.offset % SECTION_ALIGN, 0);
            assert_eq!(
                s.bytes,
                Encoding::Q4 { group: 16 }
                    .matrix_bytes(s.rows, s.cols)
                    .unwrap()
            );
        }
        assert_eq!(
            sections[1].offset,
            sections[0].bytes.next_multiple_of(SECTION_ALIGN)
        );
        assert_eq!(g.entry_bytes % SECTION_ALIGN, 0);
        // A length that is not the padded one is not this geometry.
        let wrong = ExpertGeometry {
            entry_bytes: g.entry_bytes + SECTION_ALIGN,
            ..g
        };
        assert!(wrong.sections().is_none());
        assert!(g.decode_section(&vec![0; g.entry_bytes], 3).is_none());
        assert!(g.decode_section(&[0; 8], 0).is_none());
    }
}
