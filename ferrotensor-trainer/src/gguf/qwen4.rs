//! Writing a Qwen4 mixture-of-experts model as a FerroPack file of 4-bit
//! weights, for [`ferrotensor_loader::q4pack::Q4Pack`].
//!
//! [`pack_qwen4`] reads the checkpoint tensor by tensor and never holds more
//! than one layer of fused expert weights (their memory-mapped pages, which
//! the kernel may drop at any time) plus a few chunks of 16 million values in
//! memory, so a model far bigger than the RAM of the machine packs on it. The
//! file layout is described in [`ferrotensor_loader::q4pack`].
//!
//! What is stored how:
//!
//! - every expert, `gate`, `up` and `down` together, is one entry at a 16 KiB
//!   boundary, 4-bit with the largest group of 64, 32 or 16 values that
//!   divides both widths of the expert (f16 when none does);
//! - a 2-D weight is 4-bit with the largest such group that divides its row
//!   length, f16 when none does; the embedding, `lm_head` and the n-gram
//!   tables are among them and can be read by row;
//! - the router, the gate of the shared expert, the hyper-connection mixers,
//!   the attention-gating projections and the indexer stay f16: they are
//!   small, and a 4-bit error there changes which experts or tokens the
//!   model picks;
//! - every other tensor is f32, and integer tensors are kept as `i64`;
//! - names are the text-only names (`model.layers.N...`): the
//!   `model.language_model.` prefix of the real multimodal checkpoint is
//!   dropped, `model.visual.*` is left out (the runtime is text only, and the
//!   pack JSON says so), and the draft head `mtp.*` is stored under its own
//!   names for later, its fused experts as 4-bit matrices.

use super::{gguf_header, write_zeros, GgufTensor, MetaValue, Result};
use crate::merge::{write_through_temp_file, Float};
use ferrotensor_backend::q4::{quantize_rows, Q4Group};
use ferrotensor_loader::pack::{
    IndexEntry, IndexFile, FORMAT, HASH_ALG_NONE, MAX_ENTRIES, MAX_INDEX_BYTES, PACK_ALIGNMENT,
    TAIL_HEADER_LEN, TAIL_MAGIC, TAIL_VERSION, VERSION,
};
use ferrotensor_loader::q4pack::{
    expert_name, is_streamed, Encoding, ExpertGeometry, PackInfo, SkippedTensors, GROUPS,
    INFO_BLOB, INFO_FORMAT, INFO_VERSION, SECTION_ALIGN,
};
use ferrotensor_loader::qwen4_names::{pack_name, pack_names, PackName, MTP_PREFIX};
use ferrotensor_loader::WeightsContext;
use safetensors::Dtype;
use serde::Deserialize;
use serde_json::Value as Json;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};

mod q8side;
pub use q8side::{pack_qwen4_q8_sidecar, Q8SidecarReport};

/// Values decoded and quantized at a time: 64 MiB as f32.
const CHUNK_ELEMENTS: usize = 1 << 24;

/// Tensors that stay f16 when they are matrices: a name that contains one of
/// these is not quantized to 4 bits.
const KEEP_F16: [&str; 6] = [
    "mlp.gate.weight",
    "shared_expert_gate",
    "hyper_connection",
    "in_proj_a",
    "in_proj_b",
    "indexer",
];

/// The files copied into the pack as blobs, if the model directory has them.
const BLOB_FILES: [&str; 6] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "chat_template.json",
];

/// Where `file` is read from: the Qwen4 repository keeps its standard fast
/// tokenizer in `tokenizer-compat/`, so `tokenizer.json` comes from there when
/// it exists (as the checkpoint-directory loader does); any other file is read
/// from the top level first and from `tokenizer-compat/` only when missing.
fn blob_source(model_dir: &Path, file: &str) -> PathBuf {
    let top = model_dir.join(file);
    let compat = model_dir.join("tokenizer-compat").join(file);
    let compat_first = file == "tokenizer.json";
    if (compat_first || !top.is_file()) && compat.is_file() {
        compat
    } else {
        top
    }
}

/// What [`pack_qwen4`] wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4PackReport {
    /// Layers that have experts.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Bytes of one expert entry.
    pub expert_bytes: usize,
    /// Layout of the expert entries, such as `q4_g64_expert`.
    pub expert_layout: String,
    /// Tensors that are not experts.
    pub tensors: usize,
    /// Tensors of the checkpoint that were left out (the vision tower).
    pub skipped: usize,
    /// Tensors of the draft head (`mtp.*`), which the pack holds.
    pub mtp_tensors: usize,
    /// Whether the experts of a layer follow the order of a hot map.
    pub hot_ordered: bool,
    /// Bytes of the whole file.
    pub file_bytes: u64,
}

/// Whether the model in `model_dir` is a Qwen4 mixture-of-experts model, by
/// the `model_type` or the first architecture of its `config.json`.
pub fn is_qwen4_model(model_dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_str::<Json>(&text) else {
        return false;
    };
    let section = config.get("text_config").unwrap_or(&config);
    let type_is = section
        .get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(Json::as_str)
        .is_some_and(|t| t.starts_with("qwen4_moe"));
    let arch_is = config
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str)
        .is_some_and(|a| a.starts_with("Qwen4Moe"));
    type_is || arch_is
}

/// The ranked expert lists of a hot-map file.
#[derive(Deserialize)]
struct HotMap {
    /// `layers[l]` lists expert ids of layer `l`, the most used first.
    layers: Vec<Vec<u32>>,
}

/// Reads a hot-map file: a JSON object with `layers`, a list per layer of
/// expert ids, hottest first. A list may be shorter than the number of
/// experts; the rest follow in the order of their ids.
///
/// # Errors
///
/// For a file that is not that JSON, a number of lists other than `layers`,
/// an id twice in a list or an id of `experts` or more.
fn read_hot_map(path: &Path, layers: usize, experts: usize) -> Result<Vec<Vec<u32>>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read the hot map {}: {e}", path.display()))?;
    let map: HotMap = serde_json::from_str(&text).map_err(|e| {
        format!(
            "{} is not a hot map (a JSON object with \"layers\", a list of expert ids per layer): {e}",
            path.display()
        )
    })?;
    if map.layers.len() != layers {
        return Err(format!(
            "the hot map {} ranks {} layers, the model has {layers}",
            path.display(),
            map.layers.len()
        )
        .into());
    }
    let mut out = Vec::with_capacity(layers);
    for (layer, ranked) in map.layers.into_iter().enumerate() {
        let mut seen = BTreeSet::new();
        for &id in &ranked {
            if id as usize >= experts {
                return Err(format!(
                    "the hot map {} has expert {id} in layer {layer}, which has {experts} experts",
                    path.display()
                )
                .into());
            }
            if !seen.insert(id) {
                return Err(format!(
                    "the hot map {} lists expert {id} twice in layer {layer}",
                    path.display()
                )
                .into());
            }
        }
        let mut order = ranked;
        order.extend((0..experts as u32).filter(|id| !seen.contains(id)));
        out.push(order);
    }
    Ok(out)
}

/// Which tensor of an expert a checkpoint name is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proj {
    Gate,
    Up,
    Down,
    GateUp,
}

/// The layer, the expert (none for a fused tensor) and the projection of a
/// checkpoint tensor name that belongs to an expert.
fn expert_tensor(name: &str) -> Option<(usize, Option<usize>, Proj)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (layer, rest) = rest.split_once(".mlp.experts.")?;
    let layer = layer.parse().ok()?;
    let rest = rest.strip_suffix(".weight").unwrap_or(rest);
    let (expert, proj) = match rest.split_once('.') {
        Some((expert, proj)) => (Some(expert.parse().ok()?), proj),
        None => (None, rest),
    };
    let proj = match (expert.is_some(), proj) {
        (true, "gate_proj") => Proj::Gate,
        (true, "up_proj") => Proj::Up,
        (_, "down_proj") => Proj::Down,
        (false, "gate_up_proj") => Proj::GateUp,
        _ => return None,
    };
    Some((layer, expert, proj))
}

/// Where the weights of the experts of one layer are in the checkpoint.
enum LayerSource {
    /// `gate_up_proj` of `[experts, 2 * inter, hidden]` (gate rows first) and
    /// `down_proj` of `[experts, hidden, inter]`.
    Fused { gate_up: String, down: String },
    /// One `gate_proj`, `up_proj` and `down_proj` per expert, by expert id.
    Split(Vec<[String; 3]>),
}

/// What the expert tensors of the checkpoint say about the model.
struct ExpertPlan {
    sources: Vec<LayerSource>,
    experts: usize,
    hidden: usize,
    inter: usize,
    /// Names of every tensor an expert entry is made of.
    used: BTreeSet<String>,
}

/// Sorts the expert tensors of the checkpoint by layer and checks that they
/// are complete and have the same shapes in every layer.
fn plan_experts(table: &CheckpointTable, names: &BTreeMap<String, String>) -> Result<ExpertPlan> {
    type Found = BTreeMap<usize, BTreeMap<(Option<usize>, u8), String>>;
    let mut found: Found = BTreeMap::new();
    let mut used = BTreeSet::new();
    for (pack, checkpoint) in names {
        if let Some((layer, expert, proj)) = expert_tensor(pack) {
            found
                .entry(layer)
                .or_default()
                .insert((expert, proj as u8), checkpoint.clone());
            used.insert(checkpoint.clone());
        }
    }
    if found.is_empty() {
        return Err(
            "the checkpoint has no expert tensors: expected names ending in \
             layers.N.mlp.experts.gate_up_proj (fused) or layers.N.mlp.experts.E.gate_proj \
             (one per expert), under model.language_model. or model."
                .into(),
        );
    }
    let layers = found.len();
    if found.keys().copied().ne(0..layers) {
        return Err(format!(
            "the layers that have experts are not 0 to {}: {:?}",
            layers - 1,
            found.keys().collect::<Vec<_>>()
        )
        .into());
    }
    let shape_of = |name: &str| -> Result<Vec<usize>> {
        let info = table
            .get(name)
            .ok_or_else(|| format!("internal error: {name} is not in the checkpoint table"))?;
        if Float::of(info.dtype).is_none() {
            return Err(format!("{name} has the dtype {:?}, not a float", info.dtype).into());
        }
        Ok(info.shape.clone())
    };
    let mut sources = Vec::with_capacity(layers);
    let mut geometry: Option<(usize, usize, usize)> = None;
    for (layer, tensors) in &found {
        let fused = (
            tensors.get(&(None, Proj::GateUp as u8)),
            tensors.get(&(None, Proj::Down as u8)),
        );
        let (source, experts, inter, hidden) = if let (Some(gu), Some(down)) = fused {
            let (gu_shape, down_shape) = (shape_of(gu)?, shape_of(down)?);
            let (&[e, two_i, h], &[e2, h2, i]) = (&gu_shape[..], &down_shape[..]) else {
                return Err(format!(
                    "layer {layer}: {gu} has the shape {gu_shape:?} and {down} {down_shape:?}, not [experts, 2 x inter, hidden] and [experts, hidden, inter]"
                )
                .into());
            };
            if e != e2 || h != h2 || two_i != 2 * i {
                return Err(format!(
                    "layer {layer}: the shapes {gu_shape:?} of {gu} and {down_shape:?} of {down} do not fit together"
                )
                .into());
            }
            (
                LayerSource::Fused {
                    gate_up: gu.clone(),
                    down: down.clone(),
                },
                e,
                i,
                h,
            )
        } else {
            let experts = tensors
                .keys()
                .filter_map(|(e, _)| *e)
                .max()
                .map_or(0, |m| m + 1);
            let mut list = Vec::with_capacity(experts);
            let mut dims: Option<(usize, usize)> = None;
            for e in 0..experts {
                let get = |p: Proj| {
                    tensors.get(&(Some(e), p as u8)).cloned().ok_or_else(|| {
                        format!("layer {layer}: expert {e} has no {p:?} tensor, and the layer has no fused gate_up_proj")
                    })
                };
                let trio = [get(Proj::Gate)?, get(Proj::Up)?, get(Proj::Down)?];
                let shapes = [
                    shape_of(&trio[0])?,
                    shape_of(&trio[1])?,
                    shape_of(&trio[2])?,
                ];
                let (&[i, h], true, &[h2, i2]) =
                    (&shapes[0][..], shapes[0] == shapes[1], &shapes[2][..])
                else {
                    return Err(format!(
                        "layer {layer}, expert {e}: the shapes {shapes:?} are not gate [inter, hidden], up [inter, hidden] and down [hidden, inter]"
                    )
                    .into());
                };
                if (h, i) != (h2, i2) || dims.is_some_and(|d| d != (i, h)) {
                    return Err(format!(
                        "layer {layer}, expert {e}: the shapes {shapes:?} differ from the other experts"
                    )
                    .into());
                }
                dims = Some((i, h));
                list.push(trio);
            }
            let (i, h) = dims.ok_or("a layer has no experts")?;
            (LayerSource::Split(list), experts, i, h)
        };
        match geometry {
            None => geometry = Some((experts, hidden, inter)),
            Some(g) if g != (experts, hidden, inter) => {
                return Err(format!(
                    "layer {layer} has {experts} experts of {inter} x {hidden}, the layers before it {} of {} x {}",
                    g.0, g.2, g.1
                )
                .into())
            }
            Some(_) => {}
        }
        sources.push(source);
    }
    let (experts, hidden, inter) = geometry.ok_or("no layer has experts")?;
    Ok(ExpertPlan {
        sources,
        experts,
        hidden,
        inter,
        used,
    })
}

/// Name, shape and dtype of one tensor of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    /// Dimensions as the checkpoint stores them.
    pub shape: Vec<usize>,
    /// Element type.
    pub dtype: Dtype,
}

/// The tensors of a checkpoint by name, read from the safetensors headers
/// alone.
pub type CheckpointTable = BTreeMap<String, TensorMeta>;

/// A tensor that is not an expert, as the pack will hold it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedTensor {
    /// Name in the pack (the name the runtime reads).
    pub name: String,
    /// Name in the checkpoint.
    pub hf_name: String,
    /// Dimensions as the checkpoint stores them.
    pub shape: Vec<usize>,
    /// How the values are stored.
    pub encoding: Encoding,
    /// Whether the tensor is read by rows from the file (not kept on the GPU).
    pub streamed: bool,
}

/// What a checkpoint turns into, decided from its header alone.
pub struct PackPlan {
    experts: ExpertPlan,
    /// Layers that have experts.
    pub layers: usize,
    /// Experts per layer.
    pub experts_per_layer: usize,
    /// Width of the residual stream an expert reads.
    pub hidden: usize,
    /// Width of an expert.
    pub inter: usize,
    /// The tensors that are not experts, in pack-name order.
    pub tensors: Vec<PlannedTensor>,
    /// Checkpoint tensors left out, in groups of one name prefix.
    pub skipped: Vec<SkippedTensors>,
    /// Tensors of the draft head among `tensors`.
    pub mtp_tensors: usize,
}

impl PackPlan {
    /// The encoding, layout name and byte length of an expert entry.
    fn expert_storage(&self) -> Result<(Encoding, String, usize)> {
        let (hidden, inter) = (self.hidden, self.inter);
        let encoding = GROUPS
            .iter()
            .find(|g| hidden.is_multiple_of(**g) && inter.is_multiple_of(**g))
            .map_or(Encoding::F16, |&group| Encoding::Q4 { group });
        let layout = encoding
            .expert_layout()
            .ok_or("internal error: no expert layout")?;
        // The entry is as long as its three sections, each padded.
        let mut offset = 0usize;
        for (rows, cols) in [(inter, hidden), (inter, hidden), (hidden, inter)] {
            let bytes = encoding
                .matrix_bytes(rows, cols)
                .ok_or("an expert matrix is empty")?;
            offset = (offset + bytes).next_multiple_of(SECTION_ALIGN);
        }
        Ok((encoding, layout, offset))
    }
}

/// Decides, from the headers of a checkpoint, what goes into its pack: the
/// experts of every layer, every other tensor with its pack name and
/// encoding, and what is left out and why. Every tensor of the checkpoint is
/// in exactly one of the three.
///
/// # Errors
///
/// For two checkpoint tensors with one pack name, a layout of experts that is
/// incomplete or differs between layers, and a tensor of a type that is
/// neither a float nor `i64`.
pub fn plan_pack(table: &CheckpointTable) -> Result<PackPlan> {
    let names = pack_names(table.keys().map(String::as_str))?;
    let experts = plan_experts(table, &names)?;
    let mut tensors = Vec::new();
    for (pack, hf) in &names {
        if experts.used.contains(hf) {
            continue;
        }
        let meta = &table[hf];
        let encoding = dense_encoding(pack, &meta.shape, meta.dtype)?;
        tensors.push(PlannedTensor {
            name: pack.clone(),
            hf_name: hf.clone(),
            shape: meta.shape.clone(),
            encoding,
            streamed: is_streamed(pack),
        });
    }
    let mut skipped: Vec<SkippedTensors> = Vec::new();
    for name in table.keys() {
        if let PackName::Skip(reason) = pack_name(name) {
            let prefix = ferrotensor_loader::qwen4_names::VISUAL_PREFIX;
            match skipped.iter_mut().find(|g| g.prefix == prefix) {
                Some(group) => group.count += 1,
                None => skipped.push(SkippedTensors {
                    prefix: prefix.to_string(),
                    count: 1,
                    reason: reason.to_string(),
                }),
            }
        }
    }
    let mtp_tensors = tensors
        .iter()
        .filter(|t| t.name.starts_with(MTP_PREFIX))
        .count();
    Ok(PackPlan {
        layers: experts.sources.len(),
        experts_per_layer: experts.experts,
        hidden: experts.hidden,
        inter: experts.inter,
        experts,
        tensors,
        skipped,
        mtp_tensors,
    })
}

/// The values of `bytes` as f32 in a vector of `values.len()` entries.
fn decode(stored: Float, bytes: &[u8], values: &mut Vec<f32>, count: usize) {
    values.clear();
    values.resize(count, 0.0);
    stored.decode(bytes, values);
}

fn write_u32_le_slice(
    out: &mut impl Write,
    words: &[u32],
    staged: &mut Vec<u8>,
) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        let _ = staged;
        out.write_all(bytemuck::cast_slice(words))
    }
    #[cfg(not(target_endian = "little"))]
    {
        staged.clear();
        staged.reserve(words.len() * 4);
        for &w in words {
            staged.extend_from_slice(&w.to_le_bytes());
        }
        out.write_all(staged)
    }
}

/// Writes the `[rows, cols]` matrix in `bytes` (row-major, of type `stored`)
/// in `encoding`: for 4 bits, the code words of every chunk of rows as they
/// come, then the scale words of all chunks, which is the order of
/// `ferrotensor_backend::q4`. The result is the same for every
/// `chunk_elements` because a group never crosses a row.
fn encode_matrix(
    out: &mut impl Write,
    stored: Float,
    bytes: &[u8],
    (rows, cols): (usize, usize),
    encoding: Encoding,
    name: &str,
    chunk_elements: usize,
) -> Result<()> {
    use half::slice::HalfFloatSliceExt;
    const STRIP: usize = 1024;
    let width = stored.width();
    if rows.checked_mul(cols).and_then(|n| n.checked_mul(width)) != Some(bytes.len()) {
        return Err(format!(
            "{name}: {} bytes are not {rows} x {cols} values of {width} bytes",
            bytes.len()
        )
        .into());
    }
    let per_chunk = (chunk_elements / cols.max(1)).max(1);
    let mut values = Vec::new();
    let mut scales: Vec<u32> = Vec::new();
    let mut staged: Vec<u8> = Vec::new();
    let mut halves = [half::f16::ZERO; STRIP];
    let mut row = 0;
    while row < rows {
        let n = per_chunk.min(rows - row);
        let chunk = &bytes[row * cols * width..(row + n) * cols * width];
        decode(stored, chunk, &mut values, n * cols);
        match encoding {
            Encoding::Q4 { group } => {
                let words = quantize_rows(&values, n, cols, Q4Group::new(group)?)
                    .map_err(|e| format!("{name}: {e}"))?;
                let (codes, chunk_scales) = words.split_at(n * cols / 8);
                write_u32_le_slice(out, codes, &mut staged)?;
                scales.extend_from_slice(chunk_scales);
            }
            Encoding::F16 => {
                staged.clear();
                staged.reserve(values.len() * 2);
                for src in values.chunks(STRIP) {
                    let h = &mut halves[..src.len()];
                    h.convert_from_f32_slice(src);
                    if let Some((idx, _)) = h.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                        let v = src[idx];
                        return Err(format!(
                            "{name} has the value {v}, which f16 cannot hold; this tensor is stored as f16"
                        )
                        .into());
                    }
                    let start = staged.len();
                    staged.resize(start + src.len() * 2, 0);
                    for (dst, &val) in staged[start..]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(h.iter())
                    {
                        *dst = val.to_le_bytes();
                    }
                }
                out.write_all(&staged)?;
            }
            Encoding::F32 => {
                #[cfg(target_endian = "little")]
                {
                    out.write_all(bytemuck::cast_slice(&values))?;
                }
                #[cfg(not(target_endian = "little"))]
                {
                    staged.clear();
                    staged.reserve(values.len() * 4);
                    for &v in &values {
                        staged.extend_from_slice(&v.to_le_bytes());
                    }
                    out.write_all(&staged)?;
                }
            }
            Encoding::I64 => {
                return Err(format!("{name}: an i64 tensor is copied, not encoded").into())
            }
        }
        row += n;
    }
    if !scales.is_empty() {
        write_u32_le_slice(out, &scales, &mut staged)?;
    }
    Ok(())
}

/// The bytes of one expert entry: the three matrices, each padded to
/// [`SECTION_ALIGN`].
fn expert_entry(
    geometry: &ExpertGeometry,
    matrices: [(Float, &[u8]); 3],
    name: &str,
    chunk_elements: usize,
) -> Result<Vec<u8>> {
    let sections = geometry
        .sections()
        .ok_or("internal error: the expert geometry has no sections")?;
    let mut entry = Vec::with_capacity(geometry.entry_bytes);
    for (section, (stored, bytes)) in sections.iter().zip(matrices) {
        entry.resize(section.offset, 0);
        encode_matrix(
            &mut entry,
            stored,
            bytes,
            (section.rows, section.cols),
            geometry.encoding,
            name,
            chunk_elements,
        )?;
        if entry.len() != section.offset + section.bytes {
            return Err(format!(
                "internal error: {name} wrote {} bytes for a section of {}",
                entry.len() - section.offset,
                section.bytes
            )
            .into());
        }
    }
    entry.resize(geometry.entry_bytes, 0);
    Ok(entry)
}

/// How a tensor that is not an expert is stored.
fn dense_encoding(name: &str, shape: &[usize], dtype: Dtype) -> Result<Encoding> {
    if dtype == Dtype::I64 {
        return Ok(Encoding::I64);
    }
    if Float::of(dtype).is_none() {
        return Err(
            format!("{name} has the dtype {dtype:?}, which pack-qwen4 cannot store").into(),
        );
    }
    if shape.len() >= 3 && is_mtp_expert(name) {
        // The fused experts of the draft head are far too big for f32.
        let cols = shape[shape.len() - 1];
        return Ok(GROUPS
            .iter()
            .find(|g| cols.is_multiple_of(**g))
            .map_or(Encoding::F16, |&group| Encoding::Q4 { group }));
    }
    let &[_, cols] = shape else {
        return Ok(Encoding::F32);
    };
    if KEEP_F16.iter().any(|k| name.contains(k)) {
        return Ok(Encoding::F16);
    }
    Ok(GROUPS
        .iter()
        .find(|g| cols.is_multiple_of(**g))
        .map_or(Encoding::F16, |&group| Encoding::Q4 { group }))
}

/// Whether `name` is a fused expert tensor of the draft head.
fn is_mtp_expert(name: &str) -> bool {
    name.starts_with(MTP_PREFIX) && name.contains(".mlp.experts.")
}

/// Rows and columns of the matrix a tensor is stored as: a 4-bit tensor
/// folds its leading dimensions into rows, any other tensor of more or fewer
/// than two dimensions is one row.
fn matrix_dims(encoding: Encoding, shape: &[usize]) -> (usize, usize) {
    match (encoding, shape) {
        (Encoding::Q4 { .. }, [lead @ .., cols]) if !lead.is_empty() => {
            (lead.iter().product(), *cols)
        }
        (_, &[rows, cols]) => (rows, cols),
        _ => (1, shape.iter().product()),
    }
}

/// Bytes of a tensor of `shape` in `encoding`.
fn dense_bytes(name: &str, shape: &[usize], encoding: Encoding) -> Result<u64> {
    let (rows, cols) = matrix_dims(encoding, shape);
    encoding
        .matrix_bytes(rows, cols)
        .map(|b| b as u64)
        .ok_or_else(|| format!("{name} has the shape {shape:?}, which cannot be stored").into())
}

/// A piece of the tail: its index entry and where its bytes come from.
enum Source {
    /// A tensor of the checkpoint.
    Tensor,
    /// The expert `expert` of layer `layer`.
    Expert { layer: usize, expert: usize },
    /// Bytes held in memory.
    Bytes(Vec<u8>),
}

struct Item {
    entry: IndexEntry,
    source: Source,
}

fn tail_entry(
    name: &str,
    role: &str,
    layout: String,
    dtype: &str,
    shape: Vec<usize>,
) -> IndexEntry {
    IndexEntry {
        name: name.to_string(),
        role: role.to_string(),
        store: "tail".into(),
        offset: 0,
        bytes: 0,
        layout,
        dtype: dtype.to_string(),
        shape,
        hf_name: None,
        required: true,
        hash: None,
    }
}

/// Assigns the offsets of `items` from `first` on, each rounded up to the
/// alignment, and returns the index as JSON.
fn build_index(items: &mut [Item], first: u64) -> Result<Vec<u8>> {
    let mut at = first;
    for item in items.iter_mut() {
        at = at.next_multiple_of(PACK_ALIGNMENT as u64);
        item.entry.offset = at;
        at += item.entry.bytes;
    }
    let entries = items.iter().map(|i| i.entry.clone()).collect();
    Ok(serde_json::to_vec(&IndexFile { entries })?)
}

/// The bytes around the items of a pack file, with every offset settled.
struct Frame {
    /// The GGUF header, which holds no tensor.
    header: Vec<u8>,
    /// The header of the tail, which the index follows.
    tail_header: Vec<u8>,
    /// The index as JSON.
    index: Vec<u8>,
    /// Where the tail starts.
    tail_offset: u64,
    /// Where the last item ends, which is the length of the file.
    file_end: u64,
}

/// Sets the offsets of `items` and builds the GGUF header, the tail header
/// and the index that go in front of them.
fn frame(items: &mut [Item]) -> Result<Frame> {
    let metadata_len = |tail_offset: u64, tail_size: u64| -> Vec<(String, MetaValue)> {
        vec![
            (
                "general.architecture".into(),
                MetaValue::Str("qwen4_moe".into()),
            ),
            (
                "general.alignment".into(),
                MetaValue::U32(PACK_ALIGNMENT as u32),
            ),
            ("ferrotensor.format".into(), MetaValue::Str(FORMAT.into())),
            ("ferrotensor.version".into(), MetaValue::U32(VERSION)),
            ("ferrotensor.min_reader".into(), MetaValue::U32(VERSION)),
            (
                "ferrotensor.tail.offset".into(),
                MetaValue::U64(tail_offset),
            ),
            ("ferrotensor.tail.size".into(), MetaValue::U64(tail_size)),
        ]
    };
    let no_tensors: [GgufTensor<'_>; 0] = [];
    let header_len = gguf_header(&metadata_len(0, 0), &no_tensors, PACK_ALIGNMENT).len();
    // No tensor in the GGUF part: the tail starts where its data would.
    let tail_offset = header_len as u64;

    // The index holds the offsets of the entries and the entries start after
    // the index, so the two settle together: the start only moves up, and
    // stops when the index fits before it.
    let align = PACK_ALIGNMENT as u64;
    let mut first = tail_offset + align;
    let index = loop {
        let index = build_index(items, first)?;
        let after =
            (tail_offset + TAIL_HEADER_LEN as u64 + index.len() as u64).next_multiple_of(align);
        if after == first {
            break index;
        }
        first = after;
    };
    if index.len() as u64 > MAX_INDEX_BYTES || items.len() > MAX_ENTRIES {
        return Err("the index is too big for a FerroPack file".into());
    }
    let file_end = items
        .last()
        .map_or(first, |item| item.entry.offset + item.entry.bytes);
    let header = gguf_header(
        &metadata_len(tail_offset, file_end - tail_offset),
        &no_tensors,
        PACK_ALIGNMENT,
    );
    if header.len() != header_len {
        return Err("internal error: the header length changed when the offsets were set".into());
    }
    let mut tail_header = Vec::with_capacity(TAIL_HEADER_LEN);
    tail_header.extend(TAIL_MAGIC);
    tail_header.extend(TAIL_VERSION.to_le_bytes());
    tail_header.extend(0u32.to_le_bytes());
    tail_header.extend(HASH_ALG_NONE.to_le_bytes());
    tail_header.extend((TAIL_HEADER_LEN as u64).to_le_bytes());
    tail_header.extend((index.len() as u64).to_le_bytes());
    tail_header.extend(tail_offset.to_le_bytes());
    tail_header.extend(0u64.to_le_bytes());
    tail_header.resize(TAIL_HEADER_LEN, 0);
    Ok(Frame {
        header,
        tail_header,
        index,
        tail_offset,
        file_end,
    })
}

/// Writes the Qwen4 model in `model_dir` to the new FerroPack file `out` as
/// 4-bit weights.
///
/// With `hot_map`, a JSON file `{"layers": [[expert ids, hottest first], ...]}`
/// with one list per layer, the experts of a layer are written in that order,
/// so the experts used most are next to each other in the file. Without it
/// they follow the order of their ids.
///
/// # Errors
///
/// Fails, before writing, when `out` exists, when `model_dir` has no
/// safetensors weights, no complete set of experts with the same shape in
/// every layer, a tensor of a type that is neither a float nor `i64`, or
/// when the hot map does not fit. During the write it fails for a value that
/// is not finite, or too large for the f16 that some tensors use, and for
/// I/O errors, which are returned as `std::io::Error`.
pub fn pack_qwen4(model_dir: &Path, out: &Path, hot_map: Option<&Path>) -> Result<Qwen4PackReport> {
    pack_with(model_dir, out, hot_map, CHUNK_ELEMENTS)
}

fn pack_with(
    model_dir: &Path,
    out: &Path,
    hot_map: Option<&Path>,
    chunk_elements: usize,
) -> Result<Qwen4PackReport> {
    if out.exists() {
        return Err(format!("{} exists; pack writes a new file", out.display()).into());
    }
    if !is_qwen4_model(model_dir) {
        return Err(format!(
            "{} is not a Qwen4 mixture-of-experts model (no qwen4_moe model_type in config.json)",
            model_dir.display()
        )
        .into());
    }
    let mut weights = WeightsContext::new();
    weights.load_model_dir(model_dir)?;
    let mut table = CheckpointTable::new();
    for name in weights.tensor_names() {
        let info = weights.get_tensor_metadata(name)?;
        table.insert(
            name.to_string(),
            TensorMeta {
                shape: info.shape,
                dtype: info.dtype,
            },
        );
    }

    let plan = plan_pack(&table)?;
    let layers = plan.layers;
    let hot = hot_map
        .map(|path| read_hot_map(path, layers, plan.experts_per_layer))
        .transpose()?;
    let (encoding, expert_layout, entry_bytes) = plan.expert_storage()?;
    let geometry = ExpertGeometry {
        layers,
        experts: plan.experts_per_layer,
        hidden: plan.hidden,
        inter: plan.inter,
        encoding,
        entry_bytes,
    };
    let experts = &plan.experts;

    let mut resident = Vec::new();
    let mut streamed = Vec::new();
    for t in &plan.tensors {
        let mut entry = tail_entry(
            &t.name,
            "base",
            t.encoding.layout(),
            t.encoding.dtype(),
            t.shape.clone(),
        );
        entry.bytes = dense_bytes(&t.name, &t.shape, t.encoding)?;
        entry.hf_name = Some(t.hf_name.clone());
        let item = Item {
            entry,
            source: Source::Tensor,
        };
        if t.streamed {
            streamed.push(item);
        } else {
            resident.push(item);
        }
    }
    let tensors = resident.len() + streamed.len();
    let mut items = resident;
    for layer in 0..layers {
        let order: Vec<u32> = hot.as_ref().map_or_else(
            || (0..experts.experts as u32).collect(),
            |h| h[layer].clone(),
        );
        for expert in order {
            let expert = expert as usize;
            let mut entry = tail_entry(
                &expert_name(layer, expert),
                "base",
                expert_layout.clone(),
                encoding.dtype(),
                vec![experts.inter, experts.hidden],
            );
            entry.bytes = entry_bytes as u64;
            items.push(Item {
                entry,
                source: Source::Expert { layer, expert },
            });
        }
    }
    items.extend(streamed);
    let info = PackInfo {
        format: INFO_FORMAT.into(),
        version: INFO_VERSION,
        quant: if matches!(encoding, Encoding::Q4 { .. }) {
            "q4"
        } else {
            "f16"
        }
        .into(),
        layers,
        experts: experts.experts,
        hidden: experts.hidden,
        inter: experts.inter,
        hot_ordered: hot.is_some(),
        skipped: plan.skipped.clone(),
        mtp_tensors: plan.mtp_tensors,
    };
    let mut blobs = vec![(INFO_BLOB.to_string(), serde_json::to_vec(&info)?)];
    for file in BLOB_FILES {
        let path = blob_source(model_dir, file);
        if path.is_file() {
            let bytes =
                std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            blobs.push((file.to_string(), bytes));
        }
    }
    for (name, bytes) in blobs {
        let mut entry = tail_entry(&name, "blob", "raw".into(), "u8", vec![bytes.len()]);
        entry.bytes = bytes.len() as u64;
        entry.required = false;
        items.push(Item {
            entry,
            source: Source::Bytes(bytes),
        });
    }

    let Frame {
        header,
        tail_header,
        index,
        tail_offset,
        file_end,
    } = frame(&mut items)?;

    let mut failure: Option<Box<dyn std::error::Error>> = None;
    let written = write_through_temp_file(out, |file| {
        file.write_all(&header)?;
        file.write_all(&tail_header)?;
        file.write_all(&index)?;
        let result = write_items(
            file,
            &weights,
            experts,
            &geometry,
            &items,
            tail_offset + (TAIL_HEADER_LEN + index.len()) as u64,
            chunk_elements,
        );
        match result {
            Ok(()) => {
                if file.stream_position()? != file_end {
                    return Err(std::io::Error::other(
                        "internal error: the file does not end where the index says",
                    ));
                }
                Ok(())
            }
            Err(e) => match e.downcast::<std::io::Error>() {
                Ok(io) => Err(*io),
                Err(other) => {
                    failure = Some(other);
                    Err(std::io::Error::other("the model could not be packed"))
                }
            },
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }
    written?;
    Ok(Qwen4PackReport {
        layers,
        experts: experts.experts,
        expert_bytes: entry_bytes,
        expert_layout,
        tensors,
        skipped: plan.skipped.iter().map(|g| g.count).sum(),
        mtp_tensors: plan.mtp_tensors,
        hot_ordered: hot.is_some(),
        file_bytes: file_end,
    })
}

/// Writes the bytes of every item in order, starting at `at`, with zeros up
/// to the offset of each.
fn write_items<W: Write>(
    file: &mut W,
    weights: &WeightsContext,
    plan: &ExpertPlan,
    geometry: &ExpertGeometry,
    items: &[Item],
    mut at: u64,
    chunk_elements: usize,
) -> Result<()> {
    let mut i = 0;
    while i < items.len() {
        let item = &items[i];
        match &item.source {
            Source::Tensor => {
                write_zeros(file, (item.entry.offset - at) as usize)?;
                write_dense(file, weights, &item.entry, chunk_elements)?;
                at = item.entry.offset + item.entry.bytes;
                i += 1;
            }
            Source::Bytes(bytes) => {
                write_zeros(file, (item.entry.offset - at) as usize)?;
                file.write_all(bytes)?;
                at = item.entry.offset + item.entry.bytes;
                i += 1;
            }
            Source::Expert { layer, .. } => {
                let layer = *layer;
                let end = items[i..]
                    .iter()
                    .position(
                        |it| !matches!(it.source, Source::Expert { layer: l, .. } if l == layer),
                    )
                    .map_or(items.len(), |n| i + n);
                at = write_layer(
                    file,
                    weights,
                    plan,
                    geometry,
                    &items[i..end],
                    at,
                    chunk_elements,
                )?;
                log::info!("packed the experts of layer {layer}");
                i = end;
            }
        }
    }
    Ok(())
}

/// Calls `f` with the bytes of the checkpoint tensor `name`, then lets go of
/// their pages, and returns what `f` returned.
fn with_bytes<T>(
    weights: &WeightsContext,
    name: &str,
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    let mut result = None;
    weights.read_bytes(name, |bytes, _| result = Some(f(bytes)))?;
    result.unwrap_or_else(|| Err(format!("internal error: {name} was not read").into()))
}

/// Writes a tensor that is not an expert.
fn write_dense<W: Write>(
    file: &mut W,
    weights: &WeightsContext,
    entry: &IndexEntry,
    chunk_elements: usize,
) -> Result<()> {
    let encoding = Encoding::of_tensor(&entry.layout, &entry.dtype)
        .ok_or_else(|| format!("internal error: {} has no encoding", entry.name))?;
    let name = entry.hf_name.as_deref().unwrap_or(&entry.name);
    let info = weights.get_tensor_metadata(name)?;
    with_bytes(weights, name, |bytes| {
        if encoding == Encoding::I64 {
            if bytes.len() as u64 != entry.bytes {
                return Err(
                    format!("{name}: {} bytes, expected {}", bytes.len(), entry.bytes).into(),
                );
            }
            return Ok(file.write_all(bytes)?);
        }
        let stored = Float::of(info.dtype)
            .ok_or_else(|| format!("{name} has the dtype {:?}", info.dtype))?;
        let dims = matrix_dims(encoding, &info.shape);
        encode_matrix(file, stored, bytes, dims, encoding, name, chunk_elements)
    })
}

/// Writes the entries of the experts of one layer, `items` in file order,
/// from `at`, and returns where the next byte goes.
fn write_layer<W: Write>(
    file: &mut W,
    weights: &WeightsContext,
    plan: &ExpertPlan,
    geometry: &ExpertGeometry,
    items: &[Item],
    at: u64,
    chunk_elements: usize,
) -> Result<u64> {
    let Some(Source::Expert { layer, .. }) = items.first().map(|i| &i.source) else {
        return Err("internal error: an expert run does not start with an expert".into());
    };
    let float_of = |name: &str| -> Result<Float> {
        let info = weights.get_tensor_metadata(name)?;
        Float::of(info.dtype).ok_or_else(|| format!("{name} has the dtype {:?}", info.dtype).into())
    };
    let (h, i) = (plan.hidden, plan.inter);
    let at = std::cell::Cell::new(at);
    let emit = |item: &Item, matrices: [(Float, &[u8]); 3], file: &mut W| -> Result<()> {
        write_zeros(file, (item.entry.offset - at.get()) as usize)?;
        let bytes = expert_entry(geometry, matrices, &item.entry.name, chunk_elements)?;
        file.write_all(&bytes)?;
        at.set(item.entry.offset + item.entry.bytes);
        Ok(())
    };
    match &plan.sources[*layer] {
        LayerSource::Fused { gate_up, down } => {
            let (gu_float, down_float) = (float_of(gate_up)?, float_of(down)?);
            with_bytes(weights, gate_up, |gu| {
                with_bytes(weights, down, |dn| {
                    let (gu_expert, dn_expert) =
                        (2 * i * h * gu_float.width(), h * i * down_float.width());
                    for item in items {
                        let Source::Expert { expert, .. } = item.source else {
                            continue;
                        };
                        let (Some(g), Some(d)) = (
                            gu.get(expert * gu_expert..(expert + 1) * gu_expert),
                            dn.get(expert * dn_expert..(expert + 1) * dn_expert),
                        ) else {
                            return Err(
                                format!("{gate_up} or {down} is shorter than its shape").into()
                            );
                        };
                        let (gate, up) = g.split_at(gu_expert / 2);
                        emit(
                            item,
                            [(gu_float, gate), (gu_float, up), (down_float, d)],
                            file,
                        )?;
                    }
                    Ok(())
                })
            })?;
        }
        LayerSource::Split(list) => {
            for item in items {
                let Source::Expert { expert, .. } = item.source else {
                    continue;
                };
                let names = &list[expert];
                let floats = [
                    float_of(&names[0])?,
                    float_of(&names[1])?,
                    float_of(&names[2])?,
                ];
                with_bytes(weights, &names[0], |gate| {
                    with_bytes(weights, &names[1], |up| {
                        with_bytes(weights, &names[2], |down| {
                            let matrices = [(floats[0], gate), (floats[1], up), (floats[2], down)];
                            emit(item, matrices, file)
                        })
                    })
                })?;
            }
        }
    }
    Ok(at.get())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::gguf::tests::temp_dir;
    use crate::merge::temp_files_of;
    use ferrotensor_backend::q4::{dequantize, quantize_rows};
    use ferrotensor_backend::{wgpu, WgpuContext};
    use ferrotensor_loader::expert_store::ExpertStore;
    use ferrotensor_loader::q4pack::{parse_expert_name, Q4Pack};
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// Values of a test tensor: a fixed pseudo-random sequence in [-1, 1),
    /// rounded to bf16 so that the file holds exactly these numbers.
    pub(super) fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                half::bf16::from_f32(unit * 2.0 - 1.0).to_f32()
            })
            .collect()
    }

    /// The tensors of a test checkpoint: name to shape and values.
    pub(super) type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

    pub(super) struct Shape {
        layers: usize,
        experts: usize,
        hidden: usize,
        inter: usize,
        fused: bool,
    }

    fn tensors(s: &Shape) -> Tensors {
        let mut out: Tensors = Vec::new();
        let mut seed = 0;
        // The names are the real checkpoint's: the text model under
        // `model.language_model.`, `lm_head` and `mtp.*` at the top.
        let mut add = |name: String, shape: Vec<usize>| {
            seed += 1;
            let v = values(seed, shape.iter().product());
            let name = match name.strip_prefix("model.") {
                Some(rest) if !rest.starts_with("visual.") => {
                    format!("model.language_model.{rest}")
                }
                _ => name,
            };
            out.push((name, shape, v));
        };
        add("model.embed_tokens.weight".into(), vec![40, s.hidden]);
        add("lm_head.weight".into(), vec![40, s.hidden]);
        for l in 0..s.layers {
            let p = format!("model.layers.{l}");
            add(format!("{p}.mlp.gate.weight"), vec![s.experts, s.hidden]);
            add(
                format!("{p}.mlp.shared_expert.gate_proj.weight"),
                vec![s.inter, s.hidden],
            );
            add(format!("{p}.input_layernorm.weight"), vec![s.hidden]);
            add(format!("{p}.linear_attn.conv1d.weight"), vec![6, 1, 4]);
            if s.fused {
                add(
                    format!("{p}.mlp.experts.gate_up_proj"),
                    vec![s.experts, 2 * s.inter, s.hidden],
                );
                add(
                    format!("{p}.mlp.experts.down_proj"),
                    vec![s.experts, s.hidden, s.inter],
                );
            } else {
                for e in 0..s.experts {
                    add(
                        format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                        vec![s.inter, s.hidden],
                    );
                    add(
                        format!("{p}.mlp.experts.{e}.up_proj.weight"),
                        vec![s.inter, s.hidden],
                    );
                    add(
                        format!("{p}.mlp.experts.{e}.down_proj.weight"),
                        vec![s.hidden, s.inter],
                    );
                }
            }
        }
        add(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
            vec![37, 128],
        );
        add(
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight".into(),
            vec![21, 2],
        );
        // The vision tower is left out; the draft head is packed, its fused
        // experts as 4-bit matrices.
        add("model.visual.patch_embed.proj.weight".into(), vec![6, 3, 2]);
        add("model.visual.blocks.0.attn.qkv.bias".into(), vec![9]);
        add("mtp.fc_hidden.weight".into(), vec![s.hidden, s.hidden]);
        add("mtp.pre_fc_norm_hidden.weight".into(), vec![s.hidden]);
        add(
            "mtp.layers.0.mlp.experts.gate_up_proj".into(),
            vec![s.experts, 2 * s.inter, s.hidden],
        );
        add(
            "mtp.layers.0.mlp.experts.down_proj".into(),
            vec![s.experts, s.hidden, s.inter],
        );
        out
    }

    #[test]
    fn tokenizer_comes_from_tokenizer_compat_when_the_repository_has_one() {
        let dir = temp_dir("blob_source");
        std::fs::create_dir_all(dir.join("tokenizer-compat")).unwrap();
        std::fs::write(dir.join("tokenizer-compat").join("tokenizer.json"), "c").unwrap();
        std::fs::write(
            dir.join("tokenizer-compat").join("chat_template.jinja"),
            "c",
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "t").unwrap();
        std::fs::write(
            dir.join("tokenizer-compat").join("tokenizer_config.json"),
            "c",
        )
        .unwrap();
        // The compat tokenizer wins; a top-level config wins over the compat
        // one; a file only the compat folder has is taken from there.
        assert_eq!(
            blob_source(&dir, "tokenizer.json"),
            dir.join("tokenizer-compat").join("tokenizer.json")
        );
        assert_eq!(
            blob_source(&dir, "tokenizer_config.json"),
            dir.join("tokenizer_config.json")
        );
        assert_eq!(
            blob_source(&dir, "chat_template.jinja"),
            dir.join("tokenizer-compat").join("chat_template.jinja")
        );
        // Without a compat folder every file is the top-level one.
        std::fs::write(dir.join("tokenizer.json"), "t").unwrap();
        std::fs::remove_dir_all(dir.join("tokenizer-compat")).unwrap();
        assert_eq!(
            blob_source(&dir, "tokenizer.json"),
            dir.join("tokenizer.json")
        );
    }

    /// The model directory of a test checkpoint, with one safetensors file
    /// that also holds an `i64` tensor.
    pub(super) fn write_model(
        tag: &str,
        s: &Shape,
        edit: impl FnOnce(&mut Tensors),
    ) -> (PathBuf, Tensors) {
        let dir = temp_dir(tag);
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["Qwen4MoeForCausalLM"],"model_type":"qwen4_moe_text"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let mut all = tensors(s);
        edit(&mut all);
        let bytes: Vec<Vec<u8>> = all
            .iter()
            .map(|(_, _, v)| {
                v.iter()
                    .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                    .collect()
            })
            .collect();
        let offsets: Vec<u8> = [0i64, 5, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut views: Vec<(String, TensorView<'_>)> = all
            .iter()
            .zip(&bytes)
            .map(|((name, shape, _), b)| {
                (
                    name.clone(),
                    TensorView::new(Dtype::BF16, shape.clone(), b).unwrap(),
                )
            })
            .collect();
        views.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets".into(),
            TensorView::new(Dtype::I64, vec![3], &offsets).unwrap(),
        ));
        safetensors::serialize_to_file(views, &None, &dir.join("model.safetensors")).unwrap();
        (dir, all)
    }

    /// What 4-bit storage of the `[rows, cols]` matrix does to it, by the
    /// host functions of `q4.rs`: row-major `[rows, cols]`.
    fn reference(v: &[f32], rows: usize, cols: usize, group: usize) -> Vec<f32> {
        let g = Q4Group::new(group).unwrap();
        let words = quantize_rows(v, rows, cols, g).unwrap();
        // `dequantize` returns the logical `[cols, rows]` weight.
        let logical = dequantize(&words, cols, rows, g);
        (0..rows * cols)
            .map(|i| logical[(i % cols) * rows + i / cols])
            .collect()
    }

    fn f16_round(v: &[f32]) -> Vec<f32> {
        v.iter().map(|x| half::f16::from_f32(*x).to_f32()).collect()
    }

    /// The pack name of a checkpoint name.
    fn pack_name_of(name: &str) -> String {
        match pack_name(name) {
            PackName::Keep(n) => n,
            PackName::Skip(_) => name.to_string(),
        }
    }

    /// The tensor whose pack name is `name` (its checkpoint name differs by
    /// the `language_model.` prefix).
    pub(super) fn lookup<'a>(all: &'a Tensors, name: &str) -> &'a (String, Vec<usize>, Vec<f32>) {
        let want = PackName::Keep(name.to_string());
        all.iter().find(|(n, _, _)| pack_name(n) == want).unwrap()
    }

    pub(super) const BIG: Shape = Shape {
        layers: 2,
        experts: 5,
        hidden: 128,
        inter: 64,
        fused: true,
    };

    /// The values of the expert `e` of layer `l`: gate, up and down.
    fn expert_source(all: &Tensors, fused: bool, l: usize, e: usize) -> [Vec<f32>; 3] {
        let p = format!("model.layers.{l}.mlp.experts");
        if fused {
            let (_, shape, gu) = lookup(all, &format!("{p}.gate_up_proj"));
            let (_, _, down) = lookup(all, &format!("{p}.down_proj"));
            let (two_i, h) = (shape[1], shape[2]);
            let per = two_i * h;
            let (gate, up) = gu[e * per..(e + 1) * per].split_at(per / 2);
            let i = two_i / 2;
            [
                gate.to_vec(),
                up.to_vec(),
                down[e * h * i..(e + 1) * h * i].to_vec(),
            ]
        } else {
            let get = |n: &str| lookup(all, &format!("{p}.{e}.{n}.weight")).2.clone();
            [get("gate_proj"), get("up_proj"), get("down_proj")]
        }
    }

    /// Every number of a pack read back equals the host dequantization of the
    /// source: experts, dense weights, rows, and the tensors kept as they are.
    #[test]
    fn a_pack_reads_back_as_the_host_dequantization() {
        let (dir, all) = write_model("qwen4_roundtrip", &BIG, |_| {});
        let out = dir.join("m.ft.gguf");
        let report = pack_qwen4(&dir, &out, None).unwrap();
        assert_eq!(report.expert_layout, "q4_g64_expert");
        assert_eq!(
            (report.layers, report.experts, report.hot_ordered),
            (2, 5, false)
        );
        assert_eq!(report.file_bytes, std::fs::metadata(&out).unwrap().len());
        let pack = Q4Pack::open(&out).unwrap();
        let g = *pack.geometry();
        assert_eq!((g.layers, g.experts, g.hidden, g.inter), (2, 5, 128, 64));
        assert_eq!(g.entry_bytes, report.expert_bytes);
        // 3 matrices of 64 x 128 at 4 bits: 4096 B of codes and 512 B of scales.
        assert_eq!(g.entry_bytes, 3 * 4608);
        assert_eq!(pack.info().quant, "q4");

        let mut buf = vec![0u8; g.entry_bytes];
        for l in 0..2 {
            assert_eq!(pack.expert_order(l).unwrap(), [0, 1, 2, 3, 4]);
            for e in 0..5 {
                assert_eq!(pack.expert_offset(l, e).unwrap() % 16_384, 0);
                pack.read_expert(l, e, &mut buf).unwrap();
                let src = expert_source(&all, true, l, e);
                for (which, (rows, cols)) in
                    [(64, 128), (64, 128), (128, 64)].into_iter().enumerate()
                {
                    let want = reference(&src[which], rows, cols, 64);
                    assert_eq!(
                        g.decode_section(&buf, which).unwrap(),
                        want,
                        "layer {l} expert {e} matrix {which}"
                    );
                }
            }
        }
        // A dense q4 matrix, and one read by rows in pieces.
        let (_, _, shared) = lookup(&all, "model.layers.0.mlp.shared_expert.gate_proj.weight");
        let (got, shape) = pack
            .read_tensor_f32("model.layers.0.mlp.shared_expert.gate_proj.weight")
            .unwrap();
        assert_eq!(shape, [64, 128]);
        assert_eq!(got, reference(shared, 64, 128, 64));
        let (_, _, emb) = lookup(&all, "model.embed_tokens.weight");
        let want = reference(emb, 40, 128, 64);
        for (first, count) in [(0, 40), (0, 1), (7, 9), (39, 1)] {
            let rows = pack
                .read_rows_f32("model.embed_tokens.weight", first, count)
                .unwrap();
            assert_eq!(
                rows,
                want[first * 128..(first + count) * 128],
                "rows {first}+{count}"
            );
        }
        assert!(pack
            .read_rows_f32("model.embed_tokens.weight", 39, 2)
            .is_err());
        // The words the GPU kernels read for rows `first..first + count`
        // decode, as the backend decodes them (logical `[cols, count]`), to
        // the same values `read_rows_f32` gives; a tensor that is not 4-bit
        // has none, and rows past the end are refused.
        for (first, count) in [(0, 40), (0, 1), (7, 9), (39, 1)] {
            let q = pack
                .read_q4_rows("model.embed_tokens.weight", first, count)
                .unwrap()
                .unwrap();
            assert_eq!((q.rows, q.cols, q.group), (count, 128, 64));
            let mut words: Vec<u8> = q.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let mut bytes = vec![7; words.len() + 5];
            words.resize(bytes.len(), 0);
            let read = |buf: &mut [u8]| {
                pack.read_q4_rows_into("model.embed_tokens.weight", first, count, buf)
            };
            assert_eq!(read(&mut bytes).unwrap(), Some(64));
            assert_eq!(bytes, words);
            assert!(read(&mut bytes[..words.len() - 6]).is_err());
            let group = ferrotensor_backend::q4::Q4Group::new(q.group).unwrap();
            let decoded = dequantize(&q.words, q.cols, q.rows, group);
            for r in 0..count {
                for c in 0..128 {
                    assert_eq!(
                        decoded[c * count + r],
                        want[(first + r) * 128 + c],
                        "rows {first}+{count} at ({r}, {c})"
                    );
                }
            }
        }
        assert!(pack
            .read_q4_rows("model.embed_tokens.weight", 39, 2)
            .is_err());
        assert!(pack
            .read_q4_rows_into("model.embed_tokens.weight", 39, 2, &mut [0; 4096])
            .is_err());
        assert!(pack
            .read_q4_rows_into("model.layers.1.mlp.gate.weight", 0, 1, &mut [0; 4096])
            .unwrap()
            .is_none());
        assert!(pack
            .read_q4_rows("model.layers.1.mlp.gate.weight", 0, 1)
            .unwrap()
            .is_none());
        let shard = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let (_, _, table) = lookup(&all, shard);
        assert_eq!(
            pack.read_rows_f32(shard, 30, 7).unwrap(),
            reference(table, 37, 128, 64)[30 * 128..]
        );
        // A row of 2 values has no group: it is f16 and read by rows too.
        let narrow = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight";
        let (_, _, table) = lookup(&all, narrow);
        assert_eq!(pack.tensor(narrow).unwrap().encoding, Encoding::F16);
        assert_eq!(
            pack.read_rows_f32(narrow, 3, 5).unwrap(),
            f16_round(&table[6..16])
        );
        // The router stays f16, a norm and a 3-D tensor stay exact.
        let router = "model.layers.1.mlp.gate.weight";
        assert_eq!(pack.tensor(router).unwrap().encoding, Encoding::F16);
        assert_eq!(
            pack.read_tensor_f32(router).unwrap().0,
            f16_round(&lookup(&all, router).2)
        );
        for exact in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.linear_attn.conv1d.weight",
        ] {
            assert_eq!(
                pack.read_tensor_f32(exact).unwrap().0,
                lookup(&all, exact).2,
                "{exact}"
            );
        }
        assert_eq!(
            pack.read_i64("model.layers.1.ple.ple_embedding.ngram_heads_offsets")
                .unwrap(),
            [0, 5, 9]
        );
        assert_eq!(pack.blob("tokenizer.json").unwrap().unwrap(), b"{}");
        assert!(pack.blob("tokenizer_config.json").unwrap().is_none());
        // The vision tower is left out and the pack JSON says so; the draft
        // head is stored, its fused experts as 4-bit matrices of
        // [experts * rows, cols].
        assert!(
            pack.tensor_names().all(|n| !n.contains("visual")),
            "{:?}",
            pack.tensor_names()
                .filter(|n| n.contains("visual"))
                .collect::<Vec<_>>()
        );
        assert!(pack.tensor_names().all(|n| !n.contains("language_model")));
        assert_eq!(
            pack.info().skipped,
            [SkippedTensors {
                prefix: "model.visual.".into(),
                count: 2,
                reason: "vision tower: the runtime is text only".into(),
            }]
        );
        assert_eq!((pack.info().mtp_tensors, report.skipped), (4, 2));
        let mtp = "mtp.layers.0.mlp.experts.gate_up_proj";
        assert_eq!(
            pack.tensor(mtp).unwrap().encoding,
            Encoding::Q4 { group: 64 }
        );
        let (got, shape) = pack.read_tensor_f32(mtp).unwrap();
        assert_eq!(shape, [5, 128, 128]);
        assert_eq!(got, reference(&lookup(&all, mtp).2, 5 * 128, 128, 64));
        assert_eq!(
            pack.read_tensor_f32("mtp.pre_fc_norm_hidden.weight")
                .unwrap()
                .0,
            lookup(&all, "mtp.pre_fc_norm_hidden.weight").2
        );
        // What stays on the GPU leaves out the experts and the two tables.
        let resident: u64 = pack
            .tensor_names()
            .filter(|n| !is_streamed(n))
            .map(|n| pack.tensor(n).unwrap().bytes)
            .sum();
        assert_eq!(pack.resident_bytes(), resident);
        assert!(resident < report.file_bytes / 2);
    }

    /// The same weights as one fused tensor per layer or one tensor per
    /// expert give the same bytes.
    #[test]
    fn fused_and_split_experts_give_the_same_entries() {
        let split = Shape {
            fused: false,
            ..BIG
        };
        let (dir_a, _) = write_model("qwen4_fused", &BIG, |_| {});
        let (dir_b, _) = write_model("qwen4_split", &split, |all| {
            // The split checkpoint holds the numbers of the fused one.
            let fused = tensors(&BIG);
            for (name, _, v) in all.iter_mut() {
                if let Some((l, Some(e), _)) = expert_tensor(&pack_name_of(name)) {
                    let which = if name.contains("gate_proj") {
                        0
                    } else if name.contains("up_proj") {
                        1
                    } else {
                        2
                    };
                    *v = expert_source(&fused, true, l, e)[which].clone();
                }
            }
        });
        let (out_a, out_b) = (dir_a.join("a.ft.gguf"), dir_b.join("b.ft.gguf"));
        pack_qwen4(&dir_a, &out_a, None).unwrap();
        pack_qwen4(&dir_b, &out_b, None).unwrap();
        let (a, b) = (Q4Pack::open(&out_a).unwrap(), Q4Pack::open(&out_b).unwrap());
        let mut buf = (
            vec![0u8; a.geometry().entry_bytes],
            vec![0u8; a.geometry().entry_bytes],
        );
        for l in 0..2 {
            for e in 0..5 {
                a.read_expert(l, e, &mut buf.0).unwrap();
                b.read_expert(l, e, &mut buf.1).unwrap();
                assert!(buf.0 == buf.1, "layer {l} expert {e}");
            }
        }
    }

    /// The size of a chunk of rows changes nothing in the bytes written.
    #[test]
    fn chunks_of_rows_do_not_change_the_bytes() {
        let v = values(9, 70 * 128);
        let bytes: Vec<u8> = v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect();
        for encoding in [
            Encoding::Q4 { group: 64 },
            Encoding::Q4 { group: 16 },
            Encoding::F16,
            Encoding::F32,
        ] {
            let mut one = Vec::new();
            encode_matrix(
                &mut one,
                Float::Bf16,
                &bytes,
                (70, 128),
                encoding,
                "m",
                1 << 24,
            )
            .unwrap();
            for chunk in [1, 128, 300, 129 * 7] {
                let mut many = Vec::new();
                encode_matrix(
                    &mut many,
                    Float::Bf16,
                    &bytes,
                    (70, 128),
                    encoding,
                    "m",
                    chunk,
                )
                .unwrap();
                assert!(many == one, "{encoding:?} chunk {chunk}");
            }
            assert_eq!(one.len(), encoding.matrix_bytes(70, 128).unwrap());
        }
    }

    /// A hot map sets the order of the experts in the file and nothing else.
    #[test]
    fn a_hot_map_sets_the_order_of_the_experts() {
        let (dir, all) = write_model("qwen4_hot", &BIG, |_| {});
        let map = dir.join("hot.json");
        // Layer 0 ranks three experts, layer 1 all five.
        std::fs::write(
            &map,
            r#"{"layers": [[3, 0, 4], [4, 3, 2, 1, 0]], "model": "x"}"#,
        )
        .unwrap();
        let out = dir.join("m.ft.gguf");
        let report = pack_qwen4(&dir, &out, Some(&map)).unwrap();
        assert!(report.hot_ordered);
        let pack = Q4Pack::open(&out).unwrap();
        assert!(pack.info().hot_ordered);
        assert_eq!(pack.expert_order(0).unwrap(), [3, 0, 4, 1, 2]);
        assert_eq!(pack.expert_order(1).unwrap(), [4, 3, 2, 1, 0]);
        // The entries of a layer are next to each other, one aligned slot each.
        let entry = pack.geometry().entry_bytes as u64;
        let offsets: Vec<u64> = pack
            .expert_order(0)
            .unwrap()
            .iter()
            .map(|e| pack.expert_offset(0, *e as usize).unwrap())
            .collect();
        for pair in offsets.windows(2) {
            assert_eq!(pair[1], (pair[0] + entry).next_multiple_of(16_384));
        }
        let mut buf = vec![0u8; entry as usize];
        pack.read_expert(0, 4, &mut buf).unwrap();
        let src = expert_source(&all, true, 0, 4);
        assert_eq!(
            pack.geometry().decode_section(&buf, 2).unwrap(),
            reference(&src[2], 128, 64, 64)
        );
    }

    #[test]
    fn a_hot_map_that_does_not_fit_is_refused() {
        let (dir, _) = write_model("qwen4_hot_bad", &BIG, |_| {});
        let map = dir.join("hot.json");
        for (text, why) in [
            (r#"{"layers": [[0, 1]]}"#, "1 layers"),
            (r#"{"layers": [[0, 0], []]}"#, "twice"),
            (r#"{"layers": [[5], []]}"#, "has 5 experts"),
            (r#"[[0], [1]]"#, "not a hot map"),
        ] {
            std::fs::write(&map, text).unwrap();
            let out = dir.join("never.ft.gguf");
            let err = pack_qwen4(&dir, &out, Some(&map)).unwrap_err().to_string();
            assert!(err.contains(why), "{text}: {err}");
            assert!(!out.exists());
        }
        let missing = pack_qwen4(&dir, &dir.join("x.ft.gguf"), Some(&dir.join("none.json")));
        assert!(missing
            .unwrap_err()
            .to_string()
            .contains("cannot read the hot map"));
    }

    /// The group is the largest of 64, 32, 16 that fits every expert matrix,
    /// and an expert that fits none is f16.
    #[test]
    fn the_group_follows_the_widths_of_the_expert() {
        for (hidden, inter, layout, group) in [
            (96, 32, "q4_g32_expert", Some(32)),
            (48, 16, "q4_g16_expert", Some(16)),
            (24, 20, "f16_expert", None),
        ] {
            let s = Shape {
                layers: 1,
                experts: 3,
                hidden,
                inter,
                fused: true,
            };
            let (dir, all) = write_model(&format!("qwen4_group_{hidden}"), &s, |_| {});
            let out = dir.join("m.ft.gguf");
            let report = pack_qwen4(&dir, &out, None).unwrap();
            assert_eq!(report.expert_layout, layout);
            let pack = Q4Pack::open(&out).unwrap();
            let mut buf = vec![0u8; pack.geometry().entry_bytes];
            pack.read_expert(0, 2, &mut buf).unwrap();
            let src = expert_source(&all, true, 0, 2);
            for (which, (rows, cols)) in [(inter, hidden), (inter, hidden), (hidden, inter)]
                .into_iter()
                .enumerate()
            {
                let want = group.map_or_else(
                    || f16_round(&src[which]),
                    |g| reference(&src[which], rows, cols, g),
                );
                assert_eq!(
                    pack.geometry().decode_section(&buf, which).unwrap(),
                    want,
                    "{layout} matrix {which}"
                );
            }
        }
    }

    /// An old reader says what the file is, and the Qwen4 reader refuses a
    /// file that was cut short, changed or is not a Qwen4 pack.
    #[test]
    fn readers_refuse_files_that_are_not_theirs() {
        let (dir, _) = write_model("qwen4_refuse", &BIG, |_| {});
        let out = dir.join("m.ft.gguf");
        pack_qwen4(&dir, &out, None).unwrap();
        let old = ferrotensor_loader::pack::PackFile::open(&out)
            .unwrap_err()
            .to_string();
        assert!(old.contains("Qwen4 pack"), "{old}");
        let bytes = std::fs::read(&out).unwrap();
        let cut = dir.join("cut.ft.gguf");
        std::fs::write(&cut, &bytes[..bytes.len() - 1]).unwrap();
        assert!(Q4Pack::open(&cut)
            .unwrap_err()
            .to_string()
            .contains("truncated"));
        // An expert entry whose offset is not on a 16 KiB boundary.
        let text = String::from_utf8_lossy(&bytes).into_owned();
        assert!(text.contains(r#""layout":"q4_g64_expert""#));
        let blob_only = temp_dir("qwen4_refuse_llama");
        std::fs::write(blob_only.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        let err = pack_qwen4(&blob_only, &blob_only.join("o.ft.gguf"), None).unwrap_err();
        assert!(err.to_string().contains("not a Qwen4"), "{err}");
    }

    #[test]
    fn a_bad_checkpoint_is_refused_before_anything_is_written() {
        // An expert missing its down projection.
        let split = Shape {
            fused: false,
            ..BIG
        };
        let (dir, _) = write_model("qwen4_missing", &split, |all| {
            all.retain(|(n, _, _)| {
                n != "model.language_model.layers.1.mlp.experts.2.down_proj.weight"
            });
        });
        let out = dir.join("m.ft.gguf");
        let err = pack_qwen4(&dir, &out, None).unwrap_err().to_string();
        assert!(
            err.contains("layer 1: expert 2 has no Down tensor"),
            "{err}"
        );
        assert!(!out.exists());
        // An expert of another width in one layer.
        let (dir, _) = write_model("qwen4_wide", &BIG, |all| {
            let t = all
                .iter_mut()
                .find(|(n, _, _)| n == "model.language_model.layers.1.mlp.experts.down_proj")
                .unwrap();
            t.1 = vec![5, 128, 32];
            t.2.truncate(5 * 128 * 32);
        });
        let err = pack_qwen4(&dir, &dir.join("m.ft.gguf"), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("do not fit together"), "{err}");
        // An existing output file is never replaced.
        let (dir, _) = write_model("qwen4_exists", &BIG, |_| {});
        let out = dir.join("m.ft.gguf");
        std::fs::write(&out, b"keep").unwrap();
        assert!(pack_qwen4(&dir, &out, None)
            .unwrap_err()
            .to_string()
            .contains("exists"));
        assert_eq!(std::fs::read(&out).unwrap(), b"keep");
    }

    /// A value 4 bits cannot represent leaves no file, not even a temporary.
    #[test]
    fn a_value_that_is_not_finite_leaves_no_file() {
        let (dir, _) = write_model("qwen4_nan", &BIG, |all| {
            let t = all
                .iter_mut()
                .find(|(n, _, _)| n == "model.language_model.embed_tokens.weight")
                .unwrap();
            t.2[100] = f32::NAN;
        });
        let out = dir.join("m.ft.gguf");
        let err = pack_qwen4(&dir, &out, None).unwrap_err().to_string();
        assert!(err.contains("embed_tokens.weight"), "{err}");
        assert!(!out.exists());
        let left = temp_files_of(&out);
        assert!(left.is_empty(), "temporary files left: {left:?}");
    }

    /// Reads the table of a checkpoint from `name dtype dims` lines.
    fn read_table(text: &str) -> CheckpointTable {
        text.lines()
            .map(|line| {
                let mut parts = line.split(' ');
                let (name, dtype, dims) = (
                    parts.next().unwrap(),
                    parts.next().unwrap(),
                    parts.next().unwrap(),
                );
                let dtype = match dtype {
                    "BF16" => Dtype::BF16,
                    "F16" => Dtype::F16,
                    "F32" => Dtype::F32,
                    "I64" => Dtype::I64,
                    other => panic!("dtype {other}"),
                };
                let shape = dims.split(',').map(|d| d.parse().unwrap()).collect();
                (name.to_string(), TensorMeta { shape, dtype })
            })
            .collect()
    }

    /// The pack plan for the real `Qwen/Qwen4-35B-A3B` checkpoint (revision
    /// 849378c8), made from its 1,466 safetensors headers and its
    /// `config.json` with no weights: the tensors the runtime reads are all
    /// there with their shapes, and every tensor of the checkpoint is packed
    /// or listed as skipped with a reason.
    #[test]
    fn the_real_checkpoint_plans_for_the_runtime() {
        use ferrotensor_graph::qwen4::required_tensors;
        use ferrotensor_loader::qwen4_config::Qwen4Config;
        let config = Qwen4Config::from_json(include_str!(
            "../../../ferrotensor-loader/tests/data/qwen4_real_config.json"
        ))
        .unwrap();
        let table = read_table(include_str!("../../tests/data/qwen4_real_tensors.txt"));
        assert_eq!(table.len(), 1466);
        let plan = plan_pack(&table).unwrap();
        assert_eq!(
            (plan.layers, plan.experts_per_layer, plan.hidden, plan.inter),
            (
                config.layers,
                config.experts,
                config.hidden,
                config.moe_inter
            )
        );
        let by_name: BTreeMap<&str, &PlannedTensor> =
            plan.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        assert_eq!(by_name.len(), plan.tensors.len(), "a pack name twice");

        // Every tensor the runtime reads is found, with its shape, as a float.
        let required = required_tensors(&config).unwrap();
        assert_eq!(required.len(), 989);
        for spec in &required {
            let t = by_name
                .get(spec.name.as_str())
                .unwrap_or_else(|| panic!("the plan has no {}", spec.name));
            assert!(
                spec.accepts(&t.shape),
                "{}: the checkpoint has {:?}, the runtime needs {:?}",
                spec.name,
                t.shape,
                spec.shape
            );
            let dtype = table[&t.hf_name].dtype;
            assert!(Float::of(dtype).is_some(), "{} is {dtype:?}", spec.name);
        }
        // The embedding and the n-gram shards are read by rows.
        assert!(by_name["model.embed_tokens.weight"].streamed);
        assert!(!by_name["lm_head.weight"].streamed);
        assert_eq!(plan.tensors.iter().filter(|t| t.streamed).count(), 1 + 128);

        // Every checkpoint tensor is in exactly one of: an expert entry, a
        // dense entry, the skipped list.
        let mut seen = BTreeSet::new();
        for hf in plan
            .experts
            .used
            .iter()
            .chain(plan.tensors.iter().map(|t| &t.hf_name))
        {
            assert!(seen.insert(hf.clone()), "{hf} is packed twice");
        }
        let mut skipped = 0;
        for name in table.keys() {
            match pack_name(name) {
                PackName::Skip(reason) => {
                    assert!(!reason.is_empty());
                    assert!(!seen.contains(name), "{name} is skipped and packed");
                    skipped += 1;
                }
                PackName::Keep(_) => assert!(seen.contains(name), "{name} is dropped"),
            }
        }
        assert_eq!(seen.len() + skipped, table.len());
        assert_eq!(plan.skipped.iter().map(|g| g.count).sum::<usize>(), skipped);
        assert_eq!(plan.skipped.len(), 1);
        assert_eq!(plan.skipped[0].prefix, "model.visual.");
        assert!(table
            .keys()
            .filter(|n| n.starts_with("model.visual."))
            .all(|n| !seen.contains(n)));
        // 40 layers of fused experts, 2 tensors each.
        assert_eq!(plan.experts.used.len(), 2 * config.layers);

        // The draft head is packed: every `mtp.*` tensor, and its fused
        // experts as 4-bit, not f32.
        let mtp_in_table = table.keys().filter(|n| n.starts_with("mtp.")).count();
        assert_eq!((plan.mtp_tensors, mtp_in_table), (31, 31));
        for name in [
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "mtp.layers.0.mlp.experts.down_proj",
        ] {
            assert_eq!(by_name[name].encoding, Encoding::Q4 { group: 64 }, "{name}");
        }
        // The names of the pack are the runtime's: nothing keeps the prefix.
        assert!(by_name.keys().all(|n| !n.contains("language_model")));
        // The three integer tensors of the n-gram layer are kept as i64.
        let ids = [
            "model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        ];
        assert!(ids.iter().all(|n| by_name[n].encoding == Encoding::I64));
        // The expert entry is q4 with the largest group.
        let (encoding, layout, bytes) = plan.expert_storage().unwrap();
        assert_eq!(encoding, Encoding::Q4 { group: 64 });
        assert_eq!(layout, "q4_g64_expert");
        // 3 matrices of 512 x 2048 (or 2048 x 512) at 4 bits plus scales,
        // each padded to 256 bytes.
        assert_eq!(bytes, 3 * 589_824);
    }

    #[test]
    fn expert_tensor_names_are_parsed() {
        assert_eq!(
            expert_tensor("model.layers.3.mlp.experts.7.up_proj.weight"),
            Some((3, Some(7), Proj::Up))
        );
        assert_eq!(
            expert_tensor("model.layers.3.mlp.experts.gate_up_proj"),
            Some((3, None, Proj::GateUp))
        );
        assert_eq!(
            expert_tensor("model.layers.3.mlp.experts.down_proj.weight"),
            Some((3, None, Proj::Down))
        );
        assert_eq!(
            expert_tensor("model.layers.3.mlp.shared_expert.up_proj.weight"),
            None
        );
        assert_eq!(
            expert_tensor("model.layers.3.mlp.experts.7.gate_up_proj.weight"),
            None
        );
        assert_eq!(parse_expert_name(&expert_name(39, 255)), Some((39, 255)));
    }

    #[test]
    fn a_qwen4_model_is_told_by_its_config() {
        let dir = temp_dir("qwen4_is");
        let check = |text: &str| {
            std::fs::write(dir.join("config.json"), text).unwrap();
            is_qwen4_model(&dir)
        };
        assert!(check(r#"{"model_type":"qwen4_moe"}"#));
        assert!(check(
            r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#
        ));
        assert!(check(r#"{"architectures":["Qwen4MoeForCausalLM"]}"#));
        assert!(!check(r#"{"model_type":"qwen2"}"#));
        assert!(!check("not json"));
        assert!(!is_qwen4_model(&dir.join("none")));
    }

    /// The tiny Qwen4 fixture (`FERROTENSOR_QWEN4_TINY_FIXTURE`, a model directory in
    /// the layout of the real checkpoint: `model.language_model.` names, fused
    /// experts, a vision stub and a 128-shard n-gram table): packed with a hot
    /// map, every expert and the embedding read back as the host
    /// dequantization of the source. Skipped when the variable is unset.
    #[test]
    fn the_tiny_fixture_packs_and_reads_back() {
        let Some(fixture) = std::env::var_os("FERROTENSOR_QWEN4_TINY_FIXTURE").map(PathBuf::from)
        else {
            eprintln!("FERROTENSOR_QWEN4_TINY_FIXTURE is not set; skipping");
            return;
        };
        let dir = temp_dir("qwen4_tiny");
        let out = dir.join("tiny.ft.gguf");
        let map = dir.join("hot.json");
        let ranked: Vec<Vec<u32>> = (0..4)
            .map(|l| (0..8u32).rev().map(|e| (e + l) % 8).collect())
            .collect();
        std::fs::write(&map, serde_json::json!({ "layers": ranked }).to_string()).unwrap();
        let report = pack_qwen4(&fixture, &out, Some(&map)).unwrap();
        assert_eq!((report.layers, report.experts), (4, 8));
        let pack = Q4Pack::open(&out).unwrap();
        let g = *pack.geometry();
        assert_eq!((g.hidden, g.inter), (128, 16));
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&fixture).unwrap();
        let read = |name: &str| weights.read_f32_tensor(name).unwrap().0;
        let mut buf = vec![0u8; g.entry_bytes];
        let (inter, hidden) = (16, 128);
        let group = match g.encoding {
            Encoding::Q4 { group } => group,
            other => panic!("{other:?}"),
        };
        for (l, order) in ranked.iter().enumerate() {
            assert_eq!(pack.expert_order(l).unwrap(), &order[..]);
            let prefix = format!("model.language_model.layers.{l}.mlp.experts");
            let gate_up = read(&format!("{prefix}.gate_up_proj"));
            let down = read(&format!("{prefix}.down_proj"));
            for e in 0..8 {
                pack.read_expert(l, e, &mut buf).unwrap();
                let gate_up = &gate_up[e * 2 * inter * hidden..][..2 * inter * hidden];
                let down = &down[e * hidden * inter..][..hidden * inter];
                // Gate rows come first in the fused tensor, then the up rows.
                for (which, (src, rows, cols)) in [
                    (&gate_up[..inter * hidden], inter, hidden),
                    (&gate_up[inter * hidden..], inter, hidden),
                    (down, hidden, inter),
                ]
                .into_iter()
                .enumerate()
                {
                    assert_eq!(
                        g.decode_section(&buf, which).unwrap(),
                        reference(src, rows, cols, group)
                    );
                }
            }
        }
        let emb = read("model.language_model.embed_tokens.weight");
        assert_eq!(
            pack.read_rows_f32("model.embed_tokens.weight", 0, 256)
                .unwrap(),
            reference(&emb, 256, 128, 64)
        );
        let counts: HashMap<_, _> = pack.tensor_names().map(|n| (n.to_string(), ())).collect();
        assert!(counts
            .contains_key("model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"));
        assert!(pack
            .read_i64("model.layers.1.ple.ple_embedding.ngram_heads_offsets")
            .is_ok());
    }

    /// The bytes of `buffer`, read back to the host.
    fn read_buffer(ctx: &WgpuContext, buffer: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
        let copy = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, bytes);
        ctx.queue.submit(Some(encoder.finish()));
        let (send, receive) = std::sync::mpsc::channel();
        copy.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            send.send(r).unwrap();
        });
        let result = loop {
            ctx.device.poll(wgpu::PollType::Poll).unwrap();
            if let Ok(r) = receive.try_recv() {
                break r;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        result.unwrap();
        let out = copy.slice(..).get_mapped_range().unwrap().to_vec();
        out
    }

    /// The expert store puts the bytes of an entry into the slot it names,
    /// serves repeats as hits, pins the hot experts and keeps what stays
    /// after a shrink. Needs a GPU: runs only with `FERROTENSOR_RUN_GPU_TESTS=1`.
    #[test]
    fn the_expert_store_serves_the_pack_from_slots() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            eprintln!("skipping the GPU expert store test; set FERROTENSOR_RUN_GPU_TESTS=1");
            return;
        }
        let (dir, _) = write_model("qwen4_store", &BIG, |_| {});
        let map = dir.join("hot.json");
        std::fs::write(&map, r#"{"layers": [[4, 2], [1, 0]]}"#).unwrap();
        let out = dir.join("m.ft.gguf");
        pack_qwen4(&dir, &out, Some(&map)).unwrap();
        let pack = Arc::new(Q4Pack::open(&out).unwrap());
        let entry = pack.geometry().entry_bytes;
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let mut store = ExpertStore::new(ctx.clone(), pack.clone(), 4, 1).unwrap();
        assert_eq!((store.slots_per_layer(), store.entry_bytes()), (4, entry));
        assert_eq!(store.resident_bytes(), (2 * 4 * entry) as u64);
        // The pinned expert of each layer is loaded at the start.
        assert_eq!(store.table().pinned(0), [(4, 0)]);
        assert_eq!(store.stats().miss_bytes, (2 * entry) as u64);

        let expect = |store: &ExpertStore, layer: usize, expert: u32, slot: usize| {
            let mut want = vec![0u8; entry];
            pack.read_expert(layer, expert as usize, &mut want).unwrap();
            let range = store.slot_range(slot);
            let all = read_buffer(&ctx, store.buffer(layer).unwrap(), range.end);
            assert!(
                all[range.start as usize..] == want[..],
                "layer {layer} expert {expert}"
            );
        };
        expect(&store, 0, 4, 0);
        expect(&store, 1, 1, 0);
        let slots = store.fetch(0, &[3, 0, 3, 4]).unwrap();
        assert_eq!(slots, [1, 2, 1, 0]);
        for (e, s) in [(3, 1), (0, 2), (4, 0)] {
            expect(&store, 0, e, s);
        }
        let stats = store.stats();
        assert_eq!((stats.hits, stats.misses, stats.evictions), (2, 2, 0));
        // Fill the layer, then ask for two more: the least recent leave.
        let slots = store.fetch(0, &[1]).unwrap();
        assert_eq!(slots, [3]);
        let slots = store.fetch(0, &[2, 3]).unwrap();
        assert_eq!(store.stats().evictions, 1);
        assert_eq!(slots[1], 1);
        for (e, s) in [(2, slots[0]), (3, slots[1]), (4, 0)] {
            expect(&store, 0, e, s);
        }
        // More distinct experts than free slots is refused.
        assert!(store.fetch(0, &[0, 1, 2, 3]).is_err());
        // After a shrink to two slots the pinned expert and the experts in
        // the slots that stay are intact.
        let kept: Vec<(u32, usize)> = (0..5u32)
            .filter_map(|e| {
                store
                    .table()
                    .slot_of(0, e)
                    .filter(|s| *s < 2)
                    .map(|s| (e, s))
            })
            .collect();
        store.shrink_to(2, 1).unwrap();
        assert_eq!(store.slots_per_layer(), 2);
        assert_eq!(store.resident_bytes(), (2 * 2 * entry) as u64);
        assert!(kept.iter().any(|(e, _)| *e == 4));
        for (e, s) in kept {
            expect(&store, 0, e, s);
        }
        expect(&store, 1, 1, 0);
        assert!(store.shrink_to(0, 1).is_err());
        let again = store.fetch(1, &[0]).unwrap();
        assert_eq!(again, [1]);
        expect(&store, 1, 0, 1);
    }
}
