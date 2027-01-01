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
//! returns its index.

use super::{
    gguf_header, prepare_export, write_tensor, write_zeros, Arch, GgufPrecision, GgufTensor,
    MetaValue, PreparedExport, Result,
};
use crate::checkpoint::LoraCheckpoint;
use crate::merge::{
    adapters_by_target, check_float_values, check_output_parent, write_through_temp_file_checked,
    WriteError,
};
pub use ferrotensor_loader::pack::{
    read_pack_index, IndexEntry, PackError, PackIndex, PACK_ALIGNMENT,
};
use ferrotensor_loader::pack::{
    IndexFile, FORMAT, HASH_ALG_NONE, MAX_ENTRIES, MAX_INDEX_BYTES, TAIL_HEADER_LEN, TAIL_MAGIC,
    TAIL_VERSION, VERSION,
};
use std::io::{Seek, Write};
use std::path::Path;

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
    /// The context length written to the GGUF part. It is below the model's
    /// `max_position_embeddings` when the model has a sliding attention window,
    /// which llama.cpp and Ollama do not apply; Ferrotensor still reads the
    /// full `config.json` from the tail.
    pub context_length: usize,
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
    use half::slice::HalfFloatSliceExt;
    const TILE: usize = 32;
    let (n, k) = (tensor.shape[0], tensor.shape[1]);
    let mut values = vec![0.0f32; n * k];
    tensor.stored.decode(bytes, &mut values);
    // Process `TILE` output rows (`[col0..col1, n]`) at a time via a tiled
    // transpose so reads of `values` stay cache-local and f32 -> f16 runs in
    // SIMD batches, avoiding column-strided `k * 4`-byte misses.
    let mut band_f32 = vec![0.0f32; TILE * n];
    let mut band_f16 = vec![half::f16::ZERO; TILE * n];
    let mut band_bytes = vec![0u8; TILE * n * 2];
    let mut col0 = 0;
    while col0 < k {
        let cols = TILE.min(k - col0);
        let mut r0 = 0;
        while r0 < n {
            let rows = TILE.min(n - r0);
            for r in 0..rows {
                let src = &values[(r0 + r) * k + col0..(r0 + r) * k + col0 + cols];
                for (dc, &v) in src.iter().enumerate() {
                    band_f32[dc * n + r0 + r] = v;
                }
            }
            r0 += rows;
        }
        let count = cols * n;
        let h_slice = &mut band_f16[..count];
        h_slice.convert_from_f32_slice(&band_f32[..count]);
        let b_slice = &mut band_bytes[..count * 2];
        for (dst, &h) in b_slice
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(h_slice.iter())
        {
            *dst = h.to_le_bytes();
        }
        out.write_all(b_slice)?;
        col0 += cols;
    }
    Ok(())
}

/// Fails when an f16 write of a non-f16 `tensor` would turn a finite value
/// above 65504 into infinity or encounters a non-finite value. Stored f16
/// tensors cannot overflow f16 and are checked for non-finite values while
/// being written so they are not read twice.
fn check_f16_range(
    weights: &ferrotensor_loader::WeightsContext,
    tensor: &GgufTensor<'_>,
) -> Result<()> {
    if tensor.values.is_some()
        || tensor.target != super::Float::F16
        || tensor.stored == super::Float::F16
    {
        return Ok(());
    }
    let mut bad: Option<String> = None;
    weights.read_bytes(&tensor.source, |bytes, _| {
        let mut values = vec![0.0f32; bytes.len() / tensor.stored.width()];
        tensor.stored.decode(bytes, &mut values);
        if let Err(WriteError::Data(msg)) = check_float_values(
            &tensor.source,
            &values,
            tensor.target,
            "pack stores f16 weights",
        ) {
            bad = Some(msg);
        }
    })?;
    match bad {
        Some(msg) => Err(msg.into()),
        None => Ok(()),
    }
}

/// Write the Llama, Mistral, Qwen2 or Qwen3 model in `model_dir` to the new FerroPack file
/// `out`, named `name`: the GGUF part [`export_gguf`](super::export_gguf)
/// writes, 16 KiB aligned, then the tail. With `adapter`, its tensors go in
/// the tail unmerged, so llama.cpp runs the base model.
///
/// # Errors
///
/// Fails, before writing, for every input [`export_gguf`](super::export_gguf) refuses, when
/// `out` exists, when the adapter is a PiSSA adapter, holds base weights or
/// does not match the base, and when a bf16 or f32 weight holds a value above
/// the f16 range. Non-finite values in stored f16 or f32-targeted weights are
/// found while writing, and the unfinished temporary file is removed. I/O
/// errors while writing are returned as they occur, as `std::io::Error`.
pub fn pack(
    model_dir: &Path,
    name: &str,
    adapter: Option<&LoraCheckpoint>,
    out: &Path,
) -> Result<PackReport> {
    if out.exists() {
        return Err(format!("{} exists; pack writes a new file", out.display()).into());
    }
    check_output_parent(out)?;
    let PreparedExport {
        arch,
        weights,
        tensors,
        mut metadata,
        context_length,
        fused,
    } = prepare_export(model_dir, name, None, GgufPrecision::F16, PACK_ALIGNMENT)?;
    // The reader checks a pack against the tensor names of a Llama-style model.
    if matches!(arch, Arch::Gpt2 | Arch::Phi3) {
        return Err(format!(
            "{} has model_type {}; pack writes llama, mistral, qwen2 and qwen3 models only (and \
             qwen4_moe); export-gguf writes this one",
            model_dir.join("config.json").display(),
            arch.name()
        )
        .into());
    }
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
        adapters_by_target(adapter, &weights, Ok(&fused))?;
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
        // The reader takes what is not in the checkpoint from config.json.
        if tensor.values.is_none() {
            gguf_entries.push(gguf_entry(tensor, data_offset + data_len));
        }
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
            let mut text = serde_json::json!({
                "rank": meta.rank,
                "alpha": meta.alpha,
                "target_modules": meta.target_modules,
            });
            if let Some(tpl) = meta.chat_template.as_deref().filter(|s| !s.is_empty()) {
                text["chat_template"] = serde_json::Value::String(tpl.to_string());
            }
            items.push(blob("lora", "lora.json", serde_json::to_vec(&text)?));
        }
    }
    // tokenizer_config.json names the bos token, which the tokenizer reads.
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
    ] {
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

    write_through_temp_file_checked(out, |file| {
        file.write_all(&header)?;
        for tensor in &tensors {
            write_tensor(&weights, tensor, file, PACK_ALIGNMENT)?;
        }
        if file.stream_position()? != tail_offset {
            return Err(WriteError::Io(std::io::Error::other(
                "internal error: the data region does not end where the tail starts",
            )));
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
                        .map_err(|e| WriteError::Io(std::io::Error::other(e)))?;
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
        context_length,
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::type_complexity
)]
mod tests {
    use super::*;
    use crate::gguf::tests::{
        parse, rank2_adapter, tiny_values, write_tiny_llama3, write_tiny_model, Parsed,
    };
    use crate::gguf::{export_gguf, GgufPrecision};
    use crate::merge::temp_files_of;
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
        // 12 shared + 8 own + 3 blobs of the model directory
        // (tokenizer.json, tokenizer_config.json, config.json).
        assert_eq!(index.entries.len(), 23);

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
        assert_eq!((shared, own, blobs), (12, 8, 3));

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
        assert_eq!(lora_index.entries.len(), 23 + 3);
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
        assert_eq!((skipped.skipped, skipped.entries.len()), (1, 22));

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
        assert!(!out.exists());
        let left = temp_files_of(&out);
        assert!(left.is_empty(), "temporary files left: {left:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pack_skips_precheck_for_stored_f16_and_refuses_non_finite_while_writing() {
        let dir = write_tiny_model("pack_f16_non_finite");
        let tensors = source(&dir);
        let write_f16 = |up_bits: Option<u16>| {
            let owned: Vec<_> = tensors
                .iter()
                .map(|(n, (s, vals))| {
                    let f16 = s.len() == 2;
                    let mut bytes = encoded(vals.iter().copied(), f16);
                    if let (Some(bits), true) = (up_bits, n == "model.layers.0.mlp.up_proj.weight")
                    {
                        bytes[..2].copy_from_slice(&bits.to_le_bytes());
                    }
                    let dt = if f16 {
                        safetensors::Dtype::F16
                    } else {
                        safetensors::Dtype::F32
                    };
                    (n.clone(), dt, s.clone(), bytes)
                })
                .collect();
            let views = owned.iter().map(|(n, dt, s, d)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(*dt, s.clone(), d).unwrap(),
                )
            });
            std::fs::write(
                dir.join("model.safetensors"),
                safetensors::tensor::serialize(views, &None).unwrap(),
            )
            .unwrap();
        };

        // Pre-write check_f16_range skips stored f16 without reading it; pack
        // still refuses non-finite stored f16 while writing and deletes temp files.
        write_f16(Some(0x7e00));
        let mut weights = WeightsContext::new();
        weights.load_model_dir(&dir).unwrap();
        let up = GgufTensor {
            name: "blk.0.ffn_up.weight".into(),
            source: "model.layers.0.mlp.up_proj.weight".into(),
            shape: vec![4, 8],
            values: None,
            stored: crate::merge::Float::F16,
            target: crate::merge::Float::F16,
            rope_heads: None,
            transposed: false,
            low_ranks: Vec::new(),
        };
        check_f16_range(&weights, &up).unwrap();
        assert!(weights.tensors_read().is_empty());

        let out = dir.join("tiny.ft.gguf");
        let err = pack(&dir, "tiny", None, &out).unwrap_err().to_string();
        assert!(
            err.contains("model.layers.0.mlp.up_proj.weight") && err.contains("non-finite"),
            "{err}"
        );
        assert!(!out.exists() && temp_files_of(&out).is_empty());

        write_f16(None);
        pack(&dir, "tiny", None, &out).unwrap();
        assert!(out.is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    // ---- Loading (S2): the reader side, against the source tensors. ----

    use ferrotensor_loader::pack::PackFile;
    use ferrotensor_loader::{LoaderError, ModelLoader, WeightsContext};

    /// A packed tiny model, opened: its directory, file path and the source
    /// tensors.
    fn opened(
        tag: &str,
        adapter: Option<&LoraCheckpoint>,
    ) -> (PathBuf, PathBuf, HashMap<String, (Vec<usize>, Vec<f32>)>) {
        let (dir, _, _) = packed(tag, adapter);
        let source = source(&dir);
        let file = dir.join("tiny.ft.gguf");
        (dir, file, source)
    }

    /// `bytes` with the first `from` replaced by `to`, which is as long.
    fn patched(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        assert_eq!(from.len(), to.len());
        let at = bytes
            .windows(from.len())
            .position(|w| w == from)
            .expect("the bytes to patch are in the file");
        let mut out = bytes.to_vec();
        out[at..at + to.len()].copy_from_slice(to);
        out
    }

    fn open_message(path: &Path, bytes: &[u8]) -> String {
        let bad = path.with_file_name("hostile.ft.gguf");
        std::fs::write(&bad, bytes).unwrap();
        match PackFile::open(&bad) {
            Ok(_) => panic!("the hostile file opened"),
            Err(LoaderError::Pack(e)) => e.to_string(),
            Err(e) => panic!("not a pack error: {e}"),
        }
    }

    #[test]
    fn s2_every_tensor_reads_back_as_the_f16_rounded_source() {
        let (dir, file, source) = opened("pack_s2_read", None);
        let mut weights = WeightsContext::new();
        weights.load_pack(PackFile::open(&file).unwrap());
        let mut names: Vec<&str> = weights.tensor_names().collect();
        names.sort_unstable();
        let mut want: Vec<&str> = source
            .keys()
            .map(String::as_str)
            .filter(|n| !n.ends_with("inv_freq"))
            .collect();
        want.sort_unstable();
        assert_eq!(names, want);
        for name in want {
            let (shape, values) = &source[name];
            let one_d = shape.len() == 1;
            let meta = weights.get_tensor_metadata(name).unwrap();
            assert_eq!(&meta.shape, shape, "{name}");
            assert_eq!(
                meta.dtype,
                if one_d {
                    safetensors::Dtype::F32
                } else {
                    safetensors::Dtype::F16
                },
                "{name}"
            );
            let (got, got_shape) = weights.read_f32_tensor(name).unwrap();
            assert_eq!(&got_shape, shape, "{name}");
            // Norms keep f32; every 2-D tensor is the f16 rounding of the
            // source, in the source order (a linear is stored transposed).
            let expect: Vec<u32> = values
                .iter()
                .map(|v| {
                    if one_d {
                        *v
                    } else {
                        half::f16::from_f32(*v).to_f32()
                    }
                })
                .map(f32::to_bits)
                .collect();
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, expect, "{name}");
        }
        assert_eq!(weights.tensors_read().len(), 12);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn s2_a_linear_reads_as_the_f16_bytes_the_gpu_buffer_holds() {
        let (dir, file, source) = opened("pack_s2_linear", None);
        let mut weights = WeightsContext::new();
        weights.load_pack(PackFile::open(&file).unwrap());
        let name = "model.layers.0.mlp.down_proj.weight";
        let (shape, values) = &source[name];
        let (rows, cols) = (shape[0], shape[1]);
        let mut got = None;
        let found = weights
            .read_packed_linear(name, |bytes, shape| {
                got = Some((bytes.to_vec(), shape.to_vec()))
            })
            .unwrap();
        assert!(found);
        // [in, out] row-major f16: element (k, n) is the source (n, k).
        let mut want = Vec::new();
        for k in 0..cols {
            for n in 0..rows {
                want.extend(half::f16::from_f32(values[n * cols + k]).to_le_bytes());
            }
        }
        assert_eq!(got, Some((want, vec![cols, rows])));
        // The embedding is shared, not a linear; an unknown name is not found.
        assert!(!weights
            .read_packed_linear("model.embed_tokens.weight", |_, _| {})
            .unwrap());
        assert!(!weights.read_packed_linear("nope", |_, _| {}).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn s2_a_safetensors_file_overrides_the_pack() {
        let (dir, file, _) = opened("pack_s2_override", None);
        let mut weights = WeightsContext::new();
        weights.load_pack(PackFile::open(&file).unwrap());
        weights.load_file(dir.join("model.safetensors")).unwrap();
        let name = "model.layers.0.mlp.down_proj.weight";
        // The f32 source, not the f16 pack: the file wins and the packed
        // reader steps aside.
        assert_eq!(
            weights.get_tensor_metadata(name).unwrap().dtype,
            safetensors::Dtype::F32
        );
        assert!(!weights.read_packed_linear(name, |_, _| {}).unwrap());
        let count = weights.tensor_names().filter(|n| *n == name).count();
        assert_eq!(count, 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn s2_config_and_tokenizer_come_from_the_tail_and_the_config_is_checked() {
        let (dir, file, _) = opened("pack_s2_blobs", None);
        let pack = PackFile::open(&file).unwrap();
        for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
            assert_eq!(
                pack.blob(name).unwrap().unwrap(),
                std::fs::read(dir.join(name)).unwrap(),
                "{name}"
            );
        }
        let bytes = pack.blob("config.json").unwrap().unwrap();
        let config = ModelLoader::config_from_bytes(&file, bytes).unwrap();
        pack.check_config(&config).unwrap();

        let mut wider = config.clone();
        wider.intermediate_size += 1;
        let message = pack.check_config(&wider).unwrap_err().to_string();
        assert!(
            message.contains("has the shape [4, 8], but config.json gives [5, 8]"),
            "{message}"
        );
        let mut deeper = config.clone();
        deeper.num_hidden_layers = 2;
        let message = pack.check_config(&deeper).unwrap_err().to_string();
        assert!(
            message.contains("has no tensor model.layers.1."),
            "{message}"
        );
        let mut shallower = config;
        shallower.num_hidden_layers = 0;
        let message = pack.check_config(&shallower).unwrap_err().to_string();
        assert!(message.contains("does not describe"), "{message}");

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn s2_the_adapter_in_the_tail_is_the_adapter_that_was_packed() {
        let mut adapter = rank2_adapter(&[("model.layers.0.self_attn.q_proj", 8, 8)]);
        adapter.metadata.as_mut().unwrap().chat_template = Some("chatml".to_string());
        let (dir, file, _) = opened("pack_s2_lora", Some(&adapter));
        let pack = PackFile::open(&file).unwrap();
        let got = crate::checkpoint::lora_checkpoint_from_pack(&pack)
            .unwrap()
            .expect("an adapter");
        assert_eq!(got.metadata, adapter.metadata);
        assert_eq!(got.tensors, adapter.tensors);
        // A pack without one has none.
        let (dir2, file2, _) = opened("pack_s2_nolora", None);
        let none = crate::checkpoint::lora_checkpoint_from_pack(&PackFile::open(&file2).unwrap());
        assert!(none.unwrap().is_none());
        std::fs::remove_dir_all(dir).unwrap();
        std::fs::remove_dir_all(dir2).unwrap();
    }

    #[test]
    fn s2_hostile_packs_are_refused_with_a_message() {
        let (dir, file, _) = opened("pack_s2_hostile", None);
        let bytes = std::fs::read(&file).unwrap();
        let index = read_pack_index(&bytes).unwrap();
        let tail = index.tail_offset as usize;

        // A hash algorithm this reader does not have.
        let mut hashed = bytes.clone();
        hashed[tail + 12] = 1;
        let message = open_message(&file, &hashed);
        assert!(message.contains("hash_alg 1 is not known"), "{message}");

        // A required entry with a layout it does not know.
        let message = open_message(
            &file,
            &patched(&bytes, b"\"layout\":\"f16_nk\"", b"\"layout\":\"f16_zz\""),
        );
        assert!(message.contains("does not know"), "{message}");

        // An own copy it cannot read leaves a linear without one.
        let message = open_message(
            &file,
            &patched(&bytes, b"\"layout\":\"f16_kn\"", b"\"layout\":\"f16_zz\""),
        );
        assert!(message.contains("has no f16_kn copy"), "{message}");

        // A truncated file, and a file that is not GGUF at all.
        let message = open_message(&file, &bytes[..bytes.len() - 100]);
        assert!(message.contains("truncated or changed"), "{message}");
        let message = open_message(&file, b"not a model file at all");
        assert!(
            message.contains("magic") || message.contains("short"),
            "{message}"
        );

        // A plain GGUF file, which has no tail.
        let plain = dir.join("plain.gguf");
        crate::gguf::export_gguf(&dir, "tiny", None, &plain, crate::gguf::GgufPrecision::F16)
            .unwrap();
        let message = open_message(&file, &std::fs::read(&plain).unwrap());
        assert!(message.contains("without ferrotensor.format"), "{message}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// llama.cpp reads the rotary factors from the GGUF part; Ferrotensor
    /// computes them from `config.json`, so the index leaves them out.
    #[test]
    fn a_llama_3_pack_has_the_rope_factors_in_its_gguf_part_only() {
        let dir = write_tiny_llama3("pack_llama3", true);
        let file = dir.join("tiny.ft.gguf");
        let report = pack(&dir, "tiny", None, &file).unwrap();
        assert_eq!(report.gguf_tensors, 13);
        let bytes = std::fs::read(&file).unwrap();
        assert_eq!(parse(&bytes).tensors[0].0, "rope_freqs.weight");
        let index = read_pack_index(&bytes).unwrap();
        let base = index.entries.iter().filter(|e| e.store == "gguf");
        assert_eq!(base.count(), 12);
        let opened = PackFile::open(&file).unwrap();
        let config = opened.blob("config.json").unwrap().unwrap();
        let config = ModelLoader::config_from_bytes(&file, config).unwrap();
        opened.check_config(&config).unwrap();
        assert!(ferrotensor_graph::rope::rope_scaling(&config)
            .unwrap()
            .is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn write_own_handles_non_tile_aligned_shapes() {
        let (n, k) = (35usize, 37usize);
        let values: Vec<f32> = (0..n * k)
            .map(|i| ((i * 53 % 199) as f32 - 99.0) * 0.02)
            .collect();
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensor = GgufTensor {
            name: "blk.0.attn_q.weight".into(),
            source: "model.layers.0.self_attn.q_proj.weight".into(),
            shape: vec![n, k],
            values: None,
            stored: crate::merge::Float::F32,
            target: crate::merge::Float::F16,
            rope_heads: None,
            transposed: false,
            low_ranks: Vec::new(),
        };
        let mut got = Vec::new();
        write_own(&tensor, &raw, &mut got).unwrap();
        let mut want = Vec::with_capacity(n * k * 2);
        for col in 0..k {
            for r in 0..n {
                want.extend_from_slice(&half::f16::from_f32(values[r * k + col]).to_le_bytes());
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn pack_into_missing_parent_directory_names_the_output_path() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-pack-missing-parent-{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("no-such-dir").join("model.ft.gguf");
        let err = pack(&dir, "tiny", None, &out).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&out.display().to_string()),
            "error must name output path: {msg}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pack_reports_shortened_context_length_for_sliding_window_mistral() {
        let dir = write_tiny_model("pack-mistral-window");
        let cfg_path = dir.join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        config["model_type"] = "mistral".into();
        config["max_position_embeddings"] = 64.into();
        config["sliding_window"] = 16.into();
        std::fs::write(&cfg_path, config.to_string()).unwrap();

        let out = dir.join("mistral.ft.gguf");
        let report = pack(&dir, "mistral", None, &out).unwrap();
        assert_eq!(report.context_length, 16);
        let parsed = parse(&std::fs::read(&out).unwrap());
        assert!(parsed
            .metadata
            .contains(&("llama.context_length".to_string(), MetaValue::U32(16))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pack_preserves_bos_for_chatml_model_with_own_template_and_postprocessor() {
        let dir = write_tiny_model("pack-chatml-bos");
        // Model with `<|im_start|>` (id 4), `<|im_end|>` (id 5), `<s>` (id 6),
        // post-processor prepending `<s>` (id 6), its own ChatML template, and
        // neither `bos_token` nor `add_bos_token` in configs.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}}
                ],
                "pair": [
                    {"SpecialToken": {"id": "<s>", "type_id": 0}},
                    {"Sequence": {"id": "A", "type_id": 0}},
                    {"Sequence": {"id": "B", "type_id": 1}}
                ],
                "special_tokens": {
                    "<s>": {"id": "<s>", "ids": [6], "tokens": ["<s>"]}
                }
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "added_tokens": [
                {"id": 4, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 6, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "d": 3,
                    "<|im_start|>": 4, "<|im_end|>": 5, "<s>": 6, "e": 7
                },
                "merges": []
            }
        });
        std::fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
        let tok_cfg = serde_json::json!({
            "eos_token": "<|im_end|>",
            "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
        });
        std::fs::write(dir.join("tokenizer_config.json"), tok_cfg.to_string()).unwrap();

        let out = dir.join("chatml.ft.gguf");
        pack(&dir, "chatml", None, &out).unwrap();
        let parsed = parse(&std::fs::read(&out).unwrap());
        assert!(parsed
            .metadata
            .contains(&("tokenizer.ggml.add_bos_token".into(), MetaValue::Bool(true))));
        assert!(parsed
            .metadata
            .contains(&("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(6))));

        let dir_tok = ferrotensor_loader::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let pf = PackFile::open(&out).unwrap();
        let tok_bytes = pf.blob("tokenizer.json").unwrap().unwrap();
        let cfg_bytes = pf.blob("tokenizer_config.json").unwrap().unwrap();
        let model_cfg_bytes = pf.blob("config.json").unwrap().unwrap();
        let pack_tok = ferrotensor_loader::Tokenizer::from_json_text_with_config_and_templates(
            &out,
            std::str::from_utf8(tok_bytes).unwrap(),
            Some(std::str::from_utf8(cfg_bytes).unwrap()),
            Some(std::str::from_utf8(model_cfg_bytes).unwrap()),
            None,
            pf.chat_template(),
            pf.add_bos_token(),
        )
        .unwrap();
        let dir_ids = dir_tok.encode_conversation(None, &["a"]).unwrap();
        let pack_ids = pack_tok.encode_conversation(None, &["a"]).unwrap();
        assert_eq!(dir_ids.first(), Some(&6), "dir ids: {dir_ids:?}");
        assert_eq!(pack_ids, dir_ids, "pack lost BOS vs dir");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
