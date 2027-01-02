//! Where the weights of a Qwen4 model come from: a checkpoint directory of
//! safetensors files, or a Qwen4 FerroPack. The model asks for tensors by
//! their pack names (the Hugging Face names of the text model without any
//! `language_model.` prefix) and reads experts, embedding rows and n-gram rows
//! one at a time, so neither source has to hold the model in memory.

use super::ngram::NgramRows;
use super::Qwen4Error;
use ferrotensor_loader::nocache::StagingBuf;
use ferrotensor_loader::q4pack::{Encoding, Q4Pack, Q4Rows};
use ferrotensor_loader::q8side::{Q8Rows, Q8Sidecar};
use ferrotensor_loader::qwen4_names::pack_names;
use ferrotensor_loader::WeightsContext;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// How a source stores its routed experts when it can hand them out as the
/// 4-bit entries of a pack, without decoding them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawExperts {
    /// Weights per scale and minimum.
    pub group: usize,
    /// Bytes of one entry, which is also the size of a q4 expert slot.
    pub entry_bytes: usize,
}

/// Reads the weights of a Qwen4 model as f32.
pub trait Qwen4Source: Send + Sync {
    /// Dimensions of tensor `name`, or `None` when it is not there.
    fn shape(&self, name: &str) -> Option<Vec<usize>>;

    /// The whole tensor `name`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the tensor is missing or unreadable.
    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error>;

    /// Rows `first..first + count` of the 2-D tensor `name`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the tensor is missing, is not a matrix or
    /// has fewer rows.
    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error>;

    /// Rows `first..first + count` of the 2-D tensor `name` as 4-bit words,
    /// when the source stores it at 4 bits and can hand it out undecoded, so
    /// that the GPU can keep it at 4 bits. `None` otherwise (the default):
    /// the caller then reads [`rows`](Self::rows).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the tensor is missing or has fewer rows.
    fn q4_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q4Rows>, Qwen4Error> {
        let _ = (name, first, count);
        Ok(None)
    }

    /// The bytes of the words of [`q4_rows`](Self::q4_rows) at the start of
    /// `buf`, the rest of it zero, and the group; `None` where `q4_rows` has
    /// none.
    ///
    /// # Errors
    /// As [`q4_rows`](Self::q4_rows), and for a `buf` that is too short.
    fn q4_rows_into(
        &self,
        name: &str,
        first: usize,
        count: usize,
        buf: &mut [u8],
    ) -> Result<Option<usize>, Qwen4Error> {
        let Some(rows) = self.q4_rows(name, first, count)? else {
            return Ok(None);
        };
        let Some((out, rest)) = buf.split_at_mut_checked(4 * rows.words.len()) else {
            return Err(Qwen4Error(format!(
                "{count} rows of {name} do not fit in {} bytes",
                buf.len()
            )));
        };
        for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(&rows.words) {
            *bytes = word.to_le_bytes();
        }
        rest.fill(0);
        Ok(Some(rows.group))
    }

    /// Rows `first..first + count` of the 2-D tensor `name` as 8-bit words,
    /// when the source holds it at 8 bits, so that the GPU can keep it so.
    /// `None` otherwise (the default). A caller asks this before
    /// [`q4_rows`](Self::q4_rows). With a `count` of 0 nothing is read, and
    /// the answer says whether the source holds the tensor so.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the tensor has fewer rows.
    fn q8_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q8Rows>, Qwen4Error> {
        let _ = (name, first, count);
        Ok(None)
    }

    /// The routed expert `expert` of layer `layer`: the gate and up matrices
    /// (`[inter, hidden]` each, gate rows first) as one `[2 * inter, hidden]`
    /// block, and the down matrix `[hidden, inter]`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the expert is missing or unreadable.
    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error>;

    /// The layout of [`expert_raw`](Self::expert_raw), or `None` when the
    /// source cannot give its experts undecoded (the default).
    fn raw_experts(&self) -> Option<RawExperts> {
        None
    }

    /// Reads the entry of the routed expert `expert` of layer `layer`, 4-bit
    /// as stored, into `buf`, which is `entry_bytes` long.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the source has no raw experts, the
    /// expert is missing, or `buf` has the wrong length.
    fn expert_raw(&self, layer: usize, expert: usize, buf: &mut [u8]) -> Result<(), Qwen4Error> {
        let _ = (layer, expert, buf);
        Err(err("this source has no raw 4-bit experts"))
    }

    /// [`expert_raw`](Self::expert_raw) into a staging buffer made for
    /// `entry_bytes`, which several threads may fill at once. A source can
    /// read around the page cache here; the default reads as `expert_raw`.
    ///
    /// # Errors
    /// As [`expert_raw`](Self::expert_raw).
    fn expert_raw_staged(
        &self,
        layer: usize,
        expert: usize,
        staging: &mut StagingBuf,
    ) -> Result<(), Qwen4Error> {
        self.expert_raw(layer, expert, staging.entry_mut())
    }

    /// [`expert_raw_staged`](Self::expert_raw_staged) into memory that the GPU
    /// reads the expert from. After an error `buf` holds any bytes.
    ///
    /// # Errors
    /// As [`expert_raw`](Self::expert_raw).
    fn expert_raw_into(
        &self,
        layer: usize,
        expert: usize,
        buf: &mut [u8],
    ) -> Result<(), Qwen4Error> {
        self.expert_raw(layer, expert, buf)
    }
}

fn err(what: impl std::fmt::Display) -> Qwen4Error {
    Qwen4Error(what.to_string())
}

/// A checkpoint directory (`model.safetensors` or an indexed set of shards).
/// Experts are stored either one tensor per expert or fused per layer; both
/// are read. Tensors are asked for by their pack name (`model.layers.N...`),
/// which [`pack_names`] maps to the name the checkpoint uses, with or without
/// the `model.language_model.` prefix of a multimodal checkpoint.
pub struct DirSource {
    weights: WeightsContext,
    /// Checkpoint name of every pack name.
    names: BTreeMap<String, String>,
}

impl DirSource {
    /// Opens the safetensors files of `dir`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the directory holds no readable files.
    pub fn open(dir: &Path) -> Result<Self, Qwen4Error> {
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).map_err(err)?;
        let names = pack_names(weights.tensor_names()).map_err(err)?;
        Ok(Self { weights, names })
    }

    /// The name the checkpoint uses for the pack name `name`.
    fn real(&self, name: &str) -> Result<&str, Qwen4Error> {
        self.names
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| err(format!("{name}: no such tensor")))
    }

    /// Elements `first..first + count` of tensor `name`, as f32.
    fn slice(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        self.weights
            .read_f32_range(self.real(name)?, first, count)
            .map_err(err)
    }
}

impl Qwen4Source for DirSource {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        let real = self.names.get(name)?;
        self.weights
            .get_tensor_info(real)
            .ok()
            .flatten()
            .map(|m| m.shape)
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        self.weights
            .read_f32_tensor(self.real(name)?)
            .map(|(data, _)| data)
            .map_err(err)
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        let shape = self
            .shape(name)
            .ok_or_else(|| err(format!("{name}: no such tensor")))?;
        let [rows, cols] = shape[..] else {
            return Err(err(format!("{name}: {shape:?} is not a matrix")));
        };
        if first.checked_add(count).is_none_or(|end| end > rows) {
            return Err(err(format!("{name}: rows past its {rows}")));
        }
        self.slice(name, first * cols, count * cols)
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        let p = format!("model.layers.{layer}.mlp.experts");
        if let Some(shape) = self.shape(&format!("{p}.gate_up_proj")) {
            let [experts, rows2, hidden] = shape[..] else {
                return Err(err(format!("{p}.gate_up_proj: {shape:?} is not 3-D")));
            };
            if expert >= experts {
                return Err(err(format!("layer {layer} has no expert {expert}")));
            }
            let gate_up = self.slice(
                &format!("{p}.gate_up_proj"),
                expert * rows2 * hidden,
                rows2 * hidden,
            )?;
            let down_shape = self
                .shape(&format!("{p}.down_proj"))
                .ok_or_else(|| err(format!("{p}.down_proj is missing")))?;
            let per = down_shape.iter().skip(1).product::<usize>();
            let down = self.slice(&format!("{p}.down_proj"), expert * per, per)?;
            return Ok((gate_up, down));
        }
        let mut gate_up = self.tensor(&format!("{p}.{expert}.gate_proj.weight"))?;
        gate_up.extend(self.tensor(&format!("{p}.{expert}.up_proj.weight"))?);
        let down = self.tensor(&format!("{p}.{expert}.down_proj.weight"))?;
        Ok((gate_up, down))
    }
}

/// A Qwen4 FerroPack: dense weights are dequantized on read, experts are read
/// with one `pread` each.
pub struct PackSource {
    pack: Q4Pack,
}

impl PackSource {
    /// Opens the pack at `path`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the file is not a Qwen4 pack.
    pub fn open(path: &Path) -> Result<Self, Qwen4Error> {
        Ok(Self {
            pack: Q4Pack::open(path).map_err(err)?,
        })
    }

    /// The pack, for its blobs (`config.json`, `tokenizer.json`) and info.
    #[must_use]
    pub fn pack(&self) -> &Q4Pack {
        &self.pack
    }
}

impl Qwen4Source for PackSource {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.pack.tensor(name).map(|t| t.shape.clone())
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        self.pack
            .read_tensor_f32(name)
            .map(|(data, _)| data)
            .map_err(err)
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        self.pack.read_rows_f32(name, first, count).map_err(err)
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        let geometry = *self.pack.geometry();
        let mut entry = vec![0u8; geometry.entry_bytes];
        self.pack
            .read_expert(layer, expert, &mut entry)
            .map_err(err)?;
        let section = |which| {
            geometry
                .decode_section(&entry, which)
                .ok_or_else(|| err(format!("expert {expert} of layer {layer}: bad entry")))
        };
        let mut gate_up = section(0)?;
        gate_up.extend(section(1)?);
        Ok((gate_up, section(2)?))
    }

    fn q4_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q4Rows>, Qwen4Error> {
        self.pack.read_q4_rows(name, first, count).map_err(err)
    }

    fn q4_rows_into(
        &self,
        name: &str,
        first: usize,
        count: usize,
        buf: &mut [u8],
    ) -> Result<Option<usize>, Qwen4Error> {
        self.pack
            .read_q4_rows_into(name, first, count, buf)
            .map_err(err)
    }

    fn raw_experts(&self) -> Option<RawExperts> {
        let geometry = self.pack.geometry();
        match geometry.encoding {
            Encoding::Q4 { group } => Some(RawExperts {
                group,
                entry_bytes: geometry.entry_bytes,
            }),
            _ => None,
        }
    }

    fn expert_raw(&self, layer: usize, expert: usize, buf: &mut [u8]) -> Result<(), Qwen4Error> {
        self.pack.read_expert(layer, expert, buf).map_err(err)
    }

    fn expert_raw_staged(
        &self,
        layer: usize,
        expert: usize,
        staging: &mut StagingBuf,
    ) -> Result<(), Qwen4Error> {
        self.pack
            .read_expert_staged(layer, expert, staging)
            .map_err(err)
    }

    fn expert_raw_into(
        &self,
        layer: usize,
        expert: usize,
        buf: &mut [u8],
    ) -> Result<(), Qwen4Error> {
        self.pack.read_expert_into(layer, expert, buf).map_err(err)
    }
}

/// A source with a Q8 sidecar over it: the matrices the sidecar holds are
/// read from it, at 8 bits, and every other tensor from the source below.
pub struct SidecarSource {
    base: Arc<dyn Qwen4Source>,
    sidecar: Q8Sidecar,
}

impl SidecarSource {
    /// Puts the sidecar at `path` over `base`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the file is not a Q8 sidecar, or when it
    /// holds a matrix that `base` lacks or has in another shape, which means
    /// the sidecar was written for another model.
    pub fn open(base: Arc<dyn Qwen4Source>, path: &Path) -> Result<Self, Qwen4Error> {
        let sidecar = Q8Sidecar::open(path).map_err(err)?;
        for name in sidecar.tensor_names() {
            let ours = sidecar.shape(name).map(|(rows, cols)| vec![rows, cols]);
            let theirs = base.shape(name);
            if ours != theirs {
                return Err(err(format!(
                    "{}: {name} is {ours:?} in the sidecar and {theirs:?} in the model; \
                     the sidecar belongs to another model",
                    path.display()
                )));
            }
        }
        Ok(Self { base, sidecar })
    }

    /// How many matrices the sidecar replaces.
    #[must_use]
    pub fn tensors(&self) -> usize {
        self.sidecar.tensor_names().count()
    }

    /// Bytes of the 8-bit matrices.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.sidecar.bytes()
    }
}

impl Qwen4Source for SidecarSource {
    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        self.base.shape(name)
    }

    fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
        match self.sidecar.shape(name) {
            Some((rows, _)) => self.sidecar.read_rows_f32(name, 0, rows).map_err(err),
            None => self.base.tensor(name),
        }
    }

    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
        if self.sidecar.shape(name).is_some() {
            return self.sidecar.read_rows_f32(name, first, count).map_err(err);
        }
        self.base.rows(name, first, count)
    }

    fn q4_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q4Rows>, Qwen4Error> {
        // A matrix of the sidecar is never handed out at 4 bits: a caller
        // that cannot keep 8-bit words then reads the 8-bit values as f32.
        if self.sidecar.shape(name).is_some() {
            return Ok(None);
        }
        self.base.q4_rows(name, first, count)
    }

    fn q4_rows_into(
        &self,
        name: &str,
        first: usize,
        count: usize,
        buf: &mut [u8],
    ) -> Result<Option<usize>, Qwen4Error> {
        if self.sidecar.shape(name).is_some() {
            return Ok(None);
        }
        self.base.q4_rows_into(name, first, count, buf)
    }

    fn q8_rows(
        &self,
        name: &str,
        first: usize,
        count: usize,
    ) -> Result<Option<Q8Rows>, Qwen4Error> {
        if self.sidecar.shape(name).is_none() {
            return self.base.q8_rows(name, first, count);
        }
        self.sidecar
            .read_q8_rows(name, first, count)
            .map(Some)
            .map_err(err)
    }

    fn expert(&self, layer: usize, expert: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
        self.base.expert(layer, expert)
    }

    fn raw_experts(&self) -> Option<RawExperts> {
        self.base.raw_experts()
    }

    fn expert_raw(&self, layer: usize, expert: usize, buf: &mut [u8]) -> Result<(), Qwen4Error> {
        self.base.expert_raw(layer, expert, buf)
    }

    fn expert_raw_staged(
        &self,
        layer: usize,
        expert: usize,
        staging: &mut StagingBuf,
    ) -> Result<(), Qwen4Error> {
        self.base.expert_raw_staged(layer, expert, staging)
    }

    fn expert_raw_into(
        &self,
        layer: usize,
        expert: usize,
        buf: &mut [u8],
    ) -> Result<(), Qwen4Error> {
        self.base.expert_raw_into(layer, expert, buf)
    }
}

/// Threads that read the n-gram rows of one token. They wait for the disk and
/// hardly compute, so there may be more of them than cores.
const ROW_THREADS: usize = 16;

/// The n-gram table of a layer as shards of rows read from a source on
/// demand: `shard_{s}.weight` holds rows `s * rows_per_shard ..`.
pub struct SourceRows {
    source: Arc<dyn Qwen4Source>,
    shards: Vec<String>,
    rows_per_shard: usize,
    dim: usize,
}

impl SourceRows {
    /// The table `prefix.shard_{0..shards}.weight`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a shard is missing or the shards differ
    /// in shape.
    pub fn new(
        source: Arc<dyn Qwen4Source>,
        prefix: &str,
        shards: usize,
    ) -> Result<Self, Qwen4Error> {
        let names: Vec<String> = (0..shards)
            .map(|s| format!("{prefix}.shard_{s}.weight"))
            .collect();
        let first = source
            .shape(names.first().ok_or_else(|| err("no n-gram shards"))?)
            .ok_or_else(|| err(format!("{prefix}.shard_0.weight is missing")))?;
        let [rows_per_shard, dim] = first[..] else {
            return Err(err("an n-gram shard is not a matrix"));
        };
        for name in &names {
            if source.shape(name).as_deref() != Some(&first[..]) {
                return Err(err(format!("{name} is missing or differs from shard 0")));
            }
        }
        Ok(Self {
            source,
            shards: names,
            rows_per_shard,
            dim,
        })
    }
}

impl NgramRows for SourceRows {
    fn rows(&self) -> usize {
        self.rows_per_shard * self.shards.len()
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize, out: &mut [f32]) -> Result<(), Qwen4Error> {
        let (shard, within) = (row / self.rows_per_shard, row % self.rows_per_shard);
        let name = self
            .shards
            .get(shard)
            .ok_or_else(|| err(format!("n-gram row {row} is past the table")))?;
        let data = self.source.rows(name, within, 1)?;
        if data.len() != out.len() {
            return Err(err("n-gram row has the wrong width"));
        }
        out.copy_from_slice(&data);
        Ok(())
    }

    /// The rows of a token lie far apart in a table larger than the memory,
    /// so each is a read of the disk that waits; one after the other they
    /// took longer than several layers on the GPU.
    fn read_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), Qwen4Error> {
        let each = rows.len().div_ceil(ROW_THREADS).max(1);
        std::thread::scope(|scope| {
            let threads: Vec<_> = rows
                .chunks(each)
                .zip(out.chunks_mut(each * self.dim))
                .map(|(rows, out)| {
                    scope.spawn(move || {
                        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(self.dim)) {
                            self.read_row(row, out)?;
                        }
                        Ok::<(), Qwen4Error>(())
                    })
                })
                .collect();
            for thread in threads {
                thread
                    .join()
                    .map_err(|_| err("a thread that read n-gram rows panicked"))??;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    const DIM: usize = 5;
    const PER_SHARD: usize = 7;

    /// A table of three shards whose value at a row and a column is known.
    struct Table;

    fn value(row: usize, column: usize) -> f32 {
        (row * 100 + column) as f32
    }

    impl Qwen4Source for Table {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            name.starts_with("t.shard_").then(|| vec![PER_SHARD, DIM])
        }

        fn tensor(&self, name: &str) -> Result<Vec<f32>, Qwen4Error> {
            self.rows(name, 0, PER_SHARD)
        }

        fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4Error> {
            let shard: usize = name["t.shard_".len()..]
                .trim_end_matches(".weight")
                .parse()
                .map_err(err)?;
            Ok((first..first + count)
                .flat_map(|row| (0..DIM).map(move |c| value(shard * PER_SHARD + row, c)))
                .collect())
        }

        fn expert(&self, _: usize, _: usize) -> Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            Err(err("a table without experts"))
        }
    }

    #[test]
    fn rows_read_at_the_same_time_keep_their_order() {
        let table = SourceRows::new(Arc::new(Table), "t", 3).unwrap();
        // Fewer rows than threads, as many, and more; rows repeat.
        for count in [0, 1, 3, ROW_THREADS, ROW_THREADS + 1, 40] {
            let rows: Vec<usize> = (0..count).map(|i| (i * 13 + 4) % 21).collect();
            let mut out = vec![f32::NAN; count * DIM];
            table.read_rows(&rows, &mut out).unwrap();
            let want: Vec<f32> = rows
                .iter()
                .flat_map(|&row| (0..DIM).map(move |c| value(row, c)))
                .collect();
            assert_eq!(out, want, "{count} rows");
        }
    }

    #[test]
    fn a_row_past_the_table_is_an_error_among_good_rows() {
        let table = SourceRows::new(Arc::new(Table), "t", 3).unwrap();
        let mut out = vec![0.0; 3 * DIM];
        assert!(table.read_rows(&[2, 21, 5], &mut out).is_err());
    }
}
