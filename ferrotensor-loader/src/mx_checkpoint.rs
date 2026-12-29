//! Checkpoints in small floating-point formats, as DeepSeek-V4.1-Flash is published: a
//! weight `X.weight` in FP8 (E4M3) with a power of two for every 32 x 32 values or every 32
//! of a row, or in FP4 (E2M1), two values to a byte, with one for every 32 of a row. The
//! powers are bytes of a type (E8M0) that the safetensors library here does not know, in
//! `X.scale`, so this module reads the headers itself.
//!
//! The files are mapped and a tensor is decoded when it is asked for. Single rows of a table
//! can be read without the others, which matters for tables larger than the memory.

use crate::{shard_paths, LoaderError, ModelLoader};
use ferrotensor_backend::mxfp::{e2m1_to_f32, e4m3_to_f32, e8m0_to_f32};
use half::{bf16, f16};
use serde::Deserialize;
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Values that share a scale along a row, and rows that do in a weight with scales by tile.
const BLOCK: usize = 32;

/// The largest header that is read; the largest of the published files has 0.3 MB.
const MAX_HEADER: u64 = 100 << 20;

/// The mapped files of a checkpoint.
pub struct MxCheckpoint {
    files: Vec<memmap2::Mmap>,
    /// The file of each tensor and where it is.
    tensors: HashMap<String, (usize, Entry)>,
}

#[derive(Debug, Clone, Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    /// The bytes in the file, from the start of its data as the header has them.
    data_offsets: (usize, usize),
}

/// A tensor's values.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    /// The values, row after row.
    pub values: Vec<f32>,
    /// The tensor's shape in values.
    pub shape: Vec<usize>,
    /// Whether an f16 holds every one of them exactly.
    pub exact_in_f16: bool,
}

/// The bytes of a tensor and how to read them.
struct View<'a> {
    kind: Kind<'a>,
    data: &'a [u8],
    rows: usize,
    cols: usize,
}

enum Kind<'a> {
    F32,
    F16,
    Bf16,
    /// The scales, and how many rows share one.
    Fp8(&'a [u8], usize),
    Fp4(&'a [u8]),
}

fn broken(origin: &Path, what: impl std::fmt::Display) -> LoaderError {
    let message = format!("{}: {what}", origin.display());
    LoaderError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    ))
}

impl MxCheckpoint {
    /// Maps a safetensors file, or the files of a model directory, and reads their headers.
    ///
    /// # Errors
    /// When a file cannot be mapped or its header does not describe it.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, LoaderError> {
        let path = path.as_ref();
        let paths = if path.is_dir() {
            shard_paths(path)?
        } else {
            vec![PathBuf::from(path)]
        };
        let mut out = Self {
            files: Vec::with_capacity(paths.len()),
            tensors: HashMap::new(),
        };
        for path in &paths {
            out.add(path)?;
        }
        Ok(out)
    }

    fn add(&mut self, path: &Path) -> Result<(), LoaderError> {
        let file = ModelLoader::load_safetensors(path)?;
        let size = file.first_chunk::<8>().map(|b| u64::from_le_bytes(*b));
        let size = size.filter(|n| *n <= MAX_HEADER);
        let head = size.and_then(|n| file.get(8..8 + usize::try_from(n).ok()?));
        let head = head.ok_or_else(|| broken(path, "no safetensors header"))?;
        let start = 8 + head.len();
        let entries: HashMap<String, serde_json::Value> =
            serde_json::from_slice(head).map_err(|e| broken(path, e))?;
        for (name, entry) in entries {
            if name == "__metadata__" {
                continue;
            }
            let mut entry: Entry =
                serde_json::from_value(entry).map_err(|e| broken(path, format!("{name}: {e}")))?;
            let (first, end) = entry.data_offsets;
            let there = first <= end && end <= file.len() - start;
            // An FP4 weight has two values a byte along its last axis.
            let pairs = !is_fp4(&entry)
                || entry
                    .shape
                    .last()
                    .is_some_and(|n| n.checked_mul(2).is_some());
            if !there || !pairs || bytes(&entry) != Some(end - first) {
                return Err(broken(
                    path,
                    format!("{name}: {entry:?} is not in the file"),
                ));
            }
            entry.data_offsets = (start + first, start + end);
            self.tensors.insert(name, (self.files.len(), entry));
        }
        self.files.push(file);
        Ok(())
    }

    /// The shape of a tensor in values, `None` when the checkpoint does not have it.
    #[must_use]
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        let (_, entry) = self.tensors.get(name)?;
        let mut shape = entry.shape.clone();
        if let (true, Some(last)) = (is_fp4(entry), shape.last_mut()) {
            *last *= 2;
        }
        Some(shape)
    }

    fn data(&self, name: &str) -> Option<(&[u8], &Entry)> {
        let (file, entry) = self.tensors.get(name)?;
        let bytes = self.files.get(*file)?;
        let data = bytes.get(entry.data_offsets.0..entry.data_offsets.1)?;
        Some((data, entry))
    }

    /// A tensor as rows of its last axis.
    fn view(&self, name: &str) -> Result<View<'_>, String> {
        let (data, entry) = self
            .data(name)
            .ok_or_else(|| format!("{name} is missing"))?;
        let shape = self.shape(name).unwrap_or_default();
        let cols = shape.last().copied().unwrap_or(1).max(1);
        let rows = shape.iter().product::<usize>() / cols;
        let scales = || {
            let scale = name.strip_suffix(".weight").map(|n| format!("{n}.scale"));
            let scale = scale.and_then(|scale| self.data(&scale));
            let (scales, scale_entry) = scale.ok_or_else(|| format!("{name} has no scales"))?;
            if scale_entry.dtype != "F8_E8M0" {
                return Err(format!(
                    "{name}.scale has dtype {}, expected F8_E8M0",
                    scale_entry.dtype
                ));
            }
            Ok::<_, String>(scales)
        };
        let across = cols.div_ceil(BLOCK);
        let kind = match entry.dtype.as_str() {
            "F32" => Kind::F32,
            "F16" => Kind::F16,
            "BF16" => Kind::Bf16,
            "F8_E4M3" => {
                let scales = scales()?;
                let share = match scales.len() {
                    n if n == rows * across => 1,
                    n if n == rows.div_ceil(BLOCK) * across => BLOCK,
                    n => return Err(format!("{name}: {n} scales for {rows} x {cols} values")),
                };
                Kind::Fp8(scales, share)
            }
            "I8" => match scales()? {
                s if s.len() == rows * across => Kind::Fp4(s),
                s => {
                    return Err(format!(
                        "{name}: {} scales for {rows} x {cols} values",
                        s.len()
                    ))
                }
            },
            other => return Err(format!("{name} is {other}")),
        };
        Ok(View {
            kind,
            data,
            rows,
            cols,
        })
    }

    /// The values of a whole tensor, decoded on every core.
    ///
    /// # Errors
    /// A sentence that names a tensor which is missing or whose type or scales this module
    /// cannot read.
    pub fn values(&self, name: &str) -> Result<Decoded, String> {
        let view = self.view(name)?;
        let mut values = vec![0f32; view.rows * view.cols];
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        // Runs of rows that end where the tiles of the scales do.
        let run = view.rows.div_ceil(threads).next_multiple_of(BLOCK);
        let exact = std::thread::scope(|scope| {
            let mut threads = Vec::with_capacity(threads);
            for (i, out) in values.chunks_mut((run * view.cols).max(1)).enumerate() {
                let view = &view;
                let rows = i * run..i * run + out.len() / view.cols;
                let decode = move || view.decode(rows, out);
                let thread = std::thread::Builder::new().spawn_scoped(scope, decode);
                threads.push(thread.map_err(|e| e.to_string())?);
            }
            let ended = |t: std::thread::ScopedJoinHandle<'_, bool>| {
                let early = |_| "a thread that decodes a tensor ended early".to_string();
                t.join().map_err(early)
            };
            threads
                .into_iter()
                .map(ended)
                .collect::<Result<Vec<bool>, String>>()
        })?;
        Ok(Decoded {
            values,
            shape: self.shape(name).unwrap_or_default(),
            exact_in_f16: exact.into_iter().all(|e| e),
        })
    }

    /// The bytes of a weight in FP4 as they are stored, its values and its scales; `None`
    /// for a weight in another format.
    #[must_use]
    pub fn fp4(&self, name: &str) -> Option<[&[u8]; 2]> {
        let (data, entry) = self.data(name).filter(|(_, entry)| is_fp4(entry))?;
        let rows = entry.shape.iter().product::<usize>() / entry.shape.last()?.max(&1);
        let scale = name.strip_suffix(".weight")?;
        let (scales, scale_entry) = self.data(&format!("{scale}.scale"))?;
        if scale_entry.dtype != "F8_E8M0" {
            return None;
        }
        let across = (2 * entry.shape.last()?).div_ceil(BLOCK);
        (scales.len() == rows * across).then_some([data, scales])
    }

    /// The rows `ids` of a table, one after the other.
    ///
    /// # Errors
    /// As [`values`](Self::values), and for a row the table does not have.
    pub fn rows(&self, name: &str, ids: &[u64]) -> Result<Vec<f32>, String> {
        let view = self.view(name)?;
        let mut row_ids = Vec::with_capacity(ids.len());
        for &id in ids {
            let row = usize::try_from(id)
                .ok()
                .filter(|row| *row < view.rows)
                .ok_or_else(|| format!("{name} has {} rows and not {id}", view.rows))?;
            row_ids.push(row);
        }
        let elems = row_ids
            .len()
            .checked_mul(view.cols)
            .ok_or_else(|| format!("{name}: row buffer size overflow"))?;
        let mut out = vec![0f32; elems];
        for (row, out) in row_ids.into_iter().zip(out.chunks_mut(view.cols)) {
            view.decode(row..row + 1, out);
        }
        Ok(out)
    }
}

impl View<'_> {
    /// Decodes `rows` into `out`; whether an f16 holds every value exactly.
    fn decode(&self, rows: Range<usize>, out: &mut [f32]) -> bool {
        let across = self.cols.div_ceil(BLOCK);
        let e4m3: [f32; 256] = std::array::from_fn(|b| e4m3_to_f32(b as u8));
        let e2m1: [f32; 16] = std::array::from_fn(|b| e2m1_to_f32(b as u8));
        for (row, out) in rows.zip(out.chunks_mut(self.cols)) {
            let first = row * self.cols;
            match self.kind {
                Kind::F32 => {
                    let (values, _) = self.data[4 * first..].as_chunks::<4>();
                    out.iter_mut()
                        .zip(values)
                        .for_each(|(o, b)| *o = f32::from_le_bytes(*b));
                }
                Kind::F16 | Kind::Bf16 => {
                    let half = matches!(self.kind, Kind::F16);
                    let (values, _) = self.data[2 * first..].as_chunks::<2>();
                    for (o, b) in out.iter_mut().zip(values) {
                        *o = if half {
                            f16::from_le_bytes(*b).to_f32()
                        } else {
                            bf16::from_le_bytes(*b).to_f32()
                        };
                    }
                }
                Kind::Fp8(scales, share) => {
                    let scales = &scales[row / share * across..];
                    let codes = self.data[first..].chunks(BLOCK);
                    for ((out, codes), &scale) in out.chunks_mut(BLOCK).zip(codes).zip(scales) {
                        let scale = e8m0_to_f32(scale);
                        let values = out.iter_mut().zip(codes);
                        values.for_each(|(o, &b)| *o = e4m3[usize::from(b)] * scale);
                    }
                }
                Kind::Fp4(scales) => {
                    let scales = &scales[row * across..];
                    let codes = self.data[first / 2..].chunks(BLOCK / 2);
                    for ((out, codes), &scale) in out.chunks_mut(BLOCK).zip(codes).zip(scales) {
                        let scale = e8m0_to_f32(scale);
                        // The even column has the low half of a byte.
                        for (pair, &b) in out.chunks_mut(2).zip(codes) {
                            pair[0] = e2m1[usize::from(b & 15)] * scale;
                            pair[1] = e2m1[usize::from(b >> 4)] * scale;
                        }
                    }
                }
            }
        }
        let exact = |&v: &f32| {
            let h = f16::from_f32(v);
            h.is_finite() && h.to_f32() == v
        };
        out.iter().all(exact)
    }
}

/// FP4 weights are stored as bytes with two values each.
fn is_fp4(entry: &Entry) -> bool {
    entry.dtype == "I8"
}

/// The bytes that a tensor takes, `None` for a type or a size that this module does not know.
fn bytes(entry: &Entry) -> Option<usize> {
    let size = match entry.dtype.as_str() {
        "F32" => 4,
        "F16" | "BF16" => 2,
        "F8_E4M3" | "F8_E8M0" | "I8" => 1,
        _ => return None,
    };
    entry
        .shape
        .iter()
        .try_fold(size, |n: usize, d| n.checked_mul(*d))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A file with tensors of a type, a shape and bytes.
    fn write(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, dtype, shape, bytes) in tensors {
            let at = [data.len(), data.len() + bytes.len()];
            let entry = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": at});
            head.insert((*name).to_string(), entry);
            data.extend_from_slice(bytes);
        }
        let head = serde_json::Value::Object(head).to_string();
        let size = (head.len() as u64).to_le_bytes();
        std::fs::write(path, [&size[..], head.as_bytes(), &data].concat()).unwrap();
    }

    /// A file for one test, removed at its end.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let name = format!("ferrotensor-{name}-{}.safetensors", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            // Nothing is lost when the system cleans up in place of the test.
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn small_floats_are_decoded_with_the_scales_of_their_blocks() {
        let file = Scratch::new("mx");
        let path = file.0.clone();
        // FP8, 64 rows of 64: a tile's scale is 2^(its number); 0x38 is 1, 0xc0 is -2.
        let fp8: Vec<u8> = (0..64 * 64)
            .map(|i| if i % 64 == 63 { 0xc0 } else { 0x38 })
            .collect();
        // FP4, 2 rows of 64: 0.5 in even columns and -6 in odd ones.
        let table: Vec<u8> = (0..3 * 32)
            .map(|i| if i / 32 == 1 { 0x40 } else { 0x38 })
            .collect();
        write(
            &path,
            &[
                ("a.weight", "F8_E4M3", &[64, 64], fp8),
                ("a.scale", "F8_E8M0", &[2, 2], vec![127, 128, 129, 130]),
                ("b.weight", "I8", &[2, 32], vec![0xf1; 64]),
                ("b.scale", "F8_E8M0", &[2, 2], vec![127, 126, 128, 127 - 30]),
                ("t.weight", "F8_E4M3", &[3, 32], table),
                ("t.scale", "F8_E8M0", &[3, 1], vec![127, 128, 127]),
                ("n", "BF16", &[2], vec![0x80, 0x3f, 0x00, 0x7f]),
                ("bare.weight", "F8_E4M3", &[1, 32], vec![0; 32]),
            ],
        );
        let c = MxCheckpoint::open(&path).unwrap();
        let a = c.values("a.weight").unwrap();
        assert_eq!((a.shape.as_slice(), a.exact_in_f16), (&[64, 64][..], true));
        let at = |r: usize, col: usize| a.values[r * 64 + col];
        assert_eq!(
            [at(0, 0), at(31, 32), at(32, 31), at(63, 63)],
            [1.0, 2.0, 4.0, -16.0]
        );
        let b = c.values("b.weight").unwrap();
        assert_eq!(b.shape, [2, 64]);
        assert_eq!(b.values[..2], [0.5, -6.0]);
        assert_eq!(b.values[32..34], [0.25, -3.0]);
        assert_eq!(b.values[64..66], [1.0, -12.0]);
        // 0.5 * 2^-30 is too small for an f16.
        assert!(!b.exact_in_f16);
        let rows = c.rows("t.weight", &[1, 0]).unwrap();
        assert_eq!((rows.len(), rows[0], rows[32]), (64, 4.0, 1.0));
        // The second is 1.7e38, which no f16 holds.
        assert_eq!(c.values("n").unwrap().values[0], 1.0);
        assert!(!c.values("n").unwrap().exact_in_f16);
        assert_eq!(c.shape("b.weight"), Some(vec![2, 64]));
        assert_eq!(c.fp4("b.weight").map(|b| b.map(<[u8]>::len)), Some([64, 4]));
        assert_eq!((c.fp4("a.weight"), c.fp4("b.scale")), (None, None));
        for (what, got) in [
            ("missing", c.values("nothing").map(|_| ())),
            ("no scales", c.values("bare.weight").map(|_| ())),
            ("rows", c.rows("t.weight", &[3]).map(|_| ())),
        ] {
            assert!(got.is_err_and(|e| e.contains(what)), "{what}");
        }
    }

    #[test]
    fn a_header_that_does_not_fit_its_file_is_refused() {
        let file = Scratch::new("mx-broken");
        let path = file.0.clone();
        write(&path, &[("a", "F32", &[2], vec![0; 4])]);
        assert!(MxCheckpoint::open(&path).is_err());
        std::fs::write(&path, [0xff; 16]).unwrap();
        assert!(MxCheckpoint::open(&path).is_err());
        std::fs::write(&path, []).unwrap();
        assert!(MxCheckpoint::open(&path).is_err());
    }

    #[test]
    fn broken_fp4_shapes_empty_giant_tables_and_f16_overflow_return_err_or_inexact() {
        // Empty shape on an FP4 weight is refused at open instead of panicking.
        let fp4_empty = Scratch::new("mx-fp4-empty");
        write(&fp4_empty.0, &[("w.weight", "I8", &[], vec![0])]);
        assert!(MxCheckpoint::open(&fp4_empty.0).is_err());

        // Last axis of 2^63 overflows n * 2 and is refused at open.
        let fp4_huge = Scratch::new("mx-fp4-huge");
        write(
            &fp4_huge.0,
            &[("w.weight", "I8", &[0, 1usize << 63], vec![])],
        );
        assert!(MxCheckpoint::open(&fp4_huge.0).is_err());

        // 0 rows x 2^60 cols rejects out-of-range ids before allocating.
        let giant_empty = Scratch::new("mx-giant-empty");
        write(
            &giant_empty.0,
            &[("t.weight", "F32", &[0, 1usize << 60], vec![])],
        );
        let c = MxCheckpoint::open(&giant_empty.0).unwrap();
        assert!(c
            .rows("t.weight", &[0])
            .is_err_and(|e| e.contains("0 rows and not 0")));

        // Infinity and finite values past f16 max (65504) are never exact_in_f16.
        let overflow = Scratch::new("mx-f16-overflow");
        let inf_bytes: Vec<u8> = [f32::INFINITY, f32::NEG_INFINITY, 100_000.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        write(
            &overflow.0,
            &[
                ("inf", "F32", &[1], f32::INFINITY.to_le_bytes().to_vec()),
                (
                    "ninf",
                    "F32",
                    &[1],
                    f32::NEG_INFINITY.to_le_bytes().to_vec(),
                ),
                ("big", "F32", &[1], 100_000.0f32.to_le_bytes().to_vec()),
                ("all", "F32", &[3], inf_bytes),
            ],
        );
        let c = MxCheckpoint::open(&overflow.0).unwrap();
        for name in ["inf", "ninf", "big", "all"] {
            assert!(!c.values(name).unwrap().exact_in_f16, "{name}");
        }
    }
}
