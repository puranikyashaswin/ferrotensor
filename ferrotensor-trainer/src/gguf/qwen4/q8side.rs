//! Writing the Q8 sidecar of a Qwen4 pack: the dense matrices that
//! [`ferrotensor_loader::q8side::selected`] names, read from the checkpoint
//! and stored at 8 bits in a small FerroPack file of their own, for
//! [`ferrotensor_loader::q8side::Q8Sidecar`].
//!
//! The sidecar is made from the checkpoint, not from the pack: the 4-bit
//! values of the pack have already lost what the 8 bits are there to keep.

use super::{
    decode, frame, is_qwen4_model, tail_entry, with_bytes, write_zeros, Frame, Item, Result, Source,
};
use crate::merge::{write_through_temp_file, Float};
use ferrotensor_backend::q8::quantize_rows;
use ferrotensor_loader::pack::{IndexEntry, TAIL_HEADER_LEN};
use ferrotensor_loader::q8side::{
    matrix_bytes, selected, SidecarInfo, INFO_BLOB, INFO_FORMAT, INFO_VERSION, LAYOUT,
};
use ferrotensor_loader::qwen4_names::pack_names;
use ferrotensor_loader::WeightsContext;
use std::io::{Seek, Write};
use std::path::Path;

/// What [`pack_qwen4_q8_sidecar`] wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8SidecarReport {
    /// Matrices in the file.
    pub tensors: usize,
    /// Weights in those matrices.
    pub weights: u64,
    /// `‖w − ŵ‖ / ‖w‖` over all of them together, with `ŵ` the 8-bit values.
    pub relative_error: f64,
    /// Bytes of the whole file.
    pub file_bytes: u64,
}

/// Writes the matrices of the Qwen4 model in `model_dir` that
/// [`selected`] names to the new sidecar file `out`, at 8 bits.
///
/// # Errors
///
/// Fails, before writing, when `out` exists, when `model_dir` is not a Qwen4
/// model or holds none of the selected matrices, or when one of them is not
/// a matrix of floats. During the write it fails for a value that is not
/// finite and for I/O errors, which are returned as `std::io::Error`.
pub fn pack_qwen4_q8_sidecar(model_dir: &Path, out: &Path) -> Result<Q8SidecarReport> {
    sidecar_with(model_dir, out, &selected)
}

/// [`pack_qwen4_q8_sidecar`] for the pack names `select` accepts.
fn sidecar_with(
    model_dir: &Path,
    out: &Path,
    select: &dyn Fn(&str) -> bool,
) -> Result<Q8SidecarReport> {
    if out.exists() {
        return Err(format!("{} exists; the sidecar is a new file", out.display()).into());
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
    let names = pack_names(weights.tensor_names())?;
    let mut items = Vec::new();
    let mut count = 0u64;
    for (pack, checkpoint) in names.iter().filter(|(pack, _)| select(pack)) {
        let info = weights.get_tensor_metadata(checkpoint)?;
        let (&[rows, cols], Some(_)) = (&info.shape[..], Float::of(info.dtype)) else {
            return Err(format!(
                "{checkpoint} has the shape {:?} and the dtype {:?}: not a matrix of floats",
                info.shape, info.dtype
            )
            .into());
        };
        let mut entry = tail_entry(pack, "base", LAYOUT.into(), "u32", info.shape.clone());
        entry.bytes =
            matrix_bytes(rows, cols).ok_or_else(|| format!("{checkpoint} is empty"))? as u64;
        entry.hf_name = Some(checkpoint.clone());
        count += (rows * cols) as u64;
        items.push(Item {
            entry,
            source: Source::Tensor,
        });
    }
    if items.is_empty() {
        return Err("the checkpoint has none of the matrices a Q8 sidecar holds".into());
    }
    let tensors = items.len();
    let info = serde_json::to_vec(&SidecarInfo {
        format: INFO_FORMAT.into(),
        version: INFO_VERSION,
        tensors,
    })?;
    let mut blob = tail_entry(INFO_BLOB, "blob", "raw".into(), "u8", vec![info.len()]);
    blob.bytes = info.len() as u64;
    blob.required = false;
    items.push(Item {
        entry: blob,
        source: Source::Bytes(info),
    });
    let Frame {
        header,
        tail_header,
        index,
        tail_offset,
        file_end,
    } = frame(&mut items)?;

    let mut failure: Option<Box<dyn std::error::Error>> = None;
    let mut error = SquaredError::default();
    let written = write_through_temp_file(out, |file| {
        file.write_all(&header)?;
        file.write_all(&tail_header)?;
        file.write_all(&index)?;
        let mut at = tail_offset + (TAIL_HEADER_LEN + index.len()) as u64;
        for item in &items {
            write_zeros(file, (item.entry.offset - at) as usize)?;
            let result = match &item.source {
                Source::Bytes(bytes) => file.write_all(bytes).map_err(Into::into),
                _ => write_q8(file, &weights, &item.entry, &mut error),
            };
            if let Err(e) = result {
                return match e.downcast::<std::io::Error>() {
                    Ok(io) => Err(*io),
                    Err(other) => {
                        failure = Some(other);
                        Err(std::io::Error::other("the sidecar could not be written"))
                    }
                };
            }
            at = item.entry.offset + item.entry.bytes;
        }
        if file.stream_position()? != file_end {
            return Err(std::io::Error::other(
                "internal error: the file does not end where the index says",
            ));
        }
        Ok(())
    });
    if let Some(e) = failure {
        return Err(e);
    }
    written?;
    Ok(Q8SidecarReport {
        tensors,
        weights: count,
        relative_error: error.relative(),
        file_bytes: file_end,
    })
}

/// Sums of squares of the weights and of what 8 bits moved them by.
#[derive(Default)]
struct SquaredError {
    error: f64,
    weights: f64,
}

impl SquaredError {
    fn relative(&self) -> f64 {
        if self.weights > 0.0 {
            (self.error / self.weights).sqrt()
        } else {
            0.0
        }
    }
}

/// Writes the 8-bit words of the checkpoint matrix of `entry` and adds its
/// round-trip error to `error`.
fn write_q8<W: Write>(
    file: &mut W,
    weights: &WeightsContext,
    entry: &IndexEntry,
    error: &mut SquaredError,
) -> Result<()> {
    let name = entry.hf_name.as_deref().unwrap_or(&entry.name);
    let info = weights.get_tensor_metadata(name)?;
    let stored =
        Float::of(info.dtype).ok_or_else(|| format!("{name} has the dtype {:?}", info.dtype))?;
    let &[rows, cols] = &entry.shape[..] else {
        return Err(format!("internal error: {name} is not a matrix").into());
    };
    with_bytes(weights, name, |bytes| {
        if rows * cols * stored.width() != bytes.len() {
            return Err(format!(
                "{name}: {} bytes are not {rows} x {cols} values of {} bytes",
                bytes.len(),
                stored.width()
            )
            .into());
        }
        let mut values = Vec::new();
        decode(stored, bytes, &mut values, rows * cols);
        let words = quantize_rows(&values, rows, cols).map_err(|e| format!("{name}: {e}"))?;
        let measured = ferrotensor_backend::q8::round_trip_error(&values, cols)
            .map_err(|e| format!("{name}: {e}"))?;
        let sum: f64 = values.iter().map(|v| f64::from(*v).powi(2)).sum();
        error.error += measured.relative.powi(2) * sum;
        error.weights += sum;
        let staged: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if staged.len() as u64 != entry.bytes {
            return Err(format!(
                "internal error: {name} gave {} bytes for an entry of {}",
                staged.len(),
                entry.bytes
            )
            .into());
        }
        file.write_all(&staged)?;
        log::info!(
            "{}: {rows} x {cols} at 8 bits, relative error {:.5}",
            entry.name,
            measured.relative
        );
        Ok(())
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::pack_qwen4;
    use super::super::tests::{lookup, values, write_model, BIG};
    use super::*;
    use crate::gguf::tests::temp_dir;
    use ferrotensor_backend::q4::Q4Group;
    use ferrotensor_backend::{q4, q8, ComputeEngine, WgpuContext};
    use ferrotensor_graph::qwen4::{
        DirSource, PackSource, Qwen4Error, Qwen4Model, Qwen4Options, Qwen4Source, SidecarSource,
    };
    use ferrotensor_loader::q4pack::Q4Rows;
    use ferrotensor_loader::q8side::Q8Sidecar;
    use ferrotensor_loader::qwen4_config::Qwen4Config;
    use std::path::PathBuf;
    use std::sync::Arc;

    /// What 8-bit storage does to the `[rows, cols]` matrix `v`, by the
    /// backend's functions for the logical `[cols, rows]` weight (a path
    /// that shares no code with the row-wise writer): row-major `[rows, cols]`.
    fn reference(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let logical: Vec<f32> = (0..rows * cols)
            .map(|i| v[(i % rows) * cols + i / rows])
            .collect();
        let back = q8::dequantize(&q8::quantize(&logical, cols, rows).unwrap(), cols, rows);
        (0..rows * cols)
            .map(|i| back[(i % cols) * rows + i / cols])
            .collect()
    }

    fn relative(a: &[f32], b: &[f32]) -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (x, y) in a.iter().zip(b) {
            num += f64::from(x - y).powi(2);
            den += f64::from(*x).powi(2);
        }
        (num / den).sqrt()
    }

    #[test]
    fn the_sidecar_holds_the_selected_matrices_at_8_bits() {
        // 40 inputs leave a block of 8 at the end of a row; 5 rows of 3
        // blocks make the scales of a row range start on a high half.
        let extra: [(&str, Vec<usize>); 8] = [
            ("model.layers.0.self_attn.q_proj.weight", vec![5, 40]),
            ("model.layers.0.self_attn.o_proj.weight", vec![64, 128]),
            (
                "model.layers.20.linear_attn.in_proj_qkv.weight",
                vec![96, 128],
            ),
            ("model.layers.38.linear_attn.out_proj.weight", vec![128, 64]),
            // Not selected: outside layers 20 to 38, a gate projection that
            // stays f16, and the draft head.
            (
                "model.layers.19.linear_attn.in_proj_qkv.weight",
                vec![96, 128],
            ),
            ("model.layers.39.linear_attn.out_proj.weight", vec![128, 64]),
            ("model.layers.20.linear_attn.in_proj_a.weight", vec![4, 128]),
            ("mtp.layers.0.self_attn.q_proj.weight", vec![5, 40]),
        ];
        let (dir, all) = write_model("q8_sidecar", &BIG, |all| {
            for (i, (name, shape)) in extra.iter().enumerate() {
                let name = match name.strip_prefix("model.") {
                    Some(rest) => format!("model.language_model.{rest}"),
                    None => (*name).to_string(),
                };
                let count = shape.iter().product();
                all.push((name, shape.clone(), values(900 + i as u64, count)));
            }
        });
        // The model of `write_model` has the gate matrix of the shared
        // expert of its two layers.
        let mut chosen: Vec<(&str, Vec<usize>)> = extra[..4].to_vec();
        chosen.push((
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            vec![64, 128],
        ));
        chosen.push((
            "model.layers.1.mlp.shared_expert.gate_proj.weight",
            vec![64, 128],
        ));
        let out = dir.join("model.ft.gguf.q8");
        let report = pack_qwen4_q8_sidecar(&dir, &out).unwrap();
        let sidecar = Q8Sidecar::open(&out).unwrap();
        let mut names: Vec<&str> = sidecar.tensor_names().collect();
        names.sort_unstable();
        let mut want: Vec<&str> = chosen.iter().map(|(n, _)| *n).collect();
        want.sort_unstable();
        assert_eq!(names, want);
        assert_eq!(report.tensors, 6);
        assert_eq!(report.file_bytes, std::fs::metadata(&out).unwrap().len());

        let (mut all_src, mut all_q8, mut all_q4) = (Vec::new(), Vec::new(), Vec::new());
        for (name, shape) in &chosen {
            let (rows, cols) = (shape[0], shape[1]);
            let (_, _, src) = lookup(&all, name);
            assert_eq!(sidecar.shape(name), Some((rows, cols)));
            let got = sidecar.read_rows_f32(name, 0, rows).unwrap();
            assert_eq!(got, reference(src, rows, cols), "{name}");
            let q = sidecar.read_q8_rows(name, 0, rows).unwrap();
            assert_eq!(
                q.words,
                q8::quantize_rows(src, rows, cols).unwrap(),
                "{name}"
            );
            // A row range that starts on an odd row: the same words as the
            // quantization of those rows alone.
            let part = sidecar.read_q8_rows(name, 1, 3).unwrap();
            let rows13 = &src[cols..4 * cols];
            assert_eq!(
                part.words,
                q8::quantize_rows(rows13, 3, cols).unwrap(),
                "{name}"
            );
            assert_eq!((part.rows, part.cols), (3, cols));
            // No rows: a loader asks so whether a matrix is there at 8 bits.
            let none = sidecar.read_q8_rows(name, 0, 0).unwrap();
            assert_eq!((none.rows, none.cols), (0, cols));
            assert_eq!(
                sidecar.read_rows_f32(name, 1, 3).unwrap(),
                reference(src, rows, cols)[cols..4 * cols]
            );
            all_src.extend_from_slice(src);
            all_q8.extend(got);
            if cols % 64 == 0 {
                let g = Q4Group::new(64).unwrap();
                let words = q4::quantize_rows(src, rows, cols, g).unwrap();
                let logical = q4::dequantize(&words, cols, rows, g);
                let q4_values: Vec<f32> = (0..rows * cols)
                    .map(|i| logical[(i % cols) * rows + i / cols])
                    .collect();
                let (e8, e4) = (
                    relative(src, &sidecar.read_rows_f32(name, 0, rows).unwrap()),
                    relative(src, &q4_values),
                );
                // Uniform values in [-1, 1): a step of 2/254 against 2/15.
                assert!(e8 < e4 / 10.0, "{name}: 8-bit {e8}, 4-bit {e4}");
                all_q4.extend(q4_values);
            }
        }
        let measured = relative(&all_src, &all_q8);
        assert!(
            (report.relative_error - measured).abs() < 1e-6,
            "{} against {measured}",
            report.relative_error
        );
        assert!(measured < 0.005, "{measured}");
        assert_eq!(report.weights, all_src.len() as u64);
        assert!(!all_q4.is_empty());

        // A second run refuses to overwrite, and a selection that matches
        // nothing is refused before a file is made.
        assert!(pack_qwen4_q8_sidecar(&dir, &out).is_err());
        let none = dir.join("none.q8");
        assert!(sidecar_with(&dir, &none, &|_| false).is_err());
        assert!(!none.exists());
    }

    /// A source that hands out the values of `0` but none of its 8-bit
    /// words, so that every projection is built from f32 values on the host.
    struct HostDecoded(Arc<dyn Qwen4Source>);

    impl Qwen4Source for HostDecoded {
        fn shape(&self, name: &str) -> Option<Vec<usize>> {
            self.0.shape(name)
        }
        fn tensor(&self, name: &str) -> std::result::Result<Vec<f32>, Qwen4Error> {
            self.0.tensor(name)
        }
        fn rows(
            &self,
            name: &str,
            first: usize,
            count: usize,
        ) -> std::result::Result<Vec<f32>, Qwen4Error> {
            self.0.rows(name, first, count)
        }
        fn q4_rows(
            &self,
            name: &str,
            first: usize,
            count: usize,
        ) -> std::result::Result<Option<Q4Rows>, Qwen4Error> {
            self.0.q4_rows(name, first, count)
        }
        fn expert(
            &self,
            layer: usize,
            expert: usize,
        ) -> std::result::Result<(Vec<f32>, Vec<f32>), Qwen4Error> {
            self.0.expert(layer, expert)
        }
    }

    /// The logits of 12 tokens of the model of `fixture` built from `source`,
    /// every expert resident.
    fn logits(fixture: &Path, source: Arc<dyn Qwen4Source>) -> Vec<f32> {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let config =
            Qwen4Config::from_json(&std::fs::read_to_string(fixture.join("config.json")).unwrap())
                .unwrap();
        let vocab = config.vocab as u32;
        let options = Qwen4Options {
            f16_weights: false,
            positions: 64,
            expert_slots: 0,
            q4_experts: false,
            ..Qwen4Options::default()
        };
        let mut model = Qwen4Model::build(&ctx, config, source, options).unwrap();
        let mut out = Vec::new();
        for t in 0..12u32 {
            out.extend(model.step(&ctx, &engine, (t * 37 + 11) % vocab).unwrap());
        }
        out
    }

    fn largest_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// The tiny Qwen4 fixture (`FERROTENSOR_QWEN4_TINY_FIXTURE`) with a sidecar of
    /// its attention, Gated DeltaNet and shared expert matrices. The GPU's
    /// 8-bit projections give the logits of the same values decoded on the
    /// host; the sidecar alone moves the logits of the checkpoint far less
    /// than 4 bits do; and a pack with its sidecar is closer to the
    /// checkpoint than the pack. Without the fixture the test is skipped, or
    /// fails when `FERROTENSOR_REQUIRE_FIXTURES=1`.
    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_FIXTURE"]
    fn a_sidecar_brings_the_tiny_model_closer_to_the_checkpoint() {
        let Some(fixture) = std::env::var_os("FERROTENSOR_QWEN4_TINY_FIXTURE").map(PathBuf::from)
        else {
            let required = std::env::var("FERROTENSOR_REQUIRE_FIXTURES").is_ok_and(|v| v == "1");
            assert!(!required, "FERROTENSOR_QWEN4_TINY_FIXTURE is not set");
            eprintln!("skipped: FERROTENSOR_QWEN4_TINY_FIXTURE is not set");
            return;
        };
        let dir = temp_dir("q8_sidecar_tiny");
        let pack = dir.join("tiny.ft.gguf");
        pack_qwen4(&fixture, &pack, None).unwrap();
        let side = dir.join("tiny.ft.gguf.q8");
        // The fixture has 4 layers, so the rule for layers 20 to 38 finds no
        // Gated DeltaNet projection: take those of every layer.
        let report = sidecar_with(&fixture, &side, &|name| {
            selected(name)
                || name.starts_with("model.layers.")
                    && ["in_proj_qkv", "in_proj_z", "out_proj"]
                        .iter()
                        .any(|p| name.ends_with(&format!(".linear_attn.{p}.weight")))
        })
        .unwrap();
        let sidecar = Q8Sidecar::open(&side).unwrap();
        let has = |part: &str| sidecar.tensor_names().any(|n| n.contains(part));
        assert!(has(".self_attn.q_proj.") && has(".linear_attn.in_proj_qkv."));
        assert!(has(".shared_expert.down_proj."));
        assert_eq!(sidecar.tensor_names().count(), report.tensors);

        let checkpoint: Arc<dyn Qwen4Source> = Arc::new(DirSource::open(&fixture).unwrap());
        let packed: Arc<dyn Qwen4Source> = Arc::new(PackSource::open(&pack).unwrap());
        let with: Arc<dyn Qwen4Source> =
            Arc::new(SidecarSource::open(packed.clone(), &side).unwrap());
        let dense_only: Arc<dyn Qwen4Source> =
            Arc::new(SidecarSource::open(checkpoint.clone(), &side).unwrap());

        let full = logits(&fixture, checkpoint);
        let q4 = logits(&fixture, packed);
        let q8 = logits(&fixture, with.clone());
        let host = logits(&fixture, Arc::new(HostDecoded(with)));
        let dense = logits(&fixture, dense_only);
        let scale = full.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let (kernel, e_dense, e_q8, e_q4) = (
            largest_diff(&q8, &host),
            relative(&full, &dense),
            relative(&full, &q8),
            relative(&full, &q4),
        );
        eprintln!(
            "largest logit {scale}; 8-bit kernels against host values: max diff {kernel:e}; \
             relative logit error: sidecar on the checkpoint {e_dense:.5}, pack with sidecar \
             {e_q8:.5}, pack {e_q4:.5}"
        );
        assert!(kernel <= 1e-4 * scale, "{kernel:e} of {scale}");
        assert!(e_dense < e_q4 / 8.0, "{e_dense} against {e_q4}");
        assert!(e_q8 < e_q4, "{e_q8} against {e_q4}");
    }
}
