//! The BERT-style encoder against `transformers`: the hidden states after the
//! embeddings and after each layer, the first-token vector with and without
//! the L2 normalisation, and the refusals of the builder.
//!
//! The fixture is a small XLM-RoBERTa (2 layers, hidden size 32, 4 heads) and
//! its `transformers` outputs, made by `scripts/gen_xlmr_fixture.py`. These
//! tests read it from the directory in `FERROTENSOR_XLMR_FIXTURE` and skip
//! with a message when the variable is unset.
//!
//! They need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! FERROTENSOR_XLMR_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-graph --test encoder_parity -- --ignored --test-threads=1 --nocapture
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::{gpu, Gpu, TempDir};
use ferrotensor_graph::encoder::EncodeError;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::EncoderModel;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The most any f32 tensor may differ from `transformers`.
const F32_TOLERANCE: f64 = 1e-5;
/// The same for f16 weights, whose rounding the reference does not have.
const F16_TOLERANCE: f64 = 1e-2;

/// The fixture folder, or `None` with a message when the variable is unset.
/// A path that is set but wrong fails, which keeps CI strict.
fn fixture_dir(test: &str) -> Option<PathBuf> {
    let Some(dir) = std::env::var_os("FERROTENSOR_XLMR_FIXTURE").map(PathBuf::from) else {
        eprintln!(
            "skipping {test}; set FERROTENSOR_XLMR_FIXTURE to the output of scripts/gen_xlmr_fixture.py"
        );
        return None;
    };
    Some(dir)
}

/// `reference.safetensors`: f32 tensors by name with their shapes, and the
/// i64 ones as integers.
struct Reference {
    floats: HashMap<String, (Vec<usize>, Vec<f32>)>,
    ints: HashMap<String, (Vec<usize>, Vec<i64>)>,
}

impl Reference {
    fn load(dir: &Path) -> Self {
        let bytes = std::fs::read(dir.join("reference.safetensors")).expect("read reference");
        let file = SafeTensors::deserialize(&bytes).expect("parse reference");
        let mut floats = HashMap::new();
        let mut ints = HashMap::new();
        for (name, view) in file.tensors() {
            let shape = view.shape().to_vec();
            match view.dtype() {
                Dtype::F32 => {
                    let values = view
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    floats.insert(name, (shape, values));
                }
                Dtype::I64 => {
                    let values = view
                        .data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    ints.insert(name, (shape, values));
                }
                other => panic!("{name} has the unexpected type {other:?}"),
            }
        }
        Self { floats, ints }
    }

    fn float(&self, name: &str) -> &[f32] {
        &self
            .floats
            .get(name)
            .unwrap_or_else(|| panic!("the reference has no {name}"))
            .1
    }

    /// The rows of an i64 `[rows, width]` tensor.
    fn rows(&self, name: &str) -> Vec<Vec<i64>> {
        let (shape, values) = self
            .ints
            .get(name)
            .unwrap_or_else(|| panic!("the reference has no {name}"));
        values.chunks(shape[1]).map(<[i64]>::to_vec).collect()
    }

    /// The real tokens of every row of the batch: `input_ids` cut at the
    /// ones of `attention_mask`, which are all on the left.
    fn batch(&self) -> Vec<Vec<u32>> {
        let ids = self.rows("input_ids");
        let mask = self.rows("attention_mask");
        ids.iter()
            .zip(&mask)
            .map(|(row, mask)| {
                let length = mask.iter().filter(|&&m| m == 1).count();
                assert!(
                    mask[..length].iter().all(|&m| m == 1),
                    "the mask must be 1s then 0s"
                );
                row[..length]
                    .iter()
                    .map(|&id| u32::try_from(id).expect("token id"))
                    .collect()
            })
            .collect()
    }
}

fn build(gpu: &Gpu, dir: &Path, f16: bool) -> EncoderModel {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(f16)
        .build_encoder()
        .expect("build the encoder")
}

/// The largest difference between `got` and `want` over the positions
/// `real` accepts, as `(row, position)` of a `[.., width, hidden]` tensor.
/// Fails on a value that is not finite or is farther than `tol`, with the
/// row, position, column and both values.
fn compare_states(
    what: &str,
    got: &[f32],
    want: &[f32],
    (width, hidden): (usize, usize),
    real: impl Fn(usize, usize) -> bool,
    tol: f64,
) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0.0f64;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let (row, position, column) = (i / (width * hidden), (i / hidden) % width, i % hidden);
        if !real(row, position) {
            continue;
        }
        assert!(
            g.is_finite(),
            "{what}: row {row} position {position} column {column} is {g}"
        );
        let diff = (f64::from(*g) - f64::from(*w)).abs();
        assert!(
            diff <= tol,
            "{what}: row {row} position {position} column {column}: got {g}, want {w} (diff {diff} > {tol})"
        );
        worst = worst.max(diff);
    }
    println!("{what}: max abs error {worst:e}");
    worst
}

/// The largest difference between two `[rows, hidden]` tensors, failing past
/// `tol`.
fn compare_vectors(what: &str, got: &[Vec<f32>], want: &[f32], tol: f64) -> f64 {
    let hidden = want.len() / got.len();
    let flat: Vec<f32> = got.iter().flatten().copied().collect();
    compare_states(what, &flat, want, (1, hidden), |_, _| true, tol)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

fn hidden_states_case(test: &str, f16: bool, tol: f64) {
    let Some(dir) = fixture_dir(test) else { return };
    let reference = Reference::load(&dir);
    let gpu = gpu();
    let model = build(&gpu, &dir, f16);
    let rows = reference.batch();
    let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
    assert_eq!(lengths, [12, 7, 3, 1]);
    let width = 12;
    let states = model
        .hidden_states(&gpu.engine, &rows)
        .expect("hidden states");
    assert_eq!(states.len(), 3, "the embeddings and two layers");
    let kind = if f16 { "f16" } else { "f32" };
    // Only the real positions: a padded position holds a value the reference
    // has too, but nothing reads it.
    for (state, name) in states
        .iter()
        .zip(["embedding_output", "hidden_state_1", "hidden_state_2"])
    {
        compare_states(
            &format!("{kind} {name}"),
            state,
            reference.float(name),
            (width, model.hidden_size()),
            |row, position| position < lengths[row],
            tol,
        );
    }
}

fn vectors_case(test: &str, f16: bool, tol: f64) {
    let Some(dir) = fixture_dir(test) else { return };
    let reference = Reference::load(&dir);
    let gpu = gpu();
    let model = build(&gpu, &dir, f16);
    let kind = if f16 { "f16" } else { "f32" };
    let rows = reference.batch();

    let raw = model.embed_batch(&gpu.engine, &rows, false).expect("cls");
    compare_vectors(&format!("{kind} cls"), &raw, reference.float("cls"), tol);
    let unit = model.embed_batch(&gpu.engine, &rows, true).expect("cls");
    compare_vectors(
        &format!("{kind} cls_normalized"),
        &unit,
        reference.float("cls_normalized"),
        tol,
    );
    for (row, vector) in unit.iter().enumerate() {
        let norm: f64 = vector
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "row {row} has norm {norm}");
    }

    // Row 0 alone has no padding, so it takes the unmasked route.
    let single: Vec<Vec<u32>> = reference
        .rows("single_input_ids")
        .iter()
        .map(|row| {
            row.iter()
                .map(|&id| u32::try_from(id).expect("id"))
                .collect()
        })
        .collect();
    let alone = model
        .embed_batch(&gpu.engine, &single, true)
        .expect("single");
    compare_vectors(
        &format!("{kind} single_cls_normalized"),
        &alone,
        reference.float("single_cls_normalized"),
        tol,
    );

    if f16 {
        let want = reference.float("cls");
        let hidden = model.hidden_size();
        let worst = raw
            .iter()
            .enumerate()
            .map(|(row, v)| cosine(v, &want[row * hidden..(row + 1) * hidden]))
            .fold(1.0f64, f64::min);
        println!("{kind} cls: lowest cosine {worst}");
        assert!(worst >= 0.9999, "lowest cosine {worst}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_hidden_states_f32() {
    hidden_states_case("xlmr_hidden_states_f32", false, F32_TOLERANCE);
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_cls_f32() {
    vectors_case("xlmr_cls_f32", false, F32_TOLERANCE);
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_hidden_states_f16() {
    hidden_states_case("xlmr_hidden_states_f16", true, F16_TOLERANCE);
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_cls_f16() {
    vectors_case("xlmr_cls_f16", true, F16_TOLERANCE);
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_batch_order_free() {
    let Some(dir) = fixture_dir("xlmr_batch_order_free") else {
        return;
    };
    let reference = Reference::load(&dir);
    let gpu = gpu();
    let model = build(&gpu, &dir, false);
    let rows = reference.batch();
    let together = model.embed_batch(&gpu.engine, &rows, true).expect("batch");
    // One row per batch has no padding at all, so a padded row that changed
    // with its neighbours would differ here.
    let apart: Vec<Vec<f32>> = rows
        .iter()
        .map(|row| {
            let mut one = model
                .embed_batch(&gpu.engine, std::slice::from_ref(row), true)
                .expect("one row");
            one.remove(0)
        })
        .collect();
    let flat: Vec<f32> = apart.iter().flatten().copied().collect();
    compare_vectors(
        "batch of four against one row at a time",
        &together,
        &flat,
        1e-6,
    );
    // The order of the rows is the order of the vectors.
    let reversed: Vec<Vec<u32>> = rows.iter().rev().cloned().collect();
    let back = model
        .embed_batch(&gpu.engine, &reversed, true)
        .expect("reversed");
    let want: Vec<f32> = together.iter().rev().flatten().copied().collect();
    compare_vectors("reversed batch", &back, &want, 1e-6);
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_missing_bias_refused() {
    let Some(dir) = fixture_dir("xlmr_missing_bias_refused") else {
        return;
    };
    let bytes = std::fs::read(dir.join("model.safetensors")).expect("read the weights");
    let file = SafeTensors::deserialize(&bytes).expect("parse the weights");
    let dropped = "encoder.layer.1.output.dense.bias";
    let kept: Vec<(String, TensorView<'_>)> = file
        .tensors()
        .into_iter()
        .filter(|(name, _)| name != dropped)
        .map(|(name, view)| {
            let copy = TensorView::new(view.dtype(), view.shape().to_vec(), view.data())
                .expect("copy a tensor");
            (name, copy)
        })
        .collect();
    assert_eq!(kept.len(), file.tensors().len() - 1, "the bias was there");
    let temp = TempDir::new("xlmr-no-bias");
    safetensors::serialize_to_file(kept, &None, &temp.path().join("model.safetensors"))
        .expect("write the weights");
    std::fs::copy(dir.join("config.json"), temp.path().join("config.json")).expect("copy config");

    let gpu = gpu();
    let config = ModelLoader::load_config(temp.path().join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(temp.path()).expect("weights");
    let built = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_encoder();
    let Err(error) = built else {
        panic!("an encoder without a bias must not build");
    };
    assert!(
        error.0.contains(dropped),
        "the error should name {dropped}: {error}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_decoder_build_refuses_the_encoder() {
    let Some(dir) = fixture_dir("xlmr_decoder_build_refuses_the_encoder") else {
        return;
    };
    let gpu = gpu();
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir).expect("weights");
    let Err(error) =
        Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config).build()
    else {
        panic!("the decoder builder must refuse an encoder");
    };
    assert!(
        error.0.contains("is an encoder"),
        "unexpected message: {error}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn xlmr_bad_rows_are_refused() {
    let Some(dir) = fixture_dir("xlmr_bad_rows_are_refused") else {
        return;
    };
    let gpu = gpu();
    let model = build(&gpu, &dir, false);
    assert_eq!(model.max_tokens(), 64, "66 positions, padding id 1");
    let attempt = |rows: Vec<Vec<u32>>| model.embed_batch(&gpu.engine, &rows, true);
    assert!(matches!(
        attempt(vec![vec![0, 2], vec![]]),
        Err(EncodeError::EmptyRow { row: 1 })
    ));
    assert!(matches!(
        attempt(vec![vec![0, 120, 2]]),
        Err(EncodeError::TokenOutOfRange {
            row: 0,
            id: 120,
            vocab: 120
        })
    ));
    assert!(matches!(
        attempt(vec![vec![0; 65]]),
        Err(EncodeError::TooLong {
            row: 0,
            tokens: 65,
            max: 64
        })
    ));
    // The longest row that fits runs.
    let longest = attempt(vec![vec![0; 64]]).expect("64 tokens fit");
    assert_eq!(longest.len(), 1);
    assert_eq!(longest[0].len(), 32);
}
