//! The text models of Qwen3.5, and Qwen3 with experts, against what `transformers`
//! computes.
//!
//! ```text
//! for kind in qwen3_5 qwen3_5_moe qwen3_moe; do
//!   python3 scripts/qwen35_reference.py FIXTURES/$kind $kind
//! done
//! FERROTENSOR_RUN_GPU_TESTS=1 \
//! FERROTENSOR_QWEN35_TINY_FIXTURE=FIXTURES/qwen3_5:FIXTURES/qwen3_5_moe:FIXTURES/qwen3_moe \
//!   cargo test -p ferrotensor-graph --test gpu_qwen35 -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! `FERROTENSOR_QWEN35_CHECKPOINT` names a released checkpoint, and
//! `FERROTENSOR_QWEN35_EXPECTED` the file that the script wrote for it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::Gpu;
use ferrotensor_backend::q4::{dequantize, quantize_rows, Q4Group};
use ferrotensor_backend::DType;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_graph::qwen35::Qwen35Model;
use ferrotensor_loader::qwen35_config::load_qwen35_config;
use ferrotensor_loader::WeightsContext;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::path::Path;

/// The model of `dir` with its weights in f32, in f16 or in 4 bits.
fn load(gpu: &Gpu, dir: &Path, dtype: DType) -> Qwen35Model {
    let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(dtype == DType::FP16)
        .with_q4_weights(dtype == DType::Q4)
        .build_qwen35(&text)
        .unwrap()
}

/// Writes the checkpoint of `dir` to `to` with the weights that a build in 4 bits rounds
/// replaced by what these decode to.
fn write_decoded(dir: &Path, to: &Path) {
    let bytes = std::fs::read(dir.join("model.safetensors")).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let group = Q4Group::DEFAULT;
    let mut tensors = Vec::new();
    for (name, view) in file.tensors() {
        let shape = view.shape().to_vec();
        let values = view.data().as_chunks::<4>().0.iter();
        let mut values: Vec<f32> = values.map(|b| f32::from_le_bytes(*b)).collect();
        // The projections that steer a recurrent layer and the routers stay as they are.
        let steers = [
            "in_proj_a.",
            "in_proj_b.",
            ".gate.",
            "expert_gate.",
            "conv1d.",
        ];
        let kept = shape.len() < 2 || steers.iter().any(|part| name.contains(part));
        if name.contains(".layers.") && !kept {
            // The experts of a layer in one tensor stand one below the other.
            let cols = *shape.last().unwrap();
            let rows = values.len() / cols;
            let words = quantize_rows(&values, rows, cols, group).unwrap();
            let by_input = dequantize(&words, cols, rows, group);
            values = (0..values.len())
                .map(|i| by_input[(i % cols) * rows + i / cols])
                .collect();
        }
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensors.push((name, shape, data));
    }
    let views = tensors.iter().map(|(name, shape, data)| {
        let view = TensorView::new(Dtype::F32, shape.clone(), data).unwrap();
        (name.clone(), view)
    });
    safetensors::serialize_to_file(views, &None, &to.join("model.safetensors")).unwrap();
    std::fs::copy(dir.join("config.json"), to.join("config.json")).unwrap();
}

/// The token ids and the logits (`[rows, vocab]`) that the script wrote.
fn expected(path: &Path) -> (Vec<u32>, Vec<f64>) {
    let bytes = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let values = |name: &str| {
        let data = file.tensor(name).unwrap().data().to_vec();
        data.as_chunks::<8>().0.to_vec()
    };
    let ids = values("ids").into_iter().map(i64::from_le_bytes);
    let logits = values("logits").into_iter().map(f64::from_le_bytes);
    (ids.map(|id| id as u32).collect(), logits.collect())
}

/// The logits of `ids`, run in steps of `chunk`: of every token, or of the last.
fn logits(gpu: &Gpu, model: &Qwen35Model, ids: &[u32], chunk: usize, wanted: Wanted) -> Vec<f32> {
    let limits = CacheLimits {
        bytes: 1 << 30,
        context: ids.len(),
        chunk,
        dtype: DType::FP32,
        max_states: None,
    };
    let mut cache = Conversations::new(model, &gpu.engine, limits).unwrap();
    let mut sequence = cache.begin(&gpu.engine, ids, ids.len()).unwrap().sequence;
    let mut all = Vec::new();
    while sequence.len() < ids.len() {
        let at = sequence.len();
        let part = &ids[at..ids.len().min(at + chunk)];
        let ends = at + part.len() == ids.len();
        let mut parts = [Part {
            sequence: &mut sequence,
            ids: part,
            logits: match wanted {
                Wanted::Last if !ends => Wanted::None,
                wanted => wanted,
            },
        }];
        if let Some(logits) = cache.run(model, &gpu.engine, &mut parts).unwrap() {
            all.extend(pollster::block_on(logits.data.to_vec(&gpu.ctx)).unwrap());
        }
        cache.advance(&mut sequence, part);
    }
    all
}

/// The largest difference over the largest expected value.
fn far(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(1e-12f64, |m, v| m.max(v.abs()));
    let far = got.iter().zip(want).map(|(a, b)| (f64::from(*a) - b).abs());
    far.fold(0.0, f64::max) / largest
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
fn small_models_give_what_the_reference_gives() {
    let dirs = std::env::var("FERROTENSOR_QWEN35_TINY_FIXTURE").unwrap_or_default();
    let gpu = common::gpu();
    for dir in dirs.split(':').filter(|dir| !dir.is_empty()) {
        let dir = Path::new(dir);
        let (ids, want) = expected(&dir.join("expected.safetensors"));
        let model = load(&gpu, dir, DType::FP32);
        for chunk in [ids.len(), 33, 1] {
            let far = far(&logits(&gpu, &model, &ids, chunk, Wanted::All), &want);
            eprintln!("{}, steps of {chunk}: within {far:.2e}", dir.display());
            // The reference itself in f32 is 1.1e-5 off its f64 logits for the first.
            assert!(far < 3e-5, "{}, steps of {chunk}: {far}", dir.display());
        }
        // In 4 bits it is the model whose weights are those that the 4 bits decode to.
        let decoded = common::TempDir::new("qwen35");
        write_decoded(dir, decoded.path());
        let whole = |model: &Qwen35Model| logits(&gpu, model, &ids, 40, Wanted::All);
        let model = load(&gpu, dir, DType::Q4);
        let same = load(&gpu, decoded.path(), DType::FP32);
        let want: Vec<f64> = whole(&same).into_iter().map(f64::from).collect();
        let far = far(&whole(&model), &want);
        eprintln!("{}, 4 bits: within {far:.2e}", dir.display());
        // Experts are in f16 where they are not in 4 bits, which rounds the decoded ones.
        let bound = if model.has_experts() { 5e-3 } else { 3e-5 };
        assert!(far < bound, "{}, 4 bits: {far}", dir.display());
    }
}

#[test]
#[ignore = "needs a GPU, FERROTENSOR_QWEN35_CHECKPOINT and FERROTENSOR_QWEN35_EXPECTED"]
fn a_released_checkpoint_gives_what_the_reference_gives() {
    let var = |name: &str| std::env::var(name).ok();
    let (Some(dir), Some(file)) = (
        var("FERROTENSOR_QWEN35_CHECKPOINT"),
        var("FERROTENSOR_QWEN35_EXPECTED"),
    ) else {
        eprintln!("no checkpoint to run");
        return;
    };
    let gpu = common::gpu();
    let (ids, want) = expected(Path::new(&file));
    for dtype in [DType::FP32, DType::FP16] {
        let model = load(&gpu, Path::new(&dir), dtype);
        let start = std::time::Instant::now();
        let got = logits(&gpu, &model, &ids, 512, Wanted::Last);
        let mut best: Vec<(usize, f32)> = got.iter().copied().enumerate().collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        let far = far(&got, &want);
        eprintln!(
            "{dtype:?}: within {far:.2e} of the reference, {:.1} s, best {:?}",
            start.elapsed().as_secs_f32(),
            &best[..5]
        );
        // The checkpoint is in bf16, so f16 weights lose nothing but the smallest values.
        assert!(far < 1e-3, "{far}");
        let first = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b]));
        assert_eq!(Some(best[0].0), first, "the next token");
    }
}
