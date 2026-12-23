//! Qwen3.5's text model against what `transformers` computes.
//!
//! ```text
//! python3 scripts/qwen35_reference.py /tmp/qwen35
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN35_TINY_FIXTURE=/tmp/qwen35 \
//!   cargo test -p ferrotensor-graph --test gpu_qwen35 -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! `FERROTENSOR_QWEN35_CHECKPOINT` names a released checkpoint without experts, and
//! `FERROTENSOR_QWEN35_EXPECTED` the file that the script wrote for it.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use common::Gpu;
use ferrotensor_backend::DType;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Part, Wanted};
use ferrotensor_graph::qwen35::Qwen35Model;
use ferrotensor_loader::qwen35_config::load_qwen35_config;
use ferrotensor_loader::WeightsContext;
use safetensors::SafeTensors;
use std::path::Path;

fn load(gpu: &Gpu, dir: &Path, f16: bool) -> Qwen35Model {
    let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_f16_weights(f16)
        .build_qwen35(&text)
        .unwrap()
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
fn a_small_model_gives_what_the_reference_gives() {
    let Ok(dir) = std::env::var("FERROTENSOR_QWEN35_TINY_FIXTURE") else {
        eprintln!("FERROTENSOR_QWEN35_TINY_FIXTURE is not set, nothing to compare");
        return;
    };
    let dir = Path::new(&dir);
    let gpu = common::gpu();
    let (ids, want) = expected(&dir.join("expected.safetensors"));
    let model = load(&gpu, dir, false);
    for chunk in [ids.len(), 33, 1] {
        let far = far(&logits(&gpu, &model, &ids, chunk, Wanted::All), &want);
        eprintln!("in steps of {chunk}: within {far:.2e} of the reference");
        // The reference itself in f32 is 1.1e-5 off its f64 logits for this model.
        assert!(far < 3e-5, "in steps of {chunk}: {far}");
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
    for f16 in [false, true] {
        let model = load(&gpu, Path::new(&dir), f16);
        let start = std::time::Instant::now();
        let got = logits(&gpu, &model, &ids, 512, Wanted::Last);
        let mut best: Vec<(usize, f32)> = got.iter().copied().enumerate().collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        let far = far(&got, &want);
        eprintln!(
            "f16 {f16}: within {far:.2e} of the reference, {:.1} s, best {:?}",
            start.elapsed().as_secs_f32(),
            &best[..5]
        );
        // The checkpoint is in bf16, so f16 weights lose nothing but the smallest values.
        assert!(far < 1e-3, "{far}");
        let first = (0..want.len()).max_by(|&a, &b| want[a].total_cmp(&want[b]));
        assert_eq!(Some(best[0].0), first, "the next token");
    }
}
