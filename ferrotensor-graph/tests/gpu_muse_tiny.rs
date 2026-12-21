//! Muse Glimmer 1.5's text model at reduced size against a float64 NumPy
//! reference of the released model code (`scripts/muse_reference.py`): all
//! positions in one pass, and decoding token by token with a KV cache past the
//! sliding window. Run it with:
//!
//! ```text
//! FERROTENSOR_MUSE_TINY_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_muse_tiny -- --ignored --test-threads=1
//! ```
//!
//! where `DIR` holds what the script writes (`config.json`, `model.safetensors`
//! and `expected.safetensors`), or several such directories separated by `:`
//! (the script's float and `--int4` outputs, or the first layers of a released
//! checkpoint, `--cut`); without it the tests are skipped.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::WeightsContext;
use std::path::{Path, PathBuf};

fn fixtures() -> Vec<PathBuf> {
    std::env::var("FERROTENSOR_MUSE_TINY_FIXTURE")
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// The input ids, the expected logits (capped) and the vocabulary size.
fn expected(dir: &Path) -> (Vec<u32>, Vec<f32>, usize) {
    let bytes = std::fs::read(dir.join("expected.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let read = |name: &str| -> Vec<f32> {
        let (quads, _) = st.tensor(name).unwrap().data().as_chunks::<4>();
        quads.iter().map(|q| f32::from_le_bytes(*q)).collect()
    };
    let ids: Vec<u32> = read("input_ids").into_iter().map(|v| v as u32).collect();
    let logits = read("logits");
    let vocab = logits.len() / ids.len();
    (ids, logits, vocab)
}

fn build(gpu: &common::Gpu, dir: &Path) -> MuseModel {
    let (config, muse) = load_muse_config(&dir.join("config.json")).unwrap();
    let mut weights = WeightsContext::new();
    weights.load_file(dir.join("model.safetensors")).unwrap();
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)
        .unwrap()
}

/// Largest difference over the largest expected magnitude.
fn rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(1e-12f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max)
        / scale
}

fn logits(gpu: &common::Gpu, model: &MuseModel, out: &ferrotensor_autograd::Tensor) -> Vec<f32> {
    let mut v = pollster::block_on(out.data.to_vec(&gpu.ctx)).unwrap();
    model.cap_logits(&mut v);
    v
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_matches_the_reference_in_one_pass() {
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_TINY_FIXTURE is not set: skipped");
        return;
    }
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir);
        let (ids, want, _) = expected(&dir);
        let out = model.forward(&gpu.ctx, &gpu.engine, &ids, 0, None);
        let err = rel_err(&logits(&gpu, &model, &out), &want);
        eprintln!(
            "{}: one pass of {} tokens, max error {err:.3e} of the largest logit",
            dir.display(),
            ids.len()
        );
        assert!(err < 1e-4, "{}: {err}", dir.display());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn reduced_muse_decodes_token_by_token_with_its_cache() {
    let dirs = fixtures();
    if dirs.is_empty() {
        eprintln!("FERROTENSOR_MUSE_TINY_FIXTURE is not set: skipped");
        return;
    }
    let gpu = common::gpu();
    for dir in dirs {
        let model = build(&gpu, &dir);
        let (ids, want, vocab) = expected(&dir);
        let prefill = 12;
        // The whole prefill's logits, then only its last row's.
        for (what, first_row) in [("forward", 0), ("forward_last_row", prefill - 1)] {
            let cache = model.new_kv_cache(&gpu.ctx, ids.len().max(32));
            let run = |ids: &[u32], pos: usize| {
                let (ctx, engine) = (&gpu.ctx, &gpu.engine);
                let out = match first_row {
                    0 => model.forward(ctx, engine, ids, pos, Some(&cache)),
                    _ => model.forward_last_row(ctx, engine, ids, pos, Some(&cache)),
                };
                logits(&gpu, &model, &out)
            };
            let mut worst = rel_err(
                &run(&ids[..prefill], 0),
                &want[first_row * vocab..prefill * vocab],
            );
            for t in prefill..ids.len() {
                let row = &want[t * vocab..(t + 1) * vocab];
                worst = worst.max(rel_err(&run(&ids[t..=t], t), row));
            }
            eprintln!(
                "{}: {what}, prefill {prefill}, then {} decode steps, max error {worst:.3e}",
                dir.display(),
                ids.len() - prefill
            );
            assert!(worst < 1e-4, "{}: {what}: {worst}", dir.display());
        }
    }
}
