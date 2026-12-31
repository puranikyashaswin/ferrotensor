//! Qwen4 over a cache in pages against what `transformers` computes for a reduced model.
//!
//! ```text
//! python3 scripts/qwen4_reference.py FIXTURE
//! FERROTENSOR_RUN_GPU_TESTS=1 FERROTENSOR_QWEN4_PAGED_FIXTURE=FIXTURE \
//!   cargo test -p ferrotensor-graph --test gpu_qwen4_paged -- --ignored --test-threads=1 --nocapture
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
#[path = "../../ferrotensor-backend/tests/support/mod.rs"]
mod support;
mod texts;

use common::Gpu;
use ferrotensor_backend::PAGE;
use ferrotensor_graph::qwen4::{DirSource, Qwen4Error, Qwen4PagedModel, Qwen4PagedOptions};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use texts::{
    assert_near, expected, logits, on_each_product, side_by_side_and_from_kept_places,
    the_last_row_or_none_as_asked, F32_BOUND, TOKENS, VOCAB,
};

fn fixture() -> Option<PathBuf> {
    let dirs = support::fixture_dirs("FERROTENSOR_QWEN4_PAGED_FIXTURE")?;
    dirs.into_iter().next()
}

fn config(dir: &Path) -> Qwen4Config {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    Qwen4Config::from_json(&text).unwrap()
}

fn load(gpu: &Gpu, dir: &Path, options: Qwen4PagedOptions) -> Result<Qwen4PagedModel, Qwen4Error> {
    let source = Arc::new(DirSource::open(dir).unwrap());
    Qwen4PagedModel::load(gpu.ctx.clone(), &gpu.engine, config(dir), source, options)
}

/// Room for the whole texts, with weights in f32 or f16.
fn whole(f16_weights: bool) -> Qwen4PagedOptions {
    Qwen4PagedOptions {
        f16_weights,
        positions: TOKENS,
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn the_reduced_model_gives_what_the_reference_gives() {
    let Some(dir) = fixture() else {
        return;
    };
    let (gpu, want) = (common::gpu(), expected(&dir));
    for f16 in [false, true] {
        let model = load(&gpu, &dir, whole(f16)).unwrap();
        on_each_product(&gpu, |products, bound| {
            // Token by token as far as into the second page.
            for (n, chunk) in [(TOKENS, TOKENS), (TOKENS, 33), (PAGE + 6, 1)] {
                let got = logits(&gpu, &model, &want.ids[0][..n], chunk);
                let label = format!("f16 weights {f16}, {products}, {n} by {chunk}");
                assert_near(&label, &got, &want.logits[0][..n * VOCAB], bound);
            }
        });
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn texts_side_by_side_and_from_kept_places_give_what_the_reference_gives() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let model = load(&gpu, &dir, whole(false)).unwrap();
    side_by_side_and_from_kept_places(&gpu, &model, &expected(&dir), "Qwen4");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_step_gives_the_last_row_or_none_as_its_parts_ask() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let model = load(&gpu, &dir, whole(false)).unwrap();
    the_last_row_or_none_as_asked(&gpu, &model, &expected(&dir), "Qwen4");
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_PAGED_FIXTURE"]
fn a_model_for_short_texts_has_no_indexer_and_gives_the_same() {
    let Some(dir) = fixture() else {
        return;
    };
    let gpu = common::gpu();
    gpu.engine.set_coop_routed(false);
    let positions = config(&dir).dense_tokens();
    let options = Qwen4PagedOptions {
        f16_weights: false,
        positions,
    };
    let (want, model) = (expected(&dir), load(&gpu, &dir, options).unwrap());
    let got = logits(&gpu, &model, &want.ids[0][..positions], 20);
    let label = format!("{positions} tokens without an indexer");
    assert_near(
        &label,
        &got,
        &want.logits[0][..positions * VOCAB],
        F32_BOUND,
    );
}
