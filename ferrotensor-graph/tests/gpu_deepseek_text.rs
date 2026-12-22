//! DeepSeek-V4.1-Flash's text model at reduced size against the float64 reference of the
//! released formula, layer by layer.
//!
//! ```text
//! python3 -I scripts/deepseek_reference.py DIR
//! FERROTENSOR_DEEPSEEK_TEXT_FIXTURE=DIR FERROTENSOR_RUN_GPU_TESTS=1 \
//!   cargo test -p ferrotensor-graph --test gpu_deepseek_text -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_graph::deepseek::text::{DeepseekText, Seen};
use ferrotensor_loader::deepseek_config::TextConfig;
use ferrotensor_loader::WeightsContext;
use std::path::{Path, PathBuf};

/// The reference's file of expected values.
struct Expected(Vec<u8>);

impl Expected {
    fn open(dir: &Path) -> Self {
        Self(std::fs::read(dir.join("expected.safetensors")).unwrap())
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let file = safetensors::SafeTensors::deserialize(&self.0).unwrap();
        let (values, _) = file.tensor(name).expect(name).data().as_chunks::<4>();
        values.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    fn integers(&self, name: &str) -> (Vec<i64>, Vec<usize>) {
        let file = safetensors::SafeTensors::deserialize(&self.0).unwrap();
        let tensor = file.tensor(name).expect(name);
        let (values, _) = tensor.data().as_chunks::<8>();
        let values = values.iter().map(|b| i64::from_le_bytes(*b)).collect();
        (values, tensor.shape().to_vec())
    }
}

/// The largest difference, of the largest value.
fn apart(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let far = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    f64::from(far.fold(0f32, f32::max)) / f64::from(top)
}

fn load(gpu: &common::Gpu, dir: &Path) -> (DeepseekText, TextConfig, Expected) {
    let config =
        TextConfig::read(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let mut weights = WeightsContext::new();
    let file = dir.join("model.safetensors");
    weights.load_file(file.to_str().unwrap()).unwrap();
    let expected = Expected::open(dir);
    let (multipliers, shape) = expected.integers("hash_multipliers");
    let multipliers = multipliers.chunks(shape[1]).map(<[i64]>::to_vec).collect();
    let on = (&gpu.ctx, &gpu.engine);
    let model = DeepseekText::load(on, &weights, config.clone(), multipliers).unwrap();
    (model, config, expected)
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_DEEPSEEK_TEXT_FIXTURE"]
fn every_layer_gives_what_the_released_formula_gives() {
    let Some(dir) = std::env::var_os("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE").map(PathBuf::from) else {
        eprintln!("FERROTENSOR_DEEPSEEK_TEXT_FIXTURE is not set: skipped");
        return;
    };
    let gpu = common::gpu();
    // The products on cooperative matrices round to f16.
    gpu.engine.set_coop_routed(false);
    let (model, config, expected) = load(&gpu, &dir);
    let ids: Vec<u32> = expected
        .integers("input_ids")
        .0
        .iter()
        .map(|v| *v as u32)
        .collect();
    let map = expected.integers("token_map").0;
    let compressed: Vec<i64> = ids.iter().map(|&id| map[id as usize]).collect();
    let pad = map[2];
    let hashes: Vec<i64> = model
        .hashes(&compressed, pad)
        .iter()
        .map(|v| *v as i64)
        .collect();
    assert_eq!(
        hashes,
        expected.integers("hash_ids").0,
        "the rows of the n-gram tables"
    );
    for (level, rounded) in [("exact", false), ("stores", true)] {
        let mut worst = (0.0, String::new());
        let mut see = |name: &str, seen: Seen<'_>| {
            let name = format!("{level}.{name}");
            match seen {
                Seen::Tensor(t) => {
                    let got = pollster::block_on(t.to_vec(&gpu.ctx)).unwrap();
                    let far = apart(&got, &expected.floats(&name));
                    eprintln!("  {name:32} {far:.2e}");
                    if far > worst.0 {
                        worst = (far, name);
                    }
                }
                Seen::Choice(choice) => {
                    let (want, shape) = expected.integers(&name);
                    for (row, (got, want)) in choice.iter().zip(want.chunks(shape[1])).enumerate() {
                        let want: Vec<u32> = want
                            .iter()
                            .filter(|v| **v >= 0)
                            .map(|v| *v as u32)
                            .collect();
                        assert_eq!(*got, want, "{name}, row {row}");
                    }
                }
            }
            Ok(())
        };
        let logits = model
            .forward(&ids, (&compressed, pad), rounded, &mut see)
            .unwrap();
        let logits = pollster::block_on(logits.to_vec(&gpu.ctx)).unwrap();
        let far = apart(&logits, &expected.floats(&format!("logits.{level}")));
        eprintln!(
            "{level}: {} layers, {} tokens, logits {far:.2e} of the largest apart; the worst on the way {:.2e} in {}",
            config.n_layers,
            ids.len(),
            worst.0,
            worst.1
        );
        assert!(far < 2e-5 && worst.0 < 2e-5, "{level}: {far}, {worst:?}");
    }
}
