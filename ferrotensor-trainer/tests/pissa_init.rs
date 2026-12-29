//! PiSSA adapters on the tiny Llama-style model: merge adds the adapter to
//! the residual weights it was made for, a missing or wrong residual file is
//! refused before anything is written, PEFT export refuses the adapter, and
//! (with a GPU) the model at step 0 gives the logits of the base model.
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test pissa_init
//! cargo test -p ferrotensor-trainer --test pissa_init -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use common::*;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::checkpoint::{apply_checkpoint, LoraCheckpoint, LoraMetadata};
use ferrotensor_trainer::merge::{merge_adapter, MERGED_WEIGHTS_FILE};
use ferrotensor_trainer::peft::export_peft_adapter;
use ferrotensor_trainer::pissa::{overlay_residual, prepare};
use std::path::Path;

const RANK: usize = 2;
const ALPHA: f32 = 6.0;
const SCALE: f32 = ALPHA / RANK as f32;
const TARGETS: [&str; 2] = ["q_proj", "v_proj"];
const RESIDUAL_FILE: &str = "adapter.pissa_base.safetensors";

fn targets() -> Vec<String> {
    TARGETS.iter().map(|t| t.to_string()).collect()
}

fn metadata(residual: &Path) -> LoraMetadata {
    LoraMetadata {
        rank: RANK,
        alpha: ALPHA,
        target_modules: targets(),
        trained_modules: None,
        pissa_base: Some(residual.to_path_buf()),
        chat_template: None,
    }
}

fn weights(dir: &Path) -> WeightsContext {
    let mut w = WeightsContext::new();
    w.load_model_dir(dir).expect("load weights");
    w
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// The PiSSA start of the model in `dir`, with the residual file in
/// `work`, and the modules it adapts.
fn start(dir: &Path, work: &Path) -> (LoraCheckpoint, Vec<String>) {
    let residual = work.join(RESIDUAL_FILE);
    let prepared = prepare(&weights(dir), &targets(), RANK, ALPHA, &residual).expect("prepare");
    assert_eq!(prepared.modules, 2 * LAYERS);
    let mut modules: Vec<String> = prepared
        .tensors
        .keys()
        .filter_map(|k| k.strip_suffix(".lora_A.weight"))
        .map(str::to_string)
        .collect();
    modules.sort();
    assert_eq!(modules.len(), 2 * LAYERS);
    let ckpt = LoraCheckpoint {
        tensors: prepared.tensors,
        metadata: Some(metadata(&residual)),
    };
    (ckpt, modules)
}

/// `SCALE * (A B)^T` as `[out, in]`.
fn expected_delta(ckpt: &LoraCheckpoint, module: &str) -> Vec<f32> {
    let (a_shape, a) = &ckpt.tensors[&format!("{module}.lora_A.weight")];
    let (b_shape, b) = &ckpt.tensors[&format!("{module}.lora_B.weight")];
    let (inp, out) = (a_shape[0], b_shape[1]);
    let mut delta = vec![0.0; out * inp];
    for o in 0..out {
        for i in 0..inp {
            let dot: f32 = (0..RANK).map(|r| a[i * RANK + r] * b[r * out + o]).sum();
            delta[o * inp + i] = SCALE * dot;
        }
    }
    delta
}

fn read(w: &WeightsContext, name: &str) -> Vec<f32> {
    w.read_f32_tensor(name).expect("read tensor").0
}

#[test]
fn merge_adds_the_adapter_to_the_residual_and_the_start_gives_back_the_base() {
    let base_dir = TempDir::new("pissa-base");
    write_tiny_llama(base_dir.path());
    let work = TempDir::new("pissa-work");
    let (start_ckpt, modules) = start(base_dir.path(), work.path());
    let base = weights(base_dir.path());
    let mut residual = WeightsContext::new();
    residual
        .load_file(work.path().join(RESIDUAL_FILE))
        .expect("the residual file loads");
    assert_eq!(residual.tensor_names().count(), modules.len());

    // At the start the merge is the base weight, up to f32 rounding of the
    // residual and of the sum.
    let out = TempDir::new("pissa-out");
    let report = merge_adapter(base_dir.path(), &start_ckpt, out.path()).expect("merge");
    assert_eq!(report.merged, modules.len());
    assert_eq!(report.weights, out.path().join(MERGED_WEIGHTS_FILE));
    let merged = weights(out.path());
    for module in &modules {
        let name = format!("{module}.weight");
        let err = max_abs_diff(&read(&merged, &name), &read(&base, &name));
        assert!(
            err < 1e-5,
            "{name}: the start differs from the base by {err}"
        );
        // The factors alone are not the weight: the residual is a different tensor.
        let res_err = max_abs_diff(&read(&residual, &name), &read(&base, &name));
        assert!(res_err > 1e-3, "{name}: the residual equals the base");
    }
    for name in base.tensor_names() {
        if !modules.iter().any(|m| name == format!("{m}.weight")) {
            let (a, b) = (read(&merged, name), read(&base, name));
            assert_eq!(a, b, "{name} is not copied");
        }
    }

    // After training the factors have moved: the merge is the residual plus
    // the delta of the moved factors.
    let mut trained = start_ckpt;
    for (i, (name, (_, values))) in trained.tensors.iter_mut().enumerate() {
        if name.contains("lora_B") {
            let shift = pseudo_random(values.len(), 9 + i as u64, 0.05);
            for (v, d) in values.iter_mut().zip(shift) {
                *v += d;
            }
        }
    }
    let out = TempDir::new("pissa-out-trained");
    merge_adapter(base_dir.path(), &trained, out.path()).expect("merge");
    let merged = weights(out.path());
    for module in &modules {
        let name = format!("{module}.weight");
        let want: Vec<f32> = read(&residual, &name)
            .iter()
            .zip(expected_delta(&trained, module))
            .map(|(r, d)| r + d)
            .collect();
        let err = max_abs_diff(&read(&merged, &name), &want);
        assert!(err < 1e-5, "{name}: off by {err} from residual + delta");
    }
}

#[test]
fn a_missing_or_foreign_residual_is_refused_before_writing() {
    let base_dir = TempDir::new("pissa-refuse");
    write_tiny_llama(base_dir.path());
    let work = TempDir::new("pissa-refuse-work");
    let (mut ckpt, _) = start(base_dir.path(), work.path());
    let out = work.path().join("out");

    ckpt.metadata.as_mut().unwrap().pissa_base = Some(work.path().join("missing.safetensors"));
    let e = merge_adapter(base_dir.path(), &ckpt, &out)
        .unwrap_err()
        .to_string();
    assert!(e.contains("residual base weights"), "{e}");
    assert!(!out.exists(), "nothing is written on error");

    let wrong = work.path().join("wrong.safetensors");
    write_f32_safetensors(
        &wrong,
        vec![(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            vec![2, 2],
            vec![0.0; 4],
        )],
    );
    ckpt.metadata.as_mut().unwrap().pissa_base = Some(wrong);
    let e = merge_adapter(base_dir.path(), &ckpt, &out)
        .unwrap_err()
        .to_string();
    assert!(e.contains("another model"), "{e}");
    assert!(!out.exists(), "nothing is written on error");

    let foreign = work.path().join("foreign.safetensors");
    write_f32_safetensors(
        &foreign,
        vec![("nope.weight".to_string(), vec![1], vec![0.0])],
    );
    ckpt.metadata.as_mut().unwrap().pissa_base = Some(foreign);
    let e = merge_adapter(base_dir.path(), &ckpt, &out)
        .unwrap_err()
        .to_string();
    assert!(e.contains("has no tensor nope.weight"), "{e}");
    assert!(!out.exists(), "nothing is written on error");
}

#[test]
fn peft_export_refuses_a_pissa_adapter() {
    let base_dir = TempDir::new("pissa-peft");
    write_tiny_llama(base_dir.path());
    let work = TempDir::new("pissa-peft-work");
    let (ckpt, _) = start(base_dir.path(), work.path());
    let config = ModelLoader::load_config(base_dir.path().join("config.json")).expect("config");
    let dir = work.path().join("peft");
    let e = export_peft_adapter(&ckpt, &config, "base", &dir)
        .unwrap_err()
        .to_string();
    assert!(e.contains("PiSSA"), "{e}");
    assert!(!dir.exists(), "nothing is written on error");
}

#[test]
fn an_adapter_without_a_residual_is_left_alone() {
    let base_dir = TempDir::new("pissa-plain");
    write_tiny_llama(base_dir.path());
    let work = TempDir::new("pissa-plain-work");
    let (mut ckpt, _) = start(base_dir.path(), work.path());
    ckpt.metadata.as_mut().unwrap().pissa_base = None;
    let mut w = weights(base_dir.path());
    assert!(!overlay_residual(&mut w, &ckpt).expect("overlay"));
}

fn build(gpu: &Gpu, config_dir: &Path, w: &WeightsContext, lora: bool) -> Lfm2Model {
    let config = ModelLoader::load_config(config_dir.join("config.json")).expect("config");
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), w, config);
    if lora {
        builder.with_lora(LoRaConfig {
            rank: RANK,
            alpha: ALPHA,
            target_modules: targets(),
        })
    } else {
        builder
    }
    .build()
    .expect("build")
}

#[test]
#[ignore = "needs a GPU"]
fn the_model_at_step_zero_is_the_base_and_the_merge_after_training_matches_the_model() {
    let base_dir = TempDir::new("pissa-gpu");
    write_tiny_llama(base_dir.path());
    let work = TempDir::new("pissa-gpu-work");
    let gpu = gpu();
    let ids: Vec<u32> = (0..12).map(|i| ((i * 5 + 2) % VOCAB) as u32).collect();
    let logits = |model: &Lfm2Model| host(&gpu, &model.forward(&gpu.engine, &ids, 0, None, None));
    let base = logits(&build(
        &gpu,
        base_dir.path(),
        &weights(base_dir.path()),
        false,
    ));

    let (init, _) = start(base_dir.path(), work.path());
    let mut on_residual = weights(base_dir.path());
    assert!(overlay_residual(&mut on_residual, &init).expect("overlay"));
    let model = build(&gpu, base_dir.path(), &on_residual, true);
    apply_checkpoint(&gpu.ctx, &init, &model.named_lora_params()).expect("restore");
    model.refresh_lora_mirrors(&gpu.engine).expect("mirrors");
    // The weights are f32, so the only difference is the order of f32
    // operations: x (W - U S V^T) + s (x A) B against x W.
    let err = max_abs_diff(&logits(&model), &base);
    assert!(err < 1e-4, "step 0 differs from the base by {err}");

    let (_, params) = sorted_lora_params(&model);
    let mut t = trainer(&gpu, model, 1e-2);
    let seq = pattern_sequence();
    for _ in 0..5 {
        t.train_step(&seq[..seq.len() - 1], &seq[1..], &params)
            .expect("step");
    }
    let mut trained = init;
    for (name, tensor) in t.model.named_lora_params() {
        let values = host(&gpu, &tensor);
        trained
            .tensors
            .insert(name, (tensor.data.shape.clone(), values));
    }
    let with_adapter = logits(&t.model);
    let effect = max_abs_diff(&with_adapter, &base);
    assert!(
        effect > 1e-2,
        "training changes the logits by only {effect}"
    );

    let out = TempDir::new("pissa-gpu-out");
    merge_adapter(base_dir.path(), &trained, out.path()).expect("merge");
    let merged = logits(&build(&gpu, out.path(), &weights(out.path()), false));
    let err = max_abs_diff(&merged, &with_adapter);
    assert!(err < 1e-4, "merged vs residual + adapter: {err}");
}
