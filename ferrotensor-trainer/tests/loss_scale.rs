//! A step whose gradients overflow runs again on the same rows at a lower loss scale.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test loss_scale -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::UnifiedTensor;
use ferrotensor_trainer::data::PreferencePair;
use ferrotensor_trainer::{DataLoader, GradScaler, TextDataset, Trainer};

/// Row `i`: 9 to 19 tokens that no other row has.
fn row(i: usize) -> Vec<u32> {
    (0..9 + (i * 5) % 11)
        .map(|k| ((i * 13 + k * (i + 3)) % VOCAB) as u32)
        .collect()
}

/// A model with attention dropout, whose masks a step has to draw again.
fn write_model(dir: &TempDir) {
    write_tiny_llama(dir.path());
    let path = dir.path().join("config.json");
    let text = std::fs::read_to_string(&path).expect("config");
    let mut config: serde_json::Value = serde_json::from_str(&text).expect("json");
    config["attention_dropout"] = serde_json::json!(0.1);
    std::fs::write(&path, config.to_string()).expect("write");
}

fn fill(gpu: &Gpu, param: &Tensor, value: f32) {
    let values = vec![value; param.data.shape.iter().product()];
    let values = UnifiedTensor::new(&gpu.ctx, &values, &param.data.shape);
    gpu.engine.copy_tensor(&gpu.ctx, &values, &param.data, 0);
}

/// A run that begins at 2^100, where the gradient norm overflows f32, ends bit for bit as one that
/// begins at the scale the first run came down to. No step is lost, also not in a window that the
/// data did not fill.
#[test]
#[ignore = "needs a GPU"]
fn a_step_that_overflows_ends_as_if_it_had_begun_at_the_lower_scale() {
    let dir = TempDir::new("loss-scale");
    write_model(&dir);
    let gpu = gpu();
    let pairs: Vec<PreferencePair> = (0..7)
        .map(|i| {
            let (prompt, chosen, rejected) = (&row(i)[..5], &row(i + 7)[..6], &row(i + 14)[..4]);
            PreferencePair::from_tokens(prompt, chosen, rejected, 64).expect("both sides fit")
        })
        .collect();
    // Batches of 0 stand for pairs. 7 in windows of 4 leave 3; 3 never fill the first window.
    // Windows of 1 take the fused step.
    let of_4 =
        [(1, 7), (2, 7), (4, 7), (2, 3), (0, 7), (0, 3)].map(|(batch, rows)| (4, batch, rows));
    for (window, batch, rows) in of_4.into_iter().chain([(1, 1, 3), (1, 0, 3)]) {
        for deferred in [true, false] {
            let run = |scale: f32| {
                let model = build_model(&gpu, dir.path());
                let (_, params) = sorted_lora_params(&model);
                let scaler = GradScaler::with_params(scale, 2.0, 0.5, 2000);
                let mut trainer = trainer(&gpu, model, 1e-2)
                    .with_grad_accum_steps(window)
                    .with_clip_grad_norm(0.5)
                    .with_grad_scaler(scaler);
                assert_eq!(trainer.uses_fused_optim(), window == 1);
                trainer.defer_loss_readback = deferred;
                let mut stats = Vec::new();
                if batch == 0 {
                    let some = trainer.train_dpo(&pairs[..rows], 0.1, &params);
                    stats.push(format!("{:?}", some.expect("pairs")));
                } else {
                    let data = TextDataset::from_sequences((0..rows).map(row).collect());
                    for batch in DataLoader::new(data, batch, false) {
                        let some = trainer.train_batch(&batch, &params).expect("train");
                        stats.extend(some.iter().map(|s| format!("{s:?}")));
                    }
                }
                let rest = trainer.flush(&params).expect("flush");
                stats.extend(rest.iter().map(|s| format!("{s:?}")));
                let scaler = trainer.scaler.as_ref().expect("a scaler");
                assert_eq!(scaler.skipped_steps(), 0, "{batch} {rows}");
                assert_eq!(scaler.reruns() > 0, scale > 1e20);
                assert_eq!(trainer.optimizer_steps(), rows.div_ceil(window));
                let weights = params.iter().flat_map(|p| host(&gpu, p));
                let weights: Vec<u32> = weights.map(f32::to_bits).collect();
                (scaler.scale_factor(), stats, weights)
            };
            let high = run(2f32.powi(100));
            assert!(high.0 < 2f32.powi(70), "{}", high.0);
            assert!(
                high == run(high.0),
                "windows of {window}, batches of {batch}, {rows} rows"
            );
        }
    }
}

/// No loss scale helps a loss that is not finite: its step is skipped once and not run again.
#[test]
#[ignore = "needs a GPU"]
fn a_loss_that_is_not_finite_skips_its_step() {
    let dir = TempDir::new("loss-scale-nan");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let named = model.named_lora_params();
    // A scale that overflows and cannot fall: its step is skipped too, with a finite loss.
    let scaler = GradScaler::with_params(1e30, 2.0, 1.0, 2000);
    let mut trainer: Trainer = trainer(&gpu, model, 1e-2).with_grad_scaler(scaler);
    let (ids, targets) = (&row(0)[..8], &row(0)[1..9]);
    let in_a_row = |trainer: &Trainer| {
        let saved = trainer.capture(&named).expect("capture");
        saved.trainer.skipped_in_a_row
    };
    for _ in 0..2 {
        let stats = trainer.train_step(ids, targets, &params).expect("step");
        assert!(!stats.optimizer_step && stats.loss.is_finite());
        // Only steps with a bad loss count towards leaving the cooperative matrices.
        assert_eq!(in_a_row(&trainer), 0);
    }
    for param in &params {
        fill(&gpu, param, f32::NAN);
    }
    trainer.scaler = Some(GradScaler::with_params(1024.0, 2.0, 0.5, 2000));
    let stats = trainer.train_step(ids, targets, &params).expect("step");
    assert!(!stats.optimizer_step && !stats.loss.is_finite());
    assert_eq!(in_a_row(&trainer), 1);
    let scaler = trainer.scaler.as_ref().expect("a scaler");
    assert_eq!((scaler.scale_factor(), scaler.skipped_steps()), (512.0, 1));
    assert_eq!(scaler.reruns(), 0);
}

/// Gradients that overflow at every scale: the step runs again until the scale is 1, is skipped
/// once, and the run leaves the cooperative matrices.
#[test]
#[ignore = "needs a GPU"]
fn a_step_that_no_scale_helps_ends_at_a_scale_of_1() {
    let dir = TempDir::new("loss-scale-floor");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let (names, params) = sorted_lora_params(&model);
    // With every B at 0 a huge A leaves the loss as it is and makes the gradient of B huge.
    for (name, param) in names.iter().zip(&params) {
        if name.contains("lora_A") {
            fill(&gpu, param, 1e30);
        }
    }
    let scaler = GradScaler::with_params(1024.0, 2.0, 0.5, 2000);
    let mut trainer: Trainer = trainer(&gpu, model, 1e-2).with_grad_scaler(scaler);
    let (ids, targets) = (&row(0)[..8], &row(0)[1..9]);
    let stats = trainer.train_step(ids, targets, &params).expect("step");
    assert!(!stats.optimizer_step && stats.loss.is_finite(), "{stats:?}");
    let scaler = trainer.scaler.as_ref().expect("a scaler");
    assert_eq!((scaler.scale_factor(), scaler.reruns()), (1.0, 10));
    assert_eq!(scaler.skipped_steps(), 1);
    assert!(!gpu.engine.coop_matmul_active());
}

/// The checkpoint of an open window does not hold its rows. When that window overflows after a
/// restore, its step is skipped, and not run on the rows that the trainer had before.
#[test]
#[ignore = "needs a GPU"]
fn a_restored_window_that_overflows_does_not_run_on_other_rows() {
    let dir = TempDir::new("loss-scale-restore");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let named = model.named_lora_params();
    let (_, params) = sorted_lora_params(&model);
    let scaler = GradScaler::with_params(1e30, 2.0, 0.5, 2000);
    let mut trainer: Trainer = trainer(&gpu, model, 1e-2)
        .with_grad_accum_steps(2)
        .with_grad_scaler(scaler);
    let step = |trainer: &mut Trainer, i: usize| {
        let (ids, targets) = (&row(i)[..8], &row(i)[1..9]);
        trainer.train_step(ids, targets, &params).expect("step")
    };
    step(&mut trainer, 0);
    let saved = trainer.capture(&named).expect("capture");
    assert!(step(&mut trainer, 1).optimizer_step);
    // Half a window of another row, which the restore replaces.
    step(&mut trainer, 2);
    trainer
        .restore(&saved.trainer, &saved.gradients, &named)
        .expect("restore");
    assert!(!step(&mut trainer, 1).optimizer_step);
    let scaler = trainer.scaler.as_ref().expect("a scaler");
    assert_eq!((scaler.skipped_steps(), scaler.reruns()), (1, 0));
}
