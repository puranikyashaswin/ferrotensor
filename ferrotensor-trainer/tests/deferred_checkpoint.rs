//! Snapshots that are started at one step and finished later, and the resume of
//! a run whose loss scaler skipped a step.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use common::*;
use ferrotensor_autograd::{
    AdamW, Muon, Optimizer, OptimizerCheckpoint, OptimizerTensorState, Tensor,
};
use ferrotensor_trainer::checkpoint::{
    apply_checkpoint, load_lora_checkpoint, HostTensors, LoraMetadata, TrainingCheckpoint,
    TrainingState,
};
use ferrotensor_trainer::scaler::GradScalerCheckpoint;
use ferrotensor_trainer::snapshot::{read_state, write_checkpoint, CheckpointTarget, Snapshot};
use ferrotensor_trainer::{Batch, GradScaler, Trainer};

/// Values by name, as bits.
type Bits = BTreeMap<String, Vec<u32>>;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn host_bits(tensors: &HostTensors) -> Bits {
    tensors
        .iter()
        .map(|(name, (_, values))| (name.clone(), bits(values)))
        .collect()
}

/// The moments of a snapshot's optimizer state.
fn moment_bits(snapshot: &Snapshot) -> Bits {
    let mut all = Bits::new();
    let mut add = |kind: &str, states: &HashMap<String, OptimizerTensorState>| {
        for (name, state) in states {
            all.insert(format!("{kind}/{name}"), bits(&state.data));
        }
    };
    match snapshot.optimizer.as_ref().expect("an optimizer state") {
        OptimizerCheckpoint::AdamW(adamw) => {
            add("m", &adamw.m_states);
            add("v", &adamw.v_states);
        }
        OptimizerCheckpoint::Muon(muon) => {
            add("m", &muon.adamw.m_states);
            add("v", &muon.adamw.v_states);
            add("b", &muon.buffers);
        }
    }
    all
}

/// The weights and the gradients as they are now, read tensor by tensor.
fn live_bits(gpu: &Gpu, named: &HashMap<String, Tensor>) -> (Bits, Bits) {
    let weights = named
        .iter()
        .map(|(name, p)| (name.clone(), bits(&host(gpu, p))))
        .collect();
    let gradients = named
        .iter()
        .filter_map(|(name, p)| {
            let grad = p.grad.borrow();
            let values = pollster::block_on(grad.as_ref()?.to_vec(&gpu.ctx)).expect("readback");
            Some((name.clone(), bits(&values)))
        })
        .collect();
    (weights, gradients)
}

/// A batch of one sequence of a cyclic pattern that starts at `k`.
fn batch(k: usize) -> Batch {
    let tokens: Vec<u32> = (0..17).map(|i| ((i * 7 + 3 + k) % VOCAB) as u32).collect();
    let input = vec![tokens[..16].to_vec()];
    let target = vec![tokens[1..].to_vec()];
    let ones = vec![vec![1u8; 16]];
    Batch {
        input_ids: input.clone(),
        target_ids: target.clone(),
        padded_input_ids: input,
        padded_target_ids: target,
        attention_mask: ones.clone(),
        loss_masks: ones,
        batch_size: 1,
        max_seq_len: 16,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_snapshot_finished_after_more_steps_holds_the_state_of_its_start() {
    let dir = TempDir::new("deferred-snapshot");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    // AdamW steps from one flat buffer, Muon tensor by tensor.
    for muon in [false, true] {
        let model = build_model(&gpu, dir.path());
        let named = model.named_lora_params();
        let (_, params) = sorted_lora_params(&model);
        let optimizer: Box<dyn Optimizer> = if muon {
            Box::new(Muon::new(gpu.engine.clone(), 5e-3, &named))
        } else {
            Box::new(AdamW::new(gpu.engine.clone(), 5e-3))
        };
        let mut trainer = Trainer::new(model, optimizer, gpu.ctx.clone(), gpu.engine.clone())
            .with_grad_accum_steps(2)
            .with_deferred_loss_readback();
        let train = |trainer: &mut Trainer, k: usize| {
            trainer.train_batch(&batch(k), &params).expect("train")
        };

        // One optimizer step, then half of the next window: there are moments,
        // gradients and a loss still on the GPU.
        for k in 0..3 {
            train(&mut trainer, k);
        }
        let (weights_then, gradients_then) = live_bits(&gpu, &named);
        let at_once = trainer.capture(&named).expect("capture");
        let pending = trainer.start_capture(&named, None).expect("start");
        let mut returned = Vec::new();
        for k in 3..8 {
            returned.extend(train(&mut trainer, k));
        }
        let later = pending.finish().expect("finish");

        assert!(!gradients_then.is_empty());
        assert_eq!(host_bits(&later.weights), weights_then, "muon: {muon}");
        assert_eq!(host_bits(&later.gradients), gradients_then, "muon: {muon}");
        assert!(!moment_bits(&at_once).is_empty());
        assert_eq!(moment_bits(&later), moment_bits(&at_once), "muon: {muon}");
        assert_eq!(later.trainer, at_once.trainer);
        // The first stats returned afterwards are the deferred sequence's.
        assert_eq!(later.trainer.deferred.len(), 1);
        assert_eq!(
            later.trainer.deferred[0].loss_bits,
            returned[0].loss.to_bits()
        );

        // The steps in between did change all of it.
        let now = trainer.capture(&named).expect("capture");
        assert_ne!(host_bits(&now.weights), weights_then);
        assert_ne!(moment_bits(&now), moment_bits(&at_once));
    }
}

/// Writes a checkpoint of `trainer` and returns its adapter and state file.
fn save(trainer: &Trainer, named: &HashMap<String, Tensor>, dir: &Path) -> (PathBuf, PathBuf) {
    let adapter = dir.join("a.safetensors");
    let state = dir.join("a.safetensors.state.json");
    let mut training_state = TrainingState::new(8);
    training_state.step = trainer.optimizer_steps();
    let target = CheckpointTarget {
        adapter: adapter.clone(),
        state: state.clone(),
        metadata: LoraMetadata {
            rank: 4,
            alpha: 8.0,
            target_modules: lora_config().target_modules,
            trained_modules: None,
            pissa_base: None,
            chat_template: None,
        },
        kept: None,
        training_state,
        keep_best: None,
        position: serde_json::Value::Null,
        progress: None,
    };
    let snapshot = trainer.capture(named).expect("capture");
    write_checkpoint(&snapshot, &target).expect("write");
    (adapter, state)
}

/// Half a window is trained with one loss scale, saved, and finished by a
/// trainer that starts with another one or with none, or had none before.
#[test]
#[ignore = "needs a GPU"]
fn a_resume_inside_a_window_keeps_to_the_scale_of_its_gradients() {
    let dir = TempDir::new("window-resume");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    // The f32 kernels give the same gradients with and without a scale.
    gpu.engine.disable_coop();
    let run = |scale: Option<f32>| {
        let model = build_model(&gpu, dir.path());
        let named = model.named_lora_params();
        let (_, params) = sorted_lora_params(&model);
        let mut trainer = trainer(&gpu, model, 5e-3)
            .with_grad_accum_steps(2)
            .with_clip_grad_norm(1e9);
        trainer.scaler = scale.map(|scale| GradScaler::with_params(scale, 2.0, 0.5, 2000));
        (trainer, named, params)
    };
    let end_of_window = |trainer: &mut Trainer, params: &[Tensor]| {
        let stats = trainer.train_batch(&batch(1), params).expect("train");
        let last = stats.last().expect("stats");
        assert!(last.optimizer_step, "the window did not end");
        last.grad_norm.expect("a norm")
    };
    for (saved, resumed, scale) in [
        (Some(1024.0), Some(65536.0), Some(1024.0)),
        (None, Some(65536.0), Some(65536.0)),
        (Some(1024.0), None, None),
    ] {
        let (mut a, named, params) = run(saved);
        a.train_batch(&batch(0), &params).expect("train");
        let (adapter, state) = save(&a, &named, dir.path());
        let want = end_of_window(&mut a, &params);

        let (mut b, named, params) = run(resumed);
        let adapter = load_lora_checkpoint(&adapter).expect("load the adapter");
        apply_checkpoint(&gpu.ctx, &adapter, &named).expect("apply");
        let state = read_state(&state).expect("read").expect("a saved run");
        b.restore(&state.trainer, &state.gradients, &named)
            .expect("restore");
        assert_eq!(b.scaler.as_ref().map(GradScaler::scale_factor), scale);
        let got = end_of_window(&mut b, &params);
        assert!(
            (got - want).abs() <= 1e-4 * want,
            "saved with {saved:?}, resumed with {resumed:?}: norm {got}, not {want}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_resume_after_a_skipped_step_gives_the_same_next_losses() {
    let dir = TempDir::new("skipped-resume");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    // A loss scale of 1e30 overflows the gradient norm, and one that cannot fall
    // skips the step.
    let run = |scale: f32| {
        let model = build_model(&gpu, dir.path());
        let named = model.named_lora_params();
        let (_, params) = sorted_lora_params(&model);
        let scaler = GradScaler::with_params(scale, 2.0, 0.5, 2000);
        let trainer = trainer(&gpu, model, 5e-3).with_grad_scaler(scaler);
        (trainer, named, params)
    };
    let step = |trainer: &mut Trainer, params: &[Tensor], k: usize| {
        let batch = batch(k);
        trainer
            .train_step(&batch.input_ids[0], &batch.target_ids[0], params)
            .expect("step")
    };

    let (mut a, named, params) = run(1024.0);
    for k in 0..2 {
        assert!(step(&mut a, &params, k).optimizer_step);
    }
    let scaler = a.scaler.as_mut().expect("a scaler");
    let overflowing = GradScalerCheckpoint {
        scale: 1e30,
        backoff_factor: 1.0,
        ..scaler.checkpoint()
    };
    scaler.load_checkpoint(&overflowing);
    assert!(!step(&mut a, &params, 2).optimizer_step, "no skip");
    let scaler = a.scaler.as_mut().expect("a scaler");
    let lower = GradScalerCheckpoint {
        scale: 1e4,
        backoff_factor: 0.5,
        ..scaler.checkpoint()
    };
    scaler.load_checkpoint(&lower);
    assert_eq!(a.optimizer_steps(), 2);

    // The checkpoint right after the skipped step.
    let (adapter, state) = save(&a, &named, dir.path());
    let a_losses: Vec<u32> = (3..8)
        .map(|k| step(&mut a, &params, k).loss.to_bits())
        .collect();

    // This run starts with a scale that would skip: the checkpoint's wins.
    let (mut b, named, params) = run(1e30);
    let restored = load_lora_checkpoint(&adapter).expect("load the adapter");
    apply_checkpoint(&gpu.ctx, &restored, &named).expect("apply");
    let saved = TrainingCheckpoint::load(&state).expect("load the state");
    let optimizer_state = saved.optimizer_state.as_ref().expect("optimizer state");
    let load = b
        .optimizer
        .load_state(&gpu.ctx, &named, optimizer_state)
        .expect("load the optimizer state");
    assert!(load.is_complete(), "{load:?}");
    let saved_scaler = saved.grad_scaler_state.as_ref().expect("scaler state");
    b.scaler
        .as_mut()
        .expect("a scaler")
        .load_checkpoint(saved_scaler);
    b.set_optimizer_steps(saved.training_state.step);
    let run_state = read_state(&state).expect("read").expect("a saved run");
    b.restore(&run_state.trainer, &run_state.gradients, &named)
        .expect("restore");
    let b_losses: Vec<u32> = (3..8)
        .map(|k| step(&mut b, &params, k).loss.to_bits())
        .collect();
    assert_eq!(b_losses, a_losses);
}
