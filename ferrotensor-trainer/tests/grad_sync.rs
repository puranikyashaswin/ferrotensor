//! Averaging gradients between two ranks in threads through a shared folder:
//! a skipped window does not reuse its folder, and ranks with different loss
//! scales return a clear error.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test grad_sync -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_trainer::distributed::FileGradSyncConfig;
use ferrotensor_trainer::GradScaler;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const MAX_WAIT: Duration = Duration::from_secs(20);
const WINDOWS: usize = 6;
const OVERFLOW_SCALE: f32 = 1.2e19;
const SCALE: f32 = 65536.0;

#[derive(Debug)]
struct WindowStats {
    optimizer_step: bool,
    grad_norm: Option<f32>,
}

#[derive(Debug)]
struct RunResult {
    steps: Vec<WindowStats>,
    optimizer_steps: usize,
    weights: Vec<Vec<f32>>,
}

fn run_rank(
    dir: &Path,
    sync: Option<PathBuf>,
    rank: usize,
    world_size: usize,
    scale: Option<f32>,
    windows: usize,
) -> Result<RunResult, String> {
    let gpu = gpu();
    gpu.engine.disable_coop();
    let model = build_model(&gpu, dir);
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 5e-3).with_clip_grad_norm(1.0);
    trainer.scaler = scale.map(|s| GradScaler::with_params(s, 2.0, 0.5, 2000));
    if let Some(sync) = sync {
        trainer = trainer.with_file_grad_sync(
            FileGradSyncConfig::new(world_size, rank, sync)
                .expect("sync config")
                .with_max_wait(MAX_WAIT),
        );
    }
    let seq = pattern_sequence();
    let mut steps = Vec::new();
    for _ in 0..windows {
        let stats = trainer
            .train_step(&seq[..seq.len() - 1], &seq[1..], &params)
            .map_err(|e| e.to_string())?;
        steps.push(WindowStats {
            optimizer_step: stats.optimizer_step,
            grad_norm: stats.grad_norm,
        });
    }
    let weights = params.iter().map(|param| host(&gpu, param)).collect();
    Ok(RunResult {
        steps,
        optimizer_steps: trainer.optimizer_steps(),
        weights,
    })
}

fn relative_diff(a: f32, b: f32) -> f32 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-12)
}

fn assert_weights_close(got: &[Vec<f32>], want: &[Vec<f32>], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: parameter count");
    for (idx, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len(), "{label}: parameter {idx} length");
        for (value_idx, (a, b)) in g.iter().zip(w).enumerate() {
            let gap = relative_diff(*a, *b);
            assert!(
                gap <= 1e-5,
                "{label}: parameter {idx} value {value_idx}: {a} vs {b}, relative gap {gap}"
            );
        }
    }
}

fn assert_steps_match(got: &[WindowStats], want: &[WindowStats], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: window count");
    for (window, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            a.optimizer_step, b.optimizer_step,
            "{label}: window {window} optimizer step"
        );
        if b.optimizer_step {
            let got_norm = a.grad_norm.expect("stepped window has a norm");
            let want_norm = b.grad_norm.expect("reference stepped window has a norm");
            let gap = relative_diff(got_norm, want_norm);
            assert!(
                gap <= 1e-5,
                "{label}: window {window} grad norm {got_norm} vs {want_norm}, relative gap {gap}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn skipped_windows_use_new_folders_and_match_one_process() {
    let dir = TempDir::new("grad-sync-skip");
    write_tiny_llama(dir.path());
    let reference =
        run_rank(dir.path(), None, 0, 1, Some(OVERFLOW_SCALE), WINDOWS).expect("one process run");
    assert!(
        reference.steps.iter().any(|s| !s.optimizer_step),
        "no window was skipped"
    );
    assert!(
        reference.steps.iter().any(|s| s.optimizer_step),
        "no window was taken"
    );

    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    let handles: Vec<_> = (0..2)
        .map(|rank| {
            let dir = dir.path().to_path_buf();
            let sync = sync.clone();
            std::thread::spawn(move || {
                run_rank(&dir, Some(sync), rank, 2, Some(OVERFLOW_SCALE), WINDOWS)
            })
        })
        .collect();
    let ranks: Vec<RunResult> = handles
        .into_iter()
        .map(|handle| handle.join().expect("rank thread").expect("rank run"))
        .collect();

    for (rank, run) in ranks.iter().enumerate() {
        assert_steps_match(&run.steps, &reference.steps, &format!("rank {rank}"));
        assert_eq!(
            run.optimizer_steps, reference.optimizer_steps,
            "rank {rank}: optimizer step count"
        );
        assert_weights_close(&run.weights, &reference.weights, &format!("rank {rank}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn different_loss_scales_return_the_refusal_before_max_wait() {
    let dir = TempDir::new("grad-sync-scale");
    write_tiny_llama(dir.path());
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    let scales = [Some(SCALE), None];
    let start = Instant::now();
    let handles: Vec<_> = (0..2)
        .map(|rank| {
            let dir = dir.path().to_path_buf();
            let sync = sync.clone();
            std::thread::spawn(move || run_rank(&dir, Some(sync), rank, 2, scales[rank], 4))
        })
        .collect();
    let results: Vec<Result<RunResult, String>> = handles
        .into_iter()
        .map(|handle| handle.join().expect("rank thread"))
        .collect();
    let elapsed = start.elapsed();
    assert!(
        elapsed < MAX_WAIT / 2,
        "ranks returned after {elapsed:?}, max wait is {MAX_WAIT:?}"
    );

    let errors: Vec<String> = results
        .into_iter()
        .map(|result| result.expect_err("rank should fail on different loss scales"))
        .collect();
    assert_eq!(errors[0], errors[1]);
    for error in &errors {
        assert!(error.contains("rank 0 has 65536.0"), "{error}");
        assert!(error.contains("rank 1 has 1.0"), "{error}");
        assert!(error.contains("same loss scale"), "{error}");
    }
}
