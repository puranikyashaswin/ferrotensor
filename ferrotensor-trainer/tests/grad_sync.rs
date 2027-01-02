//! Averaging gradients between two ranks in processes through a shared folder:
//! a skipped window does not reuse its folder, a second run makes a new run
//! folder, and ranks with different loss scales return a clear error.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test grad_sync -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_trainer::distributed::FileGradSyncConfig;
use ferrotensor_trainer::GradScaler;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const MAX_WAIT: Duration = Duration::from_secs(20);
const WINDOWS: usize = 6;
const FIRST_RUN_WINDOWS: usize = 4;
const RESUME_STEPS: usize = 4;
const OVERFLOW_SCALE: f32 = 1.2e19;
const SCALE: f32 = 65536.0;
const RANK_DIR_ENV: &str = "FERROTENSOR_GRAD_SYNC_RANK_DIR";
const RANK_OPTS_ENV: &str = "FERROTENSOR_GRAD_SYNC_RANK_OPTS";
const RANK_START_ENV: &str = "FERROTENSOR_GRAD_SYNC_RANK_START";

static NEXT_START: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Serialize, Deserialize)]
struct WindowStats {
    optimizer_step: bool,
    // Only a skipped window has an infinite norm; no test reads it.
    // serde_json writes infinity as null, which reads back as None.
    grad_norm: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct RunResult {
    steps: Vec<WindowStats>,
    optimizer_steps: usize,
    weights: Vec<Vec<f32>>,
}

#[derive(Serialize, Deserialize)]
struct RunOptions {
    sync: Option<PathBuf>,
    rank: usize,
    world_size: usize,
    scale: Option<f32>,
    windows: usize,
    delay: Duration,
    optimizer_steps: usize,
    reversed: bool,
}

impl RunOptions {
    fn one_process(windows: usize) -> Self {
        Self {
            sync: None,
            rank: 0,
            world_size: 1,
            scale: None,
            windows,
            delay: Duration::ZERO,
            optimizer_steps: 0,
            reversed: false,
        }
    }
}

fn rank_here(dir: &Path, opts: RunOptions) -> Result<RunResult, String> {
    if !opts.delay.is_zero() {
        std::thread::sleep(opts.delay);
    }
    let gpu = gpu();
    gpu.engine.disable_coop();
    let model = build_model(&gpu, dir);
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 5e-3).with_clip_grad_norm(1.0);
    trainer.scaler = opts
        .scale
        .map(|s| GradScaler::with_params(s, 2.0, 0.5, 2000));
    trainer.set_optimizer_steps(opts.optimizer_steps);
    if let Some(sync) = opts.sync {
        trainer = trainer.with_file_grad_sync(
            FileGradSyncConfig::new(opts.world_size, opts.rank, sync)
                .expect("sync config")
                .with_max_wait(MAX_WAIT),
        );
    }
    let mut seq = pattern_sequence();
    if opts.reversed {
        seq.reverse();
    }
    let mut steps = Vec::new();
    for _ in 0..opts.windows {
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

fn result_path(dir: &Path, start: usize, rank: usize) -> PathBuf {
    dir.join(format!("rank-result-{start}-{rank}.json"))
}

fn run_rank(dir: &Path, opts: RunOptions) -> Result<RunResult, String> {
    let start = NEXT_START.fetch_add(1, Ordering::Relaxed);
    let rank = opts.rank;
    let opts = serde_json::to_string(&opts).expect("rank opts");
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--ignored",
            "--exact",
            "rank_process",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(RANK_DIR_ENV, dir)
        .env(RANK_OPTS_ENV, opts)
        .env(RANK_START_ENV, start.to_string())
        .output()
        .expect("spawn rank process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        panic!(
            "rank process failed with {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
    }
    let path = result_path(dir, start, rank);
    let bytes = std::fs::read(&path).unwrap_or_else(|error| {
        panic!(
            "rank process wrote no result at {}: {error}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            path.display()
        )
    });
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("rank result at {} is invalid: {error}", path.display()))
}

#[test]
#[ignore = "a rank of the other tests"]
fn rank_process() {
    let Some(dir) = std::env::var_os(RANK_DIR_ENV) else {
        return;
    };
    let dir = PathBuf::from(dir);
    let opts: RunOptions = serde_json::from_str(
        &std::env::var(RANK_OPTS_ENV).expect("rank opts environment variable"),
    )
    .expect("rank opts");
    let start = std::env::var(RANK_START_ENV)
        .expect("rank start environment variable")
        .parse::<usize>()
        .expect("rank start");
    let rank = opts.rank;
    let outcome = rank_here(&dir, opts);
    let bytes = serde_json::to_vec(&outcome).expect("rank result");
    std::fs::write(result_path(&dir, start, rank), bytes).expect("write rank result");
}

fn run_pair(dir: &Path, make: impl Fn(usize) -> RunOptions) -> Vec<RunResult> {
    let handles: Vec<_> = (0..2)
        .map(|rank| {
            let dir = dir.to_path_buf();
            let opts = make(rank);
            std::thread::spawn(move || run_rank(&dir, opts))
        })
        .collect();
    handles
        .into_iter()
        .map(|handle| handle.join().expect("rank thread").expect("rank run"))
        .collect()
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
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    let ranks = run_pair(dir.path(), |rank| RunOptions {
        sync: Some(sync.clone()),
        rank,
        world_size: 2,
        scale: Some(OVERFLOW_SCALE),
        windows: WINDOWS,
        delay: Duration::ZERO,
        optimizer_steps: 0,
        reversed: false,
    });
    // One process runs a window again where two skip it, so it has only those they take.
    let taken = ranks[0].steps.iter().filter(|s| s.optimizer_step).count();
    assert!(0 < taken && taken < WINDOWS, "{taken} windows were taken");
    let mut reference_opts = RunOptions::one_process(taken);
    reference_opts.scale = Some(OVERFLOW_SCALE);
    let reference = run_rank(dir.path(), reference_opts).expect("one process run");

    for (rank, mut run) in ranks.into_iter().enumerate() {
        run.steps.retain(|s| s.optimizer_step);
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
            std::thread::spawn(move || {
                run_rank(
                    &dir,
                    RunOptions {
                        sync: Some(sync),
                        rank,
                        world_size: 2,
                        scale: scales[rank],
                        windows: 4,
                        delay: Duration::ZERO,
                        optimizer_steps: 0,
                        reversed: false,
                    },
                )
            })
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

fn files_of(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(&next).expect("read sync dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                pending.push(path.clone());
            }
            files.push(path);
        }
    }
    files.sort();
    files
}

fn snapshot(dir: &Path, skip_rank1_handshake: bool) -> Vec<(PathBuf, Vec<u8>)> {
    files_of(dir)
        .into_iter()
        .filter(|path| {
            !(skip_rank1_handshake && (path.ends_with("start_rank1") || path.ends_with("go_rank1")))
        })
        .map(|path| {
            let bytes = if path.is_dir() {
                Vec::new()
            } else {
                std::fs::read(&path).expect("read first run file")
            };
            (path, bytes)
        })
        .collect()
}

fn assert_matches_reference(run: &RunResult, reference: &RunResult, label: &str) {
    assert_steps_match(&run.steps, &reference.steps, label);
    assert_eq!(
        run.optimizer_steps, reference.optimizer_steps,
        "{label}: optimizer step count"
    );
    assert_weights_close(&run.weights, &reference.weights, label);
}

fn pair_opts(sync: &Path, rank: usize, windows: usize) -> RunOptions {
    RunOptions {
        sync: Some(sync.to_path_buf()),
        rank,
        world_size: 2,
        scale: None,
        windows,
        delay: Duration::ZERO,
        optimizer_steps: 0,
        reversed: false,
    }
}

fn second_run_on_used_folder(root_delay: Duration, worker_delay: Duration) {
    let dir = TempDir::new("grad-sync-used");
    write_tiny_llama(dir.path());
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    run_pair(dir.path(), |rank| pair_opts(&sync, rank, FIRST_RUN_WINDOWS));
    let before = snapshot(&sync, true);
    assert!(
        before.iter().any(|(path, _)| path.ends_with("step_0")),
        "first run wrote no window"
    );

    let mut reference_opts = RunOptions::one_process(FIRST_RUN_WINDOWS);
    reference_opts.reversed = true;
    let reference = run_rank(dir.path(), reference_opts).expect("one process run");
    let delays = [root_delay, worker_delay];
    let start = Instant::now();
    let ranks = run_pair(dir.path(), |rank| RunOptions {
        delay: delays[rank],
        reversed: true,
        ..pair_opts(&sync, rank, FIRST_RUN_WINDOWS)
    });
    assert!(
        start.elapsed() < MAX_WAIT,
        "second run took {:?}",
        start.elapsed()
    );
    for (rank, run) in ranks.iter().enumerate() {
        assert_matches_reference(run, &reference, &format!("rank {rank}"));
    }
    for (path, bytes) in &before {
        assert!(path.exists(), "first run path {path:?} is gone");
        if !path.is_dir() && !path.ends_with("start_rank1") && !path.ends_with("go_rank1") {
            assert_eq!(
                &std::fs::read(path).expect("read first run file"),
                bytes,
                "first run file {path:?} changed"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn second_run_on_used_folder_matches_one_process_with_rank_0_first() {
    second_run_on_used_folder(Duration::ZERO, Duration::from_secs(1));
}

#[test]
#[ignore = "needs a GPU"]
fn second_run_on_used_folder_matches_one_process_with_rank_1_first() {
    second_run_on_used_folder(Duration::from_secs(1), Duration::ZERO);
}

#[test]
#[ignore = "needs a GPU"]
fn resumed_run_on_used_folder_matches_one_process() {
    let dir = TempDir::new("grad-sync-resume");
    write_tiny_llama(dir.path());
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    run_pair(dir.path(), |rank| pair_opts(&sync, rank, FIRST_RUN_WINDOWS));
    let mut reference_opts = RunOptions::one_process(RESUME_STEPS);
    reference_opts.optimizer_steps = RESUME_STEPS;
    reference_opts.reversed = true;
    let reference = run_rank(dir.path(), reference_opts).expect("one process run");
    let ranks = run_pair(dir.path(), |rank| RunOptions {
        optimizer_steps: RESUME_STEPS,
        reversed: true,
        ..pair_opts(&sync, rank, RESUME_STEPS)
    });
    for (rank, run) in ranks.iter().enumerate() {
        assert_matches_reference(run, &reference, &format!("rank {rank}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn run_after_scale_mismatch_in_same_folder_matches_one_process() {
    let dir = TempDir::new("grad-sync-after-scale");
    write_tiny_llama(dir.path());
    let sync = dir.path().join("sync");
    std::fs::create_dir_all(&sync).expect("sync dir");
    let scales = [Some(SCALE), None];
    let handles: Vec<_> = (0..2)
        .map(|rank| {
            let dir = dir.path().to_path_buf();
            let sync = sync.clone();
            std::thread::spawn(move || {
                run_rank(
                    &dir,
                    RunOptions {
                        scale: scales[rank],
                        ..pair_opts(&sync, rank, 4)
                    },
                )
            })
        })
        .collect();
    for handle in handles {
        let error = handle
            .join()
            .expect("rank thread")
            .expect_err("different loss scales should stop the run");
        assert!(error.contains("same loss scale"), "{error}");
    }
    let mut reference_opts = RunOptions::one_process(WINDOWS);
    reference_opts.reversed = true;
    let reference = run_rank(dir.path(), reference_opts).expect("one process run");
    let ranks = run_pair(dir.path(), |rank| RunOptions {
        reversed: true,
        ..pair_opts(&sync, rank, WINDOWS)
    });
    for (rank, run) in ranks.iter().enumerate() {
        assert_matches_reference(run, &reference, &format!("rank {rank}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn late_rank_1_on_clean_folder_matches_one_process() {
    let dir = TempDir::new("grad-sync-late");
    write_tiny_llama(dir.path());
    let reference =
        run_rank(dir.path(), RunOptions::one_process(WINDOWS)).expect("one process run");
    let sync = dir.path().join("sync");
    let start = Instant::now();
    let ranks = run_pair(dir.path(), |rank| RunOptions {
        delay: if rank == 1 {
            Duration::from_secs(1)
        } else {
            Duration::ZERO
        },
        ..pair_opts(&sync, rank, WINDOWS)
    });
    assert!(
        start.elapsed() < MAX_WAIT,
        "late rank run took {:?}",
        start.elapsed()
    );
    for (rank, run) in ranks.iter().enumerate() {
        assert_matches_reference(run, &reference, &format!("rank {rank}"));
    }
}
