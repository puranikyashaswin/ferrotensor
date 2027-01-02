//! The last window of a run, which the data did not fill: `Trainer::flush`
//! takes its step with the mean of what it holds, in one process and in
//! several.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test last_window -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use common::*;
use ferrotensor_trainer::data::PreferencePair;
use ferrotensor_trainer::{
    DataLoader, FileGradSyncConfig, GradScaler, StepStats, TextDataset, Trainer,
};

const WINDOW: usize = 8;
/// The rank and the rows of a process that [`start_process`] starts.
const RANK_ENV: &str = "FERROTENSOR_LAST_WINDOW_RANK";
const RANK_DIR_ENV: &str = "FERROTENSOR_LAST_WINDOW_DIR";

/// Row `i`: 9 to 19 tokens that no other row has.
fn row(i: usize) -> Vec<u32> {
    (0..9 + (i * 5) % 11)
        .map(|k| ((i * 13 + k * (i + 3)) % VOCAB) as u32)
        .collect()
}

/// Gives `rows` to `trainer` in order, `batch_size` at a time.
fn train(
    trainer: &mut Trainer,
    params: &[ferrotensor_autograd::Tensor],
    rows: Range<usize>,
    batch_size: usize,
) -> Vec<StepStats> {
    DataLoader::new(
        TextDataset::from_sequences(rows.map(row).collect()),
        batch_size,
        false,
    )
    .flat_map(|batch| trainer.train_batch(&batch, params).expect("train"))
    .collect()
}

fn steps(stats: &[StepStats]) -> usize {
    stats.iter().filter(|s| s.optimizer_step).count()
}

fn assert_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        // A thousandth of a step: the two means add up in another order.
        assert!((a - b).abs() <= 1e-5, "{label}: value {i}: {a} vs {b}");
    }
}

fn assert_same_norm(got: &StepStats, want: &StepStats, label: &str) {
    let (got, want) = (got.grad_norm.expect("norm"), want.grad_norm.expect("norm"));
    assert!(
        (got - want).abs() <= 1e-5 * want,
        "{label}: {got} vs {want}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_flushed_window_steps_like_a_window_of_its_size() {
    let dir = TempDir::new("flush");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    for rest in 1..WINDOW {
        for batch_size in [8, 4, 2, 1] {
            // The ways a run sets its trainer up: losses read at the end of a
            // window, the fused update, a loss scale.
            let (deferred, fused) = (batch_size != 2, batch_size == 8);
            let scale = (batch_size == 4).then_some(1024.0);
            let label = format!("{rest} rows in batches of {batch_size}");
            let run = |flush: bool| {
                let model = build_model(&gpu, dir.path());
                let (_, params) = sorted_lora_params(&model);
                let mut trainer = trainer(&gpu, model, 1e-2)
                    .with_grad_accum_steps(WINDOW)
                    .with_fused_optim(fused);
                trainer.defer_loss_readback = deferred;
                trainer.scaler = scale.map(|s| GradScaler::with_params(s, 2.0, 0.5, 2000));
                let mut stats = train(&mut trainer, &params, 0..WINDOW, batch_size);
                assert_eq!(steps(&stats), 1, "{label}");
                if !flush {
                    trainer.grad_accum_steps = rest;
                }
                let more = train(&mut trainer, &params, WINDOW..WINDOW + rest, batch_size);
                assert_eq!(steps(&more), usize::from(!flush), "{label}");
                stats.extend(more);
                if flush {
                    stats.extend(trainer.flush(&params).expect("flush"));
                    assert!(trainer.flush(&params).expect("flush").is_empty());
                }
                assert_eq!((trainer.optimizer_steps(), trainer.step_in_accum), (2, 0));
                let weights: Vec<f32> = params.iter().flat_map(|p| host(&gpu, p)).collect();
                (stats, weights)
            };
            let ((got, got_weights), (want, want_weights)) = (run(true), run(false));
            let tokens = |stats: &[StepStats]| -> Vec<usize> {
                let some = stats.iter().map(|s| s.tokens).filter(|&t| t > 0);
                some.collect()
            };
            let every_row: Vec<usize> = (0..WINDOW + rest).map(|i| row(i).len() - 1).collect();
            assert_eq!(tokens(&got), every_row, "{label}");
            assert_eq!(tokens(&want), every_row, "{label}");
            let last = |stats: &[StepStats]| *stats.last().expect("stats");
            assert_same_norm(&last(&got), &last(&want), &label);
            assert_close(&got_weights, &want_weights, &label);
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_flushed_window_of_pairs_steps_like_a_window_of_its_size() {
    let dir = TempDir::new("flush-dpo");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let pairs: Vec<PreferencePair> = (0..7)
        .map(|i| {
            let (prompt, chosen, rejected) = (&row(i)[..5], &row(i + 7)[..6], &row(i + 14)[..4]);
            PreferencePair::from_tokens(prompt, chosen, rejected, 64).expect("both sides fit")
        })
        .collect();
    for rest in 1..4 {
        let run = |flush: bool| {
            let model = build_model(&gpu, dir.path());
            let (_, params) = sorted_lora_params(&model);
            let mut trainer = trainer(&gpu, model, 1e-2).with_grad_accum_steps(4);
            trainer.train_dpo(&pairs[..4], 0.1, &params).expect("train");
            if !flush {
                trainer.grad_accum_steps = rest;
            }
            let stats = trainer
                .train_dpo(&pairs[4..4 + rest], 0.1, &params)
                .expect("train");
            let mut norm = stats.last().expect("stats").grad_norm;
            if flush {
                assert_eq!(norm, None);
                let stats = trainer.flush(&params).expect("flush");
                assert_eq!((stats.len(), stats[0].tokens), (1, 0));
                norm = stats[0].grad_norm;
            }
            assert_eq!(trainer.optimizer_steps(), 2);
            let weights: Vec<f32> = params.iter().flat_map(|p| host(&gpu, p)).collect();
            (norm.expect("a step"), weights)
        };
        let ((got, got_weights), (want, want_weights)) = (run(true), run(false));
        let label = format!("{rest} pairs");
        assert!(
            (got - want).abs() <= 1e-5 * want,
            "{label}: {got} vs {want}"
        );
        assert_close(&got_weights, &want_weights, &label);
    }
}

/// The gradient norm of every step.
fn norms(stats: &[StepStats]) -> Vec<f32> {
    stats.iter().filter_map(|s| s.grad_norm).collect()
}

/// Process `rank` of two, with `rows` of its own, and a loss scale of 1e30
/// that overflows if `overflow`: its weights, the gradient norms of its steps,
/// and how often its scaler skipped a step and ran one again.
fn run_process(dir: &Path, rank: usize, rows: Range<usize>, overflow: bool) -> ProcessResult {
    let gpu = gpu();
    let model = build_model(&gpu, dir);
    let (_, params) = sorted_lora_params(&model);
    let sync = FileGradSyncConfig::new(2, rank, dir.join("sync"))
        .expect("sync config")
        .with_max_wait(Duration::from_secs(30));
    let mut trainer = trainer(&gpu, model, 1e-2)
        .with_grad_accum_steps(WINDOW)
        .with_file_grad_sync(sync);
    if overflow {
        trainer.scaler = Some(GradScaler::with_params(1e30, 2.0, 0.5, 2000));
    }
    let mut stats = train(&mut trainer, &params, rows, 4);
    loop {
        let rest = trainer.flush(&params).expect("flush");
        if rest.is_empty() {
            break;
        }
        stats.extend(rest);
    }
    let weights = params.iter().flat_map(|p| host(&gpu, p)).collect();
    let mut norms = norms(&stats);
    // JSON has no infinity.
    norms.retain(|norm| norm.is_finite());
    let scaler = trainer.scaler.as_ref();
    let counts = scaler.map_or((0, 0), |s| (s.skipped_steps(), s.reruns()));
    (weights, norms, counts)
}

type ProcessResult = (Vec<f32>, Vec<f32>, (u64, u64));

/// What both of two processes give, each with its `rows`.
fn run_processes(dir: &Path, rows: &[Range<usize>; 2], overflow: bool) -> [ProcessResult; 2] {
    let processes = [0, 1].map(|rank| start_process(dir, rank, &rows[rank], overflow));
    let ended = processes.map(|process| process.wait_with_output().expect("wait"));
    for out in &ended {
        let text = [&out.stdout[..], &out.stderr[..]].concat();
        let text = String::from_utf8_lossy(&text);
        assert!(out.status.success(), "{rows:?}: {text}");
    }
    [0, 1].map(|rank| {
        let result = std::fs::read(result_path(dir, rank)).expect("the result");
        serde_json::from_slice(&result).expect("JSON")
    })
}

/// What [`run_process`] gives, from a process of its own: software adapters
/// can crash when two threads of one program train at once.
fn start_process(dir: &Path, rank: usize, rows: &Range<usize>, overflow: bool) -> Child {
    Command::new(std::env::current_exe().expect("the test program"))
        .args(["--ignored", "--exact", "rank_process", "--test-threads=1"])
        .env(
            RANK_ENV,
            format!("{rank} {} {} {}", rows.start, rows.end, u8::from(overflow)),
        )
        .env(RANK_DIR_ENV, dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start a process")
}

fn result_path(dir: &Path, rank: usize) -> PathBuf {
    dir.join(format!("result-{rank}.json"))
}

#[test]
#[ignore = "one process of the test below"]
fn rank_process() {
    let Ok(rank) = std::env::var(RANK_ENV) else {
        return;
    };
    let rank: Vec<usize> = rank
        .split(' ')
        .map(|n| n.parse().expect("a number"))
        .collect();
    let dir = PathBuf::from(std::env::var_os(RANK_DIR_ENV).expect("the folder"));
    let result = run_process(&dir, rank[0], rank[1]..rank[2], rank[3] == 1);
    let result = serde_json::to_vec(&result).expect("JSON");
    std::fs::write(result_path(&dir, rank[0]), result).expect("write the result");
}

/// Two processes take the same steps whatever rows they have, each with the
/// mean over the rows of both, as one process with windows of those rows.
#[test]
#[ignore = "needs a GPU"]
fn two_processes_with_uneven_rows_close_their_last_windows_together() {
    // The rows of each process, and which of them are in every window.
    type Rows = [Range<usize>; 2];
    let cases: [(Rows, &[Rows]); 4] = [
        ([0..5, 5..8], &[[0..5, 5..8]]),
        ([5..8, 0..5], &[[5..8, 0..5]]),
        // The second process has no row left for the second window.
        ([0..11, 11..14], &[[0..8, 11..14], [8..11, 0..0]]),
        ([0..0, 0..3], &[[0..0, 0..3]]),
    ];
    for (rows, windows) in cases {
        let dir = TempDir::new("flush-two");
        write_tiny_llama(dir.path());
        let ranks = run_processes(dir.path(), &rows, false);

        let gpu = gpu();
        let model = build_model(&gpu, dir.path());
        let (_, params) = sorted_lora_params(&model);
        let mut one = trainer(&gpu, model, 1e-2);
        let mut stats = Vec::new();
        for window in windows {
            one.grad_accum_steps = window.iter().map(ExactSizeIterator::len).sum();
            for part in window {
                stats.extend(train(&mut one, &params, part.clone(), 4));
            }
        }
        assert_eq!(one.optimizer_steps(), windows.len());
        let want: Vec<f32> = params.iter().flat_map(|p| host(&gpu, p)).collect();
        let want_norms = norms(&stats);
        for (rank, (weights, norms, _)) in ranks.iter().enumerate() {
            let label = format!("{rows:?}, process {rank}");
            assert_eq!(norms.len(), windows.len(), "{label}");
            // AdamW hardly feels the scale of the gradient in one step.
            for (got, want) in norms.iter().zip(&want_norms) {
                assert!(
                    (got - want).abs() <= 1e-5 * want,
                    "{label}: {got} vs {want}"
                );
            }
            assert_close(weights, &want, &label);
        }
    }
}

/// Processes skip a step that overflows together, also one without a row.
#[test]
#[ignore = "needs a GPU"]
fn a_process_without_rows_skips_an_overflow_with_the_others() {
    let dir = TempDir::new("flush-overflow");
    write_tiny_llama(dir.path());
    let ranks = run_processes(dir.path(), &[0..0, 0..3], true);
    for (_, norms, counts) in &ranks {
        assert!(norms.is_empty(), "{norms:?}");
        assert_eq!(*counts, (1, 0));
    }
}
