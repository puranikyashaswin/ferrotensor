//! Multi-rank gradient averaging for Tier-2 training.
//!
//! Each process/rank:
//! 1. writes local gradients into a shared `sync_dir`
//! 2. rank 0 averages them and writes the result
//! 3. every rank loads the averaged gradients before `optimizer.step`
//!
//! This is slower than GPU collectives, but it is a working Python-free
//! multi-process path without pulling in MPI/NCCL.

use ferrotensor_backend::{UnifiedTensor, WgpuContext};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Settings for averaging gradients across processes through files in a
/// shared directory (a prototype for multi-process data parallelism).
#[derive(Clone, Debug)]
pub struct FileGradSyncConfig {
    /// Number of processes.
    pub world_size: usize,
    /// This process's index in `0..world_size`.
    pub rank: usize,
    /// Directory every rank can read and write. The trainer makes a new
    /// folder in it for every run and never deletes one.
    pub sync_dir: PathBuf,
    /// How long to wait for the other ranks before failing a step.
    pub max_wait: Duration,
}

impl FileGradSyncConfig {
    /// Validate `rank < world_size` and build a config (10-minute wait).
    pub fn new(
        world_size: usize,
        rank: usize,
        sync_dir: impl Into<PathBuf>,
    ) -> Result<Self, String> {
        if world_size == 0 {
            return Err("world_size must be >= 1".into());
        }
        if rank >= world_size {
            return Err(format!(
                "rank {rank} is out of range for world_size {world_size}"
            ));
        }
        Ok(Self {
            world_size,
            rank,
            sync_dir: sync_dir.into(),
            max_wait: Duration::from_secs(600),
        })
    }

    /// Override how long to wait for other ranks.
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.max_wait = max_wait;
        self
    }

    /// Whether this is rank 0 (which averages and writes results).
    pub fn is_root(&self) -> bool {
        self.rank == 0
    }

    /// Whether there is more than one process.
    pub fn enabled(&self) -> bool {
        self.world_size > 1
    }
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("grad"),
        std::process::id()
    ));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn wait_for_path(path: &Path, max_wait: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < max_wait {
        if path.exists() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    path.exists()
}

fn rank_grad_path(step_dir: &Path, rank: usize, param_idx: usize) -> PathBuf {
    step_dir.join(format!("rank{rank}_param{param_idx}.bin"))
}

fn avg_grad_path(step_dir: &Path, param_idx: usize) -> PathBuf {
    step_dir.join(format!("avg_param{param_idx}.bin"))
}

fn scale_path(step_dir: &Path, rank: usize) -> PathBuf {
    step_dir.join(format!("rank{rank}_scale.bin"))
}

fn sequences_path(step_dir: &Path, rank: usize) -> PathBuf {
    step_dir.join(format!("rank{rank}_sequences.bin"))
}

fn refusal_path(step_dir: &Path) -> PathBuf {
    step_dir.join(".scale_refusal")
}

fn step_dir(cfg: &FileGradSyncConfig, step: usize) -> PathBuf {
    cfg.sync_dir.join(format!("step_{step}"))
}

static RUN_TOKEN_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_run_token() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let count = RUN_TOKEN_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}-{}-{}", std::process::id(), nanos, count)
}

fn start_path(sync_dir: &Path, rank: usize) -> PathBuf {
    sync_dir.join(format!("start_rank{rank}"))
}

fn go_path(sync_dir: &Path, rank: usize) -> PathBuf {
    sync_dir.join(format!("go_rank{rank}"))
}

fn read_go_answer(path: &Path) -> Option<(String, String)> {
    let bytes = fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let mut lines = text.lines();
    let token = lines.next()?.to_string();
    let folder = lines.next()?.to_string();
    Some((token, folder))
}

fn run_dir_from_name(
    sync_dir: &Path,
    folder: &str,
    go: &Path,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if !folder.starts_with("run_") || folder.contains(std::path::is_separator) {
        return Err(format!("bad run folder name {folder:?} in {go:?}").into());
    }
    Ok(sync_dir.join(folder))
}

/// Agrees on a new folder inside `cfg.sync_dir` for this run and returns it.
/// A used folder holds ready files of an earlier run, so the ranks agree on
/// a new folder first. Rank 0 answers each `start_rank{r}` with `go_rank{r}`
/// holding that token and the folder name. It goes on answering until each
/// rank has written `joined_rank{r}` in the new folder, because a used
/// folder can hold the old `start_rank{r}` of an earlier run.
pub(crate) fn join_run_dir(
    cfg: &FileGradSyncConfig,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let sync_dir = &cfg.sync_dir;
    fs::create_dir_all(sync_dir)?;
    if cfg.is_root() {
        let token = new_run_token();
        let folder = format!("run_{token}");
        let run_dir = sync_dir.join(&folder);
        fs::create_dir_all(&run_dir)?;
        let mut answered: Vec<Option<Vec<u8>>> = vec![None; cfg.world_size];
        let start = Instant::now();
        loop {
            let mut missing: Option<PathBuf> = None;
            for (rank, answered) in answered.iter_mut().enumerate().skip(1) {
                let joined = run_dir.join(format!("joined_rank{rank}"));
                if joined.exists() {
                    continue;
                }
                if let Ok(content) = fs::read(start_path(sync_dir, rank)) {
                    if answered.as_deref() != Some(content.as_slice()) {
                        let answer = format!("{}\n{}\n", String::from_utf8_lossy(&content), folder);
                        atomic_write_bytes(&go_path(sync_dir, rank), answer.as_bytes())?;
                        *answered = Some(content);
                    }
                }
                if missing.is_none() {
                    missing = Some(joined);
                }
            }
            let Some(missing) = missing else {
                return Ok(run_dir);
            };
            if start.elapsed() >= cfg.max_wait {
                return Err(format!("timed out waiting for {missing:?}").into());
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    let token = new_run_token();
    atomic_write_bytes(&start_path(sync_dir, cfg.rank), token.as_bytes())?;
    let go = go_path(sync_dir, cfg.rank);
    let start = Instant::now();
    loop {
        if let Some((seen, folder)) = read_go_answer(&go) {
            if seen == token {
                let run_dir = run_dir_from_name(sync_dir, &folder, &go)?;
                let joined = run_dir.join(format!("joined_rank{}", cfg.rank));
                atomic_write_bytes(&joined, b"1")?;
                return Ok(run_dir);
            }
        }
        if start.elapsed() >= cfg.max_wait {
            return Err(format!("timed out waiting for {go:?}").into());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn write_scale(step_dir: &Path, rank: usize, scale: f32) -> std::io::Result<()> {
    atomic_write_bytes(&scale_path(step_dir, rank), &scale.to_ne_bytes())
}

fn read_scale(path: &Path) -> Result<f32, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let scale_bytes: [u8; 4] = bytes
        .as_slice()
        .try_into()
        .map_err(|_| format!("corrupt loss scale file {path:?}"))?;
    Ok(f32::from_ne_bytes(scale_bytes))
}

fn check_loss_scales(
    step_dir: &Path,
    world_size: usize,
    max_wait: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut first: Option<(usize, f32)> = None;
    for rank in 0..world_size {
        let path = scale_path(step_dir, rank);
        if !wait_for_path(&path, max_wait) {
            return Err(format!("timed out waiting for {path:?}").into());
        }
        let scale = read_scale(&path)?;
        if let Some((first_rank, first_scale)) = first {
            if first_scale.to_bits() != scale.to_bits() {
                let message = format!(
                    "loss scale mismatch: rank {first_rank} has {first_scale:?} and rank {rank} has {scale:?}; all ranks need the same loss scale"
                );
                atomic_write_bytes(&refusal_path(step_dir), message.as_bytes())?;
                return Err(message.into());
            }
        } else {
            first = Some((rank, scale));
        }
    }
    Ok(())
}

/// The sequences that `rank` has in the window of `step_dir`, once it has said so.
fn read_sequences(
    step_dir: &Path,
    rank: usize,
    max_wait: Duration,
) -> Result<u64, Box<dyn std::error::Error>> {
    let path = sequences_path(step_dir, rank);
    if !wait_for_path(&path, max_wait) {
        return Err(format!("timed out waiting for {path:?}").into());
    }
    let count: [u8; 8] = fs::read(&path)?
        .as_slice()
        .try_into()
        .map_err(|_| format!("corrupt sequence count file {path:?}"))?;
    Ok(u64::from_ne_bytes(count))
}

/// The folder of window `step`, with the number of sequences this rank has in it written there.
fn open_window(
    cfg: &FileGradSyncConfig,
    step: usize,
    sequences: usize,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let step_dir = step_dir(cfg, step);
    if cfg.is_root() {
        fs::create_dir_all(&step_dir)?;
        // Marker so other ranks know the step directory is ready.
        atomic_write_bytes(&step_dir.join(".ready"), b"1")?;
    }
    let ready = step_dir.join(".ready");
    if !wait_for_path(&ready, cfg.max_wait) {
        return Err(format!("timed out waiting for {ready:?}").into());
    }
    atomic_write_bytes(
        &sequences_path(&step_dir, cfg.rank),
        &(sequences as u64).to_ne_bytes(),
    )?;
    Ok(step_dir)
}

/// Whether another rank still has sequences for window `step`, asked by a rank that has none.
pub(crate) fn others_have_sequences(
    cfg: &FileGradSyncConfig,
    step: usize,
) -> Result<bool, Box<dyn std::error::Error>> {
    let step_dir = open_window(cfg, step, 0)?;
    for rank in 0..cfg.world_size {
        if read_sequences(&step_dir, rank, cfg.max_wait)? > 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn refusal_message(step_dir: &Path) -> Option<String> {
    fs::read(refusal_path(step_dir))
        .ok()
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

fn wait_for_avg_or_refusal(
    path: &Path,
    step_dir: &Path,
    max_wait: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    loop {
        if let Some(message) = refusal_message(step_dir) {
            return Err(message.into());
        }
        if path.exists() {
            return Ok(());
        }
        if start.elapsed() >= max_wait {
            return Err(format!("timed out waiting for {path:?}").into());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// Average `grads` across ranks with loss scale 1.0 and overwrite them in
/// place; the caller gives a folder that no earlier run has used.
pub fn average_grads_file_sync(
    grads: &mut [UnifiedTensor],
    ctx: &WgpuContext,
    cfg: &FileGradSyncConfig,
    step: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    average_grads_file_sync_scaled(grads, ctx, cfg, step, 1.0, (1, 1))
}

/// Average `grads` across ranks with `loss_scale` and overwrite them in place.
///
/// This rank has `sequences` of the `window` sequences that fill a window, each with a share of
/// `1 / window` in `grads`. The average is the mean over the sequences of all ranks, so that the
/// last window of a run, which the ranks fill unevenly, is not scaled down.
pub(crate) fn average_grads_file_sync_scaled(
    grads: &mut [UnifiedTensor],
    ctx: &WgpuContext,
    cfg: &FileGradSyncConfig,
    step: usize,
    loss_scale: f32,
    (sequences, window): (usize, usize),
) -> Result<(), Box<dyn std::error::Error>> {
    if !cfg.enabled() {
        return Ok(());
    }

    let step_dir = open_window(cfg, step, sequences)?;
    write_scale(&step_dir, cfg.rank, loss_scale)?;

    let grad_refs: Vec<&UnifiedTensor> = grads.iter().collect();
    let mut local_values = pollster::block_on(UnifiedTensor::read_many(ctx, &grad_refs))?;
    for (param_idx, values) in local_values.iter().enumerate() {
        atomic_write_bytes(
            &rank_grad_path(&step_dir, cfg.rank, param_idx),
            bytemuck::cast_slice(values),
        )?;
    }

    if cfg.is_root() {
        check_loss_scales(&step_dir, cfg.world_size, cfg.max_wait)?;
        let mut total = 0;
        for rank in 0..cfg.world_size {
            total += read_sequences(&step_dir, rank, cfg.max_wait)?;
        }
        // 1 / world_size when every rank has a full window.
        let scale = window as f32 / total.max(1) as f32;
        for (param_idx, grad) in grads.iter().enumerate() {
            let mut acc = std::mem::take(&mut local_values[param_idx]);
            for rank in 0..cfg.world_size {
                if rank == cfg.rank {
                    continue;
                }
                let path = rank_grad_path(&step_dir, rank, param_idx);
                if !wait_for_path(&path, cfg.max_wait) {
                    return Err(format!("timed out waiting for {path:?}").into());
                }
                let bytes = fs::read(&path)?;
                if !bytes.len().is_multiple_of(4) {
                    return Err(format!("corrupt gradient file {path:?}").into());
                }
                let count = bytes.len() / 4;
                if acc.len() != count {
                    return Err(format!(
                        "gradient length mismatch for param {param_idx}: expected {}, got {count}",
                        acc.len(),
                    )
                    .into());
                }
                if let Ok(values) = bytemuck::try_cast_slice::<u8, f32>(&bytes) {
                    for (dst, &src) in acc.iter_mut().zip(values.iter()) {
                        *dst += src;
                    }
                } else {
                    for (dst, chunk) in acc.iter_mut().zip(bytes.as_chunks::<4>().0) {
                        *dst += f32::from_ne_bytes(*chunk);
                    }
                }
            }
            for v in &mut acc {
                *v *= scale;
            }
            let avg_bytes: &[u8] = bytemuck::cast_slice(&acc);
            atomic_write_bytes(&avg_grad_path(&step_dir, param_idx), avg_bytes)?;
            grad.write_data(ctx, avg_bytes);
        }
        return Ok(());
    }

    for (param_idx, grad) in grads.iter().enumerate() {
        let path = avg_grad_path(&step_dir, param_idx);
        wait_for_avg_or_refusal(&path, &step_dir, cfg.max_wait)?;
        let bytes = fs::read(&path)?;
        grad.write_data(ctx, &bytes);
    }

    Ok(())
}

/// Average host-side parameter vectors (unit-testable without GPU).
pub fn average_host_grads(
    per_rank: &[Vec<Vec<f32>>],
) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    if per_rank.is_empty() {
        return Err("no ranks provided".into());
    }
    let world = per_rank.len();
    let param_count = per_rank[0].len();
    let mut out = Vec::with_capacity(param_count);
    for param_idx in 0..param_count {
        let expected = per_rank[0][param_idx].len();
        let mut acc = vec![0.0f32; expected];
        for rank_grads in per_rank {
            if rank_grads.len() != param_count {
                return Err("rank param count mismatch".into());
            }
            let values = &rank_grads[param_idx];
            if values.len() != expected {
                return Err("rank gradient length mismatch".into());
            }
            for (dst, src) in acc.iter_mut().zip(values.iter()) {
                *dst += *src;
            }
        }
        let scale = 1.0 / world as f32;
        for v in &mut acc {
            *v *= scale;
        }
        out.push(acc);
    }
    Ok(out)
}

/// Select sample indices owned by `rank` in a world of `world_size`.
pub fn shard_indices(len: usize, rank: usize, world_size: usize) -> Vec<usize> {
    if world_size <= 1 {
        return (0..len).collect();
    }
    (0..len).filter(|i| i % world_size == rank).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn config_rejects_invalid_rank() {
        assert!(FileGradSyncConfig::new(2, 2, "/tmp/x").is_err());
        assert!(FileGradSyncConfig::new(0, 0, "/tmp/x").is_err());
        assert!(FileGradSyncConfig::new(2, 1, "/tmp/x").is_ok());
    }

    #[test]
    fn host_grad_average_is_mean() {
        let ranks = vec![
            vec![vec![1.0, 3.0], vec![10.0]],
            vec![vec![5.0, 7.0], vec![30.0]],
        ];
        let avg = average_host_grads(&ranks).unwrap();
        assert_eq!(avg[0], vec![3.0, 5.0]);
        assert_eq!(avg[1], vec![20.0]);
    }

    #[test]
    fn shard_indices_partition_samples() {
        let all: Vec<_> = (0..8).collect();
        let r0 = shard_indices(8, 0, 2);
        let r1 = shard_indices(8, 1, 2);
        assert_eq!(r0, vec![0, 2, 4, 6]);
        assert_eq!(r1, vec![1, 3, 5, 7]);
        let mut merged = r0;
        merged.extend(r1);
        merged.sort_unstable();
        assert_eq!(merged, all);
    }

    #[test]
    fn wait_for_path_times_out() {
        let missing = std::env::temp_dir().join("ferrotensor_missing_marker_should_not_exist");
        let _ = fs::remove_file(&missing);
        assert!(!wait_for_path(&missing, Duration::from_millis(40)));
    }

    #[test]
    fn atomic_write_and_ready_marker_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_sync_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let marker = dir.join(".ready");
        atomic_write_bytes(&marker, b"1").unwrap();
        assert!(wait_for_path(&marker, Duration::from_millis(100)));
        assert_eq!(fs::read(&marker).unwrap(), b"1");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scale_mismatch_writes_a_refusal_that_a_waiting_rank_reads() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor_scale_refusal_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        write_scale(&dir, 0, 1.0).unwrap();
        write_scale(&dir, 1, 65536.0).unwrap();
        let max_wait = Duration::from_secs(10);
        let err = check_loss_scales(&dir, 2, max_wait)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("rank 0 has 1.0 and rank 1 has 65536.0"),
            "{err}"
        );
        assert!(err.contains("same loss scale"), "{err}");
        let start = Instant::now();
        let seen = wait_for_avg_or_refusal(&dir.join("avg_param0.bin"), &dir, max_wait)
            .unwrap_err()
            .to_string();
        assert_eq!(seen, err);
        assert!(start.elapsed() < Duration::from_secs(1));
        let _ = fs::remove_dir_all(&dir);
    }

    fn join_pair(dir: &Path, root_first: bool, delay: Duration) -> (PathBuf, PathBuf) {
        let max_wait = Duration::from_secs(4);
        let root_cfg = FileGradSyncConfig::new(2, 0, dir)
            .unwrap()
            .with_max_wait(max_wait);
        let worker_cfg = FileGradSyncConfig::new(2, 1, dir)
            .unwrap()
            .with_max_wait(max_wait);
        std::thread::scope(|s| {
            if root_first {
                let root = s.spawn(|| join_run_dir(&root_cfg).unwrap());
                std::thread::sleep(delay);
                let worker = s.spawn(|| join_run_dir(&worker_cfg).unwrap());
                (root.join().unwrap(), worker.join().unwrap())
            } else {
                let worker = s.spawn(|| join_run_dir(&worker_cfg).unwrap());
                std::thread::sleep(delay);
                let root = s.spawn(|| join_run_dir(&root_cfg).unwrap());
                (root.join().unwrap(), worker.join().unwrap())
            }
        })
    }

    #[test]
    fn both_ranks_join_the_same_new_folder() {
        let dir = std::env::temp_dir().join(format!("ferrotensor_join_new_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let (root, worker) = join_pair(&dir, true, Duration::from_millis(100));
        assert_eq!(root, worker);
        assert!(root.starts_with(&dir));
        assert!(root.is_dir());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn old_start_and_go_files_do_not_stop_a_new_run() {
        for (tag, root_first) in [("root_first", true), ("worker_first", false)] {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor_join_old_{tag}_{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            atomic_write_bytes(&start_path(&dir, 1), b"old-token").unwrap();
            atomic_write_bytes(&go_path(&dir, 1), b"old-token\nrun_old\n").unwrap();
            let (root, worker) = join_pair(&dir, root_first, Duration::from_millis(300));
            assert_eq!(root, worker);
            assert_ne!(root, dir.join("run_old"));
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rank_1_alone_times_out_on_an_old_go_file() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_join_alone_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        atomic_write_bytes(&go_path(&dir, 1), b"old-token\nrun_old\n").unwrap();
        let cfg = FileGradSyncConfig::new(2, 1, &dir)
            .unwrap()
            .with_max_wait(Duration::from_millis(200));
        let err = join_run_dir(&cfg).unwrap_err().to_string();
        assert!(err.contains(&format!("{:?}", go_path(&dir, 1))), "{err}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn file_grad_sync_averages_two_ranks_on_gpu() {
        let ctx = std::sync::Arc::new(pollster::block_on(WgpuContext::new()));
        let dir = std::env::temp_dir().join(format!("ferrotensor_gpu_sync_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let cfg0 = FileGradSyncConfig::new(2, 0, &dir)
            .unwrap()
            .with_max_wait(Duration::from_secs(10));
        let cfg1 = FileGradSyncConfig::new(2, 1, &dir)
            .unwrap()
            .with_max_wait(Duration::from_secs(10));
        let mut g0 = vec![
            UnifiedTensor::new(&ctx, &[1.0, 3.0, 5.0], &[3]),
            UnifiedTensor::new(&ctx, &[10.0, 20.0], &[2]),
        ];
        let mut g1 = vec![
            UnifiedTensor::new(&ctx, &[5.0, 7.0, 9.0], &[3]),
            UnifiedTensor::new(&ctx, &[30.0, 40.0], &[2]),
        ];
        std::thread::scope(|s| {
            let ctx0 = std::sync::Arc::clone(&ctx);
            let ctx1 = std::sync::Arc::clone(&ctx);
            let h0 = s.spawn(move || {
                average_grads_file_sync(&mut g0, &ctx0, &cfg0, 0).unwrap();
                g0
            });
            let h1 = s.spawn(move || {
                average_grads_file_sync(&mut g1, &ctx1, &cfg1, 0).unwrap();
                g1
            });
            let r0 = h0.join().unwrap();
            let r1 = h1.join().unwrap();
            assert_eq!(
                pollster::block_on(r0[0].to_vec(&ctx)).unwrap(),
                vec![3.0, 5.0, 7.0]
            );
            assert_eq!(
                pollster::block_on(r0[1].to_vec(&ctx)).unwrap(),
                vec![20.0, 30.0]
            );
            assert_eq!(
                pollster::block_on(r1[0].to_vec(&ctx)).unwrap(),
                vec![3.0, 5.0, 7.0]
            );
            assert_eq!(
                pollster::block_on(r1[1].to_vec(&ctx)).unwrap(),
                vec![20.0, 30.0]
            );
        });
        let _ = fs::remove_dir_all(&dir);
    }
}
