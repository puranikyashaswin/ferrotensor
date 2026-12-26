//! Checkpoints taken while training runs. [`Trainer::capture`] copies what the
//! next micro-batch depends on to host memory, [`write_checkpoint`] writes it,
//! normally on a [`CheckpointWriter`] thread, and [`read_state`] with
//! [`Trainer::restore`] brings it back.
//!
//! The state file `<adapter>.state.safetensors` holds all of it: the weights
//! (`w/`), the optimizer moments (`m/`, `v/`, `b/`, as
//! [`TrainingCheckpoint::save`] names them), the gradients of an open
//! accumulation window (`g/`) and, in its header, the rest. Its rename is the
//! commit. The adapter and `.state.json` files are written after it, and
//! [`finish_interrupted_save`] rewrites them from it when the process was
//! killed in between.

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;

use ferrotensor_autograd::{OptimizerCheckpoint, Tensor};
use ferrotensor_backend::{DType, MemoryCategory, PendingReadback, UnifiedTensor};
use serde::{Deserialize, Serialize};

use crate::checkpoint::{
    le_bytes_to_f32, light_state, moment_entries, moment_metadata, moments_path, not_f32,
    write_adapter, write_json, write_safetensors, HostTensors, KeepBestState, KeptBest,
    LoraMetadata, TrainingCheckpoint, TrainingState,
};
use crate::scaler::GradScalerCheckpoint;
use crate::stall::StallCounts;
use crate::{mean_loss, DeferredStats, StepStats, TrainError, Trainer};

/// The key of the state file's header that holds [`Header`].
const HEADER_KEY: &str = "ferrotensor_snapshot";
/// The version of [`Header`] this build writes and reads.
const VERSION: u32 = 1;

/// What the state file records besides its tensors.
#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    /// Also written into `.state.json`, so a resume can tell whether the
    /// files are of one save.
    save_id: String,
    /// The `.state.json` record, without moment values.
    checkpoint: TrainingCheckpoint,
    trainer: TrainerState,
    /// The caller's place in its data.
    position: serde_json::Value,
    /// The header of the adapter file.
    adapter: HashMap<String, String>,
    /// The `--keep-best` step and loss bits of the adapter file.
    kept: Option<(usize, u32)>,
}

impl Header {
    fn kept(&self) -> Option<KeptBest> {
        self.kept.map(|(step, loss)| KeptBest {
            step,
            eval_loss: f32::from_bits(loss),
        })
    }
}

/// A [`StepStats`] that training has not returned yet, its floats as bits so
/// that JSON keeps them exactly, NaN included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedStats {
    /// [`StepStats::tokens`].
    pub tokens: usize,
    /// The bits of [`StepStats::loss`].
    pub loss_bits: u32,
    /// [`StepStats::optimizer_step`].
    pub optimizer_step: bool,
    /// The bits of [`StepStats::grad_norm`].
    pub grad_norm_bits: Option<u32>,
    /// The bits of [`StepStats::lr`].
    pub lr_bits: Option<u32>,
}

impl From<StepStats> for SavedStats {
    fn from(s: StepStats) -> Self {
        Self {
            tokens: s.tokens,
            loss_bits: s.loss.to_bits(),
            optimizer_step: s.optimizer_step,
            grad_norm_bits: s.grad_norm.map(f32::to_bits),
            lr_bits: s.lr.map(f32::to_bits),
        }
    }
}

impl From<SavedStats> for StepStats {
    fn from(s: SavedStats) -> Self {
        Self {
            tokens: s.tokens,
            loss: f32::from_bits(s.loss_bits),
            optimizer_step: s.optimizer_step,
            grad_norm: s.grad_norm_bits.map(f32::from_bits),
            lr: s.lr_bits.map(f32::from_bits),
        }
    }
}

/// What a [`Trainer`] carries from one micro-batch to the next, besides the
/// weights, the gradients and the optimizer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainerState {
    /// Optimizer steps applied; the learning-rate schedule and the dropout
    /// seeds follow from it.
    pub optimizer_steps: usize,
    /// Sequences accumulated into the open window.
    pub step_in_accum: usize,
    /// Optimizer steps skipped in a row for a non-finite gradient.
    pub skipped_in_a_row: u32,
    /// The stall guard's counts.
    pub stall: StallCounts,
    /// Whether skipped steps turned the cooperative-matrix kernels off.
    pub coop_off: bool,
    /// Sequences trained and not yet returned, in order.
    pub deferred: Vec<SavedStats>,
}

/// A run's state in host memory: one copy of the weights, the gradients and
/// the optimizer moments, all f32.
pub struct Snapshot {
    /// The trained tensors.
    pub weights: HostTensors,
    /// Their accumulated gradients; empty between accumulation windows.
    pub gradients: HostTensors,
    /// The optimizer state.
    pub optimizer: Option<OptimizerCheckpoint>,
    /// The loss scaler.
    pub grad_scaler: Option<GradScalerCheckpoint>,
    /// The trainer's own state.
    pub trainer: TrainerState,
}

/// The files of one checkpoint and what goes into them besides the snapshot.
pub struct CheckpointTarget {
    /// The adapter, or trained-weights, file.
    pub adapter: PathBuf,
    /// Its `.state.json` file.
    pub state: PathBuf,
    /// The header of the adapter file.
    pub metadata: LoraMetadata,
    /// The `--keep-best` step and loss the adapter file carries.
    pub kept: Option<KeptBest>,
    /// The progress record of the run at the snapshot.
    pub training_state: TrainingState,
    /// The `--keep-best` comparison state.
    pub keep_best: Option<KeepBestState>,
    /// The caller's place in its data, which [`read_state`] returns.
    pub position: serde_json::Value,
    /// Where the progress record goes too (`training_state.json`).
    pub progress: Option<PathBuf>,
}

/// What a resume needs from a state file besides what
/// [`TrainingCheckpoint::load`] reads.
pub struct SavedRun {
    /// The trainer's own state.
    pub trainer: TrainerState,
    /// The gradients of the open accumulation window.
    pub gradients: HostTensors,
    /// The caller's place in its data.
    pub position: serde_json::Value,
}

impl Trainer {
    /// Copies the weights and gradients of `params`, the optimizer state and
    /// the trainer's own state to host memory. The GPU is waited for once
    /// (twice with [`Muon`](ferrotensor_autograd::Muon), whose state is read
    /// in two parts).
    ///
    /// # Errors
    /// A parameter that is not f32, or a failed readback.
    pub fn capture(&self, params: &HashMap<String, Tensor>) -> Result<Snapshot, TrainError> {
        let start = |name: &str, tensor: &UnifiedTensor| {
            if tensor.dtype != DType::FP32 {
                return Err(TrainError(not_f32(name, tensor.dtype)));
            }
            Ok((tensor.shape.clone(), tensor.start_readback(&self.ctx)))
        };
        let mut weights = Vec::with_capacity(params.len());
        let mut gradients = Vec::new();
        for (name, p) in params {
            weights.push((name.clone(), start(name, &p.data)?));
            if let Some(grad) = p.grad.borrow().as_ref() {
                gradients.push((name.clone(), start(name, grad)?));
            }
        }
        let losses: Vec<PendingReadback> = self
            .pending_rows
            .iter()
            .map(|rows| rows.start_readback(&self.ctx))
            .collect();
        // The wait of a snapshot: every copy above is queued before this
        // read, so they are done when it returns.
        let optimizer = self.optimizer.save_state(&self.ctx, params);

        let finish = |readback: PendingReadback| {
            readback
                .finish(&self.ctx)
                .map_err(|e| TrainError(format!("cannot read a checkpoint back from the GPU: {e}")))
        };
        let host = |started: Vec<(String, (Vec<usize>, PendingReadback))>| {
            started
                .into_iter()
                .map(|(name, (shape, readback))| Ok((name, (shape, finish(readback)?))))
                .collect::<Result<HostTensors, TrainError>>()
        };
        let weights = host(weights)?;
        let gradients = host(gradients)?;
        let losses = losses
            .into_iter()
            .map(finish)
            .collect::<Result<Vec<_>, _>>()?;
        let deferred = self
            .deferred
            .iter()
            .map(|d| {
                let mut stats = d.stats;
                if let Some((index, rows)) = &d.rows {
                    stats.loss = mean_loss(&losses[*index][rows.clone()], stats.tokens);
                }
                SavedStats::from(stats)
            })
            .collect();
        Ok(Snapshot {
            weights,
            gradients,
            optimizer,
            grad_scaler: self.scaler.as_ref().map(crate::GradScaler::checkpoint),
            trainer: TrainerState {
                optimizer_steps: self.optimizer_step_count,
                step_in_accum: self.step_in_accum,
                skipped_in_a_row: self.skipped_in_a_row,
                stall: self.stall_guard.counts(),
                coop_off: self.coop_disabled,
                deferred,
            },
        })
    }

    /// Puts back what [`capture`](Self::capture) saved in a run with the same
    /// settings. The weights and the optimizer state are loaded separately,
    /// before this.
    ///
    /// # Errors
    /// A gradient that `params` has no parameter of that shape for, or a
    /// position past this trainer's accumulation window.
    pub fn restore(
        &mut self,
        state: &TrainerState,
        gradients: &HostTensors,
        params: &HashMap<String, Tensor>,
    ) -> Result<(), TrainError> {
        if state.step_in_accum >= self.grad_accum_steps {
            return Err(TrainError(format!(
                "the checkpoint is {} sequences into an accumulation window, and this run's \
                 windows have {}",
                state.step_in_accum, self.grad_accum_steps
            )));
        }
        for (name, (shape, values)) in gradients {
            let fits = |p: &&Tensor| {
                p.data.shape == *shape && values.len() == shape.iter().product::<usize>()
            };
            let param = params.get(name).filter(fits).ok_or_else(|| {
                TrainError(format!(
                    "the checkpoint has a gradient of {name} with shape {shape:?}, which this \
                     run does not train"
                ))
            })?;
            let _tag = self.ctx.memory().scope(MemoryCategory::Gradients);
            *param.grad.borrow_mut() = Some(UnifiedTensor::new(&self.ctx, values, shape));
        }
        self.step_in_accum = state.step_in_accum;
        self.skipped_in_a_row = state.skipped_in_a_row;
        self.stall_guard.restore(state.stall);
        if state.coop_off {
            self.engine.disable_coop();
            self.coop_disabled = true;
        }
        self.pending_rows.clear();
        self.deferred = state
            .deferred
            .iter()
            .map(|&stats| DeferredStats {
                stats: stats.into(),
                rows: None,
            })
            .collect();
        self.set_optimizer_steps(state.optimizer_steps);
        Ok(())
    }
}

/// Writes `snapshot` to the files of `target`. From the moment the state file
/// is renamed into place, a resume gets this checkpoint, whatever happens to
/// the files written after it.
///
/// # Errors
/// A file that cannot be written.
pub fn write_checkpoint(snapshot: &Snapshot, target: &CheckpointTarget) -> Result<(), String> {
    write_files(snapshot, target).map_err(|e| {
        format!(
            "cannot save the checkpoint {}: {e}",
            target.adapter.display()
        )
    })
}

fn write_files(snapshot: &Snapshot, target: &CheckpointTarget) -> Result<(), Box<dyn Error>> {
    let since_1970 = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
    let header = Header {
        version: VERSION,
        save_id: format!("{}-{}", since_1970.as_nanos(), std::process::id()),
        checkpoint: TrainingCheckpoint {
            training_state: target.training_state.clone(),
            optimizer_state: snapshot.optimizer.as_ref().map(light_state),
            grad_scaler_state: snapshot.grad_scaler.clone(),
            keep_best: target.keep_best,
        },
        trainer: snapshot.trainer.clone(),
        position: target.position.clone(),
        adapter: target.metadata.to_map(),
        kept: target.kept.map(|k| (k.step, k.eval_loss.to_bits())),
    };
    write_state_file(&moments_path(&target.state), &header, snapshot)?;
    write_adapter(
        &target.adapter,
        &snapshot.weights,
        Some(header.adapter.clone()),
        target.kept,
    )?;
    write_state_json(&target.state, &header)?;
    if let Some(progress) = &target.progress {
        target.training_state.save(progress)?;
    }
    Ok(())
}

fn write_state_file(
    path: &Path,
    header: &Header,
    snapshot: &Snapshot,
) -> Result<(), Box<dyn Error>> {
    let mut entries = Vec::new();
    for (prefix, tensors) in [("w/", &snapshot.weights), ("g/", &snapshot.gradients)] {
        for (name, (shape, values)) in tensors {
            entries.push((
                format!("{prefix}{name}"),
                shape.as_slice(),
                values.as_slice(),
            ));
        }
    }
    let mut metadata = HashMap::new();
    if let Some(optimizer) = &snapshot.optimizer {
        // The names and header keys that `TrainingCheckpoint::load` reads, so
        // an older release finds the moments where it expects them.
        let moments = moment_entries(optimizer);
        if !moments.is_empty() {
            metadata = moment_metadata(optimizer, header.checkpoint.training_state.step);
            entries.extend(moments);
        }
    }
    metadata.insert(HEADER_KEY.to_string(), serde_json::to_string(header)?);
    write_safetensors(path, entries, Some(metadata))
}

/// `.state.json`: the checkpoint record and the save it belongs to.
fn write_state_json(path: &Path, header: &Header) -> Result<(), Box<dyn Error>> {
    #[derive(Serialize)]
    struct Stamped<'a> {
        save_id: &'a str,
        #[serde(flatten)]
        checkpoint: &'a TrainingCheckpoint,
    }
    write_json(
        path,
        &Stamped {
            save_id: &header.save_id,
            checkpoint: &header.checkpoint,
        },
    )
}

/// What a state file holds besides the optimizer moments.
struct StateFile {
    header: Header,
    weights: HostTensors,
    gradients: HostTensors,
}

/// The state file at `path`, or `None` for a moments file without a header.
fn read_state_file(path: &Path) -> Result<Option<StateFile>, Box<dyn Error>> {
    let data = std::fs::read(path)?;
    let (_, metadata) = safetensors::tensor::SafeTensors::read_metadata(&data)?;
    let Some(json) = metadata.metadata().as_ref().and_then(|m| m.get(HEADER_KEY)) else {
        return Ok(None);
    };
    let header: Header = serde_json::from_str(json)?;
    if header.version > VERSION {
        return Err(format!(
            "it was written by a newer Ferrotensor (snapshot version {})",
            header.version
        )
        .into());
    }
    let mut weights = HostTensors::new();
    let mut gradients = HostTensors::new();
    for (name, view) in safetensors::tensor::SafeTensors::deserialize(&data)?.tensors() {
        let (into, name) = if let Some(name) = name.strip_prefix("w/") {
            (&mut weights, name)
        } else if let Some(name) = name.strip_prefix("g/") {
            (&mut gradients, name)
        } else {
            continue;
        };
        if view.dtype() != safetensors::Dtype::F32 {
            return Err(format!("{name} is stored as {:?}", view.dtype()).into());
        }
        into.insert(
            name.to_string(),
            (view.shape().to_vec(), le_bytes_to_f32(view.data())),
        );
    }
    Ok(Some(StateFile {
        header,
        weights,
        gradients,
    }))
}

/// The id and step of a `.state.json` file. A file written by an older release
/// has no id.
struct Stamp {
    save_id: Option<String>,
    step: u64,
}

/// The [`Stamp`] of the file at `path`, `None` when it does not exist.
fn read_stamp(path: &Path) -> Result<Option<Stamp>, Box<dyn Error>> {
    if !path.is_file() {
        return Ok(None);
    }
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(Some(Stamp {
        save_id: json["save_id"].as_str().map(str::to_string),
        step: json["training_state"]["step"].as_u64().unwrap_or(0),
    }))
}

/// Completes a save that was killed after its state file was renamed into
/// place, by rewriting the adapter and `.state.json` from that file. Call it
/// before reading either. Returns whether it had to.
///
/// # Errors
/// A state file or `.state.json` that cannot be read, or a failed write.
pub fn finish_interrupted_save(adapter: &Path, state: &Path) -> Result<bool, String> {
    let run = || -> Result<bool, Box<dyn Error>> {
        let file = moments_path(state);
        if !file.is_file() {
            return Ok(false);
        }
        let Some(StateFile {
            header, weights, ..
        }) = read_state_file(&file)?
        else {
            return Ok(false);
        };
        match read_stamp(state)? {
            Some(Stamp {
                save_id: Some(id), ..
            }) if id == header.save_id => return Ok(false),
            // Written by an older release from a later step than this state
            // file: a later save, not a half-finished one.
            Some(Stamp {
                save_id: None,
                step,
            }) if step > header.checkpoint.training_state.step as u64 => return Ok(false),
            _ => {}
        }
        write_adapter(
            adapter,
            &weights,
            Some(header.adapter.clone()),
            header.kept(),
        )?;
        write_state_json(state, &header)?;
        Ok(true)
    };
    run().map_err(|e| format!("cannot complete the save of {}: {e}", adapter.display()))
}

/// The run saved beside the checkpoint `state` (`<adapter>.state.json`), or
/// `None` when it was saved without one: by 0.7.6 and earlier, or by
/// [`TrainingCheckpoint::save`].
///
/// # Errors
/// A state file or `.state.json` that cannot be read.
pub fn read_state(state: &Path) -> Result<Option<SavedRun>, String> {
    let file = moments_path(state);
    let run = || -> Result<Option<SavedRun>, Box<dyn Error>> {
        if !file.is_file() {
            return Ok(None);
        }
        let Some(StateFile {
            header, gradients, ..
        }) = read_state_file(&file)?
        else {
            return Ok(None);
        };
        let same_save = matches!(
            read_stamp(state)?,
            Some(Stamp { save_id: Some(id), .. }) if id == header.save_id
        );
        Ok(same_save.then_some(SavedRun {
            trainer: header.trainer,
            gradients,
            position: header.position,
        }))
    };
    run().map_err(|e| format!("cannot read {}: {e}", file.display()))
}

/// Writes checkpoints on a background thread, one at a time.
#[derive(Default)]
pub struct CheckpointWriter {
    job: Option<JoinHandle<Result<(), String>>>,
}

impl CheckpointWriter {
    /// Starts `job` once the write in flight is done.
    ///
    /// # Errors
    /// The error of the write before, or a thread that cannot start.
    pub fn submit(
        &mut self,
        job: impl FnOnce() -> Result<(), String> + Send + 'static,
    ) -> Result<(), String> {
        self.wait()?;
        let handle = std::thread::Builder::new()
            .name("checkpoint-writer".to_string())
            .spawn(job)
            .map_err(|e| format!("cannot start the checkpoint writer: {e}"))?;
        self.job = Some(handle);
        Ok(())
    }

    /// The result of a write that has finished, without waiting for one.
    ///
    /// # Errors
    /// The error of that write.
    pub fn poll(&mut self) -> Result<(), String> {
        if self.job.as_ref().is_some_and(JoinHandle::is_finished) {
            self.wait()
        } else {
            Ok(())
        }
    }

    /// Waits for the write in flight.
    ///
    /// # Errors
    /// The error of that write.
    pub fn wait(&mut self) -> Result<(), String> {
        match self.job.take() {
            Some(job) => job
                .join()
                .unwrap_or_else(|_| Err("the checkpoint writer panicked".to_string())),
            None => Ok(()),
        }
    }
}

impl Drop for CheckpointWriter {
    /// Lets the write in flight finish before the process ends.
    fn drop(&mut self) {
        if let Err(e) = self.wait() {
            log::error!("{e}");
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use ferrotensor_autograd::{AdamWCheckpoint, OptimizerTensorState};

    use super::*;
    use crate::checkpoint::{load_lora_checkpoint, read_kept_best};

    /// A fresh directory, removed on drop.
    struct Dir(PathBuf);

    impl Dir {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-snapshot-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A state whose every value follows from `base`, at optimizer step `step`
    /// and three sequences into the next one.
    fn snapshot(base: f32, step: usize) -> Snapshot {
        let tensors = |offset: f32| {
            let values: Vec<f32> = (0..4).map(|i| base + offset + i as f32 * 0.125).collect();
            HostTensors::from([("layers.0.q.lora_a".to_string(), (vec![2, 2], values))])
        };
        let moments = |offset: f32| {
            tensors(offset)
                .into_iter()
                .map(|(name, (shape, data))| (name, OptimizerTensorState { shape, data }))
                .collect()
        };
        Snapshot {
            weights: tensors(0.0),
            gradients: tensors(10.0),
            optimizer: Some(OptimizerCheckpoint::AdamW(AdamWCheckpoint {
                lr: 1e-3,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                t: step as f32,
                m_states: moments(20.0),
                v_states: moments(30.0),
            })),
            grad_scaler: None,
            trainer: TrainerState {
                optimizer_steps: step,
                step_in_accum: 3,
                skipped_in_a_row: 1,
                stall: StallCounts::default(),
                coop_off: false,
                deferred: vec![SavedStats {
                    tokens: 5,
                    loss_bits: f32::NAN.to_bits(),
                    ..SavedStats::default()
                }],
            },
        }
    }

    /// The files `a.safetensors` of a run of 10 steps in `dir`, at `step`.
    fn target(dir: &Path, step: usize, kept: Option<KeptBest>) -> CheckpointTarget {
        let mut training_state = TrainingState::new(10);
        training_state.step = step;
        CheckpointTarget {
            adapter: dir.join("a.safetensors"),
            state: dir.join("a.safetensors.state.json"),
            metadata: LoraMetadata {
                rank: 2,
                alpha: 4.0,
                target_modules: vec!["q".to_string()],
                trained_modules: None,
                pissa_base: None,
            },
            kept,
            training_state,
            keep_best: None,
            position: serde_json::json!({ "batches": step }),
            progress: Some(dir.join("training_state.json")),
        }
    }

    fn json(value: &impl Serialize) -> serde_json::Value {
        serde_json::to_value(value).unwrap()
    }

    /// Every file of a checkpoint holds what was written, read by the loaders
    /// that older files use too.
    #[test]
    fn a_checkpoint_reads_back_as_it_was_written() {
        let dir = Dir::new("roundtrip");
        let written = snapshot(1.5, 4);
        let target = target(&dir.0, 4, None);
        write_checkpoint(&written, &target).unwrap();

        let adapter = load_lora_checkpoint(&target.adapter).unwrap();
        assert_eq!(adapter.tensors, written.weights);
        assert_eq!(adapter.metadata.as_ref(), Some(&target.metadata));
        let loaded = TrainingCheckpoint::load(&target.state).unwrap();
        assert_eq!(loaded.training_state.step, 4);
        assert_eq!(json(&loaded.optimizer_state), json(&written.optimizer));
        let run = read_state(&target.state).unwrap().expect("a saved run");
        assert_eq!(run.trainer, written.trainer);
        assert_eq!(run.gradients, written.gradients);
        assert_eq!(run.position, target.position);
        let progress = TrainingState::load(dir.0.join("training_state.json")).unwrap();
        assert_eq!(progress.step, 4);
        assert!(!finish_interrupted_save(&target.adapter, &target.state).unwrap());

        // The layout of 0.7.6: moments without a header, `.state.json` without
        // an id. It has no saved run, and nothing is rewritten.
        loaded.save(&target.state).unwrap();
        assert!(read_state(&target.state).unwrap().is_none());
        assert!(!finish_interrupted_save(&target.adapter, &target.state).unwrap());
        let again = TrainingCheckpoint::load(&target.state).unwrap();
        assert_eq!(json(&again.optimizer_state), json(&written.optimizer));
    }

    /// The state file is renamed into place first. A kill after that rename
    /// leaves the adapter and `.state.json` of the save before, or neither.
    #[test]
    fn a_save_cut_short_after_the_state_file_is_completed() {
        let dir = Dir::new("cut");
        let newer = Dir::new("cut-newer");
        let old = target(&dir.0, 4, None);
        write_checkpoint(&snapshot(1.5, 4), &old).unwrap();
        let next = snapshot(2.5, 5);
        let kept = KeptBest {
            step: 5,
            eval_loss: 0.25,
        };
        let new = target(&newer.0, 5, Some(kept));
        write_checkpoint(&next, &new).unwrap();
        std::fs::copy(moments_path(&new.state), moments_path(&old.state)).unwrap();

        assert!(
            read_state(&old.state).unwrap().is_none(),
            "the .state.json is of another save"
        );
        assert!(finish_interrupted_save(&old.adapter, &old.state).unwrap());
        let adapter = load_lora_checkpoint(&old.adapter).unwrap();
        assert_eq!(adapter.tensors, next.weights);
        assert_eq!(read_kept_best(&old.adapter).unwrap(), Some(kept));
        let loaded = TrainingCheckpoint::load(&old.state).unwrap();
        assert_eq!(loaded.training_state.step, 5);
        assert_eq!(json(&loaded.optimizer_state), json(&next.optimizer));
        let run = read_state(&old.state).unwrap().expect("a saved run");
        assert_eq!(run.trainer, next.trainer);
        assert!(
            !finish_interrupted_save(&old.adapter, &old.state).unwrap(),
            "once is enough"
        );

        // The first save of a run, cut at the same place.
        std::fs::remove_file(&old.adapter).unwrap();
        std::fs::remove_file(&old.state).unwrap();
        assert!(finish_interrupted_save(&old.adapter, &old.state).unwrap());
        assert_eq!(
            load_lora_checkpoint(&old.adapter).unwrap().tensors,
            next.weights
        );
    }

    /// A `.state.json` without an id was written by 0.7.6 or earlier: at a
    /// later step it is a save of its own and stays, at an earlier one the
    /// state file is newer.
    #[test]
    fn a_later_save_of_an_older_release_is_left_alone() {
        let dir = Dir::new("older");
        let target = target(&dir.0, 4, None);
        write_checkpoint(&snapshot(1.5, 4), &target).unwrap();
        let mut legacy: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&target.state).unwrap()).unwrap();
        assert!(legacy.as_object_mut().unwrap().remove("save_id").is_some());

        legacy["training_state"]["step"] = 6.into();
        std::fs::write(&target.state, legacy.to_string()).unwrap();
        assert!(!finish_interrupted_save(&target.adapter, &target.state).unwrap());
        assert!(read_state(&target.state).unwrap().is_none());

        legacy["training_state"]["step"] = 2.into();
        std::fs::write(&target.state, legacy.to_string()).unwrap();
        assert!(finish_interrupted_save(&target.adapter, &target.state).unwrap());
        let loaded = TrainingCheckpoint::load(&target.state).unwrap();
        assert_eq!(loaded.training_state.step, 4);
    }

    /// A kill during a write leaves a partial `.tmp` file beside the last
    /// checkpoint, which still loads; the next save writes over it.
    #[test]
    fn a_partial_temporary_file_changes_nothing() {
        let dir = Dir::new("partial");
        let target = target(&dir.0, 4, None);
        let written = snapshot(1.5, 4);
        write_checkpoint(&written, &target).unwrap();
        let tmp = [
            "a.safetensors.state.safetensors.tmp",
            "a.safetensors.tmp",
            "a.safetensors.state.json.tmp",
            "training_state.json.tmp",
        ];
        for name in tmp {
            std::fs::write(dir.0.join(name), b"half a file").unwrap();
        }
        assert!(!finish_interrupted_save(&target.adapter, &target.state).unwrap());
        assert_eq!(
            load_lora_checkpoint(&target.adapter).unwrap().tensors,
            written.weights
        );
        assert!(read_state(&target.state).unwrap().is_some());
        write_checkpoint(&snapshot(2.5, 5), &target).unwrap();
        for name in tmp {
            assert!(!dir.0.join(name).exists(), "{name} is a name the save uses");
        }
    }

    #[test]
    fn a_write_that_fails_names_the_checkpoint() {
        let dir = Dir::new("fails");
        let target = target(&dir.0.join("missing"), 1, None);
        let error = write_checkpoint(&snapshot(1.0, 1), &target).unwrap_err();
        let start = format!("cannot save the checkpoint {}: ", target.adapter.display());
        assert!(error.starts_with(&start), "{error}");
    }

    #[test]
    fn the_writer_runs_one_job_at_a_time_in_order() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut writer = CheckpointWriter::default();
        let first = Arc::clone(&order);
        writer
            .submit(move || {
                std::thread::sleep(Duration::from_millis(200));
                first.lock().unwrap().push(1);
                Ok(())
            })
            .unwrap();
        let second = Arc::clone(&order);
        writer
            .submit(move || {
                second.lock().unwrap().push(2);
                Ok(())
            })
            .unwrap();
        writer.wait().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    /// An error of the writer thread reaches the training loop: at the next
    /// request, at a poll or at a wait, once.
    #[test]
    fn a_failed_write_reaches_the_caller_once() {
        let mut writer = CheckpointWriter::default();
        let ran = Arc::new(AtomicBool::new(false));
        writer.submit(|| Err("disk full".to_string())).unwrap();
        let flag = Arc::clone(&ran);
        let next = writer.submit(move || {
            flag.store(true, Ordering::SeqCst);
            Ok(())
        });
        assert_eq!(next, Err("disk full".to_string()));
        assert!(!ran.load(Ordering::SeqCst), "the run ends on the error");

        writer
            .submit(|| {
                std::thread::sleep(Duration::from_millis(100));
                Err("again".to_string())
            })
            .unwrap();
        assert_eq!(writer.poll(), Ok(()), "still writing");
        std::thread::sleep(Duration::from_millis(400));
        assert_eq!(writer.poll(), Err("again".to_string()));
        assert_eq!(writer.wait(), Ok(()));
    }

    #[test]
    fn dropping_the_writer_finishes_the_write() {
        let done = Arc::new(AtomicBool::new(false));
        {
            let mut writer = CheckpointWriter::default();
            let flag = Arc::clone(&done);
            writer
                .submit(move || {
                    std::thread::sleep(Duration::from_millis(200));
                    flag.store(true, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
        }
        assert!(done.load(Ordering::SeqCst));
    }
}
