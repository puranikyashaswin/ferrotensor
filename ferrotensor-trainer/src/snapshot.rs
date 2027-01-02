//! Checkpoints taken while training runs. [`Trainer::start_capture`] asks the
//! GPU for a copy of what the next micro-batch depends on,
//! [`PendingSnapshot::finish`] brings it to host memory and
//! [`write_checkpoint`] writes it, both normally on a [`CheckpointWriter`]
//! thread, and [`read_state`] with [`Trainer::restore`] brings it back.
//!
//! The state file `<adapter>.state.safetensors` holds all of it: the weights
//! (`w/`), the optimizer moments (`m/`, `v/`, `b/`, as
//! [`TrainingCheckpoint::save`] names them), the gradients of an open
//! accumulation window (`g/`) and, in its header, the rest. Its rename is the
//! commit. The adapter and `.state.json` files are written after it, and
//! [`finish_interrupted_save`] rewrites them from it when the process was
//! killed in between. The header records what the save found at those two
//! paths, so that files put there later are not taken for leftovers of a kill.

use std::collections::HashMap;
use std::error::Error;
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;

use ferrotensor_autograd::{OptimizerCheckpoint, PendingOptimizerState, Tensor};
use ferrotensor_backend::{
    DType, MemoryCategory, PendingReadbacks, ReadbackError, StagingPool, UnifiedTensor, WgpuContext,
};
use serde::{Deserialize, Serialize};

use crate::checkpoint::{
    f32_as_le_bytes, le_bytes_to_f32, light_state, moment_entries, moment_metadata, moments_path,
    not_f32, write_adapter, write_json, write_safetensors, HostTensors, KeepBestState, KeptBest,
    LoraMetadata, TrainingCheckpoint, TrainingState,
};
use crate::digest::Digest;
use crate::scaler::{GradScaler, GradScalerCheckpoint};
use crate::stall::StallCounts;
use crate::{mean_loss, DeferredStats, StepStats, TrainError, Trainer};

/// The key of the state file's header that holds [`Header`].
const HEADER_KEY: &str = "ferrotensor_snapshot";
/// The version of [`Header`] this build writes and reads.
const VERSION: u32 = 1;
/// The metadata key of the adapter file that holds the [`content_digest`] of
/// what it was saved with.
const DIGEST_KEY: &str = "ferrotensor_digest";

/// What the state file records besides its tensors.
#[derive(Serialize, Deserialize)]
struct Header {
    version: u32,
    /// Also written into `.state.json`, so a resume can tell whether the two
    /// are of one save.
    save_id: String,
    /// What this save found at the adapter and `.state.json` paths (see
    /// [`adapter_identity`] and [`record_identity`]). A resume completes the
    /// save only over these.
    replaced_adapter: Option<String>,
    replaced_state: Option<String>,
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
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TrainerState {
    /// Optimizer steps applied; the learning-rate schedule and the dropout
    /// seeds follow from it.
    pub optimizer_steps: usize,
    /// Sequences accumulated into the open window.
    pub step_in_accum: usize,
    /// Optimizer steps skipped in a row with a loss that is not finite.
    pub skipped_in_a_row: u32,
    /// The stall guard's counts.
    pub stall: StallCounts,
    /// Whether skipped steps turned the cooperative-matrix kernels off.
    pub coop_off: bool,
    /// Sequences trained and not yet returned, in order.
    pub deferred: Vec<SavedStats>,
    /// The loss scaler, whose scale the gradients of an open window carry;
    /// `None` when they carry none. The checkpoint record of a state file
    /// holds it, and [`read_state`] puts it back here.
    #[serde(skip)]
    pub grad_scaler: Option<GradScalerCheckpoint>,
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

/// A [`Snapshot`] that [`Trainer::start_capture`] has asked the GPU for.
#[must_use]
pub struct PendingSnapshot {
    ctx: Arc<WgpuContext>,
    /// Name and shape of each tensor of `copies`: the weights, then from
    /// `weights` on the gradients. The loss rows follow them.
    tensors: Vec<(String, Vec<usize>)>,
    weights: usize,
    copies: PendingReadbacks,
    optimizer: Option<PendingOptimizerState>,
    /// Without the deferred sequences, whose losses are in the loss rows.
    trainer: TrainerState,
    deferred: Vec<DeferredStats>,
}

impl PendingSnapshot {
    /// Waits for the copies and returns the state of the moment
    /// [`Trainer::start_capture`] was called, whatever was trained since. It
    /// can run on another thread while training goes on.
    ///
    /// # Errors
    /// A failed readback.
    pub fn finish(self) -> Result<Snapshot, TrainError> {
        let failed = |e: ReadbackError| {
            TrainError(format!("cannot read a checkpoint back from the GPU: {e}"))
        };
        // In the order `start_capture` asked for them: weights, gradients, losses.
        let mut values = self.copies.finish(&self.ctx).map_err(failed)?;
        let losses = values.split_off(self.tensors.len());
        let gradients = values.split_off(self.weights);
        let weights = values;
        let mut names = self.tensors;
        let gradient_names = names.split_off(self.weights);
        let host = |names: Vec<(String, Vec<usize>)>, values: Vec<Vec<f32>>| {
            names
                .into_iter()
                .zip(values)
                .map(|((name, shape), data)| (name, (shape, data)))
                .collect::<HostTensors>()
        };
        let optimizer = self
            .optimizer
            .map(|pending| pending.finish(&self.ctx))
            .transpose()
            .map_err(failed)?;
        let mut trainer = self.trainer;
        trainer.deferred = self
            .deferred
            .into_iter()
            .map(|DeferredStats { mut stats, rows }| {
                if let Some((index, rows)) = rows {
                    stats.loss = mean_loss(&losses[index][rows], stats.tokens);
                }
                SavedStats::from(stats)
            })
            .collect();
        Ok(Snapshot {
            weights: host(names, weights),
            gradients: host(gradient_names, gradients),
            optimizer,
            trainer,
        })
    }
}

impl Trainer {
    /// Copies the weights and gradients of `params`, the optimizer state and
    /// the trainer's own state to host memory, and waits until they are
    /// there: [`start_capture`](Self::start_capture) and
    /// [`PendingSnapshot::finish`] in one.
    ///
    /// # Errors
    /// A parameter that is not f32, or a failed readback.
    pub fn capture(&self, params: &HashMap<String, Tensor>) -> Result<Snapshot, TrainError> {
        self.start_capture(params, None)?.finish()
    }

    /// Asks the GPU to copy the weights and gradients of `params` and the
    /// optimizer state, and returns without waiting for it. Training can go
    /// on: what it changes afterwards is not in the snapshot. With `staging`,
    /// the buffers of the copies come from that pool and go back to it when
    /// the snapshot is finished, so the next capture need not make them.
    ///
    /// # Errors
    /// A parameter that is not f32.
    pub fn start_capture(
        &self,
        params: &HashMap<String, Tensor>,
        staging: Option<&StagingPool>,
    ) -> Result<PendingSnapshot, TrainError> {
        let f32_only = |name: &str, tensor: &UnifiedTensor| {
            if tensor.dtype != DType::FP32 {
                return Err(TrainError(not_f32(name, tensor.dtype)));
            }
            Ok(tensor.clone())
        };
        let mut tensors = Vec::with_capacity(params.len());
        let mut buffers = Vec::with_capacity(params.len());
        let mut gradients = Vec::new();
        for (name, p) in params {
            buffers.push(f32_only(name, &p.data)?);
            tensors.push((name.clone(), p.data.shape.clone()));
            if let Some(grad) = p.grad.borrow().as_ref() {
                gradients.push((name.clone(), f32_only(name, grad)?));
            }
        }
        let weights = tensors.len();
        for (name, grad) in gradients {
            tensors.push((name, grad.shape.clone()));
            buffers.push(grad);
        }
        let parts: Vec<(&UnifiedTensor, Range<usize>)> = buffers
            .iter()
            .chain(&self.pending_rows)
            .map(|t| (t, 0..(t.size_in_bytes() / 4) as usize))
            .collect();
        let copies = UnifiedTensor::start_readback_parts(&self.ctx, &parts, staging);
        let optimizer = self.optimizer.start_save_state(&self.ctx, params, staging);
        Ok(PendingSnapshot {
            ctx: self.ctx.clone(),
            tensors,
            weights,
            copies,
            optimizer,
            trainer: TrainerState {
                optimizer_steps: self.optimizer_step_count,
                step_in_accum: self.step_in_accum,
                skipped_in_a_row: self.skipped_in_a_row,
                stall: self.stall_guard.counts(),
                coop_off: self.coop_disabled,
                deferred: Vec::new(),
                grad_scaler: self.scaler.as_ref().map(GradScaler::checkpoint),
            },
            deferred: self.deferred.clone(),
        })
    }

    /// Puts back what [`capture`](Self::capture) saved in a run with the same
    /// settings. The weights and the optimizer state are loaded separately,
    /// before this.
    ///
    /// The saved loss scale replaces this trainer's. When only one of the two
    /// runs has a scaler, as on a card without the kernels that need it, the
    /// gradients of the open window are converted to this trainer's scale.
    /// Checkpoints of 0.7.6 and earlier hold no open window.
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
        if let (Some(scaler), Some(saved)) = (self.scaler.as_mut(), &state.grad_scaler) {
            scaler.load_checkpoint(saved);
        }
        let saved = state.grad_scaler.as_ref().filter(|saved| saved.enabled);
        let rescale = self.scaler.as_ref().map_or(1.0, GradScaler::scale_factor)
            / saved.map_or(1.0, |saved| saved.scale);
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
            let grad = UnifiedTensor::new(&self.ctx, values, shape);
            if rescale != 1.0 {
                self.engine.clip_grad_by_norm(&self.ctx, &grad, rescale);
            }
            *param.grad.borrow_mut() = Some(grad);
        }
        self.step_in_accum = state.step_in_accum;
        // The rows of the saved window are not in the checkpoint.
        self.kept.clear();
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
        self.losses_finite = self.deferred.iter().all(|d| d.stats.loss.is_finite());
        self.set_optimizer_steps(state.optimizer_steps);
        Ok(())
    }
}

/// Writes `snapshot` to the files of `target`. From the moment the state file
/// is renamed into place, a resume gets this checkpoint, also when the process
/// is killed before the files after it are written.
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
    let save_id = format!("{}-{}", since_1970.as_nanos(), std::process::id());
    let mut adapter = target.metadata.to_map();
    let digest = content_digest(&snapshot.weights, &adapter, target.kept);
    adapter.insert(DIGEST_KEY.to_string(), digest);
    let header = Header {
        version: VERSION,
        save_id,
        replaced_adapter: adapter_identity(&target.adapter)?,
        replaced_state: record_identity(&target.state)?,
        checkpoint: TrainingCheckpoint {
            training_state: target.training_state.clone(),
            optimizer_state: snapshot.optimizer.as_ref().map(light_state),
            grad_scaler_state: snapshot.trainer.grad_scaler.clone(),
            keep_best: target.keep_best,
        },
        trainer: snapshot.trainer.clone(),
        position: target.position.clone(),
        adapter,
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

/// The digest of what an adapter file is saved with: its header and tensors.
/// Unlike a save id it is the same for equal runs, so those write equal files.
fn content_digest(
    tensors: &HostTensors,
    metadata: &HashMap<String, String>,
    kept: Option<KeptBest>,
) -> String {
    let mut digest = Digest::default();
    let mut metadata: Vec<_> = metadata.iter().collect();
    metadata.sort_unstable();
    for (key, value) in metadata {
        digest.write_long(key.as_bytes());
        digest.write_long(value.as_bytes());
    }
    if let Some(kept) = kept {
        digest.write_u64(kept.step as u64);
        digest.write_u64(kept.eval_loss.to_bits().into());
    }
    let mut tensors: Vec<_> = tensors.iter().collect();
    tensors.sort_unstable_by_key(|(name, _)| *name);
    for (name, (shape, values)) in tensors {
        digest.write_long(name.as_bytes());
        digest.write_u64(shape.len() as u64);
        for &side in shape {
            digest.write_u64(side as u64);
        }
        digest.write_long(&f32_as_le_bytes(values));
    }
    format!("{:016x}", digest.finish())
}

/// How an adapter file that states its digest is recorded.
fn content_identity(digest: &str) -> String {
    format!("content:{digest}")
}

/// How a save that wrote `save_id` is recorded.
fn save_identity(save_id: &str) -> String {
    format!("save:{save_id}")
}

/// How a file that states neither is recorded: an older release wrote it, or
/// the start of a PiSSA run.
fn bytes_identity(bytes: &[u8]) -> String {
    let mut digest = Digest::default();
    digest.write(bytes);
    format!("bytes:{:016x}", digest.finish())
}

/// What the adapter file at `path` is: the digest its header states, else its
/// bytes, and `None` when there is no file. A stated digest is read from the
/// header alone, so that a save does not read the tensors it is about to
/// replace.
fn adapter_identity(path: &Path) -> std::io::Result<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let mut file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    if length >= 8 {
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if size <= length - 8 {
            let mut header = Vec::new();
            file.take(size).read_to_end(&mut header)?;
            if let Ok(header) = serde_json::from_slice::<serde_json::Value>(&header) {
                if let Some(digest) = header["__metadata__"][DIGEST_KEY].as_str() {
                    return Ok(Some(content_identity(digest)));
                }
            }
        }
    }
    Ok(Some(bytes_identity(&std::fs::read(path)?)))
}

/// What the `.state.json` file at `path` is, as [`adapter_identity`].
fn record_identity(path: &Path) -> std::io::Result<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(path)?;
    // A file that is not JSON was written by no save: its bytes identify it.
    if let Ok(record) = serde_json::from_slice::<serde_json::Value>(&bytes) {
        if let Some(id) = record["save_id"].as_str() {
            return Ok(Some(save_identity(id)));
        }
    }
    Ok(Some(bytes_identity(&bytes)))
}

/// What [`finish_interrupted_save`] found beside a state file.
#[derive(Debug, PartialEq, Eq)]
pub enum SaveState {
    /// The files are of one save, or no state file records one.
    Whole,
    /// A save was cut short; the adapter and `.state.json` were written from
    /// the state file.
    Completed,
    /// The adapter or `.state.json` is neither what the save of the state file
    /// replaced nor what it wrote. Nothing was changed. The text names them.
    Mismatched(String),
}

/// Completes a save that was killed after its state file was renamed into
/// place, by rewriting the adapter and `.state.json` from that file. Call it
/// before reading either. A file that the save did not leave there, or that it
/// did not replace, is never written over.
///
/// # Errors
/// A state file or `.state.json` that cannot be read, or a failed write.
pub fn finish_interrupted_save(adapter: &Path, state: &Path) -> Result<SaveState, String> {
    let run = || -> Result<SaveState, Box<dyn Error>> {
        let file = moments_path(state);
        if !file.is_file() {
            return Ok(SaveState::Whole);
        }
        let Some(StateFile {
            header, weights, ..
        }) = read_state_file(&file)?
        else {
            return Ok(SaveState::Whole);
        };
        let record = record_identity(state)?;
        if record == Some(save_identity(&header.save_id)) {
            return Ok(SaveState::Whole);
        }
        // A kill leaves each file as the save found it or as it wrote it.
        let found = adapter_identity(adapter)?;
        let written = header.adapter.get(DIGEST_KEY).map(|d| content_identity(d));
        let adapter_other = found != header.replaced_adapter && found != written;
        let state_other = record != header.replaced_state;
        let other: Vec<String> = [
            (adapter, adapter_other, found.is_none()),
            (state, state_other, record.is_none()),
        ]
        .into_iter()
        .filter(|(_, other, _)| *other)
        .map(|(path, _, missing)| {
            let note = if missing { " (missing)" } else { "" };
            format!("{}{note}", path.display())
        })
        .collect();
        if !other.is_empty() {
            return Ok(SaveState::Mismatched(format!(
                "{} holds the save of step {}, which does not match {}",
                file.display(),
                header.checkpoint.training_state.step,
                other.join(" and ")
            )));
        }
        write_adapter(
            adapter,
            &weights,
            Some(header.adapter.clone()),
            header.kept(),
        )?;
        write_state_json(state, &header)?;
        Ok(SaveState::Completed)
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
        let same_save = record_identity(state)? == Some(save_identity(&header.save_id));
        Ok(same_save.then_some(SavedRun {
            trainer: TrainerState {
                grad_scaler: header.checkpoint.grad_scaler_state,
                ..header.trainer
            },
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
                grad_scaler: Some(GradScaler::new().checkpoint()),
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
                chat_template: None,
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
        assert_eq!(finish(&target), SaveState::Whole);

        // The layout of 0.7.6: moments without a header, `.state.json` without
        // an id. It has no saved run, and nothing is rewritten.
        loaded.save(&target.state).unwrap();
        assert!(read_state(&target.state).unwrap().is_none());
        assert_eq!(finish(&target), SaveState::Whole);
        let again = TrainingCheckpoint::load(&target.state).unwrap();
        assert_eq!(json(&again.optimizer_state), json(&written.optimizer));
    }

    fn finish(target: &CheckpointTarget) -> SaveState {
        finish_interrupted_save(&target.adapter, &target.state).unwrap()
    }

    fn read(path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap()
    }

    /// The state file is renamed into place first. A kill after that rename
    /// leaves the adapter and `.state.json` of the save before, a kill after
    /// the adapter's rename leaves `.state.json` alone behind, and a kill of
    /// the first save of a run leaves neither file.
    #[test]
    fn a_save_cut_short_after_the_state_file_is_completed() {
        let dir = Dir::new("cut");
        let kept = KeptBest {
            step: 5,
            eval_loss: 0.25,
        };
        let old = target(&dir.0, 4, None);
        let new = target(&dir.0, 5, Some(kept));
        let next = snapshot(2.5, 5);
        let completed = || {
            assert!(
                read_state(&new.state).unwrap().is_none(),
                "the .state.json is of another save"
            );
            assert_eq!(finish(&new), SaveState::Completed);
            let adapter = load_lora_checkpoint(&new.adapter).unwrap();
            assert_eq!(adapter.tensors, next.weights);
            assert_eq!(read_kept_best(&new.adapter).unwrap(), Some(kept));
            let loaded = TrainingCheckpoint::load(&new.state).unwrap();
            assert_eq!(loaded.training_state.step, 5);
            assert_eq!(json(&loaded.optimizer_state), json(&next.optimizer));
            let run = read_state(&new.state).unwrap().expect("a saved run");
            assert_eq!(run.trainer, next.trainer);
            assert_eq!(finish(&new), SaveState::Whole, "once is enough");
        };
        for cut in [
            &[new.adapter.as_path(), new.state.as_path()][..],
            &[new.state.as_path()],
        ] {
            write_checkpoint(&snapshot(1.5, 4), &old).unwrap();
            let before: Vec<Vec<u8>> = cut.iter().map(|path| read(path)).collect();
            write_checkpoint(&next, &new).unwrap();
            for (path, bytes) in cut.iter().zip(before) {
                std::fs::write(path, bytes).unwrap();
            }
            completed();
        }

        for path in [&new.adapter, &new.state, &moments_path(&new.state)] {
            std::fs::remove_file(path).unwrap();
        }
        write_checkpoint(&next, &new).unwrap();
        std::fs::remove_file(&new.adapter).unwrap();
        std::fs::remove_file(&new.state).unwrap();
        completed();
    }

    /// Files of 0.7.6 have no save id and are told apart by their bytes: the
    /// save that was replacing them completes over them, and over no others.
    #[test]
    fn files_of_an_older_release_are_replaced_only_by_the_save_that_found_them() {
        let dir = Dir::new("older");
        let old = target(&dir.0, 4, None);
        let written = snapshot(1.5, 4);
        write_checkpoint(&written, &old).unwrap();
        // The layout of 0.7.6, with no id in any file.
        TrainingCheckpoint::load(&old.state)
            .unwrap()
            .save(&old.state)
            .unwrap();
        let metadata = Some(old.metadata.to_map());
        write_adapter(&old.adapter, &written.weights, metadata, None).unwrap();
        let before = [read(&old.adapter), read(&old.state)];

        let new = target(&dir.0, 5, None);
        let next = snapshot(2.5, 5);
        write_checkpoint(&next, &new).unwrap();
        std::fs::write(&new.adapter, &before[0]).unwrap();
        std::fs::write(&new.state, &before[1]).unwrap();
        assert_eq!(finish(&new), SaveState::Completed);
        assert_eq!(
            load_lora_checkpoint(&new.adapter).unwrap().tensors,
            next.weights
        );
        let loaded = TrainingCheckpoint::load(&new.state).unwrap();
        assert_eq!(loaded.training_state.step, 5);

        // A later step of another 0.7.6 run, put beside the next save.
        write_checkpoint(&snapshot(3.5, 6), &target(&dir.0, 6, None)).unwrap();
        let mut record: serde_json::Value = serde_json::from_slice(&before[1]).unwrap();
        record["training_state"]["step"] = 9.into();
        std::fs::write(&new.state, record.to_string()).unwrap();
        assert!(matches!(finish(&new), SaveState::Mismatched(_)));
        assert_eq!(read(&new.state), record.to_string().into_bytes());
        assert!(read_state(&new.state).unwrap().is_none());
    }

    /// Another run's adapter and `.state.json` put beside the state file of
    /// this run are not what that save replaced, so they stay; the same for a
    /// file that was removed.
    #[test]
    fn files_that_the_state_file_did_not_replace_are_left_alone() {
        let dir = Dir::new("foreign");
        let other = Dir::new("foreign-other");
        let ours = target(&dir.0, 5, None);
        let theirs = target(&other.0, 9, None);
        write_checkpoint(&snapshot(3.5, 9), &theirs).unwrap();
        let two_saves = || {
            write_checkpoint(&snapshot(1.5, 4), &target(&dir.0, 4, None)).unwrap();
            let before = [read(&ours.adapter), read(&ours.state)];
            write_checkpoint(&snapshot(2.5, 5), &ours).unwrap();
            before
        };
        let left_alone = |named: &str| {
            let files =
                || [&ours.adapter, &ours.state].map(|path| path.is_file().then(|| read(path)));
            let before = files();
            let found = format!(
                "{} holds the save of step 5, which does not match {named}",
                moments_path(&ours.state).display()
            );
            assert_eq!(finish(&ours), SaveState::Mismatched(found));
            assert_eq!(files(), before);
        };
        let (adapter, state) = (ours.adapter.display(), ours.state.display());

        two_saves();
        std::fs::copy(&theirs.adapter, &ours.adapter).unwrap();
        std::fs::copy(&theirs.state, &ours.state).unwrap();
        left_alone(&format!("{adapter} and {state}"));

        // A save that was cut short, and then another adapter put in its place.
        let before = two_saves();
        std::fs::write(&ours.state, &before[1]).unwrap();
        std::fs::copy(&theirs.adapter, &ours.adapter).unwrap();
        left_alone(&adapter.to_string());

        two_saves();
        std::fs::remove_file(&ours.state).unwrap();
        left_alone(&format!("{state} (missing)"));
    }

    /// Two runs that end alike can be told so by a checksum of their adapter.
    #[test]
    fn equal_saves_write_equal_adapters() {
        let dir = Dir::new("equal");
        let other = Dir::new("equal-other");
        let kept = KeptBest {
            step: 4,
            eval_loss: 0.5,
        };
        let one = target(&dir.0, 4, Some(kept));
        let two = target(&other.0, 4, Some(kept));
        write_checkpoint(&snapshot(1.5, 4), &one).unwrap();
        write_checkpoint(&snapshot(1.5, 4), &two).unwrap();
        assert_eq!(read(&one.adapter), read(&two.adapter));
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
        assert_eq!(finish(&target), SaveState::Whole);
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
