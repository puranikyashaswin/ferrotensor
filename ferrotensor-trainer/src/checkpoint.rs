//! Saving and restoring LoRA adapters, trained base weights and training state.
//!
//! Adapters are written as safetensors (F32) with their LoRA settings in
//! the file's metadata, so `ferrotensor-cli generate --lora` can rebuild the same
//! adapter shapes. A run that trains base weights instead of adapters writes
//! those weights the same way, by their model names, and records which
//! modules were trained in [`LoraMetadata::trained_modules`].
//! [`TrainingCheckpoint`] holds the step counter, optimizer
//! moments and loss-scaler state for resuming: settings as JSON, the moments
//! as F32 safetensors next to it.

use ferrotensor_autograd::{
    AdamWCheckpoint, MuonCheckpoint, OptimizerCheckpoint, OptimizerTensorState, Tensor,
};
use ferrotensor_backend::{DType, WgpuContext};
use ferrotensor_graph::lfm::legacy_llama_name;
use ferrotensor_loader::{LoaderError, WeightsContext};
use safetensors::tensor::TensorInfo;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::scaler::GradScalerCheckpoint;

/// Little-endian byte view of `values`, borrowing without copying on
/// little-endian hosts.
pub(crate) fn f32_as_le_bytes(values: &[f32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(values))
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Cow::Owned(bytes)
    }
}

/// Decodes little-endian F32 bytes into `Vec<f32>`, using a direct slice copy
/// on aligned little-endian inputs.
pub(crate) fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    #[cfg(target_endian = "little")]
    if let Ok(slice) = bytemuck::try_cast_slice::<u8, f32>(bytes) {
        return slice.to_vec();
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Overwrite each tensor in `tensors` with the weight of the same name in
/// `weights_ctx`; names that are missing are logged and skipped.
pub fn load_weights(
    ctx: &Arc<WgpuContext>,
    weights_ctx: &WeightsContext,
    tensors: &HashMap<String, Tensor>,
) -> Result<(), LoaderError> {
    for (name, tensor) in tensors {
        if let Err(e) = weights_ctx.read_bytes(name, |data, _shape| {
            tensor.data.write_data(ctx, data);
        }) {
            log::warn!("Could not load weight {}: {:?}", name, e);
        }
    }
    Ok(())
}

/// Settings stored in the metadata of an adapter file, or of a file of
/// trained base weights.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraMetadata {
    /// Adapter rank (0 for trained base weights).
    pub rank: usize,
    /// Scale numerator (the update is scaled by `alpha / rank`).
    pub alpha: f32,
    /// Projection names that carry adapters.
    pub target_modules: Vec<String>,
    /// Which base weights the file holds, when it holds trained base weights
    /// (full or partial fine-tuning) instead of adapters: the
    /// `--train-modules` value (`all`, `attn`, `mlp`, ...). `None` for a LoRA
    /// adapter.
    pub trained_modules: Option<String>,
    /// The file of residual base weights a PiSSA adapter was trained on
    /// (`--lora-init pissa`), or `None` for any other adapter. The file holds
    /// the targeted weights with the initial low-rank part taken out, so the
    /// adapter only makes sense on those weights, not on the base model.
    ///
    /// The metadata of the file holds the bare file name; reading the adapter
    /// with [`load_lora_checkpoint`] joins it with the directory of the
    /// adapter, so a loaded value is a path that can be opened.
    pub pissa_base: Option<PathBuf>,
    /// Chat template used during training (`"chatml"`, `"llama3"`, `"zephyr"`,
    /// `"mistral"`, or `"none"` when trained without a chat template), or
    /// `None` for adapters saved before this field existed.
    pub chat_template: Option<String>,
}

impl LoraMetadata {
    /// Metadata of a file holding the base weights selected by
    /// `trained_modules`. Rank, alpha and targets are empty: the model that
    /// loads the file has no adapters.
    pub fn trained_weights(trained_modules: &str) -> Self {
        Self {
            rank: 0,
            alpha: 0.0,
            target_modules: Vec::new(),
            trained_modules: Some(trained_modules.to_string()),
            pissa_base: None,
            chat_template: None,
        }
    }

    pub(crate) fn to_map(&self) -> HashMap<String, String> {
        let format = match self.trained_modules {
            Some(_) => "ferrotensor-weights",
            None => "ferrotensor-lora",
        };
        let mut map = HashMap::from([
            ("format".to_string(), format.to_string()),
            ("rank".to_string(), self.rank.to_string()),
            ("alpha".to_string(), self.alpha.to_string()),
            ("target_modules".to_string(), self.target_modules.join(",")),
        ]);
        if let Some(modules) = &self.trained_modules {
            map.insert("trained_modules".to_string(), modules.clone());
        }
        if let Some(name) = self.pissa_base.as_deref().and_then(Path::file_name) {
            map.insert(
                "pissa_base".to_string(),
                name.to_string_lossy().into_owned(),
            );
        }
        if let Some(template) = self.chat_template.as_deref().filter(|s| !s.is_empty()) {
            map.insert("chat_template".to_string(), template.to_string());
        }
        map
    }

    fn from_map(map: &HashMap<String, String>) -> Option<Self> {
        Some(Self {
            rank: map.get("rank")?.parse().ok()?,
            alpha: map.get("alpha")?.parse().ok()?,
            target_modules: map
                .get("target_modules")?
                .split(',')
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
            trained_modules: map
                .get("trained_modules")
                .filter(|m| !m.is_empty())
                .cloned(),
            pissa_base: map
                .get("pissa_base")
                .filter(|m| !m.is_empty())
                .map(PathBuf::from),
            chat_template: map.get("chat_template").filter(|m| !m.is_empty()).cloned(),
        })
    }
}

/// Tensors and metadata read from an adapter file.
#[derive(Clone, Debug)]
pub struct LoraCheckpoint {
    /// Tensor name to `(shape, values)`.
    pub tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
    /// LoRA settings, when the file was written with them.
    pub metadata: Option<LoraMetadata>,
}

impl LoraCheckpoint {
    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the file held no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// The adapter that the tail of a FerroPack file holds, as the checkpoint a
/// `--lora` file would give; `None` when the tail holds none.
///
/// # Errors
///
/// A message when `lora.json` is not an object with a positive integer
/// `rank`, a finite number `alpha` and a list of strings `target_modules`,
/// or an adapter tensor cannot be read.
pub fn lora_checkpoint_from_pack(
    pack: &ferrotensor_loader::pack::PackFile,
) -> Result<Option<LoraCheckpoint>, String> {
    if !pack.has_lora() {
        return Ok(None);
    }
    let origin = pack.path().display();
    let bytes = pack
        .blob("lora.json")
        .map_err(|e| format!("{origin}: {e}"))?
        .ok_or_else(|| format!("{origin}: the tail holds adapter tensors but no lora.json"))?;
    let json: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("{origin}: lora.json: {e}"))?;
    let rank = json["rank"]
        .as_u64()
        .and_then(|r| usize::try_from(r).ok())
        .filter(|r| *r > 0)
        .ok_or_else(|| format!("{origin}: lora.json has no positive integer rank"))?;
    let alpha = json["alpha"]
        .as_f64()
        .filter(|a| a.is_finite())
        .ok_or_else(|| format!("{origin}: lora.json has no numeric alpha"))? as f32;
    let target_modules = json["target_modules"]
        .as_array()
        .and_then(|list| {
            list.iter()
                .map(|m| m.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| format!("{origin}: lora.json has no list of target_modules"))?;
    let tensors = pack
        .lora_tensors()
        .map_err(|e| format!("{origin}: {e}"))?
        .into_iter()
        .map(|(name, shape, values)| (name, (shape, values)))
        .collect();
    Ok(Some(LoraCheckpoint {
        tensors,
        metadata: Some(LoraMetadata {
            rank,
            alpha,
            target_modules,
            trained_modules: None,
            pissa_base: None,
            chat_template: json["chat_template"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_string),
        }),
    }))
}

/// Save LoRA adapter weights, or trained base weights, as F32 safetensors to
/// `path`, with `metadata` in the header. The file is written to a temporary
/// name and renamed, so a crash never leaves a truncated file behind.
///
/// Every tensor must be stored as f32 on the device; a tensor kept as f16
/// (frozen base weights are by default) is an error, not a garbled file.
pub async fn save_lora_checkpoint<P: AsRef<Path>>(
    ctx: &Arc<WgpuContext>,
    path: P,
    tensors: &HashMap<String, Tensor>,
    metadata: Option<&LoraMetadata>,
) -> Result<(), Box<dyn std::error::Error>> {
    save_lora_checkpoint_kept(ctx, path, tensors, metadata, None).await
}

/// The step and the held-out loss of the best evaluation of a `--keep-best`
/// run, stored in the metadata of the adapter file of that step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeptBest {
    /// The step whose adapter the file holds.
    pub step: usize,
    /// The held-out loss measured after that step.
    pub eval_loss: f32,
}

const KEPT_STEP_KEY: &str = "keep_best_step";
const KEPT_LOSS_KEY: &str = "keep_best_eval_loss";

/// [`save_lora_checkpoint`] that also writes `kept` into the metadata of the file, so that the
/// adapter says by itself which step it is.
// The loaders of adapters ignore these two keys.
pub async fn save_lora_checkpoint_kept<P: AsRef<Path>>(
    ctx: &Arc<WgpuContext>,
    path: P,
    tensors: &HashMap<String, Tensor>,
    metadata: Option<&LoraMetadata>,
    kept: Option<KeptBest>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut host = HostTensors::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        if tensor.data.dtype != DType::FP32 {
            return Err(not_f32(name, tensor.data.dtype).into());
        }
        let values = tensor.data.to_vec(ctx).await?;
        host.insert(name.clone(), (tensor.data.shape.clone(), values));
    }
    write_adapter(
        path.as_ref(),
        &host,
        metadata.map(LoraMetadata::to_map),
        kept,
    )
}

/// The refusal for a tensor that is not f32 on the device.
pub(crate) fn not_f32(name: &str, dtype: DType) -> String {
    format!("tensor {name} is stored as {dtype:?}; only f32 tensors can be saved")
}

/// Tensor name to `(shape, values)` in host memory.
pub type HostTensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Writes `tensors` from host memory as the adapter file at `path`, with the
/// header `metadata` and, for `--keep-best`, `kept`.
pub(crate) fn write_adapter(
    path: &Path,
    tensors: &HostTensors,
    mut metadata: Option<HashMap<String, String>>,
    kept: Option<KeptBest>,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(kept) = kept {
        let map = metadata.get_or_insert_with(HashMap::new);
        map.insert(KEPT_STEP_KEY.to_string(), kept.step.to_string());
        map.insert(KEPT_LOSS_KEY.to_string(), kept.eval_loss.to_string());
    }
    let entries = tensors
        .iter()
        .map(|(name, (shape, values))| (name.clone(), shape.as_slice(), values.as_slice()))
        .collect();
    write_safetensors(path, entries, metadata)
}

/// Writes F32 tensors and `metadata` as safetensors to `path`, atomically.
///
/// Equal tensors and metadata give equal bytes. The library's writer is not
/// used because it lists the header metadata in `HashMap` order, which changes
/// from one process to the next.
pub(crate) fn write_safetensors(
    path: &Path,
    entries: Vec<(String, &[usize], &[f32])>,
    metadata: Option<HashMap<String, String>>,
) -> Result<(), Box<dyn std::error::Error>> {
    #[derive(serde::Serialize)]
    struct Head<'a> {
        #[serde(rename = "__metadata__", skip_serializing_if = "Option::is_none")]
        metadata: Option<BTreeMap<&'a String, &'a String>>,
        #[serde(flatten)]
        tensors: BTreeMap<&'a str, TensorInfo>,
    }

    // By name, which is also the order of the data.
    let sorted: BTreeMap<&str, (&[usize], &[f32])> = entries
        .iter()
        .map(|(name, shape, values)| (name.as_str(), (*shape, *values)))
        .collect();
    let mut tensors = BTreeMap::new();
    let mut end = 0;
    for (&name, &(shape, values)) in &sorted {
        if shape.iter().product::<usize>() != values.len() {
            let count = values.len();
            return Err(format!("tensor {name} has {count} values for shape {shape:?}").into());
        }
        let start = end;
        end += size_of_val(values);
        let info = TensorInfo {
            dtype: safetensors::Dtype::F32,
            shape: shape.to_vec(),
            data_offsets: (start, end),
        };
        tensors.insert(name, info);
    }
    let metadata = metadata.as_ref().map(|map| map.iter().collect());
    let mut header = serde_json::to_vec(&Head { metadata, tensors })?;
    // The data starts on a multiple of 8, as the format asks.
    header.resize(header.len().next_multiple_of(8), b' ');
    write_atomically(path, &path.with_extension("safetensors.tmp"), |tmp| {
        let mut file = std::io::BufWriter::new(std::fs::File::create(tmp)?);
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for (_, values) in sorted.values() {
            file.write_all(&f32_as_le_bytes(values))?;
        }
        file.flush()?;
        Ok(())
    })
}

/// Replaces `path` with what `write` puts into `tmp`. The bytes are on disk
/// before the rename and the rename before the return, so a process that is
/// killed, or a machine that loses power, leaves the old file or the new one.
/// A write that fails removes `tmp`.
pub(crate) fn write_atomically(
    path: &Path,
    tmp: &Path,
    write: impl FnOnce(&Path) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let replace = || -> Result<(), Box<dyn std::error::Error>> {
        write(tmp)?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(tmp)?
            .sync_all()?;
        std::fs::rename(tmp, path)?;
        Ok(())
    };
    if let Err(e) = replace() {
        // Part of a file is of no use, and on a full disk it holds the room
        // the next save needs.
        match std::fs::remove_file(tmp) {
            Err(left) if left.kind() != std::io::ErrorKind::NotFound => {
                log::warn!("cannot remove {}: {left}", tmp.display());
            }
            _ => {}
        }
        return Err(e);
    }
    sync_directory_of(path);
    Ok(())
}

/// Puts the directory entry of a renamed file on disk. Some file systems
/// refuse to sync a directory; the file is complete either way, so that only
/// warns. Windows has no call for it.
fn sync_directory_of(path: &Path) {
    #[cfg(unix)]
    {
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        if let Err(e) = std::fs::File::open(parent).and_then(|d| d.sync_all()) {
            log::warn!("cannot sync the directory {}: {e}", parent.display());
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// The step and held-out loss that the adapter file at `path` carries from a
/// `--keep-best` run, or `None` when it does not exist or has neither key.
///
/// # Errors
/// A message when the file cannot be read, is not safetensors, or holds a
/// `keep_best_step` or `keep_best_eval_loss` that is not a valid number.
pub fn read_kept_best<P: AsRef<Path>>(path: P) -> Result<Option<KeptBest>, String> {
    let path = path.as_ref();
    let data = match std::fs::read(path) {
        Ok(data) => data,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read adapter file {}: {e}", path.display())),
    };
    let (_, header) = safetensors::tensor::SafeTensors::read_metadata(&data)
        .map_err(|e| format!("{} is not a safetensors file: {e}", path.display()))?;
    match header.metadata() {
        Some(map) => kept_from_map(map).map_err(|e| format!("{}: {e}", path.display())),
        None => Ok(None),
    }
}

// A run without `--keep-best` and an older build leave both keys out, which is
// no pair. A key that is there with a value that does not parse is damage to
// the file, and reading it as absent would let a resume start from a wrong
// best step, so it is an error that names the key and the value.
fn kept_from_map(map: &HashMap<String, String>) -> Result<Option<KeptBest>, String> {
    let (Some(step), Some(eval_loss)) = (map.get(KEPT_STEP_KEY), map.get(KEPT_LOSS_KEY)) else {
        // A half pair: the key that is there must still be well formed.
        if let Some(step) = map.get(KEPT_STEP_KEY) {
            parse_kept_step(step)?;
        }
        if let Some(loss) = map.get(KEPT_LOSS_KEY) {
            parse_kept_loss(loss)?;
        }
        return Ok(None);
    };
    Ok(Some(KeptBest {
        step: parse_kept_step(step)?,
        eval_loss: parse_kept_loss(eval_loss)?,
    }))
}

fn parse_kept_step(value: &str) -> Result<usize, String> {
    value.parse().map_err(|_| {
        format!("{KEPT_STEP_KEY} is {value:?}, which is not a step number (a whole number of 0 or more)")
    })
}

fn parse_kept_loss(value: &str) -> Result<f32, String> {
    match value.parse::<f32>() {
        Ok(loss) if loss.is_finite() => Ok(loss),
        _ => Err(format!(
            "{KEPT_LOSS_KEY} is {value:?}, which is not a finite number"
        )),
    }
}

/// Load LoRA adapter weights from a safetensors file (F32, F16 or BF16
/// tensors are accepted and returned as F32).
pub fn load_lora_checkpoint<P: AsRef<Path>>(
    path: P,
) -> Result<LoraCheckpoint, Box<dyn std::error::Error>> {
    let path = path.as_ref();
    let data = std::fs::read(path)
        .map_err(|e| format!("cannot read adapter file {}: {e}", path.display()))?;
    let (_, header) = safetensors::tensor::SafeTensors::read_metadata(&data)
        .map_err(|e| format!("{} is not a safetensors file: {e}", path.display()))?;
    let mut metadata = header.metadata().as_ref().and_then(LoraMetadata::from_map);
    if let Some(name) = metadata.as_mut().and_then(|m| m.pissa_base.as_mut()) {
        // The metadata holds a bare file name next to the adapter. A name
        // with a directory part would let an adapter file point anywhere.
        let bare = name.components().count() == 1
            && name
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)));
        if !bare {
            return Err(format!(
                "{}: pissa_base {} is not a bare file name next to the adapter",
                path.display(),
                name.display()
            )
            .into());
        }
        *name = path.with_file_name(&*name);
    }
    let tensors = safetensors::tensor::SafeTensors::deserialize(&data)?;

    let mut result = HashMap::new();
    for (name, view) in tensors.tensors() {
        let bytes = view.data();
        let values: Vec<f32> = match view.dtype() {
            safetensors::Dtype::F32 => le_bytes_to_f32(bytes),
            safetensors::Dtype::F16 => {
                let mut out = vec![0.0f32; bytes.len() / 2];
                crate::merge::Float::F16.decode(bytes, &mut out);
                out
            }
            safetensors::Dtype::BF16 => {
                let mut out = vec![0.0f32; bytes.len() / 2];
                crate::merge::Float::Bf16.decode(bytes, &mut out);
                out
            }
            other => return Err(format!("tensor {name} has unsupported dtype {other:?}").into()),
        };
        result.insert(name.to_string(), (view.shape().to_vec(), values));
    }

    Ok(LoraCheckpoint {
        tensors: result,
        metadata,
    })
}

/// Copy checkpoint values into the matching `tensors`.
///
/// Every tensor in `tensors` must be present in the checkpoint with the
/// same shape, and every tensor of the checkpoint must be used; otherwise
/// nothing is written and the error names the first problem (a different
/// rank or target set usually causes it). Every tensor must also be stored
/// as f32 on the device, since the checkpoint holds f32: a model built with
/// f16 base weights cannot take trained base weights, and the error says so.
/// Returns the number of tensors restored.
///
/// Adapters for Llama-style models written before Ferrotensor used Hugging
/// Face names for Llama blocks (`feed_forward.*`, `operator_norm`,
/// `ffn_norm`) load too: a name the checkpoint lacks is looked up under its
/// old form ([`legacy_llama_name`]).
pub fn apply_checkpoint(
    ctx: &Arc<WgpuContext>,
    checkpoint: &LoraCheckpoint,
    tensors: &HashMap<String, Tensor>,
) -> Result<usize, String> {
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let mut sources: Vec<(&String, String)> = Vec::with_capacity(names.len());
    for name in names {
        let tensor = &tensors[name];
        if tensor.data.dtype != DType::FP32 {
            return Err(format!(
                "tensor {name} is stored as {:?} in the model, but the checkpoint holds f32 values; build the model with f32 weights",
                tensor.data.dtype
            ));
        }
        let legacy = legacy_llama_name(name).filter(|old| checkpoint.tensors.contains_key(old));
        let key = match (checkpoint.tensors.contains_key(name), legacy) {
            (true, Some(old)) => {
                return Err(format!("checkpoint has both {name} and its old name {old}"))
            }
            (true, None) => name.clone(),
            (false, Some(old)) => old,
            (false, None) => return Err(format!("checkpoint has no tensor {name}")),
        };
        let (shape, _) = &checkpoint.tensors[&key];
        if *shape != tensor.data.shape {
            return Err(format!(
                "tensor {key}: checkpoint has shape {shape:?}, model expects {:?}",
                tensor.data.shape
            ));
        }
        sources.push((name, key));
    }
    let used: std::collections::HashSet<&str> = sources.iter().map(|(_, k)| k.as_str()).collect();
    let mut unused: Vec<&String> = checkpoint
        .tensors
        .keys()
        .filter(|k| !used.contains(k.as_str()))
        .collect();
    if !unused.is_empty() {
        unused.sort();
        return Err(format!(
            "checkpoint has {} tensor(s) the model does not have, e.g. {} (a different rank, LoRA targets or --train-modules?)",
            unused.len(),
            unused[0]
        ));
    }
    for (name, key) in &sources {
        let (_, values) = &checkpoint.tensors[key];
        let bytes = f32_as_le_bytes(values);
        tensors[*name].data.write_data(ctx, &bytes);
    }
    Ok(tensors.len())
}

/// Rename optimizer moments stored under old Llama-block names
/// ([`legacy_llama_name`]) to the names in `params`, so a run started before
/// the rename resumes with its moments. Returns how many were renamed.
pub fn upgrade_optimizer_names(
    state: &mut OptimizerCheckpoint,
    params: &HashMap<String, Tensor>,
) -> usize {
    let mut renamed = 0;
    for (_, states) in groups_mut(state) {
        for name in params.keys() {
            if states.contains_key(name) {
                continue;
            }
            let Some(old) = legacy_llama_name(name) else {
                continue;
            };
            if let Some(moment) = states.remove(&old) {
                states.insert(name.clone(), moment);
                renamed += 1;
            }
        }
    }
    renamed
}

/// Progress and settings of a training run (also read by `ferrotensor-monitor`
/// from `training_state.json`).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingState {
    /// Optimizer steps completed.
    pub step: usize,
    /// Planned optimizer steps.
    pub total_steps: usize,
    /// Lowest logged training loss so far.
    pub best_loss: Option<f32>,
    /// Peak learning rate.
    pub lr: f32,
    /// Epochs completed.
    pub epoch: usize,
    /// Sequences per batch.
    pub batch_size: usize,
    /// Batches per optimizer step.
    pub grad_accum_steps: usize,
    /// Maximum tokens per example.
    pub sequence_length: usize,
    /// Whether loss scaling was enabled.
    pub fp16: bool,
    /// What was trained (`lora`, `all`, `attn`, ...).
    pub train_modules: String,
    /// Objective (`sft` or `pretrain`).
    #[serde(default = "default_task")]
    pub task: String,
    /// Model directory.
    #[serde(default)]
    pub model_path: String,
    /// Training data file.
    #[serde(default)]
    pub dataset_path: String,
    /// Data-order seed of the run, so a resume replays the same order.
    #[serde(default)]
    pub seed: u64,
    /// The base weights the run stored at 4 bits; absent without
    /// `--q4-weights`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q4_weights: Option<Q4Record>,
    /// The LoRA+ ratio of the run (`--lora-plus-ratio`); 1 means none. A state
    /// written before the field existed reads as 1.
    #[serde(default = "default_lora_plus_ratio")]
    pub lora_plus_ratio: f32,
    /// The number format of the run's forward and backward matmuls: `f32`, or
    /// `f16-mixed` (f32 master weights, f16 weight copies). A state written
    /// before the field existed reads as `f32`.
    #[serde(default = "default_precision")]
    pub precision: String,
    /// Number of rows held out from `--data` via `--hold-out`; absent when none
    /// were held out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_out: Option<usize>,
    /// Digest of the held-out rows from `--hold-out`, so a resume can check
    /// that the same rows are held out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_out_digest: Option<u64>,
}

/// Which frozen base weights a run stored at 4 bits, so it can be repeated.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Q4Record {
    /// The `--q4-modules` keys.
    pub modules: Vec<String>,
    /// The `--q4-skip` keys.
    pub skip: Vec<String>,
    /// Weights per scale (`--q4-group`).
    pub group: usize,
    /// Number of weight tensors stored at 4 bits.
    pub tensors: usize,
}

fn default_task() -> String {
    "sft".to_string()
}

fn default_lora_plus_ratio() -> f32 {
    1.0
}

fn default_precision() -> String {
    "f32".to_string()
}

impl TrainingState {
    /// A fresh state for a run of `total_steps` steps.
    pub fn new(total_steps: usize) -> Self {
        Self {
            step: 0,
            total_steps,
            best_loss: None,
            lr: 0.0,
            epoch: 0,
            batch_size: 1,
            grad_accum_steps: 1,
            sequence_length: 128,
            fp16: false,
            train_modules: "lora".to_string(),
            task: "sft".to_string(),
            model_path: String::new(),
            dataset_path: String::new(),
            seed: 0,
            q4_weights: None,
            lora_plus_ratio: 1.0,
            precision: default_precision(),
            hold_out: None,
            hold_out_digest: None,
        }
    }

    /// Write as pretty JSON.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let json = serde_json::to_string_pretty(self)?;
        write_atomically(path, &path.with_extension("json.tmp"), |tmp| {
            Ok(std::fs::write(tmp, json)?)
        })
    }

    /// Read a state written by [`save`](Self::save).
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let json = std::fs::read_to_string(path)?;
        let state: Self = serde_json::from_str(&json)?;
        Ok(state)
    }

    /// Validate that a resume is compatible with the current run configuration.
    pub fn validate_resume(
        &self,
        train_modules: &str,
        task: &str,
        sequence_length: usize,
        model_path: &str,
    ) -> Result<(), String> {
        if !self.train_modules.is_empty() && self.train_modules != train_modules {
            return Err(format!(
                "checkpoint train_modules `{}` != requested `{}`",
                self.train_modules, train_modules
            ));
        }
        if !self.task.is_empty() && self.task != task {
            return Err(format!(
                "checkpoint task `{}` != requested `{}`",
                self.task, task
            ));
        }
        if self.sequence_length != 0 && self.sequence_length != sequence_length {
            return Err(format!(
                "checkpoint sequence_length `{}` != requested `{}`",
                self.sequence_length, sequence_length
            ));
        }
        if !self.model_path.is_empty() && self.model_path != model_path {
            return Err(format!(
                "checkpoint model_path `{}` != requested `{}`",
                self.model_path, model_path
            ));
        }
        Ok(())
    }
}

/// Everything besides the adapter weights needed to resume a run.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TrainingCheckpoint {
    /// Progress and settings.
    pub training_state: TrainingState,
    /// Optimizer moments keyed by parameter name.
    pub optimizer_state: Option<OptimizerCheckpoint>,
    /// Loss-scaler state, if a scaler was used.
    pub grad_scaler_state: Option<GradScalerCheckpoint>,
    /// The best held-out loss of a `--keep-best` run so far; absent in a
    /// checkpoint of a run without `--keep-best` and in one written by an
    /// older build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_best: Option<KeepBestState>,
}

/// What a `--keep-best` run has to know after a resume to keep comparing new
/// held-out losses with the best one of the whole run.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KeepBestState {
    /// The step with the lowest held-out loss; `None` before any evaluation
    /// gave a finite loss.
    pub best_step: Option<usize>,
    /// The held-out loss of that step.
    pub best_eval_loss: Option<f32>,
    /// Evaluations in a row since the best one, for `--patience`.
    pub evals_since_best: usize,
}

impl TrainingCheckpoint {
    /// Write the checkpoint to `path` as JSON, with the optimizer moments in
    /// a separate F32 safetensors file ([`moments_path`]). Each file goes
    /// through a temporary name, so a crash never leaves a truncated one.
    ///
    /// The moments file is written first and records the step; if a crash
    /// falls between the two writes, [`load`](Self::load) reports the
    /// mismatch instead of resuming with the wrong moments.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let path = path.as_ref();
        if let Some(state) = &self.optimizer_state {
            if tensor_count(state) > 0 {
                write_moments(&moments_path(path), state, self.training_state.step)?;
            }
        }
        write_json(path, &self.light())
    }

    /// This checkpoint with the shapes of the optimizer moments and none of
    /// their values, as the JSON file holds it.
    pub(crate) fn light(&self) -> Self {
        Self {
            training_state: self.training_state.clone(),
            optimizer_state: self.optimizer_state.as_ref().map(light_state),
            grad_scaler_state: self.grad_scaler_state.clone(),
            keep_best: self.keep_best,
        }
    }

    /// Read a checkpoint written by [`save`](Self::save). Checkpoints that
    /// keep the moments inline in the JSON (written by older versions) load too.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let path = path.as_ref();
        let json = std::fs::read_to_string(path)?;
        let mut state: Self = serde_json::from_str(&json)?;
        let step = state.training_state.step;
        if let Some(optimizer) = &mut state.optimizer_state {
            let missing = groups(optimizer)
                .into_iter()
                .flat_map(|(_, states)| states.values())
                .any(|t| t.data.is_empty() && t.shape.iter().product::<usize>() > 0);
            if missing {
                read_moments(&moments_path(path), optimizer, step)?;
            }
        }
        Ok(state)
    }
}

/// Writes `value` as pretty JSON to `path`, atomically.
pub(crate) fn write_json(
    path: &Path,
    value: &impl serde::Serialize,
) -> Result<(), Box<dyn std::error::Error>> {
    let json = serde_json::to_string_pretty(value)?;
    write_atomically(path, &path.with_extension("json.tmp"), |tmp| {
        Ok(std::fs::write(tmp, json)?)
    })
}

/// Where [`TrainingCheckpoint::save`] puts the optimizer moments for a
/// checkpoint at `path`: the same name with a `.safetensors` extension
/// (`x.state.json` -> `x.state.safetensors`).
pub fn moments_path(path: &Path) -> PathBuf {
    path.with_extension("safetensors")
}

/// What the moments file says it holds, by optimizer.
fn moments_format(state: &OptimizerCheckpoint) -> String {
    format!("ferrotensor-{}-moments", state.kind())
}

/// The tensor groups of an optimizer state with the prefix each group has in
/// the moments file: the two AdamW moments, and for Muon also its momentum
/// buffers.
fn groups(
    state: &OptimizerCheckpoint,
) -> Vec<(&'static str, &HashMap<String, OptimizerTensorState>)> {
    match state {
        OptimizerCheckpoint::AdamW(adam) => vec![("m/", &adam.m_states), ("v/", &adam.v_states)],
        OptimizerCheckpoint::Muon(muon) => vec![
            ("m/", &muon.adamw.m_states),
            ("v/", &muon.adamw.v_states),
            ("b/", &muon.buffers),
        ],
    }
}

/// [`groups`] with the tensors open to change.
fn groups_mut(
    state: &mut OptimizerCheckpoint,
) -> Vec<(&'static str, &mut HashMap<String, OptimizerTensorState>)> {
    match state {
        OptimizerCheckpoint::AdamW(adam) => {
            vec![("m/", &mut adam.m_states), ("v/", &mut adam.v_states)]
        }
        OptimizerCheckpoint::Muon(muon) => vec![
            ("m/", &mut muon.adamw.m_states),
            ("v/", &mut muon.adamw.v_states),
            ("b/", &mut muon.buffers),
        ],
    }
}

/// The step count of the AdamW part of a state, which the moments file
/// records to catch a file from another save.
fn adam_steps(state: &OptimizerCheckpoint) -> f32 {
    match state {
        OptimizerCheckpoint::AdamW(adam) => adam.t,
        OptimizerCheckpoint::Muon(muon) => muon.adamw.t,
    }
}

fn tensor_count(state: &OptimizerCheckpoint) -> usize {
    groups(state).iter().map(|(_, states)| states.len()).sum()
}

/// A copy of `state` that keeps every shape and no values, for the JSON file.
pub(crate) fn light_state(state: &OptimizerCheckpoint) -> OptimizerCheckpoint {
    fn light_adam(adam: &AdamWCheckpoint) -> AdamWCheckpoint {
        AdamWCheckpoint {
            lr: adam.lr,
            beta1: adam.beta1,
            beta2: adam.beta2,
            eps: adam.eps,
            weight_decay: adam.weight_decay,
            t: adam.t,
            m_states: shapes_only(&adam.m_states),
            v_states: shapes_only(&adam.v_states),
        }
    }
    match state {
        OptimizerCheckpoint::AdamW(adam) => OptimizerCheckpoint::AdamW(light_adam(adam)),
        OptimizerCheckpoint::Muon(muon) => OptimizerCheckpoint::Muon(MuonCheckpoint {
            momentum: muon.momentum,
            buffers: shapes_only(&muon.buffers),
            adamw: light_adam(&muon.adamw),
            base_lr: muon.base_lr,
        }),
    }
}

fn shapes_only(
    states: &HashMap<String, OptimizerTensorState>,
) -> HashMap<String, OptimizerTensorState> {
    states
        .iter()
        .map(|(name, t)| {
            let state = OptimizerTensorState {
                shape: t.shape.clone(),
                data: Vec::new(),
            };
            (name.clone(), state)
        })
        .collect()
}

fn write_moments(
    path: &Path,
    state: &OptimizerCheckpoint,
    step: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    write_safetensors(
        path,
        moment_entries(state),
        Some(moment_metadata(state, step)),
    )
}

/// The moments of `state` under their names in the moments file.
pub(crate) fn moment_entries(state: &OptimizerCheckpoint) -> Vec<(String, &[usize], &[f32])> {
    let mut entries = Vec::with_capacity(tensor_count(state));
    for (prefix, states) in groups(state) {
        for (name, t) in states {
            entries.push((
                format!("{prefix}{name}"),
                t.shape.as_slice(),
                t.data.as_slice(),
            ));
        }
    }
    entries
}

/// The header keys [`read_moments`] checks.
pub(crate) fn moment_metadata(state: &OptimizerCheckpoint, step: usize) -> HashMap<String, String> {
    HashMap::from([
        ("format".to_string(), moments_format(state)),
        ("step".to_string(), step.to_string()),
        ("t".to_string(), adam_steps(state).to_string()),
    ])
}

fn read_moments(
    path: &Path,
    state: &mut OptimizerCheckpoint,
    step: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)
        .map_err(|e| format!("cannot read optimizer moments {}: {e}", path.display()))?;
    let (_, header) = safetensors::tensor::SafeTensors::read_metadata(&data)?;
    let meta = header.metadata().clone().unwrap_or_default();
    if meta.get("format").map(String::as_str) != Some(moments_format(state).as_str()) {
        return Err(format!("{} is not an optimizer moments file", path.display()).into());
    }
    let saved_step: usize = meta
        .get("step")
        .and_then(|s| s.parse().ok())
        .unwrap_or(usize::MAX);
    let saved_t: f32 = meta
        .get("t")
        .and_then(|s| s.parse().ok())
        .unwrap_or(f32::NAN);
    if saved_step != step || saved_t != adam_steps(state) {
        return Err(format!(
            "optimizer moments in {} are from step {saved_step}, but the checkpoint is at step {step};              the run was probably interrupted while saving",
            path.display()
        )
        .into());
    }
    let tensors = safetensors::tensor::SafeTensors::deserialize(&data)?;
    for (prefix, states) in groups_mut(state) {
        for (name, t) in states.iter_mut() {
            let key = format!("{prefix}{name}");
            let view = tensors
                .tensor(&key)
                .map_err(|_| format!("{} has no tensor {key}", path.display()))?;
            if view.dtype() != safetensors::Dtype::F32 || view.shape() != t.shape.as_slice() {
                return Err(format!(
                    "{key} in {} has shape {:?}, expected {:?}",
                    path.display(),
                    view.shape(),
                    t.shape
                )
                .into());
            }
            t.data = le_bytes_to_f32(view.data());
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::{
        load_lora_checkpoint, moments_path, read_kept_best, write_atomically, write_safetensors,
        KeepBestState, KeptBest, LoraMetadata, Q4Record, TrainingCheckpoint, TrainingState,
        KEPT_LOSS_KEY, KEPT_STEP_KEY,
    };
    use crate::scaler::GradScalerCheckpoint;
    use ferrotensor_autograd::{
        AdamWCheckpoint, MuonCheckpoint, OptimizerCheckpoint, OptimizerTensorState,
    };
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};

    #[test]
    fn equal_tensors_and_metadata_give_equal_file_bytes() {
        let path = temp_path("header_order");
        let keys = ["rank", "alpha", "format", "epoch", "base", "task"];
        let metadata: HashMap<String, String> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (key.to_string(), i.to_string()))
            .collect();
        let (one, two) = ([1.0_f32], [2.0_f32, 3.0]);
        let (shape_one, shape_two) = ([1], [2]);
        let entries = vec![
            ("b".to_string(), shape_two.as_slice(), two.as_slice()),
            ("a".to_string(), shape_one.as_slice(), one.as_slice()),
        ];
        write_safetensors(&path, entries, Some(metadata)).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        let mut header = concat!(
            r#"{"__metadata__":{"alpha":"1","base":"4","epoch":"3","#,
            r#""format":"2","rank":"0","task":"5"},"#,
            r#""a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#,
            r#""b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
        )
        .to_string();
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let mut expected = (header.len() as u64).to_le_bytes().to_vec();
        expected.extend_from_slice(header.as_bytes());
        for value in [1.0_f32, 2.0, 3.0] {
            expected.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(bytes, expected);
        // And the library reads it.
        let read = safetensors::tensor::SafeTensors::deserialize(&bytes).unwrap();
        let b = read.tensor("b").unwrap();
        assert_eq!(b.shape(), [2]);
        assert_eq!(b.data(), &expected[expected.len() - 8..]);
    }

    #[test]
    fn resume_validation_rejects_task_mismatch() {
        let mut state = TrainingState::new(10);
        state.task = "sft".into();
        state.train_modules = "lora".into();
        state.sequence_length = 128;
        state.model_path = "/models/a".into();
        let err = state
            .validate_resume("lora", "pretrain", 128, "/models/a")
            .unwrap_err();
        assert!(err.contains("task"));
    }

    #[test]
    fn resume_validation_rejects_seq_len_and_modules() {
        let mut state = TrainingState::new(10);
        state.task = "sft".into();
        state.train_modules = "lora".into();
        state.sequence_length = 128;
        state.model_path = "/models/a".into();
        assert!(state
            .validate_resume("all", "sft", 128, "/models/a")
            .unwrap_err()
            .contains("train_modules"));
        assert!(state
            .validate_resume("lora", "sft", 256, "/models/a")
            .unwrap_err()
            .contains("sequence_length"));
        assert!(state
            .validate_resume("lora", "sft", 128, "/models/b")
            .unwrap_err()
            .contains("model_path"));
    }

    #[test]
    fn training_state_records_the_4_bit_weights_only_when_used() {
        let state = TrainingState::new(10);
        let json = serde_json::to_value(&state).unwrap();
        assert!(json.get("q4_weights").is_none(), "{json}");
        let mut q4 = state.clone();
        q4.q4_weights = Some(Q4Record {
            modules: vec!["attn".into(), "head".into()],
            skip: vec!["layers.0".into()],
            group: 32,
            tensors: 97,
        });
        let json = serde_json::to_value(&q4).unwrap();
        assert_eq!(
            json["q4_weights"],
            serde_json::json!({
                "modules": ["attn", "head"],
                "skip": ["layers.0"],
                "group": 32,
                "tensors": 97,
            })
        );
        let back: TrainingState = serde_json::from_value(json).unwrap();
        assert_eq!(back.q4_weights, q4.q4_weights);
        // States written before the field existed load without it.
        let old: TrainingState =
            serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        assert_eq!(old.q4_weights, None);
        assert_eq!(old.hold_out, None);
        assert_eq!(old.hold_out_digest, None);

        let mut held = state.clone();
        held.hold_out = Some(200);
        held.hold_out_digest = Some(0x1234_5678_9abc_def0);
        let held_json = serde_json::to_value(&held).unwrap();
        assert_eq!(held_json["hold_out"], 200);
        assert_eq!(held_json["hold_out_digest"], 0x1234_5678_9abc_def0u64);
        let held_back: TrainingState = serde_json::from_value(held_json).unwrap();
        assert_eq!(held_back.hold_out, Some(200));
        assert_eq!(held_back.hold_out_digest, Some(0x1234_5678_9abc_def0));
    }

    #[test]
    fn metadata_keeps_lora_settings_and_trained_modules_apart() {
        let lora = LoraMetadata {
            rank: 8,
            alpha: 16.0,
            target_modules: vec!["q_proj".into(), "v_proj".into()],
            trained_modules: None,
            pissa_base: None,
            chat_template: Some("chatml".into()),
        };
        let map = lora.to_map();
        assert_eq!(map["format"], "ferrotensor-lora");
        assert_eq!(map["chat_template"], "chatml");
        assert!(!map.contains_key("trained_modules"));
        assert_eq!(LoraMetadata::from_map(&map), Some(lora));

        let weights = LoraMetadata::trained_weights("attn");
        let map = weights.to_map();
        assert_eq!(map["format"], "ferrotensor-weights");
        assert_eq!(map["trained_modules"], "attn");
        assert_eq!(LoraMetadata::from_map(&map), Some(weights));

        // Files written before trained_modules existed have no such key.
        let old = HashMap::from([
            ("format".to_string(), "ferrotensor-lora".to_string()),
            ("rank".to_string(), "4".to_string()),
            ("alpha".to_string(), "8".to_string()),
            ("target_modules".to_string(), "q_proj".to_string()),
        ]);
        let parsed_old = LoraMetadata::from_map(&old).unwrap();
        assert_eq!(parsed_old.trained_modules, None);
        assert_eq!(parsed_old.chat_template, None);
    }

    /// Writes a one-tensor adapter file whose metadata is `map`.
    fn write_adapter_file(path: &Path, map: HashMap<String, String>) {
        let bytes = [0u8; 4];
        let view =
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &bytes).unwrap();
        let tensors = HashMap::from([("x".to_string(), view)]);
        let data = safetensors::tensor::serialize(tensors, &Some(map)).unwrap();
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn the_kept_step_and_loss_are_read_back_and_do_not_disturb_the_loader() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-kept-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let meta = LoraMetadata {
            rank: 2,
            alpha: 4.0,
            target_modules: vec!["q_proj".into()],
            trained_modules: None,
            pissa_base: None,
            chat_template: None,
        };
        let adapter = dir.join("a.safetensors");
        assert_eq!(read_kept_best(&adapter), Ok(None), "no file, no values");

        let mut map = meta.to_map();
        write_adapter_file(&adapter, map.clone());
        assert_eq!(read_kept_best(&adapter), Ok(None), "an older adapter");

        map.insert(KEPT_STEP_KEY.to_string(), "30".to_string());
        map.insert(KEPT_LOSS_KEY.to_string(), 2.3456f32.to_string());
        write_adapter_file(&adapter, map.clone());
        assert_eq!(
            read_kept_best(&adapter),
            Ok(Some(KeptBest {
                step: 30,
                eval_loss: 2.3456
            }))
        );
        assert_eq!(load_lora_checkpoint(&adapter).unwrap().metadata, Some(meta));

        // A half pair of well formed values is no pair.
        map.remove(KEPT_LOSS_KEY);
        write_adapter_file(&adapter, map);
        assert_eq!(read_kept_best(&adapter), Ok(None));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_malformed_kept_step_or_loss_is_an_error_that_names_the_key_and_the_value() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-kept-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let adapter = dir.join("a.safetensors");
        let pair = |step: &str, loss: &str| {
            HashMap::from([
                (KEPT_STEP_KEY.to_string(), step.to_string()),
                (KEPT_LOSS_KEY.to_string(), loss.to_string()),
            ])
        };
        let error_for = |map: HashMap<String, String>| {
            write_adapter_file(&adapter, map);
            read_kept_best(&adapter).unwrap_err()
        };
        let shown = adapter.display().to_string();

        let error = error_for(pair("thirty", "2.5"));
        assert!(error.starts_with(&shown), "{error}");
        assert!(error.contains("keep_best_step is \"thirty\""), "{error}");
        let error = error_for(pair("-3", "2.5"));
        assert!(error.contains("keep_best_step is \"-3\""), "{error}");
        let error = error_for(pair("30", "abc"));
        assert!(error.contains("keep_best_eval_loss is \"abc\""), "{error}");
        let error = error_for(pair("30", "NaN"));
        assert!(error.contains("keep_best_eval_loss is \"NaN\""), "{error}");
        let error = error_for(pair("30", "inf"));
        assert!(error.contains("keep_best_eval_loss is \"inf\""), "{error}");
        // A malformed key is an error also when the other key is missing.
        let error = error_for(HashMap::from([(
            KEPT_STEP_KEY.to_string(),
            "x".to_string(),
        )]));
        assert!(error.contains("keep_best_step is \"x\""), "{error}");
        let error = error_for(HashMap::from([(KEPT_LOSS_KEY.to_string(), "".to_string())]));
        assert!(error.contains("keep_best_eval_loss is \"\""), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pissa_base_is_saved_as_a_file_name_and_read_back_next_to_the_adapter() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-pissa-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let meta = LoraMetadata {
            rank: 2,
            alpha: 4.0,
            target_modules: vec!["q_proj".into()],
            trained_modules: None,
            pissa_base: Some(dir.join("a.safetensors.pissa_base.safetensors")),
            chat_template: None,
        };
        let map = meta.to_map();
        assert_eq!(map["pissa_base"], "a.safetensors.pissa_base.safetensors");
        let adapter = dir.join("a.safetensors");
        write_adapter_file(&adapter, map);
        let loaded = load_lora_checkpoint(&adapter).unwrap();
        assert_eq!(loaded.metadata, Some(meta));

        // A name with a directory part is refused instead of followed.
        for bad in [
            "../other.safetensors",
            "sub/other.safetensors",
            "/etc/other",
            "..",
        ] {
            let mut map = loaded.metadata.as_ref().unwrap().to_map();
            map.insert("pissa_base".to_string(), bad.to_string());
            write_adapter_file(&adapter, map);
            let e = load_lora_checkpoint(&adapter).unwrap_err().to_string();
            assert!(e.contains("bare file name"), "{bad}: {e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resume_validation_accepts_matching_config() {
        let mut state = TrainingState::new(10);
        state.task = "sft".into();
        state.train_modules = "lora".into();
        state.sequence_length = 128;
        state.model_path = "/models/a".into();
        assert!(state
            .validate_resume("lora", "sft", 128, "/models/a")
            .is_ok());
    }

    #[test]
    fn training_checkpoint_roundtrip_preserves_resume_state() {
        let path = std::env::temp_dir().join("ferrotensor_resume_roundtrip_test.json");
        let mut training_state = TrainingState::new(100);
        training_state.step = 42;
        training_state.epoch = 1;
        training_state.task = "pretrain".into();
        training_state.train_modules = "lora".into();
        training_state.sequence_length = 128;
        training_state.model_path = "/models/tiny".into();
        training_state.dataset_path = "./data/train.bin".into();
        training_state.grad_accum_steps = 8;
        training_state.fp16 = true;

        let checkpoint = TrainingCheckpoint {
            training_state: training_state.clone(),
            optimizer_state: Some(OptimizerCheckpoint::AdamW(AdamWCheckpoint {
                lr: 1e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.01,
                t: 42.0,
                m_states: HashMap::new(),
                v_states: HashMap::new(),
            })),
            grad_scaler_state: Some(GradScalerCheckpoint {
                scale: 1024.0,
                growth_factor: 2.0,
                backoff_factor: 0.5,
                growth_interval: 2000,
                consecutive_good_steps: 3,
                found_overflow: false,
                enabled: true,
                skipped_steps: 2,
                reruns: 1,
            }),
            keep_best: Some(KeepBestState {
                best_step: Some(20),
                best_eval_loss: Some(2.0),
                evals_since_best: 2,
            }),
        };
        checkpoint.save(&path).expect("save checkpoint");
        let loaded = TrainingCheckpoint::load(&path).expect("load checkpoint");
        let _ = std::fs::remove_file(&path);

        assert_eq!(loaded.training_state.step, 42);
        assert_eq!(loaded.training_state.task, "pretrain");
        assert!(loaded
            .training_state
            .validate_resume("lora", "pretrain", 128, "/models/tiny")
            .is_ok());
        match loaded.optimizer_state.as_ref().unwrap() {
            OptimizerCheckpoint::AdamW(state) => assert_eq!(state.t, 42.0),
            OptimizerCheckpoint::Muon(_) => panic!("an AdamW state came back as Muon's"),
        }
        assert_eq!(loaded.grad_scaler_state.as_ref().unwrap().scale, 1024.0);
        assert_eq!(
            loaded.keep_best,
            Some(KeepBestState {
                best_step: Some(20),
                best_eval_loss: Some(2.0),
                evals_since_best: 2
            })
        );
    }

    /// A state file without the key (an older build, or a run without
    /// --keep-best) loads with no record, and a file without a record does
    /// not write the key.
    #[test]
    fn a_checkpoint_without_a_keep_best_record_loads_and_writes_no_key() {
        let path = temp_path("keep_best_none");
        TrainingCheckpoint {
            training_state: TrainingState::new(100),
            optimizer_state: None,
            grad_scaler_state: None,
            keep_best: None,
        }
        .save(&path)
        .expect("save");
        let text = std::fs::read_to_string(&path).expect("read");
        assert!(!text.contains("keep_best"), "{text}");
        let loaded = TrainingCheckpoint::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.keep_best, None);
    }

    fn checkpoint_at(step: usize, values: usize) -> TrainingCheckpoint {
        let mut training_state = TrainingState::new(100);
        training_state.step = step;
        let state = |seed: f32| OptimizerTensorState {
            shape: vec![values / 4, 4],
            data: (0..values).map(|i| seed + i as f32 * 1e-3).collect(),
        };
        TrainingCheckpoint {
            training_state,
            optimizer_state: Some(OptimizerCheckpoint::AdamW(AdamWCheckpoint {
                lr: 5e-4,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                t: step as f32,
                m_states: HashMap::from([
                    ("layers.0.q_proj.lora_a".to_string(), state(0.25)),
                    ("layers.0.q_proj.lora_b".to_string(), state(-0.5)),
                ]),
                v_states: HashMap::from([
                    ("layers.0.q_proj.lora_a".to_string(), state(1e-6)),
                    ("layers.0.q_proj.lora_b".to_string(), state(2e-6)),
                ]),
            })),
            grad_scaler_state: None,
            keep_best: None,
        }
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "ferrotensor_{}_{name}.state.json",
            std::process::id()
        ))
    }

    fn adam(ckpt: &TrainingCheckpoint) -> &AdamWCheckpoint {
        match ckpt.optimizer_state.as_ref().expect("optimizer state") {
            OptimizerCheckpoint::AdamW(a) => a,
            OptimizerCheckpoint::Muon(_) => panic!("an AdamW state came back as Muon's"),
        }
    }

    fn muon_checkpoint_at(step: usize, values: usize) -> TrainingCheckpoint {
        let mut ckpt = checkpoint_at(step, values);
        let buffer = |seed: f32| OptimizerTensorState {
            shape: vec![values / 4, 4],
            data: (0..values).map(|i| seed - i as f32 * 1e-3).collect(),
        };
        let Some(OptimizerCheckpoint::AdamW(adamw)) = ckpt.optimizer_state.take() else {
            panic!("checkpoint_at saves AdamW");
        };
        ckpt.optimizer_state = Some(OptimizerCheckpoint::Muon(MuonCheckpoint {
            momentum: 0.95,
            buffers: HashMap::from([
                ("layers.0.q_proj.weight".to_string(), buffer(0.75)),
                ("layers.0.k_proj.weight".to_string(), buffer(-0.125)),
            ]),
            adamw,
            base_lr: Some(3e-4),
        }));
        ckpt
    }

    /// A write that fails, or a rename that does, leaves the file as it was and
    /// no partial `.tmp` beside it.
    #[test]
    fn a_write_that_fails_leaves_no_partial_file() {
        let path = temp_path("failed_write");
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&path, b"the file before").expect("write");

        let full = write_atomically(&path, &tmp, |tmp| {
            std::fs::write(tmp, b"half a fi")?;
            Err("no space left on device".into())
        });
        assert_eq!(full.unwrap_err().to_string(), "no space left on device");
        assert!(!tmp.exists());
        assert_eq!(std::fs::read(&path).expect("read"), b"the file before");

        // A file cannot be renamed over a directory.
        std::fs::remove_file(&path).expect("remove");
        std::fs::create_dir(&path).expect("directory");
        let written = write_atomically(&path, &tmp, |tmp| Ok(std::fs::write(tmp, b"all of it")?));
        assert!(written.is_err());
        assert!(!tmp.exists());
        std::fs::remove_dir(&path).expect("remove the directory");
    }

    #[test]
    fn a_muon_state_saved_without_a_base_rate_still_loads() {
        let path = temp_path("muon_without_base_lr");
        muon_checkpoint_at(4, 400).save(&path).expect("save");
        let json = std::fs::read_to_string(&path).expect("read json");
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("parse");
        let removed = value["optimizer_state"]["Muon"]
            .as_object_mut()
            .expect("a Muon state")
            .remove("base_lr");
        assert!(removed.is_some(), "base_lr is saved");
        std::fs::write(&path, value.to_string()).expect("write json");
        let loaded = TrainingCheckpoint::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(moments_path(&path));

        let Some(OptimizerCheckpoint::Muon(state)) = &loaded.optimizer_state else {
            panic!("a Muon state came back as another optimizer's");
        };
        assert_eq!(state.base_lr, None);
        assert_eq!(state.momentum, 0.95);
        assert_eq!(state.buffers.len(), 2);
    }

    #[test]
    fn muon_state_round_trips_through_safetensors_bit_for_bit() {
        let path = temp_path("muon_round_trip");
        let ckpt = muon_checkpoint_at(9, 40_000);
        ckpt.save(&path).expect("save");
        let json = std::fs::read_to_string(&path).expect("read json");
        let loaded = TrainingCheckpoint::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(moments_path(&path));

        // 6 tensors of 40,000 f32 live in the safetensors file.
        assert!(json.len() < 6_000, "JSON is {} bytes", json.len());
        let (Some(OptimizerCheckpoint::Muon(a)), Some(OptimizerCheckpoint::Muon(b))) =
            (&ckpt.optimizer_state, &loaded.optimizer_state)
        else {
            panic!("a Muon state came back as another optimizer's");
        };
        assert_eq!(b.momentum, 0.95);
        assert_eq!(b.base_lr, Some(3e-4));
        assert_eq!(b.adamw.t, 9.0);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (orig, back) in [
            (&a.buffers, &b.buffers),
            (&a.adamw.m_states, &b.adamw.m_states),
            (&a.adamw.v_states, &b.adamw.v_states),
        ] {
            assert_eq!(orig.len(), back.len());
            for (name, t) in orig {
                assert_eq!(back[name].shape, t.shape);
                assert_eq!(bits(&back[name].data), bits(&t.data), "{name}");
            }
        }
        assert_eq!(
            loaded.optimizer_state.as_ref().map(|s| s.kind()),
            Some("muon")
        );
    }

    #[test]
    fn a_moments_file_of_the_other_optimizer_is_rejected() {
        let path = temp_path("muon_wrong_file");
        let adamw_path = temp_path("muon_wrong_file_adamw");
        muon_checkpoint_at(4, 400).save(&path).expect("save muon");
        checkpoint_at(4, 400).save(&adamw_path).expect("save adamw");
        // The JSON says Muon and the moments file is AdamW's.
        std::fs::copy(moments_path(&adamw_path), moments_path(&path)).expect("swap files");
        let err = TrainingCheckpoint::load(&path).unwrap_err().to_string();
        for p in [&path, &adamw_path] {
            let _ = std::fs::remove_file(p);
            let _ = std::fs::remove_file(moments_path(p));
        }
        assert!(err.contains("is not an optimizer moments file"), "{err}");
    }

    #[test]
    fn moments_round_trip_through_safetensors_bit_for_bit() {
        let path = temp_path("moments_round_trip");
        let ckpt = checkpoint_at(7, 40_000);
        ckpt.save(&path).expect("save");

        let json = std::fs::read_to_string(&path).expect("read json");
        let moments = std::fs::metadata(moments_path(&path))
            .expect("moments file")
            .len();
        let loaded = TrainingCheckpoint::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(moments_path(&path));

        // 4 tensors of 40,000 f32: the values live in the safetensors file,
        // not in the JSON.
        assert!(json.len() < 4_000, "JSON is {} bytes", json.len());
        assert!(moments >= 4 * 40_000 * 4, "moments file is {moments} bytes");
        let (a, b) = (adam(&ckpt), adam(&loaded));
        assert_eq!(b.t, 7.0);
        for (orig, back) in [(&a.m_states, &b.m_states), (&a.v_states, &b.v_states)] {
            assert_eq!(orig.len(), back.len());
            for (name, t) in orig {
                let r = &back[name];
                assert_eq!(r.shape, t.shape);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&r.data), bits(&t.data), "{name}");
            }
        }
    }

    #[test]
    fn moments_from_another_step_are_rejected() {
        let path = temp_path("moments_mismatch");
        let stale = std::env::temp_dir().join(format!(
            "ferrotensor_{}_stale.safetensors",
            std::process::id()
        ));
        checkpoint_at(5, 400).save(&path).expect("save step 5");
        std::fs::copy(moments_path(&path), &stale).expect("keep step 5 moments");
        checkpoint_at(6, 400).save(&path).expect("save step 6");
        // A crash after the moments of step 5 but before the JSON of step 6
        // would look like this, the other way round.
        std::fs::copy(&stale, moments_path(&path)).expect("put back step 5 moments");
        let err = TrainingCheckpoint::load(&path).unwrap_err().to_string();
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(moments_path(&path));
        let _ = std::fs::remove_file(&stale);
        assert!(err.contains("step 5") && err.contains("step 6"), "{err}");
    }

    #[test]
    fn inline_json_checkpoints_still_load() {
        // The format written before the moments moved to safetensors.
        let path = temp_path("inline_json");
        let ckpt = checkpoint_at(3, 8);
        std::fs::write(&path, serde_json::to_string(&ckpt).unwrap()).expect("write");
        let loaded = TrainingCheckpoint::load(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        assert!(!moments_path(&path).exists());
        let name = "layers.0.q_proj.lora_b";
        assert_eq!(
            adam(&loaded).m_states[name].data,
            adam(&ckpt).m_states[name].data
        );
    }

    /// Simulated continuous vs resume-to-end: remaining steps after resume
    /// should equal an uninterrupted schedule.
    #[test]
    fn resume_remaining_steps_match_uninterrupted_schedule() {
        let total_steps = 20usize;
        let interrupt_at = 7usize;

        let continuous_end = total_steps;
        let mut resumed = TrainingState::new(total_steps);
        resumed.step = interrupt_at;
        resumed.task = "sft".into();
        resumed.train_modules = "lora".into();
        resumed.sequence_length = 64;
        resumed.model_path = "m".into();
        resumed.validate_resume("lora", "sft", 64, "m").unwrap();

        let remaining = resumed.total_steps.saturating_sub(resumed.step);
        assert_eq!(interrupt_at + remaining, continuous_end);
        assert_eq!(remaining, total_steps - interrupt_at);
    }
}
