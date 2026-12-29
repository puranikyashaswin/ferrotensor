//! Fetches a model from the Hugging Face hub for `ferrotensor finetune`, by
//! running the `hf` program: the small files first, so that a model that
//! cannot be trained is refused before its weights are fetched, then the
//! weights of the same commit.
//!
//! Files are asked for by name, so nothing else of a repository reaches the
//! machine: no pickle file and no code. `hf` keeps what it has not finished
//! under another name (`blobs/*.incomplete`) and a file appears in the
//! snapshot when it is whole; a snapshot counts as complete when it holds
//! every weights file its index lists.

use crate::{unmet, Result, MIB};
use ferrotensor_hub::{FerrotensorHub, HubError};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// The files of a repository besides its weights that Ferrotensor reads,
/// copies into a merged model, or takes the licence from.
fn small_files() -> Vec<&'static str> {
    ferrotensor_trainer::merge::COPIED_FILES
        .into_iter()
        .chain([INDEX_FILE, "README.md"])
        .chain(LICENCE_FILES)
        .collect()
}

/// Names under which a repository keeps its licence; they go with a merged
/// model.
pub(crate) const LICENCE_FILES: [&str; 7] = [
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "NOTICE",
    "NOTICE.txt",
    "NOTICE.md",
    "USE_POLICY.md",
];

const INDEX_FILE: &str = "model.safetensors.index.json";
const WEIGHTS_FILE: &str = "model.safetensors";
/// What the loader reads when there is neither of the two; never asked for.
const CONSOLIDATED_FILE: &str = "consolidated.safetensors";

/// How often a long download says how far it is.
const PROGRESS_EVERY: Duration = Duration::from_secs(10);

/// How much of the end of what `hf` prints is kept to explain a failure.
const KEPT_OUTPUT: usize = 64 * 1024;

/// A model named by its hub id, at one revision.
pub(crate) struct HubModel {
    id: String,
    revision: Option<String>,
    hub: FerrotensorHub,
}

impl HubModel {
    /// The hub model `--model arg` names, or `None` when `arg` is a directory
    /// or a file, or no id of the form `org/name`: those are resolved as in
    /// every other command.
    ///
    /// # Errors
    ///
    /// When `--revision` is given for something that is not a hub id, or is
    /// not the name of a branch, a tag or a commit.
    pub(crate) fn from_args(arg: &Path, revision: Option<&str>) -> Result<Option<Self>> {
        let id = arg
            .to_str()
            .filter(|text| !arg.exists() && crate::model_id::is_model_id(text))
            // `hf` would read it as an option.
            .filter(|text| !text.starts_with('-') && !crate::model_id::has_gguf_extension(arg));
        let Some(id) = id else {
            return match revision {
                Some(_) => Err(unmet(format!(
                    "--revision picks a commit of a hub model, and --model {} is not a hub id (org/name)",
                    arg.display()
                ))),
                None => Ok(None),
            };
        };
        if let Some(revision) = revision {
            let allowed =
                |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | '+');
            if revision.is_empty() || !revision.chars().all(allowed) || revision.contains("..") {
                return Err(unmet(format!(
                    "--revision {revision:?} is not the name of a branch, a tag or a commit"
                )));
            }
        }
        Ok(Some(Self {
            id: id.to_string(),
            revision: revision.map(str::to_string),
            hub: FerrotensorHub::new(),
        }))
    }

    /// The hub id.
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    /// Whether `--revision` was explicitly requested.
    pub(crate) fn has_revision(&self) -> bool {
        self.revision.is_some()
    }

    /// The Hugging Face cache the files go to.
    pub(crate) fn cache_dir(&self) -> &Path {
        self.hub.cache_dir()
    }

    /// The snapshot of the asked revision in the cache, whatever it holds.
    ///
    /// # Errors
    ///
    /// When the cache cannot be read.
    pub(crate) fn snapshot(&self) -> Result<Option<PathBuf>> {
        let found = match &self.revision {
            Some(revision) => self.hub.find_snapshot(&self.id, revision),
            None => self.hub.find_latest_snapshot(&self.id),
        };
        match found {
            Ok(dir) => Ok(Some(dir)),
            Err(HubError::ModelNotFound(_)) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Fetches everything but the weights and returns the snapshot.
    ///
    /// # Errors
    ///
    /// Exit code 2 when `hf` is not installed, the model or the revision does
    /// not exist, the model is gated and this machine has no access, or the
    /// repository has no `config.json` or `tokenizer.json`; a runtime error
    /// when the download fails for another reason.
    pub(crate) fn fetch_small_files(&self) -> Result<PathBuf> {
        let files = small_files();
        self.run_hf(self.revision.as_deref(), &files, None)?;
        let dir = self.snapshot()?.ok_or_else(|| {
            format!(
                "`hf download` ended without an error, but the cache {} has no snapshot of {}",
                self.cache_dir().display(),
                self.id
            )
        })?;
        for name in ["config.json", "tokenizer.json"] {
            if !dir.join(name).is_file() {
                return Err(unmet(format!(
                    "{} has no {name}, which Ferrotensor needs; pick a model whose files list \
                     config.json, tokenizer.json and *.safetensors",
                    self.id
                )));
            }
        }
        Ok(dir)
    }

    /// Fetches the weights that `snapshot` lacks, `expected` bytes in all as
    /// far as known, from the commit the snapshot was made of.
    ///
    /// # Errors
    ///
    /// As [`fetch_small_files`](Self::fetch_small_files), and when a file is
    /// still missing afterwards.
    pub(crate) fn fetch_weights(&self, snapshot: &Path, expected: Option<u64>) -> Result<()> {
        let commit = commit_of(snapshot);
        let missing = missing_weights(snapshot)?;
        check_download_shards(snapshot, &missing)?;
        // `hf` takes one name for a file that must exist, and several for a
        // choice from the repository's list. The second is wanted here, to say
        // in our own words that a repository has no safetensors file.
        let mut names: Vec<&str> = vec!["config.json"];
        names.extend(missing.iter().map(String::as_str));
        self.run_hf(commit.or(self.revision.as_deref()), &names, expected)?;
        match missing_weights(snapshot)?.first() {
            None => Ok(()),
            Some(name) if name == WEIGHTS_FILE => Err(unmet(format!(
                "{} has no {WEIGHTS_FILE} and no {INDEX_FILE}; Ferrotensor loads safetensors \
                 weights only and never reads pickle files (*.bin, *.pt, *.pth)",
                self.id
            ))),
            Some(name) => Err(unmet(format!(
                "{} lists the weights file {name}, but the repository does not hold it",
                self.id
            ))),
        }
    }

    /// Runs `hf download` for `files`, and says every few seconds how much
    /// has arrived.
    fn run_hf(&self, revision: Option<&str>, files: &[&str], expected: Option<u64>) -> Result<()> {
        let mut command = Command::new("hf");
        command.args(["download", &self.id]).args(files);
        if let Some(revision) = revision {
            command.arg(format!("--revision={revision}"));
        }
        // Said outright, because `hf` also reads variables Ferrotensor does not.
        command.arg("--cache-dir").arg(self.cache_dir());
        command
            .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            .env("NO_COLOR", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = command.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                unmet(format!(
                    "model {id} is not in the Hugging Face cache {cache}, and the program `hf` that \
                     downloads it was not found on the search path; install it with `pipx install \
                     \"huggingface_hub[cli]\"`, let `pipx ensurepath` add its folder to the search \
                     path, and run this command again in a new terminal",
                    id = self.id,
                    cache = self.cache_dir().display()
                ))
            } else {
                format!("cannot run `hf`: {e}").into()
            }
        })?;
        // Read beside the wait: a full pipe would stop `hf`.
        let reader = child
            .stderr
            .take()
            .map(|pipe| std::thread::spawn(move || read_tail(pipe)));
        let before = self.bytes_stored();
        let mut said = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            std::thread::sleep(Duration::from_millis(50));
            if said.elapsed() >= PROGRESS_EVERY {
                said = Instant::now();
                let done = self.bytes_stored().saturating_sub(before);
                eprintln!("{}", progress_line(done, expected));
            }
        };
        let output = match reader.map(std::thread::JoinHandle::join) {
            Some(Ok(output)) => output?,
            _ => String::new(),
        };
        if status.success() {
            return Ok(());
        }
        Err(self.failure(status, revision, &output))
    }

    /// The bytes in the folders where `hf` keeps the content of files, whole
    /// or not: `blobs` of the model, and since 2.8 for large files also the
    /// `blobs/<xx>` that all models share.
    fn bytes_stored(&self) -> u64 {
        let own = self.hub.get_model_path(&self.id).with_file_name("blobs");
        let shared = std::fs::read_dir(self.cache_dir().join("blobs"));
        let folders = shared.into_iter().flatten().flatten().map(|dir| dir.path());
        folders.chain([own]).map(|dir| bytes_in(&dir)).sum()
    }

    /// The error for a run of `hf` that ended with `status` and printed
    /// `output`.
    fn failure(
        &self,
        status: ExitStatus,
        revision: Option<&str>,
        output: &str,
    ) -> Box<dyn std::error::Error> {
        let id = &self.id;
        match classify(output) {
            Failure::Gated => unmet(format!(
                "{id} is a gated model and this machine has no access to it: accept its terms at \
                 https://huggingface.co/{id}, sign in with `hf auth login`, and run this command again"
            )),
            Failure::BadToken => unmet(format!(
                "the hub refused the access token of this machine; sign in again with `hf auth \
                 login` (or correct HF_TOKEN), and run this command again to download {id}"
            )),
            Failure::NoRevision => unmet(format!(
                "{id} has no revision {}; its branches, tags and commits are listed at \
                 https://huggingface.co/{id}/commits/main",
                revision.unwrap_or("main")
            )),
            Failure::NoModel => unmet(format!(
                "the hub has no model {id} that this machine can see; check the name at \
                 https://huggingface.co/{id}, and sign in with `hf auth login` if it is private"
            )),
            Failure::DiskFull => unmet(format!(
                "the disk ran full while downloading {id} into {}; free some space, or set \
                 HF_HOME to a folder on a larger disk, and run this command again",
                self.cache_dir().display()
            )),
            Failure::Network => format!(
                "cannot reach the Hugging Face hub to download {id} ({}); check the network and \
                 run this command again",
                last_line(output)
            )
            .into(),
            Failure::Other => format!(
                "`hf download {id}` failed ({status}): {}; run this command again, which goes on \
                 with the files that are missing",
                last_line(output)
            )
            .into(),
        }
    }
}

/// The commit a snapshot directory of the cache was made of: its name.
pub(crate) fn commit_of(snapshot: &Path) -> Option<&str> {
    let in_cache = snapshot
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|name| name == "snapshots");
    snapshot
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|_| in_cache)
}

/// The weights files that the model in `dir` lacks: those of its index that
/// are not there, or `model.safetensors` when there is neither an index nor a
/// weights file.
///
/// # Errors
///
/// Exit code 2 when the index does not parse or lists something else than
/// safetensors files inside the repository.
pub(crate) fn missing_weights(dir: &Path) -> Result<Vec<String>> {
    let Some(index) = read_index(dir)? else {
        let single = [WEIGHTS_FILE, CONSOLIDATED_FILE];
        let found = single.iter().any(|name| dir.join(name).is_file());
        return Ok(if found {
            Vec::new()
        } else {
            vec![WEIGHTS_FILE.to_string()]
        });
    };
    Ok(index
        .files
        .into_iter()
        .filter(|name| !dir.join(name).is_file())
        .collect())
}

/// Checks that every weights file of the model in `dir` is as long as its own
/// header says. A file that was copied or synced halfway has the right name,
/// so the name alone does not make a model complete.
///
/// # Errors
///
/// Exit code 2 when a file is missing, cut short or no safetensors file.
pub(crate) fn check_weights_whole(dir: &Path) -> Result<()> {
    if let Some(name) = missing_weights(dir)?.first() {
        return Err(unmet(format!(
            "{} has no weights file {name}; fetch the model again",
            dir.display()
        )));
    }
    let names = match read_index(dir)? {
        Some(index) => index.files,
        None if dir.join(WEIGHTS_FILE).is_file() => vec![WEIGHTS_FILE.to_string()],
        None => vec![CONSOLIDATED_FILE.to_string()],
    };
    for name in names {
        let path = dir.join(&name);
        let (has, needs) =
            safetensors_length(&path).map_err(|e| unmet(format!("{}: {e}", path.display())))?;
        if has < needs {
            return Err(unmet(format!(
                "{} is cut short: it has {has} of {needs} bytes, so its download or copy was \
                 interrupted; delete it, fetch it again and run this command again",
                path.display()
            )));
        }
    }
    Ok(())
}

/// The length of the safetensors file at `path` and the length its header
/// gives.
fn safetensors_length(path: &Path) -> std::io::Result<(u64, u64)> {
    let invalid = |why: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, why.to_string());
    let mut file = std::fs::File::open(path)?;
    let has = file.metadata()?.len();
    let mut length = [0u8; 8];
    if has < 8 {
        return Ok((has, 8));
    }
    file.read_exact(&mut length)?;
    let header_end = u64::from_le_bytes(length)
        .checked_add(8)
        .ok_or_else(|| invalid("not a safetensors file"))?;
    // The format allows headers of up to 100 MB.
    if header_end > 100_000_008 {
        return Err(invalid("not a safetensors file"));
    }
    if has < header_end {
        return Ok((has, header_end));
    }
    let mut header = Vec::new();
    file.take(header_end - 8).read_to_end(&mut header)?;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(|_| invalid("not a safetensors file"))?;
    let data = header
        .values()
        .filter_map(|tensor| tensor.pointer("/data_offsets/1")?.as_u64())
        .max()
        .unwrap_or(0);
    Ok((has, header_end.saturating_add(data)))
}

/// What `model.safetensors.index.json` says about the weights.
struct Index {
    /// The weights files, sorted.
    files: Vec<String>,
    /// The bytes of all tensors, when it states them.
    total_size: Option<u64>,
}

/// Whether `name` is safe to pass to `hf download` (which reads `*` and `?` as
/// patterns and a leading `-` as an option) and names a safetensors file.
fn is_hf_download_shard(name: &str) -> bool {
    name.ends_with(".safetensors")
        && !name.starts_with('-')
        && name
            .split('/')
            .all(|part| !part.starts_with('.') && crate::model_id::is_id_segment(part))
}

/// Refuses shard names that cannot be passed safely to `hf download`.
fn check_download_shards(dir: &Path, names: &[String]) -> Result<()> {
    let index_path = dir.join(INDEX_FILE);
    for name in names {
        if !is_hf_download_shard(name) {
            return Err(unmet(format!(
                "{}: {name:?} is not the name of a safetensors file",
                index_path.display()
            )));
        }
    }
    Ok(())
}

/// Whether `name` is a relative path staying strictly inside its model
/// directory, matching `ferrotensor-loader`'s shard check.
fn is_relative_shard_path(name: &str) -> bool {
    let relative = Path::new(name);
    relative.components().next().is_some()
        && relative
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

fn read_index(dir: &Path) -> Result<Option<Index>> {
    let path = dir.join(INDEX_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let refuse = |why: String| unmet(format!("{}: {why}", path.display()));
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| refuse(format!("not valid JSON: {e}")))?;
    let map = json
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| refuse("no weight_map".to_string()))?;
    let mut files = Vec::new();
    for value in map.values() {
        let name = value
            .as_str()
            .filter(|name| is_relative_shard_path(name))
            .ok_or_else(|| {
                refuse(format!(
                    "{value} is not a relative path inside the model directory"
                ))
            })?;
        files.push(name.to_string());
    }
    files.sort_unstable();
    files.dedup();
    if files.is_empty() {
        return Err(refuse("weight_map lists no weights".to_string()));
    }
    Ok(Some(Index {
        files,
        total_size: json
            .pointer("/metadata/total_size")
            .and_then(serde_json::Value::as_u64),
    }))
}

/// The bytes of the weights files that the model in `dir` has; 0 for a folder
/// that does not exist.
///
/// # Errors
///
/// As [`missing_weights`].
pub(crate) fn bytes_of_weights(dir: &Path) -> Result<u64> {
    let mut names = match read_index(dir)? {
        Some(index) => index.files,
        None => vec![WEIGHTS_FILE.to_string(), CONSOLIDATED_FILE.to_string()],
    };
    names.retain(|name| dir.join(name).is_file());
    let mut bytes = 0;
    for path in names.iter().map(|name| dir.join(name)) {
        bytes += std::fs::metadata(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?
            .len();
    }
    Ok(bytes)
}

/// About how many bytes of weights the model in `dir` still lacks: what its
/// index states, or `parameters` times the size of the type its config names.
/// `None` when neither tells.
///
/// # Errors
///
/// As [`missing_weights`], and when `config.json` does not parse.
pub(crate) fn bytes_to_fetch(dir: &Path, parameters: u64) -> Result<Option<u64>> {
    let index = read_index(dir)?;
    if let Some(index) = &index {
        check_download_shards(dir, &index.files)?;
    }
    let stated = index.and_then(|index| index.total_size);
    let all = match stated {
        Some(bytes) => Some(bytes),
        None => {
            let path = dir.join("config.json");
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            let config: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| unmet(format!("{}: {e}", path.display())))?;
            // transformers renamed the key; checkpoints have either.
            let dtype = ["dtype", "torch_dtype"]
                .iter()
                .find_map(|key| config[key].as_str());
            match dtype {
                Some("float32") => Some(parameters * 4),
                Some("float16" | "bfloat16") => Some(parameters * 2),
                _ => None,
            }
        }
    };
    let present = bytes_of_weights(dir)?;
    Ok(all.map(|all| all.saturating_sub(present)))
}

/// Why `hf` failed, as far as its text tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Gated,
    BadToken,
    NoRevision,
    NoModel,
    DiskFull,
    Network,
    Other,
}

/// Reads the reason from the text of `hf`, which has no exit codes for it. The
/// phrases are those of huggingface_hub 0.34 (which prints the exception) and
/// 2.8 (one line per error).
fn classify(output: &str) -> Failure {
    let text = output.to_lowercase();
    let any = |phrases: &[&str]| phrases.iter().any(|phrase| text.contains(phrase));
    // A gated repository is also reported as one that cannot be found, and an
    // unknown repository can also carry "Invalid username or password".
    if any(&[
        "gatedrepoerror",
        "requires approval",
        "cannot access gated repo",
    ]) {
        Failure::Gated
    } else if any(&["revisionnotfounderror", "revision not found"]) {
        Failure::NoRevision
    } else if any(&["repositorynotfounderror", "repository not found"])
        || text.contains("model '") && text.contains("' not found")
    {
        Failure::NoModel
    } else if any(&[
        "invalid user token",
        "invalid credentials",
        "invalid username or password",
    ]) {
        Failure::BadToken
    } else if any(&["no space left on device", "not enough free disk space"]) {
        Failure::DiskFull
    } else if any(&[
        "name resolution",
        "internet connection",
        "connection",
        "timed out",
        "timeout",
        "offline",
        "unreachable",
    ]) {
        Failure::Network
    } else {
        Failure::Other
    }
}

/// The last line of `output` that says something, for an error message:
/// without terminal codes, without an access token, and not over 300
/// characters.
fn last_line(output: &str) -> String {
    let line = output
        .lines()
        .map(str::trim)
        .rfind(|line| !line.is_empty() && !line.contains("HF_DEBUG") && !line.contains("Hint:"))
        .unwrap_or("it printed no reason");
    let mut plain = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            // A colour code: ESC [ ... letter.
            chars.by_ref().find(char::is_ascii_alphabetic);
        } else if !c.is_control() {
            plain.push(c);
        }
    }
    let secrets = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].map(|name| std::env::var(name).ok());
    let plain = without_tokens(&plain, secrets.iter().flatten().map(String::as_str));
    plain.chars().take(300).collect()
}

/// `text` with every one of `secrets` and everything that looks like a hub
/// token (`hf_` and letters or digits) replaced.
fn without_tokens<'a>(text: &str, secrets: impl Iterator<Item = &'a str>) -> String {
    let mut text = text.to_string();
    for secret in secrets.map(str::trim).filter(|secret| !secret.is_empty()) {
        text = text.replace(secret, "***");
    }
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find("hf_") {
        let (before, token) = rest.split_at(at);
        let len = token
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(token.len());
        out.push_str(before);
        // Shorter ones are names such as `hf_transfer`.
        out.push_str(if len >= 20 { "***" } else { &token[..len] });
        rest = &token[len..];
    }
    out + rest
}

/// The end of what `pipe` gives, at most [`KEPT_OUTPUT`] bytes.
fn read_tail(mut pipe: impl Read) -> std::io::Result<String> {
    let mut kept = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = match pipe.read(&mut chunk) {
            Ok(0) => return Ok(String::from_utf8_lossy(&kept).into_owned()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        kept.extend_from_slice(&chunk[..n]);
        kept.drain(..kept.len().saturating_sub(KEPT_OUTPUT));
    }
}

/// The bytes the files in `dir` take. A file that cannot be read counts as
/// nothing: `hf` renames them while they are counted, and the number is only
/// shown.
fn bytes_in(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .flat_map(|entry| entry.metadata())
        .map(|meta| bytes_on_disk(&meta))
        .sum()
}

/// What a file takes on the disk. A download may set the length of a file
/// before it has the bytes.
#[cfg(unix)]
fn bytes_on_disk(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt as _;
    meta.blocks() * 512
}

#[cfg(not(unix))]
fn bytes_on_disk(meta: &std::fs::Metadata) -> u64 {
    meta.len()
}

fn progress_line(done: u64, expected: Option<u64>) -> String {
    match expected {
        Some(all) => format!("  {} of {} MiB", done / MIB, all.div_ceil(MIB)),
        None => format!("  {} MiB", done / MIB),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_taken_out_and_names_are_left() {
        let token = "hf_abcdefghijklmnopqrstuvwxyz01234567";
        let clean = |text: &str| without_tokens(text, ["other-secret", ""].into_iter());
        assert_eq!(clean(&format!("a {token}, b {token}")), "a ***, b ***");
        assert_eq!(clean("token=other-secret."), "token=***.");
        assert_eq!(
            clean("install hf_transfer or hf_xet"),
            "install hf_transfer or hf_xet"
        );
        assert_eq!(clean("ends in hf_"), "ends in hf_");
    }

    #[test]
    fn the_last_line_that_says_something_is_shown_without_colours() {
        let output = "Traceback\n\u{1b}[1m\u{1b}[31mError: no luck\u{1b}[0m\n\n\
                      \u{1b}[90mHint: set HF_DEBUG=1 as environment variable\u{1b}[0m\n";
        assert_eq!(last_line(output), "Error: no luck");
        assert_eq!(last_line("\n"), "it printed no reason");
        assert_eq!(last_line(&"x".repeat(1000)).len(), 300);
    }

    #[test]
    fn a_snapshot_names_its_commit_and_another_folder_none() {
        let commit = |path: &str| commit_of(Path::new(path)).map(str::to_string);
        assert_eq!(
            commit("/c/models--a--b/snapshots/0123abcd").as_deref(),
            Some("0123abcd")
        );
        assert_eq!(commit("/data/my-model"), None);
    }

    #[test]
    fn classify_covers_all_hf_failure_variants_and_gated_precedence() {
        // Gated repos (hf 0.34 and 2.8) take precedence even when "not found" also appears.
        assert_eq!(
            classify(
                "huggingface_hub.errors.GatedRepoError: 401 Client Error: Repository Not Found"
            ),
            Failure::Gated
        );
        assert_eq!(
            classify(
                "Error: Access to model 'org/x' requires approval and model 'org/x' not found"
            ),
            Failure::Gated
        );
        assert_eq!(
            classify("Cannot access gated repo for url https://huggingface.co/org/x"),
            Failure::Gated
        );

        // Bad token (hf 0.34 and 2.8).
        assert_eq!(
            classify("401 Client Error: Invalid user token."),
            Failure::BadToken
        );
        assert_eq!(
            classify("Error: Invalid credentials in Authorization header."),
            Failure::BadToken
        );
        assert_eq!(classify("Invalid username or password."), Failure::BadToken);

        // Missing revision (hf 0.34 and 2.8).
        assert_eq!(
            classify("huggingface_hub.errors.RevisionNotFoundError: 404"),
            Failure::NoRevision
        );
        assert_eq!(
            classify("Error: Revision not found for 'org/x'."),
            Failure::NoRevision
        );

        // Missing model (hf 0.34, 1.33, and 2.8), including huggingface_hub 1.33
        // HF_DEBUG=1 output that prints both Repository Not Found and
        // "Invalid username or password." on a 401 for an unknown repo.
        assert_eq!(
            classify("huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error"),
            Failure::NoModel
        );
        assert_eq!(
            classify(
                "huggingface_hub.errors.RepositoryNotFoundError: 401 Client Error.\n\
                 Repository Not Found for url: https://huggingface.co/org/no-such-model/resolve/main/config.json.\n\
                 Invalid username or password.\n"
            ),
            Failure::NoModel
        );
        assert_eq!(
            classify(
                "Error: Repository not found.\n\
                 If the repo is private, make sure you are authenticated and your token has the required permissions.\n"
            ),
            Failure::NoModel
        );
        assert_eq!(
            classify("Error: Access denied. This repository requires approval.\n"),
            Failure::Gated
        );
        assert_eq!(
            classify("Error: Repository Not Found for url."),
            Failure::NoModel
        );
        assert_eq!(
            classify("Error: Model 'org/missing' not found."),
            Failure::NoModel
        );

        // Disk full (OS / hf messages).
        assert_eq!(
            classify("OSError: [Errno 28] No space left on device"),
            Failure::DiskFull
        );
        assert_eq!(
            classify("Error: Not enough free disk space to download files."),
            Failure::DiskFull
        );

        // Network failures (DNS, offline, timeout, connection refused).
        assert_eq!(
            classify("Temporary failure in name resolution"),
            Failure::Network
        );
        assert_eq!(
            classify("No internet connection available"),
            Failure::Network
        );
        assert_eq!(
            classify("ConnectionError: Failed to establish a new connection"),
            Failure::Network
        );
        assert_eq!(
            classify("ReadTimeoutError: Read timed out."),
            Failure::Network
        );
        assert_eq!(
            classify("Request timeout while fetching file"),
            Failure::Network
        );
        assert_eq!(
            classify("LocalEntryNotFoundError: offline mode enabled"),
            Failure::Network
        );
        assert_eq!(classify("Network is unreachable"), Failure::Network);

        // Fallback for unrecognized errors.
        assert_eq!(classify("unexpected internal failure"), Failure::Other);
        assert_eq!(classify(""), Failure::Other);
    }

    #[test]
    fn from_args_refuses_revision_on_non_hub_model_and_bad_revision_names() {
        let local_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let err = HubModel::from_args(local_dir, Some("v1"))
            .err()
            .map(|e| e.to_string())
            .expect("revision on local dir must fail");
        assert!(err.contains("is not a hub id (org/name)"), "{err}");

        for not_hub in [Path::new("./local/dir"), Path::new("model.ft.gguf")] {
            let err = HubModel::from_args(not_hub, Some("v1"))
                .err()
                .map(|e| e.to_string())
                .expect("revision on non-hub path must fail");
            assert!(err.contains("is not a hub id (org/name)"), "{err}");
        }

        for bad in ["", "../main", "v1..v2", "bad rev", "v1:2", "a\\b"] {
            let err = HubModel::from_args(Path::new("org/tiny"), Some(bad))
                .err()
                .map(|e| e.to_string())
                .expect("bad revision must fail");
            assert!(
                err.contains("is not the name of a branch, a tag or a commit"),
                "{bad:?}: {err}"
            );
        }

        let ok = HubModel::from_args(Path::new("org/tiny"), Some("refs/pr/1"))
            .expect("valid revision")
            .expect("hub model");
        assert!(ok.has_revision());
        assert_eq!(ok.id(), "org/tiny");
    }

    #[test]
    fn local_index_allows_spaces_and_plus_while_download_paths_refuse_them() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-hub-local-shards-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");
        std::fs::write(dir.join("config.json"), r#"{"dtype":"float16"}"#).expect("write config");
        std::fs::write(
            dir.join(INDEX_FILE),
            r#"{"weight_map":{"a":"shard 1.safetensors","b":"shard+2.safetensors"}}"#,
        )
        .expect("write index");

        let index = read_index(&dir)
            .expect("local index with space and plus must load")
            .expect("index present");
        assert_eq!(index.files, ["shard 1.safetensors", "shard+2.safetensors"]);

        // Both real download call paths (`bytes_to_fetch` and `HubModel::fetch_weights`)
        // refuse unsafe shard names before any `hf` invocation.
        let model = HubModel::from_args(Path::new("org/tiny"), None)
            .expect("hub args")
            .expect("hub model");
        for unsafe_name in [
            "-flag.safetensors",
            "*.safetensors",
            "pytorch_model.bin",
            ".hidden.safetensors",
            "shard 1.safetensors",
            "shard+2.safetensors",
        ] {
            std::fs::write(
                dir.join(INDEX_FILE),
                format!(r#"{{"weight_map":{{"a":{unsafe_name:?}}}}}"#),
            )
            .expect("write unsafe index");
            let err_bytes = bytes_to_fetch(&dir, 100)
                .expect_err("bytes_to_fetch must refuse unsafe shard name")
                .to_string();
            assert!(
                err_bytes.contains("is not the name of a safetensors file"),
                "{unsafe_name}: {err_bytes}"
            );
            let err_fetch = model
                .fetch_weights(&dir, None)
                .expect_err("fetch_weights must refuse unsafe shard name")
                .to_string();
            assert!(
                err_fetch.contains("is not the name of a safetensors file"),
                "{unsafe_name}: {err_fetch}"
            );
        }

        // A valid hub shard name passes `bytes_to_fetch`.
        std::fs::write(
            dir.join(INDEX_FILE),
            r#"{"metadata":{"total_size":128},"weight_map":{"a":"model-00001-of-00002.safetensors"}}"#,
        )
        .expect("write valid index");
        assert_eq!(bytes_to_fetch(&dir, 100).expect("valid index"), Some(128));

        // Path traversal is still refused locally.
        std::fs::write(
            dir.join(INDEX_FILE),
            r#"{"weight_map":{"a":"../escape.safetensors"}}"#,
        )
        .expect("write traversal index");
        assert!(read_index(&dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
