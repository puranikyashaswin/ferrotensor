//! Turns a `--model` argument into a model directory: a path, or a Hugging
//! Face model id that is already in the local Hugging Face cache.

use crate::{unmet, Result};
use ferrotensor_hub::{FerrotensorHub, HubError};
use ferrotensor_loader::pack::PackFile;
use ferrotensor_loader::{Lfm2Config, ModelLoader, Tokenizer, WeightsContext};
use std::path::{Path, PathBuf};
use std::sync::Once;

/// The directory `--model arg` names. An existing directory wins; otherwise
/// an id such as `HuggingFaceTB/SmolLM2-135M` resolves to its cached
/// snapshot, announced once on stderr. Nothing is downloaded.
///
/// # Errors
///
/// When `arg` is no directory and either not an id, an id that is not
/// cached, or an id whose snapshot has no `config.json`.
pub fn resolve_model(arg: &Path) -> Result<PathBuf> {
    if is_gguf_file(arg) {
        return Err(unmet(format!(
            "{} is a GGUF file, and this command needs a model directory with config.json and safetensors files",
            arg.display()
        )));
    }
    resolve_in(arg, &FerrotensorHub::new())
}

/// Whether `arg` is a regular file that starts with the GGUF magic.
fn is_gguf_file(arg: &Path) -> bool {
    arg.is_file() && PackFile::looks_like_gguf(arg)
}

/// Whether `arg` has a `.gguf` file extension (such as `.gguf` or `.ft.gguf`).
pub fn has_gguf_extension(arg: &Path) -> bool {
    arg.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// What `--model` names for a command that loads a model: a directory, or a
/// FerroPack file, which holds the weights, the config and the tokenizer.
pub enum ModelSource {
    /// A model directory, or the cached snapshot of a Hugging Face id.
    Dir(PathBuf),
    /// A FerroPack (`.ft.gguf`) file, opened and checked.
    Pack(PackFile),
}

/// Opens what `--model arg` names. An existing directory wins; a regular
/// file that starts with the GGUF magic is opened as a FerroPack file,
/// whatever its extension; anything else is a Hugging Face id, as for
/// [`resolve_model`].
///
/// # Errors
///
/// As [`resolve_model`], and for a file that is not a valid FerroPack file
/// (exit code 2, before any GPU is opened).
pub fn open_model(arg: &Path) -> Result<ModelSource> {
    if is_gguf_file(arg) {
        return PackFile::open(arg).map(ModelSource::Pack).map_err(|e| {
            unmet(format!(
                "cannot open the FerroPack file {}: {e}",
                arg.display()
            ))
        });
    }
    resolve_model(arg).map(ModelSource::Dir)
}

impl ModelSource {
    /// The directory or file, for messages.
    pub fn path(&self) -> &Path {
        match self {
            Self::Dir(dir) => dir,
            Self::Pack(pack) => pack.path(),
        }
    }

    /// What messages name for the config: `config.json` of the directory, or
    /// the pack file.
    pub fn config_label(&self) -> PathBuf {
        match self {
            Self::Dir(dir) => dir.join("config.json"),
            Self::Pack(pack) => pack.path().to_path_buf(),
        }
    }

    /// The model's config, checked. A pack's config comes from its tail, and
    /// every tensor of the pack has to have the shape it gives.
    ///
    /// # Errors
    ///
    /// Exit code 2: no config, an invalid one, or a pack that disagrees with
    /// it.
    pub fn config(&self) -> Result<Lfm2Config> {
        match self {
            Self::Dir(dir) => {
                let path = dir.join("config.json");
                ModelLoader::load_config(&path)
                    .map_err(|e| unmet(format!("cannot read {}: {e}", path.display())))
            }
            Self::Pack(pack) => {
                let origin = pack.path();
                let bytes = pack
                    .blob("config.json")
                    .map_err(|e| {
                        unmet(format!(
                            "cannot read config.json of {}: {e}",
                            origin.display()
                        ))
                    })?
                    .ok_or_else(|| unmet(format!("{} holds no config.json", origin.display())))?;
                let config = ModelLoader::config_from_bytes(origin, bytes).map_err(|e| {
                    unmet(format!(
                        "cannot read config.json of {}: {e}",
                        origin.display()
                    ))
                })?;
                pack.check_config(&config)
                    .map_err(|e| unmet(e.to_string()))?;
                Ok(config)
            }
        }
    }

    /// The tokenizer: `tokenizer.json` of the directory, or the one in the
    /// tail of the pack.
    ///
    /// # Errors
    ///
    /// When it is missing or invalid.
    pub fn tokenizer(&self) -> Result<Tokenizer> {
        match self {
            Self::Dir(dir) => {
                let path = dir.join("tokenizer.json");
                Ok(Tokenizer::from_file(&path)
                    .map_err(|e| format!("cannot load {}: {e}", path.display()))?)
            }
            Self::Pack(pack) => {
                let origin = pack.path();
                let text = |name: &str| -> Result<Option<&str>> {
                    pack.blob(name)
                        .map_err(|e| unmet(format!("{}: {e}", origin.display())))?
                        .map(|bytes| {
                            std::str::from_utf8(bytes).map_err(|e| {
                                unmet(format!(
                                    "{}: {name} is not UTF-8 text: {e}",
                                    origin.display()
                                ))
                            })
                        })
                        .transpose()
                };
                let tokenizer = text("tokenizer.json")?.ok_or_else(|| {
                    unmet(format!("{} holds no tokenizer.json", origin.display()))
                })?;
                let config = text("tokenizer_config.json")?;
                let model_config = text("config.json")?;
                let (jinja, jinja_failed) = match text("chat_template.jinja") {
                    Ok(t) => (t, false),
                    Err(e) => {
                        eprintln!(
                            "warning: cannot read chat_template.jinja of {}: {e}",
                            origin.display()
                        );
                        (None, true)
                    }
                };
                if config.is_none() {
                    eprintln!(
                        "note: {} holds no tokenizer_config.json (it was written by an older ferrotensor), so the beginning-of-text and end-of-sequence tokens fall back to config.json and the vocabulary",
                        origin.display()
                    );
                }
                let tok = Tokenizer::from_json_text_with_config_and_templates(
                    origin,
                    tokenizer,
                    config,
                    model_config,
                    jinja,
                    pack.chat_template(),
                    pack.add_bos_token(),
                )
                .map_err(|e| {
                    unmet(format!(
                        "cannot load the tokenizer of {}: {e}",
                        origin.display()
                    ))
                })?;
                Ok(if jinja_failed {
                    tok.without_released_chat_template()
                } else {
                    tok
                })
            }
        }
    }

    /// The weights, mapped. Consumes the source: a pack moves into the
    /// returned context.
    ///
    /// # Errors
    ///
    /// When the directory holds no readable weights.
    pub fn into_weights(self) -> Result<WeightsContext> {
        let mut weights = WeightsContext::new();
        match self {
            Self::Dir(dir) => {
                weights.load_model_dir(&dir).map_err(|e| {
                    let unfinished = if dir.join(crate::pretrain::INIT_DIR).is_dir() {
                        "; it is an unfinished `pretrain` run: `pretrain --resume` with the run's flags continues it and writes model.safetensors, and with --max-steps at or below the step it saved (training_state.json) it writes the saved weights without training further"
                    } else {
                        ""
                    };
                    format!("cannot load weights from {}: {e}{unfinished}", dir.display())
                })?;
            }
            Self::Pack(pack) => weights.load_pack(pack),
        }
        Ok(weights)
    }
}

fn resolve_in(arg: &Path, hub: &FerrotensorHub) -> Result<PathBuf> {
    if arg.is_dir() {
        return Ok(arg.to_path_buf());
    }
    if has_gguf_extension(arg) {
        return Err(unmet(format!(
            "model file {} does not exist",
            arg.display()
        )));
    }
    if let Some(id) = arg.to_str().filter(|text| is_model_id(text)) {
        return resolve_cached_id(id, hub, true);
    }
    if let Some(id) = arg.to_str().filter(|text| is_single_segment_id(text)) {
        if let Some(snapshot) = resolve_cached_optional(id, hub)? {
            return Ok(snapshot);
        }
    }
    Err(unmet(format!(
        "model directory {} does not exist",
        arg.display()
    )))
}

fn finish_snapshot(id: &str, snapshot: PathBuf) -> Result<PathBuf> {
    if !snapshot.join("config.json").is_file() {
        return Err(unmet(format!(
            "snapshot {} of {id} has no config.json, so the download looks incomplete; \
             run `hf download {id}` again",
            snapshot.display()
        )));
    }
    // `finetune` resolves the model to plan and again to load it.
    static ANNOUNCED: Once = Once::new();
    ANNOUNCED.call_once(|| eprintln!("model: {id} ({})", snapshot.display()));
    Ok(snapshot)
}

fn resolve_cached_id(id: &str, hub: &FerrotensorHub, require_cached: bool) -> Result<PathBuf> {
    match hub.find_latest_snapshot(id) {
        Ok(snapshot) => finish_snapshot(id, snapshot),
        Err(HubError::ModelNotFound(_)) if require_cached => Err(unmet(format!(
            "model {id} is not in the Hugging Face cache {}; download it with \
             `hf download {id}` (older installs: `huggingface-cli download {id}`)",
            hub.cache_dir().display()
        ))),
        Err(e) => Err(e.into()),
    }
}

fn resolve_cached_optional(id: &str, hub: &FerrotensorHub) -> Result<Option<PathBuf>> {
    match hub.find_latest_snapshot(id) {
        Ok(snapshot) => finish_snapshot(id, snapshot).map(Some),
        Err(HubError::ModelNotFound(_)) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Whether `part` is made of the characters Hugging Face allows in one segment
/// of a repository name.
fn is_id_segment(part: &str) -> bool {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    !part.is_empty() && part.chars().all(allowed)
}

/// Whether `arg` is `org/name`, each part made of the characters Hugging Face
/// allows in a repository name.
fn is_model_id(arg: &str) -> bool {
    !arg.starts_with('.')
        && arg
            .split_once('/')
            .is_some_and(|(org, name)| is_id_segment(org) && is_id_segment(name))
}

/// Whether `arg` is a single-segment Hugging Face repository name such as
/// `gpt2` (stored in the cache as `models--gpt2`).
fn is_single_segment_id(arg: &str) -> bool {
    !arg.starts_with('.') && !arg.contains('/') && is_id_segment(arg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unmet;

    #[test]
    fn ids_are_two_plain_segments() {
        for id in ["HuggingFaceTB/SmolLM2-135M", "a/b", "org_1/name.v2-x"] {
            assert!(is_model_id(id), "{id}");
        }
        for not_id in [
            "./a/b", "/a/b", "a/b/c", "a", "a/", "/a", "~/x", "a\\b", "a/b c", "../a", "", "/",
        ] {
            assert!(!is_model_id(not_id), "{not_id}");
        }
    }

    #[test]
    fn an_existing_directory_is_returned_unchanged() {
        let hub = FerrotensorHub::with_cache_dir(PathBuf::from("no-such-cache"));
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(resolve_in(dir, &hub).ok().as_deref(), Some(dir));
    }

    #[test]
    fn an_uncached_id_names_the_cache_and_the_download_command() {
        let hub = FerrotensorHub::with_cache_dir(PathBuf::from("no-such-cache"));
        let err = resolve_in(Path::new("org/name"), &hub).err();
        let err = err.as_deref().map(|e| (e.is::<Unmet>(), e.to_string()));
        assert_eq!(
            err,
            Some((
                true,
                "model org/name is not in the Hugging Face cache no-such-cache; download it \
                 with `hf download org/name` (older installs: `huggingface-cli download org/name`)"
                    .to_string()
            ))
        );
    }

    #[test]
    fn a_missing_path_keeps_the_directory_error() {
        let hub = FerrotensorHub::with_cache_dir(PathBuf::from("no-such-cache"));
        let err = resolve_in(Path::new("./a/b"), &hub).err();
        assert_eq!(
            err.map(|e| e.to_string()).as_deref(),
            Some("model directory ./a/b does not exist")
        );
    }

    #[test]
    fn single_segment_cached_id_resolves_via_models_folder() -> Result<()> {
        let cache = std::env::temp_dir().join(format!(
            "ferrotensor-model-id-single-{}",
            std::process::id()
        ));
        if cache.exists() {
            std::fs::remove_dir_all(&cache)?;
        }
        let snap = cache.join("models--gpt2").join("snapshots").join("rev1");
        std::fs::create_dir_all(&snap)?;
        std::fs::write(snap.join("config.json"), "{}")?;

        let hub = FerrotensorHub::with_cache_dir(cache.clone());
        assert_eq!(resolve_in(Path::new("gpt2"), &hub)?, snap);

        // An uncached single-segment name still reports a missing directory.
        let err = resolve_in(Path::new("not-cached-model"), &hub).err();
        assert_eq!(
            err.map(|e| e.to_string()).as_deref(),
            Some("model directory not-cached-model does not exist")
        );

        // Missing .gguf paths report a missing model file, not a cache miss.
        for missing in ["none.ft.gguf", "qwen4/typo.ft.gguf"] {
            let err = resolve_in(Path::new(missing), &hub).err();
            assert_eq!(
                err.map(|e| e.to_string()),
                Some(format!("model file {missing} does not exist"))
            );
        }

        std::fs::remove_dir_all(&cache)?;
        Ok(())
    }

    fn write_minimal_pack(
        path: &Path,
        gguf_chat_template: Option<&str>,
        blobs: &[(&str, &[u8])],
    ) -> Result<()> {
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let build_header = |tail_offset: u64, tail_size: u64| {
            let kv_count = 5u64 + u64::from(gguf_chat_template.is_some());
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&kv_count.to_le_bytes());
            push_str(&mut b, "ferrotensor.format");
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(&mut b, "ferropack");
            push_str(&mut b, "ferrotensor.version");
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            push_str(&mut b, "ferrotensor.min_reader");
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            push_str(&mut b, "ferrotensor.tail.offset");
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&tail_offset.to_le_bytes());
            push_str(&mut b, "ferrotensor.tail.size");
            b.extend_from_slice(&10u32.to_le_bytes());
            b.extend_from_slice(&tail_size.to_le_bytes());
            if let Some(tpl) = gguf_chat_template {
                push_str(&mut b, "tokenizer.chat_template");
                b.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut b, tpl);
            }
            let aligned = b.len().next_multiple_of(32);
            b.resize(aligned, 0);
            b
        };
        let tail_offset = build_header(0, 0).len() as u64;
        let mut index_bytes = Vec::new();
        for _ in 0..4 {
            let mut cursor = tail_offset + 48 + index_bytes.len() as u64;
            let entries: Vec<serde_json::Value> = blobs
                .iter()
                .map(|(name, data)| {
                    let off = cursor;
                    cursor += data.len() as u64;
                    serde_json::json!({
                        "name": name,
                        "role": "blob",
                        "store": "tail",
                        "offset": off,
                        "bytes": data.len(),
                        "layout": "raw",
                        "dtype": "u8",
                        "shape": [data.len()],
                        "required": false
                    })
                })
                .collect();
            let next = serde_json::to_vec(&serde_json::json!({ "entries": entries }))?;
            if next.len() == index_bytes.len() {
                index_bytes = next;
                break;
            }
            index_bytes = next;
        }
        let payload_len: usize = blobs.iter().map(|(_, d)| d.len()).sum();
        let tail_size = (48 + index_bytes.len() + payload_len) as u64;
        let mut out = build_header(tail_offset, tail_size);
        out.extend_from_slice(b"FTPK");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&48u64.to_le_bytes());
        out.extend_from_slice(&(index_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&tail_offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&index_bytes);
        for (_, data) in blobs {
            out.extend_from_slice(data);
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    #[test]
    fn pack_with_invalid_utf8_chat_template_jinja_falls_back_to_builtin_template() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-model-id-pack-jinja-{}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;

        let mut tok_json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        tok_json["model"]["vocab"]["<|im_start|>"] = serde_json::json!(259);
        tok_json["model"]["vocab"]["<|im_end|>"] = serde_json::json!(260);
        let tok_text = tok_json.to_string();
        let cfg_text = serde_json::json!({
            "bos_token": "<|im_start|>",
            "eos_token": "<|im_end|>",
            "chat_template": "COMPETING_CONFIG:{{ messages[0].content }}"
        })
        .to_string();

        // 1. Invalid UTF-8 chat_template.jinja must fall back to built-in ChatML,
        //    never silently switching to tokenizer_config.json or GGUF metadata.
        let bad_pack = dir.join("bad_jinja.ft.gguf");
        write_minimal_pack(
            &bad_pack,
            Some("COMPETING_GGUF:{{ messages[0].content }}"),
            &[
                ("tokenizer.json", tok_text.as_bytes()),
                ("tokenizer_config.json", cfg_text.as_bytes()),
                ("chat_template.jinja", &[0xff_u8, 0xfe_u8]),
            ],
        )?;
        let tok = open_model(&bad_pack)?.tokenizer()?;
        assert!(!tok.has_released_chat_template());
        let bad_rendered = tok.decode(&tok.encode_chat(None, "hello")?)?;
        assert_eq!(
            bad_rendered,
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        );

        // 2. Valid UTF-8 chat_template.jinja wins over competing config and GGUF templates.
        let good_pack = dir.join("good_jinja.ft.gguf");
        write_minimal_pack(
            &good_pack,
            Some("COMPETING_GGUF:{{ messages[0].content }}"),
            &[
                ("tokenizer.json", tok_text.as_bytes()),
                ("tokenizer_config.json", cfg_text.as_bytes()),
                (
                    "chat_template.jinja",
                    b"PACK_JINJA:{{ messages[0].content }}",
                ),
            ],
        )?;
        let good_tok = open_model(&good_pack)?.tokenizer()?;
        assert!(good_tok.has_released_chat_template());
        let good_rendered = good_tok.decode(&good_tok.encode_chat(None, "hello")?)?;
        assert_eq!(good_rendered, "PACK_JINJA:hello");

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
