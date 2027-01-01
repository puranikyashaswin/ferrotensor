//! The model card `ferrotensor finetune` writes as `README.md` of the merged
//! model, in the form the Hugging Face hub reads: front matter with the base
//! model, its licence and tags, then what the run used and what it measured.
//!
//! Everything in it comes from the run: the settings as they were when it
//! ended, the losses from its log. What was not measured says so.

use crate::{unmet, Result, TrainArgs};
use ferrotensor_trainer::checkpoint::{LoraMetadata, TrainingState};
use std::path::Path;

const NOT_MEASURED: &str = "not measured";

/// The tag by which `finetune` knows a merged directory it wrote.
const TAG: &str = "ferrotensor";

/// How many optimizer steps a run took of those it had planned.
pub(crate) struct Steps {
    /// Steps that changed the weights.
    pub(crate) taken: usize,
    /// Steps left out because a gradient was not a finite number.
    pub(crate) skipped: u64,
    pub(crate) planned: usize,
    /// Whether `--patience` ended the run.
    pub(crate) stopped_early: bool,
}

impl Steps {
    /// Says where every planned step went. The plan counts every sequence, and
    /// training leaves out those of one input token, so the last step may not
    /// exist.
    fn describe(&self) -> String {
        let mut text = format!("{} taken of {} planned", self.taken, self.planned);
        if self.skipped > 0 {
            text.push_str(&format!(
                "; {} skipped because the gradient was not a finite number",
                self.skipped
            ));
        }
        let gone = self.taken as u64 + self.skipped;
        let rest = (self.planned as u64).saturating_sub(gone);
        if rest > 0 {
            text.push_str(&if self.stopped_early {
                format!("; {rest} not reached because the held-out loss stopped falling")
            } else {
                format!("; {rest} not reached because the rows did not fill them")
            });
        }
        text
    }
}

/// What a training run used, as it stood when the run ended.
#[derive(Debug, Default)]
pub(crate) struct RunUsed {
    /// Adapter name and backend.
    pub(crate) gpu: String,
    /// Examples the run trained on.
    pub(crate) examples: usize,
    /// Held-out examples that were measured; `None` without any.
    pub(crate) held_out_examples: Option<usize>,
    /// Supervised rows skipped because their prompt did not fit `--seq-len`.
    pub(crate) dropped_long: usize,
    /// Supervised rows skipped because their prompt or response was empty.
    pub(crate) dropped_empty: usize,
    /// The settings, by the name the card gives them.
    pub(crate) settings: Vec<(&'static str, String)>,
    /// Whether the tokenizer has a chat template, so that `chat` takes the
    /// model.
    pub(crate) chat: bool,
    /// Commands to go on with, for the end of the run.
    pub(crate) next: Vec<String>,
}

impl RunUsed {
    /// The settings of a run from the arguments it trained with, `state` at
    /// its last step and the metadata of its adapter.
    pub(crate) fn settings_of(
        args: &TrainArgs,
        state: &TrainingState,
        adapter: &LoraMetadata,
        warmup: usize,
        examples: usize,
        steps: &Steps,
    ) -> Vec<(&'static str, String)> {
        let on = |flag: bool| if flag { "on" } else { "off" }.to_string();
        let mut rows = vec![
            ("Task", state.task.clone()),
            ("Training examples", examples.to_string()),
            ("Optimizer steps", steps.describe()),
            ("Batch size", state.batch_size.to_string()),
            ("Gradient accumulation", state.grad_accum_steps.to_string()),
            (
                "Sequence length",
                format!("{} tokens at most", state.sequence_length),
            ),
            (
                "Learning rate",
                format!(
                    "{}, {warmup} warmup steps, then cosine decay to a tenth",
                    state.lr
                ),
            ),
            (
                "Optimizer",
                format!(
                    "AdamW, beta2 {}, weight decay {}",
                    args.adam_beta2, args.weight_decay
                ),
            ),
            (
                "Gradient clipping",
                format!("global norm {}", args.grad_clip),
            ),
            ("Seed", state.seed.to_string()),
            ("LoRA rank", adapter.rank.to_string()),
            ("LoRA alpha", adapter.alpha.to_string()),
            ("LoRA targets", adapter.target_modules.join(", ")),
        ];
        if args.rslora {
            rows.push((
                "rsLoRA",
                "on; the alpha above already holds the factor sqrt(rank)".to_string(),
            ));
        }
        if let Some(ratio) = args.lora_plus_ratio {
            rows.push(("LoRA+ ratio", ratio.to_string()));
        }
        if args.lora_init == crate::lora_variants::LoraInit::Pissa {
            rows.push(("LoRA start", "PiSSA".to_string()));
        }
        let weights = match (
            args.model.q4_weights,
            args.model.q8_weights,
            args.model.f32_weights,
        ) {
            (true, _, _) => "4-bit",
            (_, true, _) => "8-bit",
            (_, _, true) => "f32",
            _ => "f16",
        };
        rows.push(("Base weights while training", weights.to_string()));
        rows.push(("Block checkpointing", on(args.checkpoint_blocks)));
        if let Some(template) = &adapter.chat_template {
            rows.push(("Chat template", template.clone()));
        }
        rows
    }
}

/// The licence a base model states in the front matter of its card.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Licence {
    /// The hub's identifiers, mostly one.
    ids: Vec<String>,
    /// `license_name`, for a licence the hub has no identifier for.
    name: Option<String>,
    /// `license_link`.
    link: Option<String>,
}

impl Licence {
    /// Reads the licence from `README.md` in `dir`; empty when there is no
    /// such file or it states none.
    ///
    /// # Errors
    ///
    /// When the file exists and cannot be read.
    pub(crate) fn of_model(dir: &Path) -> Result<Self> {
        let path = dir.join("README.md");
        if !path.is_file() {
            return Ok(Self::default());
        }
        let bytes =
            std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Ok(Self::from_card(&String::from_utf8_lossy(&bytes)))
    }

    /// Reads the top-level `license` keys of a card's front matter, which are
    /// plain scalars or a list of them.
    fn from_card(card: &str) -> Self {
        let mut found = Self::default();
        let mut lines = card.trim_start_matches('\u{feff}').lines();
        if lines.next().map(str::trim_end) != Some("---") {
            return found;
        }
        let mut in_list = false;
        for line in lines.take_while(|line| line.trim_end() != "---") {
            let trimmed = line.trim_start();
            if in_list {
                if let Some(item) = trimmed.strip_prefix("- ") {
                    found.ids.extend(scalar(item));
                    continue;
                }
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
            }
            in_list = false;
            // An indented key belongs to something else.
            if line.starts_with(char::is_whitespace) {
                continue;
            }
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            match scalar(key).as_deref() {
                Some("license") => match scalar_list(value) {
                    Some(ids) => found.ids.extend(ids),
                    None => {
                        found.ids.extend(scalar(value));
                        in_list = found.ids.is_empty();
                    }
                },
                Some("license_name") => found.name = scalar(value),
                Some("license_link") => found.link = scalar(value),
                _ => {}
            }
        }
        found
    }

    /// For the text of the card.
    fn describe(&self) -> String {
        if self.ids.is_empty() {
            return "not stated in the files of the base model; look it up before you share this model"
                .to_string();
        }
        let mut text = code(&self.ids.join(", "));
        if let Some(name) = &self.name {
            text.push_str(&format!(" ({})", code(name)));
        }
        text
    }
}

/// A YAML scalar without its quotes or trailing comment; `None` when empty.
fn scalar(value: &str) -> Option<String> {
    let value = strip_comment(value).trim();
    let quoted = ['"', '\'']
        .iter()
        .find_map(|&q| value.strip_prefix(q)?.strip_suffix(q));
    let value = quoted.unwrap_or(value).trim();
    (!value.is_empty()).then(|| value.to_string())
}

/// The ids of an inline list such as `[mit, apache-2.0]`, or `None` when the
/// value is not one.
fn scalar_list(value: &str) -> Option<Vec<String>> {
    let value = strip_comment(value).trim();
    let inner = value.strip_prefix('[')?.strip_suffix(']')?;
    Some(inner.split(',').filter_map(scalar).collect())
}

/// `value` without a trailing `#` comment that follows whitespace outside
/// quotes.
fn strip_comment(value: &str) -> &str {
    let mut quote = None;
    let mut escaped = false;
    let mut after_space = false;
    for (index, c) in value.char_indices() {
        match quote {
            Some('"') => {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    quote = None;
                }
                after_space = false;
                continue;
            }
            Some(_) => {
                if c == '\'' {
                    quote = None;
                }
                after_space = false;
                continue;
            }
            None => {}
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '#' if after_space => return &value[..index],
            _ => {}
        }
        after_space = c.is_whitespace();
    }
    value
}

/// The model that was fine-tuned.
#[derive(Debug)]
pub(crate) struct BaseModel {
    /// Hub id, or the name of a local directory.
    pub(crate) name: String,
    /// The commit, when the files came from the hub's cache.
    pub(crate) commit: Option<String>,
    pub(crate) licence: Licence,
}

impl BaseModel {
    /// Reads where the model in `dir` comes from off its place in the hub's
    /// cache, `models--<org>--<name>/snapshots/<commit>`. Any other directory
    /// is a local one, named without its path: the card is made to be shared.
    ///
    /// # Errors
    ///
    /// When the model's own card cannot be read.
    pub(crate) fn of_dir(dir: &Path) -> Result<Self> {
        let licence = Licence::of_model(dir)?;
        let commit = crate::hub_download::commit_of(dir);
        let folder = dir
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name);
        let id = folder
            .and_then(|name| name.to_str()?.strip_prefix("models--"))
            .map(|name| name.replacen("--", "/", 1));
        if let (Some(commit), Some(id)) = (commit, id) {
            return Ok(Self {
                name: id,
                commit: Some(commit.to_string()),
                licence,
            });
        }
        // `.` and `..` have no name of their own.
        let full = std::fs::canonicalize(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
        Ok(Self {
            name: file_name(&full),
            commit: None,
            licence,
        })
    }
}

impl BaseModel {
    /// The model in a pack file, which is named without its path.
    pub(crate) fn of_pack(file: &Path) -> Self {
        Self {
            name: file_name(file),
            commit: None,
            licence: Licence::default(),
        }
    }
}

/// A data file: its name without the path, and its digest.
#[derive(Debug)]
pub(crate) struct DataFile {
    name: String,
    pub(crate) sha256: String,
}

impl DataFile {
    /// Reads and hashes `path`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read.
    pub(crate) fn read(path: &Path) -> Result<Self> {
        Ok(Self {
            name: file_name(path),
            sha256: crate::sha256::file_sha256(path)?,
        })
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || "unnamed".to_string(),
        |n| n.to_string_lossy().into_owned(),
    )
}

/// The losses of a run, from the log it keeps over every stop and resume.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct LoggedLosses {
    /// The held-out loss before the first step.
    pub(crate) held_out_before: Option<f64>,
    /// The first and the last training loss logged.
    pub(crate) training: Option<(f64, f64)>,
}

impl LoggedLosses {
    /// Reads `metrics.jsonl` in `out`.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or a line does not parse.
    pub(crate) fn read(out: &Path) -> Result<Self> {
        let path = out.join("metrics.jsonl");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Self::parse(&text).map_err(|e| format!("{}: {e}", path.display()).into())
    }

    fn parse(text: &str) -> serde_json::Result<Self> {
        let mut losses = Self::default();
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            let row: serde_json::Value = serde_json::from_str(line)?;
            // A resumed run measures again where it starts; only step 0 is
            // the untrained model.
            if row["step"] == 0 && losses.held_out_before.is_none() {
                losses.held_out_before = row["eval_loss"].as_f64();
            }
            if let Some(loss) = row["loss"].as_f64() {
                let first = losses.training.map_or(loss, |(first, _)| first);
                losses.training = Some((first, loss));
            }
        }
        Ok(losses)
    }
}

/// Everything the card says.
pub(crate) struct Card<'a> {
    pub(crate) base: &'a BaseModel,
    pub(crate) data: &'a DataFile,
    pub(crate) held_out_data: Option<&'a DataFile>,
    pub(crate) used: &'a RunUsed,
    pub(crate) losses: LoggedLosses,
    /// The held-out loss of the adapter that was merged.
    pub(crate) held_out_after: Option<f32>,
    /// The step whose adapter `--keep-best` kept.
    pub(crate) kept_step: Option<usize>,
}

impl Card<'_> {
    /// The text of `README.md`.
    pub(crate) fn render(&self) -> String {
        let base = self.base;
        let mut lines = vec!["---".to_string()];
        if base.commit.is_some() {
            lines.push(format!("base_model: {}", yaml(&base.name)));
            lines.push("base_model_relation: finetune".to_string());
        }
        match base.licence.ids.as_slice() {
            [] => {}
            [one] => lines.push(format!("license: {}", yaml(one))),
            several => {
                lines.push("license:".to_string());
                lines.extend(several.iter().map(|id| format!("- {}", yaml(id))));
            }
        }
        for (key, value) in [
            ("license_name", &base.licence.name),
            ("license_link", &base.licence.link),
        ] {
            if let Some(value) = value {
                lines.push(format!("{key}: {}", yaml(value)));
            }
        }
        lines.push("tags:".to_string());
        lines.extend([TAG, "lora"].map(|tag| format!("- {tag}")));
        lines.push("---".to_string());

        let short = base.name.rsplit('/').next().unwrap_or(&base.name);
        lines.push(String::new());
        lines.push(format!("# {} fine-tuned", plain(short)));
        lines.push(String::new());
        lines.push(
            "A LoRA adapter was trained on the base model below and merged into its weights."
                .to_string(),
        );

        table(
            &mut lines,
            "Base model",
            &[
                (
                    "Model",
                    if base.commit.is_some() {
                        format!("[{0}](https://huggingface.co/{0})", base.name)
                    } else {
                        format!("{} (a local directory)", code(&base.name))
                    },
                ),
                (
                    "Revision",
                    base.commit.as_deref().map_or_else(
                        || "unknown: the files did not come from the hub's cache".to_string(),
                        code,
                    ),
                ),
                ("Licence", base.licence.describe()),
            ],
        );

        let loss = |value: Option<f64>| {
            value
                .filter(|v| v.is_finite())
                .map_or_else(|| NOT_MEASURED.to_string(), |v| format!("{v:.4}"))
        };
        let after = self.held_out_after.map(f64::from);
        let mut results = vec![
            (
                "Held-out loss before training",
                loss(self.losses.held_out_before),
            ),
            ("Held-out loss after training", loss(after)),
            (
                "Held-out examples",
                self.used
                    .held_out_examples
                    .map_or_else(|| "none".to_string(), |n| n.to_string()),
            ),
            (
                "Training loss, first logged",
                loss(self.losses.training.map(|(first, _)| first)),
            ),
            (
                "Training loss, last logged",
                loss(self.losses.training.map(|(_, last)| last)),
            ),
            ("Task scores", NOT_MEASURED.to_string()),
        ];
        if let Some(step) = self.kept_step {
            results.push((
                "Weights kept",
                format!("those of step {step}, which had the lowest held-out loss"),
            ));
        }
        table(&mut lines, "Results", &results);

        let mut data = vec![
            ("Training file", code(&self.data.name)),
            ("SHA-256", code(&self.data.sha256)),
        ];
        if let Some(file) = self.held_out_data {
            data.push(("Held-out file", code(&file.name)));
            data.push(("SHA-256 of the held-out file", code(&file.sha256)));
        } else if let Some(rows) = self.used.held_out_examples {
            data.push((
                "Held-out rows",
                format!("{rows} of the training file, spread evenly over it and not trained on"),
            ));
        }
        let mut skipped = Vec::new();
        if self.used.dropped_long > 0 {
            let noun = if self.used.dropped_long == 1 {
                "row"
            } else {
                "rows"
            };
            skipped.push(format!(
                "{} {noun} whose prompt did not fit --seq-len",
                self.used.dropped_long
            ));
        }
        if self.used.dropped_empty > 0 {
            let noun = if self.used.dropped_empty == 1 {
                "row"
            } else {
                "rows"
            };
            skipped.push(format!(
                "{} {noun} (empty, or only one token)",
                self.used.dropped_empty
            ));
        }
        if !skipped.is_empty() {
            data.push(("Skipped rows", skipped.join("; ")));
        }
        table(&mut lines, "Data", &data);
        let settings: Vec<_> = self
            .used
            .settings
            .iter()
            .map(|(name, value)| (*name, plain(value)))
            .collect();
        table(&mut lines, "Settings", &settings);
        table(
            &mut lines,
            "Software and hardware",
            &[
                ("Ferrotensor", env!("CARGO_PKG_VERSION").to_string()),
                ("GPU (backend)", plain(&self.used.gpu)),
            ],
        );
        lines.push(String::new());
        lines.join("\n")
    }
}

/// Whether `card` is one that [`Card::render`] wrote.
pub(crate) fn is_ours(card: &str) -> bool {
    let mut lines = card.lines();
    lines.next() == Some("---")
        && lines
            .take_while(|line| *line != "---")
            .any(|line| line.strip_prefix("- ") == Some(TAG))
}

/// Checks that `finetune` may replace the merged model at `merged`: there is
/// nothing there, or what an earlier run wrote.
///
/// # Errors
///
/// Exit code 2 when it holds something else.
pub(crate) fn check_replaceable(merged: &Path) -> Result<()> {
    let cannot_use = |e: std::io::Error| unmet(format!("cannot use {}: {e}", merged.display()));
    let entries = match std::fs::read_dir(merged) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(cannot_use(e)),
    };
    let mut others = Vec::new();
    let mut empty = true;
    for entry in entries {
        let entry = entry.map_err(cannot_use)?;
        empty = false;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !written_by_finetune(&name) || !entry.file_type().map_err(cannot_use)?.is_file() {
            others.push(name);
        }
    }
    let ours = |bytes: Vec<u8>| is_ours(&String::from_utf8_lossy(&bytes));
    if empty || others.is_empty() && std::fs::read(merged.join("README.md")).is_ok_and(ours) {
        return Ok(());
    }
    let which = others
        .iter()
        .min()
        .map_or(String::new(), |name| format!(" ({name})"));
    Err(unmet(format!(
        "{} holds files that finetune did not write{which}, and the merged model goes there; move \
         them away, choose another --out, or pass --no-merge",
        merged.display()
    )))
}

/// Whether `name` is one that `merge_adapter` or `write_merged` writes into
/// the merged model folder, or the one that Finder leaves in it.
fn written_by_finetune(name: &str) -> bool {
    if matches!(
        name,
        "README.md" | ".DS_Store" | "model.safetensors" | "model.safetensors.index.json"
    ) || crate::hub_download::LICENCE_FILES.contains(&name)
        || ferrotensor_trainer::merge::COPIED_FILES.contains(&name)
    {
        return true;
    }
    let Some(rest) = name
        .strip_prefix("model-")
        .and_then(|name| name.strip_suffix(".safetensors"))
    else {
        return false;
    };
    let Some((first, last)) = rest.split_once("-of-") else {
        return false;
    };
    first.len() == 5
        && last.len() == 5
        && first.bytes().all(|c| c.is_ascii_digit())
        && last.bytes().all(|c| c.is_ascii_digit())
}

/// Adds a heading and a table of two columns.
fn table(lines: &mut Vec<String>, title: &str, rows: &[(&str, String)]) {
    lines.extend([String::new(), format!("## {title}"), String::new()]);
    lines.push("| | |".to_string());
    lines.push("|---|---|".to_string());
    lines.extend(
        rows.iter()
            .map(|(name, value)| format!("| {name} | {value} |")),
    );
}

/// `text` for a table cell: on one line, and with no character that Markdown
/// or HTML would read.
fn plain(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '|' | '<' | '[' | ']' | '`' | '*' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// `text` as a code span in a table cell.
fn code(text: &str) -> String {
    let inner: String = text
        .chars()
        .map(|c| match c {
            '`' => '\'',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    format!("`{}`", inner.replace('|', "\\|"))
}

/// `text` as a YAML scalar: as it is when nothing in it has a meaning, else in
/// double quotes, which YAML reads as JSON does.
fn yaml(text: &str) -> String {
    let bare = text.starts_with(|c: char| c.is_ascii_alphabetic())
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
        && !["true", "false", "null", "yes", "no", "on", "off", "y", "n"]
            .contains(&text.to_ascii_lowercase().as_str());
    if bare {
        text.to_string()
    } else {
        serde_json::Value::from(text).to_string()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn the_licence_is_read_from_the_front_matter_only() {
        let of = Licence::from_card;
        assert_eq!(
            of("---\nlanguage:\n- en\nlicense: apache-2.0\ntags:\n- x\n---\nlicense: mit\n").ids,
            ["apache-2.0"]
        );
        assert_eq!(
            of("---\r\nlicense: \"other\"\r\nlicense_name: 'my licence'\r\nlicense_link: LICENSE\r\n---\r\n"),
            Licence {
                ids: vec!["other".to_string()],
                name: Some("my licence".to_string()),
                link: Some("LICENSE".to_string()),
            }
        );
        assert_eq!(
            of("---\nlicense:\n- mit\n- apache-2.0\ntags:\n- z\n---\n").ids,
            ["mit", "apache-2.0"]
        );
        assert_eq!(
            of("---\nlicense: [mit, apache-2.0]\n---\n").ids,
            ["mit", "apache-2.0"]
        );
        assert_eq!(
            of("---\nlicense: apache-2.0 # Apache 2.0\n---\n").ids,
            ["apache-2.0"]
        );
        assert_eq!(
            of("---\nlicense:\n- mit # MIT\n- apache-2.0 # Apache\n---\n").ids,
            ["mit", "apache-2.0"]
        );
        assert_eq!(
            of("---\nlicense:\n- mit\n# second licence\n  # indented comment\n\n- apache-2.0\ntags:\n- z\n---\n")
                .ids,
            ["mit", "apache-2.0"]
        );
        assert_eq!(
            of("---\n\"license\": mit\n'license': apache-2.0\n---\n").ids,
            ["mit", "apache-2.0"]
        );
        assert_eq!(of("---\nlicense: apache#2.0\n---\n").ids, ["apache#2.0"]);
        // A nested key belongs to something else.
        assert_eq!(of("---\ndata:\n  license: mit\n---\n"), Licence::default());
        assert_eq!(of("# A card\nlicense: mit\n"), Licence::default());
    }

    #[test]
    fn the_log_gives_the_loss_before_the_first_step_only_at_step_0() {
        let log = "{\"step\":0,\"eval_loss\":3.5}\n{\"step\":1,\"loss\":3.0}\n\
                   {\"step\":2,\"loss\":2.0}\n{\"step\":2,\"eval_loss\":2.5}\n";
        assert_eq!(
            LoggedLosses::parse(log).expect("parse"),
            LoggedLosses {
                held_out_before: Some(3.5),
                training: Some((3.0, 2.0)),
            }
        );
        let resumed = "{\"step\":2,\"eval_loss\":2.5}\n{\"step\":3,\"loss\":1.5}\n";
        assert_eq!(
            LoggedLosses::parse(resumed).expect("parse").held_out_before,
            None
        );
    }

    #[test]
    fn a_name_from_outside_cannot_add_markup_or_front_matter() {
        assert_eq!(yaml("org/name-1.0"), "org/name-1.0");
        assert_eq!(yaml("a: b\n---"), r#""a: b\n---""#);
        assert_eq!(yaml("no"), r#""no""#);
        assert_eq!(yaml("1.0"), r#""1.0""#);
        assert_eq!(code("a|b`c\nd"), "`a\\|b'c d`");
        assert_eq!(plain("<b>|x"), "\\<b>\\|x");
    }

    #[test]
    fn every_planned_step_is_accounted_for() {
        let text = |taken, skipped, planned, stopped_early| {
            Steps {
                taken,
                skipped,
                planned,
                stopped_early,
            }
            .describe()
        };
        assert_eq!(text(6, 0, 6, false), "6 taken of 6 planned");
        // Two passes over 9,803 rows, 8 to a step; 3 steps were skipped.
        assert_eq!(
            text(2448, 3, 2451, false),
            "2448 taken of 2451 planned; 3 skipped because the gradient was not a finite number"
        );
        // Two passes over 9 rows, one of them too short to train on.
        assert_eq!(
            text(2, 0, 3, false),
            "2 taken of 3 planned; 1 not reached because the rows did not fill them"
        );
        // With --max-steps a skipped step is made up for.
        assert_eq!(
            text(10, 1, 10, false),
            "10 taken of 10 planned; 1 skipped because the gradient was not a finite number"
        );
        assert_eq!(
            text(40, 0, 100, true),
            "40 taken of 100 planned; 60 not reached because the held-out loss stopped falling"
        );
    }

    #[test]
    fn what_was_not_measured_says_so() {
        let base = BaseModel {
            name: "my-model".to_string(),
            commit: None,
            licence: Licence::default(),
        };
        let data = DataFile {
            name: "rows.csv".to_string(),
            sha256: "ab".to_string(),
        };
        let card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &RunUsed::default(),
            losses: LoggedLosses::default(),
            held_out_after: Some(f32::NAN),
            kept_step: None,
        }
        .render();
        for line in [
            "| Held-out loss before training | not measured |",
            "| Held-out loss after training | not measured |",
            "| Held-out examples | none |",
            "| Task scores | not measured |",
            "| Model | `my-model` (a local directory) |",
        ] {
            assert!(card.contains(line), "{line}\n{card}");
        }
        assert!(!card.contains("base_model:"), "{card}");
        assert!(!card.contains("license:"), "{card}");
        assert!(is_ours(&card));
        assert!(!is_ours("---\ntags:\n- other\n---\n- ferrotensor\n"));
        assert!(!is_ours("- ferrotensor\n"));
        assert!(!card.contains("| Skipped rows |"), "{card}");

        let with_skipped = RunUsed {
            dropped_long: 2,
            ..RunUsed::default()
        };
        let skipped_card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &with_skipped,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        }
        .render();
        assert!(
            skipped_card.contains("| Skipped rows | 2 rows whose prompt did not fit --seq-len |"),
            "{skipped_card}"
        );

        let with_empty = RunUsed {
            dropped_empty: 1,
            ..RunUsed::default()
        };
        let empty_card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &with_empty,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        }
        .render();
        assert!(
            empty_card.contains("| Skipped rows | 1 row (empty, or only one token) |"),
            "{empty_card}"
        );
        assert!(
            !empty_card.contains("did not fit --seq-len"),
            "{empty_card}"
        );

        let with_both = RunUsed {
            dropped_long: 2,
            dropped_empty: 3,
            ..RunUsed::default()
        };
        let both_card = Card {
            base: &base,
            data: &data,
            held_out_data: None,
            used: &with_both,
            losses: LoggedLosses::default(),
            held_out_after: None,
            kept_step: None,
        }
        .render();
        assert!(
            both_card.contains(
                "| Skipped rows | 2 rows whose prompt did not fit --seq-len; 3 rows (empty, or only one token) |"
            ),
            "{both_card}"
        );
    }
}
