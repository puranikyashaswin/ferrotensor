//! Data Pipeline for Training
//!
//! Provides Dataset trait and DataLoader for efficient training data loading.
//! Supports SFT (response-masked) and pretraining (next-token) sample formats.

use crate::digest::Digest;
use ferrotensor_backend::par::try_map;
use ferrotensor_loader::{ChatTemplate, Tokenizer};
use serde::Deserialize;
use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Trait for datasets that provide training samples
pub trait Dataset: Send + Sync {
    /// Number of samples in the dataset
    fn len(&self) -> usize;

    /// Get a single sample by index
    /// Returns (input_ids, target_ids) as token vectors
    fn get(&self, idx: usize) -> (Vec<u32>, Vec<u32>);

    /// Optional per-token loss mask aligned with targets (1 = include, 0 = ignore)
    fn get_loss_mask(&self, idx: usize) -> Option<Vec<u8>> {
        let (_, targets) = self.get(idx);
        Some(vec![1u8; targets.len()])
    }

    /// Tokens a batch pads sample `idx` to: the longer of its input and
    /// target. The default reads the sample; datasets that hold their
    /// samples should answer without a copy.
    fn sequence_len(&self, idx: usize) -> usize {
        let (inputs, targets) = self.get(idx);
        inputs.len().max(targets.len())
    }

    /// Check if dataset is empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One training example with optional response-only loss mask.
#[derive(Clone, Debug)]
pub struct TrainingExample {
    /// Tokens fed to the model.
    pub input_ids: Vec<u32>,
    /// Next-token targets, aligned with `input_ids`.
    pub target_ids: Vec<u32>,
    /// 1 = compute loss, 0 = ignore. Same length as `target_ids`.
    pub loss_mask: Vec<u8>,
}

impl TrainingExample {
    /// Adds the example's inputs, targets and loss mask to `digest`.
    pub fn digest(&self, digest: &mut Digest) {
        digest.write_ids(&self.input_ids);
        digest.write_ids(&self.target_ids);
        digest.write_long(&self.loss_mask);
    }

    /// Next-token example over a whole sequence: inputs are all but the last
    /// token, targets all but the first, every target supervised.
    pub fn from_next_token(sequence: Vec<u32>) -> Self {
        if sequence.len() < 2 {
            let len = sequence.len();
            return Self {
                input_ids: sequence.clone(),
                target_ids: sequence,
                loss_mask: vec![1u8; len],
            };
        }
        let input = sequence[..sequence.len() - 1].to_vec();
        let target = sequence[1..].to_vec();
        let loss_mask = vec![1u8; target.len()];
        Self {
            input_ids: input,
            target_ids: target,
            loss_mask,
        }
    }

    /// Build an SFT example where loss is only computed on response tokens.
    ///
    /// `prompt_tokens` are the tokens up to (and including) the assistant prefix,
    /// `response_tokens` are the generated / supervised response ids.
    pub fn from_sft_prompt_response(prompt_tokens: Vec<u32>, response_tokens: Vec<u32>) -> Self {
        let mut full = prompt_tokens.clone();
        full.extend(response_tokens.iter().copied());
        if full.len() < 2 {
            return Self::from_next_token(full);
        }

        let input = full[..full.len() - 1].to_vec();
        let target = full[1..].to_vec();

        // Positions in `target` whose corresponding prediction recovers a response token.
        // The first response token appears at index `prompt_tokens.len()` in `full`,
        // so its target index is `prompt_tokens.len() - 1`.
        let mut loss_mask = vec![0u8; target.len()];
        if !prompt_tokens.is_empty() && !response_tokens.is_empty() {
            let first_response_target = prompt_tokens.len().saturating_sub(1);
            loss_mask[first_response_target..].fill(1);
        } else {
            loss_mask.fill(1);
        }

        Self {
            input_ids: input,
            target_ids: target,
            loss_mask,
        }
    }
}

/// Fixed-length next-token windows over one shared token stream.
// Window `i` starts at token `i * stride` (or at `starts[i]` when only some windows are kept); its
// inputs are the first `window - 1` tokens and its targets the last `window - 1`, so a window costs
// no memory of its own and a clone shares the stream and the mask.
//
// `built` holds the full example list that [`TextDataset::examples`] returns. It stays empty until
// that method is called, and a clone shares it.
#[derive(Clone)]
struct PackedWindows {
    tokens: Arc<Vec<u32>>,
    /// One byte per token of `tokens`: nonzero puts the loss on the prediction of that token.
    // `None`: the loss is on every target.
    mask: Option<Arc<Vec<u8>>>,
    /// The first token of each window, when the windows kept are not all of them.
    // `None`: window `i` starts at `i * stride`.
    starts: Option<Arc<Vec<usize>>>,
    window: usize,
    stride: usize,
    count: usize,
    built: Arc<OnceLock<Vec<TrainingExample>>>,
}

impl PackedWindows {
    /// The first token of window `idx`.
    fn start_of(&self, idx: usize) -> usize {
        match &self.starts {
            Some(starts) => starts[idx],
            None => idx * self.stride,
        }
    }

    /// The `window` tokens of window `idx`.
    fn tokens_of(&self, idx: usize) -> &[u32] {
        let start = self.start_of(idx);
        &self.tokens[start..start + self.window]
    }

    /// The mask bytes of the targets of window `idx` (the tokens after the
    /// first), if the stream has a mask.
    fn mask_of(&self, idx: usize) -> Option<&[u8]> {
        let start = self.start_of(idx);
        self.mask
            .as_ref()
            .map(|mask| &mask[start + 1..start + self.window])
    }

    fn example(&self, idx: usize) -> TrainingExample {
        let mut example = TrainingExample::from_next_token(self.tokens_of(idx).to_vec());
        if let Some(mask) = self.mask_of(idx) {
            example.loss_mask = mask.iter().map(|&m| u8::from(m != 0)).collect();
        }
        example
    }

    /// Adds the windows to `digest`.
    // The stream and the mask are hashed as they are held, once, and not window
    // by window: the windows follow from them, their length and their starts.
    fn digest(&self, digest: &mut Digest) {
        digest.write_u64(self.window as u64);
        for &start in self.starts.iter().flat_map(|starts| starts.iter()) {
            digest.write_u64(start as u64);
        }
        digest.write_ids(&self.tokens);
        if let Some(mask) = &self.mask {
            digest.write_long(mask);
        }
    }

    fn loss_mask(&self, idx: usize) -> Vec<u8> {
        match self.mask_of(idx) {
            Some(mask) => mask.iter().map(|&m| u8::from(m != 0)).collect(),
            None => vec![1u8; self.window - 1],
        }
    }

    fn supervised_tokens(&self) -> usize {
        match &self.mask {
            None => self.count * (self.window - 1),
            Some(_) => (0..self.count)
                .filter_map(|i| self.mask_of(i))
                .map(|mask| mask.iter().filter(|&&m| m != 0).count())
                .sum(),
        }
    }
}

#[derive(Clone)]
enum Samples {
    /// One example per sample, each holding its own ids and mask.
    Owned(Vec<TrainingExample>),
    /// Windows over a single packed token stream.
    Packed(PackedWindows),
}

/// Simple in-memory text dataset for LLM training
#[derive(Clone)]
pub struct TextDataset {
    samples: Samples,
    dropped_long: usize,
    dropped_empty: usize,
    truncated_rows: usize,
}

impl TextDataset {
    /// An empty dataset.
    pub fn new() -> Self {
        Self {
            samples: Samples::Owned(Vec::new()),
            dropped_long: 0,
            dropped_empty: 0,
            truncated_rows: 0,
        }
    }

    fn owned(samples: Vec<TrainingExample>) -> Self {
        Self {
            samples: Samples::Owned(samples),
            dropped_long: 0,
            dropped_empty: 0,
            truncated_rows: 0,
        }
    }

    /// Supervised rows skipped while loading because their prompt did not fit
    /// `--seq-len`.
    pub fn dropped_long(&self) -> usize {
        self.dropped_long
    }

    /// Supervised rows skipped while loading because they were empty or had
    /// only one input token.
    pub fn dropped_empty(&self) -> usize {
        self.dropped_empty
    }

    /// Usable examples omitted by [`truncated`](Self::truncated) (`--max-samples`).
    pub fn truncated_rows(&self) -> usize {
        self.truncated_rows
    }

    /// Appends `example`; a packed dataset becomes one example per window
    /// first.
    fn push(&mut self, example: TrainingExample) {
        match &mut self.samples {
            Samples::Owned(examples) => examples.push(example),
            Samples::Packed(packed) => {
                let mut examples: Vec<TrainingExample> =
                    (0..packed.count).map(|i| packed.example(i)).collect();
                examples.push(example);
                self.samples = Samples::Owned(examples);
            }
        }
    }

    /// Add a sample to the dataset
    pub fn add_sample(&mut self, input_ids: Vec<u32>, target_ids: Vec<u32>) {
        let loss_mask = vec![1u8; target_ids.len()];
        self.push(TrainingExample {
            input_ids,
            target_ids,
            loss_mask,
        });
    }

    /// Add a prepared example (with its loss mask).
    pub fn add_example(&mut self, example: TrainingExample) {
        self.push(example);
    }

    /// Create from list of token sequences (next-token prediction)
    pub fn from_sequences(sequences: Vec<Vec<u32>>) -> Self {
        Self::owned(
            sequences
                .into_iter()
                .map(TrainingExample::from_next_token)
                .collect(),
        )
    }

    /// Create from one or more `(row_label, rows)` slices with one shared run-wide
    /// chat template decision, returning `(datasets, used_shipped_template, optional_warning)`.
    /// A row whose prompt does not fit `max_len`, or whose encoded prompt or response
    /// has no tokens (for instance an empty response when `use_chat` is false; with
    /// `use_chat` a stop token is still trained) or fewer than two tokens in all, is
    /// left out and counted.
    ///
    /// # Errors
    /// If a row fails under `TemplatePolicy::RequireShipped` or under the legacy path;
    /// the message names its position.
    pub fn from_sft_slices(
        sets: &[(&str, &[(usize, SftRow)])],
        tokenizer: &Tokenizer,
        use_chat: bool,
        policy: TemplatePolicy,
        max_len: usize,
    ) -> Result<(Vec<Self>, bool, Option<String>), String> {
        let all: Vec<(&str, usize, &SftRow)> = sets
            .iter()
            .flat_map(|&(label, rows)| rows.iter().map(move |(n, row)| (label, *n, row)))
            .collect();
        let (built, shipped, warning) = encode_run_with_template_decision(
            &all,
            |_, (label, n, _)| format!("{label} {n}"),
            tokenizer,
            policy.for_chat(use_chat),
            |(_, _, row)| {
                encode_sft_row(
                    tokenizer,
                    &row.prompt,
                    &row.response,
                    row.system.as_deref(),
                    true,
                    max_len,
                )
            },
            |(_, _, row)| {
                let (p, r) = render_legacy_sft_row(
                    tokenizer,
                    &row.prompt,
                    &row.response,
                    row.system.as_deref(),
                    use_chat,
                )?;
                Ok(sft_example_outcome_from_tokens(p, r, max_len))
            },
        )?;
        let mut iter = built.into_iter();
        let datasets = sets
            .iter()
            .map(|&(_, rows)| {
                let mut samples = Vec::with_capacity(rows.len());
                let (mut dropped_long, mut dropped_empty) = (0, 0);
                for outcome in iter.by_ref().take(rows.len()) {
                    match outcome {
                        SftRowOutcome::Keep(example) => samples.push(example),
                        SftRowOutcome::TooLong => dropped_long += 1,
                        SftRowOutcome::Empty => dropped_empty += 1,
                    }
                }
                Self {
                    samples: Samples::Owned(samples),
                    dropped_long,
                    dropped_empty,
                    truncated_rows: 0,
                }
            })
            .collect();
        Ok((datasets, shipped, warning))
    }

    /// Reads an SFT `.jsonl` or `.json` file into numbered [`SftRow`]s and their label (`"line"` / `"row"`).
    ///
    /// # Errors
    /// On I/O failure or malformed JSON/JSONL (`InvalidData`).
    pub fn read_sft_file<P: AsRef<Path>>(
        path: P,
        json_array: bool,
    ) -> Result<SftFileRows, std::io::Error> {
        let content = fs::read_to_string(path)?;
        if json_array {
            let samples: Vec<SftRow> = serde_json::from_str(&content).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("expected a JSON array of {SFT_ROW_SHAPE} objects: {e}"),
                )
            })?;
            Ok((
                samples
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| (i + 1, s))
                    .collect(),
                "row",
            ))
        } else {
            let lines: Vec<(usize, &str)> = content
                .lines()
                .enumerate()
                .filter(|(_, l)| !l.trim().is_empty())
                .collect();
            let parsed = try_map(lines, |(n, line)| {
                serde_json::from_str::<SftRow>(line)
                    .map(|r| (n + 1, r))
                    .map_err(|e| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "line {}: expected {SFT_ROW_SHAPE}: {e}{}",
                                n + 1,
                                SftRow::keys_found(line)
                            ),
                        )
                    })
            })?;
            Ok((parsed, "line"))
        }
    }

    /// Reads an SFT `.jsonl` or `.json` file with one run-wide chat template decision.
    ///
    /// # Errors
    /// On I/O failure, malformed JSON/JSONL (`InvalidData`), or row encoding failure.
    pub fn from_sft_file<P: AsRef<Path>>(
        path: P,
        json_array: bool,
        tokenizer: &Tokenizer,
        use_chat: bool,
        policy: TemplatePolicy,
        max_len: usize,
    ) -> Result<(Self, bool, Option<String>), std::io::Error> {
        let (rows, label) = Self::read_sft_file(path, json_array)?;
        let (mut sets, shipped, warning) =
            Self::from_sft_slices(&[(label, &rows)], tokenizer, use_chat, policy, max_len)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok((sets.remove(0), shipped, warning))
    }

    /// Create from a JSONL instruction dataset of [`SftRow`] objects.
    /// Uses chat-template encoding and response-only loss masks when `use_chat_template`.
    pub fn from_jsonl_sft<P: AsRef<Path>>(
        path: P,
        tokenizer: &Tokenizer,
        use_chat_template: bool,
        max_len: usize,
    ) -> Result<Self, std::io::Error> {
        let (ds, _, warning) = Self::from_sft_file(
            path,
            false,
            tokenizer,
            use_chat_template,
            TemplatePolicy::Auto,
            max_len,
        )?;
        if let Some(w) = warning {
            eprintln!("{w}");
        }
        Ok(ds)
    }

    /// Records rows omitted before encoding (such as rows behind `--max-samples`).
    #[must_use]
    pub fn with_truncated_rows(mut self, n: usize) -> Self {
        self.truncated_rows += n;
        self
    }

    /// Create from a JSONL instruction dataset with `{prompt,response}` objects.
    pub fn from_jsonl<P: AsRef<Path>>(
        path: P,
        tokenizer: &Tokenizer,
    ) -> Result<Self, std::io::Error> {
        Self::from_jsonl_sft(path, tokenizer, true, usize::MAX)
    }

    /// Create from a plain text file, one training sample per non-empty line.
    pub fn from_text_file<P: AsRef<Path>>(
        path: P,
        tokenizer: &Tokenizer,
    ) -> Result<Self, std::io::Error> {
        let content = fs::read_to_string(path)?;
        let lines: Vec<&str> = content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        let sequences =
            try_map(lines, |line| tokenizer.encode(line)).map_err(std::io::Error::other)?;
        Ok(Self::from_sequences(sequences))
    }

    /// Create from a flat binary file of little-endian u32 token ids.
    // The file is read straight into the token buffer, so the peak is four bytes per token;
    // trailing bytes short of a whole token are ignored.
    pub fn from_token_bin<P: AsRef<Path>>(
        path: P,
        sequence_length: usize,
    ) -> Result<Self, std::io::Error> {
        Ok(Self::from_packed_tokens(
            Self::read_token_bin(path)?,
            sequence_length,
        ))
    }

    /// The token ids of a flat binary file of little-endian u32.
    // The file is read straight into the token buffer, so the peak is four bytes per token.
    pub fn read_token_bin<P: AsRef<Path>>(path: P) -> Result<Vec<u32>, std::io::Error> {
        let file = fs::File::open(path)?;
        let size = usize::try_from(file.metadata()?.len())
            .map_err(|_| std::io::Error::other("token file larger than the address space"))?;
        read_tokens(file, size / 4)
    }

    /// Create fixed-length training windows from a packed token stream.
    // Consecutive windows share one token (the target of the last position is the first input of
    // the next window). The data set keeps `tokens` once and cuts the windows from it on demand.
    pub fn from_packed_tokens(tokens: Vec<u32>, sequence_length: usize) -> Self {
        if sequence_length < 2 || tokens.len() < sequence_length {
            return Self::new();
        }
        let stride = sequence_length - 1;
        let count = (tokens.len() - sequence_length) / stride + 1;
        Self {
            samples: Samples::Packed(PackedWindows {
                tokens: Arc::new(tokens),
                mask: None,
                starts: None,
                window: sequence_length,
                stride,
                count,
                built: Arc::new(OnceLock::new()),
            }),
            dropped_long: 0,
            dropped_empty: 0,
            truncated_rows: 0,
        }
    }

    /// Fixed-length training windows from a packed token stream and a loss mask with one byte per
    /// token: a nonzero byte at `i` puts the loss on the prediction of token `i`.
    ///
    /// # Errors
    ///
    /// If `mask` and `tokens` differ in length.
    // The windows are those of [`from_packed_tokens`](Self::from_packed_tokens); a window with no
    // supervised target is left out.
    pub fn from_packed_tokens_masked(
        tokens: Vec<u32>,
        mask: Vec<u8>,
        sequence_length: usize,
    ) -> Result<Self, String> {
        if mask.len() != tokens.len() {
            return Err(format!(
                "{} tokens but {} mask bytes; they must match one to one",
                tokens.len(),
                mask.len()
            ));
        }
        if sequence_length < 2 {
            return Ok(Self::new());
        }
        // Only the start of each kept window is stored (8 bytes per window);
        // the tokens and the mask are held once, as in `from_packed_tokens`.
        let stride = sequence_length - 1;
        let mut starts = Vec::new();
        let mut start = 0usize;
        while start + sequence_length <= tokens.len() {
            if mask[start + 1..start + sequence_length]
                .iter()
                .any(|&m| m != 0)
            {
                starts.push(start);
            }
            start += stride;
        }
        Ok(Self {
            samples: Samples::Packed(PackedWindows {
                tokens: Arc::new(tokens),
                mask: Some(Arc::new(mask)),
                count: starts.len(),
                starts: Some(Arc::new(starts)),
                window: sequence_length,
                stride,
                built: Arc::new(OnceLock::new()),
            }),
            dropped_long: 0,
            dropped_empty: 0,
            truncated_rows: 0,
        })
    }

    /// Greedily pack sequences into windows of at most `max_len` tokens.
    /// A sequence longer than `max_len` is split across windows.
    pub fn pack_sequences(sequences: Vec<Vec<u32>>, max_len: usize) -> Self {
        Self::from_sequences(pack_windows(sequences, max_len))
    }

    /// Host bytes the samples occupy: their token ids and masks and the structs that hold them.
    // A packed token stream counts once, however many clones share it, and so does the example list
    // that [`examples`](Self::examples) built on it, when it has been built.
    pub fn held_bytes(&self) -> usize {
        fn listed(examples: &[TrainingExample]) -> usize {
            examples
                .iter()
                .map(|e| {
                    std::mem::size_of::<TrainingExample>()
                        + (e.input_ids.capacity() + e.target_ids.capacity()) * 4
                        + e.loss_mask.capacity()
                })
                .sum()
        }
        let own = std::mem::size_of::<Self>();
        match &self.samples {
            Samples::Owned(examples) => own + listed(examples),
            Samples::Packed(packed) => {
                own + packed.tokens.capacity() * 4
                    + packed.mask.as_ref().map_or(0, |mask| mask.capacity())
                    + packed.starts.as_ref().map_or(0, |s| s.capacity() * 8)
                    + packed.built.get().map_or(0, |b| listed(b))
            }
        }
    }

    /// All examples, in insertion order.
    // A packed dataset builds them all (the three vectors of every window) on the first call and
    // keeps the list, so the call costs the memory of every window for as long as the data set or a
    // clone of it lives. On large data use [`iter_examples`](Self::iter_examples),
    // [`example`](Self::example), [`Dataset::get`], [`input_lengths`](Self::input_lengths) and
    // [`supervised_tokens`](Self::supervised_tokens), which build nothing that stays.
    pub fn examples(&self) -> &[TrainingExample] {
        match &self.samples {
            Samples::Owned(examples) => examples,
            Samples::Packed(packed) => packed
                .built
                .get_or_init(|| (0..packed.count).map(|i| packed.example(i)).collect()),
        }
    }

    /// Every example in order, each built when the iterator reaches it and dropped by the caller
    /// after use.
    // It serves a packed dataset without building the list that [`examples`](Self::examples) keeps.
    pub fn iter_examples(&self) -> impl ExactSizeIterator<Item = TrainingExample> + '_ {
        (0..self.len()).map(|idx| self.example(idx))
    }

    /// Whether the full example list of a packed dataset has been built,
    /// here or on a clone that shares it.
    #[cfg(test)]
    fn examples_built(&self) -> bool {
        match &self.samples {
            Samples::Owned(_) => true,
            Samples::Packed(packed) => packed.built.get().is_some(),
        }
    }

    /// The example at `idx`, built on demand.
    pub fn example(&self, idx: usize) -> TrainingExample {
        match &self.samples {
            Samples::Owned(examples) => examples[idx].clone(),
            Samples::Packed(packed) => packed.example(idx),
        }
    }

    /// The input length of every example, in order.
    pub fn input_lengths(&self) -> Vec<usize> {
        match &self.samples {
            Samples::Owned(examples) => examples.iter().map(|e| e.input_ids.len()).collect(),
            Samples::Packed(packed) => vec![packed.window - 1; packed.count],
        }
    }

    /// Positions whose loss counts: the ones of every loss mask.
    pub fn supervised_tokens(&self) -> usize {
        match &self.samples {
            Samples::Owned(examples) => examples
                .iter()
                .map(|e| e.loss_mask.iter().filter(|&&m| m != 0).count())
                .sum(),
            Samples::Packed(packed) => packed.supervised_tokens(),
        }
    }

    /// The first `n` examples (all of them when there are fewer).
    pub fn truncated(mut self, n: usize) -> Self {
        let removed = self.len().saturating_sub(n);
        self.truncated_rows += removed;
        match &mut self.samples {
            Samples::Owned(examples) => examples.truncate(n),
            Samples::Packed(packed) => {
                if n < packed.count {
                    packed.count = n;
                    // The list that a clone built has more windows than this.
                    packed.built = Arc::new(OnceLock::new());
                }
            }
        }
        self
    }

    /// A dataset of the examples at `indices`, in that order.
    // It copies them, also from a packed dataset.
    pub fn select(&self, indices: &[usize]) -> Self {
        Self::owned(indices.iter().map(|&i| self.example(i)).collect())
    }

    /// Adds the data, in the order it is held, to `digest`.
    // A checkpoint records the result, so that a resume can tell the same data
    // in the same order from other data with the same counts.
    pub fn digest(&self, digest: &mut Digest) {
        match &self.samples {
            Samples::Owned(examples) => examples.iter().for_each(|e| e.digest(digest)),
            Samples::Packed(packed) => packed.digest(digest),
        }
    }
}

/// One row of supervised data: what is asked, the answer to learn, and an
/// optional system message. It reads from a JSON object with the keys
/// `prompt`, `response` and `system`, or with `instruction`, `input` and
/// `output`, as [`from_instruction`](Self::from_instruction) joins them. Other
/// keys are ignored.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "SftKeys")]
pub struct SftRow {
    /// The user's message.
    pub prompt: String,
    /// The answer, the only part with a loss.
    pub response: String,
    /// The system message before the prompt.
    pub system: Option<String>,
}

/// The keys of an [`SftRow`] in a file, for error messages.
pub const SFT_ROW_SHAPE: &str =
    r#"{"prompt": ..., "response": ...} or {"instruction": ..., "output": ...}"#;

#[derive(Deserialize)]
struct SftKeys {
    prompt: Option<String>,
    response: Option<String>,
    system: Option<String>,
    instruction: Option<serde_json::Value>,
    input: Option<serde_json::Value>,
    output: Option<serde_json::Value>,
}

impl TryFrom<SftKeys> for SftRow {
    type Error = String;

    fn try_from(keys: SftKeys) -> Result<Self, String> {
        let missing = |key: &str| format!("missing field `{key}`");
        let string_field = |key: &str, value: serde_json::Value| match value {
            serde_json::Value::String(s) => Ok(s),
            other => Err(format!(
                "invalid type for `{key}`: expected a string, got {other}"
            )),
        };
        match (keys.prompt, keys.response) {
            (Some(prompt), Some(response)) => Ok(Self {
                prompt,
                response,
                system: keys.system,
            }),
            (Some(_), None) => Err(missing("response")),
            (None, Some(_)) => Err(missing("prompt")),
            (None, None) => match (keys.instruction, keys.output) {
                (Some(instruction), Some(output)) => {
                    let instruction = string_field("instruction", instruction)?;
                    let output = string_field("output", output)?;
                    let input = match keys.input {
                        None | Some(serde_json::Value::Null) => None,
                        Some(value) => Some(string_field("input", value)?),
                    };
                    let mut row = Self::from_instruction(instruction, input.as_deref(), output);
                    row.system = keys.system;
                    Ok(row)
                }
                (Some(_), None) => Err(missing("output")),
                (None, Some(_)) => Err(missing("instruction")),
                (None, None) => Err(missing("prompt")),
            },
        }
    }
}

impl SftRow {
    /// A row in the form of the Alpaca data sets. A non-empty `input`, the text
    /// the instruction is about, follows it after an empty line.
    pub fn from_instruction(instruction: String, input: Option<&str>, output: String) -> Self {
        let prompt = match input.filter(|text| !text.trim().is_empty()) {
            Some(input) => format!("{instruction}\n\n{input}"),
            None => instruction,
        };
        Self {
            prompt,
            response: output,
            system: None,
        }
    }

    /// ` (found: a, b)` with the keys of the JSON object `text`, for an error
    /// message; empty when it is none.
    pub fn keys_found(text: &str) -> String {
        match serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(text) {
            Ok(row) => {
                let keys: Vec<&str> = row.keys().map(String::as_str).collect();
                format!(" (found: {})", keys.join(", "))
            }
            Err(_) => String::new(),
        }
    }
}

/// Result of encoding one supervised row into a training example.
enum SftRowOutcome {
    Keep(TrainingExample),
    /// Prompt or response encoded to zero tokens, or the pair had only one
    /// input token.
    Empty,
    /// Prompt left no room for a supervised response token within `max_len`.
    TooLong,
}

impl SftRowOutcome {
    fn into_example(self) -> Option<TrainingExample> {
        match self {
            Self::Keep(example) => Some(example),
            Self::Empty | Self::TooLong => None,
        }
    }
}

/// Encodes one SFT row and records why it was skipped when it cannot be kept.
fn encode_sft_row(
    tokenizer: &Tokenizer,
    prompt: &str,
    response: &str,
    system: Option<&str>,
    use_chat_template: bool,
    max_len: usize,
) -> Result<SftRowOutcome, String> {
    let (prompt_tokens, response_tokens) = if use_chat_template {
        render_sft_row(tokenizer, prompt, response, system)?
    } else {
        (
            tokenizer.encode(prompt)?,
            tokenizer.encode_continuation(response)?,
        )
    };
    Ok(sft_example_outcome_from_tokens(
        prompt_tokens,
        response_tokens,
        max_len,
    ))
}

/// Tokenize one SFT pair into a response-masked example of at most
/// `max_len` input tokens.
///
/// With `use_chat_template` the exchange is formatted with the model's shipped
/// Jinja chat template when present, else the detected built-in template or
/// ChatML ([`Tokenizer::encode_exchange_in_context`]), and the response ends
/// on a chat stop token so the model learns where to stop.
/// Long examples are truncated at the end (the prompt is kept whole);
/// examples whose prompt leaves no room for a response token are dropped
/// (`Ok(None)`).
///
/// # Errors
///
/// If the tokenizer fails to encode the prompt or the response.
pub fn build_sft_example(
    tokenizer: &Tokenizer,
    prompt: &str,
    response: &str,
    system: Option<&str>,
    use_chat_template: bool,
    max_len: usize,
) -> Result<Option<TrainingExample>, String> {
    Ok(encode_sft_row(
        tokenizer,
        prompt,
        response,
        system,
        use_chat_template,
        max_len,
    )?
    .into_example())
}

fn render_legacy_sft_row(
    tokenizer: &Tokenizer,
    prompt: &str,
    response: &str,
    system: Option<&str>,
    use_chat: bool,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    if use_chat {
        Ok((
            tokenizer.encode_chat(system, prompt)?,
            tokenizer.encode_reply(response)?,
        ))
    } else {
        Ok((
            tokenizer.encode(prompt)?,
            tokenizer.encode_continuation(response)?,
        ))
    }
}

/// Numbered SFT rows and their position label (`"line"` or `"row"`).
pub type SftFileRows = (Vec<(usize, SftRow)>, &'static str);
/// Preference pair sets built under one shared run-wide chat template decision.
pub type PreferencePairSets = (Vec<Vec<PreferencePair>>, bool, Option<String>);

/// How a run chooses between the model's shipped chat template and the legacy path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplatePolicy {
    /// Use the shipped template if every used row fits, else fall back with one warning.
    Auto,
    /// Use the legacy path (`encode_chat` + `encode_reply`) with no warning.
    ForceLegacy,
    /// Require the shipped template; error on the first unfitting row.
    RequireShipped,
}

impl TemplatePolicy {
    fn for_chat(self, use_chat: bool) -> Self {
        if use_chat {
            self
        } else {
            Self::ForceLegacy
        }
    }
}

/// One run-wide decision across an SFT or DPO dataset: uses the shipped template
/// if every row fits whole, else falls back (under `Auto`) or errors (under `RequireShipped`).
fn encode_run_with_template_decision<T: Sync, R: Send>(
    rows: &[T],
    row_ref: impl Fn(usize, &T) -> String + Sync,
    tokenizer: &Tokenizer,
    policy: TemplatePolicy,
    encode_new: impl Fn(&T) -> Result<R, String> + Sync,
    encode_legacy: impl Fn(&T) -> Result<R, String> + Sync,
) -> Result<(Vec<R>, bool, Option<String>), String> {
    let run_legacy = || {
        try_map(rows.iter().enumerate().collect(), |(i, r)| {
            encode_legacy(r).map_err(|e| format!("{}: {e}", row_ref(i, r)))
        })
    };
    match (policy, tokenizer.has_released_chat_template()) {
        (TemplatePolicy::ForceLegacy, _) | (TemplatePolicy::Auto, false) => {
            return Ok((run_legacy()?, false, None));
        }
        (TemplatePolicy::RequireShipped, false) => {
            return Err(
                "adapter was trained with the model's chat template, but this tokenizer has none"
                    .into(),
            );
        }
        _ => {}
    }
    let Ok(attempted) = try_map(rows.iter().collect(), |r| {
        Ok::<_, std::convert::Infallible>(encode_new(r))
    });
    let (mut mismatched, mut first_fail) = (0usize, None);
    for ((i, r), res) in rows.iter().enumerate().zip(&attempted) {
        if let Err(reason) = res {
            mismatched += 1;
            first_fail.get_or_insert((row_ref(i, r), reason.as_str()));
        }
    }
    if let Some((first_loc, reason)) = first_fail {
        if policy == TemplatePolicy::RequireShipped {
            return Err(format!("{first_loc}: {reason}"));
        }
        let warn = format!(
            "warning: {mismatched} of {} rows did not fit the model's chat template (first at {first_loc}: {reason}); formatting the whole run with {} instead",
            rows.len(),
            tokenizer.chat_template_or_chatml().name()
        );
        return Ok((run_legacy()?, false, Some(warn)));
    }
    Ok((
        attempted.into_iter().collect::<Result<Vec<_>, _>>()?,
        true,
        None,
    ))
}

/// The tokens of one SFT row in the tokenizer's chat template (released Jinja
/// template when shipped, else detected built-in or ChatML): the prompt turns
/// up to the assistant header, and the response followed by the end-of-turn
/// token rendered in the actual prompt context.
///
/// # Errors
///
/// If the template fails to render or the tokenizer fails to encode the prompt
/// or the response.
// [`build_sft_example`] and [`append_chat_row`] both render a row with this, so `finetune` and
// `pretrain` train on the same tokens.
pub fn render_sft_row(
    tokenizer: &Tokenizer,
    prompt: &str,
    response: &str,
    system: Option<&str>,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut prompt_messages: Vec<(&str, &str)> = Vec::with_capacity(2);
    if let Some(sys) = system {
        prompt_messages.push(("system", sys));
    }
    prompt_messages.push(("user", prompt));
    tokenizer.encode_exchange_in_context(&prompt_messages, response)
}

/// One raw line or array entry of an SFT dataset, before tokenizing.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct SftRecord {
    /// The user prompt.
    pub prompt: String,
    /// The response the model learns.
    pub response: String,
    /// An optional system message.
    #[serde(default)]
    pub system: Option<String>,
}

/// Who says a message of a conversation row.
#[derive(Copy, Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// The instructions that open a conversation.
    System,
    /// The person talking to the model.
    User,
    /// The model; the loss falls on these turns.
    Assistant,
}

impl ChatRole {
    /// The word that follows `<|im_start|>`.
    pub fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One message of a conversation row, as in the Hugging Face chat format.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    /// Who says it.
    pub role: ChatRole,
    /// What is said.
    pub content: String,
}

/// One row of a chat dataset: a single exchange as `finetune` reads it, or a
/// conversation of several turns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatRow {
    /// `{"prompt": ..., "response": ..., "system": ...}`.
    Exchange(SftRecord),
    /// `{"messages": [{"role": ..., "content": ...}, ...]}`: an optional
    /// system message, then user and assistant messages in turn, the last
    /// from the assistant.
    Conversation(Vec<ChatMessage>),
}

/// The shape of a row, in the messages of a refused one.
const CHAT_ROW_SHAPE: &str =
    "{\"prompt\": ..., \"response\": ...} or {\"messages\": [{\"role\": ..., \"content\": ...}]}";

#[derive(Deserialize)]
struct RawChatRow {
    prompt: Option<String>,
    response: Option<String>,
    system: Option<String>,
    messages: Option<Vec<ChatMessage>>,
}

impl ChatRow {
    /// The row in one line of JSON.
    ///
    /// # Errors
    ///
    /// If the line is not a row: the message names the shape expected and,
    /// for a missing key, the key.
    pub fn parse(line: &str) -> Result<Self, String> {
        let raw = serde_json::from_str::<RawChatRow>(line)
            .map_err(|e| format!("expected {CHAT_ROW_SHAPE}: {e}"))?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawChatRow) -> Result<Self, String> {
        if let Some(messages) = raw.messages {
            if raw.prompt.is_some() || raw.response.is_some() || raw.system.is_some() {
                return Err(format!(
                    "expected {CHAT_ROW_SHAPE}, not both: a row with \"messages\" takes no \"prompt\", \"response\" or \"system\""
                ));
            }
            check_conversation(&messages)?;
            return Ok(Self::Conversation(messages));
        }
        let missing = |key: &str| format!("expected {CHAT_ROW_SHAPE}: missing field `{key}`");
        Ok(Self::Exchange(SftRecord {
            prompt: raw.prompt.ok_or_else(|| missing("prompt"))?,
            response: raw.response.ok_or_else(|| missing("response"))?,
            system: raw.system,
        }))
    }

    /// The role word and the text of each turn in order, the system turn first.
    pub fn turns(&self) -> Vec<(&'static str, &str)> {
        match self {
            Self::Exchange(record) => {
                let system = record
                    .system
                    .as_deref()
                    .map(|s| (ChatRole::System.name(), s));
                let turns = [
                    (ChatRole::User.name(), record.prompt.as_str()),
                    (ChatRole::Assistant.name(), record.response.as_str()),
                ];
                system.into_iter().chain(turns).collect()
            }
            Self::Conversation(messages) => messages
                .iter()
                .map(|m| (m.role.name(), m.content.as_str()))
                .collect(),
        }
    }
}

/// Checks that `messages` are an optional system message, then user and
/// assistant messages in turn, ending with an assistant message.
fn check_conversation(messages: &[ChatMessage]) -> Result<(), String> {
    let first_turn = usize::from(messages.first().is_some_and(|m| m.role == ChatRole::System));
    let mut expected = ChatRole::User;
    for (index, message) in messages.iter().enumerate().skip(first_turn) {
        if message.role != expected {
            return Err(format!(
                "\"messages\" must be an optional system message, then user and assistant in turn; message {} is {}, not {}",
                index + 1,
                message.role.name(),
                expected.name()
            ));
        }
        expected = if expected == ChatRole::User {
            ChatRole::Assistant
        } else {
            ChatRole::User
        };
    }
    if messages.len() <= first_turn || expected != ChatRole::User {
        return Err("\"messages\" must end with an assistant message".to_string());
    }
    Ok(())
}

/// The UTF-8 byte order mark that editors on Windows write at the start of a
/// file.
pub const BYTE_ORDER_MARK: [u8; 3] = [0xEF, 0xBB, 0xBF];

/// Skips one byte order mark at the start of `reader`, if there is one.
///
/// # Errors
///
/// If the reader fails.
pub fn skip_byte_order_mark(reader: &mut impl BufRead) -> std::io::Result<()> {
    if reader.fill_buf()?.starts_with(&BYTE_ORDER_MARK) {
        reader.consume(BYTE_ORDER_MARK.len());
    }
    Ok(())
}

/// Why a data file could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataFileError {
    /// The file could not be opened or read.
    Read {
        /// The kind of the I/O error: a missing file or any other failure.
        kind: std::io::ErrorKind,
        /// What failed, without the file name.
        message: String,
    },
    /// The content is not usable: not UTF-8, not valid JSON, or a bad row.
    Invalid(String),
}

impl DataFileError {
    /// The read failure that `error` reports.
    pub fn from_io(error: &std::io::Error) -> Self {
        Self::Read {
            kind: error.kind(),
            message: error.to_string(),
        }
    }

    /// The failure of a JSON parser with `message`: a read failure if the
    /// parser lost its reader, else invalid content.
    pub fn from_json(error: &serde_json::Error, message: String) -> Self {
        if error.classify() == serde_json::error::Category::Io {
            Self::Read {
                kind: error.io_error_kind().unwrap_or(std::io::ErrorKind::Other),
                message,
            }
        } else {
            Self::Invalid(message)
        }
    }
}

impl std::fmt::Display for DataFileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read { message, .. } | Self::Invalid(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for DataFileError {}

/// Calls `visit` with each row of the chat dataset at `path`, in order, and returns how many there
/// were.
///
/// # Errors
///
/// [`DataFileError::Read`] if the file cannot be opened or read, else
/// [`DataFileError::Invalid`] if it holds a bad row (a line that is not UTF-8
/// included) or `visit` fails. The message names the line (JSONL) or the
/// position (array) of the row; the caller adds the file name.
// With `json_array` the file is one JSON array of rows; otherwise it has one row per line (blank
// lines are skipped) and is read a line at a time, so a large file is never held whole.
pub fn for_each_chat_row(
    path: &Path,
    json_array: bool,
    mut visit: impl FnMut(ChatRow) -> Result<(), String>,
) -> Result<usize, DataFileError> {
    let file = fs::File::open(path).map_err(|e| DataFileError::from_io(&e))?;
    let mut reader = BufReader::new(file);
    skip_byte_order_mark(&mut reader).map_err(|e| DataFileError::from_io(&e))?;
    let mut count = 0;
    if json_array {
        let rows = serde_json::from_reader::<_, Vec<RawChatRow>>(reader).map_err(|e| {
            DataFileError::from_json(
                &e,
                format!("expected a JSON array of {CHAT_ROW_SHAPE} objects: {e}"),
            )
        })?;
        for (index, raw) in rows.into_iter().enumerate() {
            let row = ChatRow::from_raw(raw)
                .map_err(|e| DataFileError::Invalid(format!("row {}: {e}", index + 1)))?;
            visit(row).map_err(|e| DataFileError::Invalid(format!("row {}: {e}", index + 1)))?;
            count += 1;
        }
        return Ok(count);
    }
    let mut line = String::new();
    let mut line_no = 0;
    loop {
        line.clear();
        let read = reader.read_line(&mut line).map_err(|e| {
            let message = format!("line {}: cannot read it: {e}", line_no + 1);
            // `read_line` reports a line that is not UTF-8 as invalid data.
            if e.kind() == std::io::ErrorKind::InvalidData {
                DataFileError::Invalid(message)
            } else {
                DataFileError::Read {
                    kind: e.kind(),
                    message,
                }
            }
        })?;
        if read == 0 {
            return Ok(count);
        }
        line_no += 1;
        if line.trim().is_empty() {
            continue;
        }
        let row = ChatRow::parse(&line)
            .map_err(|e| DataFileError::Invalid(format!("line {line_no}: {e}")))?;
        visit(row).map_err(|e| DataFileError::Invalid(format!("line {line_no}: {e}")))?;
        count += 1;
    }
}

/// Where the loss falls on a packed chat stream.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChatLoss {
    /// The assistant text and the closing token of each assistant turn, as
    /// `finetune` does for a response.
    Response,
    /// Every token of every row.
    All,
}

/// Appends the tokens of `row` to `tokens` and one mask byte per token to `mask`: 1 on a token the
/// loss predicts, else 0.
///
/// # Errors
///
/// If the tokenizer fails on the row, or does not turn `<|im_end|>` into its
/// end-of-turn id, or has a chat template other than ChatML and the row is a
/// conversation.
// [`TextDataset::from_packed_tokens_masked`] cuts such a stream into windows.
//
// An exchange is rendered with [`render_sft_row`]. A conversation is rendered
// turn by turn as `ferrotensor chat` renders a running ChatML conversation:
// `<|im_start|>role\ntext<|im_end|>\n` for each message.
pub fn append_chat_row(
    tokenizer: &Tokenizer,
    row: &ChatRow,
    loss: ChatLoss,
    tokens: &mut Vec<u32>,
    mask: &mut Vec<u8>,
) -> Result<(), String> {
    let on_all = u8::from(loss == ChatLoss::All);
    match row {
        ChatRow::Exchange(record) => {
            let (prompt, response) = render_sft_row(
                tokenizer,
                &record.prompt,
                &record.response,
                record.system.as_deref(),
            )?;
            mask.resize(mask.len() + prompt.len(), on_all);
            mask.resize(mask.len() + response.len(), 1);
            tokens.extend(prompt);
            tokens.extend(response);
        }
        ChatRow::Conversation(messages) => {
            let other = tokenizer
                .chat_template()
                .filter(|template| *template != ChatTemplate::ChatMl);
            if let Some(template) = other {
                return Err(format!(
                    "a conversation row is written in the ChatML template only, and the tokenizer has the {} chat template",
                    template.name()
                ));
            }
            for message in messages {
                let supervised = on_all == 1 || message.role == ChatRole::Assistant;
                let role = message.role.name();
                let header = tokenizer.encode_continuation(&format!("<|im_start|>{role}\n"))?;
                let turn = tokenizer
                    .encode_continuation(&format!("<|im_start|>{role}\n{}", message.content))?;
                // The header is encoded alone to find where the text starts;
                // the turn is encoded whole, as `chat` encodes it.
                let header_len = header.iter().zip(&turn).take_while(|(a, b)| a == b).count();
                let close = tokenizer.encode_continuation("<|im_end|>\n")?;
                if close.first() != Some(&tokenizer.chat_stop_token_id()) || close.len() != 2 {
                    return Err(
                        "the tokenizer does not turn <|im_end|> and a line break into two ids"
                            .to_string(),
                    );
                }
                mask.resize(mask.len() + header_len, on_all);
                mask.resize(mask.len() + turn.len() - header_len, u8::from(supervised));
                mask.push(u8::from(supervised));
                mask.push(on_all);
                tokens.extend(turn);
                tokens.extend(close);
            }
        }
    }
    Ok(())
}

/// The tokenized half of [`build_sft_example`], distinguishing empty
/// prompt/response rows from prompts that do not fit `max_len`.
fn sft_example_outcome_from_tokens(
    prompt_tokens: Vec<u32>,
    response_tokens: Vec<u32>,
    max_len: usize,
) -> SftRowOutcome {
    if prompt_tokens.is_empty() || response_tokens.is_empty() {
        return SftRowOutcome::Empty;
    }
    // The first supervised target sits at index prompt_len - 1.
    if max_len < 2 || prompt_tokens.len() > max_len {
        return SftRowOutcome::TooLong;
    }

    let mut example = TrainingExample::from_sft_prompt_response(prompt_tokens, response_tokens);
    if example.input_ids.len() > max_len {
        example.input_ids.truncate(max_len);
        example.target_ids.truncate(max_len);
        example.loss_mask.truncate(max_len);
    }
    if !example.loss_mask.contains(&1) {
        return SftRowOutcome::TooLong;
    }
    if example.input_ids.len() < 2 {
        return SftRowOutcome::Empty;
    }
    SftRowOutcome::Keep(example)
}

/// One DPO example: a prompt with a preferred (`chosen`) and a dispreferred
/// (`rejected`) response, each a response-masked [`TrainingExample`] built
/// as [`build_sft_example`] builds one, so both start with the same prompt.
#[derive(Clone, Debug)]
pub struct PreferencePair {
    /// The prompt followed by the preferred response.
    pub chosen: TrainingExample,
    /// The prompt followed by the dispreferred response.
    pub rejected: TrainingExample,
}

impl PreferencePair {
    /// Adds both sides of the pair to `digest`.
    pub fn digest(&self, digest: &mut Digest) {
        self.chosen.digest(digest);
        self.rejected.digest(digest);
    }

    /// A pair from token ids: `prompt` followed by each response, with the
    /// loss mask on response targets only and each side cut to `max_len`
    /// input tokens. `None` when either side keeps no supervised token.
    pub fn from_tokens(
        prompt: &[u32],
        chosen: &[u32],
        rejected: &[u32],
        max_len: usize,
    ) -> Option<Self> {
        Some(Self {
            chosen: sft_example_outcome_from_tokens(prompt.to_vec(), chosen.to_vec(), max_len)
                .into_example()?,
            rejected: sft_example_outcome_from_tokens(prompt.to_vec(), rejected.to_vec(), max_len)
                .into_example()?,
        })
    }

    /// Supervised (response) target tokens of both sides together.
    pub fn supervised_tokens(&self) -> usize {
        [&self.chosen, &self.rejected]
            .iter()
            .map(|e| e.loss_mask.iter().filter(|&&m| m != 0).count())
            .sum()
    }
}

/// Tokenize one preference example into a [`PreferencePair`], with the chat
/// template and response-only masking of [`build_sft_example`]. Pairs where
/// either side keeps no response token within `max_len` are dropped
/// (`Ok(None)`).
///
/// # Errors
///
/// If the tokenizer fails to encode the prompt or a response.
pub fn build_preference_pair(
    tokenizer: &Tokenizer,
    prompt: &str,
    chosen: &str,
    rejected: &str,
    system: Option<&str>,
    use_chat_template: bool,
    max_len: usize,
) -> Result<Option<PreferencePair>, String> {
    if use_chat_template {
        let (cp, cr) = render_sft_row(tokenizer, prompt, chosen, system)?;
        let (rp, rr) = render_sft_row(tokenizer, prompt, rejected, system)?;
        let (Some(chosen), Some(rejected)) = (
            sft_example_outcome_from_tokens(cp, cr, max_len).into_example(),
            sft_example_outcome_from_tokens(rp, rr, max_len).into_example(),
        ) else {
            return Ok(None);
        };
        return Ok(Some(PreferencePair { chosen, rejected }));
    }
    let prompt_tokens = tokenizer.encode(prompt)?;
    let chosen_tokens = tokenizer.encode_continuation(chosen)?;
    let rejected_tokens = tokenizer.encode_continuation(rejected)?;
    Ok(PreferencePair::from_tokens(
        &prompt_tokens,
        &chosen_tokens,
        &rejected_tokens,
        max_len,
    ))
}

/// One raw line or array entry of a preference dataset, before tokenizing.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct PreferenceRecord {
    /// The user prompt.
    pub prompt: String,
    /// The preferred response.
    pub chosen: String,
    /// The dispreferred response.
    pub rejected: String,
    /// An optional system message.
    #[serde(default)]
    pub system: Option<String>,
}

/// The records of a preference dataset in `content`: a JSON array of
/// objects when `json_array` is set, else one object per line (blank lines
/// are skipped). Each object needs `"prompt"`, `"chosen"` and `"rejected"`
/// and may hold `"system"`.
///
/// # Errors
///
/// If the content is not that shape. The message names the line of a JSONL
/// record, and the field serde found missing.
pub fn parse_preference_records(
    content: &str,
    json_array: bool,
) -> Result<Vec<PreferenceRecord>, String> {
    const SHAPE: &str = "{\"prompt\": ..., \"chosen\": ..., \"rejected\": ...}";
    if json_array {
        return serde_json::from_str(content)
            .map_err(|e| format!("expected a JSON array of {SHAPE} objects: {e}"));
    }
    let mut records = Vec::new();
    for (line_no, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record = serde_json::from_str::<PreferenceRecord>(line)
            .map_err(|e| format!("line {}: expected {SHAPE}: {e}", line_no + 1))?;
        records.push(record);
    }
    Ok(records)
}

/// Read a preference dataset file with [`parse_preference_records`]: a
/// `.json` file is an array, any other extension is JSONL.
///
/// # Errors
///
/// If the file cannot be read or is not a preference dataset; the message
/// starts with the path.
pub fn read_preference_records<P: AsRef<Path>>(path: P) -> Result<Vec<PreferenceRecord>, String> {
    let path = path.as_ref();
    let content = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json_array = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    parse_preference_records(&content, json_array).map_err(|e| format!("{}: {e}", path.display()))
}

/// Tokenize one or more `(label, records)` preference sets with one shared run-wide
/// chat template decision, returning `(pair_sets, used_shipped, warning)`.
///
/// # Errors
/// If a record fails under `TemplatePolicy::RequireShipped` or under the legacy path;
/// the message names its position.
pub fn build_preference_pairs_sets(
    sets: &[(&str, &[PreferenceRecord])],
    tokenizer: &Tokenizer,
    use_chat: bool,
    policy: TemplatePolicy,
    max_len: usize,
) -> Result<PreferencePairSets, String> {
    let all: Vec<(&str, usize, &PreferenceRecord)> = sets
        .iter()
        .flat_map(|&(label, recs)| recs.iter().enumerate().map(move |(i, r)| (label, i + 1, r)))
        .collect();
    let (built, shipped, warning) = encode_run_with_template_decision(
        &all,
        |_, (label, n, _)| format!("{label} {n}"),
        tokenizer,
        policy.for_chat(use_chat),
        |(_, _, r)| {
            build_preference_pair(
                tokenizer,
                &r.prompt,
                &r.chosen,
                &r.rejected,
                r.system.as_deref(),
                true,
                max_len,
            )
        },
        |(_, _, r)| {
            let (p, c) = render_legacy_sft_row(
                tokenizer,
                &r.prompt,
                &r.chosen,
                r.system.as_deref(),
                use_chat,
            )?;
            let (_, rj) = render_legacy_sft_row(
                tokenizer,
                &r.prompt,
                &r.rejected,
                r.system.as_deref(),
                use_chat,
            )?;
            Ok(PreferencePair::from_tokens(&p, &c, &rj, max_len))
        },
    )?;
    let mut iter = built.into_iter();
    let out = sets
        .iter()
        .map(|&(_, recs)| iter.by_ref().take(recs.len()).flatten().collect())
        .collect();
    Ok((out, shipped, warning))
}

/// Tokenize `records` with [`build_preference_pair`]. Pairs where either
/// side keeps no response token within `max_len` are dropped.
///
/// # Errors
///
/// If the tokenizer fails to encode a record; the message names its position.
pub fn build_preference_pairs(
    records: &[PreferenceRecord],
    tokenizer: &Tokenizer,
    use_chat_template: bool,
    max_len: usize,
) -> Result<Vec<PreferencePair>, String> {
    let (mut sets, _, warning) = build_preference_pairs_sets(
        &[("record", records)],
        tokenizer,
        use_chat_template,
        TemplatePolicy::Auto,
        max_len,
    )?;
    if let Some(w) = warning {
        eprintln!("{w}");
    }
    Ok(sets.remove(0))
}

impl Default for TextDataset {
    fn default() -> Self {
        Self::new()
    }
}

impl Dataset for TextDataset {
    fn len(&self) -> usize {
        match &self.samples {
            Samples::Owned(examples) => examples.len(),
            Samples::Packed(packed) => packed.count,
        }
    }

    fn get(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        match &self.samples {
            Samples::Owned(examples) => {
                let sample = &examples[idx];
                (sample.input_ids.clone(), sample.target_ids.clone())
            }
            Samples::Packed(packed) => {
                let window = packed.tokens_of(idx);
                (window[..packed.window - 1].to_vec(), window[1..].to_vec())
            }
        }
    }

    fn get_loss_mask(&self, idx: usize) -> Option<Vec<u8>> {
        match &self.samples {
            Samples::Owned(examples) => Some(examples[idx].loss_mask.clone()),
            Samples::Packed(packed) => Some(packed.loss_mask(idx)),
        }
    }

    fn sequence_len(&self, idx: usize) -> usize {
        match &self.samples {
            Samples::Owned(examples) => {
                let sample = &examples[idx];
                sample.input_ids.len().max(sample.target_ids.len())
            }
            Samples::Packed(packed) => packed.window - 1,
        }
    }
}

/// Batch of training data
pub struct Batch {
    /// Unpadded inputs, one per sequence.
    pub input_ids: Vec<Vec<u32>>,
    /// Unpadded targets, one per sequence.
    pub target_ids: Vec<Vec<u32>>,
    /// Inputs right-padded to `max_seq_len` with the pad token.
    pub padded_input_ids: Vec<Vec<u32>>,
    /// Targets right-padded to `max_seq_len` with the pad token.
    pub padded_target_ids: Vec<Vec<u32>>,
    /// 1 for real tokens, 0 for padding.
    pub attention_mask: Vec<Vec<u8>>,
    /// Per-sample loss masks aligned with padded targets (1 = train, 0 = ignore).
    pub loss_masks: Vec<Vec<u8>>,
    /// Number of sequences.
    pub batch_size: usize,
    /// Length of the longest sequence.
    pub max_seq_len: usize,
}

/// DataLoader for iterating over datasets with batching
pub struct DataLoader<D: Dataset> {
    dataset: Arc<D>,
    batch_size: usize,
    pad_token_id: u32,
    shuffle: bool,
    length_buckets: bool,
    base_indices: Vec<usize>,
    indices: Vec<usize>,
    current_idx: usize,
    seed: Option<u64>,
    epoch: u64,
}

impl<D: Dataset> DataLoader<D> {
    /// A loader over the whole dataset, padding with token 0.
    pub fn new(dataset: D, batch_size: usize, shuffle: bool) -> Self {
        Self::new_with_pad_token(dataset, batch_size, shuffle, 0)
    }

    /// A loader over only `indices` of the dataset (e.g. one rank's shard).
    pub fn new_with_indices(
        dataset: D,
        batch_size: usize,
        shuffle: bool,
        pad_token_id: u32,
        indices: Vec<usize>,
    ) -> Self {
        Self {
            dataset: Arc::new(dataset),
            batch_size: batch_size.max(1),
            pad_token_id,
            shuffle,
            length_buckets: false,
            base_indices: indices.clone(),
            indices,
            current_idx: 0,
            seed: None,
            epoch: 0,
        }
    }

    /// A loader over the whole dataset, padding with `pad_token_id`.
    pub fn new_with_pad_token(
        dataset: D,
        batch_size: usize,
        shuffle: bool,
        pad_token_id: u32,
    ) -> Self {
        let indices: Vec<usize> = (0..dataset.len()).collect();
        Self::new_with_indices(dataset, batch_size, shuffle, pad_token_id, indices)
    }

    /// Make shuffling reproducible: epoch `e` uses an order derived from
    /// `seed` and `e` only (see [`set_epoch`](Self::set_epoch)).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Batch samples of similar length together: each epoch sorts the
    /// shuffled order by [`Dataset::sequence_len`] (stable, so equal lengths
    /// keep their shuffled order), cuts it into batches of `batch_size` and
    /// shuffles the order of the batches. A batch then pads to a length close
    /// to that of each of its rows. It has no effect without shuffling, and
    /// the last batch of an epoch can be the shorter one anywhere in it.
    pub fn with_length_buckets(mut self) -> Self {
        self.length_buckets = true;
        self
    }

    /// Select the epoch whose order the next [`reset`](Self::reset) produces.
    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }

    /// Rewind to the first batch, reshuffling when shuffling is on. With a
    /// seed the order depends only on the seed and the epoch; without one it
    /// is seeded from the clock.
    pub fn reset(&mut self) {
        self.current_idx = 0;
        self.indices.clone_from(&self.base_indices);
        if self.shuffle {
            let seed = match self.seed {
                Some(seed) => seed ^ self.epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                None => {
                    use std::time::{SystemTime, UNIX_EPOCH};
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0)
                }
            };
            let mut rng = SimpleRng::new(seed);
            shuffle_in_place(&mut self.indices, &mut rng);
            if self.length_buckets {
                let dataset = &self.dataset;
                // `sort_by_cached_key` is stable.
                self.indices
                    .sort_by_cached_key(|&i| dataset.sequence_len(i));
                let mut batches: Vec<&[usize]> = self.indices.chunks(self.batch_size).collect();
                shuffle_in_place(&mut batches, &mut rng);
                self.indices = batches.concat();
            }
        }
    }

    /// Number of batches per epoch
    pub fn num_batches(&self) -> usize {
        self.indices.len().div_ceil(self.batch_size)
    }

    /// Total number of samples
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

impl<D: Dataset> Iterator for DataLoader<D> {
    type Item = Batch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.current_idx >= self.indices.len() {
            return None;
        }

        let end = std::cmp::min(self.current_idx + self.batch_size, self.indices.len());
        let batch_indices = &self.indices[self.current_idx..end];

        let mut input_ids = Vec::with_capacity(batch_indices.len());
        let mut target_ids = Vec::with_capacity(batch_indices.len());
        let mut loss_masks_raw = Vec::with_capacity(batch_indices.len());
        let mut max_seq_len = 0usize;

        for &idx in batch_indices {
            let (inp, tgt) = self.dataset.get(idx);
            let mask = self
                .dataset
                .get_loss_mask(idx)
                .unwrap_or_else(|| vec![1u8; tgt.len()]);
            max_seq_len = max_seq_len.max(inp.len()).max(tgt.len());
            input_ids.push(inp);
            target_ids.push(tgt);
            loss_masks_raw.push(mask);
        }

        let mut padded_input_ids = Vec::with_capacity(batch_indices.len());
        let mut padded_target_ids = Vec::with_capacity(batch_indices.len());
        let mut attention_mask = Vec::with_capacity(batch_indices.len());
        let mut loss_masks = Vec::with_capacity(batch_indices.len());
        for ((inp, tgt), loss_mask) in input_ids.iter().zip(&target_ids).zip(&loss_masks_raw) {
            let valid_len = inp.len().min(tgt.len());
            let mut padded_inp = inp.clone();
            padded_inp.resize(max_seq_len, self.pad_token_id);
            let mut padded_tgt = tgt.clone();
            padded_tgt.resize(max_seq_len, self.pad_token_id);
            let mut attn = vec![0u8; max_seq_len];
            attn.iter_mut().take(valid_len).for_each(|m| *m = 1);
            let mut padded_loss = vec![0u8; max_seq_len];
            for (dst, src) in padded_loss.iter_mut().zip(loss_mask.iter()).take(valid_len) {
                *dst = *src;
            }
            padded_input_ids.push(padded_inp);
            padded_target_ids.push(padded_tgt);
            attention_mask.push(attn);
            loss_masks.push(padded_loss);
        }

        self.current_idx = end;

        Some(Batch {
            batch_size: batch_indices.len(),
            input_ids,
            target_ids,
            padded_input_ids,
            padded_target_ids,
            attention_mask,
            loss_masks,
            max_seq_len,
        })
    }
}

/// The order of `0..len` for `epoch` of a run seeded with `seed`: the
/// shuffle a seeded [`DataLoader`] uses, for data it does not hold (such as
/// preference pairs).
pub fn shuffled_indices(len: usize, seed: u64, epoch: u64) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..len).collect();
    let mut rng = SimpleRng::new(seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    shuffle_in_place(&mut indices, &mut rng);
    indices
}

/// Fisher-Yates shuffle of `items`.
fn shuffle_in_place<T>(items: &mut [T], rng: &mut SimpleRng) {
    for i in (1..items.len()).rev() {
        let j = (rng.next() >> 33) as usize % (i + 1);
        items.swap(i, j);
    }
}

/// Simple LCG random number generator (no external deps)
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(1),
        }
    }

    fn next(&mut self) -> u64 {
        // LCG constants from Numerical Recipes
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        self.state
    }
}

/// Reads little-endian `u32` tokens from `reader` until it ends into a buffer of `capacity` tokens
/// (the expected count: it only sizes the allocation).
// Bytes after the last whole token are ignored. A read that stops inside a token is continued, so
// the result does not depend on how the reader splits its output.
fn read_tokens(mut reader: impl Read, capacity: usize) -> Result<Vec<u32>, std::io::Error> {
    let mut tokens: Vec<u32> = Vec::with_capacity(capacity);
    // A multiple of four, so a full chunk never splits a token.
    let mut chunk = vec![0u8; 1 << 20];
    let mut carry = 0usize;
    loop {
        let read = reader.read(&mut chunk[carry..])?;
        if read == 0 {
            return Ok(tokens);
        }
        let filled = carry + read;
        let whole = filled - filled % 4;
        for bytes in chunk[..whole].as_chunks::<4>().0 {
            tokens.push(u32::from_le_bytes(*bytes));
        }
        chunk.copy_within(whole..filled, 0);
        carry = filled - whole;
    }
}

/// Greedily packs `sequences` into windows of at most `max_len` tokens.
///
/// A sequence longer than `max_len` is cut into `max_len`-sized pieces. A
/// window is closed when the next piece would not fit. Windows need at least
/// two tokens (one input, one target): a single leftover token that cannot be
/// joined with what follows is dropped.
fn pack_windows(sequences: Vec<Vec<u32>>, max_len: usize) -> Vec<Vec<u32>> {
    let mut packed = Vec::new();
    if max_len < 2 {
        return packed;
    }
    let mut current: Vec<u32> = Vec::new();
    for seq in sequences {
        for piece in seq.chunks(max_len) {
            if current.len() + piece.len() > max_len {
                if current.len() >= 2 {
                    packed.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
            current.extend_from_slice(piece);
        }
    }
    if current.len() >= 2 {
        packed.push(current);
    }
    packed
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn test_text_dataset() {
        let dataset = TextDataset::from_sequences(vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]]);
        assert_eq!(dataset.len(), 2);

        let (inp, tgt) = dataset.get(0);
        assert_eq!(inp, vec![1, 2, 3]);
        assert_eq!(tgt, vec![2, 3, 4]);
        assert_eq!(dataset.get_loss_mask(0).unwrap(), vec![1, 1, 1]);
    }

    #[test]
    fn sft_example_masks_only_response_tokens() {
        let prompt = vec![10, 11, 12];
        let response = vec![20, 21];
        let example = TrainingExample::from_sft_prompt_response(prompt, response);
        // full = [10,11,12,20,21]
        // input = [10,11,12,20]
        // target = [11,12,20,21]
        assert_eq!(example.input_ids, vec![10, 11, 12, 20]);
        assert_eq!(example.target_ids, vec![11, 12, 20, 21]);
        assert_eq!(example.loss_mask, vec![0, 0, 1, 1]);
    }

    #[test]
    fn preference_pair_masks_only_each_response() {
        let pair = PreferencePair::from_tokens(&[10, 11, 12], &[20, 21], &[30, 31, 32], 16)
            .expect("both sides fit");
        // chosen full = [10,11,12,20,21]; rejected full = [10,11,12,30,31,32].
        assert_eq!(pair.chosen.input_ids, vec![10, 11, 12, 20]);
        assert_eq!(pair.chosen.target_ids, vec![11, 12, 20, 21]);
        assert_eq!(pair.chosen.loss_mask, vec![0, 0, 1, 1]);
        assert_eq!(pair.rejected.input_ids, vec![10, 11, 12, 30, 31]);
        assert_eq!(pair.rejected.target_ids, vec![11, 12, 30, 31, 32]);
        assert_eq!(pair.rejected.loss_mask, vec![0, 0, 1, 1, 1]);
        assert_eq!(pair.supervised_tokens(), 5);
        // The same masking as an SFT example of each side.
        let sft = TrainingExample::from_sft_prompt_response(vec![10, 11, 12], vec![30, 31, 32]);
        assert_eq!(pair.rejected.loss_mask, sft.loss_mask);
    }

    #[test]
    fn preference_pair_is_cut_per_side_and_dropped_without_room() {
        // max_len 4 keeps the prompt and the first response tokens of each side.
        let pair = PreferencePair::from_tokens(&[10, 11, 12], &[20, 21], &[30, 31, 32], 4)
            .expect("both sides keep a response token");
        assert_eq!(pair.chosen.loss_mask, vec![0, 0, 1, 1]);
        assert_eq!(pair.rejected.input_ids, vec![10, 11, 12, 30]);
        assert_eq!(pair.rejected.target_ids, vec![11, 12, 30, 31]);
        assert_eq!(pair.rejected.loss_mask, vec![0, 0, 1, 1]);
        // A prompt longer than max_len leaves no response token on either side.
        assert!(PreferencePair::from_tokens(&[10, 11, 12], &[20], &[30], 2).is_none());
        // An empty response on one side drops the whole pair.
        assert!(PreferencePair::from_tokens(&[10, 11, 12], &[20], &[], 16).is_none());
    }

    #[test]
    fn preference_records_parse_jsonl_with_an_optional_system() {
        let text = "{\"prompt\": \"p1\", \"chosen\": \"c1\", \"rejected\": \"r1\"}\n\n\
                    {\"prompt\": \"p2\", \"chosen\": \"c2\", \"rejected\": \"r2\", \"system\": \"s\"}\n";
        let records = parse_preference_records(text, false).expect("two records");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].system, None);
        assert_eq!(records[1].system.as_deref(), Some("s"));
        assert_eq!(records[1].rejected, "r2");
    }

    #[test]
    fn preference_records_parse_a_json_array() {
        let text = "[{\"prompt\": \"p\", \"chosen\": \"c\", \"rejected\": \"r\"}]";
        let records = parse_preference_records(text, true).expect("one record");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].chosen, "c");
    }

    #[test]
    fn preference_records_name_the_line_and_field_that_is_missing() {
        let text = "{\"prompt\": \"p\", \"chosen\": \"c\", \"rejected\": \"r\"}\n\
                    {\"prompt\": \"p\", \"chosen\": \"c\"}\n";
        let err = parse_preference_records(text, false).expect_err("rejected is missing");
        assert!(err.starts_with("line 2:"), "{err}");
        assert!(err.contains("missing field `rejected`"), "{err}");
        let err =
            parse_preference_records("[{\"prompt\": \"p\"}]", true).expect_err("chosen is missing");
        assert!(err.contains("missing field `chosen`"), "{err}");
        // An SFT file is not a preference file.
        let sft = "{\"prompt\": \"p\", \"response\": \"r\"}";
        assert!(parse_preference_records(sft, false).is_err());
        // A JSON object where an array is expected.
        let object = "{\"prompt\": \"p\", \"chosen\": \"c\", \"rejected\": \"r\"}";
        assert!(parse_preference_records(object, true).is_err());
    }

    #[test]
    fn test_dataloader_batching() {
        let dataset = TextDataset::from_sequences(vec![
            vec![1, 2],
            vec![3, 4],
            vec![5, 6],
            vec![7, 8],
            vec![9, 10],
        ]);
        let loader = DataLoader::new(dataset, 2, false);
        assert_eq!(loader.num_batches(), 3);
    }

    #[test]
    fn shuffled_indices_follow_the_seeded_loader() {
        let sequences: Vec<Vec<u32>> = (0..9u32).map(|i| vec![i, i + 100]).collect();
        let mut loader =
            DataLoader::new(TextDataset::from_sequences(sequences), 1, true).with_seed(7);
        loader.set_epoch(3);
        loader.reset();
        let from_loader: Vec<usize> = loader.map(|b| b.input_ids[0][0] as usize).collect();
        let order = shuffled_indices(9, 7, 3);
        assert_eq!(order, from_loader);
        assert_ne!(order, (0..9).collect::<Vec<_>>());
        assert_ne!(order, shuffled_indices(9, 7, 4));
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..9).collect::<Vec<_>>());
    }

    /// `lengths[i]` input tokens for example `i`, whose first token is `i`.
    fn dataset_of_lengths(lengths: &[usize]) -> TextDataset {
        TextDataset::from_sequences(
            lengths
                .iter()
                .enumerate()
                .map(|(i, &len)| {
                    let mut tokens = vec![7u32; len + 1];
                    tokens[0] = i as u32;
                    tokens
                })
                .collect(),
        )
    }

    /// The batches of one epoch, each as the example numbers it holds.
    fn epoch_batches_of(loader: &mut DataLoader<TextDataset>, epoch: u64) -> Vec<Vec<usize>> {
        loader.set_epoch(epoch);
        loader.reset();
        loader
            .map(|b| b.input_ids.iter().map(|row| row[0] as usize).collect())
            .collect()
    }

    fn mixed_lengths() -> Vec<usize> {
        (0..23).map(|i| 3 + (i * 7) % 11).collect()
    }

    #[test]
    fn length_buckets_hold_every_example_once_per_epoch() {
        let lengths = mixed_lengths();
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 4, true)
            .with_seed(5)
            .with_length_buckets();
        for epoch in 0..3 {
            let batches = epoch_batches_of(&mut loader, epoch);
            assert_eq!(batches.len(), 6);
            // Every batch is full except one of 3 rows.
            assert_eq!(batches.iter().filter(|b| b.len() == 3).count(), 1);
            let mut seen: Vec<usize> = batches.concat();
            seen.sort_unstable();
            assert_eq!(seen, (0..23).collect::<Vec<_>>());
        }
    }

    #[test]
    fn length_buckets_group_neighbours_in_sorted_length() {
        let lengths = mixed_lengths();
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 4, true)
            .with_seed(5)
            .with_length_buckets();
        let batches = epoch_batches_of(&mut loader, 0);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for batch in &batches {
            let in_batch: Vec<usize> = batch.iter().map(|&i| lengths[i]).collect();
            // Rows inside a batch are in non-decreasing length.
            assert!(in_batch.windows(2).all(|w| w[0] <= w[1]), "{in_batch:?}");
            ranges.push((in_batch[0], in_batch[in_batch.len() - 1]));
        }
        // Taken by length, the batches do not overlap: the longest row of one
        // is no longer than the shortest row of the next.
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "{ranges:?}");
        // The batch order is shuffled, not sorted.
        let mins: Vec<usize> = batches.iter().map(|b| lengths[b[0]]).collect();
        assert!(mins.windows(2).any(|w| w[0] > w[1]), "{mins:?}");
    }

    #[test]
    fn length_buckets_pad_to_the_sorted_minimum() {
        // Lengths 1..=8 in batches of 2 pad to 2, 4, 6 and 8 whatever the order
        // is: 2 * (2 + 4 + 6 + 8) = 40 cells for 36 real tokens.
        let lengths: Vec<usize> = (1..=8).collect();
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 2, true)
            .with_seed(11)
            .with_length_buckets();
        loader.reset();
        let padded: usize = loader.map(|b| b.max_seq_len * b.batch_size).sum();
        assert_eq!(padded, 40);
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 2, true).with_seed(11);
        loader.reset();
        let unbucketed: usize = loader.map(|b| b.max_seq_len * b.batch_size).sum();
        assert!(unbucketed > 40, "{unbucketed}");
    }

    #[test]
    fn length_buckets_are_deterministic_per_seed_and_epoch() {
        // Few distinct lengths, so ties are common and the tie order shows.
        let lengths: Vec<usize> = (0..30).map(|i| 4 + i % 3).collect();
        let make = |seed: u64| {
            DataLoader::new(dataset_of_lengths(&lengths), 4, true)
                .with_seed(seed)
                .with_length_buckets()
        };
        let first = epoch_batches_of(&mut make(9), 2);
        assert_eq!(first, epoch_batches_of(&mut make(9), 2));
        assert_ne!(first, epoch_batches_of(&mut make(9), 3));
        assert_ne!(first, epoch_batches_of(&mut make(10), 2));
        // A loader that already ran other epochs gives the same epoch order.
        let mut used = make(9);
        let _ = epoch_batches_of(&mut used, 0);
        assert_eq!(first, epoch_batches_of(&mut used, 2));
    }

    #[test]
    fn without_length_buckets_the_order_is_the_old_shuffle() {
        let lengths = mixed_lengths();
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 4, true).with_seed(5);
        for epoch in 0..3 {
            let expected: Vec<Vec<usize>> = shuffled_indices(23, 5, epoch)
                .chunks(4)
                .map(<[usize]>::to_vec)
                .collect();
            assert_eq!(epoch_batches_of(&mut loader, epoch), expected);
        }
    }

    #[test]
    fn length_buckets_leave_an_unshuffled_loader_alone() {
        let lengths = mixed_lengths();
        let mut loader = DataLoader::new(dataset_of_lengths(&lengths), 4, false)
            .with_seed(5)
            .with_length_buckets();
        let batches = epoch_batches_of(&mut loader, 0);
        assert_eq!(batches.concat(), (0..23).collect::<Vec<_>>());
    }

    #[test]
    fn test_dataloader_pads_and_masks_batches() {
        let dataset = TextDataset::from_sequences(vec![vec![1, 2, 3, 4], vec![5, 6, 7]]);
        let mut loader = DataLoader::new_with_pad_token(dataset, 2, false, 99);
        let batch = loader.next().expect("expected batch");
        assert_eq!(batch.max_seq_len, 3);
        assert_eq!(batch.padded_input_ids[0], vec![1, 2, 3]);
        assert_eq!(batch.padded_input_ids[1], vec![5, 6, 99]);
        assert_eq!(batch.padded_target_ids[1], vec![6, 7, 99]);
        assert_eq!(batch.attention_mask[0], vec![1, 1, 1]);
        assert_eq!(batch.attention_mask[1], vec![1, 1, 0]);
        assert_eq!(batch.loss_masks[1], vec![1, 1, 0]);
    }

    #[test]
    fn packed_bin_and_txt_share_next_token_mask_semantics() {
        // Pretrain windows from packed tokens should mark every target as supervised.
        let packed = TextDataset::from_packed_tokens(vec![1, 2, 3, 4, 5, 6], 4);
        assert!(!packed.is_empty());
        for idx in 0..packed.len() {
            let mask = packed.get_loss_mask(idx).unwrap();
            assert!(mask.iter().all(|&m| m == 1));
            let (inp, tgt) = packed.get(idx);
            assert_eq!(inp.len(), tgt.len());
            assert_eq!(mask.len(), tgt.len());
        }

        // Raw short sequences (txt line analogue) use the same next-token mask rule.
        let lines = TextDataset::from_sequences(vec![vec![9, 8, 7, 6]]);
        assert_eq!(lines.get_loss_mask(0).unwrap(), vec![1, 1, 1]);
    }

    #[test]
    fn sft_dataloader_preserves_response_mask_under_padding() {
        let mut dataset = TextDataset::new();
        dataset.add_example(TrainingExample::from_sft_prompt_response(
            vec![1, 2, 3],
            vec![4, 5],
        ));
        dataset.add_example(TrainingExample::from_sft_prompt_response(
            vec![10, 11],
            vec![12],
        ));
        let mut loader = DataLoader::new_with_pad_token(dataset, 2, false, 0);
        let batch = loader.next().expect("batch");
        // First example mask was [0,0,1,1]; padding should keep prompt=0 and pad=0.
        assert_eq!(batch.loss_masks[0].iter().filter(|&&m| m == 1).count(), 2);
        assert!(batch.loss_masks[0].iter().take(2).all(|&m| m == 0));
        // Second example response-only positions stay marked.
        assert!(batch.loss_masks[1].contains(&1));
        assert!(batch.loss_masks[1].contains(&0));
    }

    #[test]
    fn pack_windows_never_exceeds_max_len() {
        let tokens: Vec<u32> = (0..5000u32).collect();
        let windows = pack_windows(vec![tokens.clone()], 256);
        assert_eq!(windows.len(), 20);
        assert!(windows.iter().all(|w| w.len() <= 256));
        let flat: Vec<u32> = windows.into_iter().flatten().collect();
        assert_eq!(flat, tokens);
    }

    #[test]
    fn pack_windows_joins_short_sequences() {
        let windows = pack_windows(vec![vec![1, 2], vec![3, 4], vec![5, 6, 7]], 4);
        assert_eq!(windows, vec![vec![1, 2, 3, 4], vec![5, 6, 7]]);
    }

    #[test]
    fn pack_windows_splits_a_long_sequence_after_a_short_one() {
        let windows = pack_windows(vec![vec![1, 2], vec![3, 4, 5, 6, 7, 8, 9]], 3);
        assert_eq!(windows, vec![vec![1, 2], vec![3, 4, 5], vec![6, 7, 8]]);
    }

    #[test]
    fn pack_windows_drops_a_single_token_that_cannot_be_joined() {
        let windows = pack_windows(vec![vec![1], vec![2, 3, 4]], 3);
        assert_eq!(windows, vec![vec![2, 3, 4]]);
    }

    #[test]
    fn pack_windows_handles_empty_and_tiny_limits() {
        let windows = pack_windows(vec![vec![], vec![1, 2]], 4);
        assert_eq!(windows, vec![vec![1, 2]]);
        assert!(pack_windows(vec![vec![1, 2, 3], vec![4, 5]], 1).is_empty());
    }

    #[test]
    fn pack_sequences_builds_one_example_per_window() {
        let tokens: Vec<u32> = (0..10u32).collect();
        let dataset = TextDataset::pack_sequences(vec![tokens.clone()], 4);
        assert_eq!(
            dataset.examples().len(),
            pack_windows(vec![tokens], 4).len()
        );
        assert_eq!(dataset.examples().len(), 3);
    }

    /// A packed token file in a fresh temp directory, with `extra` bytes
    /// after the tokens.
    fn write_token_bin(tag: &str, tokens: &[u32], extra: &[u8]) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor_data_{}_{tag}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tokens.bin");
        let mut bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        bytes.extend_from_slice(extra);
        fs::write(&path, bytes).unwrap();
        path
    }

    /// Window `w` of tokens 100..130 cut at length 4 (stride 3): the inputs
    /// and targets worked out by hand from the token values.
    fn pinned_window(w: u32) -> (Vec<u32>, Vec<u32>) {
        let first = 100 + 3 * w;
        (
            vec![first, first + 1, first + 2],
            vec![first + 1, first + 2, first + 3],
        )
    }

    /// 30 tokens (100..130) and two stray bytes, windows of 4 tokens: nine windows that overlap by
    /// one token, the last three tokens and the stray bytes unused.
    // Pinned from the code before the data set held its tokens once.
    #[test]
    fn token_bin_windows_are_pinned() {
        let tokens: Vec<u32> = (100..130).collect();
        let path = write_token_bin("pinned", &tokens, &[0xAA, 0xBB]);
        let dataset = TextDataset::from_token_bin(&path, 4).unwrap();
        assert_eq!(dataset.len(), 9);
        let expected_inputs = [
            [100, 101, 102],
            [103, 104, 105],
            [106, 107, 108],
            [109, 110, 111],
            [112, 113, 114],
            [115, 116, 117],
            [118, 119, 120],
            [121, 122, 123],
            [124, 125, 126],
        ];
        for (w, inputs) in expected_inputs.iter().enumerate() {
            let (inp, tgt) = dataset.get(w);
            assert_eq!(inp, inputs.to_vec(), "inputs of window {w}");
            assert_eq!(
                tgt,
                inputs.iter().map(|t| t + 1).collect::<Vec<_>>(),
                "targets of window {w}"
            );
            assert_eq!(dataset.get_loss_mask(w).unwrap(), vec![1, 1, 1]);
            assert_eq!(dataset.sequence_len(w), 3);
        }
    }

    #[test]
    fn packed_windows_at_the_edges_are_pinned() {
        // Exactly one window.
        let one = TextDataset::from_packed_tokens(vec![5, 6, 7, 8], 4);
        assert_eq!(one.len(), 1);
        assert_eq!(one.get(0), (vec![5, 6, 7], vec![6, 7, 8]));
        // Seven tokens: windows at 0 and 3, which share token 8.
        let two = TextDataset::from_packed_tokens(vec![1, 2, 3, 4, 5, 6, 7], 4);
        assert_eq!(two.len(), 2);
        assert_eq!(two.get(1), (vec![4, 5, 6], vec![5, 6, 7]));
        // Two tokens at length 2: stride 1, one input and one target each.
        let pairs = TextDataset::from_packed_tokens(vec![9, 8, 7], 2);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs.get(0), (vec![9], vec![8]));
        assert_eq!(pairs.get(1), (vec![8], vec![7]));
        // Too short, or a window under two tokens: nothing.
        assert!(TextDataset::from_packed_tokens(vec![1, 2, 3], 4).is_empty());
        assert!(TextDataset::from_packed_tokens(vec![1, 2, 3], 1).is_empty());
        assert!(TextDataset::from_packed_tokens(Vec::new(), 4).is_empty());
        // A token file with fewer than four bytes holds no token.
        let path = write_token_bin("short", &[], &[1, 2, 3]);
        assert!(TextDataset::from_token_bin(&path, 2).unwrap().is_empty());
    }

    /// The shuffle of the seeded loader over those nine windows, computed with a separate
    /// implementation of the generator and the Fisher-Yates swap: epoch 0 and epoch 1 of seed 7.
    // A resumed run starts its loader at the saved epoch and skips whole micro-batches, so it sees
    // these orders.
    #[test]
    fn seeded_loader_order_over_the_windows_is_pinned() {
        let tokens: Vec<u32> = (100..130).collect();
        let path = write_token_bin("order", &tokens, &[]);
        for (epoch, order) in [
            (0u64, [4u32, 8, 3, 7, 0, 1, 2, 6, 5]),
            (1, [3, 4, 1, 5, 0, 7, 6, 8, 2]),
        ] {
            let dataset = TextDataset::from_token_bin(&path, 4).unwrap();
            let mut loader = DataLoader::new_with_pad_token(dataset, 2, true, 0).with_seed(7);
            loader.set_epoch(epoch);
            loader.reset();
            let batches: Vec<Batch> = loader.by_ref().collect();
            let sizes: Vec<usize> = batches.iter().map(|b| b.batch_size).collect();
            assert_eq!(sizes, vec![2, 2, 2, 2, 1], "epoch {epoch}");
            let seen_inputs: Vec<Vec<u32>> = batches
                .iter()
                .flat_map(|b| b.input_ids.iter().cloned())
                .collect();
            let seen_targets: Vec<Vec<u32>> = batches
                .iter()
                .flat_map(|b| b.target_ids.iter().cloned())
                .collect();
            let want: Vec<(Vec<u32>, Vec<u32>)> = order.iter().map(|&w| pinned_window(w)).collect();
            assert_eq!(
                seen_inputs,
                want.iter().map(|w| w.0.clone()).collect::<Vec<_>>(),
                "inputs of epoch {epoch}"
            );
            assert_eq!(
                seen_targets,
                want.iter().map(|w| w.1.clone()).collect::<Vec<_>>(),
                "targets of epoch {epoch}"
            );
            for batch in &batches {
                assert!(batch.loss_masks.iter().all(|m| m == &vec![1, 1, 1]));
                assert!(batch.attention_mask.iter().all(|m| m == &vec![1, 1, 1]));
            }
        }
    }

    /// Without shuffling the loader walks the windows in file order.
    #[test]
    fn unshuffled_loader_walks_the_windows_in_file_order() {
        let tokens: Vec<u32> = (100..130).collect();
        let dataset = TextDataset::from_packed_tokens(tokens, 4);
        let mut loader = DataLoader::new_with_pad_token(dataset, 4, false, 0);
        let first = loader.next().unwrap();
        assert_eq!(first.input_ids[3], vec![109, 110, 111]);
        let second = loader.next().unwrap();
        assert_eq!(second.batch_size, 4);
        assert_eq!(second.target_ids[3], vec![122, 123, 124]);
        let third = loader.next().unwrap();
        assert_eq!(third.batch_size, 1);
        assert_eq!(third.input_ids[0], vec![124, 125, 126]);
        assert!(loader.next().is_none());
    }

    /// The memory held for a token stream is the stream itself: about four bytes per token.
    // Counted from the sizes of the structures, not timed.
    #[test]
    fn packed_windows_hold_about_four_bytes_per_token() {
        let count = 102_000usize;
        let tokens: Vec<u32> = (0..count as u32).collect();
        let dataset = TextDataset::from_packed_tokens(tokens, 256);
        assert_eq!(dataset.len(), 399);
        let held = dataset.held_bytes();
        assert!(
            held <= count * 4 + 256,
            "{held} bytes for {count} tokens is {:.2} per token",
            held as f64 / count as f64
        );
        assert!(held >= count * 4, "{held} bytes cannot hold the tokens");
    }

    /// A reader that returns at most three bytes per call.
    struct Trickle<'a>(&'a [u8]);

    impl Read for Trickle<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.0.len().min(3).min(buf.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    #[test]
    fn tokens_read_the_same_however_the_reader_splits_them() {
        let tokens: Vec<u32> = vec![0, 1, 0x0102_0304, u32::MAX, 7, 0xDEAD_BEEF];
        let mut bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(read_tokens(&bytes[..], 0).unwrap(), tokens);
        assert_eq!(read_tokens(Trickle(&bytes), 6).unwrap(), tokens);
        bytes.extend_from_slice(&[9, 9]);
        assert_eq!(read_tokens(Trickle(&bytes), 6).unwrap(), tokens);
        // More than one chunk of the reader's buffer.
        let many: Vec<u32> = (0..300_000u32)
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        let bytes: Vec<u8> = many.iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(read_tokens(Trickle(&bytes), many.len()).unwrap(), many);
        assert_eq!(read_tokens(&bytes[..], many.len()).unwrap(), many);
    }

    #[test]
    fn a_clone_shares_the_tokens_and_a_selection_copies_only_what_it_keeps() {
        let dataset = TextDataset::from_packed_tokens((100..130).collect(), 4);
        let copy = dataset.clone();
        let shared = matches!(
            (&dataset.samples, &copy.samples),
            (Samples::Packed(a), Samples::Packed(b)) if Arc::ptr_eq(&a.tokens, &b.tokens)
        );
        assert!(shared, "a clone must share the token stream");
        assert_eq!(copy.get(8), pinned_window(8));
        // Every other window, as a data-parallel shard takes them.
        let shard = dataset.select(&[1, 3, 5]);
        assert_eq!(shard.len(), 3);
        assert_eq!(shard.get(0), pinned_window(1));
        assert_eq!(shard.get(2), pinned_window(5));
        assert_eq!(shard.get_loss_mask(1).unwrap(), vec![1, 1, 1]);
    }

    #[test]
    fn truncating_and_counting_a_packed_dataset_match_the_examples() {
        let dataset = TextDataset::from_packed_tokens((100..130).collect(), 4);
        assert_eq!(dataset.supervised_tokens(), 27);
        assert_eq!(dataset.input_lengths(), vec![3; 9]);
        let first_four = dataset.clone().truncated(4);
        assert_eq!(first_four.len(), 4);
        assert_eq!(first_four.supervised_tokens(), 12);
        assert_eq!(first_four.examples().len(), 4);
        assert_eq!(first_four.example(3).input_ids, vec![109, 110, 111]);
        assert_eq!(first_four.example(3).target_ids, vec![110, 111, 112]);
        assert_eq!(dataset.truncated(50).len(), 9);
    }

    #[test]
    fn adding_an_example_to_a_packed_dataset_keeps_its_windows() {
        let mut dataset = TextDataset::from_packed_tokens(vec![1, 2, 3, 4, 5, 6, 7], 4);
        dataset.add_sample(vec![8, 9], vec![9, 10]);
        assert_eq!(dataset.len(), 3);
        assert_eq!(dataset.get(0), (vec![1, 2, 3], vec![2, 3, 4]));
        assert_eq!(dataset.get(1), (vec![4, 5, 6], vec![5, 6, 7]));
        assert_eq!(dataset.get(2), (vec![8, 9], vec![9, 10]));
        assert_eq!(dataset.get_loss_mask(0).unwrap(), vec![1, 1, 1]);
    }

    /// A byte-level tokenizer with the ChatML tokens: byte `b` is id `b + 3`,
    /// `<|im_start|>` is 259 and `<|im_end|>` is 260.
    fn chatml_byte_tokenizer() -> Tokenizer {
        let json = ferrotensor_loader::tokenizer::with_chatml_tokens(
            ferrotensor_loader::tokenizer::byte_level_tokenizer_json(),
        )
        .expect("add the ChatML tokens");
        Tokenizer::from_json_text(Path::new("test"), &json.to_string(), None).expect("load")
    }

    #[test]
    fn chatml_conversation_works_when_eos_token_is_endoftext() {
        let mut json = ferrotensor_loader::tokenizer::with_chatml_tokens(
            ferrotensor_loader::tokenizer::byte_level_tokenizer_json(),
        )
        .expect("add the ChatML tokens");
        json["model"]["vocab"]["<|endoftext|>"] = serde_json::json!(261);
        json["added_tokens"]
            .as_array_mut()
            .expect("added")
            .push(serde_json::json!({
                "id": 261, "content": "<|endoftext|>", "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true
            }));
        let tok = Tokenizer::from_json_text(
            Path::new("qwen-base.json"),
            &json.to_string(),
            Some(r#"{"eos_token": "<|endoftext|>"}"#),
        )
        .expect("load");
        assert_eq!(tok.eos_token_id, 261);
        let msgs = vec![
            ChatMessage {
                role: ChatRole::User,
                content: "hi".to_string(),
            },
            ChatMessage {
                role: ChatRole::Assistant,
                content: "ok".to_string(),
            },
        ];
        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        append_chat_row(
            &tok,
            &ChatRow::Conversation(msgs),
            ChatLoss::Response,
            &mut tokens,
            &mut mask,
        )
        .expect("conversation row");
        assert!(!tokens.is_empty());
        assert_eq!(tokens.len(), mask.len());
    }

    fn byte_ids(text: &str) -> Vec<u32> {
        text.bytes().map(|b| u32::from(b) + 3).collect()
    }

    /// A byte-level tokenizer with `specials` as added tokens from id 259 and
    /// a post-processor that puts the first of them in front, as the published
    /// Llama 3.2 and Mistral v0.3 files do. `<s>` and `</s>` are renamed away
    /// for Llama 3 and made added tokens otherwise.
    fn bos_adding_tokenizer(specials: &[&str], bos: &str, llama3: bool) -> Tokenizer {
        let mut json = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        let vocab = json["model"]["vocab"].as_object_mut().expect("vocab");
        let mut names: Vec<(u64, &str)> = (259..).zip(specials.iter().copied()).collect();
        if llama3 {
            for (old, new) in [("<s>", "x1"), ("</s>", "x2")] {
                let id = vocab.remove(old).expect("special token");
                vocab.insert(new.to_string(), id);
            }
        } else {
            names.extend([(1, "<s>"), (2, "</s>")]);
        }
        let mut added = Vec::new();
        for &(id, content) in &names {
            vocab.insert(content.to_string(), id.into());
            added.push(serde_json::json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        let id = vocab[bos].clone();
        json["added_tokens"] = serde_json::Value::Array(added);
        let sequence = |name: &str| serde_json::json!({"Sequence": {"id": name, "type_id": 0}});
        let special = serde_json::json!({"SpecialToken": {"id": bos, "type_id": 0}});
        json["post_processor"] = serde_json::json!({
            "type": "TemplateProcessing",
            "single": [special, sequence("A")],
            "pair": [special, sequence("A"), special, sequence("B")],
            "special_tokens": {(bos): {"id": bos, "ids": [id], "tokens": [bos]}}
        });
        Tokenizer::from_json_text(Path::new("test"), &json.to_string(), None).expect("load")
    }

    /// `<|begin_of_text|>` 259, the header markers 260 and 261, `<|eot_id|>` 262.
    fn llama3_byte_tokenizer() -> Tokenizer {
        let specials = [
            "<|begin_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ];
        bos_adding_tokenizer(&specials, "<|begin_of_text|>", true)
    }

    #[test]
    fn an_sft_row_of_a_llama3_tokenizer_has_one_bos_and_a_supervised_eot() {
        let tok = llama3_byte_tokenizer();
        let turn = |role: &str| [vec![260], byte_ids(role), vec![261], byte_ids("\n\n")].concat();
        let want_prompt = [
            vec![259],
            turn("user"),
            byte_ids("hi"),
            vec![262],
            turn("assistant"),
        ]
        .concat();
        let want_response = [byte_ids("yo"), vec![262]].concat();
        let (prompt, response) = render_sft_row(&tok, "hi", "yo", None).expect("render");
        assert_eq!(prompt, want_prompt);
        assert_eq!(response, want_response);

        let example = build_sft_example(&tok, "hi", "yo", None, true, 256)
            .expect("build")
            .expect("fits");
        assert_eq!(example.input_ids.iter().filter(|&&id| id == 259).count(), 1);
        let supervised: Vec<u32> = example
            .target_ids
            .iter()
            .zip(&example.loss_mask)
            .filter(|(_, &m)| m != 0)
            .map(|(&id, _)| id)
            .collect();
        assert_eq!(supervised, want_response);

        let pair = build_preference_pair(&tok, "hi", "yo", "no", None, true, 256)
            .expect("build")
            .expect("fits");
        assert_eq!(pair.chosen.input_ids, example.input_ids);
        assert_eq!(pair.rejected.target_ids.last(), Some(&262));
    }

    #[test]
    fn a_mistral_row_keeps_the_space_before_the_reply() {
        let tok = bos_adding_tokenizer(&["[INST]", "[/INST]"], "<s>", false);
        let (prompt, response) = render_sft_row(&tok, "hi", "yo", None).expect("render");
        let want = [vec![1, 259], byte_ids(" hi"), vec![260]].concat();
        assert_eq!(prompt, want);
        assert_eq!(response, [byte_ids(" yo"), vec![2]].concat());
        let pair = build_preference_pair(&tok, "hi", "yo", "no", None, true, 256)
            .expect("build")
            .expect("fits");
        assert_eq!(pair.chosen.target_ids.last(), Some(&2));
        assert_eq!(pair.chosen.input_ids[want.len()], byte_ids(" ")[0]);
    }

    #[test]
    fn a_conversation_row_is_refused_for_a_template_other_than_chatml() {
        let tok = llama3_byte_tokenizer();
        let row = conversation(&[(ChatRole::User, "u"), (ChatRole::Assistant, "a")]);
        let (mut tokens, mut mask) = (Vec::new(), Vec::new());
        let error = append_chat_row(&tok, &row, ChatLoss::Response, &mut tokens, &mut mask)
            .expect_err("conversation rows are ChatML only");
        assert!(error.contains("Llama 3 chat template"), "{error}");
        assert!(tokens.is_empty() && mask.is_empty());
    }

    fn record(prompt: &str, response: &str, system: Option<&str>) -> SftRecord {
        SftRecord {
            prompt: prompt.to_string(),
            response: response.to_string(),
            system: system.map(str::to_string),
        }
    }

    fn exchange(prompt: &str, response: &str) -> ChatRow {
        ChatRow::Exchange(record(prompt, response, None))
    }

    fn conversation(messages: &[(ChatRole, &str)]) -> ChatRow {
        ChatRow::Conversation(
            messages
                .iter()
                .map(|&(role, content)| ChatMessage {
                    role,
                    content: content.to_string(),
                })
                .collect(),
        )
    }

    fn pack(tok: &Tokenizer, rows: &[ChatRow], loss: ChatLoss) -> (Vec<u32>, Vec<u8>) {
        let (mut tokens, mut mask) = (Vec::new(), Vec::new());
        for row in rows {
            append_chat_row(tok, row, loss, &mut tokens, &mut mask).expect("render");
        }
        (tokens, mask)
    }

    fn temp_file(tag: &str, content: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-rows-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("rows.data");
        fs::write(&path, content).expect("write");
        path
    }

    #[test]
    fn a_rendered_row_is_the_sequence_finetune_trains_on() {
        let tok = chatml_byte_tokenizer();
        for (system, header) in [
            (None, vec![]),
            (
                Some("Be brief."),
                [
                    &[259][..],
                    &byte_ids("system\nBe brief."),
                    &[260],
                    &byte_ids("\n"),
                ]
                .concat(),
            ),
        ] {
            let (prompt, response) = render_sft_row(&tok, "hi", "yo", system).expect("render");
            // By hand: <|im_start|> user\nhi <|im_end|> \n <|im_start|> assistant\n
            let expected_prompt = [
                &header[..],
                &[259],
                &byte_ids("user\nhi"),
                &[260],
                &byte_ids("\n"),
                &[259],
                &byte_ids("assistant\n"),
            ]
            .concat();
            assert_eq!(prompt, expected_prompt, "system {system:?}");
            assert_eq!(response, [&byte_ids("yo")[..], &[260]].concat());
            let example = build_sft_example(&tok, "hi", "yo", system, true, usize::MAX)
                .expect("build")
                .expect("an example");
            let full = [prompt, response].concat();
            assert_eq!(example.input_ids, full[..full.len() - 1]);
            assert_eq!(example.target_ids, full[1..]);
        }
    }

    #[test]
    fn the_chat_stream_masks_the_response_and_the_closing_token() {
        let tok = chatml_byte_tokenizer();
        let rows = [exchange("hi", "yo"), exchange("a", "b")];
        let (tokens, mask) = pack(&tok, &rows, ChatLoss::Response);
        // Row 1: 1 + 7 + 1 + 1 + 1 + 10 = 21 prompt tokens, then "yo" and
        // the closing token. Row 2: 1 + 6 + 1 + 1 + 1 + 10 = 20, then "b"
        // and the closing token. The second row follows at once.
        assert_eq!(tokens.len(), 24 + 22);
        assert_eq!(&tokens[21..25], &[124, 114, 260, 259]);
        assert_eq!(&tokens[44..], &[101, 260]);
        let expected: Vec<u8> = [vec![0; 21], vec![1; 3], vec![0; 20], vec![1; 2]].concat();
        assert_eq!(mask, expected);
        let (same_tokens, all) = pack(&tok, &rows, ChatLoss::All);
        assert_eq!(same_tokens, tokens);
        assert_eq!(all, vec![1u8; 46]);
    }

    #[test]
    fn masked_windows_carry_the_mask_of_their_targets() {
        // Nine tokens, windows of 4 start at 0 and 3 (the next would end at 10).
        // The mask marks tokens 3, 4 and 5 as targets: window 0 predicts tokens
        // 1..=3 (mask 0, 0, 1), window 1 predicts tokens 4..=6 (mask 1, 1, 0).
        let tokens: Vec<u32> = (10..19).collect();
        let mask = vec![0, 0, 0, 1, 1, 1, 0, 0, 0];
        let ds = TextDataset::from_packed_tokens_masked(tokens, mask, 4).expect("windows");
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.get(0), (vec![10, 11, 12], vec![11, 12, 13]));
        assert_eq!(ds.get_loss_mask(0), Some(vec![0, 0, 1]));
        assert_eq!(ds.get(1), (vec![13, 14, 15], vec![14, 15, 16]));
        assert_eq!(ds.get_loss_mask(1), Some(vec![1, 1, 0]));
        // A window with no supervised target is left out.
        let silent = TextDataset::from_packed_tokens_masked((10..19).collect(), vec![0; 9], 4)
            .expect("windows");
        assert!(silent.is_empty());
        // An all-ones mask gives the windows of `from_packed_tokens`.
        let plain = TextDataset::from_packed_tokens((10..19).collect(), 4);
        let ones = TextDataset::from_packed_tokens_masked((10..19).collect(), vec![1; 9], 4)
            .expect("windows");
        assert_eq!(ones.len(), plain.len());
        for i in 0..plain.len() {
            assert_eq!(ones.get(i), plain.get(i));
            assert_eq!(ones.get_loss_mask(i), plain.get_loss_mask(i));
        }
        let error = TextDataset::from_packed_tokens_masked(vec![1, 2, 3], vec![1, 1], 2)
            .map(|_| ())
            .expect_err("lengths differ");
        assert!(error.contains("3 tokens but 2 mask bytes"), "{error}");
    }

    /// Masked windows keep the tokens (4 bytes each) and the mask (1 byte
    /// each) once, plus 8 bytes per kept window, and a clone shares both.
    #[test]
    fn masked_windows_hold_five_bytes_per_token_and_share_the_stream() {
        let count = 102_000usize;
        let tokens: Vec<u32> = (0..count as u32).collect();
        // The loss is on the odd tokens only, so every window keeps a target.
        let mask: Vec<u8> = (0..count).map(|i| (i % 2) as u8).collect();
        let dataset = TextDataset::from_packed_tokens_masked(tokens, mask, 256).expect("windows");
        assert_eq!(dataset.len(), 399);
        let starts = match &dataset.samples {
            Samples::Packed(packed) => packed.starts.clone(),
            Samples::Owned(_) => None,
        }
        .expect("masked windows must be one packed stream with window starts");
        assert_eq!(starts.len(), 399);
        assert_eq!(starts[1], 255);
        let held = dataset.held_bytes();
        assert_eq!(
            held,
            std::mem::size_of::<TextDataset>() + count * 4 + count + starts.capacity() * 8
        );
        // Window 1 starts at token 255: its first target is token 256 (mask 0).
        let (input, target) = dataset.get(1);
        assert_eq!((input[0], target[0]), (255, 256));
        assert_eq!(dataset.get_loss_mask(1).expect("mask")[..3], [0, 1, 0]);
        // 200 even-numbered windows hold 128 odd targets, 199 odd ones hold 127.
        assert_eq!(dataset.supervised_tokens(), 200 * 128 + 199 * 127);
        let copy = dataset.clone();
        let shared = match (&dataset.samples, &copy.samples) {
            (Samples::Packed(a), Samples::Packed(b)) => match (&a.mask, &b.mask) {
                (Some(ma), Some(mb)) => Arc::ptr_eq(&a.tokens, &b.tokens) && Arc::ptr_eq(ma, mb),
                _ => false,
            },
            _ => false,
        };
        assert!(shared, "a clone must share the token vector and the mask");
    }

    #[test]
    fn a_conversation_is_rendered_as_chat_renders_it_and_masks_the_assistant_turns() {
        let tok = chatml_byte_tokenizer();
        let row = conversation(&[
            (ChatRole::User, "hi"),
            (ChatRole::Assistant, "yo"),
            (ChatRole::User, "a"),
            (ChatRole::Assistant, "b"),
        ]);
        let (tokens, mask) = pack(&tok, std::slice::from_ref(&row), ChatLoss::Response);
        // By hand, in tokens (a marker is 1, a byte is 1, "user\n" is 5,
        // "assistant\n" is 10, each closing marker and line break is 1 + 1):
        //   user "hi":      1 + 5 + 2 + 2 = 10, none supervised
        //   assistant "yo": 1 + 10 + 2 + 2 = 15, "yo" and the closing marker supervised
        //   user "a":       1 + 5 + 1 + 2 = 9
        //   assistant "b":  1 + 10 + 1 + 2 = 14, "b" and the closing marker supervised
        assert_eq!(tokens.len(), 10 + 15 + 9 + 14);
        let expected: Vec<u8> = [
            vec![0; 10],
            vec![0; 11],
            vec![1; 3],
            vec![0; 1],
            vec![0; 9],
            vec![0; 11],
            vec![1; 2],
            vec![0; 1],
        ]
        .concat();
        assert_eq!(mask, expected);
        // The assistant turn "yo" and its closing marker are ids 124, 114, 260.
        assert_eq!(&tokens[21..25], &[124, 114, 260, byte_ids("\n")[0]]);
        // Chat prompts the fourth message with the first three and the header
        // of an assistant turn: those are the tokens before "b" and its closing token.
        let prompt = tok
            .encode_conversation(None, &["hi", "yo", "a"])
            .expect("chat prompt");
        assert_eq!(prompt.len(), 45);
        assert_eq!(&tokens[..45], &prompt[..]);
        assert_eq!(&tokens[45..], &[byte_ids("b")[0], 260, byte_ids("\n")[0]]);
        // With the loss on all tokens the stream is the same and every mask byte is 1.
        let (same, all) = pack(&tok, &[row], ChatLoss::All);
        assert_eq!(same, tokens);
        assert_eq!(all, vec![1u8; 48]);
    }

    #[test]
    fn a_system_message_opens_a_conversation_and_is_not_supervised() {
        let tok = chatml_byte_tokenizer();
        let row = conversation(&[
            (ChatRole::System, "s"),
            (ChatRole::User, "u"),
            (ChatRole::Assistant, "a"),
        ]);
        let (tokens, mask) = pack(&tok, &[row], ChatLoss::Response);
        // system "s": 1 + 7 + 1 + 1 + 1 = 11; user "u": 1 + 5 + 1 + 2 = 9;
        // assistant "a": 1 + 10 + 1 + 2 = 14. The assistant turn of an
        // exchange with the same system text renders to the same tokens.
        assert_eq!(tokens.len(), 11 + 9 + 14);
        let (prompt, response) =
            render_sft_row(&tok, "u", "a", Some("s")).expect("render the exchange");
        assert_eq!(
            &tokens[..tokens.len() - 1],
            &[prompt, response].concat()[..]
        );
        let expected: Vec<u8> = [vec![0; 11 + 9 + 11], vec![1; 2], vec![0; 1]].concat();
        assert_eq!(mask, expected);
    }

    #[test]
    fn rows_parse_from_jsonl_and_from_an_array() {
        let jsonl = "{\"prompt\": \"p1\", \"response\": \"r1\"}\n\n\
                     {\"prompt\": \"p2\", \"response\": \"r2\", \"system\": \"s\"}\n\
                     {\"messages\": [{\"role\": \"user\", \"content\": \"u\"}, {\"role\": \"assistant\", \"content\": \"a\"}]}\n";
        let mut rows = Vec::new();
        let path = temp_file("jsonl", jsonl);
        let count = for_each_chat_row(&path, false, |row| {
            rows.push(row);
            Ok(())
        })
        .expect("three rows");
        assert_eq!(count, 3);
        assert_eq!(
            rows,
            vec![
                ChatRow::Exchange(record("p1", "r1", None)),
                ChatRow::Exchange(record("p2", "r2", Some("s"))),
                conversation(&[(ChatRole::User, "u"), (ChatRole::Assistant, "a")]),
            ]
        );
        let array = "[{\"prompt\": \"p1\", \"response\": \"r1\"}, {\"messages\": [{\"role\": \"user\", \"content\": \"u\"}, {\"role\": \"assistant\", \"content\": \"a\"}]}]";
        let mut from_array = Vec::new();
        let path = temp_file("array", array);
        for_each_chat_row(&path, true, |row| {
            from_array.push(row);
            Ok(())
        })
        .expect("two rows");
        assert_eq!(from_array, vec![rows[0].clone(), rows[2].clone()]);
    }

    #[test]
    fn a_line_that_is_not_utf8_is_refused_with_its_number() {
        let mut bytes = b"{\"prompt\": \"p1\", \"response\": \"r1\"}\n".to_vec();
        bytes.extend_from_slice(b"{\"prompt\": \"p\xff\xfe\", \"response\": \"r\"}\n");
        let path = temp_file("utf8", "");
        fs::write(&path, bytes).expect("write");
        let mut seen = 0;
        let error = for_each_chat_row(&path, false, |_| {
            seen += 1;
            Ok(())
        })
        .expect_err("line 2 is not UTF-8");
        assert_eq!(seen, 1, "line 1 is read before the error");
        assert_eq!(
            error,
            DataFileError::Invalid(
                "line 2: cannot read it: stream did not contain valid UTF-8".to_string()
            )
        );
    }

    #[test]
    fn a_missing_file_is_a_read_failure_and_bad_content_is_invalid() {
        let path = temp_file("kinds", "");
        let missing = path.with_file_name("absent.data");
        for json in [false, true] {
            let error = for_each_chat_row(&missing, json, |_| Ok(())).expect_err("no such file");
            assert!(
                matches!(&error, DataFileError::Read { kind, .. } if *kind == std::io::ErrorKind::NotFound),
                "{error:?}"
            );
        }
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert_eq!(
            DataFileError::from_io(&denied),
            DataFileError::Read {
                kind: std::io::ErrorKind::PermissionDenied,
                message: denied.to_string()
            }
        );
        // A syntax error is the content's fault; an I/O error of the parser's
        // reader is a read failure.
        let syntax = serde_json::from_str::<Vec<u8>>("[1,").expect_err("cut off");
        assert_eq!(
            DataFileError::from_json(&syntax, "bad".to_string()),
            DataFileError::Invalid("bad".to_string())
        );
        let io_error = std::io::Error::from(std::io::ErrorKind::TimedOut);
        let failing = serde_json::from_reader::<_, Vec<u8>>(FailingReader(Some(io_error)))
            .expect_err("the reader fails");
        assert_eq!(
            DataFileError::from_json(&failing, "gone".to_string()),
            DataFileError::Read {
                kind: std::io::ErrorKind::TimedOut,
                message: "gone".to_string()
            }
        );
    }

    /// A reader that fails with its error on the first read.
    struct FailingReader(Option<std::io::Error>);

    impl Read for FailingReader {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(self
                .0
                .take()
                .unwrap_or_else(|| std::io::Error::from(std::io::ErrorKind::Other)))
        }
    }

    #[test]
    fn a_supervised_row_has_one_of_two_sets_of_keys() {
        let read = |text: &str| serde_json::from_str::<SftRow>(text).map_err(|e| e.to_string());
        let row = |prompt: &str, system: Option<&str>| SftRow {
            prompt: prompt.to_string(),
            response: "r".to_string(),
            system: system.map(str::to_string),
        };
        for (text, expected) in [
            (r#"{"prompt":"p","response":"r"}"#, row("p", None)),
            (
                r#"{"prompt":"p","response":"r","system":"s","id":3}"#,
                row("p", Some("s")),
            ),
            (
                r#"{"prompt":"p","response":"r","input":42,"instruction":1,"output":[]}"#,
                row("p", None),
            ),
            (r#"{"instruction":"i","output":"r"}"#, row("i", None)),
            (
                r#"{"instruction":"i","input":null,"output":"r"}"#,
                row("i", None),
            ),
            (
                r#"{"instruction":"i","input":"","output":"r","system":"s"}"#,
                row("i", Some("s")),
            ),
            (
                r#"{"instruction":"i","input":"x","output":"r"}"#,
                row("i\n\nx", None),
            ),
        ] {
            assert_eq!(read(text), Ok(expected), "{text}");
        }
        let non_string_input = read(r#"{"instruction":"i","input":42,"output":"r"}"#)
            .expect_err("non-string input on instruction row");
        assert!(
            non_string_input.contains("invalid type for `input`"),
            "{non_string_input}"
        );
        for (text, key) in [
            (r#"{"prompt":"p"}"#, "response"),
            (r#"{"response":"r"}"#, "prompt"),
            (r#"{"instruction":"i"}"#, "output"),
            (r#"{"output":"r"}"#, "instruction"),
            (r#"{"prompt":"p","output":"r"}"#, "response"),
            (r#"{"question":"q","answer":"r"}"#, "prompt"),
        ] {
            let error = read(text).expect_err("a refusal");
            assert!(
                error.contains(&format!("missing field `{key}`")),
                "{text}: {error}"
            );
        }
        assert_eq!(SftRow::keys_found(r#"{"q":1,"a":2}"#), " (found: a, q)");
        assert_eq!(SftRow::keys_found("[1]"), "");

        let tok = chatml_byte_tokenizer();
        let rows = vec![
            (1, row("hi", None)),
            (2, row("this prompt is much longer than max_len", None)),
            (
                3,
                SftRow {
                    prompt: "hi".to_string(),
                    response: String::new(),
                    system: None,
                },
            ),
            (
                4,
                SftRow {
                    prompt: String::new(),
                    response: "ok".to_string(),
                    system: None,
                },
            ),
            (
                5,
                SftRow {
                    prompt: "a".to_string(),
                    response: "b".to_string(),
                    system: None,
                },
            ),
        ];
        let (mut sets, _, _) =
            TextDataset::from_sft_slices(&[("line", &rows)], &tok, false, TemplatePolicy::Auto, 8)
                .expect("from_sft_slices");
        let ds = sets.remove(0);
        assert_eq!(ds.len(), 1);
        assert_eq!(ds.dropped_long(), 1);
        assert_eq!(ds.dropped_empty(), 3);
        assert_eq!(ds.truncated_rows(), 0);

        let jsonl = temp_file(
            "sft-counts",
            "{\"prompt\":\"hi\",\"response\":\"ok\"}\n\
             {\"prompt\":\"hey\",\"response\":\"yo\"}\n\
             {\"prompt\":\"this prompt is much longer than max_len\",\"response\":\"ok\"}\n\
             {\"prompt\":\"hi\",\"response\":\"\"}\n",
        );
        let ds_jsonl = TextDataset::from_jsonl_sft(&jsonl, &tok, false, 8)
            .expect("from_jsonl_sft")
            .truncated(1);
        assert_eq!(ds_jsonl.len(), 1);
        assert_eq!(ds_jsonl.dropped_long(), 1);
        assert_eq!(ds_jsonl.dropped_empty(), 1);
        assert_eq!(ds_jsonl.truncated_rows(), 1);
    }

    #[test]
    fn a_leading_byte_order_mark_is_skipped_in_both_row_formats() {
        let row = "{\"prompt\": \"p\", \"response\": \"r\"}";
        for (json, content) in [(false, format!("{row}\n")), (true, format!("[{row}]"))] {
            let path = temp_file("bom", &format!("\u{feff}{content}"));
            let mut rows = Vec::new();
            let count = for_each_chat_row(&path, json, |r| {
                rows.push(r);
                Ok(())
            })
            .expect("a row after the mark");
            assert_eq!(
                (count, rows),
                (1, vec![ChatRow::Exchange(record("p", "r", None))])
            );
        }
    }

    #[test]
    fn bad_rows_are_refused_with_the_line_and_the_reason() {
        let missing = "{\"prompt\": \"p1\", \"response\": \"r1\"}\n{\"prompt\": \"p2\"}\n";
        let path = temp_file("missing", missing);
        let error = for_each_chat_row(&path, false, |_| Ok(()))
            .expect_err("line 2 has no response")
            .to_string();
        assert!(
            error.starts_with("line 2: expected {\"prompt\": ..., \"response\": ...}"),
            "{error}"
        );
        assert!(error.contains("missing field `response`"), "{error}");
        let path = temp_file("notarray", "{\"prompt\": 1}");
        let error = for_each_chat_row(&path, true, |_| Ok(()))
            .expect_err("not an array")
            .to_string();
        assert!(error.starts_with("expected a JSON array of"), "{error}");
        let both = ChatRow::parse("{\"prompt\": \"p\", \"messages\": []}").expect_err("both");
        assert!(both.contains("takes no \"prompt\""), "{both}");
        let user = "{\"role\": \"user\", \"content\": \"u\"}";
        let twice = format!("{{\"messages\": [{user}, {user}]}}");
        let error = ChatRow::parse(&twice).expect_err("two user messages");
        assert!(
            error.contains("message 2 is user, not assistant"),
            "{error}"
        );
        let open = format!("{{\"messages\": [{user}]}}");
        let error = ChatRow::parse(&open).expect_err("no reply");
        assert!(
            error.contains("must end with an assistant message"),
            "{error}"
        );
        let error = ChatRow::parse("{\"messages\": []}").expect_err("empty");
        assert!(
            error.contains("must end with an assistant message"),
            "{error}"
        );
        let tool = "{\"messages\": [{\"role\": \"tool\", \"content\": \"x\"}]}";
        let error = ChatRow::parse(tool).expect_err("unknown role");
        assert!(error.contains("unknown variant `tool`"), "{error}");
    }

    /// The fields of every example as plain tuples, to compare by value.
    fn fields(examples: &[TrainingExample]) -> Vec<(Vec<u32>, Vec<u32>, Vec<u8>)> {
        examples
            .iter()
            .map(|e| {
                (
                    e.input_ids.clone(),
                    e.target_ids.clone(),
                    e.loss_mask.clone(),
                )
            })
            .collect()
    }

    /// `examples()` keeps the signature of the released crate, a slice, and
    /// returns the windows that the data set built before it held its tokens
    /// once: seven tokens cut at length 4 give the windows 10..14 and 13..17.
    #[test]
    fn examples_of_packed_data_are_the_windows_of_the_released_crate() {
        let dataset = TextDataset::from_packed_tokens((10..17).collect(), 4);
        let examples: &[TrainingExample] = dataset.examples();
        assert_eq!(
            fields(examples),
            vec![
                (vec![10, 11, 12], vec![11, 12, 13], vec![1, 1, 1]),
                (vec![13, 14, 15], vec![14, 15, 16], vec![1, 1, 1]),
            ]
        );
    }

    /// The same for data that was never packed: one example per sequence,
    /// the first with its loss mask on the response only.
    #[test]
    fn examples_of_unpacked_data_are_the_sequences_in_order() {
        let mut dataset = TextDataset::from_sequences(vec![vec![1, 2, 3], vec![4, 5]]);
        dataset.add_example(TrainingExample::from_sft_prompt_response(
            vec![6, 7],
            vec![8, 9],
        ));
        let examples: &[TrainingExample] = dataset.examples();
        assert_eq!(
            fields(examples),
            vec![
                (vec![1, 2], vec![2, 3], vec![1, 1]),
                (vec![4], vec![5], vec![1]),
                (vec![6, 7, 8], vec![7, 8, 9], vec![0, 1, 1]),
            ]
        );
    }

    /// The first call of `examples()` on packed data builds the windows and
    /// every later call, on the data set or on a clone, returns that list.
    #[test]
    fn examples_of_packed_data_are_built_once_and_shared_by_clones() {
        let dataset = TextDataset::from_packed_tokens((100..130).collect(), 4);
        assert!(!dataset.examples_built());
        let first = dataset.examples();
        assert!(dataset.examples_built());
        let copy = dataset.clone();
        assert!(copy.examples_built(), "a clone shares the built list");
        assert!(std::ptr::eq(first, dataset.examples()));
        assert!(std::ptr::eq(first, copy.examples()));
        assert_eq!(first.len(), 9);
        assert_eq!(first[8].input_ids, vec![124, 125, 126]);
        assert_eq!(first[8].target_ids, vec![125, 126, 127]);
    }

    /// A training batch comes from `Dataset::get`, which cuts one window from the shared tokens.
    // The test watches `examples_built`, which turns true the moment `examples()` builds the full
    // list on this data set or on a clone: the loader, a batch, the lengths, the counts and the
    // shard selection leave it false.
    #[test]
    fn a_training_batch_from_packed_data_builds_no_example_list() {
        let dataset = TextDataset::from_packed_tokens((100..130).collect(), 4);
        let mut loader = DataLoader::new_with_pad_token(dataset.clone(), 4, false, 0);
        let batch = loader.next().unwrap();
        assert_eq!(batch.batch_size, 4);
        assert_eq!(batch.input_ids[3], vec![109, 110, 111]);
        assert_eq!(batch.target_ids[3], vec![110, 111, 112]);
        assert_eq!(dataset.input_lengths(), vec![3; 9]);
        assert_eq!(dataset.supervised_tokens(), 27);
        assert_eq!(dataset.select(&[2, 4]).len(), 2);
        assert_eq!(dataset.iter_examples().count(), 9);
        assert!(!dataset.examples_built(), "a batch built the full list");
        assert_eq!(dataset.examples().len(), 9);
        assert!(dataset.examples_built());
    }

    /// `iter_examples` yields the windows one at a time, equal to the list
    /// that `examples()` builds, and in the order of the data set.
    #[test]
    fn iter_examples_matches_examples_without_building_them() {
        let dataset = TextDataset::from_packed_tokens((10..17).collect(), 4);
        let mut iter = dataset.iter_examples();
        assert_eq!(iter.len(), 2);
        let first = iter.next().unwrap();
        assert_eq!(first.input_ids, vec![10, 11, 12]);
        assert_eq!(first.target_ids, vec![11, 12, 13]);
        let rest: Vec<TrainingExample> = iter.collect();
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].input_ids, vec![13, 14, 15]);
        assert!(!dataset.examples_built());
        let owned = TextDataset::from_sequences(vec![vec![1, 2, 3], vec![4, 5]]);
        assert_eq!(
            fields(&owned.iter_examples().collect::<Vec<_>>()),
            fields(owned.examples())
        );
    }

    /// Truncating after the list was built gives a list of the new length,
    /// and the data set it came from keeps its own.
    #[test]
    fn truncating_a_packed_dataset_does_not_reuse_a_longer_list() {
        let dataset = TextDataset::from_packed_tokens((100..130).collect(), 4);
        assert_eq!(dataset.examples().len(), 9);
        let short = dataset.clone().truncated(4);
        assert!(!short.examples_built());
        assert_eq!(short.examples().len(), 4);
        assert_eq!(short.examples()[3].input_ids, vec![109, 110, 111]);
        assert_eq!(dataset.examples().len(), 9);
        let same = dataset.clone().truncated(50);
        assert_eq!(same.examples().len(), 9);
    }

    /// The built list counts in `held_bytes`.
    #[test]
    fn held_bytes_counts_the_built_example_list() {
        let dataset = TextDataset::from_packed_tokens((0..2_000u32).collect(), 256);
        let before = dataset.held_bytes();
        assert_eq!(dataset.examples().len(), 7);
        // Seven windows of 255 inputs, 255 targets and 255 mask bytes.
        assert!(dataset.held_bytes() >= before + 7 * 255 * 9);
    }

    #[test]
    fn a_large_jsonl_file_keeps_its_order_and_names_the_first_bad_line() {
        let tok = chatml_byte_tokenizer();
        let mut lines: Vec<String> = (0..300)
            .map(|i| format!(r#"{{"prompt": "p{i}", "response": "r{i}"}}"#))
            .collect();
        // A blank line gives no sample but still counts as a line.
        lines.insert(1, String::new());

        let path = temp_file("large", &lines.join("\n"));
        let data = TextDataset::from_jsonl_sft(&path, &tok, true, usize::MAX).expect("load");
        assert_eq!(data.len(), 300);
        for i in 0..300 {
            let want = build_sft_example(
                &tok,
                &format!("p{i}"),
                &format!("r{i}"),
                None,
                true,
                usize::MAX,
            )
            .expect("encode")
            .expect("kept");
            assert_eq!(data.get(i), (want.input_ids, want.target_ids), "row {i}");
        }

        lines[149] = "not json".to_string();
        lines[249] = "not json".to_string();
        let path = temp_file("large-bad", &lines.join("\n"));
        let e = TextDataset::from_jsonl_sft(&path, &tok, true, usize::MAX)
            .err()
            .expect("two bad lines");
        assert!(e.to_string().starts_with("line 150: "), "{e}");
    }

    /// A checkpoint written by one build is compared by another, so what goes
    /// into the digest of a data set cannot change unnoticed. The two values
    /// are FNV-1a over the words, worked out apart from this code.
    #[test]
    fn a_data_digest_follows_the_tokens_their_order_and_the_mask() {
        let of = |data: TextDataset| {
            let mut digest = Digest::default();
            data.digest(&mut digest);
            digest.finish()
        };
        let rows = |rows: &[[u32; 3]]| {
            of(TextDataset::from_sequences(
                rows.iter().map(|row| row.to_vec()).collect(),
            ))
        };
        let tokens: Vec<u32> = (1..14).collect();
        let windows = |tokens: Vec<u32>| of(TextDataset::from_packed_tokens(tokens, 4));
        assert_eq!(rows(&[[1, 2, 3]]), 0x9606_461b_c443_8494);
        assert_eq!(windows(tokens.clone()), 0xbbdb_a2e4_9ee4_6551);

        assert_ne!(rows(&[[1, 2, 3], [4, 5, 6]]), rows(&[[4, 5, 6], [1, 2, 3]]));
        let reversed = tokens.iter().rev().copied().collect();
        assert_ne!(windows(tokens.clone()), windows(reversed));

        let masked = |mask: Vec<u8>| {
            of(
                TextDataset::from_packed_tokens_masked(tokens.clone(), mask, 4)
                    .expect("one byte for each token"),
            )
        };
        let mut mask = vec![1u8; tokens.len()];
        let every_target = masked(mask.clone());
        mask[5] = 0;
        assert_ne!(every_target, masked(mask));
    }
}
