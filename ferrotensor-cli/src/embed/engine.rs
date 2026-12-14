//! The loaded encoder, its tokenizer and the batching of `embed`.
//!
//! One engine serves the three ways to ask for vectors: the one-shot `embed`,
//! `embed --stdio` and `POST /v1/embeddings` of `serve`. It is used on one
//! thread only, so it need not be `Sync`.

use crate::{load_checkpoint, resolve_model, unmet, Loaded, ModelArgs, Result};
use ferrotensor_backend::pool::size_class;
use ferrotensor_backend::{KernelTiming, WgpuContext};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::{EncodeError, EncoderModel};
use ferrotensor_loader::EncoderTokenizer;
use std::cmp::Reverse;
use std::path::Path;
use std::time::Instant;

/// Fewest tokens a text may be cut to: the tokenizer takes its special tokens
/// off `--max-length`, and a value of 2 or less leaves no room for text.
const MIN_MAX_LENGTH: usize = 3;
/// Rows of one batch times attention heads may not pass this: the attention
/// grid holds one group per row and head, and a dispatch dimension stops at
/// 65,535.
const GRID_LIMIT: usize = 4096;
/// Most texts in one batch, whatever the number of heads.
const BATCH_LIMIT: usize = 1024;
/// Texts per batch when `--batch-size` is not given.
const DEFAULT_BATCH_SIZE: usize = 32;
/// Most texts in one request of `embed --stdio` or `POST /v1/embeddings`.
pub const MAX_INPUTS: usize = 2048;

/// Flags that `embed` and `serve` share for an encoder.
#[derive(clap::Args, Debug, Clone, Copy, Default)]
pub struct EncoderArgs {
    /// Texts per batch, from 1 to the smaller of 4096 divided by the number of
    /// attention heads and 1024. A batch also stays within the token budget
    /// of the GPU. Default: 32.
    #[arg(long, value_name = "N")]
    pub batch_size: Option<usize>,
    /// Tokens per text, the two special tokens included; longer texts are cut.
    /// Default: `max_seq_length` of `sentence_bert_config.json` in the model
    /// directory when that file exists, else the most the model's position
    /// table holds.
    #[arg(long, value_name = "N")]
    pub max_length: Option<usize>,
}

impl EncoderArgs {
    /// Checks the values that need no model.
    ///
    /// # Errors
    /// Unmet for a batch size of 0, or a maximum length below 3.
    pub fn check(&self) -> Result<()> {
        if self.batch_size == Some(0) {
            return Err(unmet("--batch-size must be at least 1"));
        }
        if let Some(max_length) = self.max_length.filter(|&m| m < MIN_MAX_LENGTH) {
            return Err(unmet(format!(
                "--max-length {max_length} is below {MIN_MAX_LENGTH}: two ids go to the special tokens"
            )));
        }
        Ok(())
    }
}

/// The loaded encoder, its tokenizer and the batching of `embed`.
pub struct EmbedEngine {
    base: Loaded,
    model: EncoderModel,
    tokenizer: EncoderTokenizer,
    batch_size: usize,
    /// Most padded tokens in one batch, from the device limits.
    budget: usize,
    /// The directory name of a local model, or the id as given.
    name: String,
    load_seconds: f64,
}

/// The vectors of one call, in input order.
#[derive(Debug, Clone, Default)]
pub struct Embedded {
    /// One vector per text.
    pub vectors: Vec<Vec<f32>>,
    /// Ids per text after truncation, special tokens included.
    pub tokens: Vec<usize>,
    /// Whether each text was cut to the maximum length.
    pub truncated: Vec<bool>,
}

impl Embedded {
    /// The positions of the texts that were cut, in input order.
    pub fn truncated_indices(&self) -> Vec<usize> {
        self.truncated
            .iter()
            .enumerate()
            .filter_map(|(index, &cut)| cut.then_some(index))
            .collect()
    }
}

/// Why a call failed: the input (exit 2, HTTP 400) or the device (exit 1, HTTP 500).
#[derive(Debug)]
pub enum EmbedError {
    /// The texts are the caller's to fix.
    Input(String),
    /// The GPU failed.
    Device(EncodeError),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(message) => f.write_str(message),
            Self::Device(error) => write!(f, "{error}"),
        }
    }
}

impl From<EmbedError> for Box<dyn std::error::Error> {
    fn from(error: EmbedError) -> Self {
        match error {
            EmbedError::Input(message) => unmet(message),
            EmbedError::Device(error) => Box::new(error),
        }
    }
}

impl EmbedEngine {
    /// Checks the flags, loads the checkpoint as an encoder and prepares the tokenizer.
    ///
    /// # Errors
    /// Unmet for a bad flag or a model that is not an encoder; runtime errors from the GPU.
    pub async fn load(model: &ModelArgs, flags: EncoderArgs) -> Result<Self> {
        flags.check()?;
        let batch_size = flags.batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        let dir = resolve_model(&model.model)?;
        let load_started = Instant::now();
        let base = load_checkpoint(model, KernelTiming::Off, false, true).await?;
        let heads = base.config.num_attention_heads.max(1);
        let largest_batch = (GRID_LIMIT / heads).min(BATCH_LIMIT);
        if batch_size > largest_batch {
            return Err(unmet(format!(
                "--batch-size {batch_size} is above {largest_batch}, the most that fits the grid of a model with {heads} attention heads"
            )));
        }
        let encoder = build_encoder_model(&base)?;
        let load_seconds = load_started.elapsed().as_secs_f64();

        let max_length = resolve_max_length(&dir, flags.max_length, encoder.max_tokens())?;
        let tokenizer = base
            .tokenizer
            .encoder_tokenizer(max_length)
            .map_err(unmet)?;
        let budget = token_budget(&base.ctx, base.config.intermediate_size);
        Ok(Self {
            base,
            model: encoder,
            tokenizer,
            batch_size,
            budget,
            name: crate::serve::model_name(&model.model),
            load_seconds,
        })
    }

    /// One vector per text, in input order; `normalize` gives unit length.
    ///
    /// # Errors
    /// `Input` for an empty list, an empty text, or a text over the token budget;
    /// `Device` for a failed readback.
    pub fn embed(
        &self,
        texts: &[String],
        normalize: bool,
    ) -> std::result::Result<Embedded, EmbedError> {
        if texts.is_empty() {
            return Err(EmbedError::Input("there are no texts to embed".to_string()));
        }
        if let Some(index) = texts.iter().position(String::is_empty) {
            return Err(EmbedError::Input(format!("text {index} is empty")));
        }
        let encoded = self.tokenizer.encode(texts).map_err(EmbedError::Input)?;
        let tokens: Vec<usize> = encoded.iter().map(|(ids, _)| ids.len()).collect();
        let truncated: Vec<bool> = encoded.iter().map(|(_, cut)| *cut).collect();
        let ids: Vec<Vec<u32>> = encoded.into_iter().map(|(ids, _)| ids).collect();

        let budget = self.budget;
        if let Some(longest) = tokens.iter().copied().filter(|&n| n > budget).max() {
            return Err(EmbedError::Input(format!(
                "a text of {longest} tokens does not fit one GPU buffer (at most {budget} tokens): lower --max-length"
            )));
        }

        let batches = plan_batches(&tokens, self.batch_size, budget);
        let vectors = embed_in_order(&ids, &batches, |rows| {
            self.model.embed_batch(&self.base.engine, rows, normalize)
        })
        .map_err(encode_failure)?;
        Ok(Embedded {
            vectors,
            tokens,
            truncated,
        })
    }

    /// The length of every vector.
    pub fn dimensions(&self) -> usize {
        self.model.hidden_size()
    }

    /// Most ids one text keeps, the special tokens included.
    pub fn max_length(&self) -> usize {
        self.tokenizer.max_length()
    }

    /// The name of the model: its directory name, or the id as given.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Seconds the load took, the model build included.
    pub fn load_seconds(&self) -> f64 {
        self.load_seconds
    }
}

/// The encoder of a loaded checkpoint.
fn build_encoder_model(base: &Loaded) -> Result<EncoderModel> {
    // Taken, so the checkpoint is unmapped once the model holds its own copy.
    let weights = base
        .weights
        .take()
        .ok_or("the checkpoint was already used to build a model")?;
    let mut builder = Lfm2ModelBuilder::new(
        base.ctx.clone(),
        base.engine.clone(),
        &weights,
        base.config.clone(),
    )
    .with_f16_weights(base.f16_weights)
    .with_q8_weights(base.q8);
    if let Some(q4) = base.q4.clone() {
        builder = builder.with_q4_selection(q4);
    }
    // A build error is a checkpoint this code cannot load, or an option it
    // refuses for an encoder (4-bit and 8-bit weights).
    builder.build_encoder().map_err(|e| unmet(e.to_string()))
}

/// A bad input is the caller's to fix (exit 2); a failed readback is not.
fn encode_failure(error: EncodeError) -> EmbedError {
    match error {
        EncodeError::Readback(_) | EncodeError::Internal(_) => EmbedError::Device(error),
        EncodeError::EmptyRow { .. }
        | EncodeError::TokenOutOfRange { .. }
        | EncodeError::TooLong { .. } => EmbedError::Input(error.to_string()),
    }
}

/// `--max-length`, or the default, checked against the model.
fn resolve_max_length(dir: &Path, given: Option<usize>, model_max: usize) -> Result<usize> {
    let (value, origin) = match given {
        Some(value) => (value, "--max-length"),
        None => match sentence_bert_max_length(dir)? {
            Some(value) => (value, "max_seq_length of sentence_bert_config.json"),
            None => return Ok(model_max),
        },
    };
    if value < MIN_MAX_LENGTH {
        return Err(unmet(format!(
            "{origin} is {value}, below {MIN_MAX_LENGTH}: two ids go to the special tokens"
        )));
    }
    if value > model_max {
        return Err(unmet(format!(
            "{origin} is {value}, but the model takes at most {model_max} tokens: pass a smaller --max-length"
        )));
    }
    Ok(value)
}

/// `max_seq_length` of the `sentence_bert_config.json` in `dir`, when the file
/// has the key with a number. A `null` counts as absent: sentence-transformers
/// writes it for a model with no maximum length.
///
/// # Errors
///
/// If the file is not JSON, or the key holds anything but a whole number
/// that is 0 or more (`-1`, `1.5` and `"512"` are refused, not ignored).
fn sentence_bert_max_length(dir: &Path) -> Result<Option<usize>> {
    let path = dir.join("sentence_bert_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| unmet(format!("{} is not valid JSON: {e}", path.display())))?;
    let Some(value) = json.get("max_seq_length").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .map(Some)
        .ok_or_else(|| {
            unmet(format!(
                "{}: max_seq_length is {value}, not a whole number of tokens",
                path.display()
            ))
        })
}

/// Most tokens one batch may hold: the largest tensor of the forward is the
/// feed-forward intermediate `[tokens, intermediate]` in f32, and the buffer
/// that holds it has to fit one buffer binding.
fn token_budget(ctx: &WgpuContext, intermediate_size: usize) -> usize {
    let limits = ctx.device.limits();
    budget_from_limits(
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        intermediate_size,
    )
}

/// [`token_budget`] from the two device limits, in bytes.
///
/// The pool serves a tensor from a buffer of its [`size_class`], up to an
/// eighth larger, and most kernels bind the whole buffer. So the largest
/// batch is the one whose class, not its exact size, is within the smaller
/// limit: 255 rows of 512 tokens at 4096 wide are 2,139,095,040 bytes, which
/// is under a limit of 2,147,483,644, but their class is 2,147,483,648.
fn budget_from_limits(binding_bytes: u64, buffer_bytes: u64, intermediate_size: usize) -> usize {
    let per_token = u64::try_from(intermediate_size)
        .unwrap_or(u64::MAX)
        .saturating_mul(4)
        .max(1);
    let limit = binding_bytes.min(buffer_bytes);
    // `size_class` never falls as the size grows, so the largest count of
    // tokens that fits is found by bisection between none and the exact fit.
    let fits = |tokens: u64| size_class(tokens.saturating_mul(per_token)) <= limit;
    let (mut low, mut high) = (0u64, limit / per_token);
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if fits(middle) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    usize::try_from(low).unwrap_or(usize::MAX)
}

/// Cuts the texts into batches of indices: longest first, so that a failure
/// from too little memory shows on the first batch, with equal lengths in
/// input order. A batch holds at most `batch_size` texts and at most
/// `token_budget` padded tokens (`rows * longest row`), except that a text
/// longer than the budget gets a batch of its own.
fn plan_batches(lengths: &[usize], batch_size: usize, token_budget: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    // A stable sort.
    order.sort_by_key(|&index| Reverse(lengths[index]));
    let mut batches: Vec<Vec<usize>> = Vec::new();
    for index in order {
        if let Some(current) = batches.last_mut() {
            // The first row of a batch is its longest, so it sets the width.
            let width = lengths[current[0]];
            if current.len() < batch_size && (current.len() + 1) * width <= token_budget {
                current.push(index);
                continue;
            }
        }
        batches.push(vec![index]);
    }
    batches
}

/// Runs `embed` on each batch and puts every vector at the index of its text.
fn embed_in_order<F>(
    ids: &[Vec<u32>],
    batches: &[Vec<usize>],
    mut embed: F,
) -> std::result::Result<Vec<Vec<f32>>, EncodeError>
where
    F: FnMut(&[Vec<u32>]) -> std::result::Result<Vec<Vec<f32>>, EncodeError>,
{
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); ids.len()];
    for batch in batches {
        let rows: Vec<Vec<u32>> = batch.iter().map(|&index| ids[index].clone()).collect();
        let vectors = embed(&rows).map_err(|e| text_index(e, batch))?;
        if vectors.len() != batch.len() {
            return Err(EncodeError::Internal(format!(
                "a batch of {} texts gave {} vectors",
                batch.len(),
                vectors.len()
            )));
        }
        for (&index, vector) in batch.iter().zip(vectors) {
            out[index] = vector;
        }
    }
    Ok(out)
}

/// `error` with the row of the batch replaced by the index of the text.
fn text_index(error: EncodeError, batch: &[usize]) -> EncodeError {
    let text = |row: usize| batch.get(row).copied().unwrap_or(row);
    match error {
        EncodeError::EmptyRow { row } => EncodeError::EmptyRow { row: text(row) },
        EncodeError::TokenOutOfRange { row, id, vocab } => EncodeError::TokenOutOfRange {
            row: text(row),
            id,
            vocab,
        },
        EncodeError::TooLong { row, tokens, max } => EncodeError::TooLong {
            row: text(row),
            tokens,
            max,
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_run_longest_first_and_equal_lengths_keep_their_order() {
        let lengths = [3, 9, 3, 5, 9, 1];
        assert_eq!(
            plan_batches(&lengths, 2, usize::MAX),
            [vec![1, 4], vec![3, 0], vec![2, 5]]
        );
        assert_eq!(
            plan_batches(&lengths, 100, usize::MAX),
            [vec![1, 4, 3, 0, 2, 5]]
        );
        assert_eq!(
            plan_batches(&lengths, 1, usize::MAX).concat(),
            [1, 4, 3, 0, 2, 5]
        );
    }

    #[test]
    fn a_batch_stays_within_the_token_budget_of_its_padded_rows() {
        let lengths = [10, 10, 10, 4, 4, 4, 4, 2];
        let batches = plan_batches(&lengths, 8, 25);
        // Two rows of width 10 are 20 tokens and a third would make 30. The
        // row 2 starts a batch of width 10, which takes one short row (20) but
        // not two (30). Then rows 4 to 7 share the width 4 (16 tokens).
        assert_eq!(batches, [vec![0, 1], vec![2, 3], vec![4, 5, 6, 7]]);
        for batch in &batches {
            let width = batch.iter().map(|&i| lengths[i]).max().unwrap_or(0);
            assert!(batch.len() * width <= 25, "{batch:?}");
        }
    }

    #[test]
    fn a_text_over_the_budget_gets_a_batch_of_its_own_and_every_text_is_planned_once() {
        let lengths = [30, 5, 5, 40];
        let batches = plan_batches(&lengths, 4, 20);
        assert_eq!(batches, [vec![3], vec![0], vec![1, 2]]);
        let mut all = batches.concat();
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3]);
        assert!(plan_batches(&[], 4, 20).is_empty());
    }

    #[test]
    fn the_budget_is_the_smaller_limit_over_four_bytes_of_the_intermediate() {
        // 128 MiB / (4 * 4096) = 8192 tokens.
        assert_eq!(budget_from_limits(128 << 20, 1 << 32, 4096), 8192);
        assert_eq!(budget_from_limits(1 << 32, 64 << 20, 4096), 4096);
        // 64 intermediate units, as in the small test model.
        assert_eq!(budget_from_limits(1 << 20, 1 << 20, 64), 4096);
    }

    /// The adapter limit of an NVIDIA L4 under Vulkan, as wgpu reports it.
    const L4_BINDING_LIMIT: u64 = 2_147_483_644;

    #[test]
    fn a_batch_of_256_texts_of_512_tokens_is_split_and_every_batch_fits_the_limit() {
        let budget = budget_from_limits(L4_BINDING_LIMIT, 1 << 33, 4096);
        // The widest tensor of 255 rows would be 2,139,095,040 bytes, but its
        // buffer is of class 2^31, past the limit: the budget is lower still.
        assert_eq!(budget, 122_880);
        let lengths = vec![512usize; 256];
        let batches = plan_batches(&lengths, 256, budget);
        assert!(batches.len() > 1, "{} batch", batches.len());
        let mut all = batches.concat();
        all.sort_unstable();
        assert_eq!(all, (0..256).collect::<Vec<_>>());
        for batch in &batches {
            let bytes = (batch.len() * 512 * 4096 * 4) as u64;
            assert!(
                size_class(bytes) <= L4_BINDING_LIMIT,
                "{} rows",
                batch.len()
            );
        }
    }

    #[test]
    fn a_batch_of_exactly_the_limit_fits_and_one_more_unit_does_not() {
        // 3 * 2^30 bytes is a size class itself. With one intermediate unit a
        // token is 4 bytes, so the limit holds 3 * 2^28 tokens, and a token
        // more has a class above the limit.
        let limit = 3u64 << 30;
        let budget = budget_from_limits(limit, limit, 1);
        assert_eq!(budget as u64, 3 << 28);
        assert_eq!(size_class(budget as u64 * 4), limit);
        assert!(size_class((budget as u64 + 1) * 4) > limit);
        // The smaller of the two limits counts, whichever it is.
        assert_eq!(budget_from_limits(limit, u64::MAX, 1), budget);
        assert_eq!(budget_from_limits(u64::MAX, limit, 1), budget);
        // A limit below one token leaves no budget, so every text is refused.
        assert_eq!(budget_from_limits(3, 3, 1), 0);
    }

    #[test]
    fn a_text_over_the_budget_of_the_l4_is_refused_before_it_runs() {
        // 131,072 tokens of one text make the 2^31-byte tensor of the crash.
        let budget = budget_from_limits(L4_BINDING_LIMIT, L4_BINDING_LIMIT, 4096);
        assert!(131_072 > budget);
        assert_eq!(plan_batches(&[budget + 1], 256, budget), [vec![0]]);
    }

    #[test]
    fn the_split_of_256_texts_keeps_the_vectors_in_the_order_of_the_texts(
    ) -> std::result::Result<(), EncodeError> {
        let ids: Vec<Vec<u32>> = (0..256u32).map(|i| vec![i; 512]).collect();
        let lengths: Vec<usize> = ids.iter().map(Vec::len).collect();
        let budget = budget_from_limits(L4_BINDING_LIMIT, L4_BINDING_LIMIT, 4096);
        let batches = plan_batches(&lengths, 256, budget);
        let mut calls = 0;
        let out = embed_in_order(&ids, &batches, |rows| {
            calls += 1;
            assert!(rows.len() * 512 <= budget);
            Ok(rows.iter().map(|r| vec![r[0] as f32]).collect())
        })?;
        assert!(calls > 1);
        let expected: Vec<Vec<f32>> = (0..256).map(|i| vec![i as f32]).collect();
        assert_eq!(out, expected);
        Ok(())
    }

    #[test]
    fn vectors_come_back_in_the_order_of_the_texts() -> std::result::Result<(), EncodeError> {
        let ids: Vec<Vec<u32>> = vec![vec![7], vec![8, 8, 8], vec![9, 9], vec![6, 6, 6]];
        let lengths: Vec<usize> = ids.iter().map(Vec::len).collect();
        let batches = plan_batches(&lengths, 2, usize::MAX);
        assert_eq!(batches, [vec![1, 3], vec![2, 0]]);
        let mut calls = 0;
        // The fake vector of a row is its first id and its length.
        let out = embed_in_order(&ids, &batches, |rows| {
            calls += 1;
            Ok(rows
                .iter()
                .map(|r| vec![r[0] as f32, r.len() as f32])
                .collect())
        })?;
        assert_eq!(calls, 2);
        assert_eq!(
            out,
            [
                vec![7.0, 1.0],
                vec![8.0, 3.0],
                vec![9.0, 2.0],
                vec![6.0, 3.0]
            ]
        );
        Ok(())
    }

    #[test]
    fn a_row_error_names_the_text_and_a_wrong_count_is_internal() {
        let ids: Vec<Vec<u32>> = vec![vec![1], vec![2, 2], vec![3]];
        let batches = plan_batches(&[1, 2, 1], 3, usize::MAX);
        assert_eq!(batches, [vec![1, 0, 2]]);
        let error = embed_in_order(&ids, &batches, |_| Err(EncodeError::EmptyRow { row: 1 })).err();
        assert!(
            matches!(error, Some(EncodeError::EmptyRow { row: 0 })),
            "{error:?}"
        );
        let error = embed_in_order(&ids, &batches, |_| Ok(vec![vec![0.0]])).err();
        assert!(matches!(error, Some(EncodeError::Internal(_))), "{error:?}");
    }

    #[test]
    fn a_bad_row_exits_2_and_a_failed_readback_exits_1() {
        let bad = encode_failure(EncodeError::TooLong {
            row: 4,
            tokens: 9,
            max: 8,
        });
        let bad = Box::<dyn std::error::Error>::from(bad);
        assert!(bad.is::<crate::Unmet>(), "{bad}");
        assert_eq!(
            bad.to_string(),
            "row 4 has 9 tokens, but the model takes at most 8"
        );
        let internal =
            Box::<dyn std::error::Error>::from(encode_failure(EncodeError::Internal("x".into())));
        assert!(!internal.is::<crate::Unmet>());
    }

    #[test]
    fn the_default_length_comes_from_the_sentence_bert_file_and_is_checked() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ferrotensor-embed-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        // No file: the position table decides.
        assert_eq!(resolve_max_length(&dir, None, 64)?, 64);
        std::fs::write(
            dir.join("sentence_bert_config.json"),
            "{\"max_seq_length\": 16, \"do_lower_case\": false}",
        )?;
        assert_eq!(resolve_max_length(&dir, None, 64)?, 16);
        // A flag wins over the file.
        assert_eq!(resolve_max_length(&dir, Some(8), 64)?, 8);
        for (given, message) in [
            (Some(2), "--max-length is 2, below 3"),
            (
                Some(65),
                "--max-length is 65, but the model takes at most 64",
            ),
        ] {
            let error = resolve_max_length(&dir, given, 64)
                .err()
                .map(|e| e.to_string());
            assert!(error.is_some_and(|e| e.contains(message)), "{message}");
        }
        // A file value above the model is refused, not cut.
        let error = resolve_max_length(&dir, None, 8)
            .err()
            .map(|e| e.to_string());
        assert!(
            error.is_some_and(|e| e.contains("max_seq_length of sentence_bert_config.json is 16")),
            "the file value is named"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_malformed_max_seq_length_is_refused_with_the_file_and_the_key_named() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-embed-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join("sentence_bert_config.json");
        for (text, shown) in [
            ("{\"max_seq_length\": -1}", "-1"),
            ("{\"max_seq_length\": 1.5}", "1.5"),
            ("{\"max_seq_length\": \"512\"}", "\"512\""),
        ] {
            std::fs::write(&file, text)?;
            let error = resolve_max_length(&dir, None, 64)
                .err()
                .ok_or("a bad max_seq_length was accepted")?;
            assert!(error.downcast_ref::<crate::Unmet>().is_some(), "{text}");
            let message = error.to_string();
            assert!(
                message.contains("sentence_bert_config.json")
                    && message.contains(&format!("max_seq_length is {shown}")),
                "{text}: {message}"
            );
        }
        // A whole number is taken, and a file without the key is not an error.
        std::fs::write(&file, "{\"max_seq_length\": 512}")?;
        assert_eq!(sentence_bert_max_length(&dir)?, Some(512));
        std::fs::write(&file, "{\"do_lower_case\": true}")?;
        assert_eq!(sentence_bert_max_length(&dir)?, None);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_null_max_seq_length_counts_as_absent_and_leaves_the_model_maximum() -> Result<()> {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-embed-null-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let file = dir.join("sentence_bert_config.json");
        // sentence-transformers writes null when the model has no maximum length.
        std::fs::write(
            &file,
            "{\"max_seq_length\": null, \"do_lower_case\": false}",
        )?;
        assert_eq!(sentence_bert_max_length(&dir)?, None);
        assert_eq!(resolve_max_length(&dir, None, 64)?, 64);
        // Absent: the same. A number: it is the limit.
        std::fs::write(&file, "{\"do_lower_case\": false}")?;
        assert_eq!(resolve_max_length(&dir, None, 64)?, 64);
        std::fs::write(&file, "{\"max_seq_length\": 32}")?;
        assert_eq!(resolve_max_length(&dir, None, 64)?, 32);
        // The three bad values stay refused, with exit code 2.
        for text in [
            "{\"max_seq_length\": -1}",
            "{\"max_seq_length\": 1.5}",
            "{\"max_seq_length\": \"512\"}",
        ] {
            std::fs::write(&file, text)?;
            let error = resolve_max_length(&dir, None, 64)
                .err()
                .ok_or("a bad max_seq_length was accepted")?;
            assert!(error.downcast_ref::<crate::Unmet>().is_some(), "{text}");
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
