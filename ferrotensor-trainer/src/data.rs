//! Data Pipeline for Training
//!
//! Provides Dataset trait and DataLoader for efficient training data loading.
//! Supports SFT (response-masked) and pretraining (next-token) sample formats.

use ferrotensor_loader::Tokenizer;
use serde::Deserialize;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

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

/// Simple in-memory text dataset for LLM training
#[derive(Clone)]
pub struct TextDataset {
    samples: Vec<TrainingExample>,
}

impl TextDataset {
    /// An empty dataset.
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Add a sample to the dataset
    pub fn add_sample(&mut self, input_ids: Vec<u32>, target_ids: Vec<u32>) {
        let loss_mask = vec![1u8; target_ids.len()];
        self.samples.push(TrainingExample {
            input_ids,
            target_ids,
            loss_mask,
        });
    }

    /// Add a prepared example (with its loss mask).
    pub fn add_example(&mut self, example: TrainingExample) {
        self.samples.push(example);
    }

    /// Create from list of token sequences (next-token prediction)
    pub fn from_sequences(sequences: Vec<Vec<u32>>) -> Self {
        let samples = sequences
            .into_iter()
            .map(TrainingExample::from_next_token)
            .collect();
        Self { samples }
    }

    /// Create from a JSONL instruction dataset with `{prompt,response}` objects.
    /// Uses chat-template encoding and response-only loss masks when `use_chat_template`.
    pub fn from_jsonl_sft<P: AsRef<Path>>(
        path: P,
        tokenizer: &Tokenizer,
        use_chat_template: bool,
        max_len: usize,
    ) -> Result<Self, std::io::Error> {
        #[derive(Deserialize)]
        struct JsonlSample {
            prompt: String,
            response: String,
            #[serde(default)]
            system: Option<String>,
        }

        let content = fs::read_to_string(path)?;
        let mut samples = Vec::new();
        for (line_no, line) in content.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let sample = serde_json::from_str::<JsonlSample>(line).map_err(|e| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "line {}: expected {{\"prompt\": ..., \"response\": ...}}: {e}",
                        line_no + 1
                    ),
                )
            })?;
            if let Some(example) = build_sft_example(
                tokenizer,
                &sample.prompt,
                &sample.response,
                sample.system.as_deref(),
                use_chat_template,
                max_len,
            )
            .map_err(|e| std::io::Error::other(format!("line {}: {e}", line_no + 1)))?
            {
                samples.push(example);
            }
        }
        Ok(Self { samples })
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
        let sequences = content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| tokenizer.encode(line))
            .collect::<Result<_, _>>()
            .map_err(std::io::Error::other)?;
        Ok(Self::from_sequences(sequences))
    }

    /// Create from a flat binary file of little-endian u32 token ids.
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
    pub fn read_token_bin<P: AsRef<Path>>(path: P) -> Result<Vec<u32>, std::io::Error> {
        let bytes = fs::read(path)?;
        let mut tokens = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.as_chunks::<4>().0 {
            tokens.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(tokens)
    }

    /// Create fixed-length training windows from a packed token stream.
    pub fn from_packed_tokens(tokens: Vec<u32>, sequence_length: usize) -> Self {
        if sequence_length < 2 || tokens.len() < sequence_length {
            return Self::new();
        }

        let mut samples = Vec::new();
        let stride = sequence_length.saturating_sub(1).max(1);
        let mut start = 0usize;
        while start + sequence_length <= tokens.len() {
            let seq = tokens[start..start + sequence_length].to_vec();
            samples.push(TrainingExample::from_next_token(seq));
            start += stride;
        }

        Self { samples }
    }

    /// Fixed-length training windows from a packed token stream and a loss
    /// mask with one byte per token: a nonzero byte at `i` puts the loss on
    /// the prediction of token `i`. The windows are those of
    /// [`from_packed_tokens`](Self::from_packed_tokens); a window with no
    /// supervised target is left out.
    ///
    /// # Errors
    ///
    /// If `mask` and `tokens` differ in length.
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
        let mut samples = Vec::new();
        if sequence_length < 2 {
            return Ok(Self { samples });
        }
        let stride = sequence_length - 1;
        let mut start = 0usize;
        while start + sequence_length <= tokens.len() {
            let end = start + sequence_length;
            let mut example = TrainingExample::from_next_token(tokens[start..end].to_vec());
            example.loss_mask = mask[start + 1..end]
                .iter()
                .map(|&m| u8::from(m != 0))
                .collect();
            if example.loss_mask.contains(&1) {
                samples.push(example);
            }
            start += stride;
        }
        Ok(Self { samples })
    }

    /// Greedily pack sequences into windows of at most `max_len` tokens.
    /// A sequence longer than `max_len` is split across windows.
    pub fn pack_sequences(sequences: Vec<Vec<u32>>, max_len: usize) -> Self {
        Self::from_sequences(pack_windows(sequences, max_len))
    }

    /// All examples, in insertion order.
    pub fn examples(&self) -> &[TrainingExample] {
        &self.samples
    }
}

/// Tokenize one SFT pair into a response-masked example of at most
/// `max_len` input tokens.
///
/// With `use_chat_template` the prompt is wrapped in the ChatML template
/// and the response is followed by the end-of-turn token, so the model also
/// learns where to stop. The response is tokenized without special tokens.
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
    let (prompt_tokens, response_tokens) = if use_chat_template {
        render_sft_row(tokenizer, prompt, response, system)?
    } else {
        (
            tokenizer.encode(prompt)?,
            tokenizer.encode_continuation(response)?,
        )
    };

    Ok(sft_example_from_tokens(
        prompt_tokens,
        response_tokens,
        max_len,
    ))
}

/// The tokens of one SFT row in the ChatML template: the prompt turns up to
/// the assistant header, and the response followed by the end-of-turn token.
/// [`build_sft_example`] and [`pack_sft_stream`] both render a row with this,
/// so `finetune` and `pretrain` train on the same tokens.
///
/// # Errors
///
/// If the tokenizer fails to encode the prompt or the response.
pub fn render_sft_row(
    tokenizer: &Tokenizer,
    prompt: &str,
    response: &str,
    system: Option<&str>,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let mut response_tokens = tokenizer.encode_continuation(response)?;
    response_tokens.push(tokenizer.eos_token_id);
    Ok((tokenizer.encode_chat(system, prompt)?, response_tokens))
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

/// Calls `visit` with each row of the chat dataset at `path`, in order, and
/// returns how many there were. With `json_array` the file is one JSON array
/// of rows; otherwise it has one row per line (blank lines are skipped) and is
/// read a line at a time, so a large file is never held whole.
///
/// # Errors
///
/// If the file cannot be read or holds a bad row, or `visit` fails. The
/// message names the line (JSONL, also when the line is not UTF-8) or the
/// position (array) of the row; the caller adds the file name.
pub fn for_each_chat_row(
    path: &Path,
    json_array: bool,
    mut visit: impl FnMut(ChatRow) -> Result<(), String>,
) -> Result<usize, String> {
    let file = fs::File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    skip_byte_order_mark(&mut reader)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut count = 0;
    if json_array {
        let rows = serde_json::from_reader::<_, Vec<RawChatRow>>(reader)
            .map_err(|e| format!("expected a JSON array of {CHAT_ROW_SHAPE} objects: {e}"))?;
        for (index, raw) in rows.into_iter().enumerate() {
            let row = ChatRow::from_raw(raw).map_err(|e| format!("row {}: {e}", index + 1))?;
            visit(row).map_err(|e| format!("row {}: {e}", index + 1))?;
            count += 1;
        }
        return Ok(count);
    }
    let mut line = String::new();
    let mut line_no = 0;
    loop {
        line.clear();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("line {}: cannot read it: {e}", line_no + 1))?;
        if read == 0 {
            return Ok(count);
        }
        line_no += 1;
        if line.trim().is_empty() {
            continue;
        }
        let row = ChatRow::parse(&line).map_err(|e| format!("line {line_no}: {e}"))?;
        visit(row).map_err(|e| format!("line {line_no}: {e}"))?;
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

/// Appends the tokens of `row` to `tokens` and one mask byte per token to
/// `mask`: 1 on a token the loss predicts, else 0.
/// [`TextDataset::from_packed_tokens_masked`] cuts such a stream into windows.
///
/// An exchange is rendered with [`render_sft_row`]. A conversation is
/// rendered turn by turn as `ferrotensor chat` renders a running
/// conversation: `<|im_start|>role\ntext<|im_end|>\n` for each message.
///
/// # Errors
///
/// If the tokenizer fails on the row, or does not turn `<|im_end|>` into its
/// end-of-turn id.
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
                if close.first() != Some(&tokenizer.eos_token_id) || close.len() != 2 {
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

/// The tokenized half of [`build_sft_example`]: `prompt_tokens` followed by
/// `response_tokens`, response-masked and cut to `max_len` input tokens, or
/// `None` when the prompt leaves no room for a supervised response token.
fn sft_example_from_tokens(
    prompt_tokens: Vec<u32>,
    response_tokens: Vec<u32>,
    max_len: usize,
) -> Option<TrainingExample> {
    if prompt_tokens.is_empty() || response_tokens.is_empty() {
        return None;
    }
    // The first supervised target sits at index prompt_len - 1.
    if max_len < 2 || prompt_tokens.len() > max_len {
        return None;
    }

    let mut example = TrainingExample::from_sft_prompt_response(prompt_tokens, response_tokens);
    if example.input_ids.len() > max_len {
        example.input_ids.truncate(max_len);
        example.target_ids.truncate(max_len);
        example.loss_mask.truncate(max_len);
    }
    if example.input_ids.len() < 2 || !example.loss_mask.contains(&1) {
        return None;
    }
    Some(example)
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
            chosen: sft_example_from_tokens(prompt.to_vec(), chosen.to_vec(), max_len)?,
            rejected: sft_example_from_tokens(prompt.to_vec(), rejected.to_vec(), max_len)?,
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
    let prompt_tokens = if use_chat_template {
        tokenizer.encode_chat(system, prompt)?
    } else {
        tokenizer.encode(prompt)?
    };
    let response = |text: &str| -> Result<Vec<u32>, String> {
        let mut tokens = tokenizer.encode_continuation(text)?;
        if use_chat_template {
            tokens.push(tokenizer.eos_token_id);
        }
        Ok(tokens)
    };
    Ok(PreferencePair::from_tokens(
        &prompt_tokens,
        &response(chosen)?,
        &response(rejected)?,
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
    let mut pairs = Vec::with_capacity(records.len());
    for (i, r) in records.iter().enumerate() {
        let pair = build_preference_pair(
            tokenizer,
            &r.prompt,
            &r.chosen,
            &r.rejected,
            r.system.as_deref(),
            use_chat_template,
            max_len,
        )
        .map_err(|e| format!("record {}: {e}", i + 1))?;
        pairs.extend(pair);
    }
    Ok(pairs)
}

impl Default for TextDataset {
    fn default() -> Self {
        Self::new()
    }
}

impl Dataset for TextDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, idx: usize) -> (Vec<u32>, Vec<u32>) {
        let sample = &self.samples[idx];
        (sample.input_ids.clone(), sample.target_ids.clone())
    }

    fn get_loss_mask(&self, idx: usize) -> Option<Vec<u8>> {
        Some(self.samples[idx].loss_mask.clone())
    }

    fn sequence_len(&self, idx: usize) -> usize {
        let sample = &self.samples[idx];
        sample.input_ids.len().max(sample.target_ids.len())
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

    /// A byte-level tokenizer with the ChatML tokens: byte `b` is id `b + 3`,
    /// `<|im_start|>` is 259 and `<|im_end|>` is 260.
    fn chatml_byte_tokenizer() -> Tokenizer {
        let json = ferrotensor_loader::tokenizer::with_chatml_tokens(
            ferrotensor_loader::tokenizer::byte_level_tokenizer_json(),
        )
        .expect("add the ChatML tokens");
        Tokenizer::from_json_text(Path::new("test"), &json.to_string(), None).expect("load")
    }

    fn byte_ids(text: &str) -> Vec<u32> {
        text.bytes().map(|b| u32::from(b) + 3).collect()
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
            "line 2: cannot read it: stream did not contain valid UTF-8"
        );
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
        let error =
            for_each_chat_row(&path, false, |_| Ok(())).expect_err("line 2 has no response");
        assert!(
            error.starts_with("line 2: expected {\"prompt\": ..., \"response\": ...}"),
            "{error}"
        );
        assert!(error.contains("missing field `response`"), "{error}");
        let path = temp_file("notarray", "{\"prompt\": 1}");
        let error = for_each_chat_row(&path, true, |_| Ok(())).expect_err("not an array");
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
}
