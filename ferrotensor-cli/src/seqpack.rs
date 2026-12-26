//! `--pack` and `--curriculum`.
//!
//! `--pack` lays whole examples end to end into windows of `--seq-len` tokens.
//! The model runs a window as one sequence in which every example attends to
//! itself alone and starts at position 0
//! ([`Lfm2Model::with_segment_attention`]), so no pad is computed and each
//! example keeps its own loss. `--curriculum` orders the data from easy to
//! hard: by a `difficulty` field where a row has one, by token count where it
//! has none.
//!
//! [`Lfm2Model::with_segment_attention`]: ferrotensor_graph::lfm::Lfm2Model::with_segment_attention

use crate::{unmet, DataArgs, Result, Task};
use ferrotensor_backend::par::try_map;
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::data::{shuffled_indices, skip_byte_order_mark};
use ferrotensor_trainer::{
    build_sft_example, Batch, DataLoader, Dataset, TextDataset, TrainingExample, HEAD_CHUNK_ROWS,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufRead as _, BufReader, Write};
use std::path::Path;

/// How many examples after the one that opens a window the packer looks at for
/// one that still fits, which keeps the order close to the stream's.
pub(crate) const LOOKAHEAD: usize = 64;

/// The file in the `--out` of `pretrain` that keeps, for every row, its token
/// count (u32, little endian) and the code of its difficulty (one byte, 0 when
/// it has none).
pub(crate) const ROWS_FILE: &str = "rows.bin";

const NEEDS_EXAMPLES: &str = "--pack and --curriculum need to know where one example ends: use --task sft, pretrain text (.txt lines or a .json array of strings), or `ferrotensor pretrain` on a .json/.jsonl file of rows";

/// The difficulty of an example, in curriculum order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Class {
    Easy,
    Medium,
    Hard,
}

impl Class {
    const ALL: [Self; 3] = [Self::Easy, Self::Medium, Self::Hard];

    fn name(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }

    /// The byte [`ROWS_FILE`] keeps for this class.
    fn code(self) -> u8 {
        match self {
            Self::Easy => 1,
            Self::Medium => 2,
            Self::Hard => 3,
        }
    }

    fn from_code(code: u64) -> Option<Self> {
        Self::ALL.into_iter().find(|c| u64::from(c.code()) == code)
    }

    /// The class a `difficulty` field names, `None` when a row has none.
    fn of(value: Option<&Value>) -> std::result::Result<Option<Self>, String> {
        let named = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::String(s)) => Self::ALL
                .into_iter()
                .find(|c| s.eq_ignore_ascii_case(c.name())),
            Some(Value::Number(n)) => n.as_u64().and_then(Self::from_code),
            Some(_) => None,
        };
        match (named, value) {
            (Some(class), _) => Ok(Some(class)),
            (None, value) => Err(format!(
                "difficulty must be \"easy\", \"medium\", \"hard\" or 1, 2, 3, got {}",
                value.map(Value::to_string).unwrap_or_default()
            )),
        }
    }
}

/// The class of every example: a tagged one keeps its tag; the others are
/// ranked by length among themselves (ties in file order) and cut into three
/// equal parts.
fn classes(tags: &[Option<Class>], lengths: &[usize]) -> Vec<Class> {
    let mut untagged: Vec<usize> = (0..tags.len()).filter(|&i| tags[i].is_none()).collect();
    untagged.sort_by_key(|&i| lengths[i]);
    let mut classes: Vec<Class> = tags.iter().map(|t| t.unwrap_or(Class::Easy)).collect();
    for (rank, &i) in untagged.iter().enumerate() {
        classes[i] = Class::ALL[rank * 3 / untagged.len()];
    }
    classes
}

/// `0..classes.len()` from easy to hard, in file order inside a class.
fn curriculum_order(classes: &[Class]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|&i| classes[i]);
    order
}

/// Cuts the stream `order` of examples (indices into `lengths`) into windows of
/// at most `capacity` positions, a window being its examples and one boundary
/// position between two. The oldest example that is not placed yet opens a
/// window; the `lookahead` next ones are then tried in stream order and each
/// that still fits is taken. An example longer than the window gets one of its
/// own. Every example is placed exactly once, and when one is placed, at most
/// `lookahead` examples before it in the stream are still waiting.
fn first_fit(
    order: &[usize],
    lengths: &[usize],
    capacity: usize,
    lookahead: usize,
) -> Vec<Vec<usize>> {
    let mut stream = order.iter().copied();
    let mut waiting: VecDeque<usize> = VecDeque::new();
    let mut windows = Vec::new();
    loop {
        while waiting.len() <= lookahead {
            let Some(next) = stream.next() else { break };
            waiting.push_back(next);
        }
        let Some(first) = waiting.pop_front() else {
            return windows;
        };
        let mut used = lengths[first];
        let mut window = vec![first];
        let mut at = 0;
        while let Some(&next) = waiting.get(at) {
            if used + 1 + lengths[next] <= capacity {
                used += 1 + lengths[next];
                window.push(next);
                waiting.remove(at);
                waiting.extend(stream.next());
            } else {
                at += 1;
            }
        }
        windows.push(window);
    }
}

/// One packed window.
#[derive(Debug, Default)]
pub(crate) struct Window {
    pub(crate) inputs: Vec<u32>,
    pub(crate) targets: Vec<u32>,
    pub(crate) loss_mask: Vec<u8>,
    /// The example of each position, counted from 0 in this window.
    pub(crate) segments: Vec<u32>,
}

/// Lays `examples` end to end, one boundary position between two. The boundary
/// holds `end_token`, or with `None` the last target of the example before it
/// (the end token its template closes it with). It is in that example's
/// segment and never a target, so no example sees it from outside.
fn pack_window(examples: &[TrainingExample], end_token: Option<u32>) -> Window {
    let mut window = Window::default();
    for (segment, example) in (0u32..).zip(examples) {
        let len = example.input_ids.len().min(example.target_ids.len());
        window.inputs.extend(example.input_ids.iter().take(len));
        window.targets.extend(example.target_ids.iter().take(len));
        window.loss_mask.extend(example.loss_mask.iter().take(len));
        window.segments.extend(std::iter::repeat_n(segment, len));
        if segment as usize + 1 == examples.len() {
            break;
        }
        if let Some(token) = end_token.or_else(|| window.targets.last().copied()) {
            window.inputs.push(token);
            window.targets.push(token);
            window.loss_mask.push(0);
            window.segments.push(segment);
        }
    }
    window
}

impl Window {
    /// The sequences of the window, one per segment, each with the boundary
    /// position that follows it: what the model lays end to end again.
    pub(crate) fn rows(&self) -> Vec<TrainingExample> {
        let mut start = 0;
        self.segments
            .chunk_by(|a, b| a == b)
            .map(|segment| {
                let at = start..start + segment.len();
                start = at.end;
                TrainingExample {
                    input_ids: self.inputs[at.clone()].to_vec(),
                    target_ids: self.targets[at.clone()].to_vec(),
                    loss_mask: self.loss_mask[at].to_vec(),
                }
            })
            .collect()
    }
}

/// How the examples of a `--pack` run are laid into windows and steps.
pub(crate) struct Packing {
    /// The examples the trainer trains on, in file order: two or more inputs
    /// and a supervised target.
    usable: Vec<usize>,
    /// The inputs of every example of the data set.
    lengths: Vec<usize>,
    /// The class of every example, with `--curriculum`.
    classes: Option<Vec<Class>>,
    end_token: Option<u32>,
    /// `--seq-len`: the positions of a window.
    capacity: usize,
    seed: u64,
    /// Windows in a micro batch, and micro batches in an optimizer step.
    batch_size: usize,
    grad_accum: usize,
    pad: u32,
}

impl Packing {
    fn new(
        data: &TextDataset,
        classes: Option<Vec<Class>>,
        end_token: Option<u32>,
        capacity: usize,
        options: &Options,
    ) -> Self {
        let mut usable = Vec::new();
        let mut lengths = Vec::with_capacity(data.len());
        for i in 0..data.len() {
            let example = data.example(i);
            let len = example.input_ids.len().min(example.target_ids.len());
            lengths.push(len);
            if len >= 2 && example.loss_mask.iter().take(len).any(|&m| m != 0) {
                usable.push(i);
            }
        }
        Self {
            usable,
            lengths,
            classes,
            end_token,
            capacity,
            seed: options.seed,
            batch_size: options.batch_size.max(1),
            grad_accum: options.grad_accum.max(1),
            pad: options.pad,
        }
    }

    /// The windows of epoch `epoch`, each the examples it holds. Without
    /// `--curriculum` the examples are shuffled by the seed and the epoch;
    /// with it they run from easy to hard in file order, and no window holds
    /// two classes.
    pub(crate) fn windows(&self, epoch: u64) -> Vec<Vec<usize>> {
        let fit = |order: &[usize]| first_fit(order, &self.lengths, self.capacity, LOOKAHEAD);
        match &self.classes {
            None => {
                let order: Vec<usize> = shuffled_indices(self.usable.len(), self.seed, epoch)
                    .into_iter()
                    .map(|i| self.usable[i])
                    .collect();
                fit(&order)
            }
            Some(classes) => Class::ALL
                .into_iter()
                .flat_map(|class| {
                    let order: Vec<usize> = self
                        .usable
                        .iter()
                        .copied()
                        .filter(|&i| classes[i] == class)
                        .collect();
                    fit(&order)
                })
                .collect(),
        }
    }

    fn windows_per_step(&self) -> usize {
        self.batch_size * self.grad_accum
    }

    /// Optimizer steps of epoch `epoch`.
    pub(crate) fn steps_in(&self, epoch: u64) -> usize {
        self.windows(epoch).len().div_ceil(self.windows_per_step())
    }

    /// Whole epochs in the first `steps` optimizer steps. Each epoch shuffles
    /// anew, so it may take more or fewer steps than the first.
    pub(crate) fn epochs_done(&self, mut steps: usize) -> usize {
        let mut epochs = 0;
        loop {
            let one = self.steps_in(epochs as u64);
            if one == 0 || steps < one {
                return epochs;
            }
            steps -= one;
            epochs += 1;
        }
    }

    /// The micro batches of epoch `epoch`, one row per example. The first of
    /// every optimizer step comes with the number of examples in that step:
    /// the trainer counts each of them once toward it, so it needs the number
    /// to give them equal weight and to step at the right one.
    pub(crate) fn micro_batches<'a>(
        &self,
        data: &'a TextDataset,
        epoch: u64,
    ) -> impl Iterator<Item = (Option<usize>, Batch)> + 'a {
        let mut micros = Vec::new();
        for step in self.windows(epoch).chunks(self.windows_per_step()) {
            let examples: usize = step.iter().map(Vec::len).sum();
            for (i, micro) in step.chunks(self.batch_size).enumerate() {
                micros.push(((i == 0).then_some(examples), micro.to_vec()));
            }
        }
        let (end_token, pad) = (self.end_token, self.pad);
        micros.into_iter().filter_map(move |(first, windows)| {
            let rows: Vec<TrainingExample> = windows
                .iter()
                .flat_map(|window| {
                    let examples: Vec<TrainingExample> =
                        window.iter().map(|&i| data.example(i)).collect();
                    pack_window(&examples, end_token).rows()
                })
                .collect();
            let count = rows.len();
            let mut micro = TextDataset::new();
            for row in rows {
                micro.add_example(row);
            }
            let batch = DataLoader::new_with_pad_token(micro, count, false, pad).next()?;
            Some((first, batch))
        })
    }

    /// The packing of the first epoch in words.
    pub(crate) fn summary(&self) -> String {
        let windows = self.windows(0);
        let used = |window: &[usize]| {
            window.iter().map(|&i| self.lengths[i]).sum::<usize>() + window.len() - 1
        };
        let filled: usize = windows.iter().map(|w| used(w)).sum();
        let room: usize = windows.iter().map(|w| used(w).max(self.capacity)).sum();
        let last = windows.last().map_or(0, |w| used(w));
        format!(
            "{} examples in {} windows of {} tokens, {:.1}% filled, the last {last}; {} optimizer steps an epoch",
            self.usable.len(),
            windows.len(),
            self.capacity,
            100.0 * filled as f64 / room.max(1) as f64,
            windows.len().div_ceil(self.windows_per_step()),
        )
    }
}

/// Rows per chunk of the LM head for a `--pack` run whose micro-batches hold up
/// to `positions` positions, or `None` when the trainer's own rule will do.
///
/// Packed windows are full, so a micro-batch holds many more supervised rows
/// than a padded one, and the `rows x vocab` f32 logits of all of them are one
/// buffer that has to fit one storage binding of the device (`binding` bytes).
/// The buffer pool rounds a size up by as much as an eighth.
pub(crate) fn pack_head_chunk_rows(positions: usize, vocab: usize, binding: u64) -> Option<usize> {
    let row_bytes = (vocab as u64).saturating_mul(4).max(1);
    let fit = usize::try_from(binding / 9 * 8 / row_bytes).unwrap_or(usize::MAX);
    (positions > fit).then(|| fit.clamp(1, HEAD_CHUNK_ROWS))
}

/// What a run with `--pack` or `--curriculum` asks of the data.
pub(crate) struct Options {
    pub(crate) pack: bool,
    pub(crate) curriculum: bool,
    pub(crate) seed: u64,
    pub(crate) batch_size: usize,
    pub(crate) grad_accum: usize,
    pub(crate) pad: u32,
    /// The boundary token of text that no template closes.
    pub(crate) eos: u32,
}

/// The data of a run with `--pack` or `--curriculum`: the examples and, with
/// `--pack`, how to lay them into windows. With `--curriculum` alone the data
/// set itself is in curriculum order and must not be shuffled. `ext` is the
/// lower-case extension of `args.data`; `--max-samples` keeps the first
/// examples of the file, before any ordering.
///
/// # Errors
///
/// When the data does not say where an example ends, a row does not parse or
/// names no known difficulty, or no example is left.
pub(crate) fn load(
    args: &DataArgs,
    ext: &str,
    options: &Options,
    tokenizer: &Tokenizer,
) -> Result<(TextDataset, Option<Packing>)> {
    let keep = args.max_samples.unwrap_or(usize::MAX);
    let seq = args.seq_len;
    let loaded = match (args.task, ext) {
        (Task::Sft, "txt" | "bin") => {
            return Err(unmet(
                "SFT expects .json/.jsonl with {\"prompt\", \"response\"}; use --task pretrain for .txt/.bin",
            ))
        }
        (Task::Sft, _) => {
            let mut examples = sft_examples(args, ext == "json", options.curriculum, tokenizer)?;
            examples.truncate(keep);
            let end_token = args.no_chat_template.then_some(options.eos);
            from_examples(examples, end_token, seq, options)
        }
        (Task::Dpo, _) => {
            return Err(unmet("--pack and --curriculum do not go with --task dpo"))
        }
        (Task::Pretrain, ext) => {
            let (mut documents, end_token) = if ext == "bin" {
                (row_documents(args)?, None)
            } else {
                let documents = text_documents(&args.data, ext == "json", tokenizer)?;
                (documents, Some(options.eos))
            };
            documents.truncate(keep);
            if options.pack {
                let examples = documents
                    .iter()
                    .flat_map(|d| pieces(d, seq).map(|example| (example, d.class)))
                    .collect();
                from_examples(examples, end_token, seq, options)
            } else {
                (ordered_windows(documents, seq)?, None)
            }
        }
    };
    let (data, packing) = loaded;
    if data.is_empty() || packing.as_ref().is_some_and(|p| p.usable.is_empty()) {
        return Err(unmet(format!(
            "{} produced no usable examples (empty, or every prompt is longer than --seq-len {seq})",
            args.data.display()
        )));
    }
    Ok((data, packing))
}

fn report(classes: &[Class], tags: &[Option<Class>], unit: &str) {
    let count = |class| classes.iter().filter(|&&c| c == class).count();
    eprintln!(
        "curriculum: {} easy, {} medium, {} hard {unit} ({} by their difficulty field, the rest by length)",
        count(Class::Easy),
        count(Class::Medium),
        count(Class::Hard),
        tags.iter().flatten().count(),
    );
}

/// The data set of `examples` and their tags: to pack, or in curriculum order.
fn from_examples(
    examples: Vec<(TrainingExample, Option<Class>)>,
    end_token: Option<u32>,
    seq: usize,
    options: &Options,
) -> (TextDataset, Option<Packing>) {
    let classes = options.curriculum.then(|| {
        let tags: Vec<Option<Class>> = examples.iter().map(|(_, tag)| *tag).collect();
        let lengths: Vec<usize> = examples.iter().map(|(e, _)| e.input_ids.len()).collect();
        let classes = classes(&tags, &lengths);
        report(&classes, &tags, "examples");
        classes
    });
    let mut data = TextDataset::new();
    match &classes {
        Some(classes) if !options.pack => {
            for i in curriculum_order(classes) {
                data.add_example(examples[i].0.clone());
            }
        }
        _ => {
            for (example, _) in examples {
                data.add_example(example);
            }
        }
    }
    let packing = options
        .pack
        .then(|| Packing::new(&data, classes, end_token, seq, options));
    (data, packing)
}

#[derive(Deserialize)]
struct SftRow {
    prompt: String,
    response: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    difficulty: Option<Value>,
}

/// The examples of an SFT file with their tags, which `--curriculum` reads from
/// `difficulty` and which are all `None` without it. A row that makes no example
/// (its prompt is longer than `--seq-len`) is left out, as without the flags.
fn sft_examples(
    args: &DataArgs,
    array: bool,
    curriculum: bool,
    tokenizer: &Tokenizer,
) -> Result<Vec<(TrainingExample, Option<Class>)>> {
    let file = args.data.display().to_string();
    let content = fs::read_to_string(&args.data)?;
    let mut rows: Vec<(String, SftRow)> = Vec::new();
    if array {
        let parsed: Vec<SftRow> = serde_json::from_str(&content).map_err(|e| {
            unmet(format!(
                "{file}: expected a JSON array of {{\"prompt\", \"response\"}} objects: {e}"
            ))
        })?;
        rows.extend(
            (1..)
                .zip(parsed)
                .map(|(at, row)| (format!("row {at}"), row)),
        );
    } else {
        for (at, line) in (1..).zip(content.lines()) {
            if line.trim().is_empty() {
                continue;
            }
            let row = serde_json::from_str(line).map_err(|e| {
                unmet(format!(
                    "{file}: line {at}: expected {{\"prompt\": ..., \"response\": ...}}: {e}"
                ))
            })?;
            rows.push((format!("line {at}"), row));
        }
    }
    let mut tagged = Vec::with_capacity(rows.len());
    for (place, row) in rows {
        let difficulty = row.difficulty.as_ref().filter(|_| curriculum);
        let class = Class::of(difficulty).map_err(|e| unmet(format!("{file}: {place}: {e}")))?;
        tagged.push((place, row, class));
    }
    let (chat, seq) = (!args.no_chat_template, args.seq_len);
    let built = try_map(tagged, |(place, row, class)| {
        build_sft_example(
            tokenizer,
            &row.prompt,
            &row.response,
            row.system.as_deref(),
            chat,
            seq,
        )
        .map(|example| example.map(|example| (example, class)))
        .map_err(|e| format!("{file}: {place}: {e}"))
    })?;
    Ok(built.into_iter().flatten().collect())
}

/// The difficulty of every row of a chat data set, in the order
/// `for_each_chat_row` gives the rows: blank lines are skipped, a byte order
/// mark too.
///
/// # Errors
///
/// When the file cannot be read, a row is not an object, or a row names no
/// known difficulty.
pub(crate) fn row_difficulties(path: &Path, array: bool) -> Result<Vec<Option<Class>>> {
    #[derive(Deserialize)]
    struct Tagged {
        #[serde(default)]
        difficulty: Option<Value>,
    }
    let file = path.display();
    let class = |place: String, row: serde_json::Result<Tagged>| {
        row.map_err(|e| e.to_string())
            .and_then(|row| Class::of(row.difficulty.as_ref()))
            .map_err(|e| unmet(format!("{file}: {place}: {e}")))
    };
    let mut reader = BufReader::new(File::open(path)?);
    skip_byte_order_mark(&mut reader)?;
    let mut classes = Vec::new();
    if array {
        let rows: Vec<Value> =
            serde_json::from_reader(reader).map_err(|e| unmet(format!("{file}: {e}")))?;
        for (at, row) in (1..).zip(rows) {
            classes.push(class(format!("row {at}"), serde_json::from_value(row))?);
        }
    } else {
        for (at, line) in (1..).zip(reader.lines()) {
            let line = line?;
            if !line.trim().is_empty() {
                classes.push(class(format!("line {at}"), serde_json::from_str(&line))?);
            }
        }
    }
    Ok(classes)
}

/// Appends one entry to [`ROWS_FILE`].
pub(crate) fn write_row(
    out: &mut impl Write,
    tokens: usize,
    class: Option<Class>,
) -> std::io::Result<()> {
    let tokens = u32::try_from(tokens).map_err(std::io::Error::other)?;
    out.write_all(&tokens.to_le_bytes())?;
    out.write_all(&[class.map_or(0, Class::code)])
}

/// One text or one row of a `pretrain` data set.
struct Document {
    tokens: Vec<u32>,
    /// One byte per token, nonzero where the prediction of that token counts;
    /// `None` when every one does.
    mask: Option<Vec<u8>>,
    class: Option<Class>,
}

/// The texts of a pretrain file: its non-blank lines, or the non-blank strings
/// of its JSON array.
fn text_documents(path: &Path, array: bool, tokenizer: &Tokenizer) -> Result<Vec<Document>> {
    let content = fs::read_to_string(path)?;
    let texts: Vec<String> = if array {
        serde_json::from_str(&content).map_err(|_| unmet(NEEDS_EXAMPLES))?
    } else {
        content.lines().map(str::to_string).collect()
    };
    let texts: Vec<String> = texts.into_iter().filter(|t| !t.trim().is_empty()).collect();
    let documents = try_map(texts, |text| {
        tokenizer.encode(&text).map(|tokens| Document {
            tokens,
            mask: None,
            class: None,
        })
    })?;
    Ok(documents)
}

/// The rows of a `pretrain` run: the tokens and loss mask of each, cut at the
/// lengths [`ROWS_FILE`] keeps.
fn row_documents(args: &DataArgs) -> Result<Vec<Document>> {
    let (Some(rows), Some(mask)) = (&args.rows, &args.loss_mask) else {
        return Err(unmet(NEEDS_EXAMPLES));
    };
    let read =
        |path: &Path| fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()));
    let tokens = TextDataset::read_token_bin(&args.data)?;
    let documents = split_rows(&tokens, &read(mask)?, &read(rows)?)
        .map_err(|e| unmet(format!("{}: {e}", rows.display())))?;
    Ok(documents)
}

/// `tokens` and their `mask` cut into the rows that `index` (the bytes of
/// [`ROWS_FILE`]) lists.
fn split_rows(
    tokens: &[u32],
    mask: &[u8],
    index: &[u8],
) -> std::result::Result<Vec<Document>, String> {
    let (entries, rest) = index.as_chunks::<5>();
    let listed: usize = entries
        .iter()
        .map(|&[a, b, c, d, _]| u32::from_le_bytes([a, b, c, d]) as usize)
        .sum();
    if !rest.is_empty() || listed != tokens.len() || mask.len() != tokens.len() {
        return Err(format!(
            "it lists {listed} tokens in rows, the data holds {} and the mask {}",
            tokens.len(),
            mask.len()
        ));
    }
    let mut start = 0;
    Ok(entries
        .iter()
        .map(|&[a, b, c, d, code]| {
            let at = start..start + u32::from_le_bytes([a, b, c, d]) as usize;
            start = at.end;
            Document {
                tokens: tokens[at.clone()].to_vec(),
                mask: Some(mask[at].to_vec()),
                class: Class::from_code(u64::from(code)),
            }
        })
        .collect())
}

/// A document as examples of at most `seq` inputs each (`seq` of 2 or more).
/// Two pieces share one token, so every token but the first is a target once; a
/// piece with no supervised target is left out.
///
/// The trainer skips a row of one input, so a piece of one input gets a second
/// whose target does not count: it starts one token earlier, or, for a document
/// of two tokens, ends with its last token once more.
fn pieces(document: &Document, seq: usize) -> impl Iterator<Item = TrainingExample> + '_ {
    let tokens = &document.tokens;
    let counts = |i: usize| document.mask.as_ref().is_none_or(|mask| mask[i] != 0);
    (0..tokens.len().saturating_sub(1))
        .step_by(seq.max(1))
        .filter_map(move |start| {
            let end = (start + seq.max(1) + 1).min(tokens.len());
            let from = if end == start + 2 {
                start.saturating_sub(1)
            } else {
                start
            };
            let mut input_ids = tokens[from..end - 1].to_vec();
            let mut target_ids = tokens[from + 1..end].to_vec();
            // The targets up to `start` belong to the piece before.
            let mut loss_mask: Vec<u8> = (from + 1..end)
                .map(|i| u8::from(i > start && counts(i)))
                .collect();
            if input_ids.len() == 1 {
                input_ids.push(tokens[end - 1]);
                target_ids.push(tokens[end - 1]);
                loss_mask.push(0);
            }
            loss_mask.contains(&1).then_some(TrainingExample {
                input_ids,
                target_ids,
                loss_mask,
            })
        })
}

/// `--curriculum` without `--pack` on documents: the documents from easy to
/// hard, then cut into windows as without the flag.
fn ordered_windows(documents: Vec<Document>, seq: usize) -> Result<TextDataset> {
    let tags: Vec<Option<Class>> = documents.iter().map(|d| d.class).collect();
    let lengths: Vec<usize> = documents.iter().map(|d| d.tokens.len()).collect();
    let classes = classes(&tags, &lengths);
    report(&classes, &tags, "documents");
    let mut ordered: Vec<(Class, Document)> = classes.into_iter().zip(documents).collect();
    ordered.sort_by_key(|(class, _)| *class);
    if ordered.iter().all(|(_, d)| d.mask.is_none()) {
        let texts = ordered.into_iter().map(|(_, d)| d.tokens).collect();
        return Ok(TextDataset::pack_sequences(texts, seq));
    }
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    for (_, document) in ordered {
        mask.extend(
            document
                .mask
                .unwrap_or_else(|| vec![1; document.tokens.len()]),
        );
        tokens.extend(document.tokens);
    }
    Ok(TextDataset::from_packed_tokens_masked(tokens, mask, seq)?)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Pseudo-random lengths in `2..=most`.
    fn lengths(n: usize, most: usize, seed: u64) -> Vec<usize> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                2 + (s >> 33) as usize % (most - 1)
            })
            .collect()
    }

    fn positions(window: &[usize], lengths: &[usize]) -> usize {
        window.iter().map(|&i| lengths[i]).sum::<usize>() + window.len() - 1
    }

    #[test]
    fn first_fit_places_every_example_once_within_the_look_ahead() {
        let lengths = lengths(500, 40, 7);
        // A stream that is not the file order, to tell the two apart.
        let order: Vec<usize> = (0..500).map(|i| (i * 7) % 500).collect();
        for lookahead in [0, 1, 4, LOOKAHEAD] {
            let windows = first_fit(&order, &lengths, 64, lookahead);
            assert_eq!(windows, first_fit(&order, &lengths, 64, lookahead));

            let mut seen: Vec<usize> = windows.iter().flatten().copied().collect();
            let placed = seen.clone();
            seen.sort_unstable();
            assert_eq!(seen, (0..500).collect::<Vec<_>>(), "look-ahead {lookahead}");
            assert!(windows.iter().all(|w| positions(w, &lengths) <= 64));

            let mut done = vec![false; 500];
            for &i in &placed {
                let at = order.iter().position(|&o| o == i).unwrap();
                let waiting = order[..at].iter().filter(|&&o| !done[o]).count();
                assert!(waiting <= lookahead, "{waiting} wait, past {lookahead}");
                done[i] = true;
            }
        }
        // With no look-ahead the stream order holds; with one the windows are
        // fuller.
        let strict = first_fit(&order, &lengths, 64, 0);
        assert_eq!(strict.iter().flatten().copied().collect::<Vec<_>>(), order);
        assert!(strict.iter().all(|w| w.len() == 1));
        assert!(first_fit(&order, &lengths, 64, LOOKAHEAD).len() < strict.len() / 2);
    }

    #[test]
    fn an_example_longer_than_the_window_gets_one_of_its_own() {
        let lengths = [3, 100, 3, 3];
        assert_eq!(
            first_fit(&[0, 1, 2, 3], &lengths, 10, 8),
            vec![vec![0, 2], vec![1], vec![3]]
        );
    }

    fn example(tokens: &[u32]) -> TrainingExample {
        TrainingExample::from_next_token(tokens.to_vec())
    }

    #[test]
    fn a_window_is_its_examples_end_to_end_with_a_boundary_between() {
        let mut second = example(&[20, 21, 22]);
        second.loss_mask = vec![0, 1];
        let examples = [example(&[10, 11, 12, 13]), second, example(&[30, 31, 32])];

        // The boundary repeats the last target of the example before it.
        let window = pack_window(&examples, None);
        assert_eq!(window.inputs, [10, 11, 12, 13, 20, 21, 22, 30, 31]);
        assert_eq!(window.targets, [11, 12, 13, 13, 21, 22, 22, 31, 32]);
        assert_eq!(window.loss_mask, [1, 1, 1, 0, 0, 1, 0, 1, 1]);
        assert_eq!(window.segments, [0, 0, 0, 0, 1, 1, 1, 2, 2]);
        // No position is padding: every one is a token of an example or the
        // boundary.
        assert_eq!(window.inputs.len(), 3 + 1 + 2 + 1 + 2);

        // A given end token takes that place.
        let window = pack_window(&examples, Some(2));
        assert_eq!(window.inputs, [10, 11, 12, 2, 20, 21, 2, 30, 31]);

        let rows = window.rows();
        assert_eq!(rows.len(), 3);
        for (row, example) in rows.iter().zip(&examples) {
            let len = example.input_ids.len();
            assert_eq!(row.input_ids[..len], example.input_ids);
            assert_eq!(row.target_ids[..len], example.target_ids);
            assert_eq!(row.loss_mask[..len], example.loss_mask);
            assert!(row.loss_mask[len..].iter().all(|&m| m == 0));
        }
    }

    /// Examples `id, id + 1, ...` of `lengths` inputs, each its own tokens.
    fn dataset(lengths: &[usize]) -> TextDataset {
        let mut data = TextDataset::new();
        for (i, &len) in lengths.iter().enumerate() {
            let first = 1000 * (i as u32 + 1);
            data.add_example(example(&(first..=first + len as u32).collect::<Vec<_>>()));
        }
        data
    }

    fn options(batch_size: usize, grad_accum: usize) -> Options {
        Options {
            pack: true,
            curriculum: false,
            seed: 3,
            batch_size,
            grad_accum,
            pad: 0,
            eos: 1,
        }
    }

    /// Every step of `epochs` epochs as the inputs of its rows.
    fn steps(packing: &Packing, data: &TextDataset, epochs: u64) -> Vec<Vec<Vec<u32>>> {
        let mut steps: Vec<Vec<Vec<u32>>> = Vec::new();
        for epoch in 0..epochs {
            for (first, batch) in packing.micro_batches(data, epoch) {
                if first.is_some() {
                    steps.push(Vec::new());
                }
                steps.last_mut().unwrap().extend(batch.input_ids);
            }
        }
        steps
    }

    #[test]
    fn an_epoch_trains_every_example_once_and_comes_out_the_same_again() {
        // Example 2 is too short for the trainer to train on.
        let mut all = lengths(40, 12, 11);
        all[2] = 1;
        let data = dataset(&all);
        let packing = Packing::new(&data, None, None, 24, &options(2, 2));

        let mut counts = Vec::new();
        for epoch in 0..2 {
            let mut heads: Vec<u32> = Vec::new();
            for (first, batch) in packing.micro_batches(&data, epoch) {
                counts.extend(first);
                assert_eq!(batch.batch_size, batch.input_ids.len());
                heads.extend(batch.input_ids.iter().map(|row| row[0]));
            }
            heads.sort_unstable();
            let want: Vec<u32> = (1..=40).filter(|&i| i != 3).map(|i| 1000 * i).collect();
            assert_eq!(heads, want, "epoch {epoch}");
        }
        // The counts are the examples of each step: they add up to the data.
        assert_eq!(counts.iter().sum::<usize>(), 2 * 39);
        assert_eq!(counts.len(), packing.steps_in(0) + packing.steps_in(1));
        assert_ne!(packing.windows(0), packing.windows(1));

        // The same seed gives the same steps, so a resumed run that leaves out
        // the steps already taken goes on where the first one stopped.
        let again = Packing::new(&data, None, None, 24, &options(2, 2));
        assert_eq!(steps(&again, &data, 2), steps(&packing, &data, 2));
        let other = Options {
            seed: 4,
            ..options(2, 2)
        };
        let other = Packing::new(&data, None, None, 24, &other);
        assert_ne!(other.windows(0), packing.windows(0));
    }

    #[test]
    fn the_epochs_done_count_each_epochs_own_steps() {
        let data = dataset(&[2, 7, 12, 6, 11, 5, 10, 4, 9, 3, 8, 2]);
        let options = Options {
            seed: 5,
            ..options(1, 1)
        };
        let packing = Packing::new(&data, None, Some(1), 16, &options);
        let steps: Vec<usize> = (0..3).map(|epoch| packing.steps_in(epoch)).collect();
        assert_eq!(steps, [7, 6, 7]);
        // Epochs end at steps 7, 13 and 20.
        for (done, step) in [(0, 0), (0, 6), (1, 7), (1, 12), (2, 13), (2, 19), (3, 20)] {
            assert_eq!(packing.epochs_done(step), done, "step {step}");
        }
    }

    #[test]
    fn a_curriculum_runs_easy_to_hard_and_keeps_file_order_inside_a_class() {
        let tags = [
            Some(Class::Hard),
            None,
            Some(Class::Easy),
            None,
            None,
            Some(Class::Hard),
            None,
        ];
        // The untagged ones (1, 3, 4, 6) are ranked by length among themselves.
        let lengths = [2, 9, 9, 3, 6, 2, 3];
        let got = classes(&tags, &lengths);
        use Class::{Easy, Hard, Medium};
        assert_eq!(got, [Hard, Hard, Easy, Easy, Medium, Hard, Easy]);
        assert_eq!(curriculum_order(&got), [2, 3, 6, 4, 0, 1, 5]);

        let data = dataset(&lengths);
        let mut options = options(1, 1);
        options.curriculum = true;
        let packing = Packing::new(&data, Some(got), None, 16, &options);
        // Easy 2, 3, 6; then medium 4; then hard 0, 1, 5. A window never holds
        // two classes, and each epoch runs them again.
        let windows = packing.windows(0);
        assert_eq!(windows, [vec![2, 3], vec![6], vec![4], vec![0, 1, 5]]);
        assert_eq!(packing.windows(1), windows);
    }

    #[test]
    fn a_difficulty_field_is_read_by_name_or_number() {
        let of = |v: serde_json::Value| Class::of(Some(&v));
        assert_eq!(of("Easy".into()), Ok(Some(Class::Easy)));
        assert_eq!(of("HARD".into()), Ok(Some(Class::Hard)));
        assert_eq!(of(2.into()), Ok(Some(Class::Medium)));
        assert_eq!(of(Value::Null), Ok(None));
        assert_eq!(Class::of(None), Ok(None));
        for bad in [
            of(0.into()),
            of(4.into()),
            of("trivial".into()),
            of(true.into()),
        ] {
            assert!(bad.unwrap_err().starts_with("difficulty must be"));
        }
    }

    /// The targets the trainer learns from `rows`: those the loss mask keeps in
    /// rows of two inputs or more (it skips the others).
    fn trained(rows: impl IntoIterator<Item = TrainingExample>) -> Vec<u32> {
        rows.into_iter()
            .filter(|row| row.input_ids.len() >= 2)
            .flat_map(|row| row.target_ids.into_iter().zip(row.loss_mask))
            .filter_map(|(target, m)| (m != 0).then_some(target))
            .collect()
    }

    /// [`trained`] over the windows the loader makes of `documents` without
    /// `--pack`.
    fn trained_plain(documents: &[Vec<u32>], seq: usize) -> Vec<u32> {
        let data = TextDataset::pack_sequences(documents.to_vec(), seq);
        trained((0..data.len()).map(|i| data.example(i)))
    }

    /// [`trained`] over one epoch of `documents` with `--pack`, sorted.
    fn trained_packed(documents: &[Vec<u32>], seq: usize) -> Vec<u32> {
        let examples = documents
            .iter()
            .flat_map(|tokens| {
                let document = Document {
                    tokens: tokens.clone(),
                    mask: None,
                    class: None,
                };
                pieces(&document, seq)
                    .map(|example| (example, None))
                    .collect::<Vec<_>>()
            })
            .collect();
        let (data, packing) = from_examples(examples, Some(1), seq, &options(1, 1));
        let mut targets = Vec::new();
        for (_, batch) in packing.unwrap().micro_batches(&data, 0) {
            let rows = batch.input_ids.into_iter();
            let rows = rows.zip(batch.target_ids).zip(batch.loss_masks);
            targets.extend(trained(rows.map(|((input_ids, target_ids), loss_mask)| {
                TrainingExample {
                    input_ids,
                    target_ids,
                    loss_mask,
                }
            })));
        }
        targets.sort_unstable();
        targets
    }

    #[test]
    fn packed_documents_train_every_target_the_plain_windows_do() {
        let seq = 4;
        // One document, however it falls on `seq`: every token but the first
        // is a target once, and the plain windows train no more than that.
        for n in 2..=3 * seq + 3 {
            let document = [(100..100 + n as u32).collect::<Vec<_>>()];
            let packed = trained_packed(&document, seq);
            assert_eq!(packed, document[0][1..], "{n} tokens");
            assert!(packed.len() >= trained_plain(&document, seq).len());
        }
        // Several documents in one plain window: packing leaves out the first
        // token of each later one, which only the document before predicts.
        let documents = [vec![10, 11], vec![20, 21, 22], vec![30, 31]];
        assert_eq!(trained_plain(&documents, 16), [11, 20, 21, 22, 30, 31]);
        assert_eq!(trained_packed(&documents, 16), [11, 21, 22, 31]);
    }

    #[test]
    fn a_long_document_is_cut_into_pieces_that_share_a_token() {
        let document = Document {
            tokens: (0..12).collect(),
            mask: Some(vec![0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1]),
            class: None,
        };
        let pieces: Vec<TrainingExample> = pieces(&document, 4).collect();
        let inputs: Vec<Vec<u32>> = pieces.iter().map(|p| p.input_ids.clone()).collect();
        assert_eq!(inputs, [vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10]]);
        assert_eq!(pieces[0].target_ids, [1, 2, 3, 4]);
        // Byte `i` of the mask is the prediction of token `i`.
        assert_eq!(pieces[0].loss_mask, [0, 1, 1, 1]);
        assert_eq!(pieces[1].loss_mask, [1, 0, 0, 0]);
        assert_eq!(pieces[2].loss_mask, [1, 1, 1]);

        // A tail of one input starts one token earlier, its first target masked.
        let short = Document {
            tokens: (0..10).collect(),
            mask: None,
            class: None,
        };
        let tail = super::pieces(&short, 4).last().unwrap();
        assert_eq!(tail.input_ids, [7, 8]);
        assert_eq!(tail.target_ids, [8, 9]);
        assert_eq!(tail.loss_mask, [0, 1]);

        // Rows are cut at the lengths the index lists; a wrong total is told.
        let mut index = Vec::new();
        for (len, code) in [(3u32, 3u8), (9, 0)] {
            index.extend(len.to_le_bytes());
            index.push(code);
        }
        let mask = document.mask.unwrap();
        let rows = split_rows(&document.tokens, &mask, &index).unwrap();
        assert_eq!(rows[0].tokens, [0, 1, 2]);
        assert_eq!(rows[1].tokens, (3..12).collect::<Vec<_>>());
        assert_eq!(rows[0].class, Some(Class::Hard));
        assert_eq!(rows[1].class, None);
        assert!(split_rows(&document.tokens[..11], &mask[..11], &index).is_err());
    }

    #[test]
    fn the_head_chunk_of_a_packed_run_fits_one_binding() {
        const MIB: u64 = 1 << 20;
        // 8 windows of 256 over SmolLM2's vocabulary with 128 MiB bindings:
        // 606 rows fit with the pool's eighth, and the trainer's chunk is 512.
        assert_eq!(pack_head_chunk_rows(606, 49_152, 128 * MIB), None);
        assert_eq!(pack_head_chunk_rows(607, 49_152, 128 * MIB), Some(512));
        assert_eq!(pack_head_chunk_rows(2048, 49_152, 128 * MIB), Some(512));
        // Rows of 1 MiB: 113 of them fit.
        assert_eq!(pack_head_chunk_rows(2048, 262_144, 128 * MIB), Some(113));
        // Logits that fit one binding leave the choice to the trainer.
        assert_eq!(pack_head_chunk_rows(2048, 49_152, 2048 * MIB), None);
        // A row that does not fit still gives a chunk of one.
        assert_eq!(pack_head_chunk_rows(2, 1 << 20, MIB), Some(1));
        // Every chunk, rounded up by an eighth, is within the binding.
        for vocab in [32_000usize, 49_152, 128_256, 262_144] {
            for binding in [128 * MIB, 256 * MIB, 1024 * MIB] {
                if let Some(rows) = pack_head_chunk_rows(1 << 24, vocab, binding) {
                    let bytes = rows as u64 * vocab as u64 * 4;
                    assert!(
                        bytes * 9 / 8 <= binding,
                        "{vocab} {binding}: {rows} rows are {bytes} bytes"
                    );
                }
            }
        }
    }
}
