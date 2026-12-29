//! `ferrotensor data`: raw text files in, a clean training file and a held-out file out, and a
//! report that accounts for every row.
//!
//! A row goes through the steps in this order and stops at the first that drops it: it is read
//! (or counted as invalid, with its reason), its length is checked, exact duplicates by a hash
//! of its normalised text are dropped, and the rest is split by the seed. The steps
//! keep a few numbers per row, not its text, so memory follows the number of rows; the text is
//! read again from the files when the kept rows are written.

mod csv;
mod english;
#[rustfmt::skip]
mod english_tables;
mod input;
mod minhash;
mod normalize;
#[rustfmt::skip]
mod tables;
mod xxh64;

use crate::{print_json, unmet, Result};
use clap::Args;
use english::English;
use input::{Chunk, Format, InputFile, Invalid, Kind, Record};
use minhash::{Permutations, BANDS, HASHES, ROWS};
use normalize::Norm;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Instant;

/// Invalid rows the report names by file and line; `dropped.jsonl` holds all of them.
const NAMED_INVALID: usize = 20;

/// Options for `ferrotensor data`.
#[derive(Args, Debug)]
pub struct PrepareArgs {
    /// Raw files or folders. `.jsonl` (one object a line) and `.json` (one array) rows with
    /// `prompt` and `response` (and `system`), `instruction` and `output` (and `input`),
    /// `messages` (one user and one assistant turn, an optional system turn first) or `text`;
    /// `.csv` (RFC 4180, UTF-8) with `prompt`, `response` (and `system`) or `instruction`,
    /// `output` (and `input`) columns; `.txt` with one document a line. A folder stands for every
    /// such file in it and its subfolders, in path order.
    #[arg(required = true, value_name = "FILE_OR_DIR")]
    inputs: Vec<PathBuf>,
    /// Folder for train.jsonl and eval.jsonl (train.txt and eval.txt for documents),
    /// dropped.jsonl and report.json; made if missing. None of them may exist yet.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Share of the kept rows that goes to the held-out file, rounded to whole rows.
    #[arg(long, default_value = "0.05", value_name = "F")]
    eval_fraction: f64,
    /// Seed of the split: the same input, settings and seed give the same files.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Drop rows with fewer characters (prompt and response together, or the document).
    #[arg(long, value_name = "N")]
    min_chars: Option<usize>,
    /// Drop rows with more characters (prompt and response together, or the document).
    #[arg(long, value_name = "N")]
    max_chars: Option<usize>,
    /// Threads to use (default: all cores). The output does not depend on it.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,
    /// Print one JSON object: the report, the seconds and the threads.
    #[arg(long)]
    pub json: bool,
}

/// What happens to a row.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Fate {
    Invalid(Invalid),
    TooShort,
    TooLong,
    /// The same normalised text as the row with this index, which comes first.
    Exact(usize),
    /// In the MinHash cluster of the row with this index, which is kept.
    Near(usize),
    /// Not dropped; the split gives it a side.
    Kept,
    Train,
    Eval,
}

/// One row, without its text.
#[derive(Copy, Clone, Debug)]
struct Row {
    file: u32,
    /// The line of a `.jsonl` or `.txt` file, or the element of a `.json` array, from 1.
    line: u64,
    /// XXH64 of the normalised text, for a row that passed the length check.
    hash: u64,
    fate: Fate,
}

/// The rows of one chunk, after the first pass: each with its band keys, if it has shingles.
struct ChunkRows {
    rows: Vec<(Row, Option<[u64; BANDS]>)>,
    blank_lines: usize,
}

/// The MinHash signature of a row's text and, for a prompt and response row, of its response.
struct Signatures {
    text: [u64; HASHES],
    /// `None` for a document; `Some(None)` for a response without a shingle.
    response: Option<Option<[u64; HASHES]>>,
}

impl Signatures {
    /// Whether two documents, or two rows whose responses share a band.
    fn responses_agree(&self, other: &Self) -> bool {
        match (&self.response, &other.response) {
            (None, None) => true,
            (Some(Some(a)), Some(Some(b))) => a
                .as_chunks::<ROWS>()
                .0
                .iter()
                .zip(b.as_chunks::<ROWS>().0)
                .any(|(x, y)| x == y),
            _ => false,
        }
    }
}

/// What every thread needs to judge a row.
struct Judge {
    min_chars: Option<usize>,
    max_chars: Option<usize>,
    english: English,
    permutations: Permutations,
}

impl Judge {
    fn norm(record: &Record) -> Norm {
        match record {
            Record::Exchange { .. } => Norm::Rows,
            Record::Document(_) => Norm::Documents,
        }
    }

    /// The full signatures of a row: of its text, and of its response.
    fn signatures(&self, record: &Record) -> Option<Signatures> {
        let norm = Self::norm(record);
        let text = self.signature(&normalize::simplify(&record.text(), norm))?;
        let response = record
            .response()
            .map(|r| self.signature(&normalize::simplify(r, norm)));
        Some(Signatures { text, response })
    }

    /// The MinHash signature of a normalised text, if it has a shingle.
    fn signature(&self, simplified: &str) -> Option<[u64; HASHES]> {
        self.permutations.signature(&self.english.words(simplified))
    }

    /// The fate, hash and band keys of a row that was read.
    fn judge(&self, record: &Record) -> (Fate, u64, Option<[u64; BANDS]>) {
        let chars = record.text().chars().count();
        if self.min_chars.is_some_and(|min| chars < min) {
            return (Fate::TooShort, 0, None);
        }
        if self.max_chars.is_some_and(|max| chars > max) {
            return (Fate::TooLong, 0, None);
        }
        let simplified = normalize::simplify(&record.text(), Self::norm(record));
        let hash = xxh64::xxh64(simplified.as_bytes());
        let bands = self
            .signature(&simplified)
            .map(|sig| minhash::band_keys(&sig));
        (Fate::Kept, hash, bands)
    }
}

type Parsed = std::result::Result<Record, Invalid>;

/// Calls `visit` with the number of each row of `chunk` and a way to parse it, in order, and
/// returns the blank lines it skipped.
fn visit_rows(
    chunk: Chunk,
    format: Format,
    kind: Kind,
    mut visit: impl FnMut(u64, &mut dyn FnMut() -> Parsed),
) -> usize {
    match chunk {
        Chunk::Lines { first_line, data } => {
            let mut blank = 0;
            for (line, number) in data.split_inclusive(|&b| b == b'\n').zip(first_line..) {
                match input::row_line(line) {
                    Some(line) => visit(number, &mut || input::parse_line(line, format, kind)),
                    None => blank += 1,
                }
            }
            blank
        }
        Chunk::Items { first_item, items } => {
            for (number, item) in (first_item..).zip(items) {
                let mut item = Some(item);
                visit(number, &mut || match item.take() {
                    Some(item) => input::parse_value(item, kind),
                    None => Err(Invalid::NotJson),
                });
            }
            0
        }
        Chunk::Csv {
            columns,
            blank_lines,
            records,
        } => {
            for (number, fields) in records {
                let mut fields = Some(fields);
                visit(number, &mut || match fields.take() {
                    Some(fields) => columns.parse_row(fields, kind),
                    None => Err(Invalid::WrongColumns),
                });
            }
            blank_lines
        }
    }
}

fn first_pass(chunk: Chunk, file: u32, format: Format, kind: Kind, judge: &Judge) -> ChunkRows {
    let mut rows = Vec::new();
    let blank_lines = visit_rows(chunk, format, kind, |line, parse| {
        let (fate, hash, bands) = match parse() {
            Ok(record) => judge.judge(&record),
            Err(why) => (Fate::Invalid(why), 0, None),
        };
        rows.push((
            Row {
                file,
                line,
                hash,
                fate,
            },
            bands,
        ));
    });
    ChunkRows { rows, blank_lines }
}

/// The output lines of the rows of a chunk that go to each file, and how many rows it held.
struct Written {
    train: Vec<u8>,
    eval: Vec<u8>,
    rows: usize,
    error: Option<String>,
}

fn second_pass(chunk: Chunk, start: usize, fates: &[Row], format: Format, kind: Kind) -> Written {
    let mut out = Written {
        train: Vec::new(),
        eval: Vec::new(),
        rows: 0,
        error: None,
    };
    visit_rows(chunk, format, kind, |_, parse| {
        let index = start + out.rows;
        out.rows += 1;
        let target = match fates.get(index).map(|r| r.fate) {
            Some(Fate::Train) => &mut out.train,
            Some(Fate::Eval) => &mut out.eval,
            _ => return,
        };
        let done = match parse() {
            Ok(record) => record.write_line(target).map_err(|e| e.to_string()),
            Err(why) => Err(format!("a kept row is now {}", why.name())),
        };
        if let Err(e) = done {
            out.error.get_or_insert(e);
        }
    });
    out
}

/// The full signatures of the rows of a chunk that `wanted` marks, and how many rows it held.
struct Signed {
    signatures: Vec<(usize, Signatures)>,
    rows: usize,
    error: Option<String>,
}

fn signature_pass(
    chunk: Chunk,
    start: usize,
    wanted: &HashSet<usize>,
    format: Format,
    kind: Kind,
    judge: &Judge,
) -> Signed {
    let mut out = Signed {
        signatures: Vec::new(),
        rows: 0,
        error: None,
    };
    visit_rows(chunk, format, kind, |_, parse| {
        let index = start + out.rows;
        out.rows += 1;
        if !wanted.contains(&index) {
            return;
        }
        match parse() {
            Ok(record) => {
                if let Some(sig) = judge.signatures(&record) {
                    out.signatures.push((index, sig));
                }
            }
            Err(_) => {
                out.error
                    .get_or_insert_with(|| "a row read again is no longer valid".into());
            }
        }
    });
    out
}

/// Runs `work` on each item `produce` sends, on `threads` threads, and hands the results to
/// `take` in the order the items were sent, so the outcome does not depend on the threads.
fn ordered_map<T: Send, R: Send>(
    threads: usize,
    produce: impl FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<()>,
    work: impl Fn(T) -> R + Sync,
    mut take: impl FnMut(R) -> Result<()>,
) -> Result<()> {
    // At most this many results wait for an earlier one, which bounds the memory.
    let ahead = 4 * threads;
    let (work_tx, work_rx) = mpsc::sync_channel::<(usize, T)>(2 * threads);
    let work_rx = Mutex::new(work_rx);
    let (done_tx, done_rx) = mpsc::channel::<(usize, R)>();
    let (work_rx, work) = (&work_rx, &work);
    std::thread::scope(move |scope| {
        for _ in 0..threads {
            let done_tx = done_tx.clone();
            scope.spawn(move || loop {
                let job = match work_rx.lock() {
                    Ok(rx) => rx.recv(),
                    Err(_) => return,
                };
                let Ok((seq, item)) = job else { return };
                if done_tx.send((seq, work(item))).is_err() {
                    return;
                }
            });
        }
        drop(done_tx);
        let mut pending = BTreeMap::new();
        let mut next = 0;
        let mut sent = 0;
        let mut deliver = |pending: &mut BTreeMap<usize, R>, next: &mut usize| -> Result<()> {
            while let Some(result) = pending.remove(next) {
                take(result)?;
                *next += 1;
            }
            Ok(())
        };
        let lost = || "a worker thread stopped".into();
        {
            let mut send = |item: T| -> Result<()> {
                work_tx.send((sent, item)).map_err(|_| lost())?;
                sent += 1;
                while let Ok((seq, result)) = done_rx.try_recv() {
                    pending.insert(seq, result);
                }
                deliver(&mut pending, &mut next)?;
                while sent - next > ahead {
                    let (seq, result) = done_rx.recv().map_err(|_| lost())?;
                    pending.insert(seq, result);
                    deliver(&mut pending, &mut next)?;
                }
                Ok(())
            };
            produce(&mut send)?;
        }
        drop(work_tx);
        for (seq, result) in done_rx.iter() {
            pending.insert(seq, result);
            deliver(&mut pending, &mut next)?;
        }
        if next == sent {
            Ok(())
        } else {
            Err(lost())
        }
    })
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Marks each exact duplicate with the first row of the same normalised text.
fn drop_exact(rows: &mut [Row]) -> usize {
    let mut first: HashMap<u64, usize> = HashMap::new();
    let mut clusters = 0;
    let mut seen_twice = HashSet::new();
    for (i, row) in rows.iter_mut().enumerate() {
        if row.fate != Fate::Kept {
            continue;
        }
        match first.entry(row.hash) {
            std::collections::hash_map::Entry::Occupied(e) => {
                let kept = *e.get();
                row.fate = Fate::Exact(kept);
                if seen_twice.insert(kept) {
                    clusters += 1;
                }
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(i);
            }
        }
    }
    clusters
}

/// Kept rows that share a band key with another kept row in some band.
fn near_candidates(rows: &[Row], bands: &[Option<[u64; BANDS]>]) -> HashSet<usize> {
    let mut out = HashSet::new();
    let mut keyed: Vec<(u64, usize)> = Vec::new();
    for band in 0..BANDS {
        keyed.clear();
        keyed.extend(
            rows.iter()
                .zip(bands)
                .enumerate()
                .filter(|(_, (row, _))| row.fate == Fate::Kept)
                .filter_map(|(i, (_, keys))| keys.map(|k| (k[band], i))),
        );
        keyed.sort_unstable();
        for group in keyed.chunk_by(|x, y| x.0 == y.0) {
            if group.len() > 1 {
                out.extend(group.iter().map(|&(_, i)| i));
            }
        }
    }
    out
}

/// DataTrove's union-find: union by size, the first root of a pair winning a tie.
struct Clusters {
    parent: Vec<usize>,
    size: Vec<usize>,
    joined: Vec<bool>,
}

impl Clusters {
    fn find(&mut self, x: usize) -> usize {
        self.joined[x] = true;
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut at = x;
        while self.parent[at] != root {
            let next = self.parent[at];
            self.parent[at] = root;
            at = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let (mut root_a, mut root_b) = (self.find(a), self.find(b));
        if root_a == root_b {
            return;
        }
        if self.size[root_a] < self.size[root_b] {
            std::mem::swap(&mut root_a, &mut root_b);
        }
        self.parent[root_b] = root_a;
        self.size[root_a] += self.size[root_b];
    }
}

/// DataTrove's MinhashDedupBuckets and MinhashDedupCluster on the rows with a full signature:
/// band by band, rows sorted by (band, row) are paired with the row before when their bands
/// are equal, and the pairs are joined in that order; a pair of prompt and response rows only
/// when their responses share a band too. Every row of a cluster but its root is a near
/// duplicate of the root. Returns the clusters.
fn drop_near(rows: &mut [Row], signatures: &[(usize, Signatures)]) -> usize {
    let n = signatures.len();
    let mut clusters = Clusters {
        parent: (0..n).collect(),
        size: vec![1; n],
        joined: vec![false; n],
    };
    let mut order: Vec<usize> = (0..n).collect();
    for band in 0..BANDS {
        let key = |j: usize| &signatures[j].1.text[band * ROWS..(band + 1) * ROWS];
        order.sort_unstable_by(|&x, &y| {
            key(x)
                .cmp(key(y))
                .then(signatures[x].0.cmp(&signatures[y].0))
        });
        for pair in order.windows(2) {
            if key(pair[0]) == key(pair[1])
                && signatures[pair[0]]
                    .1
                    .responses_agree(&signatures[pair[1]].1)
            {
                clusters.union(pair[0], pair[1]);
            }
        }
    }
    let mut count = 0;
    for j in 0..n {
        if !clusters.joined[j] {
            continue;
        }
        let root = clusters.find(j);
        if root == j {
            count += 1;
        } else {
            rows[signatures[j].0].fate = Fate::Near(signatures[root].0);
        }
    }
    count
}

/// Gives each kept row its side. The order comes from the seed and the row's normalised text,
/// not its place, so a row keeps its side when other rows come or go.
fn split(rows: &mut [Row], fraction: f64, seed: u64) {
    let salt = splitmix64(seed);
    let mut keyed: Vec<(u64, usize)> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.fate == Fate::Kept)
        .map(|(i, r)| (splitmix64(r.hash ^ salt), i))
        .collect();
    keyed.sort_unstable();
    let eval = (fraction * keyed.len() as f64).round() as usize;
    for (j, &(_, i)) in keyed.iter().enumerate() {
        rows[i].fate = if j < eval { Fate::Eval } else { Fate::Train };
    }
}

#[derive(Serialize)]
struct Place {
    file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    item: Option<u64>,
}

#[derive(Serialize)]
struct Dropped {
    #[serde(flatten)]
    place: Place,
    reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    duplicate_of: Option<Place>,
}

#[derive(Serialize)]
struct NamedInvalid {
    #[serde(flatten)]
    place: Place,
    reason: &'static str,
}

#[derive(Serialize)]
struct FileRows {
    path: String,
    rows: usize,
}

#[derive(Serialize)]
struct Skipped {
    path: String,
    reason: String,
}

#[derive(Serialize)]
struct Settings {
    eval_fraction: f64,
    seed: u64,
    min_chars: Option<usize>,
    max_chars: Option<usize>,
}

#[derive(Serialize)]
struct Outputs {
    train: PathBuf,
    eval: PathBuf,
    dropped: PathBuf,
    report: PathBuf,
}

/// The report: the first eight counts are those of R4.9-6, and the last seven add up to
/// `rows_read`.
#[derive(Serialize)]
struct Report {
    rows_read: usize,
    invalid: usize,
    exact_duplicates: usize,
    near_duplicates: usize,
    dropped_language: usize,
    dropped_length: usize,
    written_train: usize,
    written_eval: usize,
    kind: &'static str,
    invalid_reasons: BTreeMap<&'static str, usize>,
    first_invalid: Vec<NamedInvalid>,
    too_short: usize,
    too_long: usize,
    exact_clusters: usize,
    near_clusters: usize,
    blank_lines: usize,
    files: Vec<FileRows>,
    skipped_files: Vec<Skipped>,
    settings: Settings,
    out: Outputs,
}

#[derive(Serialize)]
struct Printed<'a> {
    #[serde(flatten)]
    report: &'a Report,
    seconds: f64,
    threads: usize,
}

/// Files written under temporary names, renamed when all are complete and removed otherwise.
struct Staged {
    files: Vec<(PathBuf, PathBuf)>,
}

impl Staged {
    fn create(&mut self, path: &Path) -> Result<BufWriter<File>> {
        let name = path
            .file_name()
            .map_or_else(|| "out".into(), |n| n.to_string_lossy().into_owned());
        let temp = path.with_file_name(format!(".{name}.partial"));
        let file =
            File::create(&temp).map_err(|e| format!("cannot create {}: {e}", temp.display()))?;
        self.files.push((temp, path.to_path_buf()));
        Ok(BufWriter::with_capacity(1 << 20, file))
    }

    fn commit(mut self) -> Result<()> {
        for (temp, path) in std::mem::take(&mut self.files) {
            fs::rename(&temp, &path).map_err(|e| {
                format!(
                    "cannot rename {} to {}: {e}",
                    temp.display(),
                    path.display()
                )
            })?;
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for (temp, _) in &self.files {
            // Best effort: the run already failed, and its error is the one to report.
            if fs::remove_file(temp).is_err() {
                log::warn!("could not remove {}", temp.display());
            }
        }
    }
}

fn place(files: &[InputFile], row: &Row) -> Place {
    let file = &files[row.file as usize];
    let (line, item) = if file.format == Format::JsonArray {
        (None, Some(row.line))
    } else {
        (Some(row.line), None)
    };
    Place {
        file: file.path.display().to_string(),
        line,
        item,
    }
}

fn check_args(args: &PrepareArgs) -> Result<usize> {
    if !(0.0..1.0).contains(&args.eval_fraction) {
        return Err(unmet(format!(
            "--eval-fraction must be at least 0 and below 1, not {}",
            args.eval_fraction
        )));
    }
    if let (Some(min), Some(max)) = (args.min_chars, args.max_chars) {
        if min > max {
            return Err(unmet(format!(
                "--min-chars {min} is above --max-chars {max}"
            )));
        }
    }
    match args.threads {
        Some(0) => Err(unmet("--threads must be at least 1")),
        Some(n) => Ok(n),
        None => Ok(std::thread::available_parallelism().map_or(1, usize::from)),
    }
}

/// The one kind the files hold, from the first row of a known shape in each.
fn run_kind(files: &[InputFile]) -> Result<Kind> {
    let mut found: Option<(Kind, &Path)> = None;
    for file in files {
        let Some(kind) = input::first_kind(file)? else {
            continue;
        };
        match found {
            Some((first, path)) if first != kind => {
                let name = |k| match k {
                    Kind::Rows => "prompt and response rows",
                    Kind::Documents => "documents",
                };
                return Err(unmet(format!(
                    "{} holds {} and {} holds {}; one run takes one kind",
                    path.display(),
                    name(first),
                    file.path.display(),
                    name(kind)
                )));
            }
            Some(_) => {}
            None => found = Some((kind, &file.path)),
        }
    }
    Ok(found.map_or(Kind::Rows, |(kind, _)| kind))
}

/// Reads the files again in the chunks of the first pass and hands each chunk with the index
/// of its first row to `work` on `threads` threads; `take` gets each result, in order, with the
/// file and the rows the chunk held the first time.
fn reread<R: Send>(
    threads: usize,
    files: &[InputFile],
    chunk_rows: &[usize],
    work: impl Fn(usize, usize, Chunk) -> R + Sync,
    mut take: impl FnMut(usize, usize, R) -> Result<()>,
) -> Result<()> {
    let mut chunk_index = 0;
    let mut start = 0;
    ordered_map(
        threads,
        |send| {
            for (i, file) in files.iter().enumerate() {
                input::chunks(file, |chunk| {
                    let Some(&rows) = chunk_rows.get(chunk_index) else {
                        return Err(
                            format!("{} changed while it was read", file.path.display()).into()
                        );
                    };
                    chunk_index += 1;
                    let at = start;
                    start += rows;
                    send((i, at, rows, chunk))
                })?;
            }
            Ok(())
        },
        |(i, at, rows, chunk): (usize, usize, usize, Chunk)| (i, rows, work(i, at, chunk)),
        |(i, rows, result)| take(i, rows, result),
    )?;
    if chunk_index == chunk_rows.len() {
        Ok(())
    } else {
        Err("an input file changed while it was read".into())
    }
}

/// Runs `ferrotensor data`.
///
/// # Errors
///
/// An unmet request for bad flags, a missing or unread input, inputs of two kinds, an output
/// file that exists already, or no row left to write; a runtime error for a failed read or
/// write. No output file is left behind on an error.
pub fn run(args: PrepareArgs) -> Result<()> {
    let started = Instant::now();
    let threads = check_args(&args)?;
    let input::Listing { files, skipped } = input::list_files(&args.inputs)?;
    let kind = run_kind(&files)?;
    let ext = match kind {
        Kind::Rows => "jsonl",
        Kind::Documents => "txt",
    };
    let outputs = Outputs {
        train: args.out.join(format!("train.{ext}")),
        eval: args.out.join(format!("eval.{ext}")),
        dropped: args.out.join("dropped.jsonl"),
        report: args.out.join("report.json"),
    };
    for path in [
        &outputs.train,
        &outputs.eval,
        &outputs.dropped,
        &outputs.report,
    ] {
        if path.exists() {
            return Err(unmet(format!(
                "{} exists already; give another --out or move it away",
                path.display()
            )));
        }
    }
    fs::create_dir_all(&args.out)
        .map_err(|e| unmet(format!("cannot make {}: {e}", args.out.display())))?;
    let judge = Judge {
        min_chars: args.min_chars,
        max_chars: args.max_chars,
        english: English::new(),
        permutations: Permutations::new(),
    };

    // First pass: every row's fate, hash and band keys.
    let mut rows: Vec<Row> = Vec::new();
    let mut bands: Vec<Option<[u64; BANDS]>> = Vec::new();
    let mut chunk_rows: Vec<usize> = Vec::new();
    let mut file_rows = vec![0usize; files.len()];
    let mut blank_lines = 0;
    ordered_map(
        threads,
        |send| {
            for (i, file) in files.iter().enumerate() {
                let n = u32::try_from(i).map_err(|_| "too many files")?;
                input::chunks(file, |chunk| send((n, chunk)))?;
            }
            Ok(())
        },
        |(n, chunk): (u32, Chunk)| {
            let format = files[n as usize].format;
            (n, first_pass(chunk, n, format, kind, &judge))
        },
        |(n, done)| {
            blank_lines += done.blank_lines;
            chunk_rows.push(done.rows.len());
            file_rows[n as usize] += done.rows.len();
            for (row, keys) in done.rows {
                rows.push(row);
                bands.push(keys);
            }
            Ok(())
        },
    )?;

    let exact_clusters = drop_exact(&mut rows);
    let candidates = near_candidates(&rows, &bands);
    drop(bands);
    // The band keys only find candidates; their full signatures, computed again from the text,
    // give DataTrove's pairs and their order.
    let mut signatures = Vec::with_capacity(candidates.len());
    reread(
        threads,
        &files,
        &chunk_rows,
        |i, start, chunk| signature_pass(chunk, start, &candidates, files[i].format, kind, &judge),
        |i, expected, signed| {
            if let Some(e) = signed.error {
                return Err(format!("{}: {e}", files[i].path.display()).into());
            }
            if signed.rows != expected {
                return Err(
                    format!("{} changed while it was read", files[i].path.display()).into(),
                );
            }
            signatures.extend(signed.signatures);
            Ok(())
        },
    )?;
    let near_clusters = drop_near(&mut rows, &signatures);
    drop(signatures);
    split(&mut rows, args.eval_fraction, args.seed);

    let count = |f: &dyn Fn(Fate) -> bool| rows.iter().filter(|r| f(r.fate)).count();
    let mut invalid_reasons = BTreeMap::new();
    for why in Invalid::ALL {
        invalid_reasons.insert(why.name(), count(&|f| f == Fate::Invalid(why)));
    }
    let too_short = count(&|f| f == Fate::TooShort);
    let too_long = count(&|f| f == Fate::TooLong);
    let report = Report {
        rows_read: rows.len(),
        invalid: count(&|f| matches!(f, Fate::Invalid(_))),
        exact_duplicates: count(&|f| matches!(f, Fate::Exact(_))),
        near_duplicates: count(&|f| matches!(f, Fate::Near(_))),
        dropped_language: 0,
        dropped_length: too_short + too_long,
        written_train: count(&|f| f == Fate::Train),
        written_eval: count(&|f| f == Fate::Eval),
        kind: match kind {
            Kind::Rows => "rows",
            Kind::Documents => "documents",
        },
        invalid_reasons,
        first_invalid: rows
            .iter()
            .filter_map(|r| match r.fate {
                Fate::Invalid(why) => Some(NamedInvalid {
                    place: place(&files, r),
                    reason: why.name(),
                }),
                _ => None,
            })
            .take(NAMED_INVALID)
            .collect(),
        too_short,
        too_long,
        exact_clusters,
        near_clusters,
        blank_lines,
        files: files
            .iter()
            .zip(&file_rows)
            .map(|(f, &rows)| FileRows {
                path: f.path.display().to_string(),
                rows,
            })
            .collect(),
        skipped_files: skipped
            .into_iter()
            .map(|(path, reason)| Skipped {
                path: path.display().to_string(),
                reason,
            })
            .collect(),
        settings: Settings {
            eval_fraction: args.eval_fraction,
            seed: args.seed,
            min_chars: args.min_chars,
            max_chars: args.max_chars,
        },
        out: outputs,
    };
    if report.written_train + report.written_eval == 0 {
        return Err(unmet(format!(
            "no row is left to write: {} read, {} invalid, {} exact and {} near duplicates, {} too short, {} too long",
            report.rows_read, report.invalid, report.exact_duplicates, report.near_duplicates, too_short, too_long
        )));
    }

    // Second pass: the kept rows, read again and written in their input order.
    let mut staged = Staged { files: Vec::new() };
    let mut train = staged.create(&report.out.train)?;
    let mut eval = staged.create(&report.out.eval)?;
    reread(
        threads,
        &files,
        &chunk_rows,
        |i, start, chunk| second_pass(chunk, start, &rows, files[i].format, kind),
        |i, expected, written| {
            if let Some(e) = written.error {
                return Err(format!("{}: {e}", files[i].path.display()).into());
            }
            if written.rows != expected {
                return Err(
                    format!("{} changed while it was read", files[i].path.display()).into(),
                );
            }
            train.write_all(&written.train)?;
            eval.write_all(&written.eval)?;
            Ok(())
        },
    )?;
    train.flush()?;
    eval.flush()?;
    drop((train, eval));

    let mut dropped = staged.create(&report.out.dropped)?;
    for row in &rows {
        let (reason, of) = match row.fate {
            Fate::Invalid(why) => (why.name(), None),
            Fate::TooShort => ("too_short", None),
            Fate::TooLong => ("too_long", None),
            Fate::Exact(kept) => ("exact_duplicate", Some(place(&files, &rows[kept]))),
            Fate::Near(kept) => ("near_duplicate", Some(place(&files, &rows[kept]))),
            Fate::Kept | Fate::Train | Fate::Eval => continue,
        };
        let line = Dropped {
            place: place(&files, row),
            reason,
            duplicate_of: of,
        };
        serde_json::to_writer(&mut dropped, &line)?;
        dropped.write_all(b"\n")?;
    }
    dropped.flush()?;
    drop(dropped);
    let mut report_file = staged.create(&report.out.report)?;
    serde_json::to_writer_pretty(&mut report_file, &report)?;
    report_file.write_all(b"\n")?;
    report_file.flush()?;
    drop(report_file);
    staged.commit()?;

    let seconds = started.elapsed().as_secs_f64();
    if args.json {
        print_json(&Printed {
            report: &report,
            seconds,
            threads,
        })?;
    } else {
        print_summary(&report, seconds);
    }
    Ok(())
}

fn print_summary(report: &Report, seconds: f64) {
    println!(
        "read {} rows from {} files in {seconds:.1} s",
        report.rows_read,
        report.files.len()
    );
    let lines = [
        ("invalid", report.invalid),
        ("exact duplicates", report.exact_duplicates),
        ("near duplicates", report.near_duplicates),
        ("dropped by language", report.dropped_language),
        ("dropped by length", report.dropped_length),
        ("written for training", report.written_train),
        ("written held out", report.written_eval),
    ];
    for (name, n) in lines {
        println!("  {name:<21} {n}");
    }
    for bad in &report.first_invalid {
        let at = bad.place.line.or(bad.place.item).unwrap_or(0);
        println!("  invalid: {}:{at} {}", bad.place.file, bad.reason);
    }
    println!(
        "wrote {}, {}, {} and {}",
        report.out.train.display(),
        report.out.eval.display(),
        report.out.dropped.display(),
        report.out.report.display()
    );
}
