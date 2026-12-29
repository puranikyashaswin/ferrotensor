//! `ferrotensor data`: raw text files in, a clean training file and a held-out file out, and a
//! report that accounts for every row.
//!
//! A row goes through the steps in this order and stops at the first that drops it: it is read
//! (or counted as invalid, with its reason), its length is checked, exact duplicates by a hash
//! of its normalised text are dropped, and the rest is split by the seed. The steps
//! keep a few numbers per row, not its text, so memory follows the number of rows; the text is
//! read again from the files when the kept rows are written.

mod input;
mod normalize;
#[rustfmt::skip]
mod tables;
mod xxh64;

use crate::{print_json, unmet, Result};
use clap::Args;
use input::{Chunk, Format, InputFile, Invalid, Kind, Record};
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
    /// `.txt` with one document a line. A folder stands for every such file in it and its
    /// subfolders, in path order.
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

/// The rows of one chunk, after the first pass.
struct ChunkRows {
    rows: Vec<(u64, Fate, u64)>,
    blank_lines: usize,
}

#[derive(Copy, Clone)]
struct Limits {
    min_chars: Option<usize>,
    max_chars: Option<usize>,
}

/// The fate and hash of a row that was read.
fn judge(record: &Record, limits: Limits) -> (Fate, u64) {
    let text = record.text();
    let chars = text.chars().count();
    if limits.min_chars.is_some_and(|min| chars < min) {
        return (Fate::TooShort, 0);
    }
    if limits.max_chars.is_some_and(|max| chars > max) {
        return (Fate::TooLong, 0);
    }
    let norm = match record {
        Record::Exchange { .. } => Norm::Rows,
        Record::Document(_) => Norm::Documents,
    };
    let hash = xxh64::xxh64(normalize::simplify(&text, norm).as_bytes());
    (Fate::Kept, hash)
}

/// The lines of a chunk with their numbers; blank lines as `None`.
fn chunk_lines(first_line: u64, data: &[u8]) -> impl Iterator<Item = (u64, Option<&[u8]>)> {
    data.split_inclusive(|&b| b == b'\n')
        .zip(first_line..)
        .map(|(line, number)| (number, input::row_line(line)))
}

fn first_pass(chunk: Chunk, format: Format, kind: Kind, limits: Limits) -> ChunkRows {
    let mut out = ChunkRows {
        rows: Vec::new(),
        blank_lines: 0,
    };
    let mut push = |number: u64, parsed: std::result::Result<Record, Invalid>| {
        let (fate, hash) = match parsed {
            Ok(record) => judge(&record, limits),
            Err(why) => (Fate::Invalid(why), 0),
        };
        out.rows.push((number, fate, hash));
    };
    match chunk {
        Chunk::Lines { first_line, data } => {
            let mut blank = 0;
            for (number, line) in chunk_lines(first_line, &data) {
                match line {
                    Some(line) => push(number, input::parse_line(line, format, kind)),
                    None => blank += 1,
                }
            }
            out.blank_lines = blank;
        }
        Chunk::Items { first_item, items } => {
            for (number, item) in (first_item..).zip(items) {
                push(number, input::parse_value(item, kind));
            }
        }
    }
    out
}

/// The output lines of the rows of a chunk that go to each file, and how many rows it held.
struct Written {
    train: Vec<u8>,
    eval: Vec<u8>,
    rows: usize,
    error: Option<String>,
}

impl Written {
    /// Writes the row with `index` to its side when it has one.
    fn row(
        &mut self,
        index: usize,
        fates: &[Row],
        parse: impl FnOnce() -> std::result::Result<Record, Invalid>,
    ) {
        self.rows += 1;
        let target = match fates.get(index).map(|r| r.fate) {
            Some(Fate::Train) => &mut self.train,
            Some(Fate::Eval) => &mut self.eval,
            _ => return,
        };
        let done = match parse() {
            Ok(record) => record.write_line(target).map_err(|e| e.to_string()),
            Err(why) => Err(format!("a kept row is now {}", why.name())),
        };
        if let Err(e) = done {
            self.error.get_or_insert(e);
        }
    }
}

fn second_pass(chunk: Chunk, start: usize, fates: &[Row], format: Format, kind: Kind) -> Written {
    let mut out = Written {
        train: Vec::new(),
        eval: Vec::new(),
        rows: 0,
        error: None,
    };
    match chunk {
        Chunk::Lines { first_line, data } => {
            for (_, line) in chunk_lines(first_line, &data) {
                if let Some(line) = line {
                    out.row(start + out.rows, fates, || {
                        input::parse_line(line, format, kind)
                    });
                }
            }
        }
        Chunk::Items { items, .. } => {
            for item in items {
                out.row(start + out.rows, fates, || input::parse_value(item, kind));
            }
        }
    }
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
    let limits = Limits {
        min_chars: args.min_chars,
        max_chars: args.max_chars,
    };

    // First pass: every row's fate and hash.
    let mut rows: Vec<Row> = Vec::new();
    let mut chunk_rows: Vec<usize> = Vec::new();
    let mut file_rows = vec![0usize; files.len()];
    let mut blank_lines = 0;
    ordered_map(
        threads,
        |send| {
            for (i, file) in files.iter().enumerate() {
                input::chunks(file, |chunk| send((i, chunk)))?;
            }
            Ok(())
        },
        |(i, chunk): (usize, Chunk)| (i, first_pass(chunk, files[i].format, kind, limits)),
        |(i, done)| {
            let file = u32::try_from(i).map_err(|_| "too many files")?;
            blank_lines += done.blank_lines;
            chunk_rows.push(done.rows.len());
            file_rows[i] += done.rows.len();
            rows.extend(done.rows.into_iter().map(|(line, fate, hash)| Row {
                file,
                line,
                hash,
                fate,
            }));
            Ok(())
        },
    )?;

    let exact_clusters = drop_exact(&mut rows);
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
        near_duplicates: 0,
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
            "no row is left to write: {} read, {} invalid, {} exact duplicates, {} too short, {} too long",
            report.rows_read, report.invalid, report.exact_duplicates, too_short, too_long
        )));
    }

    // Second pass: the kept rows, read again and written in their input order.
    let mut staged = Staged { files: Vec::new() };
    let mut train = staged.create(&report.out.train)?;
    let mut eval = staged.create(&report.out.eval)?;
    let starts: Vec<usize> = chunk_rows
        .iter()
        .scan(0, |at, &n| {
            let start = *at;
            *at += n;
            Some(start)
        })
        .collect();
    let mut chunk_index = 0;
    ordered_map(
        threads,
        |send| {
            for (i, file) in files.iter().enumerate() {
                input::chunks(file, |chunk| {
                    let start = starts.get(chunk_index).copied();
                    let expected = chunk_rows.get(chunk_index).copied();
                    chunk_index += 1;
                    match (start, expected) {
                        (Some(start), Some(expected)) => send((i, start, expected, chunk)),
                        _ => {
                            Err(format!("{} changed while it was read", file.path.display()).into())
                        }
                    }
                })?;
            }
            Ok(())
        },
        |(i, start, expected, chunk): (usize, usize, usize, Chunk)| {
            (
                i,
                expected,
                second_pass(chunk, start, &rows, files[i].format, kind),
            )
        },
        |(i, expected, written)| {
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
    if chunk_index != chunk_rows.len() {
        return Err("an input file changed while it was read".into());
    }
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
