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
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Invalid rows the report names by file and line; `dropped.jsonl` holds all of them.
const NAMED_INVALID: usize = 20;
/// Prompt/response 5-word shingles appearing in at least this many kept rows are treated as
/// shared template or boilerplate text during filtered candidate bucketing.
const COMMON_SHINGLE_DF: u32 = 8;
/// Shingles appearing in fewer than this many kept rows count as row-specific when deciding
/// whether a filtered row holds its own multi-word text or is a near duplicate repeated
/// [`COMMON_SHINGLE_DF`] or more times with small edits.
const LOW_SHINGLE_DF: u32 = COMMON_SHINGLE_DF / 2;
/// Longest contiguous run of low-DF shingles allowed for a row to also enter the unfiltered
/// full-signature candidate pass. One edited word touches at most [`minhash::SHINGLE`] (5)
/// consecutive shingles and two adjacent edited words touch at most 6; longer runs indicate a
/// distinct multi-word question or body behind shared boilerplate.
const FULL_PASS_MAX_LOW_DF_RUN: usize = minhash::SHINGLE + 1;
/// Hard ceiling on `--threads` to prevent thread-creation panics or channel-size overflow.
const MAX_THREADS: usize = 1024;
/// Monotonic counter so concurrent runs in the same process get distinct staging file names.
static NEXT_STAGED: AtomicU64 = AtomicU64::new(0);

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
    /// Probability that each kept row goes to the held-out file (0 to below 1). Each row's side
    /// depends only on `--seed` and its normalised text, so adding or removing other rows never
    /// moves it across the split.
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

fn bands_agree(a: &[u64; HASHES], b: &[u64; HASHES]) -> bool {
    a.as_chunks::<ROWS>()
        .0
        .iter()
        .zip(b.as_chunks::<ROWS>().0)
        .any(|(x, y)| x == y)
}

/// XXH64 of a prompt and response separated by NUL (rejected in valid text), so shifting words
/// across the prompt/response boundary never hashes equal.
fn hash_exchange(prompt: &str, response: &str) -> u64 {
    let mut buf = Vec::with_capacity(prompt.len() + 1 + response.len());
    buf.extend_from_slice(prompt.as_bytes());
    buf.push(0);
    buf.extend_from_slice(response.as_bytes());
    xxh64::xxh64(&buf)
}

/// Exact Levenshtein word edit distance when at most `max_dist`, else `None`.
/// Strips common prefix and suffix first, applies an O(n) multiset lower bound on long differing
/// cores, and runs banded diagonal DP in O(m * max_dist) time and O(max_dist) space.
fn bounded_edit_distance(mut a: &[u64], mut b: &[u64], max_dist: usize) -> Option<usize> {
    let prefix = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    a = &a[prefix..];
    b = &b[prefix..];
    let suffix = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    a = &a[..a.len() - suffix];
    b = &b[..b.len() - suffix];
    let (a, b) = if a.len() > b.len() { (b, a) } else { (a, b) };
    let (m, n) = (a.len(), b.len());
    if n - m > max_dist {
        return None;
    }
    if m == 0 {
        return Some(n);
    }
    if max_dist == 0 {
        return None;
    }
    if m > 128 && max_dist > 32 {
        // Every edit changes at most one word in each multiset, so max(excess_a, excess_b) is an
        // exact lower bound on edit distance.
        let mut counts: HashMap<u64, isize> = HashMap::with_capacity(m);
        for &w in a {
            *counts.entry(w).or_insert(0) += 1;
        }
        for &w in b {
            *counts.entry(w).or_insert(0) -= 1;
        }
        let mut excess_a = 0usize;
        let mut excess_b = 0usize;
        for delta in counts.into_values() {
            if delta > 0 {
                excess_a += delta as usize;
            } else if delta < 0 {
                excess_b += (-delta) as usize;
            }
        }
        if excess_a.max(excess_b) > max_dist {
            return None;
        }
    }
    let inf = max_dist + 1;
    let width = 2 * max_dist + 1;
    let mut prev = vec![inf; width];
    let mut curr = vec![inf; width];
    for j in 0..=max_dist.min(n) {
        prev[max_dist + j] = j;
    }
    for i in 1..=m {
        curr.fill(inf);
        let j_lo = i.saturating_sub(max_dist);
        let j_hi = (i + max_dist).min(n);
        let mut row_min = inf;
        for j in j_lo..=j_hi {
            let d = j + max_dist - i;
            let cost = if j == 0 {
                i
            } else {
                let sub = prev[d] + usize::from(a[i - 1] != b[j - 1]);
                let del = if d + 1 < width { prev[d + 1] + 1 } else { inf };
                let ins = if d > 0 { curr[d - 1] + 1 } else { inf };
                sub.min(del).min(ins)
            };
            curr[d] = cost;
            row_min = row_min.min(cost);
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let ans = prev[n + max_dist - m];
    (ans <= max_dist).then_some(ans)
}

/// Whether two prompt/response rows differ in at most 1 word in 20 (`diff_words * 20 <= max_words`)
/// when prompts are aligned against prompts and responses against responses.
fn within_word_edit_budget(p_a: &[u64], r_a: &[u64], p_b: &[u64], r_b: &[u64]) -> bool {
    let max_words = (p_a.len() + r_a.len()).max(p_b.len() + r_b.len());
    let budget = max_words / 20;
    let min_p = p_a.len().abs_diff(p_b.len());
    let min_r = r_a.len().abs_diff(r_b.len());
    if min_p + min_r > budget {
        return false;
    }
    let Some(p_dist) = bounded_edit_distance(p_a, p_b, budget - min_r) else {
        return false;
    };
    bounded_edit_distance(r_a, r_b, budget - p_dist).is_some()
}

/// 5-word shingle hashes of a prompt and response (separated by a NUL boundary token) in text
/// order, without sorting or deduplication.
fn ordered_exchange_shingles(prompt_words: &[&str], response_words: &[&str]) -> Vec<u64> {
    if prompt_words.len() + response_words.len() < minhash::SHINGLE {
        return Vec::new();
    }
    let mut combined = Vec::with_capacity(prompt_words.len() + 1 + response_words.len());
    combined.extend_from_slice(prompt_words);
    combined.push("\0");
    combined.extend_from_slice(response_words);
    let mut buf = String::new();
    let mut out = Vec::with_capacity(combined.len() - minhash::SHINGLE + 1);
    for w in combined.windows(minhash::SHINGLE) {
        buf.clear();
        for (i, word) in w.iter().enumerate() {
            if i != 0 {
                buf.push(' ');
            }
            buf.push_str(word);
        }
        out.push(xxh64::xxh64(buf.as_bytes()));
    }
    out
}

/// Raw shingles (in text order), word hashes, and unfiltered signatures of a candidate
/// prompt/response row before common boilerplate shingles are removed.
struct RowCandidateData {
    shingles: Vec<u64>,
    prompt_words: Vec<u64>,
    response_words: Vec<u64>,
    full: [u64; HASHES],
    response: [u64; HASHES],
}

/// Signatures and word hashes of a candidate prompt/response row used during near-duplicate
/// clustering.
struct RowSignatures {
    full: [u64; HASHES],
    /// Signature over shingles below [`COMMON_SHINGLE_DF`] (equal to `Some(full)` when nothing was
    /// filtered, or `None` when every shingle was common).
    filtered: Option<[u64; HASHES]>,
    response: [u64; HASHES],
    prompt_words: Vec<u64>,
    response_words: Vec<u64>,
    was_filtered: bool,
    /// Whether this row also participates in the full-signature candidate pass so near-duplicate
    /// rows appearing [`COMMON_SHINGLE_DF`] or more times are not hidden by common-shingle
    /// filtering.
    use_full_pass: bool,
}

impl RowSignatures {
    fn full_text_agrees(&self, other: &Self) -> bool {
        (!self.was_filtered && !other.was_filtered) || bands_agree(&self.full, &other.full)
    }

    fn words_agree(&self, other: &Self) -> bool {
        within_word_edit_budget(
            &self.prompt_words,
            &self.response_words,
            &other.prompt_words,
            &other.response_words,
        )
    }

    fn agrees(&self, other: &Self) -> bool {
        bands_agree(&self.response, &other.response)
            && self.full_text_agrees(other)
            && self.words_agree(other)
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
    /// Full MinHash signature of a plain document, if it has a shingle.
    fn doc_signature(&self, record: &Record) -> Option<[u64; HASHES]> {
        let Record::Document(text) = record else {
            return None;
        };
        let simplified = normalize::simplify(text, Norm::Documents);
        self.permutations
            .signature(&self.english.words(&simplified))
    }

    /// Shingles and unfiltered text/response signatures of a candidate prompt/response row.
    fn row_candidate(&self, record: &Record) -> Option<RowCandidateData> {
        let Record::Exchange {
            prompt, response, ..
        } = record
        else {
            return None;
        };
        let p = normalize::simplify(prompt, Norm::Rows);
        let r = normalize::simplify(response, Norm::Rows);
        let rw = self.english.words(&r);
        let response_sig = self.permutations.signature(&rw)?;
        let pw = self.english.words(&p);
        let shingles = ordered_exchange_shingles(&pw, &rw);
        let mut unique = shingles.clone();
        unique.sort_unstable();
        unique.dedup();
        let full = self.permutations.signature_from_shingles(&unique)?;
        let prompt_words = pw.iter().map(|w| xxh64::xxh64(w.as_bytes())).collect();
        let response_words = rw.iter().map(|w| xxh64::xxh64(w.as_bytes())).collect();
        Some(RowCandidateData {
            shingles,
            prompt_words,
            response_words,
            full,
            response: response_sig,
        })
    }

    /// Shingles of a prompt/response row that appear in `probe`, for exact corpus-wide DF counts.
    fn row_probe_hits(&self, record: &Record, probe: &HashSet<u64>) -> Vec<u64> {
        let Record::Exchange {
            prompt, response, ..
        } = record
        else {
            return Vec::new();
        };
        let p = normalize::simplify(prompt, Norm::Rows);
        let r = normalize::simplify(response, Norm::Rows);
        let pw = self.english.words(&p);
        let rw = self.english.words(&r);
        minhash::exchange_shingles(&pw, &rw)
            .into_iter()
            .filter(|s| probe.contains(s))
            .collect()
    }

    /// The fate, hash and band keys of a row that was read.
    fn judge(&self, record: &Record) -> (Fate, u64, Option<[u64; BANDS]>) {
        let chars = record.char_count();
        if self.min_chars.is_some_and(|min| chars < min) {
            return (Fate::TooShort, 0, None);
        }
        if self.max_chars.is_some_and(|max| chars > max) {
            return (Fate::TooLong, 0, None);
        }
        match record {
            Record::Document(text) => {
                let simplified = normalize::simplify(text, Norm::Documents);
                let hash = xxh64::xxh64(simplified.as_bytes());
                let bands = self
                    .permutations
                    .signature(&self.english.words(&simplified))
                    .map(|sig| minhash::band_keys(&sig));
                (Fate::Kept, hash, bands)
            }
            Record::Exchange {
                prompt, response, ..
            } => {
                let p = normalize::simplify(prompt, Norm::Rows);
                let r = normalize::simplify(response, Norm::Rows);
                let hash = hash_exchange(&p, &r);
                let rw = self.english.words(&r);
                // A row whose response has fewer than SHINGLE words can never match responses.
                let bands = if rw.len() < minhash::SHINGLE {
                    None
                } else {
                    let pw = self.english.words(&p);
                    let shingles = minhash::exchange_shingles(&pw, &rw);
                    self.permutations
                        .signature_from_shingles(&shingles)
                        .map(|sig| minhash::band_keys(&sig))
                };
                (Fate::Kept, hash, bands)
            }
        }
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

/// Full signatures of candidate documents in a chunk, and how many rows it held.
struct SignedDocs {
    signatures: Vec<(usize, [u64; HASHES])>,
    rows: usize,
    error: Option<String>,
}

fn doc_signature_pass(
    chunk: Chunk,
    start: usize,
    wanted: &HashSet<usize>,
    format: Format,
    kind: Kind,
    judge: &Judge,
) -> SignedDocs {
    let mut out = SignedDocs {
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
                if let Some(sig) = judge.doc_signature(&record) {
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

/// Candidate shingle and signature data for prompt/response rows in a chunk.
struct SignedRows {
    candidates: Vec<(usize, RowCandidateData)>,
    rows: usize,
    error: Option<String>,
}

fn row_candidate_pass(
    chunk: Chunk,
    start: usize,
    wanted: &HashSet<usize>,
    format: Format,
    kind: Kind,
    judge: &Judge,
) -> SignedRows {
    let mut out = SignedRows {
        candidates: Vec::new(),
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
                if let Some(cand) = judge.row_candidate(&record) {
                    out.candidates.push((index, cand));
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

/// Corpus-wide DF probe hits from non-candidate kept rows in a chunk.
struct ProbeHits {
    hits: Vec<u64>,
    rows: usize,
    error: Option<String>,
}

/// Inputs shared across chunks when counting corpus-wide DF of candidate shingles.
struct ProbeCtx<'a> {
    rows: &'a [Row],
    candidates: &'a HashSet<usize>,
    probe: &'a HashSet<u64>,
    judge: &'a Judge,
}

fn row_probe_pass(
    chunk: Chunk,
    start: usize,
    format: Format,
    kind: Kind,
    ctx: &ProbeCtx<'_>,
) -> ProbeHits {
    let mut out = ProbeHits {
        hits: Vec::new(),
        rows: 0,
        error: None,
    };
    visit_rows(chunk, format, kind, |_, parse| {
        let index = start + out.rows;
        out.rows += 1;
        if ctx.rows.get(index).map(|r| r.fate) != Some(Fate::Kept)
            || ctx.candidates.contains(&index)
        {
            return;
        }
        match parse() {
            Ok(record) => out
                .hits
                .extend(ctx.judge.row_probe_hits(&record, ctx.probe)),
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
            let worker_done_tx = done_tx.clone();
            let spawned = std::thread::Builder::new().spawn_scoped(scope, move || loop {
                let job = match work_rx.lock() {
                    Ok(rx) => rx.recv(),
                    Err(_) => return,
                };
                let Ok((seq, item)) = job else { return };
                if worker_done_tx.send((seq, work(item))).is_err() {
                    return;
                }
            });
            if let Err(e) = spawned {
                drop(work_tx);
                drop(done_tx);
                return Err(unmet(format!(
                    "cannot start {threads} worker threads: {e}; pass a smaller --threads"
                )));
            }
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
    fn root(&self, mut x: usize) -> usize {
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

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

/// DataTrove's MinhashDedupBuckets and MinhashDedupCluster on plain documents: band by band,
/// documents sorted by (band, row) are paired with the document before when their bands are
/// equal, and the pairs are joined in that order. Every row of a cluster but its root is a near
/// duplicate of the root. Returns the cluster count.
fn drop_near_documents(rows: &mut [Row], signatures: &[(usize, [u64; HASHES])]) -> usize {
    let n = signatures.len();
    let mut clusters = Clusters {
        parent: (0..n).collect(),
        size: vec![1; n],
        joined: vec![false; n],
    };
    let mut order: Vec<usize> = (0..n).collect();
    for band in 0..BANDS {
        let key = |j: usize| &signatures[j].1[band * ROWS..(band + 1) * ROWS];
        order.sort_unstable_by(|&x, &y| {
            key(x)
                .cmp(key(y))
                .then(signatures[x].0.cmp(&signatures[y].0))
        });
        for pair in order.windows(2) {
            if key(pair[0]) == key(pair[1]) {
                clusters.union(pair[0], pair[1]);
            }
        }
    }
    mark_clusters(rows, &mut clusters, |j| signatures[j].0)
}

/// Joins every agreeing pair inside one band bucket of prompt/response rows without letting an
/// intervening row with another response hide a match, and without quadratic scans on large
/// buckets.
fn union_row_group(
    group: &[usize],
    signatures: &[(usize, RowSignatures)],
    clusters: &mut Clusters,
    full_matched: bool,
) {
    let first_root = clusters.root(group[0]);
    if group[1..].iter().all(|&j| clusters.root(j) == first_root) {
        return;
    }
    if group.len() <= 32 {
        for (pos, &a) in group.iter().enumerate() {
            for &b in &group[pos + 1..] {
                if clusters.root(a) == clusters.root(b) {
                    continue;
                }
                let ok = if full_matched {
                    bands_agree(&signatures[a].1.response, &signatures[b].1.response)
                        && signatures[a].1.words_agree(&signatures[b].1)
                } else {
                    signatures[a].1.agrees(&signatures[b].1)
                };
                if ok {
                    clusters.union(a, b);
                }
            }
        }
        return;
    }
    let mut sub: Vec<usize> = group.to_vec();
    let mut text_sub: Vec<usize> = Vec::new();
    for rb in 0..BANDS {
        let rkey = |j: usize| &signatures[j].1.response[rb * ROWS..(rb + 1) * ROWS];
        sub.sort_unstable_by(|&x, &y| {
            rkey(x)
                .cmp(rkey(y))
                .then(signatures[x].0.cmp(&signatures[y].0))
        });
        for rgroup in sub.chunk_by(|&x, &y| rkey(x) == rkey(y)) {
            if rgroup.len() < 2 {
                continue;
            }
            let rfirst = clusters.root(rgroup[0]);
            if rgroup[1..].iter().all(|&j| clusters.root(j) == rfirst) {
                continue;
            }
            if rgroup.len() <= 32 {
                for (pos, &a) in rgroup.iter().enumerate() {
                    for &b in &rgroup[pos + 1..] {
                        if clusters.root(a) == clusters.root(b) {
                            continue;
                        }
                        if (full_matched || signatures[a].1.full_text_agrees(&signatures[b].1))
                            && signatures[a].1.words_agree(&signatures[b].1)
                        {
                            clusters.union(a, b);
                        }
                    }
                }
            } else {
                text_sub.clear();
                text_sub.extend_from_slice(rgroup);
                for tb in 0..BANDS {
                    let tkey = |j: usize| &signatures[j].1.full[tb * ROWS..(tb + 1) * ROWS];
                    text_sub.sort_unstable_by(|&x, &y| {
                        tkey(x)
                            .cmp(tkey(y))
                            .then(signatures[x].0.cmp(&signatures[y].0))
                    });
                    for tgroup in text_sub.chunk_by(|&x, &y| tkey(x) == tkey(y)) {
                        for pair in tgroup.windows(2) {
                            if clusters.root(pair[0]) != clusters.root(pair[1])
                                && signatures[pair[0]].1.words_agree(&signatures[pair[1]].1)
                            {
                                clusters.union(pair[0], pair[1]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Near-duplicate clustering for prompt/response rows. First searches band buckets of the
/// boilerplate-filtered signatures (`df < COMMON_SHINGLE_DF`) so rows behind a shared instruction
/// still match on their own text; then searches band buckets of the full signatures for rows that
/// lack a long row-specific shingle span so near-duplicate rows repeated [`COMMON_SHINGLE_DF`] or
/// more times are never hidden. Both passes require response band agreement, full-text band
/// agreement, and at most 1 differing word in 20 across aligned prompts and responses.
fn drop_near_rows(rows: &mut [Row], signatures: &[(usize, RowSignatures)]) -> usize {
    let n = signatures.len();
    if n < 2 {
        return 0;
    }
    let mut clusters = Clusters {
        parent: (0..n).collect(),
        size: vec![1; n],
        joined: vec![false; n],
    };
    let mut filtered_order: Vec<usize> = (0..n)
        .filter(|&j| signatures[j].1.filtered.is_some())
        .collect();
    if filtered_order.len() >= 2 {
        for band in 0..BANDS {
            let key = |j: usize| {
                signatures[j]
                    .1
                    .filtered
                    .as_ref()
                    .map(|f| &f[band * ROWS..(band + 1) * ROWS])
            };
            filtered_order.sort_unstable_by(|&x, &y| {
                key(x)
                    .cmp(&key(y))
                    .then(signatures[x].0.cmp(&signatures[y].0))
            });
            for group in filtered_order.chunk_by(|&x, &y| key(x) == key(y)) {
                if group.len() >= 2 {
                    union_row_group(group, signatures, &mut clusters, false);
                }
            }
        }
    }
    if signatures
        .iter()
        .any(|(_, s)| s.was_filtered && s.use_full_pass)
    {
        let mut full_order: Vec<usize> =
            (0..n).filter(|&j| signatures[j].1.use_full_pass).collect();
        if full_order.len() >= 2 {
            for band in 0..BANDS {
                let key = |j: usize| &signatures[j].1.full[band * ROWS..(band + 1) * ROWS];
                full_order.sort_unstable_by(|&x, &y| {
                    key(x)
                        .cmp(key(y))
                        .then(signatures[x].0.cmp(&signatures[y].0))
                });
                for group in full_order.chunk_by(|&x, &y| key(x) == key(y)) {
                    if group.len() >= 2 {
                        union_row_group(group, signatures, &mut clusters, true);
                    }
                }
            }
        }
    }
    mark_clusters(rows, &mut clusters, |j| signatures[j].0)
}

fn mark_clusters(
    rows: &mut [Row],
    clusters: &mut Clusters,
    row_of: impl Fn(usize) -> usize,
) -> usize {
    let mut count = 0;
    for j in 0..clusters.joined.len() {
        if !clusters.joined[j] {
            continue;
        }
        let root = clusters.find(j);
        if root == j {
            count += 1;
        } else {
            rows[row_of(j)].fate = Fate::Near(row_of(root));
        }
    }
    count
}

/// Gives each kept row its side from `--seed` and its normalised-text hash alone, so adding or
/// removing other rows never moves a row between train and eval (for datasets of 2 or more kept
/// rows). With a single kept row, `--eval-fraction` below 0.5 keeps it in train and 0.5 or above
/// sends it to eval (which the caller refuses so no empty training file is written).
fn split(rows: &mut [Row], fraction: f64, seed: u64) {
    let kept = rows.iter().filter(|r| r.fate == Fate::Kept).count();
    if kept == 1 {
        let side = if fraction >= 0.5 {
            Fate::Eval
        } else {
            Fate::Train
        };
        for row in rows.iter_mut() {
            if row.fate == Fate::Kept {
                row.fate = side;
            }
        }
        return;
    }
    let salt = splitmix64(seed);
    let threshold = if fraction <= 0.0 {
        0u64
    } else {
        // 2^64 is exact in f64; for any fraction in (0.0, 1.0) the product stays below 2^64.
        let scaled = fraction * 18_446_744_073_709_551_616.0_f64;
        if scaled >= 18_446_744_073_709_551_616.0_f64 {
            u64::MAX
        } else {
            scaled as u64
        }
    };
    for row in rows.iter_mut() {
        if row.fate == Fate::Kept {
            let key = splitmix64(row.hash ^ salt);
            row.fate = if key < threshold {
                Fate::Eval
            } else {
                Fate::Train
            };
        }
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

/// The report: the seven counts after `rows_read` add up to `rows_read`.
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

/// Files written under per-run temporary names, placed at their final paths only when all are
/// complete, and rolled back (both staging files and any final path this run already placed) if
/// anything fails before commit finishes.
struct Staged {
    run_id: String,
    pending: Vec<(PathBuf, PathBuf)>,
    committed: Vec<PathBuf>,
}

impl Staged {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = NEXT_STAGED.fetch_add(1, Ordering::Relaxed);
        Self {
            run_id: format!("{}.{nanos}.{seq}", std::process::id()),
            pending: Vec::new(),
            committed: Vec::new(),
        }
    }

    fn create(&mut self, path: &Path) -> Result<BufWriter<File>> {
        let name = path
            .file_name()
            .map_or_else(|| "out".into(), |n| n.to_string_lossy().into_owned());
        let temp = path.with_file_name(format!(".{name}.{}.partial", self.run_id));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)
            .map_err(|e| format!("cannot create {}: {e}", temp.display()))?;
        self.pending.push((temp, path.to_path_buf()));
        Ok(BufWriter::with_capacity(1 << 20, file))
    }

    fn commit(mut self) -> Result<()> {
        while !self.pending.is_empty() {
            let (temp, path) = self.pending.remove(0);
            match fs::hard_link(&temp, &path) {
                Ok(()) => {
                    let _ = fs::remove_file(&temp);
                    self.committed.push(path);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let msg = format!(
                        "{} exists already; give another --out or move it away",
                        path.display()
                    );
                    self.pending.push((temp, path));
                    return Err(unmet(msg));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                    if let Err(re) = fs::rename(&temp, &path) {
                        let msg = format!(
                            "cannot rename {} to {}: {re}",
                            temp.display(),
                            path.display()
                        );
                        self.pending.push((temp, path));
                        return Err(msg.into());
                    }
                    self.committed.push(path);
                }
                Err(e) => {
                    let msg = format!("cannot move {} to {}: {e}", temp.display(), path.display());
                    self.pending.push((temp, path));
                    return Err(msg.into());
                }
            }
        }
        self.committed.clear();
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for (temp, _) in &self.pending {
            // Best effort: the run already failed, and its error is the one to report.
            if fs::remove_file(temp).is_err() {
                log::warn!("could not remove {}", temp.display());
            }
        }
        for path in &self.committed {
            if fs::remove_file(path).is_err() {
                log::warn!("could not remove {}", path.display());
            }
        }
    }
}

fn format_place(place: &Place) -> String {
    if let Some(line) = place.line {
        format!("{}:{line}", place.file)
    } else if let Some(item) = place.item {
        format!("{}:item {item}", place.file)
    } else {
        place.file.clone()
    }
}

fn resolve_path(path: &Path) -> std::io::Result<PathBuf> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    if let Ok(canon) = fs::canonicalize(&abs) {
        return Ok(canon);
    }
    let mut clean = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    let mut tail = Vec::new();
    let mut cur = clean.as_path();
    let base = loop {
        if let Ok(canon) = fs::canonicalize(cur) {
            break canon;
        }
        let Some(name) = cur.file_name() else {
            break cur.to_path_buf();
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            break cur.to_path_buf();
        };
        cur = parent;
    };
    let mut out = base;
    for part in tail.into_iter().rev() {
        out.push(part);
    }
    Ok(out)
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
    if let Ok(out_real) = resolve_path(&args.out) {
        for inp in &args.inputs {
            if inp.is_dir() {
                if let Ok(inp_real) = fs::canonicalize(inp) {
                    if out_real.starts_with(&inp_real) {
                        return Err(unmet(format!(
                            "--out {} is inside input directory {}; choose an output directory outside the input",
                            args.out.display(),
                            inp.display()
                        )));
                    }
                }
            }
        }
    }
    let cpus = std::thread::available_parallelism().map_or(1, usize::from);
    let max_threads = cpus.saturating_mul(4).clamp(64, MAX_THREADS);
    match args.threads {
        Some(0) => Err(unmet("--threads must be at least 1")),
        Some(n) if n > max_threads => Err(unmet(format!(
            "--threads must be between 1 and {max_threads}, not {n}"
        ))),
        Some(n) => Ok(n),
        None => Ok(cpus),
    }
}

fn no_rows_error(report: &Report) -> String {
    let mut msg = format!(
        "no row is left to write: {} read, {} invalid",
        report.rows_read, report.invalid
    );
    if report.exact_duplicates > 0 || report.near_duplicates > 0 {
        msg.push_str(&format!(
            ", {} exact and {} near duplicates",
            report.exact_duplicates, report.near_duplicates
        ));
    }
    if report.too_short > 0 {
        msg.push_str(&format!(", {} too short", report.too_short));
    }
    if report.too_long > 0 {
        msg.push_str(&format!(", {} too long", report.too_long));
    }
    if report.rows_read == 0 {
        if report.files.is_empty() {
            if let Some(first) = report.skipped_files.first() {
                msg.push_str(&format!(
                    "; no readable input file found (first skipped: {}: {})",
                    first.path, first.reason
                ));
            } else {
                msg.push_str("; no .jsonl, .json, .csv or .txt files found");
            }
        } else {
            msg.push_str("; the input files hold no rows");
        }
        return msg;
    }
    if report.invalid > 0 {
        let mut reasons: Vec<(&'static str, usize)> = report
            .invalid_reasons
            .iter()
            .filter(|(_, &n)| n > 0)
            .map(|(&k, &v)| (k, v))
            .collect();
        reasons.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let list: Vec<String> = reasons.iter().map(|(k, v)| format!("{k}: {v}")).collect();
        msg.push_str(" (");
        msg.push_str(&list.join(", "));
        if let Some(first) = report.first_invalid.first() {
            msg.push_str(&format!(
                "; first {} [{}]",
                format_place(&first.place),
                first.reason
            ));
        }
        msg.push(')');
        let top = if report.invalid_reasons.get("not_utf8").copied().unwrap_or(0) > 0
            && report
                .first_invalid
                .first()
                .is_some_and(|f| f.reason == "not_utf8")
        {
            "not_utf8"
        } else {
            reasons.first().map_or("", |(k, _)| *k)
        };
        let hint = match top {
            "not_utf8" => "save the file as UTF-8 (UTF-16 and Latin-1 are not supported)",
            "not_an_object" => "each .jsonl line must be one JSON object (use .json for a JSON array); expected prompt/response, instruction/output, single-exchange messages, or text",
            "long_conversation" => "messages takes one user and one assistant turn (optional system first); chats with more than one exchange are left out",
            "broken_text" => "text holds U+FFFD or a control character other than tab, line feed, carriage return and form feed",
            "empty" => "prompt, response, instruction and document text must not be blank",
            "wrong_columns" => "each CSV row must have the same number of columns as the header",
            _ => "expected prompt/response (optional system), instruction/output (optional input), single-exchange messages (one user and one assistant turn), or text",
        };
        msg.push_str("; ");
        msg.push_str(hint);
    }
    msg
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
    let near_clusters = if candidates.is_empty() {
        0
    } else if kind == Kind::Documents {
        // The band keys only find candidates; their full signatures, computed again from the text,
        // give DataTrove's exact pairs and order.
        let mut signatures = Vec::with_capacity(candidates.len());
        reread(
            threads,
            &files,
            &chunk_rows,
            |i, start, chunk| {
                doc_signature_pass(chunk, start, &candidates, files[i].format, kind, &judge)
            },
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
        drop_near_documents(&mut rows, &signatures)
    } else {
        let mut raw_candidates = Vec::with_capacity(candidates.len());
        let mut shingle_df: HashMap<u64, u32> = HashMap::new();
        let mut unique_scratch: Vec<u64> = Vec::new();
        reread(
            threads,
            &files,
            &chunk_rows,
            |i, start, chunk| {
                row_candidate_pass(chunk, start, &candidates, files[i].format, kind, &judge)
            },
            |i, expected, signed| {
                if let Some(e) = signed.error {
                    return Err(format!("{}: {e}", files[i].path.display()).into());
                }
                if signed.rows != expected {
                    return Err(
                        format!("{} changed while it was read", files[i].path.display()).into(),
                    );
                }
                for (idx, cand) in signed.candidates {
                    unique_scratch.clear();
                    unique_scratch.extend_from_slice(&cand.shingles);
                    unique_scratch.sort_unstable();
                    unique_scratch.dedup();
                    for &s in &unique_scratch {
                        let entry = shingle_df.entry(s).or_insert(0);
                        *entry = entry.saturating_add(1);
                    }
                    raw_candidates.push((idx, cand));
                }
                Ok(())
            },
        )?;
        let kept_total = rows.iter().filter(|r| r.fate == Fate::Kept).count();
        let probe: HashSet<u64> = shingle_df
            .iter()
            .filter(|(_, &n)| (2..COMMON_SHINGLE_DF).contains(&n))
            .map(|(&s, _)| s)
            .collect();
        if !probe.is_empty() && kept_total > candidates.len() {
            let ctx = ProbeCtx {
                rows: &rows,
                candidates: &candidates,
                probe: &probe,
                judge: &judge,
            };
            reread(
                threads,
                &files,
                &chunk_rows,
                |i, start, chunk| row_probe_pass(chunk, start, files[i].format, kind, &ctx),
                |i, expected, probed| {
                    if let Some(e) = probed.error {
                        return Err(format!("{}: {e}", files[i].path.display()).into());
                    }
                    if probed.rows != expected {
                        return Err(format!(
                            "{} changed while it was read",
                            files[i].path.display()
                        )
                        .into());
                    }
                    for s in probed.hits {
                        if let Some(entry) = shingle_df.get_mut(&s) {
                            *entry = entry.saturating_add(1);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        let mut row_sigs = Vec::with_capacity(raw_candidates.len());
        let mut rare: Vec<u64> = Vec::new();
        for (idx, cand) in raw_candidates {
            let mut has_common = false;
            let mut cur_low = 0usize;
            let mut max_low = 0usize;
            for &s in &cand.shingles {
                let df = shingle_df.get(&s).copied().unwrap_or(0);
                if df >= COMMON_SHINGLE_DF {
                    has_common = true;
                }
                if df < LOW_SHINGLE_DF {
                    cur_low += 1;
                    if cur_low > max_low {
                        max_low = cur_low;
                    }
                } else {
                    cur_low = 0;
                }
            }
            let filtered = if has_common {
                rare.clear();
                rare.extend(
                    cand.shingles
                        .iter()
                        .copied()
                        .filter(|s| shingle_df.get(s).copied().unwrap_or(0) < COMMON_SHINGLE_DF),
                );
                rare.sort_unstable();
                rare.dedup();
                judge.permutations.signature_from_shingles(&rare)
            } else {
                Some(cand.full)
            };
            row_sigs.push((
                idx,
                RowSignatures {
                    full: cand.full,
                    filtered,
                    response: cand.response,
                    prompt_words: cand.prompt_words,
                    response_words: cand.response_words,
                    was_filtered: has_common,
                    use_full_pass: max_low <= FULL_PASS_MAX_LOW_DF_RUN,
                },
            ));
        }
        drop_near_rows(&mut rows, &row_sigs)
    };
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
        return Err(unmet(no_rows_error(&report)));
    }
    if report.written_train == 0 {
        return Err(unmet(format!(
            "no row is left for training: all {} kept row{} went to eval with --eval-fraction {}; lower --eval-fraction (or use 0) or add more rows",
            report.written_eval,
            if report.written_eval == 1 { "" } else { "s" },
            args.eval_fraction
        )));
    }

    // Second pass: the kept rows, read again and written in their input order.
    let mut staged = Staged::new();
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
    if report.rows_read > 0 && report.near_duplicates * 5 > report.rows_read {
        let pct = 100.0 * report.near_duplicates as f64 / report.rows_read as f64;
        if let Some((dup, kept)) = rows.iter().find_map(|r| match r.fate {
            Fate::Near(k) => Some((place(&files, r), place(&files, &rows[k]))),
            _ => None,
        }) {
            eprintln!(
                "WARNING: dropped {} of {} rows ({pct:.1}%) as near duplicates; example pair: {} matched {} (see {})",
                report.near_duplicates,
                report.rows_read,
                format_place(&dup),
                format_place(&kept),
                report.out.dropped.display(),
            );
        }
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

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn staged_cleans_up_committed_and_pending_files_on_later_commit_failure() {
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-staged-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        let first = dir.join("train.jsonl");
        let second = dir.join("eval.jsonl");
        let third = dir.join("report.json");
        // Block the second destination with a directory so placing it fails after the first succeeds.
        fs::create_dir(&second).expect("create blocking dir");

        let mut staged = Staged::new();
        staged
            .create(&first)
            .expect("stage first")
            .write_all(b"first\n")
            .expect("write first");
        staged
            .create(&second)
            .expect("stage second")
            .write_all(b"second\n")
            .expect("write second");
        staged
            .create(&third)
            .expect("stage third")
            .write_all(b"third\n")
            .expect("write third");
        assert!(staged.commit().is_err());

        // Nothing from the failed run remains: neither train.jsonl nor any .partial file.
        let left: Vec<String> = fs::read_dir(&dir)
            .expect("list dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(left, ["eval.jsonl"]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_depends_only_on_the_row_hash() {
        let make = |hashes: &[u64]| -> Vec<Row> {
            hashes
                .iter()
                .enumerate()
                .map(|(i, &hash)| Row {
                    file: 0,
                    line: i as u64 + 1,
                    hash,
                    fate: Fate::Kept,
                })
                .collect()
        };
        let all_hashes: Vec<u64> = (1u64..=1000).map(splitmix64).collect();
        let mut full = make(&all_hashes);
        split(&mut full, 0.1, 42);
        let mut subset = make(&all_hashes[100..900]);
        split(&mut subset, 0.1, 42);
        for (a, b) in full[100..900].iter().zip(&subset) {
            assert_eq!(a.fate, b.fate);
        }
    }

    #[test]
    fn bounded_edit_distance_matches_exact_levenshtein() {
        fn exact(a: &[u64], b: &[u64]) -> usize {
            let mut prev: Vec<usize> = (0..=b.len()).collect();
            let mut curr = vec![0; b.len() + 1];
            for (i, &x) in a.iter().enumerate() {
                curr[0] = i + 1;
                for (j, &y) in b.iter().enumerate() {
                    let sub = prev[j] + usize::from(x != y);
                    curr[j + 1] = sub.min(prev[j + 1] + 1).min(curr[j] + 1);
                }
                std::mem::swap(&mut prev, &mut curr);
            }
            prev[b.len()]
        }
        let mut state = 13u64;
        let mut next = || {
            state = splitmix64(state);
            state
        };
        for _ in 0..300 {
            let la = (next() % 20) as usize;
            let lb = (next() % 20) as usize;
            let a: Vec<u64> = (0..la).map(|_| next() % 5).collect();
            let b: Vec<u64> = (0..lb).map(|_| next() % 5).collect();
            let d = exact(&a, &b);
            for k in 0..=8 {
                let want = (d <= k).then_some(d);
                assert_eq!(
                    bounded_edit_distance(&a, &b, k),
                    want,
                    "a={a:?} b={b:?} k={k}"
                );
            }
        }
        // Multiset lower-bound fast path on long sequences (>128 words, k > 32).
        let long_a: Vec<u64> = (0..200).collect();
        let mut long_b = long_a.clone();
        for slot in &mut long_b[10..55] {
            *slot += 10_000;
        }
        assert_eq!(bounded_edit_distance(&long_a, &long_b, 40), None);
        assert_eq!(bounded_edit_distance(&long_a, &long_b, 45), Some(45));
    }

    #[test]
    fn ordered_exchange_shingles_matches_deduped_exchange_shingles() {
        let pw = ["alpha", "beta", "gamma", "alpha", "beta", "gamma", "delta"];
        let rw = ["one", "two", "three", "four", "five", "six"];
        let mut ordered = ordered_exchange_shingles(&pw, &rw);
        assert_eq!(
            ordered.len(),
            pw.len() + 1 + rw.len() - minhash::SHINGLE + 1
        );
        ordered.sort_unstable();
        ordered.dedup();
        assert_eq!(ordered, minhash::exchange_shingles(&pw, &rw));
    }
}
