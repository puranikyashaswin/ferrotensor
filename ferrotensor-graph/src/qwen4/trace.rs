//! The runtime trace of a Qwen4 run: fixed-size binary records in a ring
//! that is allocated once and flushed to a file by a writer thread.
//!
//! The model pushes one token record per step: wall time, expert hits and
//! misses, bytes and latency of the reads from the source, the time spent
//! waiting for the GPU, and the expert ids of every layer. A tap that wants
//! more (per-layer GPU time, hidden-state checksums) pushes layer records.
//! The writer thread takes a system sample (resident memory, page-ins, swap,
//! memory pressure) at the start, at a fixed interval and at the end, so
//! the slow reads of those numbers stay off the token path.
//!
//! The push path takes one lock, writes into a slot of the preallocated
//! ring and returns: it builds no `Vec`, `String` or `Box`. A full ring drops
//! the record and counts it.
//!
//! File layout, all numbers little-endian: the 8 bytes `FTRACE01`, a `u32`
//! with the length of the header, the header (a JSON object that the caller
//! built: commit, pack hash, model, config) and then records of
//! [`Layout::record_bytes`] bytes each, zero padded. Byte 0 of a record is its
//! kind: 1 token, 2 layer, 3 system sample.

use std::io::{self, Write};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// First bytes of a trace file.
pub const MAGIC: &[u8; 8] = b"FTRACE01";

/// A token record.
pub const KIND_TOKEN: u8 = 1;
/// A layer record.
pub const KIND_LAYER: u8 = 2;
/// A system sample.
pub const KIND_SAMPLE: u8 = 3;

/// Value of a counter the run has no way to count (there is no prefetch and
/// no draft model yet).
pub const NOT_RECORDED: u32 = u32::MAX;

/// Bytes of a token record before its expert ids.
const TOKEN_FIXED: usize = 80;

/// Records the writer thread takes out of the ring in one go.
const DRAIN_MAX: usize = 256;

/// Longest the writer sleeps before it looks at the ring again.
const WRITER_TICK: Duration = Duration::from_millis(100);

/// Size and shape of the records of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Layers of the model; a token record holds `layers * top_k` ids.
    pub layers: usize,
    /// Experts picked per layer.
    pub top_k: usize,
    /// Bytes of one expert id: 1 up to 256 experts per layer, else 2.
    pub id_width: usize,
    /// Bytes of every record.
    pub record_bytes: usize,
}

impl Layout {
    /// The layout for a model with `layers` layers of `experts` experts, of
    /// which `top_k` are picked.
    #[must_use]
    pub fn new(layers: usize, top_k: usize, experts: usize) -> Self {
        let id_width = if experts <= 256 { 1 } else { 2 };
        Self {
            layers,
            top_k,
            id_width,
            record_bytes: (TOKEN_FIXED + layers * top_k * id_width).next_multiple_of(8),
        }
    }
}

/// What the model did for one token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenEvent<'a> {
    /// Position of the token in the sequence.
    pub pos: u32,
    /// The token that ran.
    pub token: u32,
    /// Expert picks served from a slot.
    pub hits: u32,
    /// Expert picks that loaded their expert.
    pub misses: u32,
    /// Prefetches issued and used; `None` when the run has no prefetch.
    pub prefetch: Option<(u32, u32)>,
    /// Draft tokens proposed and accepted; `None` without a draft model.
    pub draft: Option<(u32, u32)>,
    /// Reads from the source.
    pub ssd_reads: u32,
    /// Bytes those reads returned.
    pub ssd_bytes: u64,
    /// Longest single read, in nanoseconds.
    pub ssd_max_ns: u32,
    /// Wall time of the whole step, in nanoseconds.
    pub wall_ns: u64,
    /// Time the step waited for the reads, in nanoseconds (the time inside
    /// each read when they run one at a time).
    pub ssd_ns: u64,
    /// Time the host waited for the GPU, in nanoseconds.
    pub gpu_wait_ns: u64,
    /// The experts picked, layer by layer, `top_k` each.
    pub experts: &'a [u16],
}

/// What a tap saw after one layer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerEvent {
    /// Position of the token in the sequence.
    pub pos: u32,
    /// The layer.
    pub layer: u16,
    /// GPU time of the layer's kernels, in nanoseconds.
    pub gpu_ns: u64,
    /// FNV-1a hash of the bits of the hidden state (all streams).
    pub checksum: u64,
    /// Euclidean norm of the hidden state.
    pub l2: f32,
    /// Largest absolute value of the hidden state.
    pub max_abs: f32,
    /// Dispatches of the layer that ran untimed, so its GPU time is a lower
    /// bound.
    pub untimed: u32,
}

/// Memory of the process and the machine at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SystemSample {
    /// Nanoseconds since the trace started (the writer sets it).
    pub t_ns: u64,
    /// Resident memory of the process, in bytes.
    pub rss_bytes: u64,
    /// Pages brought in from disk: major faults of the process on Linux,
    /// the system counter of `vm_stat` on macOS.
    pub page_ins: u64,
    /// Swap in use, in bytes.
    pub swap_used: u64,
    /// Memory a program can take without swapping, in bytes.
    pub available: u64,
    /// 0 normal, 1 warning, 2 critical, 255 unknown.
    pub pressure: u8,
}

/// A record read back from a trace file.
#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    /// A token record, with the ids of its experts.
    Token(TokenEvent<'static>, Vec<u16>),
    /// A layer record.
    Layer(LayerEvent),
    /// A system sample.
    Sample(SystemSample),
}

fn put_u16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn put_u32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put_u64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn put_f32(b: &mut [u8], at: usize, v: f32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn get_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn get_u64(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}
fn get_f32(b: &[u8], at: usize) -> f32 {
    f32::from_bits(get_u32(b, at))
}

impl TokenEvent<'_> {
    /// Writes the record into `slot` (`layout.record_bytes` long, zeroed).
    fn encode(&self, layout: &Layout, slot: &mut [u8]) {
        slot[0] = KIND_TOKEN;
        put_u32(slot, 4, self.pos);
        put_u32(slot, 8, self.token);
        put_u32(slot, 12, self.hits);
        put_u32(slot, 16, self.misses);
        let (pi, pu) = self.prefetch.unwrap_or((NOT_RECORDED, NOT_RECORDED));
        put_u32(slot, 20, pi);
        put_u32(slot, 24, pu);
        let (dp, da) = self.draft.unwrap_or((NOT_RECORDED, NOT_RECORDED));
        put_u32(slot, 28, dp);
        put_u32(slot, 32, da);
        put_u32(slot, 36, self.ssd_reads);
        put_u64(slot, 40, self.ssd_bytes);
        put_u64(slot, 48, self.wall_ns);
        put_u64(slot, 56, self.ssd_ns);
        put_u64(slot, 64, self.gpu_wait_ns);
        put_u32(slot, 72, self.ssd_max_ns);
        let ids = layout.layers * layout.top_k;
        for (i, &id) in self.experts.iter().take(ids).enumerate() {
            if layout.id_width == 1 {
                // The layout gives one byte only up to 256 experts.
                slot[TOKEN_FIXED + i] = u8::try_from(id).unwrap_or(u8::MAX);
            } else {
                put_u16(slot, TOKEN_FIXED + 2 * i, id);
            }
        }
    }
}

impl LayerEvent {
    fn encode(&self, slot: &mut [u8]) {
        slot[0] = KIND_LAYER;
        put_u16(slot, 2, self.layer);
        put_u32(slot, 4, self.pos);
        put_u64(slot, 8, self.gpu_ns);
        put_u64(slot, 16, self.checksum);
        put_f32(slot, 24, self.l2);
        put_f32(slot, 28, self.max_abs);
        put_u32(slot, 32, self.untimed);
    }
}

fn encode_sample(s: &SystemSample, slot: &mut [u8]) {
    slot[0] = KIND_SAMPLE;
    slot[1] = s.pressure;
    put_u64(slot, 8, s.t_ns);
    put_u64(slot, 16, s.rss_bytes);
    put_u64(slot, 24, s.page_ins);
    put_u64(slot, 32, s.swap_used);
    put_u64(slot, 40, s.available);
}

impl Record {
    /// Reads one record of `layout` from `bytes`; `None` for an unknown kind
    /// or a short slice.
    #[must_use]
    pub fn decode(layout: &Layout, bytes: &[u8]) -> Option<Self> {
        if bytes.len() < layout.record_bytes {
            return None;
        }
        match bytes[0] {
            KIND_TOKEN => {
                let opt = |a, b| (a != NOT_RECORDED).then_some((a, b));
                let ids = layout.layers * layout.top_k;
                let experts: Vec<u16> = (0..ids)
                    .map(|i| {
                        if layout.id_width == 1 {
                            u16::from(bytes[TOKEN_FIXED + i])
                        } else {
                            get_u16(bytes, TOKEN_FIXED + 2 * i)
                        }
                    })
                    .collect();
                Some(Self::Token(
                    TokenEvent {
                        pos: get_u32(bytes, 4),
                        token: get_u32(bytes, 8),
                        hits: get_u32(bytes, 12),
                        misses: get_u32(bytes, 16),
                        prefetch: opt(get_u32(bytes, 20), get_u32(bytes, 24)),
                        draft: opt(get_u32(bytes, 28), get_u32(bytes, 32)),
                        ssd_reads: get_u32(bytes, 36),
                        ssd_bytes: get_u64(bytes, 40),
                        wall_ns: get_u64(bytes, 48),
                        ssd_ns: get_u64(bytes, 56),
                        gpu_wait_ns: get_u64(bytes, 64),
                        ssd_max_ns: get_u32(bytes, 72),
                        experts: &[],
                    },
                    experts,
                ))
            }
            KIND_LAYER => Some(Self::Layer(LayerEvent {
                layer: get_u16(bytes, 2),
                pos: get_u32(bytes, 4),
                gpu_ns: get_u64(bytes, 8),
                checksum: get_u64(bytes, 16),
                l2: get_f32(bytes, 24),
                max_abs: get_f32(bytes, 28),
                untimed: get_u32(bytes, 32),
            })),
            KIND_SAMPLE => Some(Self::Sample(SystemSample {
                pressure: bytes[1],
                t_ns: get_u64(bytes, 8),
                rss_bytes: get_u64(bytes, 16),
                page_ins: get_u64(bytes, 24),
                swap_used: get_u64(bytes, 32),
                available: get_u64(bytes, 40),
            })),
            _ => None,
        }
    }
}

/// Splits the bytes of a trace file into its header text and its records.
///
/// # Errors
/// A message when the magic, the header or a record is cut short, or the
/// header is not UTF-8.
pub fn read_trace(bytes: &[u8], layout: &Layout) -> Result<(String, Vec<Record>), String> {
    if bytes.len() < 12 || &bytes[..8] != MAGIC {
        return Err("not a trace file".to_string());
    }
    let header_len = get_u32(bytes, 8) as usize;
    let body = bytes
        .get(12 + header_len..)
        .ok_or_else(|| "the header is cut short".to_string())?;
    let header = String::from_utf8(bytes[12..12 + header_len].to_vec())
        .map_err(|e| format!("header: {e}"))?;
    if !body.len().is_multiple_of(layout.record_bytes) {
        return Err(format!(
            "{} bytes of records is not a multiple of {}",
            body.len(),
            layout.record_bytes
        ));
    }
    let records = body
        .chunks_exact(layout.record_bytes)
        .map(|c| Record::decode(layout, c).ok_or_else(|| format!("unknown record kind {}", c[0])))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((header, records))
}

/// Sums over every token the trace saw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Tokens.
    pub tokens: u64,
    /// Expert picks served from a slot.
    pub hits: u64,
    /// Expert picks that loaded their expert.
    pub misses: u64,
    /// Tokens that recorded prefetch counts.
    pub prefetch_tokens: u64,
    /// Experts read ahead of the layer that needed them.
    pub prefetch_issued: u64,
    /// Those the layer then took.
    pub prefetch_used: u64,
    /// Reads from the source.
    pub ssd_reads: u64,
    /// Bytes read.
    pub ssd_bytes: u64,
    /// Time the step waited for the reads, in nanoseconds (the time inside
    /// each read when they run one at a time).
    pub ssd_ns: u64,
    /// Longest single read, in nanoseconds.
    pub ssd_max_ns: u32,
    /// Wall time of the steps, in nanoseconds.
    pub wall_ns: u64,
    /// Time waiting for the GPU, in nanoseconds.
    pub gpu_wait_ns: u64,
    /// Records the ring took.
    pub records: u64,
    /// Records the ring dropped because it was full.
    pub dropped: u64,
}

/// What the system samples showed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleStats {
    /// Samples taken.
    pub count: u64,
    /// The first sample.
    pub first: Option<SystemSample>,
    /// The latest sample.
    pub last: Option<SystemSample>,
    /// Largest resident memory of any sample, in bytes.
    pub peak_rss: u64,
}

/// Where a token's milliseconds went.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenSplit {
    /// Mean wall time per token.
    pub total_ms: f64,
    /// Mean time the host waited for the GPU.
    pub gpu_wait_ms: f64,
    /// Mean time in reads from the source.
    pub ssd_wait_ms: f64,
    /// The rest: encoding, uploads, host work.
    pub other_ms: f64,
}

/// The totals and samples of a trace so far or at its end.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceSummary {
    /// Sums over the tokens.
    pub totals: Totals,
    /// The system samples.
    pub samples: SampleStats,
}

impl TraceSummary {
    /// Hits over hits plus misses; `None` before any pick.
    #[must_use]
    pub fn hit_rate(&self) -> Option<f64> {
        let picks = self.totals.hits + self.totals.misses;
        (picks > 0).then_some(self.totals.hits as f64 / picks as f64)
    }

    /// Megabytes (10^6 bytes) read from the source per token.
    #[must_use]
    pub fn mb_read_per_token(&self) -> Option<f64> {
        (self.totals.tokens > 0)
            .then_some(self.totals.ssd_bytes as f64 / 1e6 / self.totals.tokens as f64)
    }

    /// Milliseconds per token, split into GPU wait, source reads and the rest.
    #[must_use]
    pub fn split(&self) -> Option<TokenSplit> {
        let t = &self.totals;
        if t.tokens == 0 {
            return None;
        }
        let per = |ns: u64| ns as f64 / 1e6 / t.tokens as f64;
        let (total, gpu, ssd) = (per(t.wall_ns), per(t.gpu_wait_ns), per(t.ssd_ns));
        Some(TokenSplit {
            total_ms: total,
            gpu_wait_ms: gpu,
            ssd_wait_ms: ssd,
            other_ms: (total - gpu - ssd).max(0.0),
        })
    }
}

/// The ring: `capacity` slots of `record` bytes, a head that only the
/// producers move and a tail that only the writer moves.
struct Ring {
    buf: Vec<u8>,
    record: usize,
    capacity: usize,
    head: u64,
    tail: u64,
    closed: bool,
    totals: Totals,
    samples: SampleStats,
}

impl Ring {
    fn new(record: usize, capacity: usize) -> Self {
        Self {
            buf: vec![0; record * capacity],
            record,
            capacity,
            head: 0,
            tail: 0,
            closed: false,
            totals: Totals::default(),
            samples: SampleStats::default(),
        }
    }

    fn len(&self) -> usize {
        (self.head - self.tail) as usize
    }

    /// Hands a zeroed slot to `fill`, or drops the record when the ring is
    /// full. Returns whether the ring is at least half full.
    fn push(&mut self, fill: impl FnOnce(&mut [u8])) -> bool {
        if self.len() == self.capacity {
            self.totals.dropped += 1;
            return true;
        }
        let at = (self.head % self.capacity as u64) as usize * self.record;
        let slot = &mut self.buf[at..at + self.record];
        slot.fill(0);
        fill(slot);
        self.head += 1;
        self.totals.records += 1;
        self.len() * 2 >= self.capacity
    }

    /// Copies up to `max` records, oldest first, into `out` and removes them;
    /// returns how many.
    fn drain_into(&mut self, out: &mut [u8], max: usize) -> usize {
        let n = self.len().min(max).min(out.len() / self.record);
        for i in 0..n {
            let at = ((self.tail + i as u64) % self.capacity as u64) as usize * self.record;
            out[i * self.record..(i + 1) * self.record]
                .copy_from_slice(&self.buf[at..at + self.record]);
        }
        self.tail += n as u64;
        n
    }
}

struct Shared {
    ring: Mutex<Ring>,
    wake: Condvar,
}

fn lock(shared: &Shared) -> MutexGuard<'_, Ring> {
    shared.ring.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Reads the memory numbers of the process and the machine; `None` when the
/// machine does not say.
pub type Sampler = Box<dyn FnMut() -> Option<SystemSample> + Send>;

/// What a trace needs to start.
pub struct TraceConfig {
    /// The header object, as JSON text.
    pub header_json: String,
    /// Shape of the records.
    pub layout: Layout,
    /// Slots of the ring.
    pub ring_records: usize,
    /// Time between system samples.
    pub sample_every: Duration,
}

/// A running trace.
pub struct Trace {
    shared: Arc<Shared>,
    layout: Layout,
    writer: Mutex<Option<JoinHandle<io::Result<()>>>>,
}

impl Trace {
    /// Writes the header to `sink` and starts the writer thread.
    ///
    /// # Errors
    /// The error of the write of the header, or of starting the thread.
    pub fn start(
        config: TraceConfig,
        mut sink: Box<dyn Write + Send>,
        mut sampler: Sampler,
    ) -> io::Result<Self> {
        let TraceConfig {
            header_json,
            layout,
            ring_records,
            sample_every,
        } = config;
        let header = header_json.as_bytes();
        let header_len = u32::try_from(header.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "header too long"))?;
        sink.write_all(MAGIC)?;
        sink.write_all(&header_len.to_le_bytes())?;
        sink.write_all(header)?;
        let shared = Arc::new(Shared {
            ring: Mutex::new(Ring::new(layout.record_bytes, ring_records.max(2))),
            wake: Condvar::new(),
        });
        let writer_shared = shared.clone();
        let record = layout.record_bytes;
        let handle = std::thread::Builder::new()
            .name("ferrotensor-trace".to_string())
            .spawn(move || {
                let started = Instant::now();
                let mut chunk = vec![0u8; record * DRAIN_MAX];
                let mut next_sample = started;
                let mut sample_slot = vec![0u8; record];
                loop {
                    let (n, closed) = {
                        let mut ring = lock(&writer_shared);
                        while ring.len() == 0 && !ring.closed && Instant::now() < next_sample {
                            let wait = next_sample
                                .saturating_duration_since(Instant::now())
                                .min(WRITER_TICK);
                            ring = writer_shared
                                .wake
                                .wait_timeout(ring, wait)
                                .unwrap_or_else(PoisonError::into_inner)
                                .0;
                        }
                        let n = ring.drain_into(&mut chunk, DRAIN_MAX);
                        (n, ring.closed)
                    };
                    sink.write_all(&chunk[..n * record])?;
                    let finishing = closed && n == 0;
                    if finishing || Instant::now() >= next_sample {
                        if let Some(mut s) = sampler() {
                            s.t_ns =
                                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                            sample_slot.fill(0);
                            encode_sample(&s, &mut sample_slot);
                            sink.write_all(&sample_slot)?;
                            let mut ring = lock(&writer_shared);
                            let stats = &mut ring.samples;
                            stats.count += 1;
                            stats.first.get_or_insert(s);
                            stats.last = Some(s);
                            stats.peak_rss = stats.peak_rss.max(s.rss_bytes);
                        }
                        next_sample = Instant::now() + sample_every;
                    }
                    if finishing {
                        break;
                    }
                }
                sink.flush()
            })?;
        Ok(Self {
            shared,
            layout,
            writer: Mutex::new(Some(handle)),
        })
    }

    /// The layout of the records.
    #[must_use]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    fn push(&self, fill: impl FnOnce(&mut [u8])) {
        let half_full = lock(&self.shared).push(fill);
        if half_full {
            self.shared.wake.notify_one();
        }
    }

    /// Records one token and adds it to the totals.
    pub fn token(&self, event: &TokenEvent<'_>) {
        let layout = self.layout;
        let half_full = {
            let mut ring = lock(&self.shared);
            let t = &mut ring.totals;
            t.tokens += 1;
            t.hits += u64::from(event.hits);
            t.misses += u64::from(event.misses);
            if let Some((issued, used)) = event.prefetch {
                t.prefetch_tokens += 1;
                t.prefetch_issued += u64::from(issued);
                t.prefetch_used += u64::from(used);
            }
            t.ssd_reads += u64::from(event.ssd_reads);
            t.ssd_bytes += event.ssd_bytes;
            t.ssd_ns += event.ssd_ns;
            t.ssd_max_ns = t.ssd_max_ns.max(event.ssd_max_ns);
            t.wall_ns += event.wall_ns;
            t.gpu_wait_ns += event.gpu_wait_ns;
            ring.push(|slot| event.encode(&layout, slot))
        };
        if half_full {
            self.shared.wake.notify_one();
        }
    }

    /// Records one layer of one token.
    pub fn layer(&self, event: &LayerEvent) {
        self.push(|slot| event.encode(slot));
    }

    /// The totals and samples so far.
    #[must_use]
    pub fn summary(&self) -> TraceSummary {
        let ring = lock(&self.shared);
        TraceSummary {
            totals: ring.totals,
            samples: ring.samples,
        }
    }

    /// Stops the writer after it has written every record and a last
    /// sample, and returns the summary.
    ///
    /// # Errors
    /// The error of a write, or of a writer thread that panicked.
    pub fn finish(&self) -> io::Result<TraceSummary> {
        lock(&self.shared).closed = true;
        self.shared.wake.notify_all();
        let handle = self
            .writer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            handle
                .join()
                .map_err(|_| io::Error::other("the trace writer thread panicked"))??;
        }
        Ok(self.summary())
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        if let Err(e) = self.finish() {
            log::warn!("trace: {e}");
        }
    }
}

/// FNV-1a 64 of `bytes`, continuing from `hash` (start with
/// [`FNV_OFFSET`]).
#[must_use]
pub fn fnv1a(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Start value of [`fnv1a`].
pub const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Checksum, Euclidean norm and largest absolute value of `values`; the
/// checksum is the FNV-1a hash of their little-endian bits.
#[must_use]
pub fn tensor_stats(values: &[f32]) -> (u64, f32, f32) {
    let mut hash = FNV_OFFSET;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for &v in values {
        hash = fnv1a(hash, &v.to_le_bytes());
        sum_sq += f64::from(v) * f64::from(v);
        max_abs = max_abs.max(v.abs());
    }
    (hash, sum_sq.sqrt() as f32, max_abs)
}

/// The resident bytes of `ps -o rss=` output (kilobytes).
#[must_use]
pub fn parse_ps_rss(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok().map(|kb| kb * 1024)
}

/// The resident bytes in the `Rss:` line of `/proc/self/smaps_rollup`.
#[must_use]
pub fn parse_smaps_rss(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("Rss:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// The major faults of `/proc/self/stat` (field 12; the name in the second
/// field may hold spaces, so the fields are counted after its closing
/// parenthesis).
#[must_use]
pub fn parse_stat_major_faults(text: &str) -> Option<u64> {
    let rest = &text[text.rfind(')')? + 1..];
    // After the name come the state (field 3), then fields 4 and on.
    rest.split_whitespace().nth(9)?.parse().ok()
}

/// The `Pageins:` count of `vm_stat` output, in pages.
#[must_use]
pub fn parse_vm_stat_pageins(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("Pageins:"))?;
    line.split(':')
        .nth(1)?
        .trim()
        .trim_end_matches('.')
        .parse()
        .ok()
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Resident bytes and page-in count of this process (or machine, see
/// [`SystemSample::page_ins`]).
fn process_memory() -> (u64, u64) {
    if cfg!(target_os = "linux") {
        let rss = std::fs::read_to_string("/proc/self/smaps_rollup")
            .ok()
            .and_then(|t| parse_smaps_rss(&t))
            .unwrap_or(0);
        let faults = std::fs::read_to_string("/proc/self/stat")
            .ok()
            .and_then(|t| parse_stat_major_faults(&t))
            .unwrap_or(0);
        (rss, faults)
    } else {
        let pid = std::process::id().to_string();
        let rss = command_output("ps", &["-o", "rss=", "-p", &pid])
            .and_then(|t| parse_ps_rss(&t))
            .unwrap_or(0);
        let pageins = command_output("vm_stat", &[])
            .and_then(|t| parse_vm_stat_pageins(&t))
            .unwrap_or(0);
        (rss, pageins)
    }
}

/// The sampler of the real machine: resident memory and page-ins of
/// [`process_memory`], swap, free memory and pressure of
/// [`ferrotensor_loader::admission::probe`].
pub fn system_sampler() -> Sampler {
    use ferrotensor_loader::admission::{probe, Pressure};
    Box::new(|| {
        let machine = probe(None)?;
        let (rss_bytes, page_ins) = process_memory();
        Some(SystemSample {
            t_ns: 0,
            rss_bytes,
            page_ins,
            swap_used: machine.swap_used,
            available: machine.available_ram,
            pressure: match machine.pressure {
                Pressure::Normal => 0,
                Pressure::Warn => 1,
                Pressure::Critical => 2,
            },
        })
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// A sink that keeps its bytes where the test can read them.
    #[derive(Clone, Default)]
    struct Mem(Arc<Mutex<Vec<u8>>>);

    impl Write for Mem {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn fake_sampler() -> Sampler {
        let mut n = 0u64;
        Box::new(move || {
            n += 1;
            Some(SystemSample {
                t_ns: 0,
                rss_bytes: 1000 * n,
                page_ins: 7 * n,
                swap_used: 5_000,
                available: 9_000,
                pressure: 1,
            })
        })
    }

    fn run(layout: Layout, events: &[TokenEvent<'_>]) -> (Vec<u8>, TraceSummary) {
        let mem = Mem::default();
        let trace = Trace::start(
            TraceConfig {
                header_json: r#"{"commit":"abc"}"#.to_string(),
                layout,
                ring_records: 8,
                sample_every: Duration::from_secs(3600),
            },
            Box::new(mem.clone()),
            fake_sampler(),
        )
        .unwrap();
        for e in events {
            trace.token(e);
        }
        let summary = trace.finish().unwrap();
        let bytes = mem.0.lock().unwrap().clone();
        (bytes, summary)
    }

    #[test]
    fn layout_gives_320_bytes_of_ids_for_40_layers_of_8_picks() {
        let l = Layout::new(40, 8, 256);
        assert_eq!((l.id_width, l.record_bytes), (1, 400));
        assert_eq!(l.record_bytes - TOKEN_FIXED, 320);
        assert_eq!(Layout::new(2, 2, 257).id_width, 2);
    }

    #[test]
    fn totals_and_records_match_what_was_pushed() {
        let layout = Layout::new(2, 2, 8);
        let events = [
            TokenEvent {
                pos: 0,
                token: 11,
                hits: 0,
                misses: 4,
                ssd_reads: 4,
                ssd_bytes: 4 * 4608,
                ssd_max_ns: 300_000,
                wall_ns: 10_000_000,
                ssd_ns: 1_000_000,
                gpu_wait_ns: 6_000_000,
                experts: &[1, 2, 3, 4],
                ..TokenEvent::default()
            },
            TokenEvent {
                pos: 1,
                token: 12,
                hits: 3,
                misses: 1,
                ssd_reads: 1,
                ssd_bytes: 4608,
                ssd_max_ns: 450_000,
                wall_ns: 6_000_000,
                ssd_ns: 500_000,
                gpu_wait_ns: 3_000_000,
                prefetch: Some((2, 1)),
                draft: Some((4, 3)),
                experts: &[1, 2, 3, 7],
            },
        ];
        let (bytes, summary) = run(layout, &events);
        // Hand-computed: 3 hits and 5 misses over 8 picks; 5 reads of 4,608
        // bytes over 2 tokens; 16 ms of wall time, 9 ms waiting for the GPU,
        // 1.5 ms reading.
        let t = summary.totals;
        assert_eq!((t.tokens, t.hits, t.misses), (2, 3, 5));
        assert_eq!(
            (t.ssd_reads, t.ssd_bytes, t.ssd_max_ns),
            (5, 23_040, 450_000)
        );
        assert_eq!(
            (t.wall_ns, t.gpu_wait_ns, t.ssd_ns),
            (16_000_000, 9_000_000, 1_500_000)
        );
        assert_eq!((t.records, t.dropped), (2, 0));
        assert_eq!(summary.hit_rate(), Some(0.375));
        assert_eq!(summary.mb_read_per_token(), Some(0.01152));
        let split = summary.split().unwrap();
        assert_eq!(split.total_ms, 8.0);
        assert_eq!(split.gpu_wait_ms, 4.5);
        assert_eq!(split.ssd_wait_ms, 0.75);
        assert_eq!(split.other_ms, 2.75);

        let (header, records) = read_trace(&bytes, &layout).unwrap();
        assert_eq!(header, r#"{"commit":"abc"}"#);
        // Two tokens, then the sample the writer takes when it closes (the
        // first one at the start comes before them; the interval is an hour).
        let kinds: Vec<u8> = records
            .iter()
            .map(|r| match r {
                Record::Token(..) => KIND_TOKEN,
                Record::Layer(_) => KIND_LAYER,
                Record::Sample(_) => KIND_SAMPLE,
            })
            .collect();
        assert_eq!(kinds.iter().filter(|k| **k == KIND_TOKEN).count(), 2);
        let tokens: Vec<_> = records
            .iter()
            .filter_map(|r| match r {
                Record::Token(e, ids) => Some((*e, ids.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(tokens[0].0.pos, 0);
        assert_eq!(tokens[0].0.token, 11);
        assert_eq!(tokens[0].0.prefetch, None);
        assert_eq!(tokens[0].0.draft, None);
        assert_eq!(tokens[0].1, vec![1, 2, 3, 4]);
        assert_eq!(tokens[1].0.prefetch, Some((2, 1)));
        assert_eq!(tokens[1].0.draft, Some((4, 3)));
        assert_eq!(tokens[1].0.wall_ns, 6_000_000);
        assert_eq!(tokens[1].1, vec![1, 2, 3, 7]);
        // Samples: one at the start and one at the close.
        let samples: Vec<_> = records
            .iter()
            .filter_map(|r| match r {
                Record::Sample(s) => Some(*s),
                _ => None,
            })
            .collect();
        assert_eq!(samples.len(), 2);
        assert_eq!((samples[0].rss_bytes, samples[1].rss_bytes), (1000, 2000));
        assert_eq!(samples[1].page_ins, 14);
        assert_eq!(summary.samples.count, 2);
        assert_eq!(summary.samples.peak_rss, 2000);
        assert_eq!(summary.samples.last.unwrap().swap_used, 5_000);
        assert_eq!(summary.samples.last.unwrap().pressure, 1);
    }

    #[test]
    fn layer_records_round_trip() {
        let layout = Layout::new(1, 1, 4);
        let mem = Mem::default();
        let trace = Trace::start(
            TraceConfig {
                header_json: "{}".to_string(),
                layout,
                ring_records: 4,
                sample_every: Duration::from_secs(3600),
            },
            Box::new(mem.clone()),
            Box::new(|| None),
        )
        .unwrap();
        let event = LayerEvent {
            pos: 5,
            layer: 3,
            gpu_ns: 123_456,
            checksum: 0xdead_beef_0123_4567,
            l2: 2.5,
            max_abs: 1.25,
            untimed: 2,
        };
        trace.layer(&event);
        trace.finish().unwrap();
        let (_, records) = read_trace(&mem.0.lock().unwrap(), &layout).unwrap();
        assert_eq!(records, vec![Record::Layer(event)]);
    }

    #[test]
    fn a_full_ring_drops_the_newest_and_keeps_order_across_the_wrap() {
        let mut ring = Ring::new(8, 4);
        let put = |ring: &mut Ring, v: u8| {
            ring.push(|slot| slot[0] = v);
        };
        for v in 1..=6 {
            put(&mut ring, v);
        }
        // Hand-computed: 4 slots, 6 pushes: 2 dropped.
        assert_eq!((ring.totals.records, ring.totals.dropped), (4, 2));
        let mut out = vec![0u8; 8 * 8];
        assert_eq!(ring.drain_into(&mut out, 2), 2);
        assert_eq!((out[0], out[8]), (1, 2));
        // Two slots are free again; the next pushes wrap around the buffer.
        put(&mut ring, 7);
        put(&mut ring, 8);
        put(&mut ring, 9);
        assert_eq!(ring.totals.dropped, 3);
        assert_eq!(ring.drain_into(&mut out, 8), 4);
        assert_eq!([out[0], out[8], out[16], out[24]], [3, 4, 7, 8]);
        assert_eq!(ring.len(), 0);
    }

    #[test]
    fn push_reuses_the_ring_memory() {
        let mut ring = Ring::new(16, 4);
        let ptr = ring.buf.as_ptr();
        let cap = ring.buf.capacity();
        for v in 0..100u8 {
            ring.push(|slot| slot[0] = v);
            let mut out = [0u8; 16];
            ring.drain_into(&mut out, 1);
        }
        assert_eq!((ring.buf.as_ptr(), ring.buf.capacity()), (ptr, cap));
    }

    #[test]
    fn tensor_stats_match_hand_values() {
        let (hash, l2, max_abs) = tensor_stats(&[3.0, -4.0]);
        assert_eq!(l2, 5.0);
        assert_eq!(max_abs, 4.0);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3.0f32.to_le_bytes());
        bytes.extend_from_slice(&(-4.0f32).to_le_bytes());
        assert_eq!(hash, fnv1a(FNV_OFFSET, &bytes));
        // FNV-1a 64 of the empty input is its offset, of "a" a known value.
        assert_eq!(fnv1a(FNV_OFFSET, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(FNV_OFFSET, b"a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn the_memory_readers_parse_their_sources() {
        assert_eq!(parse_ps_rss(" 204800\n"), Some(204_800 * 1024));
        assert_eq!(parse_ps_rss("x"), None);
        assert_eq!(
            parse_smaps_rss("00400000-ffff ---p\nRss:              1234 kB\nPss: 5 kB\n"),
            Some(1234 * 1024)
        );
        let stat = "123 (a b) c) S 1 2 3 4 5 6 7 8 99 10 11";
        // After ") ": S(3) 1(4) 2(5) 3(6) 4(7) 5(8) 6(9) 7(10) 8(11) 99(12).
        assert_eq!(parse_stat_major_faults(stat), Some(99));
        assert_eq!(
            parse_vm_stat_pageins("Pages free: 5.\nPageins:   123456.\nPageouts: 9.\n"),
            Some(123_456)
        );
        assert_eq!(parse_vm_stat_pageins("nothing"), None);
    }
}
