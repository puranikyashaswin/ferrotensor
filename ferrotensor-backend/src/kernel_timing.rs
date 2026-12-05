//! GPU time per kernel from timestamp queries, for a context opened with
//! [`KernelTiming::On`] on an adapter that has them.
//!
//! Every dispatch gets a pair of timestamps in a query set that holds one
//! submission's dispatches. At each submission the pairs are resolved and
//! copied into a buffer, which is mapped once the GPU has run them; the next
//! wait for the GPU reads the mapped buffers and adds each pair's difference
//! to its kernel. Timing never adds a wait of its own.
//!
//! A device allows only so many query sets (Metal fails the 33rd), so a timer
//! makes at most `MAX_SLOTS` of them. When all are in flight, the dispatches
//! of the next submission run untimed and are counted in
//! `KernelTimer::untimed`, rather than waiting for the GPU or failing.
//!
//! A timestamp records when the GPU reached that point of its command
//! stream, so a kernel's time includes the barrier before it, and the sum
//! over kernels leaves out time the GPU spent idle between them. The table
//! attributes GPU time to kernels; it is not an exact budget.
//!
//! A context can also time only the dispatches that carry a tuning tag (see
//! `engine::coop::autotune`): the same timestamp pairs, resolved and read back
//! the same way, but nothing for the other dispatches, and the totals above
//! stay empty. The tagged times go to the tuner, never into the table.

use crate::context::Dispatch;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use wgpu::{Buffer, CommandEncoder, Device, QuerySet};

/// Whether a context measures the GPU time of each kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelTiming {
    /// No timestamps; the context records and submits work unchanged.
    Off,
    /// Timestamps around every dispatch, when the adapter supports them.
    On,
}

/// Where a timing context writes its timestamps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelTimingMode {
    /// Before and after each dispatch, inside compute passes that up to 8
    /// dispatches share, as without timing.
    InsidePasses,
    /// At the start and end of compute passes of one dispatch each, on
    /// adapters that cannot write timestamps inside a pass.
    PassBoundaries,
}

impl KernelTimingMode {
    /// The mode an adapter with `features` supports; `None` without
    /// timestamp queries.
    pub fn for_features(features: wgpu::Features) -> Option<Self> {
        if features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
            Some(Self::InsidePasses)
        } else if features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            Some(Self::PassBoundaries)
        } else {
            None
        }
    }

    /// Snake-case name, as reports write it.
    pub fn name(self) -> &'static str {
        match self {
            Self::InsidePasses => "inside_passes",
            Self::PassBoundaries => "pass_boundaries",
        }
    }

    pub(crate) fn features(self) -> wgpu::Features {
        match self {
            Self::InsidePasses => {
                wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
            }
            Self::PassBoundaries => wgpu::Features::TIMESTAMP_QUERY,
        }
    }
}

/// What a dispatch ran: the kernel's entry point and, for matmul, the
/// operand layout and a size class (empty for other kernels).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct KernelLabel {
    pub(crate) entry: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) size_class: &'static str,
}

impl KernelLabel {
    fn name(self) -> String {
        if self.layout.is_empty() {
            self.entry.to_owned()
        } else {
            format!("{} ({}, {})", self.entry, self.layout, self.size_class)
        }
    }
}

/// How often a kernel ran and its summed GPU time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelTime {
    /// Dispatches timed.
    pub dispatches: u64,
    /// Sum of their GPU times.
    pub gpu_time: Duration,
}

/// GPU time by kernel name since a context opened, or between two moments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KernelTimes(BTreeMap<String, KernelTime>);

impl FromIterator<(String, KernelTime)> for KernelTimes {
    fn from_iter<I: IntoIterator<Item = (String, KernelTime)>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl KernelTimes {
    /// The kernels timed between `earlier` and `self`.
    pub fn since(&self, earlier: &Self) -> Self {
        self.0
            .iter()
            .filter_map(|(name, now)| {
                let before = earlier.0.get(name).copied().unwrap_or_default();
                let dispatches = now.dispatches.saturating_sub(before.dispatches);
                (dispatches > 0).then(|| {
                    let gpu_time = now.gpu_time.saturating_sub(before.gpu_time);
                    (
                        name.clone(),
                        KernelTime {
                            dispatches,
                            gpu_time,
                        },
                    )
                })
            })
            .collect()
    }

    /// Every kernel, longest GPU time first.
    pub fn by_gpu_time(&self) -> Vec<(&str, KernelTime)> {
        let mut rows: Vec<_> = self.0.iter().map(|(n, t)| (n.as_str(), *t)).collect();
        rows.sort_by(|a, b| b.1.gpu_time.cmp(&a.1.gpu_time).then(a.0.cmp(b.0)));
        rows
    }

    /// Sum of the GPU times of all kernels.
    pub fn total(&self) -> Duration {
        self.0.values().map(|t| t.gpu_time).sum()
    }
}

/// The tagged dispatches' times: for each pair of `ticks` whose index in
/// `tunes` holds a sample id, that id and the pair's duration, or `None` for
/// a pair that runs backwards (a counter that wrapped), which no timing can
/// use.
fn tagged_samples(
    tunes: &[Option<u64>],
    ticks: &[u64],
    period_ns: f32,
) -> Vec<(u64, Option<Duration>)> {
    tunes
        .iter()
        .zip(ticks.as_chunks::<2>().0)
        .filter_map(|(tune, pair)| {
            let id = (*tune)?;
            let time = (pair[1] > pair[0]).then(|| {
                let nanos = (pair[1] - pair[0]) as f64 * f64::from(period_ns);
                Duration::from_nanos(nanos as u64)
            });
            Some((id, time))
        })
        .collect()
}

/// Adds the time between each pair of `ticks` to the kernel of the same
/// index in `labels`. A pair that runs backwards (a counter that wrapped)
/// adds a dispatch with no time.
fn add_timestamp_pairs(
    totals: &mut HashMap<KernelLabel, KernelTime>,
    labels: &[KernelLabel],
    ticks: &[u64],
    period_ns: f32,
) {
    for (label, pair) in labels.iter().zip(ticks.as_chunks::<2>().0) {
        let total = totals.entry(*label).or_default();
        total.dispatches += 1;
        let nanos = pair[1].saturating_sub(pair[0]) as f64 * f64::from(period_ns);
        total.gpu_time += Duration::from_nanos(nanos as u64);
    }
}

/// The GPU time one submission took from its first timestamp to its last, and
/// the part of it between the end of one dispatch's pair and the start of the
/// next: the idle time between kernels. A pair that runs backwards (a counter
/// that wrapped) is skipped.
fn span_and_gap(ticks: &[u64], period_ns: f32) -> (Duration, Duration) {
    let to_duration =
        |ticks: u64| Duration::from_nanos((ticks as f64 * f64::from(period_ns)) as u64);
    let mut pairs = ticks
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|pair| pair[1] >= pair[0]);
    let Some(first) = pairs.next() else {
        return (Duration::ZERO, Duration::ZERO);
    };
    let mut last_end = first[1];
    let mut gap_ticks = 0u64;
    for pair in pairs {
        gap_ticks += pair[0].saturating_sub(last_end);
        last_end = last_end.max(pair[1]);
    }
    (
        to_duration(last_end.saturating_sub(first[0])),
        to_duration(gap_ticks),
    )
}

/// Most slots (query set and two buffers) one timer makes. Metal's counter
/// sample buffers stop at 32 per device (the 33rd fails with "Cannot
/// allocate sample buffer" and the wgpu error that follows is fatal), so a
/// timer stays well below that.
pub(crate) const MAX_SLOTS: usize = 16;

/// Where the slot for a submission comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotSource {
    /// A slot whose readback has been collected.
    Free,
    /// A new slot, below the cap.
    Create,
    /// All slots are in flight: the submission is not timed.
    None,
}

/// Where a slot comes from when `free` slots are idle and `created` exist.
fn slot_source(free: usize, created: usize, max: usize) -> SlotSource {
    if free > 0 {
        SlotSource::Free
    } else if created < max {
        SlotSource::Create
    } else {
        SlotSource::None
    }
}

const MAPPING: u8 = 0;
const MAPPED: u8 = 1;
const MAP_FAILED: u8 = 2;

/// A query set for one submission's timestamps and the buffers they are
/// resolved and read back through.
#[derive(Debug)]
pub(crate) struct TimingSlot {
    queries: QuerySet,
    resolved: Buffer,
    readback: Buffer,
}

/// A submitted slot whose readback buffer is being mapped.
#[derive(Debug)]
struct InFlight {
    slot: TimingSlot,
    labels: Vec<KernelLabel>,
    tunes: Vec<Option<u64>>,
    state: Arc<AtomicU8>,
}

/// Dispatches encoded into the pending command encoder, and the slot their
/// timestamps go to.
#[derive(Debug, Default)]
pub(crate) struct PendingTimes {
    slot: Option<TimingSlot>,
    labels: Vec<KernelLabel>,
    /// The tuning sample of each timed dispatch, if it has one.
    tunes: Vec<Option<u64>>,
}

#[derive(Debug, Default)]
struct TimerState {
    free: Vec<TimingSlot>,
    /// Slots made so far, free or in flight.
    created: usize,
    /// Dispatches that ran untimed because every slot was in flight.
    untimed: u64,
    in_flight: Vec<InFlight>,
    totals: HashMap<KernelLabel, KernelTime>,
    /// Sum over submissions of the GPU time from first to last timestamp,
    /// and the idle time between kernels inside it.
    span: Duration,
    gap: Duration,
    /// Times of tagged dispatches read back and not yet taken.
    samples: Vec<(u64, Option<Duration>)>,
}

/// Timestamp queries of one context.
#[derive(Debug)]
pub(crate) struct KernelTimer {
    pub(crate) mode: KernelTimingMode,
    /// Whether every dispatch is timed (`KernelTiming::On`), or only those
    /// with a tuning tag.
    pub(crate) all: bool,
    /// Nanoseconds per timestamp tick.
    period_ns: f32,
    /// Timestamps one submission can hold: two per dispatch.
    queries_per_submit: u32,
    state: Mutex<TimerState>,
}

impl KernelTimer {
    /// A timer for submissions of at most `dispatches_per_submit` dispatches.
    pub(crate) fn new(
        mode: KernelTimingMode,
        queue: &wgpu::Queue,
        dispatches_per_submit: u32,
        all: bool,
    ) -> Self {
        Self {
            mode,
            all,
            period_ns: queue.get_timestamp_period(),
            queries_per_submit: 2 * dispatches_per_submit,
            state: Mutex::default(),
        }
    }

    /// Gives `times` a slot if it has none, reading back finished
    /// submissions first. Returns false, with nothing changed, when every slot
    /// is in flight; the caller then encodes `dispatches` untimed.
    fn reserve(&self, device: &Device, times: &mut PendingTimes, dispatches: usize) -> bool {
        if times.slot.is_some() {
            return true;
        }
        self.collect();
        let mut state = self.lock();
        match slot_source(state.free.len(), state.created, MAX_SLOTS) {
            SlotSource::Free => times.slot = state.free.pop(),
            SlotSource::Create => {
                state.created += 1;
                drop(state);
                times.slot = Some(self.new_slot(device));
            }
            SlotSource::None => {
                state.untimed += dispatches as u64;
                return false;
            }
        }
        true
    }

    /// Dispatches that ran untimed because every slot was in flight.
    pub(crate) fn untimed(&self) -> u64 {
        self.lock().untimed
    }

    fn new_slot(&self, device: &Device) -> TimingSlot {
        let bytes = u64::from(self.queries_per_submit) * u64::from(wgpu::QUERY_SIZE);
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Kernel timestamps"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        TimingSlot {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Kernel timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: self.queries_per_submit,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
        }
    }

    #[expect(
        clippy::unwrap_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn lock(&self) -> std::sync::MutexGuard<'_, TimerState> {
        self.state.lock().unwrap()
    }

    /// Whether `dispatch` gets a timestamp pair.
    fn times(&self, dispatch: &Dispatch) -> bool {
        self.all || dispatch.tune.is_some()
    }

    /// Whether any of `dispatches` gets a timestamp pair.
    pub(crate) fn times_any(&self, dispatches: &[Dispatch]) -> bool {
        self.all || dispatches.iter().any(|d| d.tune.is_some())
    }

    /// Encodes `dispatches`, a timestamp pair for each that gets one, and
    /// returns how many compute passes that took; `None`, with nothing
    /// encoded, when every slot is in flight.
    pub(crate) fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        dispatches: &[Dispatch],
        times: &mut PendingTimes,
    ) -> Option<u64> {
        if !self.reserve(device, times, dispatches.len()) {
            return None;
        }
        let PendingTimes {
            slot,
            labels,
            tunes,
        } = times;
        let queries = &slot.as_ref()?.queries;
        debug_assert!(
            2 * (labels.len() + dispatches.len()) <= self.queries_per_submit as usize,
            "a submission holds at most queries_per_submit / 2 dispatches"
        );
        let mut next_pair = |dispatch: &Dispatch| {
            let first = 2 * labels.len() as u32;
            labels.push(dispatch.label);
            tunes.push(dispatch.tune);
            first
        };
        match self.mode {
            KernelTimingMode::InsidePasses => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                for dispatch in dispatches {
                    pass.set_pipeline(&dispatch.pipeline);
                    if self.times(dispatch) {
                        let first = next_pair(dispatch);
                        pass.write_timestamp(queries, first);
                        dispatch.encode(&mut pass);
                        pass.write_timestamp(queries, first + 1);
                    } else {
                        dispatch.encode(&mut pass);
                    }
                }
                Some(1)
            }
            KernelTimingMode::PassBoundaries => {
                let mut passes = 0;
                let mut i = 0;
                while i < dispatches.len() {
                    if self.times(&dispatches[i]) {
                        let dispatch = &dispatches[i];
                        let first = next_pair(dispatch);
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: None,
                            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                                query_set: queries,
                                beginning_of_pass_write_index: Some(first),
                                end_of_pass_write_index: Some(first + 1),
                            }),
                        });
                        pass.set_pipeline(&dispatch.pipeline);
                        dispatch.encode(&mut pass);
                        i += 1;
                    } else {
                        // Untimed dispatches share a pass, as without timing.
                        let mut pass =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        while i < dispatches.len() && !self.times(&dispatches[i]) {
                            pass.set_pipeline(&dispatches[i].pipeline);
                            dispatches[i].encode(&mut pass);
                            i += 1;
                        }
                    }
                    passes += 1;
                }
                Some(passes)
            }
        }
    }

    /// Records the copy of this submission's timestamps into its readback
    /// buffer; call it before the encoder is finished.
    pub(crate) fn resolve(&self, encoder: &mut CommandEncoder, times: &PendingTimes) {
        if let Some(slot) = &times.slot {
            let count = 2 * times.labels.len() as u32;
            encoder.resolve_query_set(&slot.queries, 0..count, &slot.resolved, 0);
            let bytes = u64::from(count) * u64::from(wgpu::QUERY_SIZE);
            encoder.copy_buffer_to_buffer(&slot.resolved, 0, &slot.readback, 0, bytes);
        }
    }

    /// Starts mapping the readback buffer of the submission just made.
    pub(crate) fn submitted(&self, times: &mut PendingTimes) {
        let Some(slot) = times.slot.take() else {
            return;
        };
        let state = Arc::new(AtomicU8::new(MAPPING));
        let flag = Arc::clone(&state);
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let done = if result.is_ok() { MAPPED } else { MAP_FAILED };
                flag.store(done, Ordering::Release);
            });
        self.lock().in_flight.push(InFlight {
            slot,
            labels: std::mem::take(&mut times.labels),
            tunes: std::mem::take(&mut times.tunes),
            state,
        });
    }

    /// Adds the timestamps of every submission whose readback is mapped to
    /// the totals, and frees their slots for reuse.
    pub(crate) fn collect(&self) {
        let mut state = self.lock();
        let TimerState {
            free,
            in_flight,
            totals,
            samples,
            span,
            gap,
            ..
        } = &mut *state;
        let mut i = 0;
        while i < in_flight.len() {
            match in_flight[i].state.load(Ordering::Acquire) {
                MAPPING => i += 1,
                MAPPED => {
                    let done = in_flight.swap_remove(i);
                    // The range fails to map only when the device is lost;
                    // the slot and its timestamps are then dropped.
                    if let Ok(view) = done.slot.readback.slice(..).get_mapped_range() {
                        let ticks: Vec<u64> = view
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|bytes| u64::from_le_bytes(*bytes))
                            .collect();
                        drop(view);
                        if self.all {
                            add_timestamp_pairs(totals, &done.labels, &ticks, self.period_ns);
                            let (submission_span, submission_gap) =
                                span_and_gap(&ticks, self.period_ns);
                            *span += submission_span;
                            *gap += submission_gap;
                        }
                        samples.extend(tagged_samples(&done.tunes, &ticks, self.period_ns));
                        done.slot.readback.unmap();
                        free.push(done.slot);
                    }
                }
                // Mapping fails only when the device is lost; the slot and
                // its timestamps are dropped.
                _ => {
                    in_flight.swap_remove(i);
                }
            }
        }
    }

    /// The tagged dispatches' times collected so far, each as its sample id
    /// and its duration (`None` when the timestamps were unusable); they are
    /// forgotten once taken.
    pub(crate) fn take_samples(&self) -> Vec<(u64, Option<Duration>)> {
        std::mem::take(&mut self.lock().samples)
    }

    /// The summed GPU time from first to last timestamp of each collected
    /// submission, and the idle time between kernels inside those spans.
    pub(crate) fn span_and_gap(&self) -> (Duration, Duration) {
        let state = self.lock();
        (state.span, state.gap)
    }

    /// Totals of every timestamp collected so far.
    pub(crate) fn totals(&self) -> KernelTimes {
        self.lock()
            .totals
            .iter()
            .map(|(label, time)| (label.name(), *time))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATMUL_LARGE: KernelLabel = KernelLabel {
        entry: "matmul_blocked",
        layout: "a@b",
        size_class: "out>=1M",
    };
    const ROPE: KernelLabel = KernelLabel {
        entry: "rope",
        layout: "",
        size_class: "",
    };

    #[test]
    fn pairs_add_to_their_kernel_scaled_by_the_period() {
        let mut totals = HashMap::new();
        let labels = [MATMUL_LARGE, ROPE, MATMUL_LARGE];
        // Ticks of 2 ns: 100, 7 and 50 ticks.
        let ticks = [1_000, 1_100, 1_100, 1_107, 2_000, 2_050];
        add_timestamp_pairs(&mut totals, &labels, &ticks, 2.0);
        // A wrapped counter: the end tick is below the start.
        add_timestamp_pairs(&mut totals, &[ROPE], &[500, 10], 2.0);

        assert_eq!(
            totals[&MATMUL_LARGE],
            KernelTime {
                dispatches: 2,
                gpu_time: Duration::from_nanos(300),
            }
        );
        assert_eq!(
            totals[&ROPE],
            KernelTime {
                dispatches: 2,
                gpu_time: Duration::from_nanos(14),
            }
        );
    }

    #[test]
    fn span_and_gap_split_a_submission_into_busy_and_idle_time() {
        // Ticks of 2 ns: kernels at 1000..1100, 1110..1117 and 1120..1170,
        // so the span is 170 ticks and the gaps are 10 and 3 ticks.
        let ticks = [1_000, 1_100, 1_110, 1_117, 1_120, 1_170];
        assert_eq!(
            span_and_gap(&ticks, 2.0),
            (Duration::from_nanos(340), Duration::from_nanos(26))
        );
        // A pair that runs backwards is skipped and adds no gap.
        let wrapped = [1_000, 1_100, 900, 10, 1_110, 1_117];
        assert_eq!(
            span_and_gap(&wrapped, 1.0),
            (Duration::from_nanos(117), Duration::from_nanos(10))
        );
        assert_eq!(span_and_gap(&[], 2.0), (Duration::ZERO, Duration::ZERO));
    }

    #[test]
    fn tagged_pairs_give_their_sample_and_skip_the_rest() {
        // Ticks of 2 ns: pairs of 100, 7 and 5 ticks; the middle one has no
        // sample, the last runs backwards.
        let tunes = [Some(4), None, Some(9)];
        let ticks = [1_000, 1_100, 1_100, 1_107, 2_000, 1_990];
        assert_eq!(
            tagged_samples(&tunes, &ticks, 2.0),
            vec![(4, Some(Duration::from_nanos(200))), (9, None)]
        );
        assert!(tagged_samples(&[], &[], 2.0).is_empty());
    }

    #[test]
    fn labels_name_matmul_variants() {
        assert_eq!(MATMUL_LARGE.name(), "matmul_blocked (a@b, out>=1M)");
        assert_eq!(ROPE.name(), "rope");
    }

    #[test]
    fn since_subtracts_and_drops_kernels_that_did_not_run() {
        let time = |dispatches, nanos| KernelTime {
            dispatches,
            gpu_time: Duration::from_nanos(nanos),
        };
        let earlier: KernelTimes = [
            ("rope".to_owned(), time(4, 400)),
            ("silu".to_owned(), time(2, 50)),
        ]
        .into_iter()
        .collect();
        let later: KernelTimes = [
            ("rope".to_owned(), time(6, 1_000)),
            ("silu".to_owned(), time(2, 50)),
            ("adamw_update".to_owned(), time(1, 2_000)),
        ]
        .into_iter()
        .collect();

        let step = later.since(&earlier);
        assert_eq!(
            step.by_gpu_time(),
            vec![("adamw_update", time(1, 2_000)), ("rope", time(2, 600))]
        );
        assert_eq!(step.total(), Duration::from_nanos(2_600));
        assert_eq!(later.since(&later), KernelTimes::default());
    }

    #[test]
    fn a_slot_comes_from_the_free_ones_then_new_ones_up_to_the_cap() {
        assert_eq!(slot_source(2, 5, 16), SlotSource::Free);
        assert_eq!(slot_source(1, 16, 16), SlotSource::Free);
        assert_eq!(slot_source(0, 0, 16), SlotSource::Create);
        assert_eq!(slot_source(0, 15, 16), SlotSource::Create);
        assert_eq!(slot_source(0, 16, 16), SlotSource::None);
        // Below Metal's limit of 32 counter sample buffers per device.
        const { assert!(MAX_SLOTS < 32) };
    }

    #[test]
    fn mode_follows_the_adapter_features() {
        use wgpu::Features as F;
        assert_eq!(KernelTimingMode::for_features(F::empty()), None);
        assert_eq!(
            KernelTimingMode::for_features(F::TIMESTAMP_QUERY),
            Some(KernelTimingMode::PassBoundaries)
        );
        assert_eq!(
            KernelTimingMode::for_features(F::TIMESTAMP_QUERY | F::TIMESTAMP_QUERY_INSIDE_PASSES),
            Some(KernelTimingMode::InsidePasses)
        );
    }
}
