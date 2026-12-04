//! `--profile`. `train` counts the GPU work of each optimizer step and,
//! after the run, prints the step with the median wall time and keeps it as
//! JSON; `generate` reports the prefill and the mean decode step. Both add
//! the GPU time of each kernel when the adapter has timestamp queries.

use ferrotensor_backend::{
    ComputeEngine, GpuCounterSnapshot, KernelTimes, KernelTiming, KernelTimingMode, UnifiedTensor,
    WgpuContext,
};
use serde_json::{json, Map, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// File name of the JSON report in the run's output directory.
pub const FILE_NAME: &str = "profile.json";

/// Environment variable that turns the timestamps of `--profile` off when it
/// is `0`, `false`, `off` or `no`: the report then has the host times and the
/// counts only. On an adapter that cannot write timestamps inside a pass
/// (Apple GPUs), timestamps give every dispatch its own compute pass, which
/// changes the host time being measured.
pub const KERNEL_TIMES_ENV: &str = "FERROTENSOR_PROFILE_KERNEL_TIMES";

/// The kernel timing a command with `--profile` opens its context with.
pub fn kernel_timing(profile: bool) -> KernelTiming {
    kernel_timing_from(profile, std::env::var(KERNEL_TIMES_ENV).ok().as_deref())
}

fn kernel_timing_from(profile: bool, env: Option<&str>) -> KernelTiming {
    let off = matches!(env.map(str::trim), Some("0" | "false" | "off" | "no"));
    if profile && !off {
        KernelTiming::On
    } else {
        KernelTiming::Off
    }
}

/// A context's GPU work counters and kernel times at one moment, or the
/// work between two moments.
#[derive(Debug, Clone, Default)]
pub struct GpuMark {
    counters: GpuCounterSnapshot,
    kernels: KernelTimes,
    /// Buffers the pool created, and requests it served from an idle buffer.
    pool_created: u64,
    pool_reused: u64,
}

impl GpuMark {
    /// The totals of `ctx` now.
    pub fn now(ctx: &WgpuContext) -> Self {
        Self {
            counters: ctx.gpu_counters(),
            kernels: ctx.kernel_times(),
            pool_created: ctx.pool.buffers_created(),
            pool_reused: ctx.pool.buffers_reused(),
        }
    }

    fn since(&self, earlier: &Self) -> Self {
        Self {
            counters: self.counters.since(&earlier.counters),
            kernels: self.kernels.since(&earlier.kernels),
            pool_created: self.pool_created.saturating_sub(earlier.pool_created),
            pool_reused: self.pool_reused.saturating_sub(earlier.pool_reused),
        }
    }

    /// The pool counts with their report names.
    fn pool_counts(&self) -> [(&'static str, u64); 2] {
        [
            ("pool_buffers_created", self.pool_created),
            ("pool_buffers_reused", self.pool_reused),
        ]
    }
}

/// One optimizer step: its wall time and the GPU work done in it.
struct ProfiledStep {
    wall: Duration,
    work: GpuMark,
}

/// Per-step GPU work of one training run.
pub struct ProfileRun {
    ctx: Arc<WgpuContext>,
    step_start: Instant,
    at_step_start: GpuMark,
    steps: Vec<ProfiledStep>,
}

impl ProfileRun {
    /// Start the first step now, and start timing the host side of the GPU
    /// work.
    pub fn start(ctx: &Arc<WgpuContext>) -> Self {
        ctx.enable_host_timing();
        Self {
            at_step_start: GpuMark::now(ctx),
            ctx: ctx.clone(),
            step_start: Instant::now(),
            steps: Vec::new(),
        }
    }

    /// End the current optimizer step and start the next.
    pub fn after_step(&mut self) {
        let mark = GpuMark::now(&self.ctx);
        self.steps.push(ProfiledStep {
            wall: self.step_start.elapsed(),
            work: mark.since(&self.at_step_start),
        });
        self.step_start = Instant::now();
        self.at_step_start = mark;
    }

    /// Print the median step and write it to `json`.
    pub fn finish(mut self, json: Option<&Path>) -> std::io::Result<()> {
        self.steps.sort_by_key(|s| s.wall);
        let Some(median) = self.steps.get(self.steps.len() / 2) else {
            eprintln!("profile: no optimizer steps were taken");
            return Ok(());
        };
        let times = [
            ("step_seconds", "step wall time", median.wall),
            (
                "gpu_wait_seconds",
                "waiting on the GPU",
                median.work.counters.gpu_wait,
            ),
            (
                "readback_seconds",
                "in readbacks",
                median.work.counters.readback_time,
            ),
        ];
        let host = host_times(median.wall, &median.work.counters);
        let mut counts = median.work.counters.counts().to_vec();
        counts.extend(median.work.pool_counts());

        eprintln!(
            "profile: median of {} optimizer steps by wall time",
            self.steps.len()
        );
        for (_, label, time) in times {
            eprintln!("  {label:<26} {:>12.3} ms", time.as_secs_f64() * 1e3);
        }
        for &(_, label, time) in &host {
            eprintln!("  {label:<26} {:>12.3} ms", time.as_secs_f64() * 1e3);
        }
        for &(name, count) in &counts {
            eprintln!("  {:<26} {count:>12} /step", name.replace('_', " "));
        }
        let floor = empty_dispatch_floor(&self.ctx);
        match &floor {
            Ok(each) => eprintln!(
                "  {:<26} {:>12.3} ms ({} dispatches x {:.2} us, one-element add)",
                "empty dispatch floor",
                each.as_secs_f64() * median.work.counters.dispatches as f64 * 1e3,
                median.work.counters.dispatches,
                each.as_secs_f64() * 1e6
            ),
            Err(e) => eprintln!("profile: the empty dispatch floor was not measured: {e}"),
        }
        let mode = self.ctx.kernel_timing_mode();
        if print_mode(mode) {
            eprintln!("profile: GPU time by kernel in that step");
            print_kernels(&median.work.kernels, 1.0, median.work.counters.gpu_wait);
            note_untimed(&self.ctx);
        }

        if let Some(path) = json {
            let mut report = Map::new();
            report.insert("steps_profiled".into(), self.steps.len().into());
            for (key, _, time) in times {
                report.insert(key.into(), time.as_secs_f64().into());
            }
            for &(key, _, time) in &host {
                report.insert(key.into(), time.as_secs_f64().into());
            }
            if let Ok(each) = &floor {
                report.insert("empty_dispatch_seconds".into(), each.as_secs_f64().into());
                report.insert(
                    "empty_dispatch_floor_seconds".into(),
                    (each.as_secs_f64() * median.work.counters.dispatches as f64).into(),
                );
            }
            for &(name, count) in &counts {
                report.insert(format!("{name}_per_step"), count.into());
            }
            report.insert(
                "kernel_timing".into(),
                mode.map(KernelTimingMode::name).into(),
            );
            insert_kernels(&mut report, &median.work.kernels, 1.0, "_per_step");
            let text = serde_json::to_string_pretty(&report)?;
            std::fs::write(path, text + "\n")?;
            eprintln!("profile report: {}", path.display());
        }
        Ok(())
    }
}

/// The host side of a step, as (JSON key, label, time): where the host spent
/// the step apart from waiting for the GPU. The first five run on the one
/// host thread and add up to at most `wall` with `gpu_wait`; `host_other` is
/// what is left (the loader, the autograd graph, the optimizer's host code).
/// Polls are inside the waits as well as outside them, so they are not part
/// of that sum. The last two are GPU time from the timestamps.
fn host_times(
    wall: Duration,
    counters: &GpuCounterSnapshot,
) -> [(&'static str, &'static str, Duration); 8] {
    let busy = counters.record_time
        + counters.encode_time
        + counters.submit_time
        + counters.pool_alloc_time
        + counters.gpu_wait;
    [
        (
            "record_seconds",
            "recording dispatches",
            counters.record_time,
        ),
        ("encode_seconds", "encoding passes", counters.encode_time),
        ("submit_seconds", "in queue submit", counters.submit_time),
        (
            "pool_alloc_seconds",
            "creating pool buffers",
            counters.pool_alloc_time,
        ),
        ("poll_seconds", "in device polls", counters.poll_time),
        (
            "host_other_seconds",
            "other host work",
            wall.saturating_sub(busy),
        ),
        (
            "gpu_span_seconds",
            "GPU first to last stamp",
            counters.gpu_span_time,
        ),
        (
            "gpu_gap_seconds",
            "GPU idle between kernels",
            counters.gpu_gap_time,
        ),
    ]
}

/// Dispatches in the batch that measures the empty dispatch floor.
const FLOOR_DISPATCHES: usize = 2048;

/// The wall time of one dispatch that does almost nothing (adding two
/// one-element tensors, bind group cached), from recording
/// [`FLOOR_DISPATCHES`] of them in a row to the GPU finishing them. A step of
/// n dispatches cannot be faster than n times this on the same context.
///
/// # Errors
/// The text of the error when the engine cannot be built or the GPU does not
/// finish in time.
fn empty_dispatch_floor(ctx: &WgpuContext) -> Result<Duration, String> {
    let engine = ComputeEngine::new(ctx);
    let a = UnifiedTensor::new(ctx, &[1.0], &[1]);
    let b = UnifiedTensor::new(ctx, &[2.0], &[1]);
    let out = UnifiedTensor::empty(ctx, &[1]);
    let run = |count: usize| -> Result<Duration, String> {
        let start = Instant::now();
        for _ in 0..count {
            engine.add(ctx, &a, &b, &out);
        }
        ctx.try_synchronize().map_err(|e| e.to_string())?;
        Ok(start.elapsed())
    };
    run(FLOOR_DISPATCHES / 8)?;
    Ok(run(FLOOR_DISPATCHES)? / FLOOR_DISPATCHES as u32)
}

/// `generate --profile`: prints the GPU work of the prefill (`start` to
/// `after_prefill`) and of the mean of `decode_steps` decode steps (to now),
/// and returns the same as JSON.
pub fn generate_report(
    ctx: &WgpuContext,
    start: &GpuMark,
    after_prefill: &GpuMark,
    decode_steps: usize,
) -> Value {
    let prefill = after_prefill.since(start);
    let decode = GpuMark::now(ctx).since(after_prefill);
    let tokens = decode_steps.max(1) as f64;
    let wait_per_token = Duration::from_secs_f64(decode.counters.gpu_wait.as_secs_f64() / tokens);
    let mode = ctx.kernel_timing_mode();
    if print_mode(mode) {
        eprintln!("profile: GPU time by kernel in the prefill");
        print_kernels(&prefill.kernels, 1.0, prefill.counters.gpu_wait);
        eprintln!("profile: GPU time by kernel per decode token, mean of {decode_steps}");
        print_kernels(&decode.kernels, tokens, wait_per_token);
        note_untimed(ctx);
    }

    let mut prefill_json = Map::new();
    prefill_json.insert(
        "gpu_wait_seconds".into(),
        prefill.counters.gpu_wait.as_secs_f64().into(),
    );
    insert_kernels(&mut prefill_json, &prefill.kernels, 1.0, "");
    let mut decode_json = Map::new();
    decode_json.insert("tokens".into(), decode_steps.into());
    decode_json.insert(
        "gpu_wait_seconds_per_token".into(),
        wait_per_token.as_secs_f64().into(),
    );
    insert_kernels(&mut decode_json, &decode.kernels, tokens, "_per_token");
    json!({
        "kernel_timing": mode.map(KernelTimingMode::name),
        "prefill": prefill_json,
        "decode": decode_json,
    })
}

/// Says on stderr how many dispatches ran untimed, when any did: the device
/// has a limited number of timestamp query sets, and a run that submits
/// faster than the GPU finishes can use them all.
fn note_untimed(ctx: &WgpuContext) {
    let untimed = ctx.untimed_dispatches();
    if untimed > 0 {
        eprintln!(
            "profile: {untimed} dispatches ran untimed because every timestamp query set was in flight; \
             their GPU time is missing from the table"
        );
    }
}

/// Prints how kernels were timed, or that they were not; true when they were.
fn print_mode(mode: Option<KernelTimingMode>) -> bool {
    match mode {
        None => eprintln!(
            "profile: kernel times are not measured (the adapter has no timestamp queries, or {KERNEL_TIMES_ENV} is off)"
        ),
        Some(KernelTimingMode::InsidePasses) => eprintln!(
            "profile: kernel timestamps before and after each dispatch, inside passes of up to 128 dispatches"
        ),
        Some(KernelTimingMode::PassBoundaries) => eprintln!(
            "profile: kernel timestamps at the start and end of passes of one dispatch each \
             (the adapter cannot write them inside a pass); passes and wall times differ from a run without --profile"
        ),
    }
    mode.is_some()
}

/// Prints `kernels` divided by `per`, longest GPU time first, and their sum
/// next to the measured wait for the GPU.
fn print_kernels(kernels: &KernelTimes, per: f64, gpu_wait: Duration) {
    let total = kernels.total().as_secs_f64();
    eprintln!(
        "  {:<44} {:>10} {:>12} {:>7}",
        "kernel", "dispatches", "GPU ms", "share"
    );
    for (name, time) in kernels.by_gpu_time() {
        let seconds = time.gpu_time.as_secs_f64();
        eprintln!(
            "  {name:<44} {:>10.1} {:>12.3} {:>6.1}%",
            time.dispatches as f64 / per,
            seconds / per * 1e3,
            if total > 0.0 {
                seconds / total * 100.0
            } else {
                0.0
            }
        );
    }
    eprintln!(
        "  sum of kernel times {:.3} ms; waiting on the GPU {:.3} ms",
        total / per * 1e3,
        gpu_wait.as_secs_f64() * 1e3
    );
}

/// Inserts `kernel_gpu_seconds{suffix}` and a `kernels` array (`name`,
/// `dispatches{suffix}`, `gpu_seconds{suffix}`) for `kernels` divided by
/// `per`, longest GPU time first.
fn insert_kernels(report: &mut Map<String, Value>, kernels: &KernelTimes, per: f64, suffix: &str) {
    report.insert(
        format!("kernel_gpu_seconds{suffix}"),
        (kernels.total().as_secs_f64() / per).into(),
    );
    let rows: Vec<Value> = kernels
        .by_gpu_time()
        .into_iter()
        .map(|(name, time)| {
            let mut row = Map::new();
            row.insert("name".into(), name.into());
            row.insert(
                format!("dispatches{suffix}"),
                (time.dispatches as f64 / per).into(),
            );
            row.insert(
                format!("gpu_seconds{suffix}"),
                (time.gpu_time.as_secs_f64() / per).into(),
            );
            Value::Object(row)
        })
        .collect();
    report.insert("kernels".into(), rows.into());
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrotensor_backend::KernelTime;

    #[test]
    fn kernels_are_written_per_unit_longest_first() {
        let kernels: KernelTimes = [
            (
                "rope".to_owned(),
                KernelTime {
                    dispatches: 4,
                    gpu_time: Duration::from_millis(2),
                },
            ),
            (
                "matmul_blocked_h (a@bT, out>=1M)".to_owned(),
                KernelTime {
                    dispatches: 8,
                    gpu_time: Duration::from_millis(6),
                },
            ),
        ]
        .into_iter()
        .collect();
        let mut report = Map::new();
        insert_kernels(&mut report, &kernels, 2.0, "_per_token");
        assert_eq!(
            Value::Object(report),
            json!({
                "kernel_gpu_seconds_per_token": 0.004,
                "kernels": [
                    {
                        "name": "matmul_blocked_h (a@bT, out>=1M)",
                        "dispatches_per_token": 4.0,
                        "gpu_seconds_per_token": 0.003,
                    },
                    {
                        "name": "rope",
                        "dispatches_per_token": 2.0,
                        "gpu_seconds_per_token": 0.001,
                    },
                ],
            })
        );
    }

    #[test]
    fn no_kernels_writes_an_empty_array() {
        let mut report = Map::new();
        insert_kernels(&mut report, &KernelTimes::default(), 1.0, "_per_step");
        assert_eq!(
            Value::Object(report),
            json!({"kernel_gpu_seconds_per_step": 0.0, "kernels": []})
        );
    }

    #[test]
    fn mark_since_subtracts_counters_and_kernels() {
        let earlier = GpuMark::default();
        let later = GpuMark {
            counters: GpuCounterSnapshot {
                dispatches: 3,
                ..GpuCounterSnapshot::default()
            },
            kernels: [(
                "rope".to_owned(),
                KernelTime {
                    dispatches: 3,
                    gpu_time: Duration::from_micros(30),
                },
            )]
            .into_iter()
            .collect(),
            pool_created: 5,
            pool_reused: 7,
        };
        let work = later.since(&earlier);
        assert_eq!(work.counters.dispatches, 3);
        assert_eq!(
            work.pool_counts(),
            [("pool_buffers_created", 5), ("pool_buffers_reused", 7)]
        );
        assert_eq!(work.kernels, later.kernels);
        assert_eq!(later.since(&later).kernels, KernelTimes::default());
    }

    #[test]
    fn host_times_leave_the_rest_of_the_step_as_other_host_work() {
        let counters = GpuCounterSnapshot {
            record_time: Duration::from_millis(40),
            encode_time: Duration::from_millis(30),
            submit_time: Duration::from_millis(10),
            pool_alloc_time: Duration::from_millis(2),
            poll_time: Duration::from_millis(25),
            gpu_wait: Duration::from_millis(150),
            gpu_span_time: Duration::from_millis(200),
            gpu_gap_time: Duration::from_millis(12),
            ..GpuCounterSnapshot::default()
        };
        let rows = host_times(Duration::from_millis(300), &counters);
        let get = |key: &str| rows.iter().find(|r| r.0 == key).map(|r| r.2);
        assert_eq!(get("record_seconds"), Some(Duration::from_millis(40)));
        assert_eq!(get("poll_seconds"), Some(Duration::from_millis(25)));
        // 300 - (40 + 30 + 10 + 2 + 150); the polls are inside the waits.
        assert_eq!(get("host_other_seconds"), Some(Duration::from_millis(68)));
        assert_eq!(get("gpu_gap_seconds"), Some(Duration::from_millis(12)));
        // Never negative when the counters add up to more than the wall time.
        let short = host_times(Duration::from_millis(100), &counters);
        assert_eq!(short[5].2, Duration::ZERO);
    }

    #[test]
    fn the_environment_turns_kernel_times_off_only_under_profile() {
        assert_eq!(kernel_timing_from(true, None), KernelTiming::On);
        assert_eq!(kernel_timing_from(true, Some("1")), KernelTiming::On);
        assert_eq!(kernel_timing_from(true, Some("0")), KernelTiming::Off);
        assert_eq!(kernel_timing_from(true, Some(" off ")), KernelTiming::Off);
        assert_eq!(kernel_timing_from(false, None), KernelTiming::Off);
    }
}
