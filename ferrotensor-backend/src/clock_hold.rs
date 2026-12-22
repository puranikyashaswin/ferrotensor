//! Keeps the GPU awake between the submissions of a context, so that it does
//! not lower its clock while the host waits (see [`ClockHold`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// `1` (or `on`, `true`, `yes`) holds the clock for every context, `0` (or
/// `off`, `false`, `no`) keeps
/// [`WgpuContext::hold_gpu_clock`](crate::WgpuContext::hold_gpu_clock) from it.
pub const CLOCK_HOLD_ENV: &str = "FERROTENSOR_GPU_CLOCK_HOLD";

/// The hold stops this long after the last submission of the context, so an
/// idle process (a chat that waits for its user) leaves the GPU idle too. It
/// is longer than the longest wait for an expert read seen in a decode step
/// (33 ms).
const IDLE_AFTER: Duration = Duration::from_millis(50);

/// Longest wait for one spin, which takes well under a millisecond.
const SPIN_TIMEOUT: Duration = Duration::from_secs(2);

// One thread runs a short loop whose result is stored, so the loop cannot be
// dropped. The work is kept tiny on purpose: see `ClockHold`.
const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> hold_state: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn clock_hold() {
    var x = hold_state[0];
    for (var i = 0u; i < 256u; i++) {
        x ^= x >> 7u;
        x = x * 1664525u + 1013904223u;
    }
    hold_state[0] = x;
}
";

/// What the context and the hold thread share.
#[derive(Debug)]
struct Shared {
    stop: AtomicBool,
    /// Nanoseconds from `epoch` to the last submission of the context.
    last_submit: AtomicU64,
    /// True while the thread is parked, or about to park.
    parked: AtomicBool,
    epoch: Instant,
}

impl Shared {
    fn now(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn idle(&self) -> bool {
        let since = self
            .now()
            .saturating_sub(self.last_submit.load(Ordering::SeqCst));
        since > u64::try_from(IDLE_AFTER.as_nanos()).unwrap_or(u64::MAX)
    }
}

/// A thread that sends one tiny kernel after the other to a second device of
/// the same adapter for as long as the context keeps submitting work.
///
/// A decode step of a streamed model is many short submissions with waits
/// between them (a readback per layer, expert reads from the SSD). The GPU
/// goes idle in each wait, lowers its clock, and runs the next kernels
/// slower. A second device has its own command queue, and a steady stream of
/// command buffers on it keeps the GPU awake.
// The spin is one thread and 256 loop turns, one spin in flight at a time
// (about 2,800 a second on an Apple M2). The GPU runs the command buffers of
// the two queues one after the other, so a spin that does real work takes
// that time from the context: spins of 0.5 ms, two in flight, halved the
// decode speed of a streamed model on the M2.
#[derive(Debug)]
pub(crate) struct ClockHold {
    shared: Arc<Shared>,
    thread: Thread,
    join: Option<JoinHandle<()>>,
}

/// What the value of [`CLOCK_HOLD_ENV`] asks for; `None` when it says nothing.
pub(crate) fn hold_from_env_value(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

impl ClockHold {
    /// Opens a second device on `adapter` and starts the hold thread, which
    /// parks whenever the last [`touch`](Self::touch) is older than the idle
    /// time.
    ///
    /// # Errors
    ///
    /// Returns an error when the adapter refuses a second device or the
    /// thread cannot start.
    pub(crate) async fn start(adapter: &wgpu::Adapter) -> Result<Self, String> {
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Ferrotensor clock hold"),
                required_limits: wgpu::Limits::downlevel_defaults(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("no second device for the clock hold: {e}"))?;
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            last_submit: AtomicU64::new(0),
            parked: AtomicBool::new(false),
            epoch: Instant::now(),
        });
        let spinner = Spinner::new(device, queue);
        let for_thread = Arc::clone(&shared);
        let join = std::thread::Builder::new()
            .name("ferrotensor-clock-hold".to_string())
            .spawn(move || spinner.run(&for_thread))
            .map_err(|e| format!("cannot start the clock hold thread: {e}"))?;
        Ok(Self {
            shared,
            thread: join.thread().clone(),
            join: Some(join),
        })
    }

    /// Whether the thread still runs; it ends early when the second device no
    /// longer answers.
    pub(crate) fn runs(&self) -> bool {
        self.join.as_ref().is_some_and(|join| !join.is_finished())
    }

    /// Records a submission of the context and wakes the thread if it parked.
    // `last_submit` and `parked` are written by one side and read by the
    // other in opposite order, so both need SeqCst: with a weaker order the
    // thread could park on a stale time while this call misses `parked`.
    pub(crate) fn touch(&self) {
        self.shared
            .last_submit
            .store(self.shared.now(), Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) {
            self.thread.unpark();
        }
    }
}

impl Drop for ClockHold {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.thread.unpark();
        if let Some(join) = self.join.take() {
            if join.join().is_err() {
                log::warn!("the clock hold thread panicked");
            }
        }
    }
}

/// The second device and its one kernel.
struct Spinner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
}

impl Spinner {
    fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clock_hold"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clock_hold"),
            layout: None,
            module: &module,
            entry_point: Some("clock_hold"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let state = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clock_hold state"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clock_hold"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: state.as_entire_binding(),
            }],
        });
        Self {
            device,
            queue,
            pipeline,
            bind_group,
        }
    }

    /// Submits one spin.
    fn spin(&self) -> wgpu::SubmissionIndex {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()))
    }

    /// Waits for submission `index`; false when the device no longer answers.
    fn wait(&self, index: wgpu::SubmissionIndex) -> bool {
        match self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(SPIN_TIMEOUT),
        }) {
            Ok(_) => true,
            Err(e) => {
                log::warn!("the clock hold stops: {e}");
                false
            }
        }
    }

    /// Spins while the context is busy and parks while it is idle, until the
    /// hold is dropped.
    fn run(self, shared: &Shared) {
        while !shared.stop.load(Ordering::Acquire) {
            if shared.idle() {
                shared.parked.store(true, Ordering::SeqCst);
                // A submission between the check above and the store did not
                // see `parked`, so look once more before parking.
                if shared.idle() && !shared.stop.load(Ordering::Acquire) {
                    std::thread::park();
                }
                shared.parked.store(false, Ordering::SeqCst);
                continue;
            }
            if !self.wait(self.spin()) {
                return;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_value_turns_the_hold_on_or_forbids_it() {
        for on in ["1", " on ", "true", "yes"] {
            assert_eq!(hold_from_env_value(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "off", " false ", "no"] {
            assert_eq!(hold_from_env_value(Some(off)), Some(false), "{off}");
        }
        // Unset or unclear: the constructor leaves it off, a call turns it on.
        assert_eq!(hold_from_env_value(Some("")), None);
        assert_eq!(hold_from_env_value(Some("2")), None);
        assert_eq!(hold_from_env_value(None), None);
    }

    /// Polls `parked` until it equals `want`, calling `each` before every look.
    fn wait_for_parked(hold: &ClockHold, want: bool, each: impl Fn()) -> bool {
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until {
            each();
            if hold.shared.parked.load(Ordering::SeqCst) == want {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        false
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_hold_parks_when_idle_wakes_on_a_touch_and_stops_on_drop() {
        let backends = crate::adapters::backends();
        let instance = crate::adapters::instance(backends);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .expect("an adapter");
        let hold = pollster::block_on(ClockHold::start(&adapter)).expect("a second device");
        assert!(
            wait_for_parked(&hold, true, || {}),
            "no park without a submission"
        );
        assert!(
            wait_for_parked(&hold, false, || hold.touch()),
            "a touch did not wake the thread"
        );
        assert!(
            wait_for_parked(&hold, true, || {}),
            "no park after the touches stopped"
        );
        // Drop joins the thread: a thread that missed the stop would hang here.
        hold.touch();
        drop(hold);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_context_starts_the_hold_when_asked_and_a_second_call_changes_nothing() {
        let env = std::env::var(CLOCK_HOLD_ENV).ok();
        let allowed = hold_from_env_value(env.as_deref()) != Some(false);
        let ctx = pollster::block_on(crate::WgpuContext::new());
        assert_eq!(ctx.hold_gpu_clock(), allowed);
        assert_eq!(ctx.hold_gpu_clock(), allowed);
    }
}
