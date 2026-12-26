//! `train --memory-report`: print where GPU memory goes after the model
//! loads and over the first optimizer steps, and keep it as JSON.

use ferrotensor_autograd::ArenaStats;
use ferrotensor_backend::WgpuContext;
use ferrotensor_trainer::memory::MemoryRecorder;
use std::path::PathBuf;
use std::sync::Arc;

/// File name of the JSON report in the run's output directory.
pub const FILE_NAME: &str = "memory_report.json";

/// Reports of one training run.
pub struct MemoryReportRun {
    recorder: MemoryRecorder,
    steps: usize,
    json: Option<PathBuf>,
    /// The static arena as of the last reported step.
    arena: Option<ArenaStats>,
}

/// One line on what the static arena came to.
pub fn arena_line(stats: &ArenaStats) -> String {
    format!(
        "static arena: {:.0} MiB in {} slab(s), utilization {:.1}%, {} buffers taken \
         outside it after step 1, {} replans, {} micro-batches left to the pool",
        stats.arena_bytes as f64 / f64::from(1 << 20),
        stats.slabs,
        100.0 * stats.utilization(),
        stats.allocations_after_first_step,
        stats.replans,
        stats.left_to_pool,
    )
}

impl MemoryReportRun {
    /// Start counting on `ctx` (before the model is built), to report the
    /// first `steps` optimizer steps and write JSON to `json`.
    pub fn start(ctx: &Arc<WgpuContext>, steps: usize, json: Option<PathBuf>) -> Self {
        Self {
            recorder: MemoryRecorder::start(ctx.clone()),
            steps,
            json,
            arena: None,
        }
    }

    /// Print and store the phase that just ended.
    pub fn record(&mut self, label: &str) -> std::io::Result<()> {
        eprint!("{}", self.recorder.record(label).to_table());
        if let Some(stats) = &self.arena {
            eprintln!("{}", arena_line(stats));
        }
        if let Some(path) = &self.json {
            let mut report = self.recorder.to_json();
            if let Some(stats) = &self.arena {
                report["static_arena"] = serde_json::json!({
                    "arena_bytes": stats.arena_bytes,
                    "peak_live_bytes": stats.peak_live_bytes,
                    "utilization": stats.utilization(),
                    "slabs": stats.slabs,
                    "allocations_after_first_step": stats.allocations_after_first_step,
                    "replans": stats.replans,
                    "left_to_pool": stats.left_to_pool,
                });
            }
            let text = serde_json::to_string_pretty(&report)?;
            std::fs::write(path, text + "\n")?;
        }
        Ok(())
    }

    /// Highest live, pooled and awaiting-GPU bytes over the recorded phases.
    pub fn overall_peak_total_bytes(&self) -> u64 {
        self.recorder
            .reports
            .last()
            .map_or(0, |report| report.overall_peak_total_bytes)
    }

    /// Record the model load.
    pub fn after_load(&mut self) -> std::io::Result<()> {
        self.record("after model load")?;
        if self.steps == 0 {
            self.recorder.stop();
        }
        Ok(())
    }

    /// Start the first step's phase (after evaluation and resume, which
    /// are not part of a step).
    pub fn begin_steps(&self) {
        self.recorder.restart();
    }

    /// Call after optimizer step `step` of `done` steps taken in this run,
    /// with the static arena's figures when there is one.
    pub fn after_step(
        &mut self,
        step: usize,
        done: usize,
        arena: Option<ArenaStats>,
    ) -> std::io::Result<()> {
        if done > self.steps {
            return Ok(());
        }
        self.arena = arena.filter(|stats| stats.arena_bytes > 0);
        self.record(&format!("optimizer step {step}"))?;
        if done == self.steps {
            self.recorder.stop();
            if let Some(path) = &self.json {
                eprintln!("memory report: {}", path.display());
            }
        }
        Ok(())
    }
}
