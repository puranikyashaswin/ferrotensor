//! `train --memory-report`: print where GPU memory goes after the model
//! loads and over the first optimizer steps, and keep it as JSON. Each report
//! also carries the GPU memory allocator's view, which splits what the engine
//! does not count into memory wgpu reserved and memory outside wgpu.

use ferrotensor_backend::{AllocatorView, MemorySnapshot, WgpuContext};
use ferrotensor_trainer::memory::MemoryRecorder;
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// File name of the JSON report in the run's output directory.
pub const FILE_NAME: &str = "memory_report.json";

/// Removes the report that an earlier run left in `out`, for a new run that
/// writes none: `monitor` would show it as the memory of the new one.
pub fn remove_old(out: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(out.join(FILE_NAME)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Reports of one training run.
pub struct MemoryReportRun {
    ctx: Arc<WgpuContext>,
    recorder: MemoryRecorder,
    /// The `allocator` entry of each report, in the order they were recorded.
    allocator: Vec<Value>,
    steps: usize,
    json: Option<PathBuf>,
}

impl MemoryReportRun {
    /// Start counting on `ctx` (before the model is built), to report the
    /// first `steps` optimizer steps and write JSON to `json`.
    pub fn start(ctx: &Arc<WgpuContext>, steps: usize, json: Option<PathBuf>) -> Self {
        Self {
            ctx: ctx.clone(),
            recorder: MemoryRecorder::start(ctx.clone()),
            allocator: Vec::new(),
            steps,
            json,
        }
    }

    /// Print and store the phase that just ended.
    pub fn record(&mut self, label: &str) -> std::io::Result<()> {
        let report = self.recorder.record(label);
        let tracked = tracked_bytes(&report.live);
        eprint!("{}", report.to_table());
        // The recorder waited for the GPU, so nothing is in flight here.
        let view = self.ctx.allocator_view();
        eprint!("{}", allocator_table(label, view.as_ref(), tracked));
        self.allocator.push(allocator_json(view.as_ref(), tracked));
        if let Some(path) = &self.json {
            let mut value = self.recorder.to_json();
            add_allocator(&mut value, &self.allocator);
            let text = serde_json::to_string_pretty(&value)?;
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

    /// Call after optimizer step `step` of `done` steps taken in this run.
    pub fn after_step(&mut self, step: usize, done: usize) -> std::io::Result<()> {
        if done > self.steps {
            return Ok(());
        }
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

/// What the engine counts: live tensors, the pool's idle buffers and dropped
/// buffers wgpu may not have destroyed yet.
fn tracked_bytes(live: &MemorySnapshot) -> u64 {
    live.live_bytes + live.pool_idle_bytes + live.awaiting_gpu_bytes
}

/// Puts its `allocator` entry into each report of the recorder's JSON.
fn add_allocator(json: &mut Value, entries: &[Value]) {
    let reports = json.get_mut("reports").and_then(Value::as_array_mut);
    for (report, entry) in reports.into_iter().flatten().zip(entries) {
        if let Some(report) = report.as_object_mut() {
            report.insert("allocator".to_owned(), entry.clone());
        }
    }
}

/// The `allocator` entry of one report, in bytes; `null` without a view.
fn allocator_json(view: Option<&AllocatorView>, tracked: u64) -> Value {
    let Some(view) = view else {
        return Value::Null;
    };
    let blocks: Vec<Value> = view
        .largest_blocks
        .iter()
        .map(|b| {
            json!({
                "size_bytes": b.size_bytes,
                "used_bytes": b.used_bytes,
                "allocations": b.allocations,
                "largest_label": b.largest_label,
            })
        })
        .collect();
    let labels: Vec<Value> = view
        .labels
        .iter()
        .map(|l| {
            json!({
                "label": l.label,
                "bytes": l.bytes,
                "allocations": l.allocations,
            })
        })
        .collect();
    json!({
        "reserved_bytes": view.reserved_bytes,
        "used_bytes": view.used_bytes,
        "unused_bytes": view.unused_bytes(),
        "tracked_bytes": tracked,
        "used_untracked_bytes": view.used_bytes.saturating_sub(tracked),
        "blocks": view.blocks,
        "empty_blocks": view.empty_blocks,
        "empty_block_bytes": view.empty_block_bytes,
        "allocations": view.allocations,
        "largest_blocks": blocks,
        "labels": labels,
    })
}

/// `bytes` in MiB.
fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The allocator's view at the end of phase `label` as a text table in MiB,
/// beside the `tracked` bytes of the same moment.
fn allocator_table(label: &str, view: Option<&AllocatorView>, tracked: u64) -> String {
    let mut t = String::new();
    let _ = writeln!(t, "GPU memory allocator, {label}");
    let Some(view) = view else {
        let _ = writeln!(t, "  this backend has no allocator report");
        return t;
    };
    let mut row = |name: &str, bytes: u64, note: &str| {
        let gap = if note.is_empty() { "" } else { "  " };
        let _ = writeln!(t, "  {name:<24} {:>12.2} MiB{gap}{note}", mib(bytes));
    };
    let blocks = format!(
        "{} blocks, {} of them empty ({:.2} MiB)",
        view.blocks,
        view.empty_blocks,
        mib(view.empty_block_bytes)
    );
    row("reserved in blocks", view.reserved_bytes, &blocks);
    let buffers = format!("{} buffers", view.allocations);
    row("in use by buffers", view.used_bytes, &buffers);
    row("reserved but unused", view.unused_bytes(), "");
    row(
        "counted by the engine",
        tracked,
        "live tensors, idle pool, awaiting GPU",
    );
    row(
        "in use but not counted",
        view.used_bytes.saturating_sub(tracked),
        "",
    );
    let _ = writeln!(
        t,
        "  outside wgpu: the process's GPU memory, as the driver reports it, minus reserved"
    );
    let _ = writeln!(
        t,
        "  largest blocks: MiB reserved, MiB in use, buffers, largest buffer"
    );
    for b in &view.largest_blocks {
        let _ = writeln!(
            t,
            "    {:>10.2} {:>10.2} {:>6}  {:?}",
            mib(b.size_bytes),
            mib(b.used_bytes),
            b.allocations,
            b.largest_label
        );
    }
    let _ = writeln!(t, "  in use by buffer label: MiB, buffers");
    for l in &view.labels {
        let _ = writeln!(
            t,
            "    {:>10.2} {:>6}  {:?}",
            mib(l.bytes),
            l.allocations,
            l.label
        );
    }
    t
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use ferrotensor_backend::{AllocatorBlock, AllocatorLabel};

    const MIB: u64 = 1 << 20;

    #[test]
    fn an_old_report_is_removed_and_a_missing_one_is_no_error() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-old-report-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(FILE_NAME), "{}").unwrap();
        std::fs::write(dir.join("metrics.jsonl"), "").unwrap();
        remove_old(&dir).unwrap();
        assert!(!dir.join(FILE_NAME).exists());
        assert!(dir.join("metrics.jsonl").exists());
        remove_old(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn view() -> AllocatorView {
        AllocatorView {
            reserved_bytes: 192 * MIB,
            used_bytes: 70 * MIB,
            blocks: 2,
            empty_blocks: 1,
            empty_block_bytes: 64 * MIB,
            allocations: 3,
            largest_blocks: vec![AllocatorBlock {
                size_bytes: 128 * MIB,
                used_bytes: 70 * MIB,
                allocations: 3,
                largest_label: "weight".to_owned(),
            }],
            labels: vec![AllocatorLabel {
                label: "weight".to_owned(),
                bytes: 70 * MIB,
                allocations: 3,
            }],
        }
    }

    #[test]
    fn the_json_entry_splits_the_gap() {
        let entry = allocator_json(Some(&view()), 60 * MIB);
        let want = json!({
            "reserved_bytes": 192 * MIB,
            "used_bytes": 70 * MIB,
            "unused_bytes": 122 * MIB,
            "tracked_bytes": 60 * MIB,
            "used_untracked_bytes": 10 * MIB,
            "blocks": 2,
            "empty_blocks": 1,
            "empty_block_bytes": 64 * MIB,
            "allocations": 3,
            "largest_blocks": [{
                "size_bytes": 128 * MIB,
                "used_bytes": 70 * MIB,
                "allocations": 3,
                "largest_label": "weight",
            }],
            "labels": [{"label": "weight", "bytes": 70 * MIB, "allocations": 3}],
        });
        assert_eq!(entry, want);
        assert_eq!(allocator_json(None, 60 * MIB), Value::Null);
    }

    #[test]
    fn each_report_gets_the_entry_recorded_with_it() {
        let mut report = json!({"note": "n", "reports": [{"label": "a"}, {"label": "b"}]});
        add_allocator(&mut report, &[json!({"reserved_bytes": 1}), Value::Null]);
        let want = json!({"note": "n", "reports": [
            {"label": "a", "allocator": {"reserved_bytes": 1}},
            {"label": "b", "allocator": null},
        ]});
        assert_eq!(report, want);
    }

    #[test]
    fn the_table_prints_the_same_numbers_in_mib() {
        let table = allocator_table("after model load", Some(&view()), 60 * MIB);
        for line in [
            "GPU memory allocator, after model load",
            "  reserved in blocks             192.00 MiB  2 blocks, 1 of them empty (64.00 MiB)",
            "  in use by buffers               70.00 MiB  3 buffers",
            "  reserved but unused            122.00 MiB",
            "  counted by the engine           60.00 MiB  live tensors, idle pool, awaiting GPU",
            "  in use but not counted          10.00 MiB",
            "        128.00      70.00      3  \"weight\"",
            "         70.00      3  \"weight\"",
        ] {
            assert!(table.lines().any(|l| l == line), "{line:?} not in\n{table}");
        }
        let without = allocator_table("optimizer step 1", None, 0);
        assert!(without.contains("no allocator report"), "{without}");
    }
}
