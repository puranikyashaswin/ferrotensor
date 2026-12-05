//! Deciding how much of a Qwen4 pack may live in memory, and whether the
//! machine can run it at all.
//!
//! The model is far bigger than an 8 GB machine, so the run is sized from
//! what the machine has free when it starts: [`probe`] reads the free
//! memory, the memory pressure, the swap in use and the memory the GPU may
//! take, [`plan_pool`] turns them and the pack's sizes into slots per layer
//! for the [`ExpertStore`](crate::expert_store::ExpertStore), and refuses
//! with an [`AdmissionError`] when even the smallest pool does not fit. The
//! command line reports that error with exit code 2. A [`Governor`] watches
//! the pressure while the model runs and says when to shrink the pool, so a
//! run gives memory back before the machine starts to swap hard.
//!
//! The sizing is pure: [`plan_pool`] and [`Governor::advise`] take a
//! [`MemoryProbe`] as a value, so they are tested with made-up machines.

use crate::q4pack::Q4Pack;
use std::fmt;

const MIB: u64 = 1 << 20;

/// How hard the machine is under memory pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Pressure {
    /// Plenty of memory, or the machine does not say.
    Normal,
    /// The system has started to compress memory or swap.
    Warn,
    /// The system is short of memory: a new large allocation risks a hang.
    Critical,
}

impl Pressure {
    /// The value of macOS `kern.memorystatus_vm_pressure_level`: 1 normal,
    /// 2 warning, 4 critical. Other values count as normal.
    pub fn from_macos_level(level: i64) -> Self {
        match level {
            4 => Self::Critical,
            2 | 3 => Self::Warn,
            _ => Self::Normal,
        }
    }
}

/// What the machine looks like at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryProbe {
    /// Physical memory.
    pub total_ram: u64,
    /// Memory that can be given to a program now without swapping: free,
    /// inactive, speculative and purgeable pages on macOS, `MemAvailable` on
    /// Linux.
    pub available_ram: u64,
    /// Swap in use.
    pub swap_used: u64,
    /// Memory pressure.
    pub pressure: Pressure,
    /// Whether the GPU shares the memory of the CPU (Apple silicon).
    pub unified: bool,
    /// Bytes the GPU may hold: 60% of the memory on a unified machine, as the
    /// planner of `ferrotensor plan` assumes, or the value the caller gives
    /// for a card with its own memory. `None` when it is not known.
    pub gpu_budget: Option<u64>,
}

/// The sizes of the pack and of the run that the memory is split between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Demand {
    /// Bytes of the tensors that stay on the GPU (the dense core).
    pub dense_bytes: u64,
    /// Bytes of one expert entry, the size of a slot.
    pub entry_bytes: u64,
    /// Layers that have experts.
    pub layers: usize,
    /// Experts per layer.
    pub experts: usize,
    /// Experts the router picks per token in a layer: a layer needs at least
    /// this many slots free for misses.
    pub top_k: usize,
    /// Bytes for the KV cache, activations, scratch buffers and the staging
    /// buffer, on top of the dense core.
    pub overhead_bytes: u64,
}

impl Demand {
    /// The sizes of `pack`, with `top_k` experts per token and
    /// `overhead_bytes` for the run.
    pub fn of_pack(pack: &Q4Pack, top_k: usize, overhead_bytes: u64) -> Self {
        let g = pack.geometry();
        Self {
            dense_bytes: pack.resident_bytes(),
            entry_bytes: g.entry_bytes as u64,
            layers: g.layers,
            experts: g.experts,
            top_k,
            overhead_bytes,
        }
    }
}

/// How careful the sizing is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Fewest slots per layer worth running with. Fewer would miss on
    /// nearly every token.
    pub min_slots: usize,
    /// Share of the physical memory that is never planned for, in eighths:
    /// the room the system and the other programs keep.
    pub margin_eighths: u64,
    /// The margin is at least this many bytes.
    pub margin_floor: u64,
    /// Swap that grows by more than this since the run began (or since the
    /// last shrink) is taken as growth the run caused, and the pool shrinks.
    /// Swap that other programs already held at the start is not counted.
    pub swap_growth_limit: u64,
    /// Share of the slots of a layer that are pinned, in eighths of the slots
    /// that are left once `top_k` are kept free for misses.
    pub pin_eighths: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_slots: 8,
            margin_eighths: 1,
            margin_floor: 768 * MIB,
            swap_growth_limit: 512 * MIB,
            pin_eighths: 4,
        }
    }
}

impl Policy {
    /// The memory kept back for the system and other programs.
    pub fn margin(&self, total_ram: u64) -> u64 {
        (total_ram / 8 * self.margin_eighths).max(self.margin_floor)
    }
}

/// How the pool is sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    /// Slots per layer.
    pub slots_per_layer: usize,
    /// Experts pinned per layer.
    pub pinned_per_layer: usize,
    /// GPU bytes of the slots of all layers.
    pub pool_bytes: u64,
    /// GPU bytes of the dense core, the overhead and the pool.
    pub total_bytes: u64,
    /// Bytes the plan was allowed.
    pub budget_bytes: u64,
    /// Bytes of the smallest pool that was acceptable, with the dense core
    /// and the overhead.
    pub minimum_bytes: u64,
}

/// Why a run was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    /// The machine reports critical memory pressure.
    CriticalPressure,
    /// The smallest pool does not fit in the memory that is free.
    TooLittleMemory {
        /// Bytes of the dense core, the overhead and the smallest pool.
        needed: u64,
        /// Bytes the machine can give after its margin.
        available: u64,
        /// Slots per layer of the smallest pool.
        min_slots: usize,
    },
    /// The numbers of the pack or the policy cannot make a pool.
    BadInput(&'static str),
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CriticalPressure => write!(
                f,
                "the machine reports critical memory pressure; close other programs and run again"
            ),
            Self::TooLittleMemory {
                needed,
                available,
                min_slots,
            } => write!(
                f,
                "this machine cannot run the model now: the dense core, the run buffers and {min_slots} expert slots per layer need {} MiB, and {} MiB are free after the safety margin; close other programs and run again",
                needed.div_ceil(MIB),
                available / MIB
            ),
            Self::BadInput(why) => write!(f, "cannot size the expert pool: {why}"),
        }
    }
}

impl std::error::Error for AdmissionError {}

/// The bytes the run may use now: the smaller of what the GPU may hold and
/// what the machine has free beyond its margin, less a quarter under a
/// warning. Swap that other programs already hold does not count against the
/// run; the [`Governor`] watches how much it grows afterwards. An error when
/// the pressure is critical.
fn budget(probe: &MemoryProbe, policy: &Policy) -> Result<u64, AdmissionError> {
    if probe.pressure == Pressure::Critical {
        return Err(AdmissionError::CriticalPressure);
    }
    let free = probe
        .available_ram
        .saturating_sub(policy.margin(probe.total_ram));
    let mut budget = match (probe.unified, probe.gpu_budget) {
        (true, Some(gpu)) => gpu.min(free),
        (false, Some(gpu)) => gpu.saturating_sub(gpu / 8),
        (_, None) => free,
    };
    if probe.pressure == Pressure::Warn {
        budget -= budget / 4;
    }
    Ok(budget)
}

/// Sizes the pool of the expert store for the machine in `probe`.
///
/// The slots per layer are what is left of the budget after the dense core
/// and the overhead, divided over the layers and capped at the experts of a
/// layer. A quarter of the slots that stay free for misses (at least `top_k`)
/// are never pinned; the rest of the slots up to `pin_eighths` of them are.
///
/// # Errors
///
/// [`AdmissionError::CriticalPressure`] when the machine reports critical
/// pressure, and [`AdmissionError::TooLittleMemory`] when fewer than
/// `max(policy.min_slots, top_k)` slots per layer fit in the memory that is
/// free, inactive, purgeable or speculative.
pub fn plan_pool(
    probe: &MemoryProbe,
    demand: &Demand,
    policy: &Policy,
) -> Result<PoolPlan, AdmissionError> {
    if demand.layers == 0 || demand.experts == 0 || demand.entry_bytes == 0 {
        return Err(AdmissionError::BadInput("the pack has no experts"));
    }
    if demand.top_k == 0 || demand.top_k > demand.experts {
        return Err(AdmissionError::BadInput(
            "top_k is not between 1 and the experts",
        ));
    }
    let budget = budget(probe, policy)?;
    let min_slots = policy.min_slots.max(demand.top_k).min(demand.experts);
    let per_slot = demand.entry_bytes * demand.layers as u64;
    let fixed = demand.dense_bytes + demand.overhead_bytes;
    let minimum = fixed + per_slot * min_slots as u64;
    if budget < minimum {
        return Err(AdmissionError::TooLittleMemory {
            needed: minimum,
            available: budget,
            min_slots,
        });
    }
    let slots = (((budget - fixed) / per_slot) as usize).min(demand.experts);
    let room = slots.saturating_sub(demand.top_k);
    let pinned = room * policy.pin_eighths.min(8) / 8;
    let pool_bytes = per_slot * slots as u64;
    Ok(PoolPlan {
        slots_per_layer: slots,
        pinned_per_layer: pinned,
        pool_bytes,
        total_bytes: fixed + pool_bytes,
        budget_bytes: budget,
        minimum_bytes: minimum,
    })
}

/// Watches the machine while the model runs and says when to shrink the pool.
#[derive(Clone, Copy, Debug)]
pub struct Governor {
    slots: usize,
    min_slots: usize,
    margin: u64,
    baseline_swap: u64,
    swap_growth_limit: u64,
}

impl Governor {
    /// A governor for a pool of `plan.slots_per_layer` slots that never
    /// advises fewer than `max(policy.min_slots, top_k)`. The swap in `start`
    /// is the level that other programs already hold.
    pub fn new(plan: &PoolPlan, demand: &Demand, policy: &Policy, start: &MemoryProbe) -> Self {
        Self {
            slots: plan.slots_per_layer,
            min_slots: policy.min_slots.max(demand.top_k).min(demand.experts),
            margin: policy.margin(start.total_ram),
            baseline_swap: start.swap_used,
            swap_growth_limit: policy.swap_growth_limit,
        }
    }

    /// The swap level that growth is measured from.
    pub fn baseline_swap(&self) -> u64 {
        self.baseline_swap
    }

    /// Slots per layer the governor thinks are in use.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The fewest slots per layer the governor advises.
    pub fn min_slots(&self) -> usize {
        self.min_slots
    }

    /// The pool size to move to given a new probe, or `None` to stay.
    ///
    /// Critical pressure halves the pool. Swap that has grown by more than
    /// the growth limit above the baseline cuts a quarter, and the baseline
    /// moves up to the swap now, so that only further growth shrinks the pool
    /// again. Free memory that has fallen below half the margin, with the
    /// pressure at warning or worse, also cuts a quarter. A pool at its floor
    /// stays. The governor remembers the size it advised; the caller applies
    /// it, for example with
    /// [`ExpertStore::shrink_to`](crate::expert_store::ExpertStore::shrink_to).
    pub fn advise(&mut self, probe: &MemoryProbe) -> Option<usize> {
        let grown = probe.swap_used > self.baseline_swap.saturating_add(self.swap_growth_limit);
        let target = match probe.pressure {
            Pressure::Critical => self.slots / 2,
            _ if grown => self.slots * 3 / 4,
            Pressure::Warn if probe.available_ram < self.margin / 2 => self.slots * 3 / 4,
            _ => return None,
        };
        if grown {
            self.baseline_swap = probe.swap_used;
        }
        let target = target.max(self.min_slots);
        if target >= self.slots {
            return None;
        }
        self.slots = target;
        Some(target)
    }
}

/// Reads the machine now. `gpu_budget` is the bytes the GPU may hold, for a
/// card with its own memory; a unified machine ignores it.
///
/// Returns `None` when the machine does not say how much memory it has: on
/// a platform without the probes below, or when they fail.
///
/// On macOS it reads `sysctl hw.memsize`, `vm.swapusage` and
/// `kern.memorystatus_vm_pressure_level` and `vm_stat`; on Linux
/// `/proc/meminfo` and `/proc/pressure/memory`.
pub fn probe(gpu_budget: Option<u64>) -> Option<MemoryProbe> {
    #[cfg(target_os = "macos")]
    {
        probe_macos(gpu_budget)
    }
    #[cfg(target_os = "linux")]
    {
        probe_linux(gpu_budget)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = gpu_budget;
        None
    }
}

/// The pages of `vm_stat` output that a program can take without swapping,
/// in bytes. Free, inactive, speculative and purgeable pages count.
pub fn parse_vm_stat(text: &str) -> Option<u64> {
    let first = text.lines().next()?;
    let size: u64 = first
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let mut pages = 0u64;
    let mut seen = false;
    for line in text.lines().skip(1) {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if matches!(
            key.trim(),
            "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable"
        ) {
            pages += value.trim().trim_end_matches('.').parse::<u64>().ok()?;
            seen = true;
        }
    }
    seen.then(|| pages * size)
}

/// The bytes in use of `sysctl vm.swapusage` output such as
/// `total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)`.
pub fn parse_swap_usage(text: &str) -> Option<u64> {
    let used = text.split("used =").nth(1)?.split_whitespace().next()?;
    let (number, unit) = used.split_at(used.len().checked_sub(1)?);
    let value: f64 = number.parse().ok()?;
    let scale = match unit {
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        "G" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some((value * scale) as u64)
}

/// Total memory, available memory and swap in use of `/proc/meminfo`, in
/// bytes.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kib * 1024)
    };
    let swap_total = field("SwapTotal:").unwrap_or(0);
    let swap_free = field("SwapFree:").unwrap_or(0);
    Some((
        field("MemTotal:")?,
        field("MemAvailable:")?,
        swap_total.saturating_sub(swap_free),
    ))
}

/// The pressure of `/proc/pressure/memory`: a `full` average over 10 s of 10
/// or more counts as critical, a `some` average of 20 or more as a warning.
pub fn parse_pressure_file(text: &str) -> Pressure {
    let avg10 = |kind: &str| -> f64 {
        text.lines()
            .find(|l| l.starts_with(kind))
            .and_then(|l| l.split_whitespace().find_map(|w| w.strip_prefix("avg10=")))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0)
    };
    if avg10("full") >= 10.0 {
        Pressure::Critical
    } else if avg10("some") >= 20.0 {
        Pressure::Warn
    } else {
        Pressure::Normal
    }
}

#[cfg(target_os = "macos")]
fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(target_os = "macos")]
fn probe_macos(_gpu_budget: Option<u64>) -> Option<MemoryProbe> {
    let total: u64 = command_output("sysctl", &["-n", "hw.memsize"])?
        .trim()
        .parse()
        .ok()?;
    let available = parse_vm_stat(&command_output("vm_stat", &[])?)?;
    let swap = command_output("sysctl", &["-n", "vm.swapusage"])
        .and_then(|t| parse_swap_usage(&t))
        .unwrap_or(0);
    let pressure = command_output("sysctl", &["-n", "kern.memorystatus_vm_pressure_level"])
        .and_then(|t| t.trim().parse::<i64>().ok())
        .map_or(Pressure::Normal, Pressure::from_macos_level);
    let unified = cfg!(target_arch = "aarch64");
    Some(MemoryProbe {
        total_ram: total,
        available_ram: available,
        swap_used: swap,
        pressure,
        unified,
        gpu_budget: unified.then_some(total / 10 * 6),
    })
}

#[cfg(target_os = "linux")]
fn probe_linux(gpu_budget: Option<u64>) -> Option<MemoryProbe> {
    let (total, available, swap) = parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)?;
    let pressure = std::fs::read_to_string("/proc/pressure/memory")
        .map_or(Pressure::Normal, |t| parse_pressure_file(&t));
    Some(MemoryProbe {
        total_ram: total,
        available_ram: available,
        swap_used: swap,
        pressure,
        unified: false,
        gpu_budget,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// An 8 GB unified machine with `free` bytes available.
    fn air(free: u64, pressure: Pressure, swap: u64) -> MemoryProbe {
        MemoryProbe {
            total_ram: 8 * GIB,
            available_ram: free,
            swap_used: swap,
            pressure,
            unified: true,
            gpu_budget: Some(8 * GIB / 10 * 6),
        }
    }

    /// The numbers of Qwen4-35B-A3B at g64: 40 layers of 256 experts of
    /// 1.77 MB, a dense core of 2 GB, top 8.
    fn qwen4() -> Demand {
        Demand {
            dense_bytes: 2 * GIB,
            entry_bytes: 1_769_472,
            layers: 40,
            experts: 256,
            top_k: 8,
            overhead_bytes: 256 * MIB,
        }
    }

    #[test]
    fn a_roomy_machine_gets_a_big_pool_within_its_budget() {
        let d = qwen4();
        let plan = plan_pool(&air(7 * GIB, Pressure::Normal, 0), &d, &Policy::default()).unwrap();
        // The GPU share (4.8 GB) is the smaller number: 7 GB less the 1 GB margin is 6 GB.
        assert_eq!(plan.budget_bytes, 8 * GIB / 10 * 6);
        assert!(plan.total_bytes <= plan.budget_bytes);
        let per_slot = d.entry_bytes * 40;
        assert_eq!(
            plan.slots_per_layer as u64,
            (plan.budget_bytes - 2 * GIB - 256 * MIB) / per_slot
        );
        assert!(plan.slots_per_layer > 8 && plan.slots_per_layer < 256);
        assert!(plan.budget_bytes - plan.total_bytes < per_slot);
        assert_eq!(plan.pool_bytes, per_slot * plan.slots_per_layer as u64);
        // At least top_k slots stay open to misses.
        assert!(plan.slots_per_layer - plan.pinned_per_layer >= 8);
        assert_eq!(plan.pinned_per_layer, (plan.slots_per_layer - 8) / 2);
    }

    #[test]
    fn free_memory_below_the_gpu_share_sets_the_budget() {
        let d = qwen4();
        let plan = plan_pool(&air(4 * GIB, Pressure::Normal, 0), &d, &Policy::default()).unwrap();
        // 4 GB free less the 1 GB margin (an eighth of 8 GB).
        assert_eq!(plan.budget_bytes, 3 * GIB);
        // The dense core and the overhead leave 768 MiB: 11 slots of 40 layers.
        assert_eq!(plan.slots_per_layer, 11);
        assert_eq!(plan.pinned_per_layer, 1);
    }

    #[test]
    fn a_warning_takes_a_quarter_off_the_budget() {
        let d = qwen4();
        let normal = plan_pool(&air(7 * GIB, Pressure::Normal, 0), &d, &Policy::default()).unwrap();
        let warn = plan_pool(&air(7 * GIB, Pressure::Warn, 0), &d, &Policy::default()).unwrap();
        assert_eq!(
            warn.budget_bytes,
            normal.budget_bytes - normal.budget_bytes / 4
        );
        assert!(warn.slots_per_layer < normal.slots_per_layer);
    }

    #[test]
    fn the_smallest_pool_is_the_dense_core_plus_eight_slots_per_layer() {
        let d = qwen4();
        let min = 2 * GIB + 256 * MIB + 8 * 40 * d.entry_bytes;
        // A budget of exactly the minimum runs with 8 slots and nothing pinned.
        let exact = MemoryProbe {
            gpu_budget: Some(min),
            ..air(7 * GIB, Pressure::Normal, 0)
        };
        let plan = plan_pool(&exact, &d, &Policy::default()).unwrap();
        assert_eq!((plan.slots_per_layer, plan.pinned_per_layer), (8, 0));
        assert_eq!(plan.minimum_bytes, min);
        // One byte less is refused, naming both sizes.
        let short = MemoryProbe {
            gpu_budget: Some(min - 1),
            ..exact
        };
        let err = plan_pool(&short, &d, &Policy::default()).unwrap_err();
        assert_eq!(
            err,
            AdmissionError::TooLittleMemory {
                needed: min,
                available: min - 1,
                min_slots: 8
            }
        );
        let text = err.to_string();
        assert!(
            text.contains("cannot run the model now") && text.contains("MiB"),
            "{text}"
        );
    }

    #[test]
    fn a_machine_short_of_memory_is_refused() {
        let d = qwen4();
        let p = Policy::default();
        assert_eq!(
            plan_pool(&air(7 * GIB, Pressure::Critical, 0), &d, &p).unwrap_err(),
            AdmissionError::CriticalPressure
        );
        // Only 1.5 GB free: the margin leaves under what the dense core needs.
        assert!(matches!(
            plan_pool(&air(GIB + 512 * MIB, Pressure::Normal, 0), &d, &p),
            Err(AdmissionError::TooLittleMemory { .. })
        ));
        assert!(matches!(
            plan_pool(
                &air(7 * GIB, Pressure::Normal, 0),
                &Demand { top_k: 0, ..d },
                &p
            ),
            Err(AdmissionError::BadInput(_))
        ));
        assert!(matches!(
            plan_pool(
                &air(7 * GIB, Pressure::Normal, 0),
                &Demand { layers: 0, ..d },
                &p
            ),
            Err(AdmissionError::BadInput(_))
        ));
    }

    #[test]
    fn the_pool_never_has_more_slots_than_experts() {
        let d = Demand {
            experts: 16,
            layers: 2,
            ..qwen4()
        };
        let plan = plan_pool(&air(7 * GIB, Pressure::Normal, 0), &d, &Policy::default()).unwrap();
        assert_eq!(plan.slots_per_layer, 16);
        assert_eq!(plan.pinned_per_layer, 4);
    }

    #[test]
    fn a_card_with_its_own_memory_keeps_an_eighth_back() {
        let d = qwen4();
        let probe = MemoryProbe {
            unified: false,
            gpu_budget: Some(24 * GIB),
            ..air(7 * GIB, Pressure::Normal, 0)
        };
        let plan = plan_pool(&probe, &d, &Policy::default()).unwrap();
        assert_eq!(plan.budget_bytes, 21 * GIB);
        // Nothing is known about the GPU: the host memory sets the budget.
        let unknown = MemoryProbe {
            gpu_budget: None,
            ..probe
        };
        assert_eq!(
            plan_pool(&unknown, &d, &Policy::default())
                .unwrap()
                .budget_bytes,
            6 * GIB
        );
    }

    #[test]
    fn the_governor_shrinks_on_pressure_and_stops_at_the_floor() {
        let d = qwen4();
        let p = Policy::default();
        let start = air(7 * GIB, Pressure::Normal, 0);
        let plan = plan_pool(&start, &d, &p).unwrap();
        let mut g = Governor::new(&plan, &d, &p, &start);
        assert_eq!((g.slots(), g.min_slots()), (plan.slots_per_layer, 8));
        // Calm and a warning with plenty free: stay.
        assert_eq!(g.advise(&start), None);
        assert_eq!(g.advise(&air(7 * GIB, Pressure::Warn, 0)), None);
        // A warning with little free: a quarter off.
        let low = air(256 * MIB, Pressure::Warn, 0);
        assert_eq!(g.advise(&low), Some(plan.slots_per_layer * 3 / 4));
        // Critical: halve, again and again, down to the floor.
        let critical = air(256 * MIB, Pressure::Critical, 0);
        let mut seen = vec![g.slots()];
        while let Some(next) = g.advise(&critical) {
            assert!(next < *seen.last().unwrap() && next >= 8);
            seen.push(next);
        }
        assert_eq!(g.slots(), 8);
        assert_eq!(g.advise(&critical), None);
        assert!(seen.len() >= 2);
    }

    #[test]
    fn swap_that_other_programs_hold_does_not_stop_the_run() {
        let d = qwen4();
        let p = Policy::default();
        // 5.5 GB of swap from other programs at the start, calm pressure.
        let calm = air(7 * GIB, Pressure::Normal, 5 * GIB + 512 * MIB);
        let with_swap = plan_pool(&calm, &d, &p).unwrap();
        let without = plan_pool(&air(7 * GIB, Pressure::Normal, 0), &d, &p).unwrap();
        // The size comes from the memory that is free, so swap changes nothing.
        assert_eq!(with_swap, without);
        // 30 GB of swap still does not refuse: only the minimum matters.
        assert!(plan_pool(&air(7 * GIB, Pressure::Normal, 30 * GIB), &d, &p).is_ok());
    }

    #[test]
    fn the_governor_shrinks_when_swap_grows_past_the_margin() {
        let d = qwen4();
        let p = Policy::default();
        let base = 5 * GIB + 512 * MIB;
        let start = air(7 * GIB, Pressure::Normal, base);
        let plan = plan_pool(&start, &d, &p).unwrap();
        let mut g = Governor::new(&plan, &d, &p, &start);
        assert_eq!(g.baseline_swap(), base);
        // The level of the start, and growth up to the limit, stay.
        assert_eq!(g.advise(&start), None);
        let near = air(7 * GIB, Pressure::Normal, base + p.swap_growth_limit);
        assert_eq!(g.advise(&near), None);
        // One byte over the limit cuts a quarter and moves the baseline.
        let grown = air(7 * GIB, Pressure::Normal, base + p.swap_growth_limit + 1);
        assert_eq!(g.advise(&grown), Some(plan.slots_per_layer * 3 / 4));
        assert_eq!(g.baseline_swap(), base + p.swap_growth_limit + 1);
        // The same swap level again is no new growth.
        assert_eq!(g.advise(&grown), None);
        // A second jump of a GiB shrinks once more.
        let more = air(7 * GIB, Pressure::Normal, base + GIB + p.swap_growth_limit);
        let after_first = plan.slots_per_layer * 3 / 4;
        assert_eq!(g.advise(&more), Some(after_first * 3 / 4));
        // Swap that falls back is no reason to shrink.
        assert_eq!(g.advise(&air(7 * GIB, Pressure::Normal, 0)), None);
    }

    #[test]
    fn swap_growth_stops_at_the_floor() {
        let d = qwen4();
        let p = Policy::default();
        let start = air(7 * GIB, Pressure::Normal, 0);
        let plan = plan_pool(&start, &d, &p).unwrap();
        let mut g = Governor::new(&plan, &d, &p, &start);
        let mut swap = 0;
        let mut last = g.slots();
        for _ in 0..64 {
            swap += GIB;
            if let Some(next) = g.advise(&air(7 * GIB, Pressure::Normal, swap)) {
                assert!(next < last && next >= 8);
                last = next;
            }
        }
        assert_eq!(g.slots(), 8);
    }

    const VM_STAT: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                               10000.\n\
Pages active:                            200000.\n\
Pages inactive:                           50000.\n\
Pages speculative:                         2000.\n\
Pages throttled:                              0.\n\
Pages wired down:                         90000.\n\
Pages purgeable:                           3000.\n";

    #[test]
    fn vm_stat_counts_the_pages_a_program_can_take() {
        // free + inactive + speculative + purgeable = 65000 pages of 16 KiB.
        assert_eq!(parse_vm_stat(VM_STAT), Some(65_000 * 16_384));
        assert_eq!(parse_vm_stat("nothing useful"), None);
        assert_eq!(
            parse_vm_stat("(page size of 4096 bytes)\nPages free: x.\n"),
            None
        );
    }

    #[test]
    fn swap_usage_is_read_in_its_unit() {
        let text = "total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)";
        assert_eq!(
            parse_swap_usage(text),
            Some((1024.5 * 1024.0 * 1024.0) as u64)
        );
        assert_eq!(
            parse_swap_usage("total = 1.00G  used = 0.00M  free = 1.00G"),
            Some(0)
        );
        assert_eq!(
            parse_swap_usage("total = 1.00G  used = 2.00G  free = 0.00M"),
            Some(2 * GIB)
        );
        assert_eq!(parse_swap_usage("garbage"), None);
        assert_eq!(parse_swap_usage("used = 5X"), None);
    }

    #[test]
    fn macos_pressure_levels_map_to_pressure() {
        assert_eq!(Pressure::from_macos_level(1), Pressure::Normal);
        assert_eq!(Pressure::from_macos_level(2), Pressure::Warn);
        assert_eq!(Pressure::from_macos_level(4), Pressure::Critical);
        assert_eq!(Pressure::from_macos_level(0), Pressure::Normal);
        assert!(Pressure::Critical > Pressure::Warn && Pressure::Warn > Pressure::Normal);
    }

    #[test]
    fn linux_files_are_read() {
        let meminfo = "MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:    8000000 kB\nSwapTotal:  2000000 kB\nSwapFree:  1500000 kB\n";
        assert_eq!(
            parse_meminfo(meminfo),
            Some((16_000_000 * 1024, 8_000_000 * 1024, 500_000 * 1024))
        );
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
        let calm = "some avg10=0.50 avg60=0.10 avg300=0.00 total=1\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
        let warn = "some avg10=25.00 avg60=0.10 avg300=0.00 total=1\nfull avg10=2.00 avg60=0.00 avg300=0.00 total=0\n";
        let critical = "some avg10=60.00 avg60=0.10 avg300=0.00 total=1\nfull avg10=12.00 avg60=0.00 avg300=0.00 total=0\n";
        assert_eq!(parse_pressure_file(calm), Pressure::Normal);
        assert_eq!(parse_pressure_file(warn), Pressure::Warn);
        assert_eq!(parse_pressure_file(critical), Pressure::Critical);
        assert_eq!(parse_pressure_file(""), Pressure::Normal);
    }

    /// The probe of this machine gives numbers that fit together.
    #[test]
    fn the_probe_of_this_machine_is_sane() {
        let Some(p) = probe(None) else {
            return;
        };
        assert!(p.total_ram >= 256 * MIB);
        assert!(p.available_ram <= p.total_ram * 2);
        if p.unified {
            assert_eq!(p.gpu_budget, Some(p.total_ram / 10 * 6));
        }
    }
}
