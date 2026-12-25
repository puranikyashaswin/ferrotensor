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
//! An elastic pool ([`plan_elastic`], [`Governor::elastic`]) also grows: it
//! starts at what is free, gains slots in steps while the machine is calm
//! (normal pressure with memory left over, or a warning with flat swap: a
//! loaded model sits at a warning on macOS), and is halved by critical
//! pressure or by swap that keeps rising under a warning. A size that
//! brought such a shrink is not tried again for a while, so the pool does
//! not swing.
//!
//! The sizing is pure: [`plan_pool`], [`plan_elastic`] and
//! [`Governor::advise`] take a [`MemoryProbe`] and the time as values, so
//! they are tested with made-up machines and clocks.

use crate::q4pack::Q4Pack;
use std::fmt;
use std::time::Duration;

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
    /// Slots per layer an elastic pool gains in one step.
    pub grow_step: usize,
    /// Most slots per layer an elastic pool grows to on a machine whose GPU
    /// shares the memory, unless the memory free at the start already fits
    /// more.
    // On an 8 GB M2 Air 32 slots gave the most tokens per second; 40 were
    // slower and brought critical pressure.
    pub grow_ceiling: usize,
    /// Memory that must stay free after a grow step, on top of the new slots.
    // macOS keeps about 1 GiB free by itself and moves other programs to
    // swap for it, so a margin near 1 GiB is met only for a moment after the
    // load: on an 8 GB M2 Air it held the pool at 16 slots, and 384 MiB let
    // it reach the 24 slots that ran with normal pressure. Under a warning
    // the check is left out: macOS keeps free memory low on purpose, and
    // swap growth is the signal that the pool is too big.
    pub grow_margin: u64,
    /// Swap that keeps rising under a warning for this long halves the pool.
    /// A warning with flat swap is the normal working state of a full but
    /// not overfull 8 GB machine and does not shrink it.
    pub warn_hold: Duration,
    /// The pool grows only when this long has passed since the last grow,
    /// since the last rise of swap and since the last critical reading.
    pub grow_settle: Duration,
    /// The pool does not grow this long after a shrink.
    pub shrink_cooldown: Duration,
    /// How long the size a shrink came from stays out of reach. The time
    /// doubles with each shrink, up to `retry_max`.
    pub retry_after: Duration,
    /// The longest a size stays out of reach.
    pub retry_max: Duration,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            min_slots: 8,
            margin_eighths: 1,
            margin_floor: 768 * MIB,
            swap_growth_limit: 512 * MIB,
            pin_eighths: 4,
            grow_step: 8,
            grow_ceiling: 32,
            grow_margin: 384 * MIB,
            warn_hold: Duration::from_secs(4),
            grow_settle: Duration::from_secs(2),
            shrink_cooldown: Duration::from_secs(20),
            retry_after: Duration::from_secs(60),
            retry_max: Duration::from_secs(480),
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

/// Whether a page pool that holds `held` bytes may be made anew with `wanted`
/// bytes on the machine in `probe`; `slots` is the size per bank asked for.
///
/// # Errors
///
/// [`AdmissionError::CriticalPressure`] when the machine reports critical
/// pressure, and [`AdmissionError::TooLittleMemory`] when the new pool does
/// not fit beside the old one.
pub(crate) fn admit_growth(
    probe: &MemoryProbe,
    policy: &Policy,
    held: u64,
    wanted: u64,
    slots: usize,
) -> Result<(), AdmissionError> {
    let budget = budget(probe, policy)?;
    // The GPU holds the old pool beside the new one until the copies have run.
    // The free memory of the machine leaves the old pool out already.
    let available = probe
        .gpu_budget
        .map_or(budget, |gpu| budget.min(gpu.saturating_sub(held)));
    if wanted > available {
        return Err(AdmissionError::TooLittleMemory {
            needed: wanted,
            available,
            min_slots: slots,
        });
    }
    Ok(())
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

/// How an elastic pool starts and how far it may grow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElasticPlan {
    /// The pool the run starts with.
    pub start: PoolPlan,
    /// Most slots per layer the pool may grow to.
    pub ceiling: usize,
    /// Whether the memory that is free did not fit the smallest pool, and
    /// the run starts with it all the same because the machine itself does.
    pub squeezed: bool,
}

/// The bytes the run could have on this machine with nothing else on it: the
/// memory less the margin, and on a machine whose GPU shares the memory no
/// more than the GPU may hold. `None` for a card with its own memory, whose
/// budget does not depend on what is free.
fn machine_budget(probe: &MemoryProbe, policy: &Policy) -> Option<u64> {
    let ram = probe
        .total_ram
        .saturating_sub(policy.margin(probe.total_ram));
    match (probe.unified, probe.gpu_budget) {
        (true, Some(gpu)) => Some(gpu.min(ram)),
        (false, Some(_)) => None,
        (_, None) => Some(ram),
    }
}

/// Sizes an elastic pool for the machine in `probe`: the pool of
/// [`plan_pool`] to start with, and the slots per layer it may grow to.
///
/// When the memory that is free does not fit the smallest pool, the run
/// starts with the smallest pool all the same, as long as the machine itself
/// could hold it: other programs then give memory up, and the [`Governor`]
/// has nothing to give back. The ceiling is `policy.grow_ceiling` or what
/// the machine itself can hold, whichever is less, and never under the start.
/// A card with its own memory does not grow past its start.
///
/// # Errors
///
/// [`AdmissionError::CriticalPressure`] when the machine reports critical
/// pressure, and [`AdmissionError::TooLittleMemory`] when the machine cannot
/// hold `max(policy.min_slots, top_k)` slots per layer even with nothing
/// else on it.
pub fn plan_elastic(
    probe: &MemoryProbe,
    demand: &Demand,
    policy: &Policy,
) -> Result<ElasticPlan, AdmissionError> {
    let machine = machine_budget(probe, policy);
    let (start, squeezed) = match plan_pool(probe, demand, policy) {
        Ok(plan) => (plan, false),
        Err(AdmissionError::TooLittleMemory {
            needed,
            available,
            min_slots,
        }) if machine.is_some_and(|m| m >= needed) => {
            let pool_bytes = demand.entry_bytes * demand.layers as u64 * min_slots as u64;
            let plan = PoolPlan {
                slots_per_layer: min_slots,
                pinned_per_layer: 0,
                pool_bytes,
                total_bytes: needed,
                budget_bytes: available,
                minimum_bytes: needed,
            };
            (plan, true)
        }
        Err(e) => return Err(e),
    };
    let per_slot = demand.entry_bytes * demand.layers as u64;
    let fixed = demand.dense_bytes + demand.overhead_bytes;
    let ceiling = match machine {
        Some(machine) if probe.unified => {
            let fits = (machine.saturating_sub(fixed) / per_slot) as usize;
            policy.grow_ceiling.min(fits).min(demand.experts)
        }
        _ => 0,
    };
    Ok(ElasticPlan {
        start,
        ceiling: ceiling.max(start.slots_per_layer),
        squeezed,
    })
}

/// Watches the machine while the model runs and says when to shrink the
/// pool and, for an elastic pool, when to grow it.
#[derive(Clone, Copy, Debug)]
pub struct Governor {
    slots: usize,
    min_slots: usize,
    ceiling: usize,
    /// Whether the pool may grow back after a shrink, up to the ceiling.
    grows: bool,
    /// Bytes of one slot in every layer.
    slot_bytes: u64,
    baseline_swap: u64,
    policy: Policy,
    /// When the current run of rising swap under a warning began, and when
    /// the swap rose last.
    rise_since: Option<Duration>,
    last_rise: Option<Duration>,
    /// When the machine last gave a sign of overload: the first look, a rise
    /// of swap, or a critical reading.
    calm_since: Option<Duration>,
    last_grow: Option<Duration>,
    last_shrink: Option<Duration>,
    /// Swap in use at the last look.
    last_swap: u64,
    /// The size the last shrink came from, and until when it is out of reach.
    too_big: Option<(usize, Duration)>,
    /// How long the next shrink keeps its size out of reach.
    retry_after: Duration,
}

impl Governor {
    /// A governor for a pool of `plan.slots_per_layer` slots that never
    /// advises fewer than `max(policy.min_slots, top_k)` and only ever
    /// shrinks it. The swap in `start` is the level that other programs
    /// already hold.
    pub fn new(plan: &PoolPlan, demand: &Demand, policy: &Policy, start: &MemoryProbe) -> Self {
        Self {
            slots: plan.slots_per_layer,
            min_slots: policy.min_slots.max(demand.top_k).min(demand.experts),
            ceiling: plan.slots_per_layer,
            grows: false,
            slot_bytes: demand.entry_bytes * demand.layers as u64,
            baseline_swap: start.swap_used,
            policy: *policy,
            rise_since: None,
            last_rise: None,
            calm_since: None,
            last_grow: None,
            last_shrink: None,
            last_swap: start.swap_used,
            too_big: None,
            retry_after: policy.retry_after,
        }
    }

    /// A governor for the pool of `plan` that also grows it, up to
    /// `plan.ceiling` slots per layer.
    pub fn elastic(
        plan: &ElasticPlan,
        demand: &Demand,
        policy: &Policy,
        start: &MemoryProbe,
    ) -> Self {
        Self {
            ceiling: plan.ceiling,
            grows: true,
            ..Self::new(&plan.start, demand, policy, start)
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

    /// The most slots per layer the governor advises.
    pub fn ceiling(&self) -> usize {
        self.ceiling
    }

    /// The pool size to move to given a new probe taken `at` this long after
    /// the run began, or `None` to stay.
    ///
    /// Critical pressure halves the pool at every look. Swap that rises under
    /// a warning and keeps rising for `warn_hold` halves it too, and again
    /// each time it lasts that long after a shrink; a warning with flat swap
    /// does not shrink the pool, because on macOS a loaded model sits at
    /// warning pressure. Swap that has grown by more than the growth limit
    /// above the baseline cuts a quarter, and the baseline moves up to the
    /// swap now, so that only further growth shrinks the pool again. A pool
    /// at its floor stays.
    ///
    /// An elastic pool under its ceiling gains `grow_step` slots when none of
    /// that holds and the machine is calm: the pressure is normal or a
    /// warning, swap did not rise at this look and not within `grow_settle`,
    /// no critical reading came within `grow_settle`, the last grow is
    /// `grow_settle` ago and the last shrink `shrink_cooldown`. Under normal
    /// pressure the free memory must also hold the new slots and
    /// `grow_margin`; under a warning it is not checked. The size a shrink
    /// came from stays out of reach for `retry_after`, twice as long after
    /// each further shrink up to `retry_max`; until then the pool grows to
    /// one step under it.
    ///
    /// The governor remembers the size it advised; the caller applies it.
    pub fn advise(&mut self, probe: &MemoryProbe, at: Duration) -> Option<usize> {
        let rising = probe.swap_used > self.last_swap;
        self.last_swap = probe.swap_used;
        if rising || probe.pressure == Pressure::Critical {
            self.calm_since = Some(at);
        } else {
            self.calm_since.get_or_insert(at);
        }
        if probe.pressure == Pressure::Warn && rising {
            self.rise_since.get_or_insert(at);
            self.last_rise = Some(at);
        } else if probe.pressure != Pressure::Warn
            || self
                .last_rise
                .is_none_or(|last| at.saturating_sub(last) >= self.policy.warn_hold)
        {
            self.rise_since = None;
        }
        let held = self
            .rise_since
            .is_some_and(|since| at.saturating_sub(since) >= self.policy.warn_hold);
        let grown = probe.swap_used
            > self
                .baseline_swap
                .saturating_add(self.policy.swap_growth_limit);
        let target = match probe.pressure {
            Pressure::Critical => Some(self.slots / 2),
            Pressure::Warn if held => Some(self.slots / 2),
            _ if grown => Some(self.slots * 3 / 4),
            _ => None,
        };
        if grown {
            self.baseline_swap = probe.swap_used;
        }
        match target {
            Some(target) => self.shrink(target.max(self.min_slots), at),
            None if rising => None,
            None => self.grow(probe, at),
        }
    }

    /// Moves down to `target` slots, and keeps the size it leaves out of
    /// reach for a while.
    fn shrink(&mut self, target: usize, at: Duration) -> Option<usize> {
        if target >= self.slots {
            return None;
        }
        // The memory comes back over the next seconds: rising swap counts
        // anew from here before it shrinks the pool again.
        if self.rise_since.is_some() {
            self.rise_since = Some(at);
        }
        // A long calm stretch earns the short wait back.
        let calm = self
            .last_shrink
            .is_none_or(|last| at.saturating_sub(last) >= self.policy.retry_max);
        if calm {
            self.retry_after = self.policy.retry_after;
        }
        self.too_big = Some((self.slots, at.saturating_add(self.retry_after)));
        self.retry_after = self
            .retry_after
            .saturating_mul(2)
            .min(self.policy.retry_max);
        self.last_shrink = Some(at);
        self.slots = target;
        Some(target)
    }

    /// Moves up one step when the machine is calm and has the memory.
    fn grow(&mut self, probe: &MemoryProbe, at: Duration) -> Option<usize> {
        let ago = |then: Option<Duration>| then.map(|then| at.saturating_sub(then));
        let settle = self.policy.grow_settle;
        if !self.grows
            || probe.pressure == Pressure::Critical
            || ago(self.calm_since).is_none_or(|calm| calm < settle)
            || ago(self.last_grow).is_some_and(|last| last < settle)
            || ago(self.last_shrink).is_some_and(|last| last < self.policy.shrink_cooldown)
        {
            return None;
        }
        let mut limit = self.ceiling;
        if let Some((size, until)) = self.too_big {
            if at >= until {
                self.too_big = None;
            } else {
                limit = limit.min(size.saturating_sub(self.policy.grow_step));
            }
        }
        let target = (self.slots + self.policy.grow_step).min(limit);
        if target <= self.slots {
            return None;
        }
        let need = self.slot_bytes * (target - self.slots) as u64 + self.policy.grow_margin;
        // macOS keeps free memory low on purpose, so only a calm reading
        // under normal pressure is held to the free-memory check.
        if probe.pressure == Pressure::Normal && probe.available_ram < need {
            return None;
        }
        self.last_grow = Some(at);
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

    fn secs(s: u64) -> Duration {
        Duration::from_secs(s)
    }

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

    #[test]
    fn a_pool_grows_only_where_the_new_one_fits_beside_the_old() {
        let policy = Policy::default();
        let refused = |needed, available| {
            Err(AdmissionError::TooLittleMemory {
                needed,
                available,
                min_slots: 16,
            })
        };
        // Shared memory: of 2 GiB free, 1 GiB is the margin of an 8 GB machine.
        let shared = air(2 * GIB, Pressure::Normal, 0);
        assert_eq!(admit_growth(&shared, &policy, GIB, GIB, 16), Ok(()));
        assert_eq!(
            admit_growth(&shared, &policy, GIB, GIB + 1, 16),
            refused(GIB + 1, GIB)
        );
        // A card of 8 GiB holds the old pool and the new one at once.
        let card = MemoryProbe {
            unified: false,
            gpu_budget: Some(8 * GIB),
            ..shared
        };
        assert_eq!(admit_growth(&card, &policy, 3 * GIB, 5 * GIB, 16), Ok(()));
        assert_eq!(
            admit_growth(&card, &policy, 3 * GIB + 1, 5 * GIB, 16),
            refused(5 * GIB, 5 * GIB - 1)
        );
        // With a small old pool the margin of the card still holds.
        assert_eq!(
            admit_growth(&card, &policy, 0, 7 * GIB + 1, 16),
            refused(7 * GIB + 1, 7 * GIB)
        );
        let critical = MemoryProbe {
            pressure: Pressure::Critical,
            ..card
        };
        assert_eq!(
            admit_growth(&critical, &policy, 0, 1, 16),
            Err(AdmissionError::CriticalPressure)
        );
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
        assert_eq!(plan.slots_per_layer, 38);
        assert_eq!(g.advise(&start, secs(0)), None);
        assert_eq!(g.advise(&air(7 * GIB, Pressure::Warn, 0), secs(1)), None);
        // A warning with little free memory and flat swap: stay, the
        // machine is at its normal working state.
        let low = air(256 * MIB, Pressure::Warn, 0);
        assert_eq!(g.advise(&low, secs(2)), None);
        // Critical: halve at every look, down to the floor.
        let critical = air(256 * MIB, Pressure::Critical, 0);
        assert_eq!(g.advise(&critical, secs(3)), Some(19));
        assert_eq!(g.advise(&critical, secs(3)), Some(9));
        assert_eq!(g.advise(&critical, secs(3)), Some(8));
        assert_eq!(g.advise(&critical, secs(3)), None);
        assert_eq!(g.slots(), 8);
        // This governor only shrinks: a calm machine does not grow the pool.
        assert_eq!(g.ceiling(), 38);
        assert_eq!(g.advise(&start, secs(600)), None);
        assert_eq!(g.advise(&start, secs(1200)), None);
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
        assert_eq!(g.advise(&start, secs(0)), None);
        let near = air(7 * GIB, Pressure::Normal, base + p.swap_growth_limit);
        assert_eq!(g.advise(&near, secs(1)), None);
        // One byte over the limit cuts a quarter and moves the baseline.
        let grown = air(7 * GIB, Pressure::Normal, base + p.swap_growth_limit + 1);
        assert_eq!(g.advise(&grown, secs(2)), Some(28));
        assert_eq!(g.baseline_swap(), base + p.swap_growth_limit + 1);
        // The same swap level again is no new growth.
        assert_eq!(g.advise(&grown, secs(3)), None);
        // A second jump of a GiB shrinks once more.
        let more = air(7 * GIB, Pressure::Normal, base + GIB + p.swap_growth_limit);
        assert_eq!(g.advise(&more, secs(4)), Some(21));
        // Swap that falls back is no reason to shrink.
        assert_eq!(g.advise(&air(7 * GIB, Pressure::Normal, 0), secs(5)), None);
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
        for look in 0..64 {
            swap += GIB;
            if let Some(next) = g.advise(&air(7 * GIB, Pressure::Normal, swap), secs(look)) {
                assert!(next < last && next >= 8);
                last = next;
            }
        }
        assert_eq!(g.slots(), 8);
    }

    /// An elastic governor on the 8 GB machine that starts with `free` bytes
    /// available and calm pressure.
    fn elastic(free: u64) -> (ElasticPlan, Governor) {
        let (d, p) = (qwen4(), Policy::default());
        let start = air(free, Pressure::Normal, 0);
        let plan = plan_elastic(&start, &d, &p).unwrap();
        (plan, Governor::elastic(&plan, &d, &p, &start))
    }

    /// Free memory that starts the 8 GB machine with 32 slots per layer:
    /// less the 1 GiB margin it holds the 2,304 MiB of the dense core and
    /// the overhead and 32 slots of 67.5 MiB.
    const FREE_FOR_32: u64 = 5500 * MIB;

    #[test]
    fn an_elastic_pool_starts_at_what_is_free_and_may_grow_to_the_ceiling() {
        let (plan, g) = elastic(4 * GIB);
        assert_eq!((plan.start.slots_per_layer, plan.ceiling), (11, 32));
        assert!(!plan.squeezed);
        assert_eq!((g.slots(), g.min_slots(), g.ceiling()), (11, 8, 32));
        // Free memory that already fits more than the ceiling starts there.
        let (roomy, _) = elastic(7 * GIB);
        assert_eq!((roomy.start.slots_per_layer, roomy.ceiling), (38, 38));
        let (exact, _) = elastic(FREE_FOR_32);
        assert_eq!((exact.start.slots_per_layer, exact.ceiling), (32, 32));
    }

    #[test]
    fn an_elastic_pool_starts_at_the_floor_when_little_is_free() {
        let (d, p) = (qwen4(), Policy::default());
        // 1.5 GB free: a fixed plan is refused, the elastic one starts with
        // 8 slots because the machine itself holds them.
        let short = air(GIB + 512 * MIB, Pressure::Normal, 4 * GIB);
        assert!(plan_pool(&short, &d, &p).is_err());
        let plan = plan_elastic(&short, &d, &p).unwrap();
        assert!(plan.squeezed);
        assert_eq!((plan.start.slots_per_layer, plan.ceiling), (8, 32));
        assert_eq!(plan.start.pinned_per_layer, 0);
        assert_eq!(plan.start.pool_bytes, 8 * 40 * d.entry_bytes);
        assert_eq!(
            plan.start.total_bytes,
            2 * GIB + 256 * MIB + 8 * 40 * d.entry_bytes
        );
        // Critical pressure is refused as before.
        assert_eq!(
            plan_elastic(&air(7 * GIB, Pressure::Critical, 0), &d, &p).unwrap_err(),
            AdmissionError::CriticalPressure
        );
        // A 4 GB machine cannot hold the floor even when empty: its GPU
        // share is 2,457 MiB and the floor needs 2,844 MiB.
        let small = MemoryProbe {
            total_ram: 4 * GIB,
            gpu_budget: Some(4 * GIB / 10 * 6),
            ..air(GIB, Pressure::Normal, 0)
        };
        assert!(matches!(
            plan_elastic(&small, &d, &p),
            Err(AdmissionError::TooLittleMemory { min_slots: 8, .. })
        ));
    }

    #[test]
    fn a_card_with_its_own_memory_does_not_grow() {
        let (d, p) = (qwen4(), Policy::default());
        // 4 GiB less an eighth is 3,584 MiB: 18 slots, and that is the ceiling.
        let card = MemoryProbe {
            unified: false,
            gpu_budget: Some(4 * GIB),
            ..air(7 * GIB, Pressure::Normal, 0)
        };
        let plan = plan_elastic(&card, &d, &p).unwrap();
        assert_eq!((plan.start.slots_per_layer, plan.ceiling), (18, 18));
        let mut g = Governor::elastic(&plan, &d, &p, &card);
        for look in 0..30 {
            assert_eq!(g.advise(&card, secs(look)), None);
        }
        // A card too small for the floor is refused whatever the host has.
        let tiny = MemoryProbe {
            gpu_budget: Some(2 * GIB),
            ..card
        };
        assert!(matches!(
            plan_elastic(&tiny, &d, &p),
            Err(AdmissionError::TooLittleMemory { .. })
        ));
    }

    #[test]
    fn a_calm_machine_grows_the_pool_in_steps_of_eight() {
        let (_, mut g) = elastic(4 * GIB);
        let calm = air(4 * GIB, Pressure::Normal, 0);
        let seen: Vec<(u64, usize)> = (0..12)
            .filter_map(|look| g.advise(&calm, secs(look)).map(|slots| (look, slots)))
            .collect();
        // The pressure has to be normal for 2 s, and a step waits 2 s for
        // the one before it. The last step stops at the ceiling.
        assert_eq!(seen, vec![(2, 19), (4, 27), (6, 32)]);
        assert_eq!(g.slots(), 32);
    }

    #[test]
    fn the_pool_grows_under_normal_pressure_only_into_memory_that_is_free() {
        let (_, mut g) = elastic(4 * GIB);
        // Eight slots in 40 layers and the 384 MiB that must stay free.
        let need = 8 * 40 * 1_769_472 + 384 * MIB;
        assert_eq!(need, 968_884_224);
        let short = air(need - 1, Pressure::Normal, 0);
        for look in 0..10 {
            assert_eq!(g.advise(&short, secs(look)), None);
        }
        // Swap that rose stops the step at that look and for 2 s after it.
        let rising = air(need, Pressure::Normal, 64 * MIB);
        assert_eq!(g.advise(&rising, secs(10)), None);
        assert_eq!(g.advise(&rising, secs(11)), None);
        assert_eq!(g.advise(&rising, secs(12)), Some(19));
        // A critical reading stops growth too, and so do the 2 s after it.
        let enough = air(4 * GIB, Pressure::Normal, 64 * MIB);
        assert_eq!(
            g.advise(&air(4 * GIB, Pressure::Critical, 64 * MIB), secs(14)),
            Some(9)
        );
        assert_eq!(g.advise(&enough, secs(15)), None);
        assert_eq!(g.advise(&enough, secs(16)), None);
        // The shrink holds the pool for 20 s, and the 19 slots it came from
        // stay out of reach: the step stops one step under them.
        assert_eq!(g.advise(&enough, secs(33)), None);
        assert_eq!(g.advise(&enough, secs(34)), Some(11));
    }

    #[test]
    fn a_warning_with_flat_swap_grows_the_pool_to_the_ceiling_in_steps() {
        let (_, mut g) = elastic(4 * GIB);
        // Almost no free memory, as on a machine that holds the model: the
        // free-memory check does not apply under a warning.
        let warn = air(100 * MIB, Pressure::Warn, 0);
        let seen: Vec<(u64, usize)> = (0..40)
            .filter_map(|look| g.advise(&warn, secs(look)).map(|slots| (look, slots)))
            .collect();
        // Calm for 2 s, then a step every 2 s up to the ceiling, and the
        // warning that goes on for 40 s does not shrink the pool.
        assert_eq!(seen, vec![(2, 19), (4, 27), (6, 32)]);
        assert_eq!(g.slots(), 32);

        // Under normal pressure the same free memory stops the growth.
        let (_, mut g) = elastic(4 * GIB);
        let normal = air(100 * MIB, Pressure::Normal, 0);
        for look in 0..40 {
            assert_eq!(g.advise(&normal, secs(look)), None);
        }
    }

    #[test]
    fn a_warning_with_rising_swap_halves_the_pool() {
        let (_, mut g) = elastic(FREE_FOR_32);
        let mut swap = 0;
        let seen: Vec<(u64, usize)> = (0..16)
            .filter_map(|look| {
                swap += MIB;
                g.advise(&air(FREE_FOR_32, Pressure::Warn, swap), secs(look))
                    .map(|slots| (look, slots))
            })
            .collect();
        // 4 s of rising swap halve the pool, 4 s more halve it again, and the
        // floor of 8 stays.
        assert_eq!(seen, vec![(4, 16), (8, 8)]);

        // Rising swap that calm interrupts counts from its new start.
        let (_, mut g) = elastic(FREE_FOR_32);
        let warn = |swap| air(FREE_FOR_32, Pressure::Warn, swap * MIB);
        assert_eq!(g.advise(&warn(1), secs(0)), None);
        assert_eq!(
            g.advise(&air(FREE_FOR_32, Pressure::Normal, MIB), secs(3)),
            None
        );
        assert_eq!(g.advise(&warn(2), secs(4)), None);
        assert_eq!(g.advise(&warn(3), secs(7)), None);
        assert_eq!(g.advise(&warn(4), secs(8)), Some(16));

        // Swap that rose once and then stays flat is not a persistent rise.
        let (_, mut g) = elastic(FREE_FOR_32);
        assert_eq!(g.advise(&warn(1), secs(0)), None);
        for look in 1..30 {
            assert_ne!(g.advise(&warn(1), secs(look)), Some(16));
        }
        assert_eq!(g.slots(), 32);
    }

    #[test]
    fn critical_pressure_halves_the_pool_at_every_look() {
        let (_, mut g) = elastic(FREE_FOR_32);
        let critical = air(FREE_FOR_32, Pressure::Critical, 0);
        assert_eq!(g.advise(&critical, secs(0)), Some(16));
        assert_eq!(g.advise(&critical, secs(1)), Some(8));
        assert_eq!(g.advise(&critical, secs(2)), None);
        // Rising swap under a warning after it counts its 4 s anew.
        let warn = |swap| air(FREE_FOR_32, Pressure::Warn, swap * MIB);
        let (_, mut g) = elastic(FREE_FOR_32);
        assert_eq!(g.advise(&critical, secs(3)), Some(16));
        assert_eq!(g.advise(&warn(1), secs(4)), None);
        assert_eq!(g.advise(&warn(2), secs(6)), None);
        assert_eq!(g.advise(&warn(3), secs(8)), Some(8));
    }

    #[test]
    fn a_size_that_brought_rising_swap_is_tried_again_later_and_less_often() {
        let (_, mut g) = elastic(FREE_FOR_32);
        let warn = |swap| air(FREE_FOR_32, Pressure::Warn, swap * MIB);
        let calm = |swap| air(FREE_FOR_32, Pressure::Normal, swap * MIB);
        assert_eq!(g.advise(&warn(1), secs(0)), None);
        assert_eq!(g.advise(&warn(2), secs(4)), Some(16));
        // No growth in the 20 s after the shrink.
        assert_eq!(g.advise(&calm(2), secs(5)), None);
        assert_eq!(g.advise(&calm(2), secs(23)), None);
        // Then one step, to 8 under the size that brought the rise.
        assert_eq!(g.advise(&calm(2), secs(24)), Some(24));
        assert_eq!(g.advise(&calm(2), secs(30)), None);
        assert_eq!(g.advise(&calm(2), secs(63)), None);
        // 60 s after the shrink 32 slots are tried again.
        assert_eq!(g.advise(&calm(2), secs(64)), Some(32));
        // They bring the rise back: the next try waits 120 s.
        assert_eq!(g.advise(&warn(3), secs(65)), None);
        assert_eq!(g.advise(&warn(4), secs(69)), Some(16));
        assert_eq!(g.advise(&calm(4), secs(70)), None);
        assert_eq!(g.advise(&calm(4), secs(89)), Some(24));
        assert_eq!(g.advise(&calm(4), secs(188)), None);
        assert_eq!(g.advise(&calm(4), secs(189)), Some(32));
        // And after a third rise 240 s.
        assert_eq!(g.advise(&warn(5), secs(190)), None);
        assert_eq!(g.advise(&warn(6), secs(194)), Some(16));
        assert_eq!(g.advise(&calm(6), secs(195)), None);
        assert_eq!(g.advise(&calm(6), secs(214)), Some(24));
        assert_eq!(g.advise(&calm(6), secs(433)), None);
        assert_eq!(g.advise(&calm(6), secs(434)), Some(32));
    }

    #[test]
    fn a_shrink_after_a_long_calm_waits_the_short_time_again() {
        let (_, mut g) = elastic(FREE_FOR_32);
        let warn = |swap| air(FREE_FOR_32, Pressure::Warn, swap * MIB);
        let calm = |swap| air(FREE_FOR_32, Pressure::Normal, swap * MIB);
        assert_eq!(g.advise(&warn(1), secs(0)), None);
        assert_eq!(g.advise(&warn(2), secs(4)), Some(16));
        assert_eq!(g.advise(&calm(2), secs(5)), None);
        assert_eq!(g.advise(&calm(2), secs(24)), Some(24));
        assert_eq!(g.advise(&calm(2), secs(64)), Some(32));
        // 480 s without a shrink, then rising swap: 60 s again, not 120 s.
        assert_eq!(g.advise(&warn(3), secs(600)), None);
        assert_eq!(g.advise(&warn(4), secs(604)), Some(16));
        assert_eq!(g.advise(&calm(4), secs(605)), None);
        assert_eq!(g.advise(&calm(4), secs(624)), Some(24));
        assert_eq!(g.advise(&calm(4), secs(663)), None);
        assert_eq!(g.advise(&calm(4), secs(664)), Some(32));
    }

    #[test]
    fn swap_that_grows_takes_a_quarter_off_an_elastic_pool_and_stops_its_growth() {
        let (_, mut g) = elastic(FREE_FOR_32);
        let limit = Policy::default().swap_growth_limit;
        let grown = air(FREE_FOR_32, Pressure::Normal, limit + 1);
        assert_eq!(g.advise(&grown, secs(0)), Some(24));
        assert_eq!(g.baseline_swap(), limit + 1);
        // The swap stays: after the 20 s the pool has no step to take, since
        // 32 slots are out of reach for 60 s.
        assert_eq!(g.advise(&grown, secs(30)), None);
        assert_eq!(g.advise(&grown, secs(59)), None);
        assert_eq!(g.advise(&grown, secs(60)), Some(32));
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
