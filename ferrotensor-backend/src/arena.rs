//! Offline planning of where the temporary buffers of a step live.
//!
//! [`plan_arena`] takes the size and lifetime of every buffer of one step and
//! gives each of them a slab and an offset in it: one slab when everything fits
//! in the largest buffer the device makes, and as few as it can otherwise. Two
//! buffers use the same bytes only when their lifetimes do not overlap. This is
//! host code that makes no GPU object: the same items and limits give the same
//! plan.
//!
//! ```
//! use ferrotensor_backend::{plan_arena, ArenaItem, ArenaLimits};
//!
//! # fn main() -> Result<(), ferrotensor_backend::ArenaError> {
//! let item = |id, birth, death| ArenaItem {
//!     id,
//!     birth,
//!     death,
//!     bytes: 1024,
//!     align: 4,
//!     shareable: true,
//! };
//! // 0 and 1 are in use together; 2 is born after 0 died and takes its bytes.
//! let items = [item(0, 0, 2), item(1, 1, 4), item(2, 3, 5)];
//! let plan = plan_arena(&items, &ArenaLimits::new(1 << 30))?;
//! assert_eq!(plan.slab_bytes, [2048]);
//! assert_eq!(plan.placements[2].offset, plan.placements[0].offset);
//! # Ok(())
//! # }
//! ```
//!
//! # Lifetimes
//!
//! Birth and death are positions on one clock, such as a count of the buffers
//! handed out and given back. Lifetimes are closed: an item is in use at its
//! birth and still at its death, so another item may take its bytes only when
//! it is born strictly after that death.
//!
//! An item that is not [`shareable`](ArenaItem::shareable) keeps its bytes for
//! the whole step. That is for buffers the host fills, such as uploads: the
//! write can land before GPU work that was recorded earlier has run.
//!
//! # Method
//!
//! This is offline dynamic storage allocation, which is NP-hard, so the plan is
//! the best of a few greedy passes. A pass places the items one at a time in the
//! order of an [`ArenaOrdering`], each in the space left free by the items it
//! overlaps in time: at the lowest offset that holds it, or in the smallest gap
//! that holds it. Items that are not shareable go first, at the bottom. The
//! pass with the fewest slabs, then the fewest bytes, is kept; a tie goes to the
//! earlier ordering.
//!
//! Sizes are padded to the alignment floor.
//! [`ArenaReport::lower_bound_bytes`] is the most padded bytes in use at one
//! time: no plan is smaller, and for some inputs no plan is that small.
//!
//! # Cost
//!
//! With `n` items, a pass keeps the ranges taken so far in a segment tree over
//! the birth times, as merged runs. Placing an item walks the runs of
//! `O(log n)` nodes up to the offset it gets. A pass is about `O(n log² n)`
//! while the runs stay few, as they do when a plan is dense, and
//! `O(n² log n)` at worst.

use std::fmt;

/// The alignment floor of [`ArenaLimits::new`], in bytes. It is the largest
/// `min_storage_buffer_offset_alignment` a WebGPU device may ask for, so a plan
/// made with it binds on every device.
pub const ARENA_ALIGNMENT: u64 = 256;

/// One temporary buffer of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArenaItem {
    /// The caller's name for the buffer, copied into its [`ArenaPlacement`]. It
    /// also breaks ties, so with unique ids the plan does not depend on the
    /// order of the items.
    pub id: u64,
    /// Where on the clock of the step the buffer is first in use.
    pub birth: u64,
    /// Where it is last in use: `birth` or later.
    pub death: u64,
    /// Size in bytes. An item of no bytes takes no space.
    pub bytes: u64,
    /// Alignment its offset needs, a power of two. The floor of the
    /// [`ArenaLimits`] applies as well.
    pub align: u64,
    /// Whether other items may use its bytes while it is not in use. `false`
    /// for a buffer the host fills.
    pub shareable: bool,
}

/// What a plan has to respect on its device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaLimits {
    /// Lowest alignment of every offset, a power of two. Sizes are padded to a
    /// multiple of it, so every slab is one too.
    pub min_alignment: u64,
    /// The largest buffer to make, in bytes, from the device limits
    /// (`max_buffer_size`). A slab is at most this, rounded down to a multiple
    /// of `min_alignment`.
    pub max_buffer_bytes: u64,
}

impl ArenaLimits {
    /// Slabs of at most `max_buffer_bytes` with the [`ARENA_ALIGNMENT`] floor.
    pub const fn new(max_buffer_bytes: u64) -> Self {
        Self {
            min_alignment: ARENA_ALIGNMENT,
            max_buffer_bytes,
        }
    }
}

/// The order in which a pass places the items, and how it picks among the free
/// ranges. Items that are not shareable come first in every ordering. Ties go
/// to the longer life, then the earlier birth, then the lower id; the ordering
/// by birth looks at size before life, and the one by size times life at size
/// before birth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaOrdering {
    /// Largest first, each at the lowest free offset.
    SizeLowest,
    /// Largest first, each in the smallest gap that holds it: "greedy by size
    /// for offset calculation" of Pisarchyk and Lee, *Efficient Memory
    /// Management for Deep Neural Net Inference* (2020).
    SizeTightest,
    /// In order of birth, each in the smallest gap that holds it.
    BirthTightest,
    /// Largest product of size and length of life first, each at the lowest
    /// free offset.
    LifetimeSizeLowest,
}

impl ArenaOrdering {
    /// Every ordering, in the order they are tried. A tie goes to the earlier.
    pub const ALL: [Self; 4] = [
        Self::SizeLowest,
        Self::SizeTightest,
        Self::BirthTightest,
        Self::LifetimeSizeLowest,
    ];

    fn gap(self) -> Gap {
        match self {
            Self::SizeLowest | Self::LifetimeSizeLowest => Gap::Lowest,
            Self::SizeTightest | Self::BirthTightest => Gap::Tightest,
        }
    }

    /// The sort key of an item of `size` padded bytes, `index`-th in the input.
    fn key(self, item: &ArenaItem, size: u64, index: usize) -> SortKey {
        let life = item.death - item.birth;
        let (first, second, third) = match self {
            Self::SizeLowest | Self::SizeTightest => {
                (u128::from(u64::MAX - size), u64::MAX - life, item.birth)
            }
            Self::BirthTightest => (u128::from(item.birth), u64::MAX - size, u64::MAX - life),
            Self::LifetimeSizeLowest => {
                let area = u128::from(size) * (u128::from(life) + 1);
                (u128::MAX - area, u64::MAX - size, item.birth)
            }
        };
        (item.shareable, first, second, third, item.id, index)
    }
}

impl fmt::Display for ArenaOrdering {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::SizeLowest => "by size, lowest offset",
            Self::SizeTightest => "by size, smallest gap",
            Self::BirthTightest => "by birth, smallest gap",
            Self::LifetimeSizeLowest => "by size times life, lowest offset",
        })
    }
}

/// Which free range of the right size a pass takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gap {
    /// The lowest one.
    Lowest,
    /// The smallest one with something above it in the same slab; the free top
    /// of a slab only when no gap holds the item.
    Tightest,
}

/// Shareable or not, three ordering-dependent values, then id and input index.
type SortKey = (bool, u128, u64, u64, u64, usize);

/// Where one item lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaPlacement {
    /// The item's [`ArenaItem::id`].
    pub id: u64,
    /// Index of its slab in [`ArenaPlan::slab_bytes`].
    pub slab: usize,
    /// Bytes from the start of the slab.
    pub offset: u64,
}

/// What one ordering made of the items.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArenaCandidate {
    /// The ordering.
    pub ordering: ArenaOrdering,
    /// Slabs it used.
    pub slabs: usize,
    /// Bytes of all its slabs.
    pub arena_bytes: u64,
    /// The lower bound divided by `arena_bytes`, 1 when both are 0.
    pub utilization: f64,
}

/// How good a plan is.
#[derive(Debug, Clone, PartialEq)]
pub struct ArenaReport {
    /// Items planned.
    pub items: usize,
    /// How many of them are not shareable.
    pub unshareable_items: usize,
    /// Slabs of the plan.
    pub slabs: usize,
    /// No plan has fewer slabs: the padded bytes in use at one time divided by
    /// the slab size, or the number of items over half a slab in use at one
    /// time, whichever is more. A plan may need more than this.
    pub min_slabs: usize,
    /// The most padded bytes in use at one time. No plan is smaller.
    pub lower_bound_bytes: u64,
    /// Bytes of all slabs.
    pub arena_bytes: u64,
    /// `lower_bound_bytes / arena_bytes`, 1 when both are 0.
    pub utilization: f64,
    /// The ordering whose plan was kept.
    pub ordering: ArenaOrdering,
    /// What every ordering gave, in [`ArenaOrdering::ALL`] order.
    pub candidates: Vec<ArenaCandidate>,
}

impl fmt::Display for ArenaReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "arena: {} items ({} not shareable), {} bytes in {} slab(s) (at least {}), \
             lower bound {} bytes, {:.1}% used",
            self.items,
            self.unshareable_items,
            self.arena_bytes,
            self.slabs,
            self.min_slabs,
            self.lower_bound_bytes,
            100.0 * self.utilization,
        )?;
        for c in &self.candidates {
            write!(
                f,
                "\n  {:<33} {:>5.1}% used, {} bytes in {} slab(s){}",
                c.ordering,
                100.0 * c.utilization,
                c.arena_bytes,
                c.slabs,
                if c.ordering == self.ordering {
                    ", kept"
                } else {
                    ""
                },
            )?;
        }
        Ok(())
    }
}

/// What [`plan_arena`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct ArenaPlan {
    /// One placement per item, in the order of the items. An item of no bytes
    /// is at offset 0 of slab 0.
    pub placements: Vec<ArenaPlacement>,
    /// Size of each slab in bytes, a multiple of the alignment floor. There is
    /// at least one slab when there is at least one item.
    pub slab_bytes: Vec<u64>,
    /// How good the plan is.
    pub report: ArenaReport,
}

/// Why there is no plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArenaError {
    /// An item does not fit in the largest slab.
    ItemTooLarge {
        /// The item's id.
        id: u64,
        /// Its size.
        bytes: u64,
        /// The largest slab the limits allow.
        largest: u64,
    },
    /// An item dies before it is born.
    DeathBeforeBirth {
        /// The item's id.
        id: u64,
        /// Its birth.
        birth: u64,
        /// Its death.
        death: u64,
    },
    /// An alignment is not a power of two.
    BadAlignment {
        /// The item's id, or `None` for the floor of the limits.
        id: Option<u64>,
        /// The alignment.
        align: u64,
    },
    /// A total of bytes does not fit in 64 bits.
    Overflow,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ItemTooLarge { id, bytes, largest } => write!(
                f,
                "cannot plan the arena: item {id} has {bytes} bytes, \
                 more than the largest slab of {largest}"
            ),
            Self::DeathBeforeBirth { id, birth, death } => write!(
                f,
                "cannot plan the arena: item {id} dies at {death}, before its birth at {birth}"
            ),
            Self::BadAlignment {
                id: Some(id),
                align,
            } => write!(
                f,
                "cannot plan the arena: alignment {align} of item {id} is not a power of two"
            ),
            Self::BadAlignment { id: None, align } => write!(
                f,
                "cannot plan the arena: the alignment floor {align} is not a power of two"
            ),
            Self::Overflow => write!(
                f,
                "cannot plan the arena: a total of bytes does not fit in 64 bits"
            ),
        }
    }
}

impl std::error::Error for ArenaError {}

/// Gives every item a slab and an offset, so that no two items that are in use
/// at the same time share a byte. See the [module docs](self) for the rules and
/// the method.
///
/// # Errors
///
/// [`ArenaError`] when an alignment is not a power of two, an item dies before
/// its birth or does not fit in a slab, or a total of bytes overflows.
pub fn plan_arena(items: &[ArenaItem], limits: &ArenaLimits) -> Result<ArenaPlan, ArenaError> {
    let step = Step::new(items, limits)?;
    let (lower_bound_bytes, min_slabs) = step.bounds()?;

    let mut kept = step.pass(ArenaOrdering::ALL[0])?;
    let mut candidates = vec![kept.candidate(lower_bound_bytes)];
    for &ordering in &ArenaOrdering::ALL[1..] {
        let pass = step.pass(ordering)?;
        candidates.push(pass.candidate(lower_bound_bytes));
        if (pass.slab_bytes.len(), pass.total) < (kept.slab_bytes.len(), kept.total) {
            kept = pass;
        }
    }

    let report = ArenaReport {
        items: items.len(),
        unshareable_items: items.iter().filter(|item| !item.shareable).count(),
        slabs: kept.slab_bytes.len(),
        min_slabs,
        lower_bound_bytes,
        arena_bytes: kept.total,
        utilization: ratio(lower_bound_bytes, kept.total),
        ordering: kept.ordering,
        candidates,
    };
    let placements = items
        .iter()
        .zip(&kept.spots)
        .map(|(item, &(slab, offset))| ArenaPlacement {
            id: item.id,
            slab,
            offset,
        })
        .collect();
    Ok(ArenaPlan {
        placements,
        slab_bytes: kept.slab_bytes,
        report,
    })
}

/// `part / whole`, 1 when `whole` is 0.
fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        1.0
    } else {
        part as f64 / whole as f64
    }
}

/// An item as the passes see it.
#[derive(Debug, Clone, Copy)]
struct Job {
    /// Bytes it takes: its size padded to the alignment floor.
    size: u64,
    /// Alignment of its offset, the floor included.
    align: u64,
    /// First and last tick at which it is in use, where tick `t` is the `t`-th
    /// distinct birth. An item that is not shareable is in use at all of them.
    first: usize,
    last: usize,
}

/// The items, checked and put on the ticks.
struct Step<'a> {
    items: &'a [ArenaItem],
    jobs: Vec<Job>,
    /// Number of ticks, at least 1.
    ticks: usize,
    /// Largest slab.
    capacity: u64,
}

impl<'a> Step<'a> {
    fn new(items: &'a [ArenaItem], limits: &ArenaLimits) -> Result<Self, ArenaError> {
        let floor = limits.min_alignment;
        if !floor.is_power_of_two() {
            return Err(ArenaError::BadAlignment {
                id: None,
                align: floor,
            });
        }
        let capacity = limits.max_buffer_bytes - limits.max_buffer_bytes % floor;
        for item in items {
            if !item.align.is_power_of_two() {
                return Err(ArenaError::BadAlignment {
                    id: Some(item.id),
                    align: item.align,
                });
            }
            if item.death < item.birth {
                return Err(ArenaError::DeathBeforeBirth {
                    id: item.id,
                    birth: item.birth,
                    death: item.death,
                });
            }
            if item.bytes > capacity {
                return Err(ArenaError::ItemTooLarge {
                    id: item.id,
                    bytes: item.bytes,
                    largest: capacity,
                });
            }
        }
        // Two lifetimes overlap exactly when the later of the two births is in
        // both, so the birth times are the only times that need a look.
        let mut births: Vec<u64> = items
            .iter()
            .filter(|item| item.shareable && item.bytes > 0)
            .map(|item| item.birth)
            .collect();
        births.sort_unstable();
        births.dedup();
        let ticks = births.len().max(1);
        let jobs = items
            .iter()
            .map(|item| {
                // Cannot fail: a size is at most the capacity, which is a
                // multiple of the floor.
                let size = item
                    .bytes
                    .checked_next_multiple_of(floor)
                    .ok_or(ArenaError::Overflow)?;
                let (first, last) = if !item.shareable {
                    (0, ticks - 1)
                } else if size == 0 {
                    (0, 0)
                } else {
                    (
                        births.partition_point(|&birth| birth < item.birth),
                        births.partition_point(|&birth| birth <= item.death) - 1,
                    )
                };
                Ok(Job {
                    size,
                    align: item.align.max(floor),
                    first,
                    last,
                })
            })
            .collect::<Result<_, ArenaError>>()?;
        Ok(Self {
            items,
            jobs,
            ticks,
            capacity,
        })
    }

    /// The most bytes in use at one tick, and the fewest slabs a plan can have.
    fn bounds(&self) -> Result<(u64, usize), ArenaError> {
        // Changes of the bytes in use, and of the number of items over half a
        // slab, at each tick.
        let mut bytes = vec![0i128; self.ticks + 1];
        let mut halves = vec![0isize; self.ticks + 1];
        for job in self.jobs.iter().filter(|job| job.size > 0) {
            bytes[job.first] += i128::from(job.size);
            bytes[job.last + 1] -= i128::from(job.size);
            if job.size > self.capacity / 2 {
                halves[job.first] += 1;
                halves[job.last + 1] -= 1;
            }
        }
        let (mut live, mut peak, mut big, mut most_big) = (0, 0, 0, 0);
        for (change, halves) in bytes.iter().zip(&halves) {
            live += change;
            big += halves;
            peak = peak.max(live);
            most_big = most_big.max(big);
        }
        let peak = u64::try_from(peak).map_err(|_| ArenaError::Overflow)?;
        let min_slabs = if peak == 0 {
            usize::from(!self.items.is_empty())
        } else {
            let by_bytes =
                usize::try_from(peak.div_ceil(self.capacity)).map_err(|_| ArenaError::Overflow)?;
            by_bytes.max(most_big.unsigned_abs())
        };
        Ok((peak, min_slabs))
    }

    /// Places every item in the order of `ordering`.
    fn pass(&self, ordering: ArenaOrdering) -> Result<Pass, ArenaError> {
        let mut order: Vec<usize> = (0..self.jobs.len())
            .filter(|&i| self.jobs[i].size > 0)
            .collect();
        order.sort_unstable_by_key(|&i| ordering.key(&self.items[i], self.jobs[i].size, i));

        let mut tree = Tree::new(self.ticks);
        let mut spots = vec![(0, 0); self.jobs.len()];
        let mut slab_bytes = vec![0u64; usize::from(!self.jobs.is_empty())];
        for i in order {
            let job = self.jobs[i];
            // All slabs lie one after the other in one address space.
            let address = tree
                .place(&job, self.capacity, ordering.gap())
                .ok_or(ArenaError::Overflow)?;
            let slab =
                usize::try_from(address / self.capacity).map_err(|_| ArenaError::Overflow)?;
            let offset = address % self.capacity;
            if slab >= slab_bytes.len() {
                slab_bytes.resize(slab + 1, 0);
            }
            slab_bytes[slab] = slab_bytes[slab].max(offset + job.size);
            spots[i] = (slab, offset);
        }
        let total = slab_bytes
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .ok_or(ArenaError::Overflow)?;
        Ok(Pass {
            ordering,
            spots,
            slab_bytes,
            total,
        })
    }
}

/// The plan of one ordering.
struct Pass {
    ordering: ArenaOrdering,
    /// Slab and offset of each item.
    spots: Vec<(usize, u64)>,
    slab_bytes: Vec<u64>,
    total: u64,
}

impl Pass {
    fn candidate(&self, lower_bound_bytes: u64) -> ArenaCandidate {
        ArenaCandidate {
            ordering: self.ordering,
            slabs: self.slab_bytes.len(),
            arena_bytes: self.total,
            utilization: ratio(lower_bound_bytes, self.total),
        }
    }
}

/// Taken byte ranges `start..end`, sorted, neither overlapping nor touching.
#[derive(Debug, Clone, Default)]
struct Runs(Vec<(u64, u64)>);

impl Runs {
    /// Adds `start..end`, joining every run it overlaps or touches.
    fn add(&mut self, start: u64, end: u64) {
        let first = self.0.partition_point(|run| run.1 < start);
        let past = first + self.0[first..].partition_point(|run| run.0 <= end);
        if first == past {
            self.0.insert(first, (start, end));
        } else {
            self.0[first] = (start.min(self.0[first].0), end.max(self.0[past - 1].1));
            self.0.drain(first + 1..past);
        }
    }
}

/// The ranges taken so far, findable by time: a segment tree over the ticks. A
/// lifetime is split into the nodes that make it up; its range goes into the
/// `whole` set of those nodes and into the `part` set of them and of every node
/// above them. A range that clashes with a lifetime is then in the `part` set
/// of one of its own nodes or in the `whole` set of a node above them.
struct Tree {
    leaves: usize,
    whole: Vec<Runs>,
    part: Vec<Runs>,
    /// The nodes of the lifetime at hand, and the nodes above them.
    inside: Vec<usize>,
    above: Vec<usize>,
}

impl Tree {
    fn new(ticks: usize) -> Self {
        let leaves = ticks.next_power_of_two();
        Self {
            leaves,
            whole: vec![Runs::default(); 2 * leaves],
            part: vec![Runs::default(); 2 * leaves],
            inside: Vec::new(),
            above: Vec::new(),
        }
    }

    /// Fills `inside` with the nodes that make up the ticks `first..=last` and
    /// `above` with the nodes over them.
    fn split(&mut self, first: usize, last: usize) {
        let leaves = self.leaves;
        self.inside.clear();
        self.above.clear();
        let (mut low, mut high) = (first + leaves, last + leaves + 1);
        while low < high {
            if low % 2 == 1 {
                self.inside.push(low);
                low += 1;
            }
            if high % 2 == 1 {
                high -= 1;
                self.inside.push(high);
            }
            low /= 2;
            high /= 2;
        }
        // A node above one of those lies on the way from `first` or `last` to
        // the root and reaches outside the lifetime.
        let (mut left, mut right) = (first + leaves, last + leaves);
        let mut width = 1;
        while left > 0 {
            let reaches_out = |node: usize| {
                let start = node * width - leaves;
                start < first || start + width - 1 > last
            };
            if reaches_out(left) {
                self.above.push(left);
            }
            if right != left && reaches_out(right) {
                self.above.push(right);
            }
            left /= 2;
            right /= 2;
            width *= 2;
        }
    }

    /// Finds the address of a new item, takes it and returns it.
    fn place(&mut self, job: &Job, capacity: u64, gap: Gap) -> Option<u64> {
        self.split(job.first, job.last);
        let mut probes: Vec<Probe<'_>> = self
            .inside
            .iter()
            .map(|&node| &self.part[node])
            .chain(self.above.iter().map(|&node| &self.whole[node]))
            .filter(|runs| !runs.0.is_empty())
            .map(|runs| Probe {
                runs: &runs.0,
                next: 0,
            })
            .collect();
        let address = choose(&mut probes, job, capacity, gap)?;
        let end = address + job.size;
        for &node in &self.inside {
            self.whole[node].add(address, end);
            self.part[node].add(address, end);
        }
        for &node in &self.above {
            self.part[node].add(address, end);
        }
        Some(address)
    }
}

/// One set of runs being walked upwards.
struct Probe<'a> {
    runs: &'a [(u64, u64)],
    next: usize,
}

/// The first range at or after `from` that no set covers: its start and the
/// address of the next taken byte, `u64::MAX` when there is none.
fn free_range(probes: &mut [Probe<'_>], from: u64) -> (u64, u64) {
    let mut start = from;
    loop {
        let before = start;
        for probe in probes.iter_mut() {
            while let Some(&(run_start, run_end)) = probe.runs.get(probe.next) {
                if run_start > start {
                    break;
                }
                start = start.max(run_end);
                probe.next += 1;
            }
        }
        if start == before {
            break;
        }
    }
    let end = probes
        .iter()
        .filter_map(|probe| probe.runs.get(probe.next))
        .map(|run| run.0)
        .min()
        .unwrap_or(u64::MAX);
    (start, end)
}

/// The parts of the free range `start..end` a buffer can lie in, as it may not
/// cross a slab boundary: what is left of the slab `start` is in, the slab
/// after it and the beginning of the slab `end` is in. Whole slabs between the
/// last two add nothing.
fn slab_parts(start: u64, end: u64, capacity: u64) -> [Option<(u64, u64)>; 3] {
    let first_end = (start - start % capacity).saturating_add(capacity);
    let first = Some((start, end.min(first_end)));
    if end <= first_end {
        return [first, None, None];
    }
    let second_end = first_end.saturating_add(capacity);
    let second = Some((first_end, end.min(second_end)));
    if end <= second_end || end == u64::MAX {
        return [first, second, None];
    }
    let last_start = end - end % capacity;
    let third = (last_start >= second_end && last_start < end).then_some((last_start, end));
    [first, second, third]
}

/// The address an item takes: `job.size` free bytes within one slab, at an
/// offset in the slab that has the item's alignment.
fn choose(probes: &mut [Probe<'_>], job: &Job, capacity: u64, gap: Gap) -> Option<u64> {
    let mut from = 0;
    // Length and address of the smallest gap so far that holds the item.
    let mut smallest: Option<(u64, u64)> = None;
    // The lowest free top of a slab that holds it.
    let mut top = None;
    loop {
        let (start, end) = free_range(probes, from);
        for (low, high) in slab_parts(start, end, capacity).into_iter().flatten() {
            let slab = low - low % capacity;
            let Some(offset) = (low - slab).checked_next_multiple_of(job.align) else {
                continue;
            };
            if !offset
                .checked_add(job.size)
                .is_some_and(|last| last <= high - slab)
            {
                continue;
            }
            let address = slab + offset;
            if gap == Gap::Lowest {
                return Some(address);
            }
            let length = high - low;
            if high - slab == capacity {
                top.get_or_insert(address);
            } else if length == job.size {
                return Some(address);
            } else if smallest.is_none_or(|(best, _)| length < best) {
                smallest = Some((length, address));
            }
        }
        if end == u64::MAX {
            break;
        }
        from = end;
    }
    smallest.map(|(_, address)| address).or(top)
}
