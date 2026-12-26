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
//! earlier ordering. A pass whose search runs too long is left out, see below.
//!
//! Sizes are padded to the alignment floor.
//! [`ArenaReport::lower_bound_bytes`] is the most padded bytes in use at one
//! time: no plan is smaller, and for some inputs no plan is that small.
//!
//! # Cost
//!
//! The passes run side by side on the cores of the machine. With `n` items in
//! `s` slabs, the pass in order of birth keeps one list of the free ranges, as
//! the items it has to avoid are those in use at the birth: `O(n (log n + s))`,
//! plus the gaps an alignment above the floor makes it pass over.
//!
//! The other passes place items out of the order of time. They keep the ranges
//! taken so far in a segment tree over the birth times, as merged runs in
//! chunks. A search starts above the bytes that are taken all through the
//! lifetime, walks the sets of its `O(log n)` nodes together and passes over the
//! chunks that have no room. That is close to `O(n log² n)` while few ranges have
//! room in one set and none in another, as in the steps of a model, and
//! `O(n² log n)` at worst. So each of these passes has a budget of sets, chunks
//! and runs it may look at. A pass that goes over it is given up and named in
//! [`ArenaReport::given_up`], and the plan is the best of the others; the pass in
//! order of birth always finishes.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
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
    /// What every ordering that finished gave, in [`ArenaOrdering::ALL`] order.
    pub candidates: Vec<ArenaCandidate>,
    /// Orderings that were given up because their search went over its budget,
    /// which bounds the time of a plan: see the module documentation. A step of
    /// 100,000 buffers of a deep transformer in one slab stays within it.
    /// [`ArenaOrdering::BirthTightest`] is never given up.
    pub given_up: Vec<ArenaOrdering>,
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
        for ordering in &self.given_up {
            write!(f, "\n  {ordering:<33} given up: over the search budget")?;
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
    plan_within(items, limits, SEARCH_BUDGET)
}

/// [`plan_arena`] with the search budget of one pass.
fn plan_within(
    items: &[ArenaItem],
    limits: &ArenaLimits,
    budget: u64,
) -> Result<ArenaPlan, ArenaError> {
    let step = Step::new(items, limits)?;
    let (lower_bound_bytes, min_slabs) = step.bounds()?;

    let passes = crate::par::try_map(ArenaOrdering::ALL.to_vec(), |ordering| {
        step.pass(ordering, budget)
    })?;
    let given_up = ArenaOrdering::ALL
        .into_iter()
        .zip(&passes)
        .filter(|(_, pass)| pass.is_none())
        .map(|(ordering, _)| ordering)
        .collect();
    let candidates = passes
        .iter()
        .flatten()
        .map(|pass| pass.candidate(lower_bound_bytes))
        .collect();
    // The first of the smallest. The pass by birth has no budget, so there is
    // always one.
    let kept = passes
        .into_iter()
        .flatten()
        .min_by_key(|pass| (pass.slab_bytes.len(), pass.total))
        .ok_or(ArenaError::Overflow)?;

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
        given_up,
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

    /// Places every item in the order of `ordering`. `None` if the search passed
    /// `budget` and the ordering was given up.
    fn pass(&self, ordering: ArenaOrdering, budget: u64) -> Result<Option<Pass>, ArenaError> {
        let mut order: Vec<usize> = (0..self.jobs.len())
            .filter(|&i| self.jobs[i].size > 0)
            .collect();
        order.sort_unstable_by_key(|&i| ordering.key(&self.items[i], self.jobs[i].size, i));

        // All slabs lie one after the other in one address space.
        let addresses = match ordering {
            ArenaOrdering::BirthTightest => self.place_by_birth(&order).map(Some),
            _ => self.place_in_tree(&order, ordering.gap(), budget),
        }
        .ok_or(ArenaError::Overflow)?;
        let Some(addresses) = addresses else {
            return Ok(None);
        };
        let mut spots = vec![(0, 0); self.jobs.len()];
        let mut slab_bytes = vec![0u64; usize::from(!self.jobs.is_empty())];
        for (i, address) in order.into_iter().zip(addresses) {
            let slab =
                usize::try_from(address / self.capacity).map_err(|_| ArenaError::Overflow)?;
            let offset = address % self.capacity;
            if slab >= slab_bytes.len() {
                slab_bytes.resize(slab + 1, 0);
            }
            slab_bytes[slab] = slab_bytes[slab].max(offset + self.jobs[i].size);
            spots[i] = (slab, offset);
        }
        let total = slab_bytes
            .iter()
            .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
            .ok_or(ArenaError::Overflow)?;
        Ok(Some(Pass {
            ordering,
            spots,
            slab_bytes,
            total,
        }))
    }

    /// The address of each item of `order`. `None` past 64 bits, `Some(None)`
    /// once the searches have looked at more than `budget` sets and runs.
    fn place_in_tree(&self, order: &[usize], gap: Gap, budget: u64) -> Option<Option<Vec<u64>>> {
        let mut tree = Tree::new(self.ticks);
        for (at, &i) in order.iter().enumerate() {
            tree.note_reads(&self.jobs[i], at);
        }
        let mut addresses = Vec::with_capacity(order.len());
        for (at, &i) in order.iter().enumerate() {
            addresses.push(tree.place(&self.jobs[i], at, self.capacity, gap)?);
            if tree.work > budget {
                return Some(None);
            }
        }
        Some(Some(addresses))
    }

    /// [`Step::place_in_tree`] with the smallest gap, for items in order of
    /// birth, those that are not shareable first. What such an item may not use
    /// is what is in use at its birth, so one list of free ranges is enough.
    fn place_by_birth(&self, order: &[usize]) -> Option<Vec<u64>> {
        let mut free = FreeList::new(self.capacity);
        // The items that will die: (death, address, size), the next one on top.
        let mut live = BinaryHeap::new();
        order
            .iter()
            .map(|&i| {
                let (item, job) = (&self.items[i], self.jobs[i]);
                if item.shareable {
                    while let Some(&Reverse((death, address, size))) = live.peek() {
                        if death >= item.birth {
                            break;
                        }
                        live.pop();
                        free.give(address, size);
                    }
                }
                let address = free.take(job.size, job.align)?;
                if item.shareable {
                    live.push(Reverse((item.death, address, job.size)));
                }
                Some(address)
            })
            .collect()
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

/// The most a pass other than the one by birth may search before it is given up,
/// counted in sets, chunks and runs looked at, so that the time of a plan has a
/// bound whatever the items look like.
const SEARCH_BUDGET: u64 = 125_000_000;

/// Half the most runs one chunk of [`Runs`] holds.
const CHUNK: usize = 64;

/// Taken byte ranges `start..end`, sorted, neither overlapping nor touching.
/// They are kept in chunks, so that an insert moves the runs of one chunk and a
/// search passes over a chunk that has no room.
#[derive(Debug, Clone, Default)]
struct Runs(Vec<Chunk>);

/// Some runs that follow each other, at least one.
#[derive(Debug, Clone)]
struct Chunk {
    runs: Vec<(u64, u64)>,
    /// The widest free range between two of its runs.
    room: u64,
}

impl Chunk {
    /// Where its first run starts.
    fn start(&self) -> u64 {
        self.runs.first().map_or(u64::MAX, |run| run.0)
    }

    /// Where its last run ends.
    fn end(&self) -> u64 {
        self.runs.last().map_or(0, |run| run.1)
    }
}

impl Runs {
    /// Adds `start..end`, joining every run it overlaps or touches.
    fn add(&mut self, start: u64, end: u64) {
        // Most ranges go on top of all the runs, which needs no search.
        let above = self.0.len();
        let Some(chunk) = self.0.last_mut() else {
            self.0.push(Chunk {
                runs: vec![(start, end)],
                room: 0,
            });
            return;
        };
        if let Some(top) = chunk.runs.last_mut() {
            if top.1 == start {
                top.1 = end;
                return;
            }
            if top.1 < start {
                chunk.room = chunk.room.max(start - top.1);
                chunk.runs.push((start, end));
                self.settle(above - 1);
                return;
            }
        }
        // The chunks `first..past` hold every run it overlaps or touches. The
        // top run ends above `start`, so there is such a `first`.
        let first = self.0.partition_point(|chunk| chunk.end() < start);
        let past = first + self.0[first..].partition_point(|chunk| chunk.start() <= end);
        let joined = past > first + 1;
        if joined {
            let runs: Vec<_> = self
                .0
                .drain(first + 1..past)
                .flat_map(|chunk| chunk.runs)
                .collect();
            self.0[first].runs.extend(runs);
        }
        let Chunk { runs, room } = &mut self.0[first];
        let from = runs.partition_point(|run| run.1 < start);
        let to = from + runs[from..].partition_point(|run| run.0 <= end);
        // Whether a free range as wide as the widest one goes or gets smaller.
        let lost = runs[from.saturating_sub(1)..runs.len().min(to + 1)]
            .windows(2)
            .any(|pair| pair[1].0 - pair[0].1 == *room);
        if from == to {
            runs.insert(from, (start, end));
        } else {
            runs[from] = (start.min(runs[from].0), end.max(runs[to - 1].1));
            runs.drain(from + 1..to);
        }
        if joined || lost {
            self.measure(first);
        } else {
            // Else only the ranges on the two sides of the run can be wider.
            for pair in runs[from.saturating_sub(1)..runs.len().min(from + 2)].windows(2) {
                *room = (*room).max(pair[1].0 - pair[0].1);
            }
        }
        self.settle(first);
    }

    /// After a change of chunk `index`: joins the next one to it when both are
    /// small and cuts it when it is too long.
    fn settle(&mut self, mut index: usize) {
        let len = self.0[index].runs.len();
        if self
            .0
            .get(index + 1)
            .is_some_and(|next| len + next.runs.len() <= CHUNK)
        {
            let next = self.0.remove(index + 1);
            let chunk = &mut self.0[index];
            chunk.room = chunk.room.max(next.room).max(next.start() - chunk.end());
            chunk.runs.extend(next.runs);
        }
        while self.0[index].runs.len() > 2 * CHUNK {
            let runs = self.0[index].runs.split_off(CHUNK);
            self.0.insert(index + 1, Chunk { runs, room: 0 });
            self.measure(index);
            index += 1;
            self.measure(index);
        }
    }

    /// Sets the room of chunk `index` from its runs.
    fn measure(&mut self, index: usize) {
        let chunk = &mut self.0[index];
        chunk.room = chunk
            .runs
            .windows(2)
            .map(|pair| pair[1].0 - pair[0].1)
            .max()
            .unwrap_or(0);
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
    /// The place in the order of the last item to read each of those sets: no
    /// set has to grow after that.
    whole_read: Vec<usize>,
    part_read: Vec<usize>,
    /// The nodes of the lifetime at hand, and the nodes above them.
    inside: Vec<usize>,
    above: Vec<usize>,
    floors: Floors,
    /// Sets, chunks and runs the searches have looked at.
    work: u64,
}

impl Tree {
    fn new(ticks: usize) -> Self {
        let leaves = ticks.next_power_of_two();
        Self {
            leaves,
            whole: vec![Runs::default(); 2 * leaves],
            part: vec![Runs::default(); 2 * leaves],
            whole_read: vec![0; 2 * leaves],
            part_read: vec![0; 2 * leaves],
            inside: Vec::new(),
            above: Vec::new(),
            floors: Floors::new(ticks),
            work: 0,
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

    /// Notes the sets that the item at `at` in the order will read. Every item
    /// is noted, in order, before the first is placed.
    fn note_reads(&mut self, job: &Job, at: usize) {
        self.split(job.first, job.last);
        for &node in &self.inside {
            self.part_read[node] = at;
        }
        for &node in &self.above {
            self.whole_read[node] = at;
        }
    }

    /// Finds the address of the item at `at` in the order, takes it and returns
    /// it.
    fn place(&mut self, job: &Job, at: usize, capacity: u64, gap: Gap) -> Option<u64> {
        self.split(job.first, job.last);
        // No byte below this one is free for the whole lifetime.
        let floor = self.floors.highest(job.first, job.last);
        let mut probes: Vec<Probe<'_>> = self
            .inside
            .iter()
            .map(|&node| &self.part[node])
            .chain(self.above.iter().map(|&node| &self.whole[node]))
            .filter(|runs| !runs.0.is_empty())
            .map(|runs| Probe::new(runs, floor))
            .collect();
        let address = choose(&mut probes, floor, job, capacity, gap, &mut self.work)?;
        let end = address + job.size;
        for &node in &self.inside {
            if self.whole_read[node] > at {
                self.whole[node].add(address, end);
            }
            if self.part_read[node] > at {
                self.part[node].add(address, end);
            }
        }
        for &node in &self.above {
            if self.part_read[node] > at {
                self.part[node].add(address, end);
            }
        }
        self.floors.raise(job.first, job.last, address, end);
        Some(address)
    }
}

/// The most nodes of [`Floors`] one item may change.
const RAISE_NODES: u32 = 256;

/// For every tick an address below which all bytes are taken at that tick, so
/// that a search can begin at the highest of those of a lifetime. A segment tree
/// over the ticks.
struct Floors {
    leaves: usize,
    /// The lowest and the highest floor among the ticks of each node. Where the
    /// two are equal, the nodes below are not kept up to date.
    range: Vec<(u64, u64)>,
}

impl Floors {
    fn new(ticks: usize) -> Self {
        let leaves = ticks.next_power_of_two();
        Self {
            leaves,
            range: vec![(0, 0); 2 * leaves],
        }
    }

    /// The highest floor among the ticks `first..=last`.
    fn highest(&self, first: usize, last: usize) -> u64 {
        self.highest_in(1, (0, self.leaves - 1), (first, last))
    }

    fn highest_in(&self, node: usize, span: (usize, usize), ticks: (usize, usize)) -> u64 {
        if ticks.1 < span.0 || span.1 < ticks.0 {
            return 0;
        }
        let (low, high) = self.range[node];
        if low == high || (ticks.0 <= span.0 && span.1 <= ticks.1) {
            return high;
        }
        let mid = span.0.midpoint(span.1);
        self.highest_in(2 * node, (span.0, mid), ticks)
            .max(self.highest_in(2 * node + 1, (mid + 1, span.1), ticks))
    }

    /// Sets the floor to `end` at each tick of `first..=last` where it lies in
    /// `start..end`, as the bytes up to `end` are taken there from now on. After
    /// [`RAISE_NODES`] nodes it leaves the rest, as a floor that stays low is
    /// still a floor.
    fn raise(&mut self, first: usize, last: usize, start: u64, end: u64) {
        let mut nodes = RAISE_NODES;
        let span = (0, self.leaves - 1);
        self.raise_in(1, span, (first, last), (start, end), &mut nodes);
    }

    fn raise_in(
        &mut self,
        node: usize,
        span: (usize, usize),
        ticks: (usize, usize),
        bytes: (u64, u64),
        nodes: &mut u32,
    ) {
        let (low, high) = self.range[node];
        let apart = ticks.1 < span.0 || span.1 < ticks.0;
        if apart || high < bytes.0 || low >= bytes.1 || *nodes == 0 {
            return;
        }
        *nodes -= 1;
        let inside = ticks.0 <= span.0 && span.1 <= ticks.1;
        if inside && low >= bytes.0 && high < bytes.1 {
            self.range[node] = (bytes.1, bytes.1);
            return;
        }
        // A leaf has left by one of the two returns.
        if low == high {
            self.range[2 * node] = (low, high);
            self.range[2 * node + 1] = (low, high);
        }
        let mid = span.0.midpoint(span.1);
        self.raise_in(2 * node, (span.0, mid), ticks, bytes, nodes);
        self.raise_in(2 * node + 1, (mid + 1, span.1), ticks, bytes, nodes);
        let (left, right) = (self.range[2 * node], self.range[2 * node + 1]);
        self.range[node] = (left.0.min(right.0), left.1.max(right.1));
    }
}

/// One set of runs being walked upwards.
struct Probe<'a> {
    chunks: &'a [Chunk],
    chunk: usize,
    run: usize,
}

impl<'a> Probe<'a> {
    /// At the first run of `runs` that ends above `from`.
    fn new(runs: &'a Runs, from: u64) -> Self {
        let chunk = runs.0.partition_point(|chunk| chunk.end() <= from);
        let run = runs
            .0
            .get(chunk)
            .map_or(0, |chunk| chunk.runs.partition_point(|run| run.1 <= from));
        Self {
            chunks: &runs.0,
            chunk,
            run,
        }
    }

    /// The lowest address from `from` on with `size` free bytes above it in this
    /// set, leaving the probe on the first run past it. `from` may not fall from
    /// one call to the next.
    fn fit(&mut self, from: u64, size: u64, work: &mut u64) -> u64 {
        let mut at = from;
        *work += 1;
        while let Some(chunk) = self.chunks.get(self.chunk) {
            *work += 1;
            if chunk.end() > at {
                if chunk
                    .start()
                    .checked_sub(at)
                    .is_some_and(|room| room >= size)
                {
                    break;
                }
                if chunk.room >= size {
                    while let Some(&(start, end)) = chunk.runs.get(self.run) {
                        if start.checked_sub(at).is_some_and(|room| room >= size) {
                            return at;
                        }
                        at = at.max(end);
                        self.run += 1;
                        *work += 1;
                    }
                } else {
                    at = chunk.end();
                }
            }
            self.chunk += 1;
            self.run = 0;
        }
        at
    }

    /// Where the run it is on starts, `u64::MAX` past the last one.
    fn next_start(&self) -> u64 {
        self.chunks
            .get(self.chunk)
            .and_then(|chunk| chunk.runs.get(self.run))
            .map_or(u64::MAX, |run| run.0)
    }
}

/// The first range from `from` on that has `size` bytes no set covers: its
/// start and the address of the next taken byte, `u64::MAX` when there is none.
fn free_range(probes: &mut [Probe<'_>], from: u64, size: u64, work: &mut u64) -> (u64, u64) {
    let mut start = from;
    loop {
        let before = start;
        for probe in probes.iter_mut() {
            start = probe.fit(start, size, work);
        }
        if start == before {
            break;
        }
    }
    let end = probes
        .iter()
        .map(Probe::next_start)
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
fn choose(
    probes: &mut [Probe<'_>],
    mut from: u64,
    job: &Job,
    capacity: u64,
    gap: Gap,
    work: &mut u64,
) -> Option<u64> {
    // Length and address of the smallest gap so far that holds the item.
    let mut smallest: Option<(u64, u64)> = None;
    // The lowest free top of a slab that holds it.
    let mut top = None;
    loop {
        let (start, end) = free_range(probes, from, job.size, work);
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

/// The free ranges of the slabs for the pass in order of birth.
struct FreeList {
    capacity: u64,
    /// Every free range, address to length. None crosses a slab end.
    ranges: BTreeMap<u64, u64>,
    /// Those with something above them in their slab, as (length, address).
    gaps: BTreeSet<(u64, u64)>,
    /// The free tops of the slabs, by address.
    tops: BTreeSet<u64>,
    /// Slabs in use.
    slabs: u64,
}

impl FreeList {
    fn new(capacity: u64) -> Self {
        Self {
            capacity,
            ranges: BTreeMap::new(),
            gaps: BTreeSet::new(),
            tops: BTreeSet::new(),
            slabs: 0,
        }
    }

    fn insert(&mut self, address: u64, length: u64) {
        self.ranges.insert(address, length);
        if address % self.capacity + length == self.capacity {
            self.tops.insert(address);
        } else {
            self.gaps.insert((length, address));
        }
    }

    fn remove(&mut self, address: u64) -> Option<u64> {
        let length = self.ranges.remove(&address)?;
        if !self.tops.remove(&address) {
            self.gaps.remove(&(length, address));
        }
        Some(length)
    }

    /// Takes `size` bytes at an offset aligned to `align`: in the smallest gap
    /// that holds them, else at the lowest top, else in a new slab. `None` when
    /// that slab would end past 64 bits.
    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let capacity = self.capacity;
        // The address the bytes get in the free range at `address`, if any.
        let within = |address: u64, length: u64| {
            let offset = address % capacity;
            let aligned = offset.checked_next_multiple_of(align)?;
            let last = aligned.checked_add(size)?;
            (last <= offset + length).then_some((address, length, address - offset + aligned))
        };
        let found = self
            .gaps
            .range((size, 0)..)
            .find_map(|&(length, address)| within(address, length))
            .or_else(|| {
                self.tops
                    .iter()
                    .find_map(|&address| within(address, capacity - address % capacity))
            });
        let (address, length, taken) = match found {
            Some(found) => found,
            None => {
                let address = self.slabs.checked_mul(capacity)?;
                address.checked_add(capacity)?;
                self.slabs += 1;
                (address, capacity, address)
            }
        };
        self.remove(address);
        if taken > address {
            self.insert(address, taken - address);
        }
        if address + length > taken + size {
            self.insert(taken + size, address + length - (taken + size));
        }
        Some(taken)
    }

    /// Frees `size` bytes at `address`, joining the free ranges next to them in
    /// the same slab.
    fn give(&mut self, mut address: u64, size: u64) {
        let mut length = size;
        let below = self.ranges.range(..address).next_back();
        if let Some((&start, &below)) = below {
            if start + below == address && start / self.capacity == address / self.capacity {
                self.remove(start);
                address = start;
                length += below;
            }
        }
        let above = address + length;
        if !above.is_multiple_of(self.capacity) {
            if let Some(above) = self.remove(above) {
                length += above;
            }
        }
        self.insert(address, length);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{plan_within, ArenaItem, ArenaLimits, ArenaOrdering};

    /// A search over its budget leaves the plan to the pass by birth.
    #[test]
    fn a_search_over_budget_is_given_up() {
        let item = |id, birth, death, bytes| ArenaItem {
            id,
            birth,
            death,
            bytes,
            align: 1,
            shareable: true,
        };
        // Two that are in use together, then one that takes the bytes of both.
        let items = [item(0, 0, 1, 256), item(1, 1, 1, 256), item(2, 2, 2, 512)];
        let limits = ArenaLimits::new(1 << 20);
        let plan = plan_within(&items, &limits, 0).unwrap();
        assert_eq!(
            plan.report.given_up,
            [
                ArenaOrdering::SizeLowest,
                ArenaOrdering::SizeTightest,
                ArenaOrdering::LifetimeSizeLowest,
            ]
        );
        assert_eq!(plan.report.ordering, ArenaOrdering::BirthTightest);
        assert_eq!(plan.report.candidates.len(), 1);
        let offsets: Vec<u64> = plan.placements.iter().map(|p| p.offset).collect();
        assert_eq!(offsets, [0, 256, 0]);
        assert_eq!(plan.slab_bytes, [512]);
    }
}
