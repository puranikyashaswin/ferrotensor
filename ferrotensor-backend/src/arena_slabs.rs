//! Planning a step in which some buffers may not live in one GPU buffer.
//!
//! wgpu counts a read-write storage binding as an exclusive use of the whole
//! buffer, so a kernel cannot read one range of a buffer while it writes
//! another, and a copy cannot have one buffer at both ends. [`plan_arena_apart`]
//! takes the pairs of items that meet like that and puts the two of a pair in
//! different slabs. Within a slab the offsets are those of
//! [`plan_arena`](crate::plan_arena).
//!
//! ```
//! use ferrotensor_backend::{plan_arena_apart, ArenaItem, ArenaLimits};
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
//! // A chain: 1 is computed from 0, and 2 from 1.
//! let items = [item(0, 0, 2), item(1, 1, 4), item(2, 3, 5)];
//! let plan = plan_arena_apart(&items, &[(0, 1), (1, 2)], &ArenaLimits::new(1 << 30))?;
//! assert_eq!(plan.slab_bytes, [1024, 1024]);
//! assert_eq!(plan.placements[2].slab, plan.placements[0].slab);
//! # Ok(())
//! # }
//! ```

use std::cmp::Reverse;

use crate::arena::{plan_arena, ArenaError, ArenaItem, ArenaLimits, ArenaPlacement};

/// The plan of [`plan_arena_apart`].
#[derive(Debug, Clone, PartialEq)]
pub struct SlabPlan {
    /// Where each item goes, in the order of the items.
    pub placements: Vec<ArenaPlacement>,
    /// Bytes of each slab.
    pub slab_bytes: Vec<u64>,
    /// Bytes of all slabs together.
    pub arena_bytes: u64,
    /// The most padded bytes in use at one time: no plan is smaller.
    pub lower_bound_bytes: u64,
    /// `lower_bound_bytes / arena_bytes`, 1 for an empty plan.
    pub utilization: f64,
}

/// Places `items` like [`plan_arena`](crate::plan_arena), with the two items of
/// every pair in `apart` (positions in `items`) in different slabs.
///
/// The items are first split into as few groups as a greedy pass finds with no
/// pair inside one, each item joining the group whose peak it raises least;
/// every group is then planned on its own. A pair of a position with itself and
/// a position past the end are ignored.
///
/// # Errors
///
/// As [`plan_arena`](crate::plan_arena).
pub fn plan_arena_apart(
    items: &[ArenaItem],
    apart: &[(usize, usize)],
    limits: &ArenaLimits,
) -> Result<SlabPlan, ArenaError> {
    let floor = limits.min_alignment.max(1);
    let padded: Vec<u64> = items
        .iter()
        .map(|item| {
            item.bytes
                .checked_next_multiple_of(floor.max(item.align.max(1)))
                .ok_or(ArenaError::Overflow)
        })
        .collect::<Result<_, _>>()?;

    // The times at which something is born or dies, in order.
    let mut times: Vec<u64> = items.iter().flat_map(|i| [i.birth, i.death]).collect();
    times.sort_unstable();
    times.dedup();
    // An unshareable item keeps its bytes for the whole step.
    let span = |item: &ArenaItem| {
        if !item.shareable {
            return (0, times.len().saturating_sub(1));
        }
        let at = |t: u64| times.partition_point(|&x| x < t);
        (at(item.birth), at(item.death.max(item.birth)))
    };

    let mut neighbours = vec![Vec::new(); items.len()];
    for &(a, b) in apart {
        if a != b && a < items.len() && b < items.len() {
            neighbours[a].push(b);
            neighbours[b].push(a);
        }
    }

    let mut everything = Peak::new(times.len());
    for (item, &bytes) in items.iter().zip(&padded) {
        let (from, to) = span(item);
        everything.add(from, to, bytes);
    }
    let lower_bound_bytes = everything.peak();

    // A few orders of the greedy pass; fewest groups, then fewest bytes.
    let life = |i: usize| {
        if items[i].shareable {
            u128::from(items[i].death.saturating_sub(items[i].birth)) + 1
        } else {
            u128::from(u64::MAX)
        }
    };
    let area = |i: usize| u128::from(padded[i]) * life(i);
    let mut orders: Vec<Vec<usize>> = Vec::with_capacity(4);
    let all: Vec<usize> = (0..items.len()).collect();
    let mut by_area = all.clone();
    by_area.sort_by_key(|&i| (Reverse(area(i)), i));
    let mut by_size = all.clone();
    by_size.sort_by_key(|&i| (Reverse(padded[i]), Reverse(life(i)), i));
    let mut by_birth = all.clone();
    by_birth.sort_by_key(|&i| {
        (
            if items[i].shareable {
                items[i].birth
            } else {
                0
            },
            i,
        )
    });
    let mut by_degree = all;
    by_degree.sort_by_key(|&i| (Reverse(neighbours[i].len()), Reverse(area(i)), i));
    orders.extend([by_area, by_size, by_birth, by_degree]);

    let mut best: Option<(usize, u64, Vec<usize>)> = None;
    for order in orders {
        let mut group_of = vec![usize::MAX; items.len()];
        let mut groups: Vec<Peak> = Vec::new();
        for i in order {
            let (from, to) = span(&items[i]);
            let mut chosen: Option<(u64, Reverse<u64>, usize)> = None;
            for (g, peak) in groups.iter_mut().enumerate() {
                if neighbours[i].iter().any(|&n| group_of[n] == g) {
                    continue;
                }
                let now = peak.peak();
                let raised = now.max(peak.max(from, to).saturating_add(padded[i])) - now;
                let key = (raised, Reverse(now), g);
                if chosen.is_none_or(|best| key < best) {
                    chosen = Some(key);
                }
            }
            let g = match chosen {
                Some((_, _, g)) => g,
                None => {
                    groups.push(Peak::new(times.len()));
                    groups.len() - 1
                }
            };
            groups[g].add(from, to, padded[i]);
            group_of[i] = g;
        }
        let total = groups
            .iter()
            .fold(0u64, |sum, g| sum.saturating_add(g.peak()));
        if best
            .as_ref()
            .is_none_or(|&(n, bytes, _)| (groups.len(), total) < (n, bytes))
        {
            best = Some((groups.len(), total, group_of));
        }
    }
    let (count, group_of) = best.map_or((0, Vec::new()), |(n, _, g)| (n, g));

    let mut slab_bytes = Vec::new();
    let mut placements: Vec<ArenaPlacement> = items
        .iter()
        .map(|item| ArenaPlacement {
            id: item.id,
            slab: 0,
            offset: 0,
        })
        .collect();
    for group in 0..count {
        let members: Vec<usize> = (0..items.len()).filter(|&i| group_of[i] == group).collect();
        let part: Vec<ArenaItem> = members.iter().map(|&i| items[i]).collect();
        let plan = plan_arena(&part, limits)?;
        for (&i, placement) in members.iter().zip(&plan.placements) {
            placements[i].slab = slab_bytes.len() + placement.slab;
            placements[i].offset = placement.offset;
        }
        slab_bytes.extend(plan.slab_bytes);
    }
    let arena_bytes = slab_bytes
        .iter()
        .try_fold(0u64, |sum, &b| sum.checked_add(b))
        .ok_or(ArenaError::Overflow)?;
    let utilization = if arena_bytes == 0 {
        1.0
    } else {
        lower_bound_bytes as f64 / arena_bytes as f64
    };
    Ok(SlabPlan {
        placements,
        slab_bytes,
        arena_bytes,
        lower_bound_bytes,
        utilization,
    })
}

/// Bytes in use at each time, with "add to a stretch" and "most in a stretch"
/// in logarithmic time.
struct Peak {
    /// Times covered; a power of two.
    size: usize,
    /// Most bytes under each node of the tree, without what its parents add.
    max: Vec<u64>,
    /// Bytes added to the whole of each node.
    add: Vec<u64>,
}

impl Peak {
    fn new(times: usize) -> Self {
        let size = times.max(1).next_power_of_two();
        Self {
            size,
            max: vec![0; 2 * size],
            add: vec![0; 2 * size],
        }
    }

    /// The most bytes in use at any time.
    fn peak(&self) -> u64 {
        self.max[1]
    }

    /// Adds `bytes` to every time in `from..=to`.
    fn add(&mut self, from: usize, to: usize, bytes: u64) {
        self.add_in(1, 0, self.size - 1, (from, to), bytes);
    }

    fn add_in(&mut self, node: usize, lo: usize, hi: usize, range: (usize, usize), bytes: u64) {
        if range.1 < lo || hi < range.0 {
            return;
        }
        if range.0 <= lo && hi <= range.1 {
            self.max[node] = self.max[node].saturating_add(bytes);
            self.add[node] = self.add[node].saturating_add(bytes);
            return;
        }
        let mid = lo + (hi - lo) / 2;
        self.add_in(2 * node, lo, mid, range, bytes);
        self.add_in(2 * node + 1, mid + 1, hi, range, bytes);
        self.max[node] = self.max[2 * node]
            .max(self.max[2 * node + 1])
            .saturating_add(self.add[node]);
    }

    /// The most bytes in use at any time in `from..=to`.
    fn max(&self, from: usize, to: usize) -> u64 {
        self.max_in(1, 0, self.size - 1, (from, to))
    }

    fn max_in(&self, node: usize, lo: usize, hi: usize, range: (usize, usize)) -> u64 {
        if range.1 < lo || hi < range.0 {
            return 0;
        }
        if range.0 <= lo && hi <= range.1 {
            return self.max[node];
        }
        let mid = lo + (hi - lo) / 2;
        self.max_in(2 * node, lo, mid, range)
            .max(self.max_in(2 * node + 1, mid + 1, hi, range))
            .saturating_add(self.add[node])
    }
}
