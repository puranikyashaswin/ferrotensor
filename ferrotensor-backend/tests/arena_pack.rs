//! The offline arena planner: offsets worked out by hand, every error, a check
//! of each plan that trusts nothing but its output, a second planner of the
//! plainest kind to compare with, and random steps shaped like a transformer's
//! training steps. No GPU.
//!
//! The reports of the random steps are printed with:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test arena_pack -- --nocapture
//! ```
//!
//! The plans of 100,000 items are `#[ignore]`d, as their timing means nothing
//! without optimisation. The two second bound is asserted where the variable
//! says the machine is one to measure on, not on the shared runners of CI:
//!
//! ```text
//! FERROTENSOR_ARENA_TIMING=1 cargo test --release -p ferrotensor-backend \
//!     --test arena_pack -- --ignored --nocapture
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{
    plan_arena, ArenaError, ArenaItem, ArenaLimits, ArenaOrdering, ArenaPlacement, ArenaPlan,
    ARENA_ALIGNMENT,
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Bound;

const BIG: u64 = 1 << 40;

fn item(id: u64, birth: u64, death: u64, bytes: u64) -> ArenaItem {
    ArenaItem {
        id,
        birth,
        death,
        bytes,
        align: 4,
        shareable: true,
    }
}

fn upload(id: u64, birth: u64, death: u64, bytes: u64) -> ArenaItem {
    ArenaItem {
        shareable: false,
        ..item(id, birth, death, bytes)
    }
}

/// Plans with slabs of at most `max` bytes and checks the plan.
fn plan_in(items: &[ArenaItem], max: u64) -> ArenaPlan {
    let limits = ArenaLimits::new(max);
    let plan = plan_arena(items, &limits).unwrap();
    check(items, &limits, &plan).unwrap();
    plan
}

/// The (slab, offset) of each item.
fn spots(plan: &ArenaPlan) -> Vec<(usize, u64)> {
    plan.placements.iter().map(|p| (p.slab, p.offset)).collect()
}

/// The most padded bytes in use at one time, counted from the items alone.
fn peak_bytes(items: &[ArenaItem], floor: u64) -> u128 {
    let mut changes: Vec<(u128, i128)> = Vec::new();
    for item in items {
        let size = i128::from(item.bytes.next_multiple_of(floor));
        if item.shareable {
            changes.push((u128::from(item.birth), size));
            changes.push((u128::from(item.death) + 1, -size));
        } else {
            changes.push((0, size));
        }
    }
    // At one time the ends come first.
    changes.sort_unstable();
    let (mut live, mut peak) = (0i128, 0i128);
    for (_, change) in changes {
        live += change;
        peak = peak.max(live);
    }
    peak.unsigned_abs()
}

/// Proves from the plan alone that it is valid for the items: every offset is
/// aligned and inside its slab, no two items in use at the same time share a
/// byte, and the report says what the plan holds.
fn check(items: &[ArenaItem], limits: &ArenaLimits, plan: &ArenaPlan) -> Result<(), String> {
    let floor = limits.min_alignment;
    if plan.placements.len() != items.len() {
        return Err("not one placement per item".into());
    }
    for (slab, &bytes) in plan.slab_bytes.iter().enumerate() {
        if bytes % floor != 0 || bytes > limits.max_buffer_bytes {
            return Err(format!("slab {slab} has {bytes} bytes"));
        }
    }
    for (item, p) in items.iter().zip(&plan.placements) {
        if p.id != item.id {
            return Err(format!("placement of {} is named {}", item.id, p.id));
        }
        if p.offset % item.align.max(floor) != 0 {
            return Err(format!("item {} at {} is not aligned", item.id, p.offset));
        }
        let inside = plan
            .slab_bytes
            .get(p.slab)
            .is_some_and(|&size| p.offset.checked_add(item.bytes).is_some_and(|e| e <= size));
        if !inside {
            return Err(format!("item {} is outside slab {}", item.id, p.slab));
        }
    }

    // Walk the items in the order they come into use and keep those still in
    // use by (slab, offset). They are disjoint, so a new one only has to be
    // compared with its two neighbours.
    let span = |item: &ArenaItem| {
        if item.shareable {
            (item.birth, item.death)
        } else {
            (0, u64::MAX)
        }
    };
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| items[i].bytes > 0).collect();
    order.sort_by_key(|&i| span(&items[i]).0);
    let mut live: BTreeMap<(usize, u64), (u64, u64)> = BTreeMap::new();
    let mut ends: BinaryHeap<Reverse<(u64, usize, u64)>> = BinaryHeap::new();
    for i in order {
        let (item, p) = (&items[i], &plan.placements[i]);
        let (birth, death) = span(item);
        while let Some(&Reverse((end, slab, offset))) = ends.peek() {
            if end >= birth {
                break;
            }
            ends.pop();
            live.remove(&(slab, offset));
        }
        let key = (p.slab, p.offset);
        let end = p.offset + item.bytes;
        let below = live.range(..=key).next_back();
        if let Some((&(slab, _), &(below_end, other))) = below {
            if slab == p.slab && below_end > p.offset {
                return Err(format!("items {other} and {} overlap", item.id));
            }
        }
        let above = live.range((Bound::Excluded(key), Bound::Unbounded)).next();
        if let Some((&(slab, offset), &(_, other))) = above {
            if slab == p.slab && offset < end {
                return Err(format!("items {other} and {} overlap", item.id));
            }
        }
        live.insert(key, (end, item.id));
        ends.push(Reverse((death, p.slab, p.offset)));
    }

    let report = &plan.report;
    let total: u64 = plan.slab_bytes.iter().sum();
    let used = if total == 0 {
        1.0
    } else {
        report.lower_bound_bytes as f64 / total as f64
    };
    let unshareable = items.iter().filter(|item| !item.shareable).count();
    if report.items != items.len()
        || report.unshareable_items != unshareable
        || report.slabs != plan.slab_bytes.len()
        || report.min_slabs > report.slabs
        || report.arena_bytes != total
        || u128::from(report.lower_bound_bytes) != peak_bytes(items, floor)
        || report.lower_bound_bytes > total
        || report.utilization != used
    {
        return Err(format!("the report does not match the plan: {report:?}"));
    }
    let kept = report
        .candidates
        .iter()
        .find(|c| c.ordering == report.ordering)
        .ok_or("the kept ordering has no candidate")?;
    let best = report
        .candidates
        .iter()
        .map(|c| (c.slabs, c.arena_bytes))
        .min();
    // Every ordering finished or was given up, and the one by birth finished.
    let mut named: Vec<ArenaOrdering> = report.candidates.iter().map(|c| c.ordering).collect();
    named.extend(&report.given_up);
    if named.len() != ArenaOrdering::ALL.len()
        || ArenaOrdering::ALL.iter().any(|o| !named.contains(o))
        || report.given_up.contains(&ArenaOrdering::BirthTightest)
        || (kept.slabs, kept.arena_bytes) != (report.slabs, total)
        || best != Some((report.slabs, total))
    {
        return Err(format!("the kept plan is not the best: {report:?}"));
    }
    Ok(())
}

// Offsets worked out by hand.

#[test]
fn a_chain_reuses_one_slot() {
    // Each buffer dies before the next is born: one slot of 1000 bytes padded
    // to 1024, at offset 0.
    let items = [
        item(0, 0, 1, 1000),
        item(1, 2, 3, 1000),
        item(2, 4, 5, 1000),
    ];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 0), (0, 0)]);
    assert_eq!(plan.slab_bytes, [1024]);
    assert_eq!(plan.report.lower_bound_bytes, 1024);
    assert_eq!(plan.report.utilization, 1.0);
    assert_eq!((plan.report.slabs, plan.report.min_slabs), (1, 1));
}

#[test]
fn two_that_overlap_get_two_slots() {
    // Both in use at 1 and 2. Same size and life, so the earlier birth goes
    // first, at 0; the other goes above its 1024 padded bytes.
    let items = [item(0, 0, 2, 1000), item(1, 1, 3, 1000)];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 1024)]);
    assert_eq!(plan.slab_bytes, [2048]);
    assert_eq!(plan.report.lower_bound_bytes, 2048);
}

#[test]
fn a_birth_at_a_death_does_not_share() {
    // Item 0 is still in use at 5 and item 1 is born at 5: two slots, under
    // every ordering. Item 0 lives longer and goes first.
    let touching = [item(0, 0, 5, 1000), item(1, 5, 9, 1000)];
    let plan = plan_in(&touching, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 1024)]);
    assert_eq!(plan.slab_bytes, [2048]);
    assert_eq!(plan.report.lower_bound_bytes, 2048);
    for c in &plan.report.candidates {
        assert_eq!(c.arena_bytes, 2048, "{}", c.ordering);
    }
    // Born one later, it takes the same bytes.
    let after = [item(0, 0, 5, 1000), item(1, 6, 9, 1000)];
    let plan = plan_in(&after, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 0)]);
    assert_eq!(plan.slab_bytes, [1024]);
    // Two that live for one position, the same one, cannot share either.
    let instants = [item(0, 3, 3, 1000), item(1, 3, 3, 1000)];
    assert_eq!(plan_in(&instants, BIG).slab_bytes, [2048]);
}

#[test]
fn sizes_are_padded_to_the_floor() {
    // All in use together. Padded to 256: 1 -> 256, 255 -> 256, 256 -> 256,
    // 257 -> 512. Largest first: 257 at 0, then the three of 256 by id at 512,
    // 768 and 1024. Total 1280, which is also the lower bound.
    let items = [
        item(0, 0, 1, 1),
        item(1, 0, 1, 255),
        item(2, 0, 1, 256),
        item(3, 0, 1, 257),
    ];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 512), (0, 768), (0, 1024), (0, 0)]);
    assert_eq!(plan.slab_bytes, [1280]);
    assert_eq!(plan.report.lower_bound_bytes, 1280);
    assert_eq!(plan.report.utilization, 1.0);

    // A lower floor pads less: 65 -> 128 at 0 and 1 -> 64 at 128.
    let items = [item(0, 0, 1, 1), item(1, 0, 1, 65)];
    let limits = ArenaLimits {
        min_alignment: 64,
        max_buffer_bytes: BIG,
    };
    let plan = plan_arena(&items, &limits).unwrap();
    check(&items, &limits, &plan).unwrap();
    assert_eq!(spots(&plan), [(0, 128), (0, 0)]);
    assert_eq!(plan.slab_bytes, [192]);
}

#[test]
fn an_item_keeps_its_own_alignment() {
    // Item 0 (1024 padded) goes first, at 0. Item 1 needs a multiple of 4096,
    // so not 1024 but 4096: the slab ends at 4096 + 256 = 4352 while 1280 are
    // in use.
    let mut aligned = item(1, 0, 1, 10);
    aligned.align = 4096;
    let items = [item(0, 0, 1, 1000), aligned];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 4096)]);
    assert_eq!(plan.slab_bytes, [4352]);
    assert_eq!(plan.report.lower_bound_bytes, 1280);
}

#[test]
fn an_unshareable_item_keeps_its_bytes() {
    // The upload is over at position 0, long before item 1 is born, and still
    // no item may use its bytes. Items 1 and 2 share with each other. The
    // upload counts at every time, so the lower bound is 2048.
    let items = [
        upload(0, 0, 0, 1000),
        item(1, 5, 9, 1000),
        item(2, 10, 12, 1000),
    ];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 1024), (0, 1024)]);
    assert_eq!(plan.slab_bytes, [2048]);
    assert_eq!(plan.report.lower_bound_bytes, 2048);
    assert_eq!(plan.report.unshareable_items, 1);

    // The other way round: an upload born after an item died may not take the
    // bytes of that item, as its write can land while the GPU still uses them.
    let items = [item(0, 0, 1, 1000), upload(1, 5, 5, 1000)];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 1024), (0, 0)]);
    assert_eq!(plan.slab_bytes, [2048]);

    // Shareable, the same three need one slot.
    let items = [
        item(0, 0, 0, 1000),
        item(1, 5, 9, 1000),
        item(2, 10, 12, 1000),
    ];
    assert_eq!(plan_in(&items, BIG).slab_bytes, [1024]);
}

#[test]
fn an_empty_item_takes_nothing() {
    let items = [item(0, 0, 3, 0), item(1, 1, 2, 1000)];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 0)]);
    assert_eq!(plan.slab_bytes, [1024]);
    assert_eq!(plan.report.lower_bound_bytes, 1024);

    // Only empty items: they all name a slab of no bytes.
    let items = [item(0, 0, 1, 0), upload(1, 0, 0, 0)];
    let plan = plan_in(&items, BIG);
    assert_eq!(spots(&plan), [(0, 0), (0, 0)]);
    assert_eq!(plan.slab_bytes, [0]);
    assert_eq!(plan.report.utilization, 1.0);
    assert_eq!(plan.report.min_slabs, 1);

    // No items at all: no slab.
    let plan = plan_in(&[], BIG);
    assert!(plan.placements.is_empty() && plan.slab_bytes.is_empty());
    assert_eq!(plan.report.utilization, 1.0);
    assert_eq!(plan.report.min_slabs, 0);
}

#[test]
fn a_full_slab_splits() {
    // Three 1024s at once in slabs of 2048: two in the first, one in a second.
    let items = [
        item(0, 0, 1, 1000),
        item(1, 0, 1, 1000),
        item(2, 0, 1, 1000),
    ];
    for max in [2048, 2303] {
        // 2303 is rounded down to 2048.
        let plan = plan_in(&items, max);
        assert_eq!(spots(&plan), [(0, 0), (0, 1024), (1, 0)]);
        assert_eq!(plan.slab_bytes, [2048, 1024]);
        assert_eq!((plan.report.slabs, plan.report.min_slabs), (2, 2));
        assert_eq!(plan.report.lower_bound_bytes, 3072);
    }
    // Exactly full is one slab.
    let plan = plan_in(&items[..2], 2048);
    assert_eq!(plan.slab_bytes, [2048]);

    // Time-disjoint items share and need no second slab.
    let items = [item(0, 0, 1, 1000), item(1, 2, 3, 1000)];
    assert_eq!(plan_in(&items, 1024).slab_bytes, [1024]);
}

#[test]
fn an_item_does_not_cross_a_slab_end() {
    // Slabs of 4096. 3072 at 0; 2048 does not fit above it, so it starts the
    // second slab; 1024 fills the top of the first.
    let items = [
        item(0, 0, 1, 3072),
        item(1, 0, 1, 2048),
        item(2, 0, 1, 1024),
    ];
    let plan = plan_in(&items, 4096);
    assert_eq!(spots(&plan), [(0, 0), (1, 0), (0, 3072)]);
    assert_eq!(plan.slab_bytes, [4096, 2048]);
    assert_eq!(plan.report.min_slabs, 2);
}

#[test]
fn items_over_half_a_slab_each_take_one() {
    // 1100 pads to 1280, more than half of 2048: no two fit together, so three
    // slabs although the bytes would fit two.
    let items = [
        item(0, 0, 1, 1100),
        item(1, 0, 1, 1100),
        item(2, 0, 1, 1100),
    ];
    let plan = plan_in(&items, 2048);
    assert_eq!(spots(&plan), [(0, 0), (1, 0), (2, 0)]);
    assert_eq!(plan.slab_bytes, [1280, 1280, 1280]);
    assert_eq!((plan.report.slabs, plan.report.min_slabs), (3, 3));
}

#[test]
fn an_item_larger_than_the_largest_buffer_is_an_error() {
    let items = [item(7, 0, 1, 2049)];
    let err = plan_arena(&items, &ArenaLimits::new(2048)).unwrap_err();
    assert_eq!(
        err,
        ArenaError::ItemTooLarge {
            id: 7,
            bytes: 2049,
            largest: 2048
        }
    );
    assert!(err.to_string().contains("item 7 has 2049 bytes"), "{err}");
    // A limit that is not a multiple of the floor is rounded down first.
    let items = [item(3, 0, 1, 2100)];
    assert_eq!(
        plan_arena(&items, &ArenaLimits::new(2303)),
        Err(ArenaError::ItemTooLarge {
            id: 3,
            bytes: 2100,
            largest: 2048
        })
    );
    // As large as the slab is fine.
    plan_in(&[item(0, 0, 1, 2048)], 2048);
}

#[test]
fn a_death_before_the_birth_is_an_error() {
    let items = [item(0, 0, 1, 16), item(1, 5, 4, 16)];
    assert_eq!(
        plan_arena(&items, &ArenaLimits::new(BIG)),
        Err(ArenaError::DeathBeforeBirth {
            id: 1,
            birth: 5,
            death: 4
        })
    );
}

#[test]
fn an_alignment_that_is_not_a_power_of_two_is_an_error() {
    for align in [0, 3, 384] {
        let mut bad = item(9, 0, 1, 16);
        bad.align = align;
        assert_eq!(
            plan_arena(&[bad], &ArenaLimits::new(BIG)),
            Err(ArenaError::BadAlignment { id: Some(9), align })
        );
    }
    for min_alignment in [0, 300] {
        let limits = ArenaLimits {
            min_alignment,
            max_buffer_bytes: BIG,
        };
        assert_eq!(
            plan_arena(&[], &limits),
            Err(ArenaError::BadAlignment {
                id: None,
                align: min_alignment
            })
        );
    }
}

#[test]
fn totals_past_64_bits_are_an_error() {
    let half = 1 << 63;
    let limits = ArenaLimits::new(u64::MAX);
    // Two of them at once are 2^64 bytes.
    let items = [item(0, 0, 1, half), item(1, 1, 2, half)];
    assert_eq!(plan_arena(&items, &limits), Err(ArenaError::Overflow));
    // One after the other they share one slab.
    let items = [item(0, 0, 1, half), item(1, 2, 3, half)];
    let plan = plan_arena(&items, &limits).unwrap();
    check(&items, &limits, &plan).unwrap();
    assert_eq!(plan.slab_bytes, [half]);
}

#[test]
fn the_checker_refuses_a_bad_plan() {
    let items = [item(0, 0, 2, 1000), item(1, 1, 3, 1000)];
    let limits = ArenaLimits::new(BIG);
    let good = plan_arena(&items, &limits).unwrap();
    check(&items, &limits, &good).unwrap();

    let mut clash = good.clone();
    clash.placements[1].offset = 768;
    assert!(check(&items, &limits, &clash)
        .unwrap_err()
        .contains("overlap"));

    let mut crooked = good.clone();
    crooked.placements[1].offset = 1024 + 4;
    assert!(check(&items, &limits, &crooked)
        .unwrap_err()
        .contains("not aligned"));

    let mut outside = good.clone();
    outside.placements[1].offset = 2048;
    assert!(check(&items, &limits, &outside)
        .unwrap_err()
        .contains("outside"));

    let mut wrong = good;
    wrong.report.lower_bound_bytes += 256;
    assert!(check(&items, &limits, &wrong)
        .unwrap_err()
        .contains("report"));
}

#[test]
fn the_report_names_every_ordering() {
    let plan = plan_in(&[item(0, 0, 1, 100)], BIG);
    let text = plan.report.to_string();
    for ordering in ArenaOrdering::ALL {
        assert!(text.contains(&ordering.to_string()), "{text}");
    }
    assert!(text.contains("100.0% used"), "{text}");
    // The first ordering wins a tie.
    assert_eq!(plan.report.ordering, ArenaOrdering::SizeLowest);
}

// A second planner of the plainest kind.

/// Slab and offset of each item, and the slab sizes, as `ordering` should give
/// them: every item looks at every item placed before it, slab by slab.
fn plain_pass(
    items: &[ArenaItem],
    limits: &ArenaLimits,
    ordering: ArenaOrdering,
) -> (Vec<(usize, u64)>, Vec<u64>) {
    let floor = limits.min_alignment;
    let cap = limits.max_buffer_bytes - limits.max_buffer_bytes % floor;
    let size = |i: usize| items[i].bytes.next_multiple_of(floor);
    let life = |i: usize| items[i].death - items[i].birth;
    let span = |i: usize| {
        if items[i].shareable {
            (items[i].birth, items[i].death)
        } else {
            (0, u64::MAX)
        }
    };
    let mut order: Vec<usize> = (0..items.len()).filter(|&i| size(i) > 0).collect();
    order.sort_by_key(|&i| {
        let (shareable, birth, id) = (items[i].shareable, items[i].birth, items[i].id);
        let (largest, longest) = (u64::MAX - size(i), u64::MAX - life(i));
        let area = u128::from(size(i)) * (u128::from(life(i)) + 1);
        match ordering {
            ArenaOrdering::SizeLowest | ArenaOrdering::SizeTightest => {
                (shareable, u128::from(largest), longest, birth, id)
            }
            ArenaOrdering::BirthTightest => (shareable, u128::from(birth), largest, longest, id),
            ArenaOrdering::LifetimeSizeLowest => (shareable, u128::MAX - area, largest, birth, id),
        }
    });
    let tightest = matches!(
        ordering,
        ArenaOrdering::SizeTightest | ArenaOrdering::BirthTightest
    );

    let mut spots = vec![(0, 0); items.len()];
    let mut slabs: Vec<u64> = Vec::new();
    let mut placed: Vec<usize> = Vec::new();
    for i in order {
        let align = items[i].align.max(floor);
        let (birth, death) = span(i);
        // Smallest gap (length, slab, offset) and lowest free top.
        let mut gap: Option<(u64, usize, u64)> = None;
        let mut top: Option<(usize, u64)> = None;
        let mut first: Option<(usize, u64)> = None;
        for slab in 0..=slabs.len() {
            let mut taken: Vec<(u64, u64)> = placed
                .iter()
                .filter(|&&j| spots[j].0 == slab && span(j).0 <= death && birth <= span(j).1)
                .map(|&j| (spots[j].1, spots[j].1 + size(j)))
                .collect();
            taken.sort_unstable();
            let mut from = 0;
            for (start, end) in taken {
                if start > from {
                    let offset = from.next_multiple_of(align);
                    if offset + size(i) <= start {
                        first.get_or_insert((slab, offset));
                        if gap.is_none_or(|(length, ..)| start - from < length) {
                            gap = Some((start - from, slab, offset));
                        }
                    }
                }
                from = from.max(end);
            }
            let offset = from.next_multiple_of(align);
            if offset + size(i) <= cap {
                first.get_or_insert((slab, offset));
                top.get_or_insert((slab, offset));
            }
        }
        let spot = if tightest {
            gap.map(|(_, slab, offset)| (slab, offset)).or(top)
        } else {
            first
        }
        .expect("an empty slab holds any item");
        spots[i] = spot;
        placed.push(i);
        if spot.0 == slabs.len() {
            slabs.push(0);
        }
        slabs[spot.0] = slabs[spot.0].max(spot.1 + size(i));
    }
    if slabs.is_empty() && !items.is_empty() {
        slabs.push(0);
    }
    (spots, slabs)
}

#[test]
fn the_planner_agrees_with_a_plain_one() {
    let mut slabs_split = 0;
    for seed in 0..600 {
        let mut rng = Rng::new(seed);
        let n = 1 + rng.below(60) as usize;
        let items = noise(&mut rng, n, 40, 5000);
        let floor = *rng.pick(&[64, ARENA_ALIGNMENT]);
        let largest = items
            .iter()
            .map(|i| i.bytes.next_multiple_of(floor))
            .max()
            .unwrap();
        let max_buffer_bytes = match rng.below(3) {
            0 => BIG,
            _ => largest.max(floor) * (1 + rng.below(4)) + rng.below(floor),
        };
        let limits = ArenaLimits {
            min_alignment: floor,
            max_buffer_bytes,
        };
        let plan = plan_arena(&items, &limits).unwrap();
        check(&items, &limits, &plan).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        slabs_split += usize::from(plan.slab_bytes.len() > 1);
        for c in &plan.report.candidates {
            let (spots_of, slabs) = plain_pass(&items, &limits, c.ordering);
            let total: u64 = slabs.iter().sum();
            assert_eq!(
                (c.slabs, c.arena_bytes),
                (slabs.len(), total),
                "seed {seed}, {}",
                c.ordering
            );
            if c.ordering == plan.report.ordering {
                assert_eq!(spots(&plan), spots_of, "seed {seed}");
                assert_eq!(plan.slab_bytes, slabs, "seed {seed}");
            }
        }
    }
    // The limits did force several slabs, or this covers less than it says.
    assert!(slabs_split > 100, "only {slabs_split} plans split");
}

#[test]
fn the_same_items_give_the_same_plan_in_any_order() {
    for seed in 0..20 {
        let mut rng = Rng::new(1000 + seed);
        let items = noise(&mut rng, 300, 60, 20_000);
        let plan = plan_in(&items, BIG);
        assert_eq!(plan, plan_in(&items, BIG), "seed {seed}");
        let mut shuffled = items.clone();
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let other = plan_in(&shuffled, BIG);
        let by_id = |plan: &ArenaPlan| -> BTreeMap<u64, ArenaPlacement> {
            plan.placements.iter().map(|p| (p.id, *p)).collect()
        };
        assert_eq!(by_id(&plan), by_id(&other), "seed {seed}");
        assert_eq!(plan.slab_bytes, other.slab_bytes, "seed {seed}");
    }
}

// Random steps.

/// SplitMix64: fixed seeds give the same instances everywhere.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn pick<'a, T>(&mut self, values: &'a [T]) -> &'a T {
        &values[self.below(values.len() as u64) as usize]
    }
}

/// Items with no structure: any lifetime, sizes spread over the powers of two
/// up to `max_bytes`, some empty, some unshareable, a few large alignments.
fn noise(rng: &mut Rng, n: usize, times: u64, max_bytes: u64) -> Vec<ArenaItem> {
    (0..n as u64)
        .map(|id| {
            let birth = rng.below(times);
            let death = birth + rng.below(times - birth);
            let scale = max_bytes >> rng.below(10);
            let bytes = if rng.below(20) == 0 {
                0
            } else {
                1 + rng.below(scale.max(1))
            };
            ArenaItem {
                id,
                birth,
                death,
                bytes,
                align: *rng.pick(&[1, 4, 16, 256, 256, 512, 1024]),
                shareable: rng.below(20) != 0,
            }
        })
        .collect()
}

/// The buffers of a step as a recorder sees them: every birth and death takes
/// the next place on one clock.
#[derive(Default)]
struct Tape {
    clock: u64,
    items: Vec<ArenaItem>,
}

impl Tape {
    fn born(&mut self, bytes: u64) -> usize {
        let index = self.items.len();
        self.items
            .push(item(index as u64, self.clock, self.clock, bytes));
        self.clock += 1;
        index
    }

    /// A buffer the host fills.
    fn upload(&mut self, bytes: u64) -> usize {
        let index = self.born(bytes);
        self.items[index].shareable = false;
        index
    }

    fn dies(&mut self, index: usize) {
        self.items[index].death = self.clock;
        self.clock += 1;
    }

    fn dies_all(&mut self, indices: &[usize]) {
        for &index in indices {
            self.dies(index);
        }
    }

    /// A temporary of a random size that lives for one operation.
    fn maybe_scratch(&mut self, rng: &mut Rng, most: u64) {
        if rng.below(3) == 0 {
            let scratch = self.born(1 + rng.below(most));
            self.dies(scratch);
        }
    }
}

/// A transformer to take a training step of.
#[derive(Clone, Copy, Debug)]
struct Model {
    name: &'static str,
    layers: usize,
    dim: u64,
    ffn: u64,
    heads: u64,
    kv_heads: u64,
    vocab: u64,
    batch: u64,
    seq: u64,
    /// Bytes per element of the activations.
    elem: u64,
    /// LoRA rank, 0 when every parameter is trained.
    rank: u64,
    /// Whether a layer drops what it saved and recomputes it in backward.
    checkpoint: bool,
}

/// The buffers one layer keeps from forward to backward.
struct Saved {
    norm1: usize,
    q: usize,
    k: usize,
    v: usize,
    attn: usize,
    mid: usize,
    norm2: usize,
    gate: usize,
    up: usize,
    silu: usize,
    product: usize,
    /// The inputs of the adapters' up projections.
    lora: Vec<usize>,
}

impl Model {
    fn act(&self) -> u64 {
        self.batch * self.seq * self.dim * self.elem
    }

    /// Forward of one layer: what it keeps and what it returns.
    fn forward(&self, tape: &mut Tape, rng: &mut Rng) -> (Saved, usize) {
        let act = self.act();
        let kv = act * self.kv_heads / self.heads;
        let wide = self.batch * self.seq * self.ffn * self.elem;
        let low = self.batch * self.seq * self.rank * self.elem;
        let mut lora = Vec::new();
        let mut adapt = |tape: &mut Tape, count: usize| {
            if self.rank > 0 {
                lora.extend((0..count).map(|_| tape.born(low)));
            }
        };
        let norm1 = tape.born(act);
        let q = tape.born(act);
        let k = tape.born(kv);
        let v = tape.born(kv);
        adapt(tape, 3);
        tape.maybe_scratch(rng, 2 * act);
        let attn = tape.born(act);
        let projected = tape.born(act);
        adapt(tape, 1);
        let mid = tape.born(act);
        tape.dies(projected);
        let norm2 = tape.born(act);
        let gate = tape.born(wide);
        let up = tape.born(wide);
        adapt(tape, 2);
        let silu = tape.born(wide);
        let product = tape.born(wide);
        tape.maybe_scratch(rng, wide);
        let down = tape.born(act);
        adapt(tape, 1);
        let out = tape.born(act);
        tape.dies(down);
        let saved = Saved {
            norm1,
            q,
            k,
            v,
            attn,
            mid,
            norm2,
            gate,
            up,
            silu,
            product,
            lora,
        };
        (saved, out)
    }

    /// The gradients of the weights of one `inputs x outputs` projection.
    fn weight_grads(&self, tape: &mut Tape, grads: &mut Vec<usize>, inputs: u64, outputs: u64) {
        if self.rank == 0 {
            grads.push(tape.born(inputs * outputs * 4));
        } else {
            grads.push(tape.born(inputs * self.rank * 4));
            grads.push(tape.born(self.rank * outputs * 4));
        }
    }

    /// Backward of one layer: takes the gradient of its output, frees what it
    /// saved and returns the gradient of its input.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        tape: &mut Tape,
        rng: &mut Rng,
        saved: Saved,
        input: usize,
        grad: usize,
        grads: &mut Vec<usize>,
    ) -> usize {
        let act = self.act();
        let kv = act * self.kv_heads / self.heads;
        let wide = self.batch * self.seq * self.ffn * self.elem;
        let head = self.dim * self.kv_heads / self.heads;
        // Feed-forward.
        let g_down = tape.born(act);
        let g_product = tape.born(wide);
        tape.dies(g_down);
        self.weight_grads(tape, grads, self.ffn, self.dim);
        tape.dies(saved.product);
        let g_silu = tape.born(wide);
        let g_up = tape.born(wide);
        tape.dies(g_product);
        let g_gate = tape.born(wide);
        tape.dies_all(&[g_silu, saved.silu]);
        tape.maybe_scratch(rng, wide);
        self.weight_grads(tape, grads, self.dim, self.ffn);
        self.weight_grads(tape, grads, self.dim, self.ffn);
        let g_norm2 = tape.born(act);
        tape.dies_all(&[g_gate, g_up, saved.gate, saved.up, saved.norm2]);
        grads.push(tape.born(self.dim * 4));
        let g_mid = tape.born(act);
        tape.dies_all(&[g_norm2, saved.mid, grad]);
        // Attention.
        let g_attn = tape.born(act);
        self.weight_grads(tape, grads, self.dim, self.dim);
        let g_q = tape.born(act);
        let g_k = tape.born(kv);
        let g_v = tape.born(kv);
        tape.dies_all(&[g_attn, saved.attn, saved.q, saved.k, saved.v]);
        tape.maybe_scratch(rng, 2 * act);
        let g_norm1 = tape.born(act);
        self.weight_grads(tape, grads, self.dim, self.dim);
        self.weight_grads(tape, grads, self.dim, head);
        self.weight_grads(tape, grads, self.dim, head);
        tape.dies_all(&[g_q, g_k, g_v, saved.norm1]);
        tape.dies_all(&saved.lora);
        let g_input = tape.born(act);
        grads.push(tape.born(self.dim * 4));
        tape.dies_all(&[g_norm1, g_mid, input]);
        g_input
    }

    /// Every buffer of one step: forward, loss, backward, optimiser.
    fn step(&self, seed: u64) -> Vec<ArenaItem> {
        let mut rng = Rng::new(seed);
        let mut tape = Tape::default();
        let tokens = self.batch * self.seq;
        let uploads = [tape.upload(tokens * 4), tape.upload(tokens * 4)];
        let mut hidden = tape.born(self.act());
        let mut layers = Vec::new();
        for _ in 0..self.layers {
            let (saved, out) = self.forward(&mut tape, &mut rng);
            if self.checkpoint {
                // Only the input of the layer is kept.
                self.drop_saved(&mut tape, saved);
                layers.push((None, hidden));
            } else {
                layers.push((Some(saved), hidden));
            }
            hidden = out;
        }
        let normed = tape.born(self.act());
        let logits = tape.born(tokens * self.vocab * self.elem);
        let log_probs = tape.born(tokens * self.vocab * 4);
        let loss = tape.born(4);

        // Backward.
        let one = tape.upload(4);
        let mut grads = Vec::new();
        let g_logits = tape.born(tokens * self.vocab * 4);
        tape.dies_all(&[log_probs, logits]);
        if self.rank == 0 {
            grads.push(tape.born(self.vocab * self.dim * 4));
        }
        let g_norm = tape.born(self.act());
        tape.dies_all(&[g_logits, normed]);
        let mut grad = tape.born(self.act());
        tape.dies_all(&[g_norm, hidden]);
        for (saved, input) in layers.into_iter().rev() {
            let saved = match saved {
                Some(saved) => saved,
                None => {
                    let (saved, out) = self.forward(&mut tape, &mut rng);
                    tape.dies(out);
                    saved
                }
            };
            grad = self.backward(&mut tape, &mut rng, saved, input, grad, &mut grads);
        }
        tape.dies(grad);

        // The optimiser reads each gradient, then it is dropped.
        tape.dies_all(&grads);
        tape.dies_all(&[loss, one]);
        tape.dies_all(&uploads);
        tape.items
    }

    fn drop_saved(&self, tape: &mut Tape, s: Saved) {
        tape.dies_all(&[
            s.norm1, s.q, s.k, s.v, s.attn, s.mid, s.norm2, s.gate, s.up, s.silu, s.product,
        ]);
        tape.dies_all(&s.lora);
    }
}

/// Shapes of common fine-tunes and of pretraining from scratch.
fn models() -> Vec<Model> {
    let small = Model {
        name: "135M-shaped, LoRA r8, f32, 4x256",
        layers: 30,
        dim: 576,
        ffn: 1536,
        heads: 9,
        kv_heads: 3,
        vocab: 49152,
        batch: 4,
        seq: 256,
        elem: 4,
        rank: 8,
        checkpoint: false,
    };
    let large = Model {
        name: "1.7B-shaped, LoRA r16, f16, 2x512",
        layers: 24,
        dim: 2048,
        ffn: 8192,
        heads: 32,
        kv_heads: 32,
        vocab: 49152,
        batch: 2,
        seq: 512,
        elem: 2,
        rank: 16,
        checkpoint: false,
    };
    let wide_vocab = Model {
        name: "Qwen-shaped, LoRA r16, f16, 1x1024",
        layers: 28,
        dim: 2048,
        ffn: 5504,
        heads: 16,
        kv_heads: 16,
        vocab: 151_936,
        batch: 1,
        seq: 1024,
        elem: 2,
        rank: 16,
        checkpoint: false,
    };
    let scratch = Model {
        name: "from scratch, 8 layers, f32, 8x128",
        layers: 8,
        dim: 384,
        ffn: 1024,
        heads: 6,
        kv_heads: 6,
        vocab: 8192,
        batch: 8,
        seq: 128,
        elem: 4,
        rank: 0,
        checkpoint: false,
    };
    let deep = Model {
        name: "from scratch, 24 layers, f32, 16x256",
        layers: 24,
        dim: 768,
        ffn: 2048,
        heads: 12,
        kv_heads: 4,
        vocab: 8192,
        batch: 16,
        seq: 256,
        ..scratch
    };
    let checkpointed = |name, model: Model| Model {
        name,
        checkpoint: true,
        ..model
    };
    vec![
        small,
        large,
        wide_vocab,
        scratch,
        deep,
        checkpointed("135M-shaped, checkpointed", small),
        checkpointed("1.7B-shaped, checkpointed", large),
        checkpointed("24 layers from scratch, checkpointed", deep),
    ]
}

/// A transformer of random sizes.
fn random_model(seed: u64) -> Model {
    let mut rng = Rng::new(seed);
    let heads = *rng.pick(&[4, 8, 12, 16]);
    let dim = heads * *rng.pick(&[32, 64, 96, 128]);
    Model {
        name: "random",
        layers: 1 + rng.below(24) as usize,
        dim,
        ffn: dim * *rng.pick(&[2, 3, 4, 6]),
        heads,
        kv_heads: heads / *rng.pick(&[1, 2, 4]),
        vocab: *rng.pick(&[256, 8192, 32_000, 151_936]),
        batch: 1 + rng.below(8),
        seq: 1 << (5 + rng.below(6)),
        elem: *rng.pick(&[2, 4]),
        rank: *rng.pick(&[0, 4, 8, 64]),
        checkpoint: rng.below(3) == 0,
    }
}

#[test]
fn transformer_steps_pack() {
    for (seed, model) in models().into_iter().enumerate() {
        let items = model.step(seed as u64);
        let plan = plan_in(&items, BIG);
        println!("{}\n{}\n", model.name, plan.report);
        assert_eq!(plan.slab_bytes.len(), 1, "{}", model.name);
        assert!(
            plan.report.utilization >= 0.9,
            "{}: {}",
            model.name,
            plan.report
        );
    }
}

#[test]
fn random_transformer_steps_pack() {
    let mut used = Vec::new();
    for seed in 0..100 {
        let model = random_model(seed);
        let items = model.step(seed);
        let plan = plan_in(&items, BIG);
        used.push((plan.report.utilization, seed, model, plan.report));
    }
    used.sort_by(|a, b| a.0.total_cmp(&b.0));
    let under = used.iter().filter(|u| u.0 < 0.9).count();
    let mean = used.iter().map(|u| u.0).sum::<f64>() / used.len() as f64;
    println!(
        "100 random transformer steps: lowest {:.1}%, mean {:.1}%, {under} under 90%",
        100.0 * used[0].0,
        100.0 * mean
    );
    for ordering in ArenaOrdering::ALL {
        let of = |u: &(f64, u64, Model, ferrotensor_backend::ArenaReport)| {
            u.3.candidates
                .iter()
                .find(|c| c.ordering == ordering)
                .unwrap()
                .utilization
        };
        let lowest = used.iter().map(of).fold(1.0f64, f64::min);
        let mean = used.iter().map(of).sum::<f64>() / used.len() as f64;
        let kept = used.iter().filter(|u| u.3.ordering == ordering).count();
        println!(
            "  {ordering:<33} lowest {:.1}%, mean {:.1}%, kept {kept} times",
            100.0 * lowest,
            100.0 * mean
        );
    }
    for (_, seed, model, report) in used.iter().take(3) {
        println!("seed {seed}: {model:?}\n{report}\n");
    }
    assert!(under == 0, "{under} steps under 90%");
}

#[test]
fn transformer_steps_split_into_slabs() {
    for (seed, model) in models().into_iter().enumerate() {
        let items = model.step(seed as u64);
        let largest = items.iter().map(|i| i.bytes).max().unwrap();
        let whole = plan_in(&items, BIG);
        let max = largest.next_multiple_of(ARENA_ALIGNMENT) * 2;
        let split = plan_in(&items, max);
        println!(
            "{}: largest item {largest}, {} slabs of {max} (at least {}), {:.1}% used",
            model.name,
            split.report.slabs,
            split.report.min_slabs,
            100.0 * split.report.utilization
        );
        assert!(split.report.slabs >= whole.report.slabs);
        assert!(
            split.report.slabs <= split.report.min_slabs + 1,
            "{}: {}",
            model.name,
            split.report
        );
    }
}

#[test]
fn unstructured_items_still_pack_validly() {
    for seed in 0..5 {
        let mut rng = Rng::new(seed);
        let items = noise(&mut rng, 2000, 500, 1 << 22);
        let plan = plan_in(&items, BIG);
        println!("unstructured, seed {seed}:\n{}\n", plan.report);
    }
}

/// A step of 100,000 buffers, made of a deep transformer.
fn deep_step() -> Vec<ArenaItem> {
    let mut model = models()[0];
    model.layers = 2000;
    let mut items = model.step(1);
    assert!(items.len() >= 100_000, "{}", items.len());
    items.truncate(100_000);
    items
}

#[test]
#[ignore = "100,000 items: run in release, FERROTENSOR_ARENA_TIMING=1 to hold the time"]
fn a_hundred_thousand_items_plan_in_two_seconds() {
    let timed = std::env::var_os("FERROTENSOR_ARENA_TIMING").is_some();
    let mut rng = Rng::new(7);
    let unstructured = noise(&mut rng, 100_000, 200_000, 1 << 20);
    // The last says whether no ordering may be given up.
    let cases = [
        ("deep transformer, one slab", deep_step(), BIG, true),
        ("deep transformer, 2 GiB slabs", deep_step(), 1 << 31, false),
        ("unstructured", unstructured, BIG, false),
    ];
    for (name, items, max, all_finish) in cases {
        assert_eq!(items.len(), 100_000);
        let limits = ArenaLimits::new(max);
        let start = std::time::Instant::now();
        let plan = plan_arena(&items, &limits).unwrap();
        let took = start.elapsed();
        println!(
            "{name}: {} items in {:.3} s\n{}\n",
            items.len(),
            took.as_secs_f64(),
            plan.report
        );
        check(&items, &limits, &plan).unwrap();
        assert!(!all_finish || plan.report.given_up.is_empty(), "{name}");
        assert!(!timed || took.as_secs_f64() < 2.0, "{name} took {took:?}");
    }
}
