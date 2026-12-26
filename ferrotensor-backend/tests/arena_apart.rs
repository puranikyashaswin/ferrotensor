//! The planner that keeps some pairs of items in different slabs: cases worked
//! out by hand, its errors, and random cases checked from the plan alone. No
//! GPU.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{
    plan_arena, plan_arena_apart, ArenaError, ArenaItem, ArenaLimits, SlabPlan, ARENA_ALIGNMENT,
};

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

/// The most padded bytes in use at one time, counted from the items alone.
fn peak_bytes(items: &[ArenaItem]) -> u64 {
    let span = |i: &ArenaItem| {
        if i.shareable {
            (i.birth, i.death)
        } else {
            (0, u64::MAX)
        }
    };
    items
        .iter()
        .map(|at| {
            let at = span(at).0;
            items
                .iter()
                .filter(|i| span(i).0 <= at && at <= span(i).1)
                .map(|i| i.bytes.next_multiple_of(ARENA_ALIGNMENT.max(i.align)))
                .sum()
        })
        .max()
        .unwrap_or(0)
}

/// Proves from the plan alone that it is valid: offsets aligned and inside
/// their slab, items in use at the same time on different bytes, the two of
/// every pair in different slabs, and the totals.
fn check(items: &[ArenaItem], apart: &[(usize, usize)], max: u64, plan: &SlabPlan) {
    assert_eq!(plan.placements.len(), items.len());
    for &bytes in &plan.slab_bytes {
        assert!(bytes <= max && bytes % ARENA_ALIGNMENT == 0, "{bytes}");
    }
    for (item, p) in items.iter().zip(&plan.placements) {
        assert_eq!(p.id, item.id);
        assert_eq!(p.offset % ARENA_ALIGNMENT.max(item.align), 0);
        assert!(p.offset + item.bytes <= plan.slab_bytes[p.slab]);
    }
    let meet = |a: &ArenaItem, b: &ArenaItem| {
        !a.shareable || !b.shareable || (a.birth <= b.death && b.birth <= a.death)
    };
    for (i, (a, p)) in items.iter().zip(&plan.placements).enumerate() {
        for (b, q) in items.iter().zip(&plan.placements).skip(i + 1) {
            if p.slab == q.slab && meet(a, b) && a.bytes > 0 && b.bytes > 0 {
                assert!(
                    p.offset + a.bytes <= q.offset || q.offset + b.bytes <= p.offset,
                    "items {} and {} overlap in slab {}",
                    a.id,
                    b.id,
                    p.slab
                );
            }
        }
    }
    for &(a, b) in apart {
        if a != b && a < items.len() && b < items.len() {
            let (p, q) = (&plan.placements[a], &plan.placements[b]);
            assert_ne!(p.slab, q.slab, "pair ({a}, {b}) shares slab {}", p.slab);
        }
    }
    let total: u64 = plan.slab_bytes.iter().sum();
    assert_eq!(plan.arena_bytes, total);
    assert_eq!(plan.lower_bound_bytes, peak_bytes(items));
    let used = if total == 0 {
        1.0
    } else {
        plan.lower_bound_bytes as f64 / total as f64
    };
    assert_eq!(plan.utilization, used);
}

/// Plans with slabs of at most `max` bytes and checks the plan.
fn apart_in(items: &[ArenaItem], apart: &[(usize, usize)], max: u64) -> SlabPlan {
    let plan = plan_arena_apart(items, apart, &ArenaLimits::new(max)).unwrap();
    check(items, apart, max, &plan);
    plan
}

fn slabs(plan: &SlabPlan) -> Vec<usize> {
    plan.placements.iter().map(|p| p.slab).collect()
}

#[test]
fn a_chain_alternates_between_two_slabs() {
    // 1 is computed from 0, 2 from 1, and so on.
    let items: Vec<ArenaItem> = (0..6).map(|i| item(i, 2 * i, 2 * i + 2, 1024)).collect();
    let apart: Vec<(usize, usize)> = (1..6).map(|i| (i - 1, i)).collect();
    let plan = apart_in(&items, &apart, BIG);
    assert_eq!(plan.slab_bytes, [1024, 1024]);
    let s = slabs(&plan);
    assert!(s.windows(2).all(|w| w[0] != w[1]), "{s:?}");
}

#[test]
fn three_that_all_meet_take_three_slabs() {
    let items = [item(0, 0, 3, 512), item(1, 1, 3, 512), item(2, 2, 3, 512)];
    let plan = apart_in(&items, &[(0, 1), (1, 2), (2, 0)], BIG);
    assert_eq!(plan.slab_bytes, [512, 512, 512]);
}

#[test]
fn a_pair_is_kept_apart_even_when_their_lifetimes_do_not_meet() {
    let items = [item(0, 0, 0, 256), item(1, 5, 5, 256)];
    let plan = apart_in(&items, &[(0, 1)], BIG);
    assert_eq!(plan.slab_bytes.len(), 2);
    assert_eq!(apart_in(&items, &[], BIG).slab_bytes, [256]);
}

#[test]
fn a_pair_with_itself_or_past_the_end_is_ignored() {
    let items = [item(0, 0, 1, 256), item(1, 0, 1, 256)];
    let plan = apart_in(&items, &[(0, 0), (1, 7), (9, 9)], BIG);
    assert_eq!(plan.slab_bytes, [512]);
}

#[test]
fn an_empty_plan_is_fully_used() {
    let plan = apart_in(&[], &[(0, 1)], BIG);
    assert!(plan.slab_bytes.is_empty() && plan.arena_bytes == 0);
    assert_eq!(plan.utilization, 1.0);
}

#[test]
fn errors_come_through_from_the_planner() {
    let limits = ArenaLimits::new(1024);
    let died = plan_arena_apart(&[item(3, 4, 2, 8)], &[], &limits);
    assert!(
        matches!(died, Err(ArenaError::DeathBeforeBirth { .. })),
        "{died:?}"
    );
    let large = plan_arena_apart(&[item(3, 0, 1, 4096)], &[], &limits);
    assert!(large.is_err(), "{large:?}");
}

/// A splitmix64 stream.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

/// `n` items with any lifetime and size, some empty, some unshareable, and
/// pairs among those alive at the same time, as one dispatch would make them.
fn noise(rng: &mut Rng, n: u64) -> (Vec<ArenaItem>, Vec<(usize, usize)>) {
    let items: Vec<ArenaItem> = (0..n)
        .map(|id| {
            let birth = rng.below(60);
            let long = rng.below(4) == 0;
            let death = birth + rng.below(if long { 60 } else { 6 });
            let scale = 4 + rng.below(9);
            let bytes = if rng.below(20) == 0 {
                0
            } else {
                1 + rng.below(1 << scale)
            };
            let align = [1, 4, 16, 256, 512][rng.below(5) as usize];
            ArenaItem {
                align,
                shareable: rng.below(20) != 0,
                ..item(id, birth, death, bytes)
            }
        })
        .collect();
    let mut apart = Vec::new();
    for (i, a) in items.iter().enumerate() {
        for (j, b) in items.iter().enumerate().skip(i + 1) {
            if a.birth <= b.death && b.birth <= a.death && rng.below(8) == 0 {
                apart.push((i, j));
            }
        }
    }
    (items, apart)
}

#[test]
fn random_cases_keep_every_pair_apart() {
    for seed in 0..300 {
        let mut rng = Rng(seed);
        let n = 1 + rng.below(120);
        let (items, apart) = noise(&mut rng, n);
        let plan = apart_in(&items, &apart, BIG);
        // The same items give the same plan.
        assert_eq!(plan, apart_in(&items, &apart, BIG), "seed {seed}");
        // Slabs no larger than a small buffer.
        apart_in(&items, &apart, 8192);
        // Without pairs it is the plain planner's plan.
        let plain = plan_arena(&items, &ArenaLimits::new(BIG)).unwrap();
        let free = apart_in(&items, &[], BIG);
        assert_eq!(free.placements, plain.placements, "seed {seed}");
        assert_eq!(free.slab_bytes, plain.slab_bytes, "seed {seed}");
    }
}

/// A training step of `layers` layers: each activation is computed from the
/// one before and kept until its backward kernel, which computes the gradient
/// below from it and from the gradient above.
fn step_of(layers: u64, sizes: &[u64]) -> (Vec<ArenaItem>, Vec<(usize, usize)>) {
    let mut items = Vec::new();
    let mut apart = Vec::new();
    let end = 2 * layers + 1;
    let size = |l: u64| sizes[(l % sizes.len() as u64) as usize];
    // Activations 0..=layers, then gradients layers-1 down to 0.
    for l in 0..=layers {
        items.push(item(l, l, end - l, size(l)));
        if l > 0 {
            apart.push((l as usize - 1, l as usize));
        }
    }
    let grad = |l: u64| (layers + 1 + (layers - l)) as usize;
    for l in (0..=layers).rev() {
        let born = end - l;
        items.push(item(items.len() as u64, born, born + 1, size(l)));
        apart.push((l as usize, grad(l)));
        if l < layers {
            apart.push((grad(l + 1), grad(l)));
        }
    }
    (items, apart)
}

#[test]
fn a_training_step_uses_nine_tenths_of_its_slabs() {
    for layers in [1, 2, 8, 30] {
        for sizes in [&[4096][..], &[65536, 4096, 4096, 16384][..]] {
            let (items, apart) = step_of(layers, sizes);
            let plan = apart_in(&items, &apart, BIG);
            println!(
                "{layers} layers, sizes {sizes:?}: {} slabs, utilization {:.3}",
                plan.slab_bytes.len(),
                plan.utilization
            );
            assert!(plan.utilization >= 0.9, "{layers} layers: {plan:?}");
        }
    }
}
