//! The static arena on a GPU: kernel work served from planned slabs gives the
//! values the buffer pool gives, without buffers made after the first step,
//! and stays right when a step is longer than the plan, holds a tensor past
//! its end, or binds two tensors of one slab. Slabs released between two
//! steps are freed and made again, and a pass larger than any before at its
//! place frees them before it runs. A traced step rounds no buffer up.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test gpu_static_arena -- --ignored --test-threads=1
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_autograd::StaticArena;
use ferrotensor_backend::{
    ArenaLayout, ComputeEngine, DType, LayoutSlot, SlabRange, UnifiedTensor, WgpuContext,
    ARENA_ALIGNMENT,
};
use std::sync::Arc;

fn gpu() -> (Arc<WgpuContext>, ComputeEngine) {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    (ctx, engine)
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn input(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + seed * 13) % 23) as f32 * 0.125 - 1.25)
        .collect()
}

/// A step of kernel work in a chain, so that temporaries die and their places
/// are used again, with a copy and a clear on the way.
fn work(ctx: &WgpuContext, engine: &ComputeEngine, x: &[f32]) -> Vec<f32> {
    let n = x.len();
    let a = UnifiedTensor::new(ctx, x, &[n]);
    let b = UnifiedTensor::empty(ctx, &[n]);
    engine.add(ctx, &a, &a, &b);
    let c = UnifiedTensor::empty(ctx, &[n]);
    engine.mul(ctx, &b, &a, &c);
    drop(a);
    let d = UnifiedTensor::empty(ctx, &[n]);
    engine.silu(ctx, &c, &d);
    drop(c);
    let e = UnifiedTensor::empty(ctx, &[n]);
    engine.copy_tensor(ctx, &d, &e, 0);
    drop(d);
    let zero = UnifiedTensor::zeros_on_gpu(ctx, &[n]);
    let f = UnifiedTensor::empty(ctx, &[n]);
    engine.add(ctx, &e, &zero, &f);
    drop((e, zero));
    let g = UnifiedTensor::empty(ctx, &[n]);
    engine.sub(ctx, &f, &b, &g);
    drop((b, f));
    read(ctx, &g)
}

#[test]
#[ignore = "needs a GPU"]
fn steps_from_the_arena_give_the_pool_values() {
    let (ctx, engine) = gpu();
    let inputs: Vec<Vec<f32>> = (0..5).map(|s| input(300, s)).collect();
    let expected: Vec<Vec<u32>> = inputs
        .iter()
        .map(|x| bits(&work(&ctx, &engine, x)))
        .collect();

    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let mut made = 0;
    for (step, x) in inputs.iter().enumerate() {
        // Stale bytes in every place: a kernel that reads before it writes
        // would see them.
        ctx.arena_fill(0xFF);
        arena.resume();
        let out = work(&ctx, &engine, x);
        arena.finish_step().unwrap();
        assert_eq!(bits(&out), expected[step], "step {step}");
        if step == 1 {
            made = ctx.pool.buffers_created();
        }
    }
    let stats = arena.stats();
    println!("{stats:?}, utilization {:.3}", stats.utilization());
    assert_eq!((stats.steps, stats.replans), (5, 0));
    assert_eq!(stats.allocations_after_first_step, 0, "{stats:?}");
    assert_eq!(stats.moved, 0, "{stats:?}");
    // Eight temporaries in each of the four steps after the first.
    assert_eq!(stats.served, 4 * 8, "{stats:?}");
    assert_eq!(ctx.pool.buffers_created(), made);
    assert!(stats.utilization() >= 0.9, "{stats:?}");

    drop(arena);
    assert!(ctx.arena_slab_bytes().is_empty());
    assert_eq!(bits(&work(&ctx, &engine, &inputs[0])), expected[0]);
}

/// A traced step rounds no buffer up to a size class, so it holds what a
/// planned step holds. Outside it the pool rounds as before.
#[test]
#[ignore = "needs a GPU"]
fn a_traced_step_rounds_no_buffer_up() {
    let (ctx, _) = gpu();
    // 400,000 bytes lie between two size classes.
    let make = || UnifiedTensor::empty(&ctx, &[100_000]);
    let slack = || ctx.memory().current().pool_slack_bytes;
    let before = make();
    assert!(slack() > 0);
    drop(before);
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    arena.resume();
    let traced = make();
    assert_eq!(slack(), 0);
    drop(traced);
    arena.finish_step().unwrap();
    drop(arena);
    let _after = make();
    assert!(slack() > 0);
}

#[test]
#[ignore = "needs a GPU"]
fn one_tensor_too_many_is_counted() {
    let (ctx, engine) = gpu();
    let x = input(300, 2);
    let expected = bits(&work(&ctx, &engine, &x));
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    for step in 0..3 {
        arena.resume();
        assert_eq!(bits(&work(&ctx, &engine, &x)), expected, "step {step}");
        if step == 2 {
            assert_eq!(arena.stats().allocations_after_first_step, 0);
            // The plan has no place for this one.
            let extra = UnifiedTensor::empty(&ctx, &[4]);
            assert_eq!(arena.stats().allocations_after_first_step, 1);
            drop(extra);
        }
        arena.finish_step().unwrap();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn released_slabs_are_freed_and_made_again() {
    let (ctx, engine) = gpu();
    let x = input(300, 3);
    let expected = bits(&work(&ctx, &engine, &x));
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    for step in 0..4 {
        arena.resume();
        assert_eq!(bits(&work(&ctx, &engine, &x)), expected, "step {step}");
        arena.finish_step().unwrap();
        let held: u64 = ctx.arena_slab_bytes().iter().sum();
        assert!(held > 0, "step {step}");
        let live = ctx.memory().live_bytes();
        arena.release_slabs();
        assert!(ctx.arena_slab_bytes().is_empty(), "step {step}");
        assert!(ctx.memory().live_bytes() + held <= live, "step {step}");
        assert_eq!(arena.stats().arena_bytes, held, "step {step}");
        // Work between two steps, as an evaluation is.
        assert_eq!(bits(&work(&ctx, &engine, &x)), expected, "step {step}");
    }
    let stats = arena.stats();
    assert_eq!((stats.steps, stats.replans), (4, 0), "{stats:?}");
    assert_eq!(stats.allocations_after_first_step, 0, "{stats:?}");
    assert_eq!(stats.served, 3 * 8, "{stats:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_step_released_part_way_is_not_planned_from() {
    let (ctx, engine) = gpu();
    let short = input(64, 1);
    let long = input(640, 2);
    let expected = bits(&work(&ctx, &engine, &long));
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let whole_step = |arena: &mut StaticArena| {
        arena.resume();
        work(&ctx, &engine, &short);
        assert_eq!(bits(&work(&ctx, &engine, &long)), expected);
        arena.finish_step().unwrap();
    };
    whole_step(&mut arena);
    let planned = arena.stats().arena_bytes;

    arena.resume();
    work(&ctx, &engine, &short);
    arena.release_slabs();
    arena.resume();
    assert_eq!(bits(&work(&ctx, &engine, &long)), expected);
    arena.finish_step().unwrap();
    let cut = arena.stats();
    assert_eq!((cut.replans, cut.arena_bytes), (0, planned), "{cut:?}");

    whole_step(&mut arena);
    let stats = arena.stats();
    assert_eq!(
        (stats.replans, stats.allocations_after_first_step),
        (0, cut.allocations_after_first_step),
        "{stats:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_longer_step_takes_from_the_pool_and_is_planned_again() {
    let (ctx, engine) = gpu();
    let lengths = [64, 64, 640, 640, 64, 640];
    let inputs: Vec<Vec<f32>> = lengths
        .iter()
        .enumerate()
        .map(|(s, &n)| input(n, s))
        .collect();
    let expected: Vec<Vec<u32>> = inputs
        .iter()
        .map(|x| bits(&work(&ctx, &engine, x)))
        .collect();

    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let mut allocations = Vec::new();
    for (step, x) in inputs.iter().enumerate() {
        ctx.arena_fill(0xFF);
        arena.resume();
        let out = work(&ctx, &engine, x);
        arena.finish_step().unwrap();
        assert_eq!(bits(&out), expected[step], "step {step}");
        allocations.push(arena.stats().allocations_after_first_step);
    }
    let stats = arena.stats();
    println!("{stats:?}, allocations after each step {allocations:?}");
    assert_eq!(stats.replans, 1, "{stats:?}");
    assert_eq!(allocations[1], 0);
    assert!(
        allocations[2] > 0,
        "the longer step must come from the pool"
    );
    assert_eq!(
        &allocations[2..],
        &[allocations[2]; 4],
        "planned again: {allocations:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_larger_pass_frees_the_slabs_before_it_runs() {
    let (ctx, engine) = gpu();
    // Two passes a step. The second one grows in the third step, though not
    // past what the first one had before.
    let steps = [[640, 64], [640, 64], [64, 640], [64, 640]];
    let kept = input(64, 9);
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let mut allocations = Vec::new();
    for (step, lengths) in steps.iter().enumerate() {
        let inputs = [input(lengths[0], step), input(lengths[1], step + 1)];
        let expected = inputs.each_ref().map(|x| bits(&work(&ctx, &engine, x)));
        ctx.arena_fill(0xFF);
        arena.resume_sized(&[lengths[0] as u64]);
        // Held into the second pass, as gradients are.
        let held = UnifiedTensor::new(&ctx, &kept, &[64]);
        assert_eq!(bits(&work(&ctx, &engine, &inputs[0])), expected[0]);
        arena.pause();
        arena.resume_sized(&[lengths[1] as u64]);
        let slabs: u64 = ctx.arena_slab_bytes().iter().sum();
        assert_eq!(slabs == 0, step == 0 || step == 2, "step {step}");
        assert_eq!(bits(&work(&ctx, &engine, &inputs[1])), expected[1]);
        assert_eq!(bits(&read(&ctx, &held)), bits(&kept), "step {step}");
        drop(held);
        arena.finish_step().unwrap();
        allocations.push(arena.stats().allocations_after_first_step);
    }
    let stats = arena.stats();
    println!("{stats:?}, allocations after each step {allocations:?}");
    assert_eq!((stats.steps, stats.replans), (4, 1), "{stats:?}");
    assert_eq!(allocations[1], 0, "{allocations:?}");
    assert!(allocations[2] > 0, "{allocations:?}");
    assert_eq!(allocations[3], allocations[2], "planned again");
}

#[test]
#[ignore = "needs a GPU"]
fn a_tensor_held_past_its_step_keeps_its_value() {
    let (ctx, engine) = gpu();
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let mut held = Vec::new();
    for step in 0..4 {
        arena.resume();
        let x = UnifiedTensor::new(&ctx, &[step as f32; 64], &[64]);
        let y = UnifiedTensor::empty(&ctx, &[64]);
        engine.add(&ctx, &x, &x, &y);
        drop(x);
        // The first step drops it, so that it has a place; later steps hold it.
        if step > 0 {
            held.push(y);
        } else {
            drop(y);
        }
        arena.finish_step().unwrap();
    }
    for (i, y) in held.iter().enumerate() {
        assert_eq!(read(&ctx, y), [2.0 * (i + 1) as f32; 64], "held {i}");
    }
    let stats = arena.stats();
    assert!(stats.allocations_after_first_step >= 3, "{stats:?}");
    drop(arena);
    for (i, y) in held.iter().enumerate() {
        assert_eq!(
            read(&ctx, y),
            [2.0 * (i + 1) as f32; 64],
            "held {i} after release"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_pair_in_one_slab_goes_through_a_temporary() {
    let (ctx, engine) = gpu();
    let x_in = input(100, 1);
    let run = || {
        let x = UnifiedTensor::new(&ctx, &x_in, &[100]);
        let y = UnifiedTensor::empty(&ctx, &[100]);
        engine.add(&ctx, &x, &x, &y);
        let z = UnifiedTensor::empty(&ctx, &[100]);
        engine.copy_tensor(&ctx, &y, &z, 0);
        read(&ctx, &z)
    };
    let expected = bits(&run());

    ctx.arena_resume();
    run();
    let trace = ctx.arena_close();
    assert_eq!(trace.apart, [(0, 1), (1, 2)]);

    // Every temporary side by side in one slab, against the pairs.
    let mut end = 0;
    let slots = trace
        .nodes
        .iter()
        .map(|node| {
            let bytes = node.bytes.next_multiple_of(ARENA_ALIGNMENT);
            let place = SlabRange {
                slab: 0,
                offset: end,
                bytes,
            };
            end += bytes;
            LayoutSlot {
                site: node.site,
                place: Some(place),
            }
        })
        .collect();
    ctx.arena_install(&ArenaLayout {
        slab_bytes: vec![end],
        slots,
    });
    let before = ctx.arena_counters();
    for _ in 0..2 {
        ctx.arena_fill(0xFF);
        ctx.arena_resume();
        let out = run();
        ctx.arena_close();
        assert_eq!(bits(&out), expected);
    }
    let after = ctx.arena_counters();
    assert_eq!(after.served - before.served, 6);
    // The add's output and the copy's ends, each step.
    assert_eq!(after.moved - before.moved, 4);
    ctx.arena_release();
    assert!(ctx.arena_slab_bytes().is_empty());
}

#[test]
#[ignore = "needs a GPU"]
fn unpooled_tensors_start_at_zero_and_writes_reach_their_place() {
    let (ctx, _engine) = gpu();
    let written: Vec<f32> = input(64, 3);
    let mut arena = StaticArena::new(Arc::clone(&ctx));
    for step in 0..3 {
        ctx.arena_fill(0xFF);
        arena.resume();
        let zero = UnifiedTensor::empty_unpooled(&ctx, &[64], DType::FP32);
        let w = UnifiedTensor::empty(&ctx, &[64]);
        let bytes: Vec<u8> = written.iter().flat_map(|v| v.to_ne_bytes()).collect();
        w.write_data(&ctx, &bytes);
        assert_eq!(read(&ctx, &zero), [0.0; 64], "step {step}");
        assert_eq!(bits(&read(&ctx, &w)), bits(&written), "step {step}");
        drop((zero, w));
        arena.finish_step().unwrap();
    }
    let stats = arena.stats();
    assert_eq!(stats.served, 4, "{stats:?}");
    assert_eq!(stats.allocations_after_first_step, 0, "{stats:?}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_range_moved_in_a_later_step_is_planned_apart() {
    let (ctx, engine) = gpu();
    let x_in = input(64, 1);
    // `b` comes from `x` in the first step and from `a` in the later ones, so
    // the first plan has no reason to keep `a` and `b` apart.
    let run = |chained: bool| {
        let x = UnifiedTensor::new(&ctx, &x_in, &[64]);
        let a = UnifiedTensor::empty(&ctx, &[64]);
        engine.add(&ctx, &x, &x, &a);
        let b = UnifiedTensor::empty(&ctx, &[64]);
        let from = if chained { &a } else { &x };
        engine.add(&ctx, from, from, &b);
        (bits(&read(&ctx, &a)), bits(&read(&ctx, &b)))
    };
    let expected = [run(false), run(true)];

    let mut arena = StaticArena::new(Arc::clone(&ctx));
    let (mut moved, mut allocations) = (Vec::new(), Vec::new());
    for (step, chained) in [false, true, true, true].into_iter().enumerate() {
        ctx.arena_fill(0xFF);
        arena.resume();
        let out = run(chained);
        arena.finish_step().unwrap();
        assert_eq!(out, expected[usize::from(chained)], "step {step}");
        moved.push(ctx.arena_counters().moved);
        allocations.push(arena.stats().allocations_after_first_step);
    }
    let stats = arena.stats();
    println!("{stats:?}, moved {moved:?}, allocations {allocations:?}");
    // The second step moves one range and is planned again; no later one does.
    assert_eq!(moved, [0, 1, 1, 1], "{stats:?}");
    assert_eq!(stats.replans, 1, "{stats:?}");
    assert_eq!(&allocations[1..], &[allocations[1]; 3], "{allocations:?}");
}
