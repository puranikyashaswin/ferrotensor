//! Buffer pool overflow and the awaiting-GPU counter on a real device.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test pool_reuse -- --ignored --test-threads=1
//! ```
#![allow(clippy::expect_used)]

use ferrotensor_backend::memory::wgpu_buffer_size;
use ferrotensor_backend::pool::{size_class, PoolTraining, DEFAULT_MAX_POOLED_BYTES};
use ferrotensor_backend::{
    wgpu, ComputeEngine, MemoryCategory, StagingPool, UnifiedTensor, WgpuContext,
};
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const N: usize = 1024;

fn setup() -> (WgpuContext, ComputeEngine, UnifiedTensor) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    // Nothing is kept once the GPU is done with it, so any reuse below is
    // reuse beyond the cap.
    ctx.pool.set_max_pooled_bytes(0);
    let src = UnifiedTensor::new(&ctx, &[1.0; N], &[N]);
    ctx.synchronize();
    (ctx, engine, src)
}

/// Waits for all submitted work by polling, without `synchronize`, so only
/// the bookkeeping the context does on submissions and polls runs.
fn wait_for_gpu(ctx: &WgpuContext) {
    let done = Arc::new(AtomicBool::new(false));
    let flag = done.clone();
    ctx.queue
        .on_submitted_work_done(move || flag.store(true, Ordering::Release));
    while !done.load(Ordering::Acquire) {
        assert!(
            ctx.device.poll(wgpu::PollType::Poll).is_ok(),
            "the device was lost"
        );
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn freed_buffer_is_reused_beyond_the_cap_with_overflow() {
    let (ctx, engine, src) = setup();
    let mem = ctx.memory();
    let bytes = wgpu_buffer_size(N as u64 * 4);

    ctx.pool.set_overflow(true);
    let created = ctx.pool.buffers_created();
    let reused = ctx.pool.buffers_reused();
    let a = UnifiedTensor::empty(&ctx, &[N]);
    engine.copy_tensor(&ctx, &src, &a, 0);
    drop(a);
    assert_eq!(ctx.pool.pooled_bytes(), bytes, "kept beyond the cap");
    assert_eq!(mem.awaiting_gpu_bytes(), 0);
    // The copy into `a` is still recorded, not run; `b` gets its buffer and
    // is written after it.
    let b = UnifiedTensor::empty(&ctx, &[N]);
    assert_eq!(
        ctx.pool.buffers_created(),
        created + 1,
        "one buffer for both"
    );
    assert_eq!(ctx.pool.buffers_reused(), reused + 1);
    assert_eq!(ctx.pool.pooled_bytes(), 0);
    engine.gradient_scale(&ctx, &src, 2.0);
    engine.copy_tensor(&ctx, &src, &b, 0);
    assert_eq!(
        pollster::block_on(b.to_vec(&ctx)).expect("GPU readback"),
        vec![2.0; N]
    );
    drop(b);
    assert_eq!(ctx.pool.pooled_bytes(), bytes);
    // Once the GPU has finished, the next wait trims the pool to its cap.
    ctx.synchronize();
    assert_eq!(ctx.pool.pooled_bytes(), 0, "trimmed to the cap");
    assert_eq!(mem.pool_idle_bytes(), 0);
    assert_eq!(mem.awaiting_gpu_bytes(), 0, "trimmed buffers are destroyed");

    // Without overflow the same sequence allocates twice.
    ctx.pool.set_overflow(false);
    let created = ctx.pool.buffers_created();
    let c = UnifiedTensor::empty(&ctx, &[N]);
    engine.copy_tensor(&ctx, &src, &c, 0);
    drop(c);
    assert_eq!(ctx.pool.pooled_bytes(), 0);
    assert_eq!(mem.awaiting_gpu_bytes(), bytes, "dropped past the cap");
    let d = UnifiedTensor::empty(&ctx, &[N]);
    assert_eq!(ctx.pool.buffers_created(), created + 2);
    drop(d);
    ctx.synchronize();
    assert_eq!(mem.awaiting_gpu_bytes(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn awaiting_gpu_counts_only_unfinished_work() {
    let (ctx, engine, src) = setup();
    let mem = ctx.memory();
    let bytes = wgpu_buffer_size(N as u64 * 4);
    ctx.pool.set_overflow(false);
    assert_eq!(mem.awaiting_gpu_bytes(), 0);

    let a = UnifiedTensor::empty(&ctx, &[N]);
    engine.copy_tensor(&ctx, &src, &a, 0);
    drop(a);
    ctx.flush();
    // Recorded in the next batch, which is not submitted.
    let b = UnifiedTensor::empty(&ctx, &[N]);
    engine.copy_tensor(&ctx, &src, &b, 0);
    drop(b);
    assert_eq!(mem.awaiting_gpu_bytes(), 2 * bytes);

    // The first batch finishes; no synchronize, no read back.
    wait_for_gpu(&ctx);
    assert_eq!(
        mem.awaiting_gpu_bytes(),
        bytes,
        "only the unsubmitted batch's buffer is still counted"
    );
    assert_eq!(mem.peak_awaiting_gpu_bytes(), 2 * bytes);
    ctx.synchronize();
    assert_eq!(mem.awaiting_gpu_bytes(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn waiting_for_a_submission_trims_the_idle_buffers_it_used() {
    let (ctx, engine, src) = setup();
    let bytes = wgpu_buffer_size(N as u64 * 4);
    ctx.pool.set_overflow(true);
    let synchronizes = ctx.gpu_counters().synchronizes;

    let a = UnifiedTensor::empty(&ctx, &[N]);
    engine.copy_tensor(&ctx, &src, &a, 0);
    drop(a);
    let mark = ctx.submission_mark();
    // Submitted, but not known to be finished: kept beyond the cap.
    assert_eq!(ctx.pool.pooled_bytes(), bytes);

    ctx.wait_for_submission(mark);
    assert_eq!(ctx.pool.pooled_bytes(), 0, "trimmed to the cap");
    assert_eq!(ctx.memory().pool_idle_bytes(), 0);
    assert_eq!(ctx.gpu_counters().synchronizes, synchronizes);

    // A mark with nothing new recorded returns at once.
    let mark = ctx.submission_mark();
    ctx.wait_for_submission(mark);
    assert_eq!(ctx.pool.pooled_bytes(), 0);
}

/// Copies `n` ones into a new pooled tensor of `n` elements.
fn ones(ctx: &WgpuContext, engine: &ComputeEngine, n: usize) -> UnifiedTensor {
    let src = UnifiedTensor::new(ctx, &vec![1.0; n], &[n]);
    let out = UnifiedTensor::empty(ctx, &[n]);
    engine.copy_tensor(ctx, &src, &out, 0);
    out
}

#[test]
#[ignore = "needs a GPU"]
fn a_buffer_larger_than_its_tensor_is_bound_to_the_tensors_bytes() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    // 1,024 and 1,000 elements are 4,096 and 4,000 bytes, one size class.
    drop(ones(&ctx, &engine, 1024));
    let created = ctx.pool.buffers_created();
    let small = ones(&ctx, &engine, 1000);
    assert_eq!(ctx.pool.buffers_created(), created, "the class's buffer");
    assert_eq!(small.size_in_bytes(), 4000);

    // The kernel runs 1,024 threads (16 groups of 64) and stops at
    // `arrayLength`: with the whole buffer bound it would scale the 24
    // elements past the tensor too.
    engine.gradient_scale(&ctx, &small, 2.0);
    drop(small);
    let whole = UnifiedTensor::empty(&ctx, &[1024]);
    assert_eq!(ctx.pool.buffers_created(), created, "the same buffer again");
    let values = pollster::block_on(whole.to_vec(&ctx)).expect("GPU readback");
    assert_eq!(values.len(), 1024);
    assert!(values[..1000].iter().all(|&v| v == 2.0), "scaled");
    assert!(values[1000..].iter().all(|&v| v == 1.0), "past the tensor");
}

#[test]
#[ignore = "needs a GPU"]
fn buffer_creations_stay_flat_when_the_length_changes_every_step() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    // One step holds a few activations of `len` rows at once, as a forward
    // pass does, then frees them.
    let step = |len: usize| {
        let live = [
            ones(&ctx, &engine, len * 64),
            ones(&ctx, &engine, len * 64),
            ones(&ctx, &engine, len * 256),
            ones(&ctx, &engine, len * len),
        ];
        for tensor in &live {
            engine.gradient_scale(&ctx, tensor, 1.0);
        }
    };
    let created_over = |lengths: &[usize]| {
        let before = ctx.pool.buffers_created();
        for &len in lengths {
            step(len);
        }
        ctx.pool.buffers_created() - before
    };

    // Warm up on every second length (a class spans about 4% of a length or
    // more at these sizes), then run every length from 100 to 200 in an
    // order that changes the size on every step.
    let warm: Vec<usize> = (100..=200).step_by(2).collect();
    let created_warm = created_over(&warm);
    let all: Vec<usize> = (0..=100).map(|i| 100 + (i * 37) % 101).collect();
    assert_eq!(all.len(), 101);
    let created_all = created_over(&all);
    let created_again = created_over(&all);
    let _ = writeln!(
        std::io::stderr(),
        "buffers created: {created_warm} over {} warm-up steps, {created_all} over {} steps \
         of new lengths, {created_again} over the same steps again",
        warm.len(),
        all.len(),
    );
    assert_eq!(created_all, 0, "every new length is in a class seen before");
    assert_eq!(created_again, 0);
}

#[test]
#[ignore = "needs a GPU"]
fn a_larger_idle_buffer_serves_a_smaller_request_up_to_twice_its_class() {
    let ctx = pollster::block_on(WgpuContext::new());
    let pool = &ctx.pool;

    let (big, big_rank) = pool.get_with_rank(&ctx.device, 8192);
    assert_eq!(big.size(), 8192);
    pool.return_buffer_with_rank(big.size(), big_rank, big);
    let created = pool.buffers_created();

    // 5,000 bytes is class 5,120, and the idle 8,192 is within twice that.
    let (reused, reused_rank) = pool.get_with_rank(&ctx.device, 5000);
    assert_eq!(reused.size(), 8192, "the idle buffer, not a new one");
    assert_eq!(pool.buffers_created(), created);
    pool.return_buffer_with_rank(reused.size(), reused_rank, reused);

    // 3,000 bytes is class 3,072; twice that is 6,144, below the idle 8,192.
    let (small, small_rank) = pool.get_with_rank(&ctx.device, 3000);
    assert_eq!(small.size(), 3072);
    assert_eq!(pool.buffers_created(), created + 1);

    // The exact class comes first: 3,072 is idle now, so 3,000 takes it, not 8,192.
    pool.return_buffer_with_rank(small.size(), small_rank, small);
    let (again, _) = pool.get_with_rank(&ctx.device, 3000);
    assert_eq!(again.size(), 3072);
    assert_eq!(pool.buffers_created(), created + 1);
}

#[test]
#[ignore = "needs a GPU"]
fn the_extra_bytes_of_a_reused_larger_buffer_are_pool_slack() {
    let ctx = pollster::block_on(WgpuContext::new());
    let mem = ctx.memory();

    // 2,048 elements are 8,192 bytes; the buffer goes idle in the pool.
    drop(UnifiedTensor::empty(&ctx, &[2048]));
    ctx.synchronize();
    let created = ctx.pool.buffers_created();
    let (live, slack, idle) = (
        mem.live_bytes(),
        mem.pool_slack_bytes(),
        mem.pool_idle_bytes(),
    );
    let other = mem
        .current()
        .category(MemoryCategory::Other)
        .allocated_bytes;

    // 1,792 elements are 7,168 bytes, class 7,168; the idle 8,192 serves it.
    let grad = UnifiedTensor::empty(&ctx, &[1792]);
    assert_eq!(ctx.pool.buffers_created(), created, "the idle buffer");
    assert_eq!(grad.size_in_bytes(), 7168);
    let now = mem.current();
    assert_eq!(
        now.category(MemoryCategory::Other).allocated_bytes,
        other + 7168,
        "the category counts the bytes the tensor asked for"
    );
    assert_eq!(now.pool_slack_bytes, slack + 1024);
    assert_eq!(mem.live_bytes(), live + 8192, "the buffer's bytes");
    assert_eq!(mem.pool_idle_bytes(), idle - 8192);
    let sum: u64 = now.categories.iter().map(|c| c.allocated_bytes).sum();
    assert_eq!(sum + now.pool_slack_bytes, now.live_bytes);

    drop(grad);
    assert_eq!(mem.pool_slack_bytes(), slack);
    assert_eq!(mem.live_bytes(), live);
    assert_eq!(
        mem.pool_idle_bytes(),
        idle,
        "the 8,192 bytes are idle again"
    );
}

/// Elements of an f32 tensor whose pool buffer is 32 MiB.
const BIG: usize = 8 << 20;

#[test]
#[ignore = "needs a GPU"]
fn an_idle_pool_holds_128_mib_by_default_and_a_set_cap_replaces_that() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let src = UnifiedTensor::new(&ctx, &[1.0; N], &[N]);
    ctx.pool.set_overflow(true);
    let mem = ctx.memory();

    // By hand: of six 32 MiB buffers, 128 MiB holds four, 64 MiB two and
    // 512 MiB all six. `None` leaves the pool at its default.
    for (cap, kept) in [(None, 4), (Some(64 << 20), 2), (Some(512 << 20), 6)] {
        ctx.synchronize();
        ctx.pool.clear();
        match cap {
            Some(cap) => ctx.pool.set_max_pooled_bytes(cap),
            None => assert_eq!(ctx.pool.max_pooled_bytes(), 134_217_728),
        }
        let six: Vec<_> = (0..6)
            .map(|_| {
                let tensor = UnifiedTensor::empty(&ctx, &[BIG]);
                engine.copy_tensor(&ctx, &src, &tensor, 0);
                tensor
            })
            .collect();
        drop(six);
        assert_eq!(
            ctx.pool.pooled_bytes(),
            6 * 33_554_432,
            "{cap:?}: all kept while the GPU has not run the copies"
        );

        ctx.synchronize();
        assert_eq!(ctx.pool.pooled_bytes(), kept * 33_554_432, "{cap:?}");
        assert_eq!(mem.pool_idle_bytes(), kept * 33_554_432, "{cap:?}");
        assert_eq!(mem.awaiting_gpu_bytes(), 0, "{cap:?}: the rest is gone");

        // The idle buffers serve that many requests; one more is new.
        let created = ctx.pool.buffers_created();
        let again: Vec<_> = (0..=kept)
            .map(|_| UnifiedTensor::empty(&ctx, &[BIG]))
            .collect();
        assert_eq!(ctx.pool.buffers_created(), created + 1, "{cap:?}");
        drop(again);
    }
}

/// A second read-back through a pool takes the staging buffer the first one
/// handed back, and gives the values of its own copy.
#[test]
#[ignore = "needs a GPU"]
fn a_staging_pool_hands_its_buffer_to_the_next_read_back() {
    let (ctx, _, src) = setup();
    let other = UnifiedTensor::new(&ctx, &[2.0; N], &[N]);
    let pool = StagingPool::default();

    let first = UnifiedTensor::start_readback_parts(&ctx, &[(&src, 0..N)], Some(&pool));
    assert_eq!(first.finish(&ctx).expect("the first"), [vec![1.0; N]]);
    let kept = pool.idle_bytes();
    assert_eq!(kept, N as u64 * 4);

    let second = UnifiedTensor::start_readback_parts(&ctx, &[(&other, 0..N)], Some(&pool));
    assert_eq!(
        pool.idle_bytes(),
        0,
        "a buffer was made beside the one kept"
    );
    assert_eq!(second.finish(&ctx).expect("the second"), [vec![2.0; N]]);
    assert_eq!(pool.idle_bytes(), kept);
}

/// A read-back of another size lets the kept buffers go, so that a layout that
/// changes from one read-back to the next leaves no buffers behind.
#[test]
#[ignore = "needs a GPU"]
fn a_staging_pool_drops_buffers_of_a_size_no_longer_asked_for() {
    let (ctx, _, src) = setup();
    let pool = StagingPool::default();

    for words in [N, N / 2, N / 4] {
        let pending = UnifiedTensor::start_readback_parts(&ctx, &[(&src, 0..words)], Some(&pool));
        assert_eq!(
            pending.finish(&ctx).expect("a read-back"),
            [vec![1.0; words]]
        );
        assert_eq!(
            pool.idle_bytes(),
            words as u64 * 4,
            "buffers of earlier sizes are still held"
        );
    }
}

fn alloc_big(ctx: &WgpuContext, engine: &ComputeEngine, count: usize) -> Vec<UnifiedTensor> {
    (0..count)
        .map(|_| {
            let t = UnifiedTensor::empty(ctx, &[BIG]);
            engine.gradient_scale(ctx, &t, 1.0);
            t
        })
        .collect()
}

fn ctx_with_probe() -> (WgpuContext, ComputeEngine, UnifiedTensor) {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let probe = UnifiedTensor::new(&ctx, &[1.0; N], &[N]);
    ctx.synchronize();
    (ctx, engine, probe)
}

fn read_ones(ctx: &WgpuContext, t: &UnifiedTensor) {
    assert_eq!(
        pollster::block_on(t.to_vec(ctx)).expect("read"),
        vec![1.0; N]
    );
}

#[test]
#[ignore = "needs a GPU"]
fn working_set_reused_across_cycles_and_trimmed_on_stale_eval_and_sync() {
    let (ctx, engine, probe) = ctx_with_probe();
    let created = ctx.pool.buffers_created();
    drop(alloc_big(&ctx, &engine, 6));
    assert_eq!(ctx.pool.buffers_created(), created + 6);
    read_ones(&ctx, &probe);
    assert_eq!(ctx.pool.pooled_bytes(), 6 * 33_554_432);

    // Cycle 1 reuses all six buffers in creation order and hits cached bind groups.
    let before = ctx.gpu_counters();
    let reused = alloc_big(&ctx, &engine, 6);
    assert_eq!(ctx.pool.buffers_created(), created + 6);
    let delta = ctx.gpu_counters().since(&before);
    if ctx.uses_immediates() {
        assert_eq!((delta.bind_group_hits, delta.bind_group_misses), (6, 0));
    }
    drop(reused);
    read_ones(&ctx, &probe);
    assert_eq!(ctx.pool.pooled_bytes(), 6 * 33_554_432);

    // Eval readback between steps does not touch training buffers: trims to 128 MiB.
    read_ones(&ctx, &probe);
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);

    // Explicit synchronize trims to 128 MiB immediately.
    drop(alloc_big(&ctx, &engine, 6));
    ctx.synchronize();
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

fn primed_pool(n: usize) -> (WgpuContext, ComputeEngine, UnifiedTensor) {
    let (ctx, engine, probe) = ctx_with_probe();
    drop(alloc_big(&ctx, &engine, n));
    read_ones(&ctx, &probe);
    assert_eq!(ctx.pool.pooled_bytes(), n as u64 * 33_554_432);
    (ctx, engine, probe)
}

#[test]
#[ignore = "needs a GPU"]
fn shape_jump_trims_previous_cycle_to_128_mib() {
    let (ctx, _, _) = primed_pool(8);
    let _jump = UnifiedTensor::empty(&ctx, &[12 << 20]);
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

#[test]
#[ignore = "needs a GPU"]
fn greedy_reply_decode_miss_trims_previous_cycle_to_128_mib() {
    let (ctx, _, _) = primed_pool(6);
    let _decode_small = UnifiedTensor::empty(&ctx, &[384 << 10]);
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

#[test]
#[ignore = "needs a GPU"]
fn greedy_reply_finish_trims_previous_cycle_to_128_mib() {
    let (ctx, _, probe) = primed_pool(6);
    assert_eq!(
        probe.start_readback(&ctx).finish(&ctx).expect("token"),
        vec![1.0; N]
    );
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

#[test]
#[ignore = "needs a GPU"]
fn accumulated_micro_batches_trim_on_length_change_and_reuse_on_equal_length() {
    let (ctx, engine, _) = ctx_with_probe();
    // 8 x 32 MiB: taking 2 leaves 192 MiB > 128 MiB cap, so develop's trim fails here.
    drop(alloc_big(&ctx, &engine, 8));
    let mark0 = ctx.submission_mark();
    let same = alloc_big(&ctx, &engine, 2);
    ctx.wait_for_submission(mark0);
    assert_eq!(ctx.pool.pooled_bytes(), 6 * 33_554_432);
    drop(same);
    assert_eq!(ctx.pool.pooled_bytes(), 8 * 33_554_432);
    let mark1 = ctx.submission_mark();
    let diff = UnifiedTensor::empty(&ctx, &[3 << 20]);
    engine.gradient_scale(&ctx, &diff, 1.0);
    ctx.wait_for_submission(mark1);
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

#[test]
#[ignore = "needs a GPU"]
fn submit_only_without_readback_advances_cycle_and_trims() {
    let (ctx, engine, probe) = ctx_with_probe();
    drop(alloc_big(&ctx, &engine, 6));
    ctx.flush();
    wait_for_gpu(&ctx);
    assert_eq!(ctx.pool.pooled_bytes(), 6 * 33_554_432);
    for _ in 0..128 {
        engine.gradient_scale(&ctx, &probe, 1.0);
        ctx.flush();
    }
    assert_eq!(ctx.pool.pooled_bytes(), 4 * 33_554_432);
}

#[test]
#[ignore = "needs a GPU"]
fn equal_steps_with_uploads_keep_working_set_across_upload_waits() {
    let (ctx, engine, probe) = ctx_with_probe();
    let mut after_step0 = 0;
    for step in 0..32 {
        ctx.note_upload(16 << 20);
        drop(alloc_big(&ctx, &engine, 6));
        read_ones(&ctx, &probe);
        if step == 0 {
            after_step0 = ctx.pool.buffers_created();
        }
    }
    assert_eq!(ctx.pool.buffers_created(), after_step0);
}

#[test]
#[ignore = "needs a GPU"]
fn reused_buffers_preserve_written_tensor_contents() {
    let (ctx, engine, ones) = ctx_with_probe();
    let created = ctx.pool.buffers_created();
    let run_and_check = |vals: std::ops::RangeInclusive<u32>| -> Vec<UnifiedTensor> {
        let out: Vec<_> = vals
            .clone()
            .map(|k| {
                let t = UnifiedTensor::empty(&ctx, &[N]);
                engine.add(&ctx, &ones, &ones, &t);
                engine.gradient_scale(&ctx, &t, k as f32);
                t
            })
            .collect();
        for (k, t) in vals.zip(&out) {
            assert_eq!(
                pollster::block_on(t.to_vec(&ctx)).expect("read"),
                vec![2.0 * k as f32; N]
            );
        }
        out
    };
    drop(run_and_check(1..=4));
    read_ones(&ctx, &ones);
    let _second = run_and_check(10..=13);
    assert_eq!(ctx.pool.buffers_created(), created + 4);
}

/// The sizes of the tensors of a micro-batch, as a model makes them: some
/// follow the `padded` tokens, the others the `real` ones.
fn micro_batch_elements(padded: usize, real: usize) -> Vec<usize> {
    [padded * 512, real * 2048, real * 4096].repeat(4)
}

/// The most bytes the pool may hold after micro-batches of which this one
/// needs the most.
fn training_limit(padded: usize, real: usize) -> u64 {
    let in_use: u64 = micro_batch_elements(padded, real)
        .iter()
        .map(|&elements| size_class(elements as u64 * 4))
        .sum();
    in_use + (in_use / 16).max(DEFAULT_MAX_POOLED_BYTES)
}

/// A pass whose tensors are all alive at once, submitted at its end.
fn run_pass(ctx: &WgpuContext, engine: &ComputeEngine, padded: usize, real: usize) {
    let tensors: Vec<_> = micro_batch_elements(padded, real)
        .into_iter()
        .map(|elements| UnifiedTensor::empty(ctx, &[elements]))
        .collect();
    for tensor in &tensors {
        engine.gradient_scale(ctx, tensor, 1.0);
    }
    drop(tensors);
    ctx.submission_mark();
}

/// A context, an engine and the trainer's handle on the pool.
type Setup = (WgpuContext, ComputeEngine, PoolTraining);

fn run_micro_batch((ctx, engine, training): &Setup, padded: usize, real: usize) {
    training.begin_micro_batch(&ctx.device, padded as u64);
    run_pass(ctx, engine, padded, real);
}

fn setup_training() -> (Setup, UnifiedTensor) {
    let (ctx, engine, probe) = ctx_with_probe();
    let training = ctx.pool.training();
    ((ctx, engine, training), probe)
}

#[test]
#[ignore = "needs a GPU"]
fn shorter_micro_batches_leave_the_buffers_of_the_longest_in_place() {
    let (setup, probe) = setup_training();
    let (ctx, ..) = &setup;
    let mut made = Vec::new();
    for tokens in [3200, 1600, 400, 200, 1600, 400, 200, 3200] {
        let before = ctx.pool.buffers_created();
        run_micro_batch(&setup, tokens, tokens);
        read_ones(ctx, &probe);
        made.push(ctx.pool.buffers_created() - before);
        assert!(
            ctx.pool.pooled_bytes() <= training_limit(3200, 3200),
            "{} bytes held after {tokens} tokens",
            ctx.pool.pooled_bytes()
        );
    }
    assert!(
        made[1..7].iter().all(|&new| new <= 2) && made[7] == 0,
        "new buffers of the 12 of each micro-batch: {made:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn evaluation_between_micro_batches_leaves_their_buffers_in_place() {
    let (setup, probe) = setup_training();
    let (ctx, engine, _) = &setup;
    run_micro_batch(&setup, 3200, 3200);
    for _ in 0..4 {
        run_pass(ctx, engine, 2800, 2800);
        read_ones(ctx, &probe);
    }
    let made = ctx.pool.buffers_created();
    run_micro_batch(&setup, 3200, 3200);
    assert_eq!(ctx.pool.buffers_created(), made);
}

/// Generation, serving and classification use the pool without a trainer.
#[test]
#[ignore = "needs a GPU"]
fn without_a_trainer_the_cap_holds_as_before() {
    let (ctx, engine, probe) = ctx_with_probe();
    let mut seen = Vec::new();
    for tokens in [1600, 100, 100, 700, 1600] {
        let before = ctx.pool.buffers_created();
        run_pass(&ctx, &engine, tokens, tokens);
        read_ones(&ctx, &probe);
        let made = ctx.pool.buffers_created() - before;
        seen.push((made, ctx.pool.pooled_bytes()));
    }
    // The numbers of the pool before it knew of training.
    let before = [
        (12, 177_209_344),
        (9, 111_607_808),
        (0, 111_607_808),
        (8, 123_273_216),
        (4, 179_568_640),
    ];
    assert_eq!(seen, before, "new buffers and idle bytes after each pass");
}

#[test]
#[ignore = "needs a GPU"]
fn micro_batches_with_other_shares_of_padding_stay_below_one_limit() {
    let (setup, probe) = setup_training();
    let (ctx, ..) = &setup;
    let before = ctx.memory().live_bytes();
    for (padded, real) in [
        (3200, 800),
        (3190, 1200),
        (3180, 1700),
        (3170, 2400),
        (3160, 3100),
    ] {
        run_micro_batch(&setup, padded, real);
        read_ones(ctx, &probe);
    }
    let held = ctx.memory().peak_held_bytes() - before;
    let limit = training_limit(3160, 3100);
    assert!(held <= limit, "{held} bytes held, the limit is {limit}");
}

/// Single buffers left in the GPU allocator's blocks would keep whole blocks.
#[test]
#[ignore = "needs a GPU"]
fn a_micro_batch_longer_than_all_before_starts_with_an_empty_pool() {
    let (setup, _probe) = setup_training();
    let (ctx, _, training) = &setup;
    run_micro_batch(&setup, 1600, 1600);
    training.begin_micro_batch(&ctx.device, 1600);
    assert!(ctx.pool.pooled_bytes() > 0, "as long as the one before");
    training.begin_micro_batch(&ctx.device, 1601);
    assert_eq!(ctx.pool.pooled_bytes(), 0);
}

#[test]
#[ignore = "needs a GPU"]
fn a_longer_micro_batch_waits_for_the_buffers_still_in_flight() {
    let (setup, _probe) = setup_training();
    let (ctx, ..) = &setup;
    let before = ctx.memory().live_bytes();
    ctx.memory().reset_peak();
    run_micro_batch(&setup, 1600, 1600);
    run_micro_batch(&setup, 3200, 3200);
    let total = ctx.memory().peak_total_bytes() - before;
    let limit = training_limit(3200, 3200);
    assert!(
        total <= limit,
        "{total} bytes at once, the limit is {limit}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn memory_comes_down_when_long_micro_batches_stop() {
    let (setup, probe) = setup_training();
    let (ctx, ..) = &setup;
    run_micro_batch(&setup, 3200, 3200);
    for _ in 0..128 {
        run_micro_batch(&setup, 20, 20);
        read_ones(ctx, &probe);
    }
    let held = ctx.pool.pooled_bytes();
    let limit = training_limit(20, 20);
    assert!(held <= limit, "{held} bytes held, the limit is {limit}");
}

/// Six buffers of 32 MiB, given back, and three reads of the `probe`.
fn idle_after_three_reads(ctx: &WgpuContext, engine: &ComputeEngine, probe: &UnifiedTensor) -> u64 {
    drop(alloc_big(ctx, engine, 6));
    for _ in 0..3 {
        read_ones(ctx, probe);
    }
    ctx.pool.pooled_bytes()
}

#[test]
#[ignore = "needs a GPU"]
fn the_cap_counts_again_at_once_when_training_ends() {
    let (ctx, engine, probe) = ctx_with_probe();
    let ends: [fn(&WgpuContext, PoolTraining); 2] =
        [|_, training| drop(training), |ctx, _| ctx.synchronize()];
    for end in ends {
        let training = ctx.pool.training();
        training.begin_micro_batch(&ctx.device, 800);
        assert_eq!(
            idle_after_three_reads(&ctx, &engine, &probe),
            6 * 33_554_432
        );
        end(&ctx, training);
        assert_eq!(ctx.pool.pooled_bytes(), DEFAULT_MAX_POOLED_BYTES);
        ctx.pool.clear();
    }
}

#[test]
#[ignore = "needs a GPU"]
fn only_the_trainer_that_began_the_limit_ends_it() {
    let (ctx, engine, probe) = ctx_with_probe();
    let (first, second, unused) = (
        ctx.pool.training(),
        ctx.pool.training(),
        ctx.pool.training(),
    );
    first.begin_micro_batch(&ctx.device, 800);
    second.begin_micro_batch(&ctx.device, 400);
    drop((second, unused));
    assert_eq!(
        idle_after_three_reads(&ctx, &engine, &probe),
        6 * 33_554_432
    );
    drop(first);
    assert_eq!(ctx.pool.pooled_bytes(), DEFAULT_MAX_POOLED_BYTES);
}

/// The state of an optimizer is made after a pass and stays for the run.
#[test]
#[ignore = "needs a GPU"]
fn a_tensor_that_stays_gets_a_buffer_of_its_own_size() {
    let (setup, probe) = setup_training();
    let (ctx, _, training) = &setup;
    run_micro_batch(&setup, 1600, 1600);
    read_ones(ctx, &probe);
    training.begin_micro_batch(&ctx.device, 100);
    let elements = 1 << 20;
    let in_a_pass = UnifiedTensor::empty(ctx, &[elements]);
    assert!(in_a_pass.buffer().size() > 2 * 4 * elements as u64);
    let state = {
        let _own_sizes = ctx.pool.own_sizes();
        UnifiedTensor::empty(ctx, &[elements])
    };
    assert_eq!(state.buffer().size(), 4 * elements as u64);
}

#[test]
#[ignore = "needs a GPU"]
fn an_explicit_cap_also_holds_in_training() {
    let (ctx, engine, probe) = ctx_with_probe();
    ctx.pool.set_max_pooled_bytes(33_554_432);
    let training = ctx.pool.training();
    training.begin_micro_batch(&ctx.device, 800);
    drop(alloc_big(&ctx, &engine, 6));
    read_ones(&ctx, &probe);
    assert_eq!(ctx.pool.pooled_bytes(), 33_554_432);
}

/// The gradients of queries, keys and values through a grouped-query
/// attention in a context of its own. With `spoiled`, the pool holds only
/// buffers full of NaN when the backward pass asks for its scratch.
fn attention_gradients(spoiled: bool) -> [Vec<f32>; 3] {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let (batch, seq, heads, kv_heads, head_dim) = (2, 80, 4, 2, 16);
    let tensor = |heads: usize, period: usize| {
        let shape = [batch, seq, heads, head_dim];
        let value = |i: usize| ((i % period) as f32 - period as f32 / 2.0) * 0.05;
        let values: Vec<f32> = (0..shape.iter().product()).map(value).collect();
        UnifiedTensor::new(&ctx, &values, &shape)
    };
    let (q, k, v) = (tensor(heads, 13), tensor(kv_heads, 11), tensor(kv_heads, 7));
    let (out, grad_out) = (tensor(heads, 5), tensor(heads, 9));
    let grads = [&q, &k, &v].map(|of| UnifiedTensor::empty(&ctx, &of.shape));
    engine.flash_attention_v2(&ctx, &q, &k, &v, &out, true, 0.0, 0, None);
    if spoiled {
        // Two values for each query of each head, then two partial sums.
        let partial = batch * seq * heads * head_dim;
        for elements in [batch * heads * seq * 2, partial, partial] {
            let nan = vec![f32::NAN; elements];
            let tensors = [(); 3].map(|()| UnifiedTensor::empty(&ctx, &[elements]));
            for tensor in &tensors {
                tensor.write_data(&ctx, bytemuck::cast_slice(&nan));
            }
        }
    }
    let (made, reused) = (ctx.pool.buffers_created(), ctx.pool.buffers_reused());
    let [grad_q, grad_k, grad_v] = &grads;
    engine.flash_attention_v2_backward(
        &ctx, &q, &k, &v, &out, &grad_out, grad_q, grad_k, grad_v, true,
    );
    if spoiled {
        assert_eq!(ctx.pool.buffers_created(), made);
        assert!(ctx.pool.buffers_reused() >= reused + 3);
    }
    grads.map(|grad| pollster::block_on(grad.to_vec(&ctx)).expect("gradient"))
}

#[test]
#[ignore = "needs a GPU"]
fn the_attention_backward_pass_reads_nothing_old_from_its_pooled_scratch() {
    let fresh = attention_gradients(false);
    for grad in &fresh {
        assert!(grad.iter().all(|x| x.is_finite()) && grad.iter().any(|&x| x != 0.0));
    }
    assert_eq!(attention_gradients(true), fresh);
}
