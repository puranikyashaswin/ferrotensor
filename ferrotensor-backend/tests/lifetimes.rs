//! The lifetime recorder on a real device: which tensor got which buffer, and
//! the two peaks, against sizes worked out by hand and against the counters
//! of the [`MemoryTracker`](ferrotensor_backend::MemoryTracker).
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test lifetimes -- --ignored --test-threads=1
//! ```
#![allow(clippy::expect_used)]

use ferrotensor_backend::memory::{BufferLife, LifetimeLog};
use ferrotensor_backend::{ComputeEngine, MemoryCategory, UnifiedTensor, WgpuContext};

#[test]
#[ignore = "needs a GPU"]
fn the_log_of_pool_buffers_matches_hand_computed_sizes() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mem = ctx.memory();
    let unpooled = mem.live_bytes();
    let src = UnifiedTensor::new(&ctx, &[1.0; 1024], &[1024]);
    let unpooled = unpooled + src.size_in_bytes();
    // 1,200 bytes in a 1,280-byte buffer, alive throughout.
    let outlives = UnifiedTensor::empty(&ctx, &[300]);
    let earlier = UnifiedTensor::empty(&ctx, &[1024]);
    mem.reset_peak();

    mem.record_lifetimes();
    let a = UnifiedTensor::empty(&ctx, &[1024]);
    engine.copy_tensor(&ctx, &src, &a, 0);
    drop(earlier);
    // 4,100 bytes do not fit the idle 4,096: a new buffer of 4,608.
    let b = UnifiedTensor::empty(&ctx, &[1025]);
    drop(a);
    // 4,000 bytes are served by an idle 4,096.
    let c = {
        let _scope = mem.scope(MemoryCategory::Gradients);
        UnifiedTensor::empty(&ctx, &[1000])
    };
    let log = mem.take_lifetimes().expect("a recording");

    let life = |birth, death, requested_bytes, served_bytes, category| BufferLife {
        birth,
        death,
        requested_bytes,
        served_bytes,
        category,
        pooled: true,
    };
    let other = MemoryCategory::Other;
    assert_eq!(
        log,
        LifetimeLog {
            buffers: vec![
                life(None, Some(1), 4096, 4096, other),
                life(Some(0), Some(3), 4096, 4096, other),
                life(Some(2), None, 4100, 4608, other),
                life(Some(4), None, 4000, 4096, MemoryCategory::Gradients),
            ],
            // `a` and `b`.
            peak_requested_bytes: 4096 + 4100,
            peak_held_bytes: 1280 + 2 * 4096 + 4608,
            outlived_bytes: 1280,
        }
    );
    // Uploads are no pool buffers; the tracker counts them as held too.
    assert_eq!(log.peak_held_bytes + unpooled, mem.peak_held_bytes());
    drop((outlives, b, c));
}
