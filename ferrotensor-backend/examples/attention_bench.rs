//! Times paged attention over a key-value cache in pages: one token of 1, 16 and 32
//! sequences at 2,000 or 16,000 positions, plus multi-row prompt chunks.
//!
//! Run with: `cargo run --release -p ferrotensor-backend --example attention_bench`
//!
//! `--quick` runs one small case. `--reps N` (default 5) sets how many batches of calls
//! the median is taken of; each batch goes over 4 caches.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{
    ComputeEngine, DType, PagedRows, PagedSpan, UnifiedTensor, WgpuContext, PAGE,
};
use std::time::Instant;

const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const CACHES: usize = 4;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    env_logger::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let quick = args.iter().any(|a| a == "--quick");
    let reps: usize = args
        .iter()
        .position(|a| a == "--reps")
        .and_then(|i| args.get(i + 1))
        .map_or(5, |v| v.parse().expect("--reps takes a number"));
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    eprintln!("adapter: {}", ctx.adapter_info());

    let cases: &[(usize, usize, usize, usize)] = if quick {
        &[(3, 200, 1, 100)]
    } else {
        &[
            (1, 2000, 1, 2048),
            (16, 2000, 1, 2048),
            (32, 2000, 1, 2048),
            (16, 16_000, 1, 0),
            (32, 16_000, 1, 0),
            (1, 2000, 16, 2048),
            (8, 2000, 8, 2048),
            (8, 2000, 16, 2048),
            (1, 2000, 256, 2048),
            (1, 16_000, 256, 0),
            (1, 2000, 1024, 2048),
        ]
    };
    let limits = ctx.device.limits();
    let max_binding = limits.max_storage_buffer_binding_size;
    let max_buffer = limits.max_buffer_size;
    for &(sequences, position, rows, window) in cases {
        let of_one = (position + rows).div_ceil(PAGE);
        let pages = sequences * of_one;
        for half in [true, false] {
            let dtype = if half { DType::FP16 } else { DType::FP32 };
            let shape = [pages, KV_HEADS, PAGE, HEAD_DIM];
            let cache_bytes = (pages as u64)
                * (KV_HEADS as u64)
                * (PAGE as u64)
                * (HEAD_DIM as u64)
                * if half { 2 } else { 4 };
            if cache_bytes > max_binding || cache_bytes > max_buffer {
                eprintln!(
                    "skipping sequences={sequences}, position={position}, rows={rows}, half={half}: \
                     cache buffer ({cache_bytes} B) exceeds device limit (binding {max_binding} B, buffer {max_buffer} B)"
                );
                continue;
            }
            let caches: Vec<[UnifiedTensor; 2]> = (0..CACHES)
                .map(|_| [0, 1].map(|_| UnifiedTensor::empty_unpooled(&ctx, &shape, dtype)))
                .collect();
            let all = sequences * rows;
            let shape = [all, HEADS, HEAD_DIM];
            let q = UnifiedTensor::new(&ctx, &values(all * HEADS * HEAD_DIM, 99), &shape);
            let out = UnifiedTensor::zeros(&ctx, &shape);
            let places: Vec<u32> = (0..pages as u32).collect();
            let spans: Vec<PagedSpan<'_>> = places
                .chunks(of_one)
                .map(|pages| PagedSpan {
                    position,
                    rows,
                    first_page: 0,
                    pages,
                    block: false,
                })
                .collect();
            for pass_mb in [64, 256] {
                let pass_bytes = (pass_mb as u64) << 20;
                if pass_bytes > max_binding || pass_bytes > max_buffer {
                    eprintln!(
                        "skipping sequences={sequences}, position={position}, rows={rows}, half={half}, pass_mb={pass_mb}: \
                         pass scratch ({pass_bytes} B) exceeds device limit (binding {max_binding} B, buffer {max_buffer} B)"
                    );
                    continue;
                }
                let slots = (pass_mb << 20) / (HEADS * HEAD_DIM * 4);
                let window = (window > 0).then_some(window as u32);
                let heads = (HEADS, HEAD_DIM);
                let table = PagedRows::in_passes(&ctx, &spans, window, heads, slots)
                    .expect("the pages of every row");
                let run = |[k, v]: &[UnifiedTensor; 2]| {
                    let kv = (k, v, KV_HEADS);
                    engine.paged_attention_in_parts(&ctx, &table, &q, kv, &out, None)
                };
                if let Err(e) = run(&caches[0]) {
                    panic!(
                        "paged_attention_in_parts failed (sequences={sequences}, position={position}, rows={rows}, window={:?}, half={half}, pass_mb={pass_mb}): {e}",
                        window
                    );
                }
                ctx.synchronize();
                let mut wall: Vec<f64> = (0..reps.max(1))
                    .map(|_| {
                        let start = Instant::now();
                        for cache in &caches {
                            run(cache).expect("it ran before");
                        }
                        ctx.synchronize();
                        start.elapsed().as_secs_f64() * 1e6 / caches.len() as f64
                    })
                    .collect();
                wall.sort_by(f64::total_cmp);
                println!(
                    "{{\"kernel\":\"paged\",\"sequences\":{sequences},\"rows\":{all},\"keys\":{},\"window\":{},\"half\":{half},\"pass_mb\":{pass_mb},\"us\":{:.1}}}",
                    position + rows,
                    window.unwrap_or(0),
                    wall[wall.len() / 2],
                );
            }
        }
    }
}
