//! Times attention against a key-value cache at the shapes of Muse Glimmer
//! 1.5's layers: 32 query heads on 2 key-value heads of 128 values, a sliding
//! window of 2,048 keys or none.
//!
//! Run with: `cargo run --release -p ferrotensor-backend --example attention_bench`
//!
//! The cases are one decoded token and a block of 16, each after a prompt of
//! 2,471 and of 17,390 tokens, and the prompt of 2,471 tokens itself. Each runs
//! on the kernel the router picks (`"router"`) and on the split decode kernels
//! (`"split"`) with 1, 2, 4 and 8 query rows a workgroup, for the prompt in passes
//! of 32, 64 and 128 rows.
//! With `--paged` it times the kernels for a cache in pages instead: one token of 1,
//! 16 and 32 sequences that stand at 2,000 or 16,000 positions with pages of their
//! own, and 256 rows of one prompt. `half` says whether the cache is f16, `most` how
//! many query heads a workgroup takes at most, and `pass_mb` how many megabytes of
//! partial outputs a pass may have.
//!
//! `--quick` runs one small case. `--reps N` (default 5) sets how many batches
//! of calls the median is taken of; each batch goes over 8 caches, as a decode
//! step goes over the caches of its layers.
//!
//! Output: one JSON object per line: `kernel`, `rows`, `keys` (in the cache),
//! `window`, `pass` and `share` (rows of a pass and of a workgroup, null for the
//! router), `us` (wall time per call) and
//! `max_abs_diff` (against the router's output, whose values are below 1).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{
    AttentionOptions, ComputeEngine, DType, PagedRows, PagedSpan, UnifiedTensor, WgpuContext, PAGE,
};
use std::time::Instant;

const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
/// Caches a batch of calls goes over.
const CACHES: usize = 8;

/// Deterministic values in [-1, 1).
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

/// Times the attention over pages: the sequences of a case with their positions and
/// rows, and the window.
fn paged(ctx: &WgpuContext, engine: &ComputeEngine, reps: usize, quick: bool) {
    let cases: &[(usize, usize, usize, usize)] = if quick {
        &[(3, 200, 1, 100)]
    } else {
        &[
            (1, 2000, 1, 2048),
            (16, 2000, 1, 2048),
            (32, 2000, 1, 2048),
            (16, 16_000, 1, 0),
            (32, 16_000, 1, 0),
            // Tokens proposed after the last one of each sequence, and parts of prompts.
            (1, 2000, 16, 2048),
            (8, 2000, 8, 2048),
            (8, 2000, 16, 2048),
            (1, 2000, 256, 2048),
            (1, 16_000, 256, 0),
            (1, 2000, 1024, 2048),
        ]
    };
    for &(sequences, position, rows, window) in cases {
        let of_one = (position + rows).div_ceil(PAGE);
        let pages = sequences * of_one;
        for half in [true, false] {
            let dtype = if half { DType::FP16 } else { DType::FP32 };
            // The time does not depend on the values, so the pages are zeros.
            let shape = [pages, KV_HEADS, PAGE, HEAD_DIM];
            let caches: Vec<[UnifiedTensor; 2]> = (0..CACHES / 2)
                .map(|_| [0, 1].map(|_| UnifiedTensor::empty_unpooled(ctx, &shape, dtype)))
                .collect();
            let all = sequences * rows;
            let shape = [all, HEADS, HEAD_DIM];
            let q = UnifiedTensor::new(ctx, &values(all * HEADS * HEAD_DIM, 99), &shape);
            let out = UnifiedTensor::zeros(ctx, &shape);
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
            // As the engine routes it, which takes rows that share their pages together
            // on cooperative matrices, and one row after the other.
            for (most, pass_mb) in [(None, 64), (Some(16), 64), (None, 256)] {
                let slots = (pass_mb << 20) / (HEADS * HEAD_DIM * 4);
                let window = (window > 0).then_some(window as u32);
                let heads = (HEADS, HEAD_DIM);
                let table = PagedRows::in_passes(ctx, &spans, window, heads, slots)
                    .expect("the pages of every row");
                let run = |[k, v]: &[UnifiedTensor; 2]| {
                    let kv = (k, v, KV_HEADS);
                    engine.paged_attention_in_parts(ctx, &table, &q, kv, &out, most)
                };
                if run(&caches[0]).is_err() {
                    continue;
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
                    "{{\"kernel\":\"paged\",\"sequences\":{sequences},\"rows\":{all},\"keys\":{},\"window\":{},\"half\":{half},\"by_row\":{},\"pass_mb\":{pass_mb},\"us\":{:.1}}}",
                    position + rows,
                    window.unwrap_or(0),
                    most.is_some(),
                    wall[wall.len() / 2],
                );
            }
        }
    }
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
    if args.iter().any(|a| a == "--paged") {
        paged(&ctx, &engine, reps, quick);
        return;
    }

    // Query rows, the position of the first, and the window (0: none).
    let mut cases: Vec<(usize, usize, usize)> = Vec::new();
    if quick {
        cases.extend([(1, 200, 100), (40, 0, 30)]);
    } else {
        for window in [2048, 0] {
            for prompt in [2471, 17_390] {
                cases.extend([(1, prompt, window), (16, prompt, window)]);
            }
            cases.push((2471, 0, window));
        }
    }
    for (rows, pos, window) in cases {
        let keys = pos + rows;
        let caches: Vec<[UnifiedTensor; 2]> = (0..CACHES)
            .map(|i| {
                [0, 1].map(|j| {
                    let data = values(keys * KV_HEADS * HEAD_DIM, (2 * i + j) as u64);
                    UnifiedTensor::new(&ctx, &data, &[1, keys, KV_HEADS, HEAD_DIM])
                })
            })
            .collect();
        let shape = [1, rows, HEADS, HEAD_DIM];
        let q = UnifiedTensor::new(&ctx, &values(rows * HEADS * HEAD_DIM, 99), &shape);
        let out = UnifiedTensor::zeros(&ctx, &shape);
        let opts = AttentionOptions {
            causal: true,
            causal_offset: pos as u32,
            window: window as u32,
            ..AttentionOptions::default()
        };
        let mut kernels = vec![None];
        let passes: &[u32] = if rows > 31 {
            &[32, 64, 128]
        } else {
            &[u32::MAX]
        };
        for &pass in passes {
            let shares = [1, 2, 4, 8].into_iter().filter(|&s| s <= rows as u32);
            kernels.extend(shares.map(|share| Some((pass, share))));
        }
        let mut reference = Vec::new();
        for kernel in kernels {
            let run = |[k, v]: &[UnifiedTensor; 2]| match kernel {
                None => {
                    engine.flash_attention_inference(&ctx, [&q, k, v, &out], &opts);
                    true
                }
                Some((pass, share)) => engine
                    .flash_attention_decode_split(&ctx, [&q, k, v, &out], &opts, (128, pass, share))
                    .expect("matching shapes"),
            };
            // More vectors, or more workgroup memory, than there can be.
            if !run(&caches[0]) {
                continue;
            }
            let got = pollster::block_on(out.to_vec(&ctx)).expect("GPU readback");
            if kernel.is_none() {
                reference.clone_from(&got);
            }
            let diff = got
                .iter()
                .zip(&reference)
                .map(|(g, r)| (g - r).abs())
                .fold(0.0f32, f32::max);
            let mut wall: Vec<f64> = (0..reps.max(1))
                .map(|_| {
                    let start = Instant::now();
                    for cache in &caches {
                        run(cache);
                    }
                    ctx.synchronize();
                    start.elapsed().as_secs_f64() * 1e6 / CACHES as f64
                })
                .collect();
            wall.sort_by(f64::total_cmp);
            let (name, forced) = match kernel {
                None => ("router", "\"pass\":null,\"share\":null".to_string()),
                Some((pass, share)) => (
                    "split",
                    format!("\"pass\":{},\"share\":{share}", pass.min(rows as u32)),
                ),
            };
            println!(
                "{{\"kernel\":\"{name}\",\"rows\":{rows},\"keys\":{keys},\"window\":{window},{forced},\"us\":{:.1},\"max_abs_diff\":{diff:.2e}}}",
                wall[wall.len() / 2],
            );
        }
    }
}
