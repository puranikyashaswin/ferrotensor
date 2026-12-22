//! The 4-bit product of 1 to 4 rows on an Apple GPU (q4_lanes.wgsl) against
//! the f64 product with the decoded weights, at every size of its table.
//!
//! ```text
//! cargo test --release -p ferrotensor-backend --test gpu_q4_lanes -- --ignored --nocapture --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::cast_possible_truncation)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    q4::{self, Q4Group},
    ComputeEngine, UnifiedTensor, WgpuContext,
};
use std::io::Write as _;

const SIZES: [(usize, usize); 9] = [
    (256, 8192),
    (512, 2048),
    (2048, 512),
    (2048, 4096),
    (2048, 8192),
    (2048, 51712),
    (2048, 65536),
    (4096, 2048),
    (8192, 256),
];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// Random codes, and for each group a scale and a minimum that puts zero near
/// the middle of its codes.
fn q4_words(k: usize, n: usize, rng: &mut Rng) -> Vec<u32> {
    let mut words: Vec<u32> = (0..n * k / 8)
        .map(|_| rng.next() ^ (rng.next() << 16))
        .collect();
    words.extend((0..n * k / 64).map(|_| {
        let scale = 0.002 + (rng.next() % 1000) as f32 * 4e-6;
        let min = -scale * (6.5 + (rng.next() % 200) as f32 * 0.01);
        let bits = |v: f32| u32::from(half::f16::from_f32(v).to_bits());
        bits(scale) | (bits(min) << 16)
    }));
    words
}

/// Rows of very different sizes: a half holds none of the second, third and
/// fourth without the scale the kernel gives a group, and the fifth changes
/// its size from group to group. The sixth is zero.
fn rows(m: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
    let mut x: Vec<f32> = (0..m * k).map(|_| rng.unit()).collect();
    for (r, row) in x.chunks_mut(k).enumerate() {
        for (i, v) in row.iter_mut().enumerate() {
            *v *= match r % 6 {
                0 => 1.0,
                1 => 3e-9,
                2 => 7e6,
                3 => 1e-20,
                4 => 10f32.powi((i / 64 % 9) as i32 - 6),
                _ => 0.0,
            };
        }
    }
    x
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).unwrap()
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn lane_products_match_the_f64_reference_at_every_size() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let mut out = std::io::stderr();
    for (seed, (k, n)) in SIZES.into_iter().enumerate() {
        let mut rng = Rng(77 + seed as u64);
        let words = q4_words(k, n, &mut rng);
        let w = q4::dequantize(&words, k, n, Q4Group::DEFAULT);
        let wt = UnifiedTensor::from_q4_words(&ctx, &words, [k, n], Q4Group::DEFAULT).unwrap();
        // Every column of a small matrix, every 13th of the wide one: 13 has no
        // factor in common with the columns of a team or a workgroup.
        let columns: Vec<usize> = (0..n).step_by(if n > 8192 { 13 } else { 1 }).collect();
        let x = rows(8, k, &mut rng);
        let want: Vec<Vec<f64>> = x
            .chunks(k)
            .map(|row| {
                let mut sums = vec![0f64; columns.len()];
                for (i, &v) in row.iter().enumerate() {
                    for (s, &c) in sums.iter_mut().zip(&columns) {
                        *s += f64::from(v) * f64::from(w[i * n + c]);
                    }
                }
                sums
            })
            .collect();
        let mut together: Vec<Vec<f32>> = Vec::new();
        let (mut worst, mut apart) = (0f64, 0f64);
        for (first, m) in [(0, 1usize), (0, 2), (5, 3), (0, 4), (4, 4)] {
            let xt = UnifiedTensor::new(&ctx, &x[first * k..(first + m) * k], &[m, k]);
            // One more row, to see that nothing is written past the last.
            let y = UnifiedTensor::new(&ctx, &vec![0.5; (m + 1) * n], &[m + 1, n]);
            let dims = (m as u32, k as u32, n as u32);
            if let Some(config) = engine.q4_lanes_config(&ctx, dims, [&xt, &wt, &y]) {
                engine.matmul_q4_lanes(&ctx, config, dims, [&xt, &wt, &y]);
            } else {
                assert!(
                    !engine.q4_fast_subgroups(&ctx),
                    "{m}x{k}x{n} has no layout on this GPU"
                );
                let _ = writeln!(out, "skipped: no lane kernel on this GPU");
                return;
            }
            let got = read(&ctx, &y);
            assert!(
                got[m * n..].iter().all(|&v| v == 0.5),
                "{m}x{k}x{n}: past the end"
            );
            for (r, want) in want[first..first + m].iter().enumerate() {
                let row = &got[r * n..(r + 1) * n];
                let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
                for (&c, &w) in columns.iter().zip(want) {
                    let err = (f64::from(row[c]) - w).abs();
                    assert!(
                        err <= 1.5e-3 * rms,
                        "{m}x{k}x{n} from row {first}, row {r} column {c}: got {}, want {w}, rms {rms:.3e}",
                        row[c]
                    );
                    worst = worst.max(err / rms.max(f64::MIN_POSITIVE));
                }
                if m == 4 {
                    together.push(row.to_vec());
                }
            }
        }
        // A row has the same answer whatever rows come with it, up to the
        // rounding of fused multiply-adds.
        for (r, together) in together.iter().enumerate() {
            let xt = UnifiedTensor::new(&ctx, &x[r * k..(r + 1) * k], &[1, k]);
            let y = UnifiedTensor::zeros(&ctx, &[1, n]);
            let dims = (1, k as u32, n as u32);
            let config = engine.q4_lanes_config(&ctx, dims, [&xt, &wt, &y]).unwrap();
            engine.matmul_q4_lanes(&ctx, config, dims, [&xt, &wt, &y]);
            let one = read(&ctx, &y);
            let rms = (one.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / n as f64).sqrt();
            for (c, (&a, &b)) in one.iter().zip(together).enumerate() {
                let diff = (f64::from(a) - f64::from(b)).abs();
                assert!(
                    diff <= 2e-5 * rms,
                    "{k}x{n} row {r} column {c}: {a} alone, {b} among 4"
                );
                apart = apart.max(diff / rms.max(f64::MIN_POSITIVE));
            }
        }
        let _ = writeln!(
            out,
            "{k}x{n}: largest error {worst:.1e} of the row's rms, alone or among 4 rows {apart:.1e}"
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn other_sizes_and_groups_run_the_older_kernels() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    for (m, k, n, group) in [
        (1usize, 2048usize, 2048usize, 64usize),
        (4, 2048, 256, 64),
        (5, 2048, 512, 64),
        (4, 2048, 512, 32),
    ] {
        let mut rng = Rng(5);
        let group = Q4Group::new(group).unwrap();
        let w: Vec<f32> = (0..k * n).map(|_| rng.unit()).collect();
        let words = q4::quantize(&w, k, n, group).unwrap();
        let w = q4::dequantize(&words, k, n, group);
        let wt = UnifiedTensor::from_q4_words(&ctx, &words, [k, n], group).unwrap();
        let x: Vec<f32> = (0..m * k).map(|_| rng.unit()).collect();
        let xt = UnifiedTensor::new(&ctx, &x, &[m, k]);
        let y = UnifiedTensor::zeros(&ctx, &[m, n]);
        let dims = (m as u32, k as u32, n as u32);
        assert_eq!(engine.q4_lanes_config(&ctx, dims, [&xt, &wt, &y]), None);
        engine.matmul_q4b(&ctx, &xt, &wt, &y);
        let got = read(&ctx, &y);
        for r in 0..m {
            for c in (0..n).step_by(7) {
                let want: f64 = (0..k)
                    .map(|i| f64::from(x[r * k + i]) * f64::from(w[i * n + c]))
                    .sum();
                let err = (f64::from(got[r * n + c]) - want).abs();
                assert!(err <= 2e-2, "{m}x{k}x{n} row {r} column {c}: {err}");
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn only_the_rows_of_a_pass_take_the_lanes() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    for (k, n) in [(256usize, 8192usize), (2048, 512)] {
        let mut rng = Rng(9);
        let words = q4_words(k, n, &mut rng);
        let wt = UnifiedTensor::from_q4_words(&ctx, &words, [k, n], Q4Group::DEFAULT).unwrap();
        for m in [1usize, 4, 5] {
            let xt = UnifiedTensor::new(&ctx, &rows(m, k, &mut rng), &[m, k]);
            let run = || {
                let y = UnifiedTensor::zeros(&ctx, &[m, n]);
                engine.matmul_q4b(&ctx, &xt, &wt, &y);
                read(&ctx, &y)
            };
            let dims = (m.min(4) as u32, k as u32, n as u32);
            let y = UnifiedTensor::zeros(&ctx, &[m, n]);
            if engine.q4_lanes_config(&ctx, dims, [&xt, &wt, &y]).is_none() {
                let _ = writeln!(std::io::stderr(), "skipped: no lane kernel on this GPU");
                return;
            }
            // The two differ in the last bits, so the bits say which one ran.
            let outside = run();
            let pass = engine.q4_lane_rows(m);
            assert_eq!(pass.is_some(), m == 4, "{m} rows");
            assert_eq!(run() == outside, m != 4, "{m}x{k}x{n} in a pass");
            drop(pass);
            assert_eq!(run(), outside, "{m}x{k}x{n} after it");
        }
    }
}
