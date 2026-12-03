//! Times one f16-weight product on the scalar tile kernel and on the
//! cooperative-matrix kernel with chosen tiles, and checks both against an
//! f64 host reference (spike for the Metal 8x8 fragments).
//!
//! Run with: `FERROTENSOR_EXPERIMENTAL=1 cargo run --release -p
//! ferrotensor-backend --example coop_spike -- --m 952 --k 576 --n 1536
//! --layout nt --tiles 64x32/w32x16/k32,64x64/w32x32/k32 --pause 60`
//!
//! Flags: `--m`, `--k`, `--n` (default 952, 576, 1536); `--layout nt` for
//! `a @ b^T` with `b` stored `[N, K]` or `nn` for `a @ b` with `b` stored
//! `[K, N]`; `--tiles` a comma-separated list in the `CoopTile::name` form
//! (`BMxBN/wWMxWN/kBK`, with `/db` for two staging buffers); `--split S`
//! (K slices, default 1); `--calls N` (default 20) and `--reps R` (default 5):
//! the median over R of N calls; `--pause SECS` between configurations;
//! `--no-scalar` skips the scalar kernel. One JSON object per line: `kernel`,
//! `tile`, `ms`, `gflops`, `rel_err` (max absolute error over the largest
//! reference value) and `max_abs_err`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{
    ComputeEngine, CoopConfig, CoopTile, Epilogue, KernelTiming, MatmulPath, UnifiedTensor,
    WgpuContext,
};
use std::time::{Duration, Instant};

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

/// A tile from its `CoopTile::name` form.
fn parse_tile(text: &str) -> CoopTile {
    let parts: Vec<&str> = text.split('/').collect();
    let pair = |s: &str, skip: usize| -> (u32, u32) {
        let (a, b) = s[skip..]
            .split_once('x')
            .expect("tile like 64x32/w32x16/k32");
        (a.parse().unwrap(), b.parse().unwrap())
    };
    let (bm, bn) = pair(parts[0], 0);
    let (wm, wn) = pair(parts[1], 1);
    CoopTile {
        bm,
        bn,
        wm,
        wn,
        bk: parts[2][1..].parse().unwrap(),
        double: parts.contains(&"db"),
        prefetch: false,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut m, mut k, mut n) = (952usize, 576usize, 1536usize);
    let (mut transposed_b, mut split, mut calls, mut reps, mut pause) = (true, 1u32, 20, 5, 0);
    let mut scalar = true;
    let mut tiles = vec![parse_tile("64x32/w32x16/k32")];
    while let Some(arg) = args.next() {
        let mut next = || args.next().expect("a flag value");
        match arg.as_str() {
            "--m" => m = next().parse().unwrap(),
            "--k" => k = next().parse().unwrap(),
            "--n" => n = next().parse().unwrap(),
            "--layout" => transposed_b = next() == "nt",
            "--tiles" => tiles = next().split(',').map(parse_tile).collect(),
            "--split" => split = next().parse().unwrap(),
            "--calls" => calls = next().parse().unwrap(),
            "--reps" => reps = next().parse().unwrap(),
            "--pause" => pause = next().parse().unwrap(),
            "--no-scalar" => scalar = false,
            other => panic!("unknown flag {other}"),
        }
    }
    let ctx = pollster::block_on(WgpuContext::try_new_with_timing(
        ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
        false,
        KernelTiming::Off,
    ))
    .expect("no GPU adapter");
    let engine = ComputeEngine::new(&ctx);
    eprintln!("adapter: {}", ctx.adapter_info());

    let a_data = values(m * k, 1);
    let scale = 1.0 / (k as f32).sqrt();
    let w_data: Vec<f32> = values(n * k, 2).iter().map(|v| v * scale).collect();
    let w_shape = if transposed_b { [n, k] } else { [k, n] };
    let a = UnifiedTensor::new(&ctx, &a_data, &[m, k]);
    let w = UnifiedTensor::from_f32_as_f16(&ctx, &w_data, &w_shape);
    let out = UnifiedTensor::zeros(&ctx, &[m, n]);
    // The reference uses the weight as stored (rounded to f16) and `a` in f32.
    let w_stored = pollster::block_on(w.to_vec_widened(&ctx)).unwrap();
    let mut reference = vec![0f64; m * n];
    for r in 0..m {
        let row = &a_data[r * k..(r + 1) * k];
        for c in 0..n {
            let mut acc = 0f64;
            if transposed_b {
                let col = &w_stored[c * k..(c + 1) * k];
                for (x, y) in row.iter().zip(col) {
                    acc += f64::from(*x) * f64::from(*y);
                }
            } else {
                for (i, x) in row.iter().enumerate() {
                    acc += f64::from(*x) * f64::from(w_stored[i * n + c]);
                }
            }
            reference[r * n + c] = acc;
        }
    }
    let peak = reference.iter().fold(0f64, |p, v| p.max(v.abs()));
    let flops = 2.0 * (m * k * n) as f64;

    let mut first = true;
    let mut report = |label: &str, tile: &str, run: &dyn Fn()| {
        if !first && pause > 0 {
            std::thread::sleep(Duration::from_secs(pause));
        }
        first = false;
        run();
        run();
        ctx.synchronize();
        let mut times = Vec::new();
        for _ in 0..reps {
            let start = Instant::now();
            for _ in 0..calls {
                run();
            }
            ctx.synchronize();
            times.push(start.elapsed().as_secs_f64() / f64::from(calls));
        }
        times.sort_by(f64::total_cmp);
        let secs = times[times.len() / 2];
        let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
        let err = got
            .iter()
            .zip(&reference)
            .fold(0f64, |e, (g, r)| e.max((f64::from(*g) - r).abs()));
        println!(
            "{{\"kernel\":\"{label}\",\"tile\":\"{tile}\",\"layout\":\"{}\",\"m\":{m},\"k\":{k},\"n\":{n},\"ms\":{:.4},\"gflops\":{:.1},\"max_abs_err\":{err:.3e},\"rel_err\":{:.3e}}}",
            if transposed_b { "a@bT" } else { "a@b" },
            secs * 1e3,
            flops / secs / 1e9,
            err / peak
        );
    };

    if scalar {
        engine.set_coop_routed(false);
        report("scalar", "auto", &|| {
            engine
                .matmul_with_path(&ctx, transposed_b, &a, &w, &out, MatmulPath::Auto)
                .expect("scalar matmul");
        });
    }
    for tile in tiles {
        let config = Some(CoopConfig { tile, split });
        report("coop", &tile.name(), &|| {
            engine
                .matmul_coop_config_into(
                    &ctx,
                    transposed_b,
                    [&a, &w, &out],
                    config,
                    Epilogue::STORE,
                )
                .expect("coop matmul");
        });
    }
}
