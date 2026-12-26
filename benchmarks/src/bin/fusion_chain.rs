//! Chains of element-wise ops on the GPU with op fusion off and on:
//! `cargo run -p ferrotensor-benchmarks --release --bin fusion-chain`.
//!
//! The switch, `FERROTENSOR_FUSION`, is read when a device is made, so the
//! binary runs itself once with it off and once with it on. Each sample records
//! one chain and waits for the GPU. The table shows the dispatches one chain
//! takes, the median time and whether both settings give the same bits. Timings
//! from a software GPU say nothing about a real card.

use ferrotensor::prelude::*;
use std::io;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SIZES: [usize; 3] = [10_000, 1_000_000, 10_000_000];
const LENGTHS: [usize; 3] = [2, 4, 6];

/// Set in the environment of the two processes that measure.
const MEASURE: &str = "FERROTENSOR_FUSION_CHAIN_MEASURE";

/// Median wall time of `iter` after three warm-up calls.
fn time(mut iter: impl FnMut()) -> Duration {
    for _ in 0..3 {
        iter();
    }
    let mut samples = Vec::new();
    let budget = Instant::now();
    while samples.len() < 10 || (samples.len() < 200 && budget.elapsed() < Duration::from_secs(2)) {
        let t = Instant::now();
        iter();
        samples.push(t.elapsed());
    }
    samples.sort();
    samples[samples.len() / 2]
}

/// FNV-1a over the bits of `values`.
fn checksum(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// `len` cheap element-wise ops on `x`, so that the time is memory traffic and
/// dispatch overhead rather than arithmetic.
fn chain(x: &Tensor, len: usize) -> Tensor {
    (0..len).fold(x.clone(), |y, i| match i % 3 {
        0 => y.mul_scalar(1.001),
        1 => y.add(x),
        _ => y.relu(),
    })
}

/// Prints one line per case: elements, ops, dispatches, median in nanoseconds
/// and checksum.
fn measure() {
    let Some(gpu) = Device::gpu() else {
        eprintln!("no GPU found");
        return;
    };
    eprintln!("GPU: {} ({})", gpu.name(), gpu.backend());
    for n in SIZES {
        let data = (0..n).map(|i| (i % 17) as f32 - 8.0).collect();
        let x = Tensor::from_vec(data, &[n], &gpu);
        for len in LENGTHS {
            gpu.synchronize();
            let start = gpu.dispatch_count();
            let y = chain(&x, len);
            gpu.synchronize();
            let dispatches = gpu.dispatch_count() - start;
            drop(y);
            let median = time(|| {
                // Held until the wait: an unused result is never computed.
                let y = chain(&x, len);
                gpu.synchronize();
                drop(y);
            });
            // Taken last: a repeated chain runs its own kernel, as timed above.
            let sum = checksum(&chain(&x, len).to_vec());
            println!("{n} {len} {dispatches} {} {sum:016x}", median.as_nanos());
        }
    }
}

/// Runs this binary again to measure with `FERROTENSOR_FUSION` set to `fusion`;
/// returns the fields of the lines it printed.
fn measured(fusion: &str) -> io::Result<Vec<Vec<String>>> {
    let out = Command::new(std::env::current_exe()?)
        .env("FERROTENSOR_FUSION", fusion)
        .env(MEASURE, "1")
        .stderr(Stdio::inherit())
        .output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "the run with FERROTENSOR_FUSION={fusion} failed: {}",
            out.status
        )));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|line| line.split_whitespace().map(str::to_owned).collect())
        .collect())
}

fn main() -> io::Result<()> {
    if std::env::var_os(MEASURE).is_some() {
        measure();
        return Ok(());
    }
    let (off, on) = (measured("0")?, measured("1")?);
    println!(
        "| elements | ops | dispatches unfused | dispatches fused | unfused | fused | same bits |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---|");
    let ms = |ns: &str| ns.parse::<f64>().map_or(f64::NAN, |ns| ns / 1e6);
    for (off, on) in off.iter().zip(&on) {
        let ([n, len, off_count, off_time, off_sum], [_, _, on_count, on_time, on_sum]) =
            (&off[..], &on[..])
        else {
            continue;
        };
        println!(
            "| {n} | {len} | {off_count} | {on_count} | {:.3} ms | {:.3} ms | {} |",
            ms(off_time),
            ms(on_time),
            if off_sum == on_sum { "yes" } else { "NO" }
        );
    }
    Ok(())
}
