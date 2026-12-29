//! The best logits of a row against a sort of the whole row.
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_top_logits -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used)]

use ferrotensor_backend::{ComputeEngine, TopAsk, TopRow, UnifiedTensor, WgpuContext};

/// Deterministic values with a normal distribution, near enough.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut one = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|_| ((0..12).map(|_| one()).sum::<f32>() - 6.0) * 3.0)
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn the_best_values_of_a_row_are_found_with_the_sum_of_the_row() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    for (size, cap) in [
        (202_048, Some(30.0)),
        (32_003, None),
        (300, None),
        (5, None),
    ] {
        let asks: Vec<TopAsk> = [(1, 0.0), (64, 1.0), (20, 0.7), (128, 2.0), (3, 0.3)]
            .map(|(values, temperature)| TopAsk {
                values,
                temperature,
            })
            .to_vec();
        let mut logits = values(size * asks.len(), size as u64);
        // Ties at the top, a NaN, and values far below all others.
        (logits[1], logits[3], logits[2]) = (40.0, 40.0, f32::NAN);
        logits[size + 4] = f32::NEG_INFINITY;
        logits[2 * size + 1] = -900.0;
        let t = UnifiedTensor::new(&ctx, &logits, &[asks.len(), size]);
        let out = engine.top_logits(&ctx, &t, &asks, cap).unwrap();
        let raw_words = pollster::block_on(out.to_vec(&ctx)).unwrap();
        let best_rows = TopRow::parse_best(&raw_words);
        let rows = TopRow::parse(&raw_words);
        assert_eq!(rows.len(), asks.len());
        for (best, row) in best_rows.iter().zip(&rows) {
            assert_eq!(
                best.map(|b| (b.0, b.1)),
                row.as_ref().map(|r| r.entries[0]),
                "{size}"
            );
        }
        for ((row, ask), logits) in rows.iter().zip(&asks).zip(logits.chunks(size)) {
            let row = row.as_ref().unwrap();
            let capped = |x: f64| cap.map_or(x, |c| f64::from(c) * (x / f64::from(c)).tanh());
            let mut want: Vec<(u32, f64)> = logits
                .iter()
                .enumerate()
                .filter(|(_, x)| !x.is_nan())
                .map(|(i, x)| (i as u32, capped(f64::from(*x))))
                .collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            let least = ask.values.min(size - 1);
            // Values more than 32 below the largest are never written.
            let near = want.iter().filter(|w| want[0].1 - w.1 < 31.9).count();
            assert!(
                row.entries.len() >= least.min(near),
                "{size}: {}",
                row.entries.len()
            );
            for (got, want) in row.entries.iter().zip(&want) {
                assert_eq!(got.0, want.0, "{size}, {ask:?}");
                assert!((f64::from(got.1) - want.1).abs() < 1e-5, "{got:?} {want:?}");
            }
            if ask.temperature > 0.0 {
                let t = f64::from(ask.temperature);
                let total: f64 = want.iter().map(|w| ((w.1 - want[0].1) / t).exp()).sum();
                let err = (f64::from(row.total) - total).abs() / total;
                assert!(err < 2e-5, "{size}, {ask:?}: a sum off by {err}");
            }
        }
        let least = rows.iter().flatten().map(|r| r.entries.len()).min();
        eprintln!("{size} values a row: at least {least:?} written");
    }
    // A row whose best values are all the same is more than the kernel writes.
    let flat = UnifiedTensor::new(&ctx, &[1.0; 600], &[1, 600]);
    let ask = [TopAsk {
        values: 1,
        temperature: 1.0,
    }];
    let out = engine.top_logits(&ctx, &flat, &ask, None).unwrap();
    let flat_words = pollster::block_on(out.to_vec(&ctx)).unwrap();
    assert_eq!(TopRow::parse(&flat_words), [None]);
    assert_eq!(TopRow::parse_best(&flat_words), [None]);
    let mut crowded = vec![1.0f32; 600];
    crowded[599] = 2.0;
    let crowded_t = UnifiedTensor::new(&ctx, &crowded, &[1, 600]);
    let crowded_out = engine
        .top_logits(
            &ctx,
            &crowded_t,
            &[TopAsk {
                values: 64,
                temperature: 1.0,
            }],
            None,
        )
        .unwrap();
    let crowded_words = pollster::block_on(crowded_out.to_vec(&ctx)).unwrap();
    assert_eq!(TopRow::parse(&crowded_words), [None]);
    assert_eq!(TopRow::parse_best(&crowded_words), [None]);
    assert!(engine
        .top_logits(
            &ctx,
            &flat,
            &[ask[0], ask[0], ask[0], ask[0], ask[0], ask[0], ask[0]],
            None
        )
        .is_err());
}
