//! The best logits of a row against a sort of the whole row.
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_top_logits -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used)]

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
                .filter(|(_, x)| !x.is_nan() && **x != f32::NEG_INFINITY)
                .map(|(i, x)| (i as u32, capped(f64::from(*x))))
                .collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            let least = ask.values.min(want.len());
            assert!(
                row.entries.len() >= least,
                "{size}, {ask:?}: returned {} entries, expected at least {least}",
                row.entries.len()
            );
            for (got, want) in row.entries.iter().zip(&want) {
                assert_eq!(got.0, want.0, "{size}, {ask:?}");
                let exact_inf = want.1.is_infinite() && f64::from(got.1) == want.1;
                assert!(
                    exact_inf || (f64::from(got.1) - want.1).abs() < 1e-5,
                    "{got:?} {want:?}"
                );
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

    // Values more than 32 below the maximum must still be returned when asked for.
    let wide = UnifiedTensor::new(&ctx, &[0.0f32, -40.0], &[1, 2]);
    let wide_ask = [TopAsk {
        values: 2,
        temperature: 1.0,
    }];
    let wide_out = engine.top_logits(&ctx, &wide, &wide_ask, None).unwrap();
    let wide_rows = TopRow::parse(&pollster::block_on(wide_out.to_vec(&ctx)).unwrap());
    let wide_row = wide_rows[0]
        .as_ref()
        .expect("[0, -40] asking for 2 values must return both");
    assert_eq!(wide_row.entries, vec![(0, 0.0), (1, -40.0)]);

    // An all-NaN or all--inf row must return None (never Some with empty entries).
    for fill in [f32::NAN, f32::NEG_INFINITY] {
        let masked_all = UnifiedTensor::new(&ctx, &[fill; 16], &[1, 16]);
        let masked_out = engine
            .top_logits(
                &ctx,
                &masked_all,
                &[TopAsk {
                    values: 4,
                    temperature: 1.0,
                }],
                None,
            )
            .unwrap();
        let masked_words = pollster::block_on(masked_out.to_vec(&ctx)).unwrap();
        assert_eq!(TopRow::parse(&masked_words), [None], "fill={fill}");
        assert_eq!(TopRow::parse_best(&masked_words), [None], "fill={fill}");
    }

    // Masked rows (grammar/tool-call constraints) with fewer allowed tokens than `wanted`
    // must return Some with the allowed entries and exact total (not None from -inf overflow).
    for vocab in [64usize, 2_000usize] {
        let mut row = vec![f32::NEG_INFINITY; vocab];
        let allowed = [(3u32, 4.0f32), (17u32, 6.5f32), (51u32, 5.25f32)];
        for &(idx, val) in &allowed {
            row[idx as usize] = val;
        }
        let t = UnifiedTensor::new(&ctx, &row, &[1, vocab]);
        let temp = 0.8f32;
        let out = engine
            .top_logits(
                &ctx,
                &t,
                &[TopAsk {
                    values: 64,
                    temperature: temp,
                }],
                None,
            )
            .unwrap();
        let parsed = TopRow::parse(&pollster::block_on(out.to_vec(&ctx)).unwrap());
        let top_row = parsed[0]
            .as_ref()
            .expect("masked row with 3 allowed values out of 64/2000 must return Some");
        assert_eq!(
            top_row.entries,
            vec![(17, 6.5), (51, 5.25), (3, 4.0)],
            "vocab={vocab}"
        );
        let want_total: f64 = [6.5f64, 5.25, 4.0]
            .iter()
            .map(|&v| ((v - 6.5) / f64::from(temp)).exp())
            .sum();
        let rel = (f64::from(top_row.total) - want_total).abs() / want_total;
        assert!(
            rel < 2e-5,
            "vocab={vocab}: got total {}, want {want_total} (rel err {rel})",
            top_row.total
        );
    }

    // Positive temperatures below 1e-3 must compute the exact softmax denominator.
    let small_t = 1e-4f32;
    let close_vals = [0.0f32, -2e-4, -5e-4, -1e-3];
    let close_t = UnifiedTensor::new(&ctx, &close_vals, &[1, close_vals.len()]);
    let close_out = engine
        .top_logits(
            &ctx,
            &close_t,
            &[TopAsk {
                values: 4,
                temperature: small_t,
            }],
            None,
        )
        .unwrap();
    let close_rows = TopRow::parse(&pollster::block_on(close_out.to_vec(&ctx)).unwrap());
    let close_row = close_rows[0].as_ref().expect("small temperature row");
    let want_total: f64 = close_vals
        .iter()
        .map(|&x| (f64::from(x) / f64::from(small_t)).exp())
        .sum();
    let rel = (f64::from(close_row.total) - want_total).abs() / want_total;
    assert!(
        rel < 2e-5,
        "temperature {small_t}: got total {}, want {want_total} (rel err {rel})",
        close_row.total
    );

    // Negative or non-finite temperature must be rejected.
    assert!(engine
        .top_logits(
            &ctx,
            &close_t,
            &[TopAsk {
                values: 1,
                temperature: -0.1,
            }],
            None,
        )
        .is_err());
    assert!(engine
        .top_logits(
            &ctx,
            &close_t,
            &[TopAsk {
                values: 1,
                temperature: f32::NAN,
            }],
            None,
        )
        .is_err());

    // Non-finite or non-positive softcaps must be refused before dispatching.
    for bad_cap in [
        0.0f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        let t = UnifiedTensor::new(&ctx, &[1.0f32; 64], &[1, 64]);
        assert!(
            engine
                .top_logits(
                    &ctx,
                    &t,
                    &[TopAsk {
                        values: 4,
                        temperature: 1.0,
                    }],
                    Some(bad_cap),
                )
                .is_err(),
            "top_logits must reject invalid cap {bad_cap:?}"
        );
    }

    // A row containing +inf must return None from both parse and parse_best, both
    // uncapped and with a softcap (raw values checked before cap * tanh(x / cap)).
    for cap in [None, Some(30.0)] {
        let mut row = vec![1.0f32; 64];
        row[19] = f32::INFINITY;
        let t = UnifiedTensor::new(&ctx, &row, &[1, 64]);
        let out = engine
            .top_logits(
                &ctx,
                &t,
                &[TopAsk {
                    values: 4,
                    temperature: 1.0,
                }],
                cap,
            )
            .unwrap();
        let words = pollster::block_on(out.to_vec(&ctx)).unwrap();
        assert_eq!(TopRow::parse(&words), [None], "cap={cap:?} +inf parse");
        assert_eq!(
            TopRow::parse_best(&words),
            [None],
            "cap={cap:?} +inf parse_best"
        );
    }

    // Softcap must not revive -inf masked tokens into -cap: 3 allowed + 61 masked
    // with cap=Some(30.0) and wanted=64 must return only the 3 allowed capped entries.
    {
        let cap = 30.0f32;
        let temp = 0.8f32;
        let mut row = vec![f32::NEG_INFINITY; 64];
        let allowed = [(3u32, 4.0f32), (17u32, 6.5f32), (51u32, 5.25f32)];
        for &(idx, val) in &allowed {
            row[idx as usize] = val;
        }
        let t = UnifiedTensor::new(&ctx, &row, &[1, 64]);
        let out = engine
            .top_logits(
                &ctx,
                &t,
                &[TopAsk {
                    values: 64,
                    temperature: temp,
                }],
                Some(cap),
            )
            .unwrap();
        let words = pollster::block_on(out.to_vec(&ctx)).unwrap();
        let parsed = TopRow::parse(&words);
        let top_row = parsed[0]
            .as_ref()
            .expect("softcapped masked row with 3 allowed tokens must return Some");
        let capped = |v: f32| (f64::from(cap) * (f64::from(v) / f64::from(cap)).tanh()) as f32;
        assert_eq!(top_row.entries.len(), 3, "forbidden -inf tokens revived");
        let expected = [
            (17u32, capped(6.5)),
            (51u32, capped(5.25)),
            (3u32, capped(4.0)),
        ];
        for (got, want) in top_row.entries.iter().zip(&expected) {
            assert_eq!(got.0, want.0);
            assert!(
                (got.1 - want.1).abs() < 1e-5,
                "got {:?}, want {:?}",
                got,
                want
            );
        }
        let want_total: f64 = expected
            .iter()
            .map(|&(_, v)| ((f64::from(v) - f64::from(expected[0].1)) / f64::from(temp)).exp())
            .sum();
        let rel = (f64::from(top_row.total) - want_total).abs() / want_total;
        assert!(rel < 2e-5, "got total {}, want {want_total}", top_row.total);

        // An all--inf row with softcap must also return None.
        let all_masked = UnifiedTensor::new(&ctx, &[f32::NEG_INFINITY; 64], &[1, 64]);
        let masked_out = engine
            .top_logits(
                &ctx,
                &all_masked,
                &[TopAsk {
                    values: 4,
                    temperature: 1.0,
                }],
                Some(cap),
            )
            .unwrap();
        let masked_words = pollster::block_on(masked_out.to_vec(&ctx)).unwrap();
        assert_eq!(TopRow::parse(&masked_words), [None]);
        assert_eq!(TopRow::parse_best(&masked_words), [None]);
    }
}
