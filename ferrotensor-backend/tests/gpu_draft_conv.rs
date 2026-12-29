//! The convolution of a draft head against the same sum on the host in f64:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_draft_conv -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "support/mod.rs"]
mod support;

use ferrotensor_backend::{ComputeEngine, DType, DraftConvArgs, UnifiedTensor, WgpuContext};

fn assert_max_abs_diff_le(label: &str, got: &[f32], want: &[f64], tol: f64) {
    let diff = support::max_abs_diff_f64(got, want);
    assert!(
        diff.is_finite() && diff <= tol,
        "{label}: max abs diff {diff:.3e} exceeds {tol:.3e}"
    );
}

fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn a_row_takes_from_itself_and_from_the_one_before_it_in_its_block() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    assert!(engine.draft_conv_ready(&ctx), "{}", ctx.adapter_info());
    // Small cases (blocks of 4 with group 8/16, blocks of 1) and production width (6656, block 16).
    for (hidden, block, blocks, group) in [
        (48, 4, 3, 8),
        (48, 4, 70, 16),
        (48, 1, 5, 16),
        (6656, 16, 2, 16),
    ] {
        let rows = block * blocks;
        let groups = hidden / group;
        let x = random(rows * hidden, 1);
        let (share, base) = (random(rows * 4 * groups, 2), random(4 * hidden, 3));
        let residual = random(rows * hidden, 4);
        let tensor = |v: &[f32], shape: &[usize]| UnifiedTensor::new(&ctx, v, shape);
        let x_t = tensor(&x, &[1, rows, hidden]);
        let share_t = tensor(&share, &[1, rows, 4 * groups]);
        let base_t = tensor(&base, &[2, 2, hidden]);
        let residual_t = tensor(&residual, &[1, rows, hidden]);
        for side in [0, 1] {
            for add in [false, true] {
                let args = DraftConvArgs {
                    hidden,
                    block,
                    group,
                    side,
                };
                let out = UnifiedTensor::empty(&ctx, &[1, rows, hidden]);
                engine
                    .draft_conv(
                        &ctx,
                        &args,
                        &x_t,
                        (&base_t, &share_t),
                        add.then_some(&residual_t),
                        &out,
                    )
                    .unwrap();
                let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
                let want: Vec<f64> = (0..rows * hidden)
                    .map(|i| {
                        let (r, c) = (i / hidden, i % hidden);
                        let coefficient = |tap: usize| {
                            f64::from(base[(2 * side + tap) * hidden + c])
                                + f64::from(share[(r * 4 + 2 * side + tap) * groups + c / group])
                        };
                        let mut v = coefficient(0) * f64::from(x[i]);
                        if r % block > 0 {
                            v += coefficient(1) * f64::from(x[i - hidden]);
                        }
                        if add {
                            v += f64::from(residual[i]);
                        }
                        v
                    })
                    .collect();
                assert_max_abs_diff_le(&format!("{args:?} add={add}"), &got, &want, 1e-5);
            }
        }
        // What does not fit is refused.
        let refused = |args: DraftConvArgs| {
            let out = UnifiedTensor::empty(&ctx, &[1, rows, hidden]);
            let weights = (&base_t, &share_t);
            engine
                .draft_conv(&ctx, &args, &x_t, weights, None, &out)
                .is_err()
        };
        let args = DraftConvArgs {
            hidden,
            block,
            group,
            side: 0,
        };
        assert!(refused(DraftConvArgs { group: 7, ..args }));
        assert!(refused(DraftConvArgs { side: 2, ..args }));
        assert!(refused(DraftConvArgs {
            hidden: hidden / 2,
            ..args
        }));
        let half = UnifiedTensor::empty_with_dtype(&ctx, &[1, rows, hidden], DType::FP16);
        let weights = (&base_t, &share_t);
        let half = engine.draft_conv(&ctx, &args, &x_t, weights, None, &half);
        assert!(half.is_err());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn draft_conv_propagates_nan_and_infinities() {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    assert!(engine.draft_conv_ready(&ctx), "{}", ctx.adapter_info());
    let args = DraftConvArgs {
        hidden: 16,
        block: 4,
        group: 4,
        side: 0,
    };
    let rows = 4usize;
    let hidden = 16usize;
    let groups = hidden / args.group;
    let mut x = vec![1.0f32; rows * hidden];
    x[0] = f32::NAN;
    x[1] = f32::INFINITY;
    x[2] = f32::NEG_INFINITY;
    let base = vec![0.5f32; 4 * hidden];
    let share = vec![0.25f32; rows * 4 * groups];
    let out = UnifiedTensor::empty(&ctx, &[1, rows, hidden]);
    engine
        .draft_conv(
            &ctx,
            &args,
            &UnifiedTensor::new(&ctx, &x, &[1, rows, hidden]),
            (
                &UnifiedTensor::new(&ctx, &base, &[2, 2, hidden]),
                &UnifiedTensor::new(&ctx, &share, &[1, rows, 4 * groups]),
            ),
            None,
            &out,
        )
        .unwrap();
    let got = pollster::block_on(out.to_vec(&ctx)).unwrap();
    assert!(
        got[0].is_nan(),
        "row 0 col 0 NaN must propagate: {}",
        got[0]
    );
    assert!(
        got[1].is_infinite() && got[1].is_sign_positive(),
        "row 0 col 1 +inf must propagate: {}",
        got[1]
    );
    assert!(
        got[2].is_infinite() && got[2].is_sign_negative(),
        "row 0 col 2 -inf must propagate: {}",
        got[2]
    );
    // Row 1 reads row 0 via tap 1, so NaN and infinities must propagate there too.
    assert!(got[hidden].is_nan(), "row 1 tap1 NaN must propagate");
    assert!(
        got[hidden + 1].is_infinite() && got[hidden + 1].is_sign_positive(),
        "row 1 tap1 +inf must propagate"
    );
    assert!(
        got[hidden + 2].is_infinite() && got[hidden + 2].is_sign_negative(),
        "row 1 tap1 -inf must propagate"
    );
    // Unaffected channel stays finite.
    assert!(got[3].is_finite());
}
