//! The convolution of a draft head against the same sum on the host:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_draft_conv -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::{ComputeEngine, DType, DraftConvArgs, UnifiedTensor, WgpuContext};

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
    // Blocks of 4 rows, whose 48 channels go in groups of 8 and of 16, and blocks of one.
    for (block, blocks, group) in [(4, 3, 8), (4, 70, 16), (1, 5, 16)] {
        let (hidden, rows) = (48, block * blocks);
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
                for (i, got) in got.iter().enumerate() {
                    let (r, c) = (i / hidden, i % hidden);
                    let coefficient = |tap: usize| {
                        base[(2 * side + tap) * hidden + c]
                            + share[(r * 4 + 2 * side + tap) * groups + c / group]
                    };
                    let mut want = coefficient(0) * x[i];
                    if r % block > 0 {
                        want += coefficient(1) * x[i - hidden];
                    }
                    if add {
                        want += residual[i];
                    }
                    assert!(
                        (got - want).abs() < 1e-5,
                        "{args:?} {add} {i}: {got} {want}"
                    );
                }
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
        assert!(refused(DraftConvArgs { hidden: 24, ..args }));
        let half = UnifiedTensor::empty_with_dtype(&ctx, &[1, rows, hidden], DType::FP16);
        let weights = (&base_t, &share_t);
        let half = engine.draft_conv(&ctx, &args, &x_t, weights, None, &half);
        assert!(half.is_err());
    }
}
