//! What the first start on a card asks: whether products of few rows need many
//! workgroups to keep its memory busy.
//!
//! 64 workgroups of the wide decode matvec have 1 MiB of weights on the way.
//! That fills the memory of an A10G (600 GB/s) and leaves that of an H100 NVL
//! (3,900 GB/s) idle for four fifths of the time, and no driver reports the
//! memory's speed. So one row is timed with 64 and with 256 workgroups, on
//! weights that no cache holds. The answer is kept beside the self-check's
//! verdict (see [`selfcheck`](super::selfcheck)) and stands before the first
//! product: a kernel that changed while a server runs would change its words.

use super::selfcheck;
use crate::engine::decode_matvec_wide::Tile;
use crate::engine::{ComputeEngine, Epilogue};
use crate::{DeviceProfile, ReadbackError, UnifiedTensor, WgpuContext};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// K and N of the weights, and how many there are: 256 MiB together.
const SIDE: u32 = 4096;
const WEIGHTS: usize = 8;

/// Products of one timing.
const CALLS: usize = 64;

/// Rounds of an attempt; every round times both kernels.
const ROUNDS: usize = 7;

/// Attempts before a start goes on without an answer.
const ATTEMPTS: usize = 10;

/// Both kernels run this long before the first attempt: a card at rest has to
/// raise its clock.
const WARM_UP: Duration = Duration::from_millis(500);

/// The card needs many workgroups when they take less than this share of the
/// time of few.
// At rest an H100 NVL took 0.45 to 0.49 of it, an A10G 1.41 and an L40S 1.20; beside
// another program at most 0.65, at least 1.17 and at least 1.09 (31 December 2026).
const MANY_BELOW: f64 = 0.8;

/// How far the middle round of a kernel may lie above its fastest one.
const SPREAD: f64 = 1.3;

/// Whether the card needs many workgroups, from the times of an attempt's
/// rounds with few and with many; `None` when the rounds lie too far apart.
// The fastest round counts: another program on the card can only add time. By the middle
// rounds 1 of 45 answers beside such programs was wrong.
fn judge(few: &[f64], many: &[f64]) -> Option<bool> {
    let fastest = |times: &[f64]| {
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        let (least, middle) = (*sorted.first()?, *sorted.get(sorted.len() / 2)?);
        (least > 0.0 && middle <= SPREAD * least).then_some(least)
    };
    Some(fastest(many)? < MANY_BELOW * fastest(few)?)
}

/// The answer kept at `path` for `header`, else the one `ask` gives, which is
/// then kept. An answer that another process kept meanwhile goes before it.
fn settle(path: Option<&Path>, header: &str, ask: impl FnOnce() -> Option<bool>) -> Option<bool> {
    let kept = path.and_then(|path| selfcheck::kept_answer(path, header));
    if kept.is_some() {
        return kept;
    }
    let many = ask()?;
    Some(path.map_or(many, |path| {
        selfcheck::keep(path, header, None, Some(many)).unwrap_or(many)
    }))
}

/// The answer that every engine of this process gets for `header`: the first
/// one, a start without an answer included.
fn once(header: &str, settle: impl FnOnce() -> Option<bool>) -> Option<bool> {
    static ANSWERS: Mutex<BTreeMap<String, Option<bool>>> = Mutex::new(BTreeMap::new());
    let mut answers = ANSWERS.lock().unwrap_or_else(PoisonError::into_inner);
    *answers.entry(header.to_owned()).or_insert_with(settle)
}

impl ComputeEngine {
    /// Whether products of few rows run with at least 256 workgroups here: the
    /// answer of the first start on this adapter and driver.
    #[doc(hidden)]
    #[must_use]
    pub fn needs_many_groups(&self) -> bool {
        self.many_groups.load(Relaxed)
    }

    /// Settles [`needs_many_groups`](Self::needs_many_groups) where `profile` asks for it:
    /// also with the cooperative matrices off, for one row and the multi-row matvec do
    /// without them.
    pub(super) fn settle_many_groups(
        &self,
        ctx: &WgpuContext,
        profile: &DeviceProfile,
        path: Option<&Path>,
        header: &str,
    ) {
        if !profile.times_few_rows {
            return;
        }
        let answer = once(header, || {
            settle(path, header, || {
                // A card with less than 256 MiB free refuses the weights.
                let timed = ctx.catch_errors(|| self.time_few_and_many(ctx, SIDE));
                match timed.map(|times| times.map_err(|e| e.to_string())) {
                    Ok(Ok(answer)) => answer,
                    Err(e) | Ok(Err(e)) => {
                        log::warn!("the first start could not time the card: {e}");
                        None
                    }
                }
            })
        });
        self.many_groups.store(answer.unwrap_or(false), Relaxed);
    }

    /// Times one row on weights of `side` x `side` with 64 columns a workgroup
    /// and with 16, until an attempt has an answer.
    fn time_few_and_many(
        &self,
        ctx: &WgpuContext,
        side: u32,
    ) -> Result<Option<bool>, ReadbackError> {
        if !self.decode_matvec_wide_fits() {
            return Ok(None);
        }
        let shape = (side, side);
        let side = side as usize;
        // f16 values of 2^-5 to 2^-4 with changing signs and digits.
        let halves: Vec<u16> = (0..side * side)
            .map(|i| 0x2800 | ((i as u32).wrapping_mul(0x9E37_79B1) >> 16) as u16 & 0x83FF)
            .collect();
        let weights: Vec<UnifiedTensor> = (0..WEIGHTS)
            .map(|_| UnifiedTensor::from_f16_bits(ctx, &halves, &[side, side]))
            .collect();
        let x = UnifiedTensor::new(ctx, &selfcheck::values(side, 9), &[1, side]);
        let out = UnifiedTensor::zeros(ctx, &[1, side]);
        let mut ran = true;
        let mut round = || -> Result<[f64; 2], ReadbackError> {
            let mut times = [0.0; 2];
            for (time, cols) in times.iter_mut().zip([64, 16]) {
                let start = Instant::now();
                for w in weights.iter().cycle().take(CALLS) {
                    let tile = Tile { cols, rows: 8 };
                    ran &=
                        self.matvec_decode_wide(ctx, shape, [&x, w, &out], tile, Epilogue::STORE);
                }
                ctx.try_synchronize()?;
                *time = start.elapsed().as_secs_f64();
            }
            Ok(times)
        };
        let start = Instant::now();
        while start.elapsed() < WARM_UP {
            round()?;
        }
        let mut answer = None;
        for attempt in 1..=ATTEMPTS {
            let rounds = (0..ROUNDS)
                .map(|_| round())
                .collect::<Result<Vec<_>, _>>()?;
            let [few, many] = [0, 1].map(|i| rounds.iter().map(|r| r[i]).collect::<Vec<_>>());
            answer = judge(&few, &many);
            log::debug!("first start, attempt {attempt}: seconds with 64 workgroups {few:?}, with 256 {many:?}: {answer:?}");
            if answer.is_some() {
                break;
            }
        }
        if answer.is_none() {
            log::info!("the card was too busy to be timed; the next start asks again");
        }
        Ok(answer.filter(|_| ran))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::autotune_cache::{header_text, write_atomic};
    use super::super::loader::WeightKind;
    use super::super::plan::{plan, plan_timed};
    use super::super::sb_transposed;
    use super::super::selfcheck::{compare, keep, kept_answer, load, values, Verdict};
    use super::{judge, once, settle, Relaxed};
    use crate::engine::coop::emulate::tests::{device_takes, half, rounding_of};
    use crate::engine::multirow::MultirowMode;
    use crate::{ComputeEngine, DType, Epilogue, UnifiedTensor, WgpuContext};

    /// Microseconds of an L40S beside a program that works in bursts: by the
    /// middle rounds 256 workgroups take 0.68 of the time, at rest 1.20.
    const BURSTS: [[f64; 7]; 2] = [
        [51.9, 113.2, 111.1, 111.1, 101.4, 52.0, 52.4],
        [62.5, 122.1, 122.3, 124.6, 69.1, 62.5, 62.4],
    ];

    fn header(driver: &str) -> String {
        header_text(
            ("NVIDIA A10G", 0x10de, 0x2237),
            ("NVIDIA", driver),
            "Vulkan",
        )
    }

    #[test]
    fn the_fastest_rounds_decide_and_scattered_rounds_do_not() {
        // Microseconds of an H100 NVL and of an L40S at rest.
        assert_eq!(judge(&[42.0; 7], &[20.5; 7]), Some(true));
        assert_eq!(judge(&[52.1; 7], &[62.5; 7]), Some(false));
        assert_eq!(judge(&BURSTS[0], &BURSTS[1]), None);
        // By the middle rounds this would be 0.72 and a yes, by the fastest it is 0.85.
        let (few, many) = ([100.0, 125.0, 125.0], [85.0, 90.0, 90.0]);
        assert_eq!(judge(&few, &many), Some(false));
        // One slow round out of seven changes nothing.
        let mut slow = [42.0; 7];
        slow[3] = 420.0;
        assert_eq!(judge(&slow, &[20.5; 7]), Some(true));
        // Just under and just over 0.8, no rounds, and a clock that stood still.
        assert_eq!(judge(&[100.0; 7], &[79.9; 7]), Some(true));
        assert_eq!(judge(&[100.0; 7], &[80.0; 7]), Some(false));
        assert_eq!(judge(&[], &[]), None);
        assert_eq!(judge(&[0.0; 7], &[1.0; 7]), None);
    }

    /// The kernel of every row count, from nothing but the times of a start.
    #[test]
    fn the_times_pick_the_kernel_of_every_row_count() {
        let kernel = |many: bool, (m, k, n): (u32, u32, u32)| {
            if let Some(tile) = MultirowMode::Timed.tile(many, DType::FP16, (m, k, n)) {
                return format!("multi-row {}", tile.cols);
            }
            plan_timed((m, k, n), 160, many, |_| true).map_or("as before".into(), |c| {
                format!("{}x{} s{}", c.tile.bm, c.tile.bn, c.split)
            })
        };
        // An H100 NVL, an L40S and an L40S beside bursts.
        let yes = judge(&[42.0; 7], &[20.5; 7]);
        let no = judge(&[52.1; 7], &[62.5; 7]);
        let none = judge(&BURSTS[0], &BURSTS[1]);
        assert_eq!((yes, no, none), (Some(true), Some(false), None));
        // Rows, then the kernels for 4096 x 4096, 4096 x 24576 and 576 x 576.
        let on_yes = [
            (1, ["as before"; 3]),
            (2, ["multi-row 16", "multi-row 64", "16x64 s3"]),
            (16, ["multi-row 16", "multi-row 64", "16x64 s3"]),
            (17, ["32x256 s10", "32x256 s2", "as before"]),
            (32, ["32x256 s10", "32x256 s2", "as before"]),
            (33, ["as before"; 3]),
            (256, ["as before"; 3]),
            (307, ["as before"; 3]),
            (308, ["128x256 s2", "128x256 s1", "as before"]),
            (512, ["128x256 s2", "128x256 s1", "as before"]),
            (1024, ["128x256 s1", "128x256 s1", "as before"]),
        ];
        let otherwise = [
            (1, ["as before"; 3]),
            (2, ["16x64 s5", "16x64 s1", "16x64 s3"]),
            (16, ["16x64 s5", "16x64 s1", "16x64 s3"]),
            (17, ["as before"; 3]),
            (32, ["as before"; 3]),
            (512, ["as before"; 3]),
        ];
        let shapes = [(4096, 4096), (4096, 24_576), (576, 576)];
        let check = |answer: Option<bool>, rows: &[(u32, [&str; 3])]| {
            for &(m, want) in rows {
                let got = shapes.map(|(k, n)| kernel(answer.unwrap_or(false), (m, k, n)));
                assert_eq!(got, want, "{answer:?}, {m} rows");
            }
        };
        check(yes, &on_yes);
        check(no, &otherwise);
        check(none, &otherwise);
        // From 1,016 columns on, and only where the tile fits the device.
        let wide = |n| plan_timed((17, 896, n), 160, true, |_| true).is_some();
        assert_eq!([1008, 1016, 16_384].map(wide), [false, true, false]);
        // More than 256 rows also need 1,016 rows of the weight.
        let long = |(k, n)| plan_timed((512, k, n), 160, true, |_| true).is_some();
        let weights = [(896, 9728), (1008, 4096), (4096, 1008), (1016, 1016)];
        assert_eq!(weights.map(long), [false, false, false, true]);
        assert_eq!(plan_timed((2, 896, 896), 160, true, |_| false), None);
    }

    #[test]
    fn every_engine_of_a_process_gets_the_first_answer() {
        let ask = |header: &str, answer| once(header, || answer);
        assert_eq!(ask("test card, busy", None), None);
        assert_eq!(ask("test card, busy", Some(true)), None);
        assert_eq!(ask("test card, quiet", Some(true)), Some(true));
        assert_eq!(ask("test card, quiet", Some(false)), Some(true));
    }

    /// The new tiles against the exact product, beside the tiles that ran these
    /// row counts before: both round the input to f16, and nothing else.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_tiles_of_few_rows_are_as_exact_as_the_ones_before() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!("the_tiles_of_few_rows_are_as_exact_as_the_ones_before: skipped, no f16");
            return;
        };
        // The router asks the rule for f16 weights on a discrete GPU, and only there.
        let coop = engine.coop.as_mut().expect("the kernels");
        let few = Some(plan_timed((2, 1092, 1048), coop.target, false, |_| true));
        for (tuned, weight, asks) in [
            (true, WeightKind::F16, true),
            (true, WeightKind::Q8, false),
            (false, WeightKind::F16, false),
        ] {
            coop.tuned = tuned;
            let got = coop.planned_for((2, 1092, 1048), (weight, false), false, |_| true);
            assert_eq!(Some(got) == few, asks, "tuned {tuned}, {weight:?}: {got:?}");
        }
        coop.tuned = true;
        // The tile of 309 rows needs more than software Vulkan allows, and runs there all the same.
        coop.max_bytes = coop.max_bytes.max(48 << 10);
        let rounding = rounding_of(&ctx);
        // Neither K nor N is a whole number of any tile's steps or columns.
        let (k, n) = (1092, 1048);
        let w = UnifiedTensor::from_f32_as_f16(&ctx, &values(k * n, 1), &[k, n]);
        let halves = pollster::block_on(w.to_vec_widened(&ctx)).expect("weights");
        for m in [2, 3, 9, 16, 17, 25, 32, 309] {
            let x = values(m * k, 2 + m as u64);
            let product = |x: &[f32]| -> Vec<f32> {
                let term = |i: usize, r: usize| {
                    f64::from(x[i / n * k + r]) * f64::from(halves[r * n + i % n])
                };
                (0..m * n)
                    .map(|i| (0..k).map(|r| term(i, r)).sum::<f64>() as f32)
                    .collect()
            };
            let rounded: Vec<f32> = x.iter().map(|&v| half(v, rounding) as f32).collect();
            let (exact, of_rounded) = (product(&x), product(&rounded));
            let a = UnifiedTensor::new(&ctx, &x, &[m, k]);
            let dims = (m as u32, k as u32, n as u32);
            let any = |_| true;
            let new = plan_timed(dims, 160, true, any).expect("a tile");
            let before = plan(dims, false, (160, true), any).expect("a tile");
            if [new, before].iter().any(|c| {
                !device_takes(
                    &ctx,
                    c.tile
                        .workgroup_bytes(sb_transposed(WeightKind::F16, false)),
                )
            }) {
                eprintln!(
                    "the_tiles_of_few_rows_are_as_exact_as_the_ones_before: {m} rows left out, the device refuses the kernel"
                );
                continue;
            }
            let [new, before] = [new, before].map(|config| {
                let out = UnifiedTensor::zeros(&ctx, &[m, n]);
                engine
                    .matmul_coop_config_into(
                        &ctx,
                        false,
                        [&a, &w, &out],
                        Some(config),
                        Epilogue::STORE,
                    )
                    .expect("the product");
                let got = pollster::block_on(out.to_vec(&ctx)).expect("product");
                (compare(&got, &of_rounded).0, compare(&got, &exact).0)
            });
            // The tile that ran 309 rows before is off by 0.000072 on software Vulkan.
            let bound = if m == 309 { 2e-4 } else { 2e-5 };
            assert!(new.0 < 2e-5, "{m} rows: off by {}", new.0);
            assert!(before.0 < bound, "{m} rows before: off by {}", before.0);
            assert!(new.1 <= before.1 + 2e-5, "{m} rows: {new:?}, {before:?}");
        }
    }

    /// The timing itself, on small weights.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_timing_has_an_answer_only_where_the_kernel_fits() {
        let ctx = pollster::block_on(WgpuContext::new());
        let mut engine = ComputeEngine::build(&ctx);
        let answer = engine.time_few_and_many(&ctx, 512).expect("the times");
        eprintln!("the first start on 512 x 512: {answer:?}");
        // A device without room for the kernel has no answer.
        engine.small_m_max_threads = 1;
        let none = engine.time_few_and_many(&ctx, 512).expect("no times");
        assert_eq!(none, None);
    }

    /// The kept answer reaches the engine on a card that is asked, and on no other.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_start_takes_the_kept_answer_on_the_cards_that_are_asked() {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::build(&ctx);
        let dir = std::env::temp_dir().join(format!("ferrotensor-settle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the test directory");
        for (name, asked, kept, want) in [
            ("many", true, true, true),
            ("few", true, false, false),
            ("not asked", false, true, false),
        ] {
            let mut profile = ctx.profile().clone();
            profile.times_few_rows = asked;
            let (path, header) = (dir.join(name), header(name));
            keep(&path, &header, None, Some(kept));
            // Without an answer the engine has the opposite, or a no where nothing is asked.
            engine.many_groups.store(asked && !kept, Relaxed);
            engine.settle_many_groups(&ctx, &profile, Some(&path), &header);
            assert_eq!(engine.needs_many_groups(), want, "{name}");
        }
        std::fs::remove_dir_all(&dir).expect("remove the test directory");
    }

    #[test]
    fn an_answer_is_asked_once_and_the_first_one_kept_stays() {
        let dir = std::env::temp_dir().join(format!("ferrotensor-few-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the test directory");
        let (path, now) = (dir.join("coop-check.txt"), header("620.70"));
        let must_not_ask = || panic!("the answer is in the file");
        // No answer: nothing is kept, and the next start asks again.
        assert_eq!(settle(Some(&path), &now, || None), None);
        assert!(!path.exists());
        assert_eq!(settle(Some(&path), &now, || Some(true)), Some(true));
        assert_eq!(settle(Some(&path), &now, must_not_ask), Some(true));
        // It stays beside a verdict, whichever comes first.
        assert_eq!(load(&path, &now), None);
        assert_eq!(keep(&path, &now, Some(&Verdict::Pass), None), Some(true));
        assert_eq!(load(&path, &now), Some(Verdict::Pass));
        let checked = dir.join("checked.txt");
        assert_eq!(keep(&checked, &now, Some(&Verdict::Pass), None), None);
        assert_eq!(settle(Some(&checked), &now, || Some(false)), Some(false));
        assert_eq!(load(&checked, &now), Some(Verdict::Pass));
        assert_eq!(settle(Some(&path), &now, must_not_ask), Some(true));
        // Another process keeps its answer while this one asks: that one counts.
        let new = header("621.10");
        let other = || {
            keep(&path, &new, None, Some(false));
            Some(true)
        };
        assert_eq!(settle(Some(&path), &new, other), Some(false));
        assert_eq!(kept_answer(&path, &new), Some(false));
        // The file of another driver or version is no answer, nor is one cut off.
        assert_eq!(kept_answer(&path, &now), None);
        let whole = std::fs::read_to_string(&path).expect("read");
        for cut in (0..whole.trim_end().len()).step_by(3) {
            write_atomic(&path, &whole[..cut]).expect("write");
            assert_eq!(kept_answer(&path, &new), None, "cut at {cut}");
            assert_eq!(settle(Some(&path), &new, || Some(true)), Some(true));
        }
        // No place to write, or none that can be written: the answer still counts.
        assert_eq!(settle(None, &now, || Some(true)), Some(true));
        let blocked = path.join("coop-check.txt");
        assert_eq!(settle(Some(&blocked), &now, || Some(true)), Some(true));
        std::fs::remove_dir_all(&dir).expect("remove the test directory");
    }
}
