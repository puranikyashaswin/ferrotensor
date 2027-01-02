//! The first-use check of the cooperative-matrix kernels against the scalar
//! ones, and the cache file that keeps its verdict.
//!
//! The kernels run by default on an allowlisted adapter (see
//! [`coop_default_allowed`](crate::adapters::coop_default_allowed)), so a
//! driver that computes them wrongly must not go unseen. The first engine on
//! an adapter, driver and Ferrotensor version runs a coop matmul that takes
//! the one-pass route and one that splits K on tiny shapes, compares each
//! with the scalar kernels, and writes the verdict next to the autotune cache.
//! Unless `FERROTENSOR_FLASH_COOP=0` switches it off, attention follows, forward
//! and backward, with a verdict and a file of its own for each size of a head: a
//! failure keeps the kernels of that size off and no others.
//! A pass is cached only when every available core check ran, so with
//! `FERROTENSOR_FLASH_COOP=0` on a flash-capable adapter a pass is not stored
//! and each start checks again; otherwise a later run reads the stored verdict
//! and runs nothing. A failed verdict is always stored and keeps the kernels
//! off for that adapter, driver and version. `FERROTENSOR_EXPERIMENTAL=1`
//! skips the check.

use super::autotune_cache::{cache_path, write_atomic, Platform};
use super::{adapter_header, CoopConfig, CoopTile};
use crate::adapters::CheckResult;
use crate::engine::flash_coop::FlashCoop;
use crate::engine::{
    AttentionOptions, ComputeEngine, Epilogue, ExpertEncoding, ExpertSlots, MatmulPath, RowPicks,
};
use crate::engine::{PagedRows, PagedSpan, PAGE};
use crate::q4::Q4Group;
use crate::{ReadbackError, UnifiedTensor, WgpuContext};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::PoisonError;

/// File name of the verdict, next to the autotune cache file.
const FILE_NAME: &str = "coop-check.txt";

/// File name of the optional quantized/MoE verdict, next to the autotune cache file.
const QUANT_FILE_NAME: &str = "coop-quant-check.txt";

/// Error the coop attention and its gradients may have, as a part of the largest value of the
/// plain kernels' result. Rounding Q, K, V and P to f16 takes up to 0.002 of it.
const ATTENTION_TOLERANCE: f32 = 1e-2;

/// Relative error the coop matmul may have against the scalar one. The coop
/// kernel rounds `a` to f16 (2^-11 per element), the scalar one does not.
const MATMUL_TOLERANCE: f32 = 2e-2;

/// Absolute error the coop attention may have against the scalar one in probe 4 of the
/// calibration, on inputs in [-1, 1]: Q, K, V and P are rounded to f16. The first-use check has
/// [`ATTENTION_TOLERANCE`].
pub(crate) const FLASH_TOLERANCE: f32 = 3e-2;

/// Absolute error the coop attention over pages may have against the kernel it replaces, on
/// inputs in [-1, 1]. One key too many among 100 moves a value by more.
const PAGED_TOLERANCE: f32 = 1e-3;

/// What the check found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    Pass,
    /// Failed, with the name of the first check that did.
    Fail(String),
}

/// The verdict file's path: beside the autotune cache file.
pub(super) fn check_path(
    get: &dyn Fn(&str) -> Option<String>,
    platform: Platform,
) -> Option<PathBuf> {
    cache_path(get, platform).map(|p| p.with_file_name(FILE_NAME))
}

/// The optional quantized/MoE verdict file's path: beside the autotune cache file.
pub(super) fn quant_check_path(
    get: &dyn Fn(&str) -> Option<String>,
    platform: Platform,
) -> Option<PathBuf> {
    cache_path(get, platform).map(|p| p.with_file_name(QUANT_FILE_NAME))
}

/// The file's text for `verdict` under `header`; the free text of a failure
/// loses its separators.
pub(super) fn render(header: &str, verdict: &Verdict) -> String {
    match verdict {
        Verdict::Pass => format!("{header}\nresult=pass\n"),
        Verdict::Fail(why) => format!(
            "{header}\nresult=fail\t{}\n",
            why.replace(['\t', '\n', '\r'], " ")
        ),
    }
}

/// The verdict in `text` when its first line is `header`; `None` when the
/// file is for another adapter, driver or version, or cannot be read back.
pub(super) fn parse(text: &str, header: &str) -> Option<Verdict> {
    let mut lines = text.lines();
    if lines.next()? != header {
        return None;
    }
    let line = lines.next()?;
    let answer = lines.next().is_none_or(|line| ANSWERS.contains(&line));
    if !answer || lines.next().is_some() {
        return None;
    }
    match line.split_once('\t') {
        None if line == "result=pass" => Some(Verdict::Pass),
        Some(("result=fail", why)) => Some(Verdict::Fail(why.to_owned())),
        _ => None,
    }
}

/// The last line of a file that holds the answer of a first start (see
/// [`first_start`](super::first_start)): yes and no.
const ANSWERS: [&str; 2] = ["workgroups=256", "workgroups=64"];

/// Whether the file at `path` says for `header` that the card needs many
/// workgroups; `None` when it holds no answer.
pub(super) fn kept_answer(path: &Path, header: &str) -> Option<bool> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    let last = lines
        .next()
        .filter(|first| *first == header)
        .and(lines.last())?;
    ANSWERS
        .iter()
        .position(|answer| *answer == last)
        .map(|at| at == 0)
}

/// Adds `verdict` or the answer `many` to what the file at `path` holds for
/// `header`, and returns the answer it holds then: one that is there stays.
pub(super) fn keep(
    path: &Path,
    header: &str,
    verdict: Option<&Verdict>,
    many: Option<bool>,
) -> Option<bool> {
    let many = kept_answer(path, header).or(many);
    let held = load(path, header);
    let mut text = match verdict.or(held.as_ref()) {
        Some(verdict) => render(header, verdict),
        None => format!("{header}\n"),
    };
    if let Some(many) = many {
        text.push_str(ANSWERS[usize::from(!many)]);
        text.push('\n');
    }
    if let Err(e) = write_atomic(path, &text) {
        log::warn!("cannot write {}: {e}", path.display());
    }
    many
}

/// The verdict stored at `path` for `header`; absent, unreadable and
/// mismatched files all give `None`, and an unreadable one is reported.
pub(super) fn load(path: &Path, header: &str) -> Option<Verdict> {
    match std::fs::read_to_string(path) {
        Ok(text) => parse(&text, header),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            log::warn!("coop check file {} cannot be read: {e}", path.display());
            None
        }
    }
}

/// Deterministic values in [-1, 1) from `seed`, so the check needs no RNG.
pub(crate) fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// The largest |got - want|, infinite when the lengths differ or either side
/// holds a non-finite value, and the largest |want|.
pub(crate) fn compare(got: &[f32], want: &[f32]) -> (f32, f32) {
    if got.len() != want.len() {
        return (f32::INFINITY, 0.0);
    }
    let mut err = 0f32;
    let mut peak = 0f32;
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() || !w.is_finite() {
            return (f32::INFINITY, 0.0);
        }
        let diff = (g - w).abs();
        if !diff.is_finite() {
            return (f32::INFINITY, 0.0);
        }
        err = err.max(diff);
        peak = peak.max(w.abs());
    }
    (err, peak)
}

/// A pass, or the first failure of `results`.
fn verdict_of(results: &[CheckResult]) -> Verdict {
    match results.iter().find(|r| !r.passed()) {
        None => Verdict::Pass,
        Some(bad) => Verdict::Fail(format!(
            "{} differs from the scalar kernel by {} (limit {})",
            bad.name, bad.max_abs_err, bad.tolerance
        )),
    }
}

/// A failed check: the error is infinite, so it never passes.
fn failed(name: String) -> CheckResult {
    CheckResult {
        name,
        max_abs_err: f32::INFINITY,
        tolerance: 0.0,
    }
}

impl ComputeEngine {
    /// Runs one coop matmul `m x k x n` (with K split `split` ways when
    /// given, and with the weight stored as `[n, k]` when `transposed_b`)
    /// and the scalar matmul on the same f16 weight; the check of their
    /// difference.
    async fn coop_matmul_check(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (usize, usize, usize),
        (split, transposed_b): (Option<u32>, bool),
        label: &str,
    ) -> Result<CheckResult, ReadbackError> {
        let name = if transposed_b {
            format!("coop matmul {label} {m}x{k} @ ({n}x{k})^T")
        } else {
            format!("coop matmul {label} {m}x{k} @ {k}x{n}")
        };
        let b_shape = if transposed_b { [n, k] } else { [k, n] };
        let a = UnifiedTensor::new(ctx, &values(m * k, 1), &[m, k]);
        let b = UnifiedTensor::from_f32_as_f16(ctx, &values(k * n, 2), &b_shape);
        let (coop, scalar) = (
            UnifiedTensor::empty(ctx, &[m, n]),
            UnifiedTensor::empty(ctx, &[m, n]),
        );
        let tensors = [&a, &b, &coop];
        let ran = match split {
            None => self.matmul_coop_config_into(ctx, transposed_b, tensors, None, Epilogue::STORE),
            Some(split) => {
                // The first tile that fits the device, with K split.
                let mut last = Err("no tile".to_owned());
                for tile in CoopTile::ALL {
                    last = self.matmul_coop_config_into(
                        ctx,
                        transposed_b,
                        tensors,
                        Some(CoopConfig { tile, split }),
                        Epilogue::STORE,
                    );
                    if last.is_ok() {
                        break;
                    }
                }
                last
            }
        };
        let split_ran = match (&ran, split) {
            (Ok(config), Some(_)) => config.split > 1,
            _ => true,
        };
        let scalar_ran = self.matmul_with_path_into(
            ctx,
            transposed_b,
            [&a, &b, &scalar],
            MatmulPath::Previous,
            Epilogue::STORE,
        );
        if ran.is_err() || scalar_ran.is_err() || !split_ran {
            return Ok(failed(name));
        }
        let (err, peak) = compare(&coop.to_vec(ctx).await?, &scalar.to_vec(ctx).await?);
        Ok(CheckResult {
            name,
            max_abs_err: err,
            tolerance: MATMUL_TOLERANCE * peak.max(1e-3),
        })
    }

    /// Runs coop flash attention for heads of `d` values and the plain kernels on the same
    /// inputs as a training step does: forward, then backward, with the rotation in the kernel.
    /// 80 rows end inside a tile of 64 and of 32. The kernels may count no f16 overflow: a count
    /// makes training skip its step and a reply run again on the f32 kernels.
    async fn coop_flash_check(
        &self,
        ctx: &WgpuContext,
        d: u32,
    ) -> Result<CheckResult, ReadbackError> {
        let name = format!("coop flash attention 1x80x2x{d}");
        let Some(flash) = self.coop.as_ref().and_then(|c| c.flash.as_ref()) else {
            return Ok(failed(name));
        };
        let (rows, keys) = ([1, 80, 2, d as usize], [1, 80, 1, d as usize]);
        let input = |seed, shape: [usize; 4]| {
            UnifiedTensor::new(ctx, &values(shape.iter().product(), seed), &shape)
        };
        let (q, k) = (input(3, rows), input(4, keys));
        let (v, grad) = (input(5, keys), input(6, rows));
        let opts = AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        };
        let rope = (10_000.0, 0, None);
        let overflows = self.coop_f16_overflows(ctx).await?;
        let (was_on, before) = (self.flash_coop_active(), self.flash_coop_runs());
        let was_refused = flash.refused(d).swap(false, Relaxed);
        // Safe to toggle on self: every caller outside tests runs the first-use
        // check on a freshly built engine before sharing it.
        let run = |on: bool| {
            self.set_flash_coop_unchecked(on);
            let stats = UnifiedTensor::empty(ctx, &[1, 2, 80, 2]);
            let [out, dq, dk, dv] =
                [rows, rows, keys, keys].map(|shape| UnifiedTensor::empty(ctx, &shape));
            self.flash_attention_v2_rope_with_stats(
                ctx,
                &q,
                &k,
                &v,
                &out,
                Some(&stats),
                &opts,
                rope,
            );
            let grads = [&dq, &dk, &dv];
            self.flash_attention_v2_rope_backward_with_stats(
                ctx, &q, &k, &v, &out, &grad, grads, &stats, &opts, rope,
            );
            [out, dq, dk, dv]
        };
        let (coop, plain) = (run(true), run(false));
        flash.refused(d).store(was_refused, Relaxed);
        self.set_flash_coop_unchecked(was_on && !self.coop_refused());
        if self.flash_coop_runs() != (before.0 + 1, before.1 + 1) {
            return Ok(failed(name));
        }
        let mut worst = 0f32;
        for (coop, plain) in coop.iter().zip(&plain) {
            let (err, peak) = compare(&coop.to_vec(ctx).await?, &plain.to_vec(ctx).await?);
            worst = worst.max(err / peak.max(f32::MIN_POSITIVE));
        }
        let grown = self
            .coop_f16_overflows(ctx)
            .await?
            .saturating_sub(overflows);
        if grown > 0 {
            return Ok(CheckResult {
                name: format!("{name}, f16 overflows on in-range inputs"),
                max_abs_err: grown as f32,
                tolerance: 0.0,
            });
        }
        Ok(CheckResult {
            name,
            max_abs_err: worst,
            tolerance: ATTENTION_TOLERANCE,
        })
    }

    /// Runs the cooperative attention over pages, with heads of `d` values, and the kernel it
    /// replaces on the same inputs: behind a freed page, with a first and a last tile of keys of
    /// which the rows see a part. `None` when it did not run: a driver that refuses this kernel
    /// keeps the others.
    pub(in crate::engine) async fn coop_paged_check(
        &self,
        ctx: &WgpuContext,
        d: usize,
    ) -> Result<Option<CheckResult>, ReadbackError> {
        let span = PagedSpan {
            position: 240,
            rows: 64,
            first_page: 1,
            pages: &[1, 0],
            block: false,
        };
        let shape = [64, 2, d];
        let q = UnifiedTensor::new(ctx, &values(128 * d, 7), &shape);
        let pages = [2, 1, PAGE, d];
        let half = |seed| UnifiedTensor::from_f32_as_f16(ctx, &values(2 * PAGE * d, seed), &pages);
        let (k, v) = (half(8), half(9));
        let rows = PagedRows::new(ctx, &[span], Some(100), (2, d));
        let (was_on, before) = (self.flash_coop_active(), self.coop_dispatches());
        let run = |on: bool| {
            self.set_flash_coop_unchecked(on);
            let out = UnifiedTensor::zeros(ctx, &shape);
            let rows = rows.as_ref().ok()?;
            let done = self.paged_attention(ctx, rows, &q, (&k, &v, 1), &out);
            done.ok().map(|()| out)
        };
        let both = run(true).zip(run(false));
        self.set_flash_coop_unchecked(was_on && !self.coop_refused());
        let Some((coop, plain)) = both.filter(|_| self.coop_dispatches() > before) else {
            return Ok(None);
        };
        let (err, _) = compare(&coop.to_vec(ctx).await?, &plain.to_vec(ctx).await?);
        Ok(Some(CheckResult {
            name: format!("coop attention over pages 64x2x{d}"),
            max_abs_err: err,
            tolerance: PAGED_TOLERANCE,
        }))
    }

    /// Runs a coop matmul against a 4-bit or 8-bit weight and compares it
    /// with the scalar kernel on the same quantized tensor.
    async fn coop_quant_matmul_check(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (usize, usize, usize),
        b: &UnifiedTensor,
        label: &str,
    ) -> Result<CheckResult, ReadbackError> {
        let name = format!("coop matmul {label} {m}x{k} @ {k}x{n}");
        let a = UnifiedTensor::new(ctx, &values(m * k, 11), &[m, k]);
        let (coop, scalar) = (
            UnifiedTensor::empty(ctx, &[m, n]),
            UnifiedTensor::empty(ctx, &[m, n]),
        );
        let ran = self.matmul_coop_config_into(ctx, false, [&a, b, &coop], None, Epilogue::STORE);
        let scalar_ran = self.matmul_with_path_into(
            ctx,
            false,
            [&a, b, &scalar],
            MatmulPath::Previous,
            Epilogue::STORE,
        );
        if ran.is_err() || scalar_ran.is_err() {
            return Ok(failed(name));
        }
        let (err, peak) = compare(&coop.to_vec(ctx).await?, &scalar.to_vec(ctx).await?);
        Ok(CheckResult {
            name,
            max_abs_err: err,
            tolerance: MATMUL_TOLERANCE * peak.max(1e-3),
        })
    }

    /// Runs the 16x16 cooperative-matrix 4-bit MoE expert rows kernels across a
    /// full and partial tile (`[17, 3]` rows over 2 experts) and compares with
    /// the scalar 4-bit MoE rows kernels.
    async fn coop_moe_q4_check(&self, ctx: &WgpuContext) -> Result<CheckResult, ReadbackError> {
        let (rows, hidden, inter, experts) = (20usize, 128usize, 64usize, 2usize);
        let name = format!("coop moe q4 rows {rows}x{hidden}x{inter}");
        let Ok(group) = Q4Group::new(32) else {
            return Ok(failed(name));
        };
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let Ok(slots) = ExpertSlots::with_encoding(ctx, experts, hidden, inter, enc) else {
            return Ok(failed(name));
        };
        let sec_bytes = ExpertEncoding::q4_section_bytes(hidden, inter, group.size());
        for e in 0..experts {
            let mut buf = vec![0u8; 3 * sec_bytes];
            let scale = |v: Vec<f32>| v.into_iter().map(|x| x * 0.08).collect::<Vec<f32>>();
            let seed = 30 + e as u64 * 10;
            let Ok(g) = crate::q4::quantize_rows(
                &scale(values(inter * hidden, seed)),
                inter,
                hidden,
                group,
            ) else {
                return Ok(failed(name));
            };
            let Ok(u) = crate::q4::quantize_rows(
                &scale(values(inter * hidden, seed + 1)),
                inter,
                hidden,
                group,
            ) else {
                return Ok(failed(name));
            };
            let Ok(d) = crate::q4::quantize_rows(
                &scale(values(hidden * inter, seed + 2)),
                hidden,
                inter,
                group,
            ) else {
                return Ok(failed(name));
            };
            for (idx, words) in [&g, &u, &d].iter().enumerate() {
                let bytes: &[u8] = bytemuck::cast_slice(words);
                buf[idx * sec_bytes..idx * sec_bytes + bytes.len()].copy_from_slice(bytes);
            }
            if slots.write_slot_bytes(ctx, e, &buf).is_err() {
                return Ok(failed(name));
            }
        }
        let x_vals: Vec<f32> = values(rows * hidden, 51)
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let mut logits_vals = vec![-6.0f32; rows * experts];
        for r in 0..rows {
            let e = usize::from(r >= 17);
            logits_vals[r * experts + e] = 4.0;
        }
        let x = UnifiedTensor::new(ctx, &x_vals, &[rows, hidden]);
        let logits = UnifiedTensor::new(ctx, &logits_vals, &[rows, experts]);
        let (coop_out, scalar_out) = (
            UnifiedTensor::zeros(ctx, &[rows, hidden]),
            UnifiedTensor::zeros(ctx, &[rows, hidden]),
        );
        let picks = RowPicks {
            experts,
            top_k: 1,
            shared: false,
        };
        let mut coop_ran = Err("coop moe rows kernels unavailable".to_owned());
        if self.moe_coop_rows_kernels_unchecked(ctx).is_some() {
            coop_ran = self.moe_routed_rows_with_coop_mode(
                ctx,
                &slots,
                picks,
                (true, false, Some(true)),
                (&logits, &x),
                &coop_out,
            );
        }
        let scalar_ran = self.moe_routed_rows_with_coop_mode(
            ctx,
            &slots,
            picks,
            (true, false, Some(false)),
            (&logits, &x),
            &scalar_out,
        );
        if coop_ran.is_err() || scalar_ran.is_err() {
            return Ok(failed(name));
        }
        let (err, peak) = compare(&coop_out.to_vec(ctx).await?, &scalar_out.to_vec(ctx).await?);
        Ok(CheckResult {
            name,
            max_abs_err: err,
            tolerance: MATMUL_TOLERANCE * peak.max(1e-3),
        })
    }

    /// Whether cooperative flash attention should be tested in self-check:
    /// skip when switched off (e.g. `FERROTENSOR_FLASH_COOP=0`), while still
    /// running it if it was switched on by policy and then disabled by a core
    /// self-check refusal so `info --check` cannot hide a failing flash kernel.
    pub(super) fn should_check_flash_coop(&self) -> bool {
        self.flash_coop_available()
            && (self.flash_coop_active()
                || (self.coop_refused() && self.flash_coop_configured_enabled()))
    }

    /// The head sizes whose attention kernels [`coop_flash_check`](Self::coop_flash_check) runs.
    fn flash_heads_to_check(&self) -> Vec<u32> {
        let flash = self.coop.as_ref().and_then(|c| c.flash.as_ref());
        flash
            .filter(|_| self.should_check_flash_coop())
            .map(FlashCoop::head_sizes)
            .unwrap_or_default()
    }

    /// Core f16 cooperative-matrix checks (f16 routed matmul, split-K matmul,
    /// attention over pages when switched on, and zero f16 overflow on in-range inputs).
    async fn coop_core_check(&self, ctx: &WgpuContext) -> Result<Vec<CheckResult>, ReadbackError> {
        let before = self.coop_f16_overflows(ctx).await?;
        let mut results = vec![
            self.coop_matmul_check(ctx, (64, 128, 96), (None, false), "routed")
                .await?,
            self.coop_matmul_check(ctx, (64, 128, 96), (None, true), "routed")
                .await?,
            self.coop_matmul_check(ctx, (32, 1024, 64), (Some(4), false), "split-K")
                .await?,
        ];
        // Skip when switched off (e.g. FERROTENSOR_FLASH_COOP=0).
        if self.should_check_flash_coop() && ctx.profile().attends_long_spans_on_matrices() {
            for d in [64, 128] {
                results.extend(self.coop_paged_check(ctx, d).await?);
            }
        }
        let grown = self.coop_f16_overflows(ctx).await?.saturating_sub(before);
        results.push(CheckResult {
            name: "coop f16 overflows on in-range inputs".into(),
            max_abs_err: grown as f32,
            tolerance: 0.0,
        });
        Ok(results)
    }

    /// Optional quantized/MoE cooperative-matrix checks (4-bit and 8-bit
    /// matmuls, plus 16x16 4-bit MoE expert rows). Failures here disable only
    /// quantized cooperative routing and never turn off core f16 kernels.
    async fn coop_optional_check(
        &self,
        ctx: &WgpuContext,
    ) -> Result<Vec<CheckResult>, ReadbackError> {
        let before = self.coop_f16_overflows(ctx).await?;
        let mut results = Vec::new();
        if let Ok(group) = Q4Group::new(32) {
            if let Ok(b_q4) =
                UnifiedTensor::from_f32_as_q4(ctx, &values(128 * 96, 6), &[128, 96], group)
            {
                results.push(
                    self.coop_quant_matmul_check(ctx, (64, 128, 96), &b_q4, "q4")
                        .await?,
                );
            } else {
                results.push(failed("coop matmul q4 64x128 @ 128x96".into()));
            }
        }
        if let Ok(b_q8) = UnifiedTensor::from_f32_as_q8(ctx, &values(128 * 96, 7), &[128, 96]) {
            results.push(
                self.coop_quant_matmul_check(ctx, (64, 128, 96), &b_q8, "q8")
                    .await?,
            );
        } else {
            results.push(failed("coop matmul q8 64x128 @ 128x96".into()));
        }
        if self.moe_coop_rows_supported() {
            results.push(self.coop_moe_q4_check(ctx).await?);
        }
        let grown = self.coop_f16_overflows(ctx).await?.saturating_sub(before);
        if grown > 0 {
            results.push(CheckResult {
                name: "coop quant/moe f16 overflows on in-range inputs".into(),
                max_abs_err: grown as f32,
                tolerance: 0.0,
            });
        }
        Ok(results)
    }

    /// Checks the active cooperative-matrix kernels against the scalar ones: f16
    /// matmuls on the one-pass route (`a @ b` and `a @ b^T`), one with K split,
    /// flash attention for each size of a head (when switched on), plus 4-bit, 8-bit,
    /// and 16x16 4-bit MoE expert rows when quantized cooperative routing is
    /// switched on (including after a first-use check refused it so `info
    /// --check` never hides a failing quantized kernel), and verifies none
    /// counted an f16 overflow. Empty on a device without the kernels.
    ///
    /// # Errors
    ///
    /// [`ReadbackError`] when a result cannot be read back from the GPU.
    pub async fn coop_check(&self, ctx: &WgpuContext) -> Result<Vec<CheckResult>, ReadbackError> {
        if !self.coop_matmul_available() {
            return Ok(Vec::new());
        }
        let mut results = self.coop_core_check(ctx).await?;
        for d in self.flash_heads_to_check() {
            results.push(self.coop_flash_check(ctx, d).await?);
        }
        if self.coop_quant_active() || self.coop_quant_refused() {
            results.extend(self.coop_optional_check(ctx).await?);
        }
        Ok(results)
    }

    /// Applies an optional quantized/MoE self-check verdict: disables only
    /// quantized coop routing on failure, leaving core f16 matmul/attention
    /// active and leaving the cached core driver verdict untouched. One switch
    /// covers 4-bit, 8-bit, and 4-bit MoE because all three share the same
    /// f16-staged quantized cooperative path.
    fn apply_optional_verdict(&self, verdict: &Verdict) {
        if let Verdict::Fail(why) = verdict {
            log::warn!(
                "optional quantized/MoE cooperative kernels failed self-check ({why}); \
                 keeping core f16 cooperative kernels on and disabling quantized/MoE cooperative routing."
            );
            if let Some(coop) = self.coop.as_ref() {
                coop.quant_refused.store(true, Relaxed);
                coop.quant.store(false, Relaxed);
            }
        }
    }

    /// Lazy first-use check for quantized/MoE cooperative kernels. Runs at most
    /// once per engine and ONLY when quantized cooperative routing is enabled,
    /// caching its verdict in `coop-quant-check.txt` beside `coop-check.txt`.
    pub(in crate::engine) fn coop_quant_first_use_check(&self, ctx: &WgpuContext) {
        let path = quant_check_path(&|name| std::env::var(name).ok(), Platform::current());
        self.coop_quant_first_use_check_with_path(ctx, path.as_deref());
    }

    fn coop_quant_first_use_check_with_path(&self, ctx: &WgpuContext, path: Option<&Path>) {
        let Some(coop) = self.coop.as_ref().filter(|c| !c.forced) else {
            return;
        };
        if coop.quant_checked.load(Acquire) {
            return;
        }
        let _guard = coop
            .quant_check_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if coop.quant_checked.load(Relaxed) {
            return;
        }
        let header = adapter_header(ctx);
        let cached = path.and_then(|p| load(p, &header));
        let verdict = match cached {
            Some(verdict) => verdict,
            None => {
                let verdict = match pollster::block_on(self.coop_optional_check(ctx)) {
                    Ok(results) => verdict_of(&results),
                    Err(e) => {
                        log::warn!(
                            "optional quantized/MoE cooperative self-check readback failed: {e}; \
                             keeping core f16 cooperative kernels on and disabling quantized cooperative routing."
                        );
                        coop.quant_refused.store(true, Relaxed);
                        coop.quant.store(false, Relaxed);
                        coop.quant_checked.store(true, Release);
                        return;
                    }
                };
                if let Some(path) = path {
                    if let Err(e) = write_atomic(path, &render(&header, &verdict)) {
                        log::warn!("cannot write {}: {e}", path.display());
                    }
                }
                verdict
            }
        };
        self.apply_optional_verdict(&verdict);
        coop.quant_checked.store(true, Release);
    }

    /// The first-use check of an engine whose policy is the default: read the
    /// verdict for this adapter, driver and version, or run the check and
    /// store it, and on a failure keep the cooperative kernels off with one
    /// warning. `FERROTENSOR_EXPERIMENTAL=1` forces them without a check. Then
    /// the [question of a first start](super::first_start).
    pub(crate) fn coop_first_use_check(&self, ctx: &WgpuContext) {
        let core_path = check_path(&|name| std::env::var(name).ok(), Platform::current());
        let quant_path = quant_check_path(&|name| std::env::var(name).ok(), Platform::current());
        self.coop_first_use_check_with_paths(ctx, core_path.as_deref(), quant_path.as_deref());
        let header = adapter_header(ctx);
        self.settle_many_groups(ctx, ctx.profile(), core_path.as_deref(), &header);
    }

    fn coop_first_use_check_with_paths(
        &self,
        ctx: &WgpuContext,
        core_path: Option<&Path>,
        quant_path: Option<&Path>,
    ) {
        let Some(coop) = self.coop.as_ref().filter(|c| !c.forced) else {
            return;
        };
        let header = adapter_header(ctx);
        let cached = core_path.and_then(|p| load(p, &header));
        let attention_path = |d| {
            let name = format!("coop-attention-{d}-check.txt");
            core_path.map(|p| p.with_file_name(name))
        };
        // Who deletes the file of the core verdict wants everything checked again.
        let kept = |d| {
            let path = attention_path(d).filter(|_| cached.is_some())?;
            load(&path, &header)
        };
        let attention = self.flash_heads_to_check().into_iter();
        let attention: Vec<(u32, Option<Verdict>)> = attention.map(|d| (d, kept(d))).collect();
        let verdict = match cached {
            Some(verdict) => verdict,
            None => {
                let checked_all_core =
                    !self.flash_coop_available() || self.should_check_flash_coop();
                let verdict = match pollster::block_on(self.coop_core_check(ctx)) {
                    Ok(results) => verdict_of(&results),
                    Err(e) => {
                        // A readback error says nothing about the kernels, so
                        // nothing is stored; they stay off for this process.
                        log::warn!(
                            "the cooperative-matrix self-check could not read its results: {e}; \
                             using the scalar kernels (set FERROTENSOR_EXPERIMENTAL=0 to silence this)"
                        );
                        coop.refused.store(true, Relaxed);
                        self.disable_coop();
                        return;
                    }
                };
                if matches!(verdict, Verdict::Fail(_)) || checked_all_core {
                    if let Some(path) = core_path {
                        keep(path, &header, Some(&verdict), None);
                    }
                }
                verdict
            }
        };
        if let Verdict::Fail(why) = verdict {
            log::warn!(
                "the cooperative-matrix kernels failed their self-check on this adapter and \
                 driver ({why}); using the scalar kernels. Set FERROTENSOR_EXPERIMENTAL=1 to \
                 force them, or FERROTENSOR_EXPERIMENTAL=0 to silence this."
            );
            coop.refused.store(true, Relaxed);
            self.disable_coop();
            return;
        }
        for (d, kept) in attention {
            let verdict = kept.unwrap_or_else(|| {
                match pollster::block_on(self.coop_flash_check(ctx, d)) {
                    Ok(result) => {
                        let verdict = verdict_of(&[result]);
                        if let Some(path) = attention_path(d) {
                            keep(&path, &header, Some(&verdict), None);
                        }
                        verdict
                    }
                    // This says nothing about the kernels, so nothing is stored.
                    Err(e) => Verdict::Fail(format!("its results cannot be read: {e}")),
                }
            });
            if let (Verdict::Fail(why), Some(flash)) = (verdict, &coop.flash) {
                log::warn!(
                    "the cooperative-matrix attention for heads of {d} values failed its \
                     self-check on this adapter and driver ({why}); using the plain attention \
                     for them."
                );
                flash.refused(d).store(true, Relaxed);
            }
        }
        // Only run the optional Q4/Q8/MoE self-check at startup when quantized
        // routing is already enabled (e.g. FERROTENSOR_COOP_QUANT=1). Otherwise
        // it runs lazily on first quantized cooperative dispatch.
        if self.coop_quant_active() {
            self.coop_quant_first_use_check_with_path(ctx, quant_path);
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::super::{autotune_cache::header_text, Coop, Frag};
    use super::*;

    fn header() -> String {
        header_text(
            ("NVIDIA A10G", 0x10de, 0x2237),
            ("NVIDIA", "535.104.05"),
            "Vulkan",
        )
    }

    #[test]
    fn the_file_sits_beside_the_autotune_cache() {
        let env = |name: &str| match name {
            "FERROTENSOR_AUTOTUNE_CACHE" => Some("/tmp/x/autotune.txt".to_owned()),
            _ => None,
        };
        assert_eq!(
            check_path(&env, Platform::Other),
            Some(PathBuf::from("/tmp/x/coop-check.txt"))
        );
        assert_eq!(
            quant_check_path(&env, Platform::Other),
            Some(PathBuf::from("/tmp/x/coop-quant-check.txt"))
        );
        let home = |name: &str| (name == "HOME").then(|| "/home/u".to_owned());
        assert_eq!(
            check_path(&home, Platform::Other),
            Some(PathBuf::from("/home/u/.cache/ferrotensor/coop-check.txt"))
        );
        assert_eq!(
            quant_check_path(&home, Platform::Other),
            Some(PathBuf::from(
                "/home/u/.cache/ferrotensor/coop-quant-check.txt"
            ))
        );
    }

    #[test]
    fn a_verdict_round_trips_and_another_driver_discards_it() {
        for verdict in [
            Verdict::Pass,
            Verdict::Fail("coop matmul routed 64x128 differs".into()),
        ] {
            let text = render(&header(), &verdict);
            assert_eq!(parse(&text, &header()), Some(verdict));
            let other = header_text(
                ("NVIDIA A10G", 0x10de, 0x2237),
                ("NVIDIA", "550.54.14"),
                "Vulkan",
            );
            assert_eq!(parse(&text, &other), None);
        }
    }

    #[test]
    fn a_failure_text_cannot_split_the_file() {
        let text = render(&header(), &Verdict::Fail("a\tb\nc".into()));
        assert_eq!(text.lines().count(), 2);
        assert_eq!(parse(&text, &header()), Some(Verdict::Fail("a b c".into())));
    }

    #[test]
    fn a_damaged_file_is_not_a_verdict() {
        let h = header();
        for text in [
            String::new(),
            format!("{h}\n"),
            format!("{h}\nresult=maybe\n"),
            format!("{h}\nresult=pass\nresult=pass\n"),
            format!("{h}\nresult=pass\textra\n"),
        ] {
            assert_eq!(parse(&text, &h), None, "{text:?}");
        }
    }

    #[test]
    fn the_comparison_fails_on_nan_and_length() {
        assert_eq!(compare(&[1.0, 2.0], &[1.5, 2.0]), (0.5, 2.0));
        assert!(compare(&[1.0, f32::NAN], &[1.0, 2.0]).0.is_infinite());
        for (got, want) in [
            ([1.0, 2.0], [1.0, f32::NAN]),
            ([1.0, f32::INFINITY], [1.0, 2.0]),
            ([1.0, 2.0], [1.0, f32::INFINITY]),
            ([1.0, f32::NEG_INFINITY], [1.0, f32::NEG_INFINITY]),
        ] {
            let (err, peak) = compare(&got, &want);
            assert!(
                err.is_infinite(),
                "expected inf error for {got:?} vs {want:?}, got {err}"
            );
            let check = CheckResult {
                name: "non-finite check".into(),
                max_abs_err: err,
                tolerance: MATMUL_TOLERANCE * peak.max(1e-3),
            };
            assert!(
                !check.passed(),
                "non-finite comparison must fail: {check:?}"
            );
        }
        assert!(compare(&[1.0], &[1.0, 2.0]).0.is_infinite());
    }

    #[test]
    fn a_stored_verdict_is_read_from_disk() {
        let dir =
            std::env::temp_dir().join(format!("ferrotensor-coopcheck-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the test directory");
        let path = dir.join(FILE_NAME);
        assert_eq!(load(&path, &header()), None);
        write_atomic(&path, &render(&header(), &Verdict::Fail("x".into()))).expect("write");
        assert_eq!(load(&path, &header()), Some(Verdict::Fail("x".into())));
        std::fs::remove_dir_all(&dir).expect("remove the test directory");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_check_exercises_f16_q4_q8_and_moe_expert_products() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!(
                "coop_check_exercises_f16_q4_q8_and_moe_expert_products: skipped (adapter {} lacks 16x16 coop or shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        // With quantized cooperative routing off (the default), coop_check runs
        // only the core f16 checks and skips the switched-off quantized/MoE checks.
        let core_only = pollster::block_on(engine.coop_check(&ctx)).expect("coop_check core");
        for needle in ["coop matmul routed", "coop matmul split-K"] {
            assert!(
                core_only.iter().any(|r| r.name.contains(needle)),
                "missing {needle} in {core_only:?}"
            );
        }
        assert!(
            !core_only
                .iter()
                .any(|r| r.name.contains("q4") || r.name.contains("q8") || r.name.contains("moe")),
            "switched-off quantized/MoE checks must not run in coop_check: {core_only:?}"
        );
        for r in &core_only {
            assert!(r.passed(), "core self-check failed: {r:?}");
        }

        // With quantized cooperative routing switched on, coop_check covers
        // core f16 plus Q4, Q8, and 4-bit MoE rows.
        engine.enable_inference_coop_quant();
        assert!(engine.coop_matmul_active());
        assert!(engine.coop_quant_active());
        let results = pollster::block_on(engine.coop_check(&ctx)).expect("coop_check all");
        for needle in [
            "coop matmul routed",
            "coop matmul split-K",
            "coop matmul q4",
            "coop matmul q8",
            "coop moe q4 rows",
        ] {
            assert!(
                results.iter().any(|r| r.name.contains(needle)),
                "missing {needle} in {results:?}"
            );
        }
        for r in &results {
            assert!(r.passed(), "self-check failed: {r:?}");
        }

        // An optional Q4/Q8/MoE self-check failure must disable ONLY
        // quantized coop routing and leave core f16 matmul/attention active.
        engine.apply_optional_verdict(&Verdict::Fail("coop moe q4 rows simulated failure".into()));
        assert!(
            engine.coop_matmul_active(),
            "optional failure must not disable core f16 coop"
        );
        assert!(
            !engine.coop_refused(),
            "optional failure must not mark core coop refused"
        );
        assert!(
            !engine.coop_quant_active(),
            "optional failure must disable quant coop"
        );
        engine.enable_inference_coop_quant();
        assert!(
            !engine.coop_quant_active(),
            "refused optional quant coop must stay off"
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_check_runs_quant_checks_after_first_use_sets_quant_refused() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!(
                "coop_check_runs_quant_checks_after_first_use_sets_quant_refused: skipped (adapter {} lacks 16x16 coop or shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        // Simulate FERROTENSOR_COOP_QUANT=1 on a fresh default-policy engine:
        // info --check (adapters::self_check_engine) calls coop_first_use_check
        // first, which sets quant_refused=true and quant=false on failure, and
        // then calls coop_check.
        if let Some(coop) = engine.coop.as_mut() {
            coop.forced = false;
            coop.quant.store(true, Relaxed);
            coop.quant_refused.store(false, Relaxed);
            coop.quant_checked.store(false, Relaxed);
        }
        let dir = std::env::temp_dir().join(format!(
            "ferrotensor-coopcheck-order-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let core_path = dir.join(FILE_NAME);
        let quant_path = dir.join(QUANT_FILE_NAME);
        let h = adapter_header(&ctx);
        write_atomic(&core_path, &render(&h, &Verdict::Pass)).expect("write core pass");
        write_atomic(
            &quant_path,
            &render(
                &h,
                &Verdict::Fail("coop moe q4 rows simulated failure".into()),
            ),
        )
        .expect("write quant fail");

        // Exact order of `info --check`: first-use check runs first, refusing
        // quantized routing and switching coop.quant off.
        engine.coop_first_use_check_with_paths(&ctx, Some(&core_path), Some(&quant_path));
        std::fs::remove_dir_all(&dir).expect("remove temp dir");
        assert!(engine.coop_matmul_active());
        assert!(
            engine.coop_quant_refused(),
            "first-use check must set quant_refused"
        );
        assert!(
            !engine.coop_quant_active(),
            "first-use check must switch quant off on refusal"
        );

        // Immediately calling coop_check must still run 4-bit, 8-bit, and MoE
        // checks rather than skipping them and reporting only core "ok".
        let results = pollster::block_on(engine.coop_check(&ctx)).expect("coop_check");
        for needle in ["coop matmul q4", "coop matmul q8", "coop moe q4 rows"] {
            assert!(
                results.iter().any(|r| r.name.contains(needle)),
                "coop_check skipped {needle} after first-use set quant_refused: {results:?}"
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_check_skips_flash_attention_when_flash_coop_is_switched_off() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!(
                "coop_check_skips_flash_attention_when_flash_coop_is_switched_off: skipped (adapter {} lacks 16x16 coop or shader_f16)",
                ctx.adapter_info()
            );
            return;
        };

        // On hardware that natively supports cooperative flash attention, verify
        // coop_check includes it when switched on and omits it when switched off.
        if engine.flash_coop_available() {
            engine.set_flash_coop(true);
            let with_flash = pollster::block_on(engine.coop_check(&ctx)).expect("with flash");
            assert!(
                with_flash
                    .iter()
                    .any(|r| r.name.contains("coop flash attention")),
                "expected flash attention check when switched on: {with_flash:?}"
            );
            engine.set_flash_coop(false);
            let without_flash = pollster::block_on(engine.coop_check(&ctx)).expect("without flash");
            assert!(
                !without_flash
                    .iter()
                    .any(|r| r.name.contains("coop flash attention")),
                "switched-off flash attention must not run in coop_check: {without_flash:?}"
            );
        } else {
            eprintln!(
                "coop_check_skips_flash_attention_when_flash_coop_is_switched_off: skipped native flash-on branch (adapter {} lacks native cooperative flash attention)",
                ctx.adapter_info()
            );
        }

        // Explicitly construct FlashCoop with FERROTENSOR_FLASH_COOP=0 policy:
        // flash_coop_available() is true, yet coop_check must omit flash
        // attention (even if core coop was refused).
        if let Some(coop) = engine.coop.as_mut() {
            coop.flash = Some(crate::engine::flash_coop::FlashCoop::new_with_env(
                Some("0"),
                None,
                super::super::Frag::Sixteen,
                None,
            ));
        }
        assert!(engine.flash_coop_available());
        assert!(!engine.flash_coop_active());
        assert!(!engine.should_check_flash_coop());
        let off_results =
            pollster::block_on(engine.coop_check(&ctx)).expect("coop_check flash off");
        assert!(
            !off_results
                .iter()
                .any(|r| r.name.contains("coop flash attention")),
            "FERROTENSOR_FLASH_COOP=0 must prevent coop_flash_check: {off_results:?}"
        );
        // Even if core refusal happens, FERROTENSOR_FLASH_COOP=0 keeps flash unchecked.
        if let Some(coop) = engine.coop.as_ref() {
            coop.refused.store(true, Relaxed);
        }
        assert!(!engine.should_check_flash_coop());
        let refused_off =
            pollster::block_on(engine.coop_check(&ctx)).expect("coop_check refused + flash off");
        assert!(
            !refused_off
                .iter()
                .any(|r| r.name.contains("coop flash attention")),
            "FERROTENSOR_FLASH_COOP=0 must stay unchecked after refusal: {refused_off:?}"
        );

        // Conversely, when FERROTENSOR_FLASH_COOP is unset (enabled by policy)
        // and core refusal disables flash, should_check_flash_coop remains true
        // so info --check still reports a failing flash kernel.
        if let Some(coop) = engine.coop.as_mut() {
            coop.flash = Some(crate::engine::flash_coop::FlashCoop::new_with_env(
                None,
                None,
                super::super::Frag::Sixteen,
                None,
            ));
            coop.refused.store(true, Relaxed);
        }
        engine.set_flash_coop(false);
        assert!(!engine.flash_coop_active());
        assert!(engine.should_check_flash_coop());
        assert_eq!(engine.flash_heads_to_check(), [64, 128]);
    }

    /// One wrong factor in the gradients of one head size: the check finds it although a file of
    /// an older build says that all is well, keeps the other size on, and remembers it.
    #[test]
    #[ignore = "needs a GPU"]
    fn wrong_attention_of_one_head_size_leaves_the_other_and_the_matmuls_on() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!(
                "wrong_attention_of_one_head_size_leaves_the_other_and_the_matmuls_on: skipped (adapter {} has 8x8 matrices or no shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        if engine.flash_coop_available() {
            eprintln!("wrong_attention_of_one_head_size_leaves_the_other_and_the_matmuls_on: skipped, the wrong kernel is made for software");
            return;
        }
        let h = adapter_header(&ctx);
        for (wrong, right) in [(128, 64), (64, 128)] {
            let dir = std::env::temp_dir().join(format!(
                "ferrotensor-attention-check-{wrong}-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let core_path = dir.join(FILE_NAME);
            write_atomic(&core_path, &render(&h, &Verdict::Pass)).expect("write core pass");
            let spoilt = |(_, d): (u32, u32), text: String| {
                let line = "fc_dk[out_off + c] = g.x;";
                assert!(text.contains(line));
                if d == wrong {
                    text.replace(line, "fc_dk[out_off + c] = g.x * 1.1;")
                } else {
                    text
                }
            };
            let sound = |_, text: String| text;
            let kernels: [&dyn Fn((u32, u32), String) -> String; 2] = [&spoilt, &sound];
            for kernels in kernels {
                let coop = engine.coop.as_mut().expect("emulated");
                coop.forced = false;
                coop.flash = Some(FlashCoop::emulating(&ctx, kernels));
                engine.coop_first_use_check_with_paths(&ctx, Some(&core_path), None);
                let flash = engine.coop.as_ref().and_then(|c| c.flash.as_ref());
                let flash = flash.expect("emulated");
                assert!(flash.refused(wrong).load(Relaxed), "{wrong}");
                assert!(!flash.refused(right).load(Relaxed), "{wrong}");
                assert!(engine.coop_matmul_active() && engine.flash_coop_active());
            }
            // The last kernels were right, and only the file spoke against them. `info --check`
            // runs them all the same, and without the file of the core verdict so does a start.
            let result = pollster::block_on(engine.coop_flash_check(&ctx, wrong)).expect("check");
            assert!(result.passed(), "{result:?}");
            std::fs::remove_file(&core_path).expect("remove core verdict");
            let coop = engine.coop.as_mut().expect("emulated");
            coop.flash = Some(FlashCoop::emulating(&ctx, &sound));
            engine.coop_first_use_check_with_paths(&ctx, Some(&core_path), None);
            let flash = engine.coop.as_ref().and_then(|c| c.flash.as_ref());
            assert!(!flash.expect("emulated").refused(wrong).load(Relaxed));
            std::fs::remove_dir_all(&dir).expect("remove temp dir");
        }
    }

    /// The results are right and the counter still grows.
    #[test]
    #[ignore = "needs a GPU"]
    fn attention_that_counts_overflows_on_inputs_in_range_fails_its_check() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = ComputeEngine::new_coop_sixteen_or_emulated(&ctx) else {
            eprintln!(
                "attention_that_counts_overflows_on_inputs_in_range_fails_its_check: skipped (adapter {} has 8x8 matrices or no shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        if engine.flash_coop_available() {
            eprintln!("attention_that_counts_overflows_on_inputs_in_range_fails_its_check: skipped, the wrong kernel is made for software");
            return;
        }
        let counting = |_, text: String| {
            let line = "    if (overflow) {\n        atomicAdd(&fc_overflows[0], 1u);\n";
            assert!(text.contains(line));
            text.replace(
                line,
                &format!("    atomicAdd(&fc_overflows[0], 1u);\n{line}"),
            )
        };
        let flash = FlashCoop::emulating(&ctx, &counting);
        engine.coop.as_mut().expect("emulated").flash = Some(flash);
        for d in [64, 128] {
            let result = pollster::block_on(engine.coop_flash_check(&ctx, d)).expect("check");
            assert!(!result.passed(), "{result:?}");
            assert!(result.name.contains("overflows"), "{result:?}");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn attention_is_held_against_the_workgroup_memory_of_the_device() {
        let ctx = pollster::block_on(WgpuContext::new());
        let coop = Coop::with(&ctx, 160, Frag::Sixteen, false, None);
        let limit = ctx.device.limits().max_compute_workgroup_storage_size;
        assert_eq!(coop.flash.expect("attention kernels").room, limit);
    }
}
