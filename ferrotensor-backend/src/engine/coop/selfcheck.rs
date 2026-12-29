//! The first-use check of the cooperative-matrix kernels against the scalar
//! ones, and the cache file that keeps its verdict.
//!
//! The kernels run by default on an allowlisted adapter (see
//! [`coop_default_allowed`](crate::adapters::coop_default_allowed)), so a
//! driver that computes them wrongly must not go unseen. The first engine on
//! an adapter, driver and Ferrotensor version runs a coop matmul that takes
//! the one-pass route, one that splits K and a coop flash forward pass on tiny
//! shapes, compares each with the scalar kernels, and writes the verdict next
//! to the autotune cache. A later run reads the verdict and runs nothing. A
//! failed verdict keeps the kernels off for that adapter, driver and version.
//! `FERROTENSOR_EXPERIMENTAL=1` skips the check.

use super::autotune_cache::{cache_path, write_atomic, Platform};
use super::{adapter_header, CoopConfig, CoopTile};
use crate::adapters::CheckResult;
use crate::engine::{ComputeEngine, Epilogue, ExpertEncoding, ExpertSlots, MatmulPath, RowPicks};
use crate::q4::Q4Group;
use crate::{ReadbackError, UnifiedTensor, WgpuContext};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;

/// File name of the verdict, next to the autotune cache file.
const FILE_NAME: &str = "coop-check.txt";

/// Relative error the coop matmul may have against the scalar one. The coop
/// kernel rounds `a` to f16 (2^-11 per element), the scalar one does not.
const MATMUL_TOLERANCE: f32 = 2e-2;

/// Absolute error the coop attention may have against the scalar one on
/// inputs in [-1, 1]: Q, K, V and P are rounded to f16.
pub(crate) const FLASH_TOLERANCE: f32 = 3e-2;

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
    if lines.next().is_some() {
        return None;
    }
    match line.split_once('\t') {
        None if line == "result=pass" => Some(Verdict::Pass),
        Some(("result=fail", why)) => Some(Verdict::Fail(why.to_owned())),
        _ => None,
    }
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

/// The largest |got - want|, infinite when the lengths differ or `got` holds
/// a NaN, and the largest |want|.
pub(crate) fn compare(got: &[f32], want: &[f32]) -> (f32, f32) {
    if got.len() != want.len() {
        return (f32::INFINITY, 0.0);
    }
    let mut err = 0f32;
    let mut peak = 0f32;
    for (g, w) in got.iter().zip(want) {
        err = if g.is_finite() {
            err.max((g - w).abs())
        } else {
            f32::INFINITY
        };
        peak = peak.max(w.abs());
    }
    (err, peak)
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

    /// Runs coop flash attention forward at head size 64 and the scalar
    /// kernel on the same inputs.
    async fn coop_flash_check(&self, ctx: &WgpuContext) -> Result<CheckResult, ReadbackError> {
        let (seq, heads, dim) = (64usize, 2usize, 64usize);
        let name = format!("coop flash attention 1x{seq}x{heads}x{dim}");
        let shape = [1, seq, heads, dim];
        let q = UnifiedTensor::new(ctx, &values(seq * heads * dim, 3), &shape);
        let k = UnifiedTensor::new(ctx, &values(seq * heads * dim, 4), &shape);
        let v = UnifiedTensor::new(ctx, &values(seq * heads * dim, 5), &shape);
        let (coop, scalar) = (
            UnifiedTensor::empty(ctx, &shape),
            UnifiedTensor::empty(ctx, &shape),
        );
        let was_on = self.flash_coop_active();
        let runs = self.flash_coop_runs().0;
        self.set_flash_coop_unchecked(true);
        self.flash_attention_v2(ctx, &q, &k, &v, &coop, true, 0.0, 0, None);
        let routed = self.flash_coop_runs().0 > runs;
        self.set_flash_coop_unchecked(false);
        self.flash_attention_v2(ctx, &q, &k, &v, &scalar, true, 0.0, 0, None);
        self.set_flash_coop_unchecked(was_on && !self.coop_refused());
        if !routed {
            return Ok(failed(name));
        }
        let (err, _) = compare(&coop.to_vec(ctx).await?, &scalar.to_vec(ctx).await?);
        Ok(CheckResult {
            name,
            max_abs_err: err,
            tolerance: FLASH_TOLERANCE,
        })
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
        let Some(coop) = self.coop.as_ref() else {
            return Ok(failed(name));
        };
        let was_routed = coop.routed.swap(true, Relaxed);
        let was_quant = coop.quant.swap(true, Relaxed);
        let has_kernels = self.moe_coop_rows_kernels(ctx).is_some();
        let coop_ran = if has_kernels {
            self.moe_routed_rows(ctx, &slots, picks, (&logits, &x), &coop_out)
        } else {
            Err("coop moe rows kernels unavailable".to_owned())
        };
        coop.quant.store(false, Relaxed);
        let scalar_ran = self.moe_routed_rows(ctx, &slots, picks, (&logits, &x), &scalar_out);
        coop.routed.store(was_routed, Relaxed);
        coop.quant.store(was_quant, Relaxed);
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

    /// Checks the cooperative-matrix kernels against the scalar ones: f16
    /// matmuls on the one-pass route (`a @ b` and `a @ b^T`), one with K split,
    /// 4-bit and 8-bit quantized matmuls, 16x16 4-bit MoE expert rows (where
    /// the adapter supports them), flash attention at head size 64 (where the
    /// device has the kernels), and that none of them counted an f16 overflow.
    /// Empty on a device without the kernels.
    ///
    /// # Errors
    ///
    /// [`ReadbackError`] when a result cannot be read back from the GPU.
    pub async fn coop_check(&self, ctx: &WgpuContext) -> Result<Vec<CheckResult>, ReadbackError> {
        if !self.coop_matmul_available() {
            return Ok(Vec::new());
        }
        let before = self.coop_f16_overflows(ctx).await?;
        let mut results = vec![
            self.coop_matmul_check(ctx, (64, 128, 96), (None, false), "routed")
                .await?,
            self.coop_matmul_check(ctx, (64, 128, 96), (None, true), "routed")
                .await?,
            self.coop_matmul_check(ctx, (32, 1024, 64), (Some(4), false), "split-K")
                .await?,
        ];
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
        // Both fragment sizes have attention kernels.
        if self.flash_coop_available() {
            results.push(self.coop_flash_check(ctx).await?);
        }
        let grown = self.coop_f16_overflows(ctx).await?.saturating_sub(before);
        results.push(CheckResult {
            name: "coop f16 overflows on in-range inputs".into(),
            max_abs_err: grown as f32,
            tolerance: 0.0,
        });
        Ok(results)
    }

    /// The first-use check of an engine whose policy is the default: read the
    /// verdict for this adapter, driver and version, or run the check and
    /// store it, and on a failure keep the cooperative kernels off with one
    /// warning. Does nothing when `FERROTENSOR_EXPERIMENTAL=1` forces them.
    pub(crate) fn coop_first_use_check(&self, ctx: &WgpuContext) {
        let Some(coop) = self.coop.as_ref().filter(|c| !c.forced) else {
            return;
        };
        let header = adapter_header(ctx);
        let path = check_path(&|name| std::env::var(name).ok(), Platform::current());
        let cached = path.as_deref().and_then(|p| load(p, &header));
        let verdict = match cached {
            Some(verdict) => verdict,
            None => {
                let verdict = match pollster::block_on(self.coop_check(ctx)) {
                    Ok(results) => match results.iter().find(|r| !r.passed()) {
                        None => Verdict::Pass,
                        Some(bad) => Verdict::Fail(format!(
                            "{} differs from the scalar kernel by {} (limit {})",
                            bad.name, bad.max_abs_err, bad.tolerance
                        )),
                    },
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
                if let Some(path) = &path {
                    if let Err(e) = write_atomic(path, &render(&header, &verdict)) {
                        log::warn!("cannot write {}: {e}", path.display());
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
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::super::autotune_cache::header_text;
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
        let home = |name: &str| (name == "HOME").then(|| "/home/u".to_owned());
        assert_eq!(
            check_path(&home, Platform::Other),
            Some(PathBuf::from("/home/u/.cache/ferrotensor/coop-check.txt"))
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
            return;
        };
        let results = pollster::block_on(engine.coop_check(&ctx)).expect("coop_check");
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
    }
}
