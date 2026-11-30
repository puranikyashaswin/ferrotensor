//! The opt-in LoRA variants of `train` and `finetune`: rsLoRA, LoRA+ and the
//! PiSSA start of an adapter.
//!
//! rsLoRA scales the adapter by `alpha / sqrt(rank)` instead of
//! `alpha / rank` (Kalajdzievski, arXiv 2312.03732). An adapter file keeps the
//! scale as `alpha` and `rank` and every reader divides one by the other, so
//! the flag changes the `alpha` that is stored, not the readers.
//!
//! LoRA+ trains the `B` matrices with a learning rate that is a fixed ratio
//! times that of the `A` matrices (Hayou, Ghosh and Yu, arXiv 2402.12354).
//!
//! PiSSA starts the adapter of each targeted weight from the top singular
//! components of that weight, and keeps the rest as the base weight (Meng,
//! Wang and Zhang, arXiv 2404.02948). The factoring is in
//! `ferrotensor_trainer::pissa`; this file holds the checks of the flag.

use crate::{unmet, Result};
use clap::ValueEnum;
use std::path::{Path, PathBuf};

/// How a LoRA adapter starts (`--lora-init`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(crate) enum LoraInit {
    /// Random `A` and zero `B`: the adapter adds nothing at step 0.
    #[default]
    Default,
    /// PiSSA: `A` and `B` hold the top singular components of the base
    /// weight, and the base weight becomes the rest.
    Pissa,
}

/// Checks `--lora-init pissa` against the rest of the run.
///
/// # Errors
/// An unmet request (exit code 2) when PiSSA is asked for together with base
/// weights that train, 4-bit or 8-bit base weights, DPO, or more than one
/// rank: each needs the original base weights or cannot hold the residual.
pub(crate) fn validate_init(
    init: LoraInit,
    lora_on: bool,
    q4: bool,
    q8: bool,
    dpo: bool,
    world_size: usize,
) -> Result<()> {
    if init != LoraInit::Pissa {
        return Ok(());
    }
    let reason = if !lora_on {
        "it starts a LoRA adapter; use it with --train-modules lora"
    } else if q4 || q8 {
        "the base weights it adapts become f16 or f32 residuals, which 4-bit and 8-bit \
         base weights cannot hold; drop --q4-weights and --q8-weights"
    } else if dpo {
        "the DPO reference is the base model with the adapter off, and PiSSA changes the \
         base weights, so the reference would differ from the model it started from"
    } else if world_size > 1 {
        "every rank would factor the weights and write the same residual file; \
         use --world-size 1"
    } else {
        return Ok(());
    };
    Err(unmet(format!("--lora-init pissa: {reason}")))
}

/// What is wrong with resuming a file that was (`saved_pissa`) or was not
/// made with PiSSA, under `--lora-init init`.
pub(crate) fn resume_init_error(init: LoraInit, saved_pissa: bool) -> Option<&'static str> {
    match (init, saved_pissa) {
        (LoraInit::Pissa, false) => Some(
            "it was not made with --lora-init pissa, so it was trained on the original base \
             weights; resume without --lora-init pissa",
        ),
        (LoraInit::Default, true) => Some(
            "it was made with --lora-init pissa and only fits the residual base weights saved \
             next to it; resume with --lora-init pissa",
        ),
        _ => None,
    }
}

/// The file of residual base weights that belongs to the adapter file
/// `adapter`: the same directory, the name of the adapter plus
/// `.pissa_base.safetensors`.
pub(crate) fn residual_path_for(adapter: &Path) -> PathBuf {
    let name = adapter
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("lora_adapters.safetensors");
    adapter.with_file_name(format!("{name}.pissa_base.safetensors"))
}

/// Name suffix of the `B` matrices in the parameter names of a model.
const LORA_B_SUFFIX: &str = ".lora_B.weight";

/// The `alpha` an adapter file stores for `--lora-alpha alpha` at `rank`.
// With rsLoRA it is `alpha * sqrt(rank)`, so that the `alpha / rank` every
// reader computes is `alpha / sqrt(rank)`.
pub(crate) fn stored_alpha(alpha: f32, rank: usize, rslora: bool) -> f32 {
    if rslora {
        (f64::from(alpha) * (rank as f64).sqrt()) as f32
    } else {
        alpha
    }
}

/// Checks the flags of the two variants.
///
/// # Errors
/// An unmet request (exit code 2) when `ratio` is not finite and positive,
/// or when a variant is asked for while base weights train and no adapter
/// exists to change.
pub(crate) fn validate(rslora: bool, ratio: Option<f32>, lora_on: bool) -> Result<()> {
    if let Some(r) = ratio {
        if !r.is_finite() || r <= 0.0 {
            return Err(unmet(format!(
                "--lora-plus-ratio must be a positive number, got {r}"
            )));
        }
    }
    if !lora_on && (rslora || ratio.is_some()) {
        return Err(unmet(
            "--rslora and --lora-plus-ratio change LoRA adapters; use them with --train-modules lora",
        ));
    }
    Ok(())
}

/// Whether the parameter `name` is a LoRA `B` matrix.
pub(crate) fn is_lora_b(name: &str) -> bool {
    name.ends_with(LORA_B_SUFFIX)
}

/// The scale `alpha / rank` of an adapter file.
pub(crate) fn file_scale(alpha: f32, rank: usize) -> f32 {
    alpha / rank as f32
}

/// What is wrong with resuming an adapter of `saved_rank` and `saved_alpha`
/// under the current flags, when only `--rslora` explains the difference.
///
/// A scale that differs for another reason (`--lora-alpha`, `--lora-rank`)
/// gives `None`, and the caller only warns.
pub(crate) fn resume_scale_error(
    saved_alpha: f32,
    saved_rank: usize,
    alpha: f32,
    rank: usize,
    rslora: bool,
) -> Option<String> {
    let was = file_scale(saved_alpha, saved_rank);
    let scale_of = |on: bool| file_scale(stored_alpha(alpha, rank, on), rank);
    if same_scale(was, scale_of(rslora)) || !same_scale(was, scale_of(!rslora)) {
        return None;
    }
    Some(if rslora {
        "the adapter was trained without --rslora (scale alpha / rank); resume without --rslora"
            .to_string()
    } else {
        "the adapter was trained with --rslora (scale alpha / sqrt(rank)); resume with --rslora"
            .to_string()
    })
}

/// Whether a resume under `requested` can continue a run that saved `saved`.
///
/// # Errors
/// A message when the two ratios differ; no ratio means 1.
pub(crate) fn check_resume_ratio(
    saved: f32,
    requested: Option<f32>,
) -> std::result::Result<(), String> {
    let now = requested.unwrap_or(1.0);
    if same_scale(saved, now) {
        Ok(())
    } else {
        Err(format!(
            "the run used --lora-plus-ratio {saved}, this run asks for {now}; resume with --lora-plus-ratio {saved}"
        ))
    }
}

/// Whether two scales are equal up to f32 rounding.
fn same_scale(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * a.abs().max(b.abs())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn rslora_stores_alpha_times_sqrt_rank() {
        for rank in [1usize, 2, 4, 8, 16, 64, 100] {
            let alpha = 16.0f32;
            let plain = file_scale(stored_alpha(alpha, rank, false), rank);
            assert_eq!(plain, alpha / rank as f32, "rank {rank}");
            let rs = f64::from(file_scale(stored_alpha(alpha, rank, true), rank));
            let want = f64::from(alpha) / (rank as f64).sqrt();
            assert!(
                (rs - want).abs() <= 1e-6 * want,
                "rank {rank}: got {rs}, want {want}"
            );
        }
        // A rank that is a perfect square gives the exact scale.
        assert_eq!(file_scale(stored_alpha(16.0, 64, true), 64), 2.0);
        assert_eq!(file_scale(stored_alpha(16.0, 16, true), 16), 4.0);
    }

    #[test]
    fn ratio_must_be_finite_and_positive() {
        for bad in [
            0.0f32,
            -1.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let err = validate(false, Some(bad), true).expect_err("refused");
            assert!(err.is::<crate::Unmet>(), "{bad}: exit code 2 error");
            assert!(err.to_string().contains("--lora-plus-ratio"), "{bad}");
        }
        for good in [1e-3f32, 1.0, 16.0] {
            validate(false, Some(good), true).expect("accepted");
        }
        validate(false, None, true).expect("no flags");
        validate(true, None, true).expect("rslora alone");
    }

    #[test]
    fn variants_need_lora_training() {
        assert!(validate(true, None, false).is_err());
        assert!(validate(false, Some(2.0), false).is_err());
        validate(false, None, false).expect("no variant, base weights");
    }

    #[test]
    fn b_matrices_are_found_by_name() {
        assert!(is_lora_b("model.layers.0.self_attn.q_proj.lora_B.weight"));
        assert!(!is_lora_b("model.layers.0.self_attn.q_proj.lora_A.weight"));
        assert!(!is_lora_b("model.layers.0.self_attn.q_proj.weight"));
    }

    #[test]
    fn a_resume_names_the_rslora_flag_to_pass() {
        // Saved without rsLoRA: alpha 16 at rank 8.
        let without = resume_scale_error(16.0, 8, 16.0, 8, true).expect("mismatch");
        assert!(without.contains("without --rslora"), "{without}");
        // Saved with rsLoRA: alpha 16 * sqrt(8).
        let stored = stored_alpha(16.0, 8, true);
        let with = resume_scale_error(stored, 8, 16.0, 8, false).expect("mismatch");
        assert!(with.contains("with --rslora"), "{with}");
        assert!(resume_scale_error(stored, 8, 16.0, 8, true).is_none());
        assert!(resume_scale_error(16.0, 8, 16.0, 8, false).is_none());
        // A different alpha is not an rsLoRA question.
        assert!(resume_scale_error(32.0, 8, 16.0, 8, false).is_none());
    }

    #[test]
    fn a_resume_needs_the_ratio_of_the_run() {
        assert!(check_resume_ratio(1.0, None).is_ok());
        assert!(check_resume_ratio(1.0, Some(1.0)).is_ok());
        assert!(check_resume_ratio(16.0, Some(16.0)).is_ok());
        let err = check_resume_ratio(16.0, Some(8.0)).expect_err("differs");
        assert!(err.contains("--lora-plus-ratio 16"), "{err}");
        assert!(check_resume_ratio(16.0, None).is_err());
        assert!(check_resume_ratio(1.0, Some(2.0)).is_err());
    }

    #[test]
    fn pissa_is_refused_where_it_cannot_work() {
        let pissa = LoraInit::Pissa;
        validate_init(pissa, true, false, false, false, 1).expect("plain LoRA run");
        // The default start has no restriction.
        validate_init(LoraInit::Default, false, true, true, true, 4).expect("default start");
        let cases = [
            (
                validate_init(pissa, false, false, false, false, 1),
                "--train-modules lora",
            ),
            (
                validate_init(pissa, true, true, false, false, 1),
                "--q4-weights",
            ),
            (
                validate_init(pissa, true, false, true, false, 1),
                "--q8-weights",
            ),
            (validate_init(pissa, true, false, false, true, 1), "DPO"),
            (
                validate_init(pissa, true, false, false, false, 2),
                "--world-size 1",
            ),
        ];
        for (result, words) in cases {
            let err = result.expect_err("refused");
            assert!(err.is::<crate::Unmet>(), "{words}: exit code 2 error");
            let text = err.to_string();
            assert!(text.starts_with("--lora-init pissa: "), "{text}");
            assert!(text.contains(words), "{text}");
        }
    }

    #[test]
    fn a_resume_must_use_the_init_of_the_file() {
        assert!(resume_init_error(LoraInit::Pissa, true).is_none());
        assert!(resume_init_error(LoraInit::Default, false).is_none());
        let plain_file = resume_init_error(LoraInit::Pissa, false).expect("mismatch");
        assert!(plain_file.contains("resume without --lora-init pissa"));
        let pissa_file = resume_init_error(LoraInit::Default, true).expect("mismatch");
        assert!(pissa_file.contains("resume with --lora-init pissa"));
    }

    #[test]
    fn the_residual_file_sits_next_to_the_adapter() {
        let path = residual_path_for(Path::new("out/run/lora_adapters.safetensors"));
        assert_eq!(
            path,
            Path::new("out/run/lora_adapters.safetensors.pissa_base.safetensors")
        );
        // Two adapters in one directory never share a residual file.
        assert_ne!(
            residual_path_for(Path::new("out/a.safetensors")),
            residual_path_for(Path::new("out/b.safetensors"))
        );
    }
}
