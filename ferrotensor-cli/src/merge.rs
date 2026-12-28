//! `ferrotensor merge`: write a model directory with a LoRA adapter folded
//! into the base weights.

use crate::{print_json, resolve_model, unmet, Result};
use clap::Args;
use ferrotensor_trainer::merge::{merge_adapter, validate_config_model_type};
use std::path::PathBuf;

/// Options for `ferrotensor merge`.
#[derive(Args, Debug)]
pub struct MergeArgs {
    /// Base model directory or cached Hugging Face model id the adapter was
    /// trained on.
    #[arg(long, value_name = "DIR_OR_ID")]
    model: PathBuf,
    /// LoRA adapter: a Ferrotensor file or a PEFT adapter directory.
    #[arg(long, alias = "adapter", value_name = "FILE")]
    lora: PathBuf,
    /// Output model directory; must be new or empty.
    #[arg(long, alias = "output", value_name = "DIR")]
    out: PathBuf,
    /// Print one JSON object with the output directory and tensor counts.
    #[arg(long)]
    pub json: bool,
}

/// Runs the merge on the host; no GPU is opened.
pub fn run(args: MergeArgs, json: bool) -> Result<()> {
    let model_dir = resolve_model(&args.model)?;
    let config_path = model_dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path)
        .map_err(|e| unmet(format!("cannot read {}: {e}", config_path.display())))?;
    let config: serde_json::Value = serde_json::from_str(&config_text)
        .map_err(|e| unmet(format!("{}: {e}", config_path.display())))?;
    let assumed =
        validate_config_model_type(&config, &config_path).map_err(|e| unmet(e.to_string()))?;
    crate::emit_assumed_model_type(assumed, false);
    let adapter = crate::read_adapter(&args.lora).map_err(|e| unmet(e.to_string()))?;
    // I/O failures while writing stay runtime errors; everything else
    // `merge_adapter` reports is about its input.
    let report = merge_adapter(&model_dir, &adapter, &args.out).map_err(|e| {
        if e.is::<std::io::Error>() {
            e
        } else {
            unmet(e.to_string())
        }
    })?;
    if json {
        print_json(&serde_json::json!({
            "out_dir": args.out,
            "merged": report.merged,
            "copied": report.copied,
        }))
    } else {
        println!(
            "wrote {} ({} tensors merged, {} copied)",
            args.out.display(),
            report.merged,
            report.copied
        );
        Ok(())
    }
}
