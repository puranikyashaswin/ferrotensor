//! `ferrotensor pack`: write a model as one FerroPack file, a GGUF file with
//! a Ferrotensor tail.

use crate::{print_json, resolve_model, unmet, Result};
use clap::Args;
use ferrotensor_trainer::gguf::pack;
use std::path::PathBuf;

/// Options for `ferrotensor pack`.
#[derive(Args, Debug)]
pub struct PackArgs {
    /// Llama-style model directory or cached Hugging Face model id.
    #[arg(long, value_name = "DIR_OR_ID")]
    model: PathBuf,
    /// Output file, named `FILE.ft.gguf`; must not exist.
    #[arg(long, alias = "output", value_name = "FILE")]
    out: PathBuf,
    /// LoRA adapter to keep in the tail of the file, unmerged: a Ferrotensor
    /// file or a PEFT adapter directory. llama.cpp and Ollama run the base
    /// model.
    #[arg(long, alias = "adapter", value_name = "FILE")]
    lora: Option<PathBuf>,
    /// Print one JSON object with the output file and the tensor counts.
    #[arg(long)]
    pub json: bool,
}

/// Runs the pack on the host; no GPU is opened.
pub fn run(args: PackArgs, json: bool) -> Result<()> {
    let model_dir = resolve_model(&args.model)?;
    let adapter = args
        .lora
        .as_deref()
        .map(crate::read_adapter)
        .transpose()
        .map_err(|e| unmet(e.to_string()))?;
    let name = args
        .model
        .file_name()
        .unwrap_or(args.model.as_os_str())
        .to_string_lossy();
    // I/O failures while writing stay runtime errors; everything else
    // `pack` reports is about its input.
    let report = pack(&model_dir, &name, adapter.as_ref(), &args.out).map_err(|e| {
        if e.is::<std::io::Error>() {
            e
        } else {
            unmet(e.to_string())
        }
    })?;
    if json {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "gguf_tensors": report.gguf_tensors,
            "tail_tensors": report.tail_tensors,
            "tail_bytes": report.tail_bytes,
            "file_bytes": report.file_bytes,
        }))
    } else {
        println!(
            "wrote {} ({} GGUF tensors, {} in the tail, {} bytes)",
            args.out.display(),
            report.gguf_tensors,
            report.tail_tensors,
            report.file_bytes
        );
        Ok(())
    }
}
