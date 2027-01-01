//! `ferrotensor pack`: write a model as one FerroPack file, a GGUF file with
//! a Ferrotensor tail.

use crate::{print_json, resolve_model, unmet, Result};
use clap::Args;
use ferrotensor_trainer::gguf::{is_qwen4_model, pack, pack_qwen4, pack_qwen4_q8_sidecar};
use std::path::PathBuf;

/// Options for `ferrotensor pack`. A Qwen4 model gets the 4-bit expert layout
/// of `ferrotensor_loader::q4pack`.
#[derive(Args, Debug)]
pub struct PackArgs {
    /// Llama-style or Qwen4 model directory, or cached Hugging Face model id.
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
    /// Qwen4 mixture-of-experts models only: a JSON file
    /// `{"layers": [[expert ids, hottest first], ...]}` with one list per
    /// layer. The experts of a layer are written in that order.
    #[arg(long, value_name = "FILE")]
    hot_map: Option<PathBuf>,
    /// Qwen4 models only: write the 8-bit sidecar of a pack to `--out`
    /// instead of the pack. It holds the Gated DeltaNet projections of
    /// layers 20 to 38, the attention projections and the shared experts,
    /// read from the checkpoint. Name it `PACK.q8` and `generate` and `chat`
    /// use it with that pack.
    #[arg(long, conflicts_with_all = ["lora", "hot_map"])]
    q8_sidecar: bool,
    /// Print one JSON object with the output file and the tensor counts.
    #[arg(long)]
    pub json: bool,
}

/// Runs the pack on the host; no GPU is opened.
pub fn run(args: PackArgs, json: bool) -> Result<()> {
    let model_dir = resolve_model(&args.model)?;
    if args.q8_sidecar {
        return run_q8_sidecar(&args, &model_dir, json);
    }
    if is_qwen4_model(&model_dir) {
        return run_qwen4(&args, &model_dir, json);
    }
    let config_path = model_dir.join("config.json");
    let config = ferrotensor_loader::ModelLoader::load_config(&config_path)
        .map_err(|e| unmet(format!("cannot read {}: {e}", config_path.display())))?;
    let spec = ferrotensor_graph::family::family_spec(&config)
        .map_err(|e| unmet(format!("{}: {e}", config_path.display())))?;
    crate::note_assumed_model_type(&spec, false);
    if args.hot_map.is_some() {
        return Err(unmet(
            "--hot-map is for Qwen4 mixture-of-experts models; this model has no experts to order",
        ));
    }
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
    let positions = config.max_position_embeddings.unwrap_or(0);
    if report.context_length < positions {
        eprintln!(
            "note: the GGUF part of {} handles {length} tokens where the model handles {positions}: the model has a sliding attention window of {length} tokens, which llama.cpp and Ollama do not apply (Ferrotensor still reads the full config.json from the tail)",
            args.out.display(),
            length = report.context_length
        );
    }
    if json {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "gguf_tensors": report.gguf_tensors,
            "tail_tensors": report.tail_tensors,
            "tail_bytes": report.tail_bytes,
            "file_bytes": report.file_bytes,
            "context_length": report.context_length,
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

/// Packs a Qwen4 model as 4-bit weights with one entry per expert.
fn run_qwen4(args: &PackArgs, model_dir: &std::path::Path, json: bool) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for Qwen4 models"));
    }
    // I/O failures while writing stay runtime errors; everything else
    // `pack_qwen4` reports is about its input.
    let report = pack_qwen4(model_dir, &args.out, args.hot_map.as_deref()).map_err(|e| {
        if e.is::<std::io::Error>() {
            e
        } else {
            unmet(e.to_string())
        }
    })?;
    if json {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "layers": report.layers,
            "experts": report.experts,
            "expert_bytes": report.expert_bytes,
            "expert_layout": report.expert_layout,
            "tensors": report.tensors,
            "skipped": report.skipped,
            "mtp_tensors": report.mtp_tensors,
            "hot_ordered": report.hot_ordered,
            "file_bytes": report.file_bytes,
        }))
    } else {
        println!(
            "wrote {} ({} layers of {} experts of {} bytes as {}, {} other tensors, {} left out, {} bytes)",
            args.out.display(),
            report.layers,
            report.experts,
            report.expert_bytes,
            report.expert_layout,
            report.tensors,
            report.skipped,
            report.file_bytes
        );
        Ok(())
    }
}

/// Writes the 8-bit sidecar of a Qwen4 pack from the checkpoint.
fn run_q8_sidecar(args: &PackArgs, model_dir: &std::path::Path, json: bool) -> Result<()> {
    // I/O failures while writing stay runtime errors; everything else
    // the writer reports is about its input.
    let report = pack_qwen4_q8_sidecar(model_dir, &args.out).map_err(|e| {
        if e.is::<std::io::Error>() {
            e
        } else {
            unmet(e.to_string())
        }
    })?;
    if json {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "tensors": report.tensors,
            "weights": report.weights,
            "relative_error": report.relative_error,
            "file_bytes": report.file_bytes,
        }))
    } else {
        println!(
            "wrote {} ({} matrices of {} weights at 8 bits, relative error {:.5}, {} bytes)",
            args.out.display(),
            report.tensors,
            report.weights,
            report.relative_error,
            report.file_bytes
        );
        Ok(())
    }
}
