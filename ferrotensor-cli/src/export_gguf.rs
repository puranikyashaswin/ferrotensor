//! `ferrotensor export-gguf`: write a model as one GGUF file for llama.cpp
//! and Ollama.

use crate::{print_json, resolve_model, unmet, Result};
use clap::Args;
use ferrotensor_trainer::gguf::{export_gguf, export_gguf_adapter, GgufPrecision};
use std::path::PathBuf;

/// Options for `ferrotensor export-gguf`.
#[derive(Args, Debug)]
pub struct ExportGgufArgs {
    /// Model directory (for example a `merge` output) or cached Hugging Face
    /// model id, of `model_type` gpt2, llama, mistral, phi3, qwen2 or qwen3.
    #[arg(long, value_name = "DIR_OR_ID")]
    model: PathBuf,
    /// Output GGUF file; must not exist.
    #[arg(long, alias = "output", value_name = "FILE")]
    out: PathBuf,
    /// LoRA adapter to add to the weights while writing: a Ferrotensor file
    /// or a PEFT adapter directory.
    #[arg(long, alias = "adapter", value_name = "FILE")]
    lora: Option<PathBuf>,
    /// Store every tensor in f32 instead of f16.
    #[arg(long, conflicts_with = "adapter_only")]
    f32: bool,
    /// Write only the adapter given with `--lora`, as a llama.cpp LoRA adapter
    /// (`llama.cpp --lora FILE` over the model's own GGUF, or a `lora`
    /// checkpoint in Lemonade), in f32, instead of the model with the adapter
    /// added.
    #[arg(long, requires = "lora")]
    adapter_only: bool,
    /// Print one JSON object with the output file and tensor counts.
    #[arg(long)]
    pub json: bool,
}

/// Runs the export on the host; no GPU is opened.
pub fn run(args: ExportGgufArgs, json: bool) -> Result<()> {
    let model_dir = resolve_model(&args.model)?;
    let config_path = model_dir.join("config.json");
    let config = ferrotensor_loader::ModelLoader::load_config(&config_path)
        .map_err(|e| unmet(format!("cannot read {}: {e}", config_path.display())))?;
    if args.adapter_only {
        if let Some(raw) = config.model_type.as_deref() {
            ferrotensor_graph::family::validate_model_type(raw)
                .map_err(|e| unmet(format!("{}: {e}", config_path.display())))?;
        }
        crate::emit_assumed_model_type(
            ferrotensor_graph::family::assumed_model_type(&config),
            false,
        );
    } else {
        let spec = ferrotensor_graph::family::family_spec(&config)
            .map_err(|e| unmet(format!("{}: {e}", config_path.display())))?;
        crate::note_assumed_model_type(&spec, false);
    }
    let adapter = args
        .lora
        .as_deref()
        .map(crate::read_adapter)
        .transpose()
        .map_err(|e| unmet(e.to_string()))?;
    let precision = if args.f32 {
        GgufPrecision::F32
    } else {
        GgufPrecision::F16
    };
    let name = args
        .model
        .file_name()
        .unwrap_or(args.model.as_os_str())
        .to_string_lossy();
    // I/O failures while writing stay runtime errors; everything else
    // `export_gguf` reports is about its input.
    let written = match (&adapter, args.adapter_only) {
        (Some(adapter), true) => export_gguf_adapter(&model_dir, &name, adapter, &args.out),
        _ => export_gguf(&model_dir, &name, adapter.as_ref(), &args.out, precision),
    };
    let report = written.map_err(|e| {
        if e.is::<std::io::Error>() {
            e
        } else {
            unmet(e.to_string())
        }
    })?;
    if !args.adapter_only && !report.has_chat_template {
        eprintln!(
            "warning: {} has no chat_template, so {} carries no tokenizer.chat_template; Ollama and llama.cpp will send unformatted prompts unless configured with a template",
            args.model.display(),
            args.out.display()
        );
    }
    let positions = config.max_position_embeddings.unwrap_or(0);
    if !args.adapter_only && report.context_length < positions {
        eprintln!(
            "note: {} handles {length} tokens where the model handles {positions}: the model has a sliding attention window of {length} tokens, which llama.cpp and Ollama do not apply, and beyond it they would answer differently",
            args.out.display(),
            length = report.context_length
        );
    }
    if json && args.adapter_only {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "tensors": report.tensors,
            "adapted": report.merged,
        }))
    } else if json {
        print_json(&serde_json::json!({
            "out_file": args.out,
            "tensors": report.tensors,
            "merged": report.merged,
            "context_length": report.context_length,
        }))
    } else if args.adapter_only {
        println!(
            "wrote {} (a LoRA adapter of {} weights, {} tensors)",
            args.out.display(),
            report.merged,
            report.tensors
        );
        Ok(())
    } else {
        println!(
            "wrote {} ({} tensors, {} with the adapter added)",
            args.out.display(),
            report.tensors,
            report.merged
        );
        Ok(())
    }
}
