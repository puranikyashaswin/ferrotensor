//! `ferrotensor generate` for `qwen4_moe` models: a checkpoint directory or a
//! Qwen4 FerroPack, run one token at a time with the experts in a pool of
//! slots sized to the memory the machine has free.

use crate::{unmet, GenerateArgs, Result};
use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::qwen4::{DirSource, PackSource, Qwen4Model, Qwen4Options, Qwen4Source};
use ferrotensor_loader::admission::{self, Demand, Governor, Policy};
use ferrotensor_loader::q4pack::Q4Pack;
use ferrotensor_loader::qwen4_config::Qwen4Config;
use ferrotensor_loader::Tokenizer;
use ferrotensor_trainer::gguf::is_qwen4_model;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MIB: u64 = 1 << 20;
/// Bytes kept for the activations, the head scratch and the staging buffers.
const RUN_OVERHEAD_BYTES: u64 = 768 * MIB;

/// What `--model` names, when it is a Qwen4 model.
pub enum Qwen4Input {
    /// A checkpoint directory.
    Dir(PathBuf),
    /// A Qwen4 FerroPack file.
    Pack(PathBuf),
}

/// Whether `arg` is a Qwen4 checkpoint directory (or cached model id) or a
/// Qwen4 FerroPack; `None` for any other model, which the Llama-style path
/// handles.
pub fn detect(arg: &Path) -> Option<Qwen4Input> {
    if arg.is_file() {
        return Q4Pack::open(arg)
            .ok()
            .map(|_| Qwen4Input::Pack(arg.to_path_buf()));
    }
    let dir = crate::resolve_model(arg).ok()?;
    is_qwen4_model(&dir).then_some(Qwen4Input::Dir(dir))
}

/// What `generate --json` prints for a Qwen4 model.
#[derive(serde::Serialize, Debug)]
struct Qwen4Summary {
    text: String,
    prompt_tokens: usize,
    new_tokens: usize,
    /// Ids of the generated tokens, the stop token left out.
    token_ids: Vec<u32>,
    /// Decode speed after the prompt; NaN (null) when no decode step ran.
    tokens_per_second: f32,
    prefill_seconds: f32,
    /// Expert slots per layer on the GPU.
    expert_slots: usize,
    /// Experts per layer in the model.
    experts: usize,
    /// Expert uses served from a slot.
    expert_hits: u64,
    /// Expert uses that loaded the expert into a slot first.
    expert_misses: u64,
}

fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| unmet(format!("cannot read {}: {e}", path.display())))
}

/// The tokenizer: `tokenizer-compat/tokenizer.json` of a directory when it
/// has one (the Qwen4 repository ships the BPE file there), else its
/// `tokenizer.json`; a pack carries the file in its tail.
fn load_tokenizer(input: &Qwen4Input) -> Result<Tokenizer> {
    match input {
        Qwen4Input::Dir(dir) => {
            let compat = dir.join("tokenizer-compat").join("tokenizer.json");
            let path = if compat.is_file() {
                compat
            } else {
                dir.join("tokenizer.json")
            };
            let json = read_text(&path)?;
            let config = dir.join("tokenizer_config.json");
            let config = config.is_file().then(|| read_text(&config)).transpose()?;
            Tokenizer::from_json_text(&path, &json, config.as_deref())
                .map_err(|e| unmet(format!("cannot load the tokenizer: {e}")))
        }
        Qwen4Input::Pack(path) => {
            let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
            let blob = |name: &str| -> Result<Option<String>> {
                pack.blob(name)
                    .map_err(|e| unmet(format!("{}: {e}", path.display())))?
                    .map(|b| {
                        String::from_utf8(b.to_vec())
                            .map_err(|e| unmet(format!("{}: {name}: {e}", path.display())))
                    })
                    .transpose()
            };
            let json = blob("tokenizer.json")?
                .ok_or_else(|| unmet(format!("{} holds no tokenizer.json", path.display())))?;
            let config = blob("tokenizer_config.json")?;
            Tokenizer::from_json_text(path, &json, config.as_deref()).map_err(|e| {
                unmet(format!(
                    "cannot load the tokenizer of {}: {e}",
                    path.display()
                ))
            })
        }
    }
}

fn load_config(input: &Qwen4Input) -> Result<Qwen4Config> {
    let (origin, text) = match input {
        Qwen4Input::Dir(dir) => {
            let path = dir.join("config.json");
            let text = read_text(&path)?;
            (path, text)
        }
        Qwen4Input::Pack(path) => {
            let pack = Q4Pack::open(path).map_err(|e| unmet(e.to_string()))?;
            let bytes = pack
                .blob("config.json")
                .map_err(|e| unmet(format!("{}: {e}", path.display())))?
                .ok_or_else(|| unmet(format!("{} holds no config.json", path.display())))?;
            let text = String::from_utf8(bytes.to_vec())
                .map_err(|e| unmet(format!("{}: config.json: {e}", path.display())))?;
            (path.clone(), text)
        }
    };
    Qwen4Config::from_json(&text).map_err(|e| unmet(format!("{}: {e}", origin.display())))
}

/// The selected adapter's memory in bytes when it is a discrete NVIDIA card.
fn discrete_gpu_budget() -> Option<u64> {
    let adapter = ferrotensor_backend::adapters::list_adapters()
        .into_iter()
        .find(|a| a.selected)?;
    if adapter.vendor != "NVIDIA" {
        return None;
    }
    crate::plan::nvidia_smi_total_mib()
        .ok()
        .map(|mib| mib * MIB)
}

/// Tokens between two looks at the swap and the memory pressure.
const GOVERN_EVERY: usize = 8;

/// The slots a run starts with, and the governor that watches the machine
/// while it runs. There is no governor when `--expert-slots` fixed the pool.
struct Sizing {
    /// Slots per layer; 0 means every expert is resident.
    slots: usize,
    governor: Option<Governor>,
}

/// Expert slots per layer: `--expert-slots` when given, else what the memory
/// of the machine allows, from the memory that is free, inactive, purgeable
/// or speculative. Swap that other programs hold does not refuse the run;
/// the governor shrinks the pool when swap grows because of it.
fn choose_slots(
    args: &GenerateArgs,
    input: &Qwen4Input,
    config: &Qwen4Config,
    positions: usize,
) -> Result<Sizing> {
    if let Some(slots) = args.expert_slots {
        if slots < config.top_k || slots > config.experts {
            return Err(unmet(format!(
                "--expert-slots {slots} is outside {}..={}: a token needs {} experts in one layer and a layer has {}",
                config.top_k, config.experts, config.top_k, config.experts
            )));
        }
        return Ok(Sizing {
            slots,
            governor: None,
        });
    }
    let Some(probe) = admission::probe(discrete_gpu_budget()) else {
        return Ok(Sizing {
            slots: 0,
            governor: None,
        });
    };
    let kv_bytes = (config.layers * positions * config.kv_heads * config.head_dim * 2 * 2) as u64;
    let dense_bytes = match input {
        Qwen4Input::Pack(path) => Q4Pack::open(path)
            .map_err(|e| unmet(e.to_string()))?
            .resident_bytes(),
        Qwen4Input::Dir(_) => 0,
    };
    // A slot holds one expert as f16 on the GPU, not as the 4-bit entry.
    let demand = Demand {
        dense_bytes,
        entry_bytes: (3 * config.moe_inter * config.hidden * 2) as u64,
        layers: config.layers,
        experts: config.experts,
        top_k: config.top_k,
        overhead_bytes: RUN_OVERHEAD_BYTES + kv_bytes,
    };
    let policy = Policy::default();
    let plan = admission::plan_pool(&probe, &demand, &policy).map_err(|e| unmet(e.to_string()))?;
    eprintln!(
        "memory: {} of {} experts per layer fit, {} MiB planned of {} MiB free",
        plan.slots_per_layer,
        config.experts,
        plan.total_bytes / MIB,
        plan.budget_bytes / MIB,
    );
    eprintln!(
        "memory: swap in use at the start is {} MiB; the pool shrinks if it grows by {} MiB or the pressure turns critical",
        probe.swap_used / MIB,
        policy.swap_growth_limit / MIB,
    );
    Ok(Sizing {
        slots: if plan.slots_per_layer >= config.experts {
            0
        } else {
            plan.slots_per_layer
        },
        governor: Some(Governor::new(&plan, &demand, &policy, &probe)),
    })
}

/// Runs `generate` for a Qwen4 model.
pub async fn generate(args: GenerateArgs, input: Qwen4Input) -> Result<()> {
    if !args.raw {
        return Err(unmet(
            "qwen4_moe runs with --raw only: the chat template of Qwen4 is not built",
        ));
    }
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for qwen4_moe models"));
    }
    let config = load_config(&input)?;
    let tokenizer = load_tokenizer(&input)?;
    let prompt = tokenizer.encode(&args.prompt)?;
    if prompt.is_empty() {
        return Err(unmet("the prompt encodes to no tokens"));
    }
    let limit = Qwen4Config::QSA_BUDGET_TOKENS;
    let max_new = args.sampling.max_new_tokens;
    if prompt.len() + max_new > limit {
        return Err(unmet(format!(
            "{} prompt tokens and up to {max_new} new ones pass {limit} tokens: the sparse indexer of qwen4_moe is not built, so a sequence may hold {limit} tokens at most",
            prompt.len()
        )));
    }
    let positions = prompt.len() + max_new;
    let Sizing {
        slots: expert_slots,
        mut governor,
    } = choose_slots(&args, &input, &config, positions)?;
    let mut sampler = args.sampling.sampler()?;

    let ctx = Arc::new(
        WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            crate::profile_report::kernel_timing(false),
        )
        .await?,
    );
    let engine = ComputeEngine::new(&ctx);
    eprintln!("device: {}", ctx.adapter_info());
    let source: Arc<dyn Qwen4Source> = match &input {
        Qwen4Input::Dir(dir) => Arc::new(DirSource::open(dir)?),
        Qwen4Input::Pack(path) => Arc::new(PackSource::open(path)?),
    };
    let experts = config.experts;
    let eos = config.eos;
    let options = Qwen4Options {
        f16_weights: !args.model.f32_weights,
        positions,
        expert_slots,
    };
    let mut model = Qwen4Model::build(&ctx, config, source, options)?;

    let start = Instant::now();
    let mut logits = model.prefill(&ctx, &engine, &prompt)?;
    let prefill = start.elapsed();
    let decode_start = Instant::now();
    let mut ids = Vec::new();
    let mut text = String::new();
    let mut decode_steps = 0usize;
    while ids.len() < max_new {
        let next = sampler.sample(&logits);
        if next == eos {
            break;
        }
        ids.push(next);
        let piece = tokenizer.decode(&ids)?;
        if let Some(delta) = piece.strip_prefix(text.as_str()) {
            crate::stream_text(delta, args.json);
        }
        text = piece;
        if ids.len() == max_new {
            break;
        }
        logits = model.step(&ctx, &engine, next)?;
        decode_steps += 1;
        if decode_steps.is_multiple_of(GOVERN_EVERY) {
            if let Some(governor) = governor.as_mut() {
                if let Some(probe) = admission::probe(discrete_gpu_budget()) {
                    if let Some(slots) = governor.advise(&probe) {
                        eprintln!(
                            "memory: swap {} MiB, pressure {:?}: shrinking the pool to {slots} experts per layer",
                            probe.swap_used / MIB,
                            probe.pressure,
                        );
                        model.resize_expert_slots(&ctx, slots)?;
                    }
                }
            }
        }
    }
    crate::stream_text("\n", args.json);
    let stats = model.expert_stats();
    let tokens_per_second = if decode_steps == 0 {
        f32::NAN
    } else {
        decode_steps as f32 / decode_start.elapsed().as_secs_f32().max(1e-6)
    };
    let summary = Qwen4Summary {
        text,
        prompt_tokens: prompt.len(),
        new_tokens: ids.len(),
        token_ids: ids,
        tokens_per_second,
        prefill_seconds: prefill.as_secs_f32(),
        expert_slots: model.expert_slots(),
        experts,
        expert_hits: stats.hits,
        expert_misses: stats.misses,
    };
    eprintln!(
        "{} prompt tokens in {:.2}s, {} new tokens at {:.2} tokens/s, experts: {} slots of {}, {} hits, {} misses",
        summary.prompt_tokens,
        summary.prefill_seconds,
        summary.new_tokens,
        summary.tokens_per_second,
        summary.expert_slots,
        summary.experts,
        summary.expert_hits,
        summary.expert_misses
    );
    if args.json {
        crate::print_json(&summary)?;
    }
    Ok(())
}
