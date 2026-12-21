//! Greedy generation with Muse Glimmer 1.5's text model from a checkpoint
//! directory (`config.json`, the safetensors files, `tokenizer.json`), in
//! BF16 or in Meta's INT4 build:
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example muse_generate -- DIR "PROMPT" [NEW_TOKENS] [--profile]
//! ```
//!
//! It prints the continuation, the load time, the time to read the prompt and
//! the decode speed. The prompt is encoded as it is, without a chat template;
//! generation stops at an end-of-sequence token of the config or after
//! `NEW_TOKENS` (32 by default). Greedy decoding needs no softcap, since the cap
//! keeps the order of the logits. With `--profile` it also prints the GPU time
//! of each kernel, for the prompt and for a decode step; the timestamps cost
//! some speed, so take the speeds from a run without it.

use ferrotensor_backend::{wgpu, ComputeEngine, KernelTimes, KernelTiming, WgpuContext};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::tokenizer::Tokenizer;
use ferrotensor_loader::WeightsContext;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: muse_generate DIR PROMPT [NEW_TOKENS] [--profile]";

/// The index of the largest value of the last `vocab` values of `logits`.
fn argmax_last(logits: &[f32], vocab: usize) -> u32 {
    let row = &logits[logits.len() - vocab..];
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    u32::try_from(best).unwrap_or(0)
}

/// Prints the kernels of `passes` passes that took `wall_s` seconds, per pass,
/// longest GPU time first.
fn print_kernels(what: &str, times: &KernelTimes, passes: usize, wall_s: f64) {
    let per = passes.max(1) as f64;
    eprintln!(
        "{what}: {:.3} ms, {:.3} ms of it in kernels",
        wall_s * 1e3 / per,
        times.total().as_secs_f64() * 1e3 / per
    );
    for (name, time) in times.by_gpu_time() {
        eprintln!(
            "  {name:<44} {:>8.1} dispatches {:>10.3} ms",
            time.dispatches as f64 / per,
            time.gpu_time.as_secs_f64() * 1e3 / per
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (flags, args): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a == "--profile");
    let profile = !flags.is_empty();
    let [dir, prompt, rest @ ..] = &args[..] else {
        return Err(USAGE.into());
    };
    let dir = PathBuf::from(dir);
    let new_tokens: usize = match rest {
        [] => 32,
        [n] => n.parse()?,
        _ => return Err(USAGE.into()),
    };

    let timing = if profile {
        KernelTiming::On
    } else {
        KernelTiming::Off
    };
    let ctx = Arc::new(pollster::block_on(WgpuContext::try_new_with_timing(
        wgpu::PowerPreference::HighPerformance,
        false,
        timing,
    ))?);
    if profile && ctx.kernel_timing_mode().is_none() {
        eprintln!("this adapter has no timestamp queries: no kernel times");
    }
    let engine = Arc::new(ComputeEngine::new(&ctx));
    let started = Instant::now();
    let (config, muse) = load_muse_config(&dir.join("config.json"))?;
    // Before the weights, so that a prompt it cannot encode fails at once.
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let ids = tokenizer.encode(prompt)?;
    if ids.is_empty() {
        return Err("the prompt has no tokens".into());
    }
    let eos = config.eos_token_ids.clone();
    let vocab = config.vocab_size;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir)?;
    let model =
        Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config).build_muse(&muse)?;
    let load_s = started.elapsed().as_secs_f64();

    let cache = model.new_kv_cache(&ctx, ids.len() + new_tokens + 1);
    let before_prompt = ctx.kernel_times();
    let t = Instant::now();
    let out = model.forward_last_row(&ctx, &engine, &ids, 0, Some(&cache));
    let logits = pollster::block_on(out.data.to_vec(&ctx))?;
    let mut next = argmax_last(&logits, vocab);
    let prompt_s = t.elapsed().as_secs_f64();
    let after_prompt = ctx.kernel_times();

    let mut generated = vec![next];
    let t = Instant::now();
    while generated.len() < new_tokens && !eos.contains(&next) {
        let pos = ids.len() + generated.len() - 1;
        let out = model.forward_last_row(&ctx, &engine, &[next], pos, Some(&cache));
        let logits = pollster::block_on(out.data.to_vec(&ctx))?;
        next = argmax_last(&logits, vocab);
        generated.push(next);
    }
    let decode_s = t.elapsed().as_secs_f64();
    let steps = generated.len() - 1;

    println!("{}", tokenizer.decode(&generated)?);
    eprintln!(
        "load {load_s:.1} s; prompt of {} tokens {prompt_s:.2} s; {} tokens decoded at {:.1} tokens a second",
        ids.len(),
        generated.len(),
        steps as f64 / decode_s.max(1e-9)
    );
    if ctx.kernel_timing_mode().is_some() {
        let prompt_times = after_prompt.since(&before_prompt);
        print_kernels("the prompt", &prompt_times, 1, prompt_s);
        let decode_times = ctx.kernel_times().since(&after_prompt);
        print_kernels("a decode step", &decode_times, steps, decode_s);
    }
    Ok(())
}
