//! Greedy generation with Muse Glimmer 1.5's text model from a checkpoint
//! directory (`config.json`, the safetensors files, `tokenizer.json`), in
//! BF16 or in Meta's INT4 build:
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example muse_generate -- DIR "PROMPT" [NEW_TOKENS]
//! ```
//!
//! It prints the continuation, the load time, the time to read the prompt and
//! the decode speed. The prompt is encoded as it is, without a chat template;
//! generation stops at an end-of-sequence token of the config or after
//! `NEW_TOKENS` (32 by default). Greedy decoding needs no softcap, since the cap
//! keeps the order of the logits.

use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::tokenizer::Tokenizer;
use ferrotensor_loader::WeightsContext;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: muse_generate DIR PROMPT [NEW_TOKENS]";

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let prompt = args.next().ok_or(USAGE)?;
    let new_tokens: usize = match args.next() {
        Some(n) => n.parse()?,
        None => 32,
    };

    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    let started = Instant::now();
    let (config, muse) = load_muse_config(&dir.join("config.json"))?;
    let eos = config.eos_token_ids.clone();
    let vocab = config.vocab_size;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&dir)?;
    let model =
        Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config).build_muse(&muse)?;
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let load_s = started.elapsed().as_secs_f64();

    let ids = tokenizer.encode(&prompt)?;
    let cache = model.new_kv_cache(&ctx, ids.len() + new_tokens + 1);
    let t = Instant::now();
    let out = model.forward_last_row(&ctx, &engine, &ids, 0, Some(&cache));
    let logits = pollster::block_on(out.data.to_vec(&ctx))?;
    let mut next = argmax_last(&logits, vocab);
    let prompt_s = t.elapsed().as_secs_f64();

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
    let steps = generated.len().saturating_sub(1).max(1);

    println!("{}", tokenizer.decode(&generated)?);
    eprintln!(
        "load {load_s:.1} s; prompt of {} tokens {prompt_s:.2} s; {} tokens decoded at {:.1} tokens a second",
        ids.len(),
        generated.len(),
        steps as f64 / decode_s.max(1e-9)
    );
    Ok(())
}
