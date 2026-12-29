//! Greedy generation with Muse Glimmer 1.5's text model from a checkpoint
//! directory (`config.json`, the safetensors files, `tokenizer.json`), in
//! Meta's INT4 build or in float/BF16 when the embedding table and output head
//! fit the device's storage binding limit (the released 30B BF16 checkpoint
//! exceeds a single 2 GiB binding; use Meta's INT4 build for it):
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example muse_generate -- \
//!   DIR ("PROMPT" | --prompt-file PATH) [NEW_TOKENS] [--draft DRAFT_DIR] [--profile] [--block]
//! ```
//!
//! It prints the continuation, the load time, the time to read the prompt and
//! the decode speed. The prompt is encoded as it is, without a chat template;
//! generation stops at an end-of-sequence token of the config or after
//! `NEW_TOKENS` (32 by default). Greedy decoding needs no softcap, since the cap
//! keeps the order of the logits. With `--profile` it also prints the GPU time
//! of each kernel, for the prompt and for a decode step; the timestamps cost
//! some speed, so take the speeds from a run without it.
//!
//! With `--draft DRAFT_DIR` it loads the DFlash-2 draft head from `DRAFT_DIR`,
//! runs real draft-and-verify speculative decoding through [`Conversations`],
//! reports tokens offered, tokens accepted, acceptance rate, speed with and
//! without the draft head, and verifies that greedy output matches token for
//! token.
//!
//! With `--block` it reads up to the first 16 new tokens again in one pass, as a
//! check of a block of drafted tokens does, prints how long such a pass takes,
//! and how many of the tokens it predicts are those of the decoding one by one.
//! It needs at least 2 generated tokens.

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    wgpu, ComputeEngine, DType, KernelTimes, KernelTiming, UnifiedTensor, WgpuContext, PAGE,
};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_draft::DraftedMuse;
use ferrotensor_graph::paged::{CacheLimits, Conversations, Drafter, PagedModel, Part, Wanted};
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::tokenizer::Tokenizer;
use ferrotensor_loader::WeightsContext;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: muse_generate DIR (PROMPT | --prompt-file PATH) [NEW_TOKENS] [--draft DRAFT_DIR] [--profile] [--block]";

/// Tokens of the pass `--block` times.
const BLOCK: usize = 16;

/// Maximum tokens per paged prefill chunk (stays well within logits/scratch limits).
const PREFILL_CHUNK: usize = 1024;

struct CliArgs {
    dir: PathBuf,
    prompt: String,
    new_tokens: usize,
    draft_dir: Option<PathBuf>,
    profile: bool,
    block: bool,
}

fn parse_args() -> Result<CliArgs, Box<dyn std::error::Error>> {
    let mut profile = false;
    let mut block = false;
    let mut draft_dir = None;
    let mut prompt_file = None;
    let mut positional = Vec::new();
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--profile" => profile = true,
            "--block" => block = true,
            "--draft" => {
                let path = iter.next().ok_or(USAGE)?;
                draft_dir = Some(PathBuf::from(path));
            }
            "--prompt-file" => {
                let path = iter.next().ok_or(USAGE)?;
                prompt_file = Some(PathBuf::from(path));
            }
            _ => positional.push(arg),
        }
    }
    let (dir, prompt, new_tokens) = if let Some(path) = prompt_file {
        let [dir, rest @ ..] = &positional[..] else {
            return Err(USAGE.into());
        };
        let n = match rest {
            [] => 32,
            [n] => n.parse()?,
            _ => return Err(USAGE.into()),
        };
        (PathBuf::from(dir), std::fs::read_to_string(&path)?, n)
    } else {
        let [dir, prompt, rest @ ..] = &positional[..] else {
            return Err(USAGE.into());
        };
        let n = match rest {
            [] => 32,
            [n] => n.parse()?,
            _ => return Err(USAGE.into()),
        };
        (PathBuf::from(dir), prompt.clone(), n)
    };
    Ok(CliArgs {
        dir,
        prompt,
        new_tokens,
        draft_dir,
        profile,
        block,
    })
}

/// The index of the largest value of each row of `logits`, found on the GPU, so
/// that the logits are not read back.
fn argmax(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    logits: &Tensor,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let shape = &logits.data.shape;
    let rows = shape.iter().product::<usize>() / shape.last().copied().unwrap_or(1).max(1);
    let best = UnifiedTensor::empty(ctx, &[rows]);
    engine.argmax_rows(ctx, &logits.data, &best);
    // The kernel writes `u32`, which the readback hands over as f32 bits.
    let bits = pollster::block_on(best.to_vec(ctx))?;
    Ok(bits.into_iter().map(f32::to_bits).collect())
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

struct DraftRun {
    generated: Vec<u32>,
    prompt_s: f64,
    decode_s: f64,
    rounds: usize,
    offered: usize,
    accepted: usize,
}

fn run_drafted(
    ctx: &Arc<WgpuContext>,
    engine: &Arc<ComputeEngine>,
    model: MuseModel,
    draft_dir: &PathBuf,
    ids: &[u32],
    new_tokens: usize,
    eos: &[u32],
) -> Result<(DraftRun, MuseModel), Box<dyn std::error::Error>> {
    let (d_config, d_cfg) = load_draft_config(&draft_dir.join("config.json"))?;
    let mut d_weights = WeightsContext::new();
    d_weights.load_model_dir(draft_dir)?;
    let draft = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &d_weights, d_config)
        .build_muse_draft(&d_cfg)?;
    let drafted = DraftedMuse::new(model, draft)?;

    let total = ids
        .len()
        .checked_add(new_tokens)
        .and_then(|n| n.checked_add(drafted.block()))
        .and_then(|n| n.checked_add(1))
        .ok_or("sequence length overflow")?;
    let shapes = drafted.layer_shapes()?;
    let bytes_per_page: u64 = shapes
        .iter()
        .map(|s| 2 * (PAGE * s.kv_heads * s.head_dim * DType::FP32.size_bytes()) as u64)
        .sum();
    let pages_needed = (total.div_ceil(PAGE) as u64).saturating_add(4);
    let cache_bytes = pages_needed
        .saturating_mul(bytes_per_page)
        .max(64 * 1024 * 1024);
    let chunk = PREFILL_CHUNK.min(total).max(drafted.block());

    let mut convs = Conversations::new(
        &drafted,
        engine,
        CacheLimits {
            bytes: cache_bytes,
            context: total,
            chunk,
            dtype: DType::FP32,
            max_states: None,
        },
    )?;
    let mut seq = convs
        .begin(engine, ids, total)
        .map_err(|e| format!("paged cache refused sequence: {e:?}"))?
        .sequence;

    let t_prompt = Instant::now();
    let mut last_logits = None;
    let mut offset = 0;
    while offset < ids.len() {
        let end = (offset + chunk).min(ids.len());
        let wanted = if end == ids.len() {
            Wanted::Last
        } else {
            Wanted::None
        };
        let slice = &ids[offset..end];
        last_logits = convs.run(
            &drafted,
            engine,
            &mut [Part {
                sequence: &mut seq,
                ids: slice,
                logits: wanted,
            }],
        )?;
        convs.advance(&mut seq, slice)?;
        offset = end;
    }
    let first_logits = last_logits.ok_or("prefill returned no logits")?;
    let mut next = argmax(ctx, engine, &first_logits)?[0];
    let prompt_s = t_prompt.elapsed().as_secs_f64();

    if new_tokens == 0 {
        convs.finish(seq);
        return Ok((
            DraftRun {
                generated: Vec::new(),
                prompt_s,
                decode_s: 0.0,
                rounds: 0,
                offered: 0,
                accepted: 0,
            },
            drafted.muse,
        ));
    }

    let mut generated = vec![next];
    let (mut rounds, mut offered, mut accepted_total) = (0usize, 0usize, 0usize);
    let t_decode = Instant::now();
    while generated.len() < new_tokens && !eos.contains(&next) {
        let remaining = new_tokens - generated.len();
        if remaining == 1 {
            let logits = convs
                .run(
                    &drafted,
                    engine,
                    &mut [Part {
                        sequence: &mut seq,
                        ids: &[next],
                        logits: Wanted::Last,
                    }],
                )?
                .ok_or("decode step returned no logits")?;
            let pred = argmax(ctx, engine, &logits)?[0];
            convs.advance(&mut seq, &[next])?;
            generated.push(pred);
            break;
        }
        let pass = convs.draft(&drafted, engine, &mut [(&mut seq, next)])?;
        let proposals = if pass.tensors.is_empty() {
            Vec::new()
        } else {
            let mut read = Vec::with_capacity(pass.tensors.len());
            for t in &pass.tensors {
                read.push(pollster::block_on(t.to_vec(ctx))?);
            }
            pass.choose(&drafted, &[next], &read)
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        let mut verify = Vec::with_capacity(1 + proposals.len());
        verify.push(next);
        for p in proposals.iter().take(remaining) {
            verify.push(p.id);
        }
        let k = verify.len() - 1;
        let logits = convs
            .run(
                &drafted,
                engine,
                &mut [Part {
                    sequence: &mut seq,
                    ids: &verify,
                    logits: Wanted::All,
                }],
            )?
            .ok_or("verification step returned no logits")?;
        let preds = argmax(ctx, engine, &logits)?;
        let mut accepted = 0usize;
        while accepted < k && preds[accepted] == verify[accepted + 1] {
            accepted += 1;
        }
        convs.advance(&mut seq, &verify[..=accepted])?;
        rounds += 1;
        offered += k;
        accepted_total += accepted;
        for &tok in &verify[1..=accepted] {
            generated.push(tok);
            if eos.contains(&tok) || generated.len() >= new_tokens {
                next = tok;
                break;
            }
        }
        if generated.len() < new_tokens && !eos.contains(&next) {
            let bonus = preds[accepted];
            generated.push(bonus);
            next = bonus;
        }
    }
    let decode_s = t_decode.elapsed().as_secs_f64();
    convs.finish(seq);
    Ok((
        DraftRun {
            generated,
            prompt_s,
            decode_s,
            rounds,
            offered,
            accepted: accepted_total,
        },
        drafted.muse,
    ))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_args()?;
    let timing = if cli.profile {
        KernelTiming::On
    } else {
        KernelTiming::Off
    };
    let ctx = Arc::new(pollster::block_on(WgpuContext::try_new_with_timing(
        wgpu::PowerPreference::HighPerformance,
        false,
        timing,
    ))?);
    if cli.profile && ctx.kernel_timing_mode().is_none() {
        eprintln!("this adapter has no timestamp queries: kernel times not measured");
    }
    let engine = Arc::new(ComputeEngine::new(&ctx));
    let started = Instant::now();
    let (config, muse) = load_muse_config(&cli.dir.join("config.json"))?;
    // Before the weights, so that a prompt it cannot encode fails at once.
    let tokenizer = Tokenizer::from_file(cli.dir.join("tokenizer.json"))?;
    let ids = tokenizer.encode(&cli.prompt)?;
    if ids.is_empty() {
        return Err("the prompt has no tokens".into());
    }
    let eos = config.eos_token_ids.clone();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&cli.dir)?;
    let model =
        Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config).build_muse(&muse)?;
    let load_s = started.elapsed().as_secs_f64();

    let total_seq = ids
        .len()
        .checked_add(cli.new_tokens)
        .and_then(|n| n.checked_add(1))
        .ok_or("sequence length overflow")?;
    let cache = model.new_kv_cache(&ctx, total_seq);
    let before_prompt = ctx.kernel_times();
    let t = Instant::now();
    let out = model.forward_last_row(&ctx, &engine, &ids, 0, Some(&cache))?;
    let first_token = argmax(&ctx, &engine, &out)?[0];
    let prompt_s = t.elapsed().as_secs_f64();
    let after_prompt = ctx.kernel_times();

    let mut generated = Vec::new();
    let t = Instant::now();
    if cli.new_tokens > 0 {
        let mut next = first_token;
        generated.push(next);
        while generated.len() < cli.new_tokens && !eos.contains(&next) {
            let pos = ids.len() + generated.len() - 1;
            let out = model.forward_last_row(&ctx, &engine, &[next], pos, Some(&cache))?;
            next = argmax(&ctx, &engine, &out)?[0];
            generated.push(next);
        }
    }
    let decode_s = t.elapsed().as_secs_f64();
    let steps = generated.len().saturating_sub(1);
    let baseline_rate = if steps > 0 {
        format!("{:.1} tokens a second", steps as f64 / decode_s.max(1e-9))
    } else {
        "not measured".to_string()
    };

    println!("{}", tokenizer.decode(&generated)?);
    eprintln!(
        "load {load_s:.1} s; prompt of {} tokens {prompt_s:.2} s; {} tokens decoded ({baseline_rate})",
        ids.len(),
        generated.len(),
    );
    if ctx.kernel_timing_mode().is_some() {
        let prompt_times = after_prompt.since(&before_prompt);
        print_kernels("the prompt", &prompt_times, 1, prompt_s);
        if steps > 0 {
            let decode_times = ctx.kernel_times().since(&after_prompt);
            print_kernels("a decode step", &decode_times, steps, decode_s);
        }
    }
    if cli.block {
        if generated.len() < 2 {
            return Err("--block needs at least 2 generated tokens".into());
        }
        let tokens = &generated[..generated.len().min(BLOCK + 1) - 1];
        let pass = || -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            let out = model.forward(&ctx, &engine, tokens, ids.len(), Some(&cache))?;
            argmax(&ctx, &engine, &out)
        };
        // The first pass compiles the kernels of this height.
        let predicted = pass()?;
        let same = predicted
            .iter()
            .zip(&generated[1..])
            .filter(|(a, b)| a == b)
            .count();
        const PASSES: usize = 20;
        let before = ctx.kernel_times();
        let t = Instant::now();
        for _ in 0..PASSES {
            pass()?;
        }
        let pass_s = t.elapsed().as_secs_f64();
        eprintln!(
            "a pass of {} tokens {:.2} ms; it predicts {same} of the {} tokens decoded one by one",
            tokens.len(),
            pass_s * 1e3 / PASSES as f64,
            tokens.len()
        );
        if ctx.kernel_timing_mode().is_some() {
            let times = ctx.kernel_times().since(&before);
            print_kernels("such a pass", &times, PASSES, pass_s);
        }
    }
    if let Some(draft_dir) = cli.draft_dir {
        // Free the contiguous KV cache before allocating the paged cache.
        drop(cache);
        let (run, model) =
            run_drafted(&ctx, &engine, model, &draft_dir, &ids, cli.new_tokens, &eos)?;
        let draft_steps = run.generated.len().saturating_sub(1);
        let draft_rate = if draft_steps > 0 {
            format!(
                "{:.1} tokens a second",
                draft_steps as f64 / run.decode_s.max(1e-9)
            )
        } else {
            "not measured".to_string()
        };
        let accept_str = if run.offered > 0 {
            format!("{:.1}%", 100.0 * run.accepted as f64 / run.offered as f64)
        } else {
            "not measured".to_string()
        };
        let per_round_str = if run.rounds > 0 {
            format!(
                "{:.2} tokens/round",
                (run.accepted + run.rounds) as f64 / run.rounds as f64
            )
        } else {
            "not measured".to_string()
        };
        eprintln!(
            "draft: prompt {:.2} s; {} rounds, {} tokens offered, {} tokens accepted ({accept_str}), {per_round_str}; {draft_rate} (baseline {baseline_rate})",
            run.prompt_s, run.rounds, run.offered, run.accepted
        );
        if run.generated != generated {
            let idx = run
                .generated
                .iter()
                .zip(&generated)
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| run.generated.len().min(generated.len()));
            let draft_tok = run.generated.get(idx).copied();
            let base_tok = generated.get(idx).copied();
            let gen_prefix = &generated[..idx.min(generated.len())];
            let diag_cache = model.new_kv_cache(&ctx, ids.len() + gen_prefix.len() + 1);
            // Replay the exact baseline prefill + single-token decode path so the diagnostic
            // uses the same kernel path as the baseline run.
            let mut out = model.forward_last_row(&ctx, &engine, &ids, 0, Some(&diag_cache))?;
            for (step, &tok) in gen_prefix.iter().enumerate() {
                out = model.forward_last_row(
                    &ctx,
                    &engine,
                    &[tok],
                    ids.len() + step,
                    Some(&diag_cache),
                )?;
            }
            let mut row = pollster::block_on(out.data.to_vec(&ctx))?;
            model.cap_logits(&mut row);
            if let Some(nan_tok) = row.iter().position(|v| v.is_nan()) {
                return Err(format!(
                    "drafted greedy output differed from baseline at token {idx} \
                     (draft={draft_tok:?}, baseline={base_tok:?}, lens {} vs {}; \
                     baseline diagnostic logit at token {nan_tok} is NaN)",
                    run.generated.len(),
                    generated.len(),
                )
                .into());
            }
            let mut best1 = (0usize, f32::NEG_INFINITY);
            let mut best2 = (0usize, f32::NEG_INFINITY);
            for (tok, &val) in row.iter().enumerate() {
                if val > best1.1 {
                    best2 = best1;
                    best1 = (tok, val);
                } else if val > best2.1 {
                    best2 = (tok, val);
                }
            }
            let margin = best1.1 - best2.1;
            return Err(format!(
                "drafted greedy output differed from baseline at token {idx} \
                 (draft={draft_tok:?}, baseline={base_tok:?}, lens {} vs {}; \
                 baseline top-2: token {} ({:.4}) vs token {} ({:.4}), margin {margin:.4e})",
                run.generated.len(),
                generated.len(),
                best1.0,
                best1.1,
                best2.0,
                best2.1,
            )
            .into());
        }
        eprintln!(
            "draft greedy text matches baseline exactly ({} tokens)",
            run.generated.len()
        );
    }
    Ok(())
}
