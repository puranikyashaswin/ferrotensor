//! The greedy token ids of a model for a file of prompts, with the largest
//! log-probabilities of every step: what `scripts/check_gguf.py` compares
//! with llama.cpp and Ollama.
//!
//! The model is loaded and decoded as `ferrotensor generate` does it by
//! default (f16 weights, f16 KV cache, fused projections), but the ids go on
//! past an end-of-text token, and one load serves every prompt.
//!
//! Run with:
//! `cargo run --release -p ferrotensor-trainer --example greedy_ids -- MODEL_DIR PROMPTS.jsonl OUT.jsonl [TOKENS]`
//!
//! A line of PROMPTS is `{"raw": "text"}` for text sent as it is, or
//! `{"chat": ["user turn", "reply", "user turn"], "system": "optional"}` for
//! a conversation in the model's own chat template. A line of OUT holds `text`
//! (the prompt as rendered), `time` (when, in seconds since 1970, for the
//! templates that print the date), `prompt_ids`, `ids`, and `top`, for each id
//! the [`TOP`] largest log-probabilities as `[id, value]`.

use ferrotensor_autograd::no_grad;
use ferrotensor_backend::{ComputeEngine, WgpuContext};
use ferrotensor_graph::family::family_spec;
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::KvCacheDtype;
use ferrotensor_loader::{ModelLoader, Tokenizer, WeightsContext};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Candidates listed per step.
const TOP: usize = 20;

/// A line of the prompt file.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PromptLine {
    raw: Option<String>,
    chat: Option<Vec<String>>,
    system: Option<String>,
}

/// The prompt as text and as the ids `generate` feeds to the model.
fn encode(tokenizer: &Tokenizer, line: &PromptLine) -> Result<(String, Vec<u32>)> {
    let system = line.system.as_deref();
    match (&line.raw, &line.chat) {
        (Some(text), None) if system.is_none() => Ok((text.clone(), tokenizer.encode(text)?)),
        (None, Some(turns)) => {
            let roles = ["user", "assistant"].into_iter().cycle();
            let messages: Vec<(&str, &str)> = system
                .map(|text| ("system", text))
                .into_iter()
                .chain(roles.zip(turns.iter().map(String::as_str)))
                .collect();
            let text = match tokenizer.render_released_messages(&messages)? {
                Some(text) => text,
                None => tokenizer
                    .chat_template_or_chatml()
                    .format_conversation(system, turns),
            };
            Ok((text, tokenizer.encode_conversation(system, turns)?))
        }
        _ => Err("a prompt is {\"raw\": text} or {\"chat\": [turns], \"system\": text}".into()),
    }
}

/// The [`TOP`] largest of the log-probabilities of `logits`, the largest
/// first and the lower id first on a tie, as the argmax of `generate`.
///
/// # Errors
///
/// Fails when `logits` is empty or holds a `NaN` or infinite value, instead of
/// skipping it and writing `null` to JSON.
fn top_log_probabilities(logits: &[f32]) -> Result<Vec<(u32, f64)>> {
    if logits.is_empty() {
        return Err("the model gave no logits".into());
    }
    let mut max = f32::NEG_INFINITY;
    for (id, &l) in logits.iter().enumerate() {
        if !l.is_finite() {
            return Err(format!("non-finite logit {l} at token id {id}").into());
        }
        if l > max {
            max = l;
        }
    }
    let max = max as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!("non-finite log-softmax normalizer ({sum})").into());
    }
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    let by_value = |a: &u32, b: &u32| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    };
    if order.len() > TOP {
        order.select_nth_unstable_by(TOP, by_value);
        order.truncate(TOP);
    }
    order.sort_unstable_by(by_value);
    let log_sum = sum.ln();
    let mut out = Vec::with_capacity(order.len());
    for id in order {
        let lp = logits[id as usize] as f64 - max - log_sum;
        if !lp.is_finite() {
            return Err(format!("non-finite log-probability {lp} at token id {id}").into());
        }
        out.push((id, lp));
    }
    Ok(out)
}

/// The logits after `ids`, of which the first `cached` are in `cache`; the
/// pass runs again on the f32 kernels when f16 staging overflowed in it, as
/// `generate` does it.
fn last_logits(
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    model: &Lfm2Model,
    ids: &[u32],
    cached: usize,
    mut cache: Option<&mut ferrotensor_graph::KVCache>,
) -> Result<Vec<f32>> {
    loop {
        let guarded = engine.coop_matmul_active() || engine.flash_coop_active();
        let before = if guarded {
            pollster::block_on(engine.coop_f16_overflows(ctx))?
        } else {
            0
        };
        let logits = no_grad(|| match cache.as_deref_mut() {
            Some(cache) => model.forward_last_row(engine, &ids[cached..], cached, Some(cache)),
            None => model.forward_head_rows(engine, ids, None, &[(ids.len() - 1) as u32]),
        });
        let row = pollster::block_on(logits.data.to_vec(ctx))?;
        if !guarded || pollster::block_on(engine.coop_f16_overflows(ctx))? == before {
            return Ok(row);
        }
        engine.disable_coop();
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, prompts, out, tokens) = match args.as_slice() {
        [dir, prompts, out] => (Path::new(dir), prompts, out, 64),
        [dir, prompts, out, tokens] => (Path::new(dir), prompts, out, tokens.parse()?),
        _ => return Err("usage: greedy_ids MODEL_DIR PROMPTS.jsonl OUT.jsonl [TOKENS]".into()),
    };
    let config = ModelLoader::load_config(dir.join("config.json"))?;
    let family = family_spec(&config)?;
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let prompts = std::fs::read_to_string(prompts)?
        .lines()
        .map(|line| encode(&tokenizer, &serde_json::from_str(line)?))
        .collect::<Result<Vec<_>>>()?;
    for (_, ids) in &prompts {
        family.check_positions(&config, ids.len() + tokens, "a prompt with its reply of")?;
    }

    let ctx = Arc::new(pollster::block_on(WgpuContext::try_new())?);
    let engine = Arc::new(ComputeEngine::new(&ctx));
    eprintln!("device: {}", ctx.adapter_info());
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir)?;
    let mut model = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config)
        .with_f16_weights(true)
        .build()?;
    model.enable_fused_decode(&engine)?;

    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    for (text, prompt_ids) in &prompts {
        let mut ids = prompt_ids.clone();
        let mut cache = model.new_kv_cache_with(&engine, ids.len() + tokens, KvCacheDtype::F16);
        let mut cached = 0;
        let mut top = Vec::with_capacity(tokens);
        for _ in 0..tokens {
            let row = last_logits(&engine, &ctx, &model, &ids, cached, cache.as_mut())?;
            let best = top_log_probabilities(&row)?;
            cached = ids.len();
            ids.push(best.first().ok_or("the model gave no logits")?.0);
            top.push(best);
        }
        let line = serde_json::json!({
            "text": text, "time": time, "prompt_ids": prompt_ids,
            "ids": ids[prompt_ids.len()..], "top": top,
        });
        writeln!(file, "{line}")?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::top_log_probabilities;

    #[test]
    fn refuses_nan_and_infinite_logits() {
        for (bad, label) in [
            (vec![1.0, f32::NAN, 0.5], "NaN"),
            (vec![1.0, f32::INFINITY, 0.5], "inf"),
            (vec![1.0, f32::NEG_INFINITY, 0.5], "-inf"),
        ] {
            let err = top_log_probabilities(&bad).unwrap_err().to_string();
            assert!(
                err.contains("non-finite") && err.contains("token id 1"),
                "{label}: {err}"
            );
        }
        assert!(top_log_probabilities(&[]).is_err());
    }

    #[test]
    fn finite_logits_return_sorted_finite_log_probabilities() {
        let top = top_log_probabilities(&[1.0, 3.0, 3.0, 0.0]).unwrap();
        assert_eq!(top.len(), 4);
        assert_eq!(top[0].0, 1);
        assert_eq!(top[1].0, 2);
        assert!(top.iter().all(|(_, lp)| lp.is_finite() && *lp <= 0.0));
    }
}
