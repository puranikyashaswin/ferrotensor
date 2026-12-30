//! Greedy generation with Muse Glimmer 1.5's text model from a checkpoint
//! directory (`config.json`, the safetensors files, `tokenizer.json`), such as
//! Meta's INT4 build:
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example muse_generate -- \
//!   DIR ("PROMPT" | --prompt-file PATH) [NEW_TOKENS] [--draft DRAFT_DIR]
//! ```
//!
//! It prints the continuation, the load time, the time to read the prompt and
//! the decode speed. The prompt is encoded as it is, without a chat template;
//! generation stops at an end-of-sequence token of the config or after
//! `NEW_TOKENS` (32 by default). Greedy decoding needs no softcap, since the cap
//! keeps the order of the logits.
//!
//! On a GPU with cooperative matrices the example has the products of several tokens
//! run on them ([`ComputeEngine::enable_inference_coop_quant`]), which rounds their
//! inputs to f16.
//!
//! With `--draft DRAFT_DIR` it then writes the same text again with the DFlash-2
//! draft head of `DRAFT_DIR`: the head proposes a block of tokens, one step of Muse
//! checks them, and those that Muse would have picked are kept. It prints how many
//! tokens were proposed and kept and both speeds, and ends with an error when the
//! two texts differ.

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, PAGE};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse::MuseModel;
use ferrotensor_graph::muse_draft::DraftedMuse;
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, Drafter, PagedModel, Part, Sequence, Wanted,
};
use ferrotensor_loader::draft_config::load_draft_config;
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::tokenizer::Tokenizer;
use ferrotensor_loader::WeightsContext;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str =
    "usage: muse_generate DIR (PROMPT | --prompt-file PATH) [NEW_TOKENS] [--draft DRAFT_DIR]";

/// Most prompt tokens in one step over the cache in pages.
const CHUNK: usize = 1024;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Args {
    dir: PathBuf,
    prompt: String,
    new_tokens: usize,
    draft_dir: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let (mut draft_dir, mut prompt_file, mut positional) = (None, None, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        // Anything else is the prompt, also when it starts with a dash.
        match arg.as_str() {
            "--draft" => draft_dir = Some(PathBuf::from(args.next().ok_or(USAGE)?)),
            "--prompt-file" => prompt_file = Some(args.next().ok_or(USAGE)?),
            _ => positional.push(arg),
        }
    }
    let mut positional = positional.into_iter();
    let dir = positional.next().ok_or(USAGE)?.into();
    let prompt = match prompt_file {
        Some(path) => std::fs::read_to_string(path)?,
        None => positional.next().ok_or(USAGE)?,
    };
    let new_tokens = positional.next().map_or(Ok(32), |n| n.parse())?;
    if positional.next().is_some() {
        return Err(USAGE.into());
    }
    Ok(Args {
        dir,
        prompt,
        new_tokens,
        draft_dir,
    })
}

/// A device and its kernels.
struct Gpu {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
}

impl Gpu {
    /// The index of the largest value of each row of `logits`, found on the GPU, so
    /// that the logits are not read back.
    fn argmax(&self, logits: &Tensor) -> Result<Vec<u32>> {
        let shape = &logits.data.shape;
        let rows = shape.iter().product::<usize>() / shape.last().copied().unwrap_or(1).max(1);
        let best = UnifiedTensor::empty(&self.ctx, &[rows]);
        self.engine.argmax_rows(&self.ctx, &logits.data, &best);
        // The kernel writes `u32`, which the readback hands over as f32 bits.
        let bits = pollster::block_on(best.to_vec(&self.ctx))?;
        Ok(bits.into_iter().map(f32::to_bits).collect())
    }
}

/// A greedy continuation and what it took.
#[derive(Default)]
struct Run {
    tokens: Vec<u32>,
    prompt_s: f64,
    decode_s: f64,
    /// Tokens that the draft head proposed, and those of them that were kept.
    proposed: usize,
    kept: usize,
}

impl Run {
    /// The tokens after the first per second of decoding.
    fn speed(&self) -> String {
        match self.tokens.len() {
            0 | 1 => "speed not measured".to_string(),
            n => format!("{:.1} tokens a second", (n - 1) as f64 / self.decode_s),
        }
    }
}

/// What decides when a text ends.
struct Until<'a> {
    new_tokens: usize,
    eos: &'a [u32],
}

impl Until<'_> {
    fn ended(&self, tokens: &[u32]) -> bool {
        let last = tokens.last();
        tokens.len() >= self.new_tokens || last.is_some_and(|last| self.eos.contains(last))
    }

    /// Adds what a step picked after the last of `tokens` and after each of the tokens
    /// `proposed` behind it, up to the first wrong proposal or the end of the text.
    /// Returns how many proposals stand in the text now.
    fn add(&self, tokens: &mut Vec<u32>, proposed: &[u32], picked: &[u32]) -> usize {
        let mut kept = 0;
        for (i, &token) in picked.iter().enumerate() {
            tokens.push(token);
            let right = proposed.get(i) == Some(&token);
            kept += usize::from(right);
            if !right || self.ended(tokens) {
                break;
            }
        }
        kept
    }
}

/// A cache in pages for one text of up to `total` tokens.
fn cache(gpu: &Gpu, model: &dyn PagedModel, total: usize) -> Result<Conversations> {
    let page: usize = model
        .layer_shapes()?
        .iter()
        .map(|l| 2 * PAGE * l.kv_heads * l.head_dim * DType::FP32.size_bytes())
        .sum();
    let limits = CacheLimits {
        // A sliding layer holds pages for a chunk beside those of its window.
        bytes: ((total + CHUNK).div_ceil(PAGE) + 2) as u64 * page as u64,
        context: total,
        chunk: CHUNK,
        dtype: DType::FP32,
        max_states: None,
    };
    Ok(Conversations::new(model, &gpu.engine, limits)?)
}

/// Reads `prompt` into a new sequence for up to `total` tokens, in steps of [`CHUNK`], and
/// returns it with the logits of its last token.
fn read_prompt(
    gpu: &Gpu,
    model: &dyn PagedModel,
    cache: &mut Conversations,
    prompt: &[u32],
    total: usize,
) -> Result<(Sequence, Tensor)> {
    let begin = cache.begin(&gpu.engine, prompt, total);
    let mut sequence = begin
        .map_err(|e| format!("the cache refused the prompt: {e:?}"))?
        .sequence;
    let mut last = None;
    for ids in prompt.chunks(CHUNK) {
        let part = Part {
            sequence: &mut sequence,
            ids,
            logits: Wanted::Last,
        };
        last = cache.run(model, &gpu.engine, &mut [part])?;
        cache.advance(&mut sequence, ids)?;
    }
    Ok((sequence, last.ok_or("the prompt has no tokens")?))
}

/// The greedy text after `prompt`: one token a step, or with `drafter` a block of
/// proposals and then a step that checks them.
fn decode(
    gpu: &Gpu,
    model: &dyn PagedModel,
    drafter: Option<&dyn Drafter>,
    prompt: &[u32],
    until: &Until<'_>,
) -> Result<Run> {
    let engine = &gpu.engine;
    // A block more than the text, so that the head drafts up to its end.
    let total = prompt.len() + until.new_tokens + drafter.map_or(0, Drafter::block);
    let mut cache = cache(gpu, model, total)?;
    let mut run = Run::default();
    let started = Instant::now();
    let (mut sequence, logits) = read_prompt(gpu, model, &mut cache, prompt, total)?;
    let first = gpu.argmax(&logits)?[0];
    run.prompt_s = started.elapsed().as_secs_f64();

    let started = Instant::now();
    if until.new_tokens > 0 {
        run.tokens.push(first);
    }
    while !until.ended(&run.tokens) {
        let last = run.tokens[run.tokens.len() - 1];
        let mut proposed = Vec::new();
        if let Some(drafter) = drafter {
            let pass = cache.draft(drafter, engine, &mut [(&mut sequence, last)])?;
            let mut read = Vec::with_capacity(pass.tensors.len());
            for tensor in &pass.tensors {
                read.push(pollster::block_on(tensor.to_vec(&gpu.ctx))?);
            }
            proposed = pass.choose(drafter, &read).concat();
            // The step gives one token more than it keeps of the proposals.
            proposed.truncate(until.new_tokens - run.tokens.len() - 1);
        }
        let ids = [&[last], &proposed[..]].concat();
        let part = Part {
            sequence: &mut sequence,
            ids: &ids,
            logits: Wanted::All,
        };
        let logits = cache.run(model, engine, &mut [part])?;
        let picked = gpu.argmax(&logits.ok_or("the step gave no logits")?)?;
        let before = run.tokens.len();
        run.proposed += proposed.len();
        run.kept += until.add(&mut run.tokens, &proposed, &picked);
        // The last of them has not gone through a step yet.
        cache.advance(&mut sequence, &ids[..run.tokens.len() - before])?;
    }
    run.decode_s = started.elapsed().as_secs_f64();
    cache.finish(sequence);
    Ok(run)
}

/// Where the two texts part, and how close the two best tokens of Muse are there: steps of
/// one row and of several can round differently, which decides a near tie.
fn difference(
    gpu: &Gpu,
    model: &MuseModel,
    prompt: &[u32],
    [alone, drafted]: [&[u32]; 2],
) -> Result<String> {
    let same = alone
        .iter()
        .zip(drafted)
        .take_while(|(a, b)| a == b)
        .count();
    let ids = [prompt, &alone[..same]].concat();
    let mut cache = cache(gpu, model, ids.len())?;
    let (_, logits) = read_prompt(gpu, model, &mut cache, &ids, ids.len())?;
    let mut logits = pollster::block_on(logits.data.to_vec(&gpu.ctx))?;
    model.cap_logits(&mut logits);
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let best: Vec<String> = order
        .iter()
        .take(2)
        .map(|&token| format!("token {token} at {:.4}", logits[token]))
        .collect();
    Ok(format!(
        "the text with the draft head differs from new token {same} on: {:?} and not {:?}; the best there are {}",
        drafted.get(same),
        alone.get(same),
        best.join(" and ")
    ))
}

fn load_drafted(gpu: &Gpu, model: MuseModel, dir: &Path) -> Result<DraftedMuse> {
    let (config, draft) = load_draft_config(&dir.join("config.json"))?;
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir)?;
    let draft = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse_draft(&draft)?;
    Ok(DraftedMuse::new(model, draft)?)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let (config, muse) = load_muse_config(&args.dir.join("config.json"))?;
    // Before the weights, so that a prompt it cannot encode fails at once.
    let tokenizer = Tokenizer::from_file(args.dir.join("tokenizer.json"))?;
    let prompt = tokenizer.encode(&args.prompt)?;
    if prompt.is_empty() {
        return Err("the prompt has no tokens".into());
    }
    let most = config.max_position_embeddings.unwrap_or(usize::MAX);
    if args.new_tokens > most.saturating_sub(prompt.len()) {
        return Err(format!(
            "a prompt of {} tokens and {} new ones are more than the {most} positions of the model",
            prompt.len(),
            args.new_tokens
        )
        .into());
    }
    let eos = config.eos_token_ids.clone();
    let until = Until {
        new_tokens: args.new_tokens,
        eos: &eos,
    };

    let ctx = Arc::new(pollster::block_on(WgpuContext::try_new())?);
    let engine = Arc::new(ComputeEngine::new(&ctx));
    // The prompt and the blocks of proposals run on cooperative matrices where the device
    // has them. A step over the cache repeats on the f32 kernels what is too large for f16.
    engine.enable_inference_coop_quant();
    let gpu = Gpu { ctx, engine };
    let started = Instant::now();
    let mut weights = WeightsContext::new();
    weights.load_model_dir(&args.dir)?;
    let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .build_muse(&muse)?;
    eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());

    let alone = decode(&gpu, &model, None, &prompt, &until)?;
    println!("{}", tokenizer.decode(&alone.tokens)?);
    eprintln!(
        "prompt of {} tokens in {:.2} s, {} new tokens, {}",
        prompt.len(),
        alone.prompt_s,
        alone.tokens.len(),
        alone.speed()
    );
    let Some(dir) = args.draft_dir else {
        return Ok(());
    };
    let model = load_drafted(&gpu, model, &dir)?;
    let drafted = decode(&gpu, &model, Some(&model), &prompt, &until)?;
    eprintln!(
        "with the draft head: prompt in {:.2} s, {} of {} proposed tokens kept, {}",
        drafted.prompt_s,
        drafted.kept,
        drafted.proposed,
        drafted.speed()
    );
    if drafted.tokens != alone.tokens {
        let texts = [&alone.tokens[..], &drafted.tokens];
        return Err(difference(&gpu, &model.muse, &prompt, texts)?.into());
    }
    eprintln!("the two texts are the same");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Until;

    #[test]
    fn a_proposal_counts_as_kept_only_when_it_stands_in_the_text() {
        let until = |new_tokens| Until {
            new_tokens,
            eos: &[9],
        };
        // What the text is after a step, and how many proposals it kept.
        let after = |until: Until<'_>, proposed: &[u32], picked: &[u32]| {
            let mut tokens = vec![1];
            let kept = until.add(&mut tokens, proposed, picked);
            (tokens, kept)
        };
        // The second proposal is wrong, and the pick in its place ends the step.
        assert_eq!(
            after(until(32), &[2, 3, 4], &[2, 5, 4, 6]),
            (vec![1, 2, 5], 1)
        );
        // All are right, and the step gives a token more.
        assert_eq!(after(until(32), &[2, 3], &[2, 3, 4]), (vec![1, 2, 3, 4], 2));
        // Right ones behind the end of the text, by its last token and by its length.
        assert_eq!(
            after(until(32), &[2, 9, 4], &[2, 9, 4, 6]),
            (vec![1, 2, 9], 2)
        );
        assert_eq!(after(until(2), &[2, 3, 4], &[2, 3, 4, 6]), (vec![1, 2], 1));
        // No proposal.
        assert_eq!(after(until(32), &[], &[7]), (vec![1, 7], 0));
    }
}
