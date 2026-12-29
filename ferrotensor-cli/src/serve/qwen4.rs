//! The Qwen4 side of `ferrotensor serve`: the chat template with tools, the
//! model kept loaded between requests, and the reuse of the conversation
//! state when a request continues the one before it.
//!
//! A Qwen4 model reads one token at a time into recurrent states and a small
//! KV cache, and neither can step back. So the server keeps the ids it has
//! run (`history`). A request whose prompt starts with all of them runs only
//! the new tokens; any other request starts again from the empty state.

mod prompt_cache;
mod template;

use super::format::SpecialTag;
use super::load::Released;
use super::many::{Asked, Desk, Floor, Shares};
use super::{
    max_states_for, model_name, pooled_buffer_cap, send_api_error, start_listener, ApiError,
    ApiResult, ChatRequest, Counter, Defaults, IdGenerator, Job, JobSocket, ReplyIds,
    ReplyTransport, ServeArgs, Template, CLIENT_CHECK_TOKENS, DRIVER_RESERVE_BYTES,
    MIN_POOLED_BUFFERS, PROMPT_CHUNK, QUEUE_DEPTH,
};
use crate::qwen4_run::{
    self, build_run, ChatIds, Qwen4Input, Run, SlotsArg, Watcher, CLOSING_TOKENS,
};
use crate::reply_text::stable_tail;
use crate::{unmet, KvCacheDtype, Result};
use ferrotensor_backend::{ComputeEngine, DType, WgpuContext};
use ferrotensor_graph::paged::{CacheLimits, Conversations, Drafter, PagedModel};
use ferrotensor_graph::qwen4::{Qwen4Model, Qwen4PagedModel, Qwen4PagedOptions, Trace};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use ferrotensor_loader::{Sampler, Tokenizer};
use prompt_cache::{mib, system_block_end, PromptCache};
use serde::Deserialize;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::{Duration, Instant};
use template::{Json, Piece, ReplyParser, CALL_CLOSE, CALL_OPEN};

pub(super) use template::Schemas;

/// Prompt tokens run between two looks at the machine, at the connection and
/// at the clock when `--prefill-chunk` is 1. The same count as
/// `GOVERN_EVERY`, so that the pool of experts is looked at as often as in
/// `chat`. Above 1 the slice is one chunk.
const PREFILL_SLICE: usize = 8;

/// How long a streamed reply may stay silent while the prompt runs before
/// the server sends an SSE comment, which clients ignore and proxies and
/// timeouts see as life.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

/// The fields of a request body whose order matters to the template.
#[derive(Deserialize)]
struct Body {
    messages: Vec<Json>,
    #[serde(default)]
    tools: Option<Vec<Json>>,
    #[serde(default)]
    tool_choice: Option<Json>,
}

/// The prompt of a request in the Qwen4 template, and the types its tools
/// declare for their parameters.
pub(super) fn prompt(body: &[u8]) -> ApiResult<(String, Schemas)> {
    let parsed: Body = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid(format!("the messages or tools are not valid: {e}")))?;
    let choice = match &parsed.tool_choice {
        None | Some(Json::Null) => "auto",
        Some(Json::String(choice)) => choice.as_str(),
        Some(Json::Object(_)) => {
            return Err(ApiError::invalid(
                "tool_choice object is not supported: the model cannot be held to a call; use \"auto\" or \"none\"",
            ));
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "tool_choice must be \"auto\" or \"none\"",
            ));
        }
    };
    let tools = match choice {
        "none" => Vec::new(),
        "auto" => parsed.tools.unwrap_or_default(),
        other => {
            return Err(ApiError::invalid(format!(
                "tool_choice {other:?} is not supported: the model cannot be held to a call; use \"auto\" or \"none\""
            )));
        }
    };
    let text = template::render(&parsed.messages, &tools).map_err(ApiError::invalid)?;
    Ok((text, Schemas::from_tools(&tools)))
}

/// What a file of the prompt cache belongs to: the model files and the flags
/// that change the logits. A state saved under another tag is never loaded.
fn cache_tag(
    input: &Qwen4Input,
    args: &ServeArgs,
    config: &ferrotensor_loader::qwen4_config::Qwen4Config,
) -> Result<String> {
    let (Qwen4Input::Pack(path) | Qwen4Input::Dir(path)) = input;
    let sidecar = match qwen4_run::sidecar_path(input, &args.qwen4) {
        Some(file) => file_stamp(&file)?,
        None => "none".to_owned(),
    };
    Ok(format!(
        "ferrotensor {} model {} sidecar {sidecar} hyper_q4 {} f32 {} skip {} experts {:?} indexer {}",
        env!("CARGO_PKG_VERSION"),
        file_stamp(path)?,
        args.qwen4.hyper_q4,
        args.model.f32_weights,
        args.qwen4.skip_experts,
        args.qwen4.experts_per_token,
        args.qwen4.context > config.dense_tokens(),
    ))
}

/// The path, size and modification time of a file, which change when the
/// file does.
fn file_stamp(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)?;
    let seconds = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    Ok(format!("{}:{}:{seconds}", path.display(), meta.len()))
}

/// What to do with the model state for a new prompt.
#[derive(Debug, PartialEq, Eq)]
enum Reuse {
    /// Run the tokens from this index on.
    Extend(usize),
    /// Clear the state and run the whole prompt.
    Reset,
}

/// Whether `ids` continues `history`: the state is kept only when the prompt
/// starts with every token the model has run and adds at least one more (the
/// reply is sampled from the logits of the last prompt token).
fn plan_reuse(history: &[u32], ids: &[u32]) -> Reuse {
    if ids.len() > history.len() && ids.starts_with(history) {
        Reuse::Extend(history.len())
    } else {
        Reuse::Reset
    }
}

/// Checks that a prompt of `prompt_len` tokens leaves room in a sequence of
/// `positions` for one reply token and the end of its turn.
///
/// # Errors
/// A 400 with the code `context_length_exceeded` and the token count.
fn fit_prompt(positions: usize, prompt_len: usize) -> ApiResult<()> {
    let spare = 1 + CLOSING_TOKENS;
    if prompt_len + spare > positions {
        return Err(ApiError::invalid(format!(
            "This model's maximum context length is {positions} tokens. However, your messages resulted in {prompt_len} tokens (a reply needs room for {spare} more). Please reduce the length of the messages."
        ))
        .with_code("context_length_exceeded"));
    }
    Ok(())
}

/// The name `/v1/models` lists for a pack: the file name without `.ft.gguf`
/// and without the `-q4` of the bit width.
fn pack_name(pack: &Path) -> String {
    let name = pack.file_name().map_or_else(
        || pack.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    let name = name
        .strip_suffix(".ft.gguf")
        .or_else(|| name.strip_suffix(".gguf"))
        .unwrap_or(&name);
    name.strip_suffix("-q4").unwrap_or(name).to_owned()
}

/// The ids of the two tags that open and close a tool call; the tokenizer
/// drops them when it decodes, and the parser needs them.
#[derive(Debug, Clone, Copy)]
struct CallTags {
    open: u32,
    close: u32,
}

/// Whether any streaming-only Qwen4 flag forces the single-conversation path.
fn has_streaming_only_flags(args: &ServeArgs) -> bool {
    args.prompt_cache.is_some()
        || args.qwen4.skip_experts != 0.0
        || args.qwen4.experts_per_token.is_some()
        || args.qwen4.read_ahead() != crate::ReadAheadArg::Off
}

/// Rejects `serve` flags that `qwen4_moe` models do not support.
pub(super) fn validate_args(args: &ServeArgs) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for qwen4_moe models"));
    }
    qwen4_run::reject_unsupported_model_only(&args.model)?;
    if has_streaming_only_flags(args) && args.kv_cache.f32_kv_cache {
        return Err(unmet(
            "--f32-kv-cache is not supported for streaming qwen4_moe serve",
        ));
    }
    if args.max_context_set || args.max_context != 4096 {
        return Err(unmet(
            "--max-context is not supported for qwen4_moe models; use --context",
        ));
    }
    Ok(())
}

/// Runs the server for a Qwen4 model until the process ends.
///
/// Routes into the multi-conversation paged server whenever all routed experts fit
/// in GPU VRAM and no streaming-only flag is active; otherwise falls back to the
/// single-conversation streaming path.
///
/// # Errors
/// [`crate::Unmet`] for a flag the model does not support; the usual loading errors
/// otherwise.
pub(super) async fn run(args: ServeArgs, input: Qwen4Input, listener: TcpListener) -> Result<()> {
    validate_args(&args)?;
    if args.draft.is_some() {
        return Err(unmet(
            "--draft is not used for qwen4_moe models: the built-in MTP head runs automatically unless --no-draft is passed",
        ));
    }
    let config = qwen4_run::load_config(&input)?;
    let tokenizer = qwen4_run::load_tokenizer(&input)?;
    let sidecar = qwen4_run::sidecar_path(&input, &args.qwen4);
    let gpu = qwen4_run::selected_gpu_memory(&args.qwen4);
    let want_draft = !args.no_draft && config.mtp_layers == 1 && args.max_batch > 1;
    let paged_flags = !has_streaming_only_flags(&args)
        && !matches!(args.qwen4.expert_slots, SlotsArg::Fixed(n) if n > 0 && n < config.experts);
    let fit_bytes = estimate_resident_bytes(
        &input,
        &config,
        args.qwen4.hyper_q4,
        args.model.f32_weights,
        sidecar.as_deref(),
        want_draft,
    )?;
    let name = match &input {
        Qwen4Input::Pack(path) => pack_name(path),
        Qwen4Input::Dir(_) => model_name(&args.model.model),
    };
    let defaults = Defaults::from_args(
        &args.sampling,
        &Released::default(),
        args.max_tokens_cap,
        Template::Qwen4,
    )?;
    if paged_flags && all_experts_fit_vram(fit_bytes, gpu.bytes) {
        return run_paged(
            args, input, config, tokenizer, sidecar, gpu, listener, name, defaults,
        )
        .await;
    }
    if args.kv_cache.f32_kv_cache {
        return Err(unmet(
            "--f32-kv-cache is not supported for streaming qwen4_moe serve",
        ));
    }
    if paged_flags {
        let vram_desc = if gpu.assumed {
            format!(
                "{} MiB assumed VRAM (pass --vram-mib to override)",
                gpu.bytes >> 20
            )
        } else {
            format!("{} MiB reported VRAM", gpu.bytes >> 20)
        };
        eprintln!(
            "qwen4 paged serve: resident weights need ~{:.1} MiB plus reserve, above {vram_desc}; falling back to single-conversation streaming",
            fit_bytes as f64 / (1u64 << 20) as f64,
        );
    }
    let chat = qwen4_run::chat_ids(&tokenizer)?;
    let tags = CallTags {
        open: qwen4_run::single_token(&tokenizer, CALL_OPEN)?,
        close: qwen4_run::single_token(&tokenizer, CALL_CLOSE)?,
    };
    // The whole conversation shares one sequence of at most `--context`
    // tokens.
    let positions = args.qwen4.context;
    let Run {
        ctx,
        engine,
        model,
        watcher,
        trace,
        ..
    } = build_run(
        &input,
        &config,
        positions,
        &args.qwen4,
        !args.model.f32_weights,
        None,
        false,
    )
    .await?;
    if args.qwen4.prefill_chunk() > 1 {
        engine.enable_inference_coop_quant();
    }
    let cache = match &args.prompt_cache {
        Some(dir) => Some(PromptCache::new(
            dir.clone(),
            cache_tag(&input, &args, &config)?,
            args.prompt_cache_files,
            args.prompt_cache_gb,
        )),
        None => None,
    };
    let addr = listener.local_addr()?;
    let (queue, jobs) = sync_channel(QUEUE_DEPTH);
    let counter = Counter::OneByOne(queue);
    let acceptor = start_listener(listener, name.clone(), defaults, counter)?;
    eprintln!("listening on http://{addr}");
    let mut backend = Backend {
        ctx,
        engine,
        model,
        watcher,
        _trace: trace,
        tokenizer,
        chat,
        tags,
        eos: config.eos,
        positions,
        prefill_chunk: args.qwen4.prefill_chunk(),
        history: Vec::new(),
        owes_closing: false,
        cache,
        cache_min: args.prompt_cache_min_tokens,
        ids: IdGenerator::new(name),
        timeout: Duration::from_secs(args.request_timeout),
    };
    while let Ok(job) = jobs.recv() {
        backend.answer(job);
    }
    acceptor
        .join()
        .map_err(|_| "the listener thread panicked")?;
    Ok(())
}

/// Estimates total resident GPU weight bytes for `Qwen4PagedModel` before loading.
fn estimate_resident_bytes(
    input: &Qwen4Input,
    config: &Qwen4Config,
    hyper_q4: bool,
    f32_weights: bool,
    sidecar: Option<&Path>,
    want_draft: bool,
) -> Result<u64> {
    match input {
        Qwen4Input::Pack(path) => {
            let (dense, entry, embed_bytes) =
                qwen4_run::pack_weight_sizes(path, config, hyper_q4, sidecar)?;
            let routed = (config.layers as u64)
                .saturating_mul(config.experts as u64)
                .saturating_mul(entry);
            // `pack.resident_bytes()` already includes non-streamed MTP draft tensors,
            // while `model.embed_tokens.weight` is only uploaded when MTP drafting is active.
            let embed = if want_draft && config.mtp_layers == 1 {
                embed_bytes
            } else {
                0
            };
            Ok(dense.saturating_add(routed).saturating_add(embed))
        }
        Qwen4Input::Dir(_) => Ok(estimate_dir_resident_bytes(config, f32_weights, want_draft)),
    }
}

/// Estimates resident GPU weight bytes for a safetensors directory checkpoint.
fn estimate_dir_resident_bytes(config: &Qwen4Config, f32_weights: bool, want_draft: bool) -> u64 {
    const MAX_FLOAT_GPU_EMBED: u64 = 16 << 20;
    let (h, b) = (config.hidden as u64, if f32_weights { 4u64 } else { 2u64 });
    let draft = u64::from(want_draft && config.mtp_layers == 1);
    let layers = config.layers as u64;
    let total_layers = layers.saturating_add(draft);
    // Routed and shared experts decode into f16 slots for directory checkpoints.
    let expert_f16 = (config.experts as u64)
        .saturating_mul(config.moe_inter as u64)
        .saturating_add(config.shared_inter as u64)
        .saturating_mul(h)
        .saturating_mul(6)
        .saturating_mul(total_layers);
    let vocab_elems = (config.vocab as u64).saturating_mul(h);
    let dense = layers
        .saturating_mul(4)
        .saturating_add(draft.saturating_mul(6))
        .saturating_mul(h)
        .saturating_mul(h)
        .saturating_add(vocab_elems)
        .saturating_mul(b);
    let draft_embed = if draft == 0 {
        0
    } else if vocab_elems <= MAX_FLOAT_GPU_EMBED {
        vocab_elems.saturating_mul(b)
    } else {
        (vocab_elems / 2).saturating_add(vocab_elems.div_ceil(64).saturating_mul(4))
    };
    expert_f16.saturating_add(dense).saturating_add(draft_embed)
}

/// Minimum bytes needed for one page of every layer plus double-buffered states.
fn min_paged_cache_bytes(model: &dyn PagedModel, dtype: DType) -> Result<u64> {
    let kv_min = model
        .layer_shapes()
        .map_err(unmet)?
        .iter()
        .fold(0u64, |acc, s| {
            let kv = (ferrotensor_backend::PAGE as u64)
                .saturating_mul(s.kv_heads as u64)
                .saturating_mul(s.head_dim as u64)
                .saturating_mul(dtype.size_bytes() as u64 * 2);
            acc.saturating_add(kv)
                .saturating_add((s.page_aux_f32 as u64).saturating_mul(4))
        });
    let state_min = model.state_shapes().iter().fold(0u64, |acc, s| {
        let one = (s.values[0] as u64)
            .saturating_add(s.values[1] as u64)
            .saturating_mul(8);
        acc.saturating_add(one)
    });
    Ok(kv_min.saturating_add(state_min))
}

/// Clamps the requested paged cache budget against physical GPU capacity minus loaded
/// weights, driver reserve, and minimum pooled scratch, ensuring room for the minimum
/// runnable cache.
fn clamp_cache_budget(
    requested_bytes: u64,
    gpu_bytes: u64,
    weight_bytes: u64,
    min_cache_bytes: u64,
) -> Result<u64> {
    let available = gpu_bytes
        .saturating_sub(weight_bytes)
        .saturating_sub(DRIVER_RESERVE_BYTES)
        .saturating_sub(MIN_POOLED_BUFFERS);
    if available == 0 || available < min_cache_bytes {
        return Err(unmet(format!(
            "insufficient VRAM for paged cache: weights {:.1} MiB + reserve {:.1} MiB + min pool {:.1} MiB leave {:.1} MiB on {} MiB GPU, below minimum runnable cache {:.1} MiB",
            weight_bytes as f64 / (1u64 << 20) as f64,
            DRIVER_RESERVE_BYTES as f64 / (1u64 << 20) as f64,
            MIN_POOLED_BUFFERS as f64 / (1u64 << 20) as f64,
            available as f64 / (1u64 << 20) as f64,
            gpu_bytes >> 20,
            min_cache_bytes as f64 / (1u64 << 20) as f64,
        )));
    }
    Ok(requested_bytes.min(available))
}

/// Resolves Qwen4 stop tokens (requiring `<|im_end|>`) and optional control markers
/// (warning on stderr if a marker cannot be represented as a single token).
fn resolve_qwen4_markers(
    tokenizer: &Tokenizer,
    eos: u32,
) -> Result<(Vec<u32>, Option<u32>, Vec<SpecialTag>)> {
    let mut stop = vec![eos];
    let im_end = qwen4_run::single_token(tokenizer, "<|im_end|>").map_err(|e| {
        unmet(format!(
            "tokenizer must encode <|im_end|> as a single stop token: {e}"
        ))
    })?;
    if !stop.contains(&im_end) {
        stop.push(im_end);
    }
    let turn = match qwen4_run::single_token(tokenizer, "<|im_start|>") {
        Ok(id) => Some(id),
        Err(e) => {
            eprintln!("warning: qwen4 paged serve: <|im_start|> marker unavailable: {e}");
            None
        }
    };
    let mut special_tags = Vec::new();
    for (tok, text) in [
        (CALL_OPEN, CALL_OPEN),
        (CALL_CLOSE, CALL_CLOSE),
        ("<think>", "<think>"),
        ("</think>", "</think>"),
    ] {
        match qwen4_run::single_token(tokenizer, tok) {
            Ok(id) => special_tags.push(SpecialTag { id, text }),
            Err(e) => {
                eprintln!("warning: qwen4 paged serve: special tag {tok} unavailable: {e}");
            }
        }
    }
    Ok((stop, turn, special_tags))
}

/// Whether all resident weights fit alongside driver context and minimum pooled scratch.
fn all_experts_fit_vram(weight_bytes: u64, gpu_bytes: u64) -> bool {
    weight_bytes
        .saturating_add(DRIVER_RESERVE_BYTES)
        .saturating_add(MIN_POOLED_BUFFERS)
        <= gpu_bytes
}

/// Runs the multi-conversation paged server for a Qwen4 model whose experts fit in VRAM.
#[expect(
    clippy::too_many_arguments,
    reason = "pre-resolved server setup from run()"
)]
async fn run_paged(
    args: ServeArgs,
    input: Qwen4Input,
    config: Qwen4Config,
    tokenizer: Tokenizer,
    sidecar: Option<std::path::PathBuf>,
    gpu: qwen4_run::GpuMemory,
    listener: TcpListener,
    name: String,
    defaults: Defaults,
) -> Result<()> {
    let positions = args.qwen4.context;
    let ctx = Arc::new(
        WgpuContext::try_new_with_timing(
            ferrotensor_backend::wgpu::PowerPreference::HighPerformance,
            false,
            ferrotensor_backend::KernelTiming::Off,
        )
        .await?,
    );
    let engine = Arc::new(ComputeEngine::new(&ctx));
    engine.enable_inference_coop_quant();
    eprintln!("device: {}", ctx.adapter_info());
    let source = qwen4_run::open_source(&input, sidecar.as_deref())?;
    let options = Qwen4PagedOptions {
        f16_weights: !args.model.f32_weights,
        positions,
        q4_hyper: args.qwen4.hyper_q4,
        draft: !args.no_draft && args.max_batch > 1,
        ..Qwen4PagedOptions::default()
    };
    let model = Qwen4PagedModel::load(ctx.clone(), &engine, config.clone(), source, options)
        .map_err(|e| unmet(e.to_string()))?;
    let weight_bytes = model.weight_bytes();
    if !(args.cache_gb > 0.0 && args.cache_gb < 1e6) {
        return Err(unmet("--cache-gb must be above 0"));
    }
    let dtype = match args.kv_cache.dtype() {
        KvCacheDtype::F32 => DType::FP32,
        KvCacheDtype::F16 => DType::FP16,
    };
    let requested_bytes = (args.cache_gb * 1e9) as u64;
    let min_cache_bytes = min_paged_cache_bytes(&model, dtype)?;
    let cache_bytes =
        clamp_cache_budget(requested_bytes, gpu.bytes, weight_bytes, min_cache_bytes)?;
    if cache_bytes < requested_bytes {
        eprintln!(
            "qwen4 paged: clamping cache budget from {:.1} MiB to {:.1} MiB to stay within {} MiB VRAM",
            requested_bytes as f64 / (1u64 << 20) as f64,
            cache_bytes as f64 / (1u64 << 20) as f64,
            gpu.bytes >> 20
        );
    }
    let limits = CacheLimits {
        bytes: cache_bytes,
        context: positions,
        chunk: PROMPT_CHUNK.max(args.prompt_step),
        dtype,
        max_states: Some(max_states_for(args.max_batch, !args.no_keep)),
    };
    let cache = Conversations::new(&model, &engine, limits).map_err(unmet)?;
    let block = model.drafter().map_or(0, Drafter::block);
    let context = cache.limits().context.saturating_sub(block);
    let pool_cap = pooled_buffer_cap(
        (!gpu.assumed).then_some(gpu.bytes),
        weight_bytes,
        limits.bytes,
    );
    ctx.pool.set_max_pooled_bytes(pool_cap);
    eprintln!(
        "qwen4 paged: weights {:.1} MiB, pool cap {:.1} MiB, cache up to {:.1} MiB ({} state places), context {context} tokens{}",
        weight_bytes as f64 / (1u64 << 20) as f64,
        pool_cap as f64 / (1u64 << 20) as f64,
        limits.bytes as f64 / (1u64 << 20) as f64,
        cache.state_places().unwrap_or(0),
        if model.has_mtp() {
            ", MTP drafting on (batch >= 2)"
        } else {
            ""
        }
    );
    let (stop, turn, special_tags) = resolve_qwen4_markers(&tokenizer, config.eos)?;
    let addr = listener.local_addr()?;
    let (queue, asks) = sync_channel::<Asked>(QUEUE_DEPTH);
    let desk = Desk::new(
        queue,
        Arc::new(tokenizer),
        (None, None, turn),
        context,
        IdGenerator::new(name.clone()),
    )
    .with_qwen4(special_tags);
    let mut floor = Floor {
        model: &model,
        ctx: &ctx,
        engine: &engine,
        cache,
        stop,
        shares: Shares {
            conversations: args.max_batch,
            beside_replies: args.prompt_step,
            timeout: Duration::from_secs(args.request_timeout),
        },
        keep: !args.no_keep,
        vocab: config.vocab,
        overflows: 0,
        drafting: None,
    };
    floor.warm_up()?;
    let _acceptor = start_listener(listener, name, defaults, Counter::Many(desk))?;
    eprintln!("listening on http://{addr}");
    floor.run(&asks)
}

/// The loaded model and the tokens it has run.
struct Backend {
    ctx: Arc<WgpuContext>,
    engine: ComputeEngine,
    model: Qwen4Model,
    watcher: Watcher,
    /// Kept so that the trace thread lives as long as the model.
    _trace: Arc<Trace>,
    tokenizer: Tokenizer,
    chat: ChatIds,
    tags: CallTags,
    eos: u32,
    positions: usize,
    /// Prompt tokens that go through a layer together (`--prefill-chunk`).
    prefill_chunk: usize,
    /// The ids the model has run since its last reset, so that its position
    /// is the length of this list.
    history: Vec<u32>,
    /// The last reply ended cleanly and its closing tokens are not run yet.
    owes_closing: bool,
    /// Saved states of the system message of a request, when asked for.
    cache: Option<PromptCache>,
    /// The shortest system message (in tokens) worth a file.
    cache_min: usize,
    ids: IdGenerator,
    timeout: Duration,
}

/// What a reply did, for the log line and the usage numbers.
struct Generated {
    prompt_tokens: usize,
    reused: usize,
    reply_tokens: usize,
    prefill: Duration,
    decode: Duration,
    timed_out: bool,
    client_gone: bool,
}

/// Adapts Qwen4's tool-call reply parser onto the shared HTTP chat reply transport.
struct Output<'a> {
    transport: ReplyTransport<'a>,
    parser: ReplyParser,
}

impl<'a> Output<'a> {
    fn open(
        stream: &'a mut TcpStream,
        request: &'a ChatRequest,
        ids: ReplyIds,
    ) -> io::Result<Self> {
        Ok(Self {
            transport: ReplyTransport::open(stream, request, ids)?,
            parser: ReplyParser::new(request.schemas.clone().unwrap_or_default()),
        })
    }

    fn request(&self) -> &ChatRequest {
        self.transport.request
    }

    /// Takes the next text of the reply.
    fn feed(&mut self, delta: &str) {
        let pieces = self.parser.push(delta);
        self.deliver(pieces);
    }

    fn deliver(&mut self, pieces: Vec<Piece>) {
        for piece in pieces {
            match piece {
                Piece::Text(text) => {
                    self.transport.push_text(&text);
                }
                Piece::Call(call) => {
                    self.transport.push_tool_call(call.name, call.arguments);
                }
            }
        }
    }

    fn stopped(&self) -> bool {
        self.transport.stopped()
    }

    fn has_write_error(&self) -> bool {
        self.transport.has_write_error()
    }

    fn gone(&self) -> bool {
        self.transport.client_gone()
    }

    fn keep_alive(&mut self) {
        self.transport.keep_alive();
    }

    fn fail(self, err: &(dyn std::error::Error + 'static)) -> io::Result<()> {
        self.transport.fail(err, false)
    }

    /// Ends the reply: what the parser held back, the finish reason, usage.
    fn finish(mut self, run: &Generated, max_new: usize) -> io::Result<()> {
        let pieces = self.parser.finish();
        self.deliver(pieces);
        self.transport.cached_tokens = run.reused;
        self.transport
            .finish(run.timed_out, run.prompt_tokens, run.reply_tokens, max_new)
    }
}

impl Backend {
    /// Answers one request on its connection, closes the connection, then
    /// runs the closing tokens of the reply into the model state.
    fn answer(&mut self, job: Job) {
        if let Some(mut socket) = JobSocket::accept(job.stream) {
            if let Err(e) = self.reply(&job.request, socket.stream_mut()) {
                log::debug!("the client did not take the reply: {e}");
            }
        }
        self.close_turn();
    }

    /// The model state after an error: empty.
    fn reset_state(&mut self) {
        self.model.reset(&self.ctx);
        self.history.clear();
        self.owes_closing = false;
    }

    /// Runs the end of the turn the last reply left open: `<|im_end|>` and
    /// the newline the template writes after it.
    fn close_turn(&mut self) {
        if !std::mem::take(&mut self.owes_closing) {
            return;
        }
        for token in [self.chat.im_end, self.chat.newline] {
            match self.model.step(&self.ctx, &self.engine, token) {
                Ok(_) => self.history.push(token),
                Err(e) => {
                    eprintln!("cannot close the turn: {e}; starting from an empty state");
                    self.reset_state();
                    return;
                }
            }
        }
    }

    /// The prompt as ids, within what the model holds.
    fn encode(&self, request: &ChatRequest) -> ApiResult<Vec<u32>> {
        let ids = self
            .tokenizer
            .encode_continuation(&request.prompt)
            .map_err(|e| ApiError::new(500, e))?;
        fit_prompt(self.positions, ids.len())?;
        Ok(ids)
    }

    /// The text of the reply so far. The tokenizer drops the tool tags when
    /// it decodes, so they are put back where their ids stand.
    fn decode_reply(&self, reply: &[u32]) -> Result<String> {
        let mut text = String::new();
        let mut start = 0;
        for (i, &id) in reply.iter().enumerate() {
            let tag = if id == self.tags.open {
                CALL_OPEN
            } else if id == self.tags.close {
                CALL_CLOSE
            } else {
                continue;
            };
            text.push_str(&self.tokenizer.decode(&reply[start..i])?);
            text.push_str(tag);
            start = i + 1;
        }
        text.push_str(&self.tokenizer.decode(&reply[start..])?);
        Ok(text)
    }

    /// The end of the system message of the request in `ids`, when the cache
    /// is on and the message is long enough to be worth a file.
    fn cache_boundary(&self, request: &ChatRequest, ids: &[u32]) -> Option<usize> {
        self.cache.as_ref()?;
        system_block_end(&request.prompt, ids, self.chat.im_end, self.chat.newline)
            .filter(|&end| end >= self.cache_min)
    }

    /// Loads the saved state of `prefix` into the empty model and returns the
    /// tokens it covers: all of `prefix`, or 0 when nothing was loaded.
    fn load_prefix(&mut self, prefix: &[u32]) -> usize {
        let loaded = match &self.cache {
            Some(cache) => cache.load(&self.ctx, &mut self.model, prefix),
            None => return 0,
        };
        match loaded {
            Ok(Some(loaded)) => {
                self.history.extend_from_slice(prefix);
                eprintln!(
                    "prompt cache: loaded {} tokens ({:.1} MiB) in {:.2} s",
                    prefix.len(),
                    mib(loaded.bytes),
                    loaded.seconds
                );
                prefix.len()
            }
            Ok(None) => 0,
            Err(e) => {
                eprintln!("prompt cache: cannot load a state: {e}; running the prompt");
                if let Some(Err(e)) = self.cache.as_ref().map(|c| c.discard(prefix)) {
                    eprintln!("prompt cache: cannot remove the file: {e}");
                }
                self.reset_state();
                0
            }
        }
    }

    /// Saves the state after `prefix`, which the model has just run. A failure
    /// is reported and the request goes on.
    fn save_prefix(&self, prefix: &[u32]) {
        let Some(cache) = &self.cache else {
            return;
        };
        match cache.save(&self.ctx, &self.model, prefix) {
            Ok(saved) => eprintln!(
                "prompt cache: saved {} tokens ({:.1} MiB) in {:.2} s; {} files, {:.1} MiB in {}{}",
                prefix.len(),
                mib(saved.bytes),
                saved.seconds,
                saved.files,
                mib(saved.total_bytes),
                cache.dir().display(),
                if saved.removed > 0 {
                    format!(" ({} old files removed)", saved.removed)
                } else {
                    String::new()
                },
            ),
            Err(e) => eprintln!("prompt cache: cannot save the state: {e}"),
        }
    }

    /// Runs the prompt, then samples the reply and feeds its text to `out`.
    ///
    /// # Errors
    /// A model or tokenizer error; the state is then not usable.
    fn generate(
        &mut self,
        ids: &[u32],
        max_new: usize,
        deadline: Option<Instant>,
        out: &mut Output<'_>,
    ) -> Result<Generated> {
        let request = out.request();
        let mut sampler = Sampler::new(
            request.temperature,
            request.top_k,
            request.top_p,
            request.seed,
        );
        let mut run = Generated {
            prompt_tokens: ids.len(),
            reused: 0,
            reply_tokens: 0,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            timed_out: false,
            client_gone: false,
        };
        let mut from = match plan_reuse(&self.history, ids) {
            Reuse::Extend(done) => done,
            Reuse::Reset => {
                self.reset_state();
                0
            }
        };
        let boundary = self.cache_boundary(out.request(), ids);
        if let (0, Some(end)) = (from, boundary) {
            from = self.load_prefix(&ids[..end]);
        }
        // Save the state when the prompt passes the end of the system
        // message, unless a file for it is already there.
        let save_at = boundary
            .filter(|&end| from < end)
            .filter(|&end| self.cache.as_ref().is_some_and(|c| !c.has(&ids[..end])));
        run.reused = from;
        // The machine may have changed since the last request.
        self.watcher.look(&self.ctx, &mut self.model, false)?;
        let prefill_start = Instant::now();
        let mut saving = Duration::ZERO;
        let mut last_sent = Instant::now();
        let mut logits = Vec::new();
        let mut at = from;
        while at < ids.len() {
            let stop = match save_at {
                Some(end) if at < end => end,
                _ => ids.len(),
            };
            if self.prefill_chunk > 1 {
                let segment = &ids[at..stop];
                let history_base = self.history.len();
                let watcher_tokens_base = self.watcher.tokens_since_look();
                let mut done = 0usize;
                let mut on_chunk = |model: &mut Qwen4Model,
                                    ev: ferrotensor_graph::qwen4::ChunkEvent|
                 -> std::result::Result<
                    ferrotensor_graph::qwen4::ChunkStep,
                    ferrotensor_graph::qwen4::Qwen4Error,
                > {
                    match ev {
                        ferrotensor_graph::qwen4::ChunkEvent::Rollback => {
                            self.history.truncate(history_base);
                            self.watcher.restore_tokens_since_look(watcher_tokens_base);
                            done = 0;
                            run.timed_out = false;
                            run.client_gone = false;
                            Ok(ferrotensor_graph::qwen4::ChunkStep::Continue)
                        }
                        ferrotensor_graph::qwen4::ChunkEvent::Ran(n) => {
                            self.history.extend_from_slice(&segment[done..done + n]);
                            done += n;
                            self.watcher
                                .after_tokens(&self.ctx, model, n, false)
                                .map_err(|e| ferrotensor_graph::qwen4::Qwen4Error(e.to_string()))?;
                            if deadline.is_some_and(|limit| Instant::now() >= limit) {
                                run.timed_out = true;
                                return Ok(ferrotensor_graph::qwen4::ChunkStep::Stop);
                            }
                            if last_sent.elapsed() >= KEEP_ALIVE {
                                out.keep_alive();
                                last_sent = Instant::now();
                            }
                            if out.gone() {
                                run.client_gone = true;
                                return Ok(ferrotensor_graph::qwen4::ChunkStep::Stop);
                            }
                            Ok(ferrotensor_graph::qwen4::ChunkStep::Continue)
                        }
                    }
                };
                if stop == ids.len() {
                    logits = self.model.prefill_chunked_with(
                        &self.ctx,
                        &self.engine,
                        segment,
                        self.prefill_chunk,
                        &mut on_chunk,
                    )?;
                } else {
                    self.model.advance_chunked_with(
                        &self.ctx,
                        &self.engine,
                        segment,
                        self.prefill_chunk,
                        &mut on_chunk,
                    )?;
                }
                let grown = self.model.take_coop_overflows();
                if grown > 0 {
                    crate::coop_overflowed(&self.engine, grown);
                }
                at = self.history.len();
                if run.timed_out || run.client_gone {
                    break;
                }
                if Some(at) == save_at {
                    let started = Instant::now();
                    self.save_prefix(&ids[..at]);
                    saving += started.elapsed();
                }
                continue;
            }
            let chunk = &ids[at..(at + PREFILL_SLICE).min(stop)];
            logits =
                self.model
                    .prefill_chunked(&self.ctx, &self.engine, chunk, self.prefill_chunk)?;
            let grown = self.model.take_coop_overflows();
            if grown > 0 {
                crate::coop_overflowed(&self.engine, grown);
            }
            self.history.extend_from_slice(chunk);
            at += chunk.len();
            self.watcher
                .after_tokens(&self.ctx, &mut self.model, chunk.len(), false)?;
            if Some(at) == save_at {
                let started = Instant::now();
                self.save_prefix(&ids[..at]);
                saving += started.elapsed();
            }
            if deadline.is_some_and(|limit| Instant::now() >= limit) {
                run.timed_out = true;
                break;
            }
            if last_sent.elapsed() >= KEEP_ALIVE {
                out.keep_alive();
                last_sent = Instant::now();
            }
            if out.gone() {
                run.client_gone = true;
                break;
            }
        }
        run.prefill = prefill_start.elapsed().saturating_sub(saving);
        if run.timed_out || run.client_gone {
            return Ok(run);
        }
        let decode_start = Instant::now();
        let mut reply: Vec<u32> = Vec::new();
        let mut emitted = 0;
        let mut ended = false;
        let mut cancelled = false;
        while reply.len() < max_new {
            let next = sampler.sample(&logits);
            if next == self.chat.im_end || next == self.eos {
                ended = true;
                break;
            }
            reply.push(next);
            let text = self.decode_reply(&reply)?;
            if let Some(fresh) = stable_tail(&text, emitted) {
                out.feed(fresh);
                emitted += fresh.len();
            }
            if out.stopped() {
                cancelled = true;
            } else if deadline.is_some_and(|at| Instant::now() >= at) {
                run.timed_out = true;
            } else if out.has_write_error()
                || (reply.len().is_multiple_of(CLIENT_CHECK_TOKENS) && out.gone())
            {
                run.client_gone = true;
            }
            if cancelled || run.timed_out || run.client_gone {
                break;
            }
            // Every token is stepped, the last one too, so that the state
            // holds the whole reply when the turn ends.
            logits = self.model.step(&self.ctx, &self.engine, next)?;
            self.history.push(next);
            self.watcher.after_token(&self.ctx, &mut self.model, true)?;
        }
        let text = self.decode_reply(&reply)?;
        if let Some(rest) = text.get(emitted..).filter(|rest| !rest.is_empty()) {
            out.feed(rest);
        }
        run.reply_tokens = reply.len();
        run.decode = decode_start.elapsed();
        self.owes_closing =
            !(cancelled || run.timed_out || run.client_gone) && (ended || reply.len() >= max_new);
        Ok(run)
    }

    fn reply(&mut self, request: &ChatRequest, stream: &mut TcpStream) -> io::Result<()> {
        let ids = match self.encode(request) {
            Ok(ids) => ids,
            Err(error) => return send_api_error(stream, &error),
        };
        // At least one token: `encode` kept room for it.
        let room = self.positions - ids.len() - CLOSING_TOKENS;
        let max_new = request.max_tokens.min(room);
        let deadline = Instant::now().checked_add(self.timeout);
        let mut out = Output::open(stream, request, self.ids.next())?;
        let run = match self.generate(&ids, max_new, deadline, &mut out) {
            Ok(run) => run,
            Err(e) => {
                self.reset_state();
                return out.fail(e.as_ref());
            }
        };
        let tokens_per_second = (run.reply_tokens > 0)
            .then(|| run.reply_tokens as f32 / run.decode.as_secs_f32().max(1e-6));
        eprintln!(
            "request: {} prompt tokens ({} reused, {} run in {:.1} s), {} reply tokens, {} tok/s{}{}",
            run.prompt_tokens,
            run.reused,
            run.prompt_tokens - run.reused,
            run.prefill.as_secs_f32(),
            run.reply_tokens,
            tokens_per_second.map_or_else(|| "n/a".to_owned(), |t| format!("{t:.2}")),
            if run.timed_out { ", timed out" } else { "" },
            if run.client_gone { ", client left" } else { "" },
        );
        if run.client_gone {
            return Ok(());
        }
        out.finish(&run, max_new)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn defaults() -> Defaults {
        Defaults {
            max_tokens: 64,
            max_tokens_cap: 512,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            seed: None,
            template: Template::Qwen4,
        }
    }

    #[test]
    fn a_prompt_that_starts_with_the_history_runs_only_the_new_tokens() {
        assert_eq!(plan_reuse(&[1, 2, 3], &[1, 2, 3, 4, 5]), Reuse::Extend(3));
        // The first request, with nothing run yet.
        assert_eq!(plan_reuse(&[], &[1, 2]), Reuse::Extend(0));
    }

    #[test]
    fn any_other_prompt_starts_again() {
        // The same prompt again: no new token gives no logits to sample from.
        assert_eq!(plan_reuse(&[1, 2, 3], &[1, 2, 3]), Reuse::Reset);
        // A shorter prompt, or one that differs inside the history.
        assert_eq!(plan_reuse(&[1, 2, 3], &[1, 2]), Reuse::Reset);
        assert_eq!(plan_reuse(&[1, 2, 3], &[1, 9, 3, 4]), Reuse::Reset);
        assert_eq!(plan_reuse(&[1, 2, 3], &[9, 2, 3, 4]), Reuse::Reset);
    }

    #[test]
    fn a_prompt_over_the_budget_is_refused_with_its_token_count() {
        assert!(fit_prompt(2048, 2045).is_ok());
        let error = fit_prompt(2048, 2046).unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.code, Some("context_length_exceeded"));
        assert!(error.message.contains("2046 tokens"), "{}", error.message);
        assert!(error.message.contains("2048"), "{}", error.message);
    }

    #[test]
    fn the_model_name_drops_the_file_suffix_and_the_bit_width() {
        let name = |path: &str| pack_name(Path::new(path));
        assert_eq!(name("/m/qwen4-35b-a3b-q4.ft.gguf"), "qwen4-35b-a3b");
        assert_eq!(name("qwen4-35b-a3b.gguf"), "qwen4-35b-a3b");
        assert_eq!(name("other.pack"), "other.pack");
    }

    #[test]
    fn a_request_is_rendered_with_the_qwen4_template() {
        let body = br#"{"model":"x","messages":[{"role":"user","content":"Hi"}]}"#;
        let request = ChatRequest::parse(body, &defaults()).unwrap();
        assert_eq!(
            request.prompt,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(request.schemas, Some(Schemas::default()));
    }

    #[test]
    fn tools_are_rendered_and_their_types_kept_unless_the_choice_is_none() {
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}}"#;
        let with = |choice: &str| {
            format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{tool}]{choice}}}"#)
        };
        let request = ChatRequest::parse(with("").as_bytes(), &defaults()).unwrap();
        assert!(request
            .prompt
            .contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\""));
        assert_ne!(request.schemas, Some(Schemas::default()));
        let none =
            ChatRequest::parse(with(r#","tool_choice":"none""#).as_bytes(), &defaults()).unwrap();
        assert!(!none.prompt.contains("# Tools"));
        assert_eq!(none.schemas, Some(Schemas::default()));
    }

    #[test]
    fn a_request_the_template_refuses_is_a_400() {
        let body = br#"{"messages":[{"role":"user","content":"x"},{"role":"bot","content":"y"}]}"#;
        let error = ChatRequest::parse(body, &defaults()).unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains("Unexpected message role bot"));
    }

    #[test]
    fn qwen4_rejects_forced_tool_choice_and_non_text_response_format_with_400() {
        let user = r#""messages":[{"role":"user","content":"x"}]"#;
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#;
        let rejected_cases = [
            (
                format!(r#"{{{user},"tools":[{tool}],"tool_choice":"required"}}"#),
                "tool_choice",
            ),
            (
                format!(r#"{{{user},"tools":[{tool}],"tool_choice":"any"}}"#),
                "tool_choice",
            ),
            (
                format!(
                    r#"{{{user},"tools":[{tool}],"tool_choice":{{"type":"function","function":{{"name":"f"}}}}}}"#
                ),
                "tool_choice",
            ),
            (format!(r#"{{{user},"tool_choice":123}}"#), "tool_choice"),
            (
                format!(r#"{{{user},"response_format":{{"type":"json_object"}}}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"frequency_penalty":0.2}}"#),
                "frequency_penalty",
            ),
            (
                format!(r#"{{{user},"presence_penalty":0.2}}"#),
                "presence_penalty",
            ),
            (
                format!(r#"{{{user},"logit_bias":{{"1":1}}}}"#),
                "logit_bias",
            ),
            (format!(r#"{{{user},"logprobs":true}}"#), "logprobs"),
            (format!(r#"{{{user},"top_logprobs":0}}"#), "top_logprobs"),
            (
                format!(r#"{{{user},"functions":[{{"name":"f"}}]}}"#),
                "functions",
            ),
            (
                format!(r#"{{{user},"function_call":"auto"}}"#),
                "function_call",
            ),
        ];
        for (body, field_name) in rejected_cases {
            let error = ChatRequest::parse(body.as_bytes(), &defaults()).expect_err(&body);
            assert_eq!(error.status, 400, "{body}");
            assert!(
                error.message.contains(field_name),
                "{body}: {}",
                error.message
            );
        }

        for body in [
            format!(
                r#"{{{user},"tools":[{tool}],"tool_choice":"auto","response_format":{{"type":"text"}}}}"#
            ),
            format!(r#"{{{user},"tools":[{tool}],"tool_choice":"none"}}"#),
            format!(
                r#"{{{user},"frequency_penalty":0,"presence_penalty":0.0,"logit_bias":{{}},"logprobs":false,"top_logprobs":null,"tools":[],"tool_choice":null}}"#
            ),
            format!(r#"{{{user},"tool_choice":"auto"}}"#),
        ] {
            assert!(
                ChatRequest::parse(body.as_bytes(), &defaults()).is_ok(),
                "{body}"
            );
        }
    }

    #[test]
    fn vram_fit_and_pool_cap_follow_t4_and_t5_budgets() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        assert!(all_experts_fit_vram(20 * gib, 32 * gib));
        assert!(!all_experts_fit_vram(20 * gib, 16 * gib));
        assert_eq!(max_states_for(4, true), 12);
        assert_eq!(max_states_for(32, true), 80);
        assert_eq!(max_states_for(1, true), 5);
        assert_eq!(max_states_for(4, false), 8);
        // 32 GiB card, 19,531 MiB weights, 11,000 MiB cache -> 32768 - 31299 = 1469 MiB.
        assert_eq!(
            pooled_buffer_cap(Some(32 * gib), 19_531 * mib, 11_000 * mib),
            1_469 * mib
        );
        // Unreported VRAM with large weights falls back to 1 GiB.
        assert_eq!(pooled_buffer_cap(None, 19 * gib, 11_000 * mib), gib);
        // Tiny weights with tight total VRAM clamp to minimum 256 MiB.
        assert_eq!(
            pooled_buffer_cap(Some(1024 * mib), 500 * mib, 400 * mib),
            256 * mib
        );
    }

    #[test]
    fn clamp_cache_budget_prevents_32gib_overcommit_and_rejects_shortfall() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let requested_16gb = 16_000_000_000u64;
        let weights = 19_531 * mib;
        let gpu = 32 * gib;
        let min_cache = 200 * mib;
        let clamped = clamp_cache_budget(requested_16gb, gpu, weights, min_cache).unwrap();
        assert_eq!(clamped, 12_213 * mib);
        assert!(clamped < requested_16gb);
        assert_eq!(
            weights + clamped + DRIVER_RESERVE_BYTES + MIN_POOLED_BUFFERS,
            gpu
        );
        let pool_cap = pooled_buffer_cap(Some(gpu), weights, clamped);
        assert!(weights + clamped + DRIVER_RESERVE_BYTES + pool_cap <= gpu);
        // Insufficient headroom below min_cache fails cleanly.
        assert!(clamp_cache_budget(requested_16gb, gpu, 32 * gib - 1000 * mib, min_cache).is_err());
        assert!(clamp_cache_budget(requested_16gb, gpu, 32 * gib, 0).is_err());
    }

    #[test]
    fn dir_estimator_accounts_for_f32_weights_draft_and_embeddings() {
        let json = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 131072,
                "hidden_size": 2048,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "hc_count": 4,
                "hc_lowrank": 16,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_value_head_dim": 16,
                "moe_intermediate_size": 256,
                "shared_expert_intermediate_size": 256,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "mtp_num_hidden_layers": 1,
                "eos_token_id": 1,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "full_attention"],
                "partial_rotary_factor": 0.25,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                },
                "tie_word_embeddings": false,
                "norm_topk_prob": true,
                "output_gate_type": "sigmoid",
                "max_position_embeddings": 4096
            }
        }"#;
        let config = Qwen4Config::from_json(json).unwrap();
        let f16_no_draft = estimate_dir_resident_bytes(&config, false, false);
        let f32_no_draft = estimate_dir_resident_bytes(&config, true, false);
        // Head alone grows by 512 MiB (131072 * 2048 * 2); dense layers add 2 * 4 * 2048^2 * 2 = 64 MiB.
        assert_eq!(f32_no_draft - f16_no_draft, (512 + 64) << 20);
        let f32_with_draft = estimate_dir_resident_bytes(&config, true, true);
        assert!(f32_with_draft > f32_no_draft);
        // Draft dense adds 6 * 2048^2 * 2 = 48 MiB difference on top of routed/shared/embed.
        let f16_with_draft = estimate_dir_resident_bytes(&config, false, true);
        assert_eq!(f32_with_draft - f16_with_draft, (512 + 64 + 48) << 20);
    }

    #[test]
    fn resolve_qwen4_markers_requires_single_token_im_end() {
        let tok_json = r#"{
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"a": 0, "<|eos|>": 1}, "unk_token": "a"},
            "added_tokens": [],
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok = Tokenizer::from_json_text(Path::new("test"), tok_json, None).unwrap();
        assert!(resolve_qwen4_markers(&tok, 1).is_err());

        let tok_ok_json = r#"{
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"a": 0, "<|eos|>": 1, "<|im_end|>": 2}, "unk_token": "a"},
            "added_tokens": [{"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok_ok = Tokenizer::from_json_text(Path::new("test"), tok_ok_json, None).unwrap();
        let (stop, turn, tags) = resolve_qwen4_markers(&tok_ok, 1).unwrap();
        assert_eq!(stop, vec![1, 2]);
        assert_eq!(turn, None);
        assert!(tags.is_empty());
    }

    #[test]
    fn output_finish_reports_reused_prompt_tokens_in_usage_buffered_and_streamed() {
        use std::io::Read;
        use std::net::TcpListener;

        let ids = || ReplyIds {
            id: "chatcmpl-q4-cache".into(),
            created: 1_700_000_000,
            model: "qwen4".into(),
        };
        let run = Generated {
            prompt_tokens: 120,
            reused: 96,
            reply_tokens: 4,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            timed_out: false,
            client_gone: false,
        };

        // Non-streaming JSON response
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let req = ChatRequest::parse(
            br#"{"messages":[{"role":"user","content":"hi"}]}"#,
            &defaults(),
        )
        .unwrap();
        let mut out = Output::open(&mut server, &req, ids()).unwrap();
        out.feed("hello");
        out.finish(&run, 32).unwrap();
        drop(server);
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        let body = raw.split_once("\r\n\r\n").unwrap().1;
        let json: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(json["usage"]["prompt_tokens"], 120);
        assert_eq!(json["usage"]["completion_tokens"], 4);
        assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 96);

        // Streaming SSE response with include_usage
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let req = ChatRequest::parse(
            br#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
            &defaults(),
        )
        .unwrap();
        let mut out = Output::open(&mut server, &req, ids()).unwrap();
        out.feed("hello");
        out.finish(&run, 32).unwrap();
        drop(server);
        let mut raw = String::new();
        client.read_to_string(&mut raw).unwrap();
        let usage_chunk = raw
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
            .find(|chunk| chunk.get("usage").is_some())
            .expect("final usage chunk");
        assert_eq!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"],
            96
        );
    }
}
