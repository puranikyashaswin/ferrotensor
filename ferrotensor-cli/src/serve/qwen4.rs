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

use super::many::{self, Room, Served};
use super::tools::{self, ReplyTools};
use super::{
    model_name, send_api_error, start_listener, ApiError, ApiResult, ChatRequest, Defaults,
    IdGenerator, Job, JobSocket, ReplyTransport, ServeArgs, Template, CLIENT_CHECK_TOKENS,
    KEEP_ALIVE, MIN_CACHE_POSITIONS,
};
use crate::qwen4_run::{
    self, build_run, overflowed, ChatIds, Qwen4Input, Run, SlotsArg, Watcher, CLOSING_TOKENS,
};
use crate::reply_text::stable_tail;
use crate::{unmet, KernelTiming, Result};
use ferrotensor_backend::{
    wgpu::PowerPreference, ComputeEngine, ErrorWatch, GpuFault, WgpuContext,
};
use ferrotensor_graph::qwen4::{Qwen4Model, Qwen4PagedModel, Qwen4PagedOptions, Trace};
use ferrotensor_loader::chat_template::{CallSyntax, ToolForm, CALL_CLOSE, CALL_OPEN};
use ferrotensor_loader::{Sampler, Tokenizer};
use prompt_cache::{mib, system_block_end, PromptCache};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::io;
use std::net::{TcpListener, TcpStream};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use template::Json;

/// How the model writes a tool call.
const CALL_FORM: ToolForm = ToolForm {
    syntax: CallSyntax::TaggedFunction,
    one_call: false,
};

/// Prompt tokens run between two looks at the machine, at the connection and
/// at the clock when `--prefill-chunk` is 1. The same count as
/// `GOVERN_EVERY`, so that the pool of experts is looked at as often as in
/// `chat`. Above 1 the slice is one chunk.
const PREFILL_SLICE: usize = 8;

/// Rows of a step that reads prompts beside replies. Past 2,051 tokens the indexer works row by
/// row and a row takes some 3.6 ms on an H100, 512 of them 1.8 s in which nobody gets a word.
const BESIDE_REPLIES: usize = 128;

/// The fields of a request body whose order matters to the template.
#[derive(Deserialize)]
struct Body {
    messages: Vec<Json>,
    #[serde(default)]
    tools: Option<Vec<Json>>,
}

/// The prompt of a request in the Qwen4 template, and what reads its reply when
/// it offers tools.
pub(super) fn prompt(
    obj: &Map<String, Value>,
    body: &[u8],
) -> ApiResult<(String, Option<ReplyTools>)> {
    let parsed: Body = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid(format!("the messages or tools are not valid: {e}")))?;
    let may_call = tools::may_call(obj)?;
    let tools = parsed.tools.filter(|_| may_call).unwrap_or_default();
    let text = template::render(&parsed.messages, &tools).map_err(ApiError::invalid)?;
    let offered = !tools.is_empty();
    let reply = offered
        .then(|| ReplyTools::new(obj, CALL_FORM))
        .transpose()?;
    Ok((text, reply))
}

/// What a file of the prompt cache belongs to: the model files and the flags
/// that change the logits. A state saved under another tag is never loaded.
fn cache_tag(
    input: &Qwen4Input,
    args: &ServeArgs,
    config: &ferrotensor_loader::qwen4_config::Qwen4Config,
) -> Result<String> {
    let (Qwen4Input::Pack(path) | Qwen4Input::Dir(path)) = input;
    let sidecar = match qwen4_run::sidecar_path(input, &args.qwen4)? {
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
pub(super) struct CallTags {
    open: u32,
    close: u32,
}

impl CallTags {
    pub(super) fn of(tokenizer: &Tokenizer) -> Result<Self> {
        Ok(Self {
            open: qwen4_run::single_token(tokenizer, CALL_OPEN)?,
            close: qwen4_run::single_token(tokenizer, CALL_CLOSE)?,
        })
    }

    /// The text of `reply`, with the tags where their ids stand.
    ///
    /// # Errors
    /// Those of the tokenizer.
    pub(super) fn decode(
        self,
        tokenizer: &Tokenizer,
        reply: &[u32],
    ) -> std::result::Result<String, String> {
        let mut text = String::new();
        let mut start = 0;
        for (i, &id) in reply.iter().enumerate() {
            let tag = if id == self.open {
                CALL_OPEN
            } else if id == self.close {
                CALL_CLOSE
            } else {
                continue;
            };
            text.push_str(&tokenizer.decode(&reply[start..i])?);
            text.push_str(tag);
            start = i + 1;
        }
        text.push_str(&tokenizer.decode(&reply[start..])?);
        Ok(text)
    }
}

/// Rejects `serve` flags that `qwen4_moe` models do not support.
pub(super) fn validate_args(args: &ServeArgs) -> Result<()> {
    if args.lora.is_some() {
        return Err(unmet("--lora is not supported for qwen4_moe models"));
    }
    qwen4_run::reject_unsupported_model_flags(&args.model, &args.kv_cache)?;
    if args.max_context_set || args.max_context != 4096 {
        return Err(unmet(
            "--max-context is not supported for qwen4_moe models; use --context",
        ));
    }
    match single_only(args).filter(|_| args.cache_gb.is_some()) {
        Some(flag) => Err(unmet(format!(
            "--cache-gb is for many clients at once, and with {flag} a qwen4_moe model serves one request at a time"
        ))),
        None => Ok(()),
    }
}

/// The first flag given that only the server of one request at a time has.
fn single_only(args: &ServeArgs) -> Option<&'static str> {
    let flags = &args.qwen4;
    let given = [
        (
            "--expert-slots",
            matches!(flags.expert_slots, SlotsArg::Fixed(_)),
        ),
        ("--prompt-cache", args.prompt_cache.is_some()),
        ("--skip-experts", flags.skip_experts != 0.0),
        ("--experts-per-token", flags.experts_per_token.is_some()),
        ("--hyper-q4", flags.hyper_q4),
        ("--read-ahead", flags.read_ahead.is_some()),
        ("--prefill-chunk", flags.prefill_chunk.is_some()),
    ];
    given.into_iter().find_map(|(flag, is)| is.then_some(flag))
}

/// Serves many clients at once over the cache in pages, with all experts on the GPU. When this
/// GPU cannot do that it gives back what it was given and says why.
///
/// # Errors
/// For a file that cannot be read, and when the server ends with an error.
async fn run_on_pages(
    args: &ServeArgs,
    input: &Qwen4Input,
    name: &str,
    defaults: Defaults,
    listener: TcpListener,
) -> Result<Option<(TcpListener, Defaults, String)>> {
    let config = qwen4_run::load_config(input)?;
    let tokenizer = qwen4_run::load_tokenizer(input)?;
    let (chat, tags) = (qwen4_run::chat_ids(&tokenizer)?, CallTags::of(&tokenizer)?);
    let sidecar = qwen4_run::sidecar_path(input, &args.qwen4)?;
    let source = qwen4_run::open_source(input, sidecar.as_deref())?;
    let options = Qwen4PagedOptions {
        f16_weights: !args.model.f32_weights,
        positions: args.qwen4.context,
    };
    let power = PowerPreference::HighPerformance;
    let ctx = WgpuContext::try_new_with_timing(power, false, KernelTiming::Off).await?;
    let ctx = Arc::new(ctx);
    let weights = Qwen4PagedModel::weight_bytes(&config, source.as_ref(), options)?;
    let least = qwen4_run::conversation_bytes(&config, options.positions.min(MIN_CACHE_POSITIONS));
    let room = Room::of(&ctx, args.qwen4.vram_mib);
    if let Some(why) = room.lacks(weights, least, args.cache_gb) {
        return Ok(Some((listener, defaults, why)));
    }
    eprintln!("device: {}", ctx.adapter_info());
    eprintln!("loading all experts to serve many clients at once; --expert-slots N serves one request at a time");
    let engine = ComputeEngine::new(&ctx);
    let (vocab, eos) = (config.vocab, config.eos);
    let load = || {
        #[cfg(test)]
        super::refuse_when_due(&ctx, &engine);
        Qwen4PagedModel::load(ctx.clone(), &engine, config, source, options)
    };
    let model = match ctx.catch_faults(load) {
        Ok(Ok(model)) => model,
        Ok(Err(e)) => return Ok(Some((listener, defaults, e.to_string()))),
        Err(fault) => return Ok(Some((listener, defaults, fault.message))),
    };
    let served = Served {
        ctx: &ctx,
        engine: &engine,
        tokenizer: &tokenizer,
        template: None,
        tags: Some(tags),
        model: &model,
        single: None,
        vocab,
        context: options.positions,
        stop: vec![chat.im_end, eos],
        // No flag makes the weights smaller.
        q4: true,
        // The template keeps the thought of every turn, so the next one goes on from its reply.
        opening: 0,
        beside_replies: BESIDE_REPLIES,
    };
    many::run(args, &served, name, defaults, listener)
}

/// Runs the server for a Qwen4 model until the process ends.
///
/// # Errors
/// [`crate::Unmet`] for a flag the model does not support; the usual loading errors
/// otherwise.
pub(super) async fn run(args: ServeArgs, input: Qwen4Input, listener: TcpListener) -> Result<()> {
    validate_args(&args)?;
    let name = match &input {
        Qwen4Input::Pack(path) => pack_name(path),
        Qwen4Input::Dir(_) => model_name(&args.model.model),
    };
    let mut defaults = Defaults::from_args(&args.sampling, args.max_tokens_cap);
    defaults.template = Template::Qwen4;
    let (listener, defaults, why) = match single_only(&args) {
        Some(flag) => {
            let why = format!("{flag} is given; without it many clients are served at once where the GPU has room for all experts");
            (listener, defaults, why)
        }
        None => match run_on_pages(&args, &input, &name, defaults, listener).await? {
            Some(refused) => refused,
            None => return Ok(()),
        },
    };
    if args.cache_gb.is_some() {
        return Err(unmet(format!(
            "--cache-gb is for many clients at once: {why}"
        )));
    }
    eprintln!("serving one request at a time: {why}");
    let mut backend = Some(Backend::load(&args, &input, &name).await?);
    let addr = listener.local_addr()?;
    let (_, jobs, acceptor) = start_listener(listener, name.clone(), defaults, None)?;
    let jobs = jobs.ok_or("qwen4 listener missing job queue")?;
    eprintln!("listening on http://{addr}");
    while let Ok(job) = jobs.recv() {
        if backend.is_none() {
            backend = load_again(&args, &input, &name)?;
        }
        backend = match backend {
            Some(loaded) => loaded.serve_one(&args, &input, job).await?,
            None => {
                refuse(job);
                None
            }
        };
    }
    acceptor
        .join()
        .map_err(|_| "the listener thread panicked")?;
    Ok(())
}

/// Loads the model after the GPU refused work for it; `None` when it refuses memory again.
///
/// # Errors
/// The loading errors that have another reason.
fn load_again(args: &ServeArgs, input: &Qwen4Input, name: &str) -> Result<Option<Backend>> {
    let no_memory = |why: &str| {
        let refused = why.contains("Not enough memory") || why.contains("Out of Memory");
        if refused {
            log::error!("cannot load the model again yet: {why}");
        }
        refused
    };
    let load = || pollster::block_on(Backend::load(args, input, name));
    // wgpu panics on a refusal that nothing watches, and the device to watch is made in there.
    match catch_unwind(AssertUnwindSafe(load)) {
        Ok(Ok(backend)) => Ok(Some(backend)),
        Ok(Err(e)) if no_memory(&e.to_string()) => Ok(None),
        Ok(Err(e)) => Err(e),
        Err(panic)
            if panic
                .downcast_ref::<String>()
                .is_some_and(|why| no_memory(why)) =>
        {
            Ok(None)
        }
        Err(panic) => resume_unwind(panic),
    }
}

/// Answers a request that came while there is no memory for the model.
fn refuse(job: Job) {
    let error = ApiError::new(503, "the GPU has no memory for the model now; try again");
    if let Some(mut socket) = JobSocket::accept(job.stream) {
        if let Err(e) = send_api_error(socket.stream_mut(), &error) {
            log::debug!("the client did not take the reply: {e}");
        }
    }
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
    /// The errors of the GPU since the last look.
    errors: ErrorWatch,
    /// Why the GPU refused work of the last reply, or that it is lost.
    refused: Option<String>,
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

impl Backend {
    async fn load(args: &ServeArgs, input: &Qwen4Input, name: &str) -> Result<Self> {
        let config = qwen4_run::load_config(input)?;
        let tokenizer = qwen4_run::load_tokenizer(input)?;
        let chat = qwen4_run::chat_ids(&tokenizer)?;
        let tags = CallTags::of(&tokenizer)?;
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
            input,
            &config,
            positions,
            &args.qwen4,
            !args.model.f32_weights,
            None,
            false,
        )
        .await?;
        let cache = match &args.prompt_cache {
            Some(dir) => Some(PromptCache::new(
                dir.clone(),
                cache_tag(input, args, &config)?,
                args.prompt_cache_files,
                args.prompt_cache_gb,
            )),
            None => None,
        };
        Ok(Self {
            errors: ctx.watch_errors(),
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
            ids: IdGenerator::new(name.to_owned()),
            timeout: Duration::from_secs(args.request_timeout),
            refused: None,
        })
    }

    /// Answers one request. When the GPU refused work for it the model is loaded anew, because its
    /// states, expert slots and buffers may hold part of a step; `None` when there is no memory
    /// for that either. A lost device is an error.
    async fn serve_one(
        mut self,
        args: &ServeArgs,
        input: &Qwen4Input,
        job: Job,
    ) -> Result<Option<Self>> {
        let Some(why) = self.answer(job) else {
            return Ok(Some(self));
        };
        if !super::many::device_alive(&self.ctx) {
            return Err(why.into());
        }
        let name = self.ids.model.clone();
        drop(self);
        load_again(args, input, &name)
    }

    /// Answers one request on its connection, closes the connection, then
    /// runs the closing tokens of the reply into the model state. Returns why the GPU
    /// refused work for it.
    fn answer(&mut self, job: Job) -> Option<String> {
        if let Some(mut socket) = JobSocket::accept(job.stream) {
            if let Err(e) = self.reply(&job.request, socket.stream_mut()) {
                log::debug!("the client did not take the reply: {e}");
            }
        }
        self.close_turn();
        let fault = self.errors.read().err();
        self.refused.take().or(fault.map(|fault| fault.message))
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
        out: &mut ReplyTransport<'_>,
    ) -> Result<Generated> {
        let request = out.request;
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
        let boundary = self.cache_boundary(out.request, ids);
        if let (0, Some(end)) = (from, boundary) {
            from = self.load_prefix(&ids[..end]);
        }
        // Save the state when the prompt passes the end of the system
        // message, unless a file for it is already there.
        let mut save_at = boundary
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
            let width = if self.prefill_chunk > 1 {
                self.prefill_chunk
            } else {
                PREFILL_SLICE
            };
            let chunk = &ids[at..(at + width).min(stop)];
            #[cfg(test)]
            super::refuse_when_due(&self.ctx, &self.engine);
            let scope = self.engine.begin_coop_overflow_scope(&self.ctx);
            // Only the end of the prompt needs logits; the chunks before it
            // run for their state.
            let (ctx, engine, width) = (&self.ctx, &self.engine, self.prefill_chunk);
            let ran = if at + chunk.len() == ids.len() || width <= 1 {
                self.model.prefill_chunked(ctx, engine, chunk, width)
            } else {
                let ran = self.model.advance_chunked(ctx, engine, chunk, width);
                ran.map(|()| Vec::new())
            };
            // A value that became NaN can end the chunk with an error of the
            // router, so the counter is read after an error too.
            match (overflowed(ctx, engine, scope), ran) {
                (Ok(true), _) if !ctx.lost_work() => {
                    // The recurrent states keep what the chunk wrote, so the
                    // whole text runs again, before any state of it is saved.
                    self.reset_state();
                    (at, run.reused) = (0, 0);
                    continue;
                }
                (Err(unread), Ok(_)) => return Err(unread),
                (_, ran) => logits = ran?,
            }
            self.history.extend_from_slice(chunk);
            at += chunk.len();
            self.watcher
                .after_tokens(&self.ctx, &mut self.model, chunk.len(), false)?;
            // Before the state goes into a file and a token of it to the client.
            self.errors.read()?;
            if Some(at) == save_at {
                let started = Instant::now();
                self.save_prefix(&ids[..at]);
                saving += started.elapsed();
                save_at = None;
            }
            if deadline.is_some_and(|limit| Instant::now() >= limit) {
                run.timed_out = true;
                break;
            }
            if last_sent.elapsed() >= KEEP_ALIVE {
                out.keep_alive();
                last_sent = Instant::now();
            }
            if out.client_gone() {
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
            let text = self.tags.decode(&self.tokenizer, &reply)?;
            if let Some(fresh) = stable_tail(&text, emitted) {
                out.push_text(fresh);
                emitted += fresh.len();
            }
            if out.stopped() {
                cancelled = true;
            } else if deadline.is_some_and(|at| Instant::now() >= at) {
                run.timed_out = true;
            } else if out.has_write_error()
                || (reply.len().is_multiple_of(CLIENT_CHECK_TOKENS) && out.client_gone())
            {
                run.client_gone = true;
            }
            if cancelled || run.timed_out || run.client_gone {
                break;
            }
            #[cfg(test)]
            super::refuse_when_due(&self.ctx, &self.engine);
            // Every token is stepped, the last one too, so that the state
            // holds the whole reply when the turn ends.
            logits = self.model.step(&self.ctx, &self.engine, next)?;
            self.history.push(next);
            self.watcher.after_token(&self.ctx, &mut self.model, true)?;
            self.errors.read()?;
        }
        let text = self.tags.decode(&self.tokenizer, &reply)?;
        if let Some(rest) = text.get(emitted..).filter(|rest| !rest.is_empty()) {
            out.push_text(rest);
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
        let mut out = ReplyTransport::open(stream, request, self.ids.next())?;
        let run = match self.generate(&ids, max_new, deadline, &mut out) {
            Ok(run) => run,
            Err(e) => {
                let refused = e.is::<GpuFault>() || self.errors.read().is_err();
                if refused || !super::many::device_alive(&self.ctx) {
                    self.refused = Some(e.to_string());
                }
                self.reset_state();
                return out.fail(e.as_ref(), false, true);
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
        out.finish(run.timed_out, run.prompt_tokens, run.reply_tokens, max_new)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_loader::chat_template::OfferedTools;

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
    #[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
    fn a_refused_allocation_answers_one_request_with_500_and_leaves_nothing() {
        let Some(model) = std::env::var_os("FERROTENSOR_QWEN4_TINY_MODEL") else {
            eprintln!("skipped: FERROTENSOR_QWEN4_TINY_MODEL names no model");
            return;
        };
        let states = std::env::temp_dir().join(format!("ft-states-{}", std::process::id()));
        let files = || std::fs::read_dir(&states).map_or(0, Iterator::count);
        let flags = [
            "--prompt-cache-min-tokens",
            "1",
            "--expert-slots",
            "4",
            "--prefill-chunk",
            "64",
        ];
        let mut args = super::super::tests::serve_args(&flags);
        (args.model.model, args.qwen4.context) = (model.into(), 256);
        args.prompt_cache = Some(states.clone());
        let input = qwen4_run::detect(&args.model.model).unwrap().unwrap();
        let mut backend = Some(pollster::block_on(Backend::load(&args, &input, "tiny")).unwrap());
        // The answer, and how many experts the first layer then holds.
        let mut hello = |step| {
            let body = br#"{"messages":[{"role":"system","content":"Be short."},{"role":"user","content":"hi"}],"max_tokens":9,"temperature":0}"#;
            let request = ChatRequest::parse(body, &defaults()).unwrap();
            let answer = super::super::tests::ask(step, request, |job| {
                let served = backend.take().unwrap().serve_one(&args, &input, job);
                backend = pollster::block_on(served).unwrap();
            });
            (
                answer,
                backend.as_ref().unwrap().model.resident_experts(0).len(),
            )
        };
        let (good, experts) = hello(0);
        assert!(good.0 == 200 && !good.1.is_empty() && experts > 0);
        std::fs::remove_dir_all(&states).unwrap();
        // In the piece of the prompt whose state is saved, then in the step after the first word,
        // which has one piece of the prompt in front of it.
        let (refused, experts) = hello(1);
        assert_eq!((refused.0, experts, files()), (500, 0, 0));
        assert_eq!((hello(0).0, files()), (good.clone(), 1));
        assert_eq!((hello(2).0 .0, hello(0).0), (500, good));
        std::fs::remove_dir_all(&states).unwrap();
    }

    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
    fn a_refusal_while_all_experts_load_leaves_the_server_of_one_request() {
        let Some(model) = std::env::var_os("FERROTENSOR_QWEN4_TINY_MODEL") else {
            eprintln!("skipped: FERROTENSOR_QWEN4_TINY_MODEL names no model");
            return;
        };
        let mut args = super::super::tests::serve_args(&["--expert-slots", "4"]);
        (args.model.model, args.qwen4.context) = (model.into(), 256);
        let input = qwen4_run::detect(&args.model.model).unwrap().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        super::super::REFUSE_AT.set(1);
        let refused = run_on_pages(&args, &input, "tiny", defaults(), listener);
        let (listener, _, why) = pollster::block_on(refused).unwrap().unwrap();
        // The refusal came from the loading, and the port is still held for the other server.
        assert_eq!(super::super::REFUSE_AT.get(), 0);
        assert!(
            why.contains("buffer") && listener.local_addr().unwrap() == addr,
            "{why}"
        );
        let mut backend = pollster::block_on(Backend::load(&args, &input, "tiny")).unwrap();
        let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3}"#;
        let request = ChatRequest::parse(body, &defaults()).unwrap();
        let (status, text) = super::super::tests::ask(0, request, |job| {
            assert_eq!(backend.answer(job), None);
        });
        assert!(status == 200 && !text.is_empty(), "{text}");
    }

    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN4_TINY_MODEL"]
    fn a_prompt_with_an_overflow_runs_again_from_its_first_token() {
        let Some(model) = std::env::var_os("FERROTENSOR_QWEN4_TINY_MODEL") else {
            eprintln!("skipped: FERROTENSOR_QWEN4_TINY_MODEL names no model");
            return;
        };
        let states = std::env::temp_dir().join(format!("ft-overflow-{}", std::process::id()));
        let flags = ["--prompt-cache-min-tokens", "1", "--prefill-chunk", "24"];
        let mut args = super::super::tests::serve_args(&flags);
        (args.model.model, args.qwen4.context) = (model.into(), 256);
        (args.qwen4.expert_slots, args.prompt_cache) = (SlotsArg::Fixed(4), Some(states.clone()));
        let input = qwen4_run::detect(&args.model.model).unwrap().unwrap();
        // The replies of two turns, the tokens that the model has run after them, and the saved
        // state. In the turn `at` the chunk `chunk` has a value that f16 cannot hold.
        let talk = |(at, chunk): (usize, usize)| {
            let mut backend = pollster::block_on(Backend::load(&args, &input, "tiny")).unwrap();
            let mut messages = vec![
                serde_json::json!({"role": "system", "content": "Be short."}),
                serde_json::json!({"role": "user", "content": "hi"}),
            ];
            let replies = [0, 1].map(|turn| {
                let body =
                    serde_json::json!({"messages": messages, "max_tokens": 5, "temperature": 0});
                let request = ChatRequest::parse(body.to_string().as_bytes(), &defaults()).unwrap();
                crate::OVERFLOW_AT.set(if turn == at { chunk } else { 0 });
                let (status, text) = super::super::tests::ask(0, request, |job| {
                    assert_eq!(backend.answer(job), None);
                });
                let left = crate::OVERFLOW_AT.get();
                assert_eq!((status, left), (200, 0), "turn {at}, chunk {chunk}: {text}");
                messages.push(serde_json::json!({"role": "assistant", "content": text}));
                messages.push(serde_json::json!({"role": "user", "content": "more"}));
                text
            });
            let mut files = std::fs::read_dir(&states).unwrap();
            let state = std::fs::read(files.next().unwrap().unwrap().path()).unwrap();
            std::fs::remove_dir_all(&states).unwrap();
            (replies, backend.history, state)
        };
        let calm = talk((0, 0));
        // Before the state of the system message is saved, after it, and in the next turn.
        for at in [(0, 1), (0, 4), (1, 1)] {
            assert!(talk(at) == calm, "{at:?}");
        }
    }

    #[test]
    fn a_request_without_a_model_gets_a_503_and_a_missing_file_ends_the_server() {
        let body = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let request = ChatRequest::parse(body, &defaults()).unwrap();
        let (status, said) = super::super::tests::ask(0, request, refuse);
        assert!(status == 503 && said.contains("no memory"), "{said}");
        let args = super::super::tests::serve_args(&[]);
        let input = Qwen4Input::Dir("no/such/model".into());
        assert!(load_again(&args, &input, "tiny").is_err());
    }

    #[test]
    fn a_flag_of_the_old_server_keeps_it_and_goes_with_no_cache_in_pages() {
        let of = |flags: &[&str]| super::super::tests::serve_args(flags);
        for flags in [
            &["--expert-slots", "32"][..],
            &["--prompt-cache", "states"],
            &["--skip-experts", "0.1"],
            &["--experts-per-token", "4"],
            &["--hyper-q4"],
            &["--read-ahead", "layer"],
            &["--prefill-chunk", "16"],
        ] {
            assert_eq!(single_only(&of(flags)), Some(flags[0]));
            assert!(validate_args(&of(flags)).is_ok());
            let both = [flags, &["--cache-gb", "4"]].concat();
            let refused = validate_args(&of(&both)).unwrap_err().to_string();
            assert!(refused.contains("--cache-gb") && refused.contains(flags[0]));
        }
        let many = of(&[
            "--cache-gb",
            "4",
            "--context",
            "4096",
            "--vram-mib",
            "24000",
        ]);
        assert!(single_only(&many).is_none() && validate_args(&many).is_ok());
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

    /// The template trims a reply that comes back, so the client may keep its white space.
    #[test]
    fn white_space_around_a_reply_does_not_change_what_the_next_turn_runs() {
        let ids = |text: &str| text.bytes().map(u32::from).collect::<Vec<u32>>();
        let prompt = |turns: serde_json::Value| {
            let body = serde_json::json!({ "messages": turns }).to_string();
            let request = ChatRequest::parse(body.as_bytes(), &defaults());
            request.expect("a request").prompt
        };
        let user = serde_json::json!({"role": "user", "content": "Hi"});
        let first = prompt(serde_json::json!([user]));
        for (reply, is_kept) in [
            ("Hello.", true),
            ("\n\nHello.", false),
            ("Hello. \n", false),
        ] {
            let history = ids(&format!("{first}{reply}<|im_end|>\n"));
            let next = |content: &str| {
                let reply = serde_json::json!({"role": "assistant", "content": content});
                plan_reuse(
                    &history,
                    &ids(&prompt(serde_json::json!([user, reply, user]))),
                )
            };
            assert_eq!(next(reply), next(reply.trim()), "{reply:?}");
            let want = if is_kept {
                Reuse::Extend(history.len())
            } else {
                Reuse::Reset
            };
            assert_eq!(next(reply), want, "{reply:?}");
        }
    }

    #[test]
    fn a_request_is_rendered_with_the_qwen4_template() {
        let body = br#"{"model":"x","messages":[{"role":"user","content":"Hi"}]}"#;
        let request = ChatRequest::parse(body, &defaults()).unwrap();
        assert_eq!(
            request.prompt,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(request.tools, None);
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
        let offered = request.tools.expect("a reader").offered;
        let tools: Value = serde_json::from_str(&format!("[{tool}]")).unwrap();
        assert_eq!(offered, OfferedTools::new(&tools));
        let none =
            ChatRequest::parse(with(r#","tool_choice":"none""#).as_bytes(), &defaults()).unwrap();
        assert!(!none.prompt.contains("# Tools"));
        // Nothing reads calls out of the reply, whatever the model writes.
        assert_eq!(none.tools, None);
        let one = with(r#","parallel_tool_calls":false"#);
        let one = ChatRequest::parse(one.as_bytes(), &defaults()).unwrap();
        assert!(one.tools.expect("a reader").form.one_call);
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
}
