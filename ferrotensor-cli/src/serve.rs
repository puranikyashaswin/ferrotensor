//! `ferrotensor serve`: a local HTTP server with the OpenAI chat completions
//! API.
//!
//! Connection threads parse requests and hand them to the model thread.
//! Attention-only models batch concurrent conversations over the paged KV cache
//! (using the single-conversation path when alone); other models answer one at
//! a time. `/health` and `/v1/models` respond while the model generates.

use crate::http::{self, Deadline, HttpError, Request, LIMITS};
use crate::qwen4_run;
use crate::{
    build_with_adapter, fuse_for_decode, generate_tokens, load_base, new_tokens_within, unmet,
    DecodeCache, KvCacheArgs, Loaded, ModelArgs, Prompt, Result, SamplingArgs, Unmet,
};
use clap::Args;
use ferrotensor_backend::KernelTiming;
#[cfg(test)]
use ferrotensor_backend::{ComputeEngine, UnifiedTensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::KvCacheDtype;
use ferrotensor_loader::chat_template::{ReplyPiece, ReplyReader};
use ferrotensor_loader::{ChatTemplate, Sampler};
use serde_json::{json, Map, Value};
use std::io::{self, BufReader, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tools::{ModelTemplate, ReplyTools};

/// Chat requests that may wait in one-at-a-time mode; one more gets a 503.
const QUEUE_DEPTH: usize = 16;
/// Connections open at once in one-at-a-time mode; one more gets a 503.
const MAX_CONNECTIONS: usize = 64;
/// How long one read may wait for the client.
const READ_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a whole request may take to arrive.
const REQUEST_DEADLINE: Duration = Duration::from_secs(30);
/// How long one write may block while a connection thread answers.
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
/// How long one write may block while the model thread answers: a client that
/// stalls longer is dropped, so that it cannot hold up the model.
const REPLY_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
/// Tokens between two checks whether a client of a non-streamed reply is gone.
const CLIENT_CHECK_TOKENS: usize = 16;
/// How long to read and drop what a rejected client still sends.
const DRAIN_TIME: Duration = Duration::from_secs(1);
/// The most bytes read and dropped from a rejected client.
const DRAIN_BYTES: usize = 64 * 1024;
/// The wait after a failed `accept`.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);
/// The fewest KV cache positions a new cache holds.
const MIN_CACHE_POSITIONS: usize = 512;
/// How long a stream may stay silent while the prompt runs or a tool call is held back
/// before the server sends an SSE comment, which clients ignore and proxies and timeouts
/// see as life.
const KEEP_ALIVE: Duration = Duration::from_secs(5);
/// The most stop strings one request may carry, as in the OpenAI API.
const MAX_STOPS: usize = 4;

mod many;
mod qwen35;
mod qwen4;
mod tools;

/// Options for `ferrotensor serve`.
#[derive(Args, Debug)]
pub struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    kv_cache: KvCacheArgs,
    /// LoRA adapter to apply: a Ferrotensor file or a PEFT adapter directory.
    #[arg(long, value_name = "FILE")]
    lora: Option<PathBuf>,
    /// Address to listen on. The server has no authentication: any other
    /// address than the loopback default lets everyone who can reach it use
    /// the model.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on (0 picks a free one).
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Context length in tokens for a model whose config.json has none.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    max_context: usize,
    /// Whether `--max-context` was explicitly passed on the command line.
    #[arg(skip)]
    pub(crate) max_context_set: bool,
    /// The most tokens one reply may have, whatever the request asks for.
    #[arg(long, default_value_t = 2048, value_name = "N")]
    max_tokens_cap: usize,
    /// Seconds one reply may take to generate after admission (waiting and
    /// prompt reading are not cut off); a longer reply ends with `length`.
    #[arg(long, default_value_t = 300, value_name = "SECS")]
    request_timeout: u64,
    /// Memory for the paged KV cache, in gigabytes. Chosen from free GPU memory
    /// when omitted. On a GPU that shares the memory of the machine a Qwen4
    /// model serves many clients at once only with this flag.
    #[arg(long, value_name = "GB")]
    cache_gb: Option<f64>,
    #[command(flatten)]
    sampling: SamplingArgs,
    #[command(flatten)]
    qwen4: qwen4_run::Qwen4RunArgs,
    /// Qwen4 models only: a folder for saved prompt states. The first time
    /// a request has a system message (its system prompt and tool list), the
    /// server saves the model state after it; a later request with the same
    /// system message, in this run or another, loads that state and runs only
    /// the rest. A file is about 80 MiB for a 664-token block.
    #[arg(long, value_name = "DIR")]
    prompt_cache: Option<PathBuf>,
    /// With --prompt-cache: the most files the folder keeps (the least
    /// recently used go first).
    #[arg(long, default_value_t = 8, value_name = "N")]
    prompt_cache_files: usize,
    /// With --prompt-cache: the most gigabytes the folder keeps (the least
    /// recently used files go first; the file just saved always stays).
    #[arg(long, default_value_t = 2.0, value_name = "GB")]
    prompt_cache_gb: f64,
    /// With --prompt-cache: the shortest system message, in tokens, that
    /// gets a file.
    #[arg(long, default_value_t = 16, value_name = "TOKENS")]
    prompt_cache_min_tokens: usize,
}

/// How the messages of a request become a prompt.
#[derive(Debug, Clone)]
enum Template {
    /// Auto-detected chat template (ChatML, Llama 3, Zephyr or Mistral).
    Chat(ChatTemplate),
    /// The model's own released Jinja chat template.
    Model(Arc<ModelTemplate>),
    /// The chat template of Qwen4, with tools.
    Qwen4,
}

impl PartialEq for Template {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Chat(a), Self::Chat(b)) => a == b,
            (Self::Model(a), Self::Model(b)) => Arc::ptr_eq(a, b),
            (Self::Qwen4, Self::Qwen4) => true,
            _ => false,
        }
    }
}

impl Eq for Template {}

/// The sampling settings a request gets when it sets none.
#[derive(Debug, Clone, PartialEq)]
struct Defaults {
    max_tokens: usize,
    max_tokens_cap: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: Option<u64>,
    template: Template,
}

impl Defaults {
    fn from_args(args: &SamplingArgs, max_tokens_cap: usize) -> Self {
        Self {
            max_tokens: args.max_new(),
            max_tokens_cap,
            temperature: args.temperature(),
            top_k: args.top_k,
            top_p: args.top_p,
            seed: args.seed,
            template: Template::Chat(ChatTemplate::ChatMl),
        }
    }
}

/// Runs the server until the process ends.
///
/// # Errors
/// [`Unmet`] when the address cannot be bound or the tokenizer has no
/// supported chat template; the usual loading errors otherwise.
pub async fn run(args: ServeArgs) -> Result<()> {
    args.sampling.sampler()?;
    if args.sampling.max_new() == 0 {
        return Err(unmet("--max-new-tokens must be at least 1"));
    }
    if args.qwen4.fast {
        return Err(unmet(
            "--fast is for `generate` and `chat`: the server runs the exact model only",
        ));
    }
    // A model path that cannot be read is reported after the bind below, so a
    // port that is taken is always the first error.
    let qwen4_input = qwen4_run::detect(&args.model.model);
    if matches!(qwen4_input, Ok(Some(_))) {
        qwen4::validate_args(&args)?;
    }
    for (name, value) in [
        ("--max-context", args.max_context as u64),
        ("--max-tokens-cap", args.max_tokens_cap as u64),
        ("--request-timeout", args.request_timeout),
    ] {
        if value == 0 {
            return Err(unmet(format!("{name} must be at least 1")));
        }
    }
    let bad = |g: f64| !(g.is_finite() && g > 0.0 && g < 1e6);
    if args.cache_gb.is_some_and(bad) {
        return Err(unmet("--cache-gb must be a finite number above 0"));
    }
    // Bind first: a port that is taken fails now, not after the model loads.
    let listener = TcpListener::bind((args.host.as_str(), args.port))
        .map_err(|e| unmet(format!("cannot listen on {}:{}: {e}", args.host, args.port)))?;
    let addr = listener.local_addr()?;
    if !addr.ip().is_loopback() {
        eprintln!(
            "warning: listening on {addr}, which is not a loopback address. The server has no authentication: everyone who can reach it can use the model."
        );
    }
    if let Some(input) = qwen4_input? {
        return qwen4::run(args, input, listener).await;
    }
    if args.qwen4.read_ahead() != crate::ReadAheadArg::Off {
        return Err(unmet("--read-ahead is for qwen4_moe models only"));
    }
    let qwen35 = qwen35::detect(&args.model.model);
    if let Some(dir) = qwen35.filter(|_| args.prompt_cache.is_none()) {
        return qwen35::run(args, dir, listener).await;
    }
    if args.prompt_cache.is_some() {
        return Err(unmet("--prompt-cache is for qwen4_moe models only"));
    }
    let base = load_base(&args.model, KernelTiming::Off).await?;
    let (chat_template, template_label, serve_template) = if base
        .tokenizer
        .has_released_chat_template()
    {
        (
            None,
            "model",
            Template::Model(Arc::new(ModelTemplate::new(base.tokenizer.clone()))),
        )
    } else if let Some(t) = base.tokenizer.chat_template() {
        (Some(t), t.name(), Template::Chat(t))
    } else {
        return Err(unmet(
            "serve found no supported chat template (chat_template.jinja, tokenizer_config.json, GGUF metadata, or ChatML, Llama 3, Zephyr, Mistral markers) in the tokenizer",
        ));
    };
    let mut model = build_with_adapter(&base, args.lora.as_deref())?;
    // After the adapter is loaded, as in `chat`; `FERROTENSOR_FUSE_DECODE=off`
    // keeps the separate weights.
    fuse_for_decode(&base, &mut model)?;
    let mut defaults = Defaults::from_args(&args.sampling, args.max_tokens_cap);
    defaults.template = serve_template;
    let (name, template) = (model_name(&args.model.model), chat_template);
    eprintln!("chat template: {template_label}");
    if let Template::Model(model) = &defaults.template {
        eprintln!("{}", model.tools_line());
    }
    let fallback = many::try_run(&args, &base, &model, template, &name, defaults, listener)?;
    let Some((listener, defaults, reason)) = fallback else {
        return Ok(());
    };
    let (shared, Some(jobs), acceptor) = start_listener(listener, name, defaults, None)? else {
        return Err("one-at-a-time listener missing job queue".into());
    };
    eprintln!("serving one request at a time: {reason}");
    eprintln!("listening on http://{addr}");
    let mut engine = Engine {
        base: &base,
        model: &model,
        kv_dtype: args.kv_cache.dtype(),
        cache: None,
        template: chat_template,
        ids: IdGenerator::new(shared.name.clone()),
        context: args.max_context,
        timeout: Duration::from_secs(args.request_timeout),
        lost: None,
    };
    while let Ok(job) = jobs.recv() {
        engine.answer(job).await;
        if let Some(why) = engine.lost.take() {
            return Err(why.into());
        }
    }
    acceptor
        .join()
        .map_err(|_| "the listener thread panicked")?;
    Ok(())
}

type Listener = (Arc<Shared>, Option<Receiver<Job>>, JoinHandle<()>);

/// Starts the listener thread (`None`: 16 wait / 64 conns; `Some`: `desk` / 512 conns).
fn start_listener(
    listener: TcpListener,
    name: String,
    defaults: Defaults,
    desk: Option<many::Desk>,
) -> Result<Listener> {
    let addr = listener.local_addr()?;
    let (sink, jobs) = match desk {
        Some(desk) => (ChatSink::Many(Arc::new(desk)), None),
        None => {
            let (q, j) = sync_channel(QUEUE_DEPTH);
            (ChatSink::One(q), Some(j))
        }
    };
    let shared = Arc::new(Shared {
        name,
        created: unix_now(),
        sink,
        active: AtomicUsize::new(0),
        guard: Guard::new(addr),
    });
    let defaults = Arc::new(defaults);
    let acceptor = {
        let shared = Arc::clone(&shared);
        thread::Builder::new()
            .name("serve-accept".into())
            .spawn(move || accept_loop(listener, shared, defaults))
            .map_err(|e| format!("cannot start the listener thread: {e}"))?
    };
    Ok((shared, jobs, acceptor))
}

/// The name `/v1/models` lists: the directory name of a local model, or the
/// id as given.
fn model_name(model: &Path) -> String {
    let dir_name = if model.is_dir() {
        model.file_name().map(|n| n.to_string_lossy().into_owned())
    } else {
        None
    };
    dir_name.unwrap_or_else(|| model.display().to_string())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// API errors and JSON shapes

/// An error the API answers with: a status and an OpenAI-style body.
#[derive(Debug, Clone, PartialEq)]
struct ApiError {
    status: u16,
    message: String,
    code: Option<&'static str>,
}

type ApiResult<T> = std::result::Result<T, ApiError>;

impl ApiError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: None,
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    /// The `type` field of the error body.
    fn kind(&self) -> &'static str {
        match self.status {
            404 => "not_found_error",
            500.. => "server_error",
            _ => "invalid_request_error",
        }
    }
}

fn error_json(error: &ApiError) -> Value {
    json!({
        "error": {
            "message": error.message,
            "type": error.kind(),
            "param": null,
            "code": error.code,
        }
    })
}

/// The ids and names every object of one reply shares.
struct ReplyIds {
    id: String,
    created: u64,
    model: String,
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens.saturating_add(completion_tokens),
    })
}

/// Generates unique OpenAI reply ids for one server instance.
struct IdGenerator {
    model: String,
    started: u64,
    counter: AtomicU64,
}

impl IdGenerator {
    fn new(model: String) -> Self {
        Self {
            model,
            started: unix_now(),
            counter: AtomicU64::new(0),
        }
    }

    fn next(&self) -> ReplyIds {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        ReplyIds {
            id: format!("chatcmpl-{:x}-{n}", self.started),
            created: unix_now(),
            model: self.model.clone(),
        }
    }
}

/// A tool call accumulated during a reply.
struct ToolCallRecord {
    id: String,
    name: String,
    arguments: String,
}

fn completion_json_with_tools(
    ids: &ReplyIds,
    text: &str,
    calls: &[ToolCallRecord],
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Value {
    let mut message = json!({"role": "assistant", "content": text});
    if !calls.is_empty() {
        if text.is_empty() {
            message["content"] = Value::Null;
        }
        message["tool_calls"] = calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                })
            })
            .collect();
    }
    json!({
        "id": ids.id,
        "object": "chat.completion",
        "created": ids.created,
        "model": ids.model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": usage_json(prompt_tokens, completion_tokens),
    })
}

#[cfg(test)]
fn completion_json(
    ids: &ReplyIds,
    text: &str,
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Value {
    completion_json_with_tools(
        ids,
        text,
        &[],
        finish_reason,
        prompt_tokens,
        completion_tokens,
    )
}

fn chunk_json(ids: &ReplyIds, delta: &Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": ids.id,
        "object": "chat.completion.chunk",
        "created": ids.created,
        "model": ids.model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

/// The last chunk of a stream that asked for usage: no choices, the totals.
fn usage_chunk_json(ids: &ReplyIds, prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "id": ids.id,
        "object": "chat.completion.chunk",
        "created": ids.created,
        "model": ids.model,
        "choices": [],
        "usage": usage_json(prompt_tokens, completion_tokens),
    })
}

fn models_json(name: &str, created: u64) -> Value {
    json!({
        "object": "list",
        "data": [{
            "id": name,
            "object": "model",
            "created": created,
            "owned_by": "ferrotensor",
        }],
    })
}

/// Why a reply ended: the model or a stop string ended it (`stop`), or the
/// token limit or the request timeout did (`length`, as the OpenAI API says
/// for output that was cut off).
fn finish_reason(
    stopped: bool,
    timed_out: bool,
    new_tokens: usize,
    max_new: usize,
) -> &'static str {
    if stopped || (new_tokens < max_new && !timed_out) {
        "stop"
    } else {
        "length"
    }
}

// ---------------------------------------------------------------------------
// Writing responses

fn send_json(
    writer: &mut impl Write,
    status: u16,
    extra: &[(&str, &str)],
    value: &Value,
) -> io::Result<()> {
    let body = serde_json::to_vec(value).map_err(io::Error::other)?;
    http::write_response(writer, status, "application/json", extra, &body)
}

fn send_api_error(writer: &mut impl Write, error: &ApiError) -> io::Result<()> {
    send_json(writer, error.status, &[], &error_json(error))
}

/// Writes one server-sent event.
fn write_event(writer: &mut impl Write, value: &Value) -> io::Result<()> {
    writer.write_all(format!("data: {value}\n\n").as_bytes())?;
    writer.flush()
}

fn write_done(writer: &mut impl Write) -> io::Result<()> {
    writer.write_all(b"data: [DONE]\n\n")?;
    writer.flush()
}

/// Writes the events that end a stream: the text still held back, the chunk
/// with the finish reason, the usage chunk when asked for, and `[DONE]`.
fn finish_stream(
    writer: &mut impl Write,
    ids: &ReplyIds,
    tail: &str,
    reason: &str,
    usage: Option<(usize, usize)>,
) -> io::Result<()> {
    if !tail.is_empty() {
        write_event(writer, &chunk_json(ids, &json!({"content": tail}), None))?;
    }
    write_event(writer, &chunk_json(ids, &json!({}), Some(reason)))?;
    if let Some((prompt_tokens, completion_tokens)) = usage {
        write_event(
            writer,
            &usage_chunk_json(ids, prompt_tokens, completion_tokens),
        )?;
    }
    write_done(writer)
}

// ---------------------------------------------------------------------------
// The request body

/// A chat completions request, checked and reduced to what the model needs.
#[derive(Debug, Clone, PartialEq, Default)]
struct ChatRequest {
    /// The conversation in the ChatML template, ending with the open
    /// assistant turn.
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: Option<u64>,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    /// How to read the tool calls of the reply; `None` when it can have none.
    tools: Option<ReplyTools>,
}

/// A field of `obj` that is present and not `null`.
fn field<'a>(obj: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    obj.get(name).filter(|value| !value.is_null())
}

/// A number field within `lo..=hi`.
fn number(obj: &Map<String, Value>, name: &str, lo: f64, hi: f64) -> ApiResult<Option<f64>> {
    let Some(value) = field(obj, name) else {
        return Ok(None);
    };
    match value.as_f64() {
        Some(x) if (lo..=hi).contains(&x) => Ok(Some(x)),
        _ => Err(ApiError::invalid(format!(
            "{name} must be a number from {lo} to {hi}"
        ))),
    }
}

/// A whole-number field of at least `min`.
fn uint(obj: &Map<String, Value>, name: &str, min: u64) -> ApiResult<Option<u64>> {
    let Some(value) = field(obj, name) else {
        return Ok(None);
    };
    match value.as_u64() {
        Some(x) if x >= min => Ok(Some(x)),
        _ => Err(ApiError::invalid(format!(
            "{name} must be a whole number of at least {min}"
        ))),
    }
}

fn to_usize(value: u64, name: &str) -> ApiResult<usize> {
    usize::try_from(value).map_err(|_| ApiError::invalid(format!("{name} is too large")))
}

/// The text of one message: a string, or an array of text parts.
fn message_text(content: Option<&Value>, index: usize) -> ApiResult<String> {
    match content {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str);
                let piece = part.get("text").and_then(Value::as_str);
                match (kind, piece) {
                    (Some("text"), Some(piece)) => text.push_str(piece),
                    _ => {
                        return Err(ApiError::invalid(format!(
                            "messages[{index}].content has a part that is not text; only text parts are supported"
                        )))
                    }
                }
            }
            Ok(text)
        }
        _ => Err(ApiError::invalid(format!(
            "messages[{index}].content must be a string or an array of text parts"
        ))),
    }
}

/// Validates the request's `messages` array into `(role, content)` pairs.
fn parse_chat_messages(messages: &[Value]) -> ApiResult<Vec<(&'static str, String)>> {
    let mut pairs: Vec<(&'static str, String)> = Vec::with_capacity(messages.len());
    let mut last_role = "";
    for (index, message) in messages.iter().enumerate() {
        let Some(message) = message.as_object() else {
            return Err(ApiError::invalid(format!(
                "messages[{index}] must be an object"
            )));
        };
        let role = match message.get("role").and_then(Value::as_str) {
            Some("system") => "system",
            Some("developer") => "developer",
            Some("user") => "user",
            Some("assistant") => "assistant",
            Some(other) => {
                return Err(ApiError::invalid(format!(
                    "messages[{index}].role {other:?} is not supported; use system, developer, user or assistant"
                )));
            }
            None => {
                return Err(ApiError::invalid(format!(
                    "messages[{index}].role must be a string"
                )))
            }
        };
        let text = message_text(message.get("content"), index)?;
        pairs.push((role, text));
        last_role = role;
    }
    if last_role != "user" {
        return Err(ApiError::invalid(
            "the last message must have the role user",
        ));
    }
    Ok(pairs)
}

/// The conversation formatted with `template`, ending with the open assistant
/// turn.
fn format_chat_prompt(template: ChatTemplate, messages: &[Value]) -> ApiResult<String> {
    let pairs = parse_chat_messages(messages)?;
    let refs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(r, t)| (if *r == "developer" { "system" } else { *r }, t.as_str()))
        .collect();
    Ok(template.format_messages(&refs))
}

/// The conversation formatted with the model's released Jinja chat template.
fn format_model_prompt(
    tokenizer: &ferrotensor_loader::Tokenizer,
    messages: &[Value],
) -> ApiResult<String> {
    let pairs = parse_chat_messages(messages)?;
    let refs: Vec<(&str, &str)> = pairs.iter().map(|(r, t)| (*r, t.as_str())).collect();
    tokenizer
        .render_released_messages(&refs)
        .map_err(ApiError::invalid)?
        .ok_or_else(|| ApiError::new(500, "model has no released chat template"))
}

/// The stop strings of a request: one string or up to four; empty ones are
/// dropped.
fn stop_strings(value: Option<&Value>) -> ApiResult<Vec<String>> {
    let stops = match value {
        None => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(items)) if items.len() <= MAX_STOPS => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| ApiError::invalid("stop must hold only strings"))?,
        Some(Value::Array(_)) => {
            return Err(ApiError::invalid(format!(
                "stop holds at most {MAX_STOPS} strings"
            )))
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "stop must be a string or an array of strings",
            ))
        }
    };
    Ok(stops.into_iter().filter(|stop| !stop.is_empty()).collect())
}

/// Checks settings the server cannot honor across all models, returning any
/// validated `response_format.type` for the template-specific check.
fn check_common_unsupported_fields(obj: &Map<String, Value>) -> ApiResult<Option<&str>> {
    for name in ["frequency_penalty", "presence_penalty"] {
        if let Some(value) = field(obj, name) {
            match value.as_f64() {
                Some(0.0) => {}
                Some(_) => {
                    return Err(ApiError::invalid(format!(
                        "{name} is not supported; omit it or set it to 0"
                    )));
                }
                None => {
                    return Err(ApiError::invalid(format!("{name} must be a number")));
                }
            }
        }
    }
    if let Some(value) = field(obj, "logit_bias") {
        match value.as_object() {
            Some(map) if map.is_empty() => {}
            Some(_) => return Err(ApiError::invalid("logit_bias is not supported")),
            None => return Err(ApiError::invalid("logit_bias must be an object")),
        }
    }
    if let Some(value) = field(obj, "logprobs") {
        match value.as_bool() {
            Some(false) => {}
            Some(true) => return Err(ApiError::invalid("logprobs is not supported")),
            None => return Err(ApiError::invalid("logprobs must be true or false")),
        }
    }
    if field(obj, "top_logprobs").is_some() {
        return Err(ApiError::invalid("top_logprobs is not supported"));
    }
    if let Some(value) = field(obj, "functions") {
        match value.as_array() {
            Some(items) if items.is_empty() => {}
            Some(_) => return Err(ApiError::invalid("functions is not supported")),
            None => return Err(ApiError::invalid("functions must be an array")),
        }
    }
    if field(obj, "function_call").is_some_and(|v| v.as_str() != Some("none")) {
        return Err(ApiError::invalid("function_call is not supported"));
    }
    match field(obj, "response_format") {
        None => Ok(None),
        Some(Value::Object(map)) => match map.get("type").and_then(Value::as_str) {
            Some("text") if map.len() > 1 => Err(ApiError::invalid(
                "response_format with type \"text\" does not accept extra fields",
            )),
            Some(kind) => Ok(Some(kind)),
            None => Err(ApiError::invalid("response_format.type must be a string")),
        },
        Some(_) => Err(ApiError::invalid("response_format must be an object")),
    }
}

/// Rejects `tools` and `tool_choice` on models without a chat template of their own:
/// the built-in ones cannot carry tool definitions.
fn check_chat_without_tools(obj: &Map<String, Value>) -> ApiResult<()> {
    if let Some(tools) = field(obj, "tools") {
        match tools.as_array() {
            Some(items) if items.is_empty() => {}
            Some(_) => {
                return Err(ApiError::invalid(
                    "tools is not supported by this model: it has no chat template of its own",
                ))
            }
            None => return Err(ApiError::invalid("tools must be an array")),
        }
    }
    if field(obj, "tool_choice").is_some_and(|choice| choice.as_str() != Some("none")) {
        return Err(ApiError::invalid(
            "tool_choice is not supported by this model",
        ));
    }
    Ok(())
}

fn reject_non_text_response_format(kind: Option<&str>) -> ApiResult<()> {
    if let Some(kind) = kind.filter(|k| *k != "text") {
        return Err(ApiError::invalid(format!(
            "response_format {kind:?} is not supported by this model"
        )));
    }
    Ok(())
}

impl ChatRequest {
    /// Reads a request body. Unknown fields and the `model` field are
    /// ignored; a `null` field counts as absent; known unsupported request
    /// settings are rejected with 400 naming the field.
    fn parse(body: &[u8], defaults: &Defaults) -> ApiResult<Self> {
        let value: Value = serde_json::from_slice(body)
            .map_err(|e| ApiError::invalid(format!("the body is not valid JSON: {e}")))?;
        let Some(obj) = value.as_object() else {
            return Err(ApiError::invalid("the body must be a JSON object"));
        };
        let messages = field(obj, "messages")
            .and_then(Value::as_array)
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| ApiError::invalid("messages must be a non-empty array"))?;
        let response_format_type = check_common_unsupported_fields(obj)?;
        tools::parallel_calls(obj)?;
        let (prompt, tools) = match &defaults.template {
            Template::Chat(t) => {
                check_chat_without_tools(obj)?;
                reject_non_text_response_format(response_format_type)?;
                (format_chat_prompt(*t, messages)?, None)
            }
            Template::Model(model) => {
                reject_non_text_response_format(response_format_type)?;
                match tools::prompt(model, obj, messages, body)? {
                    Some(prompt_and_tools) => prompt_and_tools,
                    None => (format_model_prompt(&model.tokenizer, messages)?, None),
                }
            }
            Template::Qwen4 => {
                reject_non_text_response_format(response_format_type)?;
                let (prompt, tools) = qwen4::prompt(obj, body)?;
                (prompt, tools)
            }
        };
        let max_tokens = match (
            uint(obj, "max_completion_tokens", 1)?,
            uint(obj, "max_tokens", 1)?,
        ) {
            (Some(n), _) | (None, Some(n)) => to_usize(n, "max_tokens")?,
            (None, None) => defaults.max_tokens,
        }
        .min(defaults.max_tokens_cap);
        let temperature =
            number(obj, "temperature", 0.0, 2.0)?.map_or(defaults.temperature, |t| t as f32);
        let top_p = number(obj, "top_p", 0.0, 1.0)?.map_or(defaults.top_p, |p| p as f32);
        let top_k = match uint(obj, "top_k", 0)? {
            Some(k) => to_usize(k, "top_k")?,
            None => defaults.top_k,
        };
        let seed = uint(obj, "seed", 0)?.or(defaults.seed);
        if field(obj, "n").is_some_and(|n| n.as_u64() != Some(1)) {
            return Err(ApiError::invalid("n must be 1: one choice per request"));
        }
        let stream = match field(obj, "stream") {
            None => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| ApiError::invalid("stream must be true or false"))?,
        };
        let include_usage = field(obj, "stream_options")
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Ok(Self {
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stop: stop_strings(field(obj, "stop"))?,
            stream,
            include_usage,
            tools,
        })
    }
}

// ---------------------------------------------------------------------------
// Stop strings in streamed text

/// Cuts streamed text at the first stop string, holding back text that may
/// be the start of one until the next piece shows which.
struct StopFilter {
    stops: Vec<String>,
    pending: String,
    stopped: bool,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(),
            pending: String::new(),
            stopped: false,
        }
    }

    /// Takes the next piece of text; returns the part that is safe to send.
    fn push(&mut self, delta: &str) -> String {
        if self.stopped {
            return String::new();
        }
        self.pending.push_str(delta);
        if let Some(at) = crate::earliest_stop_text(&self.pending, &self.stops) {
            self.pending.truncate(at);
            self.stopped = true;
            return std::mem::take(&mut self.pending);
        }
        let release = self.pending.len() - self.held_len();
        self.pending.drain(..release).collect()
    }

    /// Whether a stop string ends in `delta`.
    fn would_stop(&self, delta: &str) -> bool {
        let text = format!("{}{delta}", self.pending);
        crate::earliest_stop_text(&text, &self.stops).is_some()
    }

    /// The text still held back when the reply ends.
    fn finish(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    /// The length of the longest end of `pending` that is the start of a stop
    /// string.
    fn held_len(&self) -> usize {
        let mut hold = 0;
        for stop in &self.stops {
            for (end, _) in stop.char_indices().skip(1) {
                if end > hold && self.pending.ends_with(&stop[..end]) {
                    hold = end;
                }
            }
        }
        hold
    }
}

// ---------------------------------------------------------------------------
// Sockets

/// Which `Host` and `Origin` headers the server accepts, so that a web page
/// cannot use the model through the visitor's browser: a page can send a
/// request to 127.0.0.1 (cross-site), and with DNS rebinding can read the
/// answer under its own host name.
#[derive(Debug, Clone)]
struct Guard {
    /// The listener is not on a loopback address, so every `Host` is taken.
    any_host: bool,
    /// The port the listener is bound to.
    port: u16,
    /// The bound address as it appears in a `Host` header, in lower case.
    bound: String,
}

impl Guard {
    fn new(addr: SocketAddr) -> Self {
        let bound = match addr.ip() {
            IpAddr::V4(ip) => ip.to_string(),
            IpAddr::V6(ip) => format!("[{ip}]"),
        };
        Self {
            any_host: !addr.ip().is_loopback(),
            port: addr.port(),
            bound,
        }
    }

    /// Whether `name` (lower case, with brackets for IPv6) names this machine.
    fn is_local_name(&self, name: &str) -> bool {
        matches!(name, "localhost" | "127.0.0.1" | "[::1]") || name == self.bound
    }

    /// Refuses a request with a foreign `Host` (403) or a foreign `Origin`
    /// (403).
    fn check(&self, request: &Request) -> ApiResult<()> {
        if !self.any_host {
            let accepted = request
                .host
                .as_deref()
                .and_then(split_host_port)
                .is_some_and(|(name, port)| {
                    self.is_local_name(&name) && port.unwrap_or(80) == self.port
                });
            if !accepted {
                return Err(ApiError::new(
                    403,
                    format!(
                        "the Host header must name this server (localhost:{port} or 127.0.0.1:{port})",
                        port = self.port
                    ),
                ));
            }
        }
        if let Some(origin) = &request.origin {
            let local = origin_host(origin).is_some_and(|name| self.is_local_name(&name));
            if !local {
                return Err(ApiError::new(
                    403,
                    "requests from a web page of another origin are refused",
                ));
            }
        }
        Ok(())
    }
}

/// A port: digits only, and within `u16`.
fn parse_port(text: &str) -> Option<u16> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.bytes().try_fold(0_u16, |port, digit| {
        port.checked_mul(10)?.checked_add(u16::from(digit - b'0'))
    })
}

/// Splits `host`, `host:port`, `[v6]` or `[v6]:port` into the lower-case name
/// (brackets kept for IPv6) and the port. `None` for anything else, such as
/// a value with a path or user name in it.
fn split_host_port(value: &str) -> Option<(String, Option<u16>)> {
    let odd = |b: u8| b <= b' ' || b == 0x7f || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#');
    if value.is_empty() || value.bytes().any(odd) {
        return None;
    }
    let (name, port) = if let Some(rest) = value.strip_prefix('[') {
        let (inner, after) = rest.split_once(']')?;
        let port = if after.is_empty() {
            None
        } else {
            Some(after.strip_prefix(':')?)
        };
        (format!("[{inner}]"), port)
    } else {
        match value.split_once(':') {
            Some((name, port)) => (name.to_string(), Some(port)),
            None => (value.to_string(), None),
        }
    };
    if name.is_empty() {
        return None;
    }
    let port = match port {
        None => None,
        Some(text) => Some(parse_port(text)?),
    };
    Some((name.to_ascii_lowercase(), port))
}

/// The host name of an `Origin` value such as `http://localhost:3000`; `None`
/// for `null` and anything that is not an http or https origin.
fn origin_host(origin: &str) -> Option<String> {
    let lower = origin.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))?;
    split_host_port(rest).map(|(name, _)| name)
}

/// Whether a `Content-Type` value is `application/json`, with parameters such
/// as `; charset=utf-8` allowed.
fn is_json(content_type: Option<&str>) -> bool {
    content_type
        .and_then(|value| value.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("application/json"))
}

/// A chat request that waits for the model, and the connection to answer on.
struct Job {
    request: ChatRequest,
    stream: TcpStream,
}

enum ChatSink {
    One(SyncSender<Job>),
    Many(Arc<many::Desk>),
}

/// What the connection threads share.
struct Shared {
    name: String,
    created: u64,
    sink: ChatSink,
    active: AtomicUsize,
    guard: Guard,
}

/// Counts one open connection until it is dropped.
struct Slot(Arc<Shared>);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Accepts connections for good, one thread each.
fn accept_loop(listener: TcpListener, shared: Arc<Shared>, defaults: Arc<Defaults>) {
    let max_connections = match shared.sink {
        ChatSink::Many(_) => many::MANY_MAX_CONNECTIONS,
        ChatSink::One(_) => MAX_CONNECTIONS,
    };
    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(stream) => stream,
            Err(e) => {
                log::warn!("accept failed: {e}");
                thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        let over = shared.active.fetch_add(1, Ordering::SeqCst) >= max_connections;
        let slot = Slot(Arc::clone(&shared));
        if over {
            reject_busy(stream, "too many open connections; try again");
            continue;
        }
        let (shared, defaults) = (Arc::clone(&shared), Arc::clone(&defaults));
        let spawned = thread::Builder::new()
            .name("serve-connection".into())
            .spawn(move || {
                let _slot = slot;
                if let Err(e) = serve_connection(stream, &shared, &defaults) {
                    log::debug!("connection ended with an error: {e}");
                }
            });
        if let Err(e) = spawned {
            log::warn!("cannot start a connection thread: {e}");
        }
    }
}

/// Answers a connection that is over the limit with a 503.
fn reject_busy(mut stream: TcpStream, message: &str) {
    if stream
        .set_write_timeout(Some(Duration::from_secs(1)))
        .is_err()
    {
        return;
    }
    if let Err(e) = send_api_error(&mut stream, &ApiError::new(503, message)) {
        log::debug!("cannot send the busy reply: {e}");
        return;
    }
    let closed = stream.shutdown(Shutdown::Write);
    let ready = closed.and_then(|()| stream.set_nonblocking(true));
    if let Err(e) = ready.and_then(|()| drain(&mut stream)) {
        log::debug!("nothing more to read from a refused client: {e}");
    }
}

/// Drops at most `DRAIN_BYTES`: the thread that accepts connections must not wait for more.
fn drain(stream: &mut impl Read) -> io::Result<u64> {
    io::copy(&mut stream.take(DRAIN_BYTES as u64), &mut io::sink())
}

/// Reads one request from `stream` and answers it.
fn serve_connection(mut stream: TcpStream, shared: &Shared, defaults: &Defaults) -> io::Result<()> {
    if let Err(e) = stream.set_nodelay(true) {
        log::debug!("cannot disable Nagle on connection: {e}");
    }
    stream.set_read_timeout(Some(READ_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    let read_half = stream.try_clone()?;
    let mut reader = BufReader::new(Deadline::new(read_half, Instant::now() + REQUEST_DEADLINE));
    match http::read_request(&mut reader, &mut stream, &LIMITS) {
        Ok(request) => route(request, stream, shared, defaults),
        Err(error) => reject_request(stream, &error),
    }
}

/// Answers a request that could not be read, then reads and drops what the
/// client still sends, so that closing does not reset the connection before
/// it has read the answer.
fn reject_request(mut stream: TcpStream, error: &HttpError) -> io::Result<()> {
    let Some(status) = error.status() else {
        return Ok(());
    };
    send_api_error(&mut stream, &ApiError::new(status, error.to_string()))?;
    stream.shutdown(Shutdown::Write)?;
    let start = Instant::now();
    let mut sink = [0_u8; 4096];
    let mut total = 0;
    while total < DRAIN_BYTES && start.elapsed() < DRAIN_TIME {
        stream.set_read_timeout(Some(Duration::from_millis(250)))?;
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(n) => total += n,
        }
    }
    Ok(())
}

fn route(
    request: Request,
    mut stream: TcpStream,
    shared: &Shared,
    defaults: &Defaults,
) -> io::Result<()> {
    if let Err(error) = shared.guard.check(&request) {
        return send_api_error(&mut stream, &error);
    }
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => send_json(&mut stream, 200, &[], &json!({"status": "ok"})),
        ("GET", "/v1/models") => send_json(
            &mut stream,
            200,
            &[],
            &models_json(&shared.name, shared.created),
        ),
        ("POST", "/v1/chat/completions") if !is_json(request.content_type.as_deref()) => {
            // A form from another site cannot send this type without a
            // preflight, which the server never approves.
            send_api_error(
                &mut stream,
                &ApiError::new(415, "the Content-Type must be application/json"),
            )
        }
        ("POST", "/v1/chat/completions") => chat(&request.body, stream, shared, defaults),
        (_, "/health" | "/v1/models") => method_not_allowed(&mut stream, &request, "GET"),
        (_, "/v1/chat/completions") => method_not_allowed(&mut stream, &request, "POST"),
        _ => send_api_error(
            &mut stream,
            &ApiError::new(
                404,
                format!("no route for {} {}", request.method, request.path),
            ),
        ),
    }
}

fn method_not_allowed(stream: &mut TcpStream, request: &Request, allow: &str) -> io::Result<()> {
    let error = ApiError::new(
        405,
        format!(
            "{} is not allowed on {}; use {allow}",
            request.method, request.path
        ),
    );
    send_json(stream, 405, &[("Allow", allow)], &error_json(&error))
}

/// Checks a chat request and puts it on the queue for the model.
fn chat(
    body: &[u8],
    mut stream: TcpStream,
    shared: &Shared,
    defaults: &Defaults,
) -> io::Result<()> {
    let request = match ChatRequest::parse(body, defaults) {
        Ok(request) => request,
        Err(error) => return send_api_error(&mut stream, &error),
    };
    let queue = match &shared.sink {
        ChatSink::Many(desk) => return desk.answer(&request, stream),
        ChatSink::One(queue) => queue,
    };
    match queue.try_send(Job { request, stream }) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(mut job)) => send_api_error(
            &mut job.stream,
            &ApiError::new(503, "the server is busy; try again"),
        ),
        Err(TrySendError::Disconnected(mut job)) => send_api_error(
            &mut job.stream,
            &ApiError::new(500, "the server is shutting down"),
        ),
    }
}

// ---------------------------------------------------------------------------
// The model side

/// Guards one accepted job socket: skips dropped clients, sets the reply
/// write timeout, and shuts the socket down on drop.
struct JobSocket(TcpStream);

impl JobSocket {
    fn accept(stream: TcpStream) -> Option<Self> {
        if client_left(&stream) {
            log::debug!("the client left before its request started");
            drop(Self(stream));
            return None;
        }
        if let Err(e) = stream.set_write_timeout(Some(REPLY_WRITE_TIMEOUT)) {
            log::debug!("cannot set the write timeout: {e}");
            drop(Self(stream));
            return None;
        }
        Some(Self(stream))
    }

    fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.0
    }
}

impl Drop for JobSocket {
    fn drop(&mut self) {
        if let Err(e) = self.0.shutdown(Shutdown::Both) {
            log::debug!("cannot close the connection: {e}");
        }
    }
}

/// Shared OpenAI reply transport for streamed (SSE) and buffered (JSON)
/// responses across model backends.
struct ReplyTransport<'a> {
    stream: &'a mut TcpStream,
    request: &'a ChatRequest,
    ids: ReplyIds,
    filter: StopFilter,
    reader: Option<ReplyReader>,
    text: String,
    calls: Vec<ToolCallRecord>,
    stream_started: bool,
    /// When the client last got something, and how long it may then wait.
    last_sent: Instant,
    keep_alive_after: Duration,
    write_error: Option<io::Error>,
}

impl<'a> ReplyTransport<'a> {
    fn open(
        stream: &'a mut TcpStream,
        request: &'a ChatRequest,
        ids: ReplyIds,
    ) -> io::Result<Self> {
        let mut t = Self::open_deferred(stream, request, ids);
        t.ensure_stream_started();
        t.take_write_error()?;
        Ok(t)
    }

    fn open_deferred(stream: &'a mut TcpStream, request: &'a ChatRequest, ids: ReplyIds) -> Self {
        Self {
            stream,
            request,
            ids,
            filter: StopFilter::new(&request.stop),
            reader: request.tools.as_ref().map(|t| t.reader(&request.prompt)),
            text: String::new(),
            calls: Vec::new(),
            stream_started: false,
            last_sent: Instant::now(),
            keep_alive_after: KEEP_ALIVE,
            write_error: None,
        }
    }

    fn ensure_stream_started(&mut self) -> bool {
        if !self.request.stream || self.stream_started || self.write_error.is_some() {
            return self.write_error.is_some();
        }
        let role = json!({"role": "assistant", "content": ""});
        let r = http::write_event_stream_head(self.stream)
            .and_then(|()| write_event(self.stream, &chunk_json(&self.ids, &role, None)));
        self.stream_started = r.is_ok();
        self.write_error = r.err();
        self.write_error.is_some()
    }

    fn send_event(&mut self, event: &Value) -> bool {
        if self.ensure_stream_started() {
            return true;
        }
        if self.write_error.is_none() {
            if let Err(e) = write_event(self.stream, event) {
                self.write_error = Some(e);
                return true;
            }
            self.last_sent = Instant::now();
        }
        false
    }

    /// Takes the next text of the model: the answer goes out as it comes, a tool call
    /// once it is whole. Returns `true` if a socket write failed.
    fn push_text(&mut self, delta: &str) -> bool {
        let Some(reader) = &mut self.reader else {
            return self.push_answer(delta);
        };
        let pieces = reader.push(delta);
        self.push_pieces(pieces);
        if self.last_sent.elapsed() >= self.keep_alive_after {
            self.keep_alive();
        }
        self.has_write_error()
    }

    fn push_pieces(&mut self, pieces: Vec<ReplyPiece>) {
        for piece in pieces {
            match piece {
                ReplyPiece::Text(text) => {
                    self.push_answer(&text);
                }
                // No part of the answer, unless a stop string in it ends the reply.
                ReplyPiece::Space(space) => {
                    if self.filter.would_stop(&space) {
                        self.push_answer(&space);
                    }
                }
                ReplyPiece::Call(call) => self.push_tool_call(call.name, call.arguments),
            }
        }
    }

    /// Feeds text through the stop filter and emits or buffers the safe piece.
    /// Returns `true` if a socket write failed on this call.
    fn push_answer(&mut self, delta: &str) -> bool {
        let piece = self.filter.push(delta);
        if piece.is_empty() {
            return false;
        }
        if self.request.stream {
            let event = chunk_json(&self.ids, &json!({"content": piece}), None);
            self.send_event(&event)
        } else {
            self.text.push_str(&piece);
            false
        }
    }

    /// Records a tool call. A stream gets its name first and then its arguments, as
    /// clients of the API expect.
    fn push_tool_call(&mut self, name: String, arguments: String) {
        if self.filter.stopped {
            return;
        }
        let index = self.calls.len();
        let id = format!("{}_{index}", self.ids.id.replacen("chatcmpl-", "call_", 1));
        if self.request.stream {
            let begun = json!({
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": ""},
            });
            let filled = json!({"index": index, "function": {"arguments": arguments}});
            for piece in [begun, filled] {
                let event = chunk_json(&self.ids, &json!({"tool_calls": [piece]}), None);
                self.send_event(&event);
            }
        }
        self.calls.push(ToolCallRecord {
            id,
            name,
            arguments,
        });
    }

    /// Whether the reply is over for the client: a stop string came, or the one call
    /// that was allowed.
    fn stopped(&self) -> bool {
        self.filter.stopped || self.reader.as_ref().is_some_and(ReplyReader::ended)
    }

    fn has_write_error(&self) -> bool {
        self.write_error.is_some()
    }

    fn client_gone(&self) -> bool {
        self.write_error.is_some()
            || ((!self.request.stream || !self.stream_started) && client_left(self.stream))
    }

    fn take_write_error(&mut self) -> io::Result<()> {
        self.write_error.take().map_or(Ok(()), Err)
    }

    /// Writes an SSE comment while prefill runs once streaming headers are sent.
    fn keep_alive(&mut self) {
        if self.request.stream && self.stream_started && self.write_error.is_none() {
            let sent = self
                .stream
                .write_all(b": running the prompt\n\n")
                .and_then(|()| self.stream.flush());
            if let Err(e) = sent {
                self.write_error = Some(e);
            }
            self.last_sent = Instant::now();
        }
    }

    /// Delivers `error` as an HTTP error before headers, or as an SSE error event after.
    fn fail_with(mut self, error: &ApiError) -> io::Result<()> {
        self.take_write_error()?;
        if self.request.stream && self.stream_started {
            write_event(self.stream, &error_json(error))?;
            return write_done(self.stream);
        }
        send_api_error(self.stream, error)
    }

    /// Delivers a generation error on either a streamed or buffered reply.
    fn fail(
        self,
        err: &(dyn std::error::Error + 'static),
        client_gone: bool,
        log_stderr: bool,
    ) -> io::Result<()> {
        if client_gone && self.write_error.is_none() {
            return Ok(());
        }
        let status = if err.is::<Unmet>() { 400 } else { 500 };
        let error = ApiError::new(status, err.to_string());
        if log_stderr {
            eprintln!("request failed: {error:?}");
        }
        self.fail_with(&error)
    }

    /// Flushes held text and sends the final SSE chunks or JSON completion.
    fn finish(
        mut self,
        timed_out: bool,
        prompt_tokens: usize,
        completion_tokens: usize,
        max_new: usize,
    ) -> io::Result<()> {
        let why = |stopped| finish_reason(stopped, timed_out, completion_tokens, max_new);
        let stopped = self.stopped();
        if let Some(mut reader) = self.reader.take() {
            let pieces = reader.finish(why(stopped) == "length");
            self.push_pieces(pieces);
        }
        let tail = self.filter.finish();
        if let Some(io_error) = self.write_error.take() {
            return Err(io_error);
        }
        let reason = match why(stopped || self.filter.stopped) {
            "stop" if !self.calls.is_empty() => "tool_calls",
            reason => reason,
        };
        if self.request.stream {
            self.ensure_stream_started();
            self.take_write_error()?;
            let usage = self
                .request
                .include_usage
                .then_some((prompt_tokens, completion_tokens));
            finish_stream(self.stream, &self.ids, &tail, reason, usage)
        } else {
            self.text.push_str(&tail);
            let body = completion_json_with_tools(
                &self.ids,
                &self.text,
                &self.calls,
                reason,
                prompt_tokens,
                completion_tokens,
            );
            send_json(self.stream, 200, &[], &body)
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Steps until the device refuses memory; 0 is never.
    static REFUSE_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Counts a step of a test. The one that shall fail gets a buffer that the device refuses among
/// its commands, which wgpu then drops as a whole.
#[cfg(test)]
fn refuse_when_due(ctx: &ferrotensor_backend::WgpuContext, engine: &ComputeEngine) {
    if REFUSE_AT.replace(REFUSE_AT.get().saturating_sub(1)) == 1 {
        let too_large = ctx.device.limits().max_buffer_size as usize / 4 + 1024;
        let [refused, given] = [too_large, 1].map(|n| UnifiedTensor::empty(ctx, &[n]));
        engine.copy_tensor_slice(ctx, &refused, 0, &given, 0, 4);
    }
}

/// The loaded model and the KV cache that serves one request after another.
struct Engine<'a> {
    base: &'a Loaded,
    model: &'a Lfm2Model,
    kv_dtype: KvCacheDtype,
    cache: Option<DecodeCache>,
    /// Built-in chat template when the model has no released Jinja template;
    /// `None` when requests were rendered by the model's own Jinja template.
    template: Option<ChatTemplate>,
    ids: IdGenerator,
    /// The context length for a model whose config has none.
    context: usize,
    /// How long one reply may take to generate.
    timeout: Duration,
    /// Why the last reply failed, when the device was lost with it.
    lost: Option<String>,
}

/// Whether the client of `stream` has closed or reset the connection, found
/// with a peek that does not block and takes no bytes (a client that closed
/// only its sending side counts as gone too).
fn client_left(stream: &TcpStream) -> bool {
    if let Err(e) = stream.set_nonblocking(true) {
        log::debug!("cannot check the client: {e}");
        return false;
    }
    let mut byte = [0_u8; 1];
    let left = match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(
            e.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted | io::ErrorKind::TimedOut
        ),
    };
    if let Err(e) = stream.set_nonblocking(false) {
        log::debug!("cannot restore the connection mode: {e}");
        return true;
    }
    left
}

/// The reply tokens that fit after a prompt of `prompt_len` tokens in a
/// context of `limit` positions, at most `max_tokens`.
///
/// # Errors
/// A 400 when not even one token fits.
fn fit_reply(limit: usize, prompt_len: usize, max_tokens: usize) -> ApiResult<usize> {
    match new_tokens_within(limit, prompt_len, max_tokens) {
        Some(room) if room > 0 => Ok(room),
        _ => Err(ApiError::invalid(format!(
            "the conversation has {prompt_len} tokens and the context holds {limit}, so no reply fits"
        ))
        .with_code("context_length_exceeded")),
    }
}

impl Engine<'_> {
    /// Answers one request on its connection and closes the connection. A
    /// client that left while it waited in the queue is skipped.
    async fn answer(&mut self, job: Job) {
        let Some(mut socket) = JobSocket::accept(job.stream) else {
            return;
        };
        if let Err(e) = self.reply(&job.request, socket.stream_mut()).await {
            log::debug!("the client did not take the reply: {e}");
        }
    }

    /// Encodes the prompt and fits the reply into the model's context.
    fn prepare(&self, request: &ChatRequest) -> ApiResult<(Prompt, usize)> {
        let ids = match self.template {
            Some(t) => self.base.tokenizer.encode_templated(t, &request.prompt),
            None => self.base.tokenizer.encode_released_prompt(&request.prompt),
        }
        .map_err(|e| ApiError::new(500, e))?;
        let limit = self
            .base
            .config
            .max_position_embeddings
            .unwrap_or(self.context);
        let max_new = fit_reply(limit, ids.len(), request.max_tokens)?;
        let prompt = match self.template {
            Some(t) => Prompt::for_template(&self.base.tokenizer, &self.base.config, t, ids),
            None => Prompt::for_model_chat(&self.base.tokenizer, &self.base.config, ids),
        };
        Ok((prompt, max_new))
    }

    /// Makes the KV cache once; later requests reuse and grow it. A model
    /// without a cache runs the whole prompt every time.
    fn ensure_cache(&mut self, needed: usize) {
        if self.cache.is_some() {
            return;
        }
        let wanted = needed.max(MIN_CACHE_POSITIONS);
        let limit = self
            .base
            .config
            .max_position_embeddings
            .unwrap_or(self.context);
        let capacity = wanted.min(limit).max(needed);
        self.cache = DecodeCache::new(self.base, self.model, capacity, self.kv_dtype);
    }

    async fn reply(&mut self, request: &ChatRequest, stream: &mut TcpStream) -> io::Result<()> {
        let (mut prompt, max_new) = match self.prepare(request) {
            Ok(prepared) => prepared,
            Err(error) => return send_api_error(stream, &error),
        };
        if request.tools.is_none() {
            prompt.stop_text.clone_from(&request.stop);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        prompt.cancel = Some(Arc::clone(&cancel));
        let mut transport = ReplyTransport::open(stream, request, self.ids.next())?;
        let base = self.base;
        let (mut errors, mut fault) = (base.ctx.watch_errors(), None);
        self.ensure_cache(prompt.ids.len().saturating_add(max_new));
        #[cfg(test)]
        refuse_when_due(&base.ctx, &base.engine);
        let mut sampler = Sampler::new(
            request.temperature,
            request.top_k,
            request.top_p,
            request.seed,
        );
        // The deadline of this reply; no deadline when the sum overflows.
        let mut guard = ReplyTokenGuard::new(
            Arc::clone(&cancel),
            Instant::now().checked_add(self.timeout),
        );
        let result = generate_tokens(
            self.base,
            self.model,
            &prompt,
            max_new,
            &mut sampler,
            self.cache.as_mut(),
            0,
            |delta| {
                #[cfg(test)]
                refuse_when_due(&base.ctx, &base.engine);
                // The text of a step that failed must not go out.
                fault = fault.take().or_else(|| errors.read().err());
                if fault.is_some() {
                    cancel.store(true, Ordering::Relaxed);
                } else {
                    guard.on_delta(delta, &mut transport);
                }
            },
        )
        .await;
        let read = fault.map_or_else(|| errors.finish(), Err);
        let decoded = match read.map_err(Into::into).and(result) {
            Ok(decoded) => decoded,
            Err(e) => {
                // The cache and the idle buffers may hold a half-run request: start anew.
                self.cache = None;
                base.ctx.pool.clear();
                self.lost = (!many::device_alive(&base.ctx)).then(|| e.to_string());
                return transport.fail(e.as_ref(), guard.client_gone, false);
            }
        };
        if guard.client_gone {
            if let Some(io_error) = transport.write_error.take() {
                return Err(io_error);
            }
            log::debug!("the client left during a reply");
            return Ok(());
        }
        transport.finish(
            guard.timed_out,
            prompt.ids.len(),
            decoded.new_tokens,
            max_new,
        )
    }
}

/// Per-token timeout, disconnect, and text-forwarding guard shared by
/// [`Engine::answer`] and unit tests.
struct ReplyTokenGuard {
    cancel: Arc<AtomicBool>,
    deadline: Option<Instant>,
    timed_out: bool,
    client_gone: bool,
    until_check: usize,
}

impl ReplyTokenGuard {
    fn new(cancel: Arc<AtomicBool>, deadline: Option<Instant>) -> Self {
        Self {
            cancel,
            deadline,
            timed_out: false,
            client_gone: false,
            until_check: CLIENT_CHECK_TOKENS,
        }
    }

    /// Runs once per generated token (including when `delta` is empty while
    /// holding back an incomplete UTF-8 character) so timeout and disconnect
    /// checks stay active.
    fn on_delta(&mut self, delta: &str, transport: &mut ReplyTransport<'_>) {
        if !self.cancel.load(Ordering::Relaxed) {
            self.until_check = self.until_check.saturating_sub(1);
            if self.deadline.is_some_and(|at| Instant::now() >= at) {
                self.timed_out = true;
                self.cancel.store(true, Ordering::Relaxed);
            } else if self.until_check == 0 && transport.client_gone() {
                self.client_gone = true;
                self.cancel.store(true, Ordering::Relaxed);
            }
        }
        if self.until_check == 0 {
            self.until_check = CLIENT_CHECK_TOKENS;
        }
        if !self.client_gone
            && !transport.has_write_error()
            && !delta.is_empty()
            // The generation knows the stop strings itself, but not where a call ends.
            && (transport.push_text(delta) || (transport.reader.is_some() && transport.stopped()))
        {
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_loader::Tokenizer;
    use std::net::SocketAddr;
    use std::sync::mpsc::Receiver;

    pub(super) fn defaults() -> Defaults {
        Defaults {
            max_tokens: 128,
            max_tokens_cap: 2048,
            temperature: 0.7,
            top_k: 50,
            top_p: 0.9,
            seed: None,
            template: Template::Chat(ChatTemplate::ChatMl),
        }
    }

    fn parse(body: &str) -> ApiResult<ChatRequest> {
        ChatRequest::parse(body.as_bytes(), &defaults())
    }

    fn rejected(body: &str) -> ApiError {
        parse(body).expect_err("the request should be refused")
    }

    pub(super) fn ids() -> ReplyIds {
        ReplyIds {
            id: "chatcmpl-1".into(),
            created: 1_700_000_000,
            model: "tiny".into(),
        }
    }

    // --- flags -------------------------------------------------------------

    pub(super) fn serve_args(flags: &[&str]) -> ServeArgs {
        use clap::Parser;
        let args = ["ferrotensor", "serve", "--model", "m"].into_iter();
        let cli = crate::Cli::try_parse_from(args.chain(flags.iter().copied())).expect("parse");
        match cli.command {
            crate::Command::Serve(args) => args,
            _ => panic!("serve parsed as another command"),
        }
    }

    #[test]
    fn the_defaults_listen_on_the_loopback_address_only() {
        let args = serve_args(&[]);
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8080);
        assert!(args.lora.is_none());
        assert_eq!(
            Defaults::from_args(&args.sampling, args.max_tokens_cap),
            defaults()
        );
    }

    #[test]
    fn the_limit_flags_have_safe_defaults_and_are_taken() {
        let args = serve_args(&[]);
        assert_eq!(args.max_context, 4096);
        assert_eq!(args.max_tokens_cap, 2048);
        assert_eq!(args.request_timeout, 300);
        let args = serve_args(&[
            "--max-context",
            "100",
            "--max-tokens-cap",
            "7",
            "--request-timeout",
            "9",
        ]);
        assert_eq!(
            (args.max_context, args.max_tokens_cap, args.request_timeout),
            (100, 7, 9)
        );
    }

    #[test]
    fn serve_takes_the_model_adapter_address_and_sampling_flags() {
        let args = serve_args(&[
            "--lora",
            "a.safetensors",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--max-new-tokens",
            "9",
            "--temperature",
            "0",
            "--seed",
            "3",
            "--f32-kv-cache",
        ]);
        assert_eq!(args.lora.as_deref(), Some(Path::new("a.safetensors")));
        assert_eq!((args.host.as_str(), args.port), ("0.0.0.0", 9000));
        assert!(args.kv_cache.f32_kv_cache);
        let want = Defaults {
            max_tokens: 9,
            temperature: 0.0,
            seed: Some(3),
            ..defaults()
        };
        assert_eq!(
            Defaults::from_args(&args.sampling, args.max_tokens_cap),
            want
        );
    }

    // --- request mapping ---------------------------------------------------

    #[test]
    fn a_refused_client_that_keeps_sending_is_read_no_further() {
        let mut endless = io::repeat(b'x').take(1 << 24);
        assert_eq!(drain(&mut endless).unwrap(), DRAIN_BYTES as u64);
    }

    #[test]
    fn a_plain_request_takes_the_defaults() {
        let request = parse(r#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!(
            request,
            ChatRequest {
                prompt: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".into(),
                max_tokens: 128,
                temperature: 0.7,
                top_p: 0.9,
                top_k: 50,
                seed: None,
                stop: Vec::new(),
                stream: false,
                include_usage: false,
                tools: None,
            }
        );
    }

    #[test]
    fn every_field_maps_to_its_option() {
        let request = parse(
            r#"{"model":"anything","messages":[{"role":"user","content":"hi"}],
                "max_tokens":9,"temperature":0.25,"top_p":0.5,"top_k":3,"seed":42,
                "stop":["a","","b"],"stream":true,"stream_options":{"include_usage":true},
                "n":1,"unknown":[1,2]}"#,
        )
        .unwrap();
        assert_eq!(request.max_tokens, 9);
        assert_eq!(request.temperature, 0.25);
        assert_eq!(request.top_p, 0.5);
        assert_eq!(request.top_k, 3);
        assert_eq!(request.seed, Some(42));
        assert_eq!(request.stop, ["a", "b"]);
        assert!(request.stream);
        assert!(request.include_usage);
    }

    #[test]
    fn max_completion_tokens_wins_over_max_tokens() {
        let request = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":5,"max_completion_tokens":7}"#,
        )
        .unwrap();
        assert_eq!(request.max_tokens, 7);
    }

    #[test]
    fn max_tokens_is_cut_to_the_cap() {
        let body =
            |field: &str| format!(r#"{{"messages":[{{"role":"user","content":"x"}}],{field}}}"#);
        for field in [
            r#""max_tokens":2049"#,
            r#""max_tokens":4000000000"#,
            r#""max_completion_tokens":4000000000"#,
        ] {
            assert_eq!(parse(&body(field)).unwrap().max_tokens, 2048, "{field}");
        }
        assert_eq!(
            parse(&body(r#""max_tokens":2048"#)).unwrap().max_tokens,
            2048
        );
        assert_eq!(
            parse(&body(r#""max_tokens":2047"#)).unwrap().max_tokens,
            2047
        );
        // The largest whole number: cut to the cap, or refused where a
        // `usize` is too small for it. Never a wrap-around.
        match parse(&body(r#""max_tokens":18446744073709551615"#)) {
            Ok(request) => assert_eq!(request.max_tokens, 2048),
            Err(error) => assert_eq!(error.status, 400),
        }
        // The flag default is cut too.
        let big_default = Defaults {
            max_tokens: 5000,
            ..defaults()
        };
        let request = ChatRequest::parse(
            br#"{"messages":[{"role":"user","content":"x"}]}"#,
            &big_default,
        )
        .unwrap();
        assert_eq!(request.max_tokens, 2048);
    }

    #[test]
    fn the_reply_room_follows_the_context_without_overflow() {
        assert_eq!(fit_reply(4096, 100, 2048).unwrap(), 2048);
        assert_eq!(fit_reply(4096, 4000, 2048).unwrap(), 96);
        assert_eq!(fit_reply(4096, 4095, 10).unwrap(), 1);
        assert_eq!(fit_reply(usize::MAX, 0, usize::MAX).unwrap(), usize::MAX);
        for (limit, prompt, max_tokens) in [
            (4096, 4096, 1),
            (4096, 4097, 1),
            (4096, usize::MAX, usize::MAX),
            (0, 0, 1),
        ] {
            let error = fit_reply(limit, prompt, max_tokens).unwrap_err();
            assert_eq!(error.status, 400, "{limit} {prompt} {max_tokens}");
            assert_eq!(error.code, Some("context_length_exceeded"));
            assert!(error.message.contains(&prompt.to_string()));
        }
        // The sums the server takes of these stay put at the top.
        assert_eq!(usize::MAX.saturating_add(usize::MAX), usize::MAX);
        assert_eq!(usage_json(usize::MAX, 1)["total_tokens"], json!(usize::MAX));
    }

    #[test]
    fn null_counts_as_absent() {
        let request = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":null,"temperature":null,
                "stop":null,"stream":null,"seed":null,"n":null}"#,
        )
        .unwrap();
        assert_eq!(request.max_tokens, 128);
        assert_eq!(request.temperature, 0.7);
        assert!(request.stop.is_empty());
        assert!(!request.stream);
    }

    #[test]
    fn a_seed_in_the_flags_is_the_default_seed() {
        let with_seed = Defaults {
            seed: Some(5),
            ..defaults()
        };
        let body = br#"{"messages":[{"role":"user","content":"x"}]}"#;
        assert_eq!(ChatRequest::parse(body, &with_seed).unwrap().seed, Some(5));
    }

    #[test]
    fn a_single_stop_string_is_one_stop() {
        let request =
            parse(r#"{"messages":[{"role":"user","content":"x"}],"stop":"END"}"#).unwrap();
        assert_eq!(request.stop, ["END"]);
    }

    #[test]
    fn text_parts_join_and_developer_is_system() {
        let request = parse(
            r#"{"messages":[
                {"role":"developer","content":"be brief"},
                {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            request.prompt,
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn the_prompt_equals_the_chat_command_template() {
        let request = parse(
            r#"{"messages":[
                {"role":"system","content":"sys"},
                {"role":"user","content":"a"},
                {"role":"assistant","content":"b"},
                {"role":"user","content":"c"}]}"#,
        )
        .unwrap();
        let want = Tokenizer::conversation_prompt(Some("sys"), &["a", "b", "c"]);
        assert_eq!(request.prompt, want);
        let no_system = parse(r#"{"messages":[{"role":"user","content":"a"}]}"#).unwrap();
        assert_eq!(
            no_system.prompt,
            Tokenizer::conversation_prompt(None, &["a"])
        );
    }

    #[test]
    fn bad_requests_are_400_with_a_reason() {
        let user = r#""messages":[{"role":"user","content":"x"}]"#;
        let cases: Vec<(String, &str)> = vec![
            ("not json".into(), "not valid JSON"),
            ("[1]".into(), "JSON object"),
            ("{}".into(), "messages must be a non-empty array"),
            (r#"{"messages":[]}"#.into(), "non-empty array"),
            (r#"{"messages":"hi"}"#.into(), "non-empty array"),
            (r#"{"messages":[1]}"#.into(), "messages[0] must be an object"),
            (r#"{"messages":[{"content":"x"}]}"#.into(), "role must be a string"),
            (
                r#"{"messages":[{"role":"tool","content":"x"}]}"#.into(),
                "not supported",
            ),
            (r#"{"messages":[{"role":"user"}]}"#.into(), "content must be"),
            (
                r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#.into(),
                "not text",
            ),
            (
                r#"{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}"#
                    .into(),
                "last message",
            ),
            (format!("{{{user},\"max_tokens\":0}}"), "max_tokens"),
            (format!("{{{user},\"max_tokens\":-3}}"), "max_tokens"),
            (format!("{{{user},\"max_tokens\":1.5}}"), "max_tokens"),
            (format!("{{{user},\"max_tokens\":\"9\"}}"), "max_tokens"),
            (format!("{{{user},\"temperature\":2.5}}"), "temperature"),
            (format!("{{{user},\"temperature\":-0.1}}"), "temperature"),
            (format!("{{{user},\"top_p\":1.5}}"), "top_p"),
            (format!("{{{user},\"top_k\":-1}}"), "top_k"),
            (format!("{{{user},\"seed\":-1}}"), "seed"),
            (format!("{{{user},\"n\":2}}"), "n must be 1"),
            (format!("{{{user},\"stream\":\"yes\"}}"), "stream must be"),
            (format!("{{{user},\"stop\":5}}"), "stop must be"),
            (format!("{{{user},\"stop\":[1]}}"), "only strings"),
            (
                format!("{{{user},\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}}"),
                "at most 4",
            ),
        ];
        for (body, reason) in &cases {
            let error = parse(body).expect_err(body);
            assert_eq!(error.status, 400, "{body}");
            assert!(error.message.contains(*reason), "{body}: {}", error.message);
        }
    }

    #[test]
    fn extreme_values_are_accepted_at_their_bounds() {
        let request = parse(
            r#"{"messages":[{"role":"user","content":"x"}],"temperature":0,"top_p":0,"top_k":0,"seed":0,"max_tokens":1}"#,
        )
        .unwrap();
        assert_eq!(request.temperature, 0.0);
        assert_eq!(request.top_p, 0.0);
        assert_eq!(request.top_k, 0);
        assert_eq!(request.seed, Some(0));
        assert_eq!(request.max_tokens, 1);
        let hot = rejected(r#"{"messages":[{"role":"user","content":"x"}],"temperature":3}"#);
        assert_eq!(hot.status, 400);
    }

    #[test]
    fn unsupported_request_settings_are_rejected_with_400_naming_the_field() {
        let user = r#""messages":[{"role":"user","content":"x"}]"#;
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#;
        let rejected_cases = [
            (
                format!(r#"{{{user},"response_format":{{"type":"json_object"}}}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"response_format":{{"type":"json_schema"}}}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"response_format":"json_object"}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"response_format":{{}}}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"response_format":{{"type":"text","json_schema":{{}}}}}}"#),
                "response_format",
            ),
            (
                format!(r#"{{{user},"frequency_penalty":0.5}}"#),
                "frequency_penalty",
            ),
            (
                format!(r#"{{{user},"frequency_penalty":-0.5}}"#),
                "frequency_penalty",
            ),
            (
                format!(r#"{{{user},"frequency_penalty":"high"}}"#),
                "frequency_penalty",
            ),
            (
                format!(r#"{{{user},"presence_penalty":0.5}}"#),
                "presence_penalty",
            ),
            (
                format!(r#"{{{user},"presence_penalty":-0.5}}"#),
                "presence_penalty",
            ),
            (
                format!(r#"{{{user},"presence_penalty":"high"}}"#),
                "presence_penalty",
            ),
            (
                format!(r#"{{{user},"logit_bias":{{"10":5}}}}"#),
                "logit_bias",
            ),
            (format!(r#"{{{user},"logit_bias":[1]}}"#), "logit_bias"),
            (format!(r#"{{{user},"logprobs":true}}"#), "logprobs"),
            (format!(r#"{{{user},"logprobs":1}}"#), "logprobs"),
            (format!(r#"{{{user},"top_logprobs":0}}"#), "top_logprobs"),
            (format!(r#"{{{user},"top_logprobs":3}}"#), "top_logprobs"),
            (format!(r#"{{{user},"tools":[{tool}]}}"#), "tools"),
            (format!(r#"{{{user},"tools":"bad"}}"#), "tools"),
            (format!(r#"{{{user},"tool_choice":"auto"}}"#), "tool_choice"),
            (
                format!(r#"{{{user},"tool_choice":"required"}}"#),
                "tool_choice",
            ),
            (
                format!(
                    r#"{{{user},"tool_choice":{{"type":"function","function":{{"name":"f"}}}}}}"#
                ),
                "tool_choice",
            ),
            (format!(r#"{{{user},"tool_choice":123}}"#), "tool_choice"),
            (
                format!(r#"{{{user},"functions":[{{"name":"f"}}]}}"#),
                "functions",
            ),
            (format!(r#"{{{user},"functions":"bad"}}"#), "functions"),
            (
                format!(r#"{{{user},"function_call":"auto"}}"#),
                "function_call",
            ),
            (
                format!(r#"{{{user},"function_call":{{"name":"f"}}}}"#),
                "function_call",
            ),
        ];
        for (body, field_name) in rejected_cases {
            let error = parse(&body).expect_err(&body);
            assert_eq!(error.status, 400, "{body}");
            assert!(
                error.message.contains(field_name),
                "{body}: {}",
                error.message
            );
        }

        // Harmless no-op defaults stay accepted so standard clients work unchanged.
        let allowed = format!(
            r#"{{{user},"response_format":{{"type":"text"}},"frequency_penalty":0,"presence_penalty":0.0,"logit_bias":{{}},"logprobs":false,"top_logprobs":null,"tools":[],"tool_choice":"none","functions":[],"function_call":"none"}}"#
        );
        assert!(parse(&allowed).is_ok(), "{allowed}");
    }

    // --- response shapes ---------------------------------------------------

    #[test]
    fn the_completion_has_the_openai_fields() {
        let body = completion_json(&ids(), "hello", "stop", 7, 2);
        assert_eq!(body["id"], "chatcmpl-1");
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["created"], 1_700_000_000_u64);
        assert_eq!(body["model"], "tiny");
        assert_eq!(body["choices"].as_array().unwrap().len(), 1);
        assert_eq!(body["choices"][0]["index"], 0);
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "hello");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 7);
        assert_eq!(body["usage"]["completion_tokens"], 2);
        assert_eq!(body["usage"]["total_tokens"], 9);
    }

    #[test]
    fn a_chunk_has_a_delta_and_a_null_finish_reason() {
        let body = chunk_json(&ids(), &json!({"content": "hi"}), None);
        assert_eq!(body["object"], "chat.completion.chunk");
        assert_eq!(body["choices"][0]["delta"]["content"], "hi");
        assert!(body["choices"][0]["finish_reason"].is_null());
        assert!(body.get("usage").is_none());
        let last = chunk_json(&ids(), &json!({}), Some("length"));
        assert_eq!(last["choices"][0]["delta"], json!({}));
        assert_eq!(last["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn the_usage_chunk_has_no_choices() {
        let body = usage_chunk_json(&ids(), 4, 5);
        assert_eq!(body["choices"], json!([]));
        assert_eq!(body["usage"]["total_tokens"], 9);
        assert_eq!(body["id"], "chatcmpl-1");
    }

    #[test]
    fn the_model_list_names_the_one_model() {
        let body = models_json("tiny", 12);
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"].as_array().unwrap().len(), 1);
        assert_eq!(body["data"][0]["id"], "tiny");
        assert_eq!(body["data"][0]["object"], "model");
        assert_eq!(body["data"][0]["created"], 12);
        assert_eq!(body["data"][0]["owned_by"], "ferrotensor");
    }

    #[test]
    fn errors_carry_a_message_and_a_type() {
        let cases = [
            (400, "invalid_request_error"),
            (413, "invalid_request_error"),
            (404, "not_found_error"),
            (500, "server_error"),
            (503, "server_error"),
        ];
        for (status, kind) in cases {
            let body = error_json(&ApiError::new(status, "why"));
            assert_eq!(body["error"]["message"], "why");
            assert_eq!(body["error"]["type"], kind, "{status}");
            assert!(body["error"]["code"].is_null());
        }
        let coded = error_json(&ApiError::invalid("long").with_code("context_length_exceeded"));
        assert_eq!(coded["error"]["code"], "context_length_exceeded");
    }

    #[test]
    fn finish_reason_is_length_only_at_the_limit() {
        assert_eq!(finish_reason(false, false, 5, 5), "length");
        assert_eq!(finish_reason(false, false, 4, 5), "stop");
        assert_eq!(finish_reason(true, false, 5, 5), "stop");
    }

    #[test]
    fn a_reply_cut_off_by_the_timeout_is_length() {
        assert_eq!(finish_reason(false, true, 4, 5), "length");
        assert_eq!(finish_reason(true, true, 4, 5), "stop");
    }

    #[test]
    fn a_stream_ends_with_the_finish_chunk_and_done() {
        let mut out = Vec::new();
        finish_stream(&mut out, &ids(), "tail", "stop", Some((3, 4))).unwrap();
        let text = String::from_utf8(out).unwrap();
        let events: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
        assert_eq!(events.len(), 4);
        assert!(events.iter().all(|e| e.starts_with("data: ")));
        let payload = |i: usize| -> Value {
            serde_json::from_str(events[i].trim_start_matches("data: ")).unwrap()
        };
        assert_eq!(payload(0)["choices"][0]["delta"]["content"], "tail");
        assert_eq!(payload(1)["choices"][0]["finish_reason"], "stop");
        assert_eq!(payload(2)["usage"]["total_tokens"], 7);
        assert_eq!(events[3], "data: [DONE]");
        assert!(text.ends_with("\n\n"));

        let mut bare = Vec::new();
        finish_stream(&mut bare, &ids(), "", "length", None).unwrap();
        let text = String::from_utf8(bare).unwrap();
        assert_eq!(text.matches("data: ").count(), 2);
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    // --- stop strings ------------------------------------------------------

    fn run_filter(stops: &[&str], deltas: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
        let mut filter = StopFilter::new(&stops);
        let mut out = String::new();
        for delta in deltas {
            out.push_str(&filter.push(delta));
        }
        out.push_str(&filter.finish());
        (out, filter.stopped)
    }

    #[test]
    fn text_without_a_stop_passes_through() {
        assert_eq!(run_filter(&["END"], &["ab", "cd"]), ("abcd".into(), false));
        assert_eq!(run_filter(&[], &["ab", "cd"]), ("abcd".into(), false));
    }

    #[test]
    fn a_stop_split_across_deltas_is_cut() {
        assert_eq!(
            run_filter(&["END"], &["ab E", "N", "D tail"]),
            ("ab ".into(), true)
        );
        assert_eq!(run_filter(&["END"], &["xEND"]), ("x".into(), true));
        assert_eq!(run_filter(&["END"], &["END"]), (String::new(), true));
    }

    #[test]
    fn a_held_back_prefix_is_released_when_it_is_not_a_stop() {
        assert_eq!(
            run_filter(&["END"], &["ab E", "x"]),
            ("ab Ex".into(), false)
        );
        // The reply ends inside a possible stop: the held text is flushed.
        assert_eq!(run_filter(&["END"], &["ab EN"]), ("ab EN".into(), false));
    }

    #[test]
    fn the_earliest_of_several_stops_wins() {
        assert_eq!(run_filter(&["bb", "a"], &["xxbbxa"]), ("xx".into(), true));
        assert_eq!(run_filter(&["b", "xb"], &["axb"]), ("a".into(), true));
    }

    #[test]
    fn a_stop_with_multibyte_characters_is_cut_on_a_boundary() {
        assert_eq!(run_filter(&["éé"], &["aé", "éb"]), ("a".into(), true));
        assert_eq!(run_filter(&["éé"], &["aé", "b"]), ("aéb".into(), false));
    }

    #[test]
    fn nothing_is_sent_after_a_stop() {
        let stops = vec!["!".to_owned()];
        let mut filter = StopFilter::new(&stops);
        assert_eq!(filter.push("hi!"), "hi");
        assert_eq!(filter.push("more"), "");
        assert_eq!(filter.finish(), "");
    }

    #[test]
    fn the_model_loop_and_the_filter_agree_on_the_stop() {
        let prompt = Prompt {
            ids: Vec::new(),
            stop: Vec::new(),
            stop_text: vec!["END".to_owned(), String::new()],
            cancel: None,
        };
        assert!(!prompt.halted("abE"));
        assert!(!prompt.halted(""));
        assert!(prompt.halted("abEND"));
        assert_eq!(
            crate::earliest_stop_text("abEND", &prompt.stop_text),
            Some(2)
        );
        assert_eq!(crate::earliest_stop_text("ab", &["".to_owned()]), None);
    }

    #[test]
    fn the_cancel_flag_halts_the_model_loop() {
        let flag = Arc::new(AtomicBool::new(false));
        let prompt = Prompt {
            ids: Vec::new(),
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: Some(Arc::clone(&flag)),
        };
        assert!(!prompt.halted("text"));
        flag.store(true, Ordering::Relaxed);
        assert!(prompt.halted("text"));
    }

    // --- Host, Origin and Content-Type ---------------------------------------

    fn request(host: Option<&str>, origin: Option<&str>) -> Request {
        Request {
            method: "GET".into(),
            path: "/health".into(),
            host: host.map(str::to_owned),
            origin: origin.map(str::to_owned),
            content_type: None,
            body: Vec::new(),
        }
    }

    fn guard(addr: &str) -> Guard {
        Guard::new(addr.parse().unwrap())
    }

    #[test]
    fn a_loopback_server_takes_its_own_names_with_its_port() {
        let guard = guard("127.0.0.1:8080");
        for host in [
            "localhost:8080",
            "LocalHost:8080",
            "127.0.0.1:8080",
            "[::1]:8080",
        ] {
            assert!(guard.check(&request(Some(host), None)).is_ok(), "{host}");
        }
        for host in [
            "",
            "example.com",
            "example.com:8080",
            "localhost",
            "localhost:9999",
            "localhost:80a",
            "localhost:",
            "localhost:65536",
            "localhost:99999999999999999999",
            "localhost:+8080",
            "localhost:8080:1",
            "127.0.0.1.example.com:8080",
            "localhost.:8080",
            "localhost:8080@example.com",
            "example.com/localhost:8080",
            "[::1",
            "[::1]x",
            "192.168.1.5:8080",
        ] {
            let error = guard.check(&request(Some(host), None)).unwrap_err();
            assert_eq!(error.status, 403, "{host:?}");
        }
        let missing = guard.check(&request(None, None)).unwrap_err();
        assert_eq!(missing.status, 403);
    }

    #[test]
    fn the_bound_address_and_port_80_are_taken() {
        assert!(guard("127.0.0.2:8081")
            .check(&request(Some("127.0.0.2:8081"), None))
            .is_ok());
        assert!(guard("[::1]:7")
            .check(&request(Some("[::1]:7"), None))
            .is_ok());
        let port80 = guard("127.0.0.1:80");
        assert!(port80.check(&request(Some("localhost"), None)).is_ok());
        assert!(port80.check(&request(Some("localhost:80"), None)).is_ok());
        assert!(port80.check(&request(Some("localhost:81"), None)).is_err());
    }

    #[test]
    fn a_server_on_another_address_takes_any_host() {
        let guard = guard("0.0.0.0:8080");
        for host in [Some("example.com"), Some("192.168.1.5:8080"), None] {
            assert!(guard.check(&request(host, None)).is_ok(), "{host:?}");
        }
        // A web page is still refused: the server serves no page.
        let error = guard
            .check(&request(Some("example.com"), Some("https://example.com")))
            .unwrap_err();
        assert_eq!(error.status, 403);
    }

    #[test]
    fn an_origin_must_be_a_loopback_origin() {
        let guard = guard("127.0.0.1:8080");
        let host = Some("localhost:8080");
        for origin in [
            "http://localhost:3000",
            "https://127.0.0.1",
            "http://[::1]:5173",
            "HTTP://LOCALHOST:1",
        ] {
            assert!(
                guard.check(&request(host, Some(origin))).is_ok(),
                "{origin}"
            );
        }
        for origin in [
            "https://example.com",
            "http://example.com:8080",
            "null",
            "",
            "http://localhost.example.com",
            "http://localhost@example.com",
            "http://example.com@localhost",
            "http://localhost/path",
            "file://localhost",
            "localhost",
            "http://",
        ] {
            let error = guard.check(&request(host, Some(origin))).unwrap_err();
            assert_eq!(error.status, 403, "{origin:?}");
        }
    }

    #[test]
    fn only_application_json_is_a_json_content_type() {
        for value in [
            "application/json",
            "Application/JSON",
            "application/json; charset=utf-8",
            " application/json ;charset=utf-8",
        ] {
            assert!(is_json(Some(value)), "{value}");
        }
        for value in [
            "",
            "text/plain",
            "text/plain; charset=utf-8",
            "application/x-www-form-urlencoded",
            "multipart/form-data; boundary=application/json",
            "application/jsonx",
            "application/json-seq",
            "json",
        ] {
            assert!(!is_json(Some(value)), "{value}");
        }
        assert!(!is_json(None));
    }

    // --- a client that left ------------------------------------------------

    pub(super) fn connected_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        (server, client)
    }

    #[test]
    fn a_client_that_is_still_there_is_not_gone() {
        let (server, mut client) = connected_pair();
        assert!(!client_left(&server));
        // Bytes the client sent are left unread by the check.
        client.write_all(b"x").unwrap();
        thread::sleep(Duration::from_millis(50));
        assert!(!client_left(&server));
        let mut byte = [0_u8; 1];
        server
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        assert_eq!((&server).read(&mut byte).unwrap(), 1);
        assert_eq!(byte[0], b'x');
    }

    #[test]
    fn a_client_that_closed_is_gone() {
        let (server, client) = connected_pair();
        drop(client);
        let start = Instant::now();
        while !client_left(&server) {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the close was not seen"
            );
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn the_check_leaves_the_connection_in_blocking_mode() {
        let (server, _client) = connected_pair();
        assert!(!client_left(&server));
        server
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let start = Instant::now();
        let mut byte = [0_u8; 1];
        assert!((&server).read(&mut byte).is_err());
        // A non-blocking read would have failed at once.
        assert!(start.elapsed() >= Duration::from_millis(100));
    }

    // --- sockets, without a model ------------------------------------------

    fn start(depth: usize) -> (SocketAddr, Receiver<Job>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (queue, jobs) = sync_channel(depth);
        let shared = Arc::new(Shared {
            name: "tiny".into(),
            created: 5,
            sink: ChatSink::One(queue),
            active: AtomicUsize::new(0),
            guard: Guard::new(addr),
        });
        thread::spawn(move || accept_loop(listener, shared, Arc::new(defaults())));
        (addr, jobs)
    }

    fn connect(addr: SocketAddr) -> TcpStream {
        let stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        stream
    }

    /// Adds a `Host` header naming `addr` to a request that has none.
    fn with_host(addr: SocketAddr, raw: &str) -> String {
        if raw.to_ascii_lowercase().contains("\r\nhost:") {
            return raw.to_owned();
        }
        match raw.split_once("\r\n") {
            Some((first, rest)) => format!("{first}\r\nHost: {addr}\r\n{rest}"),
            None => raw.to_owned(),
        }
    }

    /// Sends `raw` with a `Host` header for `addr` unless it has one, reads to
    /// the end of the connection, and returns the status code, head and body.
    fn exchange(addr: SocketAddr, raw: &str) -> (u16, String, String) {
        exchange_raw(addr, &with_host(addr, raw))
    }

    /// Sends `raw` as it is, reads to the end of the connection, and returns
    /// the status code, head and body.
    fn exchange_raw(addr: SocketAddr, raw: &str) -> (u16, String, String) {
        let mut stream = connect(addr);
        stream.write_all(raw.as_bytes()).unwrap();
        read_answer(stream)
    }

    fn read_answer(mut stream: TcpStream) -> (u16, String, String) {
        let mut bytes = Vec::new();
        if let Err(e) = stream.read_to_end(&mut bytes) {
            // A reset after the answer arrived is not what these tests check.
            assert!(!bytes.is_empty(), "no response before the error: {e}");
        }
        let text = String::from_utf8(bytes).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").expect("a response head");
        let status = head.split(' ').nth(1).unwrap().parse().unwrap();
        (status, head.to_owned(), body.to_owned())
    }

    fn post(body: &str) -> String {
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    /// Has `answer` answer a request on a connection of its own, for which the device refuses
    /// memory at step `step`, and returns the status with the text or the whole body.
    pub(super) fn ask(
        step: usize,
        request: ChatRequest,
        answer: impl FnOnce(Job),
    ) -> (u16, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = connect(listener.local_addr().unwrap());
        let stream = listener.accept().unwrap().0;
        REFUSE_AT.set(step);
        answer(Job { request, stream });
        let (status, _, body) = read_answer(client);
        let json = serde_json::from_str::<Value>(&body).unwrap_or_default();
        let text = json["choices"][0]["message"]["content"].as_str();
        (status, text.map_or(body, str::to_owned))
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_allocation_answers_one_request_with_500() {
        let dir = std::env::temp_dir().join(format!("ft-refused-{}", std::process::id()));
        let base = crate::tests::tiny_base_ctx(&dir, true, 512);
        std::fs::remove_dir_all(&dir).unwrap();
        let model = build_with_adapter(&base, None).unwrap();
        let server = || Engine {
            base: &base,
            model: &model,
            kv_dtype: KvCacheDtype::F32,
            cache: None,
            template: Some(ChatTemplate::ChatMl),
            ids: IdGenerator::new("tiny".into()),
            context: 512,
            timeout: Duration::from_secs(60),
            lost: None,
        };
        let hello = |engine: &mut Engine<'_>, step, stream| {
            let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9, "temperature": 0, "stream": stream});
            let request = parse(&body.to_string()).unwrap();
            ask(step, request, |job| pollster::block_on(engine.answer(job)))
        };
        let good = hello(&mut server(), 0, false);
        assert_eq!(good.0, 200);
        // While the prompt is read. The small model says the same with a broken cache.
        let engine = &mut server();
        assert!(hello(engine, 1, false).0 == 500 && engine.cache.is_none());
        assert_eq!(base.ctx.pool.pooled_bytes(), 0);
        assert_eq!(hello(engine, 0, false), good);
        // In the middle of the reply.
        let (_, streamed) = hello(engine, 4, true);
        assert!(streamed.contains("\"error\"") && streamed.matches("\"content\":").count() < 3);
        assert_eq!(hello(engine, 0, false), good);
    }

    const HELLO: &str =
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"stream":true}"#;

    #[test]
    fn health_and_models_answer_without_the_model() {
        let (addr, _jobs) = start(0);
        let (status, head, body) = exchange(addr, "GET /health HTTP/1.1\r\n\r\n");
        assert_eq!(status, 200);
        assert!(head.contains("application/json"));
        assert!(head.to_ascii_lowercase().contains("connection: close"));
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!({"status": "ok"})
        );

        let (status, _, body) = exchange(addr, "GET /v1/models?x=1 HTTP/1.1\r\n\r\n");
        assert_eq!(status, 200);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["data"][0]["id"], "tiny");
        assert_eq!(body["data"][0]["created"], 5);
    }

    #[test]
    fn unknown_paths_are_404_and_wrong_methods_405() {
        let (addr, _jobs) = start(0);
        let (status, _, body) = exchange(addr, "GET /nope HTTP/1.1\r\n\r\n");
        assert_eq!(status, 404);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["type"], "not_found_error");

        let (status, head, _) =
            exchange(addr, "POST /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        assert_eq!(status, 405);
        assert!(head.contains("Allow: GET"));
        let (status, head, _) = exchange(addr, "GET /v1/chat/completions HTTP/1.1\r\n\r\n");
        assert_eq!(status, 405);
        assert!(head.contains("Allow: POST"));
        let (status, _, _) = exchange(addr, "DELETE /v1/models HTTP/1.1\r\n\r\n");
        assert_eq!(status, 405);
    }

    #[test]
    fn malformed_requests_get_an_openai_error() {
        let (addr, _jobs) = start(0);
        let (status, _, body) = exchange(addr, "BANANA\r\n\r\n");
        assert_eq!(status, 400);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].is_string());

        let (status, _, _) = exchange(addr, "POST /v1/chat/completions HTTP/1.1\r\n\r\n{}");
        assert_eq!(status, 411);
        let chunked =
            "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        let (status, _, _) = exchange(addr, chunked);
        assert_eq!(status, 411);
        let (status, _, _) = exchange(addr, "GET /health HTTP/9.9\r\n\r\n");
        assert_eq!(status, 505);
    }

    #[test]
    fn a_body_over_the_limit_is_413_before_it_is_sent() {
        let (addr, _jobs) = start(0);
        let big = LIMITS.body + 1;
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {big}\r\n\r\n");
        let (status, _, body) = exchange(addr, &raw);
        assert_eq!(status, 413);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn a_bad_chat_body_is_400_and_does_not_reach_the_queue() {
        let (addr, jobs) = start(4);
        let (status, _, body) = exchange(addr, &post(r#"{"messages":[]}"#));
        assert_eq!(status, 400);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("messages"));
        assert!(jobs.recv_timeout(Duration::from_millis(200)).is_err());
    }

    #[test]
    fn a_valid_chat_request_reaches_the_queue_with_its_connection() {
        let (addr, jobs) = start(4);
        let mut client = connect(addr);
        client
            .write_all(with_host(addr, &post(HELLO)).as_bytes())
            .unwrap();
        let mut job = jobs.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(job.request.max_tokens, 3);
        assert!(job.request.stream);
        assert!(job.request.prompt.ends_with("<|im_start|>assistant\n"));
        // The job holds the connection the request came on.
        send_json(&mut job.stream, 200, &[], &json!({"ok": true})).unwrap();
        job.stream.shutdown(Shutdown::Both).unwrap();
        let mut bytes = Vec::new();
        if let Err(e) = client.read_to_end(&mut bytes) {
            assert!(!bytes.is_empty(), "no response before the error: {e}");
        }
        let reply = String::from_utf8(bytes).unwrap();
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        assert!(reply.ends_with(r#"{"ok":true}"#), "{reply}");
    }

    #[test]
    fn a_full_queue_is_503() {
        // A queue of no room takes a job only while the model waits for one,
        // and nothing waits here.
        let (addr, _jobs) = start(0);
        let (status, _, body) = exchange(addr, &post(HELLO));
        assert_eq!(status, 503);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["type"], "server_error");
    }

    #[test]
    fn a_client_that_sends_nothing_does_not_stop_the_others() {
        let (addr, _jobs) = start(0);
        let _idle = connect(addr);
        let (status, _, _) = exchange(addr, "GET /health HTTP/1.1\r\n\r\n");
        assert_eq!(status, 200);
    }

    #[test]
    fn a_foreign_host_is_403_and_never_reaches_the_queue() {
        let (addr, jobs) = start(4);
        let port = addr.port();
        let get = |host: &str| format!("GET /health HTTP/1.1\r\nHost: {host}\r\n\r\n");
        let named = format!("example.com:{port}");
        for host in ["example.com", named.as_str(), "localhost:1"] {
            let (status, head, body) = exchange_raw(addr, &get(host));
            assert_eq!(status, 403, "{host}");
            assert!(!head.to_ascii_lowercase().contains("access-control"));
            let body: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert!(body["error"]["message"].as_str().unwrap().contains("Host"));
        }
        let (status, _, _) = exchange_raw(addr, "GET /health HTTP/1.0\r\n\r\n");
        assert_eq!(status, 403);
        for host in [format!("localhost:{port}"), format!("127.0.0.1:{port}")] {
            let (status, _, _) = exchange_raw(addr, &get(&host));
            assert_eq!(status, 200, "{host}");
        }
        // A rebinding page posts a chat request under its own name.
        let raw = post(HELLO).replacen("\r\n", "\r\nHost: attacker.example\r\n", 1);
        let (status, _, _) = exchange_raw(addr, &raw);
        assert_eq!(status, 403);
        assert!(jobs.recv_timeout(Duration::from_millis(200)).is_err());
    }

    #[test]
    fn a_foreign_origin_is_403_and_no_cors_header_is_ever_sent() {
        let (addr, jobs) = start(4);
        let with_origin = |origin: &str, first: &str| {
            let raw = format!("{first} HTTP/1.1\r\nOrigin: {origin}\r\nContent-Length: 0\r\n\r\n");
            exchange(addr, &raw)
        };
        let (status, head, _) = with_origin("https://example.com", "GET /health");
        assert_eq!(status, 403);
        assert!(!head.to_ascii_lowercase().contains("access-control"));
        let (status, head, _) = with_origin("null", "GET /v1/models");
        assert_eq!(status, 403);
        assert!(!head.to_ascii_lowercase().contains("access-control"));
        // A browser preflight from a foreign page is refused ...
        let (status, head, _) = with_origin("https://example.com", "OPTIONS /v1/chat/completions");
        assert_eq!(status, 403);
        assert!(!head.to_ascii_lowercase().contains("access-control"));
        // ... and from a local page it gets no approval either.
        let (status, head, _) =
            with_origin("http://localhost:3000", "OPTIONS /v1/chat/completions");
        assert_eq!(status, 405);
        assert!(!head.to_ascii_lowercase().contains("access-control"));
        // A local page with a plain GET is served, still without CORS headers.
        let (status, head, _) = with_origin("http://localhost:3000", "GET /health");
        assert_eq!(status, 200);
        assert!(!head.to_ascii_lowercase().contains("access-control"));
        assert!(jobs.recv_timeout(Duration::from_millis(100)).is_err());
    }

    #[test]
    fn a_chat_request_needs_a_json_content_type() {
        let (addr, jobs) = start(4);
        let body = HELLO;
        let with_type = |value: Option<&str>| {
            let header = value.map_or(String::new(), |v| format!("Content-Type: {v}\r\n"));
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\n{header}Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
        };
        // The types a cross-site form can send without a preflight, and none.
        for value in [
            None,
            Some("text/plain"),
            Some("text/plain;charset=UTF-8"),
            Some("application/x-www-form-urlencoded"),
            Some("multipart/form-data; boundary=x"),
        ] {
            let (status, _, body) = exchange(addr, &with_type(value));
            assert_eq!(status, 415, "{value:?}");
            let body: Value = serde_json::from_str(&body).unwrap();
            assert!(body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("application/json"));
        }
        assert!(jobs.recv_timeout(Duration::from_millis(200)).is_err());
        // Parameters are fine.
        let mut client = connect(addr);
        let raw = with_host(addr, &with_type(Some("application/json; charset=utf-8")));
        client.write_all(raw.as_bytes()).unwrap();
        let job = jobs.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(job.request.max_tokens, 3);
    }

    #[test]
    fn the_model_name_is_the_directory_name_or_the_id() {
        let dir = std::env::temp_dir();
        let expected = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(model_name(&dir), expected);
        assert_eq!(
            model_name(Path::new("HuggingFaceTB/SmolLM2-135M-not-here")),
            "HuggingFaceTB/SmolLM2-135M-not-here"
        );
    }

    #[test]
    fn id_generator_produces_distinct_monotonic_reply_ids() {
        let gen = IdGenerator::new("demo-model".into());
        let a = gen.next();
        let b = gen.next();
        assert_ne!(a.id, b.id);
        assert!(a.id.starts_with("chatcmpl-") && a.id.ends_with("-0"));
        assert!(b.id.starts_with("chatcmpl-") && b.id.ends_with("-1"));
        assert_eq!(a.model, "demo-model");
        assert_eq!(b.model, "demo-model");
    }

    #[test]
    fn completion_json_with_tools_sets_null_content_when_text_is_empty() {
        let calls = vec![ToolCallRecord {
            id: "call_1_0".into(),
            name: "lookup".into(),
            arguments: r#"{"q":"x"}"#.into(),
        }];
        let empty_text = completion_json_with_tools(&ids(), "", &calls, "tool_calls", 10, 4);
        let msg = &empty_text["choices"][0]["message"];
        assert!(msg["content"].is_null());
        assert_eq!(msg["tool_calls"][0]["id"], "call_1_0");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "lookup");
        assert_eq!(empty_text["choices"][0]["finish_reason"], "tool_calls");

        let with_text = completion_json_with_tools(&ids(), "checking", &calls, "tool_calls", 10, 4);
        assert_eq!(with_text["choices"][0]["message"]["content"], "checking");
    }

    #[test]
    fn model_jinja_template_renders_developer_role_as_system() -> std::result::Result<(), String> {
        let tok_json = r#"{"model":{"vocab":{"<unk>":0,"<s>":1,"</s>":2,"hi":3}}}"#;
        let cfg = serde_json::json!({
            "chat_template": "{% for m in messages %}{% if m.role == 'system' %}[SYS]{{ m.content }}[/SYS]{% elif m.role == 'user' %}[USR]{{ m.content }}[/USR]{% endif %}{% endfor %}[AST]"
        });
        let tok = Tokenizer::from_json_text(
            std::path::Path::new("tokenizer.json"),
            tok_json,
            Some(&cfg.to_string()),
        )?;
        let mut defs = defaults();
        defs.template = Template::Model(Arc::new(ModelTemplate::new(tok)));
        let body = r#"{"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"Hi"}]}"#;
        let req = ChatRequest::parse(body.as_bytes(), &defs).map_err(|e| e.message)?;
        assert_eq!(req.prompt, "[SYS]Be brief.[/SYS][USR]Hi[/USR][AST]");

        // A template that explicitly handles `developer` receives it untouched.
        let dev_cfg = serde_json::json!({
            "chat_template": "{% for m in messages %}{% if m.role == 'developer' %}[DEV]{{ m.content }}[/DEV]{% elif m.role == 'user' %}[USR]{{ m.content }}[/USR]{% endif %}{% endfor %}[AST]"
        });
        let tok_dev = Tokenizer::from_json_text(
            std::path::Path::new("tokenizer.json"),
            tok_json,
            Some(&dev_cfg.to_string()),
        )?;
        defs.template = Template::Model(Arc::new(ModelTemplate::new(tok_dev)));
        let req_dev = ChatRequest::parse(body.as_bytes(), &defs).map_err(|e| e.message)?;
        assert_eq!(req_dev.prompt, "[DEV]Be brief.[/DEV][USR]Hi[/USR][AST]");
        Ok(())
    }

    #[test]
    fn empty_deltas_still_check_deadline_and_client_disconnect() {
        // Deadline expiry cancels both buffered and streamed requests even when
        // every token holds back an incomplete UTF-8 character.
        for stream in [false, true] {
            let (mut server_stream, _client) = connected_pair();
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"max_tokens":3,"stream":{stream}}}"#
            );
            let req = ChatRequest::parse(body.as_bytes(), &defaults()).unwrap();
            let mut transport = ReplyTransport::open(&mut server_stream, &req, ids()).unwrap();
            let cancel = Arc::new(AtomicBool::new(false));
            let prompt = Prompt {
                ids: vec![1],
                stop: Vec::new(),
                stop_text: Vec::new(),
                cancel: Some(Arc::clone(&cancel)),
            };
            let mut guard = ReplyTokenGuard::new(
                Arc::clone(&cancel),
                Some(Instant::now().checked_sub(Duration::from_secs(1)).unwrap()),
            );
            let mut chars = crate::reply_text::ReplyChars::default();
            let halted = chars.step("\u{FFFD}", &prompt, &mut |delta| {
                assert!(delta.is_empty());
                guard.on_delta(delta, &mut transport);
            });
            assert!(halted, "stream={stream}");
            assert!(guard.timed_out, "stream={stream}");
            assert!(!guard.client_gone, "stream={stream}");
        }

        // Dropping a buffered client cancels after CLIENT_CHECK_TOKENS empty-delta tokens.
        let (mut server_stream, client) = connected_pair();
        let req = ChatRequest::parse(
            br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":3,"stream":false}"#,
            &defaults(),
        )
        .unwrap();
        let mut transport = ReplyTransport::open(&mut server_stream, &req, ids()).unwrap();
        drop(client);
        let start = Instant::now();
        while !transport.client_gone() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the close was not seen"
            );
            thread::sleep(Duration::from_millis(10));
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let prompt = Prompt {
            ids: vec![1],
            stop: Vec::new(),
            stop_text: Vec::new(),
            cancel: Some(Arc::clone(&cancel)),
        };
        let mut guard = ReplyTokenGuard::new(Arc::clone(&cancel), None);
        let mut chars = crate::reply_text::ReplyChars::default();
        let mut halted = false;
        for _ in 0..CLIENT_CHECK_TOKENS {
            halted = chars.step("\u{FFFD}", &prompt, &mut |delta| {
                assert!(delta.is_empty());
                guard.on_delta(delta, &mut transport);
            });
            if halted {
                break;
            }
        }
        assert!(halted);
        assert!(guard.client_gone);
    }
}
