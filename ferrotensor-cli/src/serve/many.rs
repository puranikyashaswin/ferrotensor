//! Concurrent multi-conversation serving over the paged KV cache.
//!
//! Connection threads encode prompts and stream decoded text (`Desk`). The
//! model thread (`Floor`) batches active conversations over [`Conversations`],
//! interleaving chunked prefill with decode and reusing shared prefixes. While
//! only one request is active, `Floor` runs [`DecodeCache`] and hands off to
//! the paged cache as soon as another request arrives.

use super::{
    fit_reply, send_api_error, start_listener_many, ApiError, ChatRequest, Defaults, IdGenerator,
    JobSocket, ReplyTransport, ServeArgs, CLIENT_CHECK_TOKENS, MIN_CACHE_POSITIONS,
};
use crate::reply_text::stable_tail;
use crate::{qwen4_run, DecodeCache, Loaded, Prompt, Result};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    ComputeEngine, DType, ReadbackError, TopAsk, TopRow, UnifiedTensor, WgpuContext, PAGE,
};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, PagedModel, Part, Refused, Sequence, Wanted,
};
use ferrotensor_graph::KvCacheDtype;
use ferrotensor_loader::{ChatTemplate, Sampler, Tokenizer};
use std::collections::VecDeque;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) const MANY_QUEUE_DEPTH: usize = 256;
pub(super) const MANY_MAX_CONNECTIONS: usize = 512;
const PROMPT_CHUNK: usize = 1024;
const BESIDE_REPLIES: usize = 512;
const MAX_BATCH: usize = 128;
const KEEP_ALIVE: Duration = Duration::from_secs(5);
const CLIENT_POLL: Duration = Duration::from_millis(250);
const SOLO_COOLDOWN: Duration = Duration::from_secs(1);
const DRIVER_RESERVE: u64 = 768 << 20;
const MIN_POOL: u64 = 256 << 20;
const MAX_POOL: u64 = 3 << 30;
const DEFAULT_ASSUMED_CACHE: u64 = 2 << 30;
const BUSY: &str = "the server is busy; try again";

/// Runs multi-conversation paged serving when `model` and GPU memory support it,
/// or returns `Some((listener, defaults, reason))` to fall back to one at a time.
pub(super) fn try_run(
    args: &ServeArgs,
    base: &Loaded,
    model: &Lfm2Model,
    template: Option<ChatTemplate>,
    name: String,
    defaults: Defaults,
    listener: TcpListener,
) -> Result<Option<(TcpListener, Defaults, String)>> {
    let weights = base.ctx.memory().live_bytes();
    let gpu = qwen4_run::selected_gpu_memory(&args.qwen4);
    let gpu_total = (!gpu.assumed).then_some(gpu.bytes);
    let free = if args.qwen4.vram_mib.is_some() || gpu.shared {
        gpu.bytes.saturating_sub(weights)
    } else if let Ok(mib) = crate::plan::nvidia_smi_free_mib() {
        mib * (1024 * 1024)
    } else {
        gpu.bytes.saturating_sub(weights)
    };
    let cache_bytes = match args.cache_gb {
        Some(gb) => (gb * 1e9) as u64,
        None => auto_cache_bytes(
            free,
            gpu.assumed && args.qwen4.vram_mib.is_none(),
            gpu.shared,
        ),
    };
    let wanted = base
        .config
        .max_position_embeddings
        .unwrap_or(args.max_context);
    let dtype = match args.kv_cache.dtype() {
        KvCacheDtype::F32 => DType::FP32,
        KvCacheDtype::F16 => DType::FP16,
    };
    let (max_rows, max_outputs) = step_row_limits(model, &base.ctx);
    let limits = CacheLimits {
        bytes: cache_bytes,
        context: wanted,
        chunk: PROMPT_CHUNK.min(max_rows).max(1),
        dtype,
        max_states: None,
    };
    let cache = match Conversations::new(model, &base.engine, limits) {
        Ok(cache) => cache,
        Err(reason) => return Ok(Some((listener, defaults, reason))),
    };
    // Only adjust the buffer pool cap once paged serving is active; one-at-a-time keeps 128 MiB.
    let pool_cap = match gpu_total {
        Some(t) => t
            .saturating_sub(
                weights
                    .saturating_add(cache_bytes)
                    .saturating_add(DRIVER_RESERVE),
            )
            .clamp(MIN_POOL, MAX_POOL),
        None => (cache_bytes / 2).clamp(MIN_POOL, 1 << 30),
    };
    base.ctx.pool.set_max_pooled_bytes(pool_cap);
    let context = cache.limits().context;
    let vocab = model.vocab_size().unwrap_or(base.config.vocab_size);
    let stop = match template {
        Some(t) => Prompt::for_template(&base.tokenizer, &base.config, t, Vec::new()).stop,
        None => Prompt::for_model_chat(&base.tokenizer, &base.config, Vec::new()).stop,
    };
    let (queue, asks) = mpsc::sync_channel(MANY_QUEUE_DEPTH);
    let desk = Desk {
        queue,
        queue_depth: MANY_QUEUE_DEPTH,
        waiting: Arc::default(),
        tokenizer: Arc::new(base.tokenizer.clone()),
        template,
        context,
        vocab,
        ids: IdGenerator::new(name.clone()),
    };
    let solo = Solo {
        base,
        model,
        kv_dtype: args.kv_cache.dtype(),
        cache: None,
        context,
        gpu_total,
    };
    let floor = Floor {
        model,
        ctx: &base.ctx,
        engine: &base.engine,
        cache,
        stop,
        vocab,
        timeout: Duration::from_secs(args.request_timeout),
        max_batch: MAX_BATCH.min(max_outputs),
        max_step_rows: max_rows,
        max_outputs,
        solo: Some(solo),
        last_multi: None,
    };
    let addr = listener.local_addr()?;
    let acceptor = start_listener_many(listener, name, defaults, desk)?;
    let note = if context < wanted {
        format!(" (the model takes {wanted}; --cache-gb makes room for more)")
    } else {
        String::new()
    };
    eprintln!(
        "cache:  up to {:.2} GB, conversations of up to {context} tokens{note}",
        cache_bytes as f64 / 1e9
    );
    eprintln!("listening on http://{addr}");
    floor.run(&asks)?;
    acceptor
        .join()
        .map_err(|_| "the listener thread panicked")?;
    Ok(None)
}

fn auto_cache_bytes(free_bytes: u64, assumed: bool, shared: bool) -> u64 {
    if assumed {
        return DEFAULT_ASSUMED_CACHE;
    }
    let usable = free_bytes.saturating_sub((free_bytes / 4).min(DRIVER_RESERVE));
    usable.saturating_mul(if shared { 50 } else { 70 }) / 100
}

fn step_row_limits(model: &dyn PagedModel, ctx: &WgpuContext) -> (usize, usize) {
    let limit = ComputeEngine::storage_binding_limit(ctx)
        .min(ComputeEngine::storage_binding_limit(model.device()));
    let rows_for = |w: usize| {
        limit
            .checked_div((w as u64).saturating_mul(4))
            .map_or(usize::MAX, |r| {
                usize::try_from(r).unwrap_or(usize::MAX).max(1)
            })
    };
    let mut max_rows = model.widest_row().map_or(usize::MAX, rows_for);
    if let Ok(shapes) = model.layer_shapes() {
        for s in shapes {
            max_rows = max_rows.min(rows_for(s.heads.saturating_mul(s.head_dim)));
        }
    }
    let max_outputs = model
        .logits_width()
        .map_or(max_rows, rows_for)
        .min(max_rows);
    (max_rows.max(1), max_outputs.max(1))
}

struct Place(Arc<AtomicUsize>);
impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Asked {
    place: Option<Place>,
    /// Deadline started at admission and preserved across hand-overs (`None` while waiting).
    deadline: Option<Instant>,
    /// Whether `Event::Started` has already been sent for this reply.
    started: bool,
    ids: Vec<u32>,
    max_new: usize,
    emitted: usize,
    sampler: Sampler,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

impl Asked {
    fn send(&self, event: Event) {
        if self.events.send(event).is_err() {
            self.cancel.store(true, Ordering::Relaxed);
            log::debug!("client disconnected before receiving reply event");
        }
    }
}

enum Event {
    Started,
    Token(u32),
    End { timed_out: bool },
    Failed(ApiError),
}

// ---------------------------------------------------------------------------
// Connection side

pub(super) struct Desk {
    queue: SyncSender<Asked>,
    queue_depth: usize,
    waiting: Arc<AtomicUsize>,
    tokenizer: Arc<Tokenizer>,
    template: Option<ChatTemplate>,
    context: usize,
    vocab: usize,
    ids: IdGenerator,
}

impl Desk {
    /// Encodes `request`, enqueues it on `Floor`, and writes the reply to `stream`.
    pub(super) fn answer(&self, request: &ChatRequest, stream: TcpStream) -> io::Result<()> {
        let Some(mut socket) = JobSocket::accept(stream) else {
            return Ok(());
        };
        let encoded = match self.template {
            Some(t) => self.tokenizer.encode_templated(t, &request.prompt),
            None => self.tokenizer.encode_released_prompt(&request.prompt),
        }
        .map_err(|e| ApiError::new(500, e))
        .and_then(|ids| {
            let max_new = fit_reply(self.context, ids.len(), request.max_tokens)?;
            if ids.is_empty() {
                return Err(ApiError::invalid("the prompt encodes to no tokens"));
            }
            if let Some((idx, &id)) = ids
                .iter()
                .enumerate()
                .find(|(_, &id)| id as usize >= self.vocab)
            {
                return Err(ApiError::invalid(format!(
                    "prompt token {id} at index {idx} is outside the model vocabulary of {}",
                    self.vocab
                )));
            }
            Ok((ids, max_new))
        });
        let (ids, max_new) = match encoded {
            Ok(v) => v,
            Err(err) => return send_api_error(socket.stream_mut(), &err),
        };
        let prompt_tokens = ids.len();
        let had = self.waiting.fetch_add(1, Ordering::Relaxed);
        let place = Place(Arc::clone(&self.waiting));
        if had >= self.queue_depth {
            return send_api_error(socket.stream_mut(), &ApiError::new(503, BUSY));
        }
        let (events, replies) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let asked = Asked {
            place: Some(place),
            deadline: None,
            started: false,
            ids,
            max_new,
            emitted: 0,
            sampler: Sampler::new(
                request.temperature,
                request.top_k,
                request.top_p,
                request.seed,
            ),
            events,
            cancel: Arc::clone(&cancel),
        };
        if let Err(refused) = self.queue.try_send(asked) {
            let err = match refused {
                TrySendError::Full(_) => ApiError::new(503, BUSY),
                TrySendError::Disconnected(_) => ApiError::new(500, "the server is shutting down"),
            };
            return send_api_error(socket.stream_mut(), &err);
        }
        let transport =
            ReplyTransport::open_deferred(socket.stream_mut(), request, self.ids.next());
        let written = write_reply(
            transport,
            &self.tokenizer,
            &replies,
            (prompt_tokens, max_new),
        );
        cancel.store(true, Ordering::Relaxed);
        written
    }
}

fn write_reply(
    mut transport: ReplyTransport<'_>,
    tokenizer: &Tokenizer,
    replies: &Receiver<Event>,
    (prompt_tokens, max_new): (usize, usize),
) -> io::Result<()> {
    let mut generated = Vec::new();
    let (mut emitted, mut incomplete) = (0usize, false);
    let (mut since_check, mut last_keep_alive) = (CLIENT_CHECK_TOKENS, Instant::now());
    loop {
        match replies.recv_timeout(CLIENT_POLL) {
            Err(RecvTimeoutError::Timeout) => {
                if last_keep_alive.elapsed() >= KEEP_ALIVE {
                    transport.keep_alive();
                    last_keep_alive = Instant::now();
                }
                if transport.client_gone() {
                    return transport.take_write_error();
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                return transport.fail_with(&ApiError::new(500, "the model stopped"));
            }
            Ok(Event::Started) => {
                if transport.ensure_stream_started() {
                    return transport.take_write_error();
                }
                last_keep_alive = Instant::now();
            }
            Ok(Event::Token(id)) => {
                generated.push(id);
                // Decode the whole reply so prefix-space decoders (SentencePiece/Metaspace)
                // never lose a space at a chunk boundary.
                let text = match tokenizer.decode(&generated) {
                    Ok(t) => t,
                    Err(e) => return transport.fail_with(&ApiError::new(500, e)),
                };
                incomplete = text.len() > text.trim_end_matches('\u{FFFD}').len();
                if let Some(delta) = stable_tail(&text, emitted) {
                    emitted += delta.len();
                    if transport.push_text(delta) {
                        return transport.take_write_error();
                    }
                    if transport.stopped() {
                        return transport.finish(false, prompt_tokens, generated.len(), max_new);
                    }
                }
                since_check = since_check.saturating_sub(1);
                if since_check == 0 {
                    since_check = CLIENT_CHECK_TOKENS;
                    if transport.client_gone() {
                        return transport.take_write_error();
                    }
                }
            }
            Ok(Event::End { timed_out }) => {
                if incomplete && !transport.stopped() && transport.push_text("\u{FFFD}") {
                    return transport.take_write_error();
                }
                return transport.finish(timed_out, prompt_tokens, generated.len(), max_new);
            }
            Ok(Event::Failed(error)) => return transport.fail_with(&error),
        }
    }
}

// ---------------------------------------------------------------------------
// Model side

struct Solo<'a> {
    base: &'a Loaded,
    model: &'a Lfm2Model,
    kv_dtype: KvCacheDtype,
    cache: Option<DecodeCache>,
    context: usize,
    gpu_total: Option<u64>,
}

struct Running {
    asked: Asked,
    deadline: Option<Instant>,
    sequence: Sequence,
    branch: Option<usize>,
    keep_at: Option<usize>,
    last: Option<u32>,
    new_tokens: usize,
    in_step: bool,
}

impl Running {
    fn cancelled(&self) -> bool {
        self.asked.cancel.load(Ordering::Relaxed)
    }
    fn tell(&self, event: Event) {
        self.asked.send(event);
    }
}

struct Floor<'a> {
    model: &'a dyn PagedModel,
    ctx: &'a WgpuContext,
    engine: &'a ComputeEngine,
    cache: Conversations,
    stop: Vec<u32>,
    vocab: usize,
    timeout: Duration,
    max_batch: usize,
    max_step_rows: usize,
    max_outputs: usize,
    solo: Option<Solo<'a>>,
    last_multi: Option<Instant>,
}

impl Floor<'_> {
    fn run(mut self, asks: &Receiver<Asked>) -> Result<()> {
        let (mut waiting, mut running) = (VecDeque::new(), Vec::new());
        loop {
            if running.is_empty() && waiting.is_empty() {
                match asks.recv() {
                    Ok(asked) => waiting.push_back(asked),
                    Err(_) => return Ok(()),
                }
            }
            waiting.extend(asks.try_iter());
            let solo_ok = self.solo.as_ref().is_some_and(|s| {
                self.last_multi.is_none_or(|t| t.elapsed() >= SOLO_COOLDOWN)
                    && (s.cache.is_some()
                        || self.cache.bytes() == 0
                        || s.gpu_total.is_none_or(|t| {
                            self.ctx
                                .memory()
                                .live_bytes()
                                .saturating_add(DRIVER_RESERVE)
                                < t
                        }))
            });
            if running.is_empty() && waiting.len() == 1 && solo_ok {
                if let Some(asked) = waiting.pop_front() {
                    if let Some(handoff) = self.run_solo(asked, asks, &mut waiting)? {
                        waiting.push_front(handoff);
                        self.last_multi = Some(Instant::now());
                    }
                    continue;
                }
            }
            if running.len() + waiting.len() > 1 {
                self.last_multi = Some(Instant::now());
                if let Some(solo) = self.solo.as_mut() {
                    solo.cache = None;
                }
            }
            self.admit(&mut waiting, &mut running)?;
            if running.is_empty() {
                continue;
            }
            match self.ctx.catch_errors(|| self.step(&mut running)) {
                Ok(Ok(tokens)) => self.settle(&mut running, &tokens),
                Ok(Err(e)) => self.give_up(
                    &mut waiting,
                    &mut running,
                    &e.to_string(),
                    e.is::<ReadbackError>(),
                )?,
                Err(e) => self.give_up(&mut waiting, &mut running, &e, false)?,
            }
        }
    }

    fn run_solo(
        &mut self,
        mut asked: Asked,
        asks: &Receiver<Asked>,
        waiting: &mut VecDeque<Asked>,
    ) -> Result<Option<Asked>> {
        asked.place = None;
        if asked.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(solo) = self.solo.as_mut() else {
            return Ok(Some(asked));
        };
        let needed = asked.ids.len().saturating_add(asked.max_new);
        if solo.cache.is_none() {
            let cap = needed
                .max(MIN_CACHE_POSITIONS)
                .min(solo.context)
                .max(needed);
            match solo
                .base
                .ctx
                .catch_errors(|| DecodeCache::new(solo.base, solo.model, cap, solo.kv_dtype))
            {
                Ok(cache) => solo.cache = cache,
                Err(err) => {
                    solo.cache = None;
                    if !self.device_alive() {
                        return Err(err.into());
                    }
                    log::warn!("solo KV cache allocation failed ({err}); falling back to paged");
                    return Ok(Some(asked));
                }
            }
        }
        let Some(cache) = solo.cache.as_mut() else {
            return Ok(Some(asked));
        };
        let deadline = asked
            .deadline
            .or_else(|| Instant::now().checked_add(self.timeout));
        asked.deadline = deadline;
        if !asked.started {
            asked.started = true;
            asked.send(Event::Started);
        }
        let (base, model, stop) = (solo.base, solo.model, &self.stop);
        let outcome = base.ctx.catch_errors(|| -> Result<(Vec<u32>, bool, bool, bool)> {
            let cached = cache.reuse(base, &asked.ids, needed);
            let ahead = asked.sampler.is_greedy() && model.supports_token_buffer(&base.engine);
            let (mut next, mut tok_buf) = loop {
                let scope = base.engine.begin_coop_overflow_scope(&base.ctx);
                let logits = no_grad(|| cache.feed(base, model, &asked.ids[cached..]));
                let pair = if ahead {
                    let picks = crate::argmax_buffer(base, &logits.data);
                    let id = pollster::block_on(picks.to_vec(&base.ctx))?.last().map_or(0, |v| v.to_bits());
                    (id, Some(picks))
                } else {
                    (pollster::block_on(crate::sample_last_row(base, &mut asked.sampler, &logits.data))?, None)
                };
                if pollster::block_on(base.engine.finish_coop_overflow_scope(&base.ctx, scope))? > 0 {
                    log::warn!("f16 overflow in cooperative-matrix kernel during solo prefill; repeating on f32");
                    base.engine.disable_coop();
                    cache.ids.truncate(cached);
                    continue;
                }
                break pair;
            };
            let (held, mut issued, mut generated) = (cache.ids.len(), 0usize, Vec::new());
            let (mut rec, mut stopped, mut timed_out, mut handoff) = (None::<crate::AheadStep>, false, false, false);
            while generated.len() < asked.max_new {
                if stop.contains(&next) { stopped = true; break; }
                generated.push(next);
                if asked.events.send(Event::Token(next)).is_err()
                    || generated.len() == asked.max_new
                    || asked.cancel.load(Ordering::Relaxed)
                {
                    break;
                }
                if deadline.is_some_and(|at| Instant::now() >= at) { timed_out = true; break; }
                waiting.extend(asks.try_iter());
                if !waiting.is_empty() { handoff = true; break; }
                if let Some(tok) = tok_buf.take() {
                    let step = match rec.take() {
                        Some(s) => s,
                        None => {
                            issued += 1;
                            crate::issue_step(base, model, &mut cache.kv, held + issued - 1, &tok)?
                        }
                    };
                    if generated.len() + 1 < asked.max_new {
                        issued += 1;
                        rec = Some(crate::issue_step(base, model, &mut cache.kv, held + issued - 1, &step.picks)?);
                    }
                    next = step.read.finish(&base.ctx)?.last().map_or(0, |v| v.to_bits());
                    tok_buf = Some(step.picks);
                } else {
                    let logits = no_grad(|| cache.feed(base, model, &[next]));
                    next = pollster::block_on(crate::sample_last_row(base, &mut asked.sampler, &logits.data))?;
                }
            }
            if !handoff && ahead {
                let fed = if stopped { generated.len() } else { generated.len().saturating_sub(1) };
                cache.ids.extend_from_slice(&generated[..fed]);
            }
            Ok((generated, stopped, timed_out, handoff))
        });
        let err = match outcome {
            Ok(Ok((generated, stopped, timed_out, handoff))) => {
                if handoff {
                    if let Some(solo) = self.solo.as_mut() {
                        solo.cache = None;
                    }
                    asked.ids.extend_from_slice(&generated);
                    asked.emitted += generated.len();
                    return Ok(Some(asked));
                }
                if stopped || generated.len() == asked.max_new || timed_out {
                    asked.send(Event::End { timed_out });
                }
                return Ok(None);
            }
            Ok(Err(e)) => (e.to_string(), e.is::<ReadbackError>()),
            Err(e) => (e, false),
        };
        if let Some(solo) = self.solo.as_mut() {
            solo.cache = None;
        }
        asked.send(Event::Failed(ApiError::new(500, err.0.clone())));
        if err.1 || !self.device_alive() {
            Err(err.0.into())
        } else {
            Ok(None)
        }
    }

    fn device_alive(&self) -> bool {
        let probe =
            || pollster::block_on(UnifiedTensor::from_u32(self.ctx, &[1], &[1]).to_vec(self.ctx));
        matches!(self.ctx.catch_errors(probe), Ok(Ok(_)))
    }

    fn give_up(
        &mut self,
        waiting: &mut VecDeque<Asked>,
        running: &mut Vec<Running>,
        error: &str,
        lost: bool,
    ) -> Result<()> {
        if lost || !self.device_alive() {
            return Err(error.into());
        }
        let all = running.iter().all(|run| !run.in_step);
        let failed_count = running.iter().filter(|run| run.in_step || all).count();
        if failed_count > 1 {
            self.max_batch = (self.max_batch / 2).max(1);
            log::warn!(
                "step of {failed_count} conversations failed ({error}); requeuing with max_batch={}",
                self.max_batch
            );
            let mut requeue = Vec::with_capacity(failed_count);
            let mut kept = Vec::with_capacity(running.len() - failed_count);
            for mut run in running.drain(..) {
                if run.in_step || all {
                    self.cache.finish(std::mem::take(&mut run.sequence));
                    run.asked.deadline = run.deadline;
                    requeue.push(run.asked);
                } else {
                    kept.push(run);
                }
            }
            *running = kept;
            for asked in requeue.into_iter().rev() {
                waiting.push_front(asked);
            }
            return Ok(());
        }
        log::error!("a step failed, and its conversation ends: {error}");
        let told = format!(
            "the model could not go on with this conversation: {}",
            error.lines().next().unwrap_or_default()
        );
        running.retain_mut(|run| {
            if !run.in_step && !all {
                return true;
            }
            run.tell(Event::Failed(ApiError::new(500, told.clone())));
            self.cache.finish(std::mem::take(&mut run.sequence));
            false
        });
        Ok(())
    }

    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) -> Result<()> {
        waiting.retain(|asked| !asked.cancel.load(Ordering::Relaxed));
        while running.len() < self.max_batch {
            let Some(front) = waiting.front() else {
                return Ok(());
            };
            // Wait for an active prefill to cache a shared prefix (>= 1 page) before followers join.
            for leader in running.iter_mut() {
                if leader.last.is_some() || leader.cancelled() {
                    continue;
                }
                let lcp = leader
                    .asked
                    .ids
                    .iter()
                    .zip(&front.ids)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(front.ids.len().saturating_sub(1));
                if lcp >= PAGE && leader.sequence.len() < lcp {
                    leader.keep_at = Some(leader.keep_at.map_or(lcp, |old| old.min(lcp)));
                    return Ok(());
                }
            }
            let Some(mut asked) = waiting.pop_front() else {
                return Ok(());
            };
            if asked.emitted > 0 && asked.deadline.is_some_and(|at| Instant::now() >= at) {
                asked.send(Event::End { timed_out: true });
                continue;
            }
            let total = asked
                .ids
                .len()
                .saturating_add(asked.max_new.saturating_sub(asked.emitted));
            let began = self
                .ctx
                .catch_errors(|| self.cache.begin(self.engine, &asked.ids, total));
            let begin = match began {
                Ok(Ok(begin)) => begin,
                Ok(Err(Refused::Later)) => {
                    waiting.push_front(asked);
                    return Ok(());
                }
                Ok(Err(Refused::TooLong(_))) => {
                    let err = ApiError::invalid(format!(
                        "a conversation of {total} tokens does not fit in the cache; see --cache-gb"
                    ))
                    .with_code("context_length_exceeded");
                    asked.send(Event::Failed(err));
                    continue;
                }
                Err(err) => {
                    if !self.device_alive() {
                        return Err(err.into());
                    }
                    log::warn!("paged cache admit failed ({err}); clamping cap and waiting");
                    self.cache.clamp_caps();
                    waiting.push_front(asked);
                    return Ok(());
                }
            };
            asked.place = None;
            let deadline = asked
                .deadline
                .or_else(|| Instant::now().checked_add(self.timeout));
            asked.deadline = deadline;
            if !asked.started {
                asked.started = true;
                asked.send(Event::Started);
            }
            let new_tokens = asked.emitted;
            running.push(Running {
                deadline,
                sequence: begin.sequence,
                branch: begin.branch,
                keep_at: None,
                last: None,
                new_tokens,
                in_step: false,
                asked,
            });
        }
        Ok(())
    }

    fn share_out(&self, running: &[Running]) -> Vec<usize> {
        let replies = running
            .iter()
            .filter(|r| r.last.is_some() && !r.cancelled())
            .count();
        let chunk = self
            .cache
            .limits()
            .chunk
            .min(self.max_step_rows.saturating_sub(replies));
        let mut left = if replies > 0 {
            BESIDE_REPLIES.min(chunk)
        } else {
            chunk
        };
        let mut outputs_left = self.max_outputs.saturating_sub(replies);
        running
            .iter()
            .map(|r| {
                if r.cancelled() {
                    return 0;
                }
                if r.last.is_some() {
                    return 1;
                }
                let at = r.sequence.len();
                let mut take = r.asked.ids.len().saturating_sub(at).min(left);
                for stop_at in [r.branch, r.keep_at].into_iter().flatten() {
                    if at < stop_at {
                        take = take.min(stop_at - at);
                    }
                }
                if take > 0 && at + take == r.asked.ids.len() {
                    if outputs_left == 0 {
                        take -= 1;
                    } else {
                        outputs_left -= 1;
                    }
                }
                left -= take;
                take
            })
            .collect()
    }

    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, u32)>> {
        running.iter_mut().for_each(|run| run.in_step = false);
        let shares = self.share_out(running);
        let mut runs: Vec<(usize, Vec<u32>, Wanted)> = Vec::new();
        for (i, (run, share)) in running.iter().zip(shares).enumerate() {
            if share == 0 || run.cancelled() {
                continue;
            }
            runs.push(match run.last {
                Some(last) => (i, vec![last], Wanted::Last),
                None => {
                    let at = run.sequence.len();
                    let w = if at + share == run.asked.ids.len() {
                        Wanted::Last
                    } else {
                        Wanted::None
                    };
                    (i, run.asked.ids[at..at + share].to_vec(), w)
                }
            });
        }
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let asks: Vec<TopAsk> = runs
            .iter()
            .filter(|(_, _, w)| *w == Wanted::Last)
            .map(|&(i, _, _)| {
                running[i].asked.sampler.ask().unwrap_or(TopAsk {
                    values: 1,
                    temperature: 1.0,
                })
            })
            .collect();
        let mut parts = Vec::with_capacity(runs.len());
        let mut places = runs.iter().peekable();
        for (i, run) in running.iter_mut().enumerate() {
            if let Some((_, ids, logits)) = places.next_if(|(at, _, _)| *at == i) {
                run.in_step = true;
                parts.push(Part {
                    sequence: &mut run.sequence,
                    ids,
                    logits: *logits,
                });
            }
        }
        let logits = self.cache.run(self.model, self.engine, &mut parts)?;
        drop(parts);
        let tops = match logits.as_ref() {
            Some(l) => {
                let top = self.engine.top_logits(self.ctx, &l.data, &asks, None)?;
                TopRow::parse(&pollster::block_on(top.to_vec(self.ctx))?)
            }
            None => Vec::new(),
        };
        let (mut tokens, mut row) = (Vec::with_capacity(asks.len()), 0usize);
        for (i, ids, wanted) in &runs {
            let run = &mut running[*i];
            self.cache.advance(&mut run.sequence, ids)?;
            if *wanted == Wanted::Last {
                let sampler = &mut run.asked.sampler;
                let picked = sampler.ask().and_then(|_| {
                    tops.get(row)
                        .and_then(Option::as_ref)
                        .and_then(|top| sampler.sample_top(top, self.vocab))
                });
                let id = match picked {
                    Some(id) => id,
                    None => {
                        let l = logits.as_ref().ok_or("missing logits for step row")?;
                        let one = Tensor::gather_rows(l, &[u32::try_from(row)?], self.engine)
                            .ok_or("cannot gather logits row")?;
                        sampler.sample(&pollster::block_on(one.data.to_vec(self.ctx))?)
                    }
                };
                tokens.push((*i, id));
                row += 1;
            }
        }
        Ok(tokens)
    }

    fn settle(&mut self, running: &mut Vec<Running>, tokens: &[(usize, u32)]) {
        let now = Instant::now();
        for &(i, id) in tokens {
            let run = &mut running[i];
            if run.last.is_none() {
                if run.keep_at.is_some_and(|at| run.sequence.len() >= at) {
                    self.cache.keep_branch(&run.sequence);
                    run.keep_at = None;
                } else {
                    self.cache.keep(&run.sequence);
                }
            }
            run.last = Some(id);
        }
        let (mut new, mut i) = (tokens.iter().peekable(), 0usize);
        running.retain_mut(|run| {
            let picked = new.next_if(|(at, _)| *at == i).map(|(_, id)| *id);
            i += 1;
            if run.branch.is_some_and(|at| run.sequence.len() >= at) {
                self.cache.keep_branch(&run.sequence);
                run.branch = None;
            }
            if run.keep_at.is_some_and(|at| run.sequence.len() >= at) {
                self.cache.keep_branch(&run.sequence);
                run.keep_at = None;
            }
            let mut over = false;
            if let Some(id) = picked {
                if self.stop.contains(&id) {
                    over = true;
                } else {
                    run.tell(Event::Token(id));
                    run.asked.ids.push(id);
                    run.asked.emitted += 1;
                    run.new_tokens += 1;
                    over = run.new_tokens >= run.asked.max_new;
                }
            }
            let expired = run.deadline.is_some_and(|at| now >= at);
            // Prompt reading is never cut off; a reply that has started ends with `length`.
            let timed_out = !over && expired && (run.last.is_some() || run.new_tokens > 0);
            if over || timed_out {
                run.tell(Event::End { timed_out });
                self.cache.keep(&run.sequence);
                self.cache.finish(std::mem::take(&mut run.sequence));
                return false;
            }
            if run.cancelled() {
                self.cache.finish(std::mem::take(&mut run.sequence));
                return false;
            }
            true
        });
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::serve::Template;
    use ferrotensor_graph::paged::{LayerShape, Step};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, SocketAddr};
    use std::thread;

    const VOCAB: usize = 64;
    struct TinyModel(Arc<WgpuContext>);

    impl PagedModel for TinyModel {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.0
        }
        fn vocab_size(&self) -> Option<usize> {
            Some(VOCAB)
        }
        fn logits_width(&self) -> Option<usize> {
            Some(VOCAB)
        }
        fn widest_row(&self) -> Option<usize> {
            Some(32)
        }
        fn layer_shapes(&self) -> std::result::Result<Vec<LayerShape>, String> {
            Ok(vec![LayerShape {
                heads: 2,
                kv_heads: 2,
                head_dim: 16,
                window: None,
                device: 0,
                draft: false,
                page_aux_f32: 0,
                aux_group_tokens: 0,
            }])
        }
        fn forward_step(
            &self,
            engine: &ComputeEngine,
            ids: &[u32],
            step: Step<'_>,
            outputs: &[u32],
        ) -> std::result::Result<Tensor, String> {
            let qkv: Vec<f32> = ids
                .iter()
                .zip(step.positions)
                .flat_map(|(&id, &pos)| {
                    (0..32).map(move |c| {
                        (((id as usize * 7 + pos as usize * 3 + c) % 19) as f32 - 9.0) * 0.05
                    })
                })
                .collect();
            let x = UnifiedTensor::new(&self.0, &qkv, &[1, ids.len(), 32]);
            let layer = step.layer(0)?;
            let kv = (&layer.cache.key, &layer.cache.value, 2);
            let out = UnifiedTensor::empty(&self.0, &[1, ids.len(), 32]);
            engine.paged_store(&self.0, layer.rows, (&x, &x), kv)?;
            engine.paged_attention(&self.0, layer.rows, &x, kv, &out)?;
            if outputs.is_empty() {
                return Ok(Tensor::frozen(self.0.clone(), out));
            }
            let mut logits = vec![-5.0_f32; outputs.len() * VOCAB];
            for (r, &s) in outputs.iter().enumerate() {
                let i = s as usize;
                logits[r * VOCAB + 5 + ((ids[i] as usize + step.positions[i] as usize + 1) % 20)] =
                    8.0;
            }
            Ok(Tensor::frozen(
                self.0.clone(),
                UnifiedTensor::new(&self.0, &logits, &[outputs.len(), VOCAB]),
            ))
        }
    }

    fn load_temp_tokenizer(tag: &str, json: &str) -> Tokenizer {
        let path = std::env::temp_dir().join(format!("ft-{tag}-{}.json", std::process::id()));
        std::fs::write(&path, json).unwrap();
        let tok = Tokenizer::from_file(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        tok
    }

    fn start_test_server(bytes: u64, context: usize, depth: usize) -> Option<(SocketAddr, usize)> {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return None;
        }
        let ctx = Arc::new(pollster::block_on(WgpuContext::try_new()).ok()?);
        let (engine, model) = (
            ComputeEngine::new(ctx.as_ref()),
            TinyModel(Arc::clone(&ctx)),
        );
        let limits = CacheLimits {
            bytes,
            context,
            chunk: 64,
            dtype: DType::FP32,
            max_states: None,
        };
        let cache = Conversations::new(&model, &engine, limits).unwrap();
        let active_ctx = cache.limits().context;
        let words: String = (5..VOCAB).map(|i| format!(r#","w{i}":{i}"#)).collect();
        let tok_json = format!(
            r#"{{"version":"1.0","model":{{"type":"WordLevel","vocab":{{"<|im_start|>":1,"<|im_end|>":2,"\n":3," ":4{words}}},"unk_token":"w5"}},"pre_tokenizer":{{"type":"WhitespaceSplit"}},"added_tokens":[{{"id":1,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}},{{"id":2,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}]}}"#
        );
        let tok = load_temp_tokenizer("many-tok", &tok_json);
        let (tx, rx) = mpsc::sync_channel(depth);
        let desk = Desk {
            queue: tx,
            queue_depth: depth,
            waiting: Arc::default(),
            tokenizer: Arc::new(tok),
            template: Some(ChatTemplate::ChatMl),
            context: active_ctx,
            vocab: VOCAB,
            ids: IdGenerator::new("tiny".into()),
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let defaults = Defaults {
            max_tokens: 128,
            max_tokens_cap: 512,
            temperature: 0.0,
            top_k: 50,
            top_p: 0.9,
            seed: None,
            template: Template::Chat(ChatTemplate::ChatMl),
        };
        let _acc = start_listener_many(listener, "tiny".into(), defaults, desk).unwrap();
        let (max_step_rows, max_outputs) = step_row_limits(&model, &ctx);
        let _floor = thread::spawn(move || {
            let floor = Floor {
                model: &model,
                ctx: &ctx,
                engine: &engine,
                cache,
                stop: vec![2],
                vocab: VOCAB,
                timeout: Duration::from_secs(60),
                max_batch: MAX_BATCH.min(max_outputs),
                max_step_rows,
                max_outputs,
                solo: None,
                last_multi: None,
            };
            if let Err(e) = floor.run(&rx) {
                log::debug!("test floor stopped: {e}");
            }
        });
        Some((addr, active_ctx))
    }

    fn post(addr: SocketAddr, content: &str, max_tokens: usize, stream: bool) -> TcpStream {
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"{content}"}}],"max_tokens":{max_tokens},"temperature":0,"stream":{stream}}}"#
        );
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s
    }

    fn exchange(addr: SocketAddr, content: &str, max_tokens: usize) -> (u16, String) {
        let mut buf = Vec::new();
        if let Err(e) = post(addr, content, max_tokens, false).read_to_end(&mut buf) {
            assert!(!buf.is_empty(), "empty read before error: {e}");
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").expect("HTTP head");
        (
            head.split(' ').nth(1).unwrap().parse().unwrap(),
            body.to_owned(),
        )
    }

    #[test]
    fn auto_cache_sizing_scales_down_on_small_cards() {
        assert_eq!(auto_cache_bytes(0, true, false), DEFAULT_ASSUMED_CACHE);
        let h100 = auto_cache_bytes(75 << 30, false, false);
        assert!(h100 > 45 << 30 && h100 < 60 << 30);
        let small = auto_cache_bytes(512 << 20, false, false);
        assert!(small > 200 << 20 && small < 400 << 20);
        assert!(auto_cache_bytes(8 << 30, false, true) < 4 << 30);
    }

    fn test_req(prompt: &str, max_tokens: usize, stream: bool) -> ChatRequest {
        ChatRequest {
            prompt: prompt.into(),
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            stop: Vec::new(),
            stream,
            include_usage: false,
            schemas: None,
        }
    }

    #[test]
    fn write_reply_preserves_leading_spaces_past_64_tokens_on_metaspace_tokenizer() {
        let tok = load_temp_tokenizer(
            "meta-tok",
            r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0,"\u2581alpha":1,"\u2581beta":2,"\u2581gamma":3,"</s>":4},"unk_token":"<unk>"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"}}"#,
        );
        let ids: Vec<u32> = (0..72).map(|i| 1 + (i % 3) as u32).collect();
        let want = tok.decode(&ids).unwrap();
        assert_eq!(want.split_whitespace().count(), 72);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (tx, rx) = mpsc::channel();
        tx.send(Event::Started).unwrap();
        for &id in &ids {
            tx.send(Event::Token(id)).unwrap();
        }
        tx.send(Event::End { timed_out: false }).unwrap();
        let req = test_req("", ids.len(), false);
        let ids_gen = IdGenerator::new("meta".into());
        let writer = thread::spawn(move || {
            let transport = ReplyTransport::open_deferred(&mut server, &req, ids_gen.next());
            write_reply(transport, &tok, &rx, (4, ids.len())).unwrap();
            server.shutdown(Shutdown::Both).unwrap();
        });
        let mut buf = Vec::new();
        client.read_to_end(&mut buf).unwrap();
        writer.join().unwrap();
        let text = String::from_utf8(buf).unwrap();
        let (_, body) = text.split_once("\r\n\r\n").expect("HTTP body");
        let got = serde_json::from_str::<serde_json::Value>(body).unwrap()["choices"][0]["message"]
            ["content"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(got, want);
    }

    #[test]
    fn started_event_sends_sse_header_and_role_before_first_token() {
        let tok = load_temp_tokenizer(
            "sse-tok",
            r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0,"hi":1},"unk_token":"<unk>"}}"#,
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let (tx, rx) = mpsc::channel();
        let req = test_req("", 4, true);
        let ids_gen = IdGenerator::new("sse".into());
        let writer = thread::spawn(move || {
            let transport = ReplyTransport::open_deferred(&mut server, &req, ids_gen.next());
            write_reply(transport, &tok, &rx, (2, 4)).unwrap();
            server.shutdown(Shutdown::Both).unwrap();
        });
        tx.send(Event::Started).unwrap();
        let mut reader = BufReader::new(client);
        let mut head = String::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            head.push_str(&line);
            if line.contains("\"role\":\"assistant\"") {
                break;
            }
        }
        assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
        tx.send(Event::Token(1)).unwrap();
        tx.send(Event::End { timed_out: false }).unwrap();
        let mut rest = String::new();
        reader.read_to_string(&mut rest).unwrap();
        writer.join().unwrap();
        assert!(rest.contains("\"content\":\"hi\""), "{rest}");
    }

    #[test]
    fn desk_refuses_token_past_vocab_before_queue_with_400() {
        let tok = load_temp_tokenizer(
            "oob-tok",
            r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<|im_start|>":1,"<|im_end|>":2,"hi":10},"unk_token":"hi"},"pre_tokenizer":{"type":"WhitespaceSplit"},"added_tokens":[{"id":1,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":2,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#,
        );
        let (tx, rx) = mpsc::sync_channel(1);
        let desk = Desk {
            queue: tx,
            queue_depth: 1,
            waiting: Arc::default(),
            tokenizer: Arc::new(tok),
            template: Some(ChatTemplate::ChatMl),
            context: 64,
            vocab: 5,
            ids: IdGenerator::new("oob".into()),
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (server, _) = listener.accept().unwrap();
        let req = test_req(
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            4,
            false,
        );
        desk.answer(&req, server).unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400"), "{resp}");
        assert!(resp.contains("outside the model vocabulary"), "{resp}");
        assert!(rx.try_recv().is_err(), "bad request must not reach queue");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn client_disconnect_mid_stream_frees_pages_for_next_request() {
        let Some((addr, _)) = start_test_server(64 * 1024, 256, 16) else {
            return;
        };
        let mut reader = BufReader::new(post(addr, "w5 w6 w7", 140, true));
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > 0 {
            if line.contains("\"content\":\"w") {
                break;
            }
            line.clear();
        }
        assert!(line.contains("\"content\":\"w"));
        drop(reader);
        let (status, body) = exchange(addr, "w10 w11 w12", 140);
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).unwrap()["usage"]["completion_tokens"],
            140
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn full_cache_queues_128_waiters_without_503_and_over_context_is_400() {
        let Some((addr, ctx)) = start_test_server(64 * 1024, 256, MANY_QUEUE_DEPTH) else {
            return;
        };
        let (status, body) = exchange(addr, &vec!["w5"; ctx + 10].join(" "), 4);
        assert_eq!(status, 400, "{body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).unwrap()["error"]["code"],
            "context_length_exceeded"
        );
        let barrier = Arc::new(std::sync::Barrier::new(130));
        let threads: Vec<_> = (0..130)
            .map(|i| {
                let b = Arc::clone(&barrier);
                thread::spawn(move || {
                    b.wait();
                    exchange(addr, &format!("w{} w{}", 5 + i % 15, 20 + i % 15), 4)
                })
            })
            .collect();
        for (i, t) in threads.into_iter().enumerate() {
            let (status, body) = t.join().unwrap();
            assert_eq!(status, 200, "client {i}: {body}");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn shared_prefix_and_concurrent_batch_match_single_request_at_temp_zero() {
        let Some((addr, _)) = start_test_server(2 * 1024 * 1024, 512, 32) else {
            return;
        };
        let shared = vec!["w6"; 140].join(" ");
        let target = format!("{shared} w10 w11");
        let (status, alone) = exchange(addr, &target, 12);
        assert_eq!(status, 200, "{alone}");
        let want = serde_json::from_str::<serde_json::Value>(&alone).unwrap()["choices"][0]
            ["message"]["content"]
            .as_str()
            .unwrap()
            .to_owned();
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let threads: Vec<_> = (0..8)
            .map(|i| {
                let (b, p) = (
                    Arc::clone(&barrier),
                    if i == 3 {
                        target.clone()
                    } else {
                        format!("{shared} w{}", 12 + i)
                    },
                );
                thread::spawn(move || {
                    b.wait();
                    exchange(addr, &p, 12)
                })
            })
            .collect();
        for (i, t) in threads.into_iter().enumerate() {
            let (status, body) = t.join().unwrap();
            assert_eq!(status, 200, "client {i}: {body}");
            if i == 3 {
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&body).unwrap()["choices"][0]
                        ["message"]["content"],
                    want
                );
            }
        }
    }
}
