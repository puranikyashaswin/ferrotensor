//! Concurrent multi-conversation serving over the paged KV cache.

use super::{
    fit_reply, send_api_error, start_listener, ApiError, ChatRequest, Defaults, IdGenerator,
    JobSocket, ReplyTransport, ServeArgs, CLIENT_CHECK_TOKENS, MIN_CACHE_POSITIONS,
};
use crate::{qwen4_run, reply_text::stable_tail, DecodeCache, Loaded, Prompt, Result};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    ComputeEngine, DType, ReadbackError, TopAsk, TopRow, UnifiedTensor, WgpuContext, PAGE,
};
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, PagedModel, Part, Refused, Sequence, Wanted,
};
use ferrotensor_graph::{lfm::Lfm2Model, KvCacheDtype};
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
const MIB: u64 = 1024 * 1024;
const RESERVE: u64 = 768 * MIB;
const MIN_POOL: u64 = 256 * MIB;
const BUSY: &str = "the server is busy; try again";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemPlan {
    weights: u64,
    copies: u64,
    pages: u64,
    solo: u64,
    pool: u64,
    reserve: u64,
    solo_pos: usize,
}

impl MemPlan {
    fn total(self) -> u64 {
        self.weights + self.copies + self.pages + self.solo + self.pool + self.reserve
    }
}

/// Splits free GPU memory across weights, split QKV copies, KV pages, solo cache,
/// buffer pool, and reserve in one sum.
fn plan_memory(
    (free, weights, copies): (u64, u64, u64),
    want: Option<u64>,
    (kv_tok, ctx): (u64, usize),
    (shared, assumed): (bool, bool),
) -> MemPlan {
    let max_solo = (ctx as u64).saturating_mul(kv_tok);
    let (p_cap, s_cap, pool, reserve) = if assumed {
        let p = want.unwrap_or(2048 * MIB);
        let s = (p / 2).min(max_solo);
        (p, s, (p / 2).clamp(MIN_POOL, 1024 * MIB), RESERVE)
    } else {
        let rem = free.saturating_sub(weights + copies);
        let reserve = RESERVE.min(rem / 4);
        let usable = rem - reserve;
        let max_pool = if shared { 1024 * MIB } else { 3072 * MIB };
        let pool = (usable / 5).clamp(MIN_POOL.min(usable / 3), max_pool);
        let kv = usable - pool;
        let p = want.map_or_else(|| kv - (kv / 3).min(max_solo), |w| w.min(kv));
        (p, (kv - p).min(max_solo), pool, reserve)
    };
    let solo_pos = s_cap.checked_div(kv_tok).unwrap_or(0) as usize;
    let solo = (solo_pos as u64).saturating_mul(kv_tok);
    let extra = u64::from(!(assumed || want.is_some())) * (s_cap - solo);
    MemPlan {
        weights,
        copies,
        pages: p_cap + extra,
        solo,
        pool,
        reserve,
        solo_pos,
    }
}

/// Runs multi-conversation paged serving when `model` and GPU memory support it,
/// or returns `Some((listener, defaults, reason))` to fall back to one at a time.
pub(super) fn try_run(
    (args, base, model, template, name): (
        &ServeArgs,
        &Loaded,
        &Lfm2Model,
        Option<ChatTemplate>,
        String,
    ),
    defaults: Defaults,
    listener: TcpListener,
) -> Result<Option<(TcpListener, Defaults, String)>> {
    let weights = base.ctx.memory().live_bytes();
    let ad = ferrotensor_backend::adapters::list_adapters()
        .into_iter()
        .find(|a| a.selected);
    let gpu = qwen4_run::selected_gpu_memory(&args.qwen4);
    let free = if args.qwen4.vram_mib.is_some() {
        gpu.bytes
    } else if gpu.shared {
        let p = ferrotensor_loader::admission::probe(Some(gpu.bytes));
        p.map_or(gpu.bytes, |p| {
            gpu.bytes.min(weights.saturating_add(p.available_ram))
        })
    } else if ad.as_ref().is_some_and(|a| a.vendor == "NVIDIA") {
        let m = crate::plan::nvidia_smi_memory_for(ad.as_ref().map(|a| a.name.as_str()));
        m.map_or(gpu.bytes, |(t, f)| {
            f.map_or(t * MIB, |f| (weights + f * MIB).min(t * MIB))
        })
    } else {
        gpu.bytes
    };
    let cfg = &base.config;
    let ctx = cfg.max_position_embeddings.unwrap_or(args.max_context);
    let kv_dt = args.kv_cache.dtype();
    let dtype = match kv_dt {
        KvCacheDtype::F16 => DType::FP16,
        KvCacheDtype::F32 => DType::FP32,
    };
    let kv_tok: u64 = model.layer_shapes().map_or(0, |v| {
        v.iter().map(|s| s.kv_page_bytes(dtype) / PAGE as u64).sum()
    });
    let mem = (free, weights, model.paged_split_copy_bytes());
    let want = args.cache_gb.map(|gb| (gb * 1e9) as u64);
    let assumed = gpu.assumed && args.qwen4.vram_mib.is_none();
    let plan = plan_memory(mem, want, (kv_tok, ctx), (gpu.shared, assumed));
    let (mr, mo) = step_row_limits(model, &base.ctx);
    let lim = CacheLimits {
        bytes: plan.pages,
        context: ctx,
        chunk: PROMPT_CHUNK.min(mr).max(1),
        dtype,
        max_states: None,
    };
    let cache = match Conversations::new(model, &base.engine, lim) {
        Ok(c) => c,
        Err(reason) => return Ok(Some((listener, defaults, reason))),
    };
    base.ctx.pool.set_max_pooled_bytes(plan.pool);
    let paged_ctx = cache.limits().context;
    let stop = match template {
        Some(t) => Prompt::for_template(&base.tokenizer, cfg, t, Vec::new()).stop,
        None => Prompt::for_model_chat(&base.tokenizer, cfg, Vec::new()).stop,
    };
    let solo = Some((kv_dt, None, plan.solo_pos, ctx));
    let to = Duration::from_secs(args.request_timeout);
    let meta = (stop, template, ctx, MANY_QUEUE_DEPTH, name.as_str());
    let (floor, desk, asks) = Floor::new((base, model, cache, solo), meta, (to, mr, mo));
    let addr = listener.local_addr()?;
    let (_, _, acc) = start_listener(listener, name, defaults, Some(desk))?;
    let m = |b: u64| b as f64 / MIB as f64;
    eprintln!(
        "memory: weights {:.0} MiB + split copies {:.0} MiB + pages {:.0} MiB + solo cache {:.0} MiB + pool {:.0} MiB + reserve {:.0} MiB = {:.0} MiB (free at start {:.0} MiB)",
        m(plan.weights), m(plan.copies), m(plan.pages), m(plan.solo), m(plan.pool), m(plan.reserve), m(plan.total()), m(free)
    );
    let note = if paged_ctx < ctx {
        format!(" (longer prompts up to {ctx} run alone; --cache-gb makes room for more)")
    } else {
        String::new()
    };
    eprintln!(
        "cache:  up to {:.2} GB, batched conversations up to {paged_ctx} tokens{note}",
        plan.pages as f64 / 1e9
    );
    eprintln!("listening on http://{addr}");
    floor.run(&asks)?;
    acc.join().map_err(|_| "the listener thread panicked")?;
    Ok(None)
}

fn step_row_limits(model: &dyn PagedModel, ctx: &WgpuContext) -> (usize, usize) {
    let lim = ComputeEngine::storage_binding_limit(ctx)
        .min(ComputeEngine::storage_binding_limit(model.device()));
    let rows = |w: usize| {
        let cap = |n| usize::try_from(n).unwrap_or(usize::MAX).max(1);
        lim.checked_div((w as u64).saturating_mul(4))
            .map_or(usize::MAX, cap)
    };
    let mut mr = model.widest_row().map_or(usize::MAX, rows);
    for s in model.layer_shapes().unwrap_or_default() {
        mr = mr.min(rows(s.heads.saturating_mul(s.head_dim)));
    }
    let mo = model.logits_width().map_or(mr, rows).min(mr).max(1);
    (mr.max(1), mo)
}

struct Place(Arc<AtomicUsize>);
impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

struct Asked {
    place: Option<Place>,
    deadline: Option<Instant>,
    started: bool,
    solo_only: bool,
    ids: Vec<u32>,
    max_new: usize,
    emitted: usize,
    sampler: Sampler,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

fn send_ev(events: &Sender<Event>, cancel: &AtomicBool, event: Event) {
    if events.send(event).is_err() {
        cancel.store(true, Ordering::Relaxed);
        log::debug!("client disconnected before receiving reply event");
    }
}

impl Asked {
    fn send(&self, event: Event) {
        send_ev(&self.events, &self.cancel, event);
    }

    fn begin(&mut self, timeout: Duration) -> Option<Instant> {
        self.place = None;
        let dl = self
            .deadline
            .or_else(|| Instant::now().checked_add(timeout));
        self.deadline = dl;
        if !std::mem::replace(&mut self.started, true) {
            self.send(Event::Started);
        }
        dl
    }
}

enum Event {
    Started,
    Token(u32),
    End { timed_out: bool },
    Failed(ApiError),
}

pub(super) struct Desk {
    queue: SyncSender<Asked>,
    depth: usize,
    waiting: Arc<AtomicUsize>,
    tokenizer: Arc<Tokenizer>,
    template: Option<ChatTemplate>,
    context: usize,
    vocab: usize,
    ids: IdGenerator,
}

type Enqueued = (Receiver<Event>, Arc<AtomicBool>, usize, usize);

impl Desk {
    fn enqueue(&self, req: &ChatRequest) -> std::result::Result<Enqueued, ApiError> {
        let ids = match self.template {
            Some(t) => self.tokenizer.encode_templated(t, &req.prompt),
            None => self.tokenizer.encode_released_prompt(&req.prompt),
        }
        .map_err(|e| ApiError::new(500, e))?;
        let max_new = fit_reply(self.context, ids.len(), req.max_tokens)?;
        if ids.is_empty() {
            return Err(ApiError::invalid("the prompt encodes to no tokens"));
        }
        let v = self.vocab;
        if let Some((i, &id)) = ids.iter().enumerate().find(|(_, &x)| x as usize >= v) {
            let m =
                format!("prompt token {id} at index {i} is outside the model vocabulary of {v}");
            return Err(ApiError::invalid(m));
        }
        let n_prompt = ids.len();
        let had = self.waiting.fetch_add(1, Ordering::Relaxed);
        let place = Place(Arc::clone(&self.waiting));
        if had >= self.depth {
            return Err(ApiError::new(503, BUSY));
        }
        let (events, replies) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let asked = Asked {
            place: Some(place),
            deadline: None,
            started: false,
            solo_only: false,
            ids,
            max_new,
            emitted: 0,
            sampler: Sampler::new(req.temperature, req.top_k, req.top_p, req.seed),
            events,
            cancel: Arc::clone(&cancel),
        };
        self.queue.try_send(asked).map_err(|r| match r {
            TrySendError::Full(_) => ApiError::new(503, BUSY),
            TrySendError::Disconnected(_) => ApiError::new(500, "the server is shutting down"),
        })?;
        Ok((replies, cancel, n_prompt, max_new))
    }

    pub(super) fn answer(&self, req: &ChatRequest, stream: TcpStream) -> io::Result<()> {
        let Some(mut sock) = JobSocket::accept(stream) else {
            return Ok(());
        };
        let (replies, cancel, n_prompt, max_new) = match self.enqueue(req) {
            Ok(v) => v,
            Err(err) => return send_api_error(sock.stream_mut(), &err),
        };
        let tr = ReplyTransport::open_deferred(sock.stream_mut(), req, self.ids.next());
        let out = write_reply(tr, &self.tokenizer, &replies, (n_prompt, max_new));
        cancel.store(true, Ordering::Relaxed);
        out
    }
}

fn write_reply(
    mut tr: ReplyTransport<'_>,
    tok: &Tokenizer,
    replies: &Receiver<Event>,
    (n_prompt, max_new): (usize, usize),
) -> io::Result<()> {
    let (mut gen, mut emitted, mut inc) = (Vec::new(), 0usize, false);
    let (mut check, mut last_ka) = (CLIENT_CHECK_TOKENS, Instant::now());
    loop {
        match replies.recv_timeout(Duration::from_millis(250)) {
            Err(RecvTimeoutError::Timeout) => {
                if last_ka.elapsed() >= Duration::from_secs(5) {
                    tr.keep_alive();
                    last_ka = Instant::now();
                }
                if tr.client_gone() {
                    return tr.take_write_error();
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                return tr.fail_with(&ApiError::new(500, "the model stopped"));
            }
            Ok(Event::Started) => {
                tr.ensure_stream_started();
                last_ka = Instant::now();
            }
            Ok(Event::Token(id)) => {
                gen.push(id);
                let text = match tok.decode(&gen) {
                    Ok(t) => t,
                    Err(e) => return tr.fail_with(&ApiError::new(500, e)),
                };
                inc = text.len() > text.trim_end_matches('\u{FFFD}').len();
                if let Some(delta) = stable_tail(&text, emitted) {
                    emitted += delta.len();
                    if !tr.push_text(delta) && tr.stopped() {
                        return tr.finish(false, n_prompt, gen.len(), max_new);
                    }
                }
                check = (check + CLIENT_CHECK_TOKENS - 1) % CLIENT_CHECK_TOKENS;
                if check == 0 && tr.client_gone() {
                    return tr.take_write_error();
                }
            }
            Ok(Event::End { timed_out }) => {
                if inc && !tr.stopped() {
                    tr.push_text("\u{FFFD}");
                }
                return tr.finish(timed_out, n_prompt, gen.len(), max_new);
            }
            Ok(Event::Failed(err)) => return tr.fail_with(&err),
        }
        tr.take_write_error()?;
    }
}

type SoloState = (KvCacheDtype, Option<DecodeCache>, usize, usize);

struct Running {
    asked: Asked,
    sequence: Sequence,
    branch: Option<usize>,
    keep_at: Option<usize>,
    last: Option<u32>,
    in_step: bool,
}

struct Floor<'a> {
    base: &'a Loaded,
    model: &'a Lfm2Model,
    cache: Conversations,
    stop: Vec<u32>,
    vocab: usize,
    timeout: Duration,
    caps: (usize, usize, usize),
    solo: Option<SoloState>,
    last_multi: Option<Instant>,
    #[cfg(test)]
    test: (Option<Arc<AtomicUsize>>, Duration),
}

impl<'a> Floor<'a> {
    fn new(
        (base, model, cache, solo): (&'a Loaded, &'a Lfm2Model, Conversations, Option<SoloState>),
        (stop, template, ctx, depth, name): (Vec<u32>, Option<ChatTemplate>, usize, usize, &str),
        (timeout, mr, mo): (Duration, usize, usize),
    ) -> (Self, Desk, Receiver<Asked>) {
        let vocab = model.vocab_size().unwrap_or(base.config.vocab_size);
        let (queue, asks) = mpsc::sync_channel(depth);
        let desk = Desk {
            queue,
            depth,
            waiting: Arc::default(),
            tokenizer: Arc::new(base.tokenizer.clone()),
            template,
            context: ctx,
            vocab,
            ids: IdGenerator::new(name.to_owned()),
        };
        (
            Self {
                base,
                model,
                cache,
                stop,
                vocab,
                timeout,
                caps: (MAX_BATCH.min(mo), mr, mo),
                solo,
                last_multi: None,
                #[cfg(test)]
                test: (None, Duration::ZERO),
            },
            desk,
            asks,
        )
    }

    fn run(mut self, asks: &Receiver<Asked>) -> Result<()> {
        let (mut waiting, mut running) = (VecDeque::new(), Vec::new());
        loop {
            if running.is_empty() && waiting.is_empty() {
                let Ok(asked) = asks.recv() else {
                    return Ok(());
                };
                waiting.push_back(asked);
            }
            waiting.extend(asks.try_iter());
            waiting.retain(|a| !a.cancel.load(Ordering::Relaxed));
            let idle = self
                .last_multi
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(1));
            let solo_ok = running.is_empty()
                && self.solo.as_ref().is_some_and(|s| {
                    waiting.front().is_some_and(|a| a.solo_only)
                        || (waiting.len() == 1 && idle && (s.1.is_some() || s.2 > 0))
                });
            if solo_ok {
                if let Some(mut asked) = waiting.pop_front() {
                    let need = asked.ids.len() + asked.max_new.saturating_sub(asked.emitted);
                    asked.solo_only |= need > self.cache.limits().context;
                    if let Some(handoff) = self.run_solo(asked, asks, &mut waiting)? {
                        waiting.push_front(handoff);
                        self.last_multi = Some(Instant::now());
                    }
                    continue;
                }
            }
            if running.len() + waiting.len() > 1 {
                self.last_multi = Some(Instant::now());
                if let Some(s) = self.solo.as_mut() {
                    s.1 = None;
                }
            }
            self.admit(&mut waiting, &mut running)?;
            if running.is_empty() {
                continue;
            }
            match self.base.ctx.catch_errors(|| self.step(&mut running)) {
                Ok(Ok(tokens)) => self.settle(&mut running, &tokens),
                Ok(Err(e)) => {
                    let lost = e.is::<ReadbackError>();
                    self.give_up(&mut waiting, &mut running, &e.to_string(), lost)?;
                }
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
        let rem = asked.max_new.saturating_sub(asked.emitted);
        if asked.cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(solo) = self.solo.as_mut() else {
            return Ok(Some(asked));
        };
        let (solo_only, need) = (asked.solo_only, asked.ids.len().saturating_add(rem));
        let max_cap = if solo_only { solo.3 } else { solo.2 }.min(solo.3);
        if !solo_only && need > max_cap {
            return Ok(Some(asked));
        }
        let (mut ids_out, mut timed_out, mut handoff) = (Vec::new(), false, false);
        let out = self.base.ctx.catch_errors(|| -> Result<()> {
            if solo.1.is_none() {
                let cap = need.max(MIN_CACHE_POSITIONS).min(max_cap).max(need);
                solo.1 = DecodeCache::new(self.base, self.model, cap, solo.0);
            }
            let Some(cache) = solo.1.as_mut() else {
                handoff = true;
                return Ok(());
            };
            let dl = asked.begin(self.timeout);
            let prompt = Prompt {
                ids: asked.ids.clone(),
                stop: self.stop.clone(),
                stop_text: Vec::new(),
                cancel: Some(Arc::clone(&asked.cancel)),
            };
            let (ev, cancel) = (&asked.events, &asked.cancel);
            let mut hook = |tok: Option<u32>| {
                if let Some(id) = tok {
                    ids_out.push(id);
                    send_ev(ev, cancel, Event::Token(id));
                    timed_out = ids_out.len() < rem && dl.is_some_and(|at| Instant::now() >= at);
                    if cancel.load(Ordering::Relaxed) || timed_out {
                        return false;
                    }
                    if ids_out.len() == rem {
                        return true;
                    }
                }
                if !solo_only {
                    waiting.extend(asks.try_iter());
                    handoff = !waiting.is_empty();
                }
                !handoff
            };
            let chunk = (!solo_only).then_some(PROMPT_CHUNK);
            let f = crate::generate_tokens_with(
                (self.base, self.model, &prompt, rem),
                (&mut asked.sampler, Some(cache), 0),
                chunk,
                |_| {},
                Some(&mut hook),
            );
            pollster::block_on(f)?;
            Ok(())
        });
        let no_cache = self.solo.as_ref().is_some_and(|s| s.1.is_none());
        if matches!(out, Ok(Ok(()))) && !handoff {
            if !asked.cancel.load(Ordering::Relaxed) {
                asked.send(Event::End { timed_out });
            }
            return Ok(None);
        }
        if let Some(s) = self.solo.as_mut() {
            s.1 = None;
        }
        let (msg, lost) = match out {
            Ok(Ok(())) => {
                asked.ids.extend_from_slice(&ids_out);
                asked.emitted += ids_out.len();
                return Ok(Some(asked));
            }
            Ok(Err(e)) => (e.to_string(), e.is::<ReadbackError>()),
            Err(e) => (e, false),
        };
        let dead = lost || !self.device_alive();
        if !dead && no_cache && !solo_only {
            log::warn!("solo KV cache allocation failed ({msg}); falling back to paged");
            return Ok(Some(asked));
        }
        asked.send(Event::Failed(ApiError::new(500, msg.clone())));
        if dead {
            return Err(msg.into());
        }
        Ok(None)
    }

    fn device_alive(&self) -> bool {
        let ctx = &self.base.ctx;
        let p = || pollster::block_on(UnifiedTensor::from_u32(ctx, &[1], &[1]).to_vec(ctx));
        matches!(ctx.catch_errors(p), Ok(Ok(_)))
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
        let all = running.iter().all(|r| !r.in_step);
        let failed = running.iter().filter(|r| r.in_step || all).count();
        let line = error.lines().next().unwrap_or_default();
        let told = format!("the model could not go on with this conversation: {line}");
        let (mut req, mut kept) = (Vec::new(), Vec::new());
        if failed > 1 {
            self.caps.0 = (self.caps.0 / 2).max(1);
            let mb = self.caps.0;
            log::warn!("step of {failed} failed ({error}); requeuing, max_batch={mb}");
        } else {
            log::error!("a step failed, and its conversation ends: {error}");
        }
        for mut r in running.drain(..) {
            if !r.in_step && !all {
                kept.push(r);
                continue;
            }
            self.cache.finish(std::mem::take(&mut r.sequence));
            if failed > 1 {
                req.push(r.asked);
            } else {
                r.asked
                    .send(Event::Failed(ApiError::new(500, told.clone())));
            }
        }
        *running = kept;
        req.into_iter().rev().for_each(|a| waiting.push_front(a));
        Ok(())
    }

    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) -> Result<()> {
        waiting.retain(|a| !a.cancel.load(Ordering::Relaxed));
        while running.len() < self.caps.0 {
            let Some(front) = waiting.front().filter(|a| !a.solo_only) else {
                return Ok(());
            };
            for r in running.iter_mut() {
                if r.last.is_some() || r.asked.cancel.load(Ordering::Relaxed) {
                    continue;
                }
                let a = &r.asked.ids;
                let eq = a.iter().zip(&front.ids).take_while(|(x, y)| x == y).count();
                let lcp = eq.min(front.ids.len().saturating_sub(1));
                if lcp >= PAGE && r.sequence.len() < lcp {
                    r.keep_at = Some(r.keep_at.map_or(lcp, |o| o.min(lcp)));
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
            let rem = asked.max_new.saturating_sub(asked.emitted);
            let total = asked.ids.len().saturating_add(rem);
            let run_b = || self.cache.begin(&self.base.engine, &asked.ids, total);
            let begin = match self.base.ctx.catch_errors(run_b) {
                Ok(Ok(b)) => b,
                Ok(Err(Refused::Later)) => {
                    waiting.push_front(asked);
                    return Ok(());
                }
                Ok(Err(Refused::TooLong(_))) if self.solo.is_some() => {
                    asked.solo_only = true;
                    waiting.push_front(asked);
                    return Ok(());
                }
                Ok(Err(Refused::TooLong(_))) => {
                    let m = format!(
                        "a conversation of {total} tokens does not fit in the cache; see --cache-gb"
                    );
                    asked.send(Event::Failed(
                        ApiError::invalid(m).with_code("context_length_exceeded"),
                    ));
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
            asked.begin(self.timeout);
            running.push(Running {
                asked,
                sequence: begin.sequence,
                branch: begin.branch,
                keep_at: None,
                last: None,
                in_step: false,
            });
        }
        Ok(())
    }

    fn share_out(&self, running: &[Running]) -> Vec<usize> {
        let is_rep = |r: &&Running| r.last.is_some() && !r.asked.cancel.load(Ordering::Relaxed);
        let replies = running.iter().filter(is_rep).count();
        let c = self
            .cache
            .limits()
            .chunk
            .min(self.caps.1.saturating_sub(replies));
        let budget = if replies > 0 { BESIDE_REPLIES } else { c }.min(c);
        let caps: Vec<_> = running
            .iter()
            .map(|r| {
                if r.asked.cancel.load(Ordering::Relaxed) {
                    (false, 0, 0)
                } else if r.last.is_some() {
                    (true, 1, 1)
                } else {
                    let at = r.sequence.len();
                    let rem = r.asked.ids.len().saturating_sub(at);
                    let stop = [r.branch, r.keep_at]
                        .into_iter()
                        .flatten()
                        .filter(|&s| at < s)
                        .min();
                    (false, stop.map_or(rem, |s| rem.min(s - at)), rem)
                }
            })
            .collect();
        fair_prefill_shares(&caps, budget, self.caps.2.saturating_sub(replies))
    }

    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, u32)>> {
        #[cfg(test)]
        if !self.test.1.is_zero() {
            std::thread::sleep(self.test.1);
        }
        running.iter_mut().for_each(|r| r.in_step = false);
        let d_ask = TopAsk {
            values: 1,
            temperature: 1.0,
        };
        let (mut runs, mut asks) = (Vec::new(), Vec::new());
        for (i, (r, share)) in running.iter().zip(self.share_out(running)).enumerate() {
            if share == 0 || r.asked.cancel.load(Ordering::Relaxed) {
                continue;
            }
            let (ids, w) = match r.last {
                Some(last) => (vec![last], Wanted::Last),
                None => {
                    let at = r.sequence.len();
                    let end = at + share == r.asked.ids.len();
                    let w = if end { Wanted::Last } else { Wanted::None };
                    (r.asked.ids[at..at + share].to_vec(), w)
                }
            };
            if w == Wanted::Last {
                asks.push(r.asked.sampler.ask().unwrap_or(d_ask));
            }
            runs.push((i, ids, w));
        }
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let (mut parts, mut it) = (Vec::with_capacity(runs.len()), runs.iter().peekable());
        for (i, r) in running.iter_mut().enumerate() {
            if let Some((_, ids, logits)) = it.next_if(|(at, _, _)| *at == i) {
                r.in_step = true;
                parts.push(Part {
                    sequence: &mut r.sequence,
                    ids,
                    logits: *logits,
                });
            }
        }
        let (ctx, eng) = (&self.base.ctx, &self.base.engine);
        let logits = self.cache.run(self.model, eng, &mut parts)?;
        drop(parts);
        let tops = match logits.as_ref() {
            Some(l) => TopRow::parse(&pollster::block_on(
                eng.top_logits(ctx, &l.data, &asks, None)?.to_vec(ctx),
            )?),
            None => Vec::new(),
        };
        let (mut tokens, mut row) = (Vec::with_capacity(asks.len()), 0usize);
        for (i, ids, wanted) in &runs {
            let r = &mut running[*i];
            self.cache.advance(&mut r.sequence, ids)?;
            if *wanted == Wanted::Last {
                let s = &mut r.asked.sampler;
                let top = tops.get(row).and_then(Option::as_ref);
                let id = match s.ask().and(top).and_then(|t| s.sample_top(t, self.vocab)) {
                    Some(id) => id,
                    None => {
                        let l = logits.as_ref().ok_or("missing logits for step row")?;
                        let one = Tensor::gather_rows(l, &[u32::try_from(row)?], eng)
                            .ok_or("cannot gather logits row")?;
                        s.sample(&pollster::block_on(one.data.to_vec(ctx))?)
                    }
                };
                tokens.push((*i, id));
                row += 1;
            }
        }
        Ok(tokens)
    }

    fn settle(&mut self, running: &mut Vec<Running>, tokens: &[(usize, u32)]) {
        let (now, mut new, mut i) = (Instant::now(), tokens.iter().peekable(), 0usize);
        running.retain_mut(|r| {
            let picked = new.next_if(|(at, _)| *at == i).map(|(_, id)| *id);
            i += 1;
            for mark in [&mut r.branch, &mut r.keep_at] {
                if mark.is_some_and(|at| r.sequence.len() >= at) {
                    self.cache.keep_branch(&r.sequence);
                    *mark = None;
                }
            }
            let mut over = false;
            if let Some(id) = picked {
                if r.last.is_none() {
                    self.cache.keep(&r.sequence);
                }
                r.last = Some(id);
                if self.stop.contains(&id) {
                    over = true;
                } else {
                    r.asked.send(Event::Token(id));
                    r.asked.ids.push(id);
                    r.asked.emitted += 1;
                    over = r.asked.emitted >= r.asked.max_new;
                }
            }
            let timed_out = !over
                && r.asked.deadline.is_some_and(|at| now >= at)
                && (r.last.is_some() || r.asked.emitted > 0);
            if over || timed_out {
                r.asked.send(Event::End { timed_out });
                self.cache.keep(&r.sequence);
                self.cache.finish(std::mem::take(&mut r.sequence));
                return false;
            }
            if r.asked.cancel.load(Ordering::Relaxed) {
                self.cache.finish(std::mem::take(&mut r.sequence));
                return false;
            }
            true
        });
        #[cfg(test)]
        if let Some(g) = &self.test.0 {
            g.store(self.cache.book().reserved().iter().sum(), Ordering::Relaxed);
        }
    }
}

/// Equal-share water-filling over reading conversations, rolling unused tokens forward.
fn fair_prefill_shares(
    caps: &[(bool, usize, usize)],
    mut budget: usize,
    mut out_left: usize,
) -> Vec<usize> {
    let mut shares: Vec<_> = caps.iter().map(|&(d, c, _)| usize::from(d) * c).collect();
    let keep = |(i, &(d, c, _)): (usize, &(bool, usize, usize))| (!d && c > 0).then_some(i);
    let mut active: Vec<_> = caps.iter().enumerate().filter_map(keep).collect();
    while budget > 0 && !active.is_empty() {
        let each = (budget / active.len()).max(1);
        for &i in &active {
            let add = (caps[i].1 - shares[i]).min(each).min(budget);
            shares[i] += add;
            budget -= add;
        }
        active.retain(|&i| shares[i] < caps[i].1);
    }
    for (i, &(d, _, rem)) in caps.iter().enumerate() {
        if !d && shares[i] > 0 && shares[i] == rem {
            let sub = usize::from(out_left == 0);
            shares[i] -= sub;
            out_left -= 1 - sub;
        }
    }
    shares
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::serve::{tests::defaults, MAX_CONNECTIONS, QUEUE_DEPTH};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{Shutdown, SocketAddr};
    use std::thread;

    fn start_srv(
        tag: &str,
        (pages, depth, solo): (usize, usize, bool),
        (to, delay): (Duration, Duration),
    ) -> Option<(SocketAddr, usize, Arc<AtomicUsize>)> {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return None;
        }
        let (rtx, rrx) = mpsc::channel();
        let dir = std::env::temp_dir().join(format!("ft-{tag}-{}", std::process::id()));
        thread::spawn(move || {
            let base = crate::tests::tiny_base_ctx(&dir, true, 512);
            let model = crate::build_with_adapter(&base, None).unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            assert_eq!(base.ctx.pool.max_pooled_bytes(), 128 * MIB);
            let sh = model.layer_shapes().unwrap();
            let pb: u64 = sh.iter().map(|s| s.kv_page_bytes(DType::FP32)).sum();
            let lim = CacheLimits {
                bytes: pb * pages as u64,
                context: 512,
                chunk: 64,
                dtype: DType::FP32,
                max_states: None,
            };
            let cache = Conversations::new(&model, &base.engine, lim).unwrap();
            let ctx = if solo { 512 } else { cache.limits().context };
            let solo = solo.then_some((KvCacheDtype::F32, None, 512, 512));
            let (mr, mo) = step_row_limits(&model, &base.ctx);
            let m = (vec![], None, ctx, depth, "t");
            let (mut floor, desk, rx) = Floor::new((&base, &model, cache, solo), m, (to, mr, mo));
            let res = Arc::new(AtomicUsize::new(0));
            floor.test = (Some(Arc::clone(&res)), delay);
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            let _acc = start_listener(l, "t".into(), defaults(), Some(desk)).unwrap();
            rtx.send((addr, ctx, res)).unwrap();
            if let Err(e) = floor.run(&rx) {
                log::debug!("test floor stopped: {e}");
            }
        });
        rrx.recv().ok()
    }

    fn post(addr: SocketAddr, msg: &str, n: usize, stream: bool) -> TcpStream {
        let b = format!(
            r#"{{"messages":[{{"role":"user","content":"{msg}"}}],"max_tokens":{n},"temperature":0,"stream":{stream}}}"#
        );
        let h = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len());
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(h.as_bytes()).unwrap();
        s
    }

    fn exchange(addr: SocketAddr, msg: &str, n: usize) -> (u16, String) {
        let mut buf = Vec::new();
        if let Err(e) = post(addr, msg, n, false).read_to_end(&mut buf) {
            assert!(!buf.is_empty(), "{e}");
        }
        let t = String::from_utf8_lossy(&buf);
        let (h, b) = t.split_once("\r\n\r\n").expect("HTTP head");
        (h.split(' ').nth(1).unwrap().parse().unwrap(), b.to_owned())
    }

    fn content(b: &str) -> String {
        let v: serde_json::Value = serde_json::from_str(b).unwrap();
        let s = v["choices"][0]["message"]["content"].as_str();
        s.unwrap().into()
    }

    fn read_sse(rd: &mut BufReader<TcpStream>, mut on_chunk: impl FnMut(&str)) -> String {
        let (mut got, mut line) = (String::new(), String::new());
        while rd.read_line(&mut line).unwrap() > 0 {
            if let Some(d) = line.strip_prefix("data: ").filter(|x| x.trim() != "[DONE]") {
                let v: serde_json::Value = serde_json::from_str(d).unwrap();
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    got.push_str(c);
                    on_chunk(c);
                }
            }
            line.clear();
        }
        got
    }

    fn fan_out(addr: SocketAddr, ps: Vec<String>, n: usize) -> Vec<(u16, String)> {
        let bar = Arc::new(std::sync::Barrier::new(ps.len()));
        let ts: Vec<_> = ps
            .into_iter()
            .map(|p| {
                let b = Arc::clone(&bar);
                thread::spawn(move || {
                    b.wait();
                    exchange(addr, &p, n)
                })
            })
            .collect();
        ts.into_iter().map(|t| t.join().unwrap()).collect()
    }

    #[test]
    fn memory_plan_fair_prefill_and_fallback_limits() {
        let (g, m) = (1u64 << 30, MIB);
        for (free, sh) in [
            (8 * g, false),
            (9830 * m, true),
            (5000 * m, true),
            (75 * g, false),
        ] {
            let p = plan_memory(
                (free, 3260 * m, 576 * m),
                None,
                (192 << 10, 8192),
                (sh, false),
            );
            assert!(p.total() <= free && p.pages > 0 && p.pool > 0 && p.reserve > 0);
            assert!(free != 75 * g || (p.solo_pos == 8192 && p.pages > 60 * g));
        }
        for chunk in [PROMPT_CHUNK, 256] {
            let (mut rem, mut done) = ([20_000usize, 100, 100, 100, 100], [0usize; 5]);
            for step in 1..=3 {
                let caps: Vec<_> = rem.iter().map(|&r| (r == 0, r.max(1), r)).collect();
                let dec = caps.iter().any(|c| c.0);
                let b = if dec { BESIDE_REPLIES } else { chunk }.min(chunk);
                for (i, take) in fair_prefill_shares(&caps, b, 16).into_iter().enumerate() {
                    rem[i] = rem[i].saturating_sub(take);
                    if rem[i] == 0 && done[i] == 0 {
                        done[i] = step;
                    }
                }
            }
            assert!(done[1..].iter().all(|&s| (1..=3).contains(&s)) && rem[0] < 20_000);
        }
        assert_eq!((QUEUE_DEPTH, MAX_CONNECTIONS), (16, 64));
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let (shared, jobs, _acc) = start_listener(l, "one".into(), defaults(), None).unwrap();
        let _jobs = jobs.expect("queue");
        for (n, req) in [(QUEUE_DEPTH, true), (MAX_CONNECTIONS, false)] {
            let open = |_| {
                if req {
                    post(addr, "hi", 1, false)
                } else {
                    TcpStream::connect(addr).unwrap()
                }
            };
            let held: Vec<_> = (0..n).map(open).collect();
            let (t, lim) = (Instant::now(), Duration::from_secs(3));
            while shared.active.load(Ordering::SeqCst) < n && t.elapsed() < lim {
                thread::sleep(Duration::from_millis(5));
            }
            thread::sleep(Duration::from_millis(40));
            assert_eq!(exchange(addr, "over", 1).0, 503);
            drop(held);
        }
    }

    #[test]
    fn write_reply_metaspace_started_event_and_vocab_400() {
        let json = r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0,"<|im_start|>":1,"<|im_end|>":2,"\u2581a":3,"\u2581b":4,"\u2581c":5,"hi":10},"unk_token":"hi"},"pre_tokenizer":{"type":"WhitespaceSplit"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"},"added_tokens":[{"id":1,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":2,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#;
        let tok = Tokenizer::from_json_text(std::path::Path::new("t"), json, None).unwrap();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut s = l.accept().unwrap().0;
        let ids: Vec<u32> = (0..72).map(|i| 3 + (i % 3) as u32).collect();
        let (tx, rx) = mpsc::channel();
        let (t1, n) = (tok.clone(), ids.len());
        let h = thread::spawn(move || {
            let r = ChatRequest {
                max_tokens: n,
                stream: true,
                ..Default::default()
            };
            let tr = ReplyTransport::open_deferred(&mut s, &r, IdGenerator::new("t".into()).next());
            write_reply(tr, &t1, &rx, (2, n)).unwrap();
            s.shutdown(Shutdown::Both).unwrap();
        });
        tx.send(Event::Started).unwrap();
        let (mut rd, mut head) = (BufReader::new(c), String::new());
        while !head.contains("\"role\":\"assistant\"") {
            rd.read_line(&mut head).unwrap();
        }
        ids.iter().for_each(|&i| tx.send(Event::Token(i)).unwrap());
        tx.send(Event::End { timed_out: false }).unwrap();
        let got = read_sse(&mut rd, |_| {});
        h.join().unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK") && got == tok.decode(&ids).unwrap());
        let (queue, qrx) = mpsc::sync_channel(1);
        let desk = Desk {
            queue,
            depth: 1,
            waiting: Arc::default(),
            tokenizer: Arc::new(tok),
            template: Some(ChatTemplate::ChatMl),
            context: 64,
            vocab: 6,
            ids: IdGenerator::new("o".into()),
        };
        let prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".into();
        let r3 = ChatRequest {
            prompt,
            max_tokens: 4,
            ..Default::default()
        };
        let err = desk.enqueue(&r3).expect_err("vocab 400");
        assert!(err.status == 400 && err.message.contains("outside the model vocabulary"));
        assert!(qrx.try_recv().is_err());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn client_disconnect_frees_pages_and_timeout_starts_at_admission() {
        let (to, d) = (Duration::from_millis(240), Duration::from_millis(25));
        let Some((addr, _, res)) = start_srv("disc", (1, 16, false), (to, d)) else {
            return;
        };
        let wait_res = |nz: bool| {
            let (t, lim) = (Instant::now(), Duration::from_millis(800));
            while (res.load(Ordering::Relaxed) > 0) != nz && t.elapsed() < lim {
                thread::sleep(Duration::from_millis(5));
            }
            res.load(Ordering::Relaxed)
        };
        let mut rd = BufReader::new(post(addr, "hello", 200, true));
        let mut head = String::new();
        while !head.contains("\"role\":\"assistant\"") && rd.read_line(&mut head).unwrap() > 0 {}
        assert!(head.contains("\"role\":\"assistant\"") && wait_res(true) > 0);
        drop(rd);
        assert_eq!(wait_res(false), 0);
        let first = thread::spawn(move || exchange(addr, "alpha", 40));
        thread::sleep(d);
        let t0 = Instant::now();
        let (s2, b2) = exchange(addr, "beta", 2);
        let waited = t0.elapsed();
        let (s1, b1) = first.join().unwrap();
        let j1: serde_json::Value = serde_json::from_str(&b1).unwrap();
        let j2: serde_json::Value = serde_json::from_str(&b2).unwrap();
        let c2 = j2["usage"]["completion_tokens"].as_u64();
        assert_eq!((s1, s2, c2), (200, 200, Some(2)), "{b1} / {b2}");
        assert!(waited >= to && j1["choices"][0]["finish_reason"] == "length");
        assert!(j1["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn full_cache_128_waiters_shared_prefix_handoff_and_too_long_solo() {
        let (s60, z) = (Duration::from_secs(60), Duration::ZERO);
        let Some((addr, ctx, _)) = start_srv("q128", (2, MANY_QUEUE_DEPTH, false), (s60, z)) else {
            return;
        };
        let (s, b) = exchange(addr, &"a".repeat(ctx + 10), 4);
        let v: serde_json::Value = serde_json::from_str(&b).unwrap();
        assert_eq!(
            (s, v["error"]["code"].as_str()),
            (400, Some("context_length_exceeded"))
        );
        let res = fan_out(addr, (0..130).map(|i| format!("q{i}")).collect(), 4);
        assert!(res.iter().all(|(s, _)| *s == 200));
        let (paddr, _, _) = start_srv("pref", (32, 32, false), (s60, z)).unwrap();
        let (haddr, _, _) = start_srv("hand", (4, 16, true), (s60, z)).unwrap();
        let shared = "a".repeat(140);
        let target = format!("{shared} xy");
        let mut ps: Vec<_> = (0..8).map(|i| format!("{shared} {i}")).collect();
        ps[3] = target.clone();
        let out = fan_out(paddr, ps, 12);
        let want = content(&exchange(haddr, &target, 12).1);
        let swapped = format!("{}{} xy", "z".repeat(PAGE), "a".repeat(140 - PAGE));
        assert!(out.iter().all(|(s, _)| *s == 200) && content(&out[3].1) == want);
        assert_ne!(content(&exchange(haddr, &swapped, 12).1), want);
        let solo_want = content(&exchange(haddr, "hello", 20).1);
        let mut second = None;
        let got = read_sse(&mut BufReader::new(post(haddr, "hello", 20, true)), |c| {
            if second.is_none() && !c.is_empty() {
                second = Some(thread::spawn(move || exchange(haddr, "world", 6).0));
            }
        });
        assert_eq!((got, second.unwrap().join().unwrap()), (solo_want, 200));
        assert_eq!(exchange(haddr, &"x".repeat(150), 4).0, 200);
    }
}
