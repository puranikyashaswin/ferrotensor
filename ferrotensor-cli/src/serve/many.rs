//! Concurrent multi-conversation serving over the paged KV cache.

use super::{
    fit_reply, send_api_error, start_listener, ApiError, ChatRequest, Defaults, IdGenerator,
    JobSocket, ReplyTransport, ServeArgs, CLIENT_CHECK_TOKENS, MIN_CACHE_POSITIONS,
};
use crate::plan::{self, BudgetArgs, BudgetSource};
use crate::{reply_text::ReplyChars, DecodeCache, Loaded, Prompt, Result};
use ferrotensor_autograd::Tensor;
#[cfg(test)]
use ferrotensor_backend::ReadbackError;
use ferrotensor_backend::{
    adapters::list_adapters, ComputeEngine, DType, TopAsk, TopRow, UnifiedTensor, WgpuContext, PAGE,
};
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, LayerShape, PagedModel, Part, Refused, Sequence, Wanted,
};
use ferrotensor_graph::{lfm::Lfm2Model, KvCacheDtype};
use ferrotensor_loader::{admission, ChatTemplate, Sampler, Tokenizer};
use std::collections::VecDeque;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) const MANY_QUEUE_DEPTH: usize = 256;
pub(super) const MANY_MAX_CONNECTIONS: usize = 512;
const PROMPT_CHUNK: usize = 1024;
const BESIDE_REPLIES: usize = 512;
const MAX_BATCH: usize = 128;
const MIB: u64 = 1024 * 1024;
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

    fn line(self, free: u64, assumed: bool) -> String {
        let m = |b: u64| b as f64 / MIB as f64;
        let (w, c, p) = (m(self.weights), m(self.copies), m(self.pages));
        let (s, po, r) = (m(self.solo), m(self.pool), m(self.reserve));
        let (t, f) = (m(self.total()), m(free));
        let k = if assumed { "assumed" } else { "free at start" };
        format!("memory: weights {w:.0} MiB + split copies {c:.0} MiB + pages {p:.0} MiB + solo cache {s:.0} MiB + pool {po:.0} MiB + reserve {r:.0} MiB = {t:.0} MiB ({k} {f:.0} MiB)")
    }
}

/// Splits GPU memory across weights, split copies, KV pages, solo cache, pool, and reserve.
#[expect(clippy::too_many_arguments, reason = "memory budget inputs")]
fn plan_memory(
    free: u64,
    weights: u64,
    copies: u64,
    want: Option<u64>,
    kv_tok: u64,
    ctx: usize,
    shared: bool,
    assumed: bool,
) -> MemPlan {
    let max_solo = (ctx as u64).saturating_mul(kv_tok);
    let rem = free.saturating_sub(weights + copies);
    let reserve = (768 * MIB).min(rem / 4);
    let usable = rem - reserve;
    let max_pool = if shared || assumed { 1024 } else { 3072 } * MIB;
    let pool = (usable / 5).clamp((256 * MIB).min(usable / 3), max_pool);
    let kv = usable - pool;
    let p_cap = want.map_or_else(|| kv - (kv / 3).min(max_solo), |w| w.min(kv));
    let s_cap = (kv - p_cap).min(max_solo);
    let solo_pos = s_cap.checked_div(kv_tok).unwrap_or(0) as usize;
    let solo = (solo_pos as u64).saturating_mul(kv_tok);
    let pages = p_cap + u64::from(want.is_none()) * (s_cap - solo);
    MemPlan {
        weights,
        copies,
        pages,
        solo,
        pool,
        reserve,
        solo_pos,
    }
}

/// Bytes per token `DecodeCache::new` allocates, counting layers without f16 loads in f32.
fn solo_tok(sh: &[LayerShape], f16: bool, mut ok: impl FnMut(&LayerShape) -> bool) -> u64 {
    let dt = |ready| {
        if f16 && ready {
            DType::FP16
        } else {
            DType::FP32
        }
    };
    sh.iter()
        .map(|s| s.kv_page_bytes(dt(ok(s))) / PAGE as u64)
        .sum()
}

type Opened = (Conversations, MemPlan, usize, usize);

#[expect(clippy::too_many_arguments, reason = "paged KV cache sizing inputs")]
fn open_cache(
    base: &Loaded,
    model: &Lfm2Model,
    free: u64,
    weights: u64,
    want: Option<u64>,
    ctx: usize,
    kv_dt: KvCacheDtype,
    shared: bool,
    assumed: bool,
) -> std::result::Result<Opened, String> {
    let (sh, f16) = (model.layer_shapes()?, kv_dt == KvCacheDtype::F16);
    let (eng, g) = (&base.engine, &base.ctx);
    let ok = |s: &LayerShape| eng.kv_cache_f16_ready(g, (s.heads, s.kv_heads, s.head_dim));
    let (copies, kv_tok) = (model.paged_split_copy_bytes(), solo_tok(&sh, f16, ok));
    let plan = plan_memory(free, weights, copies, want, kv_tok, ctx, shared, assumed);
    let (mr, mo) = step_row_limits(model, &sh, g);
    let lim = CacheLimits {
        bytes: plan.pages,
        context: ctx,
        chunk: PROMPT_CHUNK.min(mr).max(1),
        dtype: if f16 { DType::FP16 } else { DType::FP32 },
        max_states: None,
    };
    let (mb, hint) = (free / MIB, if assumed { "; pass --vram-mib" } else { "" });
    let cache = Conversations::new(model, eng, lim).map_err(|r| match r {
        r if assumed && r.contains("does not hold a page") => {
            format!("{r} (assumed {mb} MiB{hint})")
        }
        r => r,
    })?;
    let (got, need) = (cache.limits().context, ctx.min(MIN_CACHE_POSITIONS));
    if got < need {
        return Err(format!(
            "paged KV cache holds {got} positions (need {need}){hint}"
        ));
    }
    Ok((cache, plan, mr, mo))
}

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
    let ad = list_adapters().into_iter().find(|a| a.selected);
    let shared = ad.as_ref().is_some_and(plan::shares_system_memory);
    let (mut nv_free, vram_mib) = (None, args.qwen4.vram_mib);
    let ba = BudgetArgs {
        memory_mib: None,
        vram_mib,
    };
    let b = plan::budget(&ba, ad.as_ref(), plan::total_ram_mib(), || {
        let (t, f) = plan::nvidia_smi_memory_for(ad.as_ref().map(|a| a.name.as_str()))?;
        nv_free = f;
        Ok(t)
    });
    let (assumed, cap) = (b.source == BudgetSource::Assumed, b.mib * MIB);
    let free = if vram_mib.is_some() || assumed {
        cap
    } else if shared {
        let p = admission::probe(Some(cap));
        p.map_or(cap, |p| cap.min(weights.saturating_add(p.available_ram)))
    } else {
        nv_free.map_or(cap, |f| (weights + f * MIB).min(cap))
    };
    let (cfg, kv_dt) = (&base.config, args.kv_cache.dtype());
    let ctx = cfg.max_position_embeddings.unwrap_or(args.max_context);
    let want = args.cache_gb.map(|g| (g * 1e9) as u64);
    let opened = open_cache(
        base, model, free, weights, want, ctx, kv_dt, shared, assumed,
    );
    let (cache, plan, mr, mo) = match opened {
        Ok(v) => v,
        Err(reason) => return Ok(Some((listener, defaults, reason))),
    };
    base.ctx.pool.set_max_pooled_bytes(plan.pool);
    let paged_ctx = cache.limits().context;
    let stop = match template {
        Some(t) => Prompt::for_template(&base.tokenizer, cfg, t, Vec::new()).stop,
        None => Prompt::for_model_chat(&base.tokenizer, cfg, Vec::new()).stop,
    };
    let solo = SoloState {
        dtype: kv_dt,
        cache: None,
        planned_positions: plan.solo_pos,
        max_context: ctx,
    };
    let to = Duration::from_secs(args.request_timeout);
    let vocab = model.vocab_size().unwrap_or(cfg.vocab_size);
    let (desk, asks) = Desk::new(
        &base.tokenizer,
        template,
        ctx,
        vocab,
        MANY_QUEUE_DEPTH,
        &name,
    );
    let floor = Floor::new(base, model, cache, solo, stop, vocab, to, mr, mo);
    let addr = listener.local_addr()?;
    let (_, _, acc) = start_listener(listener, name, defaults, Some(desk))?;
    eprintln!("{}", plan.line(free, assumed));
    let mut note = String::new();
    if paged_ctx < ctx {
        note = format!(" (longer prompts up to {ctx} run alone; --cache-gb makes room for more)");
    }
    let gb = plan.pages as f64 / 1e9;
    eprintln!("cache:  up to {gb:.2} GB, batched conversations up to {paged_ctx} tokens{note}");
    eprintln!("listening on http://{addr}");
    floor.run(&asks)?;
    acc.join().map_err(|_| "the listener thread panicked")?;
    Ok(None)
}

fn step_row_limits(m: &dyn PagedModel, sh: &[LayerShape], ctx: &WgpuContext) -> (usize, usize) {
    let lim = ComputeEngine::storage_binding_limit(ctx)
        .min(ComputeEngine::storage_binding_limit(m.device()));
    let rows = |w: usize| {
        let c = |n| usize::try_from(n).unwrap_or(usize::MAX).max(1);
        lim.checked_div((w as u64).saturating_mul(4))
            .map_or(usize::MAX, c)
    };
    let mut mr = m.widest_row().map_or(usize::MAX, rows);
    for s in sh {
        mr = mr.min(rows(s.heads.saturating_mul(s.head_dim)));
    }
    (mr.max(1), m.logits_width().map_or(mr, rows).min(mr).max(1))
}

struct Place(Arc<AtomicUsize>);
impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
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
        cancel.store(true, Relaxed);
        log::debug!("client disconnected before receiving reply event");
    }
}

impl Asked {
    fn send(&self, event: Event) {
        send_ev(&self.events, &self.cancel, event);
    }

    fn begin(&mut self, timeout: Duration) -> Option<Instant> {
        self.place = None;
        self.deadline = self
            .deadline
            .or_else(|| Instant::now().checked_add(timeout));
        if !std::mem::replace(&mut self.started, true) {
            self.send(Event::Started);
        }
        self.deadline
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
    fn new(
        tok: &Tokenizer,
        template: Option<ChatTemplate>,
        context: usize,
        vocab: usize,
        depth: usize,
        name: &str,
    ) -> (Self, Receiver<Asked>) {
        let (queue, asks) = mpsc::sync_channel(depth);
        let desk = Self {
            queue,
            depth,
            waiting: Arc::default(),
            tokenizer: Arc::new(tok.clone()),
            template,
            context,
            vocab,
            ids: IdGenerator::new(name.to_owned()),
        };
        (desk, asks)
    }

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
            return Err(ApiError::invalid(format!(
                "prompt token {id} at index {i} is outside the model vocabulary of {v}"
            )));
        }
        let (n_prompt, had) = (ids.len(), self.waiting.fetch_add(1, Relaxed));
        let place = Some(Place(Arc::clone(&self.waiting)));
        if had >= self.depth {
            return Err(ApiError::new(503, BUSY));
        }
        let ((events, replies), cancel) = (mpsc::channel(), Arc::new(AtomicBool::new(false)));
        let asked = Asked {
            place,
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
        let out = write_reply(tr, &self.tokenizer, &replies, n_prompt, max_new);
        cancel.store(true, Relaxed);
        out
    }
}

fn write_reply(
    mut tr: ReplyTransport<'_>,
    tok: &Tokenizer,
    replies: &Receiver<Event>,
    n_prompt: usize,
    max_new: usize,
) -> io::Result<()> {
    let (mut gen, mut chars, empty) = (Vec::new(), ReplyChars::default(), Prompt::default());
    let (mut check, mut last_ka, mut io_err) = (CLIENT_CHECK_TOKENS, Instant::now(), false);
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
                chars.step(&text, &empty, &mut |d| io_err |= tr.push_text(d));
                if !io_err && tr.stopped() {
                    return tr.finish(false, n_prompt, gen.len(), max_new);
                }
                check = (check + CLIENT_CHECK_TOKENS - 1) % CLIENT_CHECK_TOKENS;
                if check == 0 && tr.client_gone() {
                    return tr.take_write_error();
                }
            }
            Ok(Event::End { timed_out }) => {
                if !tr.stopped() {
                    chars.finish(&mut |d| io_err |= tr.push_text(d));
                }
                return tr.finish(timed_out, n_prompt, gen.len(), max_new);
            }
            Ok(Event::Failed(err)) => return tr.fail_with(&err),
        }
        tr.take_write_error()?;
    }
}

struct SoloState {
    dtype: KvCacheDtype,
    cache: Option<DecodeCache>,
    planned_positions: usize,
    max_context: usize,
}

#[cfg(test)]
#[derive(Default)]
struct TestCounters {
    reserved_pages: AtomicUsize,
    paged_bytes: AtomicUsize,
    inject_fault: AtomicUsize,
    solo_released_bytes: AtomicUsize,
    solo_cache_kept: AtomicUsize,
    prefix_reused: AtomicUsize,
    handoffs: AtomicUsize,
}

#[cfg(test)]
struct TestHooks {
    delay: Duration,
    counters: Arc<TestCounters>,
}

struct Running {
    asked: Asked,
    sequence: Sequence,
    branch: Option<usize>,
    keep_at: Option<usize>,
    last_token: Option<u32>,
    in_step: bool,
}

struct Floor<'a> {
    base: &'a Loaded,
    model: &'a Lfm2Model,
    cache: Conversations,
    stop: Vec<u32>,
    vocab: usize,
    max_batch: usize,
    max_rows: usize,
    timeout: Duration,
    solo: SoloState,
    last_multi: Option<Instant>,
    #[cfg(test)]
    test: Option<TestHooks>,
}

#[cfg(test)]
fn inject_err(flag: bool) -> Result<()> {
    let waited = Duration::ZERO;
    if flag {
        return Err(ReadbackError::Stalled { waited }.into());
    }
    Ok(())
}

impl<'a> Floor<'a> {
    #[expect(clippy::too_many_arguments, reason = "scheduler construction")]
    fn new(
        base: &'a Loaded,
        model: &'a Lfm2Model,
        cache: Conversations,
        solo: SoloState,
        stop: Vec<u32>,
        vocab: usize,
        timeout: Duration,
        max_rows: usize,
        max_output_rows: usize,
    ) -> Self {
        Self {
            base,
            model,
            cache,
            stop,
            vocab,
            max_batch: MAX_BATCH.min(max_output_rows),
            max_rows,
            timeout,
            solo,
            last_multi: None,
            #[cfg(test)]
            test: None,
        }
    }

    #[cfg(test)]
    fn counters(&self) -> Option<&TestCounters> {
        self.test.as_ref().map(|t| t.counters.as_ref())
    }

    #[cfg(test)]
    fn take_fault(&self, code: usize) -> bool {
        let Some(c) = self.counters() else {
            return false;
        };
        c.inject_fault
            .compare_exchange(code, 0, Relaxed, Relaxed)
            .is_ok()
    }

    #[cfg(test)]
    fn test_delay(&self) -> Option<Duration> {
        self.test.as_ref().map(|t| t.delay).filter(|d| !d.is_zero())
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
            waiting.retain(|a| !a.cancel.load(Relaxed));
            let idle = self.last_multi.is_none_or(|t| t.elapsed().as_secs() >= 1);
            let has_solo = self.solo.cache.is_some() || self.solo.planned_positions > 0;
            let one = waiting.len() == 1 && idle && has_solo;
            let solo_turn =
                running.is_empty() && (waiting.front().is_some_and(|a| a.solo_only) || one);
            if let Some(mut asked) = solo_turn.then(|| waiting.pop_front()).flatten() {
                let need = asked.ids.len() + asked.max_new.saturating_sub(asked.emitted);
                asked.solo_only |= need > self.cache.limits().context;
                if let Some(handoff) = self.run_solo(asked, asks, &mut waiting)? {
                    waiting.push_front(handoff);
                    self.last_multi = Some(Instant::now());
                }
                continue;
            }
            if running.len() + waiting.len() > 1 {
                self.last_multi = Some(Instant::now());
                self.solo.cache = None;
            }
            self.admit(&mut waiting, &mut running)?;
            if running.is_empty() {
                continue;
            }
            match self.base.ctx.catch_errors(|| self.step(&mut running)) {
                Ok(Ok(tokens)) => self.settle(&mut running, &tokens),
                Ok(Err(e)) => self.give_up(&mut waiting, &mut running, &e.to_string())?,
                Err(e) => self.give_up(&mut waiting, &mut running, &e)?,
            }
        }
    }

    fn run_solo(
        &mut self,
        mut asked: Asked,
        asks: &Receiver<Asked>,
        waiting: &mut VecDeque<Asked>,
    ) -> Result<Option<Asked>> {
        let rem = asked.max_new.saturating_sub(asked.emitted);
        asked.place = None;
        if asked.cancel.load(Relaxed) {
            return Ok(None);
        }
        let (solo_only, need) = (asked.solo_only, asked.ids.len().saturating_add(rem));
        let cap = if solo_only {
            self.solo.max_context
        } else {
            self.solo.planned_positions
        };
        let max_cap = cap.min(self.solo.max_context);
        if !solo_only && need > max_cap {
            return Ok(Some(asked));
        }
        if solo_only {
            self.solo.cache = None;
            self.base.ctx.pool.clear();
            self.cache.release_pages();
            #[cfg(test)]
            if let Some(c) = self.counters() {
                c.solo_released_bytes
                    .store(self.cache.bytes() as usize, Relaxed);
            }
        }
        let (mut ids_out, mut timed_out, mut handoff) = (Vec::new(), false, false);
        #[cfg(test)]
        let (fail_solo, solo_delay) = (self.take_fault(2), self.test_delay());
        let (base, model, stop) = (self.base, self.model, &self.stop);
        let (timeout, solo) = (self.timeout, &mut self.solo);
        let out = base.ctx.catch_errors(|| -> Result<()> {
            #[cfg(test)]
            inject_err(fail_solo)?;
            if solo.cache.is_none() {
                let floor = usize::from(!solo_only) * MIN_CACHE_POSITIONS.min(max_cap);
                let mut dc = DecodeCache::new(base, model, need.max(floor), solo.dtype)
                    .ok_or("model does not support a single-conversation KV cache")?;
                dc.max_capacity = Some(max_cap);
                solo.cache = Some(dc);
            }
            let dl = asked.begin(timeout);
            let prompt = Prompt {
                ids: asked.ids.clone(),
                stop: stop.clone(),
                stop_text: Vec::new(),
                cancel: Some(Arc::clone(&asked.cancel)),
            };
            let (events, cancel) = (&asked.events, &asked.cancel);
            let mut hook = |tok: Option<u32>| {
                if let Some(id) = tok {
                    ids_out.push(id);
                    send_ev(events, cancel, Event::Token(id));
                    #[cfg(test)]
                    if let Some(d) = solo_delay {
                        std::thread::sleep(d);
                    }
                    timed_out = ids_out.len() < rem && dl.is_some_and(|at| Instant::now() >= at);
                    let stopped = cancel.load(Relaxed) || timed_out;
                    if stopped || ids_out.len() == rem {
                        return !stopped;
                    }
                }
                if !solo_only {
                    waiting.extend(asks.try_iter());
                    handoff = !waiting.is_empty();
                }
                !handoff
            };
            let chunk = (!solo_only).then_some(PROMPT_CHUNK);
            let (samp, c, ch) = (&mut asked.sampler, solo.cache.as_mut(), chunk);
            let fut = crate::generate_with(
                base,
                model,
                &prompt,
                rem,
                samp,
                c,
                0,
                ch,
                |_| {},
                Some(&mut hook),
            );
            pollster::block_on(fut)?;
            Ok(())
        });
        let msg = match out {
            Ok(Ok(())) if !handoff => {
                if solo_only {
                    self.solo.cache = None;
                    self.base.ctx.synchronize();
                    #[cfg(test)]
                    if let Some(c) = self.counters() {
                        c.solo_cache_kept
                            .store(usize::from(self.solo.cache.is_some()), Relaxed);
                    }
                }
                if !asked.cancel.load(Relaxed) {
                    asked.send(Event::End { timed_out });
                }
                return Ok(None);
            }
            Ok(Ok(())) => {
                self.solo.cache = None;
                #[cfg(test)]
                if let Some(c) = self.counters() {
                    c.handoffs.fetch_add(1, Relaxed);
                }
                asked.ids.extend_from_slice(&ids_out);
                asked.emitted += ids_out.len();
                return Ok(Some(asked));
            }
            Ok(Err(e)) => e.to_string(),
            Err(e) => e,
        };
        self.solo.cache = None;
        self.base.ctx.pool.clear();
        let dead = !self.device_alive();
        asked.send(Event::Failed(ApiError::new(500, msg.clone())));
        if dead {
            Err(msg.into())
        } else {
            Ok(None)
        }
    }

    fn device_alive(&self) -> bool {
        let ctx = &self.base.ctx;
        let p = || pollster::block_on(UnifiedTensor::from_u32(ctx, &[1], &[1]).to_vec(ctx));
        matches!(ctx.catch_errors(p), Ok(Ok(_)))
    }

    fn give_up(&mut self, w: &mut VecDeque<Asked>, r: &mut Vec<Running>, err: &str) -> Result<()> {
        self.base.ctx.pool.clear();
        if !self.device_alive() {
            return Err(err.into());
        }
        let all = r.iter().all(|x| !x.in_step);
        let failed = r.iter().filter(|x| x.in_step || all).count();
        let line = err.lines().next().unwrap_or_default();
        let told = format!("the model could not go on with this conversation: {line}");
        let (mut req, mut kept) = (Vec::new(), Vec::new());
        if failed > 1 {
            self.max_batch = (self.max_batch / 2).max(1);
            let mb = self.max_batch;
            log::warn!("step of {failed} failed ({err}); requeuing, max_batch={mb}");
        } else {
            log::error!("a step failed, and its conversation ends: {err}");
        }
        for mut x in r.drain(..) {
            if !x.in_step && !all {
                kept.push(x);
                continue;
            }
            self.cache.finish(std::mem::take(&mut x.sequence));
            if failed > 1 {
                req.push(x.asked);
            } else {
                x.asked
                    .send(Event::Failed(ApiError::new(500, told.clone())));
            }
        }
        *r = kept;
        req.into_iter().rev().for_each(|a| w.push_front(a));
        Ok(())
    }

    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) -> Result<()> {
        while let Some(front) = waiting
            .front()
            .filter(|a| running.len() < self.max_batch && !a.solo_only)
        {
            for r in running.iter_mut() {
                if r.last_token.is_some() || r.asked.cancel.load(Relaxed) {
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
            let total = asked.ids.len() + asked.max_new.saturating_sub(asked.emitted);
            #[cfg(test)]
            let res = if self.take_fault(3) {
                Err(Refused::Later)
            } else if self.take_fault(4) {
                let ctx = &self.base.ctx;
                let n = (ctx.device.limits().max_buffer_size / 4 + 1024) as usize;
                match ctx.catch_errors(|| drop(UnifiedTensor::empty(ctx, &[n]))) {
                    Ok(()) => Err(Refused::Later),
                    Err(e) => Err(Refused::Failed(e)),
                }
            } else {
                self.cache.begin(&self.base.engine, &asked.ids, total)
            };
            #[cfg(not(test))]
            let res = self.cache.begin(&self.base.engine, &asked.ids, total);
            let why = match res {
                Ok(b) => {
                    #[cfg(test)]
                    if let Some(c) = self.counters() {
                        c.prefix_reused.fetch_add(b.sequence.len(), Relaxed);
                    }
                    asked.begin(self.timeout);
                    running.push(Running {
                        asked,
                        sequence: b.sequence,
                        branch: b.branch,
                        keep_at: None,
                        last_token: None,
                        in_step: false,
                    });
                    continue;
                }
                Err(Refused::TooLong(_)) => {
                    asked.solo_only = true;
                    waiting.push_front(asked);
                    return Ok(());
                }
                Err(Refused::Later) => {
                    "the paged KV cache cannot admit this conversation right now; try again".into()
                }
                Err(Refused::Failed(err)) => {
                    self.base.ctx.pool.clear();
                    if !self.device_alive() {
                        return Err(err.into());
                    }
                    log::warn!("paged cache admit failed ({err}); clamping cap");
                    self.cache.clamp_caps();
                    let l = err.lines().next().unwrap_or(&err);
                    format!("paged KV cache admission failed: {l}")
                }
            };
            if running.is_empty() {
                asked.send(Event::Failed(ApiError::new(503, why)));
            } else {
                waiting.push_front(asked);
                return Ok(());
            }
        }
        Ok(())
    }

    fn share_out(&self, running: &[Running]) -> Vec<usize> {
        let is_rep = |r: &&Running| r.last_token.is_some() && !r.asked.cancel.load(Relaxed);
        let replies = running.iter().filter(is_rep).count();
        let budget = prefill_budget(replies, self.cache.limits().chunk, self.max_rows);
        let cap = |r: &Running| {
            if r.asked.cancel.load(Relaxed) {
                (false, 0)
            } else if r.last_token.is_some() {
                (true, 1)
            } else {
                let at = r.sequence.len();
                let rem = r.asked.ids.len().saturating_sub(at);
                let stop = [r.branch, r.keep_at]
                    .into_iter()
                    .flatten()
                    .filter(|&s| at < s)
                    .min();
                (false, stop.map_or(rem, |s| rem.min(s - at)))
            }
        };
        waterfall_shares(&running.iter().map(cap).collect::<Vec<_>>(), budget)
    }

    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, u32)>> {
        #[cfg(test)]
        if let Some(d) = self.test_delay() {
            std::thread::sleep(d);
        }
        running.iter_mut().for_each(|r| r.in_step = false);
        let d_ask = TopAsk {
            values: 1,
            temperature: 1.0,
        };
        let (mut runs, mut asks) = (Vec::new(), Vec::new());
        for (i, (r, share)) in running.iter().zip(self.share_out(running)).enumerate() {
            if share == 0 || r.asked.cancel.load(Relaxed) {
                continue;
            }
            let (ids, w) = match r.last_token {
                Some(last) => (vec![last], Wanted::Last),
                None => {
                    let at = r.sequence.len();
                    let w = if at + share == r.asked.ids.len() {
                        Wanted::Last
                    } else {
                        Wanted::None
                    };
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
        #[cfg(test)]
        inject_err(self.take_fault(1))?;
        let tops = match logits.as_ref() {
            Some(l) => {
                let raw = eng.top_logits(ctx, &l.data, &asks, None)?;
                TopRow::parse(&pollster::block_on(raw.to_vec(ctx))?)
            }
            None => Vec::new(),
        };
        let (mut tokens, mut row) = (Vec::with_capacity(asks.len()), 0usize);
        for (i, ids, wanted) in &runs {
            let r = &mut running[*i];
            self.cache.advance(&mut r.sequence, ids)?;
            if *wanted == Wanted::Last {
                let (s, top) = (&mut r.asked.sampler, tops.get(row).and_then(Option::as_ref));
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
                if r.last_token.is_none() {
                    self.cache.keep(&r.sequence);
                }
                r.last_token = Some(id);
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
                && (r.last_token.is_some() || r.asked.emitted > 0);
            if over || timed_out || r.asked.cancel.load(Relaxed) {
                if over || timed_out {
                    r.asked.send(Event::End { timed_out });
                    self.cache.keep(&r.sequence);
                }
                self.cache.finish(std::mem::take(&mut r.sequence));
                return false;
            }
            true
        });
        #[cfg(test)]
        if let Some(c) = self.counters() {
            c.reserved_pages
                .store(self.cache.book().reserved().iter().sum(), Relaxed);
            c.paged_bytes.store(self.cache.bytes() as usize, Relaxed);
        }
    }
}

fn prefill_budget(replies: usize, chunk: usize, max_rows: usize) -> usize {
    let cap = chunk.min(max_rows.saturating_sub(replies));
    if replies > 0 { BESIDE_REPLIES } else { cap }.min(cap)
}

/// Greedy waterfall prefill sharing in admission order; decoding rows take 1.
fn waterfall_shares(caps: &[(bool, usize)], mut left: usize) -> Vec<usize> {
    caps.iter()
        .map(|&(decoding, cap)| {
            if decoding {
                return cap;
            }
            let take = cap.min(left);
            left -= take;
            take
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::serve::{tests::defaults, tests::serve_args, MAX_CONNECTIONS, QUEUE_DEPTH};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::SocketAddr;
    use std::sync::atomic::Ordering::SeqCst;
    use std::thread;

    struct TestServer {
        addr: SocketAddr,
        context: usize,
        ctx: Arc<WgpuContext>,
        counters: Arc<TestCounters>,
    }

    fn bind() -> (TcpListener, SocketAddr) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap();
        (l, a)
    }

    fn json(b: &str) -> serde_json::Value {
        serde_json::from_str(b).unwrap()
    }

    fn tiny_model(tag: &str) -> (Loaded, Lfm2Model) {
        let dir = std::env::temp_dir().join(format!("ft-{tag}-{}", std::process::id()));
        let base = crate::tests::tiny_base_ctx(&dir, true, 512);
        let model = crate::build_with_adapter(&base, None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        (base, model)
    }

    fn start_srv(
        tag: &str,
        pages: usize,
        depth: usize,
        solo_pos: usize,
        to: u64,
        delay: u64,
    ) -> TestServer {
        let ((rtx, rrx), tag) = (mpsc::channel(), tag.to_owned());
        thread::spawn(move || {
            let (base, model) = tiny_model(&tag);
            let sh = model.layer_shapes().unwrap();
            let bytes = sh.iter().map(|s| s.kv_page_bytes(DType::FP32)).sum::<u64>() * pages as u64;
            let lim = CacheLimits {
                bytes,
                context: 512,
                chunk: 64,
                dtype: DType::FP32,
                max_states: None,
            };
            let cache = Conversations::new(&model, &base.engine, lim).unwrap();
            let mut ctx = cache.limits().context;
            if solo_pos > 0 {
                ctx = 512;
            }
            let (mr, mo) = step_row_limits(&model, &sh, &base.ctx);
            let solo = SoloState {
                dtype: KvCacheDtype::F32,
                cache: None,
                planned_positions: solo_pos,
                max_context: ctx,
            };
            let to_dur = Duration::from_millis(to);
            let vocab = model.vocab_size().unwrap_or(base.config.vocab_size);
            let (desk, rx) = Desk::new(&base.tokenizer, None, ctx, vocab, depth, "t");
            let mut floor = Floor::new(&base, &model, cache, solo, vec![], vocab, to_dur, mr, mo);
            let (counters, (l, addr)) = (Arc::new(TestCounters::default()), bind());
            floor.test = Some(TestHooks {
                delay: Duration::from_millis(delay),
                counters: Arc::clone(&counters),
            });
            let _acc = start_listener(l, "t".into(), defaults(), Some(desk)).unwrap();
            rtx.send(TestServer {
                addr,
                context: ctx,
                ctx: Arc::clone(&base.ctx),
                counters,
            })
            .unwrap();
            drop(floor.run(&rx));
        });
        rrx.recv().expect("test server failed to start")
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
        let s = json(b)["choices"][0]["message"]["content"]
            .as_str()
            .map(str::to_owned);
        s.unwrap()
    }

    fn read_sse(rd: &mut BufReader<TcpStream>, mut on_chunk: impl FnMut(&str)) -> String {
        let (mut got, mut line) = (String::new(), String::new());
        while rd.read_line(&mut line).unwrap() > 0 {
            if let Some(d) = line.strip_prefix("data: ").filter(|x| x.trim() != "[DONE]") {
                if let Some(c) = json(d)["choices"][0]["delta"]["content"].as_str() {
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
        let go = |p: String| {
            let b = Arc::clone(&bar);
            thread::spawn(move || {
                b.wait();
                exchange(addr, &p, n)
            })
        };
        let ts: Vec<_> = ps.into_iter().map(go).collect();
        ts.into_iter().map(|t| t.join().unwrap()).collect()
    }

    fn wait_head(rd: &mut BufReader<TcpStream>) -> String {
        let mut h = String::new();
        while !h.contains("\"role\":\"assistant\"") && rd.read_line(&mut h).unwrap() > 0 {}
        h
    }

    #[test]
    fn memory_plan_waterfall_prefill_and_fallback_limits() {
        let (g, m) = (1u64 << 30, MIB);
        let pm = |f, w, wt, sh, a| plan_memory(f, w, 576 * m, wt, 192 << 10, 8192, sh, a);
        for (f, sh) in [(8 * g, 0), (9830 * m, 1), (5000 * m, 1), (75 * g, 0)] {
            let p = pm(f, 3260 * m, None, sh != 0, false);
            assert!(p.total() <= f && p.pages > 0 && p.pool > 0 && p.reserve > 0);
            assert!(f != 75 * g || (p.solo_pos == 8192 && p.pages > 60 * g));
        }
        let pa = pm(4096 * m, 3264 * m, None, false, true);
        let ln = |a| pa.line(4096 * m, a);
        assert!(pa.total() <= 4096 * m && ln(true).contains("(assumed 4096 MiB)"));
        assert!(ln(false).contains("(free at start 4096 MiB)"));
        let z = pm(4096 * m, 4096 * m, None, false, true);
        assert_eq!((z.pages, z.solo, z.pool, z.reserve), (0, 0, 0, 0));
        let pw = pm(8 * g, 3260 * m, Some(1024 * m), false, false);
        assert!(pw.pages == 1024 * m && pw.total() <= 8 * g);
        assert!(pollster::block_on(super::super::run(serve_args(&["--cache-gb", "0"]))).is_err());
        assert_eq!(prefill_budget(0, PROMPT_CHUNK, 4096), PROMPT_CHUNK);
        assert_eq!(prefill_budget(4, PROMPT_CHUNK, 4096), BESIDE_REPLIES);
        assert_eq!(prefill_budget(4, PROMPT_CHUNK, 260), 256);
        let caps = [(true, 1), (false, 400), (false, 300), (false, 100)];
        assert_eq!(waterfall_shares(&caps, BESIDE_REPLIES), [1, 400, 112, 0]);
        assert_eq!(waterfall_shares(&caps[1..], PROMPT_CHUNK), [400, 300, 100]);
        assert_eq!((QUEUE_DEPTH, MAX_CONNECTIONS), (16, 64));
        let (l, addr) = bind();
        let (shared, jobs, _acc) = start_listener(l, "one".into(), defaults(), None).unwrap();
        let _jobs = jobs.expect("queue");
        let wait_act = |want: usize| {
            let (t, lim) = (Instant::now(), Duration::from_secs(3));
            while shared.active.load(SeqCst) != want && t.elapsed() < lim {
                thread::sleep(Duration::from_millis(5));
            }
        };
        let idle: Vec<_> = (0..64).map(|_| TcpStream::connect(addr).unwrap()).collect();
        wait_act(64);
        let (sc, bc) = exchange(addr, "over", 1);
        assert!(sc == 503 && bc.contains("too many open connections"));
        drop(idle);
        wait_act(0);
        let _q: Vec<_> = (0..16).map(|_| post(addr, "hi", 1, false)).collect();
        thread::sleep(Duration::from_millis(80));
        wait_act(0);
        let (sq, bq) = exchange(addr, "over", 1);
        assert!(sq == 503 && bq.contains("the server is busy"));
    }

    #[test]
    fn write_reply_metaspace_started_event_and_vocab_400() {
        let json_t = r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0,"<|im_start|>":1,"<|im_end|>":2,"\u2581a":3,"\u2581b":4,"\u2581c":5,"hi":10},"unk_token":"hi"},"pre_tokenizer":{"type":"WhitespaceSplit"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"},"added_tokens":[{"id":1,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":2,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#;
        let tok = Tokenizer::from_json_text(std::path::Path::new("t"), json_t, None).unwrap();
        let (l, addr) = bind();
        let (c, mut s) = (TcpStream::connect(addr).unwrap(), l.accept().unwrap().0);
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let ids: Vec<u32> = (0..72).map(|i| 3 + (i % 3) as u32).collect();
        let ((tx, rx), t1, n) = (mpsc::channel(), tok.clone(), ids.len());
        let (mut r1, mut r2) = (ChatRequest::default(), ChatRequest::default());
        (r1.max_tokens, r1.stream) = (n, true);
        let h = thread::spawn(move || {
            let id = IdGenerator::new("t".into()).next();
            let tr = ReplyTransport::open_deferred(&mut s, &r1, id);
            write_reply(tr, &t1, &rx, 2, n).unwrap();
        });
        tx.send(Event::Started).unwrap();
        let mut rd = BufReader::new(c);
        let head = wait_head(&mut rd);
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
        let p = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".into();
        (r2.prompt, r2.max_tokens) = (p, 4);
        let err = desk.enqueue(&r2).expect_err("vocab 400");
        assert!(err.status == 400 && err.message.contains("outside the model vocabulary"));
        assert!(qrx.try_recv().is_err());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn client_disconnect_frees_pages_and_timeout_starts_at_admission() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let disc = start_srv("disc", 1, 16, 0, 60_000, 25);
        let wait_res = |nz: bool| {
            let t = Instant::now();
            while (disc.counters.reserved_pages.load(Relaxed) > 0) != nz
                && t.elapsed() < Duration::from_secs(10)
            {
                thread::sleep(Duration::from_millis(5));
            }
            disc.counters.reserved_pages.load(Relaxed)
        };
        let mut rd = BufReader::new(post(disc.addr, "hello", 60, true));
        assert!(wait_head(&mut rd).contains("\"role\":\"assistant\"") && wait_res(true) > 0);
        drop(rd);
        assert_eq!(wait_res(false), 0);
        let tmo = start_srv("tmo", 1, 16, 0, 240, 25);
        assert_eq!(exchange(tmo.addr, "hi", 1).0, 200);
        let t0 = Instant::now();
        let mut a = BufReader::new(post(tmo.addr, "alpha", 60, true));
        let ah = wait_head(&mut a);
        let taddr = tmo.addr;
        let b = thread::spawn(move || exchange(taddr, "beta", 60));
        let mut ab = String::new();
        a.read_to_string(&mut ab).unwrap();
        let (sb, bb) = b.join().unwrap();
        let jb = json(&bb);
        assert!(t0.elapsed() >= Duration::from_millis(480) && ah.contains("200 OK"));
        assert!(ab.contains("\"finish_reason\":\"length\"") && ab.contains("\"content\":"));
        assert!(sb == 200 && jb["choices"][0]["finish_reason"] == "length");
        assert!(jb["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn full_cache_128_waiters_shared_prefix_and_handoff() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let q128 = start_srv("q128", 2, 256, 0, 60_000, 0);
        let (s, b) = exchange(q128.addr, &"a".repeat(q128.context + 10), 4);
        assert!(s == 400 && b.contains("context_length_exceeded"));
        let res = fan_out(q128.addr, (0..130).map(|i| format!("q{i}")).collect(), 4);
        assert!(res.iter().all(|(s, _)| *s == 200));
        let pref = start_srv("pref", 32, 32, 0, 60_000, 0);
        let hand = start_srv("hand", 4, 16, 512, 60_000, 15);
        let shared = "a".repeat(140);
        let ps: Vec<_> = (0..8).map(|i| format!("{shared} {i}")).collect();
        let out = fan_out(pref.addr, ps, 12);
        let want = content(&exchange(hand.addr, &format!("{shared} 3"), 12).1);
        let swapped = format!("{}{} 3", "z".repeat(PAGE), "a".repeat(140 - PAGE));
        assert!(out.iter().all(|(s, _)| *s == 200) && content(&out[3].1) == want);
        let reused = pref.counters.prefix_reused.load(Relaxed);
        assert!(reused >= PAGE && content(&exchange(hand.addr, &swapped, 12).1) != want);
        let solo_want = content(&exchange(hand.addr, "hello", 20).1);
        let (haddr, mut second) = (hand.addr, None);
        let got = read_sse(&mut BufReader::new(post(haddr, "hello", 20, true)), |c| {
            if second.is_none() && !c.is_empty() {
                second = Some(thread::spawn(move || exchange(haddr, "world", 6).0));
            }
        });
        assert!(
            got == solo_want
                && second.unwrap().join().unwrap() == 200
                && hand.counters.handoffs.load(Relaxed) > 0
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn readback_recovery_admit_503_pool_clear_and_memory_budget_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let rec = start_srv("rec", 2, 16, 0, 60_000, 0);
        let ex = |a, m| exchange(a, m, 2);
        assert_eq!(ex(rec.addr, "warm").0, 200);
        let cs = [(1, 500, "could"), (3, 503, "KV"), (4, 503, "admi")];
        for (code, st, sub) in cs {
            rec.counters.inject_fault.store(code, Relaxed);
            let (s, b) = ex(rec.addr, "try");
            assert!(s == st && b.contains(sub) && (code == 3 || rec.ctx.pool.pooled_bytes() == 0));
            assert_eq!(ex(rec.addr, "ok").0, 200);
        }
        let solo = start_srv("solo", 1, 16, 128, 60_000, 0);
        solo.counters.inject_fault.store(2, Relaxed);
        assert_eq!(
            (ex(solo.addr, "sfail").0, solo.ctx.pool.pooled_bytes()),
            (500, 0)
        );
        let batch = |a: &str, b: &str| {
            let r = fan_out(solo.addr, vec![a.into(), b.into()], 2);
            assert!(
                r.iter().all(|(s, _)| *s == 200) && solo.counters.paged_bytes.load(Relaxed) > 0
            );
        };
        batch("p1", "p2");
        solo.counters.solo_released_bytes.store(usize::MAX, Relaxed);
        solo.counters.solo_cache_kept.store(1, Relaxed);
        let (st, sb) = exchange(solo.addr, &"x".repeat(140), 4);
        assert!(st == 200 && json(&sb)["usage"]["prompt_tokens"].as_u64().unwrap() > PAGE as u64);
        let rel = solo.counters.solo_released_bytes.load(Relaxed);
        let kept = solo.counters.solo_cache_kept.load(Relaxed);
        assert_eq!((rel, kept), (0, 0));
        batch("p3", "p4");
        let (base, model) = tiny_model("mem");
        let a = serve_args(&["--cache-gb", "0.000001"]);
        assert!(
            try_run(&a, &base, &model, None, "t".into(), defaults(), bind().0)
                .unwrap()
                .is_some()
        );
        assert_eq!(base.ctx.pool.max_pooled_bytes(), 128 * MIB);
        let (w, f16) = (base.ctx.memory().live_bytes(), KvCacheDtype::F16);
        let oc = |f, dt| open_cache(&base, &model, f, w, None, 512, dt, false, true);
        assert!(oc(w, f16).err().unwrap().contains("--vram-mib"));
        let (_, plan, _, _) = oc(4096 * MIB, f16).unwrap();
        assert!(plan.total() <= 4096 * MIB);
        let (ls, eng, g) = (model.layer_shapes().unwrap(), &base.engine, &base.ctx);
        let s = |f, r| solo_tok(&ls, f, |_| r);
        assert_eq!([s(true, false), s(false, true)], [2 * s(true, true); 2]);
        let kv = &DecodeCache::new(&base, &model, 64, f16).unwrap().kv.layers;
        let act: u64 = kv.iter().map(|l| l.key.size_in_bytes() * 2).sum();
        let ok = |s: &LayerShape| eng.kv_cache_f16_ready(g, (s.heads, s.kv_heads, s.head_dim));
        let k = solo_tok(&ls, true, ok);
        assert!(act == 64 * k && (kv[0].key.dtype == DType::FP16) == ok(&ls[0]));
    }
}
