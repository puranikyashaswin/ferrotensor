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
const RLX: Ordering = Ordering::Relaxed;
const BUSY: &str = "the server is busy; try again";

/// `[weights, copies, pages, solo, pool, reserve]` bytes and `solo_pos` tokens.
#[derive(Clone, Copy)]
struct MemPlan([u64; 6], usize);

impl MemPlan {
    fn total(self) -> u64 {
        self.0.iter().sum()
    }

    fn line(self, free: u64, assumed: bool) -> String {
        let [w, c, p, s, po, r] = self.0.map(|b| b as f64 / MIB as f64);
        let (t, f) = (self.total() as f64 / MIB as f64, free as f64 / MIB as f64);
        let k = if assumed { "assumed" } else { "free at start" };
        format!("memory: weights {w:.0} MiB + split copies {c:.0} MiB + pages {p:.0} MiB + solo cache {s:.0} MiB + pool {po:.0} MiB + reserve {r:.0} MiB = {t:.0} MiB ({k} {f:.0} MiB)")
    }
}

/// Splits GPU memory across weights, split copies, KV pages, solo cache, pool, and reserve.
fn plan_memory(
    (free, weights, copies): (u64, u64, u64),
    want: Option<u64>,
    (kv_tok, ctx): (u64, usize),
    (shared, assumed): (bool, bool),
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
    MemPlan([weights, copies, pages, solo, pool, reserve], solo_pos)
}

/// Bytes per token `DecodeCache::new` allocates, counting layers without f16 loads in f32.
fn solo_tok(sh: &[LayerShape], f16: bool, mut ok: impl FnMut(&LayerShape) -> bool) -> u64 {
    let mut b = |s: &LayerShape| {
        s.kv_page_bytes([DType::FP32, DType::FP16][usize::from(f16 && ok(s))]) / PAGE as u64
    };
    sh.iter().map(&mut b).sum()
}

type Opened = (Conversations, MemPlan, usize, usize);
type CacheCfg = (u64, u64, Option<u64>, usize, KvCacheDtype, bool, bool);

fn open_cache(b: &Loaded, m: &Lfm2Model, c: CacheCfg) -> std::result::Result<Opened, String> {
    let (free, weights, want, ctx, kv_dt, shared, assumed) = c;
    let (sh, f16) = (m.layer_shapes()?, kv_dt == KvCacheDtype::F16);
    let (eng, g) = (&b.engine, &b.ctx);
    let ok = |s: &LayerShape| eng.kv_cache_f16_ready(g, (s.heads, s.kv_heads, s.head_dim));
    let mem = (free, weights, m.paged_split_copy_bytes());
    let plan = plan_memory(mem, want, (solo_tok(&sh, f16, ok), ctx), (shared, assumed));
    let (mr, mo) = step_row_limits(m, &sh, g);
    let lim = CacheLimits {
        bytes: plan.0[2],
        context: ctx,
        chunk: PROMPT_CHUNK.min(mr).max(1),
        dtype: [DType::FP32, DType::FP16][usize::from(f16)],
        max_states: None,
    };
    let (mb, t) = (free / MIB, if assumed { "; pass --vram-mib" } else { "" });
    let cache = Conversations::new(m, eng, lim).map_err(|r| match r {
        r if assumed && r.contains("does not hold a page") => format!("{r} (assumed {mb} MiB{t})"),
        r => r,
    })?;
    let (got, need) = (cache.limits().context, ctx.min(MIN_CACHE_POSITIONS));
    if got < need {
        let e = format!("paged KV cache holds {got} positions (need {need}){t}");
        return Err(e);
    }
    Ok((cache, plan, mr, mo))
}

/// Runs multi-conversation paged serving when `model` and GPU memory support it,
/// or returns `Some((listener, defaults, reason))` to fall back to one at a time.
pub(super) fn try_run(
    (args, base, model): (&ServeArgs, &Loaded, &Lfm2Model),
    (tpl, name, defaults, listener): (Option<ChatTemplate>, String, Defaults, TcpListener),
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
    let c = (free, weights, want, ctx, kv_dt, shared, assumed);
    let (cache, plan, mr, mo) = match open_cache(base, model, c) {
        Ok(v) => v,
        Err(reason) => return Ok(Some((listener, defaults, reason))),
    };
    base.ctx.pool.set_max_pooled_bytes(plan.0[4]);
    let paged_ctx = cache.limits().context;
    let stop = match tpl {
        Some(t) => Prompt::for_template(&base.tokenizer, cfg, t, Vec::new()).stop,
        None => Prompt::for_model_chat(&base.tokenizer, cfg, Vec::new()).stop,
    };
    let to = Duration::from_secs(args.request_timeout);
    let s = (base, model, cache, (kv_dt, None, plan.1, ctx));
    let m = (stop, tpl, ctx, MANY_QUEUE_DEPTH, name.as_str());
    let (floor, desk, asks) = Floor::new(s, m, (to, mr, mo));
    let addr = listener.local_addr()?;
    let (_, _, acc) = start_listener(listener, name, defaults, Some(desk))?;
    eprintln!("{}", plan.line(free, assumed));
    let mut note = String::new();
    if paged_ctx < ctx {
        note = format!(" (longer prompts up to {ctx} run alone; --cache-gb makes room for more)");
    }
    let gb = plan.0[2] as f64 / 1e9;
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
        self.0.fetch_sub(1, RLX);
    }
}

/// `((place, deadline), (started, solo_only), ids, (max_new, emitted), sampler, (events, cancel))`
struct Asked(
    (Option<Place>, Option<Instant>),
    (bool, bool),
    Vec<u32>,
    (usize, usize),
    Sampler,
    (Sender<Event>, Arc<AtomicBool>),
);

fn send_ev(out: &(Sender<Event>, Arc<AtomicBool>), event: Event) {
    if out.0.send(event).is_err() {
        out.1.store(true, RLX);
        log::debug!("client disconnected before receiving reply event");
    }
}

impl Asked {
    fn begin(&mut self, timeout: Duration) -> Option<Instant> {
        self.0 .0 = None;
        self.0 .1 = self.0 .1.or_else(|| Instant::now().checked_add(timeout));
        if !std::mem::replace(&mut self.1 .0, true) {
            send_ev(&self.5, Event::Started);
        }
        self.0 .1
    }
}

enum Event {
    Started,
    Token(u32),
    End { timed_out: bool },
    Failed(ApiError),
}

pub(super) struct Desk(
    (SyncSender<Asked>, usize, Arc<AtomicUsize>),
    (Arc<Tokenizer>, Option<ChatTemplate>, IdGenerator),
    (usize, usize), // (context, vocab)
);

type Enqueued = (Receiver<Event>, Arc<AtomicBool>, usize, usize);

impl Desk {
    fn enqueue(&self, req: &ChatRequest) -> std::result::Result<Enqueued, ApiError> {
        let ids = match self.1 .1 {
            Some(t) => self.1 .0.encode_templated(t, &req.prompt),
            None => self.1 .0.encode_released_prompt(&req.prompt),
        }
        .map_err(|e| ApiError::new(500, e))?;
        let max_new = fit_reply(self.2 .0, ids.len(), req.max_tokens)?;
        if ids.is_empty() {
            return Err(ApiError::invalid("the prompt encodes to no tokens"));
        }
        let v = self.2 .1;
        if let Some((i, &id)) = ids.iter().enumerate().find(|(_, &x)| x as usize >= v) {
            return Err(ApiError::invalid(format!(
                "prompt token {id} at index {i} is outside the model vocabulary of {v}"
            )));
        }
        let (n_prompt, had) = (ids.len(), self.0 .2.fetch_add(1, RLX));
        let place = Some(Place(Arc::clone(&self.0 .2)));
        if had >= self.0 .1 {
            return Err(ApiError::new(503, BUSY));
        }
        let ((events, replies), cancel) = (mpsc::channel(), Arc::new(AtomicBool::new(false)));
        let samp = Sampler::new(req.temperature, req.top_k, req.top_p, req.seed);
        let out = (events, Arc::clone(&cancel));
        let asked = Asked((place, None), (false, false), ids, (max_new, 0), samp, out);
        self.0 .0.try_send(asked).map_err(|r| match r {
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
        let tr = ReplyTransport::open_deferred(sock.stream_mut(), req, self.1 .2.next());
        let out = write_reply(tr, &self.1 .0, &replies, (n_prompt, max_new));
        cancel.store(true, RLX);
        out
    }
}

fn write_reply(
    mut tr: ReplyTransport<'_>,
    tok: &Tokenizer,
    replies: &Receiver<Event>,
    (n_prompt, max_new): (usize, usize),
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

type SoloState = (KvCacheDtype, Option<DecodeCache>, usize, usize);
#[cfg(test)]
type TestHooks = (Duration, Arc<[AtomicUsize; 7]>);

/// `(asked, sequence, [branch, keep_at], last_token, in_step)`
struct Running(Asked, Sequence, [Option<usize>; 2], Option<u32>, bool);

struct Floor<'a> {
    m: (&'a Loaded, &'a Lfm2Model),
    cache: Conversations,
    stop: Vec<u32>,
    cfg: (usize, usize, usize, Duration), // (vocab, max_batch, max_rows, timeout)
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
    fn new(
        (base, model, cache, solo): (&'a Loaded, &'a Lfm2Model, Conversations, SoloState),
        (stop, template, ctx, depth, name): (Vec<u32>, Option<ChatTemplate>, usize, usize, &str),
        (timeout, mr, mo): (Duration, usize, usize),
    ) -> (Self, Desk, Receiver<Asked>) {
        let vocab = model.vocab_size().unwrap_or(base.config.vocab_size);
        let (queue, asks) = mpsc::sync_channel(depth);
        let id = IdGenerator::new(name.to_owned());
        let tok = (Arc::new(base.tokenizer.clone()), template, id);
        let desk = Desk((queue, depth, Arc::default()), tok, (ctx, vocab));
        let f = Self {
            m: (base, model),
            cache,
            stop,
            cfg: (vocab, MAX_BATCH.min(mo), mr, timeout),
            solo,
            last_multi: None,
            #[cfg(test)]
            test: None,
        };
        (f, desk, asks)
    }

    #[cfg(test)]
    fn test_inj(&self, c: usize) -> bool {
        self.test
            .as_ref()
            .is_some_and(|t| t.1[2].compare_exchange(c, 0, RLX, RLX).is_ok())
    }

    #[cfg(test)]
    fn mark(&self, i: usize, v: usize) {
        if let Some(t) = &self.test {
            if i >= 5 {
                t.1[i].fetch_add(v, RLX);
                return;
            }
            t.1[i].store(v, RLX);
        }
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
            waiting.retain(|a| !a.5 .1.load(RLX));
            let idle = self.last_multi.is_none_or(|t| t.elapsed().as_secs() >= 1);
            let one = waiting.len() == 1 && idle && (self.solo.1.is_some() || self.solo.2 > 0);
            let solo_turn = running.is_empty() && (waiting.front().is_some_and(|a| a.1 .1) || one);
            if let Some(mut asked) = solo_turn.then(|| waiting.pop_front()).flatten() {
                let need = asked.2.len() + asked.3 .0.saturating_sub(asked.3 .1);
                asked.1 .1 |= need > self.cache.limits().context;
                if let Some(handoff) = self.run_solo(asked, (asks, &mut waiting))? {
                    waiting.push_front(handoff);
                    self.last_multi = Some(Instant::now());
                }
                continue;
            }
            if running.len() + waiting.len() > 1 {
                self.last_multi = Some(Instant::now());
                self.solo.1 = None;
            }
            self.admit(&mut waiting, &mut running)?;
            if running.is_empty() {
                continue;
            }
            match self.m.0.ctx.catch_errors(|| self.step(&mut running)) {
                Ok(Ok(tokens)) => self.settle(&mut running, &tokens),
                Ok(Err(e)) => self.give_up(&mut waiting, &mut running, &e.to_string())?,
                Err(e) => self.give_up(&mut waiting, &mut running, &e)?,
            }
        }
    }

    fn run_solo(
        &mut self,
        mut asked: Asked,
        (asks, waiting): (&Receiver<Asked>, &mut VecDeque<Asked>),
    ) -> Result<Option<Asked>> {
        let rem = asked.3 .0.saturating_sub(asked.3 .1);
        asked.0 .0 = None;
        if asked.5 .1.load(RLX) {
            return Ok(None);
        }
        let (solo_only, need) = (asked.1 .1, asked.2.len().saturating_add(rem));
        let max_cap = [self.solo.2, self.solo.3][usize::from(solo_only)].min(self.solo.3);
        if !solo_only && need > max_cap {
            return Ok(Some(asked));
        }
        if solo_only {
            self.solo.1 = None;
            self.m.0.ctx.pool.clear();
            self.cache.release_pages();
            #[cfg(test)]
            self.mark(3, self.cache.bytes() as usize);
        }
        let (mut ids_out, mut timed_out, mut handoff) = (Vec::new(), false, false);
        #[cfg(test)]
        let (fail_solo, solo_delay) = (self.test_inj(2), self.test.as_ref().map(|t| t.0));
        let (m, solo) = (self.m, &mut self.solo);
        let out = m.0.ctx.catch_errors(|| -> Result<()> {
            #[cfg(test)]
            inject_err(fail_solo)?;
            if solo.1.is_none() {
                let floor = usize::from(!solo_only) * MIN_CACHE_POSITIONS.min(max_cap);
                let mut dc = DecodeCache::new(m.0, m.1, need.max(floor), solo.0)
                    .ok_or("model does not support a single-conversation KV cache")?;
                dc.max_capacity = Some(max_cap);
                solo.1 = Some(dc);
            }
            let dl = asked.begin(self.cfg.3);
            let mut prompt = Prompt::default();
            prompt.ids.clone_from(&asked.2);
            prompt.stop.clone_from(&self.stop);
            prompt.cancel = Some(Arc::clone(&asked.5 .1));
            let out_ch = &asked.5;
            let mut hook = |tok: Option<u32>| {
                if let Some(id) = tok {
                    ids_out.push(id);
                    send_ev(out_ch, Event::Token(id));
                    #[cfg(test)]
                    if let Some(d) = solo_delay.filter(|d| !d.is_zero()) {
                        std::thread::sleep(d);
                    }
                    timed_out = ids_out.len() < rem && dl.is_some_and(|at| Instant::now() >= at);
                    let stop = out_ch.1.load(RLX) || timed_out;
                    if stop || ids_out.len() == rem {
                        return !stop;
                    }
                }
                if !solo_only {
                    waiting.extend(asks.try_iter());
                    handoff = !waiting.is_empty();
                }
                !handoff
            };
            let (args, st) = ((m.0, m.1, &prompt, rem), (&mut asked.4, solo.1.as_mut(), 0));
            let ch = (!solo_only).then_some(PROMPT_CHUNK);
            let f = crate::generate_tokens_with(args, st, ch, |_| {}, Some(&mut hook));
            pollster::block_on(f)?;
            Ok(())
        });
        let msg = match out {
            Ok(Ok(())) if !handoff => {
                if solo_only {
                    self.solo.1 = None;
                    self.m.0.ctx.synchronize();
                    #[cfg(test)]
                    self.mark(4, usize::from(self.solo.1.is_some()));
                }
                if !asked.5 .1.load(RLX) {
                    send_ev(&asked.5, Event::End { timed_out });
                }
                return Ok(None);
            }
            Ok(Ok(())) => {
                self.solo.1 = None;
                #[cfg(test)]
                self.mark(6, 1);
                asked.2.extend_from_slice(&ids_out);
                asked.3 .1 += ids_out.len();
                return Ok(Some(asked));
            }
            Ok(Err(e)) => e.to_string(),
            Err(e) => e,
        };
        self.solo.1 = None;
        self.m.0.ctx.pool.clear();
        let dead = !self.device_alive();
        send_ev(&asked.5, Event::Failed(ApiError::new(500, msg.clone())));
        if dead {
            Err(msg.into())
        } else {
            Ok(None)
        }
    }

    fn device_alive(&self) -> bool {
        let ctx = &self.m.0.ctx;
        let p = || pollster::block_on(UnifiedTensor::from_u32(ctx, &[1], &[1]).to_vec(ctx));
        matches!(ctx.catch_errors(p), Ok(Ok(_)))
    }

    fn give_up(&mut self, w: &mut VecDeque<Asked>, r: &mut Vec<Running>, err: &str) -> Result<()> {
        self.m.0.ctx.pool.clear();
        if !self.device_alive() {
            return Err(err.into());
        }
        let all = r.iter().all(|x| !x.4);
        let failed = r.iter().filter(|x| x.4 || all).count();
        let line = err.lines().next().unwrap_or_default();
        let told = format!("the model could not go on with this conversation: {line}");
        let (mut req, mut kept) = (Vec::new(), Vec::new());
        if failed > 1 {
            self.cfg.1 = (self.cfg.1 / 2).max(1);
            let b = self.cfg.1;
            log::warn!("step of {failed} failed ({err}); requeuing, max_batch={b}");
        } else {
            log::error!("a step failed, and its conversation ends: {err}");
        }
        for mut x in r.drain(..) {
            if !x.4 && !all {
                kept.push(x);
                continue;
            }
            self.cache.finish(std::mem::take(&mut x.1));
            if failed > 1 {
                req.push(x.0);
            } else {
                send_ev(&x.0 .5, Event::Failed(ApiError::new(500, told.clone())));
            }
        }
        *r = kept;
        req.into_iter().rev().for_each(|a| w.push_front(a));
        Ok(())
    }

    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) -> Result<()> {
        while let Some(f) = waiting
            .front()
            .filter(|a| running.len() < self.cfg.1 && !a.1 .1)
        {
            for r in running.iter_mut() {
                if r.3.is_some() || r.0 .5 .1.load(RLX) {
                    continue;
                }
                let a = &r.0 .2;
                let eq = a.iter().zip(&f.2).take_while(|(x, y)| x == y).count();
                let lcp = eq.min(f.2.len().saturating_sub(1));
                if lcp >= PAGE && r.1.len() < lcp {
                    r.2[1] = Some(r.2[1].map_or(lcp, |o| o.min(lcp)));
                    return Ok(());
                }
            }
            let Some(mut asked) = waiting.pop_front() else {
                return Ok(());
            };
            if asked.3 .1 > 0 && asked.0 .1.is_some_and(|at| Instant::now() >= at) {
                send_ev(&asked.5, Event::End { timed_out: true });
                continue;
            }
            let total = asked.2.len() + asked.3 .0.saturating_sub(asked.3 .1);
            #[cfg(test)]
            let (inj_l, inj_o) = (self.test_inj(3), self.test_inj(4));
            let res = self.m.0.ctx.catch_errors(|| {
                #[cfg(test)]
                if inj_l || inj_o {
                    if inj_o {
                        let ctx = &self.m.0.ctx;
                        let n = (ctx.device.limits().max_buffer_size / 4 + 1024) as usize;
                        drop(UnifiedTensor::empty(ctx, &[n]));
                    }
                    return Err(Refused::Later);
                }
                self.cache.begin(&self.m.0.engine, &asked.2, total)
            });
            let why = match res {
                Ok(Ok(b)) => {
                    #[cfg(test)]
                    self.mark(5, b.sequence.len());
                    asked.begin(self.cfg.3);
                    running.push(Running(asked, b.sequence, [b.branch, None], None, false));
                    continue;
                }
                Ok(Err(Refused::TooLong(_))) => {
                    asked.1 .1 = true;
                    waiting.push_front(asked);
                    return Ok(());
                }
                Ok(Err(Refused::Later)) => {
                    "the paged KV cache cannot admit this conversation right now; try again".into()
                }
                Err(err) => {
                    self.m.0.ctx.pool.clear();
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
                send_ev(&asked.5, Event::Failed(ApiError::new(503, why)));
            } else {
                waiting.push_front(asked);
                return Ok(());
            }
        }
        Ok(())
    }

    fn share_out(&self, running: &[Running]) -> Vec<usize> {
        let is_rep = |r: &&Running| r.3.is_some() && !r.0 .5 .1.load(RLX);
        let replies = running.iter().filter(is_rep).count();
        let ch = self.cache.limits().chunk;
        let c = ch.min(self.cfg.2.saturating_sub(replies));
        let budget = [c, BESIDE_REPLIES][usize::from(replies > 0)].min(c);
        let cap = |r: &Running| {
            if r.0 .5 .1.load(RLX) {
                (false, 0)
            } else if r.3.is_some() {
                (true, 1)
            } else {
                let (at, rem) = (r.1.len(), r.0 .2.len().saturating_sub(r.1.len()));
                let stop = r.2.into_iter().flatten().filter(|&s| at < s).min();
                (false, stop.map_or(rem, |s| rem.min(s - at)))
            }
        };
        fair_prefill_shares(&running.iter().map(cap).collect::<Vec<_>>(), budget)
    }

    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, u32)>> {
        #[cfg(test)]
        if let Some(d) = self.test.as_ref().map(|t| t.0).filter(|d| !d.is_zero()) {
            std::thread::sleep(d);
        }
        running.iter_mut().for_each(|r| r.4 = false);
        let d_ask = TopAsk {
            values: 1,
            temperature: 1.0,
        };
        let (mut runs, mut asks) = (Vec::new(), Vec::new());
        for (i, (r, share)) in running.iter().zip(self.share_out(running)).enumerate() {
            if share == 0 || r.0 .5 .1.load(RLX) {
                continue;
            }
            let (ids, w) = match r.3 {
                Some(last) => (vec![last], Wanted::Last),
                None => {
                    let at = r.1.len();
                    let w = [Wanted::None, Wanted::Last][usize::from(at + share == r.0 .2.len())];
                    (r.0 .2[at..at + share].to_vec(), w)
                }
            };
            if w == Wanted::Last {
                asks.push(r.0 .4.ask().unwrap_or(d_ask));
            }
            runs.push((i, ids, w));
        }
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let (mut parts, mut it) = (Vec::with_capacity(runs.len()), runs.iter().peekable());
        for (i, r) in running.iter_mut().enumerate() {
            if let Some((_, ids, logits)) = it.next_if(|(at, _, _)| *at == i) {
                r.4 = true;
                parts.push(Part {
                    sequence: &mut r.1,
                    ids,
                    logits: *logits,
                });
            }
        }
        let (ctx, eng) = (&self.m.0.ctx, &self.m.0.engine);
        let logits = self.cache.run(self.m.1, eng, &mut parts)?;
        drop(parts);
        #[cfg(test)]
        inject_err(self.test_inj(1))?;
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
            self.cache.advance(&mut r.1, ids)?;
            if *wanted == Wanted::Last {
                let (s, top) = (&mut r.0 .4, tops.get(row).and_then(Option::as_ref));
                let id = match s.ask().and(top).and_then(|t| s.sample_top(t, self.cfg.0)) {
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
            for mark in &mut r.2 {
                if mark.is_some_and(|at| r.1.len() >= at) {
                    self.cache.keep_branch(&r.1);
                    *mark = None;
                }
            }
            let mut over = false;
            if let Some(id) = picked {
                if r.3.is_none() {
                    self.cache.keep(&r.1);
                }
                r.3 = Some(id);
                if self.stop.contains(&id) {
                    over = true;
                } else {
                    send_ev(&r.0 .5, Event::Token(id));
                    r.0 .2.push(id);
                    r.0 .3 .1 += 1;
                    over = r.0 .3 .1 >= r.0 .3 .0;
                }
            }
            let timed_out =
                !over && r.0 .0 .1.is_some_and(|at| now >= at) && (r.3.is_some() || r.0 .3 .1 > 0);
            if over || timed_out || r.0 .5 .1.load(RLX) {
                if over || timed_out {
                    send_ev(&r.0 .5, Event::End { timed_out });
                    self.cache.keep(&r.1);
                }
                self.cache.finish(std::mem::take(&mut r.1));
                return false;
            }
            true
        });
        #[cfg(test)]
        self.mark(0, self.cache.book().reserved().iter().sum());
        #[cfg(test)]
        self.mark(1, self.cache.bytes() as usize);
    }
}

/// Equal-share water-filling over reading conversations, rolling unused tokens forward.
fn fair_prefill_shares(caps: &[(bool, usize)], mut budget: usize) -> Vec<usize> {
    let mut shares: Vec<_> = caps.iter().map(|&(d, c)| usize::from(d) * c).collect();
    let keep = |(i, &(d, c)): (usize, &(bool, usize))| (!d && c > 0).then_some(i);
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
    shares
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::serve::{tests::defaults, tests::serve_args, MAX_CONNECTIONS, QUEUE_DEPTH};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::SocketAddr;
    use std::thread;

    type Srv = (SocketAddr, usize, Arc<WgpuContext>, Arc<[AtomicUsize; 7]>);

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
        (pages, depth, solo_pos): (usize, usize, usize),
        (to, delay): (u64, u64),
    ) -> Srv {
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
            let ctx = [cache.limits().context, 512][usize::from(solo_pos > 0)];
            let (mr, mo) = step_row_limits(&model, &sh, &base.ctx);
            let solo = (KvCacheDtype::F32, None, solo_pos, ctx);
            let m = (vec![], None, ctx, depth, "t");
            let (to, delay) = (Duration::from_millis(to), Duration::from_millis(delay));
            let (mut floor, desk, rx) = Floor::new((&base, &model, cache, solo), m, (to, mr, mo));
            let (hooks, (l, addr)) = (Arc::<[AtomicUsize; 7]>::default(), bind());
            floor.test = Some((delay, Arc::clone(&hooks)));
            let _acc = start_listener(l, "t".into(), defaults(), Some(desk)).unwrap();
            rtx.send((addr, ctx, Arc::clone(&base.ctx), hooks)).unwrap();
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
            thread::spawn(move || (b.wait(), exchange(addr, &p, n)).1)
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
    fn memory_plan_fair_prefill_and_fallback_limits() {
        let (g, m) = (1u64 << 30, MIB);
        let pm = |f, w, wt, sh, a| plan_memory((f, w, 576 * m), wt, (192 << 10, 8192), (sh, a));
        for (f, sh) in [(8 * g, 0), (9830 * m, 1), (5000 * m, 1), (75 * g, 0)] {
            let p = pm(f, 3260 * m, None, sh != 0, false);
            assert!(p.total() <= f && p.0[2] > 0 && p.0[4] > 0 && p.0[5] > 0);
            assert!(f != 75 * g || (p.1 == 8192 && p.0[2] > 60 * g));
        }
        let pa = pm(4096 * m, 3264 * m, None, false, true);
        let ln = |a| pa.line(4096 * m, a);
        assert!(pa.total() <= 4096 * m && ln(true).contains("(assumed 4096 MiB)"));
        assert!(ln(false).contains("(free at start 4096 MiB)"));
        assert_eq!(&pm(4096 * m, 4096 * m, None, false, true).0[2..], &[0; 4]);
        let pw = pm(8 * g, 3260 * m, Some(1024 * m), false, false);
        assert!(pw.0[2] == 1024 * m && pw.total() <= 8 * g);
        assert!(pollster::block_on(super::super::run(serve_args(&["--cache-gb", "0"]))).is_err());
        for chunk in [PROMPT_CHUNK, 256] {
            let mut rem = [20_000usize, 100, 100, 100, 100];
            for _ in 0..3 {
                let caps: Vec<_> = rem.iter().map(|&r| (r == 0, r.max(1))).collect();
                let b = [chunk, BESIDE_REPLIES][usize::from(caps.iter().any(|c| c.0))].min(chunk);
                for (r, take) in rem.iter_mut().zip(fair_prefill_shares(&caps, b)) {
                    *r = r.saturating_sub(take);
                }
            }
            assert!(rem[1..].iter().all(|&r| r == 0) && rem[0] < 20_000);
        }
        assert_eq!((QUEUE_DEPTH, MAX_CONNECTIONS), (16, 64));
        let (l, addr) = bind();
        let (shared, jobs, _acc) = start_listener(l, "one".into(), defaults(), None).unwrap();
        let _jobs = jobs.expect("queue");
        let wait_act = |want: usize| {
            let (t, lim) = (Instant::now(), Duration::from_secs(3));
            while shared.active.load(Ordering::SeqCst) != want && t.elapsed() < lim {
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
            write_reply(tr, &t1, &rx, (2, n)).unwrap();
        });
        tx.send(Event::Started).unwrap();
        let mut rd = BufReader::new(c);
        let head = wait_head(&mut rd);
        ids.iter().for_each(|&i| tx.send(Event::Token(i)).unwrap());
        tx.send(Event::End { timed_out: false }).unwrap();
        let got = read_sse(&mut rd, |_| {});
        h.join().unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK") && got == tok.decode(&ids).unwrap());
        let (q, qrx) = mpsc::sync_channel(1);
        let id = IdGenerator::new("o".into());
        let t = (Arc::new(tok), Some(ChatTemplate::ChatMl), id);
        let desk = Desk((q, 1, Arc::default()), t, (64, 6));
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
        let (daddr, _, _, dm) = start_srv("disc", (1, 16, 0), (60_000, 25));
        let wait_res = |nz: bool| {
            let t = Instant::now();
            while (dm[0].load(RLX) > 0) != nz && t.elapsed() < Duration::from_secs(10) {
                thread::sleep(Duration::from_millis(5));
            }
            dm[0].load(RLX)
        };
        let mut rd = BufReader::new(post(daddr, "hello", 60, true));
        assert!(wait_head(&mut rd).contains("\"role\":\"assistant\"") && wait_res(true) > 0);
        drop(rd);
        assert_eq!(wait_res(false), 0);
        let (taddr, _, _, _) = start_srv("tmo", (1, 16, 0), (240, 25));
        assert_eq!(exchange(taddr, "hi", 1).0, 200);
        let t0 = Instant::now();
        let mut a = BufReader::new(post(taddr, "alpha", 60, true));
        let ah = wait_head(&mut a);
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
        let (addr, ctx, _, _) = start_srv("q128", (2, 256, 0), (60_000, 0));
        let (s, b) = exchange(addr, &"a".repeat(ctx + 10), 4);
        assert!(s == 400 && b.contains("context_length_exceeded"));
        let res = fan_out(addr, (0..130).map(|i| format!("q{i}")).collect(), 4);
        assert!(res.iter().all(|(s, _)| *s == 200));
        let (paddr, _, _, pm) = start_srv("pref", (32, 32, 0), (60_000, 0));
        let (haddr, _, _, hm) = start_srv("hand", (4, 16, 512), (60_000, 15));
        let shared = "a".repeat(140);
        let ps: Vec<_> = (0..8).map(|i| format!("{shared} {i}")).collect();
        let out = fan_out(paddr, ps, 12);
        let want = content(&exchange(haddr, &format!("{shared} 3"), 12).1);
        let swapped = format!("{}{} 3", "z".repeat(PAGE), "a".repeat(140 - PAGE));
        assert!(out.iter().all(|(s, _)| *s == 200) && content(&out[3].1) == want);
        assert!(pm[5].load(RLX) >= PAGE && content(&exchange(haddr, &swapped, 12).1) != want);
        let solo_want = content(&exchange(haddr, "hello", 20).1);
        let mut second = None;
        let got = read_sse(&mut BufReader::new(post(haddr, "hello", 20, true)), |c| {
            if second.is_none() && !c.is_empty() {
                second = Some(thread::spawn(move || exchange(haddr, "world", 6).0));
            }
        });
        assert!(got == solo_want && second.unwrap().join().unwrap() == 200 && hm[6].load(RLX) > 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn readback_recovery_admit_503_pool_clear_and_memory_budget_on_gpu() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let (addr, _, ctx, h) = start_srv("rec", (2, 16, 0), (60_000, 0));
        let ex = |a, m| exchange(a, m, 2);
        assert_eq!(ex(addr, "warm").0, 200);
        let cs = [(1, 500, "could"), (3, 503, "KV"), (4, 503, "admi")];
        for (code, st, sub) in cs {
            h[2].store(code, RLX);
            let (s, b) = ex(addr, "try");
            assert!(s == st && b.contains(sub) && (code == 3 || ctx.pool.pooled_bytes() == 0));
            assert_eq!(ex(addr, "ok").0, 200);
        }
        let (saddr, _, sctx, sh) = start_srv("solo", (1, 16, 128), (60_000, 0));
        sh[2].store(2, RLX);
        assert_eq!((ex(saddr, "sfail").0, sctx.pool.pooled_bytes()), (500, 0));
        let batch = |a: &str, b: &str| {
            let r = fan_out(saddr, vec![a.into(), b.into()], 2);
            assert!(r.iter().all(|(s, _)| *s == 200) && sh[1].load(RLX) > 0);
        };
        batch("p1", "p2");
        sh[3].store(usize::MAX, RLX);
        sh[4].store(1, RLX);
        let (st, sb) = exchange(saddr, &"x".repeat(140), 4);
        assert!(st == 200 && json(&sb)["usage"]["prompt_tokens"].as_u64().unwrap() > PAGE as u64);
        assert_eq!((sh[3].load(RLX), sh[4].load(RLX)), (0, 0));
        batch("p3", "p4");
        let (base, model) = tiny_model("mem");
        let a = serve_args(&["--cache-gb", "0.000001"]);
        let p = (None, "t".into(), defaults(), bind().0);
        assert!(try_run((&a, &base, &model), p).unwrap().is_some());
        assert_eq!(base.ctx.pool.max_pooled_bytes(), 128 * MIB);
        let (w, f16) = (base.ctx.memory().live_bytes(), KvCacheDtype::F16);
        let oc = |f, dt| open_cache(&base, &model, (f, w, None, 512, dt, false, true));
        assert!(oc(w, f16).err().unwrap().contains("--vram-mib"));
        assert!(oc(4096 * MIB, f16).unwrap().1.total() <= 4096 * MIB);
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
