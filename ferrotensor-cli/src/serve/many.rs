//! Concurrent multi-conversation serving over the paged KV cache.

use super::qwen4::CallTags;
use super::{
    fit_reply, send_api_error, start_listener, ApiError, ChatRequest, Defaults, IdGenerator,
    JobSocket, ReplyTransport, ServeArgs, CLIENT_CHECK_TOKENS, MIN_CACHE_POSITIONS,
};
use crate::plan::{self, BudgetArgs, BudgetSource};
use crate::{generate_with, reply_text::ReplyChars, DecodeCache, Loaded, Prompt, Result};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    adapters::list_adapters, ComputeEngine, DType, GpuFault, TopAsk, TopRow, UnifiedTensor,
    WgpuContext, PAGE,
};
use ferrotensor_graph::paged::{
    Begin, CacheLimits, Conversations, LayerShape, PagedModel, Part, Refused, Sequence, Wanted,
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
/// [`Served::beside_replies`] of most models: whole tiles of 64 and 128.
pub(super) const BESIDE_REPLIES: usize = 512;
const MAX_BATCH: usize = 128;
/// Good steps after a refusal before the server tries for more again; every further refusal
/// doubles them up to `LONGEST_WAIT`, so that memory another program took is asked for rarely.
const FIRST_WAIT: usize = 64;
const LONGEST_WAIT: usize = 4096;
const MIB: u64 = 1024 * 1024;
/// Pieces of a lone prompt that the single cache takes in itself. Reading faster on the pages pays
/// for the slower words of a reply of 500 tokens from 3,574 missing tokens on with Qwen3-8B on an
/// L40S, and from about 4,000 where the single cache need not grow for them; from 3,069 on an H100
/// NVL and, with 4-bit weights, from 3,066 on an A10G. Measured before the pages had attention on
/// cooperative matrices, which makes them pay earlier.
const SINGLE_PIECES: usize = 4;
/// More than a driver was seen to add to the size of a buffer (16 bytes).
const ADDED_BY_DRIVER: u64 = 64 << 10;
/// The fewest new tokens of a prompt that make it worth a step of its own to keep a state in
/// front of the opening of the reply.
const WORTH_KEEPING: usize = 2 * PAGE;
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
    solo_pos_without_pages: usize,
    /// Whether the model has a single cache at all.
    has_single: bool,
}

impl MemPlan {
    fn total(self) -> u64 {
        self.weights + self.copies + self.pages + self.solo + self.pool + self.reserve
    }

    fn line(self, free: u64, assumed: bool) -> String {
        let m = |b: u64| b as f64 / MIB as f64;
        let (w, c, p) = (m(self.weights), m(self.copies), m(self.pages));
        let (po, r) = (m(self.pool), m(self.reserve));
        let solo = if self.has_single {
            format!(" + solo cache {:.0} MiB", m(self.solo))
        } else {
            String::new()
        };
        let (t, f) = (m(self.total()), m(free));
        let k = if assumed { "assumed" } else { "free at start" };
        format!("memory: weights {w:.0} MiB + split copies {c:.0} MiB + pages {p:.0} MiB{solo} + pool {po:.0} MiB + reserve {r:.0} MiB = {t:.0} MiB ({k} {f:.0} MiB)")
    }
    fn notes(self, want: Option<u64>, pctx: usize, ctx: usize, assumed: bool) -> Vec<String> {
        let gb = self.pages as f64 / 1e9;
        let flag = if assumed { "--vram-mib" } else { "--cache-gb" };
        let hint = if assumed { "; pass --vram-mib" } else { "" };
        let mut out = Vec::new();
        if let Some(w) = want.filter(|&w| self.pages < w) {
            let a = w as f64 / 1e9;
            out.push(format!(
                "note:   --cache-gb {a:.2} was cut to {gb:.2} GB to fit the memory budget{hint}"
            ));
        }
        let mut m = format!("cache:  up to {gb:.2} GB, batched conversations up to {pctx} tokens");
        if pctx < ctx && self.has_single {
            m += &format!(" (longer prompts up to {ctx} run alone; {flag} makes room for more)");
        }
        out.push(m);
        out
    }

    /// What makes room for longer conversations when the pages have to hold them. An option that
    /// holds the memory down comes first, `--vram-mib` also where its size is a guess.
    fn more_room(self, want: Option<u64>, vram_mib: bool, q4: bool) -> &'static str {
        match want {
            Some(bytes) if bytes <= self.pages => "a larger --cache-gb makes room for more",
            _ if vram_mib => "a larger --vram-mib makes room for more",
            _ if !q4 => "--q4-weights makes room for more",
            _ => "a GPU with more free memory has room for more",
        }
    }
}

/// Bytes the allocator takes for a cache of `n` positions, of so many bytes in each layer. As many
/// whole buffers of a size as fit share a `block`, or the half that memory the host can see gets.
fn solo_held(layers: &[u64], block: u64, n: usize) -> u64 {
    let of = |block: u64| {
        let alike = layers.chunk_by(|a, b| a == b).filter(|_| n > 0);
        let held = alike.map(|alike| {
            let (one, buffers) = (alike[0] / 2 * n as u64, 2 * alike.len() as u64);
            match block / (one + ADDED_BY_DRIVER) {
                0 => buffers * one.max(block),
                fit => buffers.div_ceil(fit) * block,
            }
        });
        held.sum::<u64>()
    };
    of(block).max(of(block / 2))
}

/// Splits GPU memory across weights, split copies, KV pages, solo cache, pool, and reserve. The
/// solo cache holds at most `ctx` positions, 0 for a model without one.
#[expect(clippy::too_many_arguments, reason = "memory budget inputs")]
fn plan_memory(
    free: u64,
    weights: u64,
    copies: u64,
    want: Option<u64>,
    held: &dyn Fn(usize) -> u64,
    ctx: usize,
    shared: bool,
    assumed: bool,
) -> MemPlan {
    let max_solo = held(ctx);
    let sizes = || (0..ctx).step_by(PAGE).chain([ctx]);
    let fits = |bytes| sizes().take_while(|&n| held(n) <= bytes).last();
    let rem = free.saturating_sub(weights + copies);
    let reserve = (768 * MIB).min(rem / 4);
    let usable = rem - reserve;
    let max_pool = if shared || assumed { 1024 } else { 3072 } * MIB;
    let pool = (usable / 5).clamp((256 * MIB).min(usable / 3), max_pool);
    let kv = usable - pool;
    let p_cap = want.map_or_else(|| kv - (kv / 3).min(max_solo), |w| w.min(kv));
    let s_cap = (kv - p_cap).min(max_solo);
    let solo_pos = fits(s_cap).unwrap_or(0);
    let solo = held(solo_pos);
    let pages = p_cap + u64::from(want.is_none()) * (s_cap - solo);
    MemPlan {
        weights,
        copies,
        pages,
        solo,
        pool,
        reserve,
        solo_pos,
        solo_pos_without_pages: fits(pages + solo).unwrap_or(0),
        has_single: ctx > 0,
    }
}

/// The memory of the GPU that the server plans with.
pub(super) struct Room {
    /// Bytes for the weights, those on the device included, and for what comes beside them.
    free: u64,
    /// Whether nothing could say how much the GPU has.
    assumed: bool,
    /// Whether it is the memory of the host.
    shared: bool,
}

impl Room {
    pub(super) fn of(ctx: &WgpuContext, vram_mib: Option<u64>) -> Self {
        let weights = ctx.memory().live_bytes();
        let ad = list_adapters().into_iter().find(|a| a.selected);
        let shared = ad.as_ref().is_some_and(plan::shares_system_memory);
        let mut nv_free = None;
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
        Self {
            free,
            assumed,
            shared,
        }
    }

    /// Why a model whose weights take so many bytes does not go to the pages, where it has another
    /// way and `cache_gb` gigabytes were asked for: they do not fit beside a cache of at least
    /// `least` bytes, or nobody asked on a machine whose own memory they would take.
    pub(super) fn lacks(&self, weights: u64, least: u64, cache_gb: Option<f64>) -> Option<String> {
        if self.shared && cache_gb.is_none() {
            return Some(
                "this GPU takes its memory from the machine, and a pool of experts gives some back when it runs short; --cache-gb serves many clients at once"
                    .to_owned(),
            );
        }
        let (want, alone) = (cache_gb.map(gigabytes), |_| 0);
        let (shared, assumed) = (self.shared, self.assumed);
        let plan = plan_memory(self.free, weights, 0, want, &alone, 0, shared, assumed);
        let gb = |bytes: u64| bytes as f64 / 1e9;
        if want.is_some_and(|want| want < least) {
            return Some(format!("the smallest cache takes {:.2} GB", gb(least)));
        }
        let free = if assumed {
            "GB are assumed to be there; pass --vram-mib"
        } else {
            "GB are free"
        };
        (plan.pages < least).then(|| {
            format!(
                "all weights take {:.1} GB on the GPU and the smallest cache {:.2} GB, with room for the steps beside them, and {:.1} {free}",
                gb(weights),
                gb(least),
                gb(self.free)
            )
        })
    }
}

/// The bytes of `--cache-gb`.
fn gigabytes(gb: f64) -> u64 {
    (gb * 1e9) as u64
}

/// Bytes per token `DecodeCache::new` allocates, counting layers without f16 loads in f32.
fn solo_tok(sh: &[LayerShape], f16: bool, mut ok: impl FnMut(&LayerShape) -> bool) -> u64 {
    let dt = |half| if half { DType::FP16 } else { DType::FP32 };
    let f = |s: &LayerShape| s.kv_page_bytes(dt(f16 && ok(s))) / PAGE as u64;
    sh.iter().map(f).sum()
}

/// What the server needs of a loaded model, whatever its family.
pub(super) struct Served<'a> {
    pub(super) ctx: &'a Arc<WgpuContext>,
    pub(super) engine: &'a ComputeEngine,
    pub(super) tokenizer: &'a Tokenizer,
    /// A built-in template; `None` for the one that the tokenizer holds.
    pub(super) template: Option<ChatTemplate>,
    /// The tags of a tool call, where the tokenizer drops them.
    pub(super) tags: Option<CallTags>,
    pub(super) model: &'a dyn PagedModel,
    /// The model for the single cache of a client that is alone. Without one that client runs on
    /// the pages like all others.
    pub(super) single: Option<(&'a Loaded, &'a Lfm2Model)>,
    pub(super) vocab: usize,
    /// The longest conversation the model takes.
    pub(super) context: usize,
    /// The tokens that end a reply.
    pub(super) stop: Vec<u32>,
    /// Whether weights are stored in 4 bits already.
    pub(super) q4: bool,
    /// The tokens at the end of a prompt that the next turn does not repeat there. A model whose
    /// state cannot go back keeps one in front of them; 0 for none.
    pub(super) opening: usize,
    /// Rows of a step that reads prompts beside replies, theirs included. The writers wait for
    /// the whole step.
    pub(super) beside_replies: usize,
}

impl<'a> Served<'a> {
    /// A model that also has the single cache.
    fn with_single(
        base: &'a Loaded,
        model: &'a Lfm2Model,
        template: Option<ChatTemplate>,
        max_context: usize,
    ) -> Self {
        let (tokenizer, config) = (&base.tokenizer, &base.config);
        let prompt = match template {
            Some(t) => Prompt::for_template(tokenizer, config, t, Vec::new()),
            None => Prompt::for_model_chat(tokenizer, config, Vec::new()),
        };
        Self {
            ctx: &base.ctx,
            engine: &base.engine,
            tokenizer,
            template,
            tags: None,
            model,
            single: Some((base, model)),
            vocab: model.vocab_size().unwrap_or(config.vocab_size),
            context: config.max_position_embeddings.unwrap_or(max_context),
            stop: prompt.stop,
            q4: base.q4.is_some(),
            opening: 0,
            beside_replies: BESIDE_REPLIES,
        }
    }
}

type Opened = (Conversations, MemPlan, usize, usize);

fn open_cache(
    served: &Served<'_>,
    room: &Room,
    weights: u64,
    want: Option<u64>,
    ctx: usize,
    kv_dt: KvCacheDtype,
) -> std::result::Result<Opened, String> {
    let (model, eng, g) = (served.model, served.engine, served.ctx);
    let (free, assumed) = (room.free, room.assumed);
    let (sh, f16) = (model.layer_shapes()?, kv_dt == KvCacheDtype::F16);
    let ok = |s: &LayerShape| eng.kv_cache_f16_ready(g, (s.heads, s.kv_heads, s.head_dim));
    let mut layers: Vec<u64> = sh.chunks(1).map(|s| solo_tok(s, f16, ok)).collect();
    layers.sort_unstable();
    let (copies, longest_single) = match served.single {
        Some((_, model)) => (model.paged_split_copy_bytes(), ctx),
        None => (0, 0),
    };
    let block = g.largest_block();
    let held = |n| solo_held(&layers, block, n);
    let plan = plan_memory(
        free,
        weights,
        copies,
        want,
        &held,
        longest_single,
        room.shared,
        assumed,
    );
    let (mr, mo) = step_row_limits(model, &sh, g);
    let lim = CacheLimits {
        bytes: plan.pages,
        context: ctx,
        chunk: PROMPT_CHUNK.min(mr).max(1),
        dtype: if f16 { DType::FP16 } else { DType::FP32 },
        max_states: None,
    };
    let (mb, hint) = (free / MIB, if assumed { "; pass --vram-mib" } else { "" });
    let cache = Conversations::new(model, eng, lim).map_err(|r| match assumed {
        true if r.contains("does not hold a page") => format!("{r} (assumed {mb} MiB{hint})"),
        _ => r,
    })?;
    let (got, need) = (cache.limits().context, ctx.min(MIN_CACHE_POSITIONS));
    if got < need {
        let hint = match served.single {
            Some(_) => hint.to_owned(),
            None => format!("; {}", plan.more_room(want, assumed, served.q4)),
        };
        let e = format!("paged KV cache holds {got} positions (need {need}){hint}");
        return Err(e);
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
    name: &str,
    defaults: Defaults,
    listener: TcpListener,
) -> Result<Option<(TcpListener, Defaults, String)>> {
    let served = Served::with_single(base, model, template, args.max_context);
    run(args, &served, name, defaults, listener)
}

/// [`try_run`] for a model of any family.
pub(super) fn run(
    args: &ServeArgs,
    base: &Served<'_>,
    name: &str,
    defaults: Defaults,
    listener: TcpListener,
) -> Result<Option<(TcpListener, Defaults, String)>> {
    let (weights, vram_mib) = (base.ctx.memory().live_bytes(), args.qwen4.vram_mib);
    let room = Room::of(base.ctx, vram_mib);
    let (free, assumed) = (room.free, room.assumed);
    let (ctx, kv_dt) = (base.context, args.kv_cache.dtype());
    let want = args.cache_gb.map(gigabytes);
    let r = open_cache(base, &room, weights, want, ctx, kv_dt);
    let (cache, plan, mr, mo) = match r {
        Ok(v) => v,
        Err(reason) => return Ok(Some((listener, defaults, reason))),
    };
    base.ctx.pool.set_max_pooled_bytes(plan.pool);
    let paged_ctx = cache.limits().context;
    // A longer conversation runs on the single cache, where the model has one.
    let (limit, more_room) = match base.single {
        Some(_) => (ctx, None),
        None => {
            let given = assumed || vram_mib.is_some();
            let how = plan.more_room(want, given, base.q4);
            (paged_ctx, (paged_ctx < ctx).then_some(how))
        }
    };
    let solo = SoloState::new(kv_dt, plan.solo_pos, plan.solo_pos_without_pages, ctx);
    let (tok, to) = (base.tokenizer, Duration::from_secs(args.request_timeout));
    let (depth, vocab) = (MANY_QUEUE_DEPTH, base.vocab);
    let (mut desk, asks) = Desk::new(tok, base.template, limit, vocab, depth, name);
    (desk.model_context, desk.more_room) = (ctx, more_room);
    desk.tags = base.tags;
    let mut floor = Floor::new(base, cache, solo, to, mr, mo);
    let addr = listener.local_addr()?;
    let (_, _, acc) = start_listener(listener, name.to_owned(), defaults, Some(desk))?;
    eprintln!("{}", plan.line(free, assumed));
    plan.notes(want, paged_ctx, ctx, assumed)
        .iter()
        .for_each(|l| eprintln!("{l}"));
    if let Some(how) = more_room {
        eprintln!("note:   longer conversations are refused; {how}");
    }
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
    tags: Option<CallTags>,
    context: usize,
    /// The longest conversation that the model itself takes; no option helps beyond it.
    model_context: usize,
    /// What helps a client whose conversation is too long for `context` alone.
    more_room: Option<&'static str>,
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
            tags: None,
            context,
            model_context: context,
            more_room: None,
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
        let beyond = ids.len() >= self.model_context;
        let limit = if beyond {
            self.model_context
        } else {
            self.context
        };
        let fit = fit_reply(limit, ids.len(), req.max_tokens);
        let max_new = fit.map_err(|mut too_long| {
            if let Some(how) = self.more_room.filter(|_| !beyond) {
                too_long.message += &format!("; {how}");
            }
            too_long
        })?;
        if ids.is_empty() {
            return Err(ApiError::invalid("the prompt encodes to no tokens"));
        }
        let v = self.vocab;
        if let Some((i, &id)) = ids.iter().enumerate().find(|(_, &x)| x as usize >= v) {
            let m =
                format!("prompt token {id} at index {i} is outside the model vocabulary of {v}");
            return Err(ApiError::invalid(m));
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
        let out = write_reply(
            tr,
            (&self.tokenizer, self.tags),
            &replies,
            n_prompt,
            max_new,
        );
        cancel.store(true, Relaxed);
        out
    }
}

fn write_reply(
    mut tr: ReplyTransport<'_>,
    (tok, tags): (&Tokenizer, Option<CallTags>),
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
                let text = tags.map_or_else(|| tok.decode(&gen), |tags| tags.decode(tok, &gen));
                let text = match text {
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
    positions_without_pages: usize,
    max_context: usize,
    oversized: bool,
}

impl SoloState {
    fn new(dtype: KvCacheDtype, planned: usize, most: usize, max_context: usize) -> Self {
        Self {
            dtype,
            cache: None,
            planned_positions: planned,
            positions_without_pages: most,
            max_context,
            oversized: false,
        }
    }
}

#[cfg(test)]
#[derive(Default)]
struct TestCounters {
    delay_ms: AtomicUsize,
    reserved_pages: AtomicUsize,
    paged_bytes: AtomicUsize,
    inject_fault: AtomicUsize,
    solo_released_bytes: AtomicUsize,
    solo_capacity: AtomicUsize,
    solo_cached_tokens: AtomicUsize,
    solo_tokens: AtomicUsize,
    prefix_reused: AtomicUsize,
    handoffs: AtomicUsize,
    /// As on a card whose cooperative attention lacks the model's heads.
    slow: AtomicBool,
}

/// Counts the good steps since a refusal lowered the batch or the pages.
#[derive(Default)]
struct GrowBack {
    good_steps: usize,
    /// Good steps until the next try; 0 while nothing has been refused.
    wait: usize,
    /// Nothing went well since the last refusal, so another one belongs to it.
    refused: bool,
}

impl GrowBack {
    fn refused(&mut self) {
        if !std::mem::replace(&mut self.refused, true) {
            self.good_steps = 0;
            self.wait = (2 * self.wait).clamp(FIRST_WAIT, LONGEST_WAIT);
        }
    }

    /// Counts good steps and says whether the wait is over with them.
    fn is_due(&mut self, steps: usize) -> bool {
        self.refused = false;
        self.good_steps += steps;
        let due = self.good_steps >= self.wait;
        if due {
            self.good_steps = 0;
        }
        due
    }
}

/// The next token of `running[at]`, and its sampler as it stands after the draw.
struct Pick {
    at: usize,
    token: u32,
    sampler: Sampler,
}

/// What a step ran: the tokens it fed to conversations, by their place in `running`, and the
/// tokens it picked.
struct Stepped {
    fed: Vec<(usize, Vec<u32>)>,
    picks: Vec<Pick>,
}

struct Running {
    asked: Asked,
    sequence: Sequence,
    branch: Option<usize>,
    keep_at: Option<usize>,
    /// Where the opening of the reply begins, for a state that the next turn can go on from.
    opening_at: Option<usize>,
    last_token: Option<u32>,
    in_step: bool,
}

/// Sees the conversations and the rows of each step after it ran, and can fail it.
#[cfg(test)]
type Refuse = Box<dyn FnMut(usize, usize) -> Option<GpuFault>>;

struct Floor<'a> {
    base: &'a Served<'a>,
    model: &'a dyn PagedModel,
    cache: Conversations,
    stop: Vec<u32>,
    vocab: usize,
    /// The most conversations that run at once, at most `planned_batch`.
    max_batch: usize,
    planned_batch: usize,
    /// The most that ran in a good step since a refusal lowered `max_batch`.
    good_batch: usize,
    grow_back: GrowBack,
    max_rows: usize,
    timeout: Duration,
    solo: SoloState,
    last_multi: Option<Instant>,
    #[cfg(test)]
    test: Option<Arc<TestCounters>>,
    #[cfg(test)]
    refuse: Option<Refuse>,
}

impl<'a> Floor<'a> {
    fn new(
        base: &'a Served<'a>,
        cache: Conversations,
        solo: SoloState,
        timeout: Duration,
        max_rows: usize,
        max_output_rows: usize,
    ) -> Self {
        let planned_batch = MAX_BATCH.min(max_output_rows);
        Self {
            base,
            model: base.model,
            cache,
            stop: base.stop.clone(),
            vocab: base.vocab,
            max_batch: planned_batch,
            planned_batch,
            good_batch: planned_batch,
            grow_back: GrowBack::default(),
            max_rows,
            timeout,
            solo,
            last_multi: None,
            #[cfg(test)]
            test: None,
            #[cfg(test)]
            refuse: None,
        }
    }

    fn drop_solo(&mut self) {
        self.solo.cache = None;
        if std::mem::take(&mut self.solo.oversized) {
            self.base.ctx.synchronize();
        }
    }

    #[cfg(test)]
    fn mark<T>(&self, f: impl FnOnce(&TestCounters) -> T) {
        if let Some(c) = self.test.as_deref() {
            f(c);
        }
    }

    #[cfg(test)]
    fn delay_ms(&self) -> u64 {
        self.test.as_deref().map_or(0, |c| c.delay_ms.load(Relaxed)) as u64
    }

    #[cfg(test)]
    fn take_fault(&self, code: usize) -> bool {
        let c = |t: &TestCounters| t.inject_fault.compare_exchange(code, 0, Relaxed, Relaxed);
        self.test.as_deref().is_some_and(|t| c(t).is_ok())
    }

    #[cfg(test)]
    fn begin_or_inject(&mut self, ids: &[u32], n: usize) -> std::result::Result<Begin, Refused> {
        if self.take_fault(3) {
            return Err(Refused::Later);
        }
        let pages_lost = self.take_fault(5);
        if pages_lost || self.take_fault(4) {
            let err = "admit".into();
            return Err(Refused::Failed { err, pages_lost });
        }
        let begun = self.cache.begin(self.base.engine, ids, n);
        if self.take_fault(7) {
            self.cache.clamp_caps();
        }
        begun
    }

    fn begin(&mut self, ids: &[u32], total: usize) -> std::result::Result<Begin, Refused> {
        let had_planned_caps = self.cache.has_planned_caps();
        #[cfg(test)]
        let begun = self.begin_or_inject(ids, total);
        #[cfg(not(test))]
        let begun = self.cache.begin(self.base.engine, ids, total);
        if had_planned_caps && !self.cache.has_planned_caps() {
            self.grow_back.refused();
        }
        begun
    }

    fn run(&mut self, asks: &Receiver<Asked>) -> Result<()> {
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
            let pctx = self.cache.limits().context;
            let single = self.base.single;
            if let Some(f) = waiting.front_mut().filter(|_| single.is_some()) {
                f.solo_only |= f.ids.len() + f.max_new.saturating_sub(f.emitted) > pctx;
            }
            let idle = self.last_multi.is_none_or(|t| t.elapsed().as_secs() >= 1);
            let has_solo = self.solo.cache.is_some() || self.solo.planned_positions > 0;
            let front_solo = waiting.front().is_some_and(|a| a.solo_only);
            let alone = running.is_empty() && waiting.len() == 1 && idle && has_solo;
            let solo_turn = (running.is_empty() && front_solo)
                || (alone && waiting.front().is_some_and(|a| self.runs_on_single(&a.ids)));
            let single = single.filter(|_| solo_turn);
            if let Some((single, asked)) = single.and_then(|s| Some((s, waiting.pop_front()?))) {
                if let Some(handoff) = self.run_solo(single, asked, asks, &mut waiting)? {
                    waiting.push_front(handoff);
                    self.last_multi = Some(Instant::now());
                }
                continue;
            }
            if running.len() + waiting.len() > 1 {
                self.last_multi = Some(Instant::now());
            }
            if self.solo.oversized || running.len() + waiting.len() > 1 {
                self.drop_solo();
            }
            self.admit(&mut waiting, &mut running)?;
            if running.is_empty() {
                continue;
            }
            let mut stepped = self.step(&mut running);
            if let Err(fault) = &stepped {
                if self.put_back_newest(&mut waiting, &mut running, fault) {
                    stepped = self.step(&mut running);
                }
            }
            match stepped {
                Ok(tokens) => {
                    let ran = running.iter().filter(|r| r.in_step).count();
                    self.good_batch = self.good_batch.max(ran.min(self.max_batch));
                    self.count_good_steps(1);
                    self.settle(&mut running, &tokens);
                }
                Err(fault) => self.give_up(&mut waiting, &mut running, &fault.message)?,
            }
        }
    }

    /// Whether the prompt of a client that is alone runs on the single cache. Where attention runs
    /// on 16x16 cooperative matrices, but not for the model's heads, the pages take a long
    /// prompt in faster. What they would read again of it counts against that.
    fn runs_on_single(&self, prompt: &[u32]) -> bool {
        let lacks = |s: &LayerShape| self.base.engine.lacks_coop_attention(s.head_dim);
        let slow = self.model.layer_shapes().is_ok_and(|s| s.iter().any(lacks));
        #[cfg(test)]
        let slow = slow || self.test.as_deref().is_some_and(|c| c.slow.load(Relaxed));
        let here = prompt.len() - self.solo.cache.as_ref().map_or(0, |c| c.holds(prompt));
        let pages_lack = prompt.len() - self.cache.book().kept_tokens(prompt);
        let border = SINGLE_PIECES * self.cache.limits().chunk;
        !slow || here <= border || 2 * here <= border + pages_lack
    }

    fn run_solo(
        &mut self,
        (base, model): (&Loaded, &Lfm2Model),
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
        // Past the plan the cache takes what this turn needs and does not double.
        let most = self.solo.positions_without_pages.max(need);
        let planned = self.solo.planned_positions;
        let over = solo_only && need > planned;
        let cap = if over { most } else { planned };
        let max_cap = self.solo.max_context.min(cap);
        if !solo_only && need > max_cap {
            return Ok(Some(asked));
        }
        if over {
            if self.cache.bytes() > 0 {
                self.base.ctx.pool.clear();
                self.cache.release_pages();
            }
            self.solo.oversized = true;
            if let Some(dc) = self.solo.cache.as_mut() {
                dc.max_capacity = Some(max_cap);
            }
        }
        #[cfg(test)]
        if solo_only {
            let b = self.cache.bytes() as usize;
            self.mark(|c| c.solo_released_bytes.store(b, Relaxed));
        }
        let (mut ids_out, mut timed_out, mut handoff) = (Vec::new(), false, false);
        #[cfg(test)]
        let (fail_solo, solo_ms) = (self.take_fault(2), self.delay_ms());
        #[cfg(test)]
        let fail_after_two = self.take_fault(6);
        let stop = &self.stop;
        let (timeout, solo) = (self.timeout, &mut self.solo);
        let (mut errors, mut fault) = (base.ctx.watch_errors(), None);
        let mut reply = || -> Result<usize> {
            #[cfg(test)]
            if fail_solo {
                return Err("injected solo fault".into());
            }
            if solo.cache.is_none() {
                let floor = usize::from(!solo_only) * MIN_CACHE_POSITIONS.min(max_cap);
                let mut dc = DecodeCache::new(base, model, need.max(floor), solo.dtype)
                    .ok_or("model does not support a single-conversation KV cache")?;
                dc.max_capacity = Some(max_cap);
                solo.cache = Some(dc);
            }
            let (dl, mut prompt) = (asked.begin(timeout), Prompt::default());
            (prompt.ids, prompt.stop) = (asked.ids.clone(), stop.clone());
            prompt.cancel = Some(Arc::clone(&asked.cancel));
            let (events, cancel) = (&asked.events, &asked.cancel);
            let mut hook = |tok: Option<u32>| {
                // A token of a step that failed must not go out.
                if let Err(e) = errors.read() {
                    fault = Some(e);
                    return false;
                }
                if let Some(id) = tok {
                    ids_out.push(id);
                    send_ev(events, cancel, Event::Token(id));
                    #[cfg(test)]
                    if fail_after_two && ids_out.len() == 2 {
                        let too_large = base.ctx.device.limits().max_buffer_size as usize / 4;
                        drop(UnifiedTensor::empty(&base.ctx, &[too_large + 1024]));
                    }
                    #[cfg(test)]
                    if solo_ms > 0 {
                        std::thread::sleep(Duration::from_millis(solo_ms));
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
            let ch = (!solo_only).then_some(PROMPT_CHUNK);
            let (sampler, kv) = (&mut asked.sampler, solo.cache.as_mut());
            let h: crate::StepHook<'_> = Some(&mut hook);
            let fut = generate_with(base, model, &prompt, rem, sampler, kv, 0, ch, |_| {}, h);
            Ok(pollster::block_on(fut)?.cached_tokens)
        };
        let out = reply();
        let read = fault.map_or_else(|| errors.finish(), Err);
        #[cfg(test)]
        self.mark(|c| c.solo_tokens.store(ids_out.len(), Relaxed));
        let done = read.map(|()| out);
        if matches!(done, Ok(Ok(_))) {
            // Requests that the pages in hand are too few for run only here.
            self.count_good_steps(ids_out.len());
        }
        let msg = match done {
            Ok(Ok(cached)) if !handoff => {
                #[cfg(test)]
                self.mark(|c| {
                    c.solo_cached_tokens.store(cached, Relaxed);
                    let capacity = self.solo.cache.as_ref().map_or(0, |kv| kv.capacity);
                    c.solo_capacity.store(capacity, Relaxed);
                });
                let _ = cached;
                if !asked.cancel.load(Relaxed) {
                    asked.send(Event::End { timed_out });
                }
                return Ok(None);
            }
            Ok(Ok(_)) => {
                self.drop_solo();
                #[cfg(test)]
                self.mark(|c| c.handoffs.fetch_add(1, Relaxed));
                asked.ids.extend_from_slice(&ids_out);
                asked.emitted += ids_out.len();
                return Ok(Some(asked));
            }
            Ok(Err(e)) => e.to_string(),
            Err(fault) => fault.message,
        };
        self.solo.cache = None;
        self.solo.oversized = false;
        self.base.ctx.pool.clear();
        let dead = !device_alive(self.base.ctx);
        asked.send(Event::Failed(ApiError::new(500, msg.clone())));
        if dead {
            return Err(msg.into());
        }
        Ok(None)
    }

    /// After a step that was refused memory right after the batch was raised, puts the
    /// conversations above the last good batch back into the queue. Returns whether it did: the
    /// others can repeat the step then, because its tokens were not counted in.
    fn put_back_newest(
        &mut self,
        waiting: &mut VecDeque<Asked>,
        running: &mut Vec<Running>,
        fault: &GpuFault,
    ) -> bool {
        let raised = self.max_batch > self.good_batch && running.len() > self.good_batch;
        if !raised || !fault.memory_refused {
            return false;
        }
        self.base.ctx.pool.clear();
        if !device_alive(self.base.ctx) {
            return false;
        }
        let (kept, ran) = (self.good_batch, running.len());
        log::warn!("no memory for a step of {ran} ({fault}); going on with {kept}");
        for newest in running.drain(kept..).rev() {
            self.cache.finish(newest.sequence);
            waiting.push_front(newest.asked);
        }
        self.max_batch = kept;
        self.grow_back.refused();
        true
    }

    /// Raises the batch and the pages again when enough steps went well since the last refusal.
    fn count_good_steps(&mut self, steps: usize) {
        if !self.grow_back.is_due(steps) {
            return;
        }
        if self.max_batch == self.planned_batch && self.cache.has_planned_caps() {
            self.grow_back.wait = 0;
        } else {
            self.max_batch = (2 * self.max_batch).min(self.planned_batch);
            self.cache.restore_caps();
        }
    }

    fn give_up(&mut self, w: &mut VecDeque<Asked>, r: &mut Vec<Running>, err: &str) -> Result<()> {
        self.base.ctx.pool.clear();
        if !device_alive(self.base.ctx) {
            return Err(err.into());
        }
        let all = r.iter().all(|x| !x.in_step);
        let failed = r.iter().filter(|x| x.in_step || all).count();
        let line = err.lines().next().unwrap_or_default();
        let told = format!("the model could not go on with this conversation: {line}");
        let (mut req, mut kept) = (Vec::new(), Vec::new());
        if failed > 1 {
            self.max_batch = self.max_batch.min(failed / 2).max(1);
            self.good_batch = self.max_batch;
            self.grow_back.refused();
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
        let has_single = self.base.single.is_some();
        while let Some(front) = waiting
            .front()
            .filter(|a| running.len() < self.max_batch && !a.solo_only)
        {
            let max = front.ids.len().saturating_sub(1);
            for r in running.iter_mut() {
                if r.last_token.is_some() || r.asked.cancel.load(Relaxed) {
                    continue;
                }
                let pairs = r.asked.ids.iter().zip(&front.ids);
                let lcp = pairs.take_while(|(a, b)| a == b).count().min(max);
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
            let why = match self.begin(&asked.ids, total) {
                Ok(b) => {
                    #[cfg(test)]
                    self.mark(|c| c.prefix_reused.fetch_add(b.sequence.len(), Relaxed));
                    let (tokens, kept) = (asked.ids.len(), b.sequence.len());
                    asked.begin(self.timeout);
                    let opening = Some(self.base.opening).filter(|&n| n > 0 && asked.emitted == 0);
                    let opening_at = opening
                        .and_then(|n| tokens.checked_sub(n))
                        .filter(|&at| at >= kept + WORTH_KEEPING);
                    running.push(Running {
                        asked,
                        sequence: b.sequence,
                        branch: b.branch,
                        keep_at: None,
                        opening_at,
                        last_token: None,
                        in_step: false,
                    });
                    continue;
                }
                Err(Refused::TooLong(_)) if has_single || !running.is_empty() => {
                    asked.solo_only = has_single;
                    waiting.push_front(asked);
                    return Ok(());
                }
                // A refusal has lowered what the pages may take, and with nobody running there
                // are no good steps to lift that again.
                Err(Refused::TooLong(_)) if !self.cache.has_planned_caps() => {
                    self.cache.restore_caps();
                    waiting.push_front(asked);
                    continue;
                }
                Err(Refused::TooLong(_) | Refused::Later) => {
                    "the paged KV cache cannot admit this conversation right now; try again".into()
                }
                Err(Refused::Failed { err, pages_lost }) => {
                    self.base.ctx.pool.clear();
                    if !device_alive(self.base.ctx) {
                        return Err(err.into());
                    }
                    let l = err.lines().next().unwrap_or(&err);
                    if pages_lost {
                        let m = format!("the model could not go on with this conversation: {l}");
                        for mut r in running.drain(..) {
                            r.asked.send(Event::Failed(ApiError::new(500, m.clone())));
                            self.cache.finish(std::mem::take(&mut r.sequence));
                        }
                        self.cache.release_pages();
                    } else if running.is_empty() && has_single {
                        // No memory for its pages: it runs alone, as one that is too long.
                        asked.solo_only = true;
                        waiting.push_front(asked);
                        return Ok(());
                    }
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
        let (chunk, beside) = (self.cache.limits().chunk, self.base.beside_replies);
        let budget = prefill_budget(replies, chunk, beside, self.max_rows);
        let cap = |r: &Running| {
            if r.asked.cancel.load(Relaxed) {
                (false, 0)
            } else if r.last_token.is_some() {
                (true, 1)
            } else {
                let at = r.sequence.len();
                let rem = r.asked.ids.len().saturating_sub(at);
                let stop = [r.branch, r.keep_at, r.opening_at].into_iter().flatten();
                let stop = stop.filter(|&s| at < s).min();
                (false, stop.map_or(rem, |s| rem.min(s - at)))
            }
        };
        waterfall_shares(&running.iter().map(cap).collect::<Vec<_>>(), budget)
    }

    /// Runs the next tokens of `running` and returns the token each of them picked. A step that
    /// fails leaves the conversations as they were, so it can run again.
    fn step(
        &mut self,
        running: &mut [Running],
    ) -> std::result::Result<Vec<(usize, u32)>, GpuFault> {
        let base = self.base;
        let failed = |e: String| GpuFault {
            message: e,
            memory_refused: false,
        };
        let ran = base.ctx.catch_faults(|| self.run_step(running))?;
        let stepped = ran.map_err(|e| failed(e.to_string()))?;
        #[cfg(test)]
        if let Some(refuse) = self.refuse.as_mut() {
            let rows = stepped.fed.iter().map(|(_, ids)| ids.len()).sum();
            if let Some(fault) = refuse(stepped.fed.len(), rows) {
                return Err(fault);
            }
        }
        for (at, ids) in &stepped.fed {
            let sequence = &mut running[*at].sequence;
            self.cache.advance(sequence, ids).map_err(failed)?;
        }
        let take = |pick: Pick| {
            running[pick.at].asked.sampler = pick.sampler;
            (pick.at, pick.token)
        };
        Ok(stepped.picks.into_iter().map(take).collect())
    }

    /// The part of [`step`](Self::step) whose errors are read before anything is counted in.
    fn run_step(&mut self, running: &mut [Running]) -> Result<Stepped> {
        #[cfg(test)]
        if self.delay_ms() > 0 {
            std::thread::sleep(Duration::from_millis(self.delay_ms()));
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
                    let last = at + share == r.asked.ids.len();
                    let w = if last { Wanted::Last } else { Wanted::None };
                    (r.asked.ids[at..at + share].to_vec(), w)
                }
            };
            if w == Wanted::Last {
                asks.push(r.asked.sampler.ask().unwrap_or(d_ask));
            }
            runs.push((i, ids, w));
        }
        if runs.is_empty() {
            return Ok(Stepped {
                fed: Vec::new(),
                picks: Vec::new(),
            });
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
        let (ctx, eng) = (self.base.ctx, self.base.engine);
        let logits = self.cache.run(self.model, eng, &mut parts)?;
        drop(parts);
        #[cfg(test)]
        if self.take_fault(1) {
            return Err("injected step fault".into());
        }
        let tops = match logits.as_ref() {
            Some(l) => {
                let raw = eng.top_logits(ctx, &l.data, &asks, None)?;
                TopRow::parse(&pollster::block_on(raw.to_vec(ctx))?)
            }
            None => Vec::new(),
        };
        let (mut picks, mut row) = (Vec::with_capacity(asks.len()), 0usize);
        for &(at, _, wanted) in &runs {
            if wanted == Wanted::Last {
                let mut sampler = running[at].asked.sampler.clone();
                let (s, top) = (&mut sampler, tops.get(row).and_then(Option::as_ref));
                let token = match s.ask().and(top).and_then(|t| s.sample_top(t, self.vocab)) {
                    Some(id) => id,
                    None => {
                        let l = logits.as_ref().ok_or("missing logits for step row")?;
                        let one = Tensor::gather_rows(l, &[u32::try_from(row)?], eng)
                            .ok_or("cannot gather logits row")?;
                        s.sample(&pollster::block_on(one.data.to_vec(ctx))?)
                    }
                };
                picks.push(Pick { at, token, sampler });
                row += 1;
            }
        }
        // Nothing of this step may wait for the next one, whose failure would take it along.
        ctx.flush();
        let fed = runs.into_iter().map(|(at, ids, _)| (at, ids)).collect();
        Ok(Stepped { fed, picks })
    }

    fn settle(&mut self, running: &mut Vec<Running>, tokens: &[(usize, u32)]) {
        let (now, mut new, mut i) = (Instant::now(), tokens.iter().peekable(), 0usize);
        running.retain_mut(|r| {
            let picked = new.next_if(|(at, _)| *at == i).map(|(_, id)| *id);
            i += 1;
            for mark in [&mut r.branch, &mut r.keep_at] {
                if mark.is_some_and(|at| r.sequence.len() >= at) {
                    self.cache.keep_branch(self.base.engine, &r.sequence);
                    *mark = None;
                }
            }
            // As a state of this turn, so that it goes when the conversation has gone on.
            if r.opening_at.is_some_and(|at| r.sequence.len() >= at) {
                self.cache.keep(self.base.engine, &r.sequence);
                r.opening_at = None;
            }
            let mut over = false;
            if let Some(id) = picked {
                if r.last_token.is_none() {
                    self.cache.keep(self.base.engine, &r.sequence);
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
                    self.cache.keep(self.base.engine, &r.sequence);
                }
                self.cache.finish(std::mem::take(&mut r.sequence));
                return false;
            }
            true
        });
        #[cfg(test)]
        self.mark(|c| {
            c.reserved_pages
                .store(self.cache.book().reserved().iter().sum(), Relaxed);
            c.paged_bytes.store(self.cache.bytes() as usize, Relaxed);
        });
    }
}

fn probe_twice(mut probe: impl FnMut() -> bool) -> bool {
    probe() || probe()
}

/// Whether the device still answers. One that refuses memory does: it is full, not lost.
pub(super) fn device_alive(ctx: &WgpuContext) -> bool {
    probe_twice(|| {
        let p = || pollster::block_on(UnifiedTensor::from_u32(ctx, &[1], &[1]).to_vec(ctx));
        answers(ctx.catch_faults(p).map(|read| read.is_ok()))
    })
}

fn answers(probe: std::result::Result<bool, GpuFault>) -> bool {
    probe.unwrap_or_else(|fault| fault.memory_refused)
}

fn prefill_budget(replies: usize, chunk: usize, beside: usize, max_rows: usize) -> usize {
    let cap = chunk.min(max_rows.saturating_sub(replies));
    let beside = beside - replies.min(beside / 2);
    if replies > 0 { beside } else { cap }.min(cap)
}

/// Greedy waterfall prefill sharing in admission order; decoding rows take 1.
fn waterfall_shares(caps: &[(bool, usize)], mut left: usize) -> Vec<usize> {
    let take = |&(dec, cap): &(bool, usize)| {
        if dec {
            return cap;
        }
        let n = cap.min(left);
        left -= n;
        n
    };
    caps.iter().map(take).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
#[path = "../../tests/common/qwen35.rs"]
mod qwen35_reference;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::qwen35_reference as reference;
    use super::*;
    use crate::serve::{tests::defaults, tests::serve_args, MAX_CONNECTIONS, QUEUE_DEPTH};
    use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
    use ferrotensor_loader::{qwen35_config::load_qwen35_config, WeightsContext};
    use std::cell::{Cell, RefCell};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::SocketAddr;
    use std::rc::Rc;
    use std::sync::atomic::Ordering::SeqCst;
    use std::thread;

    struct TestServer {
        addr: SocketAddr,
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

    fn test_tok() -> Tokenizer {
        let j = r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"<unk>":0,"<|im_start|>":1,"<|im_end|>":2,"\u2581a":3,"\u2581b":4,"\u2581c":5,"hi":10},"unk_token":"hi"},"pre_tokenizer":{"type":"WhitespaceSplit"},"decoder":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always"},"added_tokens":[{"id":1,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},{"id":2,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]}"#;
        Tokenizer::from_json_text(std::path::Path::new("t"), j, None).unwrap()
    }

    /// The model with its single cache or without one, and no token that ends a reply.
    fn served<'a>(base: &'a Loaded, model: &'a Lfm2Model, single: bool) -> Served<'a> {
        let served = Served::with_single(base, model, None, 512);
        Served {
            single: served.single.filter(|_| single),
            stop: Vec::new(),
            ..served
        }
    }

    fn cache_of(base: &Loaded, model: &Lfm2Model, pages: usize) -> Conversations {
        let shapes = model.layer_shapes().unwrap();
        let page: u64 = shapes.iter().map(|s| s.kv_page_bytes(DType::FP32)).sum();
        let limits = CacheLimits {
            bytes: page * pages as u64,
            context: 512,
            chunk: 32,
            dtype: DType::FP32,
            max_states: None,
        };
        Conversations::new(model, &base.engine, limits).unwrap()
    }

    /// A floor in the thread of the test, without a server, for runs whose steps are the same
    /// every time.
    fn with_floor<T>(tag: &str, test: impl FnOnce(&mut Floor<'_>) -> T) -> T {
        with_floor_of(tag, true, test)
    }

    fn with_floor_of<T>(tag: &str, single: bool, test: impl FnOnce(&mut Floor<'_>) -> T) -> T {
        let (base, model) = tiny_model(tag);
        let cache = cache_of(&base, &model, 64);
        let (rows, outputs) = step_row_limits(&model, &model.layer_shapes().unwrap(), &base.ctx);
        let alone = SoloState::new(KvCacheDtype::F32, 0, 0, 512);
        let minute = Duration::from_secs(60);
        let served = served(&base, &model, single);
        let mut floor = Floor::new(&served, cache, alone, minute, rows, outputs);
        test(&mut floor)
    }

    /// The request number `i`: a prompt of three tokens, sampled with a seed when `i` is odd.
    fn ask(i: usize, max_new: usize) -> (Asked, Receiver<Event>) {
        let (events, inbox) = mpsc::channel();
        let temperature = if i.is_multiple_of(2) { 0.0 } else { 1.0 };
        let asked = Asked {
            place: None,
            deadline: None,
            started: false,
            solo_only: false,
            ids: vec![10 + i as u32, 20, 30],
            max_new,
            emitted: 0,
            sampler: Sampler::new(temperature, 0, 0.9, Some(i as u64)),
            events,
            cancel: Arc::default(),
        };
        (asked, inbox)
    }

    /// Runs `conversations` requests at once, each up to `max_new` tokens, and returns the replies.
    fn replies(floor: &mut Floor<'_>, conversations: usize, max_new: usize) -> Vec<Vec<u32>> {
        let (queue, asks) = mpsc::sync_channel(conversations);
        let mut inboxes = Vec::new();
        for i in 0..conversations {
            let (asked, inbox) = ask(i, max_new);
            queue.try_send(asked).ok().unwrap();
            inboxes.push(inbox);
        }
        drop(queue);
        floor.run(&asks).unwrap();
        let token = |event| match event {
            Event::Token(id) => Some(id),
            Event::Failed(e) => panic!("{}", e.message),
            _ => None,
        };
        let reply = |inbox: Receiver<Event>| inbox.try_iter().filter_map(token).collect();
        inboxes.into_iter().map(reply).collect()
    }

    /// Fails the steps that `fails` picks from the conversations in a step and the failures so
    /// far, and returns the list that every step puts its conversations and rows into.
    fn fail_steps(
        floor: &mut Floor<'_>,
        memory_refused: bool,
        fails: impl Fn(usize, usize) -> bool + 'static,
    ) -> Rc<RefCell<Vec<(usize, usize)>>> {
        let steps = Rc::new(RefCell::new(Vec::new()));
        let (seen, mut failures) = (Rc::clone(&steps), 0);
        floor.refuse = Some(Box::new(move |conversations, rows| {
            seen.borrow_mut().push((conversations, rows));
            fails(conversations, failures).then(|| {
                failures += 1;
                GpuFault {
                    message: "injected".into(),
                    memory_refused,
                }
            })
        }));
        steps
    }

    /// The step after the first refused try for more than `room` conversations: the first step
    /// of all is refused as well, but before the batch was ever raised.
    fn after_the_try(steps: &[(usize, usize)], room: usize) -> usize {
        let raised = steps.iter().skip(1).position(|&(n, _)| n > room);
        raised.expect("no try for more") + 2
    }

    fn start_srv(tag: &str, pg: usize, depth: usize, solo: usize, to: u64, ms: u64) -> TestServer {
        let ((rtx, rrx), tag) = (mpsc::channel(), tag.to_owned());
        thread::spawn(move || {
            let (base, model) = tiny_model(&tag);
            let sh = model.layer_shapes().unwrap();
            let cache = cache_of(&base, &model, pg);
            let ctx = cache.limits().context.max(usize::from(solo > 0) * 512);
            let (mr, mo) = step_row_limits(&model, &sh, &base.ctx);
            let solo_state = SoloState::new(KvCacheDtype::F32, solo, solo + pg * PAGE, ctx);
            let timeout = Duration::from_millis(to);
            let vocab = model.vocab_size().unwrap_or(base.config.vocab_size);
            let (desk, rx) = Desk::new(&base.tokenizer, None, ctx, vocab, depth, "t");
            let served = served(&base, &model, true);
            let mut floor = Floor::new(&served, cache, solo_state, timeout, mr, mo);
            let (counters, (l, addr)) = (Arc::new(TestCounters::default()), bind());
            counters.delay_ms.store(ms as usize, Relaxed);
            floor.test = Some(Arc::clone(&counters));
            let _acc = start_listener(l, "t".into(), defaults(), Some(desk)).unwrap();
            rtx.send(TestServer {
                addr,
                ctx: Arc::clone(&base.ctx),
                counters,
            })
            .unwrap();
            drop(floor.run(&rx));
        });
        rrx.recv().expect("test server failed to start")
    }

    fn post(addr: SocketAddr, msg: &str, n: usize, stream: bool) -> TcpStream {
        let usage = r#","stream_options":{"include_usage":true}"#;
        let o = if stream { usage } else { "" };
        let b = format!(
            r#"{{"messages":[{{"role":"user","content":"{msg}"}}],"max_tokens":{n},"temperature":0,"stream":{stream}{o}}}"#
        );
        post_body(addr, &b)
    }

    fn post_body(addr: SocketAddr, b: &str) -> TcpStream {
        let h = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len());
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.write_all(h.as_bytes()).unwrap();
        s
    }

    fn try_exchange(addr: SocketAddr, msg: &str, n: usize) -> Option<(u16, String)> {
        let mut buf = Vec::new();
        let _ = post(addr, msg, n, false).read_to_end(&mut buf);
        let t = String::from_utf8_lossy(&buf);
        let (h, b) = t.split_once("\r\n\r\n")?;
        Some((h.split(' ').nth(1)?.parse().ok()?, b.to_owned()))
    }

    fn exchange(addr: SocketAddr, msg: &str, n: usize) -> (u16, String) {
        try_exchange(addr, msg, n).expect("HTTP response")
    }

    fn content(b: &str) -> String {
        let v = json(b);
        let c = &v["choices"][0]["message"]["content"];
        c.as_str().unwrap().into()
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

    fn wait_for(a: &AtomicUsize, pred: impl Fn(usize) -> bool) -> bool {
        let t = Instant::now();
        while !pred(a.load(SeqCst)) && t.elapsed() < Duration::from_secs(5) {
            thread::sleep(Duration::from_millis(5));
        }
        pred(a.load(SeqCst))
    }

    #[test]
    fn the_plan_counts_the_blocks_of_a_single_cache() {
        // Qwen3-8B: 36 layers of 4,096 bytes a position in f16.
        let held = |n| solo_held(&[4096; 36], 64 * MIB, n);
        let plan = |want| plan_memory(40 << 30, 0, 0, want, &held, 40_960, false, false);
        let caches = plan(None).pages + plan(None).solo;
        let (half, whole) = ((16_256, 2304 * MIB), (32_768, 4608 * MIB));
        let sizes = [16_384, 16_385, 23_275, 32_768, 32_769];
        for (n, planned) in sizes.into_iter().zip([half, half, half, whole, whole]) {
            let p = plan(Some(caches - n * 147_456));
            assert_eq!((p.solo_pos, p.solo), planned, "{n}");
            assert!(p.total() <= 40 << 30 && p.solo <= n * 147_456);
        }
        // Ten buffers of 10 MiB fill four of the half blocks, of 17 MiB ten.
        let held_by_ten = |n| solo_held(&[4096; 5], 64 * MIB, n) / MIB;
        assert_eq!((held_by_ten(5120), held_by_ten(8704)), (128, 320));
        for ctx in [100, 4000] {
            let p = plan_memory(40 << 30, 0, 0, None, &held, ctx, false, false);
            assert_eq!((p.solo_pos, p.solo_pos_without_pages), (ctx, ctx));
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_single_cache_takes_no_more_than_its_plan() {
        let (base, model) = tiny_model("blocks");
        let tok = solo_tok(&model.layer_shapes().unwrap(), false, |_| false);
        if base.ctx.allocator_view().is_none() {
            assert!(!base.ctx.adapter_info().contains("Vulkan"));
            return eprintln!("skipped: the allocator gives no report here");
        }
        let taken = || {
            base.ctx.synchronize();
            let view = base.ctx.allocator_view().unwrap();
            view.reserved_bytes - view.empty_block_bytes
        };
        // First while the few weights leave the blocks small, then after they have grown.
        for fill in [0, 24] {
            let small = |_| UnifiedTensor::empty_unpooled(&base.ctx, &[3 << 18], DType::FP32);
            let (_small, before) = ((0..fill).map(small).collect::<Vec<_>>(), taken());
            let n = (34 * MIB / tok) as usize;
            let _cache = DecodeCache::new(&base, &model, n, KvCacheDtype::F32).unwrap();
            assert!(taken() - before <= solo_held(&[tok], base.ctx.largest_block(), n));
        }
    }

    #[test]
    fn memory_plan_fits_budget() {
        let (g, m) = (1u64 << 30, MIB);
        let held = |n| n as u64 * (192 << 10);
        let pm = |f, w, wt, sh, a| plan_memory(f, w, 576 * m, wt, &held, 8192, sh, a);
        for (f, sh) in [(8 * g, 0), (9830 * m, 1), (5000 * m, 1), (75 * g, 0)] {
            let p = pm(f, 3260 * m, None, sh != 0, false);
            assert!(p.total() <= f && p.pages > 0 && p.pool > 0 && p.reserve > 0);
            assert!((p.solo_pos_without_pages as u64) * (192 << 10) <= p.pages + p.solo);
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
    }

    #[test]
    fn a_model_without_a_single_cache_gives_all_the_room_to_the_pages() {
        let g = 1_000_000_000u64;
        let held = |n| n as u64 * (192 << 10);
        let plan = |want, ctx| plan_memory(8 * g, 3 * g, 0, want, &held, ctx, false, false);
        let (without, with) = (plan(None, 0), plan(None, 4096));
        assert_eq!((without.solo, without.solo_pos), (0, 0));
        assert_eq!(without.pages, with.pages + with.solo);
        assert!(!without.line(8 * g, false).contains("solo"));
        assert!(with.line(8 * g, false).contains("solo cache"));
        let notes = without.notes(None, 1024, 4096, false);
        assert!(notes.len() == 1 && !notes[0].contains("alone"), "{notes:?}");
        // What was asked for, unless the memory holds no more of it.
        let more = |want, vram_mib, q4| plan(want, 0).more_room(want, vram_mib, q4);
        assert!(more(Some(g), true, false).contains("--cache-gb"));
        assert!(more(Some(9 * g), true, false).contains("--vram-mib"));
        assert!(more(None, false, false).contains("--q4-weights"));
        assert!(!more(None, false, true).contains("--"));
    }

    /// The weights and the smallest cache of Qwen4-35B-A3B from its pack.
    #[test]
    fn a_model_is_loaded_only_where_a_cache_fits_beside_it() {
        let room = |free: u64, assumed, shared| Room {
            free: free * 1_000_000_000,
            assumed,
            shared,
        };
        let (weights, least) = (20_736_299_520, 339_804_160);
        let lacks =
            |free, assumed, cache_gb| room(free, assumed, false).lacks(weights, least, cache_gb);
        assert_eq!(lacks(23, false, None), None);
        assert_eq!(lacks(23, false, Some(0.5)), None);
        let small = lacks(23, false, Some(0.3)).unwrap();
        assert!(small.contains("0.34 GB") && !small.contains("free"));
        // More than the weights and the cache, but the steps take memory too.
        let why = lacks(21, false, None).unwrap();
        assert!(why.contains("20.7 GB") && why.contains("21.0 GB are free"));
        assert!(!why.contains("--vram-mib"));
        assert!(lacks(8, true, None).unwrap().contains("--vram-mib"));
        // A GPU that shares the memory of the machine takes it only when it is asked to.
        let lacks = |free, cache_gb| room(free, false, true).lacks(weights, least, cache_gb);
        assert!(lacks(64, None).unwrap().contains("--cache-gb"));
        assert_eq!(lacks(64, Some(4.0)), None);
        assert!(lacks(16, Some(4.0)).unwrap().contains("16.0 GB are free"));
    }

    #[test]
    fn a_cache_of_no_size_is_refused() {
        let refused = pollster::block_on(super::super::run(serve_args(&["--cache-gb", "0"])));
        assert!(refused.unwrap_err().to_string().contains("--cache-gb"));
    }

    #[test]
    fn startup_notes_reflect_budget_source() {
        let g = 1_000_000_000u64;
        let held = |n| n as u64 * (192 << 10);
        let p = plan_memory(8 * g, 3 * g, 0, Some(g), &held, 4096, false, false);
        let na = p.notes(Some(8 * g), 1024, 4096, true);
        let np = p.notes(Some(8 * g), 1024, 4096, false);
        assert!(na.len() == 2 && na[0].contains("--vram-mib") && na[1].contains("--vram-mib"));
        assert!(!na[1].contains("--cache-gb") && np.len() == 2 && !np[0].contains("--vram-mib"));
        assert!(np[1].contains("--cache-gb") && !np[1].contains("--vram-mib"));
        assert_eq!(p.notes(Some(g), 1024, 4096, false).len(), 1);
        assert_eq!(p.notes(None, 4096, 4096, true).len(), 1);
    }

    #[test]
    fn waterfall_prefill_shares_budget() {
        let budget = |replies, beside, rows| prefill_budget(replies, PROMPT_CHUNK, beside, rows);
        assert_eq!(budget(0, BESIDE_REPLIES, 4096), PROMPT_CHUNK);
        // The rows of a step are 512 with those of the replies.
        assert_eq!(budget(4, BESIDE_REPLIES, 4096), 508);
        assert_eq!(budget(300, BESIDE_REPLIES, 4096), 256);
        assert_eq!(budget(4, BESIDE_REPLIES, 260), 256);
        // A model whose rows take longer reads fewer of them, and some beside any number of replies.
        assert_eq!((budget(7, 128, 4096), budget(127, 128, 4096)), (121, 64));
        let caps = [(true, 1), (false, 400), (false, 300), (false, 100)];
        assert_eq!(waterfall_shares(&caps, BESIDE_REPLIES), [1, 400, 112, 0]);
        assert_eq!(waterfall_shares(&caps[1..], PROMPT_CHUNK), [400, 300, 100]);
    }

    #[test]
    fn fallback_connection_limit_enforces_cap() {
        assert_eq!(MAX_CONNECTIONS, 64);
        let (l, addr) = bind();
        let (shared, _jobs, _acc) = start_listener(l, "one".into(), defaults(), None).unwrap();
        let one = TcpStream::connect(addr).unwrap();
        assert!(wait_for(&shared.active, |n| n == 1));
        drop(one);
        assert!(wait_for(&shared.active, |n| n == 0));
        shared.active.store(MAX_CONNECTIONS, SeqCst);
        let (sc, bc) = exchange(addr, "over", 1);
        shared.active.store(0, SeqCst);
        assert!(sc == 503 && bc.contains("too many open connections"));
    }

    #[test]
    fn fallback_queue_limit_enforces_depth() {
        assert_eq!(QUEUE_DEPTH, 16);
        let (l, addr) = bind();
        let (_, jobs, _acc) = start_listener(l, "one".into(), defaults(), None).unwrap();
        let (jobs, (tx, rx)) = (jobs.unwrap(), mpsc::channel());
        let go = |_| {
            let tx = tx.clone();
            thread::spawn(move || _ = try_exchange(addr, "hi", 1).map(|r| tx.send(r)))
        };
        let hs: Vec<_> = (0..=QUEUE_DEPTH).map(go).collect();
        let (sq, bq) = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(sq == 503 && bq.contains("the server is busy"));
        (0..QUEUE_DEPTH).for_each(|_| drop(jobs.recv_timeout(Duration::from_secs(5)).unwrap()));
        hs.into_iter().for_each(|h| h.join().unwrap());
    }

    /// The tokenizer of Qwen4 drops the tags of a call when it decodes.
    #[test]
    fn a_tool_call_of_qwen4_is_read_and_the_next_turn_goes_on_from_it() {
        const TAGS: [&str; 6] = [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ];
        const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let mut tokenizer = ferrotensor_loader::tokenizer::byte_level_tokenizer_json();
        let added = TAGS.iter().zip(259..).map(|(tag, id)| {
            serde_json::json!({"id": id, "content": tag, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        });
        tokenizer["added_tokens"] = added.collect();
        let text = tokenizer.to_string();
        let tok = Tokenizer::from_json_text(std::path::Path::new("t"), &text, None).unwrap();
        let (mut desk, asks) = Desk::new(&tok, None, 4096, 400, 4, "t");
        desk.tags = Some(CallTags::of(&tok).unwrap());
        let (listener, addr) = bind();
        let defaults = Defaults {
            template: crate::serve::Template::Qwen4,
            ..defaults()
        };
        let _acceptor = start_listener(listener, "t".into(), defaults, Some(desk)).unwrap();
        // In place of the model: what it is asked, and the tokens it then writes.
        let model = thread::spawn(move || {
            [CALL, "Sunny."].map(|reply| {
                let asked = asks.recv().unwrap();
                let ids = tok.encode_continuation(reply).unwrap();
                ids.iter().for_each(|&id| asked.send(Event::Token(id)));
                asked.send(Event::End { timed_out: false });
                (asked.ids, [ids, vec![260]].concat())
            })
        });
        let tool = serde_json::json!({"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
        let mut messages = vec![serde_json::json!({"role": "user", "content": "Paris?"})];
        let ask = |messages: &[serde_json::Value]| {
            let body = serde_json::json!({"messages": messages, "tools": [tool]});
            let mut reply = String::new();
            let mut stream = post_body(addr, &body.to_string());
            stream.read_to_string(&mut reply).unwrap();
            json(reply.split_once("\r\n\r\n").unwrap().1)["choices"][0].clone()
        };
        let first = ask(&messages);
        assert_eq!(first["finish_reason"], "tool_calls", "{first}");
        let call = &first["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(call["function"]["arguments"], r#"{"city": "Paris"}"#);
        let answer =
            serde_json::json!({"role": "tool", "tool_call_id": call["id"], "content": "Sun"});
        messages.extend([first["message"].clone(), answer]);
        assert_eq!(ask(&messages)["message"]["content"], "Sunny.");
        let [(prompt, reply), (next, _)] = model.join().unwrap();
        assert!(next.starts_with(&[prompt, reply].concat()));
    }

    #[test]
    fn write_reply_streams_metaspace() {
        let (tok, (l, addr)) = (test_tok(), bind());
        let (c, mut s) = (TcpStream::connect(addr).unwrap(), l.accept().unwrap().0);
        c.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let ids: Vec<u32> = (0..72).map(|i| 3 + (i % 3) as u32).collect();
        let ((tx, rx), t1, n) = (mpsc::channel(), tok.clone(), ids.len());
        let mut req = ChatRequest::default();
        (req.max_tokens, req.stream) = (n, true);
        let h = thread::spawn(move || {
            let id = IdGenerator::new("t".into()).next();
            let tr = ReplyTransport::open_deferred(&mut s, &req, id);
            write_reply(tr, (&t1, None), &rx, 2, n).unwrap();
        });
        tx.send(Event::Started).unwrap();
        let mut rd = BufReader::new(c);
        let head = wait_head(&mut rd);
        ids.iter().for_each(|&i| tx.send(Event::Token(i)).unwrap());
        tx.send(Event::End { timed_out: false }).unwrap();
        let got = read_sse(&mut rd, |_| {});
        assert!(head.starts_with("HTTP/1.1 200 OK") && got == tok.decode(&ids).unwrap());
        h.join().unwrap();
    }

    #[test]
    fn enqueue_rejects_out_of_vocab_prompt() {
        let (desk, qrx) = Desk::new(&test_tok(), Some(ChatTemplate::ChatMl), 64, 6, 1, "o");
        let req = ChatRequest {
            prompt: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n".into(),
            max_tokens: 4,
            ..Default::default()
        };
        let err = desk.enqueue(&req).expect_err("vocab 400");
        assert!(err.status == 400 && err.message.contains("outside the model vocabulary"));
        assert!(qrx.try_recv().is_err());
    }

    #[test]
    fn a_conversation_that_is_too_long_is_told_what_helps_if_anything_does() {
        let (mut desk, _asks) = Desk::new(&test_tok(), Some(ChatTemplate::ChatMl), 3, 99, 1, "o");
        (desk.model_context, desk.more_room) = (5, Some("a larger --cache-gb makes room for more"));
        let message = |tokens: usize| {
            let req = ChatRequest {
                prompt: vec!["hi"; tokens].join(" "),
                max_tokens: 4,
                ..Default::default()
            };
            let err = desk.enqueue(&req).expect_err("too long");
            let code = Some("context_length_exceeded");
            assert_eq!((err.status, err.code), (400, code));
            err.message
        };
        let (pages, model) = (message(4), message(5));
        assert!(
            pages.contains("holds 3")
                && pages.ends_with("; a larger --cache-gb makes room for more")
        );
        assert!(
            model.contains("holds 5") && !model.contains("--"),
            "{model}"
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn client_disconnect_frees_reserved_pages() {
        let disc = start_srv("disc", 1, 16, 0, 60_000, 150);
        let mut rd = BufReader::new(post(disc.addr, "hello", 200, true));
        assert!(wait_head(&mut rd).contains("\"role\":\"assistant\""));
        assert!(wait_for(&disc.counters.reserved_pages, |n| n > 0));
        drop(rd);
        assert!(wait_for(&disc.counters.reserved_pages, |n| n == 0));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn request_timeout_starts_at_admission() {
        let tmo = start_srv("tmo", 1, 16, 0, 240, 60);
        assert_eq!(exchange(tmo.addr, "hi", 1).0, 200);
        let (t0, taddr) = (Instant::now(), tmo.addr);
        let mut a = BufReader::new(post(taddr, "alpha", 60, true));
        let ah = wait_head(&mut a);
        let b = thread::spawn(move || exchange(taddr, "beta", 60));
        let mut ab = String::new();
        a.read_to_string(&mut ab).unwrap();
        let (sb, bb) = b.join().unwrap();
        let tok = |d: &str| json(d)["usage"]["completion_tokens"].as_u64();
        let sse = |l: &str| tok(l.strip_prefix("data: ").filter(|&d| d != "[DONE]")?);
        let (a_t, jb) = (ab.lines().filter_map(sse).next_back().unwrap(), json(&bb));
        let fin = &jb["choices"][0]["finish_reason"];
        assert!(t0.elapsed() >= Duration::from_millis(480) && ah.contains("200 OK"));
        assert!(ab.contains("\"finish_reason\":\"length\"") && (1..60).contains(&a_t));
        assert!(sb == 200 && fin == "length" && (1..60).contains(&tok(&bb).unwrap()));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn full_cache_serves_130_waiters() {
        let q128 = start_srv("q128", 2, 256, 0, 60_000, 0);
        let (s, b) = exchange(q128.addr, &"a".repeat(2 * PAGE + 10), 4);
        assert!(s == 400 && b.contains("context_length_exceeded"));
        let res = fan_out(q128.addr, (0..130).map(|i| format!("q{i}")).collect(), 4);
        assert!(res.iter().all(|(s, _)| *s == 200));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn shared_prefix_reuses_kept_pages() {
        let pref = start_srv("pref", 32, 32, 0, 60_000, 0);
        let solo = start_srv("prefref", 4, 16, 512, 60_000, 0);
        let shared = "a".repeat(140);
        let ps = (0..8).map(|i| format!("{shared} {i}")).collect();
        let out = fan_out(pref.addr, ps, 12);
        let want = content(&exchange(solo.addr, &format!("{shared} 3"), 12).1);
        let swapped = format!("{}{} 3", "z".repeat(PAGE), "a".repeat(140 - PAGE));
        assert!(out.iter().all(|(s, _)| *s == 200) && content(&out[3].1) == want);
        assert!(pref.counters.prefix_reused.load(Relaxed) >= PAGE);
        assert_ne!(content(&exchange(solo.addr, &swapped, 12).1), want);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_client_alone_misses_at_most_four_pieces_in_the_single_cache() {
        // Four pieces are 128 tokens here. The template takes 50, 33 of them after the message.
        let ask = |s: &TestServer, n| {
            s.counters.slow.store(n != 270, Relaxed);
            let said = content(&exchange(s.addr, &"za".repeat(190)[..n], 12).1);
            (said, s.counters.paged_bytes.load(Relaxed) > 0)
        };
        let start = |tag| start_srv(tag, 4, 16, 512, 60_000, 0);
        let (turns, near, jump) = (start("turns"), start("near"), start("jump"));
        // At most four are missing: nothing is there yet, all of it, and three turns on.
        let alone = [78, 78, 173, 268, 269].map(|n| ask(&turns, n));
        assert!(alone.iter().all(|(_, on_pages)| !on_pages));
        // Far into the conversation too: 129 are missing, but the pages would read 286 again.
        assert!(!ask(&turns, 365).1);
        // Four and a token of a new prompt are missing: on the pages.
        assert!(ask(&start("long"), 79).1);
        // The pages would read 95 kept ones again, so 223 may be missing: four pieces and 95.
        assert!(!ask(&near, 78).1 && !ask(&near, 268).1 && !ask(&jump, 78).1);
        // One more: on the pages, with the same words.
        assert_eq!(ask(&jump, 269), (alone[4].0.clone(), true));
        assert_ne!(alone[4].0, alone[0].0);
        // Now the pages hold more of it, but where four pieces are missing it stays there.
        jump.counters.paged_bytes.store(0, Relaxed);
        assert!(!ask(&jump, 173).1);
        // 270 is asked as on any other card, where nothing changes.
        assert!(!ask(&start("other"), 270).1);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn solo_handoff_moves_to_paged_cache() {
        let hand = start_srv("hand", 4, 16, 512, 60_000, 15);
        let want = content(&exchange(hand.addr, "hello", 20).1);
        let (addr, mut second) = (hand.addr, None);
        let got = read_sse(&mut BufReader::new(post(addr, "hello", 20, true)), |c| {
            if second.is_none() && !c.is_empty() {
                second = Some(thread::spawn(move || exchange(addr, "world", 6).0));
            }
        });
        assert!(got == want && second.unwrap().join().unwrap() == 200);
        assert!(hand.counters.handoffs.load(Relaxed) > 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn step_error_recovers_after_500() {
        let rec = start_srv("step500", 2, 16, 0, 60_000, 0);
        assert_eq!(exchange(rec.addr, "warm", 2).0, 200);
        rec.counters.inject_fault.store(1, Relaxed);
        let (s, b) = exchange(rec.addr, "try", 2);
        assert!(s == 500 && b.contains("could") && rec.ctx.pool.pooled_bytes() == 0);
        assert_eq!(exchange(rec.addr, "ok", 2).0, 200);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn admit_refused_returns_503() {
        let rec = start_srv("adm503", 2, 16, 0, 60_000, 0);
        assert_eq!(exchange(rec.addr, "warm", 2).0, 200);
        rec.counters.inject_fault.store(3, Relaxed);
        let (s, b) = exchange(rec.addr, "try", 2);
        assert!(s == 503 && b.contains("KV") && exchange(rec.addr, "ok", 2).0 == 200);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_request_that_finds_no_memory_for_pages_runs_alone() {
        let short = start_srv("short", 2, 16, 0, 60_000, 0);
        short.counters.inject_fault.store(4, Relaxed);
        assert_eq!(exchange(short.addr, "try", 2).0, 200);
        assert_eq!(short.counters.solo_tokens.load(Relaxed), 2);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn admit_pages_lost_fails_running_requests() {
        let s = start_srv("lost", 2, 16, 0, 60_000, 150);
        let addr = s.addr;
        let r1 = thread::spawn(move || exchange(addr, "long", 40));
        assert!(wait_for(&s.counters.reserved_pages, |n| n > 0));
        s.counters.inject_fault.store(5, Relaxed);
        let ((s2, b2), (s1, b1)) = (exchange(addr, "second", 2), r1.join().unwrap());
        assert!(s1 == 500 && b1.contains("could") && s2 == 503 && b2.contains("admi"));
        assert_eq!(exchange(addr, "after", 2).0, 200);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn solo_error_clears_pool() {
        let solo = start_srv("sfail", 1, 16, 128, 60_000, 0);
        assert!(exchange(solo.addr, "first", 2).0 == 200 && solo.ctx.pool.pooled_bytes() > 0);
        solo.counters.inject_fault.store(2, Relaxed);
        let st = exchange(solo.addr, "sfail", 2).0;
        assert_eq!((st, solo.ctx.pool.pooled_bytes()), (500, 0));
        assert_eq!(exchange(solo.addr, "ok", 2).0, 200);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_streamed_reply_alone_ends_before_the_words_of_a_failed_step() {
        let s = start_srv("sstream", 1, 16, 128, 60_000, 0);
        s.counters.inject_fault.store(6, Relaxed);
        let mut raw = String::new();
        let mut rd = BufReader::new(post(s.addr, "stream", 12, true));
        rd.read_to_string(&mut raw).unwrap();
        assert!(raw.contains("\"error\"") && raw.matches("\"content\":").count() <= 2);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_whole_reply_alone_stops_at_a_failed_step() {
        let s = start_srv("swhole", 1, 16, 128, 60_000, 0);
        s.counters.inject_fault.store(6, Relaxed);
        assert_eq!(exchange(s.addr, "whole", 12).0, 500);
        assert_eq!(s.counters.solo_tokens.load(Relaxed), 2);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_step_halves_what_ran() {
        with_floor("halve", |floor| {
            let steps = fail_steps(floor, true, |_, failures| failures == 0);
            replies(floor, 8, 4);
            let ran: Vec<_> = steps.borrow().iter().take(2).map(|s| s.0).collect();
            assert_eq!(ran, [8, 4]);
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_batch_grows_back_after_a_refusal() {
        with_floor("batch", |floor| {
            let steps = fail_steps(floor, true, |_, failures| failures == 0);
            replies(floor, 8, FIRST_WAIT + 10);
            let ran: Vec<_> = steps.borrow().iter().map(|s| s.0).collect();
            assert_eq!(ran[1..=FIRST_WAIT], [4; FIRST_WAIT]);
            assert_eq!(ran[FIRST_WAIT + 1], 8);
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_pages_grow_back_after_a_refusal() {
        with_floor("pages", |floor| {
            let counters = Arc::new(TestCounters::default());
            counters.inject_fault.store(7, Relaxed);
            floor.test = Some(counters);
            replies(floor, 1, FIRST_WAIT - 1);
            assert!(!floor.cache.has_planned_caps());
            replies(floor, 1, 1);
            assert!(floor.cache.has_planned_caps());
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_pages_grow_back_while_every_request_needs_more_than_there_are() {
        with_floor("lone", |floor| {
            let counters = Arc::new(TestCounters::default());
            counters.inject_fault.store(7, Relaxed);
            floor.test = Some(counters);
            replies(floor, 1, 4);
            assert!(floor.cache.book().pages() == [1] && !floor.cache.has_planned_caps());
            let steps = fail_steps(floor, true, |_, _| false);
            replies(floor, 1, PAGE + 4);
            assert!(floor.cache.has_planned_caps() && steps.borrow().is_empty());
            replies(floor, 2, PAGE + 4);
            assert!(steps
                .borrow()
                .iter()
                .any(|&(conversations, _)| conversations == 2));
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn without_a_single_cache_a_lone_request_gets_the_refused_pages_back() {
        with_floor_of("pages-only", false, |floor| {
            let counters = Arc::new(TestCounters::default());
            counters.inject_fault.store(7, Relaxed);
            floor.test = Some(Arc::clone(&counters));
            let first = replies(floor, 1, 4);
            assert!(floor.cache.book().pages() == [1] && !floor.cache.has_planned_caps());
            let steps = fail_steps(floor, true, |_, _| false);
            let second = replies(floor, 1, PAGE + 4);
            assert_eq!((first[0].len(), second[0].len()), (4, PAGE + 4));
            assert!(second[0].starts_with(&first[0]));
            // Each token came from a step over the pages.
            assert_eq!(steps.borrow().len(), PAGE + 4);
            assert_eq!(counters.solo_tokens.load(Relaxed), 0);
        });
    }

    /// A floor without a single cache for the reduced model in `dir`, whose replies open with
    /// four tokens that the next turn does not have.
    fn with_qwen35_floor(dir: &std::path::Path, test: impl FnOnce(&mut Floor<'_>)) {
        let (config, text) = load_qwen35_config(&dir.join("config.json")).unwrap();
        let mut weights = WeightsContext::new();
        weights.load_model_dir(dir).unwrap();
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let (engine, tokenizer) = (Arc::new(ComputeEngine::new(&ctx)), test_tok());
        let builder = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config);
        let model = builder.build_qwen35(&text).unwrap();
        let served = Served {
            ctx: &ctx,
            engine: &engine,
            tokenizer: &tokenizer,
            template: None,
            tags: None,
            model: &model,
            single: None,
            vocab: 300,
            context: 1024,
            stop: Vec::new(),
            q4: false,
            opening: 4,
            beside_replies: BESIDE_REPLIES,
        };
        let limits = CacheLimits {
            bytes: 16 * MIB,
            context: 1024,
            chunk: 128,
            dtype: DType::FP32,
            max_states: None,
        };
        let cache = Conversations::new(&model, &engine, limits).unwrap();
        let alone = SoloState::new(KvCacheDtype::F32, 0, 0, 0);
        let minute = Duration::from_secs(60);
        test(&mut Floor::new(&served, cache, alone, minute, 1024, 8));
    }

    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
    fn qwen35_shares_each_step_between_eight_clients() {
        for dir in reference::models().unwrap_or_default() {
            let wanted = reference::replies(&dir, "greedy");
            with_qwen35_floor(&dir, |floor| {
                let steps = fail_steps(floor, true, |_, _| false);
                let (queue, asks) = mpsc::sync_channel(8);
                let clients = wanted[..8].iter().map(|(prompt, reply)| {
                    let (mut asked, inbox) = ask(0, reply.len());
                    asked.ids.clone_from(prompt);
                    queue.try_send(asked).ok().unwrap();
                    (inbox, reply)
                });
                let clients: Vec<_> = clients.collect();
                drop(queue);
                floor.run(&asks).unwrap();
                for (client, (inbox, reply)) in clients.into_iter().enumerate() {
                    let (got, ended) = reply_in(&inbox);
                    assert!(
                        ended && got == *reply,
                        "{}, {client}: {got:?}",
                        dir.display()
                    );
                }
                let most = steps.borrow().iter().map(|&(clients, _)| clients).max();
                // Clients whose prompts start alike wait for the first to have read that start.
                assert!(most >= Some(4), "at most {most:?} clients in a step");
            });
        }
    }

    /// The tokens that came to a client, and whether the reply then ended as it should.
    fn reply_in(inbox: &Receiver<Event>) -> (Vec<u32>, bool) {
        let (mut tokens, mut ended) = (Vec::new(), false);
        for event in inbox.try_iter() {
            match event {
                Event::Token(id) => tokens.push(id),
                Event::End { timed_out } => ended = !timed_out,
                _ => {}
            }
        }
        (tokens, ended)
    }

    #[test]
    #[ignore = "needs a GPU and FERROTENSOR_QWEN35_TINY_FIXTURE"]
    fn qwen35_goes_on_from_the_state_before_the_opening_of_a_reply() {
        let Some(dirs) = reference::models() else {
            return;
        };
        with_qwen35_floor(&dirs[0], |floor| {
            let counters = Arc::new(TestCounters::default());
            floor.test = Some(Arc::clone(&counters));
            let reply = |floor: &mut Floor<'_>, ids: &[u32]| {
                let ((mut asked, inbox), (queue, asks)) = (ask(0, 4), mpsc::sync_channel(1));
                asked.ids = ids.to_vec();
                queue.try_send(asked).ok().unwrap();
                drop(queue);
                floor.run(&asks).unwrap();
                let (tokens, ended) = reply_in(&inbox);
                assert!(ended && tokens.len() == 4, "{tokens:?}, ended {ended}");
                (tokens, counters.prefix_reused.swap(0, Relaxed))
            };
            let text = |from: u32, n: u32| (from..from + n).map(|i| i * 7 % 300);
            let opening = [5, 6, 7, 8];
            // Too few new tokens for a step of their own, then enough, twice.
            let asked: Vec<u32> = text(0, 200).collect();
            reply(floor, &[&asked[..], &opening].concat());
            let mut before = asked.len();
            let mut turns = asked;
            for (turn, reused) in [(1, 0), (2, 460), (3, 720)] {
                turns.extend(text(1000 * turn, 260));
                let (_, got) = reply(floor, &[&turns[..], &opening].concat());
                assert_eq!(got, reused, "turn {turn}, {before} tokens before it");
                before = turns.len();
            }
            // What goes on from a kept state is what a whole prompt gives.
            turns.extend(text(5000, 20));
            let (from_state, reused) = reply(floor, &turns);
            assert_eq!(reused, before);
            assert!(floor.cache.release_pages());
            assert_eq!(reply(floor, &turns), (from_state, 0));
        });
    }

    #[test]
    fn refusals_with_no_good_step_between_them_count_once() {
        let mut grow_back = GrowBack::default();
        (0..2).for_each(|_| grow_back.refused());
        assert_eq!(grow_back.wait, FIRST_WAIT);
        assert!(!grow_back.is_due(1));
        grow_back.refused();
        assert_eq!(grow_back.wait, 2 * FIRST_WAIT);
    }

    #[test]
    fn tries_get_rarer_while_the_memory_stays_away() {
        let (mut grow_back, mut tries) = (GrowBack::default(), Vec::new());
        grow_back.refused();
        for step in 1..=20_000 {
            if grow_back.is_due(1) {
                tries.push(step);
                grow_back.refused();
            }
        }
        let want = [64, 192, 448, 960, 1984, 4032, 8128, 12_224, 16_320];
        assert_eq!(tries, want);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_wait_starts_anew_once_nothing_is_lowered() {
        with_floor("anew", |floor| {
            (floor.max_batch, floor.planned_batch, floor.good_batch) = (2, 2, 2);
            fail_steps(floor, true, |_, failures| failures == 0);
            replies(floor, 2, 2 * FIRST_WAIT);
            assert_eq!((floor.max_batch, floor.grow_back.wait), (2, 0));
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_try_for_more_makes_nobody_else_read_again() {
        with_floor("try", |floor| {
            let steps = fail_steps(floor, true, |n, _| n > 2);
            replies(floor, 4, FIRST_WAIT + 10);
            let steps = steps.borrow();
            assert_eq!(steps[after_the_try(&steps, 2)], (2, 2));
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn prompts_beside_replies_get_the_rows_that_the_model_allows() {
        let (base, model) = tiny_model("beside");
        let served = Served {
            beside_replies: 16,
            ..served(&base, &model, true)
        };
        let alone = SoloState::new(KvCacheDtype::F32, 0, 0, 512);
        let (cache, minute) = (cache_of(&base, &model, 64), Duration::from_secs(60));
        let mut floor = Floor::new(&served, cache, alone, minute, 1024, 8);
        let ((short, _first), (mut long, _second)) = (ask(0, 4), ask(1, 4));
        long.ids = (0..40).collect();
        let (mut waiting, mut running) = (VecDeque::from([short, long]), Vec::new());
        floor.admit(&mut waiting, &mut running).unwrap();
        // The cache takes 32 rows of prompts in a step.
        assert_eq!(floor.share_out(&running), [3, 29]);
        running[0].last_token = Some(1);
        assert_eq!(floor.share_out(&running), [1, 15]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_failed_step_is_not_counted_in() {
        with_floor("counted", |floor| {
            fail_steps(floor, true, |_, failures| failures == 0);
            // Without its inbox the request would count as cancelled.
            let (asked, _inbox) = ask(0, 4);
            let (mut waiting, mut running) = (VecDeque::from([asked]), Vec::new());
            floor.admit(&mut waiting, &mut running).unwrap();
            assert!(floor.step(&mut running).is_err());
            assert_eq!(running[0].sequence.len(), 0);
            assert_eq!(floor.step(&mut running).unwrap().len(), 1);
            assert_eq!(running[0].sequence.len(), 3);
        });
    }

    /// The reply to `asked`, whose step number `failing` goes along with a buffer that the
    /// device refuses, and then runs again.
    fn reply_with_a_refusal(
        floor: &mut Floor<'_>,
        (asked, inbox): (Asked, Receiver<Event>),
        failing: Option<usize>,
    ) -> Vec<u32> {
        let (ctx, engine) = (floor.base.ctx, floor.base.engine);
        let too_large = ctx.device.limits().max_buffer_size as usize / 4 + 1024;
        let (mut waiting, mut running) = (VecDeque::from([asked]), Vec::new());
        floor.admit(&mut waiting, &mut running).unwrap();
        for step in 0.. {
            if failing == Some(step) {
                let errors = ctx.watch_errors();
                let [from, to] = [too_large, 1].map(|n| UnifiedTensor::empty(ctx, &[n]));
                engine.copy_tensor_slice(ctx, &from, 0, &to, 0, 4);
                assert!(floor.step(&mut running).is_err() && errors.finish().is_err());
                ctx.pool.clear();
            }
            let tokens = floor.step(&mut running).unwrap();
            floor.settle(&mut running, &tokens);
            if running.is_empty() {
                break;
            }
        }
        let token = |event| match event {
            Event::Token(id) => Some(id),
            _ => None,
        };
        inbox.try_iter().filter_map(token).collect()
    }

    /// The reply to a prompt of `prompt` tokens after a conversation that begins with the first
    /// `shared` of them.
    fn reply_after(
        tag: &str,
        (shared, prompt): (usize, usize),
        failing: Option<usize>,
    ) -> Vec<u32> {
        with_floor(tag, |floor| {
            let ids = |n: usize| (0..n).map(|i| (i * 37 % 250) as u32).collect::<Vec<_>>();
            let (mut first, _inbox) = ask(1, 1);
            first.ids = ids(shared);
            reply_with_a_refusal(floor, (first, _inbox), None);
            let (mut second, inbox) = ask(1, 100);
            second.ids = ids(prompt);
            reply_with_a_refusal(floor, (second, inbox), failing)
        })
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_page_copy_outlives_the_failed_step_after_it() {
        // 40 tokens fill part of a page, which the second conversation gets a copy of.
        let good = reply_after("copy", (40, 60), None);
        assert_eq!(reply_after("copy", (40, 60), Some(0)), good);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_piece_of_a_prompt_outlives_the_failed_step_after_it() {
        // The first step takes 64 tokens and picks none, so nothing waits for its work.
        let good = reply_after("piece", (1, 100), None);
        assert_eq!(reply_after("piece", (1, 100), Some(1)), good);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_repeated_step_gives_the_tokens_of_a_good_one() {
        let new = FIRST_WAIT + 10;
        let good = with_floor("good", |floor| {
            (floor.max_batch, floor.planned_batch, floor.good_batch) = (2, 2, 2);
            replies(floor, 4, new)
        });
        with_floor("again", |floor| {
            let steps = fail_steps(floor, true, |n, _| n > 2);
            assert_eq!(replies(floor, 4, new), good);
            after_the_try(&steps.borrow(), 2);
        });
        assert!(good.iter().all(|reply| reply.len() == new));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_step_is_repeated_once_at_most() {
        with_floor("once", |floor| {
            // The step of all four, the try for more, and its repetition.
            let steps = fail_steps(floor, true, |n, failures| n > 2 || failures == 2);
            replies(floor, 4, FIRST_WAIT + 10);
            let steps = steps.borrow();
            let repeated = after_the_try(&steps, 2);
            assert_eq!((steps[repeated], steps[repeated + 1].0), ((2, 2), 1));
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_step_that_fails_for_another_reason_is_not_repeated() {
        with_floor("other", |floor| {
            let steps = fail_steps(floor, false, |n, _| n > 2);
            replies(floor, 4, FIRST_WAIT + 10);
            let steps = steps.borrow();
            let (conversations, rows) = steps[after_the_try(&steps, 2)];
            // More than a token each: prompts are read again.
            assert!(rows > conversations);
        });
    }

    fn run_long_solo(tag: &str, solo: usize, keep_pages: bool) -> TestServer {
        // Slow steps, so that the two requests of a pair overlap.
        let s = start_srv(tag, 1, 16, solo, 60_000, 50);
        let c = &s.counters;
        let r = fan_out(s.addr, vec!["p1".into(), "p2".into()], 2);
        assert!(r.iter().all(|(st, _)| *st == 200) && c.paged_bytes.load(Relaxed) > 0);
        c.solo_released_bytes
            .store(usize::from(!keep_pages), Relaxed);
        let long = "x".repeat(140);
        let (st, sb) = exchange(s.addr, &long, 4);
        assert!(st == 200 && json(&sb)["usage"]["prompt_tokens"].as_u64().unwrap() > PAGE as u64);
        assert_eq!(c.solo_released_bytes.load(Relaxed) > 0, keep_pages);
        assert_eq!(exchange(s.addr, &format!("{long} more"), 4).0, 200);
        assert!(c.solo_cached_tokens.load(Relaxed) >= PAGE);
        s
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn oversized_solo_reuses_cache_across_turns() {
        let s = run_long_solo("osolo", 128, false);
        s.counters.paged_bytes.store(0, Relaxed);
        let r = fan_out(s.addr, vec!["p3".into(), "p4".into()], 2);
        assert!(r.iter().all(|(c, _)| *c == 200) && s.counters.paged_bytes.load(Relaxed) > 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_cache_of_a_long_chat_stays_within_the_plan() {
        let s = run_long_solo("oplan", 128, false);
        assert_eq!(s.counters.solo_capacity.load(Relaxed), 128 + PAGE);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn planned_long_solo_keeps_paged_buffers() {
        run_long_solo("psolo", 512, true);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn device_alive_absorbs_single_leftover_error() {
        let (mut a, mut b, mut calls) = ([false, true].into_iter(), [false, false].into_iter(), 0);
        assert!(probe_twice(|| a.next().unwrap()) && !probe_twice(|| b.next().unwrap()));
        assert!(probe_twice(|| (calls += 1, true).1) && calls == 1);
        let (base, _model) = tiny_model("alive");
        let ctx = &base.ctx;
        let src = UnifiedTensor::empty(ctx, &[4]);
        let dst = UnifiedTensor::empty(ctx, &[1]);
        base.engine.copy_tensor_slice(ctx, &src, 0, &dst, 0, 16);
        assert!(device_alive(ctx));
    }

    #[test]
    fn a_full_device_answers_and_a_broken_one_does_not() {
        let fault = |memory_refused| GpuFault {
            message: String::new(),
            memory_refused,
        };
        assert!(answers(Ok(true)) && answers(Err(fault(true))));
        assert!(!answers(Ok(false)) && !answers(Err(fault(false))));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_lost_device_is_not_alive() {
        let (base, _model) = tiny_model("lost");
        assert!(device_alive(&base.ctx));
        base.ctx.device.destroy();
        assert!(!device_alive(&base.ctx));
    }

    /// The memory stays full: every step is refused, whoever asks, until there is room again.
    #[test]
    #[ignore = "needs a GPU"]
    fn refusals_that_do_not_end_leave_the_server_running() {
        with_floor("full", |floor| {
            let expected = reply_with_a_refusal(floor, ask(0, 4), None);
            let full = Rc::new(Cell::new(true));
            let refusing = Rc::clone(&full);
            fail_steps(floor, true, move |_, _| refusing.get());
            for _ in 0..3 {
                let (asked, inbox) = ask(0, 4);
                let (mut waiting, mut running) = (VecDeque::from([asked]), Vec::new());
                floor.admit(&mut waiting, &mut running).unwrap();
                let fault = floor.step(&mut running).unwrap_err().to_string();
                floor.give_up(&mut waiting, &mut running, &fault).unwrap();
                assert!(running.is_empty() && waiting.is_empty());
                assert!(inbox
                    .try_iter()
                    .any(|event| matches!(event, Event::Failed(_))));
            }
            full.set(false);
            assert_eq!(reply_with_a_refusal(floor, ask(0, 4), None), expected);
        });
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn open_cache_budget_sizing() {
        let (base, model) = tiny_model("mem");
        let a = serve_args(&["--cache-gb", "0.000001"]);
        let p = try_run(&a, &base, &model, None, "t", defaults(), bind().0).unwrap();
        assert!(p.is_some() && base.ctx.pool.max_pooled_bytes() == 128 * MIB);
        let (w, f16) = (base.ctx.memory().live_bytes(), KvCacheDtype::F16);
        let served = served(&base, &model, true);
        let oc = |free, dt| {
            let room = Room {
                free,
                assumed: true,
                shared: false,
            };
            open_cache(&served, &room, w, None, 512, dt)
        };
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
