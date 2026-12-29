//! Many conversations at once: one thread owns the model and runs a step for all
//! of them together, and the thread of each connection makes the prompt and writes
//! the reply.
//!
//! A step holds the next token of every reply that runs and, beside them, a part
//! of the prompts that wait to be read. With a draft head it also holds the tokens
//! that the head proposes after each of them, and a reply goes on by as many as are
//! the ones it would have got anyway. The states at the end of a prompt and of a
//! reply stay in the cache ([`Conversations`]), so the next request of the same
//! conversation runs only what is new, and so does the first request of another one
//! that starts alike.

use super::drafting::{Curve, Drafted, Drafting};
use super::format::{ChatFormat, Piece, Prompted, ReplyReader, Schemas, SpecialTag};
use super::{
    fit_reply, send_api_error, ApiError, ApiResult, ChatRequest, IdGenerator, ReplyTransport,
    CLIENT_CHECK_TOKENS, QUEUE_DEPTH, REPLY_WRITE_TIMEOUT,
};
use crate::{unmet, Result};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{
    ComputeEngine, ReadbackError, TopAsk, TopRow, UnifiedTensor, WgpuContext,
};
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, Drafter, PagedModel, Part, Proposal, Refused, Sequence, Wanted,
};
use ferrotensor_loader::{ChatTemplate, Sampler, Tokenizer};
use std::collections::VecDeque;
use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a streamed reply may stay silent before the server sends an SSE
/// comment, which clients ignore and timeouts see as life. A client that waits
/// without a stream is looked at as often.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

/// A place among the requests that wait, free again when this is dropped.
struct Place(Arc<AtomicUsize>);

impl Place {
    /// One of `most` places, of which `taken` counts those in use; `None` when there is
    /// none.
    fn take(taken: &Arc<AtomicUsize>, most: usize) -> Option<Self> {
        let had = taken.fetch_add(1, Ordering::Relaxed);
        // One too many goes again at once.
        let place = Self(Arc::clone(taken));
        (had < most).then_some(place)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A request on its way to the model.
pub(super) struct Asked {
    /// Its place among those that wait, until it starts.
    place: Option<Place>,
    /// When it came.
    since: Instant,
    /// The prompt.
    ids: Vec<u32>,
    /// Where the turn of the reply starts in it.
    turn: Option<usize>,
    max_new: usize,
    sampler: Sampler,
    events: Sender<Event>,
    /// Set when nobody wants the rest of the reply.
    cancel: Arc<AtomicBool>,
}

/// What a request is told that finds every place taken.
const BUSY: &str = "the server is busy; try again";

/// What the model says about a request.
#[derive(Debug)]
enum Event {
    /// It has started, with this many tokens of the prompt from the cache.
    Started(usize),
    /// The next token of the reply.
    Token(u32),
    /// The reply is over.
    End(End),
    /// It cannot be answered.
    Failed(ApiError),
}

/// How a reply ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct End {
    /// Whether the time for it was over.
    pub(super) timed_out: bool,
    /// The proposals of the draft head that became tokens of the reply, and those that
    /// did not.
    pub(super) accepted: usize,
    pub(super) rejected: usize,
}

// ---------------------------------------------------------------------------
// The side of the connections

/// What the threads of the connections need to answer chat requests.
pub(super) struct Desk {
    queue: SyncSender<Asked>,
    /// The requests that wait, in the queue or with the model.
    waiting: Arc<AtomicUsize>,
    tokenizer: Arc<Tokenizer>,
    /// The released chat format of the model, or `None` when using a built-in template.
    format: Option<ChatFormat>,
    /// The auto-detected tokenizer template when `format` is `None`.
    builtin: Option<ChatTemplate>,
    /// The token that starts a turn, if the model has one.
    turn: Option<u32>,
    /// Qwen4 tagged reply marker tokens when using the Qwen4 chat template.
    qwen4_tags: Option<Vec<SpecialTag>>,
    /// The most positions of a conversation.
    context: usize,
    ids: IdGenerator,
}

impl Desk {
    pub(super) fn new(
        queue: SyncSender<Asked>,
        tokenizer: Arc<Tokenizer>,
        (format, builtin, turn): (Option<ChatFormat>, Option<ChatTemplate>, Option<u32>),
        context: usize,
        ids: IdGenerator,
    ) -> Self {
        Self {
            queue,
            waiting: Arc::default(),
            tokenizer,
            format,
            builtin,
            turn,
            qwen4_tags: None,
            context,
            ids,
        }
    }

    pub(super) fn with_qwen4(mut self, tags: Vec<SpecialTag>) -> Self {
        self.qwen4_tags = Some(tags);
        self
    }

    fn encode(&self, prompt: &str) -> ApiResult<Vec<u32>> {
        // A released template or the Qwen4 template writes the start token itself.
        let ids = match (&self.format, self.builtin, self.qwen4_tags.is_some()) {
            (Some(_), _, _) | (_, _, true) => self.tokenizer.encode_continuation(prompt),
            (None, Some(t), false) => self.tokenizer.encode_templated(t, prompt),
            (None, None, false) => self.tokenizer.encode(prompt),
        };
        ids.map_err(|e| ApiError::new(500, e))
    }

    /// Answers `request` on `stream`, from this thread, as the model goes on.
    pub(super) fn answer(&self, request: &ChatRequest, mut stream: TcpStream) -> io::Result<()> {
        stream.set_write_timeout(Some(REPLY_WRITE_TIMEOUT))?;
        let since = Instant::now();
        let Some(place) = Place::take(&self.waiting, QUEUE_DEPTH) else {
            return send_api_error(&mut stream, &ApiError::new(503, BUSY));
        };
        let fitted = self.encode(&request.prompt).and_then(|ids| {
            let max_new = fit_reply(self.context, ids.len(), request.max_tokens)?;
            Ok((ids, max_new))
        });
        let (ids, max_new) = match fitted {
            Ok(fitted) => fitted,
            Err(error) => return send_api_error(&mut stream, &error),
        };
        let prompt_tokens = ids.len();
        if prompt_tokens == 0 {
            let error = ApiError::invalid("the prompt encodes to no tokens");
            return send_api_error(&mut stream, &error);
        }
        let (events, replies) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let turn = self.turn.and_then(|t| ids.iter().rposition(|id| *id == t));
        let asked = Asked {
            place: Some(place),
            since,
            ids,
            turn,
            max_new,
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
            let error = match refused {
                TrySendError::Full(_) => ApiError::new(503, BUSY),
                TrySendError::Disconnected(_) => ApiError::new(500, "the server is shutting down"),
            };
            return send_api_error(&mut stream, &error);
        }
        let prompted = Prompted {
            text: request.prompt.clone(),
            schemas: request.tools.clone(),
        };
        let reader = match (&self.format, &self.qwen4_tags) {
            (Some(format), _) => format.reader(&prompted, &self.tokenizer),
            (None, Some(tags)) => {
                let schemas = request
                    .schemas
                    .clone()
                    .map(|s| Schemas::from_map(s.into_map()))
                    .unwrap_or_default();
                ReplyReader::tagged(&self.tokenizer, schemas, tags.clone())
            }
            (None, None) => ReplyReader::plain(&self.tokenizer),
        };
        let transport = ReplyTransport::open(&mut stream, request, self.ids.next());
        let written = transport.and_then(|transport| {
            let tokens = (prompt_tokens, max_new);
            write_reply(transport, reader, &replies, tokens, &cancel)
        });
        // Whatever ended the reply here ends it for the model.
        cancel.store(true, Ordering::Relaxed);
        written
    }
}

/// Writes a reply as its tokens come, until it is over or nobody reads it.
fn write_reply(
    mut transport: ReplyTransport<'_>,
    mut reader: ReplyReader,
    replies: &Receiver<Event>,
    (prompt_tokens, max_new): (usize, usize),
    cancel: &AtomicBool,
) -> io::Result<()> {
    let mut new_tokens = 0;
    loop {
        let event = match replies.recv_timeout(KEEP_ALIVE) {
            Ok(event) => event,
            Err(RecvTimeoutError::Timeout) => {
                transport.keep_alive();
                if transport.client_gone() {
                    log::debug!("the client left while it waited");
                    return Ok(());
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                Event::Failed(ApiError::new(500, "the model stopped"))
            }
        };
        let pieces = match event {
            Event::Started(cached) => {
                transport.cached_tokens = cached;
                continue;
            }
            Event::Token(id) => {
                new_tokens += 1;
                if new_tokens % CLIENT_CHECK_TOKENS == 0 && transport.client_gone() {
                    log::debug!("the client left during a reply");
                    return Ok(());
                }
                reader.push(id)
            }
            Event::End(end) => {
                match reader.finish() {
                    Ok(pieces) => deliver(&mut transport, pieces),
                    Err(e) => return transport.fail_with(&ApiError::new(500, e)),
                }
                transport.proposals = (end.accepted, end.rejected);
                return transport.finish(end.timed_out, prompt_tokens, new_tokens, max_new);
            }
            Event::Failed(error) => return transport.fail_with(&error),
        };
        match pieces {
            Ok(pieces) => deliver(&mut transport, pieces),
            Err(e) => return transport.fail_with(&ApiError::new(500, e)),
        }
        if transport.has_write_error() {
            return transport.finish(false, prompt_tokens, new_tokens, max_new);
        }
        if transport.stopped() {
            cancel.store(true, Ordering::Relaxed);
            return transport.finish(false, prompt_tokens, new_tokens, max_new);
        }
    }
}

fn deliver(transport: &mut ReplyTransport<'_>, pieces: Vec<Piece>) {
    for piece in pieces {
        match piece {
            Piece::Text(text) => {
                transport.push_text(&text);
            }
            Piece::Reasoning(text) => transport.push_reasoning(&text),
            Piece::Call { name, arguments } => transport.push_tool_call(name, arguments),
        }
    }
}

// ---------------------------------------------------------------------------
// The side of the model

/// How a [`Floor`] shares its steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shares {
    /// The most conversations that run at once.
    pub(super) conversations: usize,
    /// The most tokens of prompts in a step while replies run.
    pub(super) beside_replies: usize,
    /// How long a request may wait, and how long its prompt and its reply may take.
    pub(super) timeout: Duration,
}

/// A conversation that runs.
struct Running {
    asked: Asked,
    sequence: Sequence,
    /// Where its prompt parts from that of another conversation.
    branch: Option<usize>,
    /// Where the turn of the reply starts, for a model whose states cannot go back. The
    /// next prompt of the conversation often parts from this one right after that, since
    /// templates leave out the reasoning of earlier turns.
    turn: Option<usize>,
    /// The last token of the reply, which the next step runs.
    last: Option<u32>,
    new_tokens: usize,
    deadline: Option<Instant>,
    /// Whether it has a part in the step that runs.
    in_step: bool,
    /// What came of the proposals of the draft head.
    end: End,
}

impl Running {
    /// The tokens it has to run next: the rest of its prompt, or its last token.
    fn pending(&self) -> usize {
        match self.last {
            Some(_) => 1,
            None => self.asked.ids.len() - self.sequence.len(),
        }
    }

    /// The most proposals that can become tokens of the reply, beside the one that a
    /// step gives in any case.
    fn room(&self) -> usize {
        (self.asked.max_new - self.new_tokens).saturating_sub(1)
    }

    fn cancelled(&self) -> bool {
        self.asked.cancel.load(Ordering::Relaxed)
    }

    /// Tells the connection; a connection that is gone cancels the reply.
    fn tell(&self, event: Event) {
        if self.asked.events.send(event).is_err() {
            self.asked.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// The model and the conversations it runs.
pub(super) struct Floor<'a> {
    pub(super) model: &'a dyn PagedModel,
    pub(super) ctx: &'a WgpuContext,
    pub(super) engine: &'a ComputeEngine,
    pub(super) cache: Conversations,
    /// The ids that end a reply.
    pub(super) stop: Vec<u32>,
    pub(super) shares: Shares,
    /// Whether the states of prompts and replies are kept for later ones.
    pub(super) keep: bool,
    pub(super) vocab: usize,
    /// The count of f16 overflows seen so far (see
    /// [`ComputeEngine::coop_f16_overflows`]).
    pub(super) overflows: u32,
    /// How many proposals a step checks, for a model with a draft head.
    pub(super) drafting: Option<Drafting>,
}

/// The rows of the steps that [`Floor::warm_up`] runs after one of the largest number of
/// rows, whose buffers serve the others too: one for each kernel that the products of a
/// step are routed to by their rows.
const WARM_UP: [usize; 4] = [300, 40, 20, 4];

/// The rows of the steps that are timed for a model with a draft head.
const TIMED: [usize; 11] = [1, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512];

/// How often each is run; the shortest time counts.
const TIMED_RUNS: usize = 3;

impl Floor<'_> {
    /// Runs a few steps on tokens of no meaning, so that every kernel is compiled before
    /// the first request, and a model that this device cannot run is found out.
    ///
    /// # Errors
    /// What the device refuses.
    pub(super) fn warm_up(&mut self) -> Result<()> {
        let limits = self.cache.limits();
        let ids = vec![0; limits.chunk.min(limits.context)];
        let begin = self.cache.begin(self.engine, &ids, ids.len());
        let begin = begin.map_err(|e| format!("the cache has no room to warm up: {e:?}"))?;
        let mut sequence = begin.sequence;
        // The sequence stays where it is, so every step is its first.
        for rows in [ids.len()].into_iter().chain(WARM_UP).chain([1]) {
            let mut parts = [Part {
                sequence: &mut sequence,
                ids: &ids[..rows.min(ids.len())],
                logits: Wanted::Last,
            }];
            let ask = TopAsk {
                values: 1,
                temperature: 1.0,
            };
            let ctx = self.ctx;
            let ran = ctx.catch_errors(|| self.forward(&mut parts, &[ask]));
            ran.map_err(|e| {
                // The device's message goes over several lines.
                let lines = e.lines().map(str::trim).filter(|l| !l.is_empty());
                let e: Vec<&str> = lines.filter(|l| *l != "Caused by:").collect();
                unmet(format!(
                    "this device cannot run the model: {}",
                    e.join(": ")
                ))
            })??;
        }
        self.cache.finish(sequence);
        self.drafting = match self.model.drafter() {
            Some(drafter) if self.shares.conversations >= drafter.min_active_replies() => {
                Some(self.time(drafter)?)
            }
            _ => None,
        };
        Ok(())
    }

    /// Measures what steps and passes of `drafter` take on this device.
    fn time(&mut self, drafter: &dyn Drafter) -> Result<Drafting> {
        let (context, block) = (self.cache.limits().context, drafter.block());
        // As many sequences as may run at once and as the cache has room for.
        let mut sequences: Vec<Sequence> = Vec::new();
        while sequences.len() < self.shares.conversations {
            match self.cache.begin(self.engine, &[0], context.min(1 + block)) {
                Ok(begin) => sequences.push(begin.sequence),
                Err(_) => break,
            }
        }
        if !sequences.is_empty() {
            let ask = TopAsk {
                values: 1,
                temperature: 1.0,
            };
            let asks = vec![ask; sequences.len()];
            let mut parts: Vec<Part<'_>> = sequences
                .iter_mut()
                .map(|sequence| Part {
                    sequence,
                    ids: &[0],
                    logits: Wanted::Last,
                })
                .collect();
            self.forward(&mut parts, &asks)?;
            drop(parts);
            for sequence in &mut sequences {
                self.cache
                    .advance_model(self.model, self.engine, sequence, &[0])?;
            }
            self.model.clear_verification_scratch();
        }
        let (mut pass, most) = (Curve::default(), sequences.len());
        let min_replies = drafter.min_active_replies().max(1);
        let blocks = std::iter::successors(Some(1), |n| Some(2 * n));
        for n in blocks
            .take_while(|n| *n <= most)
            .filter(|n| *n >= min_replies)
        {
            let mut one = || {
                let mut blocks: Vec<_> = sequences[..n].iter_mut().map(|s| (s, 0)).collect();
                self.propose_for(drafter, &mut blocks).map(|_| ())
            };
            pass.add(n, shortest(&mut one)?);
        }
        for sequence in sequences {
            self.cache.finish(sequence);
        }
        let mut step = Curve::default();
        for rows in TIMED.into_iter().filter(|rows| *rows <= context) {
            let ids = vec![0; rows];
            let begin = self.cache.begin(self.engine, &ids, rows);
            let Ok(begin) = begin else {
                break;
            };
            let mut sequence = begin.sequence;
            let ask = TopAsk {
                values: 1,
                temperature: 1.0,
            };
            // Few rows are the last tokens of replies and their proposals, and all have
            // logits; many are parts of prompts.
            let (logits, asks) = if rows <= 64 {
                (Wanted::All, vec![ask; rows])
            } else {
                (Wanted::Last, vec![ask])
            };
            let mut one = || {
                let mut parts = [Part {
                    sequence: &mut sequence,
                    ids: &ids,
                    logits,
                }];
                self.forward(&mut parts, &asks).map(|_| ())
            };
            step.add(rows, shortest(&mut one)?);
            self.cache.finish(sequence);
        }
        log::debug!("a step by its rows: {step:?}; a pass of the draft head: {pass:?}");
        Ok(Drafting::new(step, pass))
    }

    /// Answers the requests of `asks` until its senders are gone. A step that fails ends
    /// the conversations that had a part in it, and the others go on.
    ///
    /// # Errors
    /// When the device is lost.
    pub(super) fn run(mut self, asks: &Receiver<Asked>) -> Result<()> {
        let ctx = self.ctx;
        let mut waiting: VecDeque<Asked> = VecDeque::new();
        let mut running: Vec<Running> = Vec::new();
        loop {
            if running.is_empty() && waiting.is_empty() {
                match asks.recv() {
                    Ok(asked) => waiting.push_back(asked),
                    Err(_) => return Ok(()),
                }
            }
            waiting.extend(asks.try_iter());
            self.admit(&mut waiting, &mut running)?;
            match ctx.catch_errors(|| self.step(&mut running)) {
                Ok(Ok(tokens)) => self.settle(&mut running, &tokens),
                Ok(Err(e)) => {
                    self.give_up(&mut running, &e.to_string(), e.is::<ReadbackError>())?
                }
                Err(e) => self.give_up(&mut running, &e, false)?,
            }
        }
    }

    /// Ends the conversations of a step that failed with `error`.
    ///
    /// # Errors
    /// `error`, when the device is `lost` or does not even give back a number.
    fn give_up(&mut self, running: &mut Vec<Running>, error: &str, lost: bool) -> Result<()> {
        self.model.clear_verification_scratch();
        let probe = || {
            let one = UnifiedTensor::from_u32(self.ctx, &[1], &[1]);
            pollster::block_on(one.to_vec(self.ctx))
        };
        if lost || !matches!(self.ctx.catch_errors(probe), Ok(Ok(_))) {
            return Err(error.into());
        }
        log::error!("a step failed, and its conversations end: {error}");
        let reason = error.lines().next().unwrap_or_default();
        let told = format!("the model could not go on with this conversation: {reason}");
        // Whoever made it fail had a part in it.
        let all = running.iter().all(|run| !run.in_step);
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

    /// Starts the cache anew with no more memory than the `bytes` it had, after the device
    /// refused it more: what it holds is not whole any more, so all conversations end.
    ///
    /// # Errors
    /// When that is too little for any conversation, or the device is lost.
    fn shrink(&mut self, running: &mut Vec<Running>, bytes: u64, error: &str) -> Result<()> {
        running.iter_mut().for_each(|run| run.in_step = true);
        self.give_up(running, error, false)?;
        let limits = CacheLimits {
            bytes,
            ..*self.cache.limits()
        };
        self.cache = Conversations::new(self.model, self.engine, limits)?;
        let context = self.cache.limits().context;
        log::error!("the cache stays at {bytes} bytes, for conversations of {context} tokens");
        Ok(())
    }

    /// Starts the requests that wait, in their order, as far as there is room, and turns
    /// away those that have waited for too long.
    ///
    /// # Errors
    /// When the cache cannot be made again after the device refused it memory.
    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) -> Result<()> {
        let limit = self.shares.timeout;
        waiting.retain(|asked| {
            let late = asked.since.elapsed() >= limit;
            if late {
                let told = format!("the server was too busy to start within {limit:?}; try again");
                // A connection that is gone needs no answer.
                let _ = asked.events.send(Event::Failed(ApiError::new(503, told)));
            }
            !late && !asked.cancel.load(Ordering::Relaxed)
        });
        while running.len() < self.shares.conversations {
            let Some(mut asked) = waiting.pop_front() else {
                return Ok(());
            };
            let total = asked.ids.len() + asked.max_new;
            // A block of the draft head goes past the last token.
            let block = self.model.drafter().map_or(0, Drafter::block);
            let (ctx, had) = (self.ctx, self.cache.bytes());
            let begin =
                ctx.catch_errors(|| self.cache.begin(self.engine, &asked.ids, total + block));
            let begin = match begin {
                Ok(begin) => begin,
                Err(e) => {
                    let told = "the GPU has no memory for this conversation";
                    let _ = asked.events.send(Event::Failed(ApiError::new(503, told)));
                    self.shrink(running, had, &e)?;
                    continue;
                }
            };
            let begin = match begin {
                Ok(begin) => begin,
                Err(Refused::Later) => {
                    waiting.push_front(asked);
                    return Ok(());
                }
                Err(Refused::TooLong(_)) => {
                    let error = ApiError::invalid(format!(
                        "a conversation of {total} tokens does not fit in the cache; see --cache-gb"
                    ))
                    .with_code("context_length_exceeded");
                    // A connection that is gone needs no answer.
                    let _ = asked.events.send(Event::Failed(error));
                    continue;
                }
            };
            let at = begin.sequence.len();
            // Its place is free for another one.
            asked.place = None;
            let run = Running {
                deadline: Instant::now().checked_add(self.shares.timeout),
                sequence: begin.sequence,
                branch: begin.branch,
                turn: asked
                    .turn
                    .filter(|turn| self.cache.has_states() && *turn > at),
                last: None,
                new_tokens: 0,
                in_step: false,
                end: End::default(),
                asked,
            };
            run.tell(Event::Started(run.sequence.len()));
            running.push(run);
        }
        Ok(())
    }

    /// The tokens every running conversation gets in the next step, 0 for one that
    /// waits.
    fn share_out(&self, running: &[Running]) -> Vec<usize> {
        let replies = running.iter().any(|r| r.last.is_some());
        let chunk = self.cache.limits().chunk;
        let mut left = if replies {
            self.shares.beside_replies.min(chunk)
        } else {
            chunk
        };
        running
            .iter()
            .map(|r| {
                if r.last.is_some() {
                    return 1;
                }
                let mut take = r.pending().min(left);
                // The states where prompts part are kept, so a step ends there.
                let at = r.sequence.len();
                for keep in [r.branch, r.turn].into_iter().flatten() {
                    if at < keep {
                        take = take.min(keep - at);
                    }
                }
                left -= take;
                take
            })
            .collect()
    }

    /// The proposals of `drafter` after the last tokens of `blocks`; none after a pass
    /// that overflowed.
    fn propose_for(
        &mut self,
        drafter: &dyn Drafter,
        blocks: &mut [(&mut Sequence, u32)],
    ) -> Result<Vec<Vec<Proposal>>> {
        let last: Vec<u32> = blocks.iter().map(|(_, id)| *id).collect();
        let out = self.cache.draft(drafter, self.engine, blocks)?;
        if out.is_empty() {
            return Ok(vec![Vec::new(); last.len()]);
        }
        let routed = self.engine.coop_matmul_active();
        let counter = self.engine.coop_overflow_counter().filter(|_| routed);
        let read: Vec<&UnifiedTensor> = out.iter().chain(counter).collect();
        let mut read = pollster::block_on(UnifiedTensor::read_many(self.ctx, &read))?;
        if counter.is_some() {
            let count = read
                .pop()
                .ok_or("missing cooperative-matrix overflow counter readback")?;
            let count = count
                .first()
                .ok_or("empty cooperative-matrix overflow counter readback")?
                .to_bits();
            if count != self.overflows {
                // Disable cooperative matrices so later steps stay in f32, discard
                // the draft pages touched by this pass, and drop its proposals.
                crate::coop_overflowed(self.engine, u64::from(count - self.overflows));
                self.overflows = count;
                self.cache.discard_draft(drafter, blocks);
                return Ok(vec![Vec::new(); last.len()]);
            }
        }
        Ok(drafter.choose(&last, &read))
    }

    /// The proposals that the next step checks for each of `running`, beside `beside` rows
    /// of prompts.
    fn propose(&mut self, running: &mut [Running], beside: usize) -> Result<Vec<Vec<Proposal>>> {
        let mut proposals = vec![Vec::new(); running.len()];
        let writes = |run: &Running| run.last.is_some() && !run.cancelled();
        let replies = running.iter().filter(|run| writes(run)).count();
        let (Some(drafter), Some(drafting)) = (self.model.drafter(), &mut self.drafting) else {
            return Ok(proposals);
        };
        if replies < drafter.min_active_replies() {
            return Ok(proposals);
        }
        let (mut who, mut blocks) = (Vec::new(), Vec::new());
        for (i, run) in running.iter_mut().enumerate() {
            if let Some(last) = run.last.filter(|_| writes(run) && run.room() > 0) {
                run.in_step = true;
                who.push(i);
                blocks.push((&mut run.sequence, last));
            }
        }
        if who.is_empty() || !drafting.pays(replies, beside) {
            return Ok(proposals);
        }
        let mut drafted = self.propose_for(drafter, &mut blocks)?;
        for (&i, proposals) in who.iter().zip(&mut drafted) {
            proposals.truncate(running[i].room());
        }
        let looked: Vec<Drafted<'_>> = who
            .iter()
            .zip(&drafted)
            .map(|(&i, proposals)| Drafted {
                proposals,
                greedy: running[i].asked.sampler.is_greedy(),
            })
            .collect();
        let picked = match &mut self.drafting {
            Some(drafting) => drafting.pick(&looked, (replies, beside)),
            None => Vec::new(),
        };
        for ((i, mut all), checked) in who.into_iter().zip(drafted).zip(picked) {
            all.truncate(checked);
            proposals[i] = all;
        }
        Ok(proposals)
    }

    /// Runs one step and samples the new tokens of every reply in it: the place of the
    /// conversation in `running`, and its tokens.
    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, Vec<u32>)>> {
        running.iter_mut().for_each(|run| run.in_step = false);
        let shares = self.share_out(running);
        let prompts = running
            .iter()
            .zip(&shares)
            .filter(|(r, _)| r.last.is_none());
        let beside = prompts.map(|(_, share)| share).sum();
        let start = Instant::now();
        let before = self.ctx.gpu_counters();
        let proposals = self.propose(running, beside)?;
        let drafted = start.elapsed();
        // The ids that each conversation runs: a part of its prompt, or its last token and
        // the proposals after it.
        let mut runs: Vec<(usize, Vec<u32>, Wanted)> = Vec::new();
        for (i, (run, share)) in running.iter().zip(shares).enumerate() {
            if share == 0 || run.cancelled() {
                continue;
            }
            runs.push(match run.last {
                Some(last) => {
                    let ids = std::iter::once(last).chain(proposals[i].iter().map(|p| p.id));
                    (i, ids.collect(), Wanted::All)
                }
                None => {
                    let (at, prompt) = (run.sequence.len(), &run.asked.ids);
                    let ends = at + share == prompt.len();
                    let logits = if ends { Wanted::Last } else { Wanted::None };
                    (i, prompt[at..at + share].to_vec(), logits)
                }
            });
        }
        if runs.is_empty() {
            return Ok(Vec::new());
        }
        let rows = |(_, ids, logits): &(usize, Vec<u32>, Wanted)| match logits {
            Wanted::None => 0,
            Wanted::Last => 1,
            Wanted::All => ids.len(),
        };
        let mut asks = Vec::new();
        for run in &runs {
            // A sampler that needs the whole row gets it below.
            let ask = running[run.0].asked.sampler.ask().unwrap_or(TopAsk {
                values: 1,
                temperature: 1.0,
            });
            asks.resize(asks.len() + rows(run), ask);
        }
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
        let (logits, tops) = self.forward(&mut parts, &asks)?;
        drop(parts);
        let checked: usize = proposals.iter().map(Vec::len).sum();
        let gpu = self.ctx.gpu_counters().since(&before);
        log::debug!(
            "step: {} parts, {beside} rows of prompts, {checked} proposals, {} rows of logits; {:.1} ms, {:.1} of them for the proposals; {:?} pages held of {:?}; {} dispatches, {} submits, {} readbacks",
            runs.len(),
            asks.len(),
            start.elapsed().as_secs_f64() * 1e3,
            drafted.as_secs_f64() * 1e3,
            self.cache.book().held(),
            self.cache.book().pages(),
            gpu.dispatches,
            gpu.submits,
            gpu.readbacks,
        );
        let mut tokens = Vec::with_capacity(runs.len());
        let mut row = 0;
        for one in &runs {
            let (i, ids, wanted) = one;
            let run = &mut running[*i];
            let rows = row..row + rows(one);
            row = rows.end;
            if *wanted != Wanted::All {
                self.cache.advance(&mut run.sequence, ids);
            }
            if rows.is_empty() {
                continue;
            }
            // A proposal was right when it is what its row gives, and then the next row
            // is one of the reply too.
            let mut new = Vec::new();
            for (r, row) in rows.enumerate() {
                let id = self.token(&mut run.asked.sampler, (logits.as_ref(), &tops), row)?;
                new.push(id);
                if ids.get(r + 1) != Some(&id) || self.stop.contains(&id) {
                    break;
                }
            }
            if *wanted == Wanted::All {
                if let Err(e) = self.cache.advance_model(
                    self.model,
                    self.engine,
                    &mut run.sequence,
                    &ids[..new.len()],
                ) {
                    self.model.clear_verification_scratch();
                    return Err(e.into());
                }
                let checked = &proposals[*i];
                let right = new.len() - 1;
                run.end.accepted += right;
                run.end.rejected += checked.len() - right;
                if let Some(drafting) = self.drafting.as_mut().filter(|_| !checked.is_empty()) {
                    // A reply that ends says nothing about the proposals after its end.
                    let ended = new.last().is_some_and(|id| self.stop.contains(id));
                    let looked = if ended { right } else { checked.len() };
                    let checked = Drafted {
                        proposals: &checked[..looked],
                        greedy: run.asked.sampler.is_greedy(),
                    };
                    drafting.learn(checked, right);
                }
            }
            tokens.push((*i, new));
        }
        self.model.clear_verification_scratch();
        Ok(tokens)
    }

    /// The token that `sampler` draws from row `row` of a step's logits, given the best of
    /// every row.
    fn token(
        &self,
        sampler: &mut Sampler,
        (logits, tops): (Option<&Tensor>, &[Option<TopRow>]),
        row: usize,
    ) -> Result<u32> {
        let top = tops.get(row).and_then(Option::as_ref);
        let top = top.filter(|_| sampler.ask().is_some());
        match top.and_then(|top| sampler.sample_top(top, self.vocab)) {
            Some(id) => Ok(id),
            None => Ok(sampler.sample(&self.whole_row(logits, row)?)),
        }
    }

    /// The forward pass of `parts`: the logits of the parts that want them, and the best
    /// of every row.
    fn forward(
        &mut self,
        parts: &mut [Part<'_>],
        asks: &[TopAsk],
    ) -> Result<(Option<Tensor>, Vec<Option<TopRow>>)> {
        loop {
            let logits = self.cache.run(self.model, self.engine, parts)?;
            let cap = self.model.logit_cap();
            let top = logits
                .as_ref()
                .map(|l| self.engine.top_logits(self.ctx, &l.data, asks, cap))
                .transpose()?;
            let routed = self.engine.coop_matmul_active();
            let counter = self.engine.coop_overflow_counter().filter(|_| routed);
            let read: Vec<&UnifiedTensor> = top.iter().chain(counter).collect();
            let mut read = pollster::block_on(UnifiedTensor::read_many(self.ctx, &read))?;
            if counter.is_some() {
                let count = read
                    .pop()
                    .ok_or("missing cooperative-matrix overflow counter readback")?;
                let count = count
                    .first()
                    .ok_or("empty cooperative-matrix overflow counter readback")?
                    .to_bits();
                if count != self.overflows {
                    // The step wrote what it could not compute; run again on the f32
                    // kernels, it writes the same places.
                    crate::coop_overflowed(self.engine, u64::from(count - self.overflows));
                    self.overflows = count;
                    continue;
                }
            }
            let tops = read.pop().map(|words| TopRow::parse(&words));
            return Ok((logits, tops.unwrap_or_default()));
        }
    }

    /// Row `row` of `logits`, on the host.
    fn whole_row(&self, logits: Option<&Tensor>, row: usize) -> Result<Vec<f32>> {
        let logits = logits.ok_or("a step without logits has no row to sample from")?;
        let row = u32::try_from(row)?;
        let one = Tensor::gather_rows(logits, &[row], self.engine)
            .ok_or("the logits of a step cannot be gathered")?;
        let mut values = pollster::block_on(one.data.to_vec(self.ctx))?;
        if let Some(cap) = self.model.logit_cap() {
            values.iter_mut().for_each(|x| *x = cap * (*x / cap).tanh());
        }
        ferrotensor_graph::qwen4::reject_nan_logits(&values).map_err(|e| e.0)?;
        Ok(values)
    }

    /// Looks at the conversations after a step: keeps the states worth keeping, sends the
    /// new `tokens`, and ends what is over.
    fn settle(&mut self, running: &mut Vec<Running>, tokens: &[(usize, Vec<u32>)]) {
        for (i, ids) in tokens {
            let run = &mut running[*i];
            // A state that cannot go back serves the next prompt from the start of this
            // turn, where it is kept below, and hardly ever from here.
            let kept = self.cache.has_states() && run.asked.turn.is_some();
            if run.last.is_none() && self.keep && !kept {
                self.cache.keep(self.engine, &run.sequence);
            }
            run.last = ids.last().copied();
        }
        let mut new = tokens.iter().peekable();
        let mut i = 0;
        running.retain_mut(|run| {
            let ids = new.next_if(|(at, _)| *at == i).map(|(_, ids)| ids);
            i += 1;
            if run.branch == Some(run.sequence.len()) && self.keep {
                self.cache.keep_branch(self.engine, &run.sequence);
                run.branch = None;
            }
            if run.turn == Some(run.sequence.len()) && self.keep {
                self.cache.keep(self.engine, &run.sequence);
                run.turn = None;
            }
            let mut over = false;
            for id in ids.into_iter().flatten() {
                if self.stop.contains(id) {
                    over = true;
                    break;
                }
                run.tell(Event::Token(*id));
                run.new_tokens += 1;
                over = run.new_tokens == run.asked.max_new;
            }
            let late = !over && run.deadline.is_some_and(|at| Instant::now() >= at);
            run.end.timed_out = late && run.last.is_some();
            if over || run.end.timed_out {
                run.tell(Event::End(run.end));
            } else if late {
                let limit = self.shares.timeout;
                let told = format!("the prompt was not read within {limit:?}; try again");
                run.tell(Event::Failed(ApiError::new(503, told)));
            } else if !run.cancelled() {
                return true;
            }
            // What is there is worth keeping also when the client left: it may ask again.
            if self.keep {
                self.cache.keep(self.engine, &run.sequence);
            }
            self.cache.finish(std::mem::take(&mut run.sequence));
            false
        });
    }
}

/// The shortest of a few runs of `one`, in seconds.
fn shortest(one: &mut dyn FnMut() -> Result<()>) -> Result<f64> {
    let mut best = f64::INFINITY;
    for _ in 0..TIMED_RUNS {
        let start = Instant::now();
        one()?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    Ok(best)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use ferrotensor_backend::{wgpu, DType};
    use ferrotensor_graph::paged::{LayerShape, StateShape, Step};
    use std::cell::Cell;
    use std::ops::Range;

    const VOCAB: usize = 40;
    const BLOCK: usize = 8;
    const STOP: u32 = 3;

    /// How a step fails: the model says so, the device refuses something, or a
    /// cooperative-matrix staging tile overflows `f16` (in the main or draft pass).
    #[derive(Clone, Copy)]
    enum Fault {
        Said,
        Device,
        CoopOverflow,
        DraftCoopOverflow,
    }

    /// A model whose next token depends on the last one and its position alone, and a
    /// draft head that knows it but is wrong at every sixth position.
    struct Known {
        ctx: Arc<WgpuContext>,
        /// Whether it has a layer that keeps a state of the whole sequence.
        states: bool,
        head: bool,
        min_replies: usize,
        /// The step that fails, and how.
        fault: Option<(usize, Fault)>,
        steps: Cell<usize>,
        passes: Cell<usize>,
    }

    fn logits_with_state(id: u32, position: u32, state_hash: u32) -> Vec<f32> {
        let mut s = (u64::from(id) << 32 | u64::from(position)) ^ (u64::from(state_hash) << 16);
        let mut next = || {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) % 1000) as f32 / 100.0
        };
        next();
        (0..VOCAB).map(|_| next()).collect()
    }

    fn fold_state(acc: u32, id: u32) -> u32 {
        acc.wrapping_mul(16_777_619) ^ id.wrapping_add(0x9e37_79b9)
    }

    fn logits(id: u32, position: u32) -> Vec<f32> {
        logits_with_state(id, position, 0)
    }

    impl PagedModel for Known {
        fn device(&self) -> &Arc<WgpuContext> {
            &self.ctx
        }

        fn layer_shapes(&self) -> std::result::Result<Vec<LayerShape>, String> {
            Ok(vec![LayerShape {
                heads: 1,
                kv_heads: 1,
                head_dim: 8,
                window: None,
                device: 0,
                draft: false,
                page_aux_f32: 0,
                aux_group_tokens: 0,
            }])
        }

        fn state_shapes(&self) -> Vec<StateShape> {
            let shape = StateShape { values: [4, 8] };
            self.states.then_some(shape).into_iter().collect()
        }

        fn forward_step(
            &self,
            engine: &ComputeEngine,
            ids: &[u32],
            step: Step<'_>,
            outputs: &[u32],
        ) -> std::result::Result<Tensor, String> {
            self.steps.set(self.steps.get() + 1);
            let mut poisoned = false;
            match self.fault.filter(|(step, _)| *step == self.steps.get()) {
                Some((_, Fault::Said)) => return Err("this step is not to be".to_string()),
                Some((_, Fault::Device)) => {
                    // No buffer can be mapped for reading and be of storage.
                    let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE;
                    let _refused = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: None,
                        size: 4,
                        usage,
                        mapped_at_creation: false,
                    });
                }
                Some((_, Fault::CoopOverflow)) => {
                    if engine.coop_quant_active() {
                        let counter = engine
                            .coop_overflow_counter()
                            .expect("active coop engine has overflow counter");
                        self.ctx
                            .queue
                            .write_buffer(counter.buffer(), 0, &1u32.to_le_bytes());
                        poisoned = true;
                    }
                }
                Some((_, Fault::DraftCoopOverflow)) | None => {}
            }
            // When stateful, read the prior recurrent state from `span.from`, fold
            // every token of the span into it, and write the updated state (or NaN
            // on overflow) to `span.to`. Any repeat bug that reads a spoiled `from`
            // produces NaN/wrong logits immediately.
            let mut row_states = vec![0u32; ids.len()];
            let mut spoiled = vec![false; ids.len()];
            if self.states {
                let st = step.state(0)?;
                let state_buf = &st.state[0];
                let width = state_buf.shape[1];
                let host =
                    pollster::block_on(state_buf.to_vec(&self.ctx)).map_err(|e| e.to_string())?;
                let mut cursor = 0usize;
                for span in st.rows.spans() {
                    let (mut acc, bad) = match span.from {
                        None => (1u32, false),
                        Some(from) => {
                            let val = host[from as usize * width];
                            if val.is_nan() {
                                (0u32, true)
                            } else {
                                (val.to_bits(), false)
                            }
                        }
                    };
                    for r in 0..span.rows {
                        acc = fold_state(acc, ids[cursor + r]);
                        row_states[cursor + r] = acc;
                        spoiled[cursor + r] = bad;
                    }
                    let word = if poisoned || bad {
                        f32::NAN.to_bits()
                    } else {
                        acc
                    };
                    self.ctx.queue.write_buffer(
                        state_buf.buffer(),
                        (span.to as usize * width * 4) as u64,
                        &word.to_le_bytes(),
                    );
                    cursor += span.rows;
                }
            }
            let row = |row: &u32| {
                let idx = *row as usize;
                if poisoned || spoiled[idx] {
                    vec![f32::NAN; VOCAB]
                } else {
                    logits_with_state(ids[idx], step.positions[idx], row_states[idx])
                }
            };
            // A step without logits still gives a tensor.
            let rows = if outputs.is_empty() { &[0] } else { outputs };
            let values: Vec<f32> = rows.iter().flat_map(row).collect();
            let values = UnifiedTensor::new(&self.ctx, &values, &[1, rows.len(), VOCAB]);
            Ok(Tensor::frozen(self.ctx.clone(), values))
        }

        fn drafter(&self) -> Option<&dyn Drafter> {
            self.head.then_some(self)
        }
    }

    impl Drafter for Known {
        fn block(&self) -> usize {
            BLOCK
        }

        fn min_active_replies(&self) -> usize {
            self.min_replies
        }

        fn layers(&self) -> Range<usize> {
            0..1
        }

        fn draft_step(
            &self,
            engine: &ComputeEngine,
            last: &[u32],
            step: Step<'_>,
        ) -> std::result::Result<Vec<UnifiedTensor>, String> {
            self.passes.set(self.passes.get() + 1);
            assert_eq!(step.positions.len(), last.len() * BLOCK);
            if let Some((_, Fault::DraftCoopOverflow)) =
                self.fault.filter(|(pass, _)| *pass == self.passes.get())
            {
                if engine.coop_quant_active() {
                    let layer = step.layer(0);
                    let head_dim = 8usize;
                    let nan_bytes: Vec<u8> =
                        (0..head_dim).flat_map(|_| f32::NAN.to_le_bytes()).collect();
                    for span in layer.rows.spans() {
                        for r in 0..span.rows {
                            let pos = span.position + r;
                            let page_idx = pos / ferrotensor_backend::PAGE - span.first_page;
                            let place = span.pages[page_idx] as usize;
                            let in_page = pos % ferrotensor_backend::PAGE;
                            let off = ((place * ferrotensor_backend::PAGE + in_page) * head_dim * 4)
                                as u64;
                            self.ctx
                                .queue
                                .write_buffer(layer.cache.key.buffer(), off, &nan_bytes);
                            self.ctx.queue.write_buffer(
                                layer.cache.value.buffer(),
                                off,
                                &nan_bytes,
                            );
                        }
                    }
                    let counter = engine
                        .coop_overflow_counter()
                        .expect("active coop engine has overflow counter");
                    self.ctx
                        .queue
                        .write_buffer(counter.buffer(), 0, &1u32.to_le_bytes());
                }
            } else if matches!(self.fault, Some((1, Fault::DraftCoopOverflow)))
                && self.passes.get() == 2
            {
                let layer = step.layer(0);
                let head_dim = 8usize;
                for buf in [&layer.cache.key, &layer.cache.value] {
                    let vals =
                        pollster::block_on(buf.to_vec(&self.ctx)).map_err(|e| e.to_string())?;
                    for span in layer.rows.spans() {
                        let page_idx = span.position / ferrotensor_backend::PAGE - span.first_page;
                        let place = span.pages[page_idx] as usize;
                        let in_page = span.position % ferrotensor_backend::PAGE;
                        let start = (place * ferrotensor_backend::PAGE + in_page) * head_dim;
                        let end = (place + 1) * ferrotensor_backend::PAGE * head_dim;
                        for &v in &vals[start..end] {
                            assert!(
                                v == 0.0,
                                "draft tail slot still poisoned ({v}) after discard_draft"
                            );
                        }
                    }
                }
            }
            let at = step.positions.iter().step_by(BLOCK).map(|p| *p as f32);
            let at: Vec<f32> = at.collect();
            Ok(vec![UnifiedTensor::new(&self.ctx, &at, &[at.len()])])
        }

        fn choose(&self, last: &[u32], read: &[Vec<f32>]) -> Vec<Vec<Proposal>> {
            let block = |(&last, &at): (&u32, &f32)| {
                let mut id = last;
                (at as u32..at as u32 + BLOCK as u32 - 1)
                    .map(|position| {
                        let row = logits(id, position);
                        let best = (0..VOCAB).max_by(|a, b| row[*a].total_cmp(&row[*b]));
                        id = best.unwrap_or(0) as u32;
                        if position % 6 == 0 {
                            id = (id + 1) % VOCAB as u32;
                        }
                        Proposal { id, sure: 0.95 }
                    })
                    .collect()
            };
            last.iter().zip(&read[0]).map(block).collect()
        }
    }

    fn floor<'a>(model: &'a Known, ctx: &'a WgpuContext, engine: &'a ComputeEngine) -> Floor<'a> {
        let limits = CacheLimits {
            bytes: 16 << 20,
            context: 1000,
            chunk: 256,
            dtype: DType::FP32,
            max_states: None,
        };
        Floor {
            model,
            ctx,
            engine,
            cache: Conversations::new(model, engine, limits).expect("a cache"),
            stop: vec![STOP],
            shares: Shares {
                conversations: 4,
                beside_replies: 64,
                timeout: Duration::from_secs(60),
            },
            keep: true,
            vocab: VOCAB,
            overflows: 0,
            drafting: None,
        }
    }

    /// The replies to some requests that come at once, how each ended, and the steps and
    /// passes that it took.
    fn replies(
        (ctx, engine): (&Arc<WgpuContext>, &ComputeEngine),
        head: bool,
    ) -> (Vec<(Vec<u32>, End)>, usize, usize) {
        let model = Known {
            ctx: ctx.clone(),
            states: false,
            head,
            min_replies: 1,
            fault: None,
            steps: Cell::new(0),
            passes: Cell::new(0),
        };
        let mut floor = floor(&model, ctx, engine);
        floor.warm_up().expect("it runs");
        assert_eq!(floor.drafting.is_some(), head);
        if head {
            // Rows that cost almost nothing, so that the proposals are checked on any
            // device.
            let mut step = Curve::default();
            step.add(1, 0.01);
            step.add(512, 0.02);
            floor.drafting = Some(Drafting::new(step, Curve::default()));
        }
        model.steps.set(0);
        model.passes.set(0);
        let (queue, asks) = mpsc::sync_channel(64);
        // Greedy replies and drawn ones, some that end early and some of one token.
        let ask = |(prompt, max_new, temperature, top_k): (usize, usize, f32, usize)| {
            let (events, replies) = mpsc::channel();
            let ids = (0..prompt).map(|i| (i * 7 % VOCAB) as u32).collect();
            let asked = Asked {
                place: None,
                since: Instant::now(),
                ids,
                turn: None,
                max_new,
                sampler: Sampler::new(temperature, top_k, 0.9, Some(prompt as u64)),
                events,
                cancel: Arc::new(AtomicBool::new(false)),
            };
            assert!(queue.try_send(asked).is_ok());
            replies
        };
        let waiting = [
            (5, 60, 0.0, 0),
            (130, 1, 0.0, 0),
            (300, 60, 0.0, 0),
            (1, 60, 0.7, 0),
            (41, 2, 0.0, 0),
            (77, 60, 0.7, 5),
            (128, 17, 0.0, 0),
            (9, 60, 1.5, 0),
        ]
        .map(ask);
        drop(queue);
        floor.run(&asks).expect("the replies");
        let said = waiting.map(|events| {
            let (mut ids, mut end) = (Vec::new(), None);
            for event in events {
                assert!(end.is_none(), "nothing comes after the end");
                match event {
                    Event::Started(_) => assert!(ids.is_empty()),
                    Event::Token(id) => ids.push(id),
                    Event::End(e) => end = Some(e),
                    Event::Failed(e) => panic!("{e:?}"),
                }
            }
            (ids, end.expect("an end"))
        });
        (said.to_vec(), model.steps.get(), model.passes.get())
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn replies_are_the_same_with_a_draft_head_and_take_fewer_steps() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let (alone, steps, passes) = replies((&ctx, &engine), false);
        assert_eq!(passes, 0);
        let (drafted, fewer, passes) = replies((&ctx, &engine), true);
        let most = [60, 1, 60, 60, 2, 60, 17, 60];
        let (mut accepted, mut rejected) = (0, 0);
        for (i, ((one, _), (two, end))) in alone.iter().zip(&drafted).enumerate() {
            assert_eq!(one, two, "request {i}");
            assert!(one.len() <= most[i], "request {i}: {}", one.len());
            assert!(!one.contains(&STOP));
            assert!(end.accepted < one.len().max(1), "request {i}: {end:?}");
            accepted += end.accepted;
            rejected += end.rejected;
        }
        // Some replies end by themselves and some at their limit.
        assert!(alone.iter().zip(most).any(|((ids, _), n)| ids.len() < n));
        assert!(alone.iter().zip(most).any(|((ids, _), n)| ids.len() == n));
        assert!(accepted > 60 && rejected > 0, "{accepted} {rejected}");
        assert!(
            passes > 0 && fewer < steps,
            "{fewer} steps and {passes} passes, not {steps} steps"
        );
    }

    /// Two turns of a conversation whose template shows a reply without the tokens that
    /// opened it, as those of reasoning models do.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_state_that_cannot_go_back_is_kept_where_the_next_prompt_parts() {
        const TURN: u32 = 7;
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        for (states, turn, found) in [(true, true, 500), (true, false, 0), (false, true, 501)] {
            let model = Known {
                ctx: ctx.clone(),
                states,
                head: false,
                min_replies: 1,
                fault: None,
                steps: Cell::new(0),
                passes: Cell::new(0),
            };
            let (queue, asks) = mpsc::sync_channel(4);
            let found_by = move |queue: SyncSender<Asked>| {
                let ask = |ids: Vec<u32>| -> Vec<Event> {
                    let (events, replies) = mpsc::channel();
                    let at = ids.iter().rposition(|id| *id == TURN);
                    let asked = Asked {
                        place: None,
                        since: Instant::now(),
                        ids,
                        turn: at.filter(|_| turn),
                        max_new: 5,
                        sampler: Sampler::new(0.0, 0, 1.0, None),
                        events,
                        cancel: Arc::new(AtomicBool::new(false)),
                    };
                    assert!(queue.try_send(asked).is_ok());
                    replies.iter().collect()
                };
                let start: Vec<u32> = (0..500).map(|i| 8 + i % 30).collect();
                let open = [TURN, 1, 2];
                // The second prompt has a reply without what opened it, and more.
                let prompts = [
                    [&start[..], &open].concat(),
                    [&start[..], &[TURN, 20, 21], &open].concat(),
                ];
                prompts.map(|prompt| match ask(prompt).first() {
                    Some(Event::Started(kept)) => *kept,
                    other => panic!("{other:?}"),
                })
            };
            let kept = std::thread::scope(|scope| {
                let asking = scope.spawn(move || found_by(queue));
                floor(&model, &ctx, &engine)
                    .run(&asks)
                    .expect("the replies");
                asking.join().expect("both replies")
            });
            assert_eq!(kept, [0, found], "states {states}, turn {turn}");
        }
    }

    /// What becomes of a request that has a prompt of so many tokens: the tokens of its
    /// reply, or the status and the message of its error.
    type Outcome = std::result::Result<usize, (u16, String)>;

    /// Sends a request to `queue` for each of `prompts`, all at once.
    fn send(queue: &SyncSender<Asked>, prompts: &[usize]) -> Vec<Receiver<Event>> {
        let ask = |&prompt: &usize| {
            let (events, replies) = mpsc::channel();
            let asked = Asked {
                place: None,
                since: Instant::now(),
                ids: (0..prompt).map(|i| (i * 7 % 30 + 8) as u32).collect(),
                turn: None,
                max_new: 4,
                sampler: Sampler::new(0.0, 0, 1.0, None),
                events,
                cancel: Arc::new(AtomicBool::new(false)),
            };
            assert!(queue.try_send(asked).is_ok());
            replies
        };
        prompts.iter().map(ask).collect()
    }

    fn outcome(events: &Receiver<Event>) -> Outcome {
        let mut tokens = 0;
        for event in events {
            match event {
                Event::Started(_) => {}
                Event::Token(_) => tokens += 1,
                Event::End(_) => return Ok(tokens),
                Event::Failed(e) => return Err((e.status, e.message)),
            }
        }
        panic!("the reply has no end");
    }

    fn known(ctx: &Arc<WgpuContext>, fault: Option<(usize, Fault)>) -> Known {
        Known {
            ctx: ctx.clone(),
            states: true,
            head: false,
            min_replies: 1,
            fault,
            steps: Cell::new(0),
            passes: Cell::new(0),
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_step_that_fails_ends_its_conversations_and_no_others() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        for fault in [Fault::Said, Fault::Device] {
            // The first step reads 256 tokens of the first prompt and none of the second.
            let model = known(&ctx, Some((1, fault)));
            let (queue, asks) = mpsc::sync_channel(4);
            let first = send(&queue, &[300, 310]);
            let replies = std::thread::spawn(move || {
                let first: Vec<Outcome> = first.iter().map(outcome).collect();
                let later = outcome(&send(&queue, &[20])[0]);
                (first, later)
            });
            let ran = floor(&model, &ctx, &engine).run(&asks);
            ran.expect("the server goes on");
            let (first, later) = replies.join().expect("the replies");
            let (status, told) = first[0].clone().expect_err("it had a part in the step");
            assert_eq!(status, 500);
            assert!(told.starts_with("the model could not go on"), "{told}");
            assert!(first[1].is_ok(), "{:?}", first[1]);
            assert!(later.is_ok(), "{later:?}");
        }
        // Without its device a server ends, and says why.
        let model = known(&ctx, None);
        let mut floor = floor(&model, &ctx, &engine);
        let ended = floor.give_up(&mut Vec::new(), "the device is gone", true);
        assert_eq!(
            ended.expect_err("no device").to_string(),
            "the device is gone"
        );
        floor
            .give_up(&mut Vec::new(), "a passing fault", false)
            .expect("it lives");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_cache_that_gets_no_more_memory_goes_on_with_what_it_had() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = known(&ctx, None);
        let mut floor = floor(&model, &ctx, &engine);
        let (queue, asks) = mpsc::sync_channel(4);
        let running_one = send(&queue, &[40]);
        let (mut waiting, mut running) = (VecDeque::new(), Vec::new());
        waiting.extend(asks.try_iter());
        floor.admit(&mut waiting, &mut running).expect("room");
        assert_eq!(running.len(), 1);
        let had = 1 << 20;
        floor
            .shrink(&mut running, had, "no memory")
            .expect("a smaller cache");
        assert!(running.is_empty());
        assert_eq!(outcome(&running_one[0]).expect_err("it ran").0, 500);
        assert_eq!(floor.cache.limits().bytes, had);
        let next = send(&queue, &[300, 20]);
        drop(queue);
        floor.run(&asks).expect("the replies");
        assert!(next.iter().map(outcome).all(|outcome| outcome.is_ok()));
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn requests_that_wait_or_are_read_for_too_long_end_with_an_error() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let model = known(&ctx, None);
        let run = |timeout: Duration, prompts: &[usize]| {
            let (queue, asks) = mpsc::sync_channel(4);
            let replies = send(&queue, prompts);
            drop(queue);
            let mut floor = floor(&model, &ctx, &engine);
            floor.shares.timeout = timeout;
            floor.shares.conversations = 1;
            floor.run(&asks).expect("the replies");
            replies.iter().map(outcome).collect::<Vec<_>>()
        };
        // No time at all: none of them even starts.
        for outcome in run(Duration::ZERO, &[5, 6]) {
            let (status, told) = outcome.expect_err("it waited");
            assert_eq!(status, 503);
            assert!(told.starts_with("the server was too busy"), "{told}");
        }
        assert!(run(Duration::from_secs(60), &[5, 6])
            .iter()
            .all(Outcome::is_ok));
        // A prompt in several steps, of which the first takes longer than there is.
        let (queue, asks) = mpsc::sync_channel(4);
        let replies = send(&queue, &[900]);
        drop(queue);
        let mut floor = floor(&model, &ctx, &engine);
        let (mut waiting, mut running) = (VecDeque::new(), Vec::new());
        waiting.extend(asks.try_iter());
        floor.admit(&mut waiting, &mut running).expect("room");
        running[0].deadline = Some(Instant::now());
        let tokens = floor.step(&mut running).expect("a step");
        floor.settle(&mut running, &tokens);
        assert!(running.is_empty());
        let (status, told) = outcome(&replies[0]).expect_err("it was not read");
        assert_eq!(status, 503);
        assert!(told.starts_with("the prompt was not read"), "{told}");
    }

    #[test]
    fn every_request_that_waits_has_one_of_so_many_places() {
        let taken = Arc::new(AtomicUsize::new(0));
        let mut places: Vec<Place> = (0..3).filter_map(|_| Place::take(&taken, 3)).collect();
        assert_eq!((places.len(), taken.load(Ordering::Relaxed)), (3, 3));
        assert!(Place::take(&taken, 3).is_none());
        // One starts or gives up, and there is room for another.
        places.pop();
        assert!(Place::take(&taken, 3).is_some_and(|_| Place::take(&taken, 3).is_none()));
        drop(places);
        assert_eq!(taken.load(Ordering::Relaxed), 0);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn drafter_min_active_replies_skips_one_user_and_drafts_for_two() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let run_case = |prompts: &[usize], head: bool, min_replies: usize| {
            let model = Known {
                ctx: ctx.clone(),
                states: false,
                head,
                min_replies,
                fault: None,
                steps: Cell::new(0),
                passes: Cell::new(0),
            };
            let mut fl = floor(&model, &ctx, &engine);
            fl.warm_up().expect("warm_up");
            if head {
                let mut step = Curve::default();
                step.add(1, 0.01);
                step.add(512, 0.02);
                fl.drafting = Some(Drafting::new(step, Curve::default()));
            }
            model.steps.set(0);
            model.passes.set(0);
            let (queue, asks) = mpsc::sync_channel(8);
            let receivers: Vec<_> = prompts
                .iter()
                .map(|&prompt| {
                    let (events, rx) = mpsc::channel();
                    let asked = Asked {
                        place: None,
                        since: Instant::now(),
                        ids: (0..prompt).map(|i| (i * 7 % VOCAB) as u32).collect(),
                        turn: None,
                        max_new: 16,
                        sampler: Sampler::new(0.0, 0, 1.0, None),
                        events,
                        cancel: Arc::new(AtomicBool::new(false)),
                    };
                    assert!(queue.try_send(asked).is_ok());
                    rx
                })
                .collect();
            drop(queue);
            fl.run(&asks).expect("run");
            let outputs: Vec<Vec<u32>> = receivers
                .into_iter()
                .map(|rx| {
                    rx.into_iter()
                        .filter_map(|ev| match ev {
                            Event::Token(id) => Some(id),
                            Event::Failed(e) => panic!("{e:?}"),
                            _ => None,
                        })
                        .collect()
                })
                .collect();
            (outputs, model.passes.get())
        };

        let (one_plain, _) = run_case(&[12], false, 2);
        let (one_draft, passes_one) = run_case(&[12], true, 2);
        assert_eq!(one_draft, one_plain);
        assert_eq!(
            passes_one, 0,
            "draft head must stay off for one active reply"
        );

        let (two_plain, _) = run_case(&[12, 18], false, 2);
        let (two_draft, passes_two) = run_case(&[12, 18], true, 2);
        assert_eq!(two_draft, two_plain);
        assert!(
            passes_two > 0,
            "draft head should activate when two replies decode together"
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_overflowing_step_repeats_on_f32_and_returns_the_f32_answer() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let run_with = |engine: &ComputeEngine, states: bool, fault_step: Option<usize>| {
            let model = Known {
                ctx: ctx.clone(),
                states,
                head: false,
                min_replies: 1,
                fault: fault_step.map(|s| (s, Fault::CoopOverflow)),
                steps: Cell::new(0),
                passes: Cell::new(0),
            };
            let (queue, asks) = mpsc::sync_channel(4);
            let receivers = send(&queue, &[300, 20]);
            drop(queue);
            ctx.flush();
            let before = ctx.gpu_counters();
            floor(&model, &ctx, engine)
                .run(&asks)
                .expect("serve recovers after coop overflow");
            let readbacks = ctx.gpu_counters().since(&before).readbacks;
            let outputs: Vec<Vec<u32>> = receivers
                .into_iter()
                .map(|rx| {
                    rx.into_iter()
                        .filter_map(|ev| match ev {
                            Event::Token(id) => Some(id),
                            Event::Failed(e) => panic!("unexpected error after overflow: {e:?}"),
                            _ => None,
                        })
                        .collect()
                })
                .collect();
            (
                outputs,
                model.steps.get(),
                readbacks,
                engine.coop_matmul_active() || engine.coop_quant_active(),
            )
        };

        let check_engine = |make_engine: &dyn Fn() -> ComputeEngine, expect_quant: Option<bool>| {
            for states in [false, true] {
                let f32_engine = ComputeEngine::new(&ctx);
                f32_engine.disable_coop();
                let (clean, clean_steps, clean_readbacks, _) = run_with(&f32_engine, states, None);
                for fault_step in [1usize, 2usize] {
                    let engine = make_engine();
                    engine.enable_inference_coop_quant();
                    let quant_active = engine.coop_quant_active();
                    let matmul_active = engine.coop_matmul_active();
                    if let Some(want) = expect_quant {
                        assert_eq!(quant_active, want);
                    }
                    let (recovered, steps, readbacks, still_coop) =
                        run_with(&engine, states, Some(fault_step));
                    assert_eq!(
                        recovered, clean,
                        "states={states} fault_step={fault_step} must match clean f32 tokens"
                    );
                    if quant_active {
                        assert_eq!(
                            steps,
                            clean_steps + 1,
                            "states={states} fault_step={fault_step} must repeat the overflowing step once when coop_quant is active"
                        );
                        assert!(
                            !still_coop,
                            "states={states} fault_step={fault_step} must disable coop after overflow"
                        );
                    } else {
                        assert_eq!(
                            steps, clean_steps,
                            "states={states} fault_step={fault_step} must not repeat when coop_quant is inactive"
                        );
                        if !matmul_active {
                            assert_eq!(
                                readbacks, clean_readbacks,
                                "states={states} fault_step={fault_step} must not read overflow counter when coop is inactive"
                            );
                        }
                    }
                }
            }
        };

        // Check the adapter's default engine policy by inspecting engine state alone.
        check_engine(&|| ComputeEngine::new(&ctx), None);

        // Also run through a 16x16 (hardware or emulated) engine so CI runners with
        // f16 shaders exercise the full overflow-repeat and state-recovery path.
        if ComputeEngine::new_coop_sixteen_or_emulated(&ctx).is_some() {
            check_engine(
                &|| {
                    ComputeEngine::new_coop_sixteen_or_emulated(&ctx)
                        .expect("16x16 or emulated coop engine")
                },
                Some(true),
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_overflowing_draft_pass_discards_draft_pages_and_recovers() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        if ComputeEngine::new_coop_sixteen_or_emulated(&ctx).is_none() {
            return;
        }
        let run_case = |fault_pass: Option<usize>| {
            let engine = ComputeEngine::new_coop_sixteen_or_emulated(&ctx)
                .expect("16x16 or emulated coop engine");
            engine.enable_inference_coop_quant();
            assert!(engine.coop_quant_active());
            let model = Known {
                ctx: ctx.clone(),
                states: false,
                head: true,
                min_replies: 2,
                fault: fault_pass.map(|p| (p, Fault::DraftCoopOverflow)),
                steps: Cell::new(0),
                passes: Cell::new(0),
            };
            let mut fl = floor(&model, &ctx, &engine);
            fl.warm_up().expect("warm_up");
            let mut step = Curve::default();
            step.add(1, 0.01);
            step.add(512, 0.02);
            fl.drafting = Some(Drafting::new(step, Curve::default()));
            model.steps.set(0);
            model.passes.set(0);
            let (queue, asks) = mpsc::sync_channel(8);
            // Prompt lengths straddle a partial page (126 + BLOCK crosses PAGE=128)
            // and a mid-page position (20), exercising both uncommitted-page release
            // and tail-slot clearing on the partial page.
            let receivers: Vec<_> = [126usize, 20usize]
                .iter()
                .map(|&prompt| {
                    let (events, rx) = mpsc::channel();
                    let asked = Asked {
                        place: None,
                        since: Instant::now(),
                        ids: (0..prompt).map(|i| (i * 7 % VOCAB) as u32).collect(),
                        turn: None,
                        max_new: 10,
                        sampler: Sampler::new(0.0, 0, 1.0, None),
                        events,
                        cancel: Arc::new(AtomicBool::new(false)),
                    };
                    assert!(queue.try_send(asked).is_ok());
                    rx
                })
                .collect();
            drop(queue);
            fl.run(&asks).expect("draft overflow recovery");
            let outputs: Vec<Vec<u32>> = receivers
                .into_iter()
                .map(|rx| {
                    rx.into_iter()
                        .filter_map(|ev| match ev {
                            Event::Token(id) => Some(id),
                            Event::Failed(e) => panic!("unexpected error: {e:?}"),
                            _ => None,
                        })
                        .collect()
                })
                .collect();
            (
                outputs,
                model.passes.get(),
                engine.coop_matmul_active() || engine.coop_quant_active(),
            )
        };
        let (clean, _, _) = run_case(None);
        let (recovered, passes, still_coop) = run_case(Some(1));
        assert_eq!(recovered, clean, "draft overflow must not alter replies");
        assert!(passes >= 1, "draft pass must have executed");
        assert!(!still_coop, "draft overflow must disable coop");

        // Directly verify that an overflowing draft pass releases uncommitted draft
        // pages extended past PAGE=128 and wipes the poisoned tail of the partial page.
        let engine = ComputeEngine::new_coop_sixteen_or_emulated(&ctx)
            .expect("16x16 or emulated coop engine");
        engine.enable_inference_coop_quant();
        assert!(engine.coop_quant_active());
        let model = Known {
            ctx: ctx.clone(),
            states: false,
            head: true,
            min_replies: 1,
            fault: Some((1, Fault::DraftCoopOverflow)),
            steps: Cell::new(0),
            passes: Cell::new(0),
        };
        let mut fl = floor(&model, &ctx, &engine);
        let ids: Vec<u32> = (0..126).map(|i| (i * 7 % VOCAB) as u32).collect();
        let mut seq = fl.cache.begin(&engine, &ids, 200).expect("begin").sequence;
        let mut parts = [Part {
            sequence: &mut seq,
            ids: &ids,
            logits: Wanted::Last,
        }];
        let _ = fl.cache.run(&model, &engine, &mut parts).expect("prefill");
        fl.cache.advance(&mut seq, &ids);
        let held_before = fl.cache.book().held();
        assert_eq!(held_before[0], 1, "126 tokens fit in one 128-token page");
        let proposed = fl
            .propose_for(&model, &mut [(&mut seq, 5)])
            .expect("propose_for catches draft overflow");
        assert!(
            proposed[0].is_empty(),
            "overflowing proposals must be dropped"
        );
        assert!(
            !engine.coop_matmul_active() && !engine.coop_quant_active(),
            "overflowing draft pass must disable coop"
        );
        assert_eq!(
            fl.cache.book().held(),
            held_before,
            "extra draft page allocated across PAGE=128 must be released"
        );
        // A clean draft pass after discard must see zero NaNs on the cleared tail slots.
        let clean_prop = fl
            .propose_for(&model, &mut [(&mut seq, 5)])
            .expect("second draft pass succeeds after discard");
        assert!(!clean_prop[0].is_empty());
        fl.cache.finish(seq);
    }
}
