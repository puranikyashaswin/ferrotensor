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
use super::format::{ChatFormat, Piece, Prompted, ReplyReader};
use super::{
    fit_reply, send_api_error, ApiError, ApiResult, ChatRequest, IdGenerator, ReplyTransport,
    CLIENT_CHECK_TOKENS, REPLY_WRITE_TIMEOUT,
};
use crate::{unmet, Result};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, TopAsk, TopRow, UnifiedTensor, WgpuContext};
use ferrotensor_graph::paged::{
    Conversations, Drafter, PagedModel, Part, Proposal, Refused, Sequence, Wanted,
};
use ferrotensor_loader::{Sampler, Tokenizer};
use std::collections::VecDeque;
use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long a streamed reply may stay silent before the server sends an SSE
/// comment, which clients ignore and timeouts see as life. A client that waits
/// without a stream is looked at as often.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

/// A request on its way to the model.
pub(super) struct Asked {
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
    tokenizer: Arc<Tokenizer>,
    /// The chat format of the model, or `None` for plain ChatML.
    format: Option<ChatFormat>,
    /// The token that starts a turn, if the model has one.
    turn: Option<u32>,
    /// The most positions of a conversation.
    context: usize,
    ids: IdGenerator,
}

impl Desk {
    pub(super) fn new(
        queue: SyncSender<Asked>,
        tokenizer: Arc<Tokenizer>,
        (format, turn): (Option<ChatFormat>, Option<u32>),
        context: usize,
        ids: IdGenerator,
    ) -> Self {
        Self {
            queue,
            tokenizer,
            format,
            turn,
            context,
            ids,
        }
    }

    fn encode(&self, prompt: &str) -> ApiResult<Vec<u32>> {
        // A template writes the first token of the prompt itself.
        let ids = match self.format {
            Some(_) => self.tokenizer.encode_continuation(prompt),
            None => self.tokenizer.encode(prompt),
        };
        ids.map_err(|e| ApiError::new(500, e))
    }

    /// Answers `request` on `stream`, from this thread, as the model goes on.
    pub(super) fn answer(&self, request: &ChatRequest, mut stream: TcpStream) -> io::Result<()> {
        stream.set_write_timeout(Some(REPLY_WRITE_TIMEOUT))?;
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
                TrySendError::Full(_) => ApiError::new(503, "the server is busy; try again"),
                TrySendError::Disconnected(_) => ApiError::new(500, "the server is shutting down"),
            };
            return send_api_error(&mut stream, &error);
        }
        let prompted = Prompted {
            text: request.prompt.clone(),
            schemas: request.tools.clone(),
        };
        let reader = match &self.format {
            Some(format) => format.reader(&prompted, &self.tokenizer),
            None => ReplyReader::plain(&self.tokenizer),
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
    /// How long one reply may take.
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
            Some(drafter) => Some(self.time(drafter)?),
            None => None,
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
        let (mut pass, most) = (Curve::default(), sequences.len());
        let blocks = std::iter::successors(Some(1), |n| Some(2 * n));
        for n in blocks.take_while(|n| *n <= most) {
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

    /// Answers the requests of `asks` until its senders are gone.
    ///
    /// # Errors
    /// When the device is lost.
    pub(super) fn run(mut self, asks: &Receiver<Asked>) -> Result<()> {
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
            self.admit(&mut waiting, &mut running);
            let tokens = self.step(&mut running)?;
            self.settle(&mut running, &tokens);
        }
    }

    /// Starts the requests that wait, in their order, as far as there is room.
    fn admit(&mut self, waiting: &mut VecDeque<Asked>, running: &mut Vec<Running>) {
        waiting.retain(|asked| !asked.cancel.load(Ordering::Relaxed));
        while running.len() < self.shares.conversations {
            let Some(asked) = waiting.pop_front() else {
                return;
            };
            let total = asked.ids.len() + asked.max_new;
            // A block of the draft head goes past the last token.
            let block = self.model.drafter().map_or(0, Drafter::block);
            let begin = match self.cache.begin(self.engine, &asked.ids, total + block) {
                Ok(begin) => begin,
                Err(Refused::Later) => {
                    waiting.push_front(asked);
                    return;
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
            let run = Running {
                deadline: Instant::now().checked_add(self.shares.timeout),
                sequence: begin.sequence,
                branch: begin.branch,
                turn: asked
                    .turn
                    .filter(|turn| self.cache.has_states() && *turn > at),
                last: None,
                new_tokens: 0,
                end: End::default(),
                asked,
            };
            run.tell(Event::Started(run.sequence.len()));
            running.push(run);
        }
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
        let routed = self.engine.coop_matmul_active();
        let counter = self.engine.coop_overflow_counter().filter(|_| routed);
        let read: Vec<&UnifiedTensor> = out.iter().chain(counter).collect();
        let mut read = pollster::block_on(UnifiedTensor::read_many(self.ctx, &read))?;
        if counter.is_some() {
            let count = read.pop().unwrap_or_default();
            let count = count.first().map_or(0, |v| v.to_bits());
            if count != self.overflows {
                // A pass changes nothing that the model reads, so its proposals go and
                // everything else stays.
                self.overflows = count;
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
        let (mut who, mut blocks) = (Vec::new(), Vec::new());
        for (i, run) in running.iter_mut().enumerate() {
            if let Some(last) = run.last.filter(|_| writes(run) && run.room() > 0) {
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
        let shares = self.share_out(running);
        let prompts = running
            .iter()
            .zip(&shares)
            .filter(|(r, _)| r.last.is_none());
        let beside = prompts.map(|(_, share)| share).sum();
        let start = Instant::now();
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
        log::debug!(
            "step: {} parts, {beside} rows of prompts, {checked} proposals, {} rows of logits; {:.1} ms, {:.1} of them for the proposals; {:?} pages held of {:?}",
            runs.len(),
            asks.len(),
            start.elapsed().as_secs_f64() * 1e3,
            drafted.as_secs_f64() * 1e3,
            self.cache.book().held(),
            self.cache.book().pages(),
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
                self.cache.advance(&mut run.sequence, &ids[..new.len()]);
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
                let count = read.pop().unwrap_or_default();
                let count = count.first().map_or(0, |v| v.to_bits());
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
            let late = run.deadline.is_some_and(|at| Instant::now() >= at);
            run.end.timed_out = !over && late && ids.is_some();
            if over || run.end.timed_out {
                run.tell(Event::End(run.end));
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
    use ferrotensor_backend::DType;
    use ferrotensor_graph::paged::{CacheLimits, LayerShape, StateShape, Step};
    use std::cell::Cell;
    use std::ops::Range;

    const VOCAB: usize = 40;
    const BLOCK: usize = 8;
    const STOP: u32 = 3;

    /// A model whose next token depends on the last one and its position alone, and a
    /// draft head that knows it but is wrong at every sixth position.
    struct Known {
        ctx: Arc<WgpuContext>,
        /// Whether it has a layer that keeps a state of the whole sequence.
        states: bool,
        head: bool,
        steps: Cell<usize>,
        passes: Cell<usize>,
    }

    fn logits(id: u32, position: u32) -> Vec<f32> {
        let mut s = u64::from(id) << 32 | u64::from(position);
        let mut next = || {
            s = s.wrapping_mul(6_364_136_223_846_793_005) + 1_442_695_040_888_963_407;
            ((s >> 40) % 1000) as f32 / 100.0
        };
        next();
        (0..VOCAB).map(|_| next()).collect()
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
            }])
        }

        fn state_shapes(&self) -> Vec<StateShape> {
            let shape = StateShape { values: [4, 8] };
            self.states.then_some(shape).into_iter().collect()
        }

        fn forward_step(
            &self,
            _: &ComputeEngine,
            ids: &[u32],
            step: Step<'_>,
            outputs: &[u32],
        ) -> std::result::Result<Tensor, String> {
            self.steps.set(self.steps.get() + 1);
            let row = |row: &u32| logits(ids[*row as usize], step.positions[*row as usize]);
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

        fn layers(&self) -> Range<usize> {
            0..1
        }

        fn draft_step(
            &self,
            _: &ComputeEngine,
            last: &[u32],
            step: Step<'_>,
        ) -> std::result::Result<Vec<UnifiedTensor>, String> {
            self.passes.set(self.passes.get() + 1);
            assert_eq!(step.positions.len(), last.len() * BLOCK);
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
                steps: Cell::new(0),
                passes: Cell::new(0),
            };
            let (queue, asks) = mpsc::sync_channel(4);
            let found_by = move |queue: SyncSender<Asked>| {
                let ask = |ids: Vec<u32>| -> Vec<Event> {
                    let (events, replies) = mpsc::channel();
                    let at = ids.iter().rposition(|id| *id == TURN);
                    let asked = Asked {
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
}
