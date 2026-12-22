//! Many conversations at once: one thread owns the model and runs a step for all
//! of them together, and the thread of each connection makes the prompt and writes
//! the reply.
//!
//! A step holds the next token of every reply that runs and, beside them, a part
//! of the prompts that wait to be read. The states at the end of a prompt and of a
//! reply stay in the cache ([`Conversations`]), so the next request of the same
//! conversation runs only what is new, and so does the first request of another one
//! that starts alike.

use super::format::{ChatFormat, Piece, Prompted, ReplyReader};
use super::{
    fit_reply, send_api_error, ApiError, ApiResult, ChatRequest, IdGenerator, ReplyTransport,
    CLIENT_CHECK_TOKENS, REPLY_WRITE_TIMEOUT,
};
use crate::{unmet, Result};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, TopAsk, TopRow, UnifiedTensor, WgpuContext};
use ferrotensor_graph::paged::{Conversations, PagedModel, Part, Refused, Sequence};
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
    /// The reply is over; `true` when the time for it was.
    End(bool),
    /// It cannot be answered.
    Failed(ApiError),
}

// ---------------------------------------------------------------------------
// The side of the connections

/// What the threads of the connections need to answer chat requests.
pub(super) struct Desk {
    queue: SyncSender<Asked>,
    tokenizer: Arc<Tokenizer>,
    /// The chat format of the model, or `None` for plain ChatML.
    format: Option<ChatFormat>,
    /// The most positions of a conversation.
    context: usize,
    ids: IdGenerator,
}

impl Desk {
    pub(super) fn new(
        queue: SyncSender<Asked>,
        tokenizer: Arc<Tokenizer>,
        format: Option<ChatFormat>,
        context: usize,
        ids: IdGenerator,
    ) -> Self {
        Self {
            queue,
            tokenizer,
            format,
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
        let asked = Asked {
            ids,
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
            Event::End(timed_out) => {
                match reader.finish() {
                    Ok(pieces) => deliver(&mut transport, pieces),
                    Err(e) => return transport.fail_with(&ApiError::new(500, e)),
                }
                return transport.finish(timed_out, prompt_tokens, new_tokens, max_new);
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
    /// The last token of the reply, which the next step runs.
    last: Option<u32>,
    new_tokens: usize,
    deadline: Option<Instant>,
}

impl Running {
    /// The tokens it has to run next: the rest of its prompt, or its last token.
    fn pending(&self) -> usize {
        match self.last {
            Some(_) => 1,
            None => self.asked.ids.len() - self.sequence.len(),
        }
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
}

/// The rows of the steps that [`Floor::warm_up`] runs: one for each kernel that the
/// products of a step are routed to by their number of rows.
const WARM_UP: [usize; 5] = [1, 4, 20, 100, 300];

impl Floor<'_> {
    /// Runs a few steps on tokens of no meaning, so that every kernel is compiled before
    /// the first request, and a model that this device cannot run is found out.
    ///
    /// # Errors
    /// What the device refuses.
    pub(super) fn warm_up(&mut self) -> Result<()> {
        let context = self.cache.limits().context;
        let fits = |rows: &usize| rows + 1 < context;
        let total: usize = WARM_UP.iter().filter(|rows| fits(rows)).sum();
        let ids = vec![0; total.min(context - 1).max(1)];
        let begin = self.cache.begin(self.engine, &ids, ids.len());
        let begin = begin.map_err(|e| format!("the cache has no room to warm up: {e:?}"))?;
        let mut sequence = begin.sequence;
        for rows in WARM_UP.into_iter().filter(fits) {
            let at = sequence.len();
            let ids = &ids[at..ids.len().min(at + rows)];
            if ids.is_empty() {
                break;
            }
            let mut parts = [Part {
                sequence: &mut sequence,
                ids,
                logits: true,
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
            self.cache.advance(&mut parts);
        }
        self.cache.finish(sequence);
        Ok(())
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
            let begin = match self.cache.begin(self.engine, &asked.ids, total) {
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
            let run = Running {
                deadline: Instant::now().checked_add(self.shares.timeout),
                sequence: begin.sequence,
                branch: begin.branch,
                last: None,
                new_tokens: 0,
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
                // The state where prompts part is kept, so a step ends there.
                if let Some(branch) = r.branch {
                    let at = r.sequence.len();
                    if at < branch {
                        take = take.min(branch - at);
                    }
                }
                left -= take;
                take
            })
            .collect()
    }

    /// Runs one step and samples a token for every row that has logits: the place of the
    /// conversation in `running`, and the token.
    fn step(&mut self, running: &mut [Running]) -> Result<Vec<(usize, u32)>> {
        let shares = self.share_out(running);
        let (mut parts, mut samplers, mut who) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (run, share)) in running.iter_mut().zip(shares).enumerate() {
            if share == 0 || run.cancelled() {
                continue;
            }
            let at = run.sequence.len();
            let prompt = &run.asked.ids;
            let (ids, logits) = match &run.last {
                Some(last) => (std::slice::from_ref(last), true),
                None => (&prompt[at..at + share], at + share == prompt.len()),
            };
            if logits {
                who.push(i);
                samplers.push(&mut run.asked.sampler);
            }
            parts.push(Part {
                sequence: &mut run.sequence,
                ids,
                logits,
            });
        }
        if parts.is_empty() {
            return Ok(Vec::new());
        }
        let asks: Vec<TopAsk> = samplers
            .iter()
            .map(|sampler| {
                // A sampler that needs the whole row gets it below.
                sampler.ask().unwrap_or(TopAsk {
                    values: 1,
                    temperature: 1.0,
                })
            })
            .collect();
        let (logits, tops) = self.forward(&mut parts, &asks)?;
        self.cache.advance(&mut parts);
        let mut tokens = Vec::with_capacity(who.len());
        for (row, (i, sampler)) in who.into_iter().zip(samplers).enumerate() {
            let top = tops.get(row).and_then(Option::as_ref);
            let top = top.filter(|_| sampler.ask().is_some());
            let id = match top.and_then(|top| sampler.sample_top(top, self.vocab)) {
                Some(id) => id,
                None => sampler.sample(&self.whole_row(logits.as_ref(), row)?),
            };
            tokens.push((i, id));
        }
        Ok(tokens)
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
    fn settle(&mut self, running: &mut Vec<Running>, tokens: &[(usize, u32)]) {
        for &(i, id) in tokens {
            let run = &mut running[i];
            if run.last.is_none() && self.keep {
                self.cache.keep(&run.sequence);
            }
            run.last = Some(id);
        }
        let mut new = tokens.iter().peekable();
        let mut i = 0;
        running.retain_mut(|run| {
            let token = new.next_if(|(at, _)| *at == i).map(|&(_, id)| id);
            i += 1;
            if run.branch == Some(run.sequence.len()) && self.keep {
                self.cache.keep_branch(&run.sequence);
                run.branch = None;
            }
            let end = match token {
                Some(id) if self.stop.contains(&id) => Some(false),
                Some(id) => {
                    run.tell(Event::Token(id));
                    run.new_tokens += 1;
                    let late = run.deadline.is_some_and(|at| Instant::now() >= at);
                    (late || run.new_tokens == run.asked.max_new).then_some(late)
                }
                None => None,
            };
            if let Some(timed_out) = end {
                run.tell(Event::End(timed_out));
            }
            if end.is_none() && !run.cancelled() {
                return true;
            }
            // What is there is worth keeping also when the client left: it may ask again.
            if self.keep {
                self.cache.keep(&run.sequence);
            }
            self.cache.finish(std::mem::take(&mut run.sequence));
            false
        });
    }
}
