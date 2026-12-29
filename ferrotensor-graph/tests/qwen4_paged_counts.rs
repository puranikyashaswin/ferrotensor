//! What one decode step of the paged Qwen4 path costs in counts, with 1, 8 and
//! 10 conversations in it: GPU dispatches, submits, compute passes, bind
//! groups, readbacks and host times, and the dispatches by kernel. The model,
//! the cache and the step are those of `ferrotensor serve` with its default
//! flags, with the draft head loaded or not (`--no-draft`). Whether serve runs
//! a round of the draft head depends on what it measures on the device, so the
//! rounds are counted apart, with 1 and with 4 proposals for each reply.
//!
//! Needs a GPU and `FERROTENSOR_QWEN4_COUNTS_PACK`, a Qwen4 pack such as one of
//! `scripts/gen_qwen4_random.py`. `FERROTENSOR_QWEN4_COUNTS_PROMPT` is the
//! length of the shortest prompt (40): past 2,051 tokens the sparse indexer
//! selects. `FERROTENSOR_QWEN4_COUNTS_CACHE_GB` is serve's `--cache-gb` (2): 40
//! layers need more than that for 10 states.
//! `FERROTENSOR_QWEN4_COUNTS_HYPER_Q4=1` is serve's `--hyper-q4`, without which
//! the hyper-connections are never fused. Run with `--ignored --nocapture`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrotensor_backend::wgpu::PowerPreference;
use ferrotensor_backend::{
    ComputeEngine, DType, GpuCounterSnapshot, KernelTiming, TopAsk, TopRow, UnifiedTensor,
    WgpuContext,
};
use ferrotensor_graph::paged::{CacheLimits, Conversations, PagedModel, Part, Sequence, Wanted};
use ferrotensor_graph::qwen4::{PackSource, Qwen4PagedModel, Qwen4PagedOptions, Qwen4Source};
use ferrotensor_loader::qwen4_config::Qwen4Config;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const STEPS: usize = 20;
const SKIPPED: usize = 4;
/// Tokens of a sequence in one step: serve's `PROMPT_CHUNK`.
const CHUNK: usize = 1024;

fn fixture(var: &str) -> Option<PathBuf> {
    match std::env::var(var) {
        Ok(val) => {
            let path = PathBuf::from(val.trim());
            assert!(
                path.is_file(),
                "{var} points to no file: {}",
                path.display()
            );
            Some(path)
        }
        Err(_) => {
            eprintln!("skipping: set {var}");
            None
        }
    }
}

/// The model and the engine as serve's `run_paged` makes them.
struct Server {
    ctx: Arc<WgpuContext>,
    engine: ComputeEngine,
    model: Qwen4PagedModel,
}

impl Server {
    fn open(pack: &Path, draft: bool, timing: KernelTiming) -> Self {
        let ctx = Arc::new(
            pollster::block_on(WgpuContext::try_new_with_timing(
                PowerPreference::HighPerformance,
                false,
                timing,
            ))
            .expect("context"),
        );
        let engine = ComputeEngine::new(&ctx);
        engine.enable_inference_coop_quant();
        let source = PackSource::open(pack).expect("pack");
        let blob = source.pack().blob("config.json").expect("blob");
        let text = std::str::from_utf8(blob.expect("config.json in pack")).expect("utf8 config");
        let config = Qwen4Config::from_json(text).expect("config");
        let source: Arc<dyn Qwen4Source> = Arc::new(source);
        let options = Qwen4PagedOptions {
            f16_weights: true,
            positions: 8192,
            draft,
            q4_hyper: std::env::var("FERROTENSOR_QWEN4_COUNTS_HYPER_Q4").is_ok_and(|v| v == "1"),
            ..Qwen4PagedOptions::default()
        };
        let model = Qwen4PagedModel::load(ctx.clone(), &engine, config, source, options)
            .expect("load paged");
        assert_eq!(model.has_mtp(), draft, "the draft head of the pack");
        // serve's pool cap at the real size when the GPU's memory is not known.
        ctx.pool.set_max_pooled_bytes(1 << 30);
        ctx.enable_host_timing();
        Self { ctx, engine, model }
    }

    /// serve's limits with `--max-batch 32` and kept states.
    fn cache(&self) -> Conversations {
        let gb: f64 = std::env::var("FERROTENSOR_QWEN4_COUNTS_CACHE_GB")
            .map_or(2.0, |v| v.parse().expect("a size in GB"));
        let limits = CacheLimits {
            bytes: (gb * 1e9) as u64,
            context: 8192,
            chunk: CHUNK,
            dtype: DType::FP16,
            max_states: Some(80),
        };
        Conversations::new(&self.model, &self.engine, limits).expect("cache")
    }

    /// The words of `tensors`, with the check serve makes that no
    /// cooperative-matrix product overflowed.
    fn read(&self, tensors: &[UnifiedTensor]) -> Vec<Vec<f32>> {
        let routed = self.engine.coop_matmul_active();
        let counter = self.engine.coop_overflow_counter().filter(|_| routed);
        let read: Vec<&UnifiedTensor> = tensors.iter().chain(counter).collect();
        let mut read =
            pollster::block_on(UnifiedTensor::read_many(&self.ctx, &read)).expect("readback");
        if counter.is_some() {
            let count = read.pop().expect("overflow counter");
            assert_eq!(count[0].to_bits(), 0, "a cooperative-matrix overflow");
        }
        read
    }
}

struct Conversation {
    sequence: Sequence,
    last: u32,
    tokens: Vec<u32>,
}

/// What one measured step cost.
struct Cost {
    gpu: GpuCounterSnapshot,
    wall: Duration,
}

#[derive(Default)]
struct Run {
    costs: Vec<Cost>,
    /// The tokens of conversation 0.
    tokens: Vec<u32>,
    /// The tokens all conversations got in the measured steps.
    new: usize,
    /// Dispatches of the measured steps by kernel, with kernel timing.
    kernels: BTreeMap<String, u64>,
}

/// Random ids without the end token. Each conversation has its own.
fn prompt(config: &Qwen4Config, conversation: usize, shortest: usize) -> Vec<u32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(conversation as u64 + 1);
    (0..shortest + 13 * conversation)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let id = (state % config.vocab as u64) as u32;
            if id == config.eos {
                0
            } else {
                id
            }
        })
        .collect()
}

/// Runs the prompts, one conversation at a time.
fn begin(
    server: &Server,
    cache: &mut Conversations,
    conversations: usize,
    shortest: usize,
) -> Vec<Conversation> {
    let Server { engine, model, .. } = server;
    (0..conversations)
        .map(|i| {
            let ids = prompt(model.config(), i, shortest);
            let total = ids.len() + 5 * STEPS + 8;
            let mut sequence = cache.begin(engine, &ids, total).expect("begin").sequence;
            let mut logits = None;
            for chunk in ids[sequence.len()..].chunks(CHUNK) {
                let ends = sequence.len() + chunk.len() == ids.len();
                let mut parts = [Part {
                    sequence: &mut sequence,
                    ids: chunk,
                    logits: if ends { Wanted::Last } else { Wanted::None },
                }];
                logits = cache.run(model, engine, &mut parts).expect("prefill");
                cache.advance(&mut sequence, chunk);
            }
            let row = model
                .read_logits(&logits.expect("logits of the prompt"))
                .expect("read logits");
            let last = (0..row.len())
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .expect("a vocabulary") as u32;
            Conversation {
                sequence,
                last,
                tokens: vec![last],
            }
        })
        .collect()
}

/// One step of serve's loop over `running`, with a round of the draft head
/// before it when `proposals` is not 0: `Floor::step` of serve/many.rs for
/// greedy replies. Returns the logits, which the caller checks outside of the
/// measured time.
fn step(
    server: &Server,
    cache: &mut Conversations,
    running: &mut [Conversation],
    proposals: usize,
) -> ferrotensor_autograd::Tensor {
    let Server { ctx, engine, model } = server;
    let proposed = if proposals == 0 {
        vec![Vec::new(); running.len()]
    } else {
        let drafter = model.drafter().expect("draft head");
        let last: Vec<u32> = running.iter().map(|c| c.last).collect();
        let mut blocks: Vec<(&mut Sequence, u32)> = running
            .iter_mut()
            .map(|c| (&mut c.sequence, c.last))
            .collect();
        let out = cache.draft(drafter, engine, &mut blocks).expect("draft");
        let mut proposed = drafter.choose(&last, &server.read(&out));
        for p in &mut proposed {
            assert!(p.len() >= proposals, "the head proposed {}", p.len());
            p.truncate(proposals);
        }
        proposed
    };
    let ids: Vec<Vec<u32>> = running
        .iter()
        .zip(&proposed)
        .map(|(c, p)| {
            std::iter::once(c.last)
                .chain(p.iter().map(|p| p.id))
                .collect()
        })
        .collect();
    let mut parts: Vec<Part<'_>> = running
        .iter_mut()
        .zip(&ids)
        .map(|(c, ids)| Part {
            sequence: &mut c.sequence,
            ids,
            logits: Wanted::All,
        })
        .collect();
    let logits = cache
        .run(model, engine, &mut parts)
        .expect("run")
        .expect("logits");
    drop(parts);
    let ask = TopAsk {
        values: 1,
        temperature: 1.0,
    };
    let asks = vec![ask; ids.iter().map(Vec::len).sum()];
    let top = engine
        .top_logits(ctx, &logits.data, &asks, model.logit_cap())
        .expect("top logits");
    let tops = TopRow::parse(&server.read(&[top])[0]);
    let mut row = 0;
    for (c, ids) in running.iter_mut().zip(&ids) {
        let mut new = 0;
        for (r, top) in tops[row..row + ids.len()].iter().enumerate() {
            let id = top.as_ref().expect("the best of a row").entries[0].0;
            c.tokens.push(id);
            c.last = id;
            new += 1;
            if ids.get(r + 1) != Some(&id) {
                break;
            }
        }
        row += ids.len();
        cache
            .advance_model(model, engine, &mut c.sequence, &ids[..new])
            .expect("advance_model");
    }
    model.clear_verification_scratch();
    logits
}

fn converse(server: &Server, conversations: usize, proposals: usize, shortest: usize) -> Run {
    let Server { ctx, model, .. } = server;
    let mut cache = server.cache();
    let mut running = begin(server, &mut cache, conversations, shortest);
    let mut run = Run::default();
    for i in 0..STEPS {
        let kernels = ctx.kernel_times();
        let had: usize = running.iter().map(|c| c.tokens.len()).sum();
        let (before, start) = (ctx.gpu_counters(), Instant::now());
        let logits = step(server, &mut cache, &mut running, proposals);
        let wall = start.elapsed();
        let gpu = ctx.gpu_counters().since(&before);
        // The readback of all logits also waits for the GPU, which the kernel
        // times need.
        let values = model.read_logits(&logits).expect("read logits");
        assert!(
            values.iter().all(|v| v.is_finite()),
            "step {i}: a logit is not finite"
        );
        if i >= SKIPPED {
            run.costs.push(Cost { gpu, wall });
            run.new += running.iter().map(|c| c.tokens.len()).sum::<usize>() - had;
            for (name, time) in ctx.kernel_times().since(&kernels).by_gpu_time() {
                *run.kernels.entry(name.to_string()).or_default() += time.dispatches;
            }
        }
    }
    run.tokens = running.swap_remove(0).tokens;
    run
}

fn print_costs(run: &Run) {
    eprintln!(
        "  step  dispatches submits passes bind_groups readbacks  gpu_wait  record  encode  submit    wall (ms)"
    );
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let row = |name: String, v: [f64; 10]| {
        eprintln!(
            "  {name:>4}  {:>10.1} {:>7.1} {:>6.1} {:>11.1} {:>9.1} {:>9.2} {:>7.2} {:>7.2} {:>7.2} {:>7.2}",
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]
        );
    };
    let mut sum = [0.0; 10];
    for (i, Cost { gpu, wall }) in run.costs.iter().enumerate() {
        let v = [
            gpu.dispatches as f64,
            gpu.submits as f64,
            gpu.compute_passes as f64,
            gpu.bind_groups as f64,
            gpu.readbacks as f64,
            ms(gpu.gpu_wait),
            ms(gpu.record_time),
            ms(gpu.encode_time),
            ms(gpu.submit_time),
            ms(*wall),
        ];
        sum.iter_mut().zip(v).for_each(|(s, v)| *s += v);
        row((SKIPPED + i).to_string(), v);
    }
    row("mean".to_string(), sum.map(|s| s / run.costs.len() as f64));
}

fn print_kernels(run: &Run) {
    let mut kernels: Vec<(&String, &u64)> = run.kernels.iter().collect();
    kernels.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let steps = run.costs.len() as f64;
    let total: u64 = run.kernels.values().sum();
    eprintln!("  {:>8.1}  all kernels, per step", total as f64 / steps);
    for (name, count) in kernels {
        eprintln!("  {:>8.1}  {name}", *count as f64 / steps);
    }
}

#[test]
#[ignore = "needs a GPU and FERROTENSOR_QWEN4_COUNTS_PACK"]
fn a_paged_decode_step_counts_its_work() {
    let Some(pack) = fixture("FERROTENSOR_QWEN4_COUNTS_PACK") else {
        return;
    };
    let shortest = std::env::var("FERROTENSOR_QWEN4_COUNTS_PROMPT")
        .map_or(40, |v| v.parse().expect("a prompt length"));
    // The draft head is loaded, then the proposals of each reply in a step.
    let ways = [
        ("draft head loaded, no round", true, 0),
        ("--no-draft", false, 0),
        ("round of 1 proposal", true, 1),
        ("round of 4 proposals", true, 4),
    ];
    // Conversation 0 alone in the first way; every run after it must agree.
    let mut alone: Option<Vec<u32>> = None;
    for (way, draft, proposals) in ways {
        // Serve drafts for two replies or more.
        let counted: &[usize] = if proposals == 0 {
            &[1, 4, 8, 10]
        } else {
            &[8, 10]
        };
        let server = Server::open(&pack, draft, KernelTiming::Off);
        let config = server.model.config();
        eprintln!(
            "\n== {way}: {} layers, {} experts, top {}, coop matrices {}, {}",
            config.layers,
            config.experts,
            config.top_k,
            server.engine.coop_matmul_active(),
            server.ctx.adapter_info(),
        );
        for &conversations in counted {
            eprintln!("\n-- {way}, {conversations} conversations, shortest prompt {shortest}");
            let run = converse(&server, conversations, proposals, shortest);
            print_costs(&run);
            eprintln!(
                "  tokens per conversation and step: {:.2}",
                run.new as f64 / (run.costs.len() * conversations) as f64
            );
            match &alone {
                None => alone = Some(run.tokens),
                Some(alone) => {
                    let n = alone.len().min(run.tokens.len());
                    assert_eq!(
                        run.tokens[..n],
                        alone[..n],
                        "conversation 0 among {conversations}, {way}"
                    );
                }
            }
        }
        drop(server);
        let timed = Server::open(&pack, draft, KernelTiming::On);
        for &conversations in counted {
            let run = converse(&timed, conversations, proposals, shortest);
            eprintln!(
                "\n-- {way}, {conversations} conversations: dispatches by kernel, from a second run with kernel timing ({} untimed)",
                timed.ctx.untimed_dispatches()
            );
            print_kernels(&run);
        }
    }
}
