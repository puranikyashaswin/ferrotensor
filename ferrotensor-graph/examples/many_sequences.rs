//! How fast a model writes for many conversations at once: decode steps over a
//! key-value cache in pages, for a growing number of sequences.
//!
//! ```text
//! cargo run --release -p ferrotensor-graph --example many_sequences -- DIR [--n 1,8,16,32] [--context 2000] [--steps 20] [--prompt 256,1024] [--profile] [--int8] [--gpu 0,1]
//! ```
//!
//! `DIR` holds a Muse Glimmer 1.5 checkpoint, or one of the Llama, Mistral, Qwen2,
//! Qwen3 or GPT-2 family. Every sequence stands at `--context` positions with pages of
//! its own, whose contents are not computed: the time of a step does not depend on
//! them. A step runs one token of each and picks the best logits of every row on the
//! GPU, as a server does. With `--prompt` it also times steps in which another sequence
//! reads that many tokens of its prompt beside the others; 0 leaves them out. With `--profile` it prints
//! the GPU time of each kernel of a step; the timestamps cost some speed. `--int8` rounds
//! the activations of Muse to 8 bits. `--gpu` names the GPU by its number in `ferrotensor
//! info`, or several that Muse's layers are divided over.

use ferrotensor_backend::{
    wgpu, ComputeEngine, KernelTiming, TopAsk, TopRow, UnifiedTensor, WgpuContext,
};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::muse_stages::MuseStages;
use ferrotensor_graph::paged::{
    CacheLimits, Conversations, PagedModel, Part, Place, Sequence, Wanted,
};
use ferrotensor_loader::muse_config::load_muse_config;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Options {
    dir: String,
    sequences: Vec<usize>,
    context: usize,
    steps: usize,
    prompt: Vec<usize>,
    profile: bool,
    int8: bool,
    gpu: Vec<usize>,
}

impl Options {
    /// The most positions a sequence comes to.
    fn positions(&self) -> usize {
        self.context + 4 * self.steps + 8 * self.prompt.iter().sum::<usize>() + 64
    }
}

fn options() -> Result<Options> {
    let mut args = std::env::args().skip(1);
    let mut out = Options {
        dir: args.next().ok_or("name a model directory")?,
        sequences: vec![1, 8, 16, 32],
        context: 2000,
        steps: 20,
        prompt: vec![256],
        profile: false,
        int8: false,
        gpu: Vec::new(),
    };
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(format!("{flag} needs a value"));
        match &*flag {
            "--n" => {
                let list = value()?;
                let counts = list.split(',').map(str::parse);
                out.sequences = counts.collect::<std::result::Result<_, _>>()?;
            }
            "--context" => out.context = value()?.parse()?,
            "--steps" => out.steps = value()?.parse()?,
            "--prompt" => {
                let list = value()?;
                let rows = list.split(',').map(str::parse);
                out.prompt = rows.collect::<std::result::Result<_, _>>()?;
            }
            "--profile" => out.profile = true,
            "--int8" => out.int8 = true,
            "--gpu" => {
                let list = value()?;
                let numbers = list.split(',').map(str::parse);
                out.gpu = numbers.collect::<std::result::Result<_, _>>()?;
            }
            other => return Err(format!("unknown flag {other}").into()),
        }
    }
    Ok(out)
}

fn load(dir: &Path, places: &[Place], int8: bool) -> Result<Box<dyn PagedModel>> {
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir)?;
    let config = dir.join("config.json");
    let muse = load_muse_config(&config);
    let [Place { ctx, engine }] = places else {
        let (config, muse) = muse.map_err(|e| format!("one GPU runs this model: {e}"))?;
        let model = MuseStages::build(places, (&weights, &config), &muse, int8)?;
        println!("layers: {:?}", model.layers());
        return Ok(Box::new(model));
    };
    if let Ok((config, muse)) = muse {
        let builder = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config);
        return Ok(Box::new(
            builder.with_int8_activations(int8).build_muse(&muse)?,
        ));
    }
    let config = ModelLoader::load_config(&config)?;
    let builder = Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), &weights, config);
    Ok(Box::new(builder.with_f16_weights(true).build()?))
}

struct Bench<'a> {
    ctx: &'a WgpuContext,
    engine: &'a ComputeEngine,
    model: &'a dyn PagedModel,
    cache: Conversations,
}

impl Bench<'_> {
    /// One token of every sequence, and `prompt` tokens of the last one when there are
    /// any: the ids picked.
    fn step(&mut self, sequences: &mut [Sequence], next: &mut [u32], prompt: &[u32]) -> Result<()> {
        let reads = usize::from(!prompt.is_empty());
        let writers = sequences.len() - reads;
        let mut parts: Vec<Part<'_>> = sequences
            .iter_mut()
            .enumerate()
            .map(|(i, sequence)| Part {
                sequence,
                ids: if i < writers {
                    std::slice::from_ref(&next[i])
                } else {
                    prompt
                },
                logits: if i < writers {
                    Wanted::Last
                } else {
                    Wanted::None
                },
            })
            .collect();
        let logits = self.cache.run(self.model, self.engine, &mut parts)?;
        for part in parts {
            self.cache.advance(part.sequence, part.ids);
        }
        let logits = logits.ok_or("no logits")?;
        let ask = TopAsk {
            values: 64,
            temperature: 1.0,
        };
        let asks = vec![ask; writers];
        let cap = self.model.logit_cap();
        let top = self.engine.top_logits(self.ctx, &logits.data, &asks, cap)?;
        let counter = self.engine.coop_overflow_counter();
        let read: Vec<&UnifiedTensor> = std::iter::once(&top).chain(counter).collect();
        let words = pollster::block_on(UnifiedTensor::read_many(self.ctx, &read))?;
        for (next, row) in next.iter_mut().zip(TopRow::parse(&words[0])) {
            let best = row.as_ref().and_then(|row| row.entries.first());
            // The keys are made up, so a row can be without a number.
            *next = best.map_or(0, |&(id, _)| id);
        }
        Ok(())
    }

    fn run(&mut self, n: usize, o: &Options) -> Result<()> {
        let total = o.positions();
        let mut sequences = Vec::new();
        for i in 0..=n {
            // The last one reads its prompt; ids of their own keep the pages apart.
            let ids = vec![i as u32 + 1; if i < n { o.context } else { 1 }];
            let begin = self
                .cache
                .begin(self.engine, &ids, total)
                .map_err(|e| format!("{n} sequences do not fit: {e:?}"))?;
            let mut sequence = begin.sequence;
            self.cache.pretend(&mut sequence, &ids);
            sequences.push(sequence);
        }
        let mut next = vec![5; n];
        // The kernels of this number of rows are compiled, and the buffers made.
        for _ in 0..3 {
            self.step(&mut sequences[..n], &mut next, &[])?;
        }
        let start = Instant::now();
        for _ in 0..o.steps {
            self.step(&mut sequences[..n], &mut next, &[])?;
        }
        let each = start.elapsed().as_secs_f64() / o.steps as f64;
        print!(
            "{n:3} sequences of {} positions: {:6.2} ms a step, {:5.0} tokens a second",
            o.context,
            each * 1e3,
            n as f64 / each
        );
        for &rows in o.prompt.iter().filter(|&&rows| rows > 0) {
            let prompt = vec![7; rows];
            for _ in 0..2 {
                self.step(&mut sequences, &mut next, &prompt)?;
            }
            let start = Instant::now();
            for _ in 0..3 {
                self.step(&mut sequences, &mut next, &prompt)?;
            }
            let beside = start.elapsed().as_secs_f64() / 3.0;
            print!("; {:6.1} ms beside {rows} tokens of a prompt", beside * 1e3);
        }
        println!();
        if o.profile {
            let before = self.ctx.kernel_times();
            for _ in 0..5 {
                self.step(&mut sequences[..n], &mut next, &[])?;
            }
            let times = self.ctx.kernel_times().since(&before);
            println!(
                "  in kernels: {:.2} ms",
                times.total().as_secs_f64() * 200.0
            );
            for (name, time) in times.by_gpu_time().into_iter().take(14) {
                println!(
                    "  {name:<44} {:>7.1} dispatches {:>9.3} ms",
                    time.dispatches as f64 / 5.0,
                    time.gpu_time.as_secs_f64() * 200.0
                );
            }
        }
        for sequence in sequences {
            self.cache.finish(sequence);
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let o = options()?;
    let timing = if o.profile {
        KernelTiming::On
    } else {
        KernelTiming::Off
    };
    let mut contexts = Vec::new();
    if o.gpu.is_empty() {
        let power = wgpu::PowerPreference::HighPerformance;
        let ctx = WgpuContext::try_new_with_timing(power, false, timing);
        contexts.push(pollster::block_on(ctx)?);
    }
    for &number in &o.gpu {
        contexts.push(pollster::block_on(WgpuContext::try_new_at(number, timing))?);
    }
    let place = |ctx: WgpuContext| {
        println!("adapter: {}", ctx.adapter_info());
        let ctx = Arc::new(ctx);
        let engine = Arc::new(ComputeEngine::new(&ctx));
        Place { ctx, engine }
    };
    let places: Vec<Place> = contexts.into_iter().map(place).collect();
    let model = load(Path::new(&o.dir), &places, o.int8)?;
    // The logits come from the last.
    let Place { ctx, engine } = places.last().ok_or("no GPU")?;
    let chunk = o.prompt.iter().copied().max().unwrap_or(0).max(512);
    let limits = CacheLimits {
        bytes: 64 << 30,
        context: o.positions(),
        chunk,
        dtype: ctx.profile().recommended_kv_dtype(),
        max_states: None,
    };
    let cache = Conversations::new(model.as_ref(), engine, limits)?;
    let mut bench = Bench {
        ctx,
        engine,
        model: model.as_ref(),
        cache,
    };
    for &n in &o.sequences {
        bench.run(n, &o)?;
    }
    println!("cache: {:.2} GB", bench.cache.bytes() as f64 / 1e9);
    Ok(())
}
