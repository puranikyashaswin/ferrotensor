//! The persistent loop against the same K steps in separate dispatches:
//! `cargo run --release -p ferrotensor-benchmarks --bin bench_sram_loop`.
//!
//! One step is RMSNorm, a gated linear update `silu(n Wg + bg) * (n W + b)`,
//! SiLU and a residual add. For each width, batch and K it is run three ways:
//!
//! - `loop`: one `sram_loop_forward` dispatch of K steps;
//! - `K x 1 step`: K dispatches of the same kernel with one step each, so the
//!   state goes through storage between the steps;
//! - `ops`: K steps of the ordinary kernels, the loop's fallback.
//!
//! A time is the median wall time per call over batches that each end in a
//! wait for the GPU, after warm-up calls. The last column is the largest
//! difference of the `loop` result from the other two, relative to the value
//! or absolute below 1. `--quick` times a few single calls, to check that the
//! results agree on a software GPU, whose times mean nothing.

use std::error::Error;
use std::time::{Duration, Instant};

use ferrotensor_backend::{
    ComputeEngine, LoopAct, LoopSpec, LoopWeights, UnifiedTensor, WgpuContext,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

const WIDTHS: [usize; 3] = [64, 256, 1024];
const STEPS: [u32; 3] = [1, 4, 8];
const ROWS: [usize; 2] = [1, 64];
const EPS: f32 = 1e-5;
/// Largest accepted difference between the three results.
const TOL: f32 = 1e-3;

struct Bench {
    ctx: WgpuContext,
    engine: ComputeEngine,
    quick: bool,
}

/// The inputs of one loop.
struct Inputs {
    rows: usize,
    width: usize,
    h: UnifiedTensor,
    /// s, W, b, Wg and bg.
    weights: [UnifiedTensor; 5],
}

impl Inputs {
    fn new(ctx: &WgpuContext, rows: usize, width: usize) -> Self {
        let mut rng = StdRng::seed_from_u64(width as u64);
        let mut tensor = |shape: &[usize], scale: f32| {
            let data: Vec<f32> = (0..shape.iter().product::<usize>())
                .map(|_| (rng.gen::<f32>() - 0.5) * scale)
                .collect();
            UnifiedTensor::new(ctx, &data, shape)
        };
        let spread = 4.0 / (width as f32).sqrt();
        let h = tensor(&[rows, width], 2.0);
        let weights = [
            tensor(&[width], 2.0),
            tensor(&[width, width], spread),
            tensor(&[width], 1.0),
            tensor(&[width, width], spread),
            tensor(&[width], 1.0),
        ];
        Self {
            rows,
            width,
            h,
            weights,
        }
    }

    fn weights(&self) -> LoopWeights<'_> {
        let [norm, linear, bias, gate, gate_bias] = &self.weights;
        LoopWeights {
            norm,
            linear,
            bias,
            gate: Some((gate, gate_bias)),
        }
    }

    fn empty(&self, ctx: &WgpuContext) -> UnifiedTensor {
        UnifiedTensor::empty(ctx, &[self.rows, self.width])
    }
}

fn spec(steps: u32) -> LoopSpec {
    LoopSpec {
        steps,
        eps: EPS,
        act: LoopAct::Silu,
        residual: true,
    }
}

/// The buffers the `ops` run writes, made once so it pays no allocation.
struct Ops {
    state: [UnifiedTensor; 2],
    n: UnifiedTensor,
    product: UnifiedTensor,
    a: UnifiedTensor,
    g: UnifiedTensor,
    u: UnifiedTensor,
    v: UnifiedTensor,
    bias: UnifiedTensor,
    gate_bias: UnifiedTensor,
}

impl Ops {
    fn new(ctx: &WgpuContext, inputs: &Inputs) -> Result<Self, Box<dyn Error>> {
        let empty = || inputs.empty(ctx);
        // A bias in every row.
        let repeat = |bias: &UnifiedTensor| -> Result<UnifiedTensor, Box<dyn Error>> {
            let row = pollster::block_on(bias.to_vec(ctx))?;
            let shape = [inputs.rows, inputs.width];
            Ok(UnifiedTensor::new(ctx, &row.repeat(inputs.rows), &shape))
        };
        Ok(Self {
            state: [empty(), empty()],
            n: empty(),
            product: empty(),
            a: empty(),
            g: empty(),
            u: empty(),
            v: empty(),
            bias: repeat(&inputs.weights[2])?,
            gate_bias: repeat(&inputs.weights[4])?,
        })
    }

    /// Records `steps` steps and returns the buffer the result is in.
    fn run<'a>(&'a self, bench: &Bench, inputs: &'a Inputs, steps: u32) -> &'a UnifiedTensor {
        let (ctx, engine) = (&bench.ctx, &bench.engine);
        let [norm, linear, _, gate, _] = &inputs.weights;
        let mut x = &inputs.h;
        for k in 0..steps as usize {
            engine.rms_norm_eps(ctx, x, norm, &self.n, EPS);
            engine.matmul(ctx, &self.n, linear, &self.product);
            engine.add(ctx, &self.product, &self.bias, &self.a);
            engine.matmul(ctx, &self.n, gate, &self.product);
            engine.add(ctx, &self.product, &self.gate_bias, &self.g);
            engine.silu_gate_fused(ctx, &self.g, &self.a, &self.u);
            engine.silu(ctx, &self.u, &self.v);
            let next = &self.state[k % 2];
            engine.add(ctx, x, &self.v, next);
            x = next;
        }
        x
    }
}

impl Bench {
    /// Median wall time per call of `run`, over batches that each end in a
    /// wait for the GPU.
    fn time(
        &self,
        mut run: impl FnMut() -> Result<(), Box<dyn Error>>,
    ) -> Result<Duration, Box<dyn Error>> {
        for _ in 0..3 {
            run()?;
        }
        self.ctx.synchronize();
        let start = Instant::now();
        run()?;
        self.ctx.synchronize();
        // Batches of about 20 ms, so the wait is a small part of a sample.
        let (samples, calls) = if self.quick {
            (3, 1)
        } else {
            let calls = Duration::from_millis(20).as_nanos() / start.elapsed().as_nanos().max(1);
            (15, calls.clamp(1, 64) as u32)
        };
        let mut times = Vec::with_capacity(samples);
        for _ in 0..samples {
            let start = Instant::now();
            for _ in 0..calls {
                run()?;
            }
            self.ctx.synchronize();
            times.push(start.elapsed() / calls);
        }
        times.sort();
        Ok(times[times.len() / 2])
    }

    fn read(&self, t: &UnifiedTensor) -> Result<Vec<f32>, Box<dyn Error>> {
        Ok(pollster::block_on(t.to_vec(&self.ctx))?)
    }

    /// One row of the table; false when the three results differ.
    fn case(&self, inputs: &Inputs, steps: u32) -> Result<bool, Box<dyn Error>> {
        let (ctx, engine) = (&self.ctx, &self.engine);
        let weights = inputs.weights();
        let (rows, width) = (inputs.rows, inputs.width);
        if let Err(why) = engine.sram_loop_check(ctx, &inputs.h, &weights, spec(steps), false) {
            println!("| {width} | {rows} | {steps} | not run: {why} | | | | | |");
            return Ok(true);
        }

        let whole = inputs.empty(ctx);
        let whole_time = self.time(|| {
            engine.sram_loop_forward(ctx, &inputs.h, &weights, spec(steps), &whole)?;
            Ok(())
        })?;

        let state = [inputs.empty(ctx), inputs.empty(ctx)];
        let last = &state[(steps as usize - 1) % 2];
        let single_time = self.time(|| {
            let mut x = &inputs.h;
            for k in 0..steps as usize {
                let next = &state[k % 2];
                engine.sram_loop_forward(ctx, x, &weights, spec(1), next)?;
                x = next;
            }
            Ok(())
        })?;

        let ops = Ops::new(ctx, inputs)?;
        let ops_time = self.time(|| {
            ops.run(self, inputs, steps);
            Ok(())
        })?;

        let want = self.read(&whole)?;
        let mut diff = 0.0f32;
        for other in [last, ops.run(self, inputs, steps)] {
            for (a, b) in want.iter().zip(self.read(other)?) {
                let error = (a - b).abs() / b.abs().max(1.0);
                // A NaN stays the worst.
                if error.is_nan() || error > diff {
                    diff = error;
                }
            }
        }
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let ratio = |d: Duration| d.as_secs_f64() / whole_time.as_secs_f64();
        println!(
            "| {width} | {rows} | {steps} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.2}x | {diff:.1e} |",
            ms(whole_time),
            ms(single_time),
            ms(ops_time),
            ratio(single_time),
            ratio(ops_time),
        );
        Ok(diff <= TOL)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    let quick = std::env::args().any(|a| a == "--quick");
    println!("GPU: {}", ctx.adapter_info());
    println!("Mode: {}\n", if quick { "quick" } else { "full" });
    println!(
        "| width | rows | K | loop ms | K x 1 step ms | ops ms \
         | K x 1 step / loop | ops / loop | max diff |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let bench = Bench { ctx, engine, quick };
    let mut agree = true;
    for width in WIDTHS {
        for rows in ROWS {
            let inputs = Inputs::new(&bench.ctx, rows, width);
            for steps in STEPS {
                agree &= bench.case(&inputs, steps)?;
            }
        }
    }
    if !agree {
        return Err(format!("the results differ by more than {TOL:e}").into());
    }
    Ok(())
}
