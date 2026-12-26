//! The persistent loop against the same K steps in separate dispatches:
//! `cargo run --release -p ferrotensor-benchmarks --bin bench_sram_loop`.
//!
//! One step is RMSNorm, a gated linear update `silu(n Wg + bg) * (n W + b)`,
//! SiLU and a residual add. For each width, batch and K, the forward and the
//! backward are each run three ways:
//!
//! - `loop`: one `sram_loop_forward` or `sram_loop_backward` of K steps;
//! - `K x 1 step`: K calls of the same kernel with one step each, so the state
//!   and its gradient go through storage between the steps, and the weight
//!   gradients of the calls are added up;
//! - `ops`: K steps of the ordinary kernels, the loop's fallback.
//!
//! The backwards of `K x 1 step` and of `ops` read the values their forwards
//! left behind, made once and not timed. The backward of the loop recomputes
//! its states, and its time includes that. The first table is the forward, the
//! second the backward; its `both` column is the time of the ops forward and
//! back over that of the loop forward and back.
//!
//! A time is the median wall time per call over batches that each end in a
//! wait for the GPU, after warm-up calls. The last column is the largest
//! difference of the `loop` result from the other two, relative to the value
//! or absolute below 1. `--quick` times a few single calls, to check that the
//! results agree on a software GPU, whose times mean nothing.

use std::error::Error;
use std::time::{Duration, Instant};

use ferrotensor_backend::{
    ComputeEngine, LoopAct, LoopGrads, LoopSpec, LoopWeights, UnifiedTensor, WgpuContext,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

const WIDTHS: [usize; 3] = [64, 256, 1024];
const STEPS: [u32; 3] = [1, 4, 8];
const ROWS: [usize; 2] = [1, 64];
const EPS: f32 = 1e-5;
/// Largest accepted difference between the three results.
const TOL: f32 = 1e-3;

/// Whether the forwards of a row agree, and the times of the loop and of the
/// ops when the loop ran.
type Forward = (bool, Option<[Duration; 2]>);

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
    /// The gradient of the last state.
    cotangent: UnifiedTensor,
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
        let cotangent = tensor(&[rows, width], 1.0);
        Self {
            rows,
            width,
            h,
            weights,
            cotangent,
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

/// The gradients of a loop: of h, then of s, W, b, Wg and bg.
fn list(grads: LoopGrads) -> Vec<UnifiedTensor> {
    let mut all = vec![grads.hidden, grads.norm, grads.linear, grads.bias];
    if let Some((gate, gate_bias)) = grads.gate {
        all.extend([gate, gate_bias]);
    }
    all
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

    /// Records one step from `x` to `next`, leaving in `values` what its
    /// backward reads.
    fn step(
        &self,
        bench: &Bench,
        inputs: &Inputs,
        x: &UnifiedTensor,
        values: [&UnifiedTensor; 4],
        next: &UnifiedTensor,
    ) {
        let (ctx, engine) = (&bench.ctx, &bench.engine);
        let [norm, linear, _, gate, _] = &inputs.weights;
        let [n, a, g, u] = values;
        engine.rms_norm_eps(ctx, x, norm, n, EPS);
        engine.matmul(ctx, n, linear, &self.product);
        engine.add(ctx, &self.product, &self.bias, a);
        engine.matmul(ctx, n, gate, &self.product);
        engine.add(ctx, &self.product, &self.gate_bias, g);
        engine.silu_gate_fused(ctx, g, a, u);
        engine.silu(ctx, u, &self.v);
        engine.add(ctx, x, &self.v, next);
    }

    /// Records `steps` steps and returns the buffer the result is in.
    fn run<'a>(&'a self, bench: &Bench, inputs: &'a Inputs, steps: u32) -> &'a UnifiedTensor {
        let mut x = &inputs.h;
        for k in 0..steps as usize {
            let next = &self.state[k % 2];
            self.step(bench, inputs, x, [&self.n, &self.a, &self.g, &self.u], next);
            x = next;
        }
        x
    }
}

/// The values of one step that its backward reads.
struct Step {
    x: UnifiedTensor,
    n: UnifiedTensor,
    a: UnifiedTensor,
    g: UnifiedTensor,
    u: UnifiedTensor,
}

/// The backward of the ordinary kernels, with its buffers made once. `steps`
/// holds the values of their forward.
struct OpsBack {
    steps: Vec<Step>,
    /// The gradient of the state, before and after a step in turn.
    lam: [UnifiedTensor; 2],
    du: UnifiedTensor,
    da: UnifiedTensor,
    dg: UnifiedTensor,
    /// The gradient of n through W, through Wg, and their sum.
    dn: [UnifiedTensor; 3],
    dx: UnifiedTensor,
    ones: UnifiedTensor,
    /// The weight gradients of one step, in the order of `Inputs::weights`.
    part: [UnifiedTensor; 5],
    /// Their running sums, in turn.
    sums: [[UnifiedTensor; 5]; 2],
}

impl OpsBack {
    fn new(bench: &Bench, inputs: &Inputs, ops: &Ops, steps: u32) -> Self {
        let ctx = &bench.ctx;
        let empty = || inputs.empty(ctx);
        let (rows, width) = (inputs.rows, inputs.width);
        let grads = || {
            let shapes: [&[usize]; 5] = [
                &[width],
                &[width, width],
                &[1, width],
                &[width, width],
                &[1, width],
            ];
            shapes.map(|shape| UnifiedTensor::empty(ctx, shape))
        };
        let mut x = inputs.h.clone();
        let steps = (0..steps)
            .map(|_| {
                let (n, a, g, u, next) = (empty(), empty(), empty(), empty(), empty());
                ops.step(bench, inputs, &x, [&n, &a, &g, &u], &next);
                let x = std::mem::replace(&mut x, next);
                Step { x, n, a, g, u }
            })
            .collect();
        Self {
            steps,
            lam: [empty(), empty()],
            du: empty(),
            da: empty(),
            dg: empty(),
            dn: [empty(), empty(), empty()],
            dx: empty(),
            ones: UnifiedTensor::new(ctx, &vec![1.0; rows], &[rows, 1]),
            part: grads(),
            sums: [grads(), grads()],
        }
    }

    /// Records the backward and returns the buffers of the gradients: of h,
    /// then of the weights.
    fn run<'a>(&'a self, bench: &Bench, inputs: &'a Inputs) -> Vec<&'a UnifiedTensor> {
        let (ctx, engine) = (&bench.ctx, &bench.engine);
        let [norm, linear, _, gate, _] = &inputs.weights;
        let mut lam = &inputs.cotangent;
        for (i, step) in self.steps.iter().rev().enumerate() {
            engine.silu_backward(ctx, lam, &step.u, &self.du);
            engine.silu_gate_backward(ctx, &step.g, &step.a, &self.du, &self.dg, &self.da);
            engine.matmul_bt(ctx, &self.da, linear, &self.dn[0]);
            engine.matmul_bt(ctx, &self.dg, gate, &self.dn[1]);
            engine.add(ctx, &self.dn[0], &self.dn[1], &self.dn[2]);
            // The first step back writes the sums, later ones their part.
            let into = if i == 0 { &self.sums[0] } else { &self.part };
            let [ds, dw, db, dwg, dbg] = into;
            engine.rms_norm_backward(ctx, &step.x, norm, &self.dn[2], &self.dx, Some(ds), EPS);
            engine.matmul_at(ctx, &step.n, &self.da, dw);
            engine.matmul_at(ctx, &self.ones, &self.da, db);
            engine.matmul_at(ctx, &step.n, &self.dg, dwg);
            engine.matmul_at(ctx, &self.ones, &self.dg, dbg);
            if i > 0 {
                let (from, to) = (&self.sums[(i - 1) % 2], &self.sums[i % 2]);
                for ((from, part), to) in from.iter().zip(&self.part).zip(to) {
                    engine.add(ctx, from, part, to);
                }
            }
            // The residual passes lambda on to the step before.
            let next = &self.lam[i % 2];
            engine.add(ctx, lam, &self.dx, next);
            lam = next;
        }
        let last = self.steps.len().saturating_sub(1) % 2;
        std::iter::once(lam).chain(&self.sums[last]).collect()
    }
}

/// The inputs of every step of the loop, each made by one call of one step.
fn states(
    bench: &Bench,
    inputs: &Inputs,
    steps: u32,
) -> Result<Vec<UnifiedTensor>, Box<dyn Error>> {
    let (ctx, weights) = (&bench.ctx, inputs.weights());
    let mut all = vec![inputs.h.clone()];
    for k in 1..steps as usize {
        let next = inputs.empty(ctx);
        bench
            .engine
            .sram_loop_forward(ctx, &all[k - 1], &weights, spec(1), &next)?;
        all.push(next);
    }
    Ok(all)
}

/// K calls of one step of the loop's backward over `states`, with the weight
/// gradients added up.
fn single_back(
    bench: &Bench,
    inputs: &Inputs,
    states: &[UnifiedTensor],
) -> Result<Vec<UnifiedTensor>, Box<dyn Error>> {
    let (ctx, engine) = (&bench.ctx, &bench.engine);
    let weights = inputs.weights();
    let mut lam = inputs.cotangent.clone();
    let mut sums: Vec<UnifiedTensor> = Vec::new();
    for h in states.iter().rev() {
        let grads = engine.sram_loop_backward(ctx, h, &lam, &weights, spec(1))?;
        let mut step = list(grads);
        lam = step.remove(0);
        sums = if sums.is_empty() {
            step
        } else {
            let add = |(a, b): (&UnifiedTensor, &UnifiedTensor)| {
                let out = UnifiedTensor::empty(ctx, &a.shape);
                engine.add(ctx, a, b, &out);
                out
            };
            sums.iter().zip(&step).map(add).collect()
        };
    }
    sums.insert(0, lam);
    Ok(sums)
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

    /// The largest of `diff` and the differences of `other` from `want`,
    /// relative to the value or absolute below 1. A NaN stays the largest.
    fn differ(
        &self,
        want: &UnifiedTensor,
        other: &UnifiedTensor,
        mut diff: f32,
    ) -> Result<f32, Box<dyn Error>> {
        for (a, b) in self.read(want)?.iter().zip(self.read(other)?) {
            let error = (a - b).abs() / b.abs().max(1.0);
            if error.is_nan() || error > diff {
                diff = error;
            }
        }
        Ok(diff)
    }

    /// Prints one row of the forward table.
    fn forward(&self, inputs: &Inputs, steps: u32) -> Result<Forward, Box<dyn Error>> {
        let (ctx, engine) = (&self.ctx, &self.engine);
        let weights = inputs.weights();
        let (rows, width) = (inputs.rows, inputs.width);
        if let Err(why) = engine.sram_loop_check(ctx, &inputs.h, &weights, spec(steps), false) {
            println!("| {width} | {rows} | {steps} | not run: {why} | | | | | |");
            return Ok((true, None));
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

        let mut diff = 0.0;
        for other in [last, ops.run(self, inputs, steps)] {
            diff = self.differ(&whole, other, diff)?;
        }
        let ratio = |d: Duration| d.as_secs_f64() / whole_time.as_secs_f64();
        println!(
            "| {width} | {rows} | {steps} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.2}x | {diff:.1e} |",
            ms(whole_time),
            ms(single_time),
            ms(ops_time),
            ratio(single_time),
            ratio(ops_time),
        );
        Ok((diff <= TOL, Some([whole_time, ops_time])))
    }

    /// One row of the backward table, given the forward times of the loop and
    /// of the ops, and whether the three results agree.
    fn backward(
        &self,
        inputs: &Inputs,
        steps: u32,
        [loop_forward, ops_forward]: [Duration; 2],
    ) -> Result<(bool, String), Box<dyn Error>> {
        let (ctx, engine) = (&self.ctx, &self.engine);
        let weights = inputs.weights();
        let (rows, width) = (inputs.rows, inputs.width);
        let (h, cotangent) = (&inputs.h, &inputs.cotangent);
        if let Err(why) = engine.sram_loop_check(ctx, h, &weights, spec(steps), true) {
            let row = format!("| {width} | {rows} | {steps} | not run: {why} | | | | | | |");
            return Ok((true, row));
        }

        let whole_time = self.time(|| {
            engine.sram_loop_backward(ctx, h, cotangent, &weights, spec(steps))?;
            Ok(())
        })?;

        let states = states(self, inputs, steps)?;
        let single_time = self.time(|| {
            single_back(self, inputs, &states)?;
            Ok(())
        })?;

        let ops = Ops::new(ctx, inputs)?;
        let ops = OpsBack::new(self, inputs, &ops, steps);
        let ops_time = self.time(|| {
            ops.run(self, inputs);
            Ok(())
        })?;

        let want = list(engine.sram_loop_backward(ctx, h, cotangent, &weights, spec(steps))?);
        let single = single_back(self, inputs, &states)?;
        let mut diff = 0.0;
        for ((want, single), ops) in want.iter().zip(&single).zip(ops.run(self, inputs)) {
            diff = self.differ(want, single, diff)?;
            diff = self.differ(want, ops, diff)?;
        }
        let ratio = |d: Duration| d.as_secs_f64() / whole_time.as_secs_f64();
        let both = (ops_forward + ops_time).as_secs_f64();
        let both = both / (loop_forward + whole_time).as_secs_f64();
        let row = format!(
            "| {width} | {rows} | {steps} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.2}x | {both:.2}x \
             | {diff:.1e} |",
            ms(whole_time),
            ms(single_time),
            ms(ops_time),
            ratio(single_time),
            ratio(ops_time),
        );
        Ok((diff <= TOL, row))
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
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
    let mut back = Vec::new();
    for width in WIDTHS {
        for rows in ROWS {
            let inputs = Inputs::new(&bench.ctx, rows, width);
            for steps in STEPS {
                let (same, forward) = bench.forward(&inputs, steps)?;
                agree &= same;
                if let Some(forward) = forward {
                    let (same, row) = bench.backward(&inputs, steps, forward)?;
                    agree &= same;
                    back.push(row);
                }
            }
        }
    }
    println!(
        "\n| width | rows | K | loop back ms | K x 1 step back ms | ops back ms \
         | K x 1 step / loop | ops / loop | both: ops / loop | max diff |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in back {
        println!("{row}");
    }
    if !agree {
        return Err(format!("the results differ by more than {TOL:e}").into());
    }
    Ok(())
}
