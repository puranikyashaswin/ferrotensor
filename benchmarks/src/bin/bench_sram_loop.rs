//! The persistent loop against the same K steps in separate dispatches:
//! `cargo run --release -p ferrotensor-benchmarks --bin bench_sram_loop`.
//!
//! One step is RMSNorm, a gated linear update `silu(n Wg + bg) * (n W + b)`,
//! SiLU and a residual add. For each width, batch and K, the forward and the
//! backward are each run three ways:
//!
//! - `loop`: one `sram_loop_forward` of K steps; back, the tape's pair: the
//!   `sram_loop_forward_train` that saves the steps and its
//!   `sram_loop_backward_train`;
//! - `K x 1 step`: K calls of the same kernel with one step each, so the state
//!   and its gradient go through storage between the steps, and the weight
//!   gradients of the calls are added up;
//! - `ops`: K steps of the ordinary kernels, the loop's fallback.
//!
//! The backwards of `K x 1 step` and of `ops` read the values their forwards
//! left behind, made once and not timed. The backward of the loop reads what
//! its training forward saved, up to eight steps, and above that recomputes its
//! states, which its time includes. The first table is the forward, the second
//! the backward; there `train fwd` is the training forward and the `both`
//! column is the time of the ops forward and back over that of the training
//! forward and backward.
//!
//! The third table is the tape: `Tensor::sram_loop` against the same K steps
//! written as ordinary ops on the tape, forward only inside `no_grad`, and
//! forward plus backward into the six inputs. `forward runs` and `training
//! runs` say what the tape takes, `kernels` or `ops`, as
//! `ComputeEngine::sram_loop_takes_kernels` answers. Where it takes the ops,
//! both times are of the ordinary ops and should be close.
//!
//! A time is the median wall time per call over batches that each end in a
//! wait for the GPU, after warm-up calls. The last column is the largest
//! difference between the results of a row, relative to the value or absolute
//! below 1.
//!
//! `--widths a,b,c` runs those widths, multiples of 4, instead of 64, 256 and
//! 1024. `--quick` times a few single calls, to check that the results agree on
//! a software GPU, whose times mean nothing.

use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrotensor_autograd::{no_grad, Tensor};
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

/// Whether the forwards of a row agree, and the time of the ops when the loop
/// ran.
type Forward = (bool, Option<Duration>);

struct Bench {
    ctx: Arc<WgpuContext>,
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

/// The inputs of one loop as leaves of the tape: h, s, W, b, Wg and bg.
fn leaves(ctx: &Arc<WgpuContext>, inputs: &Inputs) -> [Tensor; 6] {
    let [norm, linear, bias, gate, gate_bias] = &inputs.weights;
    [&inputs.h, norm, linear, bias, gate, gate_bias].map(|t| Tensor::new(ctx.clone(), t.clone()))
}

/// The gradient of every leaf.
fn gradients(leaves: &[Tensor; 6]) -> Result<Vec<UnifiedTensor>, Box<dyn Error>> {
    leaves
        .iter()
        .map(|leaf| {
            let grad = leaf.grad.borrow().clone();
            grad.ok_or_else(|| "a leaf with no gradient".into())
        })
        .collect()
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
        Ok((diff <= TOL, Some(ops_time)))
    }

    /// One row of the backward table, given the forward time of the ops, and
    /// whether the three results agree.
    fn backward(
        &self,
        inputs: &Inputs,
        steps: u32,
        ops_forward: Duration,
    ) -> Result<(bool, String), Box<dyn Error>> {
        let (ctx, engine) = (&self.ctx, &self.engine);
        let weights = inputs.weights();
        let (rows, width) = (inputs.rows, inputs.width);
        let (h, cotangent) = (&inputs.h, &inputs.cotangent);
        if let Err(why) = engine.sram_loop_check(ctx, h, &weights, spec(steps), true) {
            let row = format!("| {width} | {rows} | {steps} | not run: {why} | | | | | | | |");
            return Ok((true, row));
        }

        let out = inputs.empty(ctx);
        let forward = || engine.sram_loop_forward_train(ctx, h, &weights, spec(steps), &out);
        let train_time = self.time(|| {
            forward()?;
            Ok(())
        })?;
        let saved = forward()?;
        let back = || engine.sram_loop_backward_train(ctx, h, cotangent, &weights, &saved);
        let whole_time = self.time(|| {
            back()?;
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

        let want = list(back()?);
        let single = single_back(self, inputs, &states)?;
        let mut diff = 0.0;
        for ((want, single), ops) in want.iter().zip(&single).zip(ops.run(self, inputs)) {
            diff = self.differ(want, single, diff)?;
            diff = self.differ(want, ops, diff)?;
        }
        let ratio = |d: Duration| d.as_secs_f64() / whole_time.as_secs_f64();
        let both = (ops_forward + ops_time).as_secs_f64();
        let both = both / (train_time + whole_time).as_secs_f64();
        let row = format!(
            "| {width} | {rows} | {steps} | {:.4} | {:.4} | {:.4} | {:.4} | {:.2}x | {:.2}x \
             | {both:.2}x | {diff:.1e} |",
            ms(train_time),
            ms(whole_time),
            ms(single_time),
            ms(ops_time),
            ratio(single_time),
            ratio(ops_time),
        );
        Ok((diff <= TOL, row))
    }

    /// `spec.steps` steps through `Tensor::sram_loop`.
    fn tape_loop(&self, leaves: &[Tensor; 6], spec: LoopSpec) -> Result<Tensor, Box<dyn Error>> {
        let [h, norm, linear, bias, gate, gate_bias] = leaves;
        let gate = Some((gate, gate_bias));
        Ok(Tensor::sram_loop(
            h,
            norm,
            linear,
            bias,
            gate,
            spec,
            &self.engine,
        )?)
    }

    /// The same steps as ordinary ops on the tape, built as `Tensor::sram_loop`
    /// builds them where it takes the ops.
    fn tape_ops(&self, leaves: &[Tensor; 6], [rows, width]: [usize; 2], steps: u32) -> Tensor {
        let engine = &self.engine;
        let [h, norm, linear, bias, gate, gate_bias] = leaves;
        let ones = UnifiedTensor::new(&self.ctx, &vec![1.0; rows], &[rows, 1]);
        let ones = Tensor::frozen(self.ctx.clone(), ones);
        // A bias in every row: the matmul by ones also sums its gradient.
        let repeat = |bias: &Tensor| {
            let row = Tensor::reshape(bias, &[1, width]);
            Tensor::matmul(&ones, &row, engine)
        };
        let (bias, gate_bias) = (repeat(bias), repeat(gate_bias));
        let affine = |n: &Tensor, weight: &Tensor, bias: &Tensor| {
            Tensor::add(&Tensor::matmul(n, weight, engine), bias, engine)
        };
        let mut x = h.clone();
        for _ in 0..steps {
            let n = Tensor::rms_norm(&x, norm, EPS, engine);
            let u = affine(&n, linear, &bias);
            let u = Tensor::silu_gate_fused(&affine(&n, gate, &gate_bias), &u, engine);
            x = Tensor::add(&x, &Tensor::silu(&u, engine), engine);
        }
        x
    }

    /// One forward and its backward from `cotangent` into cleared leaves.
    fn train(
        &self,
        leaves: &[Tensor; 6],
        cotangent: &UnifiedTensor,
        forward: impl FnOnce() -> Result<Tensor, Box<dyn Error>>,
    ) -> Result<Tensor, Box<dyn Error>> {
        leaves.iter().for_each(Tensor::zero_grad);
        let out = forward()?;
        *out.grad.borrow_mut() = Some(cotangent.clone());
        out.backward(&self.engine);
        Ok(out)
    }

    /// Prints one row of the tape table and returns whether the results of the
    /// tape and of the ops agree.
    fn tape(&self, inputs: &Inputs, steps: u32) -> Result<bool, Box<dyn Error>> {
        let (ctx, engine, spec) = (&self.ctx, &self.engine, spec(steps));
        let (rows, width) = (inputs.rows, inputs.width);
        let (shape, cotangent) = ([rows, width], &inputs.cotangent);
        let leaves = leaves(ctx, inputs);
        let runs = |train| -> Result<&'static str, Box<dyn Error>> {
            let weights = inputs.weights();
            let kernels = engine.sram_loop_takes_kernels(ctx, &inputs.h, &weights, spec, train)?;
            Ok(if kernels { "kernels" } else { "ops" })
        };

        let tape_time = self.time(|| {
            no_grad(|| self.tape_loop(&leaves, spec))?;
            Ok(())
        })?;
        let ops_time = self.time(|| {
            no_grad(|| self.tape_ops(&leaves, shape, steps));
            Ok(())
        })?;
        let tape_train = self.time(|| {
            self.train(&leaves, cotangent, || self.tape_loop(&leaves, spec))?;
            Ok(())
        })?;
        let ops_train = self.time(|| {
            self.train(&leaves, cotangent, || {
                Ok(self.tape_ops(&leaves, shape, steps))
            })?;
            Ok(())
        })?;

        let tape = no_grad(|| self.tape_loop(&leaves, spec))?;
        let ops = no_grad(|| self.tape_ops(&leaves, shape, steps));
        let mut diff = self.differ(&tape.data, &ops.data, 0.0)?;
        let tape = self.train(&leaves, cotangent, || self.tape_loop(&leaves, spec))?;
        let tape_grads = gradients(&leaves)?;
        let ops = self.train(&leaves, cotangent, || {
            Ok(self.tape_ops(&leaves, shape, steps))
        })?;
        diff = self.differ(&tape.data, &ops.data, diff)?;
        for (tape, ops) in tape_grads.iter().zip(&gradients(&leaves)?) {
            diff = self.differ(tape, ops, diff)?;
        }

        println!(
            "| {width} | {rows} | {steps} | {} | {:.4} | {:.4} | {:.2}x | {} | {:.4} | {:.4} \
             | {:.2}x | {diff:.1e} |",
            runs(false)?,
            ms(tape_time),
            ms(ops_time),
            ops_time.as_secs_f64() / tape_time.as_secs_f64(),
            runs(true)?,
            ms(tape_train),
            ms(ops_train),
            ops_train.as_secs_f64() / tape_train.as_secs_f64(),
        );
        Ok(diff <= TOL)
    }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// The widths of `--widths a,b,c`, or `WIDTHS`.
fn parse_widths(mut args: impl Iterator<Item = String>) -> Result<Vec<usize>, Box<dyn Error>> {
    if !args.any(|a| a == "--widths") {
        return Ok(WIDTHS.to_vec());
    }
    let list = args
        .next()
        .ok_or("--widths needs a list such as 64,96,128")?;
    list.split(',')
        .map(|w| match w.parse::<usize>() {
            Ok(width) if width > 0 && width.is_multiple_of(4) => Ok(width),
            _ => Err(format!("--widths: {w:?} is not a multiple of 4 above 0").into()),
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let widths = parse_widths(std::env::args())?;
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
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
    for &width in &widths {
        for rows in ROWS {
            let inputs = Inputs::new(&bench.ctx, rows, width);
            for steps in STEPS {
                let (same, forward) = bench.forward(&inputs, steps)?;
                agree &= same;
                if let Some(ops_forward) = forward {
                    let (same, row) = bench.backward(&inputs, steps, ops_forward)?;
                    agree &= same;
                    back.push(row);
                }
            }
        }
    }
    println!(
        "\n| width | rows | K | loop train fwd ms | loop back ms | K x 1 step back ms \
         | ops back ms | K x 1 step / loop | ops / loop | both: ops / loop | max diff |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for row in back {
        println!("{row}");
    }
    println!(
        "\n| width | rows | K | forward runs | tape ms | ops ms | ops / tape \
         | training runs | tape both ms | ops both ms | both: ops / tape | max diff |"
    );
    println!("|---:|---:|---:|:---|---:|---:|---:|:---|---:|---:|---:|---:|");
    for &width in &widths {
        for rows in ROWS {
            let inputs = Inputs::new(&bench.ctx, rows, width);
            for steps in STEPS {
                agree &= bench.tape(&inputs, steps)?;
            }
        }
    }
    if !agree {
        return Err(format!("the results differ by more than {TOL:e}").into());
    }
    Ok(())
}
