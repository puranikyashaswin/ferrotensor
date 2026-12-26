//! The f32 kernels keep their output bits.
//!
//! Every entry point of `kernels.wgsl` that also has a 16-bit form runs on
//! fixed inputs, and the bits it writes are hashed. The hashes in
//! `data/act_f32_bits.txt` were captured before the shaders took a storage
//! type, on the adapter named in the first line of that file. The bits of
//! `exp`, `tanh` and the like differ by driver, so the hashes are compared on
//! that adapter only; anywhere else the test still runs every kernel twice and
//! checks that the two runs agree.
//!
//! To capture again, when an f32 result is meant to change, run with
//! `--nocapture` and copy the printed lines into the file.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext, MASKED_CE_SKIP};

const CAPTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/act_f32_bits.txt");

/// The entry points this file covers.
const ENTRY_POINTS: usize = 43;

/// Elements of an element-wise case: several workgroups of 64 and a tail.
const N: usize = 1031;

/// Rows of a per-row case.
const ROWS: usize = 5;

/// Row length of a per-row case: more than one workgroup of 256.
const SIZE: usize = 263;

/// Values where a changed store or load would show: signed zeros, subnormals,
/// values at and above the largest 16-bit float, and values near the ends of
/// f32. None is a NaN, so every NaN a kernel writes is the one it computed.
const EDGES: [f32; 16] = [
    0.0, -0.0, 1.0e-40, -1.0e-40, 6.0e-8, -6.1e-5, 1.0, -1.0, 65504.0, -65504.0, 65520.0, -70000.0,
    1.0e6, -1.0e6, 1.0e30, -1.0e30,
];

/// `n` values in [-4, 4), the same on every run.
fn plain(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        })
        .collect()
}

/// [`plain`] with every seventh value replaced by one of [`EDGES`].
fn edged(n: usize, seed: u64) -> Vec<f32> {
    let mut values = plain(n, seed);
    for (i, value) in values.iter_mut().enumerate() {
        if i % 7 == 3 {
            *value = EDGES[(i / 7 + seed as usize) % EDGES.len()];
        }
    }
    values
}

struct Run<'a> {
    ctx: &'a WgpuContext,
    engine: &'a ComputeEngine,
    hashes: Vec<(&'static str, u64)>,
}

impl Run<'_> {
    fn t(&self, data: &[f32], shape: &[usize]) -> UnifiedTensor {
        UnifiedTensor::new(self.ctx, data, shape)
    }

    fn u(&self, data: &[u32]) -> UnifiedTensor {
        UnifiedTensor::from_u32(self.ctx, data, &[data.len()])
    }

    fn z(&self, shape: &[usize]) -> UnifiedTensor {
        UnifiedTensor::zeros(self.ctx, shape)
    }

    /// Records one hash (FNV-1a) over the bits of all `outputs` of `name`.
    fn record(&mut self, name: &'static str, outputs: &[&UnifiedTensor]) {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for output in outputs {
            let values = pollster::block_on(output.to_vec(self.ctx)).unwrap();
            for byte in values.iter().flat_map(|v| v.to_bits().to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        self.hashes.push((name, hash));
    }

    fn elementwise(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let a = self.t(&edged(N, 1), &[N]);
        let b = self.t(&edged(N, 2), &[N]);
        let g = self.t(&edged(N, 3), &[N]);

        let out = self.z(&[N]);
        engine.add(ctx, &a, &b, &out);
        self.record("add", &[&out]);
        let out = self.z(&[N]);
        engine.mul(ctx, &a, &b, &out);
        self.record("mul", &[&out]);
        let out = self.z(&[N]);
        engine.sub(ctx, &a, &b, &out);
        self.record("sub", &[&out]);

        let (ga, gb) = (self.z(&[N]), self.z(&[N]));
        engine.add_backward(ctx, &g, &ga, &gb);
        self.record("add_backward", &[&ga, &gb]);
        let (ga, gb) = (self.z(&[N]), self.z(&[N]));
        engine.sub_backward(ctx, &g, &ga, &gb);
        self.record("sub_backward", &[&ga, &gb]);
        let (ga, gb) = (self.z(&[N]), self.z(&[N]));
        engine.mul_backward(ctx, &g, &a, &b, &ga, &gb);
        self.record("mul_backward", &[&ga, &gb]);

        let grad = self.t(&edged(N, 4), &[N]);
        engine.gradient_scale(ctx, &grad, 0.3137);
        self.record("gradient_scale", &[&grad]);
    }

    fn activations(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let x = self.t(&edged(N, 5), &[N]);
        let g = self.t(&edged(N, 6), &[N]);

        let out = self.z(&[N]);
        engine.silu(ctx, &x, &out);
        self.record("silu", &[&out]);
        let out = self.z(&[N]);
        engine.sigmoid(ctx, &x, &out);
        self.record("sigmoid", &[&out]);
        let out = self.z(&[N]);
        engine.softplus(ctx, &x, &out);
        self.record("softplus", &[&out]);
        let out = self.z(&[N]);
        engine.relu(ctx, &x, &out);
        self.record("relu", &[&out]);
        let out = self.z(&[N]);
        engine.gelu_tanh(ctx, &x, &out);
        self.record("gelu_tanh", &[&out]);
        let out = self.z(&[N]);
        engine.gelu_erf(ctx, &x, &out);
        self.record("gelu_erf", &[&out]);

        let gx = self.z(&[N]);
        engine.silu_backward(ctx, &g, &x, &gx);
        self.record("silu_backward_real", &[&gx]);
        let gx = self.z(&[N]);
        engine.gelu_tanh_backward(ctx, &g, &x, &gx);
        self.record("gelu_tanh_backward", &[&gx]);
        let gx = self.z(&[N]);
        engine.gelu_erf_backward(ctx, &g, &x, &gx);
        self.record("gelu_erf_backward", &[&gx]);
        let gx = self.z(&[N]);
        engine.relu_backward(ctx, &g, &x, &gx);
        self.record("relu_backward", &[&gx]);

        let gate = self.t(&edged(N, 7), &[N]);
        let out = self.z(&[N]);
        engine.silu_gate_fused(ctx, &x, &gate, &out);
        self.record("silu_gate_fused", &[&out]);
        let (gu, gg) = (self.z(&[N]), self.z(&[N]));
        engine.silu_gate_backward(ctx, &x, &gate, &g, &gu, &gg);
        self.record("silu_gate_backward", &[&gu, &gg]);

        let a = self.t(&plain(9 * 7, 8), &[9, 7]);
        let a_log = self.t(&plain(7, 9), &[7]);
        let dt_bias = self.t(&plain(7, 10), &[7]);
        let out = self.z(&[9, 7]);
        engine.exp_gate(ctx, &a, &a_log, &dt_bias, &out).unwrap();
        self.record("exp_gate", &[&out]);
    }

    fn norms(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let shape = [ROWS, SIZE];
        let n = ROWS * SIZE;
        let mut logits = plain(n, 21);
        for value in &mut logits[4 * SIZE..] {
            *value += 100.0;
        }
        let logits = self.t(&logits, &shape);
        let g = self.t(&plain(n, 22), &shape);
        let probs = self.z(&shape);
        engine.softmax(ctx, &logits, &probs);
        self.record("softmax", &[&probs]);
        let gx = self.z(&shape);
        engine.softmax_backward(ctx, &g, &probs, &gx);
        self.record("softmax_backward", &[&gx]);

        let mut x = plain(n, 23);
        x[2 * SIZE..3 * SIZE].fill(0.0);
        let x = self.t(&x, &shape);
        let out = self.z(&shape);
        engine.l2_norm(ctx, &x, &out, 1e-6);
        self.record("l2_norm", &[&out]);

        let x = self.t(&plain(n, 24), &shape);
        let y = self.t(&plain(n, 25), &shape);
        let w = self.t(&plain(SIZE, 26), &[SIZE]);
        let out = self.z(&shape);
        engine.rms_norm(ctx, &x, &w, &out);
        self.record("rms_norm", &[&out]);
        let (sum, out) = (self.z(&shape), self.z(&shape));
        engine.add_rms_norm(ctx, &x, &y, &w, &sum, &out, 1e-5);
        self.record("add_rms_norm", &[&sum, &out]);
        let gx = self.t(&plain(n, 27), &shape);
        engine.rms_norm_backward_beta(ctx, &x, &w, &g, (&gx, 0.5), None, 1e-5);
        self.record("rms_norm_backward", &[&gx]);
        let (gx, gw) = (self.z(&shape), self.z(&[SIZE]));
        engine.rms_norm_backward(ctx, &x, &w, &g, &gx, Some(&gw), 1e-5);
        self.record("rms_norm_backward_weight", &[&gw]);

        let row = self.t(&plain(SIZE, 28), &[SIZE]);
        let residual = self.t(&plain(SIZE, 29), &[SIZE]);
        let out = self.z(&[SIZE]);
        engine.rms_norm_residual(ctx, &row, &residual, &w, &out);
        self.record("rms_norm_residual", &[&out]);

        let bias = self.t(&plain(SIZE, 30), &[SIZE]);
        let (out, stats) = (self.z(&shape), self.z(&[ROWS, 2]));
        engine
            .layer_norm(ctx, &x, &w, &bias, &out, &stats, 1e-5)
            .unwrap();
        self.record("layer_norm", &[&out, &stats]);
        let gx = self.z(&shape);
        engine.layer_norm_backward(ctx, &x, &w, &g, &stats, &gx, None, None);
        self.record("layer_norm_backward", &[&gx]);
        let (gx, gw, gb) = (self.z(&shape), self.z(&[SIZE]), self.z(&[SIZE]));
        engine.layer_norm_backward(ctx, &x, &w, &g, &stats, &gx, Some(&gw), Some(&gb));
        self.record("layer_norm_backward_affine", &[&gw, &gb]);
    }

    fn convolution_and_losses(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let (dim, seq) = (7, 41);
        let x = self.t(&plain(dim * seq, 31), &[dim, seq]);
        let w = self.t(&plain(dim * 3, 32), &[dim, 3]);
        let b = self.t(&plain(dim, 33), &[dim]);
        let g = self.t(&plain(dim * seq, 34), &[dim, seq]);
        let out = self.z(&[dim, seq]);
        engine.conv1d(ctx, &x, &w, &b, &out);
        self.record("conv1d", &[&out]);
        let (gx, gw, gb) = (self.z(&[dim, seq]), self.z(&[dim, 3]), self.z(&[dim]));
        engine.conv1d_backward(ctx, &x, &w, &g, &gx, &gw, &gb);
        self.record("conv1d_backward", &[&gx, &gw, &gb]);

        let logits = self.t(&plain(300, 35), &[300]);
        let loss = self.z(&[1]);
        engine.cross_entropy_loss(ctx, &logits, 17, &loss);
        self.record("cross_entropy_loss", &[&loss]);
        let grad = self.z(&[300]);
        engine.cross_entropy_backward(ctx, &logits, 17, &grad);
        self.record("cross_entropy_backward", &[&grad]);

        let logits = self.t(&plain(6 * SIZE, 36), &[6, SIZE]);
        let targets = self.u(&[3, 0, MASKED_CE_SKIP, SIZE as u32 - 1, 17, 9]);
        let weights = self.t(&plain(6, 37), &[6]);
        let (grad, row_loss) = (self.z(&[6, SIZE]), self.z(&[6]));
        engine.masked_cross_entropy_weighted(ctx, &logits, &targets, &weights, &grad, &row_loss);
        self.record("masked_cross_entropy", &[&grad, &row_loss]);

        let pred = self.t(&edged(N, 38), &[N]);
        let target = self.t(&edged(N, 39), &[N]);
        let out = self.z(&[N]);
        engine.mse_loss(ctx, &pred, &target, &out);
        self.record("mse_loss", &[&out]);
        let grad = self.z(&[N]);
        engine.mse_loss_backward(ctx, &pred, &target, &grad);
        self.record("mse_loss_backward", &[&grad]);
    }

    fn selection_and_tables(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        // Equal maxima at two places, then a vector with no value above zero.
        let mut logits = plain(500, 41);
        logits[100] = 5.0;
        logits[400] = 5.0;
        let logits = self.t(&logits, &[500]);
        let negative: Vec<f32> = plain(500, 42).iter().map(|v| -v.abs() - 1.0).collect();
        let negative = self.t(&negative, &[500]);
        let (top, low) = (self.z(&[7]), self.z(&[7]));
        engine.top_k(ctx, &logits, &top, 7);
        engine.top_k(ctx, &negative, &low, 7);
        self.record("top_k", &[&top, &low]);

        // Per row: ordinary values, all negative, tied maxima, the two zeros,
        // and a NaN.
        let mut x = plain(ROWS * SIZE, 43);
        for value in &mut x[SIZE..2 * SIZE] {
            *value = -value.abs() - 1.0;
        }
        for at in [3, 100, 260] {
            x[2 * SIZE + at] = 9.0;
        }
        x[3 * SIZE..4 * SIZE].fill(-1.0);
        x[3 * SIZE + 5] = 0.0;
        x[3 * SIZE + 200] = -0.0;
        x[4 * SIZE + 33] = f32::NAN;
        let x = self.t(&x, &[ROWS, SIZE]);
        let best = self.z(&[ROWS]);
        engine.argmax_rows(ctx, &x, &best);
        self.record("argmax_rows", &[&best]);

        let (vocab, hidden) = (11, 37);
        let ids: [u32; 9] = [3, 0, 10, 3, 100, 7, 3, 1, 0];
        let table = self.t(&edged(vocab * hidden, 44), &[vocab, hidden]);
        let out = self.z(&[ids.len(), hidden]);
        engine.embedding_gather(ctx, &table, &self.u(&ids), &out);
        self.record("embedding_gather", &[&out]);
        let grad = self.t(&plain(ids.len() * hidden, 45), &[ids.len(), hidden]);
        let (index, slots) = ComputeEngine::embedding_scatter_index(&ids, vocab);
        let table_grad = self.z(&[vocab, hidden]);
        engine.embedding_scatter(ctx, &grad, &self.u(&index), slots, &table_grad);
        self.record("embedding_scatter", &[&table_grad]);

        let s0 = self.t(&edged(7 * 3, 46), &[7, 3]);
        let s1 = self.t(&edged(7 * 5, 47), &[7, 5]);
        let s2 = self.t(&edged(7 * 2, 48), &[7, 2]);
        let out = self.z(&[7, 10]);
        engine.pack_columns(ctx, &[&s0, &s1, &s2], &out).unwrap();
        self.record("pack_columns", &[&out]);
    }
}

fn run_all(ctx: &WgpuContext, engine: &ComputeEngine) -> Vec<(&'static str, u64)> {
    let mut run = Run {
        ctx,
        engine,
        hashes: Vec::new(),
    };
    run.elementwise();
    run.activations();
    run.norms();
    run.convolution_and_losses();
    run.selection_and_tables();
    run.hashes
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f32_output_bits_match_the_capture() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);

    let hashes = run_all(&ctx, &engine);
    let mut names: Vec<&str> = hashes.iter().map(|&(name, _)| name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), ENTRY_POINTS, "one case per entry point");
    assert_eq!(hashes.len(), ENTRY_POINTS, "one case per entry point");
    assert_eq!(hashes, run_all(&ctx, &engine), "two runs disagree");

    let info = ctx.adapter.get_info();
    let adapter = format!(
        "adapter {} | {} | {} | {:?}",
        info.name, info.driver, info.driver_info, info.backend
    );
    let now: Vec<String> = hashes
        .iter()
        .map(|(name, hash)| format!("{name} {hash:016x}"))
        .collect();
    println!("{adapter}\n{}", now.join("\n"));

    let captured = std::fs::read_to_string(CAPTURE).unwrap_or_default();
    let mut lines = captured.lines();
    let Some(captured_adapter) = lines.next() else {
        panic!("no capture at {CAPTURE}; copy the lines above into it");
    };
    if captured_adapter != adapter {
        println!("captured on `{captured_adapter}`, running on `{adapter}`: bits not compared");
        return;
    }
    let before: Vec<&str> = lines.collect();
    assert_eq!(before.len(), now.len(), "entry points in the capture");
    let changed: Vec<String> = before
        .iter()
        .zip(&now)
        .filter(|(before, now)| *before != now)
        .map(|(before, now)| format!("{before} -> {now}"))
        .collect();
    assert!(changed.is_empty(), "f32 output bits changed: {changed:#?}");
    println!("{} entry points have the captured bits", now.len());
}
