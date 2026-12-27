//! The f32 kernels keep their output bits.
//!
//! Every entry point of `kernels.wgsl` that also has a 16-bit form runs on
//! fixed inputs, and so do the matmul, flash attention, LoRA group and RoPE
//! kernels that take 16-bit activations, with the forms derived from them
//! (f16, 4-bit and 8-bit weights). The bits each writes are hashed. The hashes in
//! `data/act_f32_bits.txt` were captured before the shaders took a storage
//! type. The bits of `exp`, `tanh` and the like differ by driver and by CPU, so
//! the file holds one table per adapter: a line naming it, then a line per
//! case. A run compares the table of its own adapter. On an adapter without
//! one the test still runs every kernel twice and checks that the two runs
//! agree, warns that no bits were compared, and passes, or fails with
//! `FERROTENSOR_REQUIRE_F32_BITS=1`.
//!
//! `FERROTENSOR_CAPTURE_F32_BITS=<path>` writes this adapter's table to `path`
//! instead of comparing. The `capture-f32-bits` job of CI does so on the code
//! before the change under test; to add an adapter, append its table to the
//! file.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{
    AttentionOptions, ComputeEngine, Epilogue, LoraGrad, LoraMirror, LoraProj, MatmulPath,
    RopeFreqs, UnifiedTensor, WgpuContext, MASKED_CE_SKIP,
};

const CAPTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/act_f32_bits.txt");
const REQUIRE: &str = "FERROTENSOR_REQUIRE_F32_BITS";
const CAPTURE_TO: &str = "FERROTENSOR_CAPTURE_F32_BITS";

/// The cases this file runs: one per kernel, or per route through it.
const CASES: usize = 80;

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

/// [`plain`] with every seventh value replaced by one of [`EDGES`] that keeps
/// a product finite (all but the last two), for kernels that multiply.
fn moderate(n: usize, seed: u64) -> Vec<f32> {
    let mut values = plain(n, seed);
    for (i, value) in values.iter_mut().enumerate() {
        if i % 7 == 3 {
            *value = EDGES[(i / 7 + seed as usize) % (EDGES.len() - 2)];
        }
    }
    values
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

/// One LoRA projection for each `b`, with the activation and scale beside it.
fn projections<'a>(
    b: &'a [UnifiedTensor],
    act: &'a [UnifiedTensor],
    scales: [f32; 3],
) -> Vec<LoraProj<'a>> {
    b.iter()
        .zip(act)
        .zip(scales)
        .map(|((b, act), scale)| LoraProj { b, act, scale })
        .collect()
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

    /// Records `a @ b`, or `a @ b^T`, run through the forced `path`.
    fn forced(
        &mut self,
        name: &'static str,
        transposed_b: bool,
        (a, b): (&UnifiedTensor, &UnifiedTensor),
        path: MatmulPath,
    ) {
        let n = b.shape[usize::from(!transposed_b)];
        let out = self.z(&[a.shape[0], n]);
        self.engine
            .matmul_with_path(self.ctx, transposed_b, a, b, &out, path)
            .unwrap();
        self.record(name, &[&out]);
    }

    fn matmuls(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let tile = MatmulPath::Previous;
        let (m, k, n) = (70, 91, 73);
        let a = self.t(&moderate(m * k, 51), &[m, k]);
        let b = self.t(&moderate(k * n, 52), &[k, n]);
        let bt = self.t(&moderate(n * k, 53), &[n, k]);
        self.forced("matmul_blocked", false, (&a, &b), tile);
        self.forced("matmul_blocked_bt", true, (&a, &bt), tile);
        let at = self.t(&moderate(k * m, 54), &[k, m]);
        let out = self.z(&[m, n]);
        engine.matmul_at(ctx, &at, &b, &out);
        self.record("matmul_blocked_at", &[&out]);
        let out = self.t(&plain(m * n, 55), &[m, n]);
        let ep = Epilogue {
            alpha: 0.75,
            beta: -0.5,
        };
        engine
            .matmul_with_path_into(ctx, false, [&a, &b, &out], tile, ep)
            .unwrap();
        self.record("matmul_blocked_epilogue", &[&out]);
        let bh = UnifiedTensor::from_f32_as_f16(ctx, &moderate(k * n, 52), &[k, n]);
        let bth = UnifiedTensor::from_f32_as_f16(ctx, &moderate(n * k, 53), &[n, k]);
        self.forced("matmul_blocked_h", false, (&a, &bh), tile);
        self.forced("matmul_blocked_h_bt", true, (&a, &bth), tile);
        let b4 = UnifiedTensor::from_f32_as_q4(ctx, &plain(k * n, 56), &[k, n], Q4Group::DEFAULT)
            .unwrap();
        let b8 = UnifiedTensor::from_f32_as_q8(ctx, &plain(k * n, 57), &[k, n]).unwrap();
        self.forced("matmul_blocked_q4", false, (&a, &b4), tile);
        self.forced("matmul_blocked_q8", false, (&a, &b8), tile);

        // A side of at most 64 goes to the thin kernel.
        let thin = 5;
        let few = self.t(&moderate(thin * k, 58), &[thin, k]);
        let narrow = self.t(&moderate(k * thin, 59), &[k, thin]);
        self.forced("matmul_thin_a", false, (&few, &b), tile);
        self.forced("matmul_thin_b", false, (&a, &narrow), tile);
        self.forced("matmul_thin_bt", true, (&few, &bt), tile);
        self.forced("matmul_thin_h", false, (&few, &bh), tile);

        let wide = 263;
        let row = self.t(&moderate(k, 60), &[1, k]);
        let w = self.t(&moderate(k * wide, 61), &[k, wide]);
        let wh = UnifiedTensor::from_f32_as_f16(ctx, &moderate(k * wide, 61), &[k, wide]);
        self.forced("matvec", false, (&row, &w), tile);
        self.forced("matvec_h", false, (&row, &wh), tile);

        let (m, k, n) = (17, 259, 261);
        let small = |split| MatmulPath::SmallM {
            tile: None,
            split: Some(split),
        };
        let a = self.t(&moderate(m * k, 62), &[m, k]);
        let b = self.t(&moderate(k * n, 63), &[k, n]);
        let bt = self.t(&moderate(n * k, 64), &[n, k]);
        let bh = UnifiedTensor::from_f32_as_f16(ctx, &moderate(k * n, 63), &[k, n]);
        let b8 = UnifiedTensor::from_f32_as_q8(ctx, &plain(k * n, 65), &[k, n]).unwrap();
        self.forced("matmul_small_m", false, (&a, &b), small(1));
        self.forced("matmul_small_m_bt", true, (&a, &bt), small(1));
        self.forced("matmul_small_m_h", false, (&a, &bh), small(1));
        self.forced("matmul_small_m_q8", false, (&a, &b8), small(1));
        self.forced("matmul_split_reduce", false, (&a, &b), small(3));

        let (m, k, n) = (5, 92, 264);
        let multirow = MatmulPath::MultiRow {
            cols: None,
            rows: None,
        };
        let a = self.t(&moderate(m * k, 66), &[m, k]);
        let w = self.t(&moderate(k * n, 67), &[k, n]);
        let wh = UnifiedTensor::from_f32_as_f16(ctx, &moderate(k * n, 67), &[k, n]);
        self.forced("matvec_multirow", false, (&a, &w), multirow);
        self.forced("matvec_multirow_h", false, (&a, &wh), multirow);
    }

    fn attention(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        // An odd head size, so a row ends inside a vec4, and two query heads
        // per key head.
        let (batch, seq, heads, kv, d) = (2, 19, 4, 2, 13);
        let q_shape = [batch, seq, heads, d];
        let kv_shape = [batch, seq, kv, d];
        let q = self.t(&plain(batch * seq * heads * d, 111), &q_shape);
        let k = self.t(&plain(batch * seq * kv * d, 112), &kv_shape);
        let v = self.t(&plain(batch * seq * kv * d, 113), &kv_shape);
        let go = self.t(&plain(batch * seq * heads * d, 117), &q_shape);
        let causal = AttentionOptions {
            causal: true,
            ..AttentionOptions::default()
        };
        let out = self.z(&q_shape);
        let stats = self.z(&[batch, heads, seq, 2]);
        engine.flash_attention_v2_with_stats(ctx, &q, &k, &v, &out, &stats, &causal, None);
        self.record("flash_attention_v2", &[&out, &stats]);
        let (gq, gk, gv) = (self.z(&q_shape), self.z(&kv_shape), self.z(&kv_shape));
        engine.flash_attention_v2_backward_with(
            ctx, &q, &k, &v, &out, &go, &gq, &gk, &gv, &causal, None,
        );
        self.record("flash_backward_grouped", &[&gq, &gk, &gv]);

        let masked = AttentionOptions {
            causal: true,
            window: 7,
            dropout_prob: 0.2,
            seed: 9,
            ..AttentionOptions::default()
        };
        let mask = self.t(&plain(batch * seq * seq, 114), &[batch, 1, seq, seq]);
        let out = self.z(&q_shape);
        engine.flash_attention_v2_with(ctx, &q, &k, &v, &out, &masked, Some(&mask));
        self.record("flash_attention_v2_mask", &[&out]);
        let (gq, gk, gv) = (self.z(&q_shape), self.z(&kv_shape), self.z(&kv_shape));
        engine.flash_attention_v2_backward_with(
            ctx,
            &q,
            &k,
            &v,
            &out,
            &go,
            &gq,
            &gk,
            &gv,
            &masked,
            Some(&mask),
        );
        self.record("flash_backward_masked", &[&gq, &gk, &gv]);

        // One query with a mask takes the one-query kernel.
        let q1 = self.t(&plain(batch * heads * d, 115), &[batch, 1, heads, d]);
        let out = self.z(&[batch, 1, heads, d]);
        let mask = self.t(&plain(seq, 116), &[1, 1, 1, seq]);
        let last = AttentionOptions {
            causal: true,
            causal_offset: seq as u32 - 1,
            ..AttentionOptions::default()
        };
        engine.flash_attention_v2_with(ctx, &q1, &k, &v, &out, &last, Some(&mask));
        self.record("flash_attention_decode", &[&out]);

        // One query head per key head, so dK and dV are written directly, from
        // the statistics the forward pass saved.
        let q = self.t(&plain(batch * seq * kv * d, 118), &kv_shape);
        let go = self.t(&plain(batch * seq * kv * d, 119), &kv_shape);
        let out = self.z(&kv_shape);
        let stats = self.z(&[batch, kv, seq, 2]);
        engine.flash_attention_v2_with_stats(ctx, &q, &k, &v, &out, &stats, &causal, None);
        let (gq, gk, gv) = (self.z(&kv_shape), self.z(&kv_shape), self.z(&kv_shape));
        engine.flash_attention_v2_backward_with_stats(
            ctx, &q, &k, &v, &out, &go, &gq, &gk, &gv, &stats, &causal, None,
        );
        self.record("flash_backward_direct", &[&gq, &gk, &gv]);

        let d = 16;
        let q_shape = [batch, seq, heads, d];
        let kv_shape = [batch, seq, kv, d];
        let q = self.t(&plain(batch * seq * heads * d, 120), &q_shape);
        let k = self.t(&plain(batch * seq * kv * d, 121), &kv_shape);
        let v = self.t(&plain(batch * seq * kv * d, 122), &kv_shape);
        let go = self.t(&plain(batch * seq * heads * d, 123), &q_shape);
        let rope = (10000.0, 2, None);
        let out = self.z(&q_shape);
        let stats = self.z(&[batch, heads, seq, 2]);
        engine.flash_attention_v2_rope_with_stats(
            ctx,
            &q,
            &k,
            &v,
            &out,
            Some(&stats),
            &causal,
            rope,
        );
        let (gq, gk, gv) = (self.z(&q_shape), self.z(&kv_shape), self.z(&kv_shape));
        engine.flash_attention_v2_rope_backward_with_stats(
            ctx,
            &q,
            &k,
            &v,
            &out,
            &go,
            [&gq, &gk, &gv],
            &stats,
            &causal,
            rope,
        );
        self.record("flash_attention_rope", &[&out, &gq, &gk, &gv]);
    }

    fn lora_group(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let (m, rank, k, ld) = (137, 6, 41, 19);
        let ns = [67, 33, 129];
        let scales = [0.5, -1.25, 2.0];
        assert!(engine.lora_group_reduces(rank), "no reduce kernel here");
        let group = |seed: u64, shape: &dyn Fn(usize) -> [usize; 2]| -> Vec<UnifiedTensor> {
            (0..ns.len())
                .map(|p| {
                    let [rows, cols] = shape(p);
                    UnifiedTensor::new(ctx, &moderate(rows * cols, seed + p as u64), &[rows, cols])
                })
                .collect()
        };
        let b = group(72, &|p| [rank, ns[p]]);
        let y = group(75, &|p| [m, ns[p]]);
        let dy = group(78, &|p| [m, ns[p]]);
        let u = self.t(&moderate(m * ld, 71), &[m, ld]);
        engine
            .lora_ub_grouped(ctx, &u, &projections(&b, &y, scales))
            .unwrap();
        self.record("lora_ub", &[&y[0], &y[1], &y[2]]);
        let du = self.t(&moderate(m * ld, 81), &[m, ld]);
        engine
            .lora_du_grouped(ctx, &du, &projections(&b, &dy, scales))
            .unwrap();
        self.record("lora_du", &[&du]);
        let x = self.t(&moderate(m * k, 82), &[m, k]);
        for (name, beta) in [("lora_grads", 0.0), ("lora_grads_accumulate", 1.0)] {
            let ga = group(83, &|_| [k, rank]);
            let gb = group(86, &|p| [rank, ns[p]]);
            let grads: Vec<LoraGrad<'_>> = (0..ns.len())
                .map(|p| LoraGrad {
                    dy: &dy[p],
                    grad_a: &ga[p],
                    grad_b: &gb[p],
                    scale: scales[p],
                })
                .collect();
            engine
                .lora_grads_grouped(ctx, [&x, &u, &du], &grads, beta)
                .unwrap();
            self.record(name, &[&ga[0], &gb[0], &ga[1], &gb[1], &ga[2], &gb[2]]);
        }
        let (rows, ld) = (37, 14);
        let a = group(89, &|_| [rows, rank]);
        let dst = UnifiedTensor::from_f32_as_f16(ctx, &vec![0.0; rows * ld], &[rows, ld]);
        let mirrors = [
            LoraMirror { a: &a[0], col0: 0 },
            LoraMirror {
                a: &a[1],
                col0: rank,
            },
        ];
        engine.lora_mirror_f16(ctx, &dst, &mirrors).unwrap();
        self.record("lora_mirror_f16", &[&dst]);
    }

    fn rope(&mut self) {
        let (ctx, engine) = (self.ctx, self.engine);
        let shape = [2, 19, 4, 16];
        let n = shape.iter().product();
        let x = self.t(&moderate(n, 101), &shape);
        let out = self.z(&shape);
        engine.rope_theta_to(ctx, (&x, &out), 16, 3, 10000.0);
        self.record("rope_out", &[&out]);
        let t = self.t(&moderate(n, 102), &shape);
        engine.rope(ctx, &t, 16, 3);
        self.record("rope", &[&t]);
        let table =
            RopeFreqs::new(ctx, &[1.0, 0.5, 0.25, 0.1, 0.05, 0.01, 1e-3, 1e-4], 16).unwrap();
        let t = self.t(&moderate(n, 103), &shape);
        engine.rope_freqs(ctx, &t, 16, 5, (10000.0, Some(&table)));
        self.record("rope_table", &[&t]);
        let out = self.z(&shape);
        engine.rope_freqs_inverse_to(ctx, (&x, &out), 16, 5, (10000.0, Some(&table)));
        self.record("rope_inverse_out", &[&out]);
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
    run.matmuls();
    run.attention();
    run.lora_group();
    run.rope();
    run.hashes
}

/// The lines of the table in `tables` whose first line is `adapter`, up to the
/// next table.
fn table_for<'a>(tables: &'a str, adapter: &str) -> Option<Vec<&'a str>> {
    let mut lines = tables.lines();
    lines.find(|&line| line == adapter)?;
    Some(
        lines
            .take_while(|line| !line.starts_with("adapter "))
            .filter(|line| !line.is_empty())
            .collect(),
    )
}

#[test]
fn a_table_ends_where_the_next_adapter_begins() {
    let tables = "adapter a\nadd 1\nmul 2\n\nadapter b\nadd 3\n";
    assert_eq!(table_for(tables, "adapter a"), Some(vec!["add 1", "mul 2"]));
    assert_eq!(table_for(tables, "adapter b"), Some(vec!["add 3"]));
    assert_eq!(table_for(tables, "adapter c"), None);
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
    assert_eq!(names.len(), CASES, "every case has its own name");
    assert_eq!(hashes.len(), CASES, "every case ran once");
    assert_eq!(hashes, run_all(&ctx, &engine), "two runs disagree");

    let info = ctx.adapter.get_info();
    // A software adapter's arithmetic follows the CPU it compiles for, which
    // its name does not say.
    let adapter = format!(
        "adapter {} | {} | {} | {:?} | {}",
        info.name,
        info.driver,
        info.driver_info,
        info.backend,
        std::env::consts::ARCH
    );
    let now: Vec<String> = hashes
        .iter()
        .map(|(name, hash)| format!("{name} {hash:016x}"))
        .collect();
    let table = format!("{adapter}\n{}\n", now.join("\n"));
    // On a line of its own: the harness leaves the test's name unfinished.
    println!("\n{table}");
    if let Ok(path) = std::env::var(CAPTURE_TO) {
        std::fs::write(&path, &table).unwrap();
        println!("table written to {path}");
        return;
    }

    let captured = std::fs::read_to_string(CAPTURE).unwrap();
    let Some(before) = table_for(&captured, &adapter) else {
        let why = format!("no table for `{adapter}` in {CAPTURE}");
        assert!(
            std::env::var(REQUIRE).as_deref() != Ok("1"),
            "{REQUIRE}=1 and no bits were compared: {why}"
        );
        // A GitHub Actions warning, shown on the run; a plain line elsewhere.
        println!("::warning title=f32 output bits not compared::{why}");
        return;
    };
    assert_eq!(before.len(), now.len(), "cases in the capture");
    let changed: Vec<String> = before
        .iter()
        .zip(&now)
        .filter(|(before, now)| *before != now)
        .map(|(before, now)| format!("{before} -> {now}"))
        .collect();
    assert!(changed.is_empty(), "f32 output bits changed: {changed:#?}");
    println!("{} cases have the captured bits", now.len());
}
