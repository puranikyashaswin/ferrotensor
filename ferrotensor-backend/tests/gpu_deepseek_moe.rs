//! One DeepSeek-V4 MoE layer at reduced size: the sqrt(softplus) router with
//! its selection bias and route scale, routed experts published as MXFP4 and
//! a shared expert published as FP8 E4M3 with tile scales, both converted to
//! f16 exactly, and the clamped SwiGLU, against an f64 CPU reference. Run it
//! with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_deepseek_moe -- --ignored --test-threads=1
//! ```
//!
//! `FERROTENSOR_DEEPSEEK_MOE_FIXTURE` may name the directory (or safetensors file)
//! written by `scripts/deepseek_moe_reference.py` (a float64 NumPy reference of the
//! same layer); the fixture test checks the routing and output against it, failing
//! if unset when `FERROTENSOR_REQUIRE_FIXTURES=1` and skipping otherwise.

#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_arguments)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "common/st.rs"]
mod st;
mod support;

use ferrotensor_backend::mxfp::{e2m1_to_f32, e4m3_to_f32, e8m0_to_f32};
use ferrotensor_backend::{
    moe_route_sqrt_softplus, ComputeEngine, DeepseekRounding, DeepseekStream, DeepseekVectors,
    ExpertEncoding, ExpertSlots, RowBatch, RowBuffers, RowEntry, UnifiedTensor, WgpuContext,
    DEEPSEEK_COPIES, DEEPSEEK_MIXES, DEEPSEEK_NO_POSITION,
};
use gpu_lock::GpuLock;
use half::f16;
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> (GpuLock, &'static Gpu) {
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        Gpu { ctx, engine }
    });
    (lock, gpu)
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next_u32() as u8).collect()
    }
    fn range(&mut self, n: usize, lo: u8, hi: u8) -> Vec<u8> {
        (0..n)
            .map(|_| lo + (self.next_u32() % u32::from(hi - lo)) as u8)
            .collect()
    }
}

/// One expert as the slots take it: `gate_up` `[2 * inter, hidden]` with the
/// gate rows first, `down` `[hidden, inter]`, every value exact in f16.
struct Expert {
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

fn exact_f16_val(v: f32) -> f32 {
    let h = f16::from_f32(v);
    assert!(h.is_finite() && h.to_f32() == v, "{v} is not exact in f16");
    h.to_f32()
}

fn decode_mxfp4(codes: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(cols % 32, 0);
    assert_eq!(codes.len(), rows * cols / 2);
    assert_eq!(scales.len(), rows * cols / 32);
    let mut out = Vec::with_capacity(rows * cols);
    for s in 0..rows * cols {
        let byte = codes[s / 2];
        let nibble = if s % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        out.push(exact_f16_val(
            e2m1_to_f32(nibble) * e8m0_to_f32(scales[s / 32]),
        ));
    }
    out
}

fn decode_fp8_blocks(
    values: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    block: usize,
) -> Vec<f32> {
    assert_eq!(values.len(), rows * cols);
    let bc = cols.div_ceil(block);
    assert_eq!(scales.len(), rows.div_ceil(block) * bc);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let v = e4m3_to_f32(values[r * cols + c]);
            let s = e8m0_to_f32(scales[(r / block) * bc + c / block]);
            out.push(exact_f16_val(v * s));
        }
    }
    out
}

fn mxfp4_expert(
    w1: (&[u8], &[u8]),
    w3: (&[u8], &[u8]),
    w2: (&[u8], &[u8]),
    hidden: usize,
    inter: usize,
) -> Expert {
    let mut gate_up = decode_mxfp4(w1.0, w1.1, inter, hidden);
    gate_up.extend(decode_mxfp4(w3.0, w3.1, inter, hidden));
    Expert {
        gate_up,
        down: decode_mxfp4(w2.0, w2.1, hidden, inter),
    }
}

fn fp8_expert(
    w1: (&[u8], &[u8]),
    w3: (&[u8], &[u8]),
    w2: (&[u8], &[u8]),
    hidden: usize,
    inter: usize,
) -> Expert {
    let mut gate_up = decode_fp8_blocks(w1.0, w1.1, inter, hidden, 32);
    gate_up.extend(decode_fp8_blocks(w3.0, w3.1, inter, hidden, 32));
    Expert {
        gate_up,
        down: decode_fp8_blocks(w2.0, w2.1, hidden, inter, 32),
    }
}

/// `down (silu(min(gate x, L)) * clamp(up x, -L, L))` in f64.
fn expert_ref(e: &Expert, x: &[f32], hidden: usize, inter: usize, limit: f64) -> Vec<f64> {
    let dot = |row: usize| -> f64 {
        (0..hidden)
            .map(|c| f64::from(e.gate_up[row * hidden + c]) * f64::from(x[c]))
            .sum()
    };
    let act: Vec<f64> = (0..inter)
        .map(|i| {
            let g = dot(i).min(limit);
            let u = dot(inter + i).clamp(-limit, limit);
            g / (1.0 + (-g).exp()) * u
        })
        .collect();
    (0..hidden)
        .map(|r| {
            (0..inter)
                .map(|i| f64::from(e.down[r * inter + i]) * act[i])
                .sum()
        })
        .collect()
}

/// The router logits of one token in f64, rounded to f32 as the router call takes them.
fn logits(router: &[f32], x: &[f32], experts: usize, hidden: usize) -> Vec<f32> {
    (0..experts)
        .map(|e| {
            (0..hidden)
                .map(|c| f64::from(router[e * hidden + c]) * f64::from(x[c]))
                .sum::<f64>() as f32
        })
        .collect()
}

struct Layer {
    hidden: usize,
    inter: usize,
    top_k: usize,
    route_scale: f32,
    limit: f32,
    router: Vec<f32>,
    bias: Vec<f32>,
    routed: Vec<Expert>,
    shared: Expert,
}

/// Runs the layer on the GPU for every token of `x` (rows of `hidden`):
/// the routing on the host, then one call over the token's routed experts
/// and the shared expert (slot `routed.len()`, weight 1). Returns the routing
/// and the output, with the f64 reference of the same arithmetic.
/// The experts and weights of each token.
type Routing = Vec<(Vec<u32>, Vec<f32>)>;

fn run(g: &Gpu, l: &Layer, x: &[f32]) -> (Routing, Vec<f32>, Vec<f64>) {
    let (h, n_exp) = (l.hidden, l.routed.len());
    let n = x.len() / h;
    let slots = ExpertSlots::new(&g.ctx, n_exp + 1, h, l.inter)
        .unwrap()
        .with_swiglu_limit(l.limit)
        .unwrap();
    for (s, e) in l
        .routed
        .iter()
        .chain(std::iter::once(&l.shared))
        .enumerate()
    {
        slots
            .write_expert_f32(&g.ctx, s, &e.gate_up, &e.down)
            .unwrap();
    }
    let xt = UnifiedTensor::new(&g.ctx, x, &[n, h]);
    let out = UnifiedTensor::zeros(&g.ctx, &[n, h]);
    let (mut routing, mut want) = (Vec::new(), Vec::new());
    for t in 0..n {
        let xr = &x[t * h..(t + 1) * h];
        let r = moe_route_sqrt_softplus(
            &logits(&l.router, xr, n_exp, h),
            &l.bias,
            l.top_k,
            l.route_scale,
        )
        .unwrap();
        let mut ids = r.experts.clone();
        ids.push(n_exp as u32);
        let mut w = r.weights.clone();
        w.push(1.0);
        let wt = UnifiedTensor::new(&g.ctx, &w, &[w.len()]);
        g.engine
            .moe_experts(&g.ctx, &slots, &xt, t, &ids, &wt, &out, false)
            .unwrap();
        let mut y = vec![0.0f64; h];
        for (&e, &wj) in ids.iter().zip(&w) {
            let ye = expert_ref(
                l.routed
                    .iter()
                    .chain(std::iter::once(&l.shared))
                    .nth(e as usize)
                    .unwrap(),
                xr,
                h,
                l.inter,
                f64::from(l.limit),
            );
            for (yi, v) in y.iter_mut().zip(ye) {
                *yi += f64::from(wj) * v;
            }
        }
        want.extend(y);
        routing.push((r.experts, r.weights));
    }
    let got = pollster::block_on(out.to_vec(&g.ctx)).unwrap();
    (routing, got, want)
}

fn max_rel_err(got: &[f32], want: &[f64]) -> f64 {
    support::max_rel_diff_f64(got, want, 1.0)
}

#[test]
fn max_rel_err_rejects_nan_and_non_finite() {
    assert!(!max_rel_err(&[1.0, f32::NAN], &[1.0, 2.0]).is_finite());
    assert!(!max_rel_err(&[1.0, f32::INFINITY], &[1.0, 2.0]).is_finite());
    assert!(!max_rel_err(&[1.0, 2.0], &[1.0, f64::NAN]).is_finite());
    assert!(max_rel_err(&[1.0, 2.0], &[1.0, 2.0]) < 1e-12);
}

fn random_layer(rng: &mut Rng, hidden: usize, inter: usize, experts: usize) -> Layer {
    let mx = |rng: &mut Rng, rows: usize, cols: usize| {
        (
            rng.bytes(rows * cols / 2),
            rng.range(rows * cols / 32, 127 - 8, 127 - 1),
        )
    };
    let f8 = |rng: &mut Rng, rows: usize, cols: usize| {
        let v: Vec<u8> = rng
            .bytes(rows * cols)
            .into_iter()
            .map(|b| if b & 0x7F == 0x7F { 0x38 } else { b })
            .collect();
        (
            v,
            rng.range(rows.div_ceil(32) * cols.div_ceil(32), 127 - 12, 127 - 5),
        )
    };
    let routed = (0..experts)
        .map(|_| {
            let (a, b, c) = (
                mx(rng, inter, hidden),
                mx(rng, inter, hidden),
                mx(rng, hidden, inter),
            );
            mxfp4_expert((&a.0, &a.1), (&b.0, &b.1), (&c.0, &c.1), hidden, inter)
        })
        .collect();
    let (a, b, c) = (
        f8(rng, inter, hidden),
        f8(rng, inter, hidden),
        f8(rng, hidden, inter),
    );
    Layer {
        hidden,
        inter,
        top_k: 6,
        route_scale: 1.5,
        limit: 10.0,
        router: (0..experts * hidden).map(|_| rng.unit() * 0.5).collect(),
        bias: (0..experts).map(|_| rng.unit() * 0.3).collect(),
        routed,
        shared: fp8_expert((&a.0, &a.1), (&b.0, &b.1), (&c.0, &c.1), hidden, inter),
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_reduced_deepseek_moe_layer_matches_the_f64_reference() {
    let (_lock, g) = gpu();
    for (hidden, inter, experts) in [(64, 32, 16), (256, 128, 32)] {
        let mut rng = Rng(7 + hidden as u64);
        let l = random_layer(&mut rng, hidden, inter, experts);
        let x: Vec<f32> = (0..4 * hidden).map(|_| rng.unit() * 2.0).collect();
        let (_, got, want) = run(g, &l, &x);
        let err = max_rel_err(&got, &want);
        eprintln!("H={hidden} I={inter} E={experts}: max error {err:.3e} of the largest output");
        assert!(err < 2e-5, "H={hidden}: {err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn experts_in_the_published_format_give_the_f64_reference() {
    let (_lock, g) = gpu();
    for (hidden, inter) in [(64, 32), (256, 128)] {
        let mut rng = Rng(31 + hidden as u64);
        let (experts, h, i) = (5usize, hidden, inter);
        let slots = ExpertSlots::with_encoding(&g.ctx, experts, h, i, ExpertEncoding::Fp4)
            .and_then(|slots| slots.with_swiglu_limit(10.0))
            .unwrap();
        let mut decoded = Vec::new();
        for slot in 0..experts {
            let mut matrix = |rows: usize, cols: usize| {
                let codes = rng.bytes(rows * cols / 2);
                (codes, rng.range(rows * cols / 32, 127 - 8, 127 - 1))
            };
            let (w1, w3, w2) = (matrix(i, h), matrix(i, h), matrix(h, i));
            let parts = [&w1.0, &w1.1, &w3.0, &w3.1, &w2.0, &w2.1];
            let bytes: Vec<u8> = parts.iter().flat_map(|p| p.iter().copied()).collect();
            assert_eq!(bytes.len(), slots.slot_bytes());
            slots.write_slot_bytes(&g.ctx, slot, &bytes).unwrap();
            let of = [&w1, &w3, &w2].map(|(codes, scales)| (&codes[..], &scales[..]));
            decoded.push(mxfp4_expert(of[0], of[1], of[2], h, i));
        }
        let x: Vec<f32> = (0..2 * h).map(|_| rng.unit() * 2.0).collect();
        let x_t = UnifiedTensor::new(&g.ctx, &x, &[2, h]);
        let (ids, w) = ([4u32, 0, 3], [0.7f32, 0.5, 0.3]);
        let w_t = UnifiedTensor::new(&g.ctx, &w, &[3]);
        let out = UnifiedTensor::zeros(&g.ctx, &[2, h]);
        let mut want = Vec::new();
        for token in 0..2 {
            g.engine
                .moe_experts(&g.ctx, &slots, &x_t, token, &ids, &w_t, &out, false)
                .unwrap();
            let mut y = vec![0.0f64; h];
            for (&e, &w) in ids.iter().zip(&w) {
                let x = &x[token * h..][..h];
                let of = expert_ref(&decoded[e as usize], x, h, i, 10.0);
                y.iter_mut()
                    .zip(of)
                    .for_each(|(y, v)| *y += f64::from(w) * v);
            }
            want.extend(y);
        }
        let got = pollster::block_on(out.to_vec(&g.ctx)).unwrap();
        let err = max_rel_err(&got, &want);
        eprintln!("H={h} I={i} in FP4: max error {err:.3e} of the largest output");
        assert!(err < 2e-6, "H={h}: {err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_clamp_changes_the_output_only_where_it_bites() {
    let (_lock, g) = gpu();
    let mut rng = Rng(99);
    let mut l = random_layer(&mut rng, 64, 32, 16);
    let x: Vec<f32> = (0..3 * 64).map(|_| rng.unit() * 2.0).collect();
    let (_, clamped, _) = run(g, &l, &x);
    l.limit = 1e30;
    let (_, loose, want_loose) = run(g, &l, &x);
    assert!(max_rel_err(&loose, &want_loose) < 2e-5);
    let differs = clamped
        .iter()
        .zip(&loose)
        .any(|(a, b)| (a - b).abs() > 1e-3);
    assert!(differs, "this input should reach the limit of 10 somewhere");
}

#[test]
#[ignore = "needs a GPU"]
fn the_layer_matches_the_numpy_float64_fixture() {
    let file_path = match std::env::var_os("FERROTENSOR_DEEPSEEK_MOE_FIXTURE") {
        Some(raw) if std::path::Path::new(&raw).is_file() => std::path::PathBuf::from(raw),
        _ => {
            let Some(dir) = support::fixture_dir("FERROTENSOR_DEEPSEEK_MOE_FIXTURE") else {
                return;
            };
            dir.join("deepseek_moe.safetensors")
        }
    };
    let (_lock, g) = gpu();
    let f = st::Safetensors::open(&file_path);
    let cfg = f.f64s("config");
    let (hidden, inter, experts, top_k) = (
        cfg[0] as usize,
        cfg[1] as usize,
        cfg[2] as usize,
        cfg[3] as usize,
    );
    let bytes = |name: &str| -> Vec<u8> { f.f64s(name).into_iter().map(|v| v as u8).collect() };
    let floats = |name: &str| -> Vec<f32> { f.f64s(name).into_iter().map(|v| v as f32).collect() };
    let per = |name: &str| -> Vec<Vec<u8>> {
        let all = bytes(name);
        let n = all.len() / experts;
        all.chunks(n).map(<[u8]>::to_vec).collect()
    };
    let (w1c, w1s, w3c, w3s, w2c, w2s) = (
        per("w1_codes"),
        per("w1_scales"),
        per("w3_codes"),
        per("w3_scales"),
        per("w2_codes"),
        per("w2_scales"),
    );
    let routed = (0..experts)
        .map(|e| {
            mxfp4_expert(
                (&w1c[e], &w1s[e]),
                (&w3c[e], &w3s[e]),
                (&w2c[e], &w2s[e]),
                hidden,
                inter,
            )
        })
        .collect();
    let shared = fp8_expert(
        (&bytes("sw1"), &bytes("sw1_scales")),
        (&bytes("sw3"), &bytes("sw3_scales")),
        (&bytes("sw2"), &bytes("sw2_scales")),
        hidden,
        inter,
    );
    let l = Layer {
        hidden,
        inter,
        top_k,
        route_scale: cfg[4] as f32,
        limit: cfg[5] as f32,
        router: floats("router_w"),
        bias: floats("router_bias"),
        routed,
        shared,
    };
    let x = floats("x");
    let (routing, got, want) = run(g, &l, &x);
    let (np_exp, np_w, np_y) = (f.f64s("experts"), f.f64s("weights"), f.f64s("y"));
    for (t, (e, w)) in routing.iter().enumerate() {
        let want_e: Vec<u32> = np_exp[t * top_k..(t + 1) * top_k]
            .iter()
            .map(|v| *v as u32)
            .collect();
        assert_eq!(*e, want_e, "token {t}: the experts NumPy picked");
        for (a, b) in w.iter().zip(&np_w[t * top_k..(t + 1) * top_k]) {
            assert!(
                (f64::from(*a) - b).abs() < 1e-6,
                "token {t}: weight {a} against {b}"
            );
        }
    }
    let ref_vs_numpy = max_rel_err(&want.iter().map(|v| *v as f32).collect::<Vec<_>>(), &np_y);
    let gpu_vs_numpy = max_rel_err(&got, &np_y);
    let fp8_gap = max_rel_err(
        &f.f64s("y_fp8act")
            .iter()
            .map(|v| *v as f32)
            .collect::<Vec<_>>(),
        &np_y,
    );
    eprintln!("Rust f64 against NumPy {ref_vs_numpy:.3e}; GPU against NumPy {gpu_vs_numpy:.3e}; the reference's FP8 activations move it by {fp8_gap:.3e}");
    assert!(ref_vs_numpy < 1e-6, "{ref_vs_numpy}");
    assert!(gpu_vs_numpy < 2e-5, "{gpu_vs_numpy}");
}

#[test]
#[ignore = "needs a GPU"]
fn deepseek_text_kernels_propagate_nan_and_infinities() {
    let (_lock, g) = gpu();
    let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&g.ctx)).unwrap();

    // 1. dt_attend: NaN query, NaN sink, +inf score, -inf score, all -inf, seen NaN value,
    //    and unseen NaN value (behind DEEPSEEK_NO_POSITION, must stay finite).
    {
        let (rows, heads, dim, places) = (5usize, 1usize, 4usize, 3usize);
        let q = vec![
            f32::NAN,
            1.0,
            1.0,
            1.0, // row 0: NaN in query -> NaN
            f32::INFINITY,
            1.0,
            1.0,
            1.0, // row 1: +inf score -> NaN
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0, // row 2: -inf score on pos 0 (with positive key) + finite sink -> finite
            1.0,
            1.0,
            1.0,
            1.0, // row 3: finite query reading seen NaN value -> NaN
            1.0,
            1.0,
            1.0,
            1.0, // row 4: finite query, NaN only in unseen pos 2 -> finite
        ];
        // window has 3 positions: pos 0 finite (+1), pos 1 finite (0.5), pos 2 NaN.
        let window = vec![
            1.0,
            1.0,
            1.0,
            1.0, // pos 0
            0.5,
            0.5,
            0.5,
            0.5, // pos 1
            f32::NAN,
            1.0,
            1.0,
            1.0, // pos 2 (poisoned)
        ];
        let table: Vec<u32> = vec![
            0,
            1,
            DEEPSEEK_NO_POSITION, // row 0
            0,
            1,
            DEEPSEEK_NO_POSITION, // row 1
            0,
            1,
            DEEPSEEK_NO_POSITION, // row 2: pos 0 has -inf*1 = -inf, pos 1 has -inf*0.5 = -inf
            0,
            2,
            DEEPSEEK_NO_POSITION, // row 3: sees pos 2 (NaN)
            0,
            1,
            DEEPSEEK_NO_POSITION, // row 4: only sees pos 0, 1 (clean)
        ];
        let qt = UnifiedTensor::new(&g.ctx, &q, &[rows, heads, dim]);
        let wt = UnifiedTensor::new(&g.ctx, &window, &[3, dim]);
        let sinks = UnifiedTensor::new(&g.ctx, &[0.0f32], &[heads]);
        let tt = UnifiedTensor::from_u32(&g.ctx, &table, &[rows, places]);
        let out = g
            .engine
            .deepseek_attend(&g.ctx, (&qt, &sinks), (&wt, None), &tt)
            .unwrap();
        let got = read(&out);
        assert!(
            got[0..4].iter().all(|v| v.is_nan()),
            "dt_attend NaN query must output NaN, got {:?}",
            &got[0..4]
        );
        assert!(
            got[4..8].iter().all(|v| v.is_nan()),
            "dt_attend +inf score must output NaN, got {:?}",
            &got[4..8]
        );
        assert!(
            got[8..12].iter().all(|v| v.is_finite()),
            "dt_attend -inf score with finite sink must stay finite, got {:?}",
            &got[8..12]
        );
        assert!(
            got[12..16].iter().all(|v| v.is_nan()),
            "dt_attend seen NaN key/value must output NaN, got {:?}",
            &got[12..16]
        );
        assert!(
            got[16..20].iter().all(|v| v.is_finite()),
            "dt_attend unseen NaN behind DEEPSEEK_NO_POSITION leaked: {:?}",
            &got[16..20]
        );

        // NaN sink -> NaN output; all -inf (including -inf sink) -> NaN output.
        let q1 = UnifiedTensor::new(&g.ctx, &[1.0, 1.0, 1.0, 1.0], &[1, 1, 4]);
        let t1 = UnifiedTensor::from_u32(&g.ctx, &[0u32, DEEPSEEK_NO_POSITION], &[1, 2]);
        let nan_sink = UnifiedTensor::new(&g.ctx, &[f32::NAN], &[1]);
        let out_nan_sink = g
            .engine
            .deepseek_attend(&g.ctx, (&q1, &nan_sink), (&wt, None), &t1)
            .unwrap();
        assert!(
            read(&out_nan_sink).iter().all(|v| v.is_nan()),
            "dt_attend NaN sink must output NaN"
        );
        let ninf_q = UnifiedTensor::new(&g.ctx, &[f32::NEG_INFINITY, 0.0, 0.0, 0.0], &[1, 1, 4]);
        let ninf_sink = UnifiedTensor::new(&g.ctx, &[f32::NEG_INFINITY], &[1]);
        let out_all_ninf = g
            .engine
            .deepseek_attend(&g.ctx, (&ninf_q, &ninf_sink), (&wt, None), &t1)
            .unwrap();
        assert!(
            read(&out_all_ninf).iter().all(|v| v.is_nan()),
            "dt_attend all -inf must output NaN"
        );
    }

    // 2. dt_round (all 3 formats): preserve NaN, +inf, -inf without clamping or shift garbage.
    for format in [
        DeepseekRounding::Fp8,
        DeepseekRounding::Fp4,
        DeepseekRounding::Fp4ByFp8,
    ] {
        let len = 32usize;
        let mut vals = vec![1.5f32; len];
        vals[0] = f32::NAN;
        vals[1] = f32::INFINITY;
        vals[2] = f32::NEG_INFINITY;
        vals[3] = -2.0;
        let t = UnifiedTensor::new(&g.ctx, &vals, &[1, len]);
        g.engine.deepseek_round(&g.ctx, format, &t).unwrap();
        let got = read(&t);
        assert!(got[0].is_nan(), "{format:?}: NaN became {}", got[0]);
        assert!(
            got[1].is_infinite() && got[1].is_sign_positive(),
            "{format:?}: +inf became {}",
            got[1]
        );
        assert!(
            got[2].is_infinite() && got[2].is_sign_negative(),
            "{format:?}: -inf became {}",
            got[2]
        );
        assert!(
            got[3..].iter().all(|v| v.is_finite()),
            "{format:?}: finite lanes became non-finite: {:?}",
            &got[3..8]
        );
    }

    // 3. dt_scores: NaN head dot product must not vanish via max(NaN, 0.0); +inf / -inf preserved.
    {
        let (rows, heads, dim, positions) = (4usize, 2usize, 4usize, 1usize);
        let q = vec![
            // row 0: head 0 has NaN, head 1 finite -> must be NaN
            f32::NAN,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            // row 1: finite q, NaN by_head -> must be NaN
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            // row 2: head 0 has +inf -> +inf
            f32::INFINITY,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            // row 3: head 0 has -inf (ReLU -> 0), head 1 has dot 4 * 0.5 = 2.0
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ];
        let k = vec![1.0f32; positions * dim];
        let w = vec![
            1.0,
            1.0, // row 0
            f32::NAN,
            1.0, // row 1
            1.0,
            1.0, // row 2
            1.0,
            0.5, // row 3
        ];
        let qt = UnifiedTensor::new(&g.ctx, &q, &[rows, heads, dim]);
        let kt = UnifiedTensor::new(&g.ctx, &k, &[positions, dim]);
        let wt = UnifiedTensor::new(&g.ctx, &w, &[rows, heads]);
        let out = g
            .engine
            .deepseek_index_scores(&g.ctx, (&qt, &wt), &kt)
            .unwrap();
        let got = read(&out);
        assert!(
            got[0].is_nan(),
            "dt_scores NaN head dot swallowed: {}",
            got[0]
        );
        assert!(
            got[1].is_nan(),
            "dt_scores NaN head weight swallowed: {}",
            got[1]
        );
        assert!(
            got[2].is_infinite() && got[2].is_sign_positive(),
            "dt_scores +inf expected, got {}",
            got[2]
        );
        assert!(
            (got[3] - 2.0).abs() < 1e-5,
            "dt_scores -inf ReLU expected 2.0, got {}",
            got[3]
        );
    }

    // 4. dt_lookup: NaN in key or match weight must propagate NaN instead of max(abs(NaN), 1e-6).
    {
        let (rows, dim) = (1usize, 1024usize); // width = 256 > DT_THREADS = 128 exercises multi-step loop
        let s = DeepseekStream {
            rows,
            dim,
            eps: 1e-6,
        };
        let stream_vals = vec![0.5f32; rows * DEEPSEEK_COPIES * dim];
        let mut found_vals = vec![0.25f32; rows * (DEEPSEEK_COPIES + 1) * dim];
        // Poison copy 0's key with NaN; copy 1's key with +inf; keep copy 2 clean; poison copy 3's weight.
        found_vals[0] = f32::NAN;
        found_vals[dim] = f32::INFINITY;
        let mut weight_vals = vec![1.0f32; DEEPSEEK_COPIES * dim];
        weight_vals[3 * dim] = f32::NAN;

        let stream = UnifiedTensor::new(&g.ctx, &stream_vals, &[rows, DEEPSEEK_COPIES, dim]);
        let found = UnifiedTensor::new(&g.ctx, &found_vals, &[rows, DEEPSEEK_COPIES + 1, dim]);
        let weight = UnifiedTensor::new(&g.ctx, &weight_vals, &[DEEPSEEK_COPIES, dim]);
        g.engine
            .deepseek_lookup(&g.ctx, &s, (&found, &weight), &stream)
            .unwrap();
        let got = read(&stream);
        assert!(
            got[0..dim].iter().all(|v| v.is_nan()),
            "dt_lookup NaN key must poison copy 0"
        );
        assert!(
            got[dim..2 * dim].iter().all(|v| v.is_nan()),
            "dt_lookup +inf key with non-zero stream must produce NaN on copy 1"
        );
        assert!(
            got[2 * dim..3 * dim].iter().all(|v| v.is_finite()),
            "dt_lookup clean copy 2 must stay finite"
        );
        assert!(
            got[3 * dim..4 * dim].iter().all(|v| v.is_nan()),
            "dt_lookup NaN weight must poison copy 3"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn moe_swiglu_and_scalar_gate_propagate_nan() {
    let (_lock, g) = gpu();
    let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&g.ctx)).unwrap();
    let (hidden, inter, experts) = (64usize, 32usize, 2usize);
    let x_vec: Vec<f32> = (0..2 * hidden)
        .map(|i| 0.5 + (i % 7) as f32 * 0.1)
        .collect();
    let x = UnifiedTensor::new(&g.ctx, &x_vec, &[2, hidden]);

    // 1. mo_swiglu with positive swiglu_limit on F16 single-row and multi-row kernels.
    for (case, poison_up) in [("nan_gate", false), ("nan_up", true)] {
        let mut gate_up = vec![0.25f32; 2 * inter * hidden];
        if poison_up {
            gate_up[inter * hidden] = f32::NAN;
        } else {
            gate_up[0] = f32::NAN;
        }
        let down = vec![0.25f32; hidden * inter];
        let clean_gate_up = vec![0.25f32; 2 * inter * hidden];
        let slots = ExpertSlots::new(&g.ctx, experts, hidden, inter)
            .and_then(|s| s.with_swiglu_limit(7.0))
            .unwrap();
        slots.write_expert_f32(&g.ctx, 0, &gate_up, &down).unwrap();
        slots
            .write_expert_f32(&g.ctx, 1, &clean_gate_up, &down)
            .unwrap();

        let wt = UnifiedTensor::new(&g.ctx, &[1.0f32], &[1]);
        let one = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_experts(&g.ctx, &slots, &x, 0, &[0], &wt, &one, false)
            .unwrap();
        let one_got = read(&one);
        assert!(
            one_got[..hidden].iter().all(|v| v.is_nan()),
            "{case}: one-row moe_experts with swiglu_limit swallowed NaN: {:?}",
            &one_got[..4]
        );

        let batch = RowBatch::from_entries(
            4,
            &[vec![1.0f32], vec![1.0f32]],
            &[vec![
                RowEntry {
                    row: 0,
                    pick: 0,
                    slot: 0,
                },
                RowEntry {
                    row: 1,
                    pick: 0,
                    slot: 1,
                },
            ]],
        )
        .unwrap();
        let bufs = RowBuffers::with_capacity(&g.ctx, &slots, 2, 2).unwrap();
        bufs.fill(&g.ctx, &batch).unwrap();
        g.engine
            .moe_experts_rows(&g.ctx, &slots, &x, &batch, &bufs, 0)
            .unwrap();
        let rows_out = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_combine_rows(&g.ctx, &slots, &batch, &bufs, &rows_out, false)
            .unwrap();
        let rows_got = read(&rows_out);
        assert!(
            rows_got[..hidden].iter().all(|v| v.is_nan()),
            "{case}: multi-row moe_experts_rows with swiglu_limit swallowed NaN: {:?}",
            &rows_got[..4]
        );
        assert!(
            rows_got[hidden..].iter().all(|v| v.is_finite()),
            "{case}: clean expert row became non-finite"
        );
    }

    // 2. FP4 slot with E8M0 scale = 255 (NaN) under swiglu_limit = 7.0.
    {
        let fp4_slots = ExpertSlots::with_encoding(&g.ctx, 1, hidden, inter, ExpertEncoding::Fp4)
            .and_then(|s| s.with_swiglu_limit(7.0))
            .unwrap();
        let codes_g = vec![0x22u8; inter * hidden / 2]; // 1.0 everywhere
        let mut scales_g = vec![127u8; inter * hidden / 32];
        scales_g[0] = 255u8; // E8M0 NaN on row 0 gate
        let codes_u = vec![0x22u8; inter * hidden / 2];
        let scales_u = vec![127u8; inter * hidden / 32];
        let codes_d = vec![0x22u8; hidden * inter / 2];
        let scales_d = vec![127u8; hidden * inter / 32];
        let bytes: Vec<u8> = [
            &codes_g[..],
            &scales_g[..],
            &codes_u[..],
            &scales_u[..],
            &codes_d[..],
            &scales_d[..],
        ]
        .concat();
        fp4_slots.write_slot_bytes(&g.ctx, 0, &bytes).unwrap();
        let wt = UnifiedTensor::new(&g.ctx, &[1.0f32], &[1]);
        let out = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_experts(&g.ctx, &fp4_slots, &x, 0, &[0], &wt, &out, false)
            .unwrap();
        let got = read(&out);
        assert!(
            got[..hidden].iter().all(|v| v.is_nan()),
            "FP4 E8M0 scale=255 with swiglu_limit swallowed NaN: {:?}",
            &got[..4]
        );
    }

    // 3. moe_scalar_gate via moe_shared_expert: NaN in shared_gate must propagate NaN.
    {
        let shared = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
        shared
            .write_expert_f32(
                &g.ctx,
                0,
                &vec![0.25f32; 2 * inter * hidden],
                &vec![0.25f32; hidden * inter],
            )
            .unwrap();
        let mut sg = vec![0.25f32; hidden];
        sg[0] = f32::NAN;
        let shared_gate = UnifiedTensor::new(&g.ctx, &sg, &[hidden]);
        let out = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_shared_expert(&g.ctx, &shared, &shared_gate, &x, 0, &out)
            .unwrap();
        let got = read(&out);
        assert!(
            got[..hidden].iter().all(|v| v.is_nan()),
            "moe_shared_expert swallowed NaN in shared_gate: {:?}",
            &got[..4]
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn deepseek_and_moe_storage_binding_limits_return_err() {
    let (_lock, g) = gpu();
    let max_bind = g.ctx.max_storage_binding_bytes();
    assert!(WgpuContext::check_storage_binding_limit(max_bind, max_bind, "ok").is_ok());
    assert!(WgpuContext::check_storage_binding_limit(max_bind + 1, max_bind, "over").is_err());

    // Output-size storage-binding checks that run on every adapter without oversized allocations.
    assert!(ExpertSlots::with_encoding(
        &g.ctx,
        (max_bind as usize / (3 * 64 * 64 * 2)) + 2,
        64,
        64,
        ExpertEncoding::F16
    )
    .is_err());
    let slots = ExpertSlots::new(&g.ctx, 2, 64, 32).unwrap();
    let over_entries = (max_bind as usize / (64 * 4)) + 16;
    assert!(RowBuffers::with_capacity(&g.ctx, &slots, 2, over_entries).is_err());

    // Oversized output in deepseek_index_scores (rows * positions * 4 > max_bind) with tiny inputs.
    {
        let side = ((max_bind / 4) as f64).sqrt().ceil() as usize + 16;
        let q = UnifiedTensor::empty(&g.ctx, &[side, 1, 4]);
        let k = UnifiedTensor::empty(&g.ctx, &[side, 4]);
        let w = UnifiedTensor::empty(&g.ctx, &[side, 1]);
        let err = g
            .engine
            .deepseek_index_scores(&g.ctx, (&q, &w), &k)
            .unwrap_err();
        assert!(err.contains("storage binding"), "{err}");
    }

    // Oversized output in moe_router_logits with modest inputs when router * rows exceeds limit.
    {
        let limits = g.ctx.device.limits();
        if limits.max_buffer_size > max_bind && max_bind <= 256 << 20 {
            let over_rows = (max_bind as usize / (64 * 4)) + 16;
            let big_x = UnifiedTensor::empty(&g.ctx, &[over_rows, 64]);
            let big_out = UnifiedTensor::empty(&g.ctx, &[over_rows, 64]);
            let small_x = UnifiedTensor::zeros(&g.ctx, &[1, 64]);
            let small_out = UnifiedTensor::zeros(&g.ctx, &[1, 64]);
            let one_w = UnifiedTensor::new(&g.ctx, &[1.0], &[1]);
            let router = UnifiedTensor::zeros(&g.ctx, &[4, 64]);
            let sg = UnifiedTensor::zeros(&g.ctx, &[64]);
            let shared = ExpertSlots::new(&g.ctx, 1, 64, 32).unwrap();
            let batch = RowBatch::from_entries(
                4,
                &[vec![1.0f32]],
                &[vec![RowEntry {
                    row: 0,
                    pick: 0,
                    slot: 0,
                }]],
            )
            .unwrap();
            let bufs = RowBuffers::with_capacity(&g.ctx, &slots, 1, 1).unwrap();
            bufs.fill(&g.ctx, &batch).unwrap();

            assert!(g
                .engine
                .moe_experts(&g.ctx, &slots, &big_x, 0, &[0], &one_w, &small_out, false)
                .is_err());
            assert!(g
                .engine
                .moe_experts(&g.ctx, &slots, &small_x, 0, &[0], &one_w, &big_out, false)
                .is_err());
            assert!(g
                .engine
                .moe_experts_rows(&g.ctx, &slots, &big_x, &batch, &bufs, 0)
                .is_err());
            assert!(g
                .engine
                .moe_combine_rows(&g.ctx, &slots, &batch, &bufs, &big_out, false)
                .is_err());
            assert!(g
                .engine
                .moe_shared_expert(&g.ctx, &shared, &sg, &big_x, 0, &small_out)
                .is_err());
            assert!(g
                .engine
                .moe_shared_expert(&g.ctx, &shared, &sg, &small_x, 0, &big_out)
                .is_err());
            assert!(g.engine.moe_router_logits(&g.ctx, &router, &big_x).is_err());

            // All 9 deepseek_text entry points reject buffers above max_storage_binding_bytes.
            let over_stream_rows = (max_bind as usize / (DEEPSEEK_COPIES * 64 * 4)) + 4;
            let big_stream = UnifiedTensor::empty(&g.ctx, &[over_stream_rows, DEEPSEEK_COPIES, 64]);
            let big_mixes = UnifiedTensor::empty(&g.ctx, &[over_stream_rows, DEEPSEEK_MIXES]);
            let proj = UnifiedTensor::zeros(&g.ctx, &[DEEPSEEK_MIXES, DEEPSEEK_COPIES * 64]);
            let coeff = UnifiedTensor::zeros(&g.ctx, &[4 + DEEPSEEK_MIXES]);
            let norm = UnifiedTensor::zeros(&g.ctx, &[64]);
            let ds = DeepseekStream {
                rows: over_stream_rows,
                dim: 64,
                eps: 1e-6,
            };
            assert!(g
                .engine
                .deepseek_mixes(&g.ctx, &ds, &big_stream, (&proj, &coeff), (2, 1e-6))
                .is_err());
            assert!(g
                .engine
                .deepseek_merge(&g.ctx, &ds, &big_stream, (&big_mixes, &norm))
                .is_err());
            let sub_out = UnifiedTensor::empty(&g.ctx, &[over_stream_rows, 64]);
            assert!(g
                .engine
                .deepseek_spread(&g.ctx, &ds, (&sub_out, &big_mixes), &big_stream)
                .is_err());
            let big_angles = UnifiedTensor::empty(&g.ctx, &[over_rows, 16]);
            let dv = DeepseekVectors {
                rows: over_rows,
                each: 1,
                dim: 64,
                turned: 16,
            };
            assert!(g
                .engine
                .deepseek_turn(&g.ctx, &dv, (&big_angles, false), &big_x)
                .is_err());
            let big_q = UnifiedTensor::empty(&g.ctx, &[over_rows, 1, 64]);
            let big_tbl = UnifiedTensor::from_u32(&g.ctx, &vec![0u32; over_rows], &[over_rows, 1]);
            let sink1 = UnifiedTensor::zeros(&g.ctx, &[1]);
            assert!(g
                .engine
                .deepseek_attend(&g.ctx, (&big_q, &sink1), (&small_x, None), &big_tbl)
                .is_err());
            assert!(g
                .engine
                .deepseek_round(&g.ctx, DeepseekRounding::Fp8, &big_x)
                .is_err());
            assert!(g
                .engine
                .deepseek_pool(&g.ctx, (&big_x, &big_out), 2)
                .is_err());
            let big_found =
                UnifiedTensor::empty(&g.ctx, &[over_stream_rows, DEEPSEEK_COPIES + 1, 64]);
            let lweight = UnifiedTensor::zeros(&g.ctx, &[DEEPSEEK_COPIES, 64]);
            assert!(g
                .engine
                .deepseek_lookup(&g.ctx, &ds, (&big_found, &lweight), &big_stream)
                .is_err());
        } else {
            eprintln!(
                "skipped: oversized buffer binding test requires max_buffer_size ({}) > max_storage_binding_bytes ({max_bind}) <= 256 MiB",
                limits.max_buffer_size
            );
        }
    }
}
