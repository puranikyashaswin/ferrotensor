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

use ferrotensor_backend::mxfp::{fp8_blocks_to_f16, mxfp4_to_f16};
use ferrotensor_backend::{
    moe_route_sqrt_softplus, ComputeEngine, ExpertEncoding, ExpertSlots, UnifiedTensor, WgpuContext,
};
use gpu_lock::GpuLock;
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

fn widen(v: Vec<half::f16>) -> Vec<f32> {
    v.into_iter().map(half::f16::to_f32).collect()
}

fn mxfp4_expert(
    w1: (&[u8], &[u8]),
    w3: (&[u8], &[u8]),
    w2: (&[u8], &[u8]),
    hidden: usize,
    inter: usize,
) -> Expert {
    let mut gate_up = widen(mxfp4_to_f16(w1.0, w1.1, inter, hidden).unwrap());
    gate_up.extend(widen(mxfp4_to_f16(w3.0, w3.1, inter, hidden).unwrap()));
    Expert {
        gate_up,
        down: widen(mxfp4_to_f16(w2.0, w2.1, hidden, inter).unwrap()),
    }
}

fn fp8_expert(
    w1: (&[u8], &[u8]),
    w3: (&[u8], &[u8]),
    w2: (&[u8], &[u8]),
    hidden: usize,
    inter: usize,
) -> Expert {
    let mut gate_up = widen(fp8_blocks_to_f16(w1.0, w1.1, inter, hidden, 32).unwrap());
    gate_up.extend(widen(
        fp8_blocks_to_f16(w3.0, w3.1, inter, hidden, 32).unwrap(),
    ));
    Expert {
        gate_up,
        down: widen(fp8_blocks_to_f16(w2.0, w2.1, hidden, inter, 32).unwrap()),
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
