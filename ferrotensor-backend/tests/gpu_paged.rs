//! Attention over a key-value cache in pages against an f64 reference, for steps
//! whose rows belong to many sequences.
//!
//! These need a GPU (a software one will do), so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test gpu_paged -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "support/mod.rs"]
mod support;

use ferrotensor_backend::{
    ComputeEngine, DType, PagedHeads, PagedRows, PagedSpan, RopeFreqs, UnifiedTensor, WgpuContext,
    PAGE,
};
use gpu_lock::GpuLock;
use std::sync::OnceLock;

fn max_abs_diff_f64(got: &[f32], want: &[f64]) -> f64 {
    support::max_abs_diff_f64(got, want)
}

fn max_abs_diff_f32(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let (gf, wf) = (f64::from(g), f64::from(w));
        if !gf.is_finite() || !wf.is_finite() {
            return f64::NAN;
        }
        let d = (gf - wf).abs();
        if d > worst {
            worst = d;
        }
    }
    worst
}

fn assert_max_abs_diff_le(label: &str, got: &[f32], want: &[f64], tol: f64) {
    let diff = max_abs_diff_f64(got, want);
    assert!(
        diff.is_finite() && diff <= tol,
        "{label}: max abs diff {diff:.3e} exceeds {tol:.3e}"
    );
}

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

/// The shared GPU and the lock that keeps every other test of this binary off it.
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

/// The values of `t`, those of an f16 tensor widened.
fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec_widened(ctx)).unwrap()
}

/// Deterministic values in [-1, 1).
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

/// `x` rounded to f16, as an f16 cache holds it.
fn half(x: f32) -> f32 {
    let mut one = [x];
    UnifiedTensor::round_through_f16(&mut one);
    one[0]
}

/// A sequence of a step: its length before the step, its rows in it, and the
/// places of its pages.
struct Sequence {
    position: usize,
    rows: usize,
    pages: Vec<u32>,
}

/// Query heads, KV heads and values of a head.
type Shape = (usize, usize, usize);

/// A cache with room for `pages` pages whose every position holds values of its
/// own, and the values on the host by `[place][kv_head][head_dim]`.
struct Cache {
    k: UnifiedTensor,
    v: UnifiedTensor,
    k_host: Vec<f32>,
    v_host: Vec<f32>,
}

fn cache(ctx: &WgpuContext, pages: usize, (_, kv_heads, dim): Shape, f16: bool) -> Cache {
    let shape = [pages, kv_heads, PAGE, dim];
    let n: usize = shape.iter().product();
    let upload = |data: &[f32]| {
        if f16 {
            UnifiedTensor::from_f32_as_f16(ctx, data, &shape)
        } else {
            UnifiedTensor::new(ctx, data, &shape)
        }
    };
    let held = |seed| -> Vec<f32> {
        let mut data = values(n, seed);
        if f16 {
            UnifiedTensor::round_through_f16(&mut data);
        }
        data
    };
    let (k_host, v_host) = (held(1), held(2));
    Cache {
        k: upload(&k_host),
        v: upload(&v_host),
        k_host,
        v_host,
    }
}

/// The first value of KV head `head` at position `slot` of the page at `place`.
fn at(place: u32, head: usize, slot: usize, (_, kv_heads, dim): Shape) -> usize {
    ((place as usize * kv_heads + head) * PAGE + slot) * dim
}

/// The attention of row `r` of the step's rows for `head`, in f64.
fn reference(
    c: &Cache,
    q: &[f32],
    s: &Sequence,
    (row, position): (usize, usize),
    window: usize,
    head: usize,
    shape: Shape,
) -> Vec<f64> {
    let (heads, kv_heads, dim) = shape;
    let q = &q[(row * heads + head) * dim..][..dim];
    let kv = head / (heads / kv_heads);
    let begin = if window == 0 {
        0
    } else {
        (position + 1).saturating_sub(window)
    };
    let spot = |p: usize| at(s.pages[p / PAGE], kv, p % PAGE, shape);
    let scores: Vec<f64> = (begin..=position)
        .map(|p| {
            let k = &c.k_host[spot(p)..][..dim];
            let dot: f64 = q
                .iter()
                .zip(k)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            dot / (dim as f64).sqrt()
        })
        .collect();
    let top = scores.iter().copied().fold(f64::MIN, f64::max);
    let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut out = vec![0.0; dim];
    for (p, w) in (begin..=position).zip(&weights) {
        for (o, v) in out.iter_mut().zip(&c.v_host[spot(p)..][..dim]) {
            *o += w / total * f64::from(*v);
        }
    }
    out
}

/// The spans of `sequences` with every page they have.
fn spans(sequences: &[Sequence]) -> Vec<PagedSpan<'_>> {
    sequences
        .iter()
        .map(|s| PagedSpan {
            position: s.position,
            rows: s.rows,
            first_page: 0,
            pages: &s.pages,
            block: false,
        })
        .collect()
}

/// Sequences that decode, one short and one long, parts of prompts, and two that
/// share their first pages; the pages lie in no order.
fn mixed() -> (Vec<Sequence>, usize) {
    let sequence = |position, rows, pages: &[u32]| Sequence {
        position,
        rows,
        pages: pages.to_vec(),
    };
    let sequences = vec![
        sequence(0, 1, &[5]),
        sequence(700, 1, &[9, 2, 14, 0, 7, 11]),
        sequence(250, 9, &[9, 2, 13]),
        sequence(127, 1, &[3]),
        sequence(128, 1, &[3, 1]),
        sequence(0, 40, &[12]),
        sequence(383, 1, &[4, 8, 10]),
        // Its rows see whole tiles of 64 keys.
        sequence(300, 70, &[15, 6, 16]),
    ];
    (sequences, 17)
}

#[test]
#[ignore = "needs a GPU"]
fn attention_over_pages_matches_f64_for_rows_of_many_sequences() {
    let (_lock, g) = gpu();
    let (sequences, pages) = mixed();
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
    let coop_was_on = g.engine.flash_coop_active();
    let has_coop = coop_was_on && g.ctx.profile().attends_long_spans_on_matrices();
    // Query heads, KV heads and head sizes of Muse Glimmer 1.5 with fewer KV heads,
    // Llama 3 and SmolLM2, and one of a small test model.
    for (shape, window, slots, most) in [
        ((16, 1, 128), 0, 10_000, None),
        ((16, 1, 128), 300, 7, None),
        ((16, 1, 128), 300, 7, Some(8)),
        ((8, 2, 256), 0, 10_000, None),
        ((8, 2, 64), 0, 10_000, None),
        ((8, 2, 64), 100, 20, Some(2)),
        ((9, 3, 64), 129, 1, None),
        ((4, 4, 8), 0, 10_000, None),
        ((6, 2, 20), 5, 16, None),
    ] {
        // Long spans once on the kernel of a page and a row, then on cooperative matrices, on a
        // card that has them.
        for (f16, coop) in [(false, false), (true, false), (true, true)] {
            if coop && !has_coop {
                continue;
            }
            g.engine.set_flash_coop(coop);
            let (heads, kv_heads, dim) = shape;
            let c = cache(&g.ctx, pages, shape, f16);
            let q_host = values(rows * heads * dim, 3);
            let q = UnifiedTensor::new(&g.ctx, &q_host, &[rows, heads, dim]);
            let out = UnifiedTensor::zeros(&g.ctx, &[rows, heads, dim]);
            let table = PagedRows::in_passes(
                &g.ctx,
                &spans(&sequences),
                (window > 0).then_some(window as u32),
                (heads, dim),
                slots,
            )
            .unwrap();
            assert_eq!(table.len(), rows);
            let before = g.engine.coop_dispatches();
            g.engine
                .paged_attention_in_parts(&g.ctx, &table, &q, (&c.k, &c.v, kv_heads), &out, most)
                .unwrap();
            let long = coop && matches!(dim, 64 | 128) && most.is_none();
            assert_eq!(g.engine.coop_dispatches() - before, 2 * u64::from(long));
            let got = read(&g.ctx, &out);
            let mut worst = 0f64;
            let mut row = 0;
            for s in &sequences {
                for r in 0..s.rows {
                    for head in 0..heads {
                        let place = (row, s.position + r);
                        let want = reference(&c, &q_host, s, place, window, head, shape);
                        let slice = &got[(row * heads + head) * dim..][..dim];
                        let err = max_abs_diff_f64(slice, &want);
                        assert!(
                            err.is_finite(),
                            "{shape:?}, window {window}, f16 {f16}, coop {coop}: non-finite output"
                        );
                        worst = worst.max(err);
                    }
                    row += 1;
                }
            }
            eprintln!("{shape:?}, window {window}, f16 {f16}, coop {coop}: within {worst:.2e}");
            let limit = if f16 { 1e-5 } else { 1e-6 };
            assert!(
                worst.is_finite() && worst < limit,
                "{shape:?}, window {window}, f16 {f16}, coop {coop}: {worst}"
            );
        }
    }
    g.engine.set_flash_coop(coop_was_on);
}

#[test]
#[ignore = "needs a GPU"]
fn rows_are_rotated_by_their_position_and_stored_in_their_place() {
    let (_lock, g) = gpu();
    let (sequences, pages) = mixed();
    let shape = (4, 2, 32);
    let (heads, kv_heads, dim) = shape;
    let table = PagedRows::new(&g.ctx, &spans(&sequences), None, (heads, dim)).unwrap();
    let (rows, width) = (table.len(), kv_heads * dim);
    let positions: Vec<usize> = sequences
        .iter()
        .flat_map(|s| (0..s.rows).map(|r| s.position + r))
        .collect();
    // The rotation, by a base frequency and by a table, on the queries' heads.
    let x = values(rows * heads * dim, 5);
    let x_t = UnifiedTensor::new(&g.ctx, &x, &[rows, heads * dim]);
    let scaled: Vec<f32> = (0..dim / 2).map(|i| 0.5 / (1.0 + i as f32)).collect();
    let freqs = RopeFreqs::new(&g.ctx, &scaled, dim).unwrap();
    for freqs in [None, Some(&freqs)] {
        let out = UnifiedTensor::zeros(&g.ctx, &[rows, heads * dim]);
        g.engine
            .paged_rope(&g.ctx, &table, (&x_t, &out), (10_000.0, freqs))
            .unwrap();
        let got = read(&g.ctx, &out);
        for (row, &position) in positions.iter().enumerate() {
            for head in 0..heads {
                let first = (row * heads + head) * dim;
                for i in 0..dim / 2 {
                    let (a, b) = (f64::from(x[first + i]), f64::from(x[first + dim / 2 + i]));
                    let inverse = match freqs {
                        Some(_) => f64::from(scaled[i]),
                        None => 10_000f64.powf(-2.0 * i as f64 / dim as f64),
                    };
                    let (sin, cos) = (position as f64 * inverse).sin_cos();
                    let want = [a * cos - b * sin, a * sin + b * cos];
                    for (at, want) in [first + i, first + dim / 2 + i].into_iter().zip(want) {
                        let err = (f64::from(got[at]) - want).abs();
                        // The angle itself is an f32 of up to 700.
                        assert!(err < 2e-4, "row {row} head {head} pair {i}: {err}");
                    }
                }
            }
        }
    }
    // The store, which leaves every other place as it was.
    let (keys, vals) = (values(rows * width, 6), values(rows * width, 7));
    let key_t = UnifiedTensor::new(&g.ctx, &keys, &[rows, width]);
    let value_t = UnifiedTensor::new(&g.ctx, &vals, &[rows, width]);
    for f16 in [false, true] {
        let mut c = cache(&g.ctx, pages, shape, f16);
        g.engine
            .paged_store(&g.ctx, &table, (&key_t, &value_t), (&c.k, &c.v, kv_heads))
            .unwrap();
        let mut row = 0;
        for s in &sequences {
            for p in s.position..s.position + s.rows {
                for head in 0..kv_heads {
                    let place = at(s.pages[p / PAGE], head, p % PAGE, shape);
                    for i in 0..dim {
                        let from = (row * kv_heads + head) * dim + i;
                        let kept = |x: f32| if f16 { half(x) } else { x };
                        c.k_host[place + i] = kept(keys[from]);
                        c.v_host[place + i] = kept(vals[from]);
                    }
                }
                row += 1;
            }
        }
        // Two sequences share a page, and only one of them writes to it.
        assert!(read(&g.ctx, &c.k) == c.k_host, "keys, f16 {f16}");
        assert!(read(&g.ctx, &c.v) == c.v_host, "values, f16 {f16}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn joined_rows_are_split_by_their_position_into_their_place() {
    let (_lock, g) = gpu();
    let (sequences, pages) = mixed();
    for (head_dim, theta) in [(32, Some(500_000.0)), (128, None), (8, Some(10_000.0))] {
        let shape = (4, 2, head_dim);
        let q_heads = 4usize;
        let kv_heads = 2usize;
        let q_width = q_heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let width = q_width + 2 * kv_width;
        let eps = 1e-5f32;
        let table = PagedRows::new(&g.ctx, &spans(&sequences), None, (4, head_dim)).unwrap();
        let rows = table.len();
        let joined = values(rows * width, 8);
        let joined_t = UnifiedTensor::new(&g.ctx, &joined, &[rows, width]);
        for f16 in [false, true] {
            let c = cache(&g.ctx, pages, shape, f16);
            let q = UnifiedTensor::zeros(&g.ctx, &[rows, q_width]);
            let q_weights: Vec<f32> = (0..head_dim).map(|i| 0.75 + i as f32 * 0.01).collect();
            let k_weights: Vec<f32> = (0..head_dim).map(|i| 1.25 - i as f32 * 0.005).collect();
            let mut norms_vec = Vec::with_capacity(2 * head_dim);
            norms_vec.extend_from_slice(&q_weights);
            norms_vec.extend_from_slice(&k_weights);
            let norms = UnifiedTensor::new(&g.ctx, &norms_vec, &[2, head_dim]);
            let all = PagedHeads {
                width,
                first: 0,
                q_heads,
                kv_heads,
                theta,
                norms: &norms,
                eps,
            };
            let run = |heads: &PagedHeads<'_>, q: Option<&UnifiedTensor>| {
                let kv = (&c.k, &c.v);
                g.engine
                    .paged_split_heads(&g.ctx, &table, &joined_t, heads, q, kv)
                    .unwrap();
            };
            if f16 {
                run(&all, Some(&q));
            } else {
                // The keys and values alone, from further on in the rows, and then all
                // of it, which writes the same.
                let kv = PagedHeads {
                    first: q_width,
                    q_heads: 0,
                    ..all
                };
                run(&kv, None);
                let first = read(&g.ctx, &c.k);
                run(&all, Some(&q));
                assert!(first == read(&g.ctx, &c.k), "keys without queries");
            }
            let (got_q, got_k, got_v) = (read(&g.ctx, &q), read(&g.ctx, &c.k), read(&g.ctx, &c.v));
            let half_dim = head_dim / 2;
            let norm_rot = |src: &[f32], weights: &[f32], pos: usize| -> Vec<f32> {
                let sum_sq: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let inv_rms = (sum_sq / head_dim as f64 + f64::from(eps)).sqrt().recip();
                let mut out = vec![0.0f32; head_dim];
                for i in 0..half_dim {
                    let a = f64::from(src[i]) * inv_rms * f64::from(weights[i]);
                    let b =
                        f64::from(src[i + half_dim]) * inv_rms * f64::from(weights[i + half_dim]);
                    if let Some(th) = theta {
                        let angle =
                            pos as f64 * f64::from(th).powf(-2.0 * i as f64 / head_dim as f64);
                        let (sin_a, cos_a) = angle.sin_cos();
                        out[i] = (a * cos_a - b * sin_a) as f32;
                        out[i + half_dim] = (a * sin_a + b * cos_a) as f32;
                    } else {
                        out[i] = a as f32;
                        out[i + half_dim] = b as f32;
                    }
                }
                out
            };
            let mut worst = 0f64;
            let mut row = 0;
            for s in &sequences {
                for p in s.position..s.position + s.rows {
                    let one = &joined[row * width..][..width];
                    let mut near = |got: f32, want: f32, step: f64| {
                        let err = max_abs_diff_f32(&[got], &[want]);
                        assert!(err.is_finite() && err < step, "row {row}: {got} for {want}");
                        worst = worst.max(err);
                    };
                    // With RoPE active, the angle is an f32 of up to 700 (as in paged_rope above).
                    let rot_step = if theta.is_some() { 2e-4 } else { 2e-6 };
                    for head in 0..q_heads {
                        let want = norm_rot(&one[head * head_dim..][..head_dim], &q_weights, p);
                        for i in 0..head_dim {
                            near(
                                got_q[(row * q_heads + head) * head_dim + i],
                                want[i],
                                rot_step,
                            );
                        }
                    }
                    for head in 0..kv_heads {
                        let want_k =
                            norm_rot(&one[q_width + head * head_dim..][..head_dim], &k_weights, p);
                        let want_v = &one[q_width + kv_width + head * head_dim..][..head_dim];
                        let place = at(s.pages[p / PAGE], head, p % PAGE, shape);
                        // An f16 of up to 4 is off by up to 2^-10.
                        let k_step = if f16 { 1.1e-3 } else { rot_step };
                        let v_step = if f16 { 1.1e-3 } else { 2e-6 };
                        for i in 0..head_dim {
                            near(got_k[place + i], want_k[i], k_step);
                            near(got_v[place + i], want_v[i], v_step);
                        }
                    }
                    row += 1;
                }
            }
            eprintln!("heads of {head_dim}, f16 {f16}: within {worst:.2e}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn wrong_sizes_and_pages_outside_the_cache_are_errors() {
    let (_lock, g) = gpu();
    let shape = (4, 2, 32);
    let c = cache(&g.ctx, 3, shape, false);
    let step = |place: u32| {
        let pages = [place];
        let span = PagedSpan {
            position: 4,
            rows: 2,
            first_page: 0,
            pages: &pages,
            block: false,
        };
        PagedRows::new(&g.ctx, &[span], None, (4, 32)).unwrap()
    };
    let t = |n: usize| UnifiedTensor::zeros(&g.ctx, &[2, n]);
    let kv = (&c.k, &c.v, 2);
    let run = |rows: &PagedRows, q: &UnifiedTensor, out: &UnifiedTensor| {
        g.engine.paged_attention(&g.ctx, rows, q, kv, out)
    };
    assert_eq!(run(&step(2), &t(128), &t(128)), Ok(()));
    assert!(run(&step(3), &t(128), &t(128)).is_err());
    assert!(run(&step(2), &t(64), &t(128)).is_err());
    assert!(run(&step(2), &t(128), &t(64)).is_err());
    let store = |keys: &UnifiedTensor| g.engine.paged_store(&g.ctx, &step(0), (keys, &t(64)), kv);
    assert_eq!(store(&t(64)), Ok(()));
    assert!(store(&t(32)).is_err());
    let f16 = UnifiedTensor::zeros_f16(&g.ctx, &[2, 64]);
    assert!(store(&f16).is_err());
    assert_eq!(f16.dtype, DType::FP16);
    assert!(PagedRows::new(&g.ctx, &[], None, (4, 32)).is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_selected_matches_dense_paged_attention_across_chunks() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (16usize, 2usize, 256usize);
    for half in [false, true] {
        let shape = [5, kv_heads, PAGE, head_dim];
        let mk = |seed| {
            let v = values(shape.iter().product(), seed);
            if half {
                UnifiedTensor::from_f32_as_f16(&g.ctx, &v, &shape)
            } else {
                UnifiedTensor::new(&g.ctx, &v, &shape)
            }
        };
        let (k, v) = (mk(91), mk(92));
        let pages_host: [u32; 3] = [4, 1, 3];
        let pages_dev = UnifiedTensor::from_u32(&g.ctx, &pages_host, &[pages_host.len()]);
        let q = UnifiedTensor::new(
            &g.ctx,
            &values(heads * head_dim, 93),
            &[1, heads * head_dim],
        );
        for pos in [60usize, 300usize] {
            let span = PagedSpan {
                position: pos,
                rows: 1,
                first_page: 0,
                pages: &pages_host[..pos / PAGE + 1],
                block: false,
            };
            let rows = PagedRows::new(&g.ctx, &[span], None, (heads, head_dim)).unwrap();
            let dense_out = UnifiedTensor::empty(&g.ctx, &[1, heads * head_dim]);
            g.engine
                .paged_attention(&g.ctx, &rows, &q, (&k, &v, kv_heads), &dense_out)
                .unwrap();
            let all_pos: Vec<u32> = (0..=pos as u32).collect();
            let selected = UnifiedTensor::from_u32(&g.ctx, &all_pos, &[all_pos.len()]);
            let sel_out = UnifiedTensor::empty(&g.ctx, &[1, heads * head_dim]);
            g.engine
                .paged_attention_selected(
                    &g.ctx,
                    (heads, kv_heads, head_dim),
                    (&q, &sel_out),
                    (&k, &v),
                    (&selected, all_pos.len()),
                    (&pages_dev, pos / PAGE + 1),
                )
                .unwrap();
            let (want, got) = (read(&g.ctx, &dense_out), read(&g.ctx, &sel_out));
            let err = max_abs_diff_f32(&got, &want);
            assert!(
                err.is_finite() && err < 1e-4,
                "half {half} pos {pos}: max diff {err}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_selected_matches_independent_sparse_f64_reference() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (12usize, 3usize, 64usize);
    let pool_pages = 6usize;
    let shape = [pool_pages, kv_heads, PAGE, head_dim];
    let pages_host: [u32; 4] = [5, 2, 0, 4];
    let pages_dev = UnifiedTensor::from_u32(&g.ctx, &pages_host, &[pages_host.len()]);
    let q_host = values(heads * head_dim, 311);
    let q = UnifiedTensor::new(&g.ctx, &q_host, &[1, heads * head_dim]);
    // Non-contiguous, unsorted sparse positions spanning 4 pages and >1 chunk (150 keys).
    let mut sparse_pos = Vec::with_capacity(150);
    for i in 0..150u32 {
        let pos = (i * 37 + 11) % (4 * PAGE as u32);
        sparse_pos.push(pos);
    }
    let selected = UnifiedTensor::from_u32(&g.ctx, &sparse_pos, &[sparse_pos.len()]);

    for half_mode in [false, true] {
        let mut k_host = values(shape.iter().product(), 312);
        let mut v_host = values(shape.iter().product(), 313);
        if half_mode {
            for x in k_host.iter_mut().chain(&mut v_host) {
                *x = half(*x);
            }
        }
        let k = if half_mode {
            UnifiedTensor::from_f32_as_f16(&g.ctx, &k_host, &shape)
        } else {
            UnifiedTensor::new(&g.ctx, &k_host, &shape)
        };
        let v = if half_mode {
            UnifiedTensor::from_f32_as_f16(&g.ctx, &v_host, &shape)
        } else {
            UnifiedTensor::new(&g.ctx, &v_host, &shape)
        };
        let out = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
        g.engine
            .paged_attention_selected(
                &g.ctx,
                (heads, kv_heads, head_dim),
                (&q, &out),
                (&k, &v),
                (&selected, sparse_pos.len()),
                (&pages_dev, pages_host.len()),
            )
            .unwrap();
        let got = read(&g.ctx, &out);

        // Independent f64 CPU reference over the exact sparse position list.
        let scale = (head_dim as f64).sqrt().recip();
        let mut want = vec![0.0f64; heads * head_dim];
        for h in 0..heads {
            let kvh = h / (heads / kv_heads);
            let qh = &q_host[h * head_dim..(h + 1) * head_dim];
            let mut scores = Vec::with_capacity(sparse_pos.len());
            let mut max_s = f64::NEG_INFINITY;
            for &pos in &sparse_pos {
                let page = pages_host[(pos as usize) / PAGE];
                let slot = (pos as usize) % PAGE;
                let base = at(page, kvh, slot, (heads, kv_heads, head_dim));
                let s: f64 = qh
                    .iter()
                    .zip(&k_host[base..base + head_dim])
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push((s, base));
            }
            let mut denom = 0.0f64;
            for &(s, base) in &scores {
                let w = (s - max_s).exp();
                denom += w;
                for d in 0..head_dim {
                    want[h * head_dim + d] += w * f64::from(v_host[base + d]);
                }
            }
            for d in 0..head_dim {
                want[h * head_dim + d] /= denom;
            }
        }
        assert_max_abs_diff_le(
            &format!("paged_attention_selected sparse f64 (half={half_mode})"),
            &got,
            &want,
            1e-5,
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_selected_rejects_non_u32_index_buffers() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (2usize, 1usize, 16usize);
    let k = UnifiedTensor::zeros(&g.ctx, &[2, kv_heads, PAGE, head_dim]);
    let v = UnifiedTensor::zeros(&g.ctx, &[2, kv_heads, PAGE, head_dim]);
    let q = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let out = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let good_sel = UnifiedTensor::from_u32(&g.ctx, &[0u32], &[1]);
    let good_pages = UnifiedTensor::from_u32(&g.ctx, &[0u32], &[1]);
    let bad_f32 = UnifiedTensor::new(&g.ctx, &[0.0f32], &[1]);
    let bad_f16 = UnifiedTensor::zeros_f16(&g.ctx, &[1]);
    let bad_q8 = UnifiedTensor::from_f32_as_q8(&g.ctx, &[0.0; 32], &[1, 32]).unwrap();

    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q, &out),
            (&k, &v),
            (&bad_f32, 1),
            (&good_pages, 1),
        )
        .is_err());
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q, &out),
            (&k, &v),
            (&good_sel, 1),
            (&bad_f32, 1),
        )
        .is_err());
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q, &out),
            (&k, &v),
            (&bad_f16, 1),
            (&good_pages, 1),
        )
        .is_err());
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q, &out),
            (&k, &v),
            (&good_sel, 1),
            (&bad_f16, 1),
        )
        .is_err());
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q, &out),
            (&k, &v),
            (&bad_q8, 1),
            (&good_pages, 1),
        )
        .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_ignores_stale_nans_in_unseen_and_freed_page_slots() {
    // Stale NaNs left in freed page slots past `len` or before a sliding window
    // must never multiply by 0.0 and poison attention output.
    let (_lock, g) = gpu();
    let shape = (4usize, 2usize, 32usize);
    let (heads, kv_heads, dim) = shape;
    let total_elems = 2 * kv_heads * PAGE * dim;
    let mut k_host = values(total_elems, 401);
    let mut v_host = values(total_elems, 402);

    // Poison slots 0..3 (before sliding window for position 10 with window=6 -> sees 5..=10)
    // AND slots 11..PAGE (past len=11 on page 0, simulating a freed page from an older owner).
    for kvh in 0..kv_heads {
        for slot in (0..4).chain(11..PAGE) {
            let base = at(0, kvh, slot, shape);
            for d in 0..dim {
                k_host[base + d] = f32::NAN;
                v_host[base + d] = f32::NAN;
            }
        }
    }

    let q_host = values(heads * dim, 403);
    let q = UnifiedTensor::new(&g.ctx, &q_host, &[1, heads, dim]);
    let seq = Sequence {
        position: 10,
        rows: 1,
        pages: vec![0],
    };
    let span = PagedSpan {
        position: 10,
        rows: 1,
        first_page: 0,
        pages: &[0],
        block: false,
    };
    let window = 6usize;
    let table = PagedRows::new(&g.ctx, &[span], Some(window as u32), (heads, dim)).unwrap();

    for f16 in [false, true] {
        let mut kh = k_host.clone();
        let mut vh = v_host.clone();
        if f16 {
            for x in kh.iter_mut().chain(&mut vh) {
                if x.is_finite() {
                    *x = half(*x);
                }
            }
        }
        let k = if f16 {
            UnifiedTensor::from_f32_as_f16(&g.ctx, &kh, &[2, kv_heads, PAGE, dim])
        } else {
            UnifiedTensor::new(&g.ctx, &kh, &[2, kv_heads, PAGE, dim])
        };
        let v = if f16 {
            UnifiedTensor::from_f32_as_f16(&g.ctx, &vh, &[2, kv_heads, PAGE, dim])
        } else {
            UnifiedTensor::new(&g.ctx, &vh, &[2, kv_heads, PAGE, dim])
        };
        let c = Cache {
            k,
            v,
            k_host: kh,
            v_host: vh,
        };
        let out = UnifiedTensor::zeros(&g.ctx, &[1, heads, dim]);
        g.engine
            .paged_attention(&g.ctx, &table, &q, (&c.k, &c.v, kv_heads), &out)
            .unwrap();
        let got = read(&g.ctx, &out);
        for head in 0..heads {
            let want = reference(&c, &q_host, &seq, (0, 10), window, head, shape);
            let slice = &got[head * dim..(head + 1) * dim];
            assert_max_abs_diff_le(
                &format!("freed-page NaN isolation head {head} f16={f16}"),
                slice,
                &want,
                if f16 { 1e-5 } else { 1e-6 },
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn coop_matmul_overflow_marks_only_the_overflowing_row() {
    // When row 1 of a shared tile overflows f16 (> 65504), row 0 must stay
    // exact and finite while row 1 gets NaN and the overflow counter increments.
    let (_lock, g) = gpu();
    if !g.engine.coop_matmul_active() {
        eprintln!(
            "coop_matmul_overflow_marks_only_the_overflowing_row: skipped (adapter {} has no active cooperative matmul)",
            g.ctx.adapter_info()
        );
        return;
    }
    let (m, k, n) = (4usize, 64usize, 32usize);
    let mut a_host = values(m * k, 501);
    let b_host: Vec<f32> = values(k * n, 502).into_iter().map(half).collect();
    // Overflow ONLY row 1 (not row 0, 2, or 3).
    a_host[k + 7] = 70_000.0;

    let a = UnifiedTensor::new(&g.ctx, &a_host, &[m, k]);
    let b = UnifiedTensor::from_f32_as_f16(&g.ctx, &b_host, &[k, n]);
    let c = UnifiedTensor::zeros(&g.ctx, &[m, n]);
    let ov0 = pollster::block_on(g.engine.coop_f16_overflows(&g.ctx)).unwrap();
    g.engine.matmul(&g.ctx, &a, &b, &c);
    let ov1 = pollster::block_on(g.engine.coop_f16_overflows(&g.ctx)).unwrap();
    assert!(ov1 > ov0, "expected coop overflow counter increment");

    let got = read(&g.ctx, &c);
    assert!(
        got[n..2 * n].iter().any(|v| v.is_nan()),
        "overflowing row 1 must be poisoned with NaN"
    );
    for row in [0usize, 2, 3] {
        let mut want = vec![0.0f64; n];
        for col in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += f64::from(half(a_host[row * k + kk])) * f64::from(b_host[kk * n + col]);
            }
            want[col] = acc;
        }
        assert_max_abs_diff_le(
            &format!("coop sibling row {row} must stay exact and finite"),
            &got[row * n..(row + 1) * n],
            &want,
            1e-4,
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_selected_guards_bounds_and_extreme_scores() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (1usize, 1usize, 4usize);

    // Undersized V tensor and mismatched/empty KV shapes must fail on the host.
    let k2 = UnifiedTensor::zeros(&g.ctx, &[2, kv_heads, PAGE, head_dim]);
    let v1 = UnifiedTensor::zeros(&g.ctx, &[1, kv_heads, PAGE, head_dim]);
    let k0 = UnifiedTensor::zeros(&g.ctx, &[0, kv_heads, PAGE, head_dim]);
    let q_zero = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let out = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let sel_128 = UnifiedTensor::from_u32(&g.ctx, &[128u32], &[1]);
    let pages_01 = UnifiedTensor::from_u32(&g.ctx, &[0u32, 1u32], &[2]);
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_zero, &out),
            (&k2, &v1),
            (&sel_128, 1),
            (&pages_01, 2),
        )
        .is_err());
    assert!(g
        .engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_zero, &out),
            (&k0, &k0),
            (&sel_128, 1),
            (&pages_01, 1),
        )
        .is_err());

    // Logical num_pages = 1 must never read physical page 1 even though V holds it.
    let mut k_host = vec![0.0f32; 2 * kv_heads * PAGE * head_dim];
    let mut v_host = vec![0.0f32; 2 * kv_heads * PAGE * head_dim];
    k_host[0] = 1.0;
    v_host[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let p1 = PAGE * head_dim;
    k_host[p1] = 1.0;
    v_host[p1..p1 + 4].copy_from_slice(&[10.0, 20.0, 30.0, 40.0]);
    let k = UnifiedTensor::new(&g.ctx, &k_host, &[2, kv_heads, PAGE, head_dim]);
    let v = UnifiedTensor::new(&g.ctx, &v_host, &[2, kv_heads, PAGE, head_dim]);
    let out_iso = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_zero, &out_iso),
            (&k, &v),
            (&sel_128, 1),
            (&pages_01, 1),
        )
        .unwrap();
    assert_eq!(read(&g.ctx, &out_iso), vec![0.0, 0.0, 0.0, 0.0]);

    // Out-of-range physical page id must also mask cleanly without NaN or OOB access.
    let pages_bad = UnifiedTensor::from_u32(&g.ctx, &[99u32], &[1]);
    let sel_0 = UnifiedTensor::from_u32(&g.ctx, &[0u32], &[1]);
    let out_bad = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_zero, &out_bad),
            (&k, &v),
            (&sel_0, 1),
            (&pages_bad, 1),
        )
        .unwrap();
    assert_eq!(read(&g.ctx, &out_bad), vec![0.0, 0.0, 0.0, 0.0]);

    // Single key with score -2e30 must return exact V (not 0/0 = NaN), single-chunk
    // and multi-chunk with an all-masked first chunk.
    let q_neg = UnifiedTensor::new(&g.ctx, &[-4.0e30, 0.0, 0.0, 0.0], &[1, heads * head_dim]);
    let out_one = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_neg, &out_one),
            (&k, &v),
            (&sel_0, 1),
            (&pages_01, 1),
        )
        .unwrap();
    assert_eq!(read(&g.ctx, &out_one), vec![1.0, 2.0, 3.0, 4.0]);

    let mut multi_sel = vec![256u32; 129];
    multi_sel[128] = 0;
    let sel_multi = UnifiedTensor::from_u32(&g.ctx, &multi_sel, &[multi_sel.len()]);
    let out_multi = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_neg, &out_multi),
            (&k, &v),
            (&sel_multi, multi_sel.len()),
            (&pages_01, 1),
        )
        .unwrap();
    assert_eq!(read(&g.ctx, &out_multi), vec![1.0, 2.0, 3.0, 4.0]);

    // NaN in query or any selected key/value must propagate as NaN (never collapse to 0),
    // both for <= 128 keys (single chunk) and > 128 keys (multi-chunk reduction).
    let q_nan = UnifiedTensor::new(&g.ctx, &[f32::NAN, 0.0, 0.0, 0.0], &[1, heads * head_dim]);
    let sel_2 = UnifiedTensor::from_u32(&g.ctx, &[0u32, 1], &[2]);
    let out_qnan_1 = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_nan, &out_qnan_1),
            (&k, &v),
            (&sel_2, 2),
            (&pages_01, 1),
        )
        .unwrap();
    assert!(
        read(&g.ctx, &out_qnan_1).iter().all(|x| x.is_nan()),
        "single-chunk NaN query must propagate NaN"
    );

    let mut sel_130 = vec![0u32; 130];
    sel_130[0] = 1; // key 1 in chunk 0
    sel_130[129] = 0; // finite key 0 in chunk 1
    let sel_130_t = UnifiedTensor::from_u32(&g.ctx, &sel_130, &[130]);
    let out_qnan_m = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_nan, &out_qnan_m),
            (&k, &v),
            (&sel_130_t, 130),
            (&pages_01, 1),
        )
        .unwrap();
    assert!(
        read(&g.ctx, &out_qnan_m).iter().all(|x| x.is_nan()),
        "multi-chunk NaN query must propagate NaN"
    );

    // Finite query + NaN in selected key 1 alongside finite key 0 (single-chunk and multi-chunk).
    let mut k_nan_host = k_host.clone();
    k_nan_host[4] = f32::NAN; // slot 1 key
    let k_nan = UnifiedTensor::new(&g.ctx, &k_nan_host, &[2, kv_heads, PAGE, head_dim]);
    let q_fin = UnifiedTensor::new(&g.ctx, &[1.0, 0.0, 0.0, 0.0], &[1, heads * head_dim]);
    for (label, sel_t, cnt) in [
        ("single-chunk", &sel_2, 2usize),
        ("multi-chunk", &sel_130_t, 130),
    ] {
        let out_knan = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
        g.engine
            .paged_attention_selected(
                &g.ctx,
                (heads, kv_heads, head_dim),
                (&q_fin, &out_knan),
                (&k_nan, &v),
                (sel_t, cnt),
                (&pages_01, 1),
            )
            .unwrap();
        assert!(
            read(&g.ctx, &out_knan).iter().all(|x| x.is_nan()),
            "{label} NaN key in paged_attention_selected must propagate NaN"
        );
    }

    // Multi-chunk -inf: chunk 0 has only -inf scores (q=[-1,0,0,0], k=[+inf,0,0,0])
    // while chunk 1 has finite key 0 -> chunk 0 gets weight 0 and finite chunk 1 wins.
    let mut k_inf_host = k_host.clone();
    k_inf_host[4] = f32::INFINITY; // slot 1 key -> score -inf with q=[-1,0,0,0]
    let k_inf = UnifiedTensor::new(&g.ctx, &k_inf_host, &[2, kv_heads, PAGE, head_dim]);
    let q_neg1 = UnifiedTensor::new(&g.ctx, &[-1.0, 0.0, 0.0, 0.0], &[1, heads * head_dim]);
    let mut sel_neginf_mix = vec![1u32; 130]; // chunk 0 (0..128) all slot 1 (-inf)
    sel_neginf_mix[128] = 0; // chunk 1 has finite slot 0
    sel_neginf_mix[129] = 1;
    let sel_neginf_mix_t = UnifiedTensor::from_u32(&g.ctx, &sel_neginf_mix, &[130]);
    let out_neginf_mix = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_neg1, &out_neginf_mix),
            (&k_inf, &v),
            (&sel_neginf_mix_t, 130),
            (&pages_01, 1),
        )
        .unwrap();
    assert_eq!(
        read(&g.ctx, &out_neginf_mix),
        vec![1.0, 2.0, 3.0, 4.0],
        "all -inf chunk must not poison a finite chunk in multi-chunk paged_attention_selected"
    );

    // Multi-chunk all -inf across every chunk -> NaN (not 0.0).
    let sel_all_neginf = vec![1u32; 130];
    let sel_all_neginf_t = UnifiedTensor::from_u32(&g.ctx, &sel_all_neginf, &[130]);
    let out_all_neginf = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    g.engine
        .paged_attention_selected(
            &g.ctx,
            (heads, kv_heads, head_dim),
            (&q_neg1, &out_all_neginf),
            (&k_inf, &v),
            (&sel_all_neginf_t, 130),
            (&pages_01, 1),
        )
        .unwrap();
    assert!(
        read(&g.ctx, &out_all_neginf).iter().all(|x| x.is_nan()),
        "multi-chunk all -inf valid keys must yield NaN"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_propagates_nan_score_and_paged_rope_checks_table_head_dim() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (2usize, 1usize, 16usize);

    // Build a 1-page cache where slot 0 has finite K/V and slot 1 has NaN K with finite V.
    let mut k_host = vec![0.0f32; kv_heads * PAGE * head_dim];
    let mut v_host = vec![0.0f32; kv_heads * PAGE * head_dim];
    for d in 0..head_dim {
        k_host[d] = 0.5;
        v_host[d] = 1.0 + d as f32;
        k_host[head_dim + d] = if d == 0 { f32::NAN } else { 0.5 };
        v_host[head_dim + d] = 2.0 + d as f32;
    }
    let k = UnifiedTensor::new(&g.ctx, &k_host, &[1, kv_heads, PAGE, head_dim]);
    let v = UnifiedTensor::new(&g.ctx, &v_host, &[1, kv_heads, PAGE, head_dim]);
    let q = UnifiedTensor::new(
        &g.ctx,
        &vec![1.0f32; heads * head_dim],
        &[1, heads * head_dim],
    );
    let out = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let span = PagedSpan {
        position: 1,
        rows: 1,
        first_page: 0,
        pages: &[0],
        block: false,
    };
    let rows = PagedRows::new(&g.ctx, &[span], None, (heads, head_dim)).unwrap();
    g.engine
        .paged_attention(&g.ctx, &rows, &q, (&k, &v, kv_heads), &out)
        .unwrap();
    assert!(
        read(&g.ctx, &out).iter().all(|x| x.is_nan()),
        "paged_attention must propagate NaN score instead of dropping the key"
    );

    // paged_rope must reject a RopeFreqs table built for a different head_dim.
    let wrong_freqs = RopeFreqs::new(&g.ctx, &[1.0, 0.5, 0.25, 0.125], 8).unwrap();
    let x = UnifiedTensor::new(
        &g.ctx,
        &vec![1.0f32; heads * head_dim],
        &[1, heads * head_dim],
    );
    let rot = UnifiedTensor::zeros(&g.ctx, &[1, heads * head_dim]);
    let err = g
        .engine
        .paged_rope(&g.ctx, &rows, (&x, &rot), (10_000.0, Some(&wrong_freqs)))
        .unwrap_err();
    assert!(err.contains("paged_rope"), "unexpected error: {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn paged_kernels_reject_wrong_kv_heads_shape() {
    let (_lock, g) = gpu();
    let (heads, kv_heads, head_dim) = (4usize, 2usize, 32usize);
    // 4 pages x 2 kv_heads has enough elements to satisfy a product-only check for
    // kv_heads=1 (1 page) or kv_heads=4 (2 pages), so only a shape check catches it.
    let c = cache(&g.ctx, 4, (heads, kv_heads, head_dim), false);
    let pages = [0u32];
    let span = PagedSpan {
        position: 4,
        rows: 2,
        first_page: 0,
        pages: &pages,
        block: false,
    };
    let rows = PagedRows::new(&g.ctx, &[span], None, (heads, head_dim)).unwrap();
    let q = UnifiedTensor::zeros(&g.ctx, &[2, heads * head_dim]);
    let out = UnifiedTensor::zeros(&g.ctx, &[2, heads * head_dim]);

    // Matching kv_heads succeeds.
    assert_eq!(
        g.engine
            .paged_attention(&g.ctx, &rows, &q, (&c.k, &c.v, kv_heads), &out),
        Ok(())
    );

    // Wrong kv_heads (both smaller and larger) must error in all three kernels.
    for bad_kv in [1usize, 4usize] {
        assert!(
            g.engine
                .paged_attention(&g.ctx, &rows, &q, (&c.k, &c.v, bad_kv), &out)
                .is_err(),
            "paged_attention must reject kv_heads={bad_kv} against shape {:?}",
            c.k.shape
        );
        let kv_in = UnifiedTensor::zeros(&g.ctx, &[2, bad_kv * head_dim]);
        assert!(
            g.engine
                .paged_store(&g.ctx, &rows, (&kv_in, &kv_in), (&c.k, &c.v, bad_kv))
                .is_err(),
            "paged_store must reject kv_heads={bad_kv} against shape {:?}",
            c.k.shape
        );
        let width = (heads + 2 * bad_kv) * head_dim;
        let joined = UnifiedTensor::zeros(&g.ctx, &[2, width]);
        let norms = UnifiedTensor::zeros(&g.ctx, &[2 * head_dim]);
        let paged_heads = PagedHeads {
            q_heads: heads,
            kv_heads: bad_kv,
            first: 0,
            width,
            norms: &norms,
            eps: 1e-6,
            theta: Some(10_000.0),
        };
        assert!(
            g.engine
                .paged_split_heads(&g.ctx, &rows, &joined, &paged_heads, Some(&q), (&c.k, &c.v))
                .is_err(),
            "paged_split_heads must reject kv_heads={bad_kv} against shape {:?}",
            c.k.shape
        );
    }

    // Flat 1-D cache tensor with identical element count must also be rejected.
    let flat_n: usize = c.k.shape.iter().product();
    let flat_k = UnifiedTensor::zeros(&g.ctx, &[flat_n]);
    let flat_v = UnifiedTensor::zeros(&g.ctx, &[flat_n]);
    assert!(g
        .engine
        .paged_attention(&g.ctx, &rows, &q, (&flat_k, &flat_v, kv_heads), &out)
        .is_err());
    let kv_ok = UnifiedTensor::zeros(&g.ctx, &[2, kv_heads * head_dim]);
    assert!(g
        .engine
        .paged_store(
            &g.ctx,
            &rows,
            (&kv_ok, &kv_ok),
            (&flat_k, &flat_v, kv_heads)
        )
        .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn paged_attention_block_span_attends_across_whole_block() {
    let (_lock, g) = gpu();
    let shape = (4usize, 2usize, 32usize);
    let (heads, kv_heads, dim) = shape;
    // Block of 4 rows crossing the page boundary at 128 (positions 126..130).
    let position = 126usize;
    let block_rows = 4usize;
    let pages = [1u32, 0u32];
    let q_host = values(block_rows * heads * dim, 41);
    let q = UnifiedTensor::new(&g.ctx, &q_host, &[block_rows, heads, dim]);
    for f16 in [false, true] {
        let c = cache(&g.ctx, 2, shape, f16);
        let s = Sequence {
            position,
            rows: block_rows,
            pages: pages.to_vec(),
        };
        for window in [0usize, 10usize, 2usize] {
            let span = PagedSpan {
                position,
                rows: block_rows,
                first_page: 0,
                pages: &pages,
                block: true,
            };
            let table = PagedRows::new(
                &g.ctx,
                &[span],
                (window > 0).then_some(window as u32),
                (heads, dim),
            )
            .unwrap();
            let out = UnifiedTensor::zeros(&g.ctx, &[block_rows, heads, dim]);
            g.engine
                .paged_attention(&g.ctx, &table, &q, (&c.k, &c.v, kv_heads), &out)
                .unwrap();
            let got = read(&g.ctx, &out);
            let mut worst = 0f64;
            let mut causal_diff = 0f64;
            for r in 0..block_rows {
                let own = position + r;
                let begin = if window == 0 {
                    0
                } else {
                    (own + 1).saturating_sub(window)
                }
                .min(position);
                let end = position + block_rows;
                for head in 0..heads {
                    let qh = &q_host[(r * heads + head) * dim..][..dim];
                    let kv = head / (heads / kv_heads);
                    let spot = |p: usize| at(pages[p / PAGE], kv, p % PAGE, shape);
                    let scores: Vec<f64> = (begin..end)
                        .map(|p| {
                            let k = &c.k_host[spot(p)..][..dim];
                            let dot: f64 = qh
                                .iter()
                                .zip(k)
                                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                .sum();
                            dot / (dim as f64).sqrt()
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|sc| (sc - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    let mut want = vec![0.0; dim];
                    for (p, w) in (begin..end).zip(&weights) {
                        for (o, v) in want.iter_mut().zip(&c.v_host[spot(p)..][..dim]) {
                            *o += w / total * f64::from(*v);
                        }
                    }
                    let slice = &got[(r * heads + head) * dim..][..dim];
                    let err = max_abs_diff_f64(slice, &want);
                    assert!(err.is_finite());
                    worst = worst.max(err);
                    if r == 0 {
                        let causal = reference(&c, &q_host, &s, (r, own), window, head, shape);
                        causal_diff = causal_diff.max(max_abs_diff_f64(slice, &causal));
                    }
                }
            }
            let limit = if f16 { 1e-5 } else { 1e-6 };
            assert!(
                worst < limit,
                "block: true (f16={f16}, window={window}) drifted by {worst:.2e}"
            );
            assert!(
                causal_diff > 1e-3,
                "block: true row 0 must attend to later rows in the block (diff={causal_diff:.2e})"
            );
        }
    }
}
