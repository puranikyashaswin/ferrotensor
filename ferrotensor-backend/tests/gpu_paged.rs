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

use ferrotensor_backend::{
    ComputeEngine, DType, PagedHeads, PagedRows, PagedSpan, RopeFreqs, UnifiedTensor, WgpuContext,
    PAGE,
};
use gpu_lock::GpuLock;
use std::sync::OnceLock;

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
    ];
    (sequences, 15)
}

#[test]
#[ignore = "needs a GPU"]
fn attention_over_pages_matches_f64_for_rows_of_many_sequences() {
    let (_lock, g) = gpu();
    let (sequences, pages) = mixed();
    let rows: usize = sequences.iter().map(|s| s.rows).sum();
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
        for f16 in [false, true] {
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
            g.engine
                .paged_attention_in_parts(&g.ctx, &table, &q, (&c.k, &c.v, kv_heads), &out, most)
                .unwrap();
            let got = read(&g.ctx, &out);
            let mut worst = 0f64;
            let mut row = 0;
            for s in &sequences {
                for r in 0..s.rows {
                    for head in 0..heads {
                        let place = (row, s.position + r);
                        let want = reference(&c, &q_host, s, place, window, head, shape);
                        for (g, w) in got[(row * heads + head) * dim..].iter().zip(&want) {
                            worst = worst.max((f64::from(*g) - w).abs());
                        }
                    }
                    row += 1;
                }
            }
            eprintln!("{shape:?}, window {window}, f16 {f16}: within {worst:.2e}");
            // A device with cooperative matrices takes rows that share their pages of f16
            // together on those, with queries, scores and sums rounded to f16.
            let limit = if f16 && most.is_none() { 1e-3 } else { 1e-6 };
            assert!(worst < limit, "{shape:?}, window {window}: {worst}");
        }
    }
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
                        let err = (f64::from(got) - f64::from(want)).abs();
                        worst = worst.max(err);
                        assert!(err < step, "row {row}: {got} for {want}");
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
            let err = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "half {half} pos {pos}: max diff {err}");
        }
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
}
