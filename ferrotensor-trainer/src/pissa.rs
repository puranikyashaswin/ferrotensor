//! PiSSA initialization of LoRA adapters (Meng, Wang and Zhang, arXiv
//! 2404.02948).
//!
//! The adapter of a weight `W` starts from the top singular triplets of `W`
//! instead of random `A` and zero `B`, and the base weight is replaced by the
//! residual, so the model at step 0 is unchanged.
//!
//! This file holds the host SVD. It is a randomized subspace iteration
//! (Halko, Martinsson and Tropp, SIAM Review 2011) in f64: a Gaussian sketch
//! of `rank + OVERSAMPLE` columns, [`POWER_ITERATIONS`] power iterations with
//! re-orthonormalization by modified Gram-Schmidt, and a Jacobi eigen-solve of
//! the small Gram matrix of the projected matrix. Every random draw comes from
//! a seeded generator, so a run is reproducible.

use crate::checkpoint::LoraCheckpoint;
use ferrotensor_backend::par::try_map;
use ferrotensor_graph::family::{family_spec, Architecture};
use ferrotensor_loader::{Lfm2Config, WeightsContext};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Extra sketch columns beyond the requested rank (`p` in the paper).
pub const OVERSAMPLE: usize = 8;

/// Power iterations (`q` in the paper), each re-orthonormalized.
pub const POWER_ITERATIONS: usize = 4;

/// A singular value below this fraction of the largest one has no usable
/// right singular vector (it is the square root of a Gram eigenvalue), so the
/// vector is left at zero. The triplet then adds nothing to the product.
const NEGLIGIBLE: f64 = 1e-12;

/// The top singular triplets of a `rows x cols` matrix `M`: `M` is close to
/// the sum over `j` of `s[j] * u_j * v_j^T`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd {
    /// Rows of the matrix.
    pub rows: usize,
    /// Columns of the matrix.
    pub cols: usize,
    /// Number of triplets.
    pub rank: usize,
    /// The left vectors, `rank` of them one after the other, each `rows` long.
    pub u: Vec<f64>,
    /// The singular values, largest first.
    pub s: Vec<f64>,
    /// The right vectors (rows of `V^T`), `rank` of them one after the
    /// other, each `cols` long.
    pub vt: Vec<f64>,
}

/// A small seeded generator (splitmix64) with a normal draw (Box-Muller).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform on `[0, 1)` with 53 random bits.
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// A dot product with four running sums, which the compiler can keep in vector
/// registers. The order of the additions is fixed, so a run repeats bit for
/// bit.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

/// Number of worker threads for `times` / `times_transposed` over `k` sketch
/// vectors of a `rows x cols` matrix, capped by the partitioned `axis`.
fn svd_threads(rows: usize, cols: usize, k: usize, axis: usize) -> usize {
    const PAR_WORK_THRESHOLD: usize = 1 << 17;
    let work = rows.saturating_mul(cols).saturating_mul(k);
    if work < PAR_WORK_THRESHOLD || axis < 2 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(axis)
        .max(1)
}

/// Runs `work` and turns a panic in it into an error, so that a failed thread
/// ends the run with a message.
fn caught<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err("a thread of the PiSSA factorization panicked".to_string()))
}

/// `y_j = M x_j` for each vector `x_j` (`cols` long) of `x`; the `y_j`
/// (`rows` long) are returned one after the other.
fn times(m: &[f64], rows: usize, cols: usize, x: &[f64]) -> Result<Vec<f64>, String> {
    let k = x.len() / cols;
    let mut y = vec![0.0; k * rows];
    let threads = svd_threads(rows, cols, k, rows);
    if threads <= 1 {
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, xj) in x.chunks_exact(cols).enumerate() {
                y[j * rows + i] = dot(row, xj);
            }
        }
        return Ok(y);
    }
    // Partition `rows` so each thread reads its own disjoint slice of `M` once
    // without streaming the full matrix on every core.
    let chunk_r = rows.div_ceil(threads);
    let pieces: Vec<(usize, &[f64])> = m.chunks(chunk_r * cols).enumerate().collect();
    let partials = try_map(pieces, |(t, m_chunk)| {
        caught(|| {
            let nr = m_chunk.len() / cols;
            let mut local = vec![0.0; k * nr];
            for (li, row) in m_chunk.chunks_exact(cols).enumerate() {
                for (j, xj) in x.chunks_exact(cols).enumerate() {
                    local[j * nr + li] = dot(row, xj);
                }
            }
            Ok((t * chunk_r, nr, local))
        })
    })?;
    for (r0, nr, local) in partials {
        for j in 0..k {
            y[j * rows + r0..j * rows + r0 + nr].copy_from_slice(&local[j * nr..(j + 1) * nr]);
        }
    }
    Ok(y)
}

/// `z_j = M^T q_j` for each vector `q_j` (`rows` long) of `q`; the `z_j`
/// (`cols` long) are returned one after the other.
fn times_transposed(m: &[f64], rows: usize, cols: usize, q: &[f64]) -> Result<Vec<f64>, String> {
    let k = q.len() / rows;
    let mut z = vec![0.0; k * cols];
    let threads = svd_threads(rows, cols, k, cols);
    if threads <= 1 {
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, zj) in z.chunks_exact_mut(cols).enumerate() {
                let c = q[j * rows + i];
                for (zv, mv) in zj.iter_mut().zip(row) {
                    *zv += c * mv;
                }
            }
        }
        return Ok(z);
    }
    // Partition `cols` so each thread reads a disjoint column strip of `M` and
    // accumulates into a compact cache-resident `[k, nc]` block in exact row order.
    let chunk_c = cols.div_ceil(threads);
    let strips: Vec<usize> = (0..cols).step_by(chunk_c).collect();
    let partials = try_map(strips, |c0| {
        caught(|| {
            let nc = chunk_c.min(cols - c0);
            let mut local = vec![0.0; k * nc];
            for (i, row) in m.chunks_exact(cols).enumerate() {
                let m_slice = &row[c0..c0 + nc];
                for (j, zj) in local.chunks_exact_mut(nc).enumerate() {
                    let c = q[j * rows + i];
                    for (zv, mv) in zj.iter_mut().zip(m_slice) {
                        *zv += c * mv;
                    }
                }
            }
            Ok((c0, nc, local))
        })
    })?;
    for (c0, nc, local) in partials {
        for j in 0..k {
            z[j * cols + c0..j * cols + c0 + nc].copy_from_slice(&local[j * nc..(j + 1) * nc]);
        }
    }
    Ok(z)
}

/// Makes the vectors of `v` (each `n` long, one after the other) orthonormal
/// by modified Gram-Schmidt with a second pass ("twice is enough"). A vector
/// that is a combination of the earlier ones, to f64 rounding, becomes zero.
fn orthonormalize(v: &mut [f64], n: usize) {
    for j in 0..v.len() / n {
        let (done, rest) = v.split_at_mut(j * n);
        let current = &mut rest[..n];
        let before = dot(current, current).sqrt();
        for _ in 0..2 {
            for q in done.chunks_exact(n) {
                let c = dot(q, current);
                for (x, y) in current.iter_mut().zip(q) {
                    *x -= c * y;
                }
            }
        }
        let after = dot(current, current).sqrt();
        if before > 0.0 && after > 1e-12 * before {
            for x in current.iter_mut() {
                *x /= after;
            }
        } else {
            current.fill(0.0);
        }
    }
}

/// Eigenvalues and eigenvectors of the symmetric `k x k` matrix `g` (row
/// major) by cyclic Jacobi rotations. Column `j` of the returned `k x k`
/// matrix belongs to the `j`-th returned eigenvalue; the order is not sorted.
fn jacobi_eigen(g: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    const MAX_SWEEPS: usize = 100;
    let mut a = g.to_vec();
    let mut v = vec![0.0; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _ in 0..MAX_SWEEPS {
        let mut off = 0.0;
        let mut total = 0.0;
        for i in 0..k {
            for j in 0..k {
                let x = a[i * k + j] * a[i * k + j];
                total += x;
                if i != j {
                    off += x;
                }
            }
        }
        if off <= 1e-26 * total {
            let values = (0..k).map(|i| a[i * k + i]).collect();
            return Ok((values, v));
        }
        for p in 0..k.saturating_sub(1) {
            for q in p + 1..k {
                let apq = a[p * k + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                // A <- J^T A J for the rotation J in the (p, q) plane.
                for i in 0..k {
                    let (aip, aiq) = (a[i * k + p], a[i * k + q]);
                    a[i * k + p] = c * aip - s * aiq;
                    a[i * k + q] = s * aip + c * aiq;
                }
                for i in 0..k {
                    let (api, aqi) = (a[p * k + i], a[q * k + i]);
                    a[p * k + i] = c * api - s * aqi;
                    a[q * k + i] = s * api + c * aqi;
                }
                for i in 0..k {
                    let (vip, viq) = (v[i * k + p], v[i * k + q]);
                    v[i * k + p] = c * vip - s * viq;
                    v[i * k + q] = s * vip + c * viq;
                }
            }
        }
    }
    Err(format!(
        "the Jacobi eigen-solve of the {k} x {k} Gram matrix did not converge in {MAX_SWEEPS} sweeps"
    ))
}

/// The top `rank` singular triplets of the row-major `rows x cols` matrix
/// `m`, by randomized subspace iteration with the sketch drawn from `seed`.
///
/// The sketch has `rank + OVERSAMPLE` columns, at most the smaller side of the
/// matrix. The error of the singular values and of the rank-`rank` product is
/// near the optimum (the tail of the spectrum) after [`POWER_ITERATIONS`]
/// power iterations on a spectrum that decays; on a flat one the vectors are
/// only as good as the gap between `s[rank - 1]` and `s[rank]` allows, and the
/// product still has a residual no larger than the sketch found.
///
/// # Errors
/// When the matrix is empty, `m` does not hold `rows * cols` values, `rank` is
/// zero or above the smaller side of the matrix, a value is not finite, a
/// thread fails, or the eigen-solve does not converge.
pub fn randomized_svd(
    m: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    seed: u64,
) -> Result<Svd, String> {
    if rows == 0 || cols == 0 || m.len() != rows * cols {
        return Err(format!(
            "a {rows} x {cols} matrix needs {} values, got {}",
            rows * cols,
            m.len()
        ));
    }
    let smaller = rows.min(cols);
    if rank == 0 || rank > smaller {
        return Err(format!(
            "rank {rank} is outside 1..={smaller} for a {rows} x {cols} matrix"
        ));
    }
    if m.iter().any(|x| !x.is_finite()) {
        return Err("the matrix holds a value that is not finite".to_string());
    }
    let k = (rank + OVERSAMPLE).min(smaller);
    let mut rng = Rng(seed);
    let sketch: Vec<f64> = (0..k * cols).map(|_| rng.normal()).collect();
    let mut q = times(m, rows, cols, &sketch)?;
    orthonormalize(&mut q, rows);
    for _ in 0..POWER_ITERATIONS {
        let mut z = times_transposed(m, rows, cols, &q)?;
        orthonormalize(&mut z, cols);
        q = times(m, rows, cols, &z)?;
        orthonormalize(&mut q, rows);
    }
    // B = Q^T M has `k` rows of `cols` values, and M is close to Q B.
    let b = times_transposed(m, rows, cols, &q)?;
    let mut gram = vec![0.0; k * k];
    for i in 0..k {
        let bi = &b[i * cols..(i + 1) * cols];
        gram[i * k + i] = dot(bi, bi);
        for j in i + 1..k {
            let bj = &b[j * cols..(j + 1) * cols];
            let v = dot(bi, bj);
            gram[i * k + j] = v;
            gram[j * k + i] = v;
        }
    }
    let (eigenvalues, vectors) = jacobi_eigen(&gram, k)?;
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&x, &y| eigenvalues[y].total_cmp(&eigenvalues[x]));
    order.truncate(rank);

    let sigma = |j: usize| eigenvalues[j].max(0.0).sqrt();
    let largest = order.first().map_or(0.0, |&j| sigma(j));
    let mut u = vec![0.0; rank * rows];
    let mut vt = vec![0.0; rank * cols];
    let mut s = Vec::with_capacity(rank);
    for (t, &j) in order.iter().enumerate() {
        let sj = sigma(j);
        s.push(sj);
        let u_t = &mut u[t * rows..(t + 1) * rows];
        let v_t = &mut vt[t * cols..(t + 1) * cols];
        for (l, (ql, bl)) in q.chunks_exact(rows).zip(b.chunks_exact(cols)).enumerate() {
            let w = vectors[l * k + j];
            for (x, y) in u_t.iter_mut().zip(ql) {
                *x += w * y;
            }
            for (x, y) in v_t.iter_mut().zip(bl) {
                *x += w * y;
            }
        }
        if sj > NEGLIGIBLE * largest {
            for x in v_t.iter_mut() {
                *x /= sj;
            }
        } else {
            v_t.fill(0.0);
        }
    }
    Ok(Svd {
        rows,
        cols,
        rank,
        u,
        s,
        vt,
    })
}

/// Mixed into the hash of a module name, so the sketch of a weight is a
/// fixed value that belongs to PiSSA alone.
const SEED_SALT: u64 = 0x0050_4953_5341;

/// The most weights factored at the same time, one thread each. Every one
/// holds an f64 copy of its weight while it runs.
const MAX_WORKERS: usize = 8;

/// The seed of the sketch for the weight of `module`: a hash of the name, so
/// a weight gets the same sketch in every run and two weights get different
/// ones.
pub fn seed_for(module: &str) -> u64 {
    module
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325 ^ SEED_SALT, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// Refuses a model whose layout PiSSA does not handle.
///
/// # Errors
/// When `config` is not a supported family, is BLOOM or Falcon (fused
/// `query_key_value` and `transformer.h.N.self_attention.*` differ from
/// internal names), is GPT-2 (it stores a projection as `[in, out]` and splits
/// `c_attn` into three modules), is GPT-Neo (checkpoint names
/// `transformer.h.N.attn.attention.*` differ from internal
/// `model.layers.N.self_attn.*`), is GPT-NeoX (fused `query_key_value` and
/// `gpt_neox.layers.N.attention.*` differ from internal names), is OPT
/// (checkpoint names `model.decoder.layers.N.*` differ from internal
/// `model.layers.N.*`), or is StarCoder2 (plain two-matrix MLP `mlp.c_fc`,
/// `mlp.c_proj` and optional biases).
pub fn check_family(config: &Lfm2Config) -> Result<(), String> {
    let spec = family_spec(config).map_err(|e| e.to_string())?;
    match spec.architecture {
        Architecture::Bloom => Err(
            "--lora-init pissa does not support BLOOM checkpoints: their fused \
             query_key_value weight and tensor names (transformer.h.N.self_attention.*) differ \
             from the model's internal names (model.layers.N.self_attn.*)"
                .to_string(),
        ),
        Architecture::Falcon => Err(
            "--lora-init pissa does not support Falcon checkpoints (falcon): their fused \
             query_key_value weight and tensor names (transformer.h.N.self_attention.*) differ \
             from the model's internal names (model.layers.N.self_attn.*)"
                .to_string(),
        ),
        Architecture::Gpt2 => Err(
            "--lora-init pissa does not support GPT-2 checkpoints: they store a projection as \
             [in, out] and one c_attn for q, k and v"
                .to_string(),
        ),
        Architecture::GptNeo => Err(
            "--lora-init pissa does not support GPT-Neo checkpoints: their tensor names \
             (transformer.h.N.attn.attention.*) differ from the model's internal names \
             (model.layers.N.self_attn.*)"
                .to_string(),
        ),
        Architecture::GptNeoX => Err(
            "--lora-init pissa does not support GPT-NeoX checkpoints: their fused \
             query_key_value weight and tensor names (gpt_neox.layers.N.attention.*) differ from \
             the model's internal names (model.layers.N.self_attn.*)"
                .to_string(),
        ),
        Architecture::Opt => Err(
            "--lora-init pissa does not support OPT checkpoints: their tensor names \
             (model.decoder.layers.N.*) differ from the model's internal names (model.layers.N.*)"
                .to_string(),
        ),
        Architecture::Phi => Err("--lora-init pissa does not support Phi checkpoints (phi): \
             their plain two-matrix MLP (mlp.fc1, mlp.fc2), shared LayerNorm and biases are not \
             supported"
            .to_string()),
        Architecture::StableLm => Err(
            "--lora-init pissa does not support StableLM checkpoints (stablelm): \
             their LayerNorm, partial RoPE, optional QKV biases and parallel residuals are not \
             supported"
                .to_string(),
        ),
        Architecture::Olmo2 => Err(
            "--lora-init pissa does not support OLMo 2 checkpoints (olmo2): \
             their norms after attention and MLP, full-width q and k norms and optional \
             attention biases are not supported"
                .to_string(),
        ),
        Architecture::Starcoder2 => Err(
            "--lora-init pissa does not support StarCoder2 checkpoints (starcoder2): \
             their plain two-matrix MLP (mlp.c_fc, mlp.c_proj) and optional biases are not \
             supported"
                .to_string(),
        ),
        Architecture::Llama | Architecture::Lfm2 => Ok(()),
    }
}

/// Adapter tensors by name: the shape and the values of each.
pub type AdapterTensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// What [`prepare`] made.
#[derive(Debug)]
pub struct Prepared {
    /// The initial adapter: `<module>.lora_A.weight` of shape `[in, rank]`
    /// and `<module>.lora_B.weight` of shape `[rank, out]`, by name.
    pub tensors: AdapterTensors,
    /// How many weights got an adapter.
    pub modules: usize,
    /// The file written: the targeted weights, each with its adapter's
    /// product taken out, as f32 and under the names of the checkpoint.
    pub residual: PathBuf,
}

/// A weight that gets an adapter.
struct Module {
    /// The tensor name without `.weight`.
    name: String,
    /// Rows of the checkpoint weight: the outputs of the module.
    rows: usize,
    /// Columns of the checkpoint weight: the inputs of the module.
    cols: usize,
}

/// The 2-D `<module>.weight` tensors that `targets` select, sorted by name.
///
/// A target selects a weight the way the model builder does: when it is a
/// substring of the last part of the module name (`q_proj`, `in_proj`).
fn find_modules(
    weights: &WeightsContext,
    targets: &[String],
    rank: usize,
) -> Result<Vec<Module>, String> {
    // The model builder splits a fused weight into modules, so the rows of
    // the checkpoint weight are not the outputs of one module, and a target
    // such as `v_proj` would also select the whole `qkv_proj`.
    if let Some(fused) = weights
        .tensor_names()
        .find(|n| n.ends_with(".qkv_proj.weight") || n.ends_with(".gate_up_proj.weight"))
    {
        return Err(format!(
            "--lora-init pissa does not support fused qkv_proj or gate_up_proj checkpoints \
             ({fused} found): the model builder splits them into separate modules"
        ));
    }
    let mut names: Vec<&str> = weights
        .tensor_names()
        .filter_map(|n| n.strip_suffix(".weight"))
        .filter(|&module| {
            let leaf = module.rsplit('.').next().unwrap_or(module);
            targets.iter().any(|t| leaf.contains(t.as_str()))
        })
        .collect();
    names.sort_unstable();
    let mut modules = Vec::with_capacity(names.len());
    for name in names {
        let tensor = format!("{name}.weight");
        let info = weights
            .get_tensor_metadata(&tensor)
            .map_err(|e| format!("{tensor}: {e}"))?;
        let [rows, cols] = info.shape[..] else {
            continue;
        };
        let smaller = rows.min(cols);
        if rank > smaller {
            return Err(format!(
                "{tensor}: --lora-rank {rank} is above the smaller side ({smaller}) of its \
                 {rows} x {cols} weight"
            ));
        }
        modules.push(Module {
            name: name.to_string(),
            rows,
            cols,
        });
    }
    if modules.is_empty() {
        return Err(format!(
            "--lora-targets {} matches no 2-D weight in the checkpoint",
            targets.join(",")
        ));
    }
    // A tied head has no `lm_head.weight` to factor, but the model would
    // still give it an adapter.
    let head_targeted = targets.iter().any(|t| "lm_head".contains(t.as_str()));
    if head_targeted && !modules.iter().any(|m| m.name == "lm_head") {
        return Err(
            "--lora-targets reaches lm_head, but this checkpoint ties it to the embeddings and \
             stores no lm_head.weight, so there is nothing to factor"
                .to_string(),
        );
    }
    Ok(modules)
}

/// One factored weight.
struct Factored {
    /// `A`, `[in, rank]`.
    a: Vec<f32>,
    /// `B`, `[rank, out]`.
    b: Vec<f32>,
    /// The residual weight `[out, in]` as little-endian f32 bytes.
    residual: Vec<u8>,
}

/// Factors the `rows x cols` checkpoint weight `w` into the adapter and the
/// residual.
///
/// The adapter computes `scale * (x A) B`, so `A = V sqrt(S / scale)` and
/// `B = sqrt(S / scale) U^T` make its product equal `V S U^T`, the transpose
/// of the top-`rank` part of `w`. The residual is `w` minus that product
/// taken from the f32 factors that are stored, so the sum of the two in the
/// model is `w` up to the rounding of the residual to f32.
fn factor(
    w: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    scale: f32,
    seed: u64,
) -> Result<Factored, String> {
    let mut m: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let svd = randomized_svd(&m, rows, cols, rank, seed)?;
    let root = f64::from(scale).sqrt();
    // `at` holds the rows of A^T, `b` the rows of B, both as stored (f32).
    let mut at = vec![0f32; rank * cols];
    let mut b = vec![0f32; rank * rows];
    for (j, (&sj, (v_j, u_j))) in svd
        .s
        .iter()
        .zip(svd.vt.chunks_exact(cols).zip(svd.u.chunks_exact(rows)))
        .enumerate()
    {
        let g = sj.sqrt() / root;
        for (dst, &src) in at[j * cols..(j + 1) * cols].iter_mut().zip(v_j) {
            *dst = (g * src) as f32;
        }
        for (dst, &src) in b[j * rows..(j + 1) * rows].iter_mut().zip(u_j) {
            *dst = (g * src) as f32;
        }
    }
    let scale = f64::from(scale);
    for (at_j, b_j) in at.chunks_exact(cols).zip(b.chunks_exact(rows)) {
        for (row, &bv) in m.chunks_exact_mut(cols).zip(b_j) {
            let coefficient = scale * f64::from(bv);
            for (x, &av) in row.iter_mut().zip(at_j) {
                *x -= coefficient * f64::from(av);
            }
        }
    }
    let mut a = vec![0f32; cols * rank];
    for (j, at_j) in at.chunks_exact(cols).enumerate() {
        for (c, &value) in at_j.iter().enumerate() {
            a[c * rank + j] = value;
        }
    }
    let residual = m.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect();
    Ok(Factored { a, b, residual })
}

/// The header of a safetensors file that holds every module's weight as f32,
/// one after the other in the order of `modules`.
fn residual_header(modules: &[Module]) -> Result<Vec<u8>, String> {
    let mut map = serde_json::Map::new();
    map.insert(
        "__metadata__".to_string(),
        serde_json::json!({ "format": "pt" }),
    );
    let mut start = 0usize;
    for m in modules {
        let end = start + m.rows * m.cols * 4;
        map.insert(
            format!("{}.weight", m.name),
            serde_json::json!({
                "dtype": "F32",
                "shape": [m.rows, m.cols],
                "data_offsets": [start, end],
            }),
        );
        start = end;
    }
    let mut bytes = serde_json::to_vec(&serde_json::Value::Object(map))
        .map_err(|e| format!("cannot write the header of the residual file: {e}"))?;
    // The 8 bytes of the length come first, and the data should start on a
    // multiple of 8.
    while !bytes.len().is_multiple_of(8) {
        bytes.push(b' ');
    }
    Ok(bytes)
}

/// Factors every module and streams the residual weights to `tmp`, a
/// safetensors file, in batches of one thread per weight.
fn write_residual(
    weights: &WeightsContext,
    modules: &[Module],
    rank: usize,
    scale: f32,
    tmp: &Path,
) -> Result<AdapterTensors, String> {
    let io = |e: std::io::Error| format!("cannot write {}: {e}", tmp.display());
    let header = residual_header(modules)?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(tmp).map_err(io)?);
    out.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(io)?;
    out.write_all(&header).map_err(io)?;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_WORKERS);
    let mut tensors = HashMap::with_capacity(modules.len() * 2);
    for batch in modules.chunks(workers) {
        let mut inputs = Vec::with_capacity(batch.len());
        for module in batch {
            let tensor = format!("{}.weight", module.name);
            let (w, shape) = weights
                .read_f32_tensor(&tensor)
                .map_err(|e| format!("{tensor}: {e}"))?;
            if shape != [module.rows, module.cols] {
                return Err(format!(
                    "{tensor}: the shape changed to {shape:?} while reading"
                ));
            }
            inputs.push(w);
        }
        // The products inside `factor` stay on these threads.
        let done = try_map(batch.iter().zip(&inputs).collect(), |(module, w)| {
            let seed = seed_for(&module.name);
            caught(|| factor(w, module.rows, module.cols, rank, scale, seed))
                .map_err(|e| format!("{}.weight: {e}", module.name))
        })?;
        for (module, factored) in batch.iter().zip(done) {
            out.write_all(&factored.residual).map_err(io)?;
            tensors.insert(
                format!("{}.lora_A.weight", module.name),
                (vec![module.cols, rank], factored.a),
            );
            tensors.insert(
                format!("{}.lora_B.weight", module.name),
                (vec![rank, module.rows], factored.b),
            );
        }
    }
    out.flush().map_err(io)?;
    Ok(tensors)
}

/// Builds the PiSSA start of an adapter of `rank` and `alpha` on every 2-D
/// weight `targets` select in `weights`, and writes the residual weights to
/// `residual` (a safetensors file, f32, under the checkpoint's own names).
///
/// The adapter alone is not usable: it was made for the residual, which
/// replaces the base weights of those modules. The caller loads the residual
/// file over the base, restores the returned tensors into the model, and
/// keeps the file next to the adapter.
///
/// # Errors
/// When `rank` or the scale `alpha / rank` is not positive, no 2-D weight
/// matches `targets`, a weight is smaller than `rank` on one side, the
/// checkpoint ties `lm_head` to the embeddings while `targets` reach it, a
/// weight cannot be read as f32 or holds a value that is not finite, or the
/// residual file cannot be written. A file that was started is removed.
pub fn prepare(
    weights: &WeightsContext,
    targets: &[String],
    rank: usize,
    alpha: f32,
    residual: &Path,
) -> Result<Prepared, String> {
    let mut scale = alpha / rank as f32;
    if (scale - 1.0).abs() <= f32::EPSILON {
        scale = 1.0;
    }
    if rank == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "PiSSA needs a positive rank and alpha, got rank {rank} and alpha {alpha}"
        ));
    }
    let modules = find_modules(weights, targets, rank)?;
    let mut tmp = residual.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    match write_residual(weights, &modules, rank, scale, &tmp) {
        Ok(tensors) => {
            std::fs::rename(&tmp, residual).map_err(|e| {
                format!(
                    "cannot move {} to {}: {e}",
                    tmp.display(),
                    residual.display()
                )
            })?;
            Ok(Prepared {
                tensors,
                modules: modules.len(),
                residual: residual.to_path_buf(),
            })
        }
        Err(e) => {
            if let Err(removal) = std::fs::remove_file(&tmp) {
                log::warn!("cannot remove {}: {removal}", tmp.display());
            }
            Err(e)
        }
    }
}

/// Loads the residual weights of a PiSSA `adapter` over the base weights in
/// `weights`, and returns whether the adapter had any. Merge and export call
/// it after the base is loaded, so the adapter is added to the weights it was
/// trained on.
///
/// # Errors
/// When the residual file cannot be read, or holds a tensor that the base does
/// not have or that has another shape.
pub fn overlay_residual(
    weights: &mut WeightsContext,
    adapter: &LoraCheckpoint,
) -> Result<bool, String> {
    let Some(path) = adapter
        .metadata
        .as_ref()
        .and_then(|m| m.pissa_base.as_deref())
    else {
        return Ok(false);
    };
    let mut residual = WeightsContext::new();
    residual.load_file(path).map_err(|e| {
        format!(
            "cannot read {}, the residual base weights of this PiSSA adapter: {e}",
            path.display()
        )
    })?;
    for name in residual.tensor_names() {
        let own = residual
            .get_tensor_info(name)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .ok_or_else(|| format!("{}: {name} has no data", path.display()))?;
        let base = weights
            .get_tensor_info(name)
            .map_err(|e| format!("{name}: {e}"))?
            .ok_or_else(|| {
                format!(
                    "{}: the base model has no tensor {name}; the residual weights are for another model",
                    path.display()
                )
            })?;
        if base.shape != own.shape {
            return Err(format!(
                "{}: {name} is {:?} but the base has {:?}; the residual weights are for another model",
                path.display(),
                own.shape,
                base.shape
            ));
        }
    }
    drop(residual);
    weights.load_file(path).map_err(|e| {
        format!(
            "cannot read {}, the residual base weights of this PiSSA adapter: {e}",
            path.display()
        )
    })?;
    Ok(true)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// `count` orthonormal vectors of length `n`, from the generator.
    fn orthonormal(rng: &mut Rng, n: usize, count: usize) -> Vec<f64> {
        let mut v: Vec<f64> = (0..n * count).map(|_| rng.normal()).collect();
        orthonormalize(&mut v, n);
        v
    }

    /// `U diag(sv) V^T` as a `rows x cols` matrix, built from known factors,
    /// so the singular values are known without any solver.
    fn with_spectrum(rows: usize, cols: usize, sv: &[f64], seed: u64) -> Vec<f64> {
        let mut rng = Rng(seed);
        let u = orthonormal(&mut rng, rows, sv.len());
        let v = orthonormal(&mut rng, cols, sv.len());
        let mut m = vec![0.0; rows * cols];
        for (j, &s) in sv.iter().enumerate() {
            for i in 0..rows {
                for c in 0..cols {
                    m[i * cols + c] += u[j * rows + i] * s * v[j * cols + c];
                }
            }
        }
        m
    }

    /// The Frobenius norm of `m - sum_j s_j u_j v_j^T`.
    fn residual(m: &[f64], svd: &Svd) -> f64 {
        let mut sum = 0.0;
        for i in 0..svd.rows {
            for c in 0..svd.cols {
                let approx: f64 = (0..svd.rank)
                    .map(|j| svd.u[j * svd.rows + i] * svd.s[j] * svd.vt[j * svd.cols + c])
                    .sum();
                let d = m[i * svd.cols + c] - approx;
                sum += d * d;
            }
        }
        sum.sqrt()
    }

    fn tail(sv: &[f64], rank: usize) -> f64 {
        sv[rank..].iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    fn largest_relative_error(svd: &Svd, sv: &[f64]) -> f64 {
        svd.s
            .iter()
            .zip(sv)
            .map(|(got, want)| (got - want).abs() / want)
            .fold(0.0, f64::max)
    }

    /// The largest deviation of `Gram(vectors)` from the identity.
    fn orthonormality_error(v: &[f64], n: usize) -> f64 {
        let mut worst: f64 = 0.0;
        for (a, va) in v.chunks_exact(n).enumerate() {
            for (b, vb) in v.chunks_exact(n).enumerate() {
                let want = if a == b { 1.0 } else { 0.0 };
                worst = worst.max((dot(va, vb) - want).abs());
            }
        }
        worst
    }

    #[test]
    fn a_decaying_spectrum_gives_its_top_values_and_the_tail_as_error() {
        let sv: Vec<f64> = (0..30).map(|i| 100.0 * 0.7f64.powi(i)).collect();
        let m = with_spectrum(40, 30, &sv, 1);
        let svd = randomized_svd(&m, 40, 30, 6, 7).expect("svd");
        assert!(largest_relative_error(&svd, &sv) < 1e-10);
        // The best rank-6 error is the tail; the sketch must reach it.
        let (got, best) = (residual(&m, &svd), tail(&sv, 6));
        assert!(got >= best * (1.0 - 1e-9), "{got} below the optimum {best}");
        assert!(got <= best * (1.0 + 1e-8), "{got} above the tail {best}");
        assert!(orthonormality_error(&svd.u, 40) < 1e-10);
        assert!(orthonormality_error(&svd.vt, 30) < 1e-10);
    }

    #[test]
    fn a_slowly_decaying_wide_matrix_stays_near_the_tail_energy() {
        let sv: Vec<f64> = (0..48)
            .map(|i| 10.0 / (1.0 + f64::from(i)).sqrt())
            .collect();
        let m = with_spectrum(48, 64, &sv, 2);
        let svd = randomized_svd(&m, 48, 64, 4, 7).expect("svd");
        assert!(largest_relative_error(&svd, &sv) < 1e-3);
        let (got, best) = (residual(&m, &svd), tail(&sv, 4));
        assert!(got >= best * (1.0 - 1e-9), "{got} below the optimum {best}");
        assert!(got <= best * 1.001, "{got} above the tail {best}");
    }

    #[test]
    fn an_exact_low_rank_matrix_is_rebuilt_to_rounding() {
        let sv = [5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.25, 0.125];
        let m = with_spectrum(30, 50, &sv, 3);
        let svd = randomized_svd(&m, 30, 50, 8, 7).expect("svd");
        assert!(largest_relative_error(&svd, &sv) < 1e-12);
        assert!(residual(&m, &svd) < 1e-11);
    }

    #[test]
    fn a_rank_of_the_smaller_side_rebuilds_a_wide_matrix() {
        let sv: Vec<f64> = (0..16).map(|i| 3.0 - 0.1 * f64::from(i)).collect();
        let m = with_spectrum(16, 32, &sv, 4);
        let svd = randomized_svd(&m, 16, 32, 16, 7).expect("svd");
        assert!(largest_relative_error(&svd, &sv) < 1e-12);
        assert!(residual(&m, &svd) < 1e-11);
    }

    #[test]
    fn a_tall_matrix_gives_the_same_values_as_its_transpose() {
        let sv: Vec<f64> = (0..20).map(|i| 50.0 * 0.6f64.powi(i)).collect();
        let m = with_spectrum(64, 20, &sv, 5);
        let mut t = vec![0.0; m.len()];
        for i in 0..64 {
            for c in 0..20 {
                t[c * 64 + i] = m[i * 20 + c];
            }
        }
        let tall = randomized_svd(&m, 64, 20, 5, 7).expect("tall");
        let wide = randomized_svd(&t, 20, 64, 5, 7).expect("wide");
        assert!(largest_relative_error(&tall, &sv) < 1e-10);
        assert!(largest_relative_error(&wide, &sv) < 1e-10);
    }

    #[test]
    fn the_same_seed_gives_the_same_bits_and_another_seed_the_same_values() {
        let sv: Vec<f64> = (0..24).map(|i| 20.0 * 0.5f64.powi(i)).collect();
        let m = with_spectrum(24, 24, &sv, 6);
        let first = randomized_svd(&m, 24, 24, 4, 11).expect("first");
        let again = randomized_svd(&m, 24, 24, 4, 11).expect("again");
        assert_eq!(first, again);
        let other = randomized_svd(&m, 24, 24, 4, 12).expect("other");
        assert!(largest_relative_error(&other, &sv) < 1e-10);
    }

    #[test]
    fn a_zero_matrix_gives_zero_values_and_no_nan() {
        let svd = randomized_svd(&[0.0; 12], 3, 4, 2, 1).expect("svd");
        assert!(svd.s.iter().all(|&s| s == 0.0));
        assert!(svd.u.iter().chain(&svd.vt).all(|x| x.is_finite()));
    }

    #[test]
    fn a_bad_request_is_an_error_that_names_the_problem() {
        let m = [1.0; 12];
        let rank_zero = randomized_svd(&m, 3, 4, 0, 1).expect_err("rank 0");
        assert!(rank_zero.contains("rank 0"), "{rank_zero}");
        let too_big = randomized_svd(&m, 3, 4, 4, 1).expect_err("rank above the smaller side");
        assert!(too_big.contains("1..=3"), "{too_big}");
        let short = randomized_svd(&m, 4, 4, 1, 1).expect_err("wrong length");
        assert!(short.contains("16 values"), "{short}");
        let empty = randomized_svd(&[], 0, 4, 1, 1).expect_err("empty");
        assert!(empty.contains("0 x 4"), "{empty}");
        let mut nan = m;
        nan[5] = f64::NAN;
        let bad = randomized_svd(&nan, 3, 4, 1, 1).expect_err("not finite");
        assert!(bad.contains("not finite"), "{bad}");
    }

    #[test]
    fn jacobi_finds_the_eigenvalues_of_a_known_matrix() {
        // [[2, 1, 0], [1, 2, 0], [0, 0, 5]] has eigenvalues 1, 3 and 5.
        let g = [2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0];
        let (mut values, vectors) = jacobi_eigen(&g, 3).expect("eigen");
        // Each column satisfies G v = lambda v.
        for (j, lambda) in values.iter().enumerate() {
            for i in 0..3 {
                let gv: f64 = (0..3).map(|l| g[i * 3 + l] * vectors[l * 3 + j]).sum();
                assert!((gv - lambda * vectors[i * 3 + j]).abs() < 1e-12);
            }
        }
        values.sort_by(f64::total_cmp);
        for (got, want) in values.iter().zip([1.0, 3.0, 5.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }

    /// A scratch directory that is removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-pissa-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("scratch directory");
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            if let Err(e) = std::fs::remove_dir_all(&self.0) {
                eprintln!("cannot remove {}: {e}", self.0.display());
            }
        }
    }

    fn f32s(m: &[f64]) -> Vec<f32> {
        m.iter().map(|&x| x as f32).collect()
    }

    /// Writes the f32 tensors to `model.safetensors` in `dir` and maps it.
    fn checkpoint(dir: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> WeightsContext {
        let bytes: Vec<Vec<u8>> = tensors
            .iter()
            .map(|(_, _, values)| values.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let views: HashMap<String, safetensors::tensor::TensorView<'_>> = tensors
            .iter()
            .zip(&bytes)
            .map(|((name, shape, _), raw)| {
                let view = safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F32,
                    shape.clone(),
                    raw,
                )
                .expect("view");
                (name.to_string(), view)
            })
            .collect();
        let data = safetensors::tensor::serialize(views, &None).expect("serialize");
        let path = dir.join("model.safetensors");
        std::fs::write(&path, data).expect("write the checkpoint");
        let mut weights = WeightsContext::new();
        weights.load_file(&path).expect("load the checkpoint");
        weights
    }

    const Q_SPECTRUM: [f64; 5] = [8.0, 4.0, 1.0, 0.5, 0.25];
    const V_SPECTRUM: [f64; 4] = [3.0, 2.0, 1.0, 0.5];
    const Q: &str = "model.layers.0.self_attn.q_proj";
    const V: &str = "model.layers.0.self_attn.v_proj";

    /// A small Llama-named checkpoint: `q_proj` 6 x 5, `v_proj` and
    /// `k_proj` 4 x 5, and weights no target should reach.
    fn small_model(dir: &Path) -> (WeightsContext, Vec<f64>, Vec<f64>) {
        let q = with_spectrum(6, 5, &Q_SPECTRUM, 3);
        let v = with_spectrum(4, 5, &V_SPECTRUM, 4);
        let weights = checkpoint(
            dir,
            &[
                (&format!("{Q}.weight"), vec![6, 5], f32s(&q)),
                (&format!("{V}.weight"), vec![4, 5], f32s(&v)),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    vec![4, 5],
                    f32s(&v),
                ),
                ("model.embed_tokens.weight", vec![7, 5], vec![0.5; 35]),
                ("model.norm.weight", vec![5], vec![1.0; 5]),
            ],
        );
        (weights, q, v)
    }

    fn targets(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn the_adapter_and_the_residual_add_up_to_the_weight_and_the_residual_is_the_tail() {
        let scratch = Scratch::new("sum");
        let (weights, q, v) = small_model(&scratch.0);
        let residual_path = scratch.0.join("run.pissa_base.safetensors");
        // Scale 4 / 2 = 2, so the factors carry 1 / sqrt(2) each.
        let prepared = prepare(
            &weights,
            &targets(&["q_proj", "v_proj"]),
            2,
            4.0,
            &residual_path,
        )
        .expect("prepare");
        assert_eq!(prepared.modules, 2);
        assert_eq!(prepared.residual, residual_path);
        let mut names: Vec<&str> = prepared.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                format!("{Q}.lora_A.weight"),
                format!("{Q}.lora_B.weight"),
                format!("{V}.lora_A.weight"),
                format!("{V}.lora_B.weight"),
            ]
        );
        assert!(!scratch.0.join("run.pissa_base.safetensors.tmp").exists());

        let bytes = std::fs::read(&residual_path).expect("read the residual file");
        let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
        assert!(header_len.is_multiple_of(8));
        let mut residual = WeightsContext::new();
        residual
            .load_file(&residual_path)
            .expect("map the residual");
        let mut stored: Vec<&str> = residual.tensor_names().collect();
        stored.sort_unstable();
        assert_eq!(stored, [format!("{Q}.weight"), format!("{V}.weight")]);

        let cases = [
            (Q, &q, &Q_SPECTRUM[..], 6usize, 5usize),
            (V, &v, &V_SPECTRUM[..], 4, 5),
        ];
        for (module, w, spectrum, rows, cols) in cases {
            let (res, shape) = residual
                .read_f32_tensor(&format!("{module}.weight"))
                .expect("residual weight");
            assert_eq!(shape, [rows, cols]);
            let (a_shape, a) = &prepared.tensors[&format!("{module}.lora_A.weight")];
            let (b_shape, b) = &prepared.tensors[&format!("{module}.lora_B.weight")];
            assert_eq!(a_shape, &[cols, 2]);
            assert_eq!(b_shape, &[2, rows]);
            let mut worst: f64 = 0.0;
            let mut norm_sq = 0.0;
            for o in 0..rows {
                for i in 0..cols {
                    // The model adds scale * (A B)^T to the residual.
                    let ab: f64 = (0..2)
                        .map(|j| f64::from(a[i * 2 + j]) * f64::from(b[j * rows + o]))
                        .sum();
                    let r = f64::from(res[o * cols + i]);
                    let sum = r + 2.0 * ab;
                    worst = worst.max((sum - f64::from(w[o * cols + i] as f32)).abs());
                    norm_sq += r * r;
                }
            }
            assert!(
                worst < 1e-5,
                "{module}: sum differs from the weight by {worst}"
            );
            // The best rank-2 part leaves exactly the tail of the spectrum.
            let want = tail(spectrum, 2);
            assert!(
                (norm_sq.sqrt() - want).abs() < 1e-4,
                "{module}: residual norm {} vs tail {want}",
                norm_sq.sqrt()
            );
        }
    }

    #[test]
    fn prepare_repeats_exactly_and_refuses_what_it_cannot_factor() {
        let scratch = Scratch::new("refuse");
        let (weights, _, _) = small_model(&scratch.0);
        let both = targets(&["q_proj", "v_proj"]);
        let first_path = scratch.0.join("first.safetensors");
        let second_path = scratch.0.join("second.safetensors");
        let first = prepare(&weights, &both, 2, 4.0, &first_path).expect("first");
        let second = prepare(&weights, &both, 2, 4.0, &second_path).expect("second");
        assert_eq!(first.tensors, second.tensors);
        assert_eq!(
            std::fs::read(&first_path).expect("first file"),
            std::fs::read(&second_path).expect("second file")
        );

        let refused = scratch.0.join("refused.safetensors");
        let cases = [
            (targets(&["gate_proj"]), 2, 4.0, "matches no 2-D weight"),
            (both.clone(), 6, 12.0, "smaller side"),
            (both.clone(), 2, 0.0, "positive rank and alpha"),
            (both.clone(), 0, 4.0, "positive rank and alpha"),
            (targets(&["q_proj", "lm_head"]), 2, 4.0, "ties it"),
        ];
        for (selected, rank, alpha, message) in cases {
            let e = prepare(&weights, &selected, rank, alpha, &refused).expect_err(message);
            assert!(e.contains(message), "{e}");
            assert!(!refused.exists(), "{message}: a file was left behind");
            assert!(!scratch.0.join("refused.safetensors.tmp").exists());
        }
    }

    #[test]
    fn a_fused_checkpoint_is_refused_before_any_weight_is_factored() {
        let scratch = Scratch::new("fused");
        let values = f32s(&with_spectrum(8, 5, &Q_SPECTRUM, 3));
        let weights = checkpoint(
            &scratch.0,
            &[(
                "model.layers.0.self_attn.qkv_proj.weight",
                vec![8, 5],
                values,
            )],
        );
        let path = scratch.0.join("out.safetensors");
        // `v_proj` is a substring of `qkv_proj`, so the default targets would
        // have reached the fused weight.
        let e =
            prepare(&weights, &targets(&["q_proj", "v_proj"]), 2, 4.0, &path).expect_err("fused");
        assert!(
            e.contains("does not support fused qkv_proj or gate_up_proj checkpoints"),
            "{e}"
        );
        assert!(
            e.contains("model.layers.0.self_attn.qkv_proj.weight"),
            "{e}"
        );
        assert!(!path.exists());
    }

    #[test]
    fn a_weight_that_is_not_finite_leaves_no_file() {
        let scratch = Scratch::new("nan");
        let mut bad = f32s(&with_spectrum(6, 5, &Q_SPECTRUM, 3));
        bad[7] = f32::NAN;
        let weights = checkpoint(&scratch.0, &[(&format!("{Q}.weight"), vec![6, 5], bad)]);
        let path = scratch.0.join("out.safetensors");
        let e = prepare(&weights, &targets(&["q_proj"]), 2, 4.0, &path).expect_err("not finite");
        assert!(e.contains("not finite"), "{e}");
        assert!(!path.exists());
        assert!(!scratch.0.join("out.safetensors.tmp").exists());
    }

    #[test]
    fn the_seed_depends_on_the_name_and_nothing_else() {
        assert_eq!(seed_for(Q), seed_for(Q));
        assert_ne!(seed_for(Q), seed_for(V));
        assert_ne!(seed_for(Q), seed_for("model.layers.1.self_attn.q_proj"));
    }

    fn config(json: serde_json::Value) -> Lfm2Config {
        ferrotensor_loader::ModelLoader::config_from_bytes(
            Path::new("config.json"),
            json.to_string().as_bytes(),
        )
        .expect("config")
    }

    #[test]
    fn gpt2_is_refused_and_a_llama_config_is_not() {
        // The `config.json` of SmolLM2-135M and of gpt2 (124M).
        let llama = config(serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "hidden_act": "silu",
            "hidden_size": 576,
            "intermediate_size": 1536,
            "max_position_embeddings": 8192,
            "model_type": "llama",
            "num_attention_heads": 9,
            "num_hidden_layers": 30,
            "num_key_value_heads": 3,
            "rms_norm_eps": 1e-05,
            "rope_theta": 100000,
            "tie_word_embeddings": true,
            "vocab_size": 49152
        }));
        check_family(&llama).expect("llama");
        let gpt2 = config(serde_json::json!({
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "layer_norm_epsilon": 1e-05,
            "model_type": "gpt2",
            "n_embd": 768,
            "n_head": 12,
            "n_inner": null,
            "n_layer": 12,
            "n_positions": 1024,
            "scale_attn_weights": true,
            "vocab_size": 50257
        }));
        let e = check_family(&gpt2).expect_err("gpt2");
        assert!(e.contains("GPT-2"), "{e}");
        let opt = config(serde_json::json!({
            "activation_function": "relu",
            "architectures": ["OPTForCausalLM"],
            "do_layer_norm_before": true,
            "enable_bias": true,
            "ffn_dim": 3072,
            "hidden_size": 768,
            "layer_norm_elementwise_affine": true,
            "max_position_embeddings": 2048,
            "model_type": "opt",
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "vocab_size": 50272,
            "word_embed_proj_dim": 768
        }));
        let e = check_family(&opt).expect_err("opt");
        assert!(e.contains("OPT"), "{e}");
        let gpt_neo = config(serde_json::json!({
            "activation_function": "gelu_new",
            "architectures": ["GPTNeoForCausalLM"],
            "attention_layers": ["global", "local"],
            "attention_types": [[["global", "local"], 1]],
            "hidden_size": 64,
            "intermediate_size": null,
            "layer_norm_epsilon": 1e-05,
            "max_position_embeddings": 128,
            "model_type": "gpt_neo",
            "num_heads": 4,
            "num_layers": 2,
            "vocab_size": 96,
            "window_size": 4
        }));
        let e = check_family(&gpt_neo).expect_err("gpt_neo");
        assert!(e.contains("GPT-Neo"), "{e}");
        let gpt_neox = ferrotensor_loader::ModelLoader::config_from_bytes(
            Path::new("config.json"),
            serde_json::json!({
                "architectures": ["GPTNeoXForCausalLM"],
                "hidden_act": "gelu",
                "hidden_size": 64,
                "intermediate_size": 128,
                "layer_norm_eps": 1e-05,
                "max_position_embeddings": 128,
                "model_type": "gpt_neox",
                "num_attention_heads": 4,
                "num_hidden_layers": 2,
                "rotary_emb_base": 10000.0,
                "rotary_pct": 0.5,
                "tie_word_embeddings": false,
                "use_parallel_residual": true,
                "vocab_size": 96
            })
            .to_string()
            .as_bytes(),
        )
        .expect("gpt_neox config");
        let e = check_family(&gpt_neox).expect_err("gpt_neox");
        assert!(e.contains("GPT-NeoX"), "{e}");
        let bloom = config(serde_json::json!({
            "architectures": ["BloomForCausalLM"],
            "apply_residual_connection_post_layernorm": false,
            "layer_norm_epsilon": 1e-05,
            "model_type": "bloom",
            "n_embed": 64,
            "n_head": 4,
            "n_inner": null,
            "n_layer": 2,
            "tie_word_embeddings": true,
            "vocab_size": 96
        }));
        let e = check_family(&bloom).expect_err("bloom");
        assert!(e.contains("BLOOM"), "{e}");
        let starcoder2 = config(serde_json::json!({
            "architectures": ["Starcoder2ForCausalLM"],
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 32,
            "intermediate_size": 64,
            "max_position_embeddings": 64,
            "mlp_type": "default",
            "model_type": "starcoder2",
            "norm_epsilon": 1e-5,
            "norm_type": "layer_norm",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "rope_theta": 100000.0,
            "sliding_window": 4,
            "tie_word_embeddings": true,
            "use_bias": true,
            "vocab_size": 64
        }));
        let e = check_family(&starcoder2).expect_err("starcoder2");
        assert!(e.contains("StarCoder2") && e.contains("starcoder2"), "{e}");
        let phi = config(serde_json::json!({
            "architectures": ["PhiForCausalLM"],
            "hidden_act": "gelu_new",
            "hidden_size": 40,
            "intermediate_size": 64,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "model_type": "phi",
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.4,
            "qk_layernorm": false,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "vocab_size": 64
        }));
        let e = check_family(&phi).expect_err("phi");
        assert!(e.contains("Phi") && e.contains("phi"), "{e}");
        let falcon = config(serde_json::json!({
            "architectures": ["FalconForCausalLM"],
            "activation": "gelu",
            "alibi": false,
            "apply_residual_connection_post_layernorm": false,
            "attention_dropout": 0.0,
            "bias": false,
            "ffn_hidden_size": 128,
            "hidden_size": 32,
            "layer_norm_epsilon": 1e-5,
            "max_position_embeddings": 64,
            "model_type": "falcon",
            "multi_query": true,
            "new_decoder_architecture": false,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "parallel_attn": true,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true,
            "vocab_size": 64
        }));
        let e = check_family(&falcon).expect_err("falcon");
        assert!(e.contains("Falcon") && e.contains("falcon"), "{e}");
        let stablelm = config(serde_json::json!({
            "architectures": ["StableLmForCausalLM"],
            "hidden_act": "silu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "model_type": "stablelm",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "partial_rotary_factor": 0.25,
            "qk_layernorm": false,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
            "use_parallel_residual": false,
            "use_qkv_bias": true,
            "vocab_size": 96
        }));
        let e = check_family(&stablelm).expect_err("stablelm");
        assert!(e.contains("StableLM") && e.contains("stablelm"), "{e}");
        let olmo2 = config(serde_json::json!({
            "architectures": ["Olmo2ForCausalLM"],
            "hidden_act": "silu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "max_position_embeddings": 128,
            "model_type": "olmo2",
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000.0,
            "tie_word_embeddings": false,
            "vocab_size": 96
        }));
        let e = check_family(&olmo2).expect_err("olmo2");
        assert!(e.contains("OLMo 2") && e.contains("olmo2"), "{e}");
    }

    #[test]
    fn parallel_times_and_times_transposed_match_sequential_bit_for_bit() {
        // work = 128 * 96 * 16 = 196_608 >= PAR_WORK_THRESHOLD (131_072).
        let (rows, cols, k) = (128, 96, 16);
        let mut rng = Rng(42);
        let m: Vec<f64> = (0..rows * cols).map(|_| rng.normal()).collect();
        let x: Vec<f64> = (0..k * cols).map(|_| rng.normal()).collect();
        let q: Vec<f64> = (0..k * rows).map(|_| rng.normal()).collect();

        let got_y = super::times(&m, rows, cols, &x).expect("times");
        let mut want_y = vec![0.0; k * rows];
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, xj) in x.chunks_exact(cols).enumerate() {
                want_y[j * rows + i] = super::dot(row, xj);
            }
        }
        assert_eq!(got_y, want_y);

        let got_z = super::times_transposed(&m, rows, cols, &q).expect("times_transposed");
        let mut want_z = vec![0.0; k * cols];
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, zj) in want_z.chunks_exact_mut(cols).enumerate() {
                let c = q[j * rows + i];
                for (zv, mv) in zj.iter_mut().zip(row) {
                    *zv += c * mv;
                }
            }
        }
        assert_eq!(got_z, want_z);
    }

    #[test]
    fn parallel_times_handles_non_multiple_of_four_dimensions() {
        // Odd dimensions exercise the 4-way dot tail loop and uneven row/col splits.
        let (rows, cols, k) = (131, 99, 13);
        let mut rng = Rng(77);
        let m: Vec<f64> = (0..rows * cols).map(|_| rng.normal()).collect();
        let x: Vec<f64> = (0..k * cols).map(|_| rng.normal()).collect();
        let q: Vec<f64> = (0..k * rows).map(|_| rng.normal()).collect();

        let got_y = super::times(&m, rows, cols, &x).expect("times");
        let mut want_y = vec![0.0; k * rows];
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, xj) in x.chunks_exact(cols).enumerate() {
                want_y[j * rows + i] = super::dot(row, xj);
            }
        }
        assert_eq!(got_y, want_y);

        let got_z = super::times_transposed(&m, rows, cols, &q).expect("times_transposed");
        let mut want_z = vec![0.0; k * cols];
        for (i, row) in m.chunks_exact(cols).enumerate() {
            for (j, zj) in want_z.chunks_exact_mut(cols).enumerate() {
                let c = q[j * rows + i];
                for (zv, mv) in zj.iter_mut().zip(row) {
                    *zv += c * mv;
                }
            }
        }
        assert_eq!(got_z, want_z);
    }

    /// From 131,072 multiplications up the products run on several threads.
    /// They are checked against plain serial f64 sums, and the SVD made with
    /// them against a spectrum that is known without any solver.
    #[test]
    fn the_threaded_products_agree_with_serial_f64_sums() {
        let (rows, cols, rank) = (300, 200, 8);
        let k = rank + OVERSAMPLE;
        assert!(rows * cols * k >= 1 << 17);
        let sv: Vec<f64> = (0..24).map(|i| 50.0 * 0.5f64.powi(i)).collect();
        let m = with_spectrum(rows, cols, &sv, 11);
        let mut rng = Rng(3);

        let x: Vec<f64> = (0..k * cols).map(|_| rng.normal()).collect();
        let y = times(&m, rows, cols, &x).expect("times");
        for (j, xj) in x.chunks_exact(cols).enumerate() {
            for (i, row) in m.chunks_exact(cols).enumerate() {
                let want: f64 = row.iter().zip(xj).map(|(a, b)| a * b).sum();
                let size: f64 = row.iter().zip(xj).map(|(a, b)| (a * b).abs()).sum();
                assert!((y[j * rows + i] - want).abs() <= 1e-13 * size);
            }
        }

        // Each value is added up in row order, so these sums are the same bits.
        let q: Vec<f64> = (0..k * rows).map(|_| rng.normal()).collect();
        let z = times_transposed(&m, rows, cols, &q).expect("times_transposed");
        for (j, zj) in z.chunks_exact(cols).enumerate() {
            for (c, &got) in zj.iter().enumerate() {
                let want: f64 = (0..rows).map(|i| q[j * rows + i] * m[i * cols + c]).sum();
                assert_eq!(got, want);
            }
        }

        let svd = randomized_svd(&m, rows, cols, rank, 5).expect("svd");
        assert!(largest_relative_error(&svd, &sv) < 1e-10);
        let (got, best) = (residual(&m, &svd), tail(&sv, rank));
        assert!(got <= best * (1.0 + 1e-8), "{got} above the tail {best}");
    }

    #[test]
    fn a_product_thread_that_fails_is_an_error() {
        if std::thread::available_parallelism().map_or(1, usize::from) < 2 {
            return;
        }
        let (rows, cols, k) = (128, 96, 16);
        // One row more than `q` has values for, so each thread reads past it.
        let m = vec![1.0; (rows + 1) * cols];
        let q = vec![1.0; k * rows];
        let e = times_transposed(&m, rows, cols, &q).expect_err("no values for the last row");
        assert!(e.contains("panicked"), "{e}");
    }
}
