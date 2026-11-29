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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `y_j = M x_j` for each vector `x_j` (`cols` long) of `x`; the `y_j`
/// (`rows` long) are returned one after the other.
fn times(m: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    let k = x.len() / cols;
    let mut y = vec![0.0; k * rows];
    for (i, row) in m.chunks_exact(cols).enumerate() {
        for (j, xj) in x.chunks_exact(cols).enumerate() {
            y[j * rows + i] = dot(row, xj);
        }
    }
    y
}

/// `z_j = M^T q_j` for each vector `q_j` (`rows` long) of `q`; the `z_j`
/// (`cols` long) are returned one after the other.
fn times_transposed(m: &[f64], rows: usize, cols: usize, q: &[f64]) -> Vec<f64> {
    let k = q.len() / rows;
    let mut z = vec![0.0; k * cols];
    for (i, row) in m.chunks_exact(cols).enumerate() {
        for (j, zj) in z.chunks_exact_mut(cols).enumerate() {
            let c = q[j * rows + i];
            for (zv, mv) in zj.iter_mut().zip(row) {
                *zv += c * mv;
            }
        }
    }
    z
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
/// zero or above the smaller side of the matrix, a value is not finite, or the
/// eigen-solve does not converge.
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
    let mut q = times(m, rows, cols, &sketch);
    orthonormalize(&mut q, rows);
    for _ in 0..POWER_ITERATIONS {
        let mut z = times_transposed(m, rows, cols, &q);
        orthonormalize(&mut z, cols);
        q = times(m, rows, cols, &z);
        orthonormalize(&mut q, rows);
    }
    // B = Q^T M has `k` rows of `cols` values, and M is close to Q B.
    let b = times_transposed(m, rows, cols, &q);
    let mut gram = vec![0.0; k * k];
    for (i, bi) in b.chunks_exact(cols).enumerate() {
        for (j, bj) in b.chunks_exact(cols).enumerate() {
            gram[i * k + j] = dot(bi, bj);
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
}
