#![allow(dead_code, clippy::panic)]

/// Largest `|got - want| / max(|want|, floor)`, returning `f64::INFINITY` when
/// lengths differ or any element of `got` or `want` is non-finite.
pub fn max_rel_diff_f64(got: &[f32], want: &[f64], floor: f64) -> f64 {
    if got.len() != want.len() {
        return f64::INFINITY;
    }
    let mut max_abs = 0.0f64;
    let mut scale = floor;
    for (&g, &w) in got.iter().zip(want) {
        let gf = f64::from(g);
        if !gf.is_finite() || !w.is_finite() {
            return f64::INFINITY;
        }
        max_abs = max_abs.max((gf - w).abs());
        scale = scale.max(w.abs());
    }
    max_abs / scale
}

/// Largest `|got - want|`, returning `f64::INFINITY` when lengths differ or any
/// element of `got` or `want` is non-finite.
pub fn max_abs_diff_f64(got: &[f32], want: &[f64]) -> f64 {
    if got.len() != want.len() {
        return f64::INFINITY;
    }
    let mut max_abs = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let gf = f64::from(g);
        if !gf.is_finite() || !w.is_finite() {
            return f64::INFINITY;
        }
        max_abs = max_abs.max((gf - w).abs());
    }
    max_abs
}
