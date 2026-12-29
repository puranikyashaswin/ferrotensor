#![allow(dead_code, clippy::panic)]

use std::path::PathBuf;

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

/// Resolves one or more fixture directories listed in `var` (using OS path
/// separators via `std::env::split_paths`). If `var` is set, panics when empty
/// or any listed directory does not exist. If unset, panics only when
/// `FERROTENSOR_REQUIRE_FIXTURES=1`; otherwise prints a skip line and returns
/// `None`.
pub fn fixture_dirs(var: &str) -> Option<Vec<PathBuf>> {
    match std::env::var_os(var) {
        Some(raw) => {
            let dirs: Vec<PathBuf> = std::env::split_paths(&raw)
                .filter(|p| !p.as_os_str().is_empty())
                .collect();
            assert!(!dirs.is_empty(), "{var} is set but empty");
            for dir in &dirs {
                assert!(
                    dir.is_dir(),
                    "{var} points to missing directory {}",
                    dir.display()
                );
            }
            Some(dirs)
        }
        None => {
            assert!(
                std::env::var("FERROTENSOR_REQUIRE_FIXTURES")
                    .ok()
                    .as_deref()
                    != Some("1"),
                "{var} is required when FERROTENSOR_REQUIRE_FIXTURES=1"
            );
            eprintln!("skipped: {var} is not set");
            None
        }
    }
}

/// Resolves a single fixture directory from `var` (see [`fixture_dirs`]).
pub fn fixture_dir(var: &str) -> Option<PathBuf> {
    fixture_dirs(var).map(|mut dirs| {
        assert_eq!(
            dirs.len(),
            1,
            "{var} must name a single directory, got {}",
            dirs.len()
        );
        dirs.remove(0)
    })
}
