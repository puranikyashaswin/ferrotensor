//! Puts the commit of the checkout in `FERROTENSOR_COMMIT`, for the header of
//! the runtime trace. A build outside a git checkout (a crates.io package)
//! gets `unknown`.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let text = text.trim();
    (out.status.success() && !text.is_empty()).then(|| text.to_string())
}

fn main() {
    let commit = git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=FERROTENSOR_COMMIT={commit}");
    println!("cargo:rerun-if-changed=build.rs");
    // HEAD changes on a checkout and the reflog on every commit.
    for path in ["HEAD", "logs/HEAD"] {
        if let Some(p) = git(&["rev-parse", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
}
