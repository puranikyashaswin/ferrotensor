//! `ferrotensor info`: the GPUs wgpu sees, which one Ferrotensor uses, and
//! (with `--check`) whether its kernels give correct results on it.

use crate::tune::{power_mode_json, power_source_json, thermal_json};
use crate::Exit;
use clap::Args;
use ferrotensor_backend::adapters::{
    self, AdapterReport, CheckResult, CoopDefault, CoopMatrixConfig, HiddenAdapter,
};
use ferrotensor_backend::{machine_state, KernelTimingMode, WgpuContext};
use serde_json::{json, Value};

/// Options for `ferrotensor info`.
#[derive(Args, Debug)]
pub struct InfoArgs {
    /// Also compile every core kernel on the selected GPU, run matmul,
    /// softmax and RMSNorm and compare them with a CPU reference, and the
    /// cooperative-matrix kernels (when the GPU has them) with the scalar
    /// kernels.
    #[arg(long)]
    pub check: bool,
    /// Print JSON (paste it into a bug report).
    #[arg(long)]
    pub json: bool,
    /// With `--check`, also pass on a software adapter (device type `Cpu`,
    /// such as llvmpipe, lavapipe or WARP). Without it the check exits with
    /// code 2 when the adapter Ferrotensor would use is not a hardware GPU.
    #[arg(long)]
    pub allow_software: bool,
}

fn mib(bytes: u64) -> String {
    format!("{} MiB", bytes / (1024 * 1024))
}

fn coop_json(c: &CoopMatrixConfig) -> Value {
    json!({
        "m": c.m,
        "n": c.n,
        "k": c.k,
        "ab_type": c.ab_type,
        "cr_type": c.cr_type,
        "saturating_accumulation": c.saturating_accumulation,
    })
}

fn adapter_json(a: &AdapterReport) -> Value {
    json!({
        "name": a.name,
        "vendor": a.vendor,
        "device_type": a.device_type,
        "backend": a.backend,
        "driver": a.driver,
        "max_buffer_size": a.max_buffer_size,
        "max_storage_buffer_binding_size": a.max_storage_buffer_binding_size,
        "max_compute_invocations_per_workgroup": a.max_compute_invocations_per_workgroup,
        "max_compute_workgroup_storage_size": a.max_compute_workgroup_storage_size,
        "shader_f16": a.shader_f16,
        "kernel_timing": a.kernel_timing.map(KernelTimingMode::name),
        "cooperative_matrix": a.cooperative_matrix.iter().map(coop_json).collect::<Vec<_>>(),
        "selected": a.selected,
    })
}

fn hidden_json(h: &HiddenAdapter) -> Value {
    json!({
        "name": h.name,
        "backend": h.backend,
        "device_type": h.device_type,
        "reason": h.reason,
    })
}

fn check_json(r: &CheckResult) -> Value {
    json!({
        "name": r.name,
        "max_abs_err": r.max_abs_err,
        "tolerance": r.tolerance,
        "passed": r.passed(),
    })
}

/// Runs `ferrotensor info` and prints the report, with the error when there
/// is one: [`Exit::Unmet`] if no adapter is found, [`Exit::RuntimeError`]
/// if a `--check` kernel does not compile or is out of tolerance. The report
/// goes out even then, because a bug report needs it.
pub fn run(args: InfoArgs) -> Result<Exit, Box<dyn std::error::Error>> {
    let adapters = adapters::list_adapters();
    let hidden = adapters::hidden_adapters();
    let warnings = adapters::driver_file_warnings();
    let machine = machine_state();
    // A plain `info` still reports without a device when one cannot be opened.
    let ctx = if adapters.iter().any(|a| a.selected) {
        match pollster::block_on(WgpuContext::try_new()) {
            Ok(ctx) => Some(ctx),
            Err(e) if args.check => return Err(e.into()),
            Err(_) => None,
        }
    } else {
        None
    };
    let checks = match &ctx {
        Some(ctx) if args.check => Some(pollster::block_on(adapters::self_check(ctx))?),
        _ => None,
    };
    // Read after the check, which stores a failed verdict.
    let coop_default = ctx
        .as_ref()
        .map_or(CoopDefault::Off, adapters::coop_default);
    let selected = adapters.iter().find(|a| a.selected);
    let software = selected.is_some_and(|a| a.device_type == "Cpu");
    let failed = checks.iter().flatten().find(|r| !r.passed());
    let status = if adapters.is_empty() {
        "no_adapter"
    } else if failed.is_some() {
        "check_failed"
    } else if selected.is_none() {
        "no_adapter_selected"
    } else if software {
        "software_adapter"
    } else {
        "ok"
    };
    // Under WSL2 the GPU has no Vulkan driver of its own; it is reached
    // through Direct3D 12, by Mesa's OpenGL or its Dozen Vulkan driver.
    let mut hints = Vec::new();
    if (software || selected.is_none()) && adapters::under_wsl() {
        hints.push(
            "under WSL2 the GPU is reached through Direct3D 12: set GALLIUM_DRIVER=d3d12 and MESA_D3D12_DEFAULT_ADAPTER_NAME to a part of the GPU's name (for example NVIDIA) for OpenGL on it, or WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1 for Mesa's Dozen Vulkan driver"
                .to_string(),
        );
    }
    let failure = if adapters.is_empty() {
        Some((Exit::Unmet, "no GPU adapter found".to_string()))
    } else if let Some(failed) = failed {
        Some((
            Exit::RuntimeError,
            format!(
                "the check `{}` failed on this GPU; please open an issue with `ferrotensor info --check --json`",
                failed.name
            ),
        ))
    } else if args.check && selected.is_none() {
        Some((Exit::Unmet, "no adapter could be selected".to_string()))
    } else if args.check && software && !args.allow_software {
        let name = selected.map_or("", |a| a.name.as_str());
        Some((
            Exit::Unmet,
            format!(
                "the adapter Ferrotensor would use, {name}, is a software rasteriser (device type Cpu), not a GPU; pass --allow-software to accept it"
            ),
        ))
    } else {
        None
    };

    if args.json {
        let mut out = json!({
            "ferrotensor": env!("CARGO_PKG_VERSION"),
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "power_source": power_source_json(machine.power_source),
            "power_mode": power_mode_json(machine.power_mode),
            "thermal": thermal_json(machine.thermal),
            "gpu_clock_mhz": machine.gpu_clock_mhz,
            "adapters": adapters.iter().map(adapter_json).collect::<Vec<_>>(),
            "coop_default": coop_default.as_str(),
            "needs_many_workgroups": ctx.as_ref().and_then(adapters::needs_many_workgroups),
            "checks": checks.as_ref().map(|c| c.iter().map(check_json).collect::<Vec<_>>()),
            "status": status,
            "hidden_adapters": hidden.iter().map(hidden_json).collect::<Vec<_>>(),
            "warnings": warnings,
            "hints": hints,
        });
        if let Some((_, message)) = &failure {
            out["error"] = json!(message);
        }
        crate::print_json(&out)?;
    } else {
        println!(
            "ferrotensor {} on {} {}",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        println!(
            "machine: power={}, mode={}, thermal={}, gpu_clock={}",
            machine.power_source,
            machine.power_mode,
            machine.thermal,
            machine
                .gpu_clock_mhz
                .map_or_else(|| "unavailable".to_owned(), |mhz| format!("{mhz} MHz"))
        );
        if adapters.is_empty() {
            println!("\nNo GPU adapter found. Ferrotensor's CPU device still works.");
        }
        for a in &adapters {
            let mark = if a.selected { "* " } else { "  " };
            println!(
                "\n{mark}{} ({}, {}, {})",
                a.name, a.vendor, a.device_type, a.backend
            );
            if !a.driver.is_empty() {
                println!("    driver            {}", a.driver);
            }
            println!("    max buffer        {}", mib(a.max_buffer_size));
            println!(
                "    max storage bind  {}",
                mib(a.max_storage_buffer_binding_size)
            );
            println!(
                "    workgroup         {} threads, {} KiB shared",
                a.max_compute_invocations_per_workgroup,
                a.max_compute_workgroup_storage_size / 1024
            );
            println!(
                "    shader f16        {}",
                if a.shader_f16 { "yes" } else { "no" }
            );
            println!(
                "    kernel timing     {}",
                a.kernel_timing.map_or("none", KernelTimingMode::name)
            );
        }
        for h in &hidden {
            println!(
                "\n  {} ({}, {}): hidden, {}",
                h.name, h.device_type, h.backend, h.reason
            );
        }
        if adapters.iter().any(|a| a.selected) {
            println!("\n* = the adapter Ferrotensor uses");
            println!("cooperative matrices: {}", coop_default.as_str());
        }
        if software {
            println!("The adapter Ferrotensor uses is a software rasteriser, not a GPU.");
        }
        for w in &warnings {
            println!("warning: {w}");
        }
        for h in &hints {
            println!("hint: {h}");
        }
        if let Some(checks) = &checks {
            println!("\nKernel check against a CPU reference:");
            for r in checks {
                println!(
                    "  {:<6} {:<24} max error {:.1e} (tolerance {:.0e})",
                    if r.passed() { "ok" } else { "FAIL" },
                    r.name,
                    r.max_abs_err,
                    r.tolerance
                );
            }
        } else if args.check {
            println!("\nNo GPU to check.");
        }
        if let Some((_, message)) = &failure {
            eprintln!("error: {message}");
        }
    }
    Ok(failure.map_or(Exit::Success, |(exit, _)| exit))
}
