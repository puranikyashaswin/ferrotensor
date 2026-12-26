//! Lightweight host power, thermal, GPU clock, and adaptive submission cadence probes.
//!
//! Reads platform sysfs and standard OS utilities with zero `unsafe` code, zero
//! external dependencies, and bounded execution time so polling costs a tiny
//! fraction of a training step and requires no elevated privileges.

use crate::context::MAX_PENDING_OPS;
use std::fmt;
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Process-local TTL for cached [`machine_state`] snapshots so repeated probes
/// avoid spawning OS utilities on every call.
const MACHINE_STATE_TTL: Duration = Duration::from_secs(2);

/// Cached `(captured_at, state)` for [`machine_state`].
static MACHINE_STATE_CACHE: Mutex<Option<(Instant, MachineState)>> = Mutex::new(None);

/// Initial operations per submission for [`SubmissionCadence`].
pub const INITIAL_OPS_PER_SUBMIT: u32 = 4;

/// Submission duration below which [`SubmissionCadence`] doubles batch size.
pub const FAST_SUBMIT_THRESHOLD: Duration = Duration::from_millis(250);

/// Submission duration above which [`SubmissionCadence`] halves batch size.
pub const SLOW_SUBMIT_THRESHOLD: Duration = Duration::from_secs(1);

/// Maximum wall time spent waiting on an external probe command (such as
/// `nvidia-smi`, `powerprofilesctl`, or `pmset`).
#[cfg(any(target_os = "linux", target_os = "macos"))]
const COMMAND_TIMEOUT: Duration = Duration::from_millis(800);

/// Power supply currently feeding the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerSource {
    /// Connected to wall or AC power (including desktops with no battery).
    Mains,
    /// Running on battery power.
    Battery,
    /// Power source could not be determined, with a short reason.
    Unknown(&'static str),
}

impl fmt::Display for PowerSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mains => f.write_str("mains"),
            Self::Battery => f.write_str("battery"),
            Self::Unknown(why) => write!(f, "unknown ({why})"),
        }
    }
}

/// System power-saving profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerMode {
    /// Balanced or performance operating mode.
    Normal,
    /// Low-power or power-saver mode.
    Low,
    /// Power profile could not be determined, with a short reason.
    Unknown(&'static str),
}

impl fmt::Display for PowerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normal => f.write_str("normal"),
            Self::Low => f.write_str("low"),
            Self::Unknown(why) => write!(f, "unknown ({why})"),
        }
    }
}

/// Thermal pressure classification across readable system sensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thermal {
    /// Temperatures are well below thermal throttling limits.
    Nominal,
    /// Elevated temperatures with headroom remaining.
    Fair,
    /// Approaching thermal limits; clocks may begin throttling.
    Serious,
    /// At or near critical thermal limits.
    Critical,
    /// Thermal state could not be determined, with a short reason.
    Unknown(&'static str),
}

impl Thermal {
    /// Ordering rank for combining multiple thermal zones (higher is hotter).
    const fn severity(self) -> u8 {
        match self {
            Self::Unknown(_) => 0,
            Self::Nominal => 1,
            Self::Fair => 2,
            Self::Serious => 3,
            Self::Critical => 4,
        }
    }

    /// Returns the hotter of `self` and `other`.
    #[must_use]
    const fn worst(self, other: Self) -> Self {
        if other.severity() > self.severity() {
            other
        } else {
            self
        }
    }
}

impl fmt::Display for Thermal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nominal => f.write_str("nominal"),
            Self::Fair => f.write_str("fair"),
            Self::Serious => f.write_str("serious"),
            Self::Critical => f.write_str("critical"),
            Self::Unknown(why) => write!(f, "unknown ({why})"),
        }
    }
}

/// Snapshot of host power, thermal pressure, and current GPU graphics clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineState {
    /// Whether the machine is on mains power or battery.
    pub power_source: PowerSource,
    /// Whether the OS is in a normal or low-power profile.
    pub power_mode: PowerMode,
    /// Coarse thermal pressure across readable sensors.
    pub thermal: Thermal,
    /// Current GPU graphics clock in MHz, when readable without elevation.
    pub gpu_clock_mhz: Option<u32>,
}

/// Reads the current host power source, power mode, thermal state, and GPU clock.
///
/// Uses lightweight platform probes with bounded execution time and a 2-second
/// process-local TTL cache so repeated calls incur zero subprocess overhead.
/// Unavailable sensors report `Unknown` or `None`.
#[must_use]
pub fn machine_state() -> MachineState {
    let mut cache = MACHINE_STATE_CACHE
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    if let Some((captured_at, state)) = *cache {
        if now.saturating_duration_since(captured_at) < MACHINE_STATE_TTL {
            return state;
        }
    }
    let fresh = read_machine_state_uncached();
    *cache = Some((now, fresh));
    fresh
}

fn read_machine_state_uncached() -> MachineState {
    #[cfg(target_os = "linux")]
    {
        linux::read_machine_state()
    }
    #[cfg(target_os = "macos")]
    {
        macos::read_machine_state()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        MachineState {
            power_source: PowerSource::Unknown("unsupported platform probe"),
            power_mode: PowerMode::Unknown("unsupported platform probe"),
            thermal: Thermal::Unknown("unsupported platform probe"),
            gpu_clock_mhz: None,
        }
    }
}

/// Adaptive command-submission batch size controller.
///
/// Starts at `4` operations per submission. After observing a submission wall
/// time `elapsed`, increases `ops_per_submit` additively by `4` (up to
/// `max_ops`, defaulting to [`MAX_PENDING_OPS`]) when `elapsed < 0.25 s`, and
/// halves `ops_per_submit` when `elapsed > 1.0 s`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmissionCadence {
    ops_per_submit: u32,
    max_ops: u32,
}

impl SubmissionCadence {
    /// Creates a new cadence controller starting at [`INITIAL_OPS_PER_SUBMIT`]
    /// and capped at [`MAX_PENDING_OPS`].
    #[must_use]
    pub const fn new() -> Self {
        Self::with_max(MAX_PENDING_OPS)
    }

    /// Creates a new cadence controller with a custom upper bound `max_ops`
    /// (clamped to at least `1`).
    #[must_use]
    pub const fn with_max(max_ops: u32) -> Self {
        let cap = if max_ops == 0 { 1 } else { max_ops };
        let start = if INITIAL_OPS_PER_SUBMIT > cap {
            cap
        } else {
            INITIAL_OPS_PER_SUBMIT
        };
        Self {
            ops_per_submit: start,
            max_ops: cap,
        }
    }

    /// Current operations batched per queue submission.
    #[must_use]
    pub const fn ops_per_submit(&self) -> u32 {
        self.ops_per_submit
    }

    /// Maximum operations per submission allowed by this controller.
    #[must_use]
    pub const fn max_ops(&self) -> u32 {
        self.max_ops
    }

    /// Updates `ops_per_submit` from the observed submission duration `elapsed`
    /// and returns the new batch size.
    pub fn observe(&mut self, elapsed: Duration) -> u32 {
        if elapsed < FAST_SUBMIT_THRESHOLD {
            self.ops_per_submit = self.ops_per_submit.saturating_add(4).min(self.max_ops);
        } else if elapsed > SLOW_SUBMIT_THRESHOLD {
            self.ops_per_submit = (self.ops_per_submit / 2).max(1);
        }
        self.ops_per_submit = self.ops_per_submit.clamp(1, self.max_ops);
        self.ops_per_submit
    }

    /// Updates `ops_per_submit` from a queue flush/completion duration `elapsed`,
    /// keeping the dynamic pending-op window within `[4, max_ops]` (clamped to
    /// `max_ops` when `max_ops < 4`).
    pub fn observe_flush(&mut self, elapsed: Duration) -> u32 {
        let min_ops = INITIAL_OPS_PER_SUBMIT.min(self.max_ops);
        if elapsed < FAST_SUBMIT_THRESHOLD {
            self.ops_per_submit = self.ops_per_submit.saturating_add(4).min(self.max_ops);
        } else if elapsed > SLOW_SUBMIT_THRESHOLD {
            self.ops_per_submit = (self.ops_per_submit / 2).max(min_ops);
        }
        self.ops_per_submit = self.ops_per_submit.clamp(min_ops, self.max_ops);
        self.ops_per_submit
    }
}

impl Default for SubmissionCadence {
    fn default() -> Self {
        Self::new()
    }
}

/// Reads a UTF-8 file and returns its trimmed contents when non-empty.
#[cfg(any(target_os = "linux", test))]
fn read_trimmed(path: &Path) -> Option<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Err(e) => {
            log::trace!("cannot read {}: {e}", path.display());
            None
        }
    }
}

/// Spawns `program` with `args` and collects stdout up to `timeout` and 64 KiB
/// using a nonblocking Unix socket pair. Kills the child and reaps it on a
/// background thread if it exceeds `timeout`, overflows, or fails.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn run_command_bounded(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    use std::io::{ErrorKind, Read as _};
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::process::{Command, Stdio};

    const MAX_OUTPUT: usize = 64 * 1024;

    let start = Instant::now();
    let (mut reader, writer) = match UnixStream::pair() {
        Ok(pair) => pair,
        Err(e) => {
            log::trace!("cannot create socket pair for {program}: {e}");
            return None;
        }
    };
    if let Err(e) = reader.set_nonblocking(true) {
        log::trace!("cannot set nonblocking reader for {program}: {e}");
        return None;
    }

    let mut child = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(OwnedFd::from(writer)))
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(e) => {
            log::trace!("cannot spawn {program}: {e}");
            return None;
        }
    };

    let mut output = Vec::new();
    let mut buf = [0u8; 4096];
    let mut eof = false;

    let result = loop {
        if start.elapsed() >= timeout {
            break None;
        }
        if !eof {
            match reader.read(&mut buf) {
                Ok(0) => eof = true,
                Ok(n) => {
                    if output.len().saturating_add(n) > MAX_OUTPUT {
                        log::trace!("{program} exceeded {MAX_OUTPUT}-byte output limit");
                        break None;
                    }
                    output.extend_from_slice(&buf[..n]);
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    log::trace!("cannot read stdout from {program}: {e}");
                    break None;
                }
            }
        }
        match child.try_wait() {
            Ok(Some(status)) if !status.success() => break None,
            Ok(Some(_)) if eof => match String::from_utf8(output) {
                Ok(text) => break Some(text),
                Err(e) => {
                    log::trace!("non-UTF-8 output from {program}: {e}");
                    break None;
                }
            },
            Ok(_) => {}
            Err(e) => {
                log::trace!("cannot poll {program}: {e}");
                break None;
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    };

    if result.is_none() {
        if let Err(e) = child.kill() {
            log::trace!("cannot kill timed-out {program}: {e}");
        }
        let spawned = std::thread::Builder::new()
            .name("machine-probe-reaper".into())
            .spawn(move || {
                if let Err(e) = child.wait() {
                    log::trace!("cannot reap timed-out child: {e}");
                }
            });
        if let Err(e) = spawned {
            log::trace!("cannot spawn reaper thread for {program}: {e}");
        }
    }

    result
}

/// Parses one Linux power supply entry (`supply_type`, optional `online`,
/// optional `status`) into flags accumulated across `/sys/class/power_supply/*`.
#[cfg(any(target_os = "linux", test))]
#[derive(Default)]
struct SupplySummary {
    has_battery: bool,
    has_mains_online: bool,
    has_mains_offline: bool,
    battery_discharging: bool,
}

#[cfg(any(target_os = "linux", test))]
impl SupplySummary {
    fn observe(
        &mut self,
        supply_type: &str,
        online: Option<&str>,
        status: Option<&str>,
        scope: Option<&str>,
    ) {
        // Ignore peripheral HID batteries (e.g. wireless mice/keyboards) whose
        // sysfs `scope` is `"Device"` so AC desktops never report `Battery`.
        if scope.is_some_and(|s| s.trim().eq_ignore_ascii_case("device")) {
            return;
        }
        let kind = supply_type.trim();
        if kind.eq_ignore_ascii_case("battery") {
            self.has_battery = true;
            if status.is_some_and(|s| s.trim().eq_ignore_ascii_case("discharging")) {
                self.battery_discharging = true;
            }
        } else if kind.eq_ignore_ascii_case("mains")
            || kind.eq_ignore_ascii_case("usb")
            || kind.eq_ignore_ascii_case("usb_pd")
            || kind.eq_ignore_ascii_case("usb_c")
            || kind.eq_ignore_ascii_case("usb_pd_drp")
        {
            match online.map(str::trim) {
                Some("1") => self.has_mains_online = true,
                Some("0") => self.has_mains_offline = true,
                _ => {}
            }
        }
    }

    fn resolve(self) -> PowerSource {
        if self.has_mains_online {
            PowerSource::Mains
        } else if self.has_battery && (self.battery_discharging || self.has_mains_offline) {
            PowerSource::Battery
        } else if self.has_battery {
            PowerSource::Unknown("battery status or AC state unavailable")
        } else {
            PowerSource::Mains
        }
    }
}

/// Classifies one thermal zone reading (`temp_mc` in millidegrees Celsius)
/// against optional critical/hot and passive trip points (also in millidegrees).
#[cfg(any(target_os = "linux", test))]
fn classify_thermal_zone(
    temp_mc: i64,
    critical_mc: Option<i64>,
    passive_mc: Option<i64>,
) -> Thermal {
    if let (Some(crit), Some(passive)) = (critical_mc, passive_mc) {
        return classify_thermal_zone(temp_mc, Some(crit), None).worst(classify_thermal_zone(
            temp_mc,
            None,
            Some(passive),
        ));
    }
    if let Some(crit) = critical_mc {
        if temp_mc >= crit.saturating_sub(5_000) {
            Thermal::Critical
        } else if temp_mc >= crit.saturating_sub(15_000) {
            Thermal::Serious
        } else if temp_mc >= crit.saturating_sub(25_000) {
            Thermal::Fair
        } else {
            Thermal::Nominal
        }
    } else if let Some(passive) = passive_mc {
        if temp_mc >= passive.saturating_add(10_000) {
            Thermal::Critical
        } else if temp_mc >= passive {
            Thermal::Serious
        } else if temp_mc >= passive.saturating_sub(10_000) {
            Thermal::Fair
        } else {
            Thermal::Nominal
        }
    } else if temp_mc >= 95_000 {
        Thermal::Critical
    } else if temp_mc >= 85_000 {
        Thermal::Serious
    } else if temp_mc >= 70_000 {
        Thermal::Fair
    } else {
        Thermal::Nominal
    }
}

/// Parses a platform or power-profiles-daemon profile string into [`PowerMode`].
#[cfg(any(target_os = "linux", test))]
fn parse_linux_power_profile(text: &str) -> Option<PowerMode> {
    match text.trim().to_ascii_lowercase().as_str() {
        "low-power" | "power-saver" | "quiet" => Some(PowerMode::Low),
        "balanced" | "balanced-performance" | "performance" => Some(PowerMode::Normal),
        _ => None,
    }
}

/// Parses the first positive integer MHz value from command or sysfs output.
#[cfg(any(target_os = "linux", test))]
fn parse_mhz_value(text: &str) -> Option<u32> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(mhz) = trimmed.parse::<u32>() {
            if mhz > 0 {
                return Some(mhz);
            }
        }
    }
    None
}

/// Parses a single unambiguous GPU clock reading from `nvidia-smi` output,
/// returning `None` when multiple non-empty GPU lines are present.
#[cfg(any(target_os = "linux", test))]
fn parse_single_gpu_mhz(text: &str) -> Option<u32> {
    let mut rows = text.lines().filter(|s| !s.trim().is_empty());
    let row = rows.next()?;
    if rows.next().is_some() {
        return None;
    }
    parse_mhz_value(row)
}

/// Parses an `amdgpu` hwmon `freq1_input` value (in Hz) into MHz.
#[cfg(any(target_os = "linux", test))]
fn parse_hz_to_mhz(text: &str) -> Option<u32> {
    let hz = match text.trim().parse::<u64>() {
        Ok(v) => v,
        Err(_) => return None,
    };
    let mhz = hz / 1_000_000;
    if mhz == 0 || mhz > u64::from(u32::MAX) {
        None
    } else {
        Some(mhz as u32)
    }
}

/// Parses `pmset -g batt` output into a [`PowerSource`].
#[cfg(any(target_os = "macos", test))]
fn parse_macos_pmset_batt(output: &str) -> PowerSource {
    if output.contains("AC Power") {
        PowerSource::Mains
    } else if output.contains("Battery Power") {
        PowerSource::Battery
    } else {
        PowerSource::Unknown("unrecognized pmset output")
    }
}

/// Parses `pmset -g` output for `lowpowermode` or `powermode` into a [`PowerMode`].
#[cfg(any(target_os = "macos", test))]
fn parse_macos_pmset_mode(output: &str) -> PowerMode {
    for line in output.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(key), Some(val)) = (parts.next(), parts.next()) {
            if key.eq_ignore_ascii_case("lowpowermode") || key.eq_ignore_ascii_case("powermode") {
                return match val {
                    "1" => PowerMode::Low,
                    "0" => PowerMode::Normal,
                    "2" if key.eq_ignore_ascii_case("powermode") => PowerMode::Normal,
                    _ => PowerMode::Unknown("unrecognized power mode value"),
                };
            }
        }
    }
    PowerMode::Unknown("lowpowermode not reported by pmset")
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{
        classify_thermal_zone, parse_hz_to_mhz, parse_linux_power_profile, parse_mhz_value,
        parse_single_gpu_mhz, read_trimmed, run_command_bounded, MachineState, PowerMode,
        PowerSource, SupplySummary, Thermal, COMMAND_TIMEOUT,
    };
    use std::path::Path;

    pub(super) fn read_machine_state() -> MachineState {
        MachineState {
            power_source: read_power_source(Path::new("/sys/class/power_supply")),
            power_mode: read_power_mode(),
            thermal: read_thermal(Path::new("/sys/class/thermal")),
            gpu_clock_mhz: read_gpu_clock_mhz(Path::new("/sys/class/drm")),
        }
    }

    pub(super) fn read_power_source(root: &Path) -> PowerSource {
        let entries = match std::fs::read_dir(root) {
            Ok(entries) => entries,
            Err(e) => {
                log::trace!("cannot read {}: {e}", root.display());
                return PowerSource::Unknown("power_supply sysfs unavailable");
            }
        };
        let mut summary = SupplySummary::default();
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(e) => {
                    log::trace!("error reading entry in {}: {e}", root.display());
                    continue;
                }
            };
            let dir = entry.path();
            let Some(kind) = read_trimmed(&dir.join("type")) else {
                continue;
            };
            let scope = read_trimmed(&dir.join("scope"));
            let online = read_trimmed(&dir.join("online"));
            let status = read_trimmed(&dir.join("status"));
            summary.observe(
                &kind,
                online.as_deref(),
                status.as_deref(),
                scope.as_deref(),
            );
        }
        summary.resolve()
    }

    fn read_power_mode() -> PowerMode {
        if let Some(profile) = read_trimmed(Path::new("/sys/firmware/acpi/platform_profile")) {
            if let Some(mode) = parse_linux_power_profile(&profile) {
                return mode;
            }
        }
        // Only invoke powerprofilesctl when the system D-Bus socket exists so
        // headless containers do not pay process spawn overhead.
        if Path::new("/run/dbus/system_bus_socket").exists() {
            if let Some(out) = run_command_bounded("powerprofilesctl", &["get"], COMMAND_TIMEOUT) {
                if let Some(mode) = parse_linux_power_profile(&out) {
                    return mode;
                }
            }
        }
        PowerMode::Unknown("power profile service unavailable")
    }

    pub(super) fn read_thermal(root: &Path) -> Thermal {
        let entries = match std::fs::read_dir(root) {
            Ok(entries) => entries,
            Err(e) => {
                log::trace!("cannot read {}: {e}", root.display());
                return Thermal::Unknown("thermal sysfs unavailable");
            }
        };
        let mut worst: Option<Thermal> = None;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(e) => {
                    log::trace!("error reading entry in {}: {e}", root.display());
                    continue;
                }
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if !name_str.starts_with("thermal_zone") {
                continue;
            }
            let zone_dir = entry.path();
            let Some(temp_text) = read_trimmed(&zone_dir.join("temp")) else {
                continue;
            };
            let temp_mc = match temp_text.parse::<i64>() {
                Ok(val) if (1..=250_000).contains(&val) => val,
                _ => continue,
            };
            let (critical_mc, passive_mc) = read_trip_points(&zone_dir);
            let zone_state = classify_thermal_zone(temp_mc, critical_mc, passive_mc);
            worst = Some(match worst {
                Some(current) => current.worst(zone_state),
                None => zone_state,
            });
        }
        worst.unwrap_or(Thermal::Unknown("no readable thermal zones"))
    }

    fn read_trip_points(zone_dir: &Path) -> (Option<i64>, Option<i64>) {
        let entries = match std::fs::read_dir(zone_dir) {
            Ok(entries) => entries,
            Err(_) => return (None, None),
        };
        let mut critical_mc: Option<i64> = None;
        let mut passive_mc: Option<i64> = None;
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            let Some(prefix) = name_str.strip_suffix("_temp") else {
                continue;
            };
            if !prefix.starts_with("trip_point_") {
                continue;
            }
            let Some(trip_temp_text) = read_trimmed(&entry.path()) else {
                continue;
            };
            let trip_mc = match trip_temp_text.parse::<i64>() {
                Ok(val) if (1..=250_000).contains(&val) => val,
                _ => continue,
            };
            let trip_type = read_trimmed(&zone_dir.join(format!("{prefix}_type")));
            match trip_type.as_deref() {
                Some("critical" | "hot") => {
                    critical_mc = Some(critical_mc.map_or(trip_mc, |cur| cur.min(trip_mc)));
                }
                Some("passive") => {
                    passive_mc = Some(passive_mc.map_or(trip_mc, |cur| cur.min(trip_mc)));
                }
                _ => {}
            }
        }
        (critical_mc, passive_mc)
    }

    fn read_gpu_clock_mhz(drm_root: &Path) -> Option<u32> {
        if let Some(mhz) = read_sysfs_gpu_clock_mhz(drm_root) {
            return Some(mhz);
        }
        // Only invoke nvidia-smi when the NVIDIA kernel interface is present.
        if Path::new("/dev/nvidiactl").exists() || Path::new("/proc/driver/nvidia/version").exists()
        {
            if let Some(out) = run_command_bounded(
                "nvidia-smi",
                &["--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
                COMMAND_TIMEOUT,
            ) {
                if let Some(mhz) = parse_single_gpu_mhz(&out) {
                    return Some(mhz);
                }
            }
        }
        None
    }

    pub(super) fn read_sysfs_gpu_clock_mhz(drm_root: &Path) -> Option<u32> {
        let entries = match std::fs::read_dir(drm_root) {
            Ok(entries) => entries,
            Err(_) => return None,
        };
        for entry_res in entries {
            let entry = match entry_res {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if !name_str.starts_with("card") || name_str.contains('-') {
                continue;
            }
            let card_dir = entry.path();
            // Intel i915 / xe sysfs paths (MHz).
            for rel in ["gt_cur_freq_mhz", "gt/gt0/rps_cur_freq_mhz"] {
                if let Some(text) = read_trimmed(&card_dir.join(rel)) {
                    if let Some(mhz) = parse_mhz_value(&text) {
                        return Some(mhz);
                    }
                }
            }
            // AMD amdgpu hwmon freq1_input (Hz).
            let hwmon_dir = card_dir.join("device").join("hwmon");
            if let Ok(hwmons) = std::fs::read_dir(&hwmon_dir) {
                for hw_res in hwmons {
                    let hw = match hw_res {
                        Ok(hw) => hw,
                        Err(_) => continue,
                    };
                    if let Some(freq_text) = read_trimmed(&hw.path().join("freq1_input")) {
                        if let Some(mhz) = parse_hz_to_mhz(&freq_text) {
                            return Some(mhz);
                        }
                    }
                }
            }
        }
        None
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{
        parse_macos_pmset_batt, parse_macos_pmset_mode, run_command_bounded, MachineState,
        PowerMode, PowerSource, Thermal, COMMAND_TIMEOUT,
    };

    pub(super) fn read_machine_state() -> MachineState {
        let power_source = match run_command_bounded("pmset", &["-g", "batt"], COMMAND_TIMEOUT) {
            Some(out) => parse_macos_pmset_batt(&out),
            None => PowerSource::Unknown("pmset unavailable"),
        };
        let power_mode = match run_command_bounded("pmset", &["-g"], COMMAND_TIMEOUT) {
            Some(out) => parse_macos_pmset_mode(&out),
            None => PowerMode::Unknown("pmset unavailable"),
        };
        MachineState {
            power_source,
            power_mode,
            thermal: Thermal::Unknown("macos thermal sensor probe unavailable"),
            gpu_clock_mhz: None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn submission_cadence_starts_at_four_and_adapts_within_bounds() {
        let mut cadence = SubmissionCadence::new();
        assert_eq!(cadence.ops_per_submit(), 4);
        assert_eq!(cadence.max_ops(), MAX_PENDING_OPS);

        // Fast submissions increase additively by 4 up to MAX_PENDING_OPS.
        assert_eq!(cadence.observe(Duration::from_millis(50)), 8);
        assert_eq!(cadence.observe(Duration::from_millis(100)), 12);
        assert_eq!(cadence.observe(Duration::from_millis(100)), 16);
        assert_eq!(cadence.observe(Duration::from_millis(100)), 20);
        for _ in 0..40 {
            cadence.observe(Duration::from_millis(10));
        }
        assert_eq!(cadence.ops_per_submit(), MAX_PENDING_OPS);

        // Mid-range submissions keep the current batch size unchanged.
        assert_eq!(cadence.observe(Duration::from_millis(250)), MAX_PENDING_OPS);
        assert_eq!(cadence.observe(Duration::from_millis(900)), MAX_PENDING_OPS);
        assert_eq!(cadence.observe(Duration::from_secs(1)), MAX_PENDING_OPS);

        // Slow submissions halve down to 1.
        assert_eq!(cadence.observe(Duration::from_millis(1500)), 64);
        for _ in 0..10 {
            cadence.observe(Duration::from_secs(2));
        }
        assert_eq!(cadence.ops_per_submit(), 1);
    }

    #[test]
    fn submission_cadence_slow_gpu_point_one_sec_per_op_settles_under_one_second() {
        let op_duration = Duration::from_millis(100);
        let mut cadence = SubmissionCadence::new();
        let mut history = Vec::new();
        for _ in 0..20 {
            let batch = cadence.ops_per_submit();
            let elapsed = op_duration * batch;
            assert!(
                elapsed <= Duration::from_secs(1),
                "batch of {batch} ops took {elapsed:?}, exceeding 1.0 s"
            );
            history.push(batch);
            cadence.observe(elapsed);
        }
        // 4 ops * 0.1 s = 0.4 s, which lies in [0.25 s, 1.0 s], so it settles at 4.
        assert_eq!(cadence.ops_per_submit(), 4);
        assert!(history.iter().all(|&b| b == 4));

        // Verify a faster-then-throttled GPU also converges and never stays above 1.0 s.
        let mut throttled = SubmissionCadence::with_max(64);
        let fast_op = Duration::from_millis(10);
        for _ in 0..6 {
            let elapsed = fast_op * throttled.ops_per_submit();
            throttled.observe(elapsed);
        }
        assert_eq!(throttled.ops_per_submit(), 28);
        // Now the GPU throttles to 0.1 s per op; cadence must halve back below 1.0 s.
        for _ in 0..10 {
            let elapsed = op_duration * throttled.ops_per_submit();
            throttled.observe(elapsed);
        }
        let settled = throttled.ops_per_submit();
        assert!(op_duration * settled <= Duration::from_secs(1));
        assert_eq!(settled, 7);
    }

    #[test]
    fn linux_power_supply_desktop_without_battery_is_mains() {
        let empty = SupplySummary::default();
        assert_eq!(empty.resolve(), PowerSource::Mains);

        let mut laptop_ac = SupplySummary::default();
        laptop_ac.observe("Battery", None, Some("Charging"), Some("System"));
        laptop_ac.observe("Mains", Some("1"), None, Some("System"));
        assert_eq!(laptop_ac.resolve(), PowerSource::Mains);

        let mut laptop_batt = SupplySummary::default();
        laptop_batt.observe("Battery", None, Some("Discharging"), Some("System"));
        laptop_batt.observe("Mains", Some("0"), None, Some("System"));
        assert_eq!(laptop_batt.resolve(), PowerSource::Battery);
    }

    #[test]
    fn linux_power_supply_ignores_device_scoped_hid_batteries() {
        let mut desktop_with_mouse = SupplySummary::default();
        desktop_with_mouse.observe("Battery", None, Some("Discharging"), Some("Device"));
        desktop_with_mouse.observe("Battery", None, Some("Discharging"), Some("device\n"));
        assert_eq!(desktop_with_mouse.resolve(), PowerSource::Mains);

        let mut laptop_with_mouse = SupplySummary::default();
        laptop_with_mouse.observe("Battery", None, Some("Discharging"), Some("Device"));
        laptop_with_mouse.observe("Battery", None, Some("Discharging"), None);
        assert_eq!(laptop_with_mouse.resolve(), PowerSource::Battery);

        #[cfg(target_os = "linux")]
        {
            let dir = std::env::temp_dir().join(format!(
                "ferrotensor-hid-battery-test-{}",
                std::process::id()
            ));
            let mouse = dir.join("hidpp_battery_0");
            std::fs::create_dir_all(&mouse).expect("create hid battery dir");
            std::fs::write(mouse.join("type"), "Battery\n").expect("write type");
            std::fs::write(mouse.join("scope"), "Device\n").expect("write scope");
            std::fs::write(mouse.join("status"), "Discharging\n").expect("write status");
            assert_eq!(linux::read_power_source(&dir), PowerSource::Mains);

            let bat = dir.join("BAT0");
            std::fs::create_dir_all(&bat).expect("create system battery dir");
            std::fs::write(bat.join("type"), "Battery\n").expect("write type");
            std::fs::write(bat.join("scope"), "System\n").expect("write scope");
            std::fs::write(bat.join("status"), "Discharging\n").expect("write status");
            assert_eq!(linux::read_power_source(&dir), PowerSource::Battery);

            std::fs::remove_dir_all(&dir).expect("clean up hid battery test dir");
        }
    }

    #[test]
    fn submission_cadence_observe_flush_stays_within_four_to_128() {
        let mut cadence = SubmissionCadence::new();
        assert_eq!(cadence.ops_per_submit(), 4);
        assert_eq!(cadence.observe_flush(Duration::from_secs(2)), 4);
        assert_eq!(cadence.observe_flush(Duration::from_millis(50)), 8);
        assert_eq!(cadence.observe_flush(Duration::from_millis(50)), 12);
        assert_eq!(cadence.observe_flush(Duration::from_millis(50)), 16);
        for _ in 0..40 {
            cadence.observe_flush(Duration::from_millis(50));
        }
        assert_eq!(cadence.ops_per_submit(), 128);
        for _ in 0..10 {
            cadence.observe_flush(Duration::from_secs(3));
        }
        assert_eq!(cadence.ops_per_submit(), 4);

        // Mixed observe() then observe_flush() clamps back up to the flush minimum of 4.
        let mut mixed = SubmissionCadence::with_max(64);
        assert_eq!(mixed.observe(Duration::from_secs(2)), 2);
        assert_eq!(mixed.observe(Duration::from_secs(2)), 1);
        assert_eq!(mixed.observe_flush(Duration::from_millis(500)), 4);
        assert_eq!(mixed.observe_flush(Duration::from_millis(50)), 8);
    }

    #[test]
    fn thermal_classification_respects_trip_points() {
        assert_eq!(
            classify_thermal_zone(55_000, Some(100_000), None),
            Thermal::Nominal
        );
        assert_eq!(
            classify_thermal_zone(78_000, Some(100_000), None),
            Thermal::Fair
        );
        assert_eq!(
            classify_thermal_zone(88_000, Some(100_000), None),
            Thermal::Serious
        );
        assert_eq!(
            classify_thermal_zone(96_000, Some(100_000), None),
            Thermal::Critical
        );
        assert_eq!(
            classify_thermal_zone(78_000, Some(105_000), Some(75_000)),
            Thermal::Serious
        );
        assert_eq!(
            classify_thermal_zone(70_000, None, Some(i64::MAX)),
            Thermal::Nominal
        );
        assert_eq!(classify_thermal_zone(50_000, None, None), Thermal::Nominal);
        assert_eq!(classify_thermal_zone(97_000, None, None), Thermal::Critical);
    }

    #[test]
    fn machine_state_edge_cases_power_clock_and_pmset() {
        let mut unknown_batt = SupplySummary::default();
        unknown_batt.observe("Battery", None, None, Some("System"));
        assert!(matches!(unknown_batt.resolve(), PowerSource::Unknown(_)));

        assert_eq!(parse_single_gpu_mhz("2640\n"), Some(2640));
        assert_eq!(parse_single_gpu_mhz("210\n2640\n"), None);
        assert_eq!(parse_single_gpu_mhz("N/A\n"), None);

        assert_eq!(
            parse_macos_pmset_mode("System-wide power settings:\n powermode 1\n"),
            PowerMode::Low
        );
        assert_eq!(
            parse_macos_pmset_mode("System-wide power settings:\n powermode 0\n"),
            PowerMode::Normal
        );
        assert_eq!(
            parse_macos_pmset_mode("System-wide power settings:\n powermode 2\n"),
            PowerMode::Normal
        );
        assert!(matches!(
            parse_macos_pmset_mode("System-wide power settings:\n lowpowermode 2\n"),
            PowerMode::Unknown(_)
        ));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn run_command_bounded_handles_timeout_and_large_output() {
        assert_eq!(
            run_command_bounded("sh", &["-c", "echo ok"], Duration::from_millis(500)).as_deref(),
            Some("ok\n")
        );
        // Grandchild inheriting stdout must not block after the parent exits.
        let started = Instant::now();
        let res = run_command_bounded(
            "sh",
            &["-c", "(sleep 5) & echo hi"],
            Duration::from_millis(120),
        );
        assert_eq!(res, None);
        assert!(started.elapsed() < Duration::from_secs(2));
        // Output above 64 KiB is rejected without hanging.
        let big = run_command_bounded(
            "sh",
            &["-c", "yes 0123456789abcdef | head -n 8000"],
            Duration::from_millis(500),
        );
        assert_eq!(big, None);
    }

    #[test]
    fn parsers_handle_linux_and_macos_formats() {
        assert_eq!(
            parse_linux_power_profile("power-saver"),
            Some(PowerMode::Low)
        );
        assert_eq!(
            parse_linux_power_profile("low-power\n"),
            Some(PowerMode::Low)
        );
        assert_eq!(
            parse_linux_power_profile("balanced"),
            Some(PowerMode::Normal)
        );
        assert_eq!(
            parse_linux_power_profile("performance"),
            Some(PowerMode::Normal)
        );
        assert_eq!(parse_linux_power_profile("unknown"), None);

        assert_eq!(parse_mhz_value("1710\n1695\n"), Some(1710));
        assert_eq!(parse_mhz_value("N/A\n"), None);
        assert_eq!(parse_hz_to_mhz("2100000000\n"), Some(2100));
        assert_eq!(parse_hz_to_mhz("0"), None);

        assert_eq!(
            parse_macos_pmset_batt("Now drawing from 'AC Power'\n -InternalBattery-0 100%"),
            PowerSource::Mains
        );
        assert_eq!(
            parse_macos_pmset_batt("Now drawing from 'Battery Power'\n -InternalBattery-0 82%"),
            PowerSource::Battery
        );
        assert_eq!(
            parse_macos_pmset_mode("System-wide power settings:\n lowpowermode 1\n"),
            PowerMode::Low
        );
        assert_eq!(
            parse_macos_pmset_mode("System-wide power settings:\n lowpowermode 0\n"),
            PowerMode::Normal
        );
    }

    #[test]
    fn machine_state_formats_human_readable_labels() {
        let state = MachineState {
            power_source: PowerSource::Mains,
            power_mode: PowerMode::Unknown("power profile service unavailable"),
            thermal: Thermal::Nominal,
            gpu_clock_mhz: Some(1950),
        };
        assert_eq!(state.power_source.to_string(), "mains");
        assert_eq!(
            state.power_mode.to_string(),
            "unknown (power profile service unavailable)"
        );
        assert_eq!(state.thermal.to_string(), "nominal");
        assert_eq!(state.gpu_clock_mhz, Some(1950));
    }

    #[test]
    fn machine_state_probe_runs_quickly_and_uses_ttl_cache() {
        let start = Instant::now();
        let first = machine_state();
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_secs(1), "probe took {elapsed:?}");

        let cached_start = Instant::now();
        let second = machine_state();
        let cached_elapsed = cached_start.elapsed();
        assert_eq!(first, second);
        assert!(
            cached_elapsed < Duration::from_millis(20),
            "cached probe took {cached_elapsed:?}"
        );
        #[cfg(target_os = "linux")]
        {
            // Verify reading a temporary synthetic sysfs directory works end-to-end.
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-machine-test-{}", std::process::id()));
            let ac = dir.join("AC0");
            std::fs::create_dir_all(&ac).expect("create ac dir");
            std::fs::write(ac.join("type"), "Mains\n").expect("write type");
            std::fs::write(ac.join("online"), "1\n").expect("write online");
            assert_eq!(linux::read_power_source(&dir), PowerSource::Mains);

            let card = dir.join("card0");
            std::fs::create_dir_all(&card).expect("create card dir");
            std::fs::write(card.join("gt_cur_freq_mhz"), "1350\n").expect("write freq");
            assert_eq!(linux::read_sysfs_gpu_clock_mhz(&dir), Some(1350));

            let zone = dir.join("thermal_zone0");
            std::fs::create_dir_all(&zone).expect("create zone dir");
            std::fs::write(zone.join("temp"), "62000\n").expect("write temp");
            std::fs::write(zone.join("trip_point_0_type"), "critical\n").expect("write trip type");
            std::fs::write(zone.join("trip_point_0_temp"), "100000\n").expect("write trip temp");
            assert_eq!(linux::read_thermal(&dir), Thermal::Nominal);

            std::fs::remove_dir_all(&dir).expect("clean up temp dir");
        }
    }
}
