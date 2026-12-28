//! Lightweight host power, thermal, and GPU clock probes.

use std::fmt;
#[cfg(target_os = "linux")]
use std::path::Path;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::time::{Duration, Instant};

/// Maximum wall time spent waiting on `nvidia-smi`, `powerprofilesctl`, or `pmset`.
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
    #[cfg(any(target_os = "linux", test))]
    const fn severity(self) -> u8 {
        match self {
            Self::Unknown(_) => 0,
            Self::Nominal => 1,
            Self::Fair => 2,
            Self::Serious => 3,
            Self::Critical => 4,
        }
    }

    #[cfg(any(target_os = "linux", test))]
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

/// Reads current host power source, power mode, thermal state, and GPU clock.
#[must_use]
pub fn machine_state() -> MachineState {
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

#[cfg(target_os = "linux")]
fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

#[cfg(target_os = "linux")]
fn dir_entries(path: &Path) -> Option<impl Iterator<Item = std::fs::DirEntry>> {
    Some(std::fs::read_dir(path).ok()?.flatten())
}

/// Spawns `program` with `args` and collects up to 64 KiB of stdout within `timeout`.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn run_command_bounded(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    use std::io::Read as _;
    use std::process::{Command, Stdio};
    use std::sync::mpsc;

    const MAX_OUTPUT: u64 = 64 * 1024;
    let kill = |mut child: std::process::Child| {
        let _ = child.kill();
        let _ = std::thread::spawn(move || {
            let _ = child.wait();
        });
    };
    let start = Instant::now();
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let ok = stdout.take(MAX_OUTPUT + 1).read_to_end(&mut buf).is_ok()
            && (buf.len() as u64) <= MAX_OUTPUT;
        let _ = tx.send(ok.then_some(buf));
    });
    let Ok(Some(bytes)) = rx.recv_timeout(timeout) else {
        kill(child);
        return None;
    };
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return st.success().then(|| String::from_utf8(bytes).ok())?,
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(2)),
            _ => {
                kill(child);
                return None;
            }
        }
    }
}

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
        kind: &str,
        online: Option<&str>,
        status: Option<&str>,
        scope: Option<&str>,
    ) {
        if scope.is_some_and(|s| s.trim().eq_ignore_ascii_case("device")) {
            return;
        }
        let kind = kind.trim();
        if kind.eq_ignore_ascii_case("battery") {
            self.has_battery = true;
            self.battery_discharging |=
                status.is_some_and(|s| s.trim().eq_ignore_ascii_case("discharging"));
        } else if ["mains", "usb", "usb_pd", "usb_c", "usb_pd_drp"]
            .iter()
            .any(|k| kind.eq_ignore_ascii_case(k))
        {
            match online.map(str::trim) {
                Some("1") => self.has_mains_online = true,
                Some("0") => self.has_mains_offline = true,
                _ => {}
            }
        }
    }

    fn resolve(&self) -> PowerSource {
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

#[cfg(any(target_os = "linux", test))]
fn classify_thermal_zone(
    temp_mc: i64,
    critical_mc: Option<i64>,
    passive_mc: Option<i64>,
) -> Thermal {
    let band = |limits: [(i64, Thermal); 3]| {
        limits
            .into_iter()
            .find_map(|(t, lvl)| (temp_mc >= t).then_some(lvl))
            .unwrap_or(Thermal::Nominal)
    };
    let mut state = if critical_mc.is_none() && passive_mc.is_none() {
        band([
            (95_000, Thermal::Critical),
            (85_000, Thermal::Serious),
            (70_000, Thermal::Fair),
        ])
    } else {
        Thermal::Nominal
    };
    if let Some(c) = critical_mc {
        state = state.worst(band([
            (c.saturating_sub(5_000), Thermal::Critical),
            (c.saturating_sub(15_000), Thermal::Serious),
            (c.saturating_sub(25_000), Thermal::Fair),
        ]));
    }
    if let Some(p) = passive_mc {
        state = state.worst(band([
            (p.saturating_add(10_000), Thermal::Critical),
            (p, Thermal::Serious),
            (p.saturating_sub(10_000), Thermal::Fair),
        ]));
    }
    state
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_power_profile(text: &str) -> Option<PowerMode> {
    match text.trim().to_ascii_lowercase().as_str() {
        "low-power" | "power-saver" | "quiet" => Some(PowerMode::Low),
        "balanced" | "balanced-performance" | "performance" => Some(PowerMode::Normal),
        _ => None,
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_mhz_value(text: &str) -> Option<u32> {
    text.lines()
        .map(str::trim)
        .find_map(|s| s.parse::<u32>().ok().filter(|&v| v > 0))
}

#[cfg(any(target_os = "linux", test))]
fn parse_single_gpu_mhz(text: &str) -> Option<u32> {
    let mut rows = text.lines().filter(|s| !s.trim().is_empty());
    let row = rows.next()?;
    rows.next().is_none().then(|| parse_mhz_value(row))?
}

#[cfg(any(target_os = "linux", test))]
fn parse_hz_to_mhz(text: &str) -> Option<u32> {
    u32::try_from(text.trim().parse::<u64>().ok()? / 1_000_000)
        .ok()
        .filter(|&v| v > 0)
}

#[cfg(any(target_os = "linux", test))]
fn resolve_linux_gpu_clock(
    has_nvidia: bool,
    nvidia: impl FnOnce() -> Option<u32>,
    sysfs: impl FnOnce() -> Option<u32>,
) -> Option<u32> {
    if has_nvidia {
        nvidia()
    } else {
        sysfs()
    }
}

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

#[cfg(any(target_os = "macos", test))]
fn parse_macos_pmset_mode(output: &str) -> PowerMode {
    for line in output.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
            if k.eq_ignore_ascii_case("lowpowermode") || k.eq_ignore_ascii_case("powermode") {
                return match v {
                    "1" => PowerMode::Low,
                    "0" => PowerMode::Normal,
                    "2" if k.eq_ignore_ascii_case("powermode") => PowerMode::Normal,
                    _ => PowerMode::Unknown("unrecognized power mode value"),
                };
            }
        }
    }
    PowerMode::Unknown("lowpowermode not reported by pmset")
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;

    pub(super) fn read_machine_state() -> MachineState {
        MachineState {
            power_source: read_power_source(Path::new("/sys/class/power_supply")),
            power_mode: read_power_mode(),
            thermal: read_thermal(Path::new("/sys/class/thermal")),
            gpu_clock_mhz: read_gpu_clock_mhz(Path::new("/sys/class/drm")),
        }
    }

    pub(super) fn read_power_source(root: &Path) -> PowerSource {
        let Some(entries) = dir_entries(root) else {
            return PowerSource::Unknown("power_supply sysfs unavailable");
        };
        let mut summary = SupplySummary::default();
        for entry in entries {
            let d = entry.path();
            if let Some(kind) = read_trimmed(&d.join("type")) {
                summary.observe(
                    &kind,
                    read_trimmed(&d.join("online")).as_deref(),
                    read_trimmed(&d.join("status")).as_deref(),
                    read_trimmed(&d.join("scope")).as_deref(),
                );
            }
        }
        summary.resolve()
    }

    fn read_power_mode() -> PowerMode {
        read_trimmed(Path::new("/sys/firmware/acpi/platform_profile"))
            .and_then(|s| parse_linux_power_profile(&s))
            .or_else(|| {
                Path::new("/run/dbus/system_bus_socket")
                    .exists()
                    .then(|| run_command_bounded("powerprofilesctl", &["get"], COMMAND_TIMEOUT))
                    .flatten()
                    .and_then(|s| parse_linux_power_profile(&s))
            })
            .unwrap_or(PowerMode::Unknown("power profile service unavailable"))
    }

    pub(super) fn read_thermal(root: &Path) -> Thermal {
        let Some(entries) = dir_entries(root) else {
            return Thermal::Unknown("thermal sysfs unavailable");
        };
        let mut worst: Option<Thermal> = None;
        for entry in entries {
            if !entry
                .file_name()
                .to_string_lossy()
                .starts_with("thermal_zone")
            {
                continue;
            }
            let dir = entry.path();
            let Some(temp_mc) = read_trimmed(&dir.join("temp"))
                .and_then(|s| s.parse::<i64>().ok())
                .filter(|v| (1..=250_000).contains(v))
            else {
                continue;
            };
            let (crit, pass) = read_trip_points(&dir);
            let st = classify_thermal_zone(temp_mc, crit, pass);
            worst = Some(worst.map_or(st, |cur| cur.worst(st)));
        }
        worst.unwrap_or(Thermal::Unknown("no readable thermal zones"))
    }

    fn read_trip_points(zone_dir: &Path) -> (Option<i64>, Option<i64>) {
        let Some(entries) = dir_entries(zone_dir) else {
            return (None, None);
        };
        let (mut crit, mut pass) = (None, None);
        for entry in entries {
            let name = entry.file_name();
            let Some(prefix) = name
                .to_string_lossy()
                .strip_suffix("_temp")
                .filter(|p| p.starts_with("trip_point_"))
                .map(str::to_owned)
            else {
                continue;
            };
            let Some(mc) = read_trimmed(&entry.path())
                .and_then(|s| s.parse::<i64>().ok())
                .filter(|v| (1..=250_000).contains(v))
            else {
                continue;
            };
            match read_trimmed(&zone_dir.join(format!("{prefix}_type"))).as_deref() {
                Some("critical" | "hot") => crit = Some(crit.map_or(mc, |c: i64| c.min(mc))),
                Some("passive") => pass = Some(pass.map_or(mc, |p: i64| p.min(mc))),
                _ => {}
            }
        }
        (crit, pass)
    }

    fn read_gpu_clock_mhz(drm_root: &Path) -> Option<u32> {
        let has_nvidia = Path::new("/dev/nvidiactl").exists()
            || Path::new("/proc/driver/nvidia/version").exists();
        resolve_linux_gpu_clock(
            has_nvidia,
            || {
                run_command_bounded(
                    "nvidia-smi",
                    &["--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
                    COMMAND_TIMEOUT,
                )
                .and_then(|out| parse_single_gpu_mhz(&out))
            },
            || read_sysfs_gpu_clock_mhz(drm_root),
        )
    }

    pub(super) fn read_sysfs_gpu_clock_mhz(drm_root: &Path) -> Option<u32> {
        let mut found = None;
        for entry in dir_entries(drm_root)? {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if !s.starts_with("card") || s.contains('-') {
                continue;
            }
            let dir = entry.path();
            let mut card_mhz = None;
            for rel in ["gt_cur_freq_mhz", "gt/gt0/rps_cur_freq_mhz"] {
                if let Some(mhz) = read_trimmed(&dir.join(rel)).and_then(|t| parse_mhz_value(&t)) {
                    card_mhz = Some(mhz);
                    break;
                }
            }
            if card_mhz.is_none() {
                if let Some(hwmons) = dir_entries(&dir.join("device/hwmon")) {
                    for hw in hwmons {
                        if let Some(mhz) = read_trimmed(&hw.path().join("freq1_input"))
                            .and_then(|t| parse_hz_to_mhz(&t))
                        {
                            card_mhz = Some(mhz);
                            break;
                        }
                    }
                }
            }
            if let Some(mhz) = card_mhz {
                if found.replace(mhz).is_some() {
                    return None;
                }
            }
        }
        found
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::*;

    pub(super) fn read_machine_state() -> MachineState {
        MachineState {
            power_source: run_command_bounded("pmset", &["-g", "batt"], COMMAND_TIMEOUT)
                .map_or(PowerSource::Unknown("pmset unavailable"), |o| {
                    parse_macos_pmset_batt(&o)
                }),
            power_mode: run_command_bounded("pmset", &["-g"], COMMAND_TIMEOUT)
                .map_or(PowerMode::Unknown("pmset unavailable"), |o| {
                    parse_macos_pmset_mode(&o)
                }),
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
    fn power_supply_and_hid_scope_rules() {
        assert_eq!(SupplySummary::default().resolve(), PowerSource::Mains);
        let mut s = SupplySummary::default();
        s.observe("Battery", None, Some("Discharging"), Some("Device"));
        assert_eq!(s.resolve(), PowerSource::Mains);
        s.observe("Battery", None, Some("Discharging"), Some("System"));
        assert_eq!(s.resolve(), PowerSource::Battery);
        s.observe("Mains", Some("1"), None, Some("System"));
        assert_eq!(s.resolve(), PowerSource::Mains);

        let mut unk = SupplySummary::default();
        unk.observe("Battery", None, None, Some("System"));
        assert!(matches!(unk.resolve(), PowerSource::Unknown(_)));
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
        assert_eq!(classify_thermal_zone(97_000, None, None), Thermal::Critical);
    }

    #[test]
    fn gpu_clock_prefers_discrete_nvidia_over_igpu_sysfs() {
        assert_eq!(
            resolve_linux_gpu_clock(true, || Some(2520), || Some(300)),
            Some(2520)
        );
        assert_eq!(
            resolve_linux_gpu_clock(false, || Some(2520), || Some(1350)),
            Some(1350)
        );
        assert_eq!(resolve_linux_gpu_clock(true, || None, || Some(1350)), None);
    }

    #[test]
    fn parsers_handle_linux_and_macos_formats() {
        assert_eq!(parse_single_gpu_mhz("2640\n"), Some(2640));
        assert_eq!(parse_single_gpu_mhz("210\n2640\n"), None);
        assert_eq!(
            parse_linux_power_profile("power-saver"),
            Some(PowerMode::Low)
        );
        assert_eq!(
            parse_linux_power_profile("performance"),
            Some(PowerMode::Normal)
        );
        assert_eq!(parse_mhz_value("1710\n1695\n"), Some(1710));
        assert_eq!(parse_hz_to_mhz("2100000000\n"), Some(2100));
        assert_eq!(
            parse_macos_pmset_batt("Now drawing from 'AC Power'"),
            PowerSource::Mains
        );
        assert_eq!(
            parse_macos_pmset_batt("Now drawing from 'Battery Power'"),
            PowerSource::Battery
        );
        assert_eq!(parse_macos_pmset_mode(" lowpowermode 1\n"), PowerMode::Low);
        assert_eq!(parse_macos_pmset_mode(" powermode 2\n"), PowerMode::Normal);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn run_command_bounded_handles_timeout_and_large_output() {
        assert_eq!(
            run_command_bounded("sh", &["-c", "echo ok"], Duration::from_millis(500)).as_deref(),
            Some("ok\n")
        );
        let started = Instant::now();
        assert_eq!(
            run_command_bounded(
                "sh",
                &["-c", "(sleep 5) & echo hi"],
                Duration::from_millis(120)
            ),
            None
        );
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(
            run_command_bounded(
                "sh",
                &["-c", "yes 0123456789abcdef | head -n 8000"],
                Duration::from_millis(500),
            ),
            None
        );
    }

    #[test]
    fn machine_state_probe_and_sysfs_readers_work() {
        assert!(!machine_state().power_source.to_string().is_empty());
        #[cfg(target_os = "linux")]
        {
            let dir = std::env::temp_dir()
                .join(format!("ferrotensor-machine-test-{}", std::process::id()));
            let ac = dir.join("AC0");
            std::fs::create_dir_all(&ac).expect("ac dir");
            std::fs::write(ac.join("type"), "Mains\n").expect("type");
            std::fs::write(ac.join("online"), "1\n").expect("online");
            assert_eq!(linux::read_power_source(&dir), PowerSource::Mains);

            let card = dir.join("card0");
            std::fs::create_dir_all(&card).expect("card dir");
            std::fs::write(card.join("gt_cur_freq_mhz"), "1350\n").expect("freq");
            assert_eq!(linux::read_sysfs_gpu_clock_mhz(&dir), Some(1350));

            let card1 = dir.join("card1");
            std::fs::create_dir_all(&card1).expect("card1 dir");
            std::fs::write(card1.join("gt_cur_freq_mhz"), "2100\n").expect("freq1");
            assert_eq!(linux::read_sysfs_gpu_clock_mhz(&dir), None);

            let zone = dir.join("thermal_zone0");
            std::fs::create_dir_all(&zone).expect("zone dir");
            std::fs::write(zone.join("temp"), "62000\n").expect("temp");
            std::fs::write(zone.join("trip_point_0_type"), "critical\n").expect("trip type");
            std::fs::write(zone.join("trip_point_0_temp"), "100000\n").expect("trip temp");
            assert_eq!(linux::read_thermal(&dir), Thermal::Nominal);

            std::fs::remove_dir_all(&dir).expect("clean up");
        }
    }
}
