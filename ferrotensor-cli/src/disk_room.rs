//! Whether the disks have room for what `ferrotensor finetune` is about to
//! write, asked before the download and before training: a disk that runs full
//! at the merge costs the whole run.
//!
//! The standard library cannot tell the free space of a disk, so it is read
//! from `df -Pk`, whose output POSIX fixes for Linux and macOS alike.

use crate::{unmet, Result, MIB};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Something the run writes.
pub(crate) struct Need {
    /// What it is, for the message.
    pub(crate) what: &'static str,
    /// Where it goes; the folder need not exist yet.
    pub(crate) dir: PathBuf,
    /// About how many bytes it takes.
    pub(crate) bytes: u64,
}

/// The disk a folder is on.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Disk {
    mounted_on: String,
    free: u64,
}

/// Checks that the disk of every need has room for all needs on it. Where the
/// free space cannot be read (there is no `df` on Windows) one line says so and
/// the run goes on.
///
/// # Errors
///
/// Exit code 2 when a disk is too full; the message has what is needed, what is
/// free, and what to do.
pub(crate) fn check(needs: &[Need], existing_merged: Option<&Path>) -> Result<()> {
    let mut disks: Vec<(Disk, Vec<&Need>)> = Vec::new();
    for need in needs.iter().filter(|need| need.bytes > 0) {
        let disk = match disk_of(&need.dir) {
            Ok(disk) => disk,
            Err(why) => {
                eprintln!(
                    "  the free space for {} was not checked: {why}",
                    need.dir.display()
                );
                continue;
            }
        };
        match disks
            .iter_mut()
            .find(|(known, _)| known.mounted_on == disk.mounted_on)
        {
            Some((_, on_it)) => on_it.push(need),
            None => disks.push((disk, vec![need])),
        }
    }
    for (disk, needs) in &disks {
        let all: u64 = needs
            .iter()
            .fold(0u64, |acc, need| acc.saturating_add(need.bytes));
        if all > disk.free {
            let parts: Vec<String> = needs
                .iter()
                .map(|need| {
                    let mib = need.bytes.div_ceil(MIB);
                    format!("{mib} MiB for {} in {}", need.what, need.dir.display())
                })
                .collect();
            let second_run = existing_merged
                .filter(|old| {
                    needs
                        .iter()
                        .any(|need| old.parent() == Some(need.dir.as_path()))
                })
                .map_or_else(String::new, |old| {
                    format!(
                        "a second run into the same --out needs room for both merged models, so \
                         delete {} first, or ",
                        old.display()
                    )
                });
            return Err(unmet(format!(
                "the disk mounted on {} has {} MiB free, and this run needs about {} MiB there: {}; \
                 {second_run}free some space, or choose a folder on a larger disk (--out for the \
                 results, HF_HOME for downloads), or leave the merged model out with --no-merge",
                disk.mounted_on,
                disk.free / MIB,
                all.div_ceil(MIB),
                parts.join(", ")
            )));
        }
    }
    Ok(())
}

/// The disk of `dir`, or of the nearest folder above it that exists.
fn disk_of(dir: &Path) -> std::result::Result<Disk, String> {
    let absolute = std::path::absolute(dir).map_err(|e| e.to_string())?;
    let existing = absolute
        .ancestors()
        .find(|path| path.exists())
        .ok_or("no folder of its path exists")?;
    let out = Command::new("df")
        .arg("-Pk")
        .arg(existing)
        .env("LC_ALL", "C")
        .output()
        .map_err(|e| format!("cannot run df: {e}"))?;
    if !out.status.success() {
        return Err(format!("df ended with {}", out.status));
    }
    parse_df(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| "df printed no free space".into())
}

/// Reads the one disk of `df -Pk FOLDER`: device, 1024-byte blocks, used,
/// available, used share, mount point. Device and mount point can hold spaces,
/// so the numbers are found by the share, the first `NN%` after three numbers.
fn parse_df(output: &str) -> Option<Disk> {
    let line = output.lines().nth(1)?;
    let words: Vec<&str> = line.split_whitespace().collect();
    let number = |at: usize| words.get(at)?.parse::<u64>().ok();
    let share = (4..words.len()).find(|&at| {
        words[at].ends_with('%') && (at - 3..at).all(|before| number(before).is_some())
    })?;
    Some(Disk {
        mounted_on: words[share + 1..].join(" "),
        free: number(share - 1)?.saturating_mul(1024),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_posix_form_of_df_is_read() {
        let disk = |mounted_on: &str, kib: u64| {
            Some(Disk {
                mounted_on: mounted_on.to_string(),
                free: kib * 1024,
            })
        };
        assert_eq!(
            parse_df(
                "Filesystem     1024-blocks      Used Available Capacity Mounted on\n\
                 /dev/nvme1n1     308521792 245398948  59960732      81% /data\n"
            ),
            disk("/data", 59_960_732)
        );
        assert_eq!(
            parse_df(
                "Filesystem   1024-blocks      Used Available Capacity  Mounted on\n\
                 /dev/disk3s5   482797652 301243520 152847360    67%    /System/Volumes/Data\n"
            ),
            disk("/System/Volumes/Data", 152_847_360)
        );
        assert_eq!(
            parse_df("x\n//u@host/a b 100 40 60 40% /Volumes/My Disk 5%\n"),
            disk("/Volumes/My Disk 5%", 60)
        );
        assert_eq!(parse_df("Filesystem\n"), None);
        assert_eq!(parse_df("x\nproc - - - - /proc\n"), None);
        assert_eq!(
            parse_df(&format!("x\n/dev/big 1 0 {} 0% /big\n", u64::MAX)),
            Some(Disk {
                mounted_on: "/big".to_string(),
                free: u64::MAX,
            })
        );
    }
}
