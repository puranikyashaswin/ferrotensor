//! Reads that skip the page cache.
//!
//! An expert that misses its slot is read once and then lives in GPU memory,
//! so a cached copy only takes memory the model needs. macOS offers
//! `fcntl(F_NOCACHE)` for this; the read must also go to a page-aligned
//! buffer with a length that is a multiple of 16 KiB, or the kernel serves
//! it through the cache anyway (measured in notes/project-ferro/IO-REPLAY.md).

use std::fs::File;

/// Alignment of a staging buffer and the unit of a read length: the page size
/// of an Apple SSD (16 KiB).
pub const STAGING_ALIGN: usize = 16 * 1024;

/// Asks the system not to cache what is read from `file`. Returns whether
/// the request was made: only macOS has it.
///
/// # Errors
/// The error of `fcntl`.
#[cfg(target_os = "macos")]
pub fn disable_cache(file: &File) -> std::io::Result<bool> {
    use std::os::fd::AsRawFd;
    /// `F_NOCACHE` of `<fcntl.h>` on macOS.
    const F_NOCACHE: i32 = 48;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    // SAFETY: `fcntl` with F_NOCACHE takes an int argument and only sets a
    // flag on the open file description behind a descriptor that `file`
    // keeps open for the whole call; it touches no memory of ours.
    #[expect(unsafe_code, reason = "fcntl has no safe wrapper in std")]
    let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
    if rc == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(true)
}

/// Does nothing: only macOS has `F_NOCACHE`.
///
/// # Errors
/// Never.
#[cfg(not(target_os = "macos"))]
pub fn disable_cache(_file: &File) -> std::io::Result<bool> {
    Ok(false)
}

/// A buffer whose usable part starts on a [`STAGING_ALIGN`] boundary and is
/// a multiple of it long, with room for one entry of `entry` bytes.
#[derive(Debug)]
pub struct StagingBuf {
    raw: Vec<u8>,
    start: usize,
    len: usize,
    entry: usize,
}

impl StagingBuf {
    /// A buffer for entries of `entry` bytes.
    #[must_use]
    pub fn new(entry: usize) -> Self {
        let len = entry.next_multiple_of(STAGING_ALIGN);
        let raw = vec![0u8; len + STAGING_ALIGN];
        let start = raw.as_ptr().align_offset(STAGING_ALIGN);
        Self {
            raw,
            start,
            len,
            entry,
        }
    }

    /// Bytes of an entry.
    #[must_use]
    pub fn entry_bytes(&self) -> usize {
        self.entry
    }

    /// The whole aligned region, which a read fills.
    pub fn region_mut(&mut self) -> &mut [u8] {
        let (start, len) = (self.start, self.len);
        &mut self.raw[start..start + len]
    }

    /// The entry: the first `entry_bytes` of the region.
    #[must_use]
    pub fn entry(&self) -> &[u8] {
        &self.raw[self.start..self.start + self.entry]
    }

    /// The entry, to write into.
    pub fn entry_mut(&mut self) -> &mut [u8] {
        let (start, entry) = (self.start, self.entry);
        &mut self.raw[start..start + entry]
    }
}

#[cfg(test)]
mod tests {
    use super::{StagingBuf, STAGING_ALIGN};

    #[test]
    fn a_staging_buffer_is_aligned_and_rounded() {
        for entry in [1, 4608, STAGING_ALIGN, STAGING_ALIGN + 1, 1_769_472] {
            let mut b = StagingBuf::new(entry);
            assert_eq!(b.entry().len(), entry);
            let region = b.region_mut();
            assert_eq!(region.len() % STAGING_ALIGN, 0);
            assert!(region.len() >= entry);
            assert_eq!(region.as_ptr() as usize % STAGING_ALIGN, 0);
        }
    }
}
