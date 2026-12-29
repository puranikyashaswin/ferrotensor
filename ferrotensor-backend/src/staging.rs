//! Mapped staging buffers that are reused for uploads of one size or less.
//!
//! `queue.write_buffer` allocates a fresh staging buffer for every call, and
//! the copy into its zero-filled pages ran at 4.6 to 8.6 GB/s on an M2, against
//! 55 GB/s for a copy into pages that are already in use. Here a buffer is
//! written, copied to its target by a command in the recorded stream, and
//! mapped again once the GPU has finished that copy, so its pages stay warm.

use crate::context::WgpuContext;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// Staging buffers of one context, at most. The pool makes one only when none
/// is free, so it grows to the uploads between two submissions that the GPU has
/// finished. A resident decode of the 35B model uploads 18 experts at the start
/// of a token; with 8 buffers the ninth waited for a copy on a GPU that had
/// nothing else to do.
const BUFFERS: usize = 32;

/// Uploads that can be recorded ahead of held work, at most.
pub const MAX_UPLOADS_AHEAD: usize = BUFFERS;

/// The pool of one context. Its buffers all have the size of the largest upload so far.
#[derive(Debug, Default)]
pub(crate) struct Staging {
    buffers: Vec<Buffer>,
    /// Bytes of every buffer: the size of the largest upload so far.
    size: u64,
    /// Uploads so far.
    count: u64,
}

#[derive(Debug)]
struct Buffer {
    buffer: wgpu::Buffer,
    phase: Phase,
    /// The number of the upload that used it last.
    used: u64,
}

impl Buffer {
    /// Whether the buffer can be written now.
    fn is_mapped(&self) -> bool {
        match &self.phase {
            Phase::Mapped => true,
            Phase::Recorded(_) => false,
            Phase::Requested(state) => state.load(Ordering::Acquire) == MAPPED,
        }
    }
}

#[derive(Debug)]
enum Phase {
    /// Mapped for writing.
    Mapped,
    /// Unmapped, with a copy recorded that may not have been submitted yet.
    /// The number is the count of submissions before the copy was recorded:
    /// once the context has submitted more than that, the copy is on the
    /// queue.
    Recorded(u64),
    /// A write mapping was asked for after the copy was submitted; the state
    /// is 0 until wgpu reports it, then `MAPPED` or `FAILED`.
    Requested(Arc<AtomicU8>),
}

const MAPPED: u8 = 1;
const FAILED: u8 = 2;

impl Staging {
    /// Asks for a write mapping of every recorded buffer whose copy was
    /// submitted: those recorded before submission number `count`, or all of
    /// them without one.
    fn request_maps(&mut self, submitted: Option<u64>) {
        for b in &mut self.buffers {
            let Phase::Recorded(epoch) = b.phase else {
                continue;
            };
            if submitted.is_some_and(|count| count <= epoch) {
                continue;
            }
            let state = Arc::new(AtomicU8::new(0));
            let flag = state.clone();
            b.buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |result| {
                    flag.store(
                        if result.is_ok() { MAPPED } else { FAILED },
                        Ordering::Release,
                    );
                });
            b.phase = Phase::Requested(state);
        }
    }

    /// The index of a buffer that is mapped for writing: one that is free, or
    /// a new one while the pool is below its limit, or the one with the oldest
    /// copy after a wait.
    fn acquire(&mut self, ctx: &WgpuContext, bytes: u64) -> Result<usize, String> {
        // Buffers whose copy a submission has carried since are mapped again
        // without a submission of ours. A submission for every upload (one
        // per expert read) was most of the submits of a token.
        self.request_maps(Some(ctx.submit_count()));
        let mut free = self.buffers.iter().position(Buffer::is_mapped);
        if free.is_none()
            && self
                .buffers
                .iter()
                .any(|b| matches!(b.phase, Phase::Requested(_)))
        {
            // wgpu reports the mappings of finished copies only in a poll.
            ctx.poll().map_err(|e| e.to_string())?;
            free = self.buffers.iter().position(Buffer::is_mapped);
        }
        if let Some(i) = free {
            self.buffers[i].phase = Phase::Mapped;
            return Ok(i);
        }
        if self.buffers.len() < BUFFERS {
            if self.buffers.is_empty() {
                self.size = bytes;
            }
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("upload staging"),
                size: self.size,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            });
            self.buffers.push(Buffer {
                buffer,
                phase: Phase::Mapped,
                used: 0,
            });
            return Ok(self.buffers.len() - 1);
        }
        let i = (0..self.buffers.len())
            .min_by_key(|&i| self.buffers[i].used)
            .ok_or_else(|| "the staging pool has no buffer".to_string())?;
        if matches!(self.buffers[i].phase, Phase::Recorded(_)) {
            // The copy of the oldest buffer is still in the pending commands:
            // a mapping may only be asked for once the commands that use the
            // buffer are submitted.
            if ctx.is_held() {
                return Err(format!("more than {BUFFERS} uploads ahead of held work"));
            }
            ctx.flush();
            self.request_maps(Some(ctx.submit_count()));
        }
        if let Phase::Requested(state) = &self.buffers[i].phase {
            let state = state.clone();
            ctx.poll_until_done(|| state.load(Ordering::Acquire) != 0)
                .map_err(|e| format!("waiting for a staging buffer: {e}"))?;
            if state.load(Ordering::Acquire) == FAILED {
                return Err("mapping a staging buffer failed".to_string());
            }
            self.buffers[i].phase = Phase::Mapped;
        }
        Ok(i)
    }
}

impl WgpuContext {
    /// Copies `bytes` into `target` at `offset` through a reused staging
    /// buffer. The copy joins the recorded commands: those recorded before it
    /// see the old contents, those after it see the new.
    ///
    /// An upload larger than the pool's buffers starts the pool again at that size.
    ///
    /// # Errors
    /// Returns an error when a staging buffer cannot be mapped or written.
    pub(crate) fn upload_staged(
        &self,
        target: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        if self.is_held() {
            // The held work may be in more need of the bytes than it knows: a
            // caller has to say that they come before all of it.
            return Err("an upload into held work must go ahead of it".to_string());
        }
        self.stage(bytes, |staged, size| {
            let mut submits = 0;
            self.record(|encoder| {
                encoder.copy_buffer_to_buffer(staged, 0, target, offset, size);
                submits = self.submit_count();
            });
            Ok(submits)
        })
    }

    /// Copies `bytes` to each of the `targets`, a buffer and an offset, through
    /// one reused staging buffer: after the submitted work and before the held
    /// work, see [`hold`](Self::hold).
    ///
    /// # Errors
    /// As [`upload_staged`](Self::upload_staged), and when no work is held.
    pub(crate) fn upload_ahead(
        &self,
        targets: &[(&wgpu::Buffer, u64)],
        bytes: &[u8],
    ) -> Result<(), String> {
        self.stage(bytes, |staged, size| {
            let mut submits = 0;
            self.record_ahead(|encoder| {
                for &(target, offset) in targets {
                    encoder.copy_buffer_to_buffer(staged, 0, target, offset, size);
                }
                submits = self.submit_count();
            })?;
            Ok(submits)
        })
    }

    /// Writes `bytes` into a free staging buffer and has `copy` record what
    /// becomes of them. It returns the submissions counted while it recorded:
    /// under that lock no other thread submits, so the next one carries the
    /// copy.
    fn stage(
        &self,
        bytes: &[u8],
        copy: impl FnOnce(&wgpu::Buffer, u64) -> Result<u64, String>,
    ) -> Result<(), String> {
        let size = bytes.len() as u64;
        let mut staging = self
            .staging
            .lock()
            .map_err(|_| "the staging pool is poisoned".to_string())?;
        if staging.size < size {
            // A larger upload: start the pool again at that size. Recorded
            // copies keep the dropped buffers alive until the GPU has run them.
            *staging = Staging::default();
        }
        let i = staging.acquire(self, size)?;
        staging.count += 1;
        let used = staging.count;
        let staged = &mut staging.buffers[i];
        staged.used = used;
        {
            let mut view = staged
                .buffer
                .slice(..size)
                .get_mapped_range_mut()
                .map_err(|e| format!("writing a staging buffer: {e}"))?;
            view.copy_from_slice(bytes);
        }
        staged.buffer.unmap();
        // For a copy that fails and records nothing.
        staged.phase = Phase::Recorded(self.submit_count());
        staged.phase = Phase::Recorded(copy(&staged.buffer, size)?);
        self.count_upload(size);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::UnifiedTensor;

    const REGIONS: usize = 24;
    const LEN: usize = 1024;

    /// The contents of upload number `n`, different for every upload.
    fn contents(n: usize) -> Vec<f32> {
        (0..LEN).map(|i| (n * LEN + i) as f32).collect()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn held_work_waits_and_sees_the_uploads_ahead_of_it() {
        let ctx = pollster::block_on(WgpuContext::new());
        let old = [contents(1), contents(1)].concat();
        let target = UnifiedTensor::new(&ctx, &old, &[2, LEN]);
        let copy_to = |to: &UnifiedTensor| {
            ctx.record(|encoder| {
                let (from, size) = (target.buffer(), target.size_in_bytes());
                encoder.copy_buffer_to_buffer(from, 0, to.buffer(), 0, size);
            });
        };
        let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&ctx));
        let bytes = contents(2);
        let bytes: &[u8] = bytemuck::cast_slice(&bytes);
        let targets = [0, (LEN * 4) as u64].map(|at| (target.buffer(), at));
        assert!(ctx.upload_ahead(&targets, bytes).is_err(), "nothing held");

        let (before, after) = (
            UnifiedTensor::zeros(&ctx, &[2, LEN]),
            UnifiedTensor::zeros(&ctx, &[2, LEN]),
        );
        copy_to(&before);
        let held = ctx.hold().unwrap();
        let submits = ctx.submit_count();
        copy_to(&after);
        ctx.flush();
        assert_eq!(ctx.submit_count(), submits, "the work is held");
        assert!(ctx.hold().is_err(), "a hold in a hold");
        assert!(ctx.upload_staged(target.buffer(), 0, bytes).is_err());
        assert!(read(&after).is_err(), "a readback of held work");
        ctx.upload_ahead(&targets, bytes).unwrap();
        drop(held);

        let new = [contents(2), contents(2)].concat();
        assert_eq!(read(&after).unwrap(), new);
        assert_eq!(read(&before).unwrap(), old);
        assert_eq!(read(&target).unwrap(), new);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn uploads_past_the_pool_arrive_whole_and_in_order() {
        let ctx = pollster::block_on(WgpuContext::new());
        let target = UnifiedTensor::zeros(&ctx, &[REGIONS, LEN]);
        let region_bytes = (LEN * 4) as u64;
        let mut want = vec![0.0f32; REGIONS * LEN];
        let mut n = 1;
        // Bursts below the limit, at it and far above it, without a
        // submission of ours between the uploads of a burst. Regions repeat
        // within a burst, so the last upload has to win.
        for burst in [5, BUFFERS, BUFFERS + 1, 3 * BUFFERS + 7, 18, 18] {
            let submits = ctx.submit_count();
            for _ in 0..burst {
                let (region, data) = (n * 7 % REGIONS, contents(n));
                ctx.upload_staged(
                    target.buffer(),
                    region as u64 * region_bytes,
                    bytemuck::cast_slice(&data),
                )
                .unwrap();
                want[region * LEN..(region + 1) * LEN].copy_from_slice(&data);
                n += 1;
            }
            if burst <= BUFFERS {
                assert_eq!(ctx.submit_count(), submits, "burst of {burst}");
            }
            assert!(ctx.staging.lock().unwrap().buffers.len() <= BUFFERS);
            let got = pollster::block_on(target.to_vec(&ctx)).unwrap();
            assert!(got == want, "contents after a burst of {burst}");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_upload_larger_than_the_pool_starts_it_again() {
        let ctx = pollster::block_on(WgpuContext::new());
        let target = UnifiedTensor::zeros(&ctx, &[2, LEN]);
        let (small, large) = (contents(1), contents(2));
        ctx.upload_staged(target.buffer(), 0, bytemuck::cast_slice(&small[..16]))
            .unwrap();
        ctx.upload_staged(
            target.buffer(),
            (LEN * 4) as u64,
            bytemuck::cast_slice(&large),
        )
        .unwrap();
        let got = pollster::block_on(target.to_vec(&ctx)).unwrap();
        assert_eq!(got[..16], small[..16]);
        assert_eq!(got[LEN..], large);
    }
}
