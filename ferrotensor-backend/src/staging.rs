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

/// Staging buffers of one context, at most.
const BUFFERS: usize = 8;

/// The pool of one context. Its buffers all have the size of the largest upload so far.
#[derive(Debug, Default)]
pub(crate) struct Staging {
    buffers: Vec<Buffer>,
    /// Bytes of every buffer: the size of the largest upload so far.
    size: u64,
    next: usize,
}

#[derive(Debug)]
struct Buffer {
    buffer: wgpu::Buffer,
    phase: Phase,
}

#[derive(Debug)]
enum Phase {
    /// Mapped for writing.
    Mapped,
    /// Unmapped, with a copy recorded that may not have been submitted yet.
    Recorded,
    /// A write mapping was asked for after the copy was submitted; the state
    /// is 0 until wgpu reports it, then `MAPPED` or `FAILED`.
    Requested(Arc<AtomicU8>),
}

const MAPPED: u8 = 1;
const FAILED: u8 = 2;

impl Staging {
    /// The index of a buffer that is mapped for writing, creating one while
    /// the pool is below its limit and otherwise waiting for the oldest copy.
    fn acquire(&mut self, ctx: &WgpuContext, bytes: u64) -> Result<usize, String> {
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
            });
            return Ok(self.buffers.len() - 1);
        }
        if self
            .buffers
            .iter()
            .any(|b| matches!(b.phase, Phase::Recorded))
        {
            // A mapping may only be asked for once the commands that use the
            // buffer are submitted.
            ctx.flush();
            for b in &mut self.buffers {
                if matches!(b.phase, Phase::Recorded) {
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
        }
        let i = self.next % self.buffers.len();
        if let Phase::Requested(state) = &self.buffers[i].phase {
            let state = state.clone();
            ctx.poll_until_done(|| state.load(Ordering::Acquire) != 0)
                .map_err(|e| format!("waiting for a staging buffer: {e}"))?;
            if state.load(Ordering::Acquire) == FAILED {
                return Err("mapping a staging buffer failed".to_string());
            }
            self.buffers[i].phase = Phase::Mapped;
        }
        self.next = i + 1;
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
        let staged = &mut staging.buffers[i];
        {
            let mut view = staged
                .buffer
                .slice(..size)
                .get_mapped_range_mut()
                .map_err(|e| format!("writing a staging buffer: {e}"))?;
            view.copy_from_slice(bytes);
        }
        staged.buffer.unmap();
        staged.phase = Phase::Recorded;
        self.record(|encoder| {
            encoder.copy_buffer_to_buffer(&staged.buffer, 0, target, offset, size);
        });
        self.count_upload(size);
        Ok(())
    }
}
