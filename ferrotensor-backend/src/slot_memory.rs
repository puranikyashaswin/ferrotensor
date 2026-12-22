//! GPU memory that a thread of the host fills directly, and the record of which
//! expert slots the GPU may still use.

use crate::metal::{HostMemory, HostRange};
use crate::MemoryTracker;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A part of a GPU buffer as host memory, to read a file straight into it.
///
/// Only a GPU that shares its memory with the host has it (Apple's), for
/// tensors made with
/// [`UnifiedTensor::empty_shared`](crate::UnifiedTensor::empty_shared), such as
/// the slots of [`ExpertSlots`](crate::ExpertSlots). It keeps the memory alive
/// by itself, so the tensor may be dropped while a read runs, and it can be
/// sent to another thread. Dropping it says that the bytes are complete.
///
/// # Invariant
///
/// While a `SlotMemory` lives, its bytes belong to it alone: no work of the GPU
/// that is recorded, submitted or running reads or writes them, and no second
/// `SlotMemory` overlaps it. So a slot is written only while no table that the
/// GPU can still read names it.
///
/// For the slots of [`ExpertSlots`](crate::ExpertSlots) the backend holds both
/// sides of it:
/// - [`ExpertSlots::slot_memory`](crate::ExpertSlots::slot_memory) gives out no
///   slot that recorded or unfinished work names, be it in a call or in the
///   [`ResidentTable`](crate::ResidentTable) of a layer;
/// - every call that would record such work for a slot that is given out
///   returns an error and records nothing for it, until the `SlotMemory` is
///   dropped. While a [`WgpuContext::hold`](crate::WgpuContext::hold) lives,
///   an expert product may name it: the hold then ends only after the drop, so
///   the product is still not submitted before.
///
/// So a store takes the expert that leaves out of its table, takes the memory
/// of the slot, and names the new expert in the table of a pass only after
/// the drop. It covers work recorded through the engine and the context, not
/// commands that a caller encodes and submits by itself.
///
/// For a part of a plain tensor
/// ([`UnifiedTensor::slot_memory`](crate::UnifiedTensor::slot_memory)) only the
/// host side is held, and the caller must keep the GPU away. If it does not,
/// what the GPU reads there has no defined value.
#[derive(Debug)]
pub struct SlotMemory(HostRange);

impl SlotMemory {
    pub(crate) fn new(range: HostRange) -> Self {
        Self(range)
    }

    /// Bytes of the part.
    #[expect(
        clippy::len_without_is_empty,
        reason = "a part of no bytes is never given out"
    )]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The bytes, with what the buffer holds now. Commands submitted after the
    /// last write see all of it.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.0.as_mut_slice()
    }
}

/// Bytes that a [`SlotMemory`] has, seen from the work that waits for them.
#[derive(Debug)]
pub(crate) struct Lent {
    memory: Arc<HostMemory>,
    start: usize,
    len: usize,
}

impl Lent {
    pub(crate) fn new(memory: Arc<HostMemory>, start: usize, len: usize) -> Self {
        Self { memory, start, len }
    }

    /// Whether the [`SlotMemory`] is still alive.
    pub(crate) fn is_alive(&self) -> bool {
        self.memory.is_taken(self.start, self.len)
    }
}

/// What the GPU may still do with one slot.
#[derive(Clone, Copy, Debug, Default)]
struct Use {
    /// Calls that are recording work with the slot now.
    recording: usize,
    /// The last submission with such work.
    last: u64,
}

/// Which slots of a buffer the GPU may still use.
pub(crate) struct SlotUses {
    slots: Mutex<Vec<Use>>,
    tracker: Arc<MemoryTracker>,
    device: Arc<wgpu::Device>,
}

impl SlotUses {
    pub(crate) fn new(
        slots: usize,
        tracker: Arc<MemoryTracker>,
        device: Arc<wgpu::Device>,
    ) -> Self {
        Self {
            slots: Mutex::new(vec![Use::default(); slots]),
            tracker,
            device,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Use>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether all work that names `slot` has finished.
    pub(crate) fn is_free(&self, slot: usize) -> bool {
        let Some(now) = self.lock().get(slot).copied() else {
            return false;
        };
        if now.recording > 0 {
            return false;
        }
        if now.last > self.tracker.completed_serial() {
            // Finished work is only known after a poll.
            if let Err(e) = self.device.poll(wgpu::PollType::Poll) {
                log::warn!("non-blocking device poll failed: {e}");
            }
        }
        now.last <= self.tracker.completed_serial()
    }

    /// Marks `slots` as used by the work that is recorded until the guard
    /// drops. Numbers that are no slot are left out.
    pub(crate) fn record(&self, slots: Vec<u32>) -> SlotsInUse<'_> {
        let mut uses = self.lock();
        for &slot in &slots {
            if let Some(slot) = uses.get_mut(slot as usize) {
                slot.recording += 1;
            }
        }
        drop(uses);
        SlotsInUse { uses: self, slots }
    }
}

/// The slots that a call records work for, until it is dropped.
#[must_use = "the slots are free again when the guard is dropped"]
pub(crate) struct SlotsInUse<'a> {
    uses: &'a SlotUses,
    slots: Vec<u32>,
}

impl SlotsInUse<'_> {
    pub(crate) fn slots(&self) -> &[u32] {
        &self.slots
    }
}

impl Drop for SlotsInUse<'_> {
    fn drop(&mut self) {
        // A call may submit in between, so its last work is in this one or
        // in one before.
        let last = self.uses.tracker.recording_serial();
        let mut uses = self.uses.lock();
        for &slot in &self.slots {
            if let Some(slot) = uses.get_mut(slot as usize) {
                slot.recording -= 1;
                slot.last = slot.last.max(last);
            }
        }
    }
}
