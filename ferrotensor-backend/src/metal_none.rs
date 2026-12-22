//! Stands in for the Metal buffers on other systems: nothing here has a value.

use crate::pin::{PinOptions, PinnedBytes};
use std::sync::Arc;
use wgpu::{Buffer, BufferUsages, Device, Queue};

#[derive(Debug)]
pub(crate) enum HostMemory {}

impl HostMemory {
    pub(crate) fn buffer(
        _: &Device,
        _: &str,
        _: u64,
        _: BufferUsages,
    ) -> Option<(Buffer, Arc<Self>)> {
        None
    }

    pub(crate) fn is_taken(&self, _: usize, _: usize) -> bool {
        match *self {}
    }

    pub(crate) fn range(self: &Arc<Self>, _: usize, _: usize) -> Option<HostRange> {
        match **self {}
    }
}

#[derive(Debug)]
pub(crate) enum HostRange {}

impl HostRange {
    pub(crate) fn len(&self) -> usize {
        match *self {}
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        match *self {}
    }
}

#[derive(Debug)]
pub(crate) enum Pins {}

impl Pins {
    pub(crate) fn new(_: &Device, _: &Queue, _: PinOptions) -> Option<Self> {
        None
    }

    pub(crate) fn zeroed(&self, _: &str, _: u64, _: BufferUsages) -> Option<Buffer> {
        match *self {}
    }

    pub(crate) fn filled(&self, _: &str, _: &[u8], _: BufferUsages) -> Option<Buffer> {
        match *self {}
    }

    pub(crate) fn adopt(&self, _: &Buffer, _: &HostMemory) {
        match *self {}
    }

    pub(crate) fn forget(&self, _: &Buffer) {
        match *self {}
    }

    pub(crate) fn begin(&self) {
        match *self {}
    }

    pub(crate) fn finish(&self) {
        match *self {}
    }

    pub(crate) fn bytes(&self) -> PinnedBytes {
        match *self {}
    }
}
