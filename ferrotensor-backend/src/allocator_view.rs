//! The GPU memory allocator's own view of a device, and the memory hint the
//! device is created with.
//!
//! On Vulkan and DX12 wgpu places buffers in larger blocks of device memory.
//! A block counts against the GPU in full while buffers fill only part of it,
//! and the engine's buffer accounting ([`crate::memory`]) cannot see the rest.
//! [`WgpuContext::allocator_view`] reads the blocks and what is in them. Metal
//! makes every buffer by itself, takes no hint and has no report.

use crate::WgpuContext;
use std::collections::BTreeMap;

/// Environment variable read when a context is created, for the size of the
/// allocator's blocks: `memory-usage` (the default: 8 to 64 MiB),
/// `performance` (128 to 256 MiB), or `MIN-MAX` in MiB (the first block and
/// the largest one). wgpu keeps a size within 4 to 256 MiB, and halves it for
/// memory the host can see.
pub const MEMORY_HINT_ENV: &str = "FERROTENSOR_MEMORY_HINT";

/// Most blocks [`AllocatorView::largest_blocks`] lists.
pub const LISTED_BLOCKS: usize = 8;

/// Most labels [`AllocatorView::labels`] lists.
pub const LISTED_LABELS: usize = 8;

const MIB: u64 = 1 << 20;

/// The memory hint for a [`MEMORY_HINT_ENV`] value; unset, empty or invalid
/// keeps the default.
///
/// The default is small blocks, since the unfilled end of a large block stays
/// reserved for the whole run. On one NVIDIA L4 (Vulkan) small blocks lowered
/// the peak of full-weight training, and in LoRA training of SmolLM2-1.7B the
/// lower pool cap ([`crate::pool::DEFAULT_MAX_POOLED_BYTES`]) paid only with
/// them. The price in the LoRA runs: more blocks made during the steps, with
/// no difference in step time, and up to 0.3 s more before the first step.
fn memory_hint_from_env_value(value: Option<&str>) -> wgpu::MemoryHints {
    let default = wgpu::MemoryHints::MemoryUsage;
    let Some(text) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return default;
    };
    match text {
        "performance" => wgpu::MemoryHints::Performance,
        "memory-usage" => wgpu::MemoryHints::MemoryUsage,
        _ => {
            let range = text.split_once('-').and_then(|(min, max)| {
                let min: u64 = min.trim().parse().ok()?;
                let max: u64 = max.trim().parse().ok()?;
                (min > 0 && min <= max).then(|| min.saturating_mul(MIB)..max.saturating_mul(MIB))
            });
            match range {
                Some(sizes) => wgpu::MemoryHints::Manual {
                    suballocated_device_memory_block_size: sizes,
                },
                None => {
                    log::warn!(
                        "{MEMORY_HINT_ENV}={text}: not performance, memory-usage \
                         or MIN-MAX in MiB; using {default:?}"
                    );
                    default
                }
            }
        }
    }
}

/// The memory hint [`MEMORY_HINT_ENV`] asks for.
pub(crate) fn memory_hint_from_env() -> wgpu::MemoryHints {
    let value = std::env::var(MEMORY_HINT_ENV).ok();
    memory_hint_from_env_value(value.as_deref())
}

/// One block of device memory the allocator holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocatorBlock {
    /// Bytes reserved for the block.
    pub size_bytes: u64,
    /// Bytes of it that buffers occupy.
    pub used_bytes: u64,
    /// Buffers in it.
    pub allocations: usize,
    /// Label of its largest buffer; empty when the block is empty.
    pub largest_label: String,
}

/// The buffers that share one label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocatorLabel {
    /// The buffer label.
    pub label: String,
    /// Bytes they occupy.
    pub bytes: u64,
    /// How many there are.
    pub allocations: usize,
}

/// The allocator's blocks and what is in them at one moment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AllocatorView {
    /// Bytes of device memory reserved in blocks.
    pub reserved_bytes: u64,
    /// Bytes of those blocks that buffers occupy.
    pub used_bytes: u64,
    /// Blocks held.
    pub blocks: usize,
    /// Blocks holding no buffer.
    pub empty_blocks: usize,
    /// Bytes of the blocks holding no buffer.
    pub empty_block_bytes: u64,
    /// Buffers held.
    pub allocations: usize,
    /// The largest blocks, largest first, at most [`LISTED_BLOCKS`].
    pub largest_blocks: Vec<AllocatorBlock>,
    /// The labels holding the most bytes, most first, at most
    /// [`LISTED_LABELS`].
    pub labels: Vec<AllocatorLabel>,
}

impl AllocatorView {
    /// Bytes reserved that no buffer occupies.
    pub fn unused_bytes(&self) -> u64 {
        self.reserved_bytes.saturating_sub(self.used_bytes)
    }

    /// The view of wgpu's allocator report.
    pub fn from_report(report: &wgpu::AllocatorReport) -> Self {
        Self::from_blocks(report.blocks.iter().map(|block| {
            let range = block.allocations.clone();
            let held = report.allocations.iter().skip(range.start);
            let held = held.take(range.len());
            (block.size, held.map(|a| (a.name.as_str(), a.size)))
        }))
    }

    /// The view of blocks given as their size and the label and size of each
    /// buffer in them.
    fn from_blocks<'a, B, A>(blocks: B) -> Self
    where
        B: IntoIterator<Item = (u64, A)>,
        A: IntoIterator<Item = (&'a str, u64)>,
    {
        let mut view = Self::default();
        let mut listed = Vec::new();
        let mut labels: BTreeMap<&str, (u64, usize)> = BTreeMap::new();
        for (size_bytes, held) in blocks {
            let (mut used_bytes, mut allocations) = (0, 0);
            let mut largest: Option<(&str, u64)> = None;
            for (label, bytes) in held {
                used_bytes += bytes;
                allocations += 1;
                if largest.is_none_or(|(_, most)| bytes > most) {
                    largest = Some((label, bytes));
                }
                let total = labels.entry(label).or_default();
                total.0 += bytes;
                total.1 += 1;
            }
            view.reserved_bytes += size_bytes;
            view.used_bytes += used_bytes;
            view.blocks += 1;
            view.allocations += allocations;
            if allocations == 0 {
                view.empty_blocks += 1;
                view.empty_block_bytes += size_bytes;
            }
            listed.push(AllocatorBlock {
                size_bytes,
                used_bytes,
                allocations,
                largest_label: largest.map_or(String::new(), |(label, _)| label.to_owned()),
            });
        }
        listed.sort_by_key(|b| std::cmp::Reverse((b.size_bytes, b.used_bytes)));
        listed.truncate(LISTED_BLOCKS);
        view.largest_blocks = listed;
        view.labels = labels
            .into_iter()
            .map(|(label, (bytes, allocations))| AllocatorLabel {
                label: label.to_owned(),
                bytes,
                allocations,
            })
            .collect();
        view.labels
            .sort_by_key(|label| std::cmp::Reverse(label.bytes));
        view.labels.truncate(LISTED_LABELS);
        view
    }
}

impl WgpuContext {
    /// The device's memory blocks right now, or `None` when the backend has no
    /// allocator report (Metal).
    ///
    /// A buffer dropped while the GPU may still use it is listed until wgpu
    /// destroys it; call [`synchronize`](Self::synchronize) first for a view
    /// with no work in flight.
    pub fn allocator_view(&self) -> Option<AllocatorView> {
        self.device
            .generate_allocator_report()
            .map(|report| AllocatorView::from_report(&report))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_view_adds_up_the_blocks_and_their_buffers() {
        let view = AllocatorView::from_blocks([
            (64, vec![("weight", 40), ("uniform", 8)]),
            (32, vec![]),
            (128, vec![("weight", 100)]),
        ]);
        assert_eq!((view.reserved_bytes, view.used_bytes), (224, 148));
        assert_eq!(view.unused_bytes(), 76);
        assert_eq!((view.blocks, view.allocations), (3, 3));
        assert_eq!((view.empty_blocks, view.empty_block_bytes), (1, 32));
        let block = |size_bytes, used_bytes, allocations, label: &str| AllocatorBlock {
            size_bytes,
            used_bytes,
            allocations,
            largest_label: label.to_owned(),
        };
        assert_eq!(
            view.largest_blocks,
            [
                block(128, 100, 1, "weight"),
                block(64, 48, 2, "weight"),
                block(32, 0, 0, ""),
            ]
        );
        let label = |label: &str, bytes, allocations| AllocatorLabel {
            label: label.to_owned(),
            bytes,
            allocations,
        };
        assert_eq!(
            view.labels,
            [label("weight", 140, 2), label("uniform", 8, 1)]
        );
    }

    #[test]
    fn only_the_largest_blocks_and_labels_are_listed() {
        let names: Vec<String> = (0..12).map(|i| format!("b{i:02}")).collect();
        let blocks = names
            .iter()
            .zip(1u64..)
            .map(|(name, n)| (n * 10, vec![(name.as_str(), n)]));
        let view = AllocatorView::from_blocks(blocks);
        assert_eq!((view.blocks, view.reserved_bytes), (12, 780));
        assert_eq!(view.largest_blocks.len(), LISTED_BLOCKS);
        assert_eq!(view.largest_blocks.first().unwrap().size_bytes, 120);
        assert_eq!(view.largest_blocks.last().unwrap().size_bytes, 50);
        assert_eq!(view.labels.len(), LISTED_LABELS);
        assert_eq!(view.labels.first().unwrap().label, "b11");
        assert_eq!(view.labels.last().unwrap().label, "b04");
    }

    #[test]
    fn the_environment_value_picks_the_memory_hint() {
        use wgpu::MemoryHints;
        let hint = memory_hint_from_env_value;
        for unset in [None, Some(""), Some("  "), Some("fast"), Some("64-8")] {
            assert!(matches!(hint(unset), MemoryHints::MemoryUsage), "{unset:?}");
        }
        assert!(matches!(
            hint(Some("performance")),
            MemoryHints::Performance
        ));
        assert!(matches!(
            hint(Some(" memory-usage ")),
            MemoryHints::MemoryUsage
        ));
        let range = |value| match hint(Some(value)) {
            MemoryHints::Manual {
                suballocated_device_memory_block_size: sizes,
            } => Some((sizes.start / MIB, sizes.end / MIB)),
            _ => None,
        };
        assert_eq!(range("16-128"), Some((16, 128)));
        assert_eq!(range("64 - 64"), Some((64, 64)));
        assert_eq!(range("0-64"), None);
        assert_eq!(range("64"), None);
    }

    /// A device whose allocator makes blocks of 4 MiB at most.
    fn device_with_small_blocks() -> (wgpu::Device, wgpu::Queue) {
        pollster::block_on(async {
            let instance = crate::adapters::instance(crate::adapters::backends());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    memory_hints: wgpu::MemoryHints::Manual {
                        suballocated_device_memory_block_size: 4 * MIB..4 * MIB,
                    },
                    ..Default::default()
                })
                .await
                .unwrap()
        })
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_view_counts_fixed_buffers_and_their_release() {
        // Larger than a block, so each buffer gets a block of its own with
        // nothing before it in it: the same bytes for each of them.
        const SIZE: u64 = 5 * MIB;
        const LABEL: &str = "allocator view test";
        let (device, _queue) = device_with_small_blocks();
        let view = || {
            let report = device.generate_allocator_report();
            report.map(|report| AllocatorView::from_report(&report))
        };
        let Some(before) = view() else {
            return; // this backend has no allocator report
        };
        let create = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(LABEL),
                size: SIZE,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let release = |buffers: Vec<wgpu::Buffer>| {
            drop(buffers);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        };
        let first = create();
        // A driver may ask for more than the buffer's size (lavapipe adds 16
        // bytes), so the first buffer says what each one takes.
        let each = view().unwrap().used_bytes - before.used_bytes;
        assert!((SIZE..SIZE + 65_536).contains(&each), "{each}");
        let rest = vec![create(), create()];
        let with = view().unwrap();
        let held = |view: &AllocatorView| {
            let label = view.labels.iter().find(|label| label.label == LABEL);
            label.map_or((0, 0), |label| (label.bytes, label.allocations))
        };
        assert_eq!(held(&with), (3 * each, 3));
        assert_eq!(with.used_bytes - before.used_bytes, 3 * each);
        assert_eq!(with.reserved_bytes - before.reserved_bytes, 3 * each);
        assert_eq!(with.unused_bytes(), before.unused_bytes());
        assert_eq!(with.blocks - before.blocks, 3);
        assert_eq!(with.allocations - before.allocations, 3);
        assert_eq!(with.empty_blocks, before.empty_blocks);
        assert_eq!(with.largest_blocks.first().unwrap().size_bytes, each);
        release(vec![first]);
        assert_eq!(held(&view().unwrap()), (2 * each, 2));
        release(rest);
        assert_eq!(view().unwrap(), before);
    }
}
