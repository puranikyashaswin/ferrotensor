//! GPU-resident tensors.

use crate::bind_cache::BindGroupCache;
use crate::memory::{Allocation, MemoryCategory};
use crate::metal::{HostMemory, Pins};
use crate::pool::BufferPool;
use crate::profile::GpuCounters;
use crate::q4::{Q4Error, Q4Group};
use crate::q8::Q8Error;
use crate::slot_memory::Lent;
use crate::{SlotMemory, WgpuContext};
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;
use wgpu::Buffer;

/// Why a readback ([`UnifiedTensor::to_vec`], [`UnifiedTensor::read_many`])
/// or another wait for the GPU returned no result: wgpu could not map the
/// staging buffer, which happens when the GPU device was lost, or the GPU did
/// not finish within the wait limit.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ReadbackError {
    /// The staging buffer's `map_async` reported a failure.
    Map(wgpu::BufferAsyncError),
    /// The mapped range of the staging buffer could not be read.
    Range(wgpu::MapRangeError),
    /// The GPU had not finished the work after `waited`, the limit set by
    /// [`GPU_TIMEOUT_ENV`](crate::GPU_TIMEOUT_ENV). Its driver may be stuck.
    Stalled {
        /// How long the wait lasted.
        waited: std::time::Duration,
    },
    /// Polling the device failed.
    Poll(Arc<wgpu::PollError>),
}

impl fmt::Display for ReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Map(e) => write!(f, "GPU readback failed to map its staging buffer: {e}"),
            Self::Range(e) => write!(f, "GPU readback failed to read its staging buffer: {e}"),
            Self::Stalled { waited } => write!(
                f,
                "the GPU did not finish its work within {waited:?}; the driver may be stuck. \
                 Check it (nvidia-smi, dmesg), or raise the limit with {} \
                 (seconds; 0 waits without a limit)",
                crate::GPU_TIMEOUT_ENV
            ),
            Self::Poll(e) => write!(f, "polling the GPU device failed: {e}"),
        }
    }
}

impl std::error::Error for ReadbackError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Map(e) => Some(e),
            Self::Range(e) => Some(e),
            Self::Stalled { .. } => None,
            Self::Poll(e) => Some(e.as_ref()),
        }
    }
}

/// Element type of a tensor buffer.
///
/// Arithmetic is f32. [`DType::FP16`] is only a storage format for frozen
/// weights (see [`UnifiedTensor::from_f32_as_f16`]); there is no f16
/// activation, gradient or mixed-precision training path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DType {
    /// 32-bit float (the default).
    #[default]
    FP32,
    /// 16-bit float storage, two values per 32-bit word. Only the `*_f16b`
    /// matmuls read it, and they accumulate in f32.
    FP16,
    /// 4-bit affine codes with per-group f16 scale and minimum (see
    /// [`crate::q4`]); built only with [`UnifiedTensor::from_f32_as_q4`].
    Q4,
    /// 8-bit symmetric codes with one f16 scale per 32 weights (see
    /// [`crate::q8`]); built only with [`UnifiedTensor::from_f32_as_q8`].
    Q8,
}

impl DType {
    /// Size of a single element in bytes.
    ///
    /// # Panics
    ///
    /// For [`DType::Q4`] and [`DType::Q8`], which have no per-element size
    /// (codes and block scales share one buffer, see
    /// [`crate::q4::packed_words`] and [`crate::q8::packed_words`]).
    #[expect(
        clippy::panic,
        reason = "documented panic for the quantised types, which have no per-element size"
    )]
    pub fn size_bytes(&self) -> usize {
        match self {
            DType::FP32 => 4,
            DType::FP16 => 2,
            DType::Q4 => panic!(
                "DType::Q4 has no per-element size; build Q4 tensors with UnifiedTensor::from_f32_as_q4"
            ),
            DType::Q8 => panic!(
                "DType::Q8 has no per-element size; build Q8 tensors with UnifiedTensor::from_f32_as_q8"
            ),
        }
    }
}

/// A dense, row-major tensor stored in a GPU buffer.
///
/// Cloning is cheap: clones and [`reshaped`](Self::reshaped) views share
/// the buffer.
#[derive(Debug, Clone)]
pub struct UnifiedTensor {
    data: Arc<TensorData>,
    /// Dimensions, outermost first.
    pub shape: Vec<usize>,
    /// Element type of the buffer.
    pub dtype: DType,
    q4_group: Option<Q4Group>,
}

#[derive(Debug)]
struct TensorData {
    buffer: Arc<Buffer>,
    size_in_bytes: u64,
    pool: Option<Arc<BufferPool>>,
    /// Creation rank of `buffer` in `pool` (0 for unpooled tensors).
    pool_rank: u64,
    /// Counted in the context's memory tracker; `None` only while dropping.
    memory: Option<Allocation>,
    /// Evicts the buffer when the tensor owns it and drops it.
    bind_groups: Arc<BindGroupCache>,
    /// Lets go of the buffer when the tensor owns it and drops it.
    pins: Option<Arc<Pins>>,
    /// The buffer's memory, where the host can write it.
    host: Option<Arc<HostMemory>>,
    /// Whether the buffer holds raw `u32` indices/ids rather than `f32` floats.
    is_u32: AtomicBool,
}

impl TensorData {
    fn new(
        context: &WgpuContext,
        buffer: Arc<Buffer>,
        size_in_bytes: u64,
        shape: &[usize],
        dtype: DType,
    ) -> Self {
        Self::new_with_rank(context, buffer, size_in_bytes, None, 0, shape, dtype)
    }

    fn new_with_rank(
        context: &WgpuContext,
        buffer: Arc<Buffer>,
        size_in_bytes: u64,
        pool: Option<Arc<BufferPool>>,
        pool_rank: u64,
        shape: &[usize],
        dtype: DType,
    ) -> Self {
        let numel = shape.iter().product::<usize>() as u64;
        let logical = match dtype {
            // Codes and group scales: the packed buffer is what the shape needs.
            DType::Q4 | DType::Q8 => size_in_bytes,
            _ => (numel * dtype.size_bytes() as u64).min(size_in_bytes),
        };
        // A buffer without a pool is dropped with the tensor; a pooled one
        // is kept or dropped by the pool, which counts it either way.
        // The tensor asked for `size_in_bytes`; a pooled buffer can be larger
        // (rounded up to its size class, or reused from a larger class), and
        // the tracker counts the difference as pool slack.
        let memory = context.memory().allocate(
            dtype,
            shape,
            logical,
            size_in_bytes,
            buffer.size(),
            pool.is_none(),
        );
        Self {
            buffer,
            size_in_bytes,
            pool,
            pool_rank,
            memory: Some(memory),
            bind_groups: Arc::clone(context.pool.bind_groups()),
            pins: context.pool.pins().get().cloned(),
            host: None,
            is_u32: AtomicBool::new(false),
        }
    }
}

impl Drop for TensorData {
    fn drop(&mut self) {
        // Stop counting the bytes as live before the pool counts them idle
        // (or, past its cap, as awaiting GPU).
        drop(self.memory.take());
        match &self.pool {
            Some(pool) => pool.return_buffer_with_rank(
                self.buffer.size(),
                self.pool_rank,
                self.buffer.clone(),
            ),
            None => {
                self.bind_groups.evict(&self.buffer);
                if let Some(pins) = &self.pins {
                    pins.forget(&self.buffer);
                }
            }
        }
    }
}

impl UnifiedTensor {
    /// The underlying GPU buffer.
    pub fn buffer(&self) -> &Buffer {
        &self.data.buffer
    }

    /// Size of the tensor's data in bytes.
    pub fn size_in_bytes(&self) -> u64 {
        self.data.size_in_bytes
    }

    /// What the buffer is counted as in the context's
    /// [`MemoryTracker`](crate::MemoryTracker).
    pub fn memory_category(&self) -> MemoryCategory {
        self.data
            .memory
            .as_ref()
            .map_or(MemoryCategory::Other, Allocation::category)
    }

    /// Count the buffer (shared by clones and reshaped views) as `category`
    /// from now on. Changes no data.
    pub fn set_memory_category(&self, category: MemoryCategory) {
        if let Some(memory) = &self.data.memory {
            memory.set_category(category);
        }
    }

    /// Uploads `data` to the start of the buffer, after all recorded work but
    /// before the work that a [`hold`](WgpuContext::hold) keeps back.
    pub fn write_data(&self, context: &WgpuContext, data: &[u8]) {
        // A queue write runs before commands not yet submitted, so submit
        // them first: ops recorded earlier must see the old contents.
        context.flush();
        context.queue.write_buffer(self.buffer(), 0, data);
        context.note_upload(data.len() as u64);
    }
}

impl UnifiedTensor {
    /// Uploads `data` as an `f32` tensor of the given shape.
    pub fn new(context: &WgpuContext, data: &[f32], shape: &[usize]) -> Self {
        let size_in_bytes = (data.len() * 4) as u64;
        let buffer = context.filled_buffer("Tensor", bytemuck::cast_slice(data));
        context.note_upload(size_in_bytes);
        Self {
            data: Arc::new(TensorData::new(
                context,
                Arc::new(buffer),
                size_in_bytes,
                shape,
                DType::FP32,
            )),
            shape: shape.to_vec(),
            dtype: DType::FP32,
            q4_group: None,
        }
    }

    /// An uninitialised `f32` tensor drawn from the context's buffer pool.
    pub fn empty(context: &WgpuContext, shape: &[usize]) -> Self {
        Self::empty_with_dtype(context, shape, DType::FP32)
    }

    /// An uninitialised tensor of `dtype` drawn from the buffer pool.
    pub fn empty_with_dtype(context: &WgpuContext, shape: &[usize], dtype: DType) -> Self {
        assert!(
            dtype != DType::Q4 && dtype != DType::Q8,
            "empty_with_dtype: Q4 and Q8 tensors are built with from_f32_as_q4 and from_f32_as_q8"
        );
        let size_in_bytes = (shape.iter().product::<usize>() * dtype.size_bytes()) as u64;
        let (buffer, pool_rank) = context.pool.get_with_rank(&context.device, size_in_bytes);
        Self {
            data: Arc::new(TensorData::new_with_rank(
                context,
                buffer,
                size_in_bytes,
                Some(context.pool.clone()),
                pool_rank,
                shape,
                dtype,
            )),
            shape: shape.to_vec(),
            dtype,
            q4_group: None,
        }
    }

    /// An uninitialised tensor of `dtype` in a buffer of its own, outside the
    /// buffer pool: dropping the tensor frees the memory once the GPU has run
    /// the work recorded before the drop.
    pub fn empty_unpooled(context: &WgpuContext, shape: &[usize], dtype: DType) -> Self {
        assert!(
            dtype != DType::Q4 && dtype != DType::Q8,
            "empty_unpooled: Q4 and Q8 tensors are built with from_f32_as_q4 and from_f32_as_q8"
        );
        let size_in_bytes = (shape.iter().product::<usize>() * dtype.size_bytes()) as u64;
        let buffer = context.zeroed_buffer("Unpooled Tensor", size_in_bytes);
        Self {
            data: Arc::new(TensorData::new(
                context,
                Arc::new(buffer),
                size_in_bytes,
                shape,
                dtype,
            )),
            shape: shape.to_vec(),
            dtype,
            q4_group: None,
        }
    }

    /// A tensor of zeros of `dtype` in a buffer of its own, as
    /// [`empty_unpooled`](Self::empty_unpooled), whose memory the host can
    /// write directly on a GPU that shares it: see
    /// [`slot_memory`](Self::slot_memory).
    pub fn empty_shared(context: &WgpuContext, shape: &[usize], dtype: DType) -> Self {
        assert!(
            dtype != DType::Q4 && dtype != DType::Q8,
            "empty_shared: Q4 and Q8 tensors are built with from_f32_as_q4 and from_f32_as_q8"
        );
        let size_in_bytes = (shape.iter().product::<usize>() * dtype.size_bytes()) as u64;
        let Some((buffer, host)) = context.shared_buffer("Shared Tensor", size_in_bytes) else {
            return Self::empty_unpooled(context, shape, dtype);
        };
        let buffer = Arc::new(buffer);
        let mut data = TensorData::new(context, buffer, size_in_bytes, shape, dtype);
        data.host = Some(host);
        Self {
            data: Arc::new(data),
            shape: shape.to_vec(),
            dtype,
            q4_group: None,
        }
    }

    /// `len` bytes of the tensor from byte `offset` on, to be written by the
    /// host without a copy. `None` when the tensor was not made with
    /// [`empty_shared`](Self::empty_shared), the GPU does not share its memory
    /// with the host, the part is empty or passes the end, or another
    /// [`SlotMemory`] that overlaps it is alive.
    ///
    /// No recorded or running work may use these bytes until it is dropped.
    /// Nothing checks that here, unlike for
    /// [`ExpertSlots::slot_memory`](crate::ExpertSlots::slot_memory).
    pub fn slot_memory(&self, offset: usize, len: usize) -> Option<SlotMemory> {
        let host = self.data.host.as_ref()?;
        host.range(offset, len).map(SlotMemory::new)
    }

    /// The `len` bytes from byte `offset` on while a [`SlotMemory`] that
    /// overlaps them is alive.
    pub(crate) fn lent(&self, offset: usize, len: usize) -> Option<Lent> {
        let host = self.data.host.as_ref()?;
        let lent = Lent::new(Arc::clone(host), offset, len);
        lent.is_alive().then_some(lent)
    }

    /// A zero-filled `f32` tensor.
    pub fn zeros(context: &WgpuContext, shape: &[usize]) -> Self {
        let size = shape.iter().product::<usize>();
        let data = vec![0.0f32; size];
        Self::new(context, &data, shape)
    }

    /// A zero-filled `f16` tensor: two values per 32-bit word, so an odd
    /// count gets one word of padding.
    pub fn zeros_f16(context: &WgpuContext, shape: &[usize]) -> Self {
        let words = shape.iter().product::<usize>().div_ceil(2).max(1);
        Self::from_bytes_with_dtype(context, &vec![0u8; words * 4], shape, DType::FP16)
    }

    /// A zero-filled `f32` tensor from the buffer pool, cleared on the GPU.
    ///
    /// Unlike [`zeros`](Self::zeros) it uploads nothing from the host, so a
    /// large scratch buffer made every step costs no upload bandwidth.
    pub fn zeros_on_gpu(context: &WgpuContext, shape: &[usize]) -> Self {
        let tensor = Self::empty(context, shape);
        let size = tensor.size_in_bytes();
        if size > 0 {
            context.record(|encoder| encoder.clear_buffer(tensor.buffer(), 0, Some(size)));
        }
        tensor
    }

    /// Uploads raw bytes as an `f32`-typed tensor (e.g. packed quantised data).
    pub fn from_bytes(context: &WgpuContext, data: &[u8], shape: &[usize]) -> Self {
        Self::from_bytes_with_dtype(context, data, shape, DType::FP32)
    }

    /// Uploads raw bytes as a tensor of `dtype`.
    pub fn from_bytes_with_dtype(
        context: &WgpuContext,
        data: &[u8],
        shape: &[usize],
        dtype: DType,
    ) -> Self {
        let size_in_bytes = data.len() as u64;
        let buffer = context.filled_buffer("Byte Tensor", data);
        context.note_upload(size_in_bytes);
        Self {
            data: Arc::new(TensorData::new(
                context,
                Arc::new(buffer),
                size_in_bytes,
                shape,
                dtype,
            )),
            shape: shape.to_vec(),
            dtype,
            q4_group: None,
        }
    }

    /// Rounds each value to the nearest f16 and widens it back, the rounding
    /// [`from_f32_as_f16`](Self::from_f32_as_f16) applies.
    pub fn round_through_f16(data: &mut [f32]) {
        for value in data {
            *value = half::f16::from_f32(*value).to_f32();
        }
    }

    /// Marks this tensor's underlying buffer as holding `u32` integers.
    pub(crate) fn mark_u32(&self) {
        self.data.is_u32.store(true, Ordering::Relaxed);
    }

    /// Whether this tensor's buffer was created or written as `u32` integers.
    pub(crate) fn is_u32(&self) -> bool {
        self.data.is_u32.load(Ordering::Relaxed)
    }

    /// Uploads `u32` values as an `f32`-typed raw tensor (e.g. token ids or
    /// scatter indices), avoiding a temporary byte copy on little-endian hosts.
    pub fn from_u32(context: &WgpuContext, data: &[u32], shape: &[usize]) -> Self {
        let tensor = {
            #[cfg(target_endian = "little")]
            {
                Self::from_bytes(context, bytemuck::cast_slice(data), shape)
            }
            #[cfg(not(target_endian = "little"))]
            {
                let mut bytes = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                Self::from_bytes(context, &bytes, shape)
            }
        };
        tensor.mark_u32();
        tensor
    }

    /// Uploads small per-step `u32` metadata (such as token ids or scatter
    /// indices) into a pooled GPU buffer through reused upload staging buffers,
    /// falling back to [`from_u32`](Self::from_u32) when work is held or the
    /// payload is empty or large.
    pub fn from_u32_pooled(context: &WgpuContext, data: &[u32], shape: &[usize]) -> Self {
        #[cfg(target_endian = "little")]
        if !data.is_empty() && data.len() <= (1 << 18) && !context.is_held() {
            let bytes: &[u8] = bytemuck::cast_slice(data);
            let tensor = Self::empty(context, shape);
            if tensor.size_in_bytes() as usize == bytes.len()
                && context.upload_staged(tensor.buffer(), 0, bytes).is_ok()
            {
                tensor.mark_u32();
                return tensor;
            }
        }
        Self::from_u32(context, data, shape)
    }

    /// Uploads raw IEEE 754 f16 bit patterns as an [`DType::FP16`] tensor,
    /// padded to a whole 32-bit word (at least 4 bytes). Avoids an extra byte
    /// copy on little-endian hosts when the count is non-zero and even.
    pub fn from_f16_bits(context: &WgpuContext, halves: &[u16], shape: &[usize]) -> Self {
        #[cfg(target_endian = "little")]
        if !halves.is_empty() && halves.len().is_multiple_of(2) {
            return Self::from_bytes_with_dtype(
                context,
                bytemuck::cast_slice(halves),
                shape,
                DType::FP16,
            );
        }
        let mut bytes = Vec::with_capacity((halves.len() * 2).next_multiple_of(4).max(4));
        for &h in halves {
            bytes.extend_from_slice(&h.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(4).max(4), 0);
        Self::from_bytes_with_dtype(context, &bytes, shape, DType::FP16)
    }

    /// Uploads `data` rounded to f16, two values packed per 32-bit word
    /// (the first in the low half), as an [`DType::FP16`] tensor of `shape`.
    /// Half the memory of [`new`](Self::new); read it with the `*_f16b`
    /// matmuls, not [`to_vec`](Self::to_vec), which reads f32.
    pub fn from_f32_as_f16(context: &WgpuContext, data: &[f32], shape: &[usize]) -> Self {
        let bytes = f32_to_f16_bytes(data);
        Self::from_bytes_with_dtype(context, &bytes, shape, DType::FP16)
    }

    /// Uploads little-endian f16 bytes as they are, as an [`DType::FP16`]
    /// tensor of `shape`: the buffer [`from_f32_as_f16`](Self::from_f32_as_f16)
    /// makes for the same values, without the widening or the rounding. The
    /// bytes are copied once, to the GPU buffer, and padded to whole 32-bit
    /// words only when their count is not a multiple of 4.
    ///
    /// # Errors
    ///
    /// If `bytes` does not hold exactly two bytes for each element of
    /// `shape`; nothing is uploaded then.
    pub fn from_f16_bytes(
        context: &WgpuContext,
        bytes: &[u8],
        shape: &[usize],
    ) -> Result<Self, String> {
        let expected = shape
            .iter()
            .try_fold(2usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| format!("shape {shape:?} is too large"))?;
        if bytes.len() != expected {
            return Err(format!(
                "{} bytes of f16 do not fill the shape {shape:?}, which needs {expected}",
                bytes.len()
            ));
        }
        if bytes.len().is_multiple_of(4) && !bytes.is_empty() {
            return Ok(Self::from_bytes_with_dtype(
                context,
                bytes,
                shape,
                DType::FP16,
            ));
        }
        let mut padded = bytes.to_vec();
        padded.resize(padded.len().next_multiple_of(4).max(4), 0);
        Ok(Self::from_bytes_with_dtype(
            context,
            &padded,
            shape,
            DType::FP16,
        ))
    }

    /// Quantises row-major `data` of 2-D `shape` `[k, n]` to the 4-bit
    /// format of [`crate::q4`] as a [`DType::Q4`] tensor of logical shape
    /// `shape`, `group` weights per scale (4 + 32 / `group` bits per weight,
    /// 4.5 with the default 64). Read it with the `*_q4b` matmuls, not
    /// [`to_vec`](Self::to_vec). Fails, uploading nothing, on NaN or
    /// infinite values, on values beyond the f16 range and when `shape` is
    /// not 2-D.
    pub fn from_f32_as_q4(
        context: &WgpuContext,
        data: &[f32],
        shape: &[usize],
        group: Q4Group,
    ) -> Result<Self, Q4Error> {
        let [k, n] = shape[..] else {
            return Err(Q4Error::NotMatrix { rank: shape.len() });
        };
        let words = crate::q4::quantize(data, k, n, group)?;
        let tensor =
            Self::from_bytes_with_dtype(context, bytemuck::cast_slice(&words), shape, DType::Q4);
        Ok(Self {
            q4_group: Some(group),
            ..tensor
        })
    }

    /// Uploads `words` that already hold a `[k, n]` weight in the 4-bit
    /// format of [`crate::q4`] (as [`crate::q4::quantize`] returns them) as
    /// a [`DType::Q4`] tensor of logical shape `[k, n]`.
    ///
    /// # Errors
    ///
    /// [`Q4Error::WrongWords`] when `words` is not [`crate::q4::packed_words`]
    /// long; nothing is uploaded then.
    pub fn from_q4_words(
        context: &WgpuContext,
        words: &[u32],
        shape: [usize; 2],
        group: Q4Group,
    ) -> Result<Self, Q4Error> {
        let want = crate::q4::packed_words(shape[0], shape[1], group);
        if words.len() != want {
            return Err(Q4Error::WrongWords {
                got: words.len(),
                want,
            });
        }
        let tensor =
            Self::from_bytes_with_dtype(context, bytemuck::cast_slice(words), &shape, DType::Q4);
        Ok(Self {
            q4_group: Some(group),
            ..tensor
        })
    }

    /// Weights per scale of a [`DType::Q4`] tensor; `None` for other types.
    pub fn q4_group(&self) -> Option<Q4Group> {
        self.q4_group
    }

    /// Quantises row-major `data` of 2-D `shape` `[k, n]` to the 8-bit
    /// format of [`crate::q8`] as a [`DType::Q8`] tensor of logical shape
    /// `shape` (8.5 bits per weight). Read it with the `*_q8b` matmuls, not
    /// [`to_vec`](Self::to_vec).
    ///
    /// # Errors
    ///
    /// [`Q8Error`] on NaN or infinite values, on values beyond the f16
    /// range and when `shape` is not 2-D; nothing is uploaded then.
    pub fn from_f32_as_q8(
        context: &WgpuContext,
        data: &[f32],
        shape: &[usize],
    ) -> Result<Self, Q8Error> {
        let [k, n] = shape[..] else {
            return Err(Q8Error::NotMatrix { rank: shape.len() });
        };
        let words = crate::q8::quantize(data, k, n)?;
        Ok(Self::from_bytes_with_dtype(
            context,
            bytemuck::cast_slice(&words),
            shape,
            DType::Q8,
        ))
    }

    /// Quantises the PyTorch `[out, in]` weight `data`, row-major as `rows`
    /// x `cols`, to the 4-bit format of [`crate::q4`] as a [`DType::Q4`]
    /// tensor of logical shape `[cols, rows]`: the tensor
    /// [`from_f32_as_q4`](Self::from_f32_as_q4) builds from the transpose of
    /// `data`, without making that transpose (see
    /// [`q4::quantize_rows`](crate::q4::quantize_rows)).
    ///
    /// # Errors
    ///
    /// As for [`from_f32_as_q4`](Self::from_f32_as_q4).
    pub fn from_f32_transposed_as_q4(
        context: &WgpuContext,
        data: &[f32],
        rows: usize,
        cols: usize,
        group: Q4Group,
    ) -> Result<Self, Q4Error> {
        let words = crate::q4::quantize_rows(data, rows, cols, group)?;
        let tensor = Self::from_bytes_with_dtype(
            context,
            bytemuck::cast_slice(&words),
            &[cols, rows],
            DType::Q4,
        );
        Ok(Self {
            q4_group: Some(group),
            ..tensor
        })
    }

    /// Uploads `words`, the packed words of a weight in the 8-bit format of
    /// [`crate::q8`] (as [`crate::q8::quantize`] returns them), as a
    /// [`DType::Q8`] tensor of logical shape `[k, n]`.
    ///
    /// # Errors
    ///
    /// [`Q8Error::WrongWords`] when `words` is not [`crate::q8::packed_words`]
    /// long; nothing is uploaded then.
    pub fn from_q8_words(
        context: &WgpuContext,
        words: &[u32],
        shape: [usize; 2],
    ) -> Result<Self, Q8Error> {
        let want = crate::q8::packed_words(shape[0], shape[1]);
        if words.len() != want {
            return Err(Q8Error::WrongWords {
                got: words.len(),
                want,
            });
        }
        Ok(Self::from_bytes_with_dtype(
            context,
            bytemuck::cast_slice(words),
            &shape,
            DType::Q8,
        ))
    }

    /// Quantises the PyTorch `[out, in]` weight `data`, row-major as `rows`
    /// x `cols`, to the 8-bit format of [`crate::q8`] as a [`DType::Q8`]
    /// tensor of logical shape `[cols, rows]`: the tensor
    /// [`from_f32_as_q8`](Self::from_f32_as_q8) builds from the transpose of
    /// `data`, without making that transpose (see
    /// [`q8::quantize_rows`](crate::q8::quantize_rows)).
    ///
    /// # Errors
    ///
    /// As for [`from_f32_as_q8`](Self::from_f32_as_q8).
    pub fn from_f32_transposed_as_q8(
        context: &WgpuContext,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self, Q8Error> {
        let words = crate::q8::quantize_rows(data, rows, cols)?;
        Ok(Self::from_bytes_with_dtype(
            context,
            bytemuck::cast_slice(&words),
            &[cols, rows],
            DType::Q8,
        ))
    }

    /// Create an empty FP16 tensor. No code in this workspace calls it.
    pub fn empty_fp16(context: &WgpuContext, shape: &[usize]) -> Self {
        Self::empty_with_dtype(context, shape, DType::FP16)
    }

    /// Create a new tensor view with different shape but sharing the same underlying data
    pub fn reshaped(&self, new_shape: &[usize]) -> Self {
        // Validation: sizes must match
        let current_elements: usize = self.shape.iter().product();
        let new_elements: usize = new_shape.iter().product();
        assert_eq!(
            current_elements, new_elements,
            "Cannot reshape tensor of size {} to {:?}",
            current_elements, new_shape
        );
        // The 4-bit and 8-bit storage order and grouping depend on the 2-D shape.
        assert!(
            !matches!(self.dtype, DType::Q4 | DType::Q8) || new_shape == self.shape.as_slice(),
            "Cannot reshape a quantised tensor of shape {:?} to {:?}",
            self.shape,
            new_shape
        );

        Self {
            data: self.data.clone(),
            shape: new_shape.to_vec(),
            dtype: self.dtype,
            q4_group: self.q4_group,
        }
    }

    /// Whether no other tensor, view or clone shares this tensor's storage, so
    /// writing into it in place changes nothing anyone else reads.
    #[must_use]
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.data) == 1
    }

    /// Copies the tensor back to the CPU, waiting for queued GPU work.
    ///
    /// # Errors
    /// [`ReadbackError`] when wgpu cannot map the staging buffer, which
    /// happens when the GPU device was lost.
    pub async fn to_vec(&self, context: &WgpuContext) -> Result<Vec<f32>, ReadbackError> {
        let start = Instant::now();
        let size = self.size_in_bytes();
        context.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        context
            .counters
            .readback_bytes
            .fetch_add(size, Ordering::Relaxed);
        let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Counted as staging while the copy runs, then as awaiting GPU until
        // the next wait polls the device and wgpu destroys it.
        let _counted = context.memory().allocate_raw(MemoryCategory::Staging, size);
        context.record(|encoder| {
            encoder.copy_buffer_to_buffer(&self.data.buffer, 0, &staging, 0, size);
        });
        context.flush();

        let slice = staging.slice(..);
        let data = map_for_read(context, &slice)?;
        let res = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        GpuCounters::add_elapsed(&context.counters.readback_nanos, start);
        Ok(res)
    }

    /// Copies several `f32` tensors back to the CPU as one run of values, in
    /// order, with one readback: the parts are joined on the GPU and the host
    /// waits once. The values equal those of one [`to_vec`](Self::to_vec) per
    /// part, put end to end.
    ///
    /// # Panics
    /// When a part is not [`DType::FP32`].
    ///
    /// # Errors
    /// As [`to_vec`](Self::to_vec).
    pub async fn to_vec_joined(
        context: &WgpuContext,
        parts: &[&UnifiedTensor],
    ) -> Result<Vec<f32>, ReadbackError> {
        assert!(
            parts.iter().all(|part| part.dtype == DType::FP32),
            "to_vec_joined joins f32 tensors"
        );
        if let [only] = parts {
            return only.to_vec(context).await;
        }
        let total: u64 = parts.iter().map(|part| part.size_in_bytes()).sum();
        let joined = UnifiedTensor::empty(context, &[(total / 4) as usize]);
        context.record(|encoder| {
            let mut at = 0;
            for part in parts {
                let size = part.size_in_bytes();
                encoder.copy_buffer_to_buffer(&part.data.buffer, 0, &joined.data.buffer, at, size);
                at += size;
            }
        });
        joined.to_vec(context).await
    }

    /// Starts the copy of the tensor back to the CPU and returns without
    /// waiting for it: the copy is queued behind the work recorded so far,
    /// that work is submitted, and work recorded afterwards runs after the
    /// copy, so [`PendingReadback::finish`] waits for the work recorded
    /// before this call and not for any recorded after it. Counts as one
    /// readback, like [`to_vec`](Self::to_vec).
    pub fn start_readback(&self, context: &WgpuContext) -> PendingReadback {
        let size = self.size_in_bytes();
        context.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        context
            .counters
            .readback_bytes
            .fetch_add(size, Ordering::Relaxed);
        let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let counted = context.memory().allocate_raw(MemoryCategory::Staging, size);
        context.record(|encoder| {
            encoder.copy_buffer_to_buffer(&self.data.buffer, 0, &staging, 0, size);
        });
        context.flush();
        let state = request_map(context, &staging.slice(..));
        PendingReadback {
            staging,
            state,
            _counted: counted,
        }
    }

    /// [`start_readback`](Self::start_readback) of parts of several tensors
    /// at once: a pair `(tensor, words)` stands for the 32-bit words `words`
    /// of the tensor's buffer. All the copies are submitted together, into as
    /// few staging buffers as their sizes allow, and count as one readback.
    /// A range that ends past the buffer is cut at its end.
    ///
    /// With a `pool`, staging buffers left there by an earlier read-back are
    /// used again, and [`PendingReadbacks::finish`] puts its own there.
    pub fn start_readback_parts(
        context: &WgpuContext,
        parts: &[(&UnifiedTensor, Range<usize>)],
        pool: Option<&StagingPool>,
    ) -> PendingReadbacks {
        let limit = context.device.limits().max_buffer_size.min(STAGING_LIMIT);
        let sources: Vec<Range<u64>> = parts
            .iter()
            .map(|(tensor, words)| {
                let end = (words.end as u64 * 4).min(tensor.size_in_bytes());
                (words.start as u64 * 4).min(end)..end
            })
            .collect();
        let (sizes, places) = staging_layout(&sources, limit);
        let total: u64 = sizes.iter().sum();
        if total > 0 {
            context.counters.readbacks.fetch_add(1, Ordering::Relaxed);
            context
                .counters
                .readback_bytes
                .fetch_add(total, Ordering::Relaxed);
        }
        let buffers: Vec<(Buffer, Allocation)> = sizes
            .iter()
            .map(|&size| {
                if let Some(idle) = pool.and_then(|pool| pool.take(size)) {
                    return idle;
                }
                let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Staging"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let counted = context.memory().allocate_raw(MemoryCategory::Staging, size);
                (buffer, counted)
            })
            .collect();
        context.record(|encoder| {
            for (((tensor, _), source), place) in parts.iter().zip(&sources).zip(&places) {
                if let Some((buffer, to)) = place {
                    let (staging, _) = &buffers[*buffer];
                    encoder.copy_buffer_to_buffer(
                        &tensor.data.buffer,
                        source.start,
                        staging,
                        to.start,
                        to.end - to.start,
                    );
                }
            }
        });
        context.flush();
        PendingReadbacks {
            staging: buffers
                .into_iter()
                .map(|(buffer, counted)| {
                    let state = request_map(context, &buffer.slice(..));
                    Staged {
                        buffer,
                        state,
                        counted,
                    }
                })
                .collect(),
            parts: places,
            pool: pool.cloned(),
        }
    }

    /// Copies the tensor back to the CPU as f32 values: a [`DType::FP16`]
    /// buffer is widened, where [`to_vec`](Self::to_vec) would return its
    /// packed words as if they were f32. A [`DType::Q4`] or [`DType::Q8`] buffer is
    /// returned as stored, since its words are not values.
    ///
    /// # Errors
    /// As [`to_vec`](Self::to_vec).
    pub async fn to_vec_widened(&self, context: &WgpuContext) -> Result<Vec<f32>, ReadbackError> {
        let words = self.to_vec(context).await?;
        if self.dtype != DType::FP16 {
            return Ok(words);
        }
        Ok(widen_f16_words(&words, self.shape.iter().product()))
    }

    /// Reads the f32 values of every tensor in `tensors` back to the host
    /// with one copy into one staging buffer, so the queue drains once
    /// however many tensors there are.
    ///
    /// # Errors
    /// As [`to_vec`](Self::to_vec).
    pub async fn read_many(
        context: &WgpuContext,
        tensors: &[&UnifiedTensor],
    ) -> Result<Vec<Vec<f32>>, ReadbackError> {
        let start = Instant::now();
        let sizes: Vec<u64> = tensors.iter().map(|t| t.size_in_bytes()).collect();
        let size: u64 = sizes.iter().sum();
        if size == 0 {
            return Ok(tensors.iter().map(|_| Vec::new()).collect());
        }
        context.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        context
            .counters
            .readback_bytes
            .fetch_add(size, Ordering::Relaxed);
        let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let _counted = context.memory().allocate_raw(MemoryCategory::Staging, size);
        context.record(|encoder| {
            let mut offset = 0;
            for (t, &bytes) in tensors.iter().zip(&sizes) {
                if bytes > 0 {
                    encoder.copy_buffer_to_buffer(&t.data.buffer, 0, &staging, offset, bytes);
                }
                offset += bytes;
            }
        });
        context.flush();

        let slice = staging.slice(..);
        let data = map_for_read(context, &slice)?;
        let all: &[f32] = bytemuck::cast_slice(&data);
        let mut res = Vec::with_capacity(tensors.len());
        let mut at = 0;
        for &bytes in &sizes {
            let len = (bytes / 4) as usize;
            res.push(all[at..at + len].to_vec());
            at += len;
        }
        drop(data);
        staging.unmap();
        GpuCounters::add_elapsed(&context.counters.readback_nanos, start);
        Ok(res)
    }

    /// Reads the leading `bytes` raw bytes of each `(tensor, bytes)` pair in
    /// `parts` back to the host with one copy into one staging buffer, so the
    /// queue drains once and unused buffer tails are not transferred.
    ///
    /// Each length is clamped to the tensor's byte size.
    ///
    /// # Errors
    /// As [`to_vec`](Self::to_vec).
    pub async fn read_many_prefixes(
        context: &WgpuContext,
        parts: &[(&UnifiedTensor, usize)],
    ) -> Result<Vec<Vec<u8>>, ReadbackError> {
        let start = Instant::now();
        // WebGPU requires 4-byte copy sizes and offsets; copy the rounded prefix
        // (buffers are always at least 4-byte aligned) and return the exact slice.
        let plan: Vec<(usize, u64)> = parts
            .iter()
            .map(|(t, want)| {
                let buf_size = t.size_in_bytes();
                let clamped = (*want as u64).min(buf_size);
                let copy_len = clamped.next_multiple_of(4).min(buf_size);
                (clamped as usize, copy_len)
            })
            .collect();
        let total: u64 = plan.iter().map(|&(_, copy_len)| copy_len).sum();
        if total == 0 {
            return Ok(parts.iter().map(|_| Vec::new()).collect());
        }
        context.counters.readbacks.fetch_add(1, Ordering::Relaxed);
        context
            .counters
            .readback_bytes
            .fetch_add(total, Ordering::Relaxed);
        let staging = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("StagingPrefix"),
            size: total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let _counted = context
            .memory()
            .allocate_raw(MemoryCategory::Staging, total);
        context.record(|encoder| {
            let mut offset = 0u64;
            for ((t, _), &(_, copy_len)) in parts.iter().zip(&plan) {
                if copy_len > 0 {
                    encoder.copy_buffer_to_buffer(&t.data.buffer, 0, &staging, offset, copy_len);
                }
                offset += copy_len;
            }
        });
        context.flush();

        let slice = staging.slice(..);
        let data = map_for_read(context, &slice)?;
        let mut res = Vec::with_capacity(parts.len());
        let mut at = 0usize;
        for &(clamped, copy_len) in &plan {
            res.push(data[at..at + clamped].to_vec());
            at += copy_len as usize;
        }
        drop(data);
        staging.unmap();
        GpuCounters::add_elapsed(&context.counters.readback_nanos, start);
        Ok(res)
    }
}

/// The type of the little-endian values that
/// [`UnifiedTensor::from_stored_transposed`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredFloat {
    /// 32-bit floats.
    F32,
    /// IEEE 754 half precision.
    F16,
    /// The upper 16 bits of an f32.
    BF16,
}

impl StoredFloat {
    /// Bytes of one value.
    pub const fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

impl UnifiedTensor {
    /// Uploads the transpose of the row-major `[rows, cols]` matrix whose
    /// values a checkpoint holds as `bytes`, as a `[cols, rows]`
    /// [`DType::FP16`] tensor, with no f32 copy of the matrix.
    ///
    /// The buffer holds the same bytes as widening the values to f32 and
    /// passing them to [`from_f32_transposed`](Self::from_f32_transposed).
    ///
    /// # Panics
    /// If `bytes` does not hold `rows * cols` values.
    pub fn from_stored_transposed(
        context: &WgpuContext,
        bytes: &[u8],
        stored: StoredFloat,
        rows: usize,
        cols: usize,
    ) -> Self {
        assert_eq!(
            bytes.len(),
            rows * cols * stored.size(),
            "from_stored_transposed: {} bytes for a [{rows}, {cols}] matrix of {stored:?}",
            bytes.len()
        );
        let len = upload_len(rows * cols, DType::FP16);
        Self::from_fill(context, len, &[cols, rows], DType::FP16, |out| {
            write_stored_transposed(bytes, stored, rows, cols, out)
        })
    }

    /// Uploads the transpose of the row-major `[rows, cols]` matrix `data`
    /// as a `[cols, rows]` tensor of `dtype`, converting each value while it
    /// is written into the upload bytes, so no transposed f32 copy is made on
    /// the host.
    ///
    /// The buffer holds the same bytes as transposing `data` and passing the
    /// result to [`new`](Self::new) ([`DType::FP32`]) or
    /// [`from_f32_as_f16`](Self::from_f32_as_f16) ([`DType::FP16`]).
    ///
    /// # Panics
    /// If `data.len() != rows * cols`, or if `dtype` is [`DType::Q4`] or
    /// [`DType::Q8`] (build those with
    /// [`from_f32_transposed_as_q4`](Self::from_f32_transposed_as_q4) and
    /// [`from_f32_transposed_as_q8`](Self::from_f32_transposed_as_q8)).
    pub fn from_f32_transposed(
        context: &WgpuContext,
        data: &[f32],
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "from_f32_transposed: {} values for a [{rows}, {cols}] matrix",
            data.len()
        );
        assert!(
            dtype != DType::Q4 && dtype != DType::Q8,
            "from_f32_transposed: DType::Q4 and DType::Q8 are not supported; use UnifiedTensor::from_f32_transposed_as_q4 or from_f32_transposed_as_q8"
        );
        let len = upload_len(data.len(), dtype);
        Self::from_fill(context, len, &[cols, rows], dtype, |out| {
            write_transposed(data, rows, cols, dtype, out)
        })
    }

    /// A tensor of `dtype` whose first `size_in_bytes` bytes `fill` writes
    /// (into zeroed memory). The
    /// buffer is laid out as by `create_buffer_init`, which
    /// [`from_bytes_with_dtype`](Self::from_bytes_with_dtype) uses: its
    /// size is rounded up to whole 32-bit words, at least one, with zeros
    /// after the data, and a zero-byte tensor gets an empty, unmapped buffer.
    fn from_fill(
        context: &WgpuContext,
        size_in_bytes: usize,
        shape: &[usize],
        dtype: DType,
        fill: impl FnOnce(&mut [u8]),
    ) -> Self {
        // wgpu hands out mapped memory write-only, so `fill` writes into host
        // memory that `create_buffer_init` then copies in.
        let mut host = vec![0u8; size_in_bytes];
        fill(&mut host);
        let buffer = context.filled_buffer("Byte Tensor", &host);
        context.note_upload(size_in_bytes as u64);
        Self {
            data: Arc::new(TensorData::new(
                context,
                Arc::new(buffer),
                size_in_bytes as u64,
                shape,
                dtype,
            )),
            shape: shape.to_vec(),
            dtype,
            q4_group: None,
        }
    }
}

/// Bytes [`UnifiedTensor::from_f32_transposed`] uploads for `n` values:
/// four per value for [`DType::FP32`]; for [`DType::FP16`] two per value,
/// rounded up to whole 32-bit words and at least one word, as in
/// [`UnifiedTensor::from_f32_as_f16`].
fn upload_len(n: usize, dtype: DType) -> usize {
    match dtype {
        DType::FP32 => n * 4,
        DType::FP16 => (n * 2).next_multiple_of(4).max(4),
        DType::Q4 | DType::Q8 => {
            unreachable!("from_f32_transposed rejects the quantised types")
        }
    }
}

/// Source columns (rows of the transpose) in one piece of
/// [`write_transposed`] work, and source rows in one of its tiles.
const TRANSPOSE_TILE: usize = 64;

/// Writes the `[cols, rows]` transpose of the row-major `[rows, cols]` matrix `src` into `out` as `dtype` values.
// f32 goes in native byte order (as `bytemuck` casts them for `UnifiedTensor::new`) and f16 in
// little-endian order, rounded as `half::f16::from_f32` rounds (as in
// `UnifiedTensor::from_f32_as_f16`); bytes past the values are left as they are. Bands of
// `TRANSPOSE_TILE` rows of the transpose go to the cores, and each band is filled in tiles of that
// many source rows, so the strided reads down each source column stay in the cache instead of
// walking whole columns one value at a time.
fn write_transposed(src: &[f32], rows: usize, cols: usize, dtype: DType, out: &mut [u8]) {
    use half::slice::HalfFloatSliceExt;
    let size = match dtype {
        DType::FP32 => 4,
        DType::FP16 => 2,
        DType::Q4 | DType::Q8 => {
            unreachable!("from_f32_transposed rejects the quantised types")
        }
    };
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert!(out.len() >= src.len() * size);
    if src.is_empty() {
        return;
    }
    let bands: Vec<(usize, &mut [u8])> = out[..src.len() * size]
        .chunks_mut(TRANSPOSE_TILE * rows * size)
        .enumerate()
        .collect();
    crate::par::map(bands, |(band, bytes)| {
        let first = band * TRANSPOSE_TILE;
        let mut out_rows: Vec<&mut [u8]> = bytes.chunks_mut(rows * size).collect();
        let mut values = [0f32; TRANSPOSE_TILE];
        let mut halves = [half::f16::ZERO; TRANSPOSE_TILE];
        for start in (0..rows).step_by(TRANSPOSE_TILE) {
            let end = (start + TRANSPOSE_TILE).min(rows);
            let values = &mut values[..end - start];
            for (c, out_row) in out_rows.iter_mut().enumerate() {
                for (v, row) in values.iter_mut().zip(start..end) {
                    *v = src[row * cols + first + c];
                }
                let dst = &mut out_row[start * size..end * size];
                if dtype == DType::FP32 {
                    for (d, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                        *d = v.to_ne_bytes();
                    }
                } else {
                    let halves = &mut halves[..values.len()];
                    halves.convert_from_f32_slice(values);
                    for (d, h) in dst.as_chunks_mut::<2>().0.iter_mut().zip(halves.iter()) {
                        *d = h.to_le_bytes();
                    }
                }
            }
        }
    });
}

/// Writes the `[cols, rows]` transpose of the stored row-major `[rows, cols]` matrix `src` into
/// `out` as little-endian f16, with the bytes that [`write_transposed`] writes for the widened
/// values.
// Each tile is narrowed along the source rows, where the values lie side by side, and turned
// after that.
fn write_stored_transposed(
    src: &[u8],
    stored: StoredFloat,
    rows: usize,
    cols: usize,
    out: &mut [u8],
) {
    let size = stored.size();
    debug_assert_eq!(src.len(), rows * cols * size);
    debug_assert!(out.len() >= rows * cols * 2);
    if src.is_empty() {
        return;
    }
    let bands: Vec<(usize, &mut [u8])> = out[..rows * cols * 2]
        .chunks_mut(TRANSPOSE_TILE * rows * 2)
        .enumerate()
        .collect();
    crate::par::map(bands, |(band, bytes)| {
        let first = band * TRANSPOSE_TILE;
        let width = bytes.len() / (rows * 2);
        let mut tile = [[half::f16::ZERO; TRANSPOSE_TILE]; TRANSPOSE_TILE];
        for start in (0..rows).step_by(TRANSPOSE_TILE) {
            let height = TRANSPOSE_TILE.min(rows - start);
            for (r, line) in tile[..height].iter_mut().enumerate() {
                let at = ((start + r) * cols + first) * size;
                narrow_stored(&src[at..at + width * size], stored, &mut line[..width]);
            }
            for (c, out_row) in bytes.chunks_mut(rows * 2).enumerate() {
                let dst = &mut out_row[start * 2..(start + height) * 2];
                for (d, line) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&tile) {
                    *d = line[c].to_le_bytes();
                }
            }
        }
    });
}

/// Rounds at most [`TRANSPOSE_TILE`] stored values to f16.
fn narrow_stored(src: &[u8], stored: StoredFloat, out: &mut [half::f16]) {
    use half::slice::HalfFloatSliceExt;
    let mut values = [0f32; TRANSPOSE_TILE];
    let values = &mut values[..out.len()];
    match stored {
        StoredFloat::F32 => {
            for (v, s) in values.iter_mut().zip(src.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*s);
            }
        }
        StoredFloat::BF16 => {
            for (v, s) in values.iter_mut().zip(src.as_chunks::<2>().0) {
                *v = f32::from_bits(u32::from(u16::from_le_bytes(*s)) << 16);
            }
        }
        StoredFloat::F16 => {
            for (h, s) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                let bits = u16::from_le_bytes(*s);
                // Widening and rounding again sets the quiet bit of a NaN.
                let quiet = u16::from(bits & 0x7fff > 0x7c00) << 9;
                *h = half::f16::from_bits(bits | quiet);
            }
            return;
        }
    }
    out.convert_from_f32_slice(values);
}

/// Converts `data` to little-endian IEEE 754 f16 bytes padded to whole 32-bit
/// words (at least 4 bytes), using batched SIMD conversion and multiple cores
/// for large tensors.
fn f32_to_f16_bytes(data: &[f32]) -> Vec<u8> {
    use half::slice::HalfFloatSliceExt;
    const CHUNK: usize = 1 << 16;
    const STRIP: usize = 1024;
    let total_bytes = (data.len() * 2).next_multiple_of(4).max(4);
    let mut bytes = vec![0u8; total_bytes];
    let payload = &mut bytes[..data.len() * 2];
    let convert = |(src, dst): (&[f32], &mut [u8])| {
        let mut halves = [half::f16::ZERO; STRIP];
        for (s_chunk, d_chunk) in src.chunks(STRIP).zip(dst.chunks_mut(STRIP * 2)) {
            let h = &mut halves[..s_chunk.len()];
            h.convert_from_f32_slice(s_chunk);
            for (pair, &val) in d_chunk.as_chunks_mut::<2>().0.iter_mut().zip(h.iter()) {
                *pair = val.to_le_bytes();
            }
        }
    };
    if data.len() >= CHUNK * 2 {
        let items: Vec<(&[f32], &mut [u8])> = data
            .chunks(CHUNK)
            .zip(payload.chunks_mut(CHUNK * 2))
            .collect();
        crate::par::map(items, convert);
    } else {
        convert((data, payload));
    }
    bytes
}

/// The first `len` half-precision values packed two to a word in `words`
/// (the first in the low half), widened to f32. The words are the bits of a
/// readback, so each one is taken by its bit pattern.
fn widen_f16_words(words: &[f32], len: usize) -> Vec<f32> {
    use half::slice::HalfFloatSliceExt;
    const STRIP: usize = 1024;
    let count = len.min(words.len().saturating_mul(2));
    let mut out = vec![0.0f32; count];
    #[cfg(target_endian = "little")]
    {
        let raw_u16 = &bytemuck::cast_slice::<f32, u16>(words)[..count];
        let mut halves = [half::f16::ZERO; STRIP];
        for (src, dst) in raw_u16.chunks(STRIP).zip(out.chunks_mut(STRIP)) {
            let h = &mut halves[..src.len()];
            for (slot, &bits) in h.iter_mut().zip(src.iter()) {
                *slot = half::f16::from_bits(bits);
            }
            h.convert_to_f32_slice(dst);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (i, dst) in out.iter_mut().enumerate() {
            let w = words[i / 2].to_bits();
            let bits = if i % 2 == 0 {
                (w & 0xffff) as u16
            } else {
                (w >> 16) as u16
            };
            *dst = half::f16::from_bits(bits).to_f32();
        }
    }
    out
}

/// Maps `slice` of a `MAP_READ` staging buffer and returns its bytes,
/// polling the device until wgpu reports the mapping.
///
/// # Errors
/// [`ReadbackError`] when the mapping or the mapped range fails, or the GPU
/// does not finish within the wait limit.
fn map_for_read(
    context: &WgpuContext,
    slice: &wgpu::BufferSlice<'_>,
) -> Result<wgpu::BufferView, ReadbackError> {
    let state = request_map(context, slice);
    context.poll_until(|| state.load(Ordering::Acquire) != 0)?;
    if state.load(Ordering::Acquire) == MAP_FAILED {
        return Err(ReadbackError::Map(wgpu::BufferAsyncError));
    }
    slice.get_mapped_range().map_err(ReadbackError::Range)
}

/// [`request_map`] state once the mapping succeeded.
const MAP_MAPPED: u8 = 1;
/// [`request_map`] state once the mapping failed.
const MAP_FAILED: u8 = 2;

/// Asks wgpu to map `slice` for reading and returns the state the request
/// reaches: 0 while it is pending, then [`MAP_MAPPED`] or [`MAP_FAILED`]. The
/// state changes only while the device is polled, after the submission that
/// writes the buffer has finished. It is [`MAP_FAILED`] from the start while
/// the recorded work is held.
fn request_map(context: &WgpuContext, slice: &wgpu::BufferSlice<'_>) -> Arc<AtomicU8> {
    if context.is_held() {
        // The copy is in work that is not submitted, so the mapping would
        // succeed at once and show a buffer that nothing was written to.
        return Arc::new(AtomicU8::new(MAP_FAILED));
    }
    let state = Arc::new(AtomicU8::new(0));
    let flag = state.clone();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        flag.store(
            if result.is_ok() {
                MAP_MAPPED
            } else {
                MAP_FAILED
            },
            Ordering::Release,
        )
    });
    state
}

/// A copy of a tensor to host memory that the GPU has been asked to make, as
/// [`UnifiedTensor::start_readback`] returns it. [`finish`](Self::finish)
/// waits for the copy and returns the values.
#[must_use = "a started readback gives its values only through `finish`"]
pub struct PendingReadback {
    staging: Buffer,
    state: Arc<AtomicU8>,
    _counted: Allocation,
}

impl PendingReadback {
    /// Whether the copy has finished, or failed, without waiting for it: polls
    /// the device once.
    ///
    /// # Errors
    /// [`ReadbackError::Poll`] when wgpu fails to poll the device.
    pub fn is_ready(&self, context: &WgpuContext) -> Result<bool, ReadbackError> {
        context.poll()?;
        Ok(self.state.load(Ordering::Acquire) != 0)
    }

    /// Waits for the copy to finish and returns the values of the tensor as
    /// they were when the copy ran.
    ///
    /// # Errors
    /// As [`UnifiedTensor::to_vec`].
    pub fn finish(self, context: &WgpuContext) -> Result<Vec<f32>, ReadbackError> {
        let start = Instant::now();
        // Not `poll_until`: work recorded after the copy may still be
        // running, and `poll_until` would mark it finished for the memory
        // tracker and let the pool free buffers it still reads. Advancing the
        // pool cycle only trims buffers whose own submission already completed.
        context.poll_until_done(|| self.state.load(Ordering::Acquire) != 0)?;
        context.release_idle_buffers_after_cycle();
        if self.state.load(Ordering::Acquire) == MAP_FAILED {
            return Err(ReadbackError::Map(wgpu::BufferAsyncError));
        }
        let slice = self.staging.slice(..);
        let data = slice.get_mapped_range().map_err(ReadbackError::Range)?;
        let res = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        self.staging.unmap();
        GpuCounters::add_elapsed(&context.counters.readback_nanos, start);
        Ok(res)
    }
}

/// The most bytes [`UnifiedTensor::start_readback_parts`] puts into one
/// staging buffer, unless one part is larger.
const STAGING_LIMIT: u64 = 1 << 30;

/// The staging buffer and the bytes there that a part takes; `None` for an
/// empty part.
type Place = Option<(usize, Range<u64>)>;

/// Puts the byte ranges `sources` into staging buffers, in order, each buffer
/// taking parts while they fit in `limit` bytes. Returns the size of each
/// buffer and the place of each part.
fn staging_layout(sources: &[Range<u64>], limit: u64) -> (Vec<u64>, Vec<Place>) {
    let mut sizes: Vec<u64> = Vec::new();
    let places = sources
        .iter()
        .map(|source| {
            let bytes = source.end.saturating_sub(source.start);
            if bytes == 0 {
                return None;
            }
            if sizes.last().is_none_or(|&used| used + bytes > limit) {
                sizes.push(0);
            }
            let buffer = sizes.len() - 1;
            let at = sizes[buffer];
            sizes[buffer] += bytes;
            Some((buffer, at..at + bytes))
        })
        .collect();
    (sizes, places)
}

/// Staging buffers of finished read-backs, kept for the next one. Making them
/// anew can cost as much as the copy into them, which a read-back that repeats,
/// such as a periodic checkpoint, then saves. A buffer stays, and its host
/// memory with it, until a read-back of its size takes it, one asks for a size
/// that is not here, or the last clone of the pool is dropped.
#[derive(Clone, Default)]
pub struct StagingPool {
    idle: Arc<Mutex<Vec<(Buffer, Allocation)>>>,
}

impl StagingPool {
    /// The bytes of the buffers that wait here for a read-back.
    pub fn idle_bytes(&self) -> u64 {
        self.idle().iter().map(|(buffer, _)| buffer.size()).sum()
    }

    /// A buffer of `size` bytes that waits here. When none does, every waiting
    /// buffer is let go: what is read back has been laid out anew, and buffers
    /// kept for earlier layouts would add up for as long as the run goes on.
    fn take(&self, size: u64) -> Option<(Buffer, Allocation)> {
        let mut idle = self.idle();
        match idle.iter().position(|(buffer, _)| buffer.size() == size) {
            Some(at) => Some(idle.swap_remove(at)),
            None => {
                idle.clear();
                None
            }
        }
    }

    fn idle(&self) -> MutexGuard<'_, Vec<(Buffer, Allocation)>> {
        // The list is whole after a panic elsewhere: entries are only added
        // and removed.
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Copies of parts of tensors to host memory that the GPU has been asked to
/// make, as [`UnifiedTensor::start_readback_parts`] returns them.
#[must_use]
pub struct PendingReadbacks {
    staging: Vec<Staged>,
    parts: Vec<Place>,
    pool: Option<StagingPool>,
}

/// One staging buffer of [`PendingReadbacks`].
struct Staged {
    buffer: Buffer,
    state: Arc<AtomicU8>,
    counted: Allocation,
}

impl PendingReadbacks {
    /// Waits for the copies and returns the values of each part as they were
    /// when the copy ran.
    ///
    /// It can run on another thread while this context goes on recording: it
    /// polls the device about once a millisecond. As that thread is not the
    /// one that trains, the wait is counted neither as GPU wait nor as
    /// readback time.
    ///
    /// # Errors
    /// As [`UnifiedTensor::to_vec`].
    pub fn finish(self, context: &WgpuContext) -> Result<Vec<Vec<f32>>, ReadbackError> {
        let mapped = |staged: &Staged| staged.state.load(Ordering::Acquire);
        if !self.staging.is_empty() {
            context.poll_beside(|| self.staging.iter().all(|s| mapped(s) != 0))?;
        }
        if self.staging.iter().any(|s| mapped(s) == MAP_FAILED) {
            return Err(ReadbackError::Map(wgpu::BufferAsyncError));
        }
        let views = self
            .staging
            .iter()
            .map(|s| s.buffer.slice(..).get_mapped_range())
            .collect::<Result<Vec<_>, _>>()
            .map_err(ReadbackError::Range)?;
        let values = self
            .parts
            .iter()
            .map(|part| match part {
                Some((buffer, bytes)) => {
                    let view: &[u8] = &views[*buffer];
                    bytemuck::cast_slice(&view[bytes.start as usize..bytes.end as usize]).to_vec()
                }
                None => Vec::new(),
            })
            .collect();
        drop(views);
        for staged in &self.staging {
            staged.buffer.unmap();
        }
        if let Some(pool) = &self.pool {
            let handed_back = self.staging.into_iter().map(|s| (s.buffer, s.counted));
            pool.idle().extend(handed_back);
        }
        Ok(values)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        staging_layout, upload_len, widen_f16_words, write_stored_transposed, write_transposed,
        DType, StoredFloat,
    };

    #[test]
    fn readback_parts_share_a_staging_buffer_up_to_the_limit() {
        let (sizes, places) = staging_layout(&[0..8, 4..4, 8..16, 4..8, 0..40], 16);
        assert_eq!(sizes, [16, 4, 40]);
        assert_eq!(
            places,
            [
                Some((0, 0..8)),
                None,
                Some((0, 8..16)),
                Some((1, 0..4)),
                Some((2, 0..40))
            ]
        );
    }

    /// The bytes the model builder uploaded for a transposed linear weight
    /// before `from_f32_transposed`: a transposed f32 copy, then either its
    /// bytes as `UnifiedTensor::new` sees them or the f16 bytes
    /// `UnifiedTensor::from_f32_as_f16` builds. Kept as the reference.
    fn old_transposed_bytes(src: &[f32], rows: usize, cols: usize, dtype: DType) -> Vec<u8> {
        let mut transposed = vec![0.0; src.len()];
        for row in 0..rows {
            for col in 0..cols {
                transposed[col * rows + row] = src[row * cols + col];
            }
        }
        match dtype {
            DType::FP32 => bytemuck::cast_slice::<f32, u8>(&transposed).to_vec(),
            DType::FP16 => {
                let mut bytes: Vec<u8> = transposed
                    .iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect();
                bytes.resize(bytes.len().next_multiple_of(4).max(4), 0);
                bytes
            }
            DType::Q4 | DType::Q8 => unreachable!("the reference covers f32 and f16 only"),
        }
    }

    /// What `from_fill` hands to `write_transposed`: a zeroed buffer.
    fn new_transposed_bytes(src: &[f32], rows: usize, cols: usize, dtype: DType) -> Vec<u8> {
        let mut out = vec![0u8; upload_len(src.len(), dtype)];
        write_transposed(src, rows, cols, dtype, &mut out);
        out
    }

    fn pseudo_random_bits(n: usize, mut seed: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                f32::from_bits(seed as u32)
            })
            .collect()
    }

    /// Values at and around every special case of the f32 to f16 rounding.
    fn edge_values() -> Vec<f32> {
        let mut v = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001), // signalling NaN, low payload
            f32::from_bits(0x7fc1_2345), // quiet NaN with payload
            f32::from_bits(0xffbf_ffff), // negative NaN, all payload bits
            f32::from_bits(1),           // smallest f32 subnormal
            f32::from_bits(0x007f_ffff), // largest f32 subnormal
            -f32::from_bits(0x0040_0000),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            65504.0, // f16 max
            65519.0, // rounds down to f16 max
            65520.0, // overflows f16 to infinity
            -65520.0,
            1e10,
            2f32.powi(-14),                               // f16 smallest normal
            2f32.powi(-24),                               // f16 smallest subnormal
            2f32.powi(-25), // half of it: a tie, rounds to even (zero)
            f32::from_bits(2f32.powi(-25).to_bits() + 1), // rounds up
            1.0e-9,         // underflows f16 to zero
            -1.0e-9,
            0.1,
            1.0 + 2f32.powi(-11), // tie between two f16 values
            1.0 + 3.0 * 2f32.powi(-11),
            2049.0,
        ];
        // Every f16 value widened to f32, plus its f32 neighbours.
        for bits in (0u16..=u16::MAX).step_by(7) {
            let x = half::f16::from_bits(bits).to_f32();
            v.push(x);
            v.push(f32::from_bits(x.to_bits().wrapping_add(1)));
            v.push(f32::from_bits(x.to_bits().wrapping_sub(1)));
        }
        v
    }

    fn assert_same(src: &[f32], rows: usize, cols: usize) {
        for dtype in [DType::FP32, DType::FP16] {
            let old = old_transposed_bytes(src, rows, cols, dtype);
            let new = new_transposed_bytes(src, rows, cols, dtype);
            assert_eq!(
                old.len(),
                new.len(),
                "{dtype:?} [{rows}, {cols}]: byte length"
            );
            if let Some(i) = old.iter().zip(&new).position(|(a, b)| a != b) {
                panic!("{dtype:?} [{rows}, {cols}]: first differing byte at {i}");
            }
        }
    }

    #[test]
    fn half_edge_cases_widen_exactly() {
        // Smallest normal, smallest subnormal, its negative, both infinities,
        // the two zeros and a NaN, two to a word.
        let bits: [u16; 8] = [
            0x0400, 0x0001, 0x8001, 0x7c00, 0xfc00, 0x0000, 0x8000, 0x7e00,
        ];
        let words: Vec<f32> = bits
            .chunks(2)
            .map(|pair| f32::from_bits(u32::from(pair[0]) | (u32::from(pair[1]) << 16)))
            .collect();
        let got = widen_f16_words(&words, 8);
        assert_eq!(
            got[..5],
            [
                2f32.powi(-14),
                2f32.powi(-24),
                -(2f32.powi(-24)),
                f32::INFINITY,
                f32::NEG_INFINITY
            ]
        );
        assert_eq!(got[5].to_bits(), 0.0_f32.to_bits());
        assert_eq!(got[6].to_bits(), (-0.0_f32).to_bits());
        assert!(got[7].is_nan());
    }

    #[test]
    fn packed_half_words_widen_to_their_values_without_the_padding() {
        // 1.0, -2.0, 0.5, 65504, 3.140625 and a zero pad, two to a word with
        // the first value in the low half.
        let words: Vec<f32> = [0xc000_3c00_u32, 0x7bff_3800, 0x0000_4248]
            .map(f32::from_bits)
            .to_vec();
        assert_eq!(
            widen_f16_words(&words, 5),
            [1.0, -2.0, 0.5, 65504.0, 3.140_625]
        );
        assert_eq!(widen_f16_words(&words, 2), [1.0, -2.0]);
    }

    #[test]
    fn transposed_bytes_match_the_old_three_step_upload() {
        for (rows, cols) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (2, 3),
            (3, 2),
            (5, 5),
            (17, 33),
            (64, 48),
            // Several bands and tiles, with a part-filled last one of each.
            (65, 129),
            (129, 65),
            (1, 200),
            (200, 1),
            (150, 257),
        ] {
            let src = pseudo_random_bits(rows * cols, (rows * 131 + cols) as u64);
            assert_same(&src, rows, cols);
        }
    }

    #[test]
    fn transposed_bytes_match_on_edge_values() {
        let mut values = edge_values();
        // A whole number of rows of 13 (odd, so f16 rows end mid-word).
        while !values.len().is_multiple_of(13) {
            values.push(-0.0);
        }
        let rows = values.len() / 13;
        assert_same(&values, rows, 13);
        assert_same(&values, 13, rows);
        assert_same(&values, 1, values.len());
    }

    /// Compares `write_stored_transposed` with widening to f32, as the loader
    /// does, and `write_transposed`.
    fn assert_stored_same(src: &[u8], stored: StoredFloat, rows: usize, cols: usize) {
        let wide: Vec<f32> = match stored {
            StoredFloat::F32 => (src.as_chunks::<4>().0.iter())
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            StoredFloat::F16 => (src.as_chunks::<2>().0.iter())
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect(),
            StoredFloat::BF16 => (src.as_chunks::<2>().0.iter())
                .map(|b| half::bf16::from_le_bytes(*b).to_f32())
                .collect(),
        };
        let want = new_transposed_bytes(&wide, rows, cols, DType::FP16);
        let mut got = vec![0u8; want.len()];
        write_stored_transposed(src, stored, rows, cols, &mut got);
        if let Some(i) = want.iter().zip(&got).position(|(a, b)| a != b) {
            panic!("{stored:?} [{rows}, {cols}]: first differing byte at {i}");
        }
    }

    #[test]
    fn stored_values_transpose_to_the_bytes_of_the_widened_ones() {
        for (rows, cols) in [
            (0, 5),
            (1, 1),
            (1, 200),
            (200, 1),
            (64, 64),
            (65, 129),
            (129, 65),
            (150, 257),
        ] {
            for stored in [StoredFloat::F32, StoredFloat::F16, StoredFloat::BF16] {
                let bits = pseudo_random_bits(rows * cols, (rows * 131 + cols) as u64);
                let src: Vec<u8> = bits
                    .iter()
                    .flat_map(|v| v.to_le_bytes()[..stored.size()].to_vec())
                    .collect();
                assert_stored_same(&src, stored, rows, cols);
            }
        }
        let every: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        assert_stored_same(&every, StoredFloat::F16, 256, 256);
        assert_stored_same(&every, StoredFloat::BF16, 256, 256);
        let edges: Vec<u8> = edge_values().iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_stored_same(&edges, StoredFloat::F32, 1, edges.len() / 4);
    }

    #[test]
    fn empty_and_odd_sized_uploads_are_padded_like_from_f32_as_f16() {
        assert_eq!(upload_len(0, DType::FP16), 4);
        assert_eq!(upload_len(1, DType::FP16), 4);
        assert_eq!(upload_len(3, DType::FP16), 8);
        assert_eq!(upload_len(4, DType::FP16), 8);
        assert_eq!(upload_len(0, DType::FP32), 0);
        assert_eq!(upload_len(3, DType::FP32), 12);
        assert_same(&[], 0, 0);
        assert_same(&[], 0, 5);
        assert_same(&[1.5], 1, 1);
        assert_same(&[1.5, -2.0, 3.25], 1, 3);
    }

    #[test]
    fn f32_to_f16_bytes_matches_sequential_for_small_odd_and_parallel_sizes() {
        for len in [0usize, 1, 3, 64, 150_003] {
            let src = pseudo_random_bits(len, len as u64 + 7);
            let got = super::f32_to_f16_bytes(&src);
            let mut want: Vec<u8> = src
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect();
            want.resize(want.len().next_multiple_of(4).max(4), 0);
            assert_eq!(got, want, "len={len}");
        }
    }

    #[test]
    fn transpose_puts_columns_first() {
        let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = new_transposed_bytes(&src, 2, 3, DType::FP32);
        let values: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect();
        assert_eq!(values, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    #[allow(clippy::unwrap_used)]
    fn read_many_prefixes_clamps_and_aligns_each_tensor() {
        let ctx = pollster::block_on(crate::WgpuContext::new());
        let a_vals = [1.0f32, -2.5, 3.25, 4.0];
        let b_vals = [10.0f32, 20.0, 30.0];
        let a = super::UnifiedTensor::new(&ctx, &a_vals, &[4]);
        let b = super::UnifiedTensor::new(&ctx, &b_vals, &[3]);
        let out = pollster::block_on(super::UnifiedTensor::read_many_prefixes(
            &ctx,
            &[(&a, 0), (&a, 6), (&b, 8), (&b, usize::MAX)],
        ))
        .unwrap();
        let a_bytes: &[u8] = bytemuck::cast_slice(&a_vals);
        let b_bytes: &[u8] = bytemuck::cast_slice(&b_vals);
        assert!(out[0].is_empty());
        assert_eq!(out[1], &a_bytes[..6]);
        assert_eq!(out[2], &b_bytes[..8]);
        assert_eq!(out[3], b_bytes);
        let empty =
            pollster::block_on(super::UnifiedTensor::read_many_prefixes(&ctx, &[])).unwrap();
        assert!(empty.is_empty());
    }
}
