//! Saving the state of a sequence and putting it back, so that a prompt prefix
//! that was run once can be loaded instead of run again.
//!
//! A step reads these pieces of state, and only these: the position, the
//! convolution inputs and recurrent matrices of the Gated DeltaNet layers with
//! the updates that wait beside the matrices, the
//! n-gram hash history and convolution inputs of the n-gram layers, and for
//! each full-attention layer the keys and values of the cache and the keys of
//! the sparse indexer. The hyper-connection streams are rebuilt from the token
//! in every step, and the expert slots, the read-ahead and the tallies change
//! the speed but not the logits.

use super::{Mixer, Qwen4Model};
use crate::qwen4::{GatedDeltaNet, Qwen4Error};
use ferrotensor_backend::{DeltaList, UnifiedTensor, WgpuContext};
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"FQ4STATE";
/// Version 2 adds the waiting updates of the Gated DeltaNet layers. A file of
/// version 1 has none and still loads.
const VERSION: u32 = 2;
const TRAILER: &[u8; 4] = b"END!";

fn fail(what: &str, e: impl std::fmt::Display) -> Qwen4Error {
    Qwen4Error(format!("{what}: {e}"))
}

fn put(out: &mut dyn Write, bytes: &[u8]) -> Result<(), Qwen4Error> {
    out.write_all(&(bytes.len() as u64).to_le_bytes())
        .and_then(|()| out.write_all(bytes))
        .map_err(|e| fail("saving the state", e))
}

fn get_u64(input: &mut dyn Read) -> Result<u64, Qwen4Error> {
    let mut word = [0u8; 8];
    input
        .read_exact(&mut word)
        .map_err(|e| fail("reading the state", e))?;
    Ok(u64::from_le_bytes(word))
}

/// One section of the file: its length, which must be `expect`, and its bytes,
/// read into `buf` so callers can reuse one allocation across sections.
fn read_section(input: &mut dyn Read, expect: usize, buf: &mut Vec<u8>) -> Result<(), Qwen4Error> {
    let len = get_u64(input)?;
    if len != expect as u64 {
        return Err(Qwen4Error(format!(
            "the saved state has a section of {len} bytes where this model needs {expect}"
        )));
    }
    buf.resize(expect, 0);
    input
        .read_exact(buf)
        .map_err(|e| fail("reading the state", e))
}

/// Adds `tensor` to `parts` with its first `bytes` bytes, up to a whole word
/// and no more than the buffer holds.
fn add<'a>(parts: &mut Vec<(&'a UnifiedTensor, usize)>, tensor: &'a UnifiedTensor, bytes: usize) {
    let size = usize::try_from(tensor.size_in_bytes()).unwrap_or(usize::MAX);
    parts.push((tensor, bytes.saturating_add(3).min(size) / 4 * 4));
}

impl Qwen4Model {
    /// The Gated DeltaNet layers in order.
    fn linear_layers(&self) -> impl Iterator<Item = &GatedDeltaNet> {
        self.layers.iter().filter_map(|layer| match &layer.mixer {
            Mixer::Linear(gdn) => Some(gdn.as_ref()),
            Mixer::Attention(_) => None,
        })
    }

    /// The tensors that hold the state of `pos` tokens, each with the bytes
    /// from the start of its buffer that the state needs: the whole of a
    /// recurrent state, the first `pos` rows of a cache.
    fn state_parts(&self, pos: usize) -> Vec<(&UnifiedTensor, usize)> {
        let config = &self.config;
        let cache_row = config.kv_heads * config.head_dim * 2;
        let mut parts = Vec::new();
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                add(&mut parts, ple.conv_state(), usize::MAX);
            }
            match &layer.mixer {
                Mixer::Linear(gdn) => {
                    for tensor in gdn.state_tensors() {
                        add(&mut parts, tensor, usize::MAX);
                    }
                }
                Mixer::Attention(a) => {
                    add(&mut parts, &a.k_cache, pos * cache_row);
                    add(&mut parts, &a.v_cache, pos * cache_row);
                    if let Some(ix) = &a.indexer {
                        add(&mut parts, &ix.krows, usize::MAX);
                        let rows = pos.div_ceil(ix.shape.group);
                        add(&mut parts, &ix.keys, rows * ix.shape.head_dim * 4);
                    }
                }
            }
        }
        parts
    }

    /// Writes the state after the tokens run so far to `out`.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when a tensor cannot be read back, when the write
    /// fails, or when the draft head is loaded (its state is not saved).
    pub fn save_state(&self, ctx: &WgpuContext, out: &mut dyn Write) -> Result<(), Qwen4Error> {
        self.no_open_pass()?;
        if self.mtp.is_some() {
            return Err(Qwen4Error(
                "the state of a model with the draft head is not saved".to_owned(),
            ));
        }
        out.write_all(MAGIC)
            .and_then(|()| out.write_all(&VERSION.to_le_bytes()))
            .map_err(|e| fail("saving the state", e))?;
        put(out, &(self.pos as u64).to_le_bytes())?;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                #[cfg(target_endian = "little")]
                put(out, bytemuck::cast_slice(ple.hasher().history()))?;
                #[cfg(not(target_endian = "little"))]
                {
                    let history: Vec<u8> = ple
                        .hasher()
                        .history()
                        .iter()
                        .flat_map(|t| t.to_le_bytes())
                        .collect();
                    put(out, &history)?;
                }
            }
        }
        let parts = self.state_parts(self.pos);
        let payloads = pollster::block_on(UnifiedTensor::read_many_prefixes(ctx, &parts))
            .map_err(|e| fail("reading state tensors", e))?;
        for bytes in &payloads {
            put(out, bytes)?;
        }
        for gdn in self.linear_layers() {
            let list = gdn.updates().filter(|list| list.pending() > 0);
            let waiting = list.map_or(0, DeltaList::pending) as u64;
            put(out, &waiting.to_le_bytes())?;
            if let Some(list) = list {
                let size = usize::try_from(list.tensor().size_in_bytes())
                    .map_err(|e| fail("saving the state", e))?;
                let part = [(list.tensor(), size)];
                let read = pollster::block_on(UnifiedTensor::read_many_prefixes(ctx, &part))
                    .map_err(|e| fail("reading a tensor", e))?;
                for bytes in read {
                    put(out, &bytes)?;
                }
            }
        }
        out.write_all(TRAILER)
            .map_err(|e| fail("saving the state", e))
    }

    /// Replaces the state with one that [`save_state`](Self::save_state)
    /// wrote, and returns its position. The file must come from a model of the
    /// same shape; the weights are not checked here.
    ///
    /// # Errors
    /// A [`Qwen4Error`] when the file is cut, has another shape, or holds more
    /// tokens than the model has positions. The state is then partly
    /// replaced: call [`reset`](Self::reset).
    pub fn load_state(
        &mut self,
        ctx: &WgpuContext,
        input: &mut dyn Read,
    ) -> Result<usize, Qwen4Error> {
        if self.mtp.is_some() {
            return Err(Qwen4Error(
                "the state of a model with the draft head is not loaded".to_owned(),
            ));
        }
        let mut head = [0u8; 12];
        input
            .read_exact(&mut head)
            .map_err(|e| fail("reading the state", e))?;
        let version = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
        if &head[..8] != MAGIC || !(1..=VERSION).contains(&version) {
            return Err(Qwen4Error("not a saved Qwen4 state of this version".into()));
        }
        let mut buf = Vec::new();
        read_section(input, 8, &mut buf)?;
        let pos = u64::from_le_bytes(
            buf.as_slice()
                .try_into()
                .map_err(|_| Qwen4Error("the position is not 8 bytes".to_owned()))?,
        );
        let pos = usize::try_from(pos)
            .ok()
            .filter(|&p| p <= self.positions)
            .ok_or_else(|| {
                Qwen4Error(format!(
                    "the saved state holds {pos} tokens; the model has {} positions",
                    self.positions
                ))
            })?;
        // The state is replaced whole, so the undo of an open pass is void.
        self.wide = None;
        self.wide_span = None;
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                let size = ple.hasher().history().len() * 4;
                read_section(input, size, &mut buf)?;
                let history: Vec<u32> = buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| u32::from_le_bytes(*b))
                    .collect();
                ple.hasher_mut().set_history(&history)?;
            }
        }
        for (tensor, bytes) in self.state_parts(pos) {
            read_section(input, bytes, &mut buf)?;
            tensor.write_data(ctx, &buf);
        }
        for gdn in self.linear_layers() {
            let mut waiting = [0u8; 8];
            if version >= 2 {
                read_section(input, 8, &mut buf)?;
                waiting.copy_from_slice(&buf);
            }
            let waiting = usize::try_from(u64::from_le_bytes(waiting))
                .map_err(|e| fail("reading the state", e))?;
            match gdn.updates() {
                Some(list) => {
                    if waiting > 0 {
                        let size = usize::try_from(list.tensor().size_in_bytes())
                            .map_err(|e| fail("reading the state", e))?;
                        read_section(input, size, &mut buf)?;
                        list.tensor().write_data(ctx, &buf);
                    }
                    list.restore(waiting)?;
                }
                None if waiting > 0 => {
                    return Err(Qwen4Error(
                        "the saved state has waiting updates, which this device cannot run".into(),
                    ));
                }
                None => {}
            }
        }
        let mut trailer = [0u8; 4];
        input
            .read_exact(&mut trailer)
            .map_err(|e| fail("reading the state", e))?;
        if &trailer != TRAILER {
            return Err(Qwen4Error(
                "the saved state does not end where it should".into(),
            ));
        }
        self.pos = pos;
        Ok(pos)
    }
}
