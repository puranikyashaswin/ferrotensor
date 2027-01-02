//! The n-gram embedding layer ("PLE") of Qwen4: hashed token n-grams select
//! rows of a large host table, and the rows are gated into every residual
//! stream.
//!
//! The table of the real model is about 40 GB, so it never goes to the GPU.
//! The host reads the 16 rows a token needs through [`NgramRows`] and uploads
//! only those.

use super::{expect_len, vector, Proj, Qwen4Error};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(SPLITMIX_GAMMA);
    let value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    let value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    (value ^ (value >> 31)) & MASK64
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3u64;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The `count`-th prime after `start`.
fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

/// The sizes and hash constants of the n-gram layer, from the model config.
#[derive(Debug, Clone, PartialEq)]
pub struct NgramConfig {
    /// `vocab_size`.
    pub vocab: usize,
    /// `ngram_size`; the layer hashes 2-grams up to this size.
    pub ngram_size: usize,
    /// `heads_per_ngram`.
    pub heads_per_ngram: usize,
    /// `seed`.
    pub seed: u64,
    /// The first of `eos_token_id`; it ends a segment and fills missing context.
    pub eos: u32,
    /// Position of this layer in `ple_layer_ids`.
    pub ple_index: usize,
    /// `ngram_vocab_size_base`.
    pub vocab_base: usize,
    /// `make_ngram_vocab_size_divisible_by`.
    pub vocab_divisor: usize,
    /// `ple_embed_dim`, the width of the concatenated rows.
    pub embed_dim: usize,
    /// Width of one residual stream.
    pub hidden: usize,
    /// `hc_count`.
    pub streams: usize,
    /// `ple_conv_kernel_size`.
    pub conv_taps: usize,
    /// `rms_norm_eps`.
    pub eps: f32,
}

impl NgramConfig {
    /// The settings of the n-gram layer that runs before layer `layer`.
    #[must_use]
    pub fn from_model(
        config: &ferrotensor_loader::qwen4_config::Qwen4Config,
        layer: usize,
    ) -> Self {
        let ple_index = config
            .ple_layer_ids
            .iter()
            .position(|&id| id == layer + 1)
            .unwrap_or(0);
        Self {
            vocab: config.vocab,
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            seed: config.seed,
            eos: config.eos,
            ple_index,
            vocab_base: config.ngram_vocab_base,
            vocab_divisor: config.ngram_vocab_divisor,
            embed_dim: config.ple_embed_dim,
            hidden: config.hidden,
            streams: config.hc_streams,
            conv_taps: config.ple_conv_taps,
            eps: config.eps,
        }
    }

    /// Hash heads: `heads_per_ngram` for each n-gram size from 2 to `ngram_size`.
    pub fn heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Width of one table row.
    pub fn row_dim(&self) -> usize {
        self.embed_dim / self.heads().max(1)
    }
}

/// Turns a token stream into table row ids, as `Qwen4MoeTextNGramEmbedding`
/// does, one token at a time.
#[derive(Debug, Clone)]
pub struct NgramHasher {
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: u32,
    multipliers: Vec<i64>,
    head_vocab: Vec<i64>,
    head_offsets: Vec<i64>,
    padded_rows: usize,
    history: Vec<u32>,
}

impl NgramHasher {
    /// Builds the multipliers, the prime head sizes and their offsets.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] for an n-gram size under 2, no heads, or an
    /// embedding width the heads do not divide.
    pub fn new(config: &NgramConfig) -> Result<Self, Qwen4Error> {
        let heads = config.heads();
        if config.ngram_size < 2
            || config.heads_per_ngram == 0
            || !config.embed_dim.is_multiple_of(heads)
            || config.vocab == 0
            || config.vocab_divisor == 0
        {
            return Err(Qwen4Error(format!(
                "n-gram layer: ngram_size {}, {} heads per size and embed_dim {} do not fit",
                config.ngram_size, config.heads_per_ngram, config.embed_dim
            )));
        }
        let multiplier_max = (i64::MAX as u64) / config.vocab as u64;
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = config.seed.wrapping_add(PRIME_1 * config.ple_index as u64);
        let multipliers = (0..config.ngram_size)
            .map(|index| {
                let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
                (2 * (splitmix64(value) % half_bound) + 1) as i64
            })
            .collect();
        let mut head_vocab = Vec::with_capacity(heads);
        let mut head_offsets = Vec::with_capacity(heads);
        let mut total = 0i64;
        for head in 0..heads {
            let global = config.ple_index * heads + head;
            let size = nth_prime_after(config.vocab_base as u64 - 1, global + 1) as i64;
            head_vocab.push(size);
            head_offsets.push(total);
            total += size;
        }
        let padded_rows = (total as usize).div_ceil(config.vocab_divisor) * config.vocab_divisor;
        let mut hasher = Self {
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            eos: config.eos,
            multipliers,
            head_vocab,
            head_offsets,
            padded_rows,
            history: Vec::new(),
        };
        hasher.reset();
        Ok(hasher)
    }

    /// Forgets the earlier tokens: the context before a sequence is all EOS.
    pub fn reset(&mut self) {
        self.history = vec![self.eos; self.ngram_size - 1];
    }

    /// The last `ngram_size - 1` tokens the hasher has seen (EOS before the
    /// first token).
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Puts back a history that [`history`](Self::history) returned.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when `history` does not have `ngram_size - 1`
    /// tokens.
    pub fn set_history(&mut self, history: &[u32]) -> Result<(), Qwen4Error> {
        if history.len() != self.ngram_size - 1 {
            return Err(Qwen4Error(format!(
                "the n-gram history has {} tokens, the layer keeps {}",
                history.len(),
                self.ngram_size - 1
            )));
        }
        self.history = history.to_vec();
        Ok(())
    }

    /// The hash multiplier of each n-gram position.
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }

    /// The prime size of each head's slice of the table.
    pub fn head_vocab_sizes(&self) -> &[i64] {
        &self.head_vocab
    }

    /// The first row of each head's slice.
    pub fn head_offsets(&self) -> &[i64] {
        &self.head_offsets
    }

    /// Rows of the table, after padding to the divisor.
    pub fn padded_rows(&self) -> usize {
        self.padded_rows
    }

    /// The row ids of `token`, one per head, and the token joins the history.
    ///
    /// A position back in the history counts only when no EOS lies between it
    /// and `token`; otherwise it reads as EOS.
    pub fn next_ids(&mut self, token: u32) -> Vec<usize> {
        let mut ids = Vec::with_capacity((self.ngram_size - 1) * self.heads_per_ngram);
        self.next_ids_into(token, &mut ids);
        ids
    }

    /// Writes the row ids of `token` into `out` (cleared first) and advances
    /// the history without heap allocation.
    pub fn next_ids_into(&mut self, token: u32, out: &mut Vec<usize>) {
        out.clear();
        let context = self.ngram_size - 1;
        let mut mixed = i64::from(token).wrapping_mul(self.multipliers[0]);
        let mut seen_eos = false;
        for back in 1..self.ngram_size {
            let prev = self.history[context - back];
            if prev == self.eos {
                seen_eos = true;
            }
            let value = if seen_eos { self.eos } else { prev };
            mixed ^= i64::from(value).wrapping_mul(self.multipliers[back]);
            let first = (back - 1) * self.heads_per_ngram;
            for head in first..first + self.heads_per_ngram {
                let id = mixed.rem_euclid(self.head_vocab[head]) + self.head_offsets[head];
                out.push(id as usize);
            }
        }
        self.history.copy_within(1.., 0);
        self.history[context - 1] = token;
    }
}

/// A source of table rows, so the table can stay on the host or on disk.
pub trait NgramRows {
    /// Rows the table holds.
    fn rows(&self) -> usize;
    /// Values per row.
    fn dim(&self) -> usize;
    /// Writes row `row` as f32 into `out`, which holds `dim()` values.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the row does not exist.
    fn read_row(&self, row: usize, out: &mut [f32]) -> Result<(), Qwen4Error>;
    /// Writes the rows `rows` one after the other into `out`, which holds
    /// `dim()` values for each. A table on a disk overrides this to read them
    /// at the same time.
    ///
    /// # Errors
    /// As [`read_row`](Self::read_row).
    fn read_rows(&self, rows: &[usize], out: &mut [f32]) -> Result<(), Qwen4Error> {
        for (&row, out) in rows.iter().zip(out.chunks_exact_mut(self.dim())) {
            self.read_row(row, out)?;
        }
        Ok(())
    }
}

/// A table held in memory as f32.
pub struct VecRows {
    data: Vec<f32>,
    dim: usize,
}

impl VecRows {
    /// `data` holds consecutive rows of `dim` values.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when `data` is not a whole number of rows.
    pub fn new(data: Vec<f32>, dim: usize) -> Result<Self, Qwen4Error> {
        if dim == 0 || !data.len().is_multiple_of(dim) {
            return Err(Qwen4Error(format!(
                "n-gram table: {} values are not rows of {dim}",
                data.len()
            )));
        }
        Ok(Self { data, dim })
    }
}

impl NgramRows for VecRows {
    fn rows(&self) -> usize {
        self.data.len() / self.dim
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize, out: &mut [f32]) -> Result<(), Qwen4Error> {
        let start = row * self.dim;
        let source = self
            .data
            .get(start..start + self.dim)
            .ok_or_else(|| Qwen4Error(format!("n-gram table has no row {row}")))?;
        out.copy_from_slice(source);
        Ok(())
    }
}

/// A byte range of an owner of bytes, such as a memory-mapped file.
#[derive(Clone)]
pub struct ByteSlice {
    owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
    range: Range<usize>,
}

impl ByteSlice {
    /// The `range` of the bytes of `owner`.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the range lies outside the bytes.
    pub fn new(
        owner: Arc<dyn AsRef<[u8]> + Send + Sync>,
        range: Range<usize>,
    ) -> Result<Self, Qwen4Error> {
        if range.start > range.end || range.end > (*owner).as_ref().len() {
            return Err(Qwen4Error(format!(
                "byte range {range:?} is outside the data"
            )));
        }
        Ok(Self { owner, range })
    }

    fn bytes(&self) -> &[u8] {
        &(*self.owner).as_ref()[self.range.clone()]
    }
}

/// A table split over bf16 shards of `rows_per_shard` rows each, read in
/// place from their bytes. A memory-mapped file keeps the shards on disk
/// until a row is read.
pub struct ShardedBf16Rows {
    shards: Vec<ByteSlice>,
    rows_per_shard: usize,
    dim: usize,
}

impl ShardedBf16Rows {
    /// # Errors
    /// Returns a [`Qwen4Error`] when a shard is not `rows_per_shard * dim`
    /// bf16 values long.
    pub fn new(
        shards: Vec<ByteSlice>,
        rows_per_shard: usize,
        dim: usize,
    ) -> Result<Self, Qwen4Error> {
        for (index, shard) in shards.iter().enumerate() {
            if shard.bytes().len() != rows_per_shard * dim * 2 {
                return Err(Qwen4Error(format!(
                    "n-gram shard {index} has {} bytes, expected {}",
                    shard.bytes().len(),
                    rows_per_shard * dim * 2
                )));
            }
        }
        Ok(Self {
            shards,
            rows_per_shard,
            dim,
        })
    }
}

impl NgramRows for ShardedBf16Rows {
    fn rows(&self) -> usize {
        self.shards.len() * self.rows_per_shard
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_row(&self, row: usize, out: &mut [f32]) -> Result<(), Qwen4Error> {
        let shard = self
            .shards
            .get(row / self.rows_per_shard)
            .ok_or_else(|| Qwen4Error(format!("n-gram table has no row {row}")))?;
        let start = (row % self.rows_per_shard) * self.dim * 2;
        let bytes = &shard.bytes()[start..start + self.dim * 2];
        for (value, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
        }
        Ok(())
    }
}

/// Host copies of the layer's weights in the checkpoint's layout, as f32.
#[derive(Debug, Clone, Copy)]
pub struct NgramPleWeights<'a> {
    /// `key_proj.weight`, `[streams * hidden, embed_dim]`.
    pub key_proj: &'a [f32],
    /// `value_proj.weight`, `[hidden, embed_dim]`.
    pub value_proj: &'a [f32],
    /// `norm_key.weight`, `[streams * hidden]`.
    pub norm_key: &'a [f32],
    /// `norm_query.weight`, `[streams * hidden]`.
    pub norm_query: &'a [f32],
    /// `norm_conv.weight`, `[streams * hidden]`.
    pub norm_conv: &'a [f32],
    /// `conv1d.weight`, `[streams * hidden, 1, conv_taps]`.
    pub conv1d: &'a [f32],
}

/// What decides how much of a looked-up row each residual stream takes: the projections of
/// the row to a key and a value, and the norms of the key, the query and the gated value.
pub(super) struct NgramGate {
    /// `[streams * hidden, embed_dim]`.
    pub(super) key_proj: Proj,
    /// `[hidden, embed_dim]`.
    pub(super) value_proj: Proj,
    pub(super) norm_key: UnifiedTensor,
    pub(super) norm_query: UnifiedTensor,
    pub(super) norm_conv: UnifiedTensor,
}

impl NgramGate {
    /// The gated values of `rows` tokens with the looked-up rows `embedding`, and the same
    /// normed for the convolution.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a kernel refuses the sizes.
    pub(super) fn apply(
        &self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        config: &NgramConfig,
        (embedding, hidden_streams): (&UnifiedTensor, &UnifiedTensor),
        rows: usize,
    ) -> Result<(UnifiedTensor, UnifiedTensor), Qwen4Error> {
        let (hidden, streams, eps) = (config.hidden, config.streams, config.eps);
        let total = hidden * streams;
        let normed = |x: &UnifiedTensor, weight: &UnifiedTensor| {
            let out = UnifiedTensor::empty(ctx, &[rows, total]);
            engine
                .group_rms_norm(ctx, x, weight, &out, (hidden, streams), eps)
                .map(|()| out)
        };
        let key = self.key_proj.forward_rows(ctx, engine, embedding, rows);
        let key_normed = normed(&key, &self.norm_key)?;
        let value = self.value_proj.forward_rows(ctx, engine, embedding, rows);
        let query_normed = normed(hidden_streams, &self.norm_query)?;

        let gate = UnifiedTensor::empty(ctx, &[rows, streams]);
        engine.ple_gate(
            ctx,
            (&key_normed, &query_normed),
            &gate,
            (hidden, streams),
            (hidden as f32).sqrt(),
        )?;
        let gate_sigmoid = UnifiedTensor::empty(ctx, &[rows, streams]);
        engine.sigmoid(ctx, &gate, &gate_sigmoid);
        let gated = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.group_scale(ctx, (&value, &gate_sigmoid), &gated, (hidden, streams), 1.0)?;
        let gated_normed = normed(&gated, &self.norm_conv)?;
        Ok((gated, gated_normed))
    }
}

/// The n-gram layer of one decoder layer, with its hash history and the
/// state of its dilated convolution.
pub struct NgramPle {
    config: NgramConfig,
    hasher: NgramHasher,
    rows: Box<dyn NgramRows + Send>,
    gate: NgramGate,
    conv_weight: UnifiedTensor,
    conv_state: UnifiedTensor,
    /// The row ids of a coming token and their rows, from
    /// [`prepare`](Self::prepare).
    prepared: VecDeque<(Vec<usize>, Vec<f32>)>,
}

impl NgramPle {
    /// # Errors
    /// Returns a [`Qwen4Error`] when a weight has the wrong length, the table
    /// rows have the wrong width, or the table has fewer rows than the hash
    /// can reach.
    pub fn new(
        ctx: &WgpuContext,
        config: NgramConfig,
        weights: NgramPleWeights<'_>,
        rows: Box<dyn NgramRows + Send>,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let hasher = NgramHasher::new(&config)?;
        let total = config.hidden * config.streams;
        if rows.dim() != config.row_dim() || rows.rows() < hasher.padded_rows() {
            return Err(Qwen4Error(format!(
                "n-gram table has {} rows of {}, expected at least {} rows of {}",
                rows.rows(),
                rows.dim(),
                hasher.padded_rows(),
                config.row_dim()
            )));
        }
        expect_len("norm_key", weights.norm_key, total)?;
        expect_len("norm_query", weights.norm_query, total)?;
        expect_len("norm_conv", weights.norm_conv, total)?;
        expect_len("conv1d", weights.conv1d, total * config.conv_taps)?;
        let dilation = config.ngram_size;
        let state_rows = (config.conv_taps - 1) * dilation;
        Ok(Self {
            gate: NgramGate {
                key_proj: Proj::new(
                    ctx,
                    "key_proj",
                    weights.key_proj,
                    (total, config.embed_dim),
                    1.0,
                    f16,
                )?,
                value_proj: Proj::new(
                    ctx,
                    "value_proj",
                    weights.value_proj,
                    (config.hidden, config.embed_dim),
                    1.0,
                    f16,
                )?,
                norm_key: vector(ctx, weights.norm_key),
                norm_query: vector(ctx, weights.norm_query),
                norm_conv: vector(ctx, weights.norm_conv),
            },
            conv_weight: UnifiedTensor::new(ctx, weights.conv1d, &[total, config.conv_taps]),
            conv_state: UnifiedTensor::zeros(ctx, &[state_rows, total]),
            hasher,
            rows,
            config,
            prepared: VecDeque::new(),
        })
    }

    /// Starts a new sequence: clears the hash history and the conv state.
    pub fn reset(&mut self, ctx: &WgpuContext) {
        self.hasher.reset();
        let bytes = vec![0u8; self.conv_state.shape.iter().product::<usize>() * 4];
        self.conv_state.write_data(ctx, &bytes);
    }

    /// The hasher, for checking row ids.
    pub fn hasher(&self) -> &NgramHasher {
        &self.hasher
    }

    /// The hasher, to put back its history.
    pub(crate) fn hasher_mut(&mut self) -> &mut NgramHasher {
        &mut self.hasher
    }

    /// The inputs of the dilated convolution that the layer keeps between tokens.
    pub(crate) fn conv_state(&self) -> &UnifiedTensor {
        &self.conv_state
    }

    /// Reads the table rows that `tokens` need when they come next, for
    /// [`embed_rows`](Self::embed_rows) to find. The hash history stays as it
    /// is, so other tokens may still come instead.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the table lacks a row.
    pub fn prepare(&mut self, tokens: &[u32]) -> Result<(), Qwen4Error> {
        self.prepared.clear();
        let mut hasher = self.hasher.clone();
        let ids: Vec<Vec<usize>> = tokens.iter().map(|&t| hasher.next_ids(t)).collect();
        // All in one call, which reads them side by side.
        let rows = self.read(&ids.concat())?;
        let mut rest = rows.as_slice();
        for ids in ids {
            let (own, others) = rest.split_at(ids.len() * self.config.row_dim());
            rest = others;
            self.prepared.push_back((ids, own.to_vec()));
        }
        Ok(())
    }

    fn read(&self, ids: &[usize]) -> Result<Vec<f32>, Qwen4Error> {
        let mut rows = vec![0.0f32; ids.len() * self.config.row_dim()];
        self.rows.read_rows(ids, &mut rows)?;
        Ok(rows)
    }

    /// Reads the table rows of `token` and advances the hash history.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the table lacks a row.
    pub fn embed_rows(&mut self, token: u32) -> Result<(Vec<usize>, Vec<f32>), Qwen4Error> {
        let ids = self.hasher.next_ids(token);
        if let Some((prepared, rows)) = self.prepared.pop_front() {
            if prepared == ids {
                return Ok((ids, rows));
            }
            // Another token came: the rows after it are of its past.
            self.prepared.clear();
        }
        let rows = self.read(&ids)?;
        Ok((ids, rows))
    }

    /// Runs `tokens` in order: `hidden_streams` is the `[tokens, streams *
    /// hidden]` input of the decoder layer, one row per token, and the result
    /// is that input plus the layer's output.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the table lacks a row or a kernel refuses
    /// its sizes.
    pub fn apply(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        hidden_streams: &UnifiedTensor,
        tokens: &[u32],
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let NgramConfig {
            hidden,
            streams,
            conv_taps,
            ngram_size,
            ..
        } = self.config;
        let total = hidden * streams;
        let rows = tokens.len();
        let dim = self.config.row_dim();
        let embed_dim = self.config.embed_dim;
        let mut embedding = vec![0.0f32; rows * embed_dim];
        let mut ids = Vec::with_capacity(self.config.heads());
        for (row, &token) in tokens.iter().enumerate() {
            self.hasher.next_ids_into(token, &mut ids);
            let row_out = &mut embedding[row * embed_dim..(row + 1) * embed_dim];
            for (&id, out) in ids.iter().zip(row_out.chunks_exact_mut(dim)) {
                self.rows.read_row(id, out)?;
            }
        }
        let embedding = vector(ctx, &embedding);

        let (gated, gated_normed) = self.gate.apply(
            (ctx, engine),
            &self.config,
            (&embedding, hidden_streams),
            rows,
        )?;
        let conv = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.conv_step(
            ctx,
            &gated_normed,
            &self.conv_state,
            &self.conv_weight,
            &conv,
            (conv_taps, ngram_size),
        )?;
        let layer_out = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.add(ctx, &gated, &conv, &layer_out);
        let out = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.add(ctx, hidden_streams, &layer_out, &out);
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use ferrotensor_loader::qwen4_config::Qwen4Config;

    #[test]
    fn real_config_gives_the_checkpoint_multipliers() {
        let config = Qwen4Config::from_json(include_str!(
            "../../../ferrotensor-loader/tests/data/qwen4_real_config.json"
        ))
        .unwrap();
        let hasher = NgramHasher::new(&NgramConfig::from_model(&config, 1)).unwrap();
        // `model.language_model.layers.1.ple.ple_embedding.layer_multipliers`
        // as stored in the Qwen/Qwen4-35B-A3B checkpoint.
        assert_eq!(
            hasher.multipliers(),
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
    }

    #[test]
    fn next_ids_into_matches_reference_across_eos_boundaries() {
        let config = Qwen4Config::from_json(include_str!(
            "../../../ferrotensor-loader/tests/data/qwen4_real_config.json"
        ))
        .unwrap();
        let ngram = NgramConfig::from_model(&config, 1);
        let mut hasher = NgramHasher::new(&ngram).unwrap();
        let eos = ngram.eos;
        let context = ngram.ngram_size - 1;
        let mut ref_history = vec![eos; context];
        let mult = hasher.multipliers().to_vec();
        let head_vocab = hasher.head_vocab_sizes().to_vec();
        let head_offsets = hasher.head_offsets().to_vec();
        let stream = [42u32, 7, eos, 9, 11, 13, eos, eos, 99, 100, 101];
        let mut scratch = Vec::new();
        for &tok in &stream {
            hasher.next_ids_into(tok, &mut scratch);
            let mut shifted = vec![i64::from(tok)];
            for back in 1..ngram.ngram_size {
                let tail = &ref_history[context - back..];
                let v = if tail.contains(&eos) {
                    eos
                } else {
                    ref_history[context - back]
                };
                shifted.push(i64::from(v));
            }
            let mut expected = Vec::new();
            for n in 2..=ngram.ngram_size {
                let mut mixed = shifted[0].wrapping_mul(mult[0]);
                for (v, m) in shifted.iter().zip(&mult).take(n).skip(1) {
                    mixed ^= v.wrapping_mul(*m);
                }
                let first = (n - 2) * ngram.heads_per_ngram;
                for h in first..first + ngram.heads_per_ngram {
                    expected.push((mixed.rem_euclid(head_vocab[h]) + head_offsets[h]) as usize);
                }
            }
            ref_history.remove(0);
            ref_history.push(tok);
            assert_eq!(scratch, expected);
            assert_eq!(hasher.history(), ref_history.as_slice());
        }
    }
}
