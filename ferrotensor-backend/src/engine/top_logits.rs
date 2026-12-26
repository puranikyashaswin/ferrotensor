//! The best logits of every row, picked on the GPU (see top_logits.wgsl), so that
//! a token is sampled without reading a row of the vocabulary back.

use super::{grid, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};

/// Most values the kernel writes for a row.
const ENTRIES: usize = 512;

/// Words of a row in the kernel's output.
const ROW: usize = 2 + 2 * ENTRIES;

/// What [`ComputeEngine::top_logits`] looks for in a row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TopAsk {
    /// How many of the largest values are needed, at least 1.
    pub values: usize,
    /// The softmax temperature that the sum over the row is taken at.
    pub temperature: f32,
}

/// The largest values of a row.
#[derive(Debug, Clone, PartialEq)]
pub struct TopRow {
    /// The index and value of each, the largest first and of equal ones the later
    /// first, as a greedy pick takes them. As many as were asked for, and more when
    /// they lie close to those.
    pub entries: Vec<(u32, f32)>,
    /// The sum of `exp((x - max) / temperature)` over the whole row.
    pub total: f32,
}

/// Compiled pipelines of `top_logits.wgsl`.
pub(super) struct TopLogitsKernels {
    top: Kernel,
    pick: Kernel,
}

/// The kernel's source.
pub(super) fn source() -> String {
    include_str!("../shaders/top_logits.wgsl")
        .replace("\r\n", "\n")
        .replace("%TL_ENTRIES%", &ENTRIES.to_string())
}

impl ComputeEngine {
    /// The kernels, compiled on the first call, or `None` when this device cannot
    /// build them.
    fn top_logits_kernels(&self, ctx: &WgpuContext) -> Option<&TopLogitsKernels> {
        self.top_logits
            .get_or_init(|| {
                let mut src = source();
                if self.immediates {
                    src = immediate_params(&src);
                }
                ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "top_logits", src))
                    .and_then(|module| {
                        ctx.catch_errors(|| TopLogitsKernels {
                            top: Kernel::new(ctx, &module, "top_logits"),
                            pick: Kernel::new(ctx, &module, "top_logits_pick"),
                        })
                    })
                    .map_err(|e| log::warn!("this device cannot pick the best logits: {e}"))
                    .ok()
            })
            .as_ref()
    }

    /// Records the search for the largest values of every row of `logits`
    /// (`[asks.len(), size]`, f32), each put through the softcap `cap * tanh(x /
    /// cap)` first when there is one. The result is read back as it is and given to
    /// [`TopRow::parse`]. A NaN is left out.
    ///
    /// # Errors
    /// When `logits` has another type or another number of rows, and when this device
    /// cannot run the kernel. Nothing is recorded then.
    pub fn top_logits(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        asks: &[TopAsk],
        cap: Option<f32>,
    ) -> Result<UnifiedTensor, String> {
        let size = logits.shape.last().copied().unwrap_or(0);
        let values: usize = logits.shape.iter().product();
        if logits.dtype != DType::FP32 || size == 0 || values != size * asks.len() {
            return Err(format!(
                "{} rows of logits were asked for in {:?} {:?}",
                asks.len(),
                logits.dtype,
                logits.shape
            ));
        }
        let kernels = self
            .top_logits_kernels(ctx)
            .ok_or("this device cannot pick the best logits")?;
        let ask: Vec<u32> = asks
            .iter()
            .flat_map(|a| {
                let wanted = u32::try_from(a.values.max(1)).unwrap_or(u32::MAX);
                // A temperature of 0 is a greedy pick, whose sum nobody asks for.
                let inverse = 1.0 / a.temperature.max(1e-3);
                [wanted, inverse.to_bits()]
            })
            .collect();
        let ask = UnifiedTensor::from_u32(ctx, &ask, &[asks.len(), 2]);
        let out = UnifiedTensor::empty(ctx, &[asks.len(), ROW]);
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} logits are too many"));
        to_u32(values)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(size)?,
                to_u32(asks.len())?,
                cap.unwrap_or(0.0).to_bits(),
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.top,
            &[
                (0, logits.buffer()),
                (1, ask.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(to_u32(asks.len())?),
        );
        Ok(out)
    }

    /// Reduces `top` (`[rows, ROW]`, output of [`top_logits`](Self::top_logits)) on
    /// the device to `[rows]` `u32` greedy token IDs (`ids_out`), matching the first
    /// entry of [`TopRow::parse`] without a host round-trip.
    ///
    /// # Errors
    /// When `top` or `ids_out` is too small or this device cannot run the kernel.
    pub fn top_logits_pick(
        &self,
        ctx: &WgpuContext,
        top: &UnifiedTensor,
        rows: usize,
        ids_out: &UnifiedTensor,
    ) -> Result<(), String> {
        if rows == 0 {
            return Ok(());
        }
        let top_words = top.shape.iter().product::<usize>();
        let ids_words = ids_out.shape.iter().product::<usize>();
        if top_words < rows * ROW || ids_words < rows {
            return Err(format!(
                "top_logits_pick needs {} top words and {rows} id words, got {top_words} and {ids_words}",
                rows * ROW
            ));
        }
        let kernels = self
            .top_logits_kernels(ctx)
            .ok_or("this device cannot pick the best logits")?;
        let rows_u32 =
            u32::try_from(rows).map_err(|_| format!("{rows} rows do not fit in a u32"))?;
        let params = uniform(ctx, bytemuck::cast_slice(&[rows_u32, 0, 0, 0]));
        self.run(
            ctx,
            &kernels.pick,
            &[(0, top.buffer()), (1, ids_out.buffer()), (2, &params)],
            grid(rows_u32),
        );
        Ok(())
    }
}

impl TopRow {
    /// The rows in `words`, read back from [`ComputeEngine::top_logits`]. `None` stands
    /// for a row with more values near the ones asked for than the kernel writes: that
    /// row has to be read whole.
    #[must_use]
    pub fn parse(words: &[f32]) -> Vec<Option<TopRow>> {
        let (rows, _) = words.as_chunks::<ROW>();
        rows.iter()
            .map(|row| {
                let found = row[0].to_bits() as usize;
                if found > ENTRIES {
                    return None;
                }
                let (pairs, _) = row[2..2 + 2 * found].as_chunks::<2>();
                let mut entries: Vec<(u32, f32)> =
                    pairs.iter().map(|[i, x]| (i.to_bits(), *x)).collect();
                entries.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
                Some(TopRow {
                    entries,
                    total: row[1],
                })
            })
            .collect()
    }

    /// Parses the greedy winner `(id, value, total)` of each row from `words` using the
    /// exact `min(found, ENTRIES)` window that [`ComputeEngine::top_logits_pick`] scans
    /// on the device. Returns `None` only when `found == 0`.
    #[must_use]
    pub fn parse_best(words: &[f32]) -> Vec<Option<(u32, f32, f32)>> {
        let (rows, _) = words.as_chunks::<ROW>();
        rows.iter()
            .map(|row| {
                let count = (row[0].to_bits() as usize).min(ENTRIES);
                let (pairs, _) = row[2..2 + 2 * count].as_chunks::<2>();
                let best = pairs
                    .iter()
                    .map(|[i, x]| (i.to_bits(), *x))
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))?;
                Some((best.0, best.1, row[1]))
            })
            .collect()
    }
}
