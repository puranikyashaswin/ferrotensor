//! The best logits of every row, picked on the GPU (see top_logits.wgsl), so that
//! a token is sampled without reading a row of the vocabulary back.

use super::{
    check_storage_binding_bytes, check_tensor_binding, grid, immediate_params, uniform,
    ComputeEngine, Kernel,
};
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
    /// first, as a greedy pick takes them. Raw values are inspected before softcap:
    /// `NaN` and `-inf` (masked tokens) are omitted, while any `+inf` in a row
    /// makes [`TopRow::parse`] and [`TopRow::parse_best`] return `None` so the host
    /// handles the overflow. A masked row with fewer allowed values than asked for
    /// returns only those allowed entries (`min(asked.values, allowed_count)`).
    /// Unmasked values 32 or more below the best share the final catch-all bin, so
    /// rows that need them on a large vocabulary overflow the fixed output buffer
    /// and return `None` so the caller reads the whole row.
    pub entries: Vec<(u32, f32)>,
    /// The sum of `exp((x - max) / temperature)` over the whole row.
    pub total: f32,
}

/// Compiled pipeline of `top_logits.wgsl`.
pub(super) struct TopLogitsKernels {
    top: Kernel,
}

/// The kernel's source.
pub(super) fn source() -> String {
    include_str!("../shaders/top_logits.wgsl")
        .replace("\r\n", "\n")
        .replace("%TL_ENTRIES%", &ENTRIES.to_string())
}

/// Validates an optional logit softcap: when present, it must be finite and positive.
fn validate_cap(cap: Option<f32>) -> Result<(), String> {
    if let Some(c) = cap {
        if !c.is_finite() || c <= 0.0 {
            return Err(format!("top_logits cap must be finite and > 0, got {c}"));
        }
    }
    Ok(())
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
                        })
                    })
                    .map_err(|e| log::warn!("this device cannot pick the best logits: {e}"))
                    .ok()
            })
            .as_ref()
    }

    /// Records the search for the largest values of every row of `logits`
    /// (`[asks.len(), size]`, f32), each put through the softcap `cap * tanh(x /
    /// cap)` first when `cap` is `Some` (finite and positive). The result is read
    /// back as it is and given to [`TopRow::parse`]. `NaN` and `-inf` are omitted,
    /// while any `+inf` makes [`TopRow::parse`] and [`TopRow::parse_best`] return
    /// `None`.
    ///
    /// # Errors
    /// When `logits` has another type or another number of rows, when `cap` is
    /// not a finite positive number, when a temperature is negative or non-finite,
    /// or when this device cannot run the kernel. Nothing is recorded then.
    pub fn top_logits(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        asks: &[TopAsk],
        cap: Option<f32>,
    ) -> Result<UnifiedTensor, String> {
        validate_cap(cap)?;
        let size = logits.shape.last().copied().unwrap_or(0);
        let values: usize = logits.shape.iter().product();
        if asks.is_empty()
            || logits.dtype != DType::FP32
            || size == 0
            || values != size * asks.len()
        {
            return Err(format!(
                "{} rows of logits were asked for in {:?} {:?}",
                asks.len(),
                logits.dtype,
                logits.shape
            ));
        }
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} logits are too many"));
        to_u32(values)?;
        let size_u32 = to_u32(size)?;
        let rows_u32 = to_u32(asks.len())?;
        check_tensor_binding(ctx, "top_logits input", logits)?;
        let ask_bytes = (asks.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| "top_logits ask buffer size overflows".to_string())?;
        check_storage_binding_bytes(ctx, "top_logits ask", ask_bytes)?;
        let out_bytes = (asks.len() as u64)
            .checked_mul((ROW * 4) as u64)
            .ok_or_else(|| "top_logits output buffer size overflows".to_string())?;
        check_storage_binding_bytes(ctx, "top_logits output", out_bytes)?;
        let kernels = self
            .top_logits_kernels(ctx)
            .ok_or("this device cannot pick the best logits")?;
        let mut ask = Vec::with_capacity(asks.len() * 2);
        for a in asks {
            if !a.temperature.is_finite() || a.temperature < 0.0 {
                return Err(format!(
                    "top_logits temperature must be finite and >= 0, got {}",
                    a.temperature
                ));
            }
            let wanted = u32::try_from(a.values.max(1)).unwrap_or(u32::MAX);
            ask.push(wanted);
            ask.push(a.temperature.to_bits());
        }
        let ask = UnifiedTensor::from_u32(ctx, &ask, &[asks.len(), 2]);
        let out = UnifiedTensor::empty(ctx, &[asks.len(), ROW]);
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[size_u32, rows_u32, cap.unwrap_or(0.0).to_bits(), 0]),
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
            grid(rows_u32),
        );
        Ok(out)
    }
}

impl TopRow {
    /// The rows in `words`, read back from [`ComputeEngine::top_logits`]. `None` stands
    /// for a row that contained `+inf`, had no allowed finite values (all `NaN` / `-inf`),
    /// or had more values in the selected bins than the kernel writes (`ENTRIES`): that
    /// row has to be read whole. Every returned `Some(row)` has non-empty `entries`
    /// containing at least `min(asked.values, allowed_count)` values (excluding `NaN`
    /// and `-inf`).
    #[must_use]
    pub fn parse(words: &[f32]) -> Vec<Option<TopRow>> {
        let (rows, _) = words.as_chunks::<ROW>();
        rows.iter()
            .map(|row| {
                let found = row[0].to_bits() as usize;
                if found == 0 || found > ENTRIES {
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

    /// Parses the greedy winner `(id, value, total)` of each row from `words` written
    /// by [`ComputeEngine::top_logits`]. Returns `None` when the row contained `+inf`,
    /// had no allowed finite values (`found == 0`), or had more values in the selected
    /// bins than the kernel writes (`found > ENTRIES`), so the row must be read whole.
    #[must_use]
    pub fn parse_best(words: &[f32]) -> Vec<Option<(u32, f32, f32)>> {
        let (rows, _) = words.as_chunks::<ROW>();
        rows.iter()
            .map(|row| {
                let found = row[0].to_bits() as usize;
                if found == 0 || found > ENTRIES {
                    return None;
                }
                let (pairs, _) = row[2..2 + 2 * found].as_chunks::<2>();
                let best = pairs
                    .iter()
                    .map(|[i, x]| (i.to_bits(), *x))
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))?;
                Some((best.0, best.1, row[1]))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::validate_cap;

    #[test]
    fn cap_validation_requires_finite_positive_number() {
        assert!(validate_cap(None).is_ok());
        assert!(validate_cap(Some(30.0)).is_ok());
        assert!(validate_cap(Some(f32::MIN_POSITIVE)).is_ok());
        assert!(validate_cap(Some(0.0)).is_err());
        assert!(validate_cap(Some(-0.0)).is_err());
        assert!(validate_cap(Some(-1.0)).is_err());
        assert!(validate_cap(Some(f32::NAN)).is_err());
        assert!(validate_cap(Some(f32::INFINITY)).is_err());
        assert!(validate_cap(Some(f32::NEG_INFINITY)).is_err());
    }
}
