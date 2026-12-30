//! Experts that arrive after their layer ran: their outputs on the input of
//! that layer, added to the residual streams with the coefficients of its
//! hyper-connection. Two dispatches of qwen4_moe.wgsl at the sizes of
//! Qwen4-35B-A3B on an Apple GPU, else the calls of one layer after the other
//! and moe_late_add.wgsl.

use super::matvec_q4_fast::apple_subgroups;
use super::moe::{fits_joint_kernels, JOINT_SOURCE};
use super::{immediate_params, uniform, ComputeEngine, ExpertSlots, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// The most entries of one [`ComputeEngine::moe_late_experts`] call.
pub const LATE_ENTRIES_MAX: usize = 64;

/// The most places the entries of one call may use.
pub const LATE_PLACES_MAX: usize = 16;

/// The residual streams of a token.
const STREAMS: usize = 4;

const ADD_SOURCE: &str = include_str!("../shaders/moe_late_add.wgsl");

/// One expert for one token of [`ComputeEngine::moe_late_experts`]. The entries
/// of several tokens may share a place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LateExpert {
    /// The row of `x` the expert's layer had as its input.
    pub x_row: usize,
    /// The place of its weights, `None` for an entry that adds nothing.
    pub place: Option<u32>,
    /// Its routing weight.
    pub weight: f32,
    /// The row of `coef` with the coefficients of its layer.
    pub coef_row: usize,
    /// The token whose streams it adds to.
    pub target: usize,
}

/// The rows of the tensors of a call, and its places.
#[derive(Clone, Copy)]
struct Limits {
    x_rows: usize,
    coef_rows: usize,
    tokens: usize,
    places: usize,
}

/// The tensors of one [`ComputeEngine::moe_late_experts`] call.
pub struct LateInputs<'a> {
    /// The weights, one expert in each place.
    pub places: &'a ExpertSlots,
    /// The inputs of the layers, `[rows, hidden]`.
    pub x: &'a UnifiedTensor,
    /// The coefficients of the layers for the 4 streams, `[rows, 4]`.
    pub coef: &'a UnifiedTensor,
    /// The factor of the combine, 2 for Qwen4.
    pub scale: f32,
}

/// The kernels, each set compiled at its first use.
#[derive(Default)]
pub(super) struct LateKernels {
    joint: OnceLock<Result<[Kernel; 2], String>>,
    add: OnceLock<Result<Kernel, String>>,
}

fn rows_of(name: &str, t: &UnifiedTensor, width: usize) -> Result<usize, String> {
    let len = t.shape.iter().product::<usize>();
    if t.dtype != DType::FP32 || len == 0 || !len.is_multiple_of(width) {
        return Err(format!(
            "{name} must be f32 rows of {width} values, not {:?} {:?}",
            t.dtype, t.shape
        ));
    }
    Ok(len / width)
}

/// The entries that have weights with their places, or what is wrong with one.
fn present(entries: &[LateExpert], limits: Limits) -> Result<Vec<(LateExpert, u32)>, String> {
    if entries.len() > LATE_ENTRIES_MAX {
        return Err(format!(
            "{} late entries, a call takes {LATE_ENTRIES_MAX}",
            entries.len()
        ));
    }
    let mut out = Vec::with_capacity(entries.len());
    let mut places = Vec::new();
    for e in entries {
        let Some(place) = e.place else { continue };
        if e.x_row >= limits.x_rows
            || e.coef_row >= limits.coef_rows
            || e.target >= limits.tokens
            || place as usize >= limits.places
        {
            return Err(format!(
                "{e:?} with {} rows of x, {} rows of coefficients, {} tokens and {} places",
                limits.x_rows, limits.coef_rows, limits.tokens, limits.places
            ));
        }
        if !places.contains(&place) {
            places.push(place);
        }
        out.push((*e, place));
    }
    if places.len() > LATE_PLACES_MAX {
        return Err(format!(
            "{} late experts, a call takes {LATE_PLACES_MAX}",
            places.len()
        ));
    }
    Ok(out)
}

/// The three tables of the merged kernels.
#[derive(Debug, PartialEq)]
struct Tables {
    /// The products of `moe_late_gate_up`: row of x, place. Those of one place
    /// stand together, so its weights are read while they are in the cache.
    pairs: Vec<[u32; 2]>,
    /// The entries, those of one token together: pair, place, bits of the
    /// weight times the scale, row of coefficients.
    entries: Vec<[u32; 4]>,
    /// The tokens that have entries: row of the streams, first entry, end, 0.
    tokens: Vec<[u32; 4]>,
}

impl Tables {
    fn new(present: &[(LateExpert, u32)], scale: f32) -> Self {
        let mut pairs: Vec<[u32; 2]> = present.iter().map(|(e, p)| [e.x_row as u32, *p]).collect();
        pairs.sort_unstable_by_key(|&[row, place]| (place, row));
        pairs.dedup();
        let mut sorted: Vec<_> = present.iter().collect();
        sorted.sort_by_key(|(e, place)| (e.target, *place));
        let mut tokens: Vec<[u32; 4]> = Vec::new();
        let mut entries = Vec::with_capacity(sorted.len());
        for (e, place) in sorted {
            let pair = pairs.partition_point(|&[row, p]| (p, row) < (*place, e.x_row as u32));
            let at = entries.len() as u32;
            match tokens.last_mut() {
                Some(token) if token[0] == e.target as u32 => token[2] = at + 1,
                _ => tokens.push([e.target as u32, at, at + 1, 0]),
            }
            entries.push([
                pair as u32,
                *place,
                (e.weight * scale).to_bits(),
                e.coef_row as u32,
            ]);
        }
        Self {
            pairs,
            entries,
            tokens,
        }
    }
}

impl ComputeEngine {
    /// `streams[e.target][g] += scale * coef[e.coef_row][g] * e.weight *
    /// expert_{e.place}(x[e.x_row])` for every one of the `entries`, at most
    /// [`LATE_ENTRIES_MAX`] over [`LATE_PLACES_MAX`] places; `streams` is
    /// `[tokens, 4 * hidden]`. An entry without a
    /// place reads nothing and costs nothing, and a call with no other entry
    /// records nothing. The places are read when the recorded work runs, so
    /// they must hold their experts before it is submitted. A place that a
    /// [`SlotMemory`](crate::SlotMemory) still fills is allowed under a
    /// [`WgpuContext::hold`], which then waits for it.
    ///
    /// # Errors
    ///
    /// Returns an error for too many entries, a row or place out of range, a
    /// place that is being filled while no work is held, a tensor of the wrong
    /// type or size, and when this device cannot build the kernels.
    pub fn moe_late_experts(
        &self,
        ctx: &WgpuContext,
        inputs: &LateInputs<'_>,
        entries: &[LateExpert],
        streams: &UnifiedTensor,
    ) -> Result<(), String> {
        let hidden = inputs.places.hidden();
        let x_rows = rows_of("x", inputs.x, hidden)?;
        let coef_rows = rows_of("coef", inputs.coef, STREAMS)?;
        let tokens = rows_of("streams", streams, STREAMS * hidden)?;
        let places = inputs.places.slots();
        let entries = present(
            entries,
            Limits {
                x_rows,
                coef_rows,
                tokens,
                places,
            },
        )?;
        if entries.is_empty() {
            return Ok(());
        }
        ctx.check_storage_buffer(inputs.x.buffer(), "moe_late_experts input x")?;
        ctx.check_storage_buffer(inputs.coef.buffer(), "moe_late_experts coef")?;
        ctx.check_storage_buffer(inputs.places.weights().buffer(), "moe_late_experts places")?;
        ctx.check_storage_buffer(streams.buffer(), "moe_late_experts streams")?;
        let read = entries.iter().map(|&(_, place)| place).collect();
        let _places = inputs.places.record_read(ctx, read)?;
        match self.late_joint(ctx, inputs.places) {
            Some(kernels) => {
                self.late_in_two(ctx, kernels, inputs, &entries, streams);
                Ok(())
            }
            None => self.late_by_layer(ctx, inputs, &entries, x_rows, streams),
        }
    }

    /// The two kernels, `None` when the sizes or the device are not theirs.
    fn late_joint(&self, ctx: &WgpuContext, places: &ExpertSlots) -> Option<&[Kernel; 2]> {
        if !fits_joint_kernels(places) || !apple_subgroups(ctx) {
            return None;
        }
        self.moe_late
            .joint
            .get_or_init(|| {
                let kernels =
                    self.late_compile(ctx, JOINT_SOURCE, ["moe_late_gate_up", "moe_late_down"]);
                if let Err(e) = &kernels {
                    log::warn!("late experts run by layer, this device refused the kernels: {e}");
                }
                kernels
            })
            .as_ref()
            .ok()
    }

    fn late_compile<const N: usize>(
        &self,
        ctx: &WgpuContext,
        source: &str,
        entries: [&'static str; N],
    ) -> Result<[Kernel; N], String> {
        let source = if self.immediates {
            immediate_params(source)
        } else {
            source.to_string()
        };
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "moe_late", source))?;
        ctx.catch_errors(|| entries.map(|entry| Kernel::new(ctx, &module, entry)))
    }

    fn late_in_two(
        &self,
        ctx: &WgpuContext,
        [gate_up, down]: &[Kernel; 2],
        inputs: &LateInputs<'_>,
        entries: &[(LateExpert, u32)],
        streams: &UnifiedTensor,
    ) {
        let tables = Tables::new(entries, inputs.scale);
        let n = tables.pairs.len();
        let pairs = UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(&tables.pairs), &[n, 2]);
        let list = UnifiedTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&tables.entries),
            &[tables.entries.len(), 4],
        );
        let tokens = UnifiedTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&tables.tokens),
            &[tables.tokens.len(), 4],
        );
        let act = UnifiedTensor::empty(ctx, &[n, inputs.places.inter()]);
        let weights = inputs.places.weights();
        self.run(
            ctx,
            gate_up,
            &[
                (0, pairs.buffer()),
                (1, inputs.x.buffer()),
                (2, weights.buffer()),
                (3, weights.buffer()),
                (4, act.buffer()),
            ],
            ((inputs.places.inter() / 8) as u32, n as u32, 1),
        );
        self.run(
            ctx,
            down,
            &[
                (0, tokens.buffer()),
                (1, list.buffer()),
                (2, act.buffer()),
                (3, weights.buffer()),
                (4, weights.buffer()),
                (5, inputs.coef.buffer()),
                (6, streams.buffer()),
            ],
            (
                (inputs.places.hidden() / 8) as u32,
                tables.tokens.len() as u32,
                1,
            ),
        );
    }

    /// The same through the expert kernels of one row at a time.
    fn late_by_layer(
        &self,
        ctx: &WgpuContext,
        inputs: &LateInputs<'_>,
        entries: &[(LateExpert, u32)],
        x_rows: usize,
        streams: &UnifiedTensor,
    ) -> Result<(), String> {
        let add = self
            .moe_late
            .add
            .get_or_init(|| {
                self.late_compile(ctx, ADD_SOURCE, ["moe_late_add"])
                    .map(|[kernel]| kernel)
            })
            .as_ref()
            .map_err(|e| format!("the late expert kernel failed to build: {e}"))?;
        let hidden = inputs.places.hidden();
        let key = |e: &LateExpert| (e.target, e.x_row, e.coef_row);
        let mut rows: Vec<(usize, usize, usize)> = Vec::new();
        for (e, _) in entries {
            if !rows.contains(&key(e)) {
                rows.push(key(e));
            }
        }
        // A call adds to one token, and no two of its rows share a row of `y`.
        let mut calls: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        for row in rows {
            match calls
                .iter_mut()
                .find(|call| call.iter().all(|r| r.0 == row.0 && r.1 != row.1))
            {
                Some(call) => call.push(row),
                None => calls.push(vec![row]),
            }
        }
        for call in calls {
            let y = UnifiedTensor::empty(ctx, &[x_rows, hidden]);
            for &row in &call {
                let of_row = || entries.iter().filter(move |(e, _)| key(e) == row);
                let places: Vec<u32> = of_row().map(|&(_, place)| place).collect();
                let weights: Vec<f32> = of_row().map(|(e, _)| e.weight).collect();
                let weights = UnifiedTensor::new(ctx, &weights, &[weights.len()]);
                self.moe_experts(
                    ctx,
                    inputs.places,
                    inputs.x,
                    row.1,
                    &places,
                    &weights,
                    &y,
                    false,
                )?;
            }
            let list: Vec<[u32; 2]> = call.iter().map(|r| [r.1 as u32, r.2 as u32]).collect();
            let list =
                UnifiedTensor::from_bytes(ctx, bytemuck::cast_slice(&list), &[call.len(), 2]);
            let params = uniform(
                ctx,
                bytemuck::cast_slice(&[
                    call.len() as u32,
                    hidden as u32,
                    inputs.scale.to_bits(),
                    call[0].0 as u32,
                ]),
            );
            self.run(
                ctx,
                add,
                &[
                    (0, &params),
                    (1, list.buffer()),
                    (2, y.buffer()),
                    (3, inputs.coef.buffer()),
                    (4, streams.buffer()),
                ],
                (hidden.div_ceil(64) as u32, 1, 1),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{
        immediate_params, present, LateExpert, Limits, Tables, ADD_SOURCE, LATE_ENTRIES_MAX,
        LATE_PLACES_MAX,
    };

    const ENTRY: LateExpert = LateExpert {
        x_row: 1,
        place: Some(2),
        weight: 0.5,
        coef_row: 3,
        target: 1,
    };

    const LIMITS: Limits = Limits {
        x_rows: 2,
        coef_rows: 4,
        tokens: 2,
        places: 3,
    };

    #[test]
    fn entries_out_of_range_are_refused_and_empty_ones_left_out() {
        let empty = LateExpert {
            place: None,
            x_row: 99,
            ..ENTRY
        };
        assert_eq!(present(&[ENTRY, empty], LIMITS), Ok(vec![(ENTRY, 2)]));
        for limits in [
            Limits {
                x_rows: 1,
                ..LIMITS
            },
            Limits {
                coef_rows: 3,
                ..LIMITS
            },
            Limits {
                tokens: 1,
                ..LIMITS
            },
            Limits {
                places: 2,
                ..LIMITS
            },
        ] {
            assert!(present(&[ENTRY], limits).is_err());
        }
        assert!(present(&[ENTRY; LATE_ENTRIES_MAX], LIMITS).is_ok());
        assert!(present(&[ENTRY; LATE_ENTRIES_MAX + 1], LIMITS).is_err());
        let limits = Limits {
            places: 99,
            ..LIMITS
        };
        let of_places = |n: usize| -> Vec<LateExpert> {
            (0..n)
                .map(|p| LateExpert {
                    place: Some(p as u32),
                    ..ENTRY
                })
                .collect()
        };
        assert!(present(&of_places(LATE_PLACES_MAX), limits).is_ok());
        assert!(present(&of_places(LATE_PLACES_MAX + 1), limits).is_err());
    }

    #[test]
    fn the_tables_group_the_pairs_by_place_and_the_entries_by_token() {
        let entry = |x_row, place, target| {
            let e = LateExpert {
                x_row,
                place: Some(place),
                weight: 0.5,
                coef_row: x_row,
                target,
            };
            (e, place)
        };
        let one = 1.0f32.to_bits();
        let present = [
            entry(6, 9, 2),
            entry(4, 9, 0),
            entry(4, 3, 0),
            entry(6, 9, 0),
        ];
        assert_eq!(
            Tables::new(&present, 2.0),
            Tables {
                pairs: vec![[4, 3], [4, 9], [6, 9]],
                entries: vec![
                    [0, 3, one, 4],
                    [1, 9, one, 4],
                    [2, 9, one, 6],
                    [2, 9, one, 6]
                ],
                tokens: vec![[0, 0, 3, 0], [2, 3, 4, 0]],
            }
        );
    }

    #[test]
    fn the_shader_of_the_sum_validates() {
        for src in [ADD_SOURCE.to_string(), immediate_params(ADD_SOURCE)] {
            let module = naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("WGSL parse error:\n{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation error:\n{}", e.emit_to_string(&src)));
        }
    }
}
