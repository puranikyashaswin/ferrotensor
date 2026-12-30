//! Resident routing on the GPU: a layer of the Qwen4 mixture-of-experts block
//! picks its experts and runs those that sit in a slot, without a readback of
//! the router logits. See moe_route_resident.wgsl for the kernel.
//!
//! The model keeps one [`ResidentTable`] (which slot holds which expert, for
//! every layer) and one [`RouteLog`] (what the router of every layer wanted).
//! A token records all its layers with
//! [`ComputeEngine::moe_block_forward_resident`], then
//! [`RouteLog::read_with`] brings the log and the head logits to the host in
//! one readback. Between two tokens the host loads experts that were missing
//! and changes the table.

use super::moe::{MoeBlock, MoeRouting};
use super::{immediate_params, to_u32, uniform, ComputeEngine, Kernel};
use crate::{DType, PendingReadback, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Shared 64-bit fixed-point exponential and division WGSL helpers used by both
/// `moe_route_resident.wgsl` and `moe_sort_rows.wgsl`.
pub(super) const ROUTE_FP64_COMMON: &str = include_str!("../shaders/moe_route_fp64.wgsl");

/// The shader of this module.
fn source() -> String {
    format!(
        "{ROUTE_FP64_COMMON}\n{}",
        include_str!("../shaders/moe_route_resident.wgsl")
    )
    .replace("\r\n", "\n")
}

/// The most experts of a layer that the kernel ranks, one per thread.
pub const MAX_ROUTED_EXPERTS: usize = 256;

/// The most experts of a token that the kernel picks, fixed by the shader.
pub const RESIDENT_TOP_K_MAX: usize = 16;

/// Bytes of workgroup memory the kernel declares: three words, and for each
/// pick an exponential of 16 bytes and three words.
const WORKGROUP_BYTES: u32 = (12 + 28 * RESIDENT_TOP_K_MAX) as u32;

/// The table's value for an expert that no slot holds, and the log's expert
/// when the router logits have no order.
const NO_SLOT: u32 = u32::MAX;

/// The engine's cell for the kernel.
pub(super) type RouteCell = OnceLock<Option<Kernel>>;

/// One change of a [`ResidentTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableChange {
    /// The layer.
    pub layer: usize,
    /// The expert of that layer.
    pub expert: u32,
    /// The slot that holds the expert from now on, `None` when none does.
    pub slot: Option<u32>,
}

/// Which slot holds each expert of each layer, on the device and on the host.
pub struct ResidentTable {
    entries: UnifiedTensor,
    /// What `entries` holds.
    host: Vec<u32>,
    experts: usize,
    slots: usize,
}

impl ResidentTable {
    /// A table for `layers` layers of `experts` experts, none of them in a
    /// slot. The slots of a layer are numbered below `slots`.
    ///
    /// # Errors
    ///
    /// Returns an error when a count is zero, when a layer has more experts
    /// than [`MAX_ROUTED_EXPERTS`], and when the sizes do not fit in a u32.
    pub fn new(
        ctx: &WgpuContext,
        layers: usize,
        experts: usize,
        slots: usize,
    ) -> Result<Self, String> {
        if layers == 0 || experts == 0 || slots == 0 {
            return Err("a slot table needs layers, experts and slots above 0".to_string());
        }
        if experts > MAX_ROUTED_EXPERTS {
            return Err(format!(
                "{experts} experts in a layer, above the {MAX_ROUTED_EXPERTS} the kernel ranks"
            ));
        }
        let count = layers
            .checked_mul(experts)
            .ok_or_else(|| "resident table size overflows".to_string())?;
        to_u32(count)?;
        to_u32(slots)?;
        ctx.check_storage_binding_bytes(
            (count as u64)
                .checked_mul(4)
                .ok_or_else(|| "resident table byte size overflows".to_string())?,
            "resident table",
        )?;
        let host = vec![NO_SLOT; count];
        Ok(Self {
            entries: UnifiedTensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&host),
                &[layers, experts],
            ),
            host,
            experts,
            slots,
        })
    }

    fn layers(&self) -> usize {
        self.host.len() / self.experts
    }

    /// The slots that hold experts of `layer`.
    fn used_slots(&self, layer: usize) -> Vec<u32> {
        let of_layer = self.host.chunks(self.experts).nth(layer);
        let entries = of_layer.unwrap_or_default().iter().copied();
        entries.filter(|&slot| slot != NO_SLOT).collect()
    }

    /// Where the entry of `expert` of `layer` is.
    fn index(&self, layer: usize, expert: u32) -> Result<usize, String> {
        if layer >= self.layers() || expert as usize >= self.experts {
            return Err(format!(
                "expert {expert} of layer {layer} in a table of {} layers of {} experts",
                self.layers(),
                self.experts
            ));
        }
        Ok(layer * self.experts + expert as usize)
    }

    /// Applies `changes` in order. Layers recorded before the call route with
    /// the table as it was, the ones after with the new one: the recorded
    /// work is submitted first, because a queue write overtakes it. The
    /// changes go out as one write that spans the first to the last of them.
    ///
    /// Name the expert that leaves a slot and the one that takes it in the
    /// same call.
    ///
    /// # Errors
    ///
    /// Returns an error, and changes nothing, when a layer, an expert or a
    /// slot is out of range, when a slot of a layer would hold two experts,
    /// and while work is held ([`WgpuContext::hold`]), which the write would
    /// overtake.
    pub fn write(&mut self, ctx: &WgpuContext, changes: &[TableChange]) -> Result<(), String> {
        if ctx.is_held() {
            return Err("the table cannot change while work is held".to_string());
        }
        let mut at = Vec::with_capacity(changes.len());
        for change in changes {
            if let Some(slot) = change.slot.filter(|&s| s as usize >= self.slots) {
                return Err(format!("slot {slot} of {}", self.slots));
            }
            at.push(self.index(change.layer, change.expert)?);
        }
        let (Some(&first), Some(&last)) = (at.iter().min(), at.iter().max()) else {
            return Ok(());
        };
        let before = self.host[first..=last].to_vec();
        for (&i, change) in at.iter().zip(changes) {
            self.host[i] = change.slot.unwrap_or(NO_SLOT);
        }
        let mut layers = first / self.experts..=last / self.experts;
        if let Err(e) = layers.try_for_each(|layer| self.check_layer(layer)) {
            self.host[first..=last].copy_from_slice(&before);
            return Err(e);
        }
        ctx.flush();
        let bytes: &[u8] = bytemuck::cast_slice(&self.host[first..=last]);
        ctx.queue
            .write_buffer(self.entries.buffer(), 4 * first as u64, bytes);
        ctx.note_upload(bytes.len() as u64);
        Ok(())
    }

    /// Refuses a slot of `layer` that holds two experts.
    fn check_layer(&self, layer: usize) -> Result<(), String> {
        let mut taken = vec![false; self.slots];
        for slot in self.used_slots(layer) {
            if std::mem::replace(&mut taken[slot as usize], true) {
                return Err(format!(
                    "slot {slot} of layer {layer} would hold two experts"
                ));
            }
        }
        Ok(())
    }
}

/// The experts that the router of each layer wanted for the last token, over
/// all experts and not only those in a slot, on the device.
pub struct RouteLog {
    entries: UnifiedTensor,
    layers: usize,
    top_k: usize,
}

impl RouteLog {
    /// A log for `layers` layers of `top_k` picks.
    ///
    /// # Errors
    ///
    /// Returns an error for no layers, for a `top_k` that is zero or above
    /// [`RESIDENT_TOP_K_MAX`], and when the sizes do not fit in a u32.
    pub fn new(ctx: &WgpuContext, layers: usize, top_k: usize) -> Result<Self, String> {
        if layers == 0 || top_k == 0 || top_k > RESIDENT_TOP_K_MAX {
            return Err(format!(
                "a routing log of {layers} layers and top_k {top_k}: both above 0, top_k at most {RESIDENT_TOP_K_MAX}"
            ));
        }
        let count = layers
            .checked_mul(top_k)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "routing log size overflows".to_string())?;
        to_u32(count)?;
        ctx.check_storage_binding_bytes(
            (count as u64)
                .checked_mul(4)
                .ok_or_else(|| "routing log byte size overflows".to_string())?,
            "routing log",
        )?;
        let empty = vec![NO_SLOT; count];
        Ok(Self {
            entries: UnifiedTensor::from_bytes(
                ctx,
                bytemuck::cast_slice(&empty),
                &[layers, 2 * top_k],
            ),
            layers,
            top_k,
        })
    }

    /// Copies the log and `others` (f32 tensors, such as the chunks of the
    /// head logits) to the host with one readback, and so one wait for the
    /// GPU. Returns what the routers of the first `layers` layers wanted, best
    /// expert first with the weights of the exact routing, and the values of
    /// `others` end to end. A layer that did not route since the last call
    /// still shows its token before.
    ///
    /// # Errors
    ///
    /// Returns an error when the log has fewer layers, when one of `others` is
    /// not f32, when the readback fails, and when one of the layers never
    /// routed or had a NaN or infinite router logit.
    pub fn read_with(
        &self,
        ctx: &WgpuContext,
        layers: usize,
        others: &[&UnifiedTensor],
    ) -> Result<(Vec<MoeRouting>, Vec<f32>), String> {
        if layers > self.layers {
            return Err(format!("{layers} layers of a log of {}", self.layers));
        }
        if others.iter().any(|other| other.dtype != DType::FP32) {
            return Err("a joined readback is for f32 tensors".to_string());
        }
        // The log goes last, so that the values stay where they landed.
        let tensors: Vec<&UnifiedTensor> = others.iter().copied().chain([&self.entries]).collect();
        let mut values = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &tensors))
            .map_err(|e| e.to_string())?;
        let log = values.split_off(values.len() - 2 * self.layers * self.top_k);
        Ok((routings(&log, 0, layers, self.top_k)?, values))
    }

    /// Starts the readback that [`read_with`](Self::read_with) waits for, of
    /// the entries `entries` alone: the copy follows the work recorded so far
    /// and that work goes to the GPU now. The work recorded after this call
    /// runs behind the copy, and the result does not wait for it.
    ///
    /// # Errors
    ///
    /// Returns an error when `entries` is empty or not part of the log, and
    /// when one of `others` is not f32.
    pub fn start_read(
        &self,
        ctx: &WgpuContext,
        entries: std::ops::Range<usize>,
        others: &[&UnifiedTensor],
    ) -> Result<PendingRoutes, String> {
        if entries.is_empty() || entries.end > self.layers {
            return Err(format!("entries {entries:?} of a log of {}", self.layers));
        }
        if others.iter().any(|other| other.dtype != DType::FP32) {
            return Err("a joined readback is for f32 tensors".to_string());
        }
        let entry = 2 * self.top_k;
        let values: usize = others.iter().map(|t| t.size_in_bytes() as usize / 4).sum();
        let joined = UnifiedTensor::empty(ctx, &[values + entries.len() * entry]);
        ctx.record(|encoder| {
            let mut at = 0;
            let mut copy = |from: &UnifiedTensor, from_at: usize, size: u64| {
                let (from, to) = (from.buffer(), joined.buffer());
                encoder.copy_buffer_to_buffer(from, 4 * from_at as u64, to, at, size);
                at += size;
            };
            for other in others {
                copy(other, 0, other.size_in_bytes());
            }
            let size = 4 * (entries.len() * entry) as u64;
            copy(&self.entries, entries.start * entry, size);
        });
        Ok(PendingRoutes {
            readback: joined.start_readback(ctx),
            entries,
            top_k: self.top_k,
        })
    }
}

/// What the routers of some layers wanted, on its way to the host.
pub struct PendingRoutes {
    readback: PendingReadback,
    entries: std::ops::Range<usize>,
    top_k: usize,
}

impl PendingRoutes {
    /// Whether the GPU has done the copy, without waiting for it.
    ///
    /// # Errors
    ///
    /// Returns an error when the device cannot be polled.
    pub fn is_ready(&self, ctx: &WgpuContext) -> Result<bool, String> {
        self.readback.is_ready(ctx).map_err(|e| e.to_string())
    }

    /// Waits for the copy and returns the routing of each entry and the other
    /// values end to end, as [`RouteLog::read_with`] does.
    ///
    /// # Errors
    ///
    /// Returns an error when the readback fails, and when one of the entries
    /// never routed or had a NaN or infinite router logit.
    pub fn finish(self, ctx: &WgpuContext) -> Result<(Vec<MoeRouting>, Vec<f32>), String> {
        let mut values = self.readback.finish(ctx).map_err(|e| e.to_string())?;
        let layers = self.entries.len();
        let log = values.split_off(values.len() - 2 * layers * self.top_k);
        let routings = routings(&log, self.entries.start, layers, self.top_k)?;
        Ok((routings, values))
    }
}

/// The routings of the first `count` entries of `log`, whose first is entry
/// `first` of the whole log.
fn routings(
    log: &[f32],
    first: usize,
    count: usize,
    top_k: usize,
) -> Result<Vec<MoeRouting>, String> {
    let entries = log.chunks_exact(2 * top_k).take(count).enumerate();
    entries
        .map(|(i, picks)| {
            let experts: Vec<u32> = picks.iter().step_by(2).map(|v| v.to_bits()).collect();
            if experts.contains(&NO_SLOT) {
                return Err(format!(
                    "entry {} has not routed, or a router logit was NaN or infinite",
                    first + i
                ));
            }
            Ok(MoeRouting {
                experts,
                weights: picks.iter().skip(1).step_by(2).copied().collect(),
            })
        })
        .collect()
}

/// What a layer needs to route on the GPU.
#[derive(Clone, Copy)]
pub struct ResidentArgs<'a> {
    /// The slots of the experts of every layer.
    pub table: &'a ResidentTable,
    /// Where the layer writes what its router wanted.
    pub log: &'a RouteLog,
    /// The number of the layer in the table.
    pub layer: usize,
    /// The entry of the log: the number of the layer, or with several tokens
    /// in one pass a number of its own for each layer and token.
    pub entry: usize,
}

/// The picks of one token, on the device.
pub struct ResidentPicks {
    /// u32 `[2 * top_k]` (in a tensor typed f32): the slot of each expert that
    /// the router wants, the best first, `u32::MAX` for one that no slot
    /// holds, then the numbers from 0 to `top_k - 1`.
    pub ids: UnifiedTensor,
    /// f32 `[top_k]`: the weight of each, 0 for one without a slot, or NaN
    /// when the router logits have no valid order (NaN, `+inf`, or all `-inf`).
    pub weights: UnifiedTensor,
}

/// An expert block whose routing is recorded and whose experts are not, from
/// [`ComputeEngine::moe_block_route_resident`].
pub struct RoutedBlock {
    /// The router logits `[1, experts]`.
    pub logits: UnifiedTensor,
    /// The experts that will run.
    pub picks: ResidentPicks,
}

/// What the blocks with the routing on the GPU ask of the block and the table.
fn check_resident_block(block: &MoeBlock<'_>, args: &ResidentArgs<'_>) -> Result<(), String> {
    let h = block.experts.hidden();
    let k = block.top_k;
    if block.shared.hidden() != h {
        return Err(format!(
            "the shared expert has hidden {}, the routed ones {h}",
            block.shared.hidden()
        ));
    }
    if block.router.shape != [args.table.experts, h] {
        return Err(format!(
            "the router must be [{}, {h}], not {:?}",
            args.table.experts, block.router.shape
        ));
    }
    if args.table.slots > block.experts.slots() {
        return Err(format!(
            "a table of {} slots for a buffer of {}",
            args.table.slots,
            block.experts.slots()
        ));
    }
    if k != args.log.top_k {
        return Err(format!("top_k {k} with a log of top_k {}", args.log.top_k));
    }
    if !block.norm_topk_prob || block.skip_beta != 0.0 {
        return Err("resident routing normalises the picks and skips none of them".to_string());
    }
    Ok(())
}

/// Refuses a tensor `t` that is not `values` f32 values.
fn check_values(name: &str, t: &UnifiedTensor, values: usize) -> Result<(), String> {
    if t.dtype != DType::FP32 || t.shape.iter().product::<usize>() != values {
        return Err(format!(
            "{name} must be {values} f32 values, not {:?} {:?}",
            t.dtype, t.shape
        ));
    }
    Ok(())
}

impl ComputeEngine {
    /// The routing kernel, or why it cannot run here.
    fn route_kernel(&self, ctx: &WgpuContext) -> Result<&Kernel, String> {
        if MAX_ROUTED_EXPERTS > self.small_m_max_threads as usize
            || WORKGROUP_BYTES > self.small_m_max_bytes
        {
            return Err(
                "this device lacks the threads or workgroup memory of the resident router"
                    .to_string(),
            );
        }
        self.moe_route
            .get_or_init(|| {
                let mut src = source();
                if self.immediates {
                    src = immediate_params(&src);
                }
                let built = ctx.catch_errors(|| {
                    let module = ctx
                        .shader_checks()
                        .module(&ctx.device, "moe_route_resident", src);
                    Kernel::new(ctx, &module, "moe_route_resident")
                });
                match built {
                    Ok(kernel) => Some(kernel),
                    Err(e) => {
                        log::warn!("the resident router is off, this device refused it: {e}");
                        None
                    }
                }
            })
            .as_ref()
            .ok_or_else(|| "this device cannot build the resident router".to_string())
    }

    /// Records the routing of one token from row `row` of the router logits
    /// `[n, experts]`, and writes what the router wanted to the log.
    ///
    /// The picks are those of [`moe_route`](crate::moe_route) with
    /// `norm_topk_prob` over all experts, and the weights have its bits,
    /// except that a weight below the smallest normal f32 is 0. Nothing runs
    /// in place of an expert that no slot holds: the others keep their
    /// weights, which then add up to less than 1.
    ///
    /// # Errors
    ///
    /// Returns an error when the logits are not f32 rows of the table's
    /// experts or have no row `row`, when the table or the log has no such
    /// layer, when the log's top-k is above the number of experts, and when
    /// this device cannot build the kernel.
    pub fn moe_route_resident(
        &self,
        ctx: &WgpuContext,
        logits: &UnifiedTensor,
        row: usize,
        args: &ResidentArgs<'_>,
    ) -> Result<ResidentPicks, String> {
        let &ResidentArgs {
            table,
            log,
            layer,
            entry,
        } = args;
        let (experts, k) = (table.experts, log.top_k);
        let values = logits.shape.iter().product::<usize>();
        if logits.dtype != DType::FP32 || values % experts != 0 || row >= values / experts {
            return Err(format!(
                "row {row} of router logits {:?} {:?} for {experts} experts",
                logits.dtype, logits.shape
            ));
        }
        if layer >= table.layers() || entry >= log.layers {
            return Err(format!(
                "layer {layer} of a table of {}, entry {entry} of a log of {}",
                table.layers(),
                log.layers
            ));
        }
        if k > experts {
            return Err(format!("top_k {k} of {experts} experts"));
        }
        ctx.check_storage_buffer(logits.buffer(), "moe_route_resident logits")?;
        ctx.check_storage_buffer(table.entries.buffer(), "moe_route_resident table")?;
        ctx.check_storage_buffer(log.entries.buffer(), "moe_route_resident log")?;
        let kernel = self.route_kernel(ctx)?;
        let picks = ResidentPicks {
            ids: UnifiedTensor::empty(ctx, &[2 * k]),
            weights: UnifiedTensor::empty(ctx, &[k]),
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(experts)?,
                to_u32(k)?,
                to_u32(row * experts)?,
                to_u32(layer * experts)?,
                to_u32(entry * 2 * k)?,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            kernel,
            &[
                (0, &params),
                (1, logits.buffer()),
                (2, table.entries.buffer()),
                (3, picks.ids.buffer()),
                (4, picks.weights.buffer()),
                (5, log.entries.buffer()),
            ],
            (1, 1, 1),
        );
        Ok(picks)
    }

    /// Records [`moe_block_forward`](Self::moe_block_forward) for one token
    /// (`x` and `out` are f32 of `hidden` values) with the routing on the GPU,
    /// so nothing waits for it. The wanted experts in a slot run, see
    /// [`moe_route_resident`](Self::moe_route_resident); when all of them are,
    /// `out` has the bits of `moe_block_forward`. What the router wanted goes to `args.log`; its
    /// logits `[1, experts]` are returned, for a caller that reads them later.
    ///
    /// # Errors
    ///
    /// Returns an error for tensors of the wrong type or size, for a table
    /// that names slots `block.experts` does not have or, for this layer, a
    /// slot that a [`SlotMemory`](crate::SlotMemory) holds, for a block whose
    /// `top_k` is not the log's, that skips experts (`skip_beta` above 0) or
    /// that does not normalise the picks (`norm_topk_prob`), and for what
    /// [`moe_route_resident`](Self::moe_route_resident) refuses.
    pub fn moe_block_forward_resident(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        args: &ResidentArgs<'_>,
    ) -> Result<UnifiedTensor, String> {
        if x.buffer() == out.buffer() {
            return Err("moe_block_forward_resident output cannot alias input x".to_string());
        }
        let routed = self.moe_block_route_resident(ctx, block, x, args)?;
        self.moe_block_run_routed(ctx, block, x, out, args, &routed)?;
        Ok(routed.logits)
    }

    /// The first half of
    /// [`moe_block_forward_resident`](Self::moe_block_forward_resident), up to
    /// the picks and the log. Work submitted between the halves gives the
    /// routes to the host while the experts run. The table may not change
    /// before [`moe_block_run_routed`](Self::moe_block_run_routed).
    ///
    /// # Errors
    ///
    /// As `moe_block_forward_resident`.
    pub fn moe_block_route_resident(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        args: &ResidentArgs<'_>,
    ) -> Result<RoutedBlock, String> {
        check_resident_block(block, args)?;
        check_values("x", x, block.experts.hidden())?;
        ctx.check_storage_buffer(x.buffer(), "moe_block_route_resident input x")?;
        ctx.check_storage_buffer(block.router.buffer(), "moe_block_route_resident router")?;
        // The experts must be there to run: refuse before anything is recorded.
        drop(block.experts.record(args.table.used_slots(args.layer))?);
        let logits = self.moe_router_logits(ctx, block.router, x)?;
        let picks = self.moe_route_resident(ctx, &logits, 0, args)?;
        Ok(RoutedBlock { logits, picks })
    }

    /// The second half: runs the picks of `routed` on the same `x` and writes
    /// the output of the block.
    ///
    /// # Errors
    ///
    /// As [`moe_block_forward_resident`](Self::moe_block_forward_resident).
    pub fn moe_block_run_routed(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        args: &ResidentArgs<'_>,
        routed: &RoutedBlock,
    ) -> Result<(), String> {
        let h = block.experts.hidden();
        let k = block.top_k;
        check_values("x", x, h)?;
        check_values("out", out, h)?;
        if x.buffer() == out.buffer() {
            return Err("moe_block_run_routed output cannot alias input x".to_string());
        }
        ctx.check_storage_buffer(x.buffer(), "moe_block_run_routed input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_block_run_routed output")?;
        ctx.check_storage_buffer(
            block.shared_gate.buffer(),
            "moe_block_run_routed shared_gate",
        )?;
        ctx.check_storage_buffer(
            block.experts.weights().buffer(),
            "moe_block_run_routed expert slots",
        )?;
        ctx.check_storage_buffer(
            block.shared.weights().buffer(),
            "moe_block_run_routed shared slots",
        )?;
        let picks = &routed.picks;
        if picks.weights.shape != [k] {
            return Err(format!("{k} experts with {:?} picks", picks.weights.shape));
        }
        // The GPU may have picked any expert in the table.
        let _slots = block.experts.record(args.table.used_slots(args.layer))?;
        // The calls of `moe_block_forward_streamed`, whose bits this has.
        let shared = (block.shared, block.shared_gate);
        let (ids, weights) = (&picks.ids, &picks.weights);
        if self.experts_and_shared_ids(ctx, block.experts, shared, x, 0, ids, k, weights, out)? {
            return Ok(());
        }
        self.shared_expert(ctx, block.shared, block.shared_gate, x, 0, out, false)?;
        let act = UnifiedTensor::empty(ctx, &[k * block.experts.inter()]);
        self.gate_up_ids(ctx, block.experts, x, 0, &picks.ids, k, &act)?;
        self.down_ids(
            ctx,
            block.experts,
            0,
            &picks.ids,
            k,
            &act,
            &picks.weights,
            out,
            true,
        )
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{immediate_params, source, MAX_ROUTED_EXPERTS, RESIDENT_TOP_K_MAX};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!("WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn the_routing_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_routing_shader_validates_with_immediates() {
        let src = immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(&src, naga::valid::Capabilities::IMMEDIATES);
    }

    #[test]
    fn the_limits_are_those_of_the_shader() {
        let src = source();
        assert!(src.contains(&format!("const RR_MAX_K: u32 = {RESIDENT_TOP_K_MAX}u;")));
        assert!(src.contains(&format!("@workgroup_size({MAX_ROUTED_EXPERTS}, 1, 1)")));
    }
}
