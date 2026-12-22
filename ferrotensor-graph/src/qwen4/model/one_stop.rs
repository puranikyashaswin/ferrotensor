//! The routing of a model on the GPU: it picks the experts of every layer
//! among those in slots, and the host reads what the routers wanted.

use super::super::Qwen4Error;
use super::resident::LayerRoute;
use super::wide::WIDE_ROWS;
use super::Layer;
use ferrotensor_backend::{
    ComputeEngine, MoeBlock, MoeRouting, PendingRoutes, ResidentArgs, ResidentTable, RouteLog,
    RoutedBlock, TableChange, UnifiedTensor, WgpuContext,
};

/// The slot table and the routing log of a model on the GPU.
pub(super) struct OneStop {
    table: ResidentTable,
    log: RouteLog,
    /// The expert in each slot of each layer, as `table` has it.
    held: Vec<Vec<Option<u32>>>,
}

impl OneStop {
    /// The buffers in `cell`, made or made again when they do not fit
    /// `layers`, with the slots that `layers` have now.
    pub(super) fn ready<'a>(
        cell: &'a mut Option<Self>,
        ctx: &WgpuContext,
        layers: &[Layer],
        (experts, top_k): (usize, usize),
    ) -> Result<&'a Self, Qwen4Error> {
        let fresh = match cell.take().filter(|gpu| gpu.fits(layers)) {
            Some(gpu) => gpu,
            None => Self::new(ctx, layers, experts, top_k)?,
        };
        let gpu = cell.insert(fresh);
        gpu.sync(ctx, layers)?;
        Ok(gpu)
    }

    fn new(
        ctx: &WgpuContext,
        layers: &[Layer],
        experts: usize,
        top_k: usize,
    ) -> Result<Self, Qwen4Error> {
        let held: Vec<Vec<Option<u32>>> = layers
            .iter()
            .map(|layer| vec![None; layer.moe.table.expert_of.len()])
            .collect();
        let slots = held.iter().map(Vec::len).max().unwrap_or(0);
        Ok(Self {
            table: ResidentTable::new(ctx, layers.len(), experts, slots).map_err(Qwen4Error)?,
            // An entry for every row of a wide pass; a step uses the first.
            log: RouteLog::new(ctx, layers.len() * WIDE_ROWS, top_k).map_err(Qwen4Error)?,
            held,
        })
    }

    /// Whether the buffers fit the slots that `layers` have now.
    fn fits(&self, layers: &[Layer]) -> bool {
        let slots = layers.iter().map(|layer| layer.moe.table.expert_of.len());
        self.held.iter().map(Vec::len).eq(slots)
    }

    /// Brings the table on the GPU to the slots of `layers`, with one write.
    fn sync(&mut self, ctx: &WgpuContext, layers: &[Layer]) -> Result<(), Qwen4Error> {
        let mut gone = Vec::new();
        let mut come = Vec::new();
        for (l, (held, layer)) in self.held.iter().zip(layers).enumerate() {
            let slots = held.iter().zip(&layer.moe.table.expert_of);
            for (slot, (&held, &now)) in slots.enumerate() {
                if held == now {
                    continue;
                }
                let change = |expert, slot| TableChange {
                    layer: l,
                    expert,
                    slot,
                };
                gone.extend(held.map(|e| change(e, None)));
                come.extend(now.map(|e| change(e, Some(slot as u32))));
            }
        }
        // An expert that moved to another slot is in both lists, and the
        // later entry holds.
        gone.append(&mut come);
        self.table.write(ctx, &gone).map_err(Qwen4Error)?;
        for (held, layer) in self.held.iter_mut().zip(layers) {
            held.clone_from(&layer.moe.table.expert_of);
        }
        Ok(())
    }

    /// What the kernels of layer `l` need, with `entry` of the log.
    fn args(&self, l: usize, entry: usize) -> ResidentArgs<'_> {
        ResidentArgs {
            table: &self.table,
            log: &self.log,
            layer: l,
            entry,
        }
    }

    /// Records the router of layer `l` for one token. What it wanted goes to
    /// `entry` of the log.
    pub(super) fn route(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        block: &MoeBlock<'_>,
        (l, entry): (usize, usize),
        x: &UnifiedTensor,
    ) -> Result<RoutedBlock, Qwen4Error> {
        engine
            .moe_block_route_resident(ctx, block, x, &self.args(l, entry))
            .map_err(Qwen4Error)
    }

    /// Records the experts that `routed` picked.
    pub(super) fn run_routed(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        block: &MoeBlock<'_>,
        (l, entry): (usize, usize),
        (x, out): (&UnifiedTensor, &UnifiedTensor),
        routed: &RoutedBlock,
    ) -> Result<(), Qwen4Error> {
        engine
            .moe_block_run_routed(ctx, block, x, out, &self.args(l, entry), routed)
            .map_err(Qwen4Error)
    }

    /// Hands the work so far to the GPU and starts the copy of what the
    /// entries `entries` of the log wanted, with their router logits, one
    /// tensor of `routers` each. For [`layer_routes`].
    pub(super) fn start_routes(
        &self,
        ctx: &WgpuContext,
        entries: std::ops::Range<usize>,
        routers: &[UnifiedTensor],
    ) -> Result<PendingRoutes, Qwen4Error> {
        let routers: Vec<&UnifiedTensor> = routers.iter().collect();
        self.log
            .start_read(ctx, entries, &routers)
            .map_err(Qwen4Error)
    }
}

/// What each of some layers wanted, with its part of `logits`, the router
/// logits of all of them end to end.
pub(super) fn layer_routes(wanted: Vec<MoeRouting>, logits: &[f32]) -> Vec<LayerRoute> {
    let experts = (logits.len() / wanted.len().max(1)).max(1);
    wanted
        .into_iter()
        .zip(logits.chunks_exact(experts))
        .map(|(wanted, logits)| LayerRoute {
            wanted,
            logits: logits.to_vec(),
        })
        .collect()
}
