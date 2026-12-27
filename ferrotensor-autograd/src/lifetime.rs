//! Lifetime analysis of a training step, and the static arena it feeds.
//!
//! The first step of a run is traced: every temporary of its forward pass,
//! backward pass and optimizer is recorded with the operation that made it, the
//! one that dropped it, its size and its alignment ([`Lifetime`]).
//! [`StepPlan`] turns those into offsets in as few slabs as wgpu's binding rules
//! allow, and [`StaticArena`] runs the following steps from them.
//!
//! An operation here is one birth or death of a tensor, counted through the
//! step.
//!
//! A step with a tensor the plan has no free place for takes it from the buffer
//! pool and is planned again when it ends, with every place as large as the
//! larger of the two, at most [`MAX_REPLANS`] times. So is a step that had to
//! move a range because two places of one slab were bound where they may not
//! be; a new plan keeps apart every pair an earlier one did. A shorter step
//! mostly fits as it is, but one small enough to run other kernels may not. Before a pass
//! larger than any before at its place, [`StaticArena::resume_sized`] frees the
//! slabs, traces the rest of the step and plans again. Work that runs other code
//! than the plan was traced from, such as the one sequence left over at the end
//! of an epoch, is left to the pool ([`StaticArena::leave_to_pool`]) so that it
//! does not undo the plan.

use ferrotensor_backend::{
    plan_arena_apart, AllocSite, ArenaCounters, ArenaError, ArenaItem, ArenaLayout, ArenaLimits,
    LayoutSlot, SlabRange, StepTrace, WgpuContext, ARENA_ALIGNMENT,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The most times a run plans its arena again: enough for the lengths of its
/// batches to grow to their largest.
pub const MAX_REPLANS: u32 = 64;

/// The life of one tensor of a traced step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lifetime {
    /// Operation that made the tensor.
    pub birth_op: u64,
    /// Operation that dropped it; `None` when it outlived the step.
    pub death_op: Option<u64>,
    /// Its size in bytes, in whole 32-bit words.
    pub byte_size: u64,
    /// What its offset in the arena is a multiple of.
    pub alignment: u64,
}

/// The lifetimes of a traced step's tensors, in the order they were made.
#[must_use]
pub fn lifetimes(trace: &StepTrace) -> Vec<Lifetime> {
    trace
        .nodes
        .iter()
        .map(|node| Lifetime {
            birth_op: node.birth_op,
            death_op: node.death_op,
            byte_size: node.bytes,
            alignment: ARENA_ALIGNMENT,
        })
        .collect()
}

/// A temporary as the next step finds it: its site and its turn there.
type Turn = (AllocSite, usize);

/// Where the temporaries of one step go.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPlan {
    /// The slabs and the places, for [`WgpuContext::arena_install`].
    pub layout: ArenaLayout,
    /// The most padded bytes of planned tensors alive at once.
    pub peak_live_bytes: u64,
    /// Bytes of the planned slabs.
    pub arena_bytes: u64,
    /// Tensors that have a place.
    pub planned: usize,
    /// Tensors that outlived the step; they stay in the buffer pool.
    pub survivors: usize,
    /// Pairs that may not share a GPU buffer, bound by this step or by one
    /// planned before it.
    apart: HashSet<(Turn, Turn)>,
}

impl StepPlan {
    /// Places the tensors of `trace` that died inside the step.
    ///
    /// Without `previous` the trace is of a first step: what outlives it is
    /// state made once, such as the optimizer's moments, and is left out. With
    /// `previous` a survivor keeps its turn in the plan and no place, since a
    /// later step made it and the next may again, and a place is as large as the
    /// larger of the new tensor and the one that had its turn before.
    ///
    /// # Errors
    ///
    /// As [`plan_arena_apart`].
    pub fn new(
        trace: &StepTrace,
        previous: Option<&StepPlan>,
        limits: &ArenaLimits,
    ) -> Result<Self, ArenaError> {
        // What each turn of each site had before.
        let mut before: HashMap<AllocSite, Vec<u64>> = HashMap::new();
        for slot in previous.iter().flat_map(|plan| &plan.layout.slots) {
            let bytes = slot.place.map_or(0, |place| place.bytes);
            before.entry(slot.site).or_default().push(bytes);
        }

        let mut turns: HashMap<AllocSite, usize> = HashMap::new();
        // The site and turn of each node.
        let mut nth = Vec::with_capacity(trace.nodes.len());
        let mut items = Vec::new();
        // The item of each node, if it has one.
        let mut item_of = vec![None; trace.nodes.len()];
        let mut survivors = 0;
        for (at, (node, life)) in trace.nodes.iter().zip(lifetimes(trace)).enumerate() {
            // Every tensor of a site takes a turn, as each request does when
            // the arena serves them.
            let turn = turns.entry(node.site).or_insert(0);
            let had = before.get(&node.site).and_then(|sizes| sizes.get(*turn));
            nth.push((node.site, *turn));
            *turn += 1;
            let Some(death) = life.death_op else {
                survivors += 1;
                continue;
            };
            item_of[at] = Some(items.len());
            items.push(ArenaItem {
                id: items.len() as u64,
                birth: life.birth_op,
                death,
                bytes: had.map_or(life.byte_size, |&had| had.max(life.byte_size)),
                align: life.alignment,
                shareable: true,
            });
        }
        // A step that runs other kernels need not bind what an earlier one did,
        // so the pairs of earlier plans stay.
        let mut pairs = previous.map(|plan| plan.apart.clone()).unwrap_or_default();
        pairs.extend(
            trace
                .apart
                .iter()
                .filter_map(|&(a, b)| nth.get(a).copied().zip(nth.get(b).copied())),
        );
        let item_at: HashMap<Turn, usize> = nth
            .iter()
            .zip(&item_of)
            .filter_map(|(&turn, &item)| Some((turn, item?)))
            .collect();
        let mut apart: Vec<(usize, usize)> = pairs
            .iter()
            .filter_map(|(a, b)| item_at.get(a).copied().zip(item_at.get(b).copied()))
            .collect();
        // A set has no order of its own, and the same trace must give one plan.
        apart.sort_unstable();
        let plan = plan_arena_apart(&items, &apart, limits)?;

        let slots = trace
            .nodes
            .iter()
            .zip(&item_of)
            .filter_map(|(node, &item)| {
                let place = item.and_then(|item| {
                    let (to, bytes) = (plan.placements.get(item)?, items.get(item)?.bytes);
                    Some(SlabRange {
                        slab: to.slab,
                        offset: to.offset,
                        bytes: bytes.next_multiple_of(ARENA_ALIGNMENT),
                    })
                });
                (place.is_some() || previous.is_some()).then_some(LayoutSlot {
                    site: node.site,
                    place,
                })
            })
            .collect();
        Ok(Self {
            layout: ArenaLayout {
                slab_bytes: plan.slab_bytes,
                slots,
            },
            peak_live_bytes: plan.lower_bound_bytes,
            arena_bytes: plan.arena_bytes,
            planned: items.len(),
            survivors,
            apart: pairs,
        })
    }
}

/// What a run's arena came to.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ArenaStats {
    /// Bytes of the slabs.
    pub arena_bytes: u64,
    /// The most bytes of planned tensors alive at once.
    pub peak_live_bytes: u64,
    /// Number of slabs.
    pub slabs: usize,
    /// Tensors the plan holds a place for.
    pub planned_tensors: usize,
    /// Steps run, the traced first one included.
    pub steps: u64,
    /// Times the plan was made again.
    pub replans: u32,
    /// Tensors served from the arena.
    pub served: u64,
    /// GPU buffers taken outside the arena in the steps after the first.
    pub allocations_after_first_step: u64,
    /// Bindings and copies that needed a temporary of their own.
    pub moved: u64,
    /// Pieces of work left to the buffer pool
    /// ([`StaticArena::leave_to_pool`]).
    pub left_to_pool: u64,
}

impl ArenaStats {
    /// Peak live bytes over arena bytes; 1 before there is an arena.
    #[must_use]
    pub fn utilization(&self) -> f64 {
        if self.arena_bytes == 0 {
            1.0
        } else {
            self.peak_live_bytes as f64 / self.arena_bytes as f64
        }
    }
}

/// Runs the steps of a training run from a static arena.
///
/// Call [`resume`](Self::resume) before the work of a step, or
/// [`resume_sized`](Self::resume_sized) where its size is known and varies,
/// [`pause`](Self::pause) around work that is not part of it, such as an
/// evaluation between two accumulation passes, and
/// [`finish_step`](Self::finish_step) once the optimizer has stepped and the
/// gradients are dropped. [`release_slabs`](Self::release_slabs) gives the
/// slabs' memory to other work. Dropping it frees the slabs. A context runs
/// one at a time.
#[derive(Debug)]
pub struct StaticArena {
    ctx: Arc<WgpuContext>,
    plan: Option<StepPlan>,
    /// Whether [`release_slabs`](Self::release_slabs) freed the slabs of the
    /// plan, so that the next step has to make them again.
    released: bool,
    /// Set when the slabs were released inside the open step, whose trace
    /// then holds only what came after.
    cut: bool,
    /// The largest size of each pass of a step, by its place in the step, as
    /// [`resume_sized`](Self::resume_sized) was told.
    largest: Vec<Vec<u64>>,
    /// Passes of the open step so far.
    passes: usize,
    /// Whether the open step outgrew the plan and is traced again.
    retracing: bool,
    steps: u64,
    replans: u32,
    left_to_pool: u64,
    /// The context's counters when the first plan was made.
    base: ArenaCounters,
}

impl StaticArena {
    /// An arena on `ctx` that traces the first step it sees.
    #[must_use]
    pub fn new(ctx: Arc<WgpuContext>) -> Self {
        Self {
            ctx,
            plan: None,
            released: false,
            cut: false,
            largest: Vec::new(),
            passes: 0,
            retracing: false,
            steps: 0,
            replans: 0,
            left_to_pool: 0,
            base: ArenaCounters::default(),
        }
    }

    /// Opens a step, or takes up the one [`pause`](Self::pause) set aside.
    /// Slabs that [`release_slabs`](Self::release_slabs) freed are made again
    /// first.
    pub fn resume(&mut self) {
        if std::mem::take(&mut self.released) {
            if let Some(plan) = &self.plan {
                self.ctx.arena_install(&plan.layout);
            }
        }
        self.ctx.arena_resume();
    }

    /// [`resume`](Self::resume) for a pass whose work has the size `size`,
    /// such as its rows, their length and the rows its loss is taken at. A
    /// pass larger in any of these than every pass before it at the same place
    /// of a step is not served from the plan: the slabs are freed first, so
    /// that they are not held next to buffers for the same work, and the rest
    /// of the step is traced for a new plan.
    pub fn resume_sized(&mut self, size: &[u64]) {
        let pass = self.passes;
        self.passes += 1;
        let grew = match self.largest.get_mut(pass) {
            Some(most) => {
                let grew = size.iter().zip(most.iter()).any(|(now, most)| now > most);
                for (most, &now) in most.iter_mut().zip(size) {
                    *most = (*most).max(now);
                }
                grew
            }
            None => {
                self.largest.push(size.to_vec());
                true
            }
        };
        self.ctx
            .memory()
            .log_line(|| format!("pass\t{pass}\t{size:?}\t{}", u8::from(grew)));
        if grew && self.plan.is_some() && !self.retracing {
            self.ctx.arena_retrace();
            self.released = false;
            self.retracing = true;
        } else {
            self.resume();
        }
    }

    /// Sets the open step aside.
    pub fn pause(&self) {
        self.ctx.arena_pause();
    }

    /// Counts work of the run that takes its tensors from the buffer pool
    /// because it runs other code than the plan was traced from. Call it where
    /// [`resume`](Self::resume) would be.
    pub fn leave_to_pool(&mut self) {
        self.left_to_pool += 1;
    }

    /// Frees the slabs and the pool's idle buffers and keeps the plan, so that
    /// other work, such as an evaluation, has their memory. The next
    /// [`resume`](Self::resume) makes the slabs again. Inside a step, a tensor
    /// still held moves to a buffer of its own, and the plan is kept as it is
    /// at the end of that step.
    pub fn release_slabs(&mut self) {
        if self.plan.is_some() && !self.released {
            self.ctx.memory().log_line(|| "release".to_string());
            self.cut |= !self.ctx.arena_close().nodes.is_empty();
            self.ctx.arena_release();
            self.released = true;
            self.retracing = false;
        }
    }

    /// The plan the steps run from, once the first has ended.
    #[must_use]
    pub fn plan(&self) -> Option<&StepPlan> {
        self.plan.as_ref()
    }

    /// Ends the open step. The first step is planned and the slabs are made; a
    /// later one that had a tensor with no free place, that moved a range, or
    /// that outgrew the plan, is planned again. Nothing happens when no step is open.
    ///
    /// # Errors
    ///
    /// As [`plan_arena_apart`]; the steps then go on without a new plan.
    pub fn finish_step(&mut self) -> Result<(), ArenaError> {
        let trace = self.ctx.arena_close();
        let passes = std::mem::take(&mut self.passes);
        self.retracing = false;
        let cut = std::mem::take(&mut self.cut);
        if trace.nodes.is_empty() {
            return Ok(());
        }
        self.steps += 1;
        // A step that outgrew the plan freed its slabs, so it needs a new one
        // however often the plan was made before. What is left of a step cut
        // by a release is too little to plan from.
        if self.plan.is_some()
            && !trace.retraced
            && (cut || (trace.misfits == 0 && trace.moved == 0) || self.replans >= MAX_REPLANS)
        {
            return Ok(());
        }
        let limits = ArenaLimits::new(self.ctx.device.limits().max_buffer_size);
        let plan = StepPlan::new(&trace, self.plan.as_ref(), &limits)?;
        self.ctx.memory().log_line(|| {
            let why = if self.plan.is_none() {
                "first"
            } else if trace.retraced {
                "retraced"
            } else {
                "misfit-or-moved"
            };
            format!(
                "plan\t{why}\t{}\t{}\t{:?}",
                trace.misfits, trace.moved, plan.layout.slab_bytes
            )
        });
        self.ctx.arena_install(&plan.layout);
        if self.plan.is_some() {
            self.replans += 1;
        } else {
            self.base = self.ctx.arena_counters();
        }
        self.plan = Some(plan);
        // The new plan has places for this step's passes and no others.
        self.largest.truncate(passes);
        Ok(())
    }

    /// What the arena came to so far.
    #[must_use]
    pub fn stats(&self) -> ArenaStats {
        let Some(plan) = &self.plan else {
            return ArenaStats {
                steps: self.steps,
                left_to_pool: self.left_to_pool,
                ..ArenaStats::default()
            };
        };
        let now = self.ctx.arena_counters();
        ArenaStats {
            // The plan's sizes while the slabs are freed.
            arena_bytes: if self.released || self.retracing {
                plan.layout.slab_bytes.iter().sum()
            } else {
                self.ctx.arena_slab_bytes().iter().sum()
            },
            peak_live_bytes: plan.peak_live_bytes,
            slabs: plan.layout.slab_bytes.len(),
            planned_tensors: plan.planned,
            steps: self.steps,
            replans: self.replans,
            served: now.served - self.base.served,
            allocations_after_first_step: now.allocated - self.base.allocated,
            moved: now.moved - self.base.moved,
            left_to_pool: self.left_to_pool,
        }
    }
}

impl Drop for StaticArena {
    fn drop(&mut self) {
        // While unwinding, the context may be what failed.
        if !std::thread::panicking() {
            self.ctx.arena_release();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use ferrotensor_backend::{DType, TraceNode};

    fn node(site: AllocSite, bytes: u64, birth: u64, death: Option<u64>) -> TraceNode {
        TraceNode {
            site,
            bytes,
            birth_op: birth,
            death_op: death,
            in_arena: false,
        }
    }

    fn places(plan: &StepPlan) -> Vec<Option<(usize, u64, u64)>> {
        plan.layout
            .slots
            .iter()
            .map(|slot| slot.place.map(|p| (p.slab, p.offset, p.bytes)))
            .collect()
    }

    #[test]
    fn a_first_step_leaves_out_what_outlives_it() {
        let site = AllocSite::here(DType::FP32, 1);
        // 0 makes 1, 1 makes 2; 3 is state that stays.
        let trace = StepTrace {
            nodes: vec![
                node(site, 1000, 1, Some(4)),
                node(site, 1000, 2, Some(6)),
                node(site, 64, 3, None),
                node(site, 1000, 5, Some(7)),
            ],
            apart: vec![(0, 1), (1, 3), (1, 2)],
            misfits: 0,
            moved: 0,
            retraced: false,
        };
        let plan = StepPlan::new(&trace, None, &ArenaLimits::new(1 << 30)).unwrap();
        // The third tensor takes the place of the first once that is dropped,
        // and the second is in the other slab.
        let places: Vec<(usize, u64, u64)> = places(&plan).into_iter().flatten().collect();
        assert_eq!(places.len(), 3);
        assert_eq!(places[0], places[2]);
        assert_ne!(places[0].0, places[1].0);
        assert!(places
            .iter()
            .all(|&(_, at, bytes)| (at, bytes) == (0, 1024)));
        assert_eq!(plan.layout.slab_bytes, [1024, 1024]);
        assert_eq!((plan.planned, plan.survivors), (3, 1));
        assert_eq!((plan.peak_live_bytes, plan.arena_bytes), (2048, 2048));
        assert_eq!(lifetimes(&trace)[2].death_op, None);
        assert_eq!(lifetimes(&trace)[0].alignment, 256);
    }

    #[test]
    fn a_second_plan_keeps_the_larger_size_and_the_turn_of_a_survivor() {
        let (a, b) = (
            AllocSite::here(DType::FP32, 2),
            AllocSite::here(DType::FP32, 2),
        );
        let limits = ArenaLimits::new(1 << 30);
        let trace = |first: u64, second: u64, survivor: bool| StepTrace {
            nodes: vec![
                node(a, first, 1, Some(3)),
                node(b, 8, 2, (!survivor).then_some(5)),
                node(a, second, 4, Some(6)),
            ],
            apart: Vec::new(),
            misfits: 1,
            moved: 0,
            retraced: false,
        };
        let old = StepPlan::new(&trace(4096, 256, false), None, &limits).unwrap();
        let new = StepPlan::new(&trace(512, 1024, true), Some(&old), &limits).unwrap();
        assert_eq!(places(&new), [Some((0, 0, 4096)), None, Some((0, 0, 1024))]);
        assert_eq!(new.layout.slots[1].site, b);
        assert_eq!(new.survivors, 1);
        // A survivor ahead of a later tensor of its site keeps the turn too.
        let kept = StepTrace {
            nodes: vec![node(a, 64, 1, None), node(a, 64, 2, Some(3))],
            apart: Vec::new(),
            misfits: 1,
            moved: 0,
            retraced: false,
        };
        let after = StepPlan::new(&kept, Some(&new), &limits).unwrap();
        assert_eq!(places(&after), [None, Some((0, 0, 1024))]);
    }

    #[test]
    fn a_new_plan_keeps_apart_what_an_earlier_step_bound_together() {
        let site = AllocSite::here(DType::FP32, 1);
        let limits = ArenaLimits::new(1 << 30);
        // Two tensors alive at once.
        let trace = |apart: Vec<(usize, usize)>| StepTrace {
            nodes: vec![node(site, 1000, 1, Some(3)), node(site, 1000, 2, Some(4))],
            apart,
            misfits: 1,
            moved: 0,
            retraced: false,
        };
        let slabs = |plan: &StepPlan| -> Vec<usize> {
            places(plan).into_iter().flatten().map(|p| p.0).collect()
        };
        let free = StepPlan::new(&trace(Vec::new()), None, &limits).unwrap();
        assert_eq!(slabs(&free), [0, 0]);
        let mut plan = StepPlan::new(&trace(vec![(0, 1)]), Some(&free), &limits).unwrap();
        // Two later steps that ran other kernels and did not bind the pair.
        for _ in 0..2 {
            plan = StepPlan::new(&trace(Vec::new()), Some(&plan), &limits).unwrap();
            let found = slabs(&plan);
            assert_eq!(found.len(), 2);
            assert_ne!(found[0], found[1]);
        }
    }
}
