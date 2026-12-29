//! Muse Glimmer 1.5 with its layers on several devices, for GPUs that do not hold all of
//! it alone.
//!
//! Each device has a run of layers and their part of the cache. A step goes through them
//! in turn. wgpu copies nothing from one device to another, so the rows between two parts
//! go through the memory of the host. Only one device works at a time: a step takes as
//! long as on one of them, and the crossings on top. Which conversation has which page is
//! known on the host and the same for all devices (see [`crate::paged`]).

use crate::model_builder::{BuildError, Lfm2ModelBuilder};
use crate::muse::MuseModel;
use crate::paged::{LayerShape, PagedModel, Place, Step};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use ferrotensor_loader::muse_config::MuseTextConfig;
use ferrotensor_loader::{Lfm2Config, WeightsContext};
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// The output head counts as this many layers when the layers are divided: its weight is
/// that large in the released model.
const HEAD: usize = 2;

/// The model over several devices.
pub struct MuseStages {
    stages: Vec<Stage>,
}

/// The layers of one device.
struct Stage {
    place: Place,
    /// Which layer of the whole model is its first.
    first: usize,
    /// Its layers; the embedding is with the first stage, the final norm and the head with
    /// the last.
    model: MuseModel,
    /// The count of f16 overflows seen so far (see
    /// [`ComputeEngine::coop_f16_overflows`]).
    overflows: AtomicU32,
}

impl Stage {
    /// The rows that its layers take: the embeddings of `ids`, or `before`, the output of
    /// the stage before.
    fn takes(&self, ids: &[u32], before: Option<&[f32]>) -> Tensor {
        let Place { ctx, engine } = &self.place;
        match before {
            None => self.model.embedded(ctx, engine, ids),
            Some(values) => {
                let shape = [1, ids.len(), values.len() / ids.len().max(1)];
                Tensor::frozen(ctx.clone(), UnifiedTensor::new(ctx, values, &shape))
            }
        }
    }

    /// The output of its layers for the rows of a step, in the memory of the host.
    fn run(&self, ids: &[u32], before: Option<&[f32]>, step: Step<'_>) -> Result<Vec<f32>, String> {
        let Place { ctx, engine } = &self.place;
        loop {
            let x = self.takes(ids, before);
            let [x, _] = self.model.step_on(engine, x, step, self.first);
            let routed = engine.coop_matmul_active();
            let counter = engine.coop_overflow_counter().filter(|_| routed);
            let read: Vec<&UnifiedTensor> = std::iter::once(&*x.data).chain(counter).collect();
            let read = pollster::block_on(UnifiedTensor::read_many(ctx, &read));
            let mut read = read.map_err(|e| e.to_string())?.into_iter();
            let rows = read.next().unwrap_or_default();
            let count = if counter.is_some() {
                let words = read.next().ok_or_else(|| {
                    "missing cooperative-matrix overflow counter readback".to_string()
                })?;
                Some(
                    words
                        .first()
                        .ok_or_else(|| {
                            "empty cooperative-matrix overflow counter readback".to_string()
                        })?
                        .to_bits(),
                )
            } else {
                None
            };
            if let Some(count) = count {
                if count != self.overflows.swap(count, Ordering::Relaxed) {
                    log::warn!("values went past the f16 range; the cooperative-matrix kernels of this device are off from now on");
                    engine.disable_coop();
                    continue;
                }
            }
            return Ok(rows);
        }
    }
}

impl MuseStages {
    /// Loads the model with its layers divided over `places`, with what goes into their
    /// products in 8 bits if `int8`
    /// ([`with_int8_activations`](Lfm2ModelBuilder::with_int8_activations)).
    ///
    /// # Errors
    /// As [`build_muse`](Lfm2ModelBuilder::build_muse), and when there are more places than
    /// layers, or none.
    pub fn build(
        places: &[Place],
        (weights, config): (&WeightsContext, &Lfm2Config),
        muse: &MuseTextConfig,
        int8: bool,
    ) -> Result<Self, BuildError> {
        let ranges = divide(&muse.layer_types, places.len()).ok_or_else(|| {
            BuildError::Other(format!(
                "a model of {} layers cannot be divided over {} devices",
                muse.layer_types.len(),
                places.len()
            ))
        })?;
        let stage = |(place, layers): (&Place, Range<usize>)| {
            let Place { ctx, engine } = place;
            let builder =
                Lfm2ModelBuilder::new(ctx.clone(), engine.clone(), weights, config.clone());
            Ok(Stage {
                place: place.clone(),
                first: layers.start,
                model: builder
                    .with_int8_activations(int8)
                    .build_muse_part(muse, layers)?,
                overflows: AtomicU32::new(0),
            })
        };
        let stages = places.iter().zip(ranges).map(stage);
        Ok(Self {
            stages: stages.collect::<Result<_, BuildError>>()?,
        })
    }

    /// The layers of each device.
    #[must_use]
    pub fn layers(&self) -> Vec<Range<usize>> {
        let of = |s: &Stage| s.first..s.first + s.model.layers.len();
        self.stages.iter().map(of).collect()
    }

    #[expect(clippy::unreachable, reason = "a model has a stage or is not built")]
    fn last(&self) -> &Stage {
        match self.stages.last() {
            Some(stage) => stage,
            None => unreachable!("a model without stages"),
        }
    }
}

/// The layers for each of `devices` devices, given the kind of every layer: about the same
/// work for each, with cuts where the pattern of the kinds begins again if there is room
/// for that, since layers of one kind share their pages. `None` without devices and with
/// more of them than layers.
fn divide(kinds: &[impl PartialEq], devices: usize) -> Option<Vec<Range<usize>>> {
    let layers = kinds.len();
    if devices == 0 || devices > layers {
        return None;
    }
    let repeats = |&p: &usize| kinds.iter().zip(&kinds[p..]).all(|(a, b)| a == b);
    let period = (1..=layers).find(repeats).unwrap_or(layers);
    let unit = if period * devices <= layers {
        period
    } else {
        1
    };
    let cut = |d: usize| {
        let even = (layers + HEAD) * d / devices;
        let whole = (even + unit / 2) / unit * unit;
        // Every device gets a layer.
        whole.clamp(d, layers - (devices - d))
    };
    let mut cuts: Vec<usize> = (0..=devices).map(cut).collect();
    cuts[devices] = layers;
    Some(cuts.windows(2).map(|w| w[0]..w[1]).collect())
}

impl PagedModel for MuseStages {
    fn device(&self) -> &Arc<WgpuContext> {
        &self.last().place.ctx
    }

    fn places(&self) -> Vec<Place> {
        self.stages.iter().map(|s| s.place.clone()).collect()
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        let mut shapes = Vec::new();
        for (device, stage) in self.stages.iter().enumerate() {
            let of = stage.model.layer_shapes()?;
            shapes.extend(of.into_iter().map(|shape| LayerShape { device, ..shape }));
        }
        Ok(shapes)
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        let last = self.last();
        let mut rows: Option<Vec<f32>> = None;
        for stage in &self.stages[..self.stages.len() - 1] {
            rows = Some(stage.run(ids, rows.as_deref(), step)?);
        }
        let x = last.takes(ids, rows.as_deref());
        let [_, normed] = last.model.step_on(engine, x, step, last.first);
        Ok(last.model.step_logits(engine, normed, (ids.len(), outputs)))
    }

    fn logit_cap(&self) -> Option<f32> {
        self.last().model.logit_cap()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::divide;

    #[test]
    fn layers_are_divided_where_their_pattern_begins_again() {
        let muse = [1, 1, 1, 0].repeat(13);
        let one = divide(&muse, 1).expect("one");
        assert_eq!((one.len(), one[0].clone()), (1, 0..52));
        assert_eq!(divide(&muse, 2).expect("two"), [0..28, 28..52]);
        assert_eq!(
            divide(&muse, 4).expect("four"),
            [0..12, 12..28, 28..40, 40..52]
        );
        // Too few layers for whole patterns, and one for each device.
        let small = [1, 1, 1, 0];
        assert_eq!(divide(&small, 2).expect("two"), [0..3, 3..4]);
        assert_eq!(divide(&small, 3).expect("three"), [0..2, 2..3, 3..4]);
        assert_eq!(divide(&small, 4).expect("four"), [0..1, 1..2, 2..3, 3..4]);
        assert_eq!(divide(&small, 5), None);
        assert_eq!(divide(&small, 0), None);
    }
}
