//! Training with f16 activations: the switch on the [`Trainer`], the name of
//! the op whose values stopped being finite, and what f16 storage would do to
//! a batch.

use crate::{GradScaler, Labels, Tokens, TrainError, Trainer};
use ferrotensor_autograd::{watch_stores, Stored, Tensor};
use ferrotensor_backend::{DType, WgpuContext};
use ferrotensor_graph::lfm::Lfm2Model;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

/// The largest finite f16: a value above it in magnitude is stored as
/// infinity.
const F16_MAX: f32 = 65504.0;

/// Magnitudes up to 2^-25, half the smallest f16, are stored as zero.
const F16_ZERO_UP_TO: f32 = 1.0 / 33_554_432.0;

/// What f16 storage would do to the values one micro-batch writes before its
/// head, in its forward and backward passes (see
/// [`Trainer::precision_report`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrecisionReport {
    /// Values the ops wrote: their outputs and those outputs' gradients.
    pub values: u64,
    /// Of those, the ones above the f16 range, which f16 stores as infinity.
    pub above_range: u64,
    /// Of those, the ones that are not zero but that f16 stores as zero.
    pub to_zero: u64,
}

impl PrecisionReport {
    fn count(&mut self, values: &[f32]) {
        self.values += values.len() as u64;
        for magnitude in values.iter().map(|v| v.abs()) {
            if magnitude > F16_MAX {
                self.above_range += 1;
            } else if magnitude > 0.0 && magnitude <= F16_ZERO_UP_TO {
                self.to_zero += 1;
            }
        }
    }
}

impl std::fmt::Display for PrecisionReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "of {} activation and gradient values, f16 would store {} as infinity and {} as zero",
            self.values, self.above_range, self.to_zero
        )
    }
}

impl Trainer {
    /// Store the activations of training passes, and their gradients, as
    /// `dtype`, f32 or f16 (see [`Lfm2Model::set_activation_dtype`]). f16
    /// gradients need loss scaling, so f16 adds a [`GradScaler`] when there
    /// is none.
    ///
    /// # Errors
    ///
    /// If this device cannot store activations as `dtype`.
    pub fn with_activation_dtype(mut self, dtype: DType) -> Result<Self, TrainError> {
        self.model
            .set_activation_dtype(&self.engine, dtype)
            .map_err(TrainError)?;
        if dtype == DType::FP16 && self.scaler.is_none() {
            self.scaler = Some(GradScaler::new());
        }
        Ok(self)
    }

    /// Run one micro-batch forward and backward with f32 activations, as a
    /// training step at the current loss scale would, and count the values
    /// that f16 storage would turn into infinity or zero.
    ///
    /// From the final norm on, the passes compute in f32 and nothing is
    /// counted. Ops without an f16 path stay f32 under f16 activations too and
    /// are counted with the rest, so the counts are upper bounds. No step is
    /// taken and the gradients are cleared again. It needs the memory of an
    /// f32 step and reads every op's values back.
    ///
    /// # Errors
    ///
    /// If an accumulation window is open, or a pass fails.
    pub fn precision_report(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        loss_mask: Option<&[u8]>,
        train_params: &[Tensor],
    ) -> Result<PrecisionReport, TrainError> {
        if self.step_in_accum != 0 {
            return Err(TrainError(
                "a precision report runs between accumulation windows, not inside one".into(),
            ));
        }
        let activations = self.model.activation_dtype();
        self.model
            .set_activation_dtype(&self.engine, DType::FP32)
            .map_err(TrainError)?;
        let report = self.count_stores(input_ids, target_ids, loss_mask);
        self.optimizer.zero_grad(train_params);
        self.model
            .set_activation_dtype(&self.engine, activations)
            .map_err(TrainError)?;
        report
    }

    /// The counts of one forward and backward pass over a sequence.
    fn count_stores(
        &mut self,
        input_ids: &[u32],
        target_ids: &[u32],
        loss_mask: Option<&[u8]>,
    ) -> Result<PrecisionReport, TrainError> {
        let (inputs, targets, mask) = self.padded_sequence(input_ids, target_ids, loss_mask);
        let dropout_seed = Some(self.attention_dropout_seed());
        let head = self.supervised_head_rows(&targets, &mask, 1);
        let counts = Rc::new(RefCell::new((PrecisionReport::default(), false)));
        let seen_by = Rc::clone(&counts);
        let ctx = Arc::clone(&self.ctx);
        let final_norm = Arc::clone(&self.model.norm_f.weight.data);
        // Forward reaches the head after the blocks and backward before them,
        // both times through the final norm, whose output is the first f32
        // value of the head.
        let mut in_head = false;
        watch_stores(
            move |stored: Stored<'_>| {
                let at_final_norm = stored
                    .inputs
                    .iter()
                    .any(|t| Arc::ptr_eq(&t.data, &final_norm));
                in_head |= at_final_norm && !stored.gradient;
                if !in_head {
                    match pollster::block_on(stored.values.to_vec_widened(&ctx)) {
                        Ok(values) => seen_by.borrow_mut().0.count(&values),
                        Err(_) => seen_by.borrow_mut().1 = true,
                    }
                }
                in_head &= !(at_final_norm && stored.gradient);
            },
            || {
                let tokens = Tokens::One(&inputs);
                let out =
                    self.forward_to_head(tokens, dropout_seed, head.as_ref(), inputs.len())?;
                let labels = match &head {
                    Some(head) => Labels::Gathered(head),
                    None => Labels::Full(&targets, &mask),
                };
                let seed = self.backward_seed();
                if let Some(ce) = self.cross_entropy_of(&out, labels, 1, seed)? {
                    self.seeded_loss(&out, ce.grad, seed).backward(&self.engine);
                }
                Ok::<_, TrainError>(())
            },
        )?;
        let (report, lost) = *counts.borrow();
        if lost {
            return Err(TrainError(
                "a readback failed while counting values for the precision report".into(),
            ));
        }
        Ok(report)
    }

    /// Runs a micro-batch's passes. While the next skipped step would stop a
    /// run with f16 activations, the values the passes store are checked, so
    /// that the error can name the op whose values were not finite.
    pub(crate) fn watched<T>(
        &mut self,
        pass: impl FnOnce(&mut Self) -> Result<T, TrainError>,
    ) -> Result<T, TrainError> {
        if self.model.activation_dtype() != DType::FP16 || !self.stall_guard.stops_on_next_failure()
        {
            self.overflow_fault = None;
            return pass(self);
        }
        let names = parameter_names(&self.model);
        let (result, fault) = first_non_finite(Arc::clone(&self.ctx), names, || pass(self));
        if self.overflow_fault.is_none() {
            self.overflow_fault = fault;
        }
        result.map_err(|error| match &self.overflow_fault {
            Some(fault) => TrainError(format!(
                "{} With f16 activations, the first value that was not finite was in {fault}.",
                error.0
            )),
            None => error,
        })
    }
}

/// The name of every parameter, keyed by the address of its values.
fn parameter_names(model: &Lfm2Model) -> HashMap<usize, String> {
    model
        .named_params()
        .into_iter()
        .chain(model.named_lora_params())
        .map(|(name, tensor)| (Arc::as_ptr(&tensor.data) as usize, name))
        .collect()
}

/// Runs `pass` and returns, with its result, where the tape first stored a
/// value that is not finite: the op, and the last parameter read by then.
fn first_non_finite<T>(
    ctx: Arc<WgpuContext>,
    names: HashMap<usize, String>,
    pass: impl FnOnce() -> T,
) -> (T, Option<String>) {
    let found = Rc::new(RefCell::new(None));
    let seen_by = Rc::clone(&found);
    let mut last_read = None::<String>;
    let result = watch_stores(
        move |stored: Stored<'_>| {
            let read = stored
                .inputs
                .iter()
                .find_map(|t| names.get(&(Arc::as_ptr(&t.data) as usize)));
            if let Some(name) = read {
                last_read = Some(name.clone());
            }
            if seen_by.borrow().is_some() {
                return;
            }
            // A readback fails only on device loss, which the pass reports.
            let Ok(values) = pollster::block_on(stored.values.to_vec_widened(&ctx)) else {
                return;
            };
            if values.iter().all(|v| v.is_finite()) {
                return;
            }
            let what = if stored.gradient {
                "the gradient of the output"
            } else {
                "the output"
            };
            let weight = last_read
                .as_ref()
                .map_or_else(String::new, |name| format!(" (last weight read: {name})"));
            *seen_by.borrow_mut() = Some(format!("{what} of {}{weight}", stored.op));
        },
        pass,
    );
    let fault = found.borrow_mut().take();
    (result, fault)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn the_report_counts_what_f16_would_lose() {
        let mut report = PrecisionReport::default();
        let tiny = F16_ZERO_UP_TO;
        report.count(&[0.0, 1.0, -65504.0, 65505.0, -1.0e9, tiny, -tiny, tiny * 1.5]);
        assert_eq!(
            report,
            PrecisionReport {
                values: 8,
                above_range: 2,
                to_zero: 2,
            }
        );
    }
}
