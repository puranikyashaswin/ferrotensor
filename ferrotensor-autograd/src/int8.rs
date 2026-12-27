//! Training with int8 weights (`--precision q8-train`).
//!
//! The f32 weights stay the masters: the optimizer, the checkpoints and every
//! gradient are f32. [`Int8Weights`] keeps an int8 copy of each trained weight
//! matrix and redraws it by stochastic rounding at each optimizer step
//! ([`Q8Train`]); for evaluation it rounds to nearest instead
//! ([`Int8Weights::enter_nearest`]). While an [`Int8Scope`] lives,
//! [`Tensor::matmul`] and [`Tensor::matmul_bt`] read that copy in the forward
//! pass and in the input gradient. Products accumulate in f32. The trainer
//! may stage operands in f16 with loss scaling, or pack temporary int8
//! operands for forward and weight gradients. Saved activations, gradients,
//! embeddings, norms, biases and adapters stay f32.

use crate::{AutogradNode, Tensor};
use ferrotensor_backend::{
    q8::packed_words, AdamParams, ComputeEngine, DType, Epilogue, MemoryCategory, Q8Noise, Q8Order,
    Q8Train, UnifiedTensor, WgpuContext,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

mod screen;

thread_local! {
    /// The weights this thread's matmuls read as int8.
    static ACTIVE: RefCell<Option<Arc<Int8Weights>>> = const { RefCell::new(None) };
}

/// The int8 copies of a run's trained weight matrices.
pub struct Int8Weights {
    kernels: Q8Train,
    seed: u64,
    state: Mutex<State>,
    /// Measurement only: training products read int8-rounded operands
    /// ([`screen`]).
    screen: bool,
}

/// How the codes of the copies are rounded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Rounding {
    /// To nearest, as evaluation reads them.
    #[default]
    Nearest,
    /// Stochastically, with the noise of this optimizer step.
    Step(u64),
}

#[derive(Default)]
struct State {
    /// How the copies are rounded now.
    rounding: Rounding,
    /// Some(scaled) only in the trainer, never during nearest evaluation.
    training: Option<bool>,
    /// The trained matrices: buffer address to position among the trained
    /// parameters, which names the weight's rounding noise.
    trained: HashMap<usize, u32>,
    /// Copies by noise stream: the position doubled, plus one for a weight
    /// that is read transposed.
    copies: BTreeMap<u32, Int8Copy>,
    /// The first kernel that failed since [`Int8Weights::take_error`].
    error: Option<String>,
}

struct Int8Copy {
    /// Held so that its address in `trained` is not reused while the copy is.
    master: Arc<UnifiedTensor>,
    codes: Arc<UnifiedTensor>,
    order: Q8Order,
    /// The fused update has already drawn this optimizer step.
    prepared: Option<u64>,
}

/// What the int8 copies take, next to their f32 masters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Int8Report {
    /// Weight matrices read as int8.
    pub tensors: usize,
    /// Bytes of the int8 copies, codes and scales.
    pub copy_bytes: u64,
    /// Bytes of their f32 masters; an f16 copy would take half as many.
    pub master_bytes: u64,
}

/// While this lives, the thread's matmuls read the int8 copies; dropping it
/// restores what was there before.
#[must_use = "the int8 copies are read only while the scope lives"]
pub struct Int8Scope {
    previous: Option<Arc<Int8Weights>>,
    /// The scope is a thread's: it must be dropped where it was made.
    _thread: PhantomData<*const ()>,
}

impl Drop for Int8Scope {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.replace(self.previous.take()));
    }
}

fn address(weight: &Arc<UnifiedTensor>) -> usize {
    Arc::as_ptr(weight) as usize
}

impl Int8Weights {
    /// Compiles the kernels for the device. `seed` is the run's seed: with the
    /// optimizer step and each weight's position among the trained parameters
    /// it fixes every rounding, so a resumed run repeats an uninterrupted one.
    ///
    /// # Errors
    ///
    /// The device's message when it refuses a kernel.
    pub fn new(ctx: &WgpuContext, engine: &ComputeEngine, seed: u64) -> Result<Arc<Self>, String> {
        Ok(Arc::new(Self {
            kernels: Q8Train::new(ctx, engine)?,
            seed,
            state: Mutex::default(),
            screen: screen::requested(),
        }))
    }

    /// Makes the copies current for optimizer step `step` and makes this
    /// thread's matmuls read them until the returned scope is dropped. The
    /// weights read this way are the f32 matrices among `trained`; keep the
    /// scope alive through backward.
    ///
    /// # Errors
    ///
    /// When a copy cannot be redrawn.
    pub fn enter(
        self: &Arc<Self>,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        trained: &[Tensor],
        step: u64,
    ) -> Result<Int8Scope, String> {
        self.activate(ctx, engine, trained, Rounding::Step(step), None)
    }

    /// [`enter`](Self::enter) for evaluation: the copies are redrawn from the
    /// masters as they are now, rounded to nearest, so the weights alone fix
    /// what is read. The next `enter` draws its step's copies again. Not to be
    /// called while another scope lives, which would read these copies.
    ///
    /// # Errors
    ///
    /// As [`enter`](Self::enter).
    pub fn enter_nearest(
        self: &Arc<Self>,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        trained: &[Tensor],
    ) -> Result<Int8Scope, String> {
        self.activate(ctx, engine, trained, Rounding::Nearest, None)
    }

    /// Like [`enter`](Self::enter), and with a loss scaler (`scaled`) the
    /// products may run on the cooperative matrices its precision uses.
    ///
    /// # Errors
    /// As for [`enter`](Self::enter).
    pub fn enter_training(
        self: &Arc<Self>,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        trained: &[Tensor],
        step: u64,
        scaled: bool,
    ) -> Result<Int8Scope, String> {
        self.activate(ctx, engine, trained, Rounding::Step(step), Some(scaled))
    }

    fn activate(
        self: &Arc<Self>,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        trained: &[Tensor],
        rounding: Rounding,
        training: Option<bool>,
    ) -> Result<Int8Scope, String> {
        {
            let mut state = self.state();
            state.training = training;
            state.trained = trained
                .iter()
                .enumerate()
                .filter(|(_, p)| p.data.dtype == DType::FP32 && p.data.shape.len() == 2)
                .map(|(position, p)| (address(&p.data), position as u32))
                .collect();
            // Nothing tells whether the masters moved since they were last
            // rounded to nearest, so that rounding is drawn every time.
            if rounding == Rounding::Nearest || state.rounding != rounding {
                // A draw that fails half way leaves no step to be current.
                state.rounding = Rounding::Nearest;
                for (&stream, copy) in &mut state.copies {
                    if copy.prepared.take().map(Rounding::Step) != Some(rounding) {
                        self.draw(ctx, engine, copy, rounding, stream)?;
                    }
                }
                state.rounding = rounding;
            }
        }
        Ok(Int8Scope {
            previous: ACTIVE.with(|active| active.replace(Some(Arc::clone(self)))),
            _thread: PhantomData,
        })
    }

    /// Only one orientation owns the master update. If both are used, the
    /// second orientation follows the ordinary redraw path on next entry.
    pub(crate) fn update(
        &self,
        engine: &ComputeEngine,
        param: &Tensor,
        [grad, m, v]: [&UnifiedTensor; 3],
        adam: &AdamParams,
        factor: f32,
    ) -> bool {
        let mut state = self.state();
        let Rounding::Step(step) = state.rounding else {
            return false;
        };
        let Some(&position) = state.trained.get(&address(&param.data)) else {
            return false;
        };
        let next = step.wrapping_add(1);
        for stream in [position * 2, position * 2 + 1] {
            let Some(copy) = state.copies.get_mut(&stream) else {
                continue;
            };
            if !Arc::ptr_eq(&copy.master, &param.data) {
                continue;
            }
            let noise = Q8Noise {
                seed: self.seed,
                step: next as u32,
                stream,
            };
            if self.kernels.try_adamw(
                &param.ctx,
                engine,
                [&param.data, grad, m, v, &copy.codes],
                copy.order,
                noise,
                (adam, factor),
            ) {
                copy.prepared = Some(next);
                return true;
            }
        }
        false
    }

    /// Makes the next scope draw every copy again, also the ones a fused
    /// optimizer step prepared for it. For a caller that wrote masters or
    /// moved the step counter between steps, as a reloaded checkpoint does.
    #[doc(hidden)]
    pub fn invalidate_copies(&self) {
        let mut state = self.state();
        state.rounding = Rounding::Nearest;
        for copy in state.copies.values_mut() {
            copy.prepared = None;
        }
    }

    /// The first kernel failure since the last call. A product that failed
    /// read its f32 weight instead, or left a gradient unwritten, so the step
    /// must not be applied.
    pub fn take_error(&self) -> Option<String> {
        self.state().error.take()
    }

    /// The copy that products with `weight` read now, and the layout of the
    /// weight it was drawn from; `None` before the first such product.
    pub fn copy_of(&self, weight: &Tensor) -> Option<(Arc<UnifiedTensor>, Q8Order)> {
        self.state()
            .copies
            .values()
            .find(|copy| Arc::ptr_eq(&copy.master, &weight.data))
            .map(|copy| (Arc::clone(&copy.codes), copy.order))
    }

    /// The number of copies and their size.
    pub fn report(&self) -> Int8Report {
        let mut report = Int8Report::default();
        for copy in self.state().copies.values() {
            if let &[k, n] = copy.codes.shape.as_slice() {
                report.tensors += 1;
                report.copy_bytes += packed_words(k, n) as u64 * 4;
                report.master_bytes += (k * n) as u64 * 4;
            }
        }
        report
    }

    fn state(&self) -> MutexGuard<'_, State> {
        // A panic while the lock was held leaves the maps usable.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn fail(&self, error: String) {
        self.state().error.get_or_insert(error);
    }

    fn draw(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        copy: &Int8Copy,
        rounding: Rounding,
        stream: u32,
    ) -> Result<(), String> {
        let (master, codes, order) = (&copy.master, &copy.codes, copy.order);
        match rounding {
            Rounding::Nearest => self
                .kernels
                .quantize_nearest(ctx, engine, master, codes, order),
            Rounding::Step(step) => {
                let noise = Q8Noise {
                    seed: self.seed,
                    step: step as u32,
                    stream,
                };
                self.kernels
                    .quantize(ctx, engine, master, codes, order, noise)
            }
        }
    }

    /// The int8 copy of `weight` as a product reads it, made on its first
    /// use; `None` when `weight` is not one of the trained matrices.
    fn codes_of(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        weight: &Arc<UnifiedTensor>,
        order: Q8Order,
    ) -> Result<Option<Arc<UnifiedTensor>>, String> {
        let mut state = self.state();
        let Some(&position) = state.trained.get(&address(weight)) else {
            return Ok(None);
        };
        let stream = position * 2 + u32::from(order == Q8Order::OutputsFirst);
        if let Some(copy) = state.copies.get(&stream) {
            if Arc::ptr_eq(&copy.master, weight) {
                return Ok(Some(Arc::clone(&copy.codes)));
            }
        }
        let &[rows, cols] = weight.shape.as_slice() else {
            return Ok(None);
        };
        let (k, n) = match order {
            Q8Order::InputsFirst => (rows, cols),
            Q8Order::OutputsFirst => (cols, rows),
        };
        let codes = {
            let _tag = ctx.memory().scope(MemoryCategory::BaseWeights);
            Arc::new(Q8Train::empty_copy(ctx, k, n).map_err(|e| e.to_string())?)
        };
        let copy = Int8Copy {
            master: Arc::clone(weight),
            codes: Arc::clone(&codes),
            order,
            prepared: None,
        };
        self.draw(ctx, engine, &copy, state.rounding, stream)?;
        state.copies.insert(stream, copy);
        Ok(Some(codes))
    }

    /// The product of `a` with the copy of `b`, recorded for backward.
    fn product(
        self: &Arc<Self>,
        a: &Tensor,
        b: &Tensor,
        order: Q8Order,
        engine: &ComputeEngine,
    ) -> Result<Option<Tensor>, String> {
        let Some(codes) = self.codes_of(&a.ctx, engine, &b.data, order)? else {
            return Ok(None);
        };
        let (&[rows, _], &[_, n]) = (a.data.shape.as_slice(), codes.shape.as_slice()) else {
            return Err(format!("the input is {:?}, not [m, k]", a.data.shape));
        };
        let out = UnifiedTensor::empty(&a.ctx, &[rows, n]);
        let training = self.state().training;
        if let Some(scaled) = training {
            let rounded = if self.screen {
                Some(screen::rounded(&a.ctx, [(&a.data, screen::Along::Cols)])?)
            } else {
                None
            };
            let x = rounded.as_ref().map_or(&*a.data, |[x]| x);
            self.kernels.train_product(
                &a.ctx,
                engine,
                [x, &codes, &out],
                false,
                scaled,
                Epilogue::STORE,
            )?;
        } else {
            self.kernels
                .matmul(&a.ctx, engine, &a.data, &codes, &out, Epilogue::STORE)?;
        }
        let node = Arc::new(Int8MatMulNode {
            x: a.clone(),
            w: b.clone(),
            codes,
            order,
            weights: Arc::clone(self),
            training,
        });
        Ok(Some(Tensor::with_creator(a.ctx.clone(), out, node)))
    }

    /// The weights of `codes` in blocks along their outputs, as the input
    /// gradient of an int8-by-int8 product reads them: decoded, then rounded to
    /// nearest again, so that the copy's inputs are the weight's outputs.
    fn reblocked(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        codes: &UnifiedTensor,
        order: Q8Order,
    ) -> Result<UnifiedTensor, String> {
        let &[k, n] = codes.shape.as_slice() else {
            return Err(format!("the copy is {:?}, not [k, n]", codes.shape));
        };
        let (shape, flipped) = match order {
            Q8Order::InputsFirst => ([k, n], Q8Order::OutputsFirst),
            Q8Order::OutputsFirst => ([n, k], Q8Order::InputsFirst),
        };
        let dense = UnifiedTensor::empty(ctx, &shape);
        self.kernels.dequantize(ctx, engine, codes, &dense, order)?;
        let blocked = Q8Train::empty_copy(ctx, n, k).map_err(|e| e.to_string())?;
        self.kernels
            .quantize_nearest(ctx, engine, &dense, &blocked, flipped)?;
        Ok(blocked)
    }
}

/// [`Tensor::matmul`] from the int8 copy of `b`, when this thread's scope
/// holds `b`.
pub(crate) fn matmul(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Option<Tensor> {
    route(a, b, Q8Order::InputsFirst, engine)
}

/// [`Tensor::matmul_bt`] from the int8 copy of `b`, when this thread's scope
/// holds `b`.
pub(crate) fn matmul_bt(a: &Tensor, b: &Tensor, engine: &ComputeEngine) -> Option<Tensor> {
    route(a, b, Q8Order::OutputsFirst, engine)
}

/// `None` leaves the product to the f32 kernels: no scope, a weight it does
/// not hold, or a failed kernel, which [`Int8Weights::take_error`] reports.
fn route(a: &Tensor, b: &Tensor, order: Q8Order, engine: &ComputeEngine) -> Option<Tensor> {
    if !b.requires_grad || b.data.dtype != DType::FP32 {
        return None;
    }
    let weights = ACTIVE.with(|active| active.borrow().clone())?;
    match weights.product(a, b, order, engine) {
        Ok(out) => out,
        Err(e) => {
            weights.fail(e);
            None
        }
    }
}

/// Backward node of a product that read an int8 copy: the input gradient
/// reads the same copy, and the weight gradient goes straight through to the
/// f32 master.
struct Int8MatMulNode {
    x: Tensor,
    w: Tensor,
    codes: Arc<UnifiedTensor>,
    order: Q8Order,
    weights: Arc<Int8Weights>,
    training: Option<bool>,
}

impl Int8MatMulNode {
    fn input_grad(
        &self,
        grad: &UnifiedTensor,
        engine: &ComputeEngine,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        let kernels = &self.weights.kernels;
        let result = match self.training {
            Some(scaled) if self.weights.screen => {
                // Both operands in blocks along the outputs, as int8 by int8
                // reads them: the reblocked copy makes this a forward product.
                let ctx = &self.x.ctx;
                screen::rounded(ctx, [(grad, screen::Along::Cols)]).and_then(|[grad]| {
                    let weights = self
                        .weights
                        .reblocked(ctx, engine, &self.codes, self.order)?;
                    kernels.train_product(ctx, engine, [&grad, &weights, out], false, scaled, ep)
                })
            }
            Some(scaled) => kernels.train_product(
                &self.x.ctx,
                engine,
                [grad, &self.codes, out],
                true,
                scaled,
                ep,
            ),
            None => kernels.input_grad(&self.x.ctx, engine, grad, &self.codes, out, ep),
        };
        if let Err(e) = result {
            self.weights.fail(e);
        }
    }

    fn weight_grad(
        &self,
        grad: &UnifiedTensor,
        engine: &ComputeEngine,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        let kernels = &self.weights.kernels;
        let result = match self.training {
            Some(scaled) if self.weights.screen => screen::rounded(
                &self.x.ctx,
                [
                    (&*self.x.data, screen::Along::Rows),
                    (grad, screen::Along::Rows),
                ],
            )
            .and_then(|[x, grad]| {
                kernels.train_weight_grad(
                    &self.x.ctx,
                    engine,
                    [&x, &grad, out],
                    self.order,
                    scaled,
                    ep,
                )
            }),
            Some(scaled) => kernels.train_weight_grad(
                &self.x.ctx,
                engine,
                [&self.x.data, grad, out],
                self.order,
                scaled,
                ep,
            ),
            None => {
                kernels.weight_grad(&self.x.ctx, engine, &self.x.data, grad, out, self.order, ep)
            }
        };
        if let Err(e) = result {
            self.weights.fail(e);
        }
    }
}

impl AutogradNode for Int8MatMulNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone(), self.w.clone()]
    }

    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // As in MatMulNode, an input that needs no gradient gets a
        // placeholder that backward never reads.
        let grad_x = if self.x.requires_grad {
            let g = UnifiedTensor::zeros(&self.x.ctx, &self.x.data.shape);
            self.input_grad(grad, engine, &g, Epilogue::STORE);
            g
        } else {
            UnifiedTensor::empty(&self.x.ctx, &[1])
        };
        let grad_w = if self.w.requires_grad {
            let g = UnifiedTensor::zeros(&self.w.ctx, &self.w.data.shape);
            self.weight_grad(grad, engine, &g, Epilogue::STORE);
            g
        } else {
            UnifiedTensor::empty(&self.w.ctx, &[1])
        };
        vec![grad_x, grad_w]
    }

    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        if self.x.requires_grad {
            self.x
                .accumulate_grad_with(engine, |out, ep| self.input_grad(grad, engine, out, ep));
        }
        if self.w.requires_grad {
            self.w
                .accumulate_grad_with(engine, |out, ep| self.weight_grad(grad, engine, out, ep));
        }
        true
    }
}
