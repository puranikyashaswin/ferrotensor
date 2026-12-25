//! AdamW Optimizer
//!
//! Adam with decoupled weight decay. Updates run as tensor ops on the
//! parameters' device.

use std::sync::{Arc, RwLock};

use super::{clip_grad_norm, Optimizer};
use crate::tensor::{lock_two, no_grad, Storage, Tensor};

/// AdamW optimizer - Adam with decoupled weight decay.
///
/// Per step `t`: `m = b1 m + (1 - b1) g`, `v = b2 v + (1 - b2) g^2`,
/// `p = p (1 - lr wd) - lr m_hat / (sqrt(v_hat) + eps)` with bias-corrected
/// `m_hat`, `v_hat`. Set `weight_decay(0.0)` for plain Adam.
///
/// # Example
/// ```rust
/// use ferrotensor::prelude::*;
///
/// let device = Device::cpu();
/// let model = nn::Linear::new(10, 5, &device);
/// let mut optimizer = optim::AdamW::new(model.parameters(), 1e-3).clip_grad_norm(1.0);
///
/// let x = Tensor::randn(&[8, 10], &device);
/// let loss = model.forward(&x).square().mean();
/// optimizer.zero_grad();
/// loss.backward();
/// optimizer.step();
/// ```
pub struct AdamW {
    params: Vec<Tensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    t: usize,
    max_grad_norm: Option<f32>,
    /// First and second moment estimates, created on first use.
    moments: Vec<Option<(Tensor, Tensor)>>,
}

impl AdamW {
    /// Create AdamW with betas (0.9, 0.999), eps 1e-8, weight decay 0.01.
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self {
        Self::with_params(params, lr, 0.9, 0.999, 1e-8, 0.01)
    }

    /// Create AdamW with custom hyperparameters.
    pub fn with_params(
        params: Vec<Tensor>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        let num_params = params.len();
        Self {
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            t: 0,
            max_grad_norm: None,
            moments: vec![None; num_params],
        }
    }

    /// Set weight decay.
    pub fn weight_decay(mut self, wd: f32) -> Self {
        self.weight_decay = wd;
        self
    }

    /// Set beta1 (momentum).
    pub fn beta1(mut self, beta1: f32) -> Self {
        self.beta1 = beta1;
        self
    }

    /// Set beta2 (RMS).
    pub fn beta2(mut self, beta2: f32) -> Self {
        self.beta2 = beta2;
        self
    }

    /// Set epsilon.
    pub fn eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// Clip the global gradient norm to `max_norm` before every step.
    pub fn clip_grad_norm(mut self, max_norm: f32) -> Self {
        self.max_grad_norm = Some(max_norm);
        self
    }

    /// Number of steps taken.
    pub fn steps(&self) -> usize {
        self.t
    }

    /// The parameters being optimized.
    pub fn params(&self) -> &[Tensor] {
        &self.params
    }
}

impl Optimizer for AdamW {
    #[expect(
        clippy::expect_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    fn step(&mut self) {
        if let Some(max_norm) = self.max_grad_norm {
            clip_grad_norm(&self.params, max_norm);
        }
        self.t += 1;
        let t = self.t as i32;
        let bias1 = 1.0 - self.beta1.powi(t);
        let bias2 = 1.0 - self.beta2.powi(t);
        // The CPU loop rounds as the tensor ops below do: a division by a bias
        // is a product with its inverse, and `lr` comes last.
        let inv_bias1 = 1.0 / bias1;
        let inv_bias2 = 1.0 / bias2;
        let one_minus_b1 = 1.0 - self.beta1;
        let one_minus_b2 = 1.0 - self.beta2;
        let decay = 1.0 - self.lr * self.weight_decay;
        no_grad(|| {
            for (param, moments) in self.params.iter().zip(&mut self.moments) {
                let Some(g) = param.grad() else { continue };
                let (m, v) = moments
                    .take()
                    .unwrap_or_else(|| (param.zeros_like(), param.zeros_like()));
                if let (
                    Storage::Cpu(p_lock),
                    Storage::Cpu(g_lock),
                    Storage::Cpu(m_lock),
                    Storage::Cpu(v_lock),
                ) = (&*param.storage, &*g.storage, &*m.storage, &*v.storage)
                {
                    if !Arc::ptr_eq(&param.storage, &g.storage) {
                        // Other threads can hold the parameter and its
                        // gradient. Only this optimizer holds `m` and `v`.
                        let (mut p_vals, g_vals) =
                            lock_two(p_lock, RwLock::write, g_lock, RwLock::read);
                        let mut m_vals = m_lock.write().expect("tensor lock poisoned");
                        let mut v_vals = v_lock.write().expect("tensor lock poisoned");
                        for (((pv, &gv), mv), vv) in p_vals
                            .iter_mut()
                            .zip(g_vals.iter())
                            .zip(m_vals.iter_mut())
                            .zip(v_vals.iter_mut())
                        {
                            *mv = *mv * self.beta1 + gv * one_minus_b1;
                            *vv = *vv * self.beta2 + (gv * gv) * one_minus_b2;
                            let denom = (*vv * inv_bias2).sqrt() + self.eps;
                            let update = ((*mv * inv_bias1) / denom) * self.lr;
                            *pv = if self.weight_decay != 0.0 {
                                *pv * decay - update
                            } else {
                                *pv - update
                            };
                        }
                        drop((p_vals, g_vals, m_vals, v_vals));
                        *moments = Some((m, v));
                        continue;
                    }
                }
                let m = m.mul_scalar(self.beta1).add(&g.mul_scalar(one_minus_b1));
                let v = v
                    .mul_scalar(self.beta2)
                    .add(&g.square().mul_scalar(one_minus_b2));
                let denom = v.div_scalar(bias2).sqrt().add_scalar(self.eps);
                let update = m.div_scalar(bias1).div(&denom).mul_scalar(self.lr);
                if self.weight_decay != 0.0 {
                    param.assign(&param.mul_scalar(decay).sub(&update));
                } else {
                    param.assign(&param.sub(&update));
                }
                *moments = Some((m, v));
            }
        });
    }

    fn zero_grad(&self) {
        for param in &self.params {
            param.zero_grad();
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

impl std::fmt::Debug for AdamW {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdamW")
            .field("lr", &self.lr)
            .field("beta1", &self.beta1)
            .field("beta2", &self.beta2)
            .field("eps", &self.eps)
            .field("weight_decay", &self.weight_decay)
            .field("t", &self.t)
            .field("num_params", &self.params.len())
            .finish()
    }
}
