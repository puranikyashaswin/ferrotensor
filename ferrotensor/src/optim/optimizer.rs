//! Optimizer Trait and gradient clipping.

use crate::tensor::{no_grad, Storage, Tensor};

/// Base trait for all optimizers.
pub trait Optimizer {
    /// Perform one optimization step (update parameters from their grads).
    fn step(&mut self);

    /// Zero all parameter gradients.
    fn zero_grad(&self);

    /// Get the learning rate.
    fn lr(&self) -> f32;

    /// Set the learning rate.
    fn set_lr(&mut self, lr: f32);
}

/// Scale gradients so their global L2 norm is at most `max_norm`.
///
/// Returns the norm before clipping (useful for logging). Parameters without
/// a gradient are skipped.
///
/// # Example
/// ```rust
/// use ferrotensor::prelude::*;
///
/// let w = Tensor::from_data(&[3.0, 4.0], &[2], &Device::cpu()).requires_grad_();
/// w.mul(&w).sum().mul_scalar(0.5).backward(); // grad = w = [3, 4], norm 5
/// let norm = optim::clip_grad_norm(&[w.clone()], 1.0);
/// assert!((norm - 5.0).abs() < 1e-6);
/// let g = w.grad().unwrap().to_vec();
/// assert!((g[0] - 0.6).abs() < 1e-5 && (g[1] - 0.8).abs() < 1e-5);
/// ```
#[expect(
    clippy::expect_used,
    reason = "lock poisoning means another thread panicked while holding the lock"
)]
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    no_grad(|| {
        let grads: Vec<Tensor> = params.iter().filter_map(Tensor::grad).collect();
        if grads.is_empty() {
            return 0.0;
        }
        let all_cpu = grads.iter().all(|g| matches!(&*g.storage, Storage::Cpu(_)));
        if all_cpu {
            let mut sum_sq = 0.0f32;
            for g in &grads {
                if let Storage::Cpu(lock) = &*g.storage {
                    let vals = lock.read().expect("tensor lock poisoned");
                    sum_sq += vals.iter().map(|&x| x * x).sum::<f32>();
                }
            }
            let total = sum_sq.sqrt();
            if total > max_norm {
                let scale = max_norm / (total + 1e-6);
                for g in &grads {
                    if let Storage::Cpu(lock) = &*g.storage {
                        for x in lock.write().expect("tensor lock poisoned").iter_mut() {
                            *x *= scale;
                        }
                    }
                }
            }
            return total;
        }
        // Add the per-parameter squared norms on the device and read the total
        // back once, so a GPU run syncs once instead of once per parameter.
        let total = grads
            .iter()
            .map(|g| g.square().sum())
            .reduce(|acc, s| acc.add(&s))
            .map_or(0.0, |sq| sq.item().sqrt());
        if total > max_norm {
            let scale = max_norm / (total + 1e-6);
            for g in &grads {
                g.assign(&g.mul_scalar(scale));
            }
        }
        total
    })
}

/// Clamp every gradient element to `[-clip, clip]`.
#[expect(
    clippy::expect_used,
    reason = "lock poisoning means another thread panicked while holding the lock"
)]
pub fn clip_grad_value(params: &[Tensor], clip: f32) {
    // Checked before a gradient is locked: a panic under the lock would poison it.
    assert!(clip >= 0.0, "clip must be 0 or more, got {clip}");
    no_grad(|| {
        for g in params.iter().filter_map(Tensor::grad) {
            if let Storage::Cpu(lock) = &*g.storage {
                for x in lock.write().expect("tensor lock poisoned").iter_mut() {
                    *x = x.clamp(-clip, clip);
                }
            } else {
                g.assign(&g.clamp(-clip, clip));
            }
        }
    })
}
