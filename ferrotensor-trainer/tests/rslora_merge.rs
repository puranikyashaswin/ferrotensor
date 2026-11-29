//! `merge_adapter` on an adapter trained with rsLoRA: the file stores
//! `alpha * sqrt(rank)`, so the merged weight is `W + alpha / sqrt(rank) * (A B)^T`.
//! The reference is summed in f64 from the formula, not from the stored value.
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test rslora_merge
//! ```

#![allow(clippy::expect_used, clippy::unwrap_used)]

mod common;

use common::*;
use ferrotensor_loader::WeightsContext;
use ferrotensor_trainer::checkpoint::{LoraCheckpoint, LoraMetadata};
use ferrotensor_trainer::merge::merge_adapter;
use std::collections::HashMap;

const RANK: usize = 8;
const LORA_ALPHA: f64 = 16.0;

fn weights(dir: &std::path::Path) -> WeightsContext {
    let mut w = WeightsContext::new();
    w.load_model_dir(dir).expect("load weights");
    w
}

#[test]
fn merge_adds_alpha_over_sqrt_rank_times_b_a() {
    let base_dir = TempDir::new("rslora-merge-base");
    write_tiny_llama(base_dir.path());
    let out = TempDir::new("rslora-merge-out");

    let module = "model.layers.0.self_attn.q_proj";
    let a = pseudo_random(HIDDEN * RANK, 7, 0.5);
    let b = pseudo_random(RANK * HIDDEN, 8, 0.5);
    let ckpt = LoraCheckpoint {
        tensors: HashMap::from([
            (
                format!("{module}.lora_A.weight"),
                (vec![HIDDEN, RANK], a.clone()),
            ),
            (
                format!("{module}.lora_B.weight"),
                (vec![RANK, HIDDEN], b.clone()),
            ),
        ]),
        metadata: Some(LoraMetadata {
            rank: RANK,
            // What `train --rslora --lora-alpha 16` stores at rank 8.
            alpha: (LORA_ALPHA * (RANK as f64).sqrt()) as f32,
            target_modules: vec!["q_proj".to_string()],
            trained_modules: None,
        }),
    };
    merge_adapter(base_dir.path(), &ckpt, out.path()).expect("merge");

    let (before, _) = weights(base_dir.path())
        .read_f32_tensor(&format!("{module}.weight"))
        .unwrap();
    let (after, _) = weights(out.path())
        .read_f32_tensor(&format!("{module}.weight"))
        .unwrap();

    let rs_scale = LORA_ALPHA / (RANK as f64).sqrt();
    let plain_scale = LORA_ALPHA / RANK as f64;
    let (mut worst, mut gap_to_plain) = (0.0f64, 0.0f64);
    for o in 0..HIDDEN {
        for i in 0..HIDDEN {
            let dot: f64 = (0..RANK)
                .map(|r| f64::from(a[i * RANK + r]) * f64::from(b[r * HIDDEN + o]))
                .sum();
            let got = f64::from(after[o * HIDDEN + i]);
            let want = f64::from(before[o * HIDDEN + i]) + rs_scale * dot;
            worst = worst.max((got - want).abs());
            gap_to_plain = gap_to_plain
                .max((got - (f64::from(before[o * HIDDEN + i]) + plain_scale * dot)).abs());
        }
    }
    // f32 sums of eight products added to weights below 1.
    assert!(worst < 1e-5, "merged weight is off by {worst}");
    // The check can tell the two scales apart.
    assert!(gap_to_plain > 1e-2, "scales too close: {gap_to_plain}");
}
