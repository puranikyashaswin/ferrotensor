//! DPO on the tiny Llama-style checkpoint: the reference pass ignores the
//! adapters, one step's loss and rewards equal an f64 computation from
//! separately evaluated log-probabilities, the gradient equals the SFT
//! gradients of the two sequences combined by the DPO formula, and a few
//! steps move the model toward the chosen responses.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test dpo -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::{adapters_enabled, no_grad, without_adapters, Tensor};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::{Lfm2ModelBuilder, LoRaConfig};
use ferrotensor_graph::FusedMode;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::dpo::{
    dpo_loss, eval_dpo, policy_log_probs, reference_log_probs, ScoredRows, MAX_PAIRS_PER_PASS,
};
use ferrotensor_trainer::{masked_cross_entropy, DpoMeans, PreferencePair, TrainingExample};
use std::path::Path;

/// The tiny model with rank-4 adapters on the seven projections of every
/// block. `f16` stores the frozen weights as f16, which the fused groups
/// need.
fn build_all(gpu: &Gpu, dir: &Path, f16: bool) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    let target_modules: Vec<String> = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    .map(String::from)
    .to_vec();
    let lora = LoRaConfig {
        rank: 4,
        alpha: 8.0,
        target_modules,
    };
    Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config)
        .with_lora(lora)
        .with_f16_weights(f16)
        .build()
        .expect("build")
}

/// Non-zero LoRA B matrices, so the adapters change the model.
fn set_lora_b(gpu: &Gpu, model: &Lfm2Model, scale: f32) {
    let (names, params) = sorted_lora_params(model);
    for (i, (name, t)) in names.iter().zip(&params).enumerate() {
        if !name.ends_with("lora_B.weight") {
            continue;
        }
        let numel = t.data.shape.iter().product();
        let bytes: Vec<u8> = pseudo_random(numel, 1000 + i as u64, scale)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        t.data.write_data(&gpu.ctx, &bytes);
    }
}

/// `sum over scored rows of log_softmax(row)[target]` in f64, from the
/// logits as read back.
fn host_log_prob(logits: &[f32], targets: &[u32], mask: &[u8]) -> f64 {
    let mut total = 0.0f64;
    for (row, (&t, &m)) in logits.chunks(VOCAB).zip(targets.iter().zip(mask)) {
        if m == 0 {
            continue;
        }
        let max = row.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(x as f64));
        let sum: f64 = row.iter().map(|&x| (x as f64 - max).exp()).sum();
        total += row[t as usize] as f64 - (max + sum.ln());
    }
    total
}

/// The log-probability of `example`'s response under `model`, from a plain
/// forward pass of the sequence alone.
fn model_log_prob(gpu: &Gpu, model: &Lfm2Model, example: &TrainingExample) -> f64 {
    let logits = no_grad(|| model.forward(&gpu.engine, &example.input_ids, 0, None, None));
    host_log_prob(&host(gpu, &logits), &example.target_ids, &example.loss_mask)
}

fn scored_tokens(example: &TrainingExample) -> usize {
    example.loss_mask.iter().filter(|&&m| m != 0).count()
}

/// A pair whose two sides have the same length: a prompt of 6 tokens and
/// responses of 4 tokens, taken from `start` of the pattern.
fn equal_pair(start: usize) -> PreferencePair {
    let seq = pattern_sequence();
    let prompt = &seq[start..start + 6];
    let chosen = &seq[start + 6..start + 10];
    let rejected: Vec<u32> = chosen.iter().map(|&t| (t + 17) % VOCAB as u32).collect();
    PreferencePair::from_tokens(prompt, chosen, &rejected, 64).expect("both sides fit")
}

/// A pair whose sides differ in length.
fn uneven_pair(start: usize) -> PreferencePair {
    let seq = pattern_sequence();
    let prompt = &seq[start..start + 5];
    let chosen = &seq[start + 5..start + 11];
    let rejected: Vec<u32> = chosen[..3]
        .iter()
        .map(|&t| (t + 29) % VOCAB as u32)
        .collect();
    PreferencePair::from_tokens(prompt, chosen, &rejected, 64).expect("both sides fit")
}

/// The rows of equal-length `pair` sides with their targets and masks, as
/// the log-probability functions take them.
fn rows_of(pair: &PreferencePair) -> (Vec<Vec<u32>>, Vec<u32>, Vec<u8>) {
    let (c, r) = (&pair.chosen, &pair.rejected);
    (
        vec![c.input_ids.clone(), r.input_ids.clone()],
        [c.target_ids.clone(), r.target_ids.clone()].concat(),
        [c.loss_mask.clone(), r.loss_mask.clone()].concat(),
    )
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The DPO loss of `pair` in f64 from the log-probabilities of a policy
/// model and a reference model, each read from a plain forward pass.
fn expected_loss(
    gpu: &Gpu,
    policy: &Lfm2Model,
    reference: &Lfm2Model,
    pair: &PreferencePair,
    beta: f64,
) -> (f64, f64, f64) {
    let reward = |side: &TrainingExample| {
        beta * (model_log_prob(gpu, policy, side) - model_log_prob(gpu, reference, side))
    };
    let (chosen, rejected) = (reward(&pair.chosen), reward(&pair.rejected));
    let margin = chosen - rejected;
    (-sigmoid(margin).ln(), chosen, rejected)
}

#[test]
#[ignore = "needs a GPU"]
fn the_reference_pass_ignores_the_adapters() {
    // Plain layers, then f16 weights with the fused groups.
    for fused in [false, true] {
        let dir = TempDir::new("dpo-reference");
        write_tiny_llama(dir.path());
        let gpu = gpu();
        let mut trained = build_all(&gpu, dir.path(), fused);
        let mut plain = build_all(&gpu, dir.path(), fused);
        if fused {
            for m in [&mut trained, &mut plain] {
                m.enable_fused_projections(&gpu.engine, FusedMode::Force)
                    .expect("enable fused groups");
            }
        }
        set_lora_b(&gpu, &trained, 0.3);

        let pair = equal_pair(2);
        let (rows, targets, masks) = rows_of(&pair);
        let rows: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        let reference =
            reference_log_probs(&trained, &gpu.engine, &rows, &targets, &masks).expect("reference");
        let policy =
            policy_log_probs(&trained, &gpu.engine, &rows, &targets, &masks).expect("policy");

        // The model with zero B is the base model: its plain forward pass
        // is an independent reference for the one with the switch.
        for (i, side) in [&pair.chosen, &pair.rejected].into_iter().enumerate() {
            let base = model_log_prob(&gpu, &plain, side);
            assert!(
                (reference[i].0 - base).abs() < 2e-2,
                "fused {fused} side {i}: reference {} vs base model {base}",
                reference[i].0
            );
            assert!(
                (policy[i].0 - reference[i].0).abs() > 5e-2,
                "fused {fused} side {i}: the adapters changed nothing: {} vs {}",
                policy[i].0,
                reference[i].0
            );
            assert_eq!(reference[i].1, scored_tokens(side));
        }
        // The switch is restored, and a policy pass after it sees the adapters.
        assert!(adapters_enabled());
        let again =
            policy_log_probs(&trained, &gpu.engine, &rows, &targets, &masks).expect("again");
        assert_eq!(again[0].0, policy[0].0);
        without_adapters(|| {
            assert!(!adapters_enabled());
            without_adapters(|| assert!(!adapters_enabled()));
            assert!(!adapters_enabled());
        });
        assert!(adapters_enabled());
    }
}

#[test]
#[ignore = "needs a GPU"]
fn one_step_loss_equals_the_f64_loss_of_separate_log_probs() {
    let dir = TempDir::new("dpo-loss");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_all(&gpu, dir.path(), false);
    let base = build_all(&gpu, dir.path(), false);
    set_lora_b(&gpu, &model, 0.2);
    let (_, params) = sorted_lora_params(&model);
    let beta = 0.5f32;
    // Two pairs of different lengths: the sides are padded to one length.
    let pairs = vec![uneven_pair(1), equal_pair(4)];
    let expected: Vec<_> = pairs
        .iter()
        .map(|p| expected_loss(&gpu, &model, &base, p, beta as f64))
        .collect();

    let mut trainer = trainer(&gpu, model, 1e-3)
        .with_grad_accum_steps(2)
        .with_length_bucket(1);
    let stats = trainer
        .train_dpo(&pairs, beta, &params)
        .expect("a DPO step");
    assert_eq!(stats.len(), 2);
    for (i, (s, (loss, chosen, rejected))) in stats.iter().zip(&expected).enumerate() {
        assert!(
            (s.loss as f64 - loss).abs() < 2e-3,
            "pair {i}: loss {} vs {loss}",
            s.loss
        );
        assert!(
            (s.chosen_reward as f64 - chosen).abs() < 2e-3,
            "pair {i}: chosen reward {} vs {chosen}",
            s.chosen_reward
        );
        assert!(
            (s.rejected_reward as f64 - rejected).abs() < 2e-3,
            "pair {i}: rejected reward {} vs {rejected}",
            s.rejected_reward
        );
        assert_eq!(
            s.tokens,
            scored_tokens(&pairs[i].chosen) + scored_tokens(&pairs[i].rejected)
        );
    }
    // The adapters differ from the base, so the loss is not log 2.
    assert!((stats[0].loss - std::f32::consts::LN_2).abs() > 1e-3);
    // The window of 2 pairs ends with the second: one optimizer step.
    assert!(!stats[0].optimizer_step);
    assert!(stats[1].optimizer_step);
    assert!(stats[1].grad_norm.is_some_and(|n| n.is_finite() && n > 0.0));
    assert_eq!(trainer.optimizer_steps(), 1);
}

fn read_grads(gpu: &Gpu, params: &[Tensor]) -> Vec<Vec<f32>> {
    params
        .iter()
        .map(|t| {
            let g = t.grad.borrow();
            let g = g.as_ref().expect("a gradient");
            pollster::block_on(g.to_vec(&gpu.ctx)).expect("GPU readback")
        })
        .collect()
}

fn clear_grads(params: &[Tensor]) {
    for t in params {
        *t.grad.borrow_mut() = None;
    }
}

/// The SFT gradient of one side: the mean cross-entropy of its response.
fn sft_grads(
    gpu: &Gpu,
    model: &Lfm2Model,
    params: &[Tensor],
    side: &TrainingExample,
) -> Vec<Vec<f32>> {
    let logits = model.forward(&gpu.engine, &side.input_ids, 0, None, None);
    let loss = masked_cross_entropy(&logits, &side.target_ids, &side.loss_mask, &gpu.engine)
        .expect("a supervised token");
    loss.tensor.backward(&gpu.engine);
    let grads = read_grads(gpu, params);
    clear_grads(params);
    grads
}

#[test]
#[ignore = "needs a GPU"]
fn the_gradient_is_the_sft_gradients_combined_by_the_dpo_formula() {
    let dir = TempDir::new("dpo-grad");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_all(&gpu, dir.path(), false);
    let base = build_all(&gpu, dir.path(), false);
    set_lora_b(&gpu, &model, 0.2);
    let (_, params) = sorted_lora_params(&model);
    let beta = 0.5f64;
    let pair = equal_pair(3);
    let (c, r) = (&pair.chosen, &pair.rejected);

    // Reference log-probabilities from the zero-B model: f64 host values.
    let ref_c = model_log_prob(&gpu, &base, c);
    let ref_r = model_log_prob(&gpu, &base, r);

    // DPO gradient, with the two sides in two forward passes.
    let (lc, lr) = (
        model.forward(&gpu.engine, &c.input_ids, 0, None, None),
        model.forward(&gpu.engine, &r.input_ids, 0, None, None),
    );
    let scored = [
        ScoredRows {
            logits: &lc,
            target_ids: &c.target_ids,
            loss_mask: &c.loss_mask,
            sequences: 1,
        },
        ScoredRows {
            logits: &lr,
            target_ids: &r.target_ids,
            loss_mask: &r.loss_mask,
            sequences: 1,
        },
    ];
    let loss = dpo_loss(&scored, &[ref_c, ref_r], beta as f32, &gpu.engine).expect("loss");
    loss.tensor.backward(&gpu.engine);
    let dpo = read_grads(&gpu, &params);
    clear_grads(&params);

    // The same gradient from the SFT path. With m the margin, the loss
    // depends on the two sequence log-probabilities, and
    // log p = -(scored tokens) * (mean cross-entropy), so
    // grad = beta * sigmoid(-m) * (n_c * grad CE_c - n_r * grad CE_r).
    let margin = beta
        * ((model_log_prob(&gpu, &model, c) - ref_c) - (model_log_prob(&gpu, &model, r) - ref_r));
    let factor = beta * sigmoid(-margin);
    let (n_c, n_r) = (scored_tokens(c) as f64, scored_tokens(r) as f64);
    let gc = sft_grads(&gpu, &model, &params, c);
    let gr = sft_grads(&gpu, &model, &params, r);

    let mut checked = 0;
    let mut largest = 0.0f64;
    for (p, ((d, a), b)) in dpo.iter().zip(&gc).zip(&gr).enumerate() {
        assert_eq!(d.len(), a.len());
        let want: Vec<f64> = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| factor * (n_c * x as f64 - n_r * y as f64))
            .collect();
        let scale = want.iter().fold(0.0f64, |m, w| m.max(w.abs()));
        largest = largest.max(scale);
        for (i, (&got, &w)) in d.iter().zip(&want).enumerate() {
            assert!(
                (got as f64 - w).abs() <= 2e-3 * scale + 1e-7,
                "param {p} element {i}: {got} vs {w} (scale {scale})"
            );
            checked += 1;
        }
    }
    assert!(checked > 0);
    assert!(largest > 1e-4, "the gradients are all near zero: {largest}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_few_steps_move_the_model_toward_the_chosen_responses() {
    let dir = TempDir::new("dpo-train");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_all(&gpu, dir.path(), false);
    let (_, params) = sorted_lora_params(&model);
    let beta = 0.5f32;
    let pairs: Vec<PreferencePair> = (0..6).map(equal_pair).collect();

    let before = DpoMeans::of(
        &eval_dpo(&model, &gpu.engine, &pairs, beta, 0, MAX_PAIRS_PER_PASS).expect("eval"),
    )
    .expect("pairs");
    // The adapters start at zero, so policy and reference agree.
    assert!(
        (before.loss - std::f64::consts::LN_2).abs() < 1e-3,
        "{before:?}"
    );
    assert!(before.rewards_chosen.abs() < 1e-3, "{before:?}");

    let mut trainer = trainer(&gpu, model, 1e-2).with_grad_accum_steps(2);
    let mut steps = 0;
    for _ in 0..8 {
        for stats in trainer.train_dpo(&pairs, beta, &params).expect("train") {
            steps += usize::from(stats.optimizer_step);
        }
    }
    assert_eq!(steps, 24, "6 pairs per epoch in windows of 2, 8 epochs");

    let after = DpoMeans::of(
        &eval_dpo(
            &trainer.model,
            &gpu.engine,
            &pairs,
            beta,
            0,
            MAX_PAIRS_PER_PASS,
        )
        .expect("eval"),
    )
    .expect("pairs");
    let margin = |m: &DpoMeans| m.rewards_chosen - m.rewards_rejected;
    assert!(
        margin(&after) > margin(&before) + 0.05,
        "margin {} after vs {} before",
        margin(&after),
        margin(&before)
    );
    assert!(after.loss < before.loss, "{after:?} vs {before:?}");
    assert!(
        after.reward_accuracy > before.reward_accuracy || after.reward_accuracy == 1.0,
        "{after:?} vs {before:?}"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn an_accumulation_window_longer_than_a_pass_steps_once_at_its_end() {
    let dir = TempDir::new("dpo-window");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_all(&gpu, dir.path(), false);
    let (_, params) = sorted_lora_params(&model);
    let window = MAX_PAIRS_PER_PASS + 2;
    let pairs: Vec<PreferencePair> = (0..window).map(equal_pair).collect();
    let mut trainer = trainer(&gpu, model, 1e-3).with_grad_accum_steps(window);
    let stats = trainer.train_dpo(&pairs, 0.1, &params).expect("train");
    assert_eq!(stats.len(), window);
    let stepped: Vec<bool> = stats.iter().map(|s| s.optimizer_step).collect();
    let mut want = vec![false; window];
    want[window - 1] = true;
    assert_eq!(stepped, want);
    assert_eq!(trainer.optimizer_steps(), 1);
}
