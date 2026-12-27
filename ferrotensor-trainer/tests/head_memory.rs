//! No training or evaluation path holds the logits of all its rows: with a
//! 4 MiB bound on the head, the peak of live GPU memory stays below the size
//! of those logits, and no buffer at the peak has more rows over the
//! vocabulary than one chunk. The same run with no bound does form them, so
//! the memory report sees them when they are there. Without a bound of the
//! caller's own the head of a large vocabulary forms up to 256 rows whole.
//!
//! The GPU tests are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test head_memory -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_backend::{MemoryCategory, MemorySnapshot};
use ferrotensor_graph::lfm::Lfm2Model;
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_loader::{ModelLoader, WeightsContext};
use ferrotensor_trainer::data::{Batch, PreferencePair, TrainingExample};
use ferrotensor_trainer::dpo::{eval_dpo, eval_dpo_within};
use ferrotensor_trainer::pretrain::{write_random_llama, LlamaSize};
use ferrotensor_trainer::{supervised_head_loss, Trainer};
use std::path::Path;

/// A vocabulary far wider than the model, so that the logits dwarf every
/// other buffer.
const WIDE: usize = 65_536;
const NARROW: usize = 8;
const BOUND: u64 = 4 << 20;
/// Rows of one chunk under [`BOUND`]: the logits and their gradient take 8
/// bytes a value.
const CHUNK: usize = BOUND as usize / (WIDE * 8);
const SEQUENCES: usize = 4;
const LEN: usize = 64;
/// Qwen's vocabulary, where 128 MiB hold 110 rows of logits and gradient.
const LARGE: usize = 151_936;

#[derive(Clone, Copy, Debug)]
enum Command {
    Pretrain,
    Finetune,
    Dpo,
    EvalDpo,
    EvalLoss,
}

impl Command {
    /// The rows the head scores at once without the bound: every position of
    /// the batch for pretraining, the response halves for finetuning, DPO and
    /// the evaluation loss.
    fn rows(self) -> usize {
        match self {
            Self::Pretrain => SEQUENCES * LEN,
            Self::Finetune | Self::Dpo | Self::EvalDpo | Self::EvalLoss => SEQUENCES * LEN / 2,
        }
    }
}

/// Every weight trainable for pretraining; else LoRA over f16 weights.
fn load(gpu: &Gpu, dir: &Path, command: Command) -> Lfm2Model {
    let config = ModelLoader::load_config(dir.join("config.json")).expect("config");
    let mut weights = WeightsContext::new();
    weights.load_model_dir(dir).expect("weights");
    let builder = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &weights, config);
    match command {
        Command::Pretrain => builder
            .with_trainable_base(true)
            .build()
            .expect("build")
            .with_trainable_base_weights(|_| true)
            .expect("all weights train"),
        _ => builder
            .with_lora(lora_config())
            .with_f16_weights(true)
            .build()
            .expect("build"),
    }
}

fn tokens(n: usize, seed: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7919 + seed * 104_729 + 11) % WIDE) as u32)
        .collect()
}

/// `len` tokens whose second half carries the loss.
fn example(len: usize, seed: usize) -> TrainingExample {
    let mut loss_mask = vec![0u8; len];
    loss_mask[len / 2..].fill(1);
    TrainingExample {
        input_ids: tokens(len, seed),
        target_ids: tokens(len, seed + 100),
        loss_mask,
    }
}

/// Four sequences; pretraining scores every position, finetuning the second
/// half of each.
fn batch(command: Command) -> Batch {
    let examples: Vec<TrainingExample> = (0..SEQUENCES).map(|s| example(LEN, s)).collect();
    let inputs: Vec<Vec<u32>> = examples.iter().map(|e| e.input_ids.clone()).collect();
    let targets: Vec<Vec<u32>> = examples.iter().map(|e| e.target_ids.clone()).collect();
    let loss_masks = examples
        .into_iter()
        .map(|e| match command {
            Command::Pretrain => vec![1; LEN],
            _ => e.loss_mask,
        })
        .collect();
    Batch {
        input_ids: inputs.clone(),
        target_ids: targets.clone(),
        padded_input_ids: inputs,
        padded_target_ids: targets,
        attention_mask: vec![vec![1; LEN]; SEQUENCES],
        loss_masks,
        batch_size: SEQUENCES,
        max_seq_len: LEN,
    }
}

fn pairs() -> Vec<PreferencePair> {
    (0..SEQUENCES / 2)
        .map(|p| PreferencePair {
            chosen: example(LEN, 2 * p),
            rejected: example(LEN, 2 * p + 1),
        })
        .collect()
}

/// The memory report at the peak of one run of `command` over `vocab` classes
/// with the logits of the head and their gradient bounded to `limit` bytes, or
/// by the default when `None`.
fn peak_of(command: Command, vocab: usize, limit: Option<u64>) -> MemorySnapshot {
    let dir = TempDir::new("head-memory");
    let size = LlamaSize {
        layers: 1,
        hidden: NARROW,
        heads: 2,
        mlp_hidden: 16,
        context: 256,
        vocab,
    };
    write_random_llama(dir.path(), &size, 7).expect("model");
    let gpu = gpu();
    let memory = gpu.ctx.memory();
    // Tracking has to be on before the buffers are made to list them.
    memory.set_detailed(true);
    let model = load(&gpu, dir.path(), command);
    match command {
        Command::Pretrain | Command::Finetune => {
            let params = match command {
                Command::Pretrain => model.params(),
                _ => model.lora_params(),
            };
            let mut trainer =
                bounded(trainer(&gpu, model, 1e-3), limit).with_grad_accum_steps(SEQUENCES);
            memory.reset_peak();
            trainer
                .train_batch(&batch(command), &params)
                .expect("train");
        }
        Command::Dpo => {
            let params = model.lora_params();
            let mut trainer =
                bounded(trainer(&gpu, model, 1e-3), limit).with_grad_accum_steps(SEQUENCES);
            memory.reset_peak();
            trainer.train_dpo(&pairs(), 0.1, &params).expect("dpo");
        }
        Command::EvalDpo => {
            memory.reset_peak();
            match limit {
                Some(limit) => eval_dpo_within(&model, &gpu.engine, &pairs(), 0.1, 0, 4, limit),
                None => eval_dpo(&model, &gpu.engine, &pairs(), 0.1, 0, 4),
            }
            .expect("eval dpo");
        }
        Command::EvalLoss => {
            // One sequence, as `ferrotensor eval` scores it.
            let e = example(SEQUENCES * LEN, 9);
            memory.reset_peak();
            supervised_head_loss(
                &model,
                &gpu.engine,
                &e.input_ids,
                &e.target_ids,
                &e.loss_mask,
                limit.expect("the evaluation loss takes its bound"),
            )
            .expect("loss")
            .expect("supervised positions");
        }
    }
    gpu.ctx.synchronize();
    memory.peak().expect("detailed tracking is on")
}

fn bounded(trainer: Trainer, limit: Option<u64>) -> Trainer {
    match limit {
        Some(limit) => trainer.with_head_memory_limit(limit),
        None => trainer,
    }
}

fn holds_one_chunk_of_logits(command: Command) {
    let logits = (command.rows() * WIDE * 4) as u64;
    let unbounded = peak_of(command, WIDE, Some(u64::MAX));
    assert!(
        unbounded.live_bytes >= logits,
        "{command:?} with no bound: the peak of {} bytes is below the {logits} of its logits",
        unbounded.live_bytes
    );
    let bounded = peak_of(command, WIDE, Some(BOUND));
    assert!(
        bounded.live_bytes < logits,
        "{command:?}: the peak of {} bytes reaches the {logits} of all the logits",
        bounded.live_bytes
    );
    for b in &bounded.largest {
        // The head weight is `[NARROW, WIDE]`, no larger than a chunk.
        if b.shape.last() == Some(&WIDE) {
            let rows = b.shape.iter().product::<usize>() / WIDE;
            assert!(
                rows <= CHUNK.max(NARROW),
                "{command:?}: a buffer of shape {:?} is live at the peak",
                b.shape
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn pretraining_holds_one_chunk_of_logits() {
    holds_one_chunk_of_logits(Command::Pretrain);
}

#[test]
#[ignore = "needs a GPU"]
fn finetuning_holds_one_chunk_of_logits() {
    holds_one_chunk_of_logits(Command::Finetune);
}

#[test]
#[ignore = "needs a GPU"]
fn dpo_holds_one_chunk_of_logits() {
    holds_one_chunk_of_logits(Command::Dpo);
}

#[test]
#[ignore = "needs a GPU"]
fn dpo_evaluation_holds_one_chunk_of_logits() {
    holds_one_chunk_of_logits(Command::EvalDpo);
}

#[test]
#[ignore = "needs a GPU"]
fn the_evaluation_loss_holds_one_chunk_of_logits() {
    holds_one_chunk_of_logits(Command::EvalLoss);
}

/// Backward of a preference step releases the graph of the model on the way,
/// as that of a supervised step does: saved activations are gone before the
/// last adapter gradient is there.
#[test]
#[ignore = "needs a GPU"]
fn dpo_releases_the_graph_during_backward() {
    let dir = TempDir::new("head-memory-release");
    let size = LlamaSize {
        layers: 2,
        hidden: NARROW,
        heads: 2,
        mlp_hidden: 16,
        context: 256,
        vocab: WIDE,
    };
    write_random_llama(dir.path(), &size, 7).expect("model");
    let gpu = gpu();
    let memory = gpu.ctx.memory();
    memory.set_detailed(true);
    let model = load(&gpu, dir.path(), Command::Dpo);
    let params = model.lora_params();
    // One pair of a window of two: no optimizer step, and one group of pairs.
    let mut trainer = trainer(&gpu, model, 1e-3).with_grad_accum_steps(2);
    memory.record_lifetimes();
    trainer.train_dpo(&pairs()[..1], 0.1, &params).expect("dpo");
    let log = memory.take_lifetimes().expect("a recording");
    let of = |category| log.buffers.iter().filter(move |b| b.category == category);
    let births: Vec<u64> = of(MemoryCategory::Gradients)
        .filter_map(|b| b.birth.map(|at| at.event))
        .collect();
    let first = *births.iter().min().expect("adapter gradients");
    let last = *births.iter().max().expect("adapter gradients");
    let released = of(MemoryCategory::Activations)
        .filter_map(|b| b.death.map(|at| at.event))
        .filter(|&at| first < at && at < last)
        .count();
    assert!(
        released > 0,
        "no activation was released while the gradients were made (events {first} to {last})"
    );
}

/// The most rows of a buffer over `vocab` classes at the peak, the head's
/// weight of [`NARROW`] rows aside.
fn logit_rows(peak: &MemorySnapshot, vocab: usize) -> usize {
    peak.largest
        .iter()
        .filter(|b| b.shape.last() == Some(&vocab))
        .map(|b| b.shape.iter().product::<usize>() / vocab)
        .filter(|&rows| rows > NARROW)
        .max()
        .unwrap_or(0)
}

/// 128 MiB hold 110 rows of 151,936 classes. The default keeps up to 256
/// whole, so the 128 response rows of finetuning and DPO are one buffer
/// without a bound of the caller's own, and are split by 128 MiB.
#[test]
#[ignore = "needs a GPU"]
fn the_default_forms_128_rows_of_a_large_vocabulary_whole() {
    for command in [Command::Finetune, Command::Dpo, Command::EvalDpo] {
        let by_default = logit_rows(&peak_of(command, LARGE, None), LARGE);
        assert_eq!(by_default, command.rows(), "{command:?}");
        let by_bound = logit_rows(&peak_of(command, LARGE, Some(128 << 20)), LARGE);
        assert!(
            (1..=110).contains(&by_bound),
            "{command:?}: {by_bound} rows under 128 MiB"
        );
    }
}
