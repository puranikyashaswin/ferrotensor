//! What the trainer tells the buffer pool: how long each micro-batch is, so
//! that short ones run in the buffers of the longest, and when it is done.
//!
//! The limit on the bytes that this keeps is tested in `pool_reuse` of
//! `ferrotensor-backend`; the tiny model here stays far below it.
//!
//! Needs a GPU, so `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-trainer --test mixed_length_memory -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

mod common;

use common::*;
use ferrotensor_backend::pool::DEFAULT_MAX_POOLED_BYTES;
use ferrotensor_backend::UnifiedTensor;
use ferrotensor_trainer::data::Batch;

const ROWS: usize = 4;
const MICRO_BATCHES: usize = 4;

/// The rows of a micro-batch: one gives the padded length, the others are
/// `rest` tokens long.
#[derive(Clone, Copy)]
struct Lengths {
    longest: usize,
    rest: usize,
}

const fn lengths(longest: usize, rest: usize) -> Lengths {
    Lengths { longest, rest }
}

fn batch(lengths: Lengths) -> Batch {
    batch_of(ROWS, lengths)
}

fn batch_of(rows_in_batch: usize, lengths: Lengths) -> Batch {
    let max_seq_len = lengths.longest;
    let of_row = |row: usize| {
        if row == 0 {
            lengths.longest
        } else {
            lengths.rest
        }
    };
    let token = |i: usize| ((i * 7 + 3) % VOCAB) as u32;
    let rows = |first: usize| -> Vec<Vec<u32>> {
        let row = |r: usize| (first..first + of_row(r)).map(token).collect();
        (0..rows_in_batch).map(row).collect()
    };
    let padded = |rows: &[Vec<u32>]| {
        let pad = |row: &Vec<u32>| [row.clone(), vec![0; max_seq_len - row.len()]].concat();
        rows.iter().map(pad).collect()
    };
    let real: Vec<Vec<u8>> = (0..rows_in_batch)
        .map(|r| [vec![1; of_row(r)], vec![0; max_seq_len - of_row(r)]].concat())
        .collect();
    let (input, target) = (rows(0), rows(1));
    Batch {
        padded_input_ids: padded(&input),
        padded_target_ids: padded(&target),
        input_ids: input,
        target_ids: target,
        attention_mask: real.clone(),
        loss_masks: real,
        batch_size: rows_in_batch,
        max_seq_len,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn short_micro_batches_run_in_the_buffers_of_the_longest() {
    let dir = TempDir::new("mixed-length-reuse");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 1e-3).with_deferred_loss_readback();
    trainer.grad_accum_steps = MICRO_BATCHES * ROWS;
    let mut new_buffers_of_a_window = |of: Lengths| {
        let before = gpu.ctx.pool.buffers_created();
        for _ in 0..MICRO_BATCHES {
            trainer
                .train_batch(&batch(of), &params)
                .expect("micro-batch");
        }
        gpu.ctx.pool.buffers_created() - before
    };
    let longest = new_buffers_of_a_window(lengths(256, 200));
    for (of, name) in [(lengths(128, 100), "half"), (lengths(64, 20), "a quarter")] {
        let short = new_buffers_of_a_window(of);
        assert!(
            short * 10 <= longest,
            "{short} new buffers at {name} of the length, {longest} for the longest"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_dropped_trainer_gives_the_pool_its_cap_back() {
    const THIRTY_TWO_MIB: u64 = 32 << 20;
    let dir = TempDir::new("mixed-length-drop");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 1e-3);
    trainer
        .train_batch(&batch(lengths(8, 8)), &params)
        .expect("micro-batch");

    let idle_after_three_reads = || {
        let shape = [THIRTY_TWO_MIB as usize / 4];
        let large: Vec<_> = (0..6)
            .map(|_| UnifiedTensor::empty(&gpu.ctx, &shape))
            .collect();
        drop(large);
        gpu.ctx.flush();
        for _ in 0..3 {
            host(&gpu, &params[0]);
        }
        gpu.ctx.pool.pooled_bytes()
    };
    assert!(idle_after_three_reads() >= 6 * THIRTY_TWO_MIB);
    drop(trainer);
    assert!(idle_after_three_reads() <= DEFAULT_MAX_POOLED_BYTES);
}

const TWO_WINDOWS: [Lengths; 2 * MICRO_BATCHES] = [
    lengths(96, 8),
    lengths(94, 30),
    lengths(92, 52),
    lengths(90, 74),
    lengths(20, 20),
    lengths(40, 10),
    lengths(100, 96),
    lengths(60, 50),
];

/// The limit is computed from these counts, so a buffer that left the pool
/// without coming back would shrink the room for idle ones for good.
#[test]
#[ignore = "needs a GPU"]
fn every_buffer_of_a_training_run_comes_back_to_the_pool() {
    let dir = TempDir::new("mixed-length-counts");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let pool = &gpu.ctx.pool;
    let counts = || (pool.bytes_held_by_tensors(), pool.bytes_in_use());
    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 1e-3).with_deferred_loss_readback();
    trainer.grad_accum_steps = MICRO_BATCHES * ROWS;
    let mut after_each_window = Vec::new();
    for window in TWO_WINDOWS.chunks(MICRO_BATCHES).cycle().take(4) {
        for &lengths in window {
            trainer
                .train_batch(&batch(lengths), &params)
                .expect("micro-batch");
        }
        after_each_window.push(counts());
    }
    // What stays is the state of the optimizer, the same after each window.
    let (held, in_use) = after_each_window[0];
    assert!(in_use > 0);
    assert_eq!(held, in_use);
    assert_eq!(after_each_window, [(held, in_use); 4]);
    drop((trainer, params));
    assert_eq!(counts(), (0, 0));
}

/// The first optimizer step makes the state that then stays. Here it follows a
/// short micro-batch, for which much larger buffers lie idle.
#[test]
#[ignore = "needs a GPU"]
fn the_state_of_the_optimizer_gets_buffers_of_its_own_size() {
    // With these rows no idle buffer is as large as the state, some are larger.
    const MANY_ROWS: usize = 130;
    let dir = TempDir::new("mixed-length-optimizer");
    write_tiny_llama(dir.path());
    let gpu = gpu();
    let model = build_model(&gpu, dir.path());
    let (_, params) = sorted_lora_params(&model);
    let mut trainer = trainer(&gpu, model, 1e-3).with_deferred_loss_readback();
    trainer.grad_accum_steps = MANY_ROWS + ROWS;
    for batch in [batch_of(MANY_ROWS, lengths(20, 20)), batch(lengths(8, 8))] {
        trainer.train_batch(&batch, &params).expect("micro-batch");
    }
    assert_eq!(trainer.optimizer_steps(), 1);
    let pool = &gpu.ctx.pool;
    assert!(pool.bytes_in_use() > 0);
    assert_eq!(pool.bytes_held_by_tensors(), pool.bytes_in_use());
}
