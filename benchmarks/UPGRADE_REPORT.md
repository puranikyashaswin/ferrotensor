# Engine upgrade report, December 2026

This report measures, on rented NVIDIA L4 cards, the training-engine changes merged into
the `develop` branch of Ferrotensor after release 0.7.6. Where a change had a
target, the table shows it and whether it was met. A change that missed its
target is listed with the number it reached. Work that was measured and left
out of `develop` is listed at the end.

## Setup

- NVIDIA L4 (23,034 MiB, 72 W limit, driver 620.70.10, Vulkan through wgpu
  30.0.2) on several rented machines of two sizes: g6.xlarge (4 vCPU, 15 GiB
  RAM) and, for the Muon and release-at-last-use rows, g6.2xlarge (8 vCPU, 30
  GiB RAM). Ubuntu 24.04, release builds, Rust 1.101.0. Runs on 26 and 27
  December 2026.
- Every speed and memory number below comes from those cards. The one figure
  from another device is the 16-bit rounding difference in the last table,
  which was measured on a CPU-emulated GPU. No A10G was measured. On Apple
  silicon two tests of the chunked head were run by hand on one GPU, and no
  speed or memory was measured there. Beyond that, Metal and DX12 are covered
  by the CI test jobs only.
- "Tracked peak" is the engine's own count of live GPU buffers
  (`--memory-report`). "`nvidia-smi` peak" is what the driver reports for the
  process and includes memory the engine does not track.
- Each row or its workload line says how many runs it rests on. The card ran
  at its power limit, and two runs of one binary differed in step time by
  5.0% in one pair (0.444 and 0.466 s) and by 9.0% in another (0.163 and
  0.177 s). A step-time difference inside the spread of its own runs is
  reported as no difference.

## Before and after

"Before" is `develop` without the change, on the same card in the same
session, unless the row says otherwise. The checkpoint, tied-table and
op-fusion rows compare the feature off and on in one build. A ratio such as
3.10x is the time of
the comparison divided by the time of the new path, so above 1x is faster.

| Change | Workload | Before | After | Target | Result |
|---|---|---:|---:|---|---|
| Output head and loss in chunks | SmolLM2-1.7B LoRA, batch 8, tracked peak | 9,233 MiB | 8,773 MiB | lower peak | met: 5.0% lower |
| | Llama-3.2-1B LoRA, batch 8, tracked peak | 6,257 MiB | 5,999 MiB | lower peak | met: 4.1% lower |
| | SmolLM2-1.7B DPO, batch 4, tracked peak | 8,420 MiB | 7,620 MiB | lower peak | met: 9.5% lower |
| | SmolLM2-1.7B LoRA, batch 1 with 8 micro-batches per optimizer step, tracked peak | 4,410 MiB | 4,410 MiB | lower peak | no change: the head is never split |
| | same, seconds per step (two runs each) | 0.444, 0.466 | 0.465, 0.456 | not slower | no difference |
| Persistent loop: 8 steps in one kernel, backward from saved states | width 64, 1 row, forward plus backward against the same steps as separate ops (before: the first version of the kernel) | 1.41x | 3.10x | 2.5x | met at width 64 and 8 steps |
| | same, 64 rows | 1.63x | 2.87x | 2.5x | met at width 64 and 8 steps |
| | width 256, 1 row / 64 rows | | 0.80x / 0.58x | 2.5x | kernel missed; not used at this width |
| | width 1024, 1 row / 64 rows | | 0.05x / 0.01x | 2.5x | kernel missed; not used at this width |
| Fused AdamW step | pretrain, 15M parameters, ms per step (two runs, spread under 1%) | 46.07 | 44.18 | 10% shorter | missed: 4.1% |
| | same, tracked peak | 704 MiB | 576 MiB | 25% lower | missed: 18.2% |
| | pretrain, 100M parameters, ms per step (two runs) | 273.02 | 264.23 | 10% shorter | missed: 3.2% |
| | same, tracked peak | 2,832 MiB | 2,832 MiB | 25% lower | missed: no change |
| Muon for hidden matrices | SmolLM2-135M, every weight trained, memory held by optimizer state (before: AdamW, after: Muon) | 1,242 MiB | 837 MiB | 20% lower | met: 32.6% lower |
| | same, seconds per optimizer step | 0.1331 | 0.3026 | | 2.27x AdamW's step |
| | steps to AdamW's held-out loss at step 250, three seeds | 250 | 250, 220, 215 | fewer steps on every seed | missed: equal on one seed |
| Checkpoint saves written in the background | pretrain, 100M parameters, a save every 50 steps, mean ms per step | 260.4 | 266.5 | under 2% slower | missed narrowly: 2.19% from the cost of a save, 2.33% from the two means |
| | stop at step 30 with SIGTERM, then `--resume` | | 29 of 29 later losses identical | identical | met |
| Tied embedding table and output head | pretrain, 10 layers, hidden 832, vocabulary 16,384, tracked peak | | 104 MiB lower in f32, 115 MiB lower in `f16-mixed` | | `nvidia-smi` peak unchanged in f32 (3,604 MiB) |
| Smaller idle pool and a memory hint to the driver | SmolLM2-1.7B LoRA, 60 steps, `nvidia-smi` peak (two runs) | 5,811, 5,781 MiB | 5,157, 5,193 MiB | | 621 MiB lower, losses identical, no step-time difference beyond run spread |
| | SmolLM2-1.7B, generating 200 tokens, `nvidia-smi` peak (two runs) | 4,381, 4,381 MiB | 3,543, 3,528 MiB | | 846 MiB lower, text identical |
| Buffers released at their last use | SmolLM2-1.7B LoRA, tracked peak / step time (medians of four runs) | 4,579 MiB | 4,489 MiB | | 2.0% lower / no step-time difference beyond run spread (1.0% longer) |
| | pretrain, 100M parameters, tracked peak / step time (medians of four runs) | 2,939 MiB | 2,766 MiB | | 5.9% lower / no step-time difference beyond run spread (0.7% longer) |
| Element-wise op fusion on by default | `fusion-chain`: 6 ops on 10 million elements, time with fusion on divided by time with fusion off | | 0.22 (0.22 to 0.23, five processes) | | |
| | `fusion-chain`: 2 ops on 10 thousand elements | | 0.95 (0.71 to 0.99, five processes) | | |

Workloads:

- **LoRA and DPO rows of the chunked head.** `ferrotensor train`, LoRA at the
  default rank 8 with `--seq-len 256 --lr 5e-4 --warmup-steps 20 --max-steps
  250` on 2,000 rows of `yahma/alpaca-cleaned`, 64 rows held out, two runs
  per build. The batch-8 rows set `--batch-size 8 --grad-accum 1`, and Llama
  adds `--no-chat-template`. Step time is the median of steps 11 to 250. The
  DPO row (`--task dpo --no-chat-template --batch-size 4 --grad-accum 2 --lr
  5e-5`, 5 warmup steps) is one run per build of 20 steps. Its pairs come
  from the same data: the chosen answer is the row's own response and the
  rejected one is the next row's.
- **Pretrain rows of the fused AdamW step.** `ferrotensor pretrain --data
  corpus.txt --out DIR --params 15m|100m --seq-len 256 --batch-size 8
  --grad-accum 1 --max-steps 60 --log-every 10`, with Tiny Shakespeare
  repeated four times as the corpus. Step time is the median of the 10-step
  windows that end at steps 20 to 60.
- **Muon rows.** `ferrotensor train --model smollm2-135m --train-modules full
  --batch-size 4 --grad-accum 2 --seq-len 256 --warmup-steps 25 --max-steps
  250 --eval-data val.jsonl --eval-samples 500 --eval-every 5`, on 2,000 rows
  of `yahma/alpaca-cleaned` with 500 held out, seeds 0 to 2. AdamW ran at
  `--lr 1e-4`; Muon at `--lr 1e-4 --optimizer muon --muon-lr 1e-3
  --muon-momentum 0.9`. The step-time row is one run of 60 steps per
  optimizer, alone on the card, median after step 10.
- **Checkpoint rows.** `ferrotensor pretrain --params 100m --tokenizer bpe
  --vocab-size 8192` on Tiny Shakespeare repeated four times, steps 11 to
  210, five timed windows per setting in alternating order. The LoRA figures
  in the note below are `ferrotensor train` on SmolLM2-135M-Instruct at batch
  8 with `--grad-accum 1` and sequence length 256, steps 101 to 600.
- **Tied table.** `ferrotensor pretrain --tokenizer bpe --vocab-size 16384
  --layers 10 --hidden 832 --heads 13 --mlp-hidden 2240 --context 256
  --batch-size 8 --lr 1e-3 --warmup-steps 50 --max-steps 300 --seed 7` on
  TinyStories, each arm run twice.
- **Persistent loop.** `bench_sram_loop --widths 64`, gated update, 8 steps,
  direct engine calls, three rounds, medians. Widths 256 and 1024 are one
  round.
- **Op fusion.** `fusion-chain` in `benchmarks`, five processes per arm,
  median and lowest to highest.

Notes on the rows:

- **Chunked head.** The head (`lm_head`) and the loss run over chunks of rows
  once the logits and their gradient would pass a memory bound. With batch 1
  and 8 micro-batches per step, no micro-batch has more rows than one chunk,
  so nothing changes. The default bound is 128 MiB, or 256 rows of logits
  where those take more. At batch 8 the losses are equal through the first
  step that splits the head and differ after it: on SmolLM2-1.7B by 2.4e-5 at
  the next step and by at most 1.35e-2 over 250 steps (median 5.4e-4), on
  Llama-3.2-1B by at most 5.5e-4. Held-out loss after 250 steps: 1.19973
  against 1.19952, and 1.00979 against 1.00915. On Llama-3.2-1B a step that
  splits the head takes 13 to 24 ms longer, and steps 11 to 250 took 2.2% and
  6.3% longer in total in the two runs; on SmolLM2-1.7B the split shows no
  cost. The `nvidia-smi` peaks do not separate the two builds at batch 8
  (9,204 and 10,054 MiB against 9,386 and 9,100). Batch 8 of SmolLM2-135M at sequence
  256 also runs on a CPU-emulated GPU that limits one buffer binding to 128
  MiB, where the code without this change stopped at step 4.
- **Persistent loop.** The loop runs K repeated steps (norm, linear or gated
  update, activation) in one GPU kernel, and its backward pass reuses values
  saved in the forward pass. The saved values cover the first eight steps;
  above eight the backward pass recomputes the states. The speedup holds at
  width 64 only. The autograd tape (the recorded operations) takes the
  kernels for rows of at most 64 values, at most 64 rows and 4 to 8 steps. It
  runs every other loop as separate ops, at about 1.0x, so the 0.80x to 0.01x
  of the kernel does not reach a training run.
  Gradients against finite differences: worst relative error 9.2e-7 at 1
  step, 7.1e-6 at 4 and 1.1e-5 at 8 (limit 1e-4). Backward memory is the same
  at 1, 4, 8, 16 and 64 steps (979,712 bytes). At 4 steps the loop is 2.01x
  and 1.85x; at 1 step it is slower than separate ops (0.67x).
- **Fused AdamW.** The weights after 60 steps are bit identical to those of
  the standard step at both sizes. Above 16.7M trained elements the standard
  step already works per tensor, so the fused step cannot lower memory there.
  At 100M parameters the fused step is 3.2% shorter than `develop` (runs of
  263.07 and 265.39 ms against 271.59 and 274.45). Against the standard step
  of the same build it is 1.4% shorter, which is inside that step's own run
  spread of 264.42 to 271.79 ms.
- **Muon.** Most of Muon's optimizer time, 155 of 172 ms, is the
  Newton-Schulz iteration (the matrix products that orthogonalize each
  update). The last round of four changes, one of which put the 30
  inverse-norm dispatches into one, did not change the step (0.3018 s before,
  0.3026 s after). Four runs from random weights in `f16-mixed` (32-bit
  weights and optimizer state, a 16-bit copy of each linear weight for the
  matrix products), three with Muon and one with AdamW, on a model of 30
  layers and hidden size 576 over 250 steps, gave no non-finite loss. Muon is
  opt-in and AdamW stays the default.
- **Checkpoint saves.** One save costs 285.1 ms (20 saves, standard deviation
  23.9 ms). Spread over 50 steps of 260.4 ms that is 2.19% of a step. At a
  save every 500 steps the same cost comes to 0.22% (computed from the run
  above, not measured). LoRA runs: 0.05% at every 50 steps and 0.04% at every
  500.
- **Tied table.** After 300 steps the tied model has a higher held-out loss
  than the untied one in f32 at all three seeds (by 0.010, 0.041 and 0.038).
  In `f16-mixed` the sign changes between seeds. Longer runs were not
  measured.
- **Idle pool.** For generation the build with only one of the two changes
  was not run, so the 846 MiB is the saving of both together.
- **Release at last use.** The `nvidia-smi` peak of the pretrain run does not
  move (3,501 MiB in both builds).

## Against compiled PyTorch on the same card

LoRA rank 8, batch 1 with 8 micro-batches per optimizer step, sequence length
256, 250 optimizer steps, 2,000 rows of `yahma/alpaca-cleaned`. PyTorch with
the PEFT adapter library, base weights in bfloat16 and `torch.compile` in
`reduce-overhead` mode (torch 2.15.0, transformers 5.23.0, peft 0.21.3).
Ferrotensor is `develop` at `7d64d14a`, before the changes above. Means of two
runs.

| Model | Ferrotensor, s per step | PyTorch, s per step | Ferrotensor peak MiB | PyTorch peak MiB |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B | 0.456 | 0.311 | 5,889 | 4,799 |
| Llama-3.2-1B | 0.294 | 0.225 | 4,598 | 4,008 |
| SmolLM2-135M | 0.075 | 0.083 | 1,412 | 1,249 |

Compiled PyTorch takes 32% and 23% less time per step on the two larger models
and Ferrotensor takes 9% less on SmolLM2-135M. Ferrotensor's `nvidia-smi` peak
is 13 to 23% higher on all three. The comparison was not rerun after the
changes in this report.

Both sides ran LoRA on the q, k, v and o projections with alpha 16, learning
rate 5e-4 and 20 warmup steps. Step time is the median of steps 11 to 250,
which leaves out PyTorch's compile warm-up. The PyTorch runs padded lengths
to a multiple of 32, and Llama ran without the chat template on both sides.
The PyTorch arm used a wrapper around `benchmarks/baselines/pytorch_lora.py`
that adds these settings; the wrapper is not in the repository.

## Tests

Each change went in through its own pull request with the CI jobs green:
format, clippy with warnings as errors, the workspace tests, docs, the
supported Rust version, and the GPU test jobs on software Vulkan, Metal (Apple
silicon runner) and DX12 (WARP). Selected GPU tests were also run on the L4
for the head, the loop and the optimizer changes. On the L4 the `fused_optim`
tests pass 13 of 13 one test at a time and fail 6 of 13 in one process with
"no GPU adapter found": the driver library cannot be loaded again after the
test helper has made several contexts. The training arithmetic is not
involved. The pull requests carry the
counts: #423 and #429 to #430 (embedding table, pool, release at last use),
#436 (op fusion), #426 and #448 (loop), #446 (chunked head), #447
(checkpoints), #425 (fused AdamW) and #449 (Muon). #424 adds mixed-precision
gradient fixtures generated with PyTorch and changes no engine code.

## Usage

```bash
# Bound the memory of the head's logits and their gradient (default 128 MiB).
ferrotensor finetune --model ./data/models/SmolLM2-1.7B-Instruct --data train.jsonl \
  --batch-size 8 --head-memory-mib 256

# AdamW in one dispatch per tensor is the default with --grad-accum 1.
# pretrain defaults to 1 batch per step and train to 4. finetune uses 8
# divided by the batch size, so 1 at batch 8. --fused-optim asks for the
# fused step elsewhere, and --no-fused-optim always takes the standard step.
ferrotensor pretrain --data corpus.txt --out run --params 15m --no-fused-optim

# Muon for the hidden matrices, AdamW for every other tensor.
ferrotensor pretrain --data corpus.txt --out run --params 100m \
  --optimizer muon --muon-lr 0.02

# Stop a run with SIGTERM or SIGUSR1: it saves and exits with 0.
# --resume continues from the saved step on the same data in the same order.
ferrotensor pretrain --data corpus.txt --out run --params 100m --save-every 500
ferrotensor pretrain --data corpus.txt --out run --params 100m --save-every 500 --resume

# GPU memory by category for the first 3 steps, and work per step.
ferrotensor pretrain --data corpus.txt --out run --params 15m --memory-report=3 --profile

# The output head gets weights of its own instead of reading the embedding table.
ferrotensor pretrain --data corpus.txt --out run --params 15m --no-tie-embeddings
```

The persistent loop is a library call, `Tensor::sram_loop` in
`ferrotensor-autograd`, with `ComputeEngine::sram_loop_forward_train` and
`sram_loop_backward_train` under it in `ferrotensor-backend`.

## Revisions

Measured commits, all in `develop`: chunked head `c91ae44b` against
`3371d954`; loop `b368453d` against `a9d3ab3c`; fused AdamW `79e31806`
against `a9d3ab3c`; idle pool `fe9dc4c8` and release at last use `c579b25b`
against `7d64d14a`; op fusion `2a4b98e1`; checkpoints `70763df3`; Muon
`91ae51fd`. Models and data by revision: SmolLM2-1.7B-Instruct `31b70e2e`,
unsloth/Llama-3.2-1B-Instruct `5a8abab4`, SmolLM2-135M `93efa2f0`,
SmolLM2-135M-Instruct `12fd25f7`, `yahma/alpaca-cleaned` `12567cab`.

## Measured and left out of `develop`

These branches were measured on the same card model, except where a row says
otherwise, and did not meet the bar for a merge. They are not in `develop`.

| Work | Measured | Target | Why it stays out |
|---|---|---|---|
| 16-bit activations and gradients | in one case 4 of 1,024 values differ from PyTorch's mixed precision by more than the limit (largest 1.047e-2); measured on a CPU-emulated GPU, not on the L4 | 1e-2 | its own limit test fails |
| 8-bit weights in training | speed against the 16-bit path: 1.007x at 518M parameters, 0.967x at 120M; held-out loss gap +0.0415 at 518M, -0.0028 at 120M; one seed | 1.4x faster; gap under 0.02 | no speed gain, and the gap fails at 518M |
| Static memory arena | results bit identical in 15 of 15 pairs; tracked peak from 11.2% lower to 7.8% higher; steps 26.9% to 67.4% longer on the three measured shapes | 15% less memory | slower, and the memory result goes both ways |
| Sequence packing | 2.56x tokens per second at batch 1 with 8 micro-batches per step; 1.01x at batch 8; logits differ from unpacked ones by up to 1.2e-4 with all-f32 kernels and by up to 5.7e-2 with the card's default kernels | 1.25x | the gain holds at batch 1 only |

## Not shown here

- No A10G was measured. The A10G step times published for 0.7.6 were not
  rerun with these changes.
- One card model and one driver. Other vendors' cards and integrated GPUs were not
  measured.
- No speed or memory was measured on Apple silicon for any change in this
  report.
