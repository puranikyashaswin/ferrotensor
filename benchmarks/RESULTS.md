# Ferrotensor GPU kernel benchmarks

Kernel-level GPU timings for `ferrotensor-backend`. They are not end-to-end training
throughput: model loading, optimizer state, host/device copies and
synchronisation are not included.

## Setup

- Hardware: Apple M2 (10-core GPU), 8 GB unified memory, MacBook Air
- OS: macOS 27.2; backend: Metal via wgpu 0.19
- Toolchain: rustc 1.99.1, `--release`
- Command: `cargo run -p ferrotensor-benchmarks --release`
- Method: each case is dispatched in batches (about 20 ms per sample, at most
  64 calls) followed by one GPU wait; the table shows the median per-call time.
  "Before" and "after" binaries were run alternately three times each, and the
  best median of the three is reported, because other processes were using the
  GPU and single runs varied by up to 2x.
- FLOP conventions: matmul `2*M*N*K`; causal attention forward
  `2*B*H*S^2*D` (half of `4*B*H*S^2*D`), backward 2.5x the forward.
  Row kernels and element-wise ops report bytes read plus written per second.

## Before / after

"Before" is the commit "Rewrite the benchmark suite as a library with bin and
bench targets": the original matmul, softmax and RMSNorm kernels, and the
first correct flash attention kernels. The original flash attention computed
wrong results, so it has no meaningful timing. "After" is the commit
"Document every public item in ferrotensor-graph", which has every kernel change
below.

| kernel | shape | before | after | speed-up |
|---|---|---:|---:|---:|
| matmul | 512x512x512 | 2.47 ms (109 GFLOPS) | 0.65 ms (414 GFLOPS) | 3.8x |
| matmul | 1024x1024x1024 | 18.25 ms (118 GFLOPS) | 3.83 ms (561 GFLOPS) | 4.8x |
| matmul | 2048x2048x2048 | 141.06 ms (122 GFLOPS) | 28.89 ms (595 GFLOPS) | 4.9x |
| matmul | 4096x4096x4096 | 1114.32 ms (123 GFLOPS) | 225.09 ms (611 GFLOPS) | 5.0x |
| matmul | 512x2048x8192 | 142.88 ms (120 GFLOPS) | 28.91 ms (594 GFLOPS) | 4.9x |
| matmul | 1000x1000x1000 | 18.30 ms (109 GFLOPS) | 3.83 ms (523 GFLOPS) | 4.8x |
| matmul_bt | 1024x1024x1024 | 47.14 ms (46 GFLOPS) | 3.82 ms (562 GFLOPS) | 12.3x |
| matmul_at | 1024x1024x1024 | 15.26 ms (141 GFLOPS) | 3.82 ms (562 GFLOPS) | 4.0x |
| attention_fwd | b1 h16 s512 d64 causal | 31.93 ms (17 GFLOPS) | 10.68 ms (50 GFLOPS) | 3.0x |
| attention_fwd | b1 h16 s1024 d64 causal | 103.34 ms (21 GFLOPS) | 27.40 ms (78 GFLOPS) | 3.8x |
| attention_fwd | b1 h16 s2048 d64 causal | 370.32 ms (23 GFLOPS) | 92.66 ms (93 GFLOPS) | 4.0x |
| attention_fwd | b1 h8 s1024 d128 causal | 132.12 ms (16 GFLOPS) | 42.55 ms (50 GFLOPS) | 3.1x |
| attention_bwd | b1 h16 s512 d64 causal | 161.04 ms (8 GFLOPS) | 39.69 ms (34 GFLOPS) | 4.1x |
| attention_bwd | b1 h16 s1024 d64 causal | 581.93 ms (9 GFLOPS) | 130.62 ms (41 GFLOPS) | 4.5x |
| softmax | 4096x1024 | 2.31 ms (14 GB/s) | 0.45 ms (74 GB/s) | 5.1x |
| rms_norm | 2048x4096 | 3.86 ms (17 GB/s) | 0.87 ms (77 GB/s) | 4.5x |
| add | 4M | 0.66 ms (72 GB/s) | 0.62 ms (78 GB/s) | 1.1x |
| silu | 4M | 0.45 ms (72 GB/s) | 0.48 ms (66 GB/s) | 0.9x |

Element-wise ops (`add`, `silu`) are memory-bound and unchanged; the
differences are noise.

## What changed

- **matmul / matmul_bt / matmul_at**: one register-blocked kernel. Each 16x16
  workgroup computes a 64x64 output tile, each thread 4x4 outputs held in
  `vec4` registers, with K staged through workgroup memory in slices of 16.
  `matmul_bt` was previously an untiled loop.
- **attention forward**: K/V tiles, query and accumulator as `vec4`, 128
  queries per workgroup.
- **attention backward**: preprocess fused into the dQ pass; K/V and Q/dO
  staged as `vec4` tiles; key/query ranges outside the causal/window band are
  skipped per workgroup.
- **softmax / RMSNorm**: one 256-thread workgroup per row with a tree reduction
  instead of one thread per row.

## Tried and not kept

Under the same best-of-3 timing, these gave no measurable gain:

- matmul with 8x4, 4x8 or 8x8 outputs per thread (`vec4` registers):
  550-620 GFLOPS, within noise of 4x4. With plain arrays instead of `vec4`,
  8x8 fell to about 90 GFLOPS (register spills).
- matmul K slice of 32 instead of 16: slower (about 370 GFLOPS at 4096^3).
- Coalescing the A/B tile loads along K: no change beyond noise.
- Attention forward with 256 queries per workgroup: faster at s512 but about
  30% slower at s1024 and s2048.

## Context

The M2 GPU peaks at about 3.6 TFLOPS FP32, so matmul reaches about 17% of
peak. Apple's MPS reaches a much larger fraction; closing that gap needs
`simdgroup_matrix` operations, which WGSL does not expose.

# `ferrotensor` Tensor API: CPU and GPU devices

End-to-end timings through the `ferrotensor` crate's `Tensor` API, including
the host-side cost of every op (autograd bookkeeping, buffers, bind groups,
submission) and a read back to the host at the end, as user code does.

## Setup

- Hardware: Apple M2 (10-core GPU), 8 GB unified memory, MacBook Air
- OS: macOS 27.2; backend: Metal via wgpu 0.19
- Toolchain: rustc 1.99.1, `--release`
- Command: `cargo run -p ferrotensor-benchmarks --release --bin tensor-api`
- Method: three warm-up iterations, then at least 10 timed iterations (up to
  200 or 2 s); each case reports the median. "Before" and "after" binaries
  were run alternately three times each; the table shows the best median of
  the three.
- "Before" is commit "Add a Tensor API benchmark for CPU and GPU devices"
  (one submission per op); "after" is commit "Gather embedding rows on the
  GPU without reading the ids back".
- The benchmark prints a checksum of each case's output bits. On every case
  the GPU checksum is the same before and after, so the GPU results are bit
  for bit unchanged.

## Before / after

| case | CPU | GPU before | GPU after | GPU speed-up |
|---|---:|---:|---:|---:|
| 100 element-wise ops on `[64]`, then `to_vec` | 0.046 ms | 10.63 ms | 0.82 ms | 13x |
| 100 element-wise ops on `[4096]`, then `to_vec` | 1.38 ms | 10.73 ms | 0.84 ms | 12.8x |
| MLP 784-256-10, one AdamW step, batch 64, then `loss.item()` | 12.45 ms | 10.80 ms | 3.98 ms | 2.7x |
| matmul 512x512x512, then `to_vec` | 10.30 ms | 5.22 ms | 2.77 ms | 1.9x |

The CPU column is the best of all six runs; the CPU path did not change.

The examples, timed with `/usr/bin/time -p` around
`FERROTENSOR_DEVICE=cpu|gpu cargo run --release -p ferrotensor --example <name>`
(binaries built once, then run directly). Their weights are not seeded, so
the final losses differ from run to run.

| example | CPU | GPU before | GPU after |
|---|---:|---:|---:|
| `char_transformer` (600 steps, "trained 600 steps in") | 42.5 s (44.4 s with the before binary) | 105.0 s | 31.9 s |
| `mlp_two_moons` (60 epochs, wall time, two runs) | 0.19-0.24 s | 12.46 s, 16.60 s | 2.21 s, 1.80 s |

## What changed

- **Batched submission.** Ops are recorded and submitted together at the next
  read back, host write, or every 256 ops, instead of one submit per op
  (a submit costs about 117 µs of CPU on this machine).
- **One compute pass per batch.** On Metal each compute pass costs about
  40 µs of GPU time; consecutive dispatches in one pass cost about 13 µs each
  in a 100-dispatch micro test.
- **Op arguments in one buffer.** Uniforms and shape metadata go into one
  buffer written once per batch, instead of a new buffer per op. Bind group
  layouts are cached.
- **Buffer pool.** Op outputs reuse freed tensor buffers of the same size (up
  to 128 MiB per device), which also skips wgpu's zero fill of new buffers.
  This took the 100-op chain on `[4096]` from 1.77 ms to 0.90 ms and the MLP
  step from 5.1 ms to 4.0 ms in single runs.
- **Spin-wait for read backs.** wgpu 0.19's blocking wait on Metal sleeps in
  1 ms steps (`wgpu-hal` `metal/device.rs`, `Device::wait`), so every
  `to_vec`/`item` cost at least about 1.3 ms. Waits now busy-poll for up to
  10 ms before blocking; a read back after the GPU is idle takes about
  0.18 ms.

## Full reductions and argmax on the GPU

Same machine, toolchain and method as above (best median of three
alternating runs of each binary), with
`cargo run -p ferrotensor-benchmarks --release --bin tensor-api`. "Before" is
commit "Benchmark full sum and argmax in tensor-api"; "after" is commit "Run
argmax and argmin on the GPU without reading the tensor back". Inputs are
seeded `randn`.

| case | CPU | GPU before | GPU after | GPU speed-up |
|---|---:|---:|---:|---:|
| `sum()` of `[4096, 4096]`, then `item` | 18.27 ms | 2169.35 ms | 1.19 ms | 1820x |
| `sum()` of `[1000000]`, then `item` | 0.96 ms | 129.20 ms | 0.35 ms | 374x |
| `argmax_dim(-1)` of `[1024, 4096]`, then `to_vec` | 5.66 ms | 8.40 ms | 0.99 ms | 8.5x |
| `argmax()` of `[4096, 4096]` | 17.25 ms | 27.69 ms | 1.19 ms | 23x |

The CPU column is the best of all six runs; the CPU path did not change.

- `sum()`, `max()` and `min()` over a whole tensor used one GPU thread. The
  `reduce_all` kernel now spreads the first pass over 256 workgroups of 256
  threads (1024 workgroups measured 1.23 ms and 0.39 ms on the two `sum()`
  cases in a single run, so 256 stays) and a one-workgroup pass adds the 256 partials.
- The GPU now adds in a different order from the CPU's left-to-right loop,
  so the GPU `sum()` checksums changed; the other cases' checksums are the
  same before and after, so `argmax` gives the same indices. Against an
  `f64` sum of 16.7M uniform values in `[-2, 2)` (printed from
  `full_reductions_match_cpu_on_gpu`), the GPU's error is 4.5e-11 of
  `sum(|x|)` and the CPU's 5.9e-9.
- `argmax_dim` read the whole tensor back to the host; `argmax()`/`argmin()`
  did too. The `arg_reduce` kernel keeps them on the GPU; `argmax()` and
  `argmin()` read back only the index.

## Index backward passes, `cat` and `cross_entropy` on the GPU

Same machine, toolchain and method as above (best median of three
alternating runs of each binary), with
`cargo run -p ferrotensor-benchmarks --release --bin tensor-api`. "Before" is
commit "Benchmark embedding, index_select, cat and cross_entropy in
tensor-api"; "after" is commit "Compute class-id cross_entropy on the GPU".
Inputs are seeded `randn`; each case ends with a read back.

| case | CPU before | CPU after | GPU before | GPU after | GPU speed-up |
|---|---:|---:|---:|---:|---:|
| `Embedding` `[32000, 256]`, 4096 ids, forward + backward, read the gradient | 7.10 ms | 7.08 ms | 13.83 ms | 8.89 ms | 1.6x |
| `index_select(0, 1024 ids)` of `[2048, 2048]`, backward | 8.75 ms | 8.74 ms | 8.68 ms | 5.04 ms | 1.7x |
| `index_select(1, 1024 ids)` of `[2048, 2048]`, backward | 27.29 ms | 26.58 ms | 14.16 ms | 7.91 ms | 1.8x |
| `cat` of 8 `[512, 512]` along dim 0 | 0.55 ms | 0.56 ms | 5.58 ms | 1.50 ms | 3.7x |
| `cat` of 8 `[512, 512]` along dim 1 | 0.58 ms | 0.60 ms | 5.58 ms | 1.48 ms | 3.8x |
| `cross_entropy` `[4096, 32000]`, class ids, forward + backward | 4226.86 ms | 517.16 ms | 749.64 ms | 64.58 ms | 11.6x |
| MLP 784-256-10 AdamW step, batch 64 | 12.16 ms | 12.26 ms | 3.69 ms | 2.13 ms | 1.7x |

- **Index backward passes.** The new `scatter_rows` kernel gives each
  output element a thread that adds its row's incoming gradient rows. It
  reads them through `(row, position)` pairs sorted by row, then position,
  and a table of where each row's pairs start. `index_select` sorts its
  indices on the host, where they already are. `Embedding` keeps its ids on
  the device and sorts them there with a bitonic sort (`sort_ids`, one
  dispatch per compare-and-swap step: 78 for 4096 ids). WGSL has no float
  atomics; adding with a compare-and-swap loop on `u32` bits would make the
  order of the additions, and so the rounding, change from run to run. The
  sorted version adds in position order, as the CPU loop does, so the
  gradients are deterministic and match the CPU bit for bit (same checksums
  as before, and `scatter_backward_matches_cpu_on_gpu` compares them with
  `assert_eq!`). The `Embedding` case is still slower on the GPU than on the
  CPU because it reads back the whole 32.8 MB gradient.
- **`cat`** read every input back and uploaded the result; the
  `copy_block` kernel now copies each input into its slice of the output on
  the device. Same checksums: the values are copied exactly.
- **`cross_entropy` with class ids** read the targets back and built a
  dense `[rows, classes]` weight tensor on the host (524 MB here), then took
  `log_softmax`, a product and a sum. The `cross_entropy_rows` kernel now
  gives each row a workgroup of 256 threads that writes the row's loss
  (log-sum-exp minus the target logit); `cross_entropy_grad` writes softmax
  minus one-hot times the row's incoming gradient. The CPU path uses the same
  per-row reference, which is why it got faster too. The "before" runs
  peaked at 3.1 GB resident (`/usr/bin/time -l`) on this 8 GB machine and
  their medians varied (CPU 4.2 s to 8.8 s, GPU 0.75 s to 1.17 s across the
  three runs); the "after" runs peaked at 1.6 GB and varied by under 4%.
  The loss is now computed in a different order, so the `cross_entropy` and
  MLP checksums changed; `cross_entropy_matches_cpu_on_gpu` checks the GPU
  against the CPU to 1e-5 relative on the loss and 1e-6 absolute on the
  gradient, up to `[64, 32000]`.
- The other cases' checksums are the same before and after, and their times
  moved by at most 11% (`sum()` of `[4096, 4096]` on the GPU, 1.08 to 1.20 ms;
  that op did not change).

## What is still slow

- 100 tiny ops on `[64]` on the GPU still take about 17x as long as on the
  CPU (0.82 ms against 0.049 ms in the runs above): most of it is GPU time
  per dispatch (about 9-13 µs each, serialised within the pass), plus one
  round trip to read the result. Fusing element-wise chains
  into one kernel would be the next step.
- `cross_entropy` with soft labels uses `log_softmax`, whose kernel gives
  each row one thread: slow on wide rows such as a 32000-token vocabulary.
- The `Embedding` sort uses one dispatch per bitonic step (78 for 4096 ids,
  136 for 65536); sorting blocks of 512 in workgroup memory would cut that
  to a handful.
- `argmax_dim` gives each output row a workgroup of 256 threads, so on a
  short axis (10 classes) most threads idle.

# NVIDIA GPUs through Vulkan

An NVIDIA A10G (24 GB) and a Tesla T4 (16 GB) on Linux, NVIDIA driver 595.112.07,
Vulkan backend (`WGPU_BACKEND=vulkan`), rustc 1.99.1, commit `165921d`. Each machine ran `scripts/hardware-report.sh` twice,
with `FERROTENSOR_FUSION=0` and `=1`, and the GPU test suites first (229 tests
passed on each GPU, none skipped). The JSON reports are the source of every
number here.

## Kernel suite

| kernel | shape | A10G | T4 |
|---|---|---:|---:|
| matmul | 512x512x512 | 0.077 ms (3501.5 GFLOPS) | 0.154 ms (1737.9 GFLOPS) |
| matmul | 1024x1024x1024 | 0.335 ms (6417.9 GFLOPS) | 1.049 ms (2047.8 GFLOPS) |
| matmul | 2048x2048x2048 | 1.880 ms (9140.6 GFLOPS) | 8.353 ms (2056.6 GFLOPS) |
| matmul | 4096x4096x4096 | 15.057 ms (9127.9 GFLOPS) | 65.883 ms (2086.1 GFLOPS) |
| matmul | 512x2048x8192 | 1.957 ms (8778.4 GFLOPS) | 8.465 ms (2029.6 GFLOPS) |
| matmul | 1000x1000x1000 | 0.316 ms (6326.7 GFLOPS) | 1.041 ms (1920.6 GFLOPS) |
| matmul_bt | 1024x1024x1024 | 0.378 ms (5682.9 GFLOPS) | 1.257 ms (1709.0 GFLOPS) |
| matmul_at | 1024x1024x1024 | 0.270 ms (7953.2 GFLOPS) | 0.865 ms (2483.3 GFLOPS) |
| attention_fwd | b1 h16 s512 d64 causal | 2.094 ms (256.4 GFLOPS) | 2.679 ms (200.4 GFLOPS) |
| attention_fwd | b1 h16 s1024 d64 causal | 5.296 ms (405.5 GFLOPS) | 10.549 ms (203.6 GFLOPS) |
| attention_fwd | b1 h16 s2048 d64 causal | 19.974 ms (430.0 GFLOPS) | 69.027 ms (124.4 GFLOPS) |
| attention_fwd | b1 h8 s1024 d128 causal | 8.941 ms (240.2 GFLOPS) | 12.377 ms (173.5 GFLOPS) |
| attention_bwd | b1 h16 s512 d64 causal | 6.766 ms (198.4 GFLOPS) | 15.447 ms (86.9 GFLOPS) |
| attention_bwd | b1 h16 s1024 d64 causal | 29.456 ms (182.3 GFLOPS) | 86.459 ms (62.1 GFLOPS) |
| softmax | 4096x1024 | 0.099 ms (338.3 GB/s) | 0.169 ms (198.1 GB/s) |
| rms_norm | 2048x4096 | 0.226 ms (297.3 GB/s) | 0.386 ms (173.8 GB/s) |
| add | 4M | 0.118 ms (405.5 GB/s) | 0.208 ms (230.3 GB/s) |
| silu | 4M | 0.084 ms (383.0 GB/s) | 0.151 ms (211.7 GB/s) |

## Tensor API, fusion off and on

GPU medians with op fusion off and on. Checksums are identical with fusion
off and on for every case on both GPUs: fusion is bit-exact here too. CPU is
the A10G machine's own CPU.

| case | CPU | A10G off | A10G on | T4 off | T4 on |
|---|---:|---:|---:|---:|---:|
| 100 element-wise ops, [64] | 0.080 ms | 0.676 ms | 0.322 ms | 0.668 ms | 0.305 ms |
| 100 element-wise ops, [4096] | 3.303 ms | 0.677 ms | 0.315 ms | 0.669 ms | 0.301 ms |
| MLP 784-256-10 AdamW step, batch 64 | 13.441 ms | 0.855 ms | 0.673 ms | 0.929 ms | 0.752 ms |
| matmul 512x512x512 + read back | 16.684 ms | 0.528 ms | 0.532 ms | 0.616 ms | 0.613 ms |
| sum() [4096, 4096] + read back | 100.515 ms | 0.258 ms | 0.258 ms | 0.366 ms | 0.364 ms |
| sum() [1000000] + read back | 3.528 ms | 0.114 ms | 0.114 ms | 0.073 ms | 0.073 ms |
| argmax_dim(-1) [1024, 4096] + read back | 8.031 ms | 0.147 ms | 0.146 ms | 0.146 ms | 0.145 ms |
| argmax() [4096, 4096] | 60.121 ms | 0.268 ms | 0.270 ms | 0.417 ms | 0.396 ms |
| Embedding 32000x256 fwd+bwd, 4096 ids | 62.797 ms | 11.626 ms | 11.640 ms | 13.376 ms | 13.303 ms |
| index_select(0) bwd [2048, 2048], 1024 ids | 19.408 ms | 5.550 ms | 5.593 ms | 5.837 ms | 5.148 ms |
| index_select(1) bwd [2048, 2048], 1024 ids | 62.935 ms | 5.905 ms | 5.947 ms | 6.749 ms | 5.639 ms |
| cat 8 x [512, 512] dim 0 + read back | 2.058 ms | 2.817 ms | 2.826 ms | 2.443 ms | 2.247 ms |
| cat 8 x [512, 512] dim 1 + read back | 2.201 ms | 2.818 ms | 2.823 ms | 2.391 ms | 2.247 ms |
| cross_entropy [4096, 32000] class ids fwd+bwd | 2557.350 ms | 49.483 ms | 49.355 ms | 44.720 ms | 44.769 ms |

Op fusion halves the 100-op chain on both GPUs (0.676 to 0.322 ms on the
A10G, 0.668 to 0.305 ms on the T4) and takes 21% off the A10G's MLP step.
Ops that are not element-wise chains (matmul, `cross_entropy`, reductions)
are unchanged, as expected. The chain is still about 4x the CPU time here,
down from about 8x unfused.

# Real hardware run, 16 November 2026

One NVIDIA A10G (24 GB), driver 595.112.07, Vulkan backend, rustc 1.100.0,
release build of `main` at commit `8b814c1`. Every command below ran once:
these are single runs, not medians over repeats, except where a table says
"median of 30". Peak GPU memory is the largest `nvidia-smi` sample, in MiB.
Held-out loss is the loss `eval` reports on the held-out examples. The
commands covered are `info`, `plan`, `finetune`, `eval`, `chat`, `merge`,
`export-gguf`, `generate`, `train --profile` and `pretrain` with the
byte-level tokenizer, plus the gradient and forward parity tests.

## Self-check and parity

- `ferrotensor info --check` passed.
- Gradient parity against PyTorch fixtures: 4 tests passed, worst absolute
  difference 9.239e-7.
- Forward parity: 10 tests passed.

## `finetune` with no memory flags

30 steps at the default learning rate. "Chosen" is the batch size times the
gradient accumulation that the planner picked.

| Model | Chosen batch × accumulation | Sequence length | Peak GPU memory | Held-out loss before → after |
|---|---|---:|---:|---|
| SmolLM2-135M | 8 × 1 | 256 | 6,331 MiB | 2.4250 → 2.2775 |
| SmolLM2-360M | 8 × 1 | 256 | 9,104 MiB | 2.0852 → 1.8187 |
| SmolLM2-360M, `--batch-size 4` | 4 × 2 | 256 | 7,220 MiB | 2.0852 → 1.8187 |
| SmolLM2-1.7B | 4 × 2 | 256 | 15,064 MiB | 2.6474 → 2.0299 |
| SmolLM2-1.7B, `--seq-len 128` | 8 × 1 | 128 | 14,196 MiB | 2.6635 → 2.0389 |
| Qwen2.5-0.5B-Instruct | 8 × 1 | 256 | 11,197 MiB | 1.3359 → 1.2682 |

A memory budget of 3,000 MiB on SmolLM2-1.7B is refused with exit code 2.

## One command on SmolLM2-1.7B, then use the result

`finetune` with `--lr 5e-4 --warmup-steps 20` for 250 steps. The planner
chose batch 4 × accumulation 2 at sequence length 256.

| Step | Result |
|---|---|
| `finetune` | held-out loss 2.6474 → 1.0612; peak GPU memory 15,128 MiB; peak host memory 1,576 MiB (1,613,876 kB maximum resident set size); 334.6 s of training |
| `eval` with the adapter | 1.0612 |
| `merge` | wrote 96 merged and 122 copied tensors |
| `eval` on the merged model | 1.0605 |
| `chat` | the adapter and the merged model gave the same three greedy replies |
| `export-gguf` | wrote 218 tensors (3,424,735,104 bytes) |
| llama.cpp (commit `9fba51d`, CPU build, `llama-simple`) | loaded the file; its greedy completion of "The capital of France is" was " Paris.", the same as Ferrotensor's |

The merged model's loss is 0.0007 from the adapter on the base. The merged
weights are rounded to the base's f16. The llama.cpp check compares two
tokens of one prompt, so it shows that the file loads and starts the same
way, not that the two agree on longer text.

## Qwen2.5-0.5B-Instruct, a real checkpoint

The checkpoint loads. Its held-out loss is 1.3359 on 64 held-out examples, the
"before" figure in the `finetune` table above. Greedy `generate` answered "The capital of France is
Paris." The `finetune` row above is the 30-step run of this model.

## 4-bit weights: the gap is there before training

Held-out loss of the untouched base model, with no training:

| Model | f32 | f16 | 4-bit |
|---|---:|---:|---:|
| SmolLM2-135M | 2.4250 | 2.4250 | 2.6139 |
| SmolLM2-360M | 2.0852 | 2.0852 | 2.2575 |
| SmolLM2-1.7B | 2.6474 | 2.6474 | 3.7470 |

The 4-bit loss is already higher before any adapter is trained. 4-bit still
fails its quality gate, so it stays experimental.

## Where step time goes, `train --profile`

Batch 1 × 8-step accumulation, sequence length 256, per optimizer step
(median of 30 steps):

| Model | Dispatches | Step wall time | Of which waiting for the GPU |
|---|---:|---:|---:|
| SmolLM2-135M | 22,264 | 1.176 s | 0.459 s |
| SmolLM2-1.7B | 17,800 | 2.219 s | 1.675 s |

The loss and gradient norm at step 30 equal those of the 15 November 2026 run
of the same command: 135M 2.5320 and 1.476, 1.7B 1.4793 and 1.665.

## Compute passes shared by consecutive dispatches

`main` at `85b3419` opened one compute pass per kernel dispatch. Builds that
encode consecutive dispatches into one pass, with at most 4, 8, 16 or 32
dispatches per pass, were run against it on one NVIDIA A10G. All runs used the
same machine, with the builds interleaved, two runs each. Loss and gradient
norm were the same in every build. Step wall time per optimizer step, batch
1 × 8-step accumulation, sequence length 256, `train --profile`:

| Model | `main` | at most 4 | at most 8 | at most 16 | at most 32 |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | 1.166 s | 1.001 s | 0.989 s | 0.982 s | 1.018 s |
| SmolLM2-360M | 1.547 s | 1.353 s | 1.334 s | 1.325 s | 1.393 s |
| SmolLM2-1.7B | 2.216 s | 2.146 s | 2.169 s | 2.165 s | 2.300 s |

Compute passes per step at 4 / 8 / 16 / 32: 135M 7,305 / 4,435 / 3,295 /
3,049; 360M 7,733 / 4,695 / 3,491 / 3,243; 1.7B 5,825 / 3,553 / 2,650 / 2,450.
`main` has one pass per dispatch. The host time per step falls as passes
are shared. Long passes add GPU time, enough to make 1.7B slower than `main`
at 32. An earlier box measured 2.227 s at 16 against 2.217 s for `main` on
1.7B, so 16 is at the edge there. `main` now uses at most 8: 15.2% faster
on 135M, 13.8% on 360M and 2.1% on 1.7B in this table.

Other measurements with shared passes, on the same machine:

- Greedy `generate`, 120 tokens: 135M 40.6 → 59.5 tokens per second, 1.7B
  16.1 → 17.5. The cap made no difference here.
- The 250-step `finetune` of 1.7B at batch 4 × 2 (at most 16 per pass):
  334.6 s → 327.9 s of training, the same held-out loss 1.0612. The tracked
  peak rose by 168 MiB on that run (13,893 → 14,061 MiB).

### Passes of up to 128 dispatches (20 November 2026)

The cap of 8 above was set before the host time per dispatch fell. On one
NVIDIA A10G (g5.xlarge) at `perf/fused-split` `582b813`, `train` without
`--profile`, autotune cache warmed, `FERROTENSOR_PASS_DISPATCHES` set per run,
batch 1 × 8-step accumulation, sequence length 256, median step after the
first 10 steps of each run, mean of two runs. SmolLM2-135M:

| Dispatches per pass | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Median step, 60 steps | 137.0 ms | 127.7 ms | 124.9 ms | 123.1 ms | 120.8 ms |

The same setting on SmolLM2-1.7B at batch 1 × 8: 279.2, 276.3, 273.6, 272.5
and 272.4 ms (60 steps, mean of two runs). The default is
now 128, the pending-ops cap. Step time at 8 and at 128, six cases, 120 steps, mean of
two runs with the builds interleaved:

| Case | 8 | 128 |
|---|---:|---:|
| 135M, 1 × 8 | 143.6 ms | 124.6 ms |
| 135M, 8 × 1 | 38.8 ms | 37.8 ms |
| 360M, 1 × 8 | 163.7 ms | 143.6 ms |
| 360M, 8 × 1 | 77.6 ms | 76.8 ms |
| 1.7B, 1 × 8 | 275.5 ms | 268.6 ms |
| 1.7B, 8 × 1 | 253.7 ms | 251.4 ms |

The loss after 250 steps of 135M is the same to every printed digit
(held-out loss 2.4249938 before and 1.6533391 after) with 8 dispatches
per pass and with 128 on the build that also reuses bind groups, which changes
no result.
Kernel timestamps were off in these runs: `--profile` turns them on, and its
timing is of a different mode than the one measured here.

### Pretraining from random weights

The corpus is a 1 MB English text file built from the Alpaca training
examples.

| Model | Parameters | Steps | Loss, first logged step → last | Time | Peak GPU memory |
|---|---:|---:|---|---:|---:|
| Defaults (4 blocks, width 128) | 1,116,032 | 2,000 | 4.5239 → 1.2271 | 51.1 s | 431 MiB |
| 8 blocks, width 384, 6 heads | 19,079,808 | 3,000 | 3.5511 → 0.7507 | 385.1 s | 1,672 MiB |

`generate --raw` from both models produced English-like text.
`pretrain --resume` at the saved step trained 0 steps and exported.

## Not measured in this run

- `pretrain --tokenizer bpe`.
- The speed of the kept chat cache.
- Any Apple, AMD or Intel GPU.
- Any comparison with PyTorch speed or memory.
- The full GPU test suite. It stopped at the Qwen2 fixture tests, which need
  `FERROTENSOR_QWEN2_FIXTURE` (see
  [testing on your GPU](../docs/testing-on-your-gpu.md)), so this run does not
  show that the whole suite passes on this GPU at this commit.

## Second card: NVIDIA Tesla T4 (16 GB)

One NVIDIA Tesla T4 (15,360 MiB), release build of `main` at commit
`c7a0131`, f16 base weights, LoRA rank 8. Peak GPU memory is the largest
`nvidia-smi` sample at 200 ms; "tracked" is `measured_peak_mib`, the buffers
Ferrotensor counts itself.

| Model | Batch × accumulation | Sequence length | Steps | Peak GPU memory | Tracked |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M | 8 × 1 | 256 | 30 | 6,146 MiB | 4,447 MiB |
| SmolLM2-360M | 8 × 1 | 256 | 30 | 8,920 MiB | 7,543 MiB |
| SmolLM2-360M | 4 × 2 | 256 | 30 | 7,002 MiB | 5,336 MiB |
| SmolLM2-1.7B | 2 × 4 | 256 | 30 | 9,541 MiB | 8,654 MiB |
| SmolLM2-1.7B | 2 × 4 | 256 | 250 | 11,138 MiB | 8,879 MiB |
| SmolLM2-1.7B | 8 × 1 | 128 | 30 | 14,913 MiB | 16,354 MiB |
| Qwen2.5-0.5B-Instruct | 8 × 1 | 256 | 30 | 11,012 MiB | 9,212 MiB |
| SmolLM2-135M, `train --profile` | 1 × 8 | 256 | 30 | 1,953 MiB | 1,319 MiB |
| SmolLM2-1.7B, `train --profile` | 1 × 8 | 256 | 30 | 7,520 MiB | 6,236 MiB |

- The planner chose batch 2 × accumulation 4 for SmolLM2-1.7B on this card.
  250 steps took the held-out loss from 2.6474 to 1.0598, with a peak of
  11,138 MiB GPU memory and 1,566 MiB host memory. `eval` gave 1.0598 with
  the adapter and 1.0596 on the merged model. llama.cpp loaded the exported
  GGUF file and matched on the same two-token check as above.
- Qwen2.5-0.5B-Instruct: held-out loss 1.3359; the 30-step fine-tune at
  batch 8 peaked at 11,012 MiB.
- The full GPU test suite passed on this card: 58 test binaries, 0
  failures, the four Qwen2 fixture tests skipped.
- `train --profile`, per optimizer step: SmolLM2-135M 1.215 s, of which
  0.420 s waiting for the GPU; SmolLM2-1.7B 3.482 s, of which 2.860 s
  waiting for the GPU. The loss and gradient norm at step 30 equal those of
  the A10G run: 135M 2.5320 and 1.476, 1.7B 1.4793 and 1.665.
- `pretrain` with the defaults reached loss 1.2271 in 71.2 s (peak 246 MiB),
  and the 19,079,808-parameter model 0.7507 in 916.7 s (peak 1,487 MiB),
  the same losses as on the A10G.

# Real hardware run, 17 November 2026: generation

One NVIDIA A10G (24 GB), Vulkan backend, release builds of `main` at
`612b3f7` and of the branch that adds the decode kernels (a matrix-vector
kernel for one-row products, one-query attention and the GPU argmax). Same
machine, builds interleaved, three runs each; the runs of one build differ by
less than 1.5%. The output text was byte-identical between the two builds on
every run (same SHA-256): greedy `generate` on all three models and a
three-turn greedy `chat` on 1.7B.

`generate`, 120 new tokens, decode speed in tokens per second:

| Model | Sampling | `main` | Decode kernels |
|---|---|---:|---:|
| SmolLM2-135M | greedy | 58.4 | 110.1 |
| SmolLM2-360M | greedy | 39.8 | 96.7 |
| SmolLM2-1.7B | greedy | 18.9 | 56.9 |
| SmolLM2-135M | `--temperature 0.7 --seed 7` | 52.6 | 91.5 |
| SmolLM2-1.7B | `--temperature 0.7 --seed 7` | 18.3 | 51.2 |

Three-turn greedy `chat` on SmolLM2-1.7B with the kept KV cache, tokens per
second per turn: `main` 18.9 / 17.1 / 15.7, decode kernels 56.7 / 55.0 /
53.4.

Sampled generation still reads the logits row back each step and samples on
the host; greedy decoding reads back only the token id.

# Real hardware run, 17 November 2026: thin matrix products in training

One NVIDIA A10G (24 GB), Vulkan backend, release builds of `main` at
`dab3301` and of the branch that adds the thin matmul kernel (`matmul_thin`,
`matmul_thin_h`: products whose output has at most 64 rows, or with f32 `b`
at most 64 columns). Same machine, builds interleaved, three runs each; the
runs of one build differ by less than 0.3%.

`train --profile`, sequence length 256, seconds per optimizer step:

| Model | Batch x accumulation | `main` | Thin kernel |
|---|---|---:|---:|
| SmolLM2-135M | 1 x 8 | 1.193 | 0.961 |
| SmolLM2-360M | 1 x 8 | 1.571 | 1.203 |
| SmolLM2-1.7B | 1 x 8 | 2.233 | 1.697 |
| SmolLM2-1.7B | 4 x 2 | 1.348 | 1.261 |

The training loss at step 30 is the same on both builds: 2.5320 on
SmolLM2-135M, 1.8838 on 360M and 1.4793 on 1.7B, also 1.4793 at batch 4 x 2.
The gradient norm at step 30 printed the same on both builds too.

A 250-step `finetune` of SmolLM2-1.7B with the planner's setting (batch 4 x
accumulation 2) took 328.0 s on `main` and 320.0 s on the branch. The
held-out loss was 1.0612 on `main` and 1.0607 on the branch; the two differ
because the thin kernel adds in a different order. The tracked peak was
14,061 MiB on both.

Greedy generation is unchanged, since one-row products already run the
matrix-vector kernel: 108.9 and 110.9 tokens per second on SmolLM2-135M,
57.0 and 57.2 on 1.7B.

# Real hardware run, 23 November 2026: Llama 3 RoPE scaling

One NVIDIA A10G (24 GB), Vulkan backend, release build of the Llama 3 RoPE
branch at commit `00cb78e` (before it was rebased onto `main`). The checkpoint
is Llama-3.2-1B from the unsloth mirror, revision `9535bd9b`, with
`rope_type: "llama3"` (factor 32, `low_freq_factor` 1, `high_freq_factor` 4,
`original_max_position_embeddings` 8192). The reference is torch 2.15.0 and
transformers 5.23.0. Each number is from one run.

- Logits: Ferrotensor's f32 logits on 8 fixed prompts against transformers in
  float32. The largest absolute difference is 4.4e-5 (4.386902e-5) and the
  mean is 2.8e-6.
- Held-out loss: `finetune` with 250 steps, batch 1 x 8 accumulation and
  `--no-chat-template` (the Llama 3 tokenizer has no ChatML tokens) on an
  Alpaca SFT set, with `--eval-data`. The loss went from 1.8367 to 1.3300.
  The PyTorch + PEFT twin (bf16 weights, the same data and settings) went from
  1.8371 to 1.3221, a difference of 0.0079.
- Peak GPU memory by Ferrotensor's count was 4,853 MiB.
- Tests on the same box: `cargo fmt` clean, clippy with `-D warnings` clean,
  467 host tests and 209 GPU tests passed.

# Inference on one NVIDIA A10G, 29 and 30 November 2026

This section holds the decode, 8-bit, 4-bit, speculation and pretraining
measurements of two launches of the same machine type. Every number is from the
runs described here.

## Machine and builds

- GPU: one NVIDIA A10G, 23,028 MiB, driver 595.112.07, Vulkan 1.4.329 through
  wgpu, 4 vCPU, 15 GiB RAM, kernel 7.0.0-1017-aws, rustc 1.100.1. The power
  limit is 300 W and the maximum SM clock 1710 MHz. A log of `nvidia-smi` at
  2-second steps has 606 samples above 50 percent utilization in the run of
  30 November: the SM clock was 1680 to 1710 MHz in all of them, and 13 carry
  the software power cap as a reason. The log is not dense enough to rule out
  short throttling.
- Builds: `ferrotensor-cli` 0.7.3. Two commits are compared: `7d7a088` (the
  baseline, called BASE0) and `4231145` (called MAIN, with the fused decode
  projections). Both were built in one target directory, one checked out after
  the other. `main` has moved on since `4231145`; the numbers describe that
  commit. Two more binaries ran on the same box: `6a6d589` (the wide decode
  matvec behind a switch) and `b37b73c` (the commit of the speculation branch
  before it was merged).
- Models (Hugging Face revisions): SmolLM2-135M-Instruct `12fd25f7`,
  SmolLM2-1.7B-Instruct `31b70e2e`, Qwen2.5-0.5B-Instruct `7ae55760`,
  unsloth/Llama-3.2-1B-Instruct `5a8abab4` (an ungated copy of Llama-3.2-1B-Instruct).
- Prompts: short is `The history of the Roman Empire begins`, which gives 128 new
  tokens on all four models. Long is the first 1,557 tokens of `AGENTS.md` as it
  was at `7d7a088`, cut with each model's own tokenizer (Llama adds one token,
  so it has 1,558). The repetitive prompt for speculation is a Python file of
  numbered functions `add_one` to `add_seven` that ends in the start of
  `def add_eight(x):`.
- Method: `generate --raw --temperature 0 --max-new-tokens 128 --json`, f16
  weights and the default f16 KV cache. Each cell is one warmup process and 5
  timed processes per arm. The arms run in turn inside every round, so a change
  in the machine over time affects every arm the same way. Tables give the median of the 5 timed runs of
  `tokens_per_second` (decode speed, prompt time left out). The A/A check is
  MAIN run a second time in the same rounds (MAIN2): MAIN2 / MAIN is 1.000 in
  all 8 cells. The largest max/min spread inside a set of 5 is 1.014 (BASE0,
  SmolLM2-135M, short prompt); it is 1.002 or less for MAIN. Timed runs carry no
  `--profile`. Peak memory is the maximum of `nvidia-smi` samples taken every
  200 ms.
- Greedy text: MAIN gives the same text as BASE0 in all 8 cells (same SHA-256).

## Decode: MAIN against the baseline

Decode speed in tokens per second. The last two columns turn the fused decode
projections off with `FERROTENSOR_FUSE_DECODE=off` on the MAIN binary.

| Model | Prompt | Prompt tokens | BASE0 | MAIN | MAIN / BASE0 | MAIN, fusion off | off / MAIN |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | short | 7 | 168.7 | 200.4 | 1.188 | 185.2 | 0.924 |
| Qwen2.5-0.5B-Instruct | long | 1557 | 82.9 | 209.1 | 2.521 | 192.0 | 0.918 |
| SmolLM2-135M-Instruct | short | 7 | 293.8 | 364.5 | 1.241 | 325.6 | 0.893 |
| SmolLM2-135M-Instruct | long | 1557 | 90.1 | 387.7 | 4.304 | 347.4 | 0.896 |
| Llama-3.2-1B-Instruct | short | 8 | 95.2 | 94.4 | 0.991 | 104.1 | 1.103 |
| Llama-3.2-1B-Instruct | long | 1558 | 68.3 | 93.3 | 1.366 | 102.7 | 1.101 |
| SmolLM2-1.7B-Instruct | short | 7 | 74.9 | 72.1 | 0.962 | 83.6 | 1.159 |
| SmolLM2-1.7B-Instruct | long | 1557 | 50.8 | 68.1 | 1.342 | 78.3 | 1.149 |

- MAIN is slower than BASE0 on the short prompt for Llama-3.2-1B (0.991) and
  SmolLM2-1.7B (0.962).
- The fused decode projections are slower on Llama-3.2-1B and SmolLM2-1.7B:
  with them off, those four cells run 10 to 16 percent faster. They are faster
  on Qwen2.5-0.5B and SmolLM2-135M. The default is fusion on.
- BASE0 slows down with a long context: from 168.7 to 82.9 tokens per second on
  Qwen2.5-0.5B and from 293.8 to 90.1 on SmolLM2-135M. MAIN does not (200.4 to
  209.1 and 364.5 to 387.7), which is where the gains of 2.521 and 4.304 on
  the long prompt come from.

### Wide decode matvec against the single-pass one

The binary built at `6a6d589` has a switch, `FERROTENSOR_DECODE_MATVEC=single`
or `=wide`. Each side ran twice, back to back, and the table pools the 10 timed
runs of each side (median).

| Model | Prompt | single | wide | wide / single |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | short | 185.1 | 223.4 | 1.207 |
| Qwen2.5-0.5B-Instruct | long | 191.9 | 233.3 | 1.216 |
| SmolLM2-135M-Instruct | short | 325.6 | 349.4 | 1.073 |
| SmolLM2-135M-Instruct | long | 347.5 | 375.2 | 1.080 |
| Llama-3.2-1B-Instruct | short | 104.1 | 149.7 | 1.438 |
| Llama-3.2-1B-Instruct | long | 102.7 | 146.7 | 1.428 |
| SmolLM2-1.7B-Instruct | short | 83.6 | 109.6 | 1.312 |
| SmolLM2-1.7B-Instruct | long | 78.3 | 100.6 | 1.285 |

The two repeats of each side differ by at most 0.001 in the ratio, and the greedy
text is the same on both sides in every cell.

## Against llama.cpp on Vulkan

llama.cpp v1.1.0 (commit `171527522610996f5f0acf12334e185156ca8f44`), Vulkan
backend only, `-ngl 99`, f16 and Q4_K_M files of the same four models, 5
repeats. These numbers come from an earlier launch of 29 November, on another
physical A10G of the same type; llama.cpp was not run again on the box of the
Ferrotensor runs, so read the percentages with that in mind. The short prompt is
compared with `tg128` and the long prompt with `tg128` after a context of 1,557
tokens (`-d 1557`). Percent is the Ferrotensor median over the llama.cpp
number. The f16 column is the closer comparison, since Ferrotensor's default
weights are f16.

Decode, tokens per second:

| Model | Prompt | llama.cpp f16 | llama.cpp Q4_K_M | MAIN | MAIN % of f16 | MAIN % of Q4_K_M |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | short | 327.3 | 448.2 | 200.4 | 61.2% | 44.7% |
| Qwen2.5-0.5B-Instruct | long | 317.3 | 429.5 | 209.1 | 65.9% | 48.7% |
| SmolLM2-135M-Instruct | short | 527.1 | 615.0 | 364.5 | 69.2% | 59.3% |
| SmolLM2-135M-Instruct | long | 491.9 | 565.3 | 387.7 | 78.8% | 68.6% |
| Llama-3.2-1B-Instruct | short | 178.1 | 409.0 | 94.4 | 53.0% | 23.1% |
| Llama-3.2-1B-Instruct | long | 173.5 | 384.1 | 93.3 | 53.8% | 24.3% |
| SmolLM2-1.7B-Instruct | short | 130.9 | 315.9 | 72.1 | 55.1% | 22.8% |
| SmolLM2-1.7B-Instruct | long | 120.6 | 261.2 | 68.1 | 56.5% | 26.1% |

Prefill of the long prompt, tokens per second (Ferrotensor is the prompt tokens
over the median `prefill_seconds`; llama.cpp is `pp1557`):

| Model | Prompt tokens | llama.cpp f16 | llama.cpp Q4_K_M | MAIN | MAIN % of f16 | MAIN % of Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 1557 | 23440 | 17629 | 6729 | 28.7% | 38.2% |
| SmolLM2-135M-Instruct | 1557 | 34283 | 23966 | 11686 | 34.1% | 48.8% |
| Llama-3.2-1B-Instruct | 1558 | 14869 | 14859 | 3452 | 23.2% | 23.2% |
| SmolLM2-1.7B-Instruct | 1557 | 9279 | 9140 | 2158 | 23.3% | 23.6% |

Ferrotensor decodes at 53.0 to 78.8 percent of llama.cpp f16 and prefills at
23.2 to 34.1 percent of it.

## 8-bit weights, `--q8-weights`

Same method and the MAIN binary. Decode speed in tokens per second, and the peak
memory of the process (MiB):

| Model | Prompt | f16 | `--q8-weights` | q8 / f16 | peak MiB f16 | peak MiB q8 | q8 % of llama.cpp f16 | q8 % of llama.cpp Q4_K_M |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | short | 200.4 | 241.4 | 1.204 | 1966 | 1200 | 73.7% | 53.9% |
| Qwen2.5-0.5B-Instruct | long | 209.1 | 253.1 | 1.210 | 1966 | 1322 | 79.8% | 58.9% |
| SmolLM2-135M-Instruct | short | 364.5 | 360.4 | 0.989 | 746 | 618 | 68.4% | 58.6% |
| SmolLM2-135M-Instruct | long | 387.7 | 387.6 | 1.000 | 806 | 678 | 78.8% | 68.6% |
| Llama-3.2-1B-Instruct | short | 94.4 | 195.4 | 2.071 | 3970 | 2476 | 109.7% | 47.8% |
| Llama-3.2-1B-Instruct | long | 93.3 | 193.0 | 2.069 | 3970 | 2476 | 111.2% | 50.2% |
| SmolLM2-1.7B-Instruct | short | 72.1 | 149.4 | 2.072 | 4647 | 2342 | 114.1% | 47.3% |
| SmolLM2-1.7B-Instruct | long | 68.1 | 133.9 | 1.966 | 4903 | 2855 | 111.1% | 51.3% |

- On Llama-3.2-1B and SmolLM2-1.7B the decode speed is about twice that of f16.
  It is 1.2 times on Qwen2.5-0.5B and 0.989 to 1.000 on SmolLM2-135M, where it gives no gain.
- The prefill is slower with 8-bit weights. The median `prefill_seconds` of the
  short prompt is 2.790 to 3.382 times that of f16 (0.0264 to 0.0742 s against
  0.0078 to 0.0233 s), and of the long prompt 1.018 to 1.094 times.
- The greedy text differs from the f16 text in 3 of the 8 cells (Qwen2.5-0.5B
  long prompt, SmolLM2-135M short prompt, SmolLM2-1.7B short prompt). The 8-bit
  product runs on decoded weights, so the outputs change; the held-out loss
  below shows by how much.

### Held-out loss with f16, 8-bit and 4-bit weights

`ferrotensor eval --task pretrain --seq-len 256 --max-samples 500` on the test
split of WikiText-2 (Salesforce/wikitext, `wikitext-2-raw-v1`, dataset revision
`b08601e04326c79dfdd32d625aee71d232d685c3`, fetched through the Hugging Face
datasets-server rows API; the 4,358 rows as one text file of 1,287,656 bytes
with SHA-256 `bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a`).
That is 500 windows and 96,277 tokens for both models. These are the
instruct checkpoints with no training; one run each, and f16 was run twice
with the same result.

| Model | f16 | f32 | `--q8-weights` | `--q4-weights` |
|---|---:|---:|---:|---:|
| SmolLM2-1.7B-Instruct | 2.6880 | 2.6880 | 2.6879 | 2.8965 |
| SmolLM2-135M-Instruct | 3.4037 | 3.4037 | 3.4076 | 3.7047 |

In perplexity: SmolLM2-1.7B 14.702 (f16), 14.701 (8-bit), 18.112 (4-bit);
SmolLM2-135M 30.076, 30.194, 40.638. The 8-bit loss is 0.0001 below f16 on the 1.7B model and
0.0039 above it on the 135M model. The 4-bit loss is above f16 by 0.2086 and
0.3010.

### Where the 4-bit loss comes from

A Python script rounded the 168 two-dimensional tensors with `layers` in their
name in SmolLM2-1.7B-Instruct through Ferrotensor's 4-bit format (affine, group
of 64 along the input dimension, f16 scale and minimum, codes 0 to 15, round to
nearest) and wrote them as f32. The embedding table was left as it was. The
held-out loss of that checkpoint is 2.8965 as f16 weights (perplexity 18.111)
and 2.8965 as f32 weights (18.112), the same as `--q4-weights` on the original
checkpoint (2.8965, 18.112). The script's errors match `q4-report` on the same
168 tensors (the largest difference in relative error is 3.5e-14). The relative error of one tensor is 0.0883 to 0.1093, with a median of
0.0909. Rounding to the 4-bit format therefore accounts for the whole gap, and
the GPU kernel adds no difference that shows at four decimals.

## Speculation with `--speculate ngram`

The binary built at `b37b73c`, greedy, 128 new tokens, f16 weights, the same
model and prompt run without and with the flag in the same rounds (1 warmup and 5
timed). The accept rate is the sum of `draft_tokens_accepted` over the sum of
`draft_tokens_proposed`. The repetitive prompt is the Python file described
above. The long prompt is the text of `AGENTS.md`.

| Model | Prompt | Prompt tokens | tokens/s off | tokens/s on | on / off | Accept rate | Text equal |
|---|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-0.5B-Instruct | long | 1557 | 192.0 | 90.8 | 0.473 | 37.0% | yes |
| Qwen2.5-0.5B-Instruct | repetitive | 92 | 189.7 | 271.5 | 1.431 | 46.4% | yes |
| SmolLM2-135M-Instruct | long | 1557 | 345.9 | 146.2 | 0.423 | 58.4% | yes |
| SmolLM2-135M-Instruct | repetitive | 112 | 354.1 | 428.1 | 1.209 | 53.5% | yes |
| Llama-3.2-1B-Instruct | long | 1558 | 102.7 | 150.6 | 1.467 | 53.4% | yes |
| Llama-3.2-1B-Instruct | repetitive | 93 | 104.9 | 183.1 | 1.746 | 42.9% | yes |
| SmolLM2-1.7B-Instruct | long | 1557 | 78.3 | 54.0 | 0.690 | 24.2% | yes |
| SmolLM2-1.7B-Instruct | repetitive | 112 | 84.5 | 161.7 | 1.914 | 53.5% | yes |

- On the repetitive prompt the flag is faster on all four models (1.209 to 1.914 times).
- On the long prompt it is slower on three of four models: 0.473 times on
  Qwen2.5-0.5B, 0.423 on SmolLM2-135M and 0.690 on SmolLM2-1.7B. Only Llama-3.2-1B is faster (1.467).
  The flag is off by default.
- The greedy text with the flag was the same as without it in all 6 runs of
  each cell.

## Batches cut by length on the M2

MLX-LM sorts the SFT examples by token length, cuts neighbours into batches
and shuffles the order of the batches (`iterate_batches` in
`mlx_lm/tuner/trainer.py`), so a batch pads to a length close to that of each
of its rows. Until this change Ferrotensor shuffled the examples and padded
each batch to its longest row, so in the comparison against MLX-LM it did more
padding work. From this change on `train` and `finetune` batch SFT examples
by length as well (`--no-length-buckets` keeps the plain shuffle; see
[Batches by length](../ferrotensor-cli/README.md#batches-by-length---no-length-buckets)).

- Machine: Apple M2 MacBook Air (10-core GPU), 8 GB, Metal, release builds.
- Model: SmolLM2-135M-Instruct, LoRA rank 8, 800 training and 50 held-out
  examples of an instruction set whose replies are JSON objects (46 to 152
  characters of prompt and response per training example). The command is
  `finetune --max-steps 100 --lr 2e-3`, with the settings the plan chose
  (batch 8 x accumulation 1). Four runs in the order A B B A with 4 minutes
  between them, nothing else running.
- A is `develop` at acf8a79 and B is the same commit with this change.

| Run | Median seconds per step | Held-out loss after | Peak GPU memory (tracked) |
|---|---:|---:|---:|
| A, plain shuffle | 0.3370 | 0.00158 | 1,697 MiB |
| B, by length | 0.3039 | 0.00438 | 1,979 MiB |
| B, by length (second run) | 0.3104 | 0.00438 | 1,979 MiB |
| A, plain shuffle (second run) | 0.3372 | 0.00158 | 1,697 MiB |

- The two runs of each arm give the same losses, so a run is repeatable; the
  medians are over the ten-step windows of one run. B took 0.3072 s per step
  (mean of its two medians) against 0.3371 for A, 8.9% less.
- Greedy `generate` with the saved adapter on 100 further test prompts
  gave 81 exact matches for B and 83 for A (valid JSON 100 and 100; one run
  each). The two arms see the examples in a different order, so their losses
  differ as two seeds would.
- Peak GPU memory is higher by length, 1,979 against 1,697 MiB: one batch of
  an epoch now holds the eight longest examples. `plan` already sizes its
  estimate on the longest batch (4,088 MiB for these examples).

The same four-run race on `develop` after #318 (each batch's blocks run on
its real rows, which already removed part of the padding cost): A is 20eb5fa,
B is 4c7efeb, which adds this change.

| Run | Median seconds per step | Held-out loss after | Peak GPU memory (tracked) |
|---|---:|---:|---:|
| A, plain shuffle | 0.3185 | 0.00158 | 1,568 MiB |
| B, by length | 0.2984 | 0.00438 | 2,266 MiB |
| B, by length (second run) | 0.2978 | 0.00438 | 2,266 MiB |
| A, plain shuffle (second run) | 0.3174 | 0.00158 | 1,568 MiB |

B took 0.2981 s per step against 0.3180 for A, 6.3% less. The peak is higher
by 698 MiB because the batch of the longest examples is now always formed;
the plain shuffle rarely forms it.

## Pretraining: AdamW and Muon, f32 and f16-mixed

`ferrotensor pretrain` on the first 90 percent of the lines of tiny-shakespeare
(karpathy/char-rnn, `input.txt`, SHA-256
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`, 40,001
lines): 36,000 lines for training. The held-out text is the last 4,001
lines (99,152 bytes). Default small config (4 layers, hidden 128, 4 heads,
context 256, batch 8, 1,116,032 parameters), byte-level tokenizer, `--seed 1234`, the
default warmup of 100 steps, and 2,000 steps for every arm. The binary is MAIN
(`4231145`). The held-out loss is `eval --f32-weights` of each exported model.
One run per arm.

| Arm | First loss | Final loss | Held-out loss | Seconds | Seconds per step | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| AdamW, f32 | 5.0541 | 1.3773 | 2.2385 | 29.2 | 0.0146 | 498 |
| Muon, f32 | 5.3843 | 1.2560 | 2.0917 | 56.3 | 0.0282 | 498 |
| AdamW, `--precision f16-mixed` | 5.0541 | 1.3773 | 2.1971 | 29.1 | 0.0146 | 498 |
| Muon, `--precision f16-mixed` | 5.3843 | 1.2560 | 2.0916 | 56.4 | 0.0282 | 498 |

- Muon reached a held-out loss 0.1468 below AdamW (f32) after the same 2,000
  steps, and each step took 1.93 times as long.
- `f16-mixed` changed neither the speed nor the peak memory at this size. The final training loss is the
  same to four decimals in both pairs. The held-out loss of AdamW is 0.0414 lower with
  `f16-mixed`; with one run per arm and one seed, that gap is not an estimate of an
  effect of the precision.
- The model is small, so these runs give no speed or memory figure for
  `f16-mixed` on a larger one.

# Fine-tuning and decode on an A10G and an Apple M2, 1 to 4 December 2026

These sections compare Ferrotensor with other tools on the same machine. The
numbers are copied from the run records; one run per cell unless a section says
otherwise.

## A10G fine-tune against PyTorch and Unsloth

One NVIDIA A10G (23,028 MiB, driver 595.112.07, Vulkan through wgpu, 4 vCPU,
15 GiB RAM), run on 1 December 2026. Ferrotensor is `f41b861`, the head of
the branch that became pull request #292 (the cooperative-matrix matmul on by
default); it is in `develop` as `c26e5e0`. Recipe for every arm: LoRA, batch
1 × 8-step accumulation, sequence length 256, 250 optimizer steps, learning
rate 5e-4, 2,000 rows of `yahma/alpaca-cleaned` (revision
`12567cab`) for training and 64 rows held out. Ferrotensor used f16 base
weights (rank 8 in its `finetune` plan). PyTorch + PEFT used bf16 base weights
with `torch.compile` in `reduce-overhead` mode (torch 2.15.0, transformers
5.23.0, peft 0.21.3). Unsloth is 2026.11.12 (torch 2.14.1, peft 0.22.0). Models:
SmolLM2-1.7B-Instruct `31b70e2e` and unsloth/Llama-3.2-1B-Instruct `5a8abab4`.

| Model | Tool | Seconds per step | Peak MiB (`nvidia-smi`) | Held-out loss after |
|---|---|---:|---:|---:|
| SmolLM2-1.7B | Ferrotensor | 0.249 | 6,199 | 1.0137 |
| SmolLM2-1.7B | PyTorch + PEFT, `torch.compile` | 0.219 | 4,893 | 1.0125 |
| SmolLM2-1.7B | Unsloth | 0.501 | 4,165 | 1.0129 |
| Llama-3.2-1B | Ferrotensor | 0.184 | 4,891 | 1.2086 |
| Llama-3.2-1B | PyTorch + PEFT, `torch.compile` | 0.149 | 4,121 | 1.2130 |
| Llama-3.2-1B | Unsloth | 0.336 | 3,231 | 1.2130 |

- Compiled PyTorch is faster than Ferrotensor on both models: it takes 12%
  (1.7B) and 19% (1B) less time per step. Ferrotensor is 2.0 and 1.8 times as fast as
  Unsloth.
- Ferrotensor's own `develop` before the change (`c049efb`) took 0.584 and
  0.365 seconds per step; a repeat of that arm and an arm with
  `FERROTENSOR_EXPERIMENTAL=0` agreed with it to 0.2%.
- Ferrotensor uses more GPU memory than both other tools in this run.
- Held-out losses are within 0.0012 (1.7B) and 0.0044 (1B) of each other.

## Apple M2 fine-tune and decode against MLX-LM and Ollama

One MacBook Air with an Apple M2 (10-core GPU, 8 GB), through Metal, run on the
night of 3 to 4 December 2026. The task is a LoRA fine-tune of
SmolLM2-135M-Instruct (rank 8 on q/k/v/o, batch 8, sequence length 256) on a
data set of short phone commands answered as a JSON object, with 100 test
rows scored by exact match of the JSON. Seconds per step leaves out the
evaluations and the model load. The runs went in the order A B B A with
four-minute pauses.

Training build: the `perf/metal-flash-coop` branch at `716ce5a`, which holds
the content of pull requests #311 and #313 (matmuls and flash attention on 8×8
cooperative matrices on Apple GPUs), both now in `develop`. MLX-LM is 0.32.2
(mlx 0.32.5) with the same data, rank, scale, batch, sequence length and
learning-rate shape, mapped to its config file.

| Run (100 steps, learning rate 2e-4) | Seconds per step | Memory footprint |
|---|---:|---:|
| Ferrotensor, first run | 0.337 | 2.35 GB |
| Ferrotensor, second run | 0.336 | 2.35 GB |
| MLX-LM, first run | 0.356 | 1.79 GB |
| MLX-LM, second run | 0.356 | 1.79 GB |

- Ferrotensor is 5.6% faster per step and uses more memory (footprint of the
  process from `/usr/bin/time -l`).
- Quality at 100 steps and the default learning rate: exact match 0.44 for
  Ferrotensor and 0.82 for MLX-LM. MLX-LM's AdamW has no bias correction by
  default, so it learns faster per step at the same rate.
- A sweep of the learning rate on the Ferrotensor side (100 steps, exact
  match): 4e-4 0.52, 8e-4 0.72, 1.2e-3 0.73, 2e-3 0.83. At `--lr 2e-3` and 300
  steps Ferrotensor reached exact match 0.85 (valid JSON 1.00). MLX-LM at 300
  steps and its default learning rate of 2e-4 reached 0.80; it was not run at
  2e-3. At 2e-4 and 300 steps Ferrotensor 0.7.3 reached 0.77. The 100 test
  rows give a standard error of about 4 points, so 0.85 against 0.80 is not a
  difference this test can resolve.

Decode, greedy, 128 tokens requested, prompt `Explain why the sky is blue in a
short paragraph.`, median of three runs with 30-second pauses, SmolLM2-135M-
Instruct:

| Tool | Decode tokens per second |
|---|---:|
| MLX-LM 0.32.2 (bf16) | 206 |
| Ferrotensor with the Metal decode change (#316), f16 | 182 |
| Ollama 0.40.19 (f16 GGUF exported by `export-gguf`) | 129 |

- MLX-LM decodes faster than Ferrotensor on this Mac, by 13%.
- The race itself (S13) measured Ferrotensor before #316 at 162.6 tokens per
  second. The 182 comes from a separate session in which the same change was
  measured against its own base: 164.5 before and 182.3 after (+10.8%, three
  runs each, same output text). MLX-LM and Ollama were not rerun in that
  session. The record of that session does not name the prompt.
- The three tools used different chat templates (MLX-LM's default system
  prompt gave 41 prompt tokens, Ferrotensor and Ollama 20), and MLX-LM's output
  text differs from the other two.

## Apple M2 pretraining from random weights

The same MacBook Air, the prebuilt `ferrotensor-cli` 0.7.3 binary for
`aarch64-apple-darwin` (SHA-256 checked against the published file). Data:
Tiny Shakespeare (1,115,394 bytes, SHA-256
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`).

```bash
ferrotensor pretrain --data shakespeare.txt --out out-p2 --max-steps 2000 --json
```

The default model (4 layers, hidden 128, 4 heads, 1,116,032 parameters,
byte-level tokenizer) went from loss 4.5612 to 1.3756 in 171.25 seconds, with a
tracked peak of 162 MiB. `generate --raw --prompt ROMEO:` then gave readable
English-like lines with invented words. The untrained weights gave random bytes.
