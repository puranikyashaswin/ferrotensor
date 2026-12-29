# ferrotensor-benchmarks

GPU kernel benchmarks for `ferrotensor-backend`: matmul (square, LLM-shaped, odd
sizes and the two transposed variants used in backward passes), flash
attention forward and backward, softmax, RMSNorm and element-wise ops.

## Run

```bash
cargo run -p ferrotensor-benchmarks --release
```

`cargo bench -p ferrotensor-benchmarks` runs the same suite. Options go after `--`:

```bash
cargo run -p ferrotensor-benchmarks --release -- --quick            # smaller sizes, ~8 s
cargo run -p ferrotensor-benchmarks --release -- --filter attention  # cases whose name contains "attention"
```

A full run takes about 15 s on an Apple M2 and allocates at most a few hundred
MB of GPU memory. The output is a Markdown table:

```text
GPU: Apple M2 (Metal, IntegratedGpu)
Mode: full

| kernel | shape | median time | throughput |
|---|---|---:|---:|
| matmul | 4096x4096x4096 | 225.090 ms | 611.1 GFLOPS |
...
```

## Tensor API benchmark

```bash
cargo run -p ferrotensor-benchmarks --release --bin tensor-api
```

times the `ferrotensor` crate's `Tensor` API end to end on the CPU and the GPU:
a chain of 100 element-wise ops, one AdamW step of a 784-256-10 MLP, and a
512x512x512 matmul, each ending with a read back. A checksum of each output
lets two builds be compared bit for bit. Results are in
[RESULTS.md](RESULTS.md#ferrotensor-tensor-api-cpu-and-gpu-devices).

## Many agents at once

```bash
ferrotensor serve --model <DIR_OR_ID>
python3 benchmarks/agent_swarm.py --url http://127.0.0.1:8080 --agents 1,8,10,32,50
```

`agent_swarm.py` starts that many agents together against any server with
`/v1/chat/completions`, so Ferrotensor, llama.cpp and vLLM get the same work.
The agents share a system prompt, and each takes ten turns with tool results.
It prints tokens/s of the slowest, median and fastest agent, the time to the
first text and every failed request. The texts are made up, so it measures load
and speed and does not show whether a model solves a task. It needs Python 3.9
or newer and no packages.

## How it measures

Each case first runs 3 warm-up calls. It then dispatches the kernel in batches
of up to 64 calls (about 20 ms of work per batch) and waits for the GPU once
per batch, so per-call CPU overhead overlaps with GPU work. The reported time
is the median per-call time over 5 to 30 batches. Throughput uses `2*M*N*K` FLOPs
for matmul, `2*B*H*S^2*D` for causal attention forward (2.5x that for the
backward pass), and bytes read plus written for the row and element-wise
kernels.

Timings are wall-clock, so other GPU users on the machine add noise. When
comparing two versions, alternate the binaries over several runs and compare
the best result of each.

## Results

See [RESULTS.md](RESULTS.md) for recorded numbers and the hardware they came
from.

[UPGRADE_REPORT.md](UPGRADE_REPORT.md) holds the before and after numbers of the
December 2026 engine changes, measured on NVIDIA L4 cards.
