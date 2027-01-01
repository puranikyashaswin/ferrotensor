<h1 align="center">Ferrotensor</h1>

<p align="center"><strong>Train, fine-tune and run language models on your own GPU.</strong></p>

<p align="center">
  <a href="https://github.com/puranikyashaswin/ferrotensor/actions/workflows/ci.yml"><img src="https://github.com/puranikyashaswin/ferrotensor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://ferrotensor.dev"><img src="https://img.shields.io/badge/website-ferrotensor.dev-blue" alt="Website"></a>
  <a href="https://crates.io/crates/ferrotensor"><img src="https://img.shields.io/crates/v/ferrotensor.svg" alt="crates.io"></a>
  <a href="https://docs.rs/ferrotensor"><img src="https://img.shields.io/docsrs/ferrotensor" alt="docs.rs"></a>
  <img src="https://img.shields.io/badge/rust-1.88+-orange" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/GPU-Metal%20%7C%20Vulkan%20%7C%20DX12-purple" alt="GPU backends">
  <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue" alt="MIT OR Apache-2.0">
</p>

Ferrotensor is one binary that takes a language model from a GPU check to a
model that runs in Ollama. `cargo install ferrotensor-cli` gives you one
command path: pretrain from random weights, fine-tune with LoRA on a plan that
fits your GPU's memory, evaluate, chat, merge the adapter and export a GGUF
file for llama.cpp and Ollama. The kernels are written in WGSL and run through
wgpu on Vulkan, Metal and DX12, the graphics APIs of NVIDIA, AMD, Apple and
Intel GPUs. It has run on an 8 GB MacBook Air and on a 24 GB A10G. There is no
Python at runtime: `cargo build` is the whole toolchain.

- Gradients are checked against PyTorch autograd on every pull request
  (tolerance `1e-4 + 1e-3 * |expected|`; largest observed difference below
  `1e-6`).
- `ferrotensor plan` picks the batch size, sequence length and checkpointing
  that fit the memory of the GPU in your machine.
- Every number in this README comes from a run on a named machine. NVIDIA and
  Apple GPUs have run it; [one AMD GPU passed `info --check`, and Intel is not yet tested on real hardware](#tested-on).

- [Results](#results-on-three-machines) · [The commands](#the-commands) · [Tested on](#tested-on) · [Install](#install) · [Quickstart](#quickstart) · [Python](#python) · [Features](#feature-matrix) · [Architecture](#architecture) · [How it compares with candle, burn and tch-rs](#how-it-compares-with-candle-burn-and-tch-rs) · [Roadmap](#roadmap)
- Docs: [how-to guide](https://ferrotensor.dev/guide/) · [architecture](docs/architecture.md) · [writing a kernel](docs/writing-a-kernel.md) · [use cases](docs/use-cases.md) · [CLI reference](ferrotensor-cli/README.md) · [LoRA SFT walkthrough](docs/examples/lora-sft.md) · [adapters in PyTorch (PEFT)](docs/examples/peft-export.md) · [benchmarks](benchmarks/RESULTS.md) · [testing on your GPU](docs/testing-on-your-gpu.md) · [Mac benchmark harness](docs/benchmarks-mac.md) · [API docs](https://docs.rs/ferrotensor)


## Results on three machines

Each row is one machine and one run, except the M2 decode row where
Ferrotensor's 182 tokens/s came from a separate session and MLX-LM and Ollama
were not rerun (see the linked notes). The last column links to the recipe,
the software versions and the commit.

| Machine | Task | Ferrotensor | Compared with | Source |
|---|---|---|---|---|
| NVIDIA A10G 24 GB, Vulkan | LoRA fine-tune of SmolLM2-1.7B, seconds per step | 0.249 | PyTorch `torch.compile` 0.219; Unsloth 0.501 | [A10G run](benchmarks/RESULTS.md#a10g-fine-tune-against-pytorch-and-unsloth) |
| NVIDIA A10G 24 GB, Vulkan | LoRA fine-tune of Llama-3.2-1B, seconds per step | 0.184 | PyTorch `torch.compile` 0.149; Unsloth 0.336 | [A10G run](benchmarks/RESULTS.md#a10g-fine-tune-against-pytorch-and-unsloth) |
| Apple M2 MacBook Air 8 GB, Metal | LoRA fine-tune of SmolLM2-135M, batch 8, seconds per step | 0.336 | MLX-LM 0.356 | [M2 run](benchmarks/RESULTS.md#apple-m2-fine-tune-and-decode-against-mlx-lm-and-ollama) |
| Apple M2 MacBook Air 8 GB, Metal | The same fine-tune, exact match on 100 test rows after 300 steps (Ferrotensor at `--lr 2e-3`, MLX-LM at its default 2e-4) | 0.85 | MLX-LM 0.80 | [M2 run](benchmarks/RESULTS.md#apple-m2-fine-tune-and-decode-against-mlx-lm-and-ollama) |
| Apple M2 MacBook Air 8 GB, Metal | Decode of SmolLM2-135M-Instruct, tokens per second | 182 | MLX-LM 206; Ollama 129 | [M2 run](benchmarks/RESULTS.md#apple-m2-fine-tune-and-decode-against-mlx-lm-and-ollama) |
| Apple M2 MacBook Air 8 GB, Metal | `pretrain` from random weights on Tiny Shakespeare (2,000 steps, 1.1M parameters) | 171 s, readable text | none | [M2 pretraining](benchmarks/RESULTS.md#apple-m2-pretraining-from-random-weights) |
| NVIDIA Tesla T4 16 GB, Vulkan | LoRA fine-tune of SmolLM2-1.7B, 250 steps, held-out loss 2.6474 to 1.0598 | fits at 11,138 MiB peak | none | [T4 run](benchmarks/RESULTS.md#second-card-nvidia-tesla-t4-16-gb) |

- On the A10G, compiled PyTorch is still faster than Ferrotensor on both
  models (12% and 19% less time per step), and Ferrotensor uses more GPU
  memory than PyTorch and Unsloth. It is about twice as fast as Unsloth.
- On the M2, Ferrotensor is 5.6% faster per step than MLX-LM and uses more
  memory (2.35 GB against 1.79 GB). The two learning rates differ in the
  300-step row, and 100 test rows cannot tell 0.85 from 0.80 (standard error
  about 4 points). At the same default rate Ferrotensor 0.7.3 reached 0.77.
  MLX-LM decodes faster than Ferrotensor (206 against 182 tokens per second).
- MLX-LM batches SFT examples by sorted length. The M2 speed numbers above
  were measured before Ferrotensor did the same; `train` and `finetune` now
  do ([results](benchmarks/RESULTS.md#batches-cut-by-length-on-the-m2)).
- The M2 speed numbers come from builds whose changes (#311, #313, #316) are
  now in release 0.7.4. The A10G numbers come from the branch of #292, also
  in 0.7.4.
- AMD and Intel GPUs: `info --check` passed on one AMD integrated GPU (a
  Radeon 880M through Vulkan RADV, 3 of 3 checks, on 0.7.4); no training or
  speed numbers exist for AMD or Intel. They run through Vulkan and DX12, and
  CI covers those backends on software adapters only.
  [Reports from your GPU are welcome](docs/testing-on-your-gpu.md).

## The commands

The `ferrotensor` command (crate `ferrotensor-cli`) takes a small
Llama-style model from a GPU check to a trained, usable model. `DIR` is a
model directory or a Hugging Face id already in the local cache; every flag
is in the [CLI README](ferrotensor-cli/README.md).

| Step | Command | What it does |
|---|---|---|
| 1 | `ferrotensor info --check` | Lists the GPUs wgpu can use and runs the matmul, softmax and RMSNorm kernels on one against a CPU reference |
| 2 | `ferrotensor plan --model DIR` | Estimates peak GPU memory and picks the batch size, sequence length and checkpointing that fit this machine |
| 3 | `ferrotensor finetune --model ORG/NAME --data rows.csv --out outputs/run` | Downloads the model if the cache does not have it, runs LoRA fine-tuning with the settings `plan` chose, and writes the adapter, the merged model in `outputs/run/merged` and its model card |
| 4 | `ferrotensor chat --model DIR --lora outputs/run/lora_adapters.safetensors` | Talks to the result, one message per line (ChatML, Llama 3 and Mistral v0.3 models) |
| 5 | `ferrotensor merge --model DIR --lora outputs/run/lora_adapters.safetensors --out outputs/merged` | For an adapter that `finetune` did not merge itself (`train`, `--no-merge`): folds the adapter into the base weights and writes a standalone model directory; `export-adapter` writes a PEFT adapter for PyTorch instead |
| 6 | `ferrotensor export-gguf --model outputs/merged --out model.gguf` | Writes a GPT-2, Llama, Mistral, Phi-3, Qwen2 or Qwen3 model as one GGUF v3 file (f16, or `--f32`) for llama.cpp and Ollama; `--lora` adds an adapter while writing. On an AMD EPYC 7513 32-core CPU (CPU builds of llama.cpp 1.2.0-dev and Ollama 0.40.26), the files of nine models, from GPT-2 to Phi-3-mini, gave Ferrotensor's token ids: 64 greedy ids on each of 20 prompts, except one near tie on SmolLM2 (prompt 14, token 13) ([what is compared, and what is refused](ferrotensor-cli/README.md#llamacpp-and-ollama-export-gguf)) |
| 7 | `ferrotensor pretrain --data corpus.txt --out outputs/tiny` | Trains a small model from random weights with a byte-level tokenizer, or with `--tokenizer bpe` a BPE one learned from the corpus, for learning and experiments; `generate --raw` loads the result |
| 8 | `ferrotensor serve --model DIR --lora outputs/run/lora_adapters.safetensors` | Serves the model over the OpenAI chat completions API on `127.0.0.1:8080` (`--host` and `--port` change it), so an editor, an agent or `curl` can use it; the server has no authentication ([details](ferrotensor-cli/README.md#serve-a-model-over-http-serve)) |

Before step 3, `ferrotensor data raw.jsonl --out data/` turns raw files into
`data/train.jsonl` and `data/eval.jsonl`: invalid rows, exact and near
duplicates out, a seeded split, and a report of every row
([details](ferrotensor-cli/README.md#clean-and-split-raw-data-data)).

To run the exported file in Ollama, write a `Modelfile` with the one line
`FROM ./model.gguf`, then:

```bash
ollama create NAME -f Modelfile
ollama run NAME
```

Ollama takes the chat template from the file. To run the file in llama.cpp:
`llama-server -m model.gguf` (listening on port `9931` by default in llama.cpp
1.2.0-dev; pass `--port` to pick another).

`eval`, `generate` and `train` (every setting chosen by hand) are in the same
CLI. For scripts and coding agents, `--json` and shared exit codes are listed
in [AGENTS.md](AGENTS.md).

## Tested on

| GPU | API | What ran |
|---|---|---|
| NVIDIA A10G (24 GB) | Vulkan | The full command flow, the benchmarks and the GPU test suite |
| NVIDIA Tesla T4 (16 GB) | Vulkan | Fine-tuning, `pretrain` and the GPU test suite |
| Apple M2 (8 GB, MacBook Air) | Metal | Fine-tuning, decode, `pretrain` and the Ollama export |
| Mesa lavapipe (software) | Vulkan | CI: the GPU test suite on every pull request |
| Apple Paravirtual device (virtualised, GitHub's Apple silicon runners) | Metal | CI: the GPU test suite |
| Microsoft WARP (software) | DX12 | CI: the backend kernel and parity tests on pull requests, the full suite weekly |
| AMD Radeon 880M (integrated) | Vulkan (RADV) | `info --check` on 0.7.4: 3 of 3 checks ([record](docs/qwen4.md#tested)) |

The three CI rows check correctness on each backend; they are not
real-hardware results and say nothing about speed. The same tensor API also
runs on a CPU device, which the test suite uses as the reference for the GPU.

The AMD row ran `info --check` only, with no training and no speed numbers.
Other AMD GPUs, Intel GPUs and DX12 on a real GPU have not been tested. They
are reachable through the same Vulkan and DX12 backends, so Ferrotensor may run
on them, but nobody has checked. [Reports are welcome](docs/testing-on-your-gpu.md).

To check a clean Linux or macOS machine from the build to a GGUF file, run
`scripts/verify_clean_env.sh` in a checkout. It works in a new temporary folder,
installs nothing and ends with a table of its steps (`--help` lists the options).

## Highlights

Every GPU number here is from one NVIDIA A10G (24 GB) through Vulkan. The
LoRA recipe is the one in the [walkthrough](docs/examples/lora-sft.md):
SmolLM2, cleaned Alpaca, LoRA rank 8 on q/k/v/o, sequence length 256, 8
sequences per optimizer step.

- **Loss and gradients checked against PyTorch autograd, in CI.**
  [`ferrotensor-trainer/tests/gradient_parity.rs`](ferrotensor-trainer/tests/gradient_parity.rs)
  runs a tiny Llama-style model (2 layers, hidden 32) with LoRA on every
  linear layer on the GPU and compares the loss, the logits and every
  trainable gradient (30 or 50 tensors per case; one sequence, a batch, a
  loss mask, trainable base weights) with fixtures from PyTorch autograd
  ([`scripts/gen_gradient_fixtures.py`](scripts/gen_gradient_fixtures.py)).
  Every element must be within 1e-4 + 1e-3 × |expected|; the largest
  gradient difference is below 1e-6 (9.5e-7 in the confirmation run on the
  A10G). It runs on every pull request
  on software Vulkan. The model is tiny, so it does not catch effects that
  only appear at scale.
- **Speed and held-out loss against PyTorch + PEFT on the same GPU.** On one NVIDIA
  A10G with the same recipe (SmolLM2, LoRA rank 8, batch 1 × 8, 250 steps,
  median of three repeats), release 0.7.1 trains 1.87× as fast
  as eager PyTorch + PEFT for SmolLM2-135M, 1.83× for 360M and 1.13× for
  1.7B. Its held-out loss is within 0.004 of PyTorch's at all three sizes.
  PyTorch with `torch.compile` and graph capture is still faster: for 135M at
  batch 1 × 8, Ferrotensor runs at 0.26× of its speed. No matched memory
  comparison with PyTorch has been run since 0.6
  ([comparison](docs/examples/lora-sft.md#against-pytorch--peft-on-the-same-gpu)).
  A newer comparison with compiled PyTorch and Unsloth is in the
  [results table](#results-on-three-machines).
- **Less GPU memory for LoRA.** Peak GPU memory (`nvidia-smi`, MiB) for 30
  optimizer steps with f16 base weights, batch 1 × 8-step accumulation
  unless noted, all measured in one session on one A10G: 0.6 is the
  released v0.6.0, 0.7 is `main` at `af41068`, merged before the 0.7.0 release; the time column
  compares median seconds per step over the 30 steps:

  | Model | 0.6 | 0.7 default | 0.7 `--checkpoint-blocks` | Time per step with `--checkpoint-blocks` |
  |---|---:|---:|---:|---:|
  | SmolLM2-135M | 3,515 | 2,306 | 1,890 | +26% |
  | SmolLM2-360M | 5,411 | 3,579 | 2,783 | +31% |
  | SmolLM2-1.7B | 11,671 | 8,142 | 5,313 | +39% |
  | SmolLM2-135M, batch 8 | 16,270 | 9,441 | 2,767 | +19% |

  Within 0.7, the default and `--checkpoint-blocks` print identical training
  losses and gradient norms at all 30 steps and the same held-out loss after
  them. Against 0.6 the losses differ slightly (SmolLM2-1.7B held-out 1.4561
  in 0.6, 1.4560 in 0.7), because 0.7 gives every LoRA adapter its own
  initial A matrix. The 0.7 default releases each intermediate gradient once
  it is used and reuses freed buffers; `--checkpoint-blocks` recomputes each
  decoder block's forward pass during backward instead of keeping its
  activations. The same setting measured in separate sessions differed by
  up to about 70 MiB.
  `train --memory-report` prints where the memory goes
  ([CLI docs](ferrotensor-cli/README.md#where-gpu-memory-goes---memory-report)).
  On `main`, training also keeps the logits of the output head and their
  gradient within 128 MiB, or 256 rows of logits where those take more, in
  chunks with the same loss and gradients
  ([`--head-memory-mib`](ferrotensor-cli/README.md#the-head-and-the-loss---head-memory-mib));
  the table above is older than that and was not measured with it.
- **Adapters for PyTorch.** `ferrotensor export-adapter` writes a standard
  PEFT adapter; CI loads it in PyTorch + PEFT and checks that the logits
  match Ferrotensor's within 1e-3 ([how](docs/examples/peft-export.md)).
  `ferrotensor merge` folds the adapter into the base weights and writes a
  standalone model directory ([CLI docs](ferrotensor-cli/README.md#a-standalone-model-merge)).

On an Apple M2 (8 GB) through Metal, a 0.4 build fine-tuned SmolLM2-135M with
the same recipe to the same held-out loss as the A10G with that build (2.4250
→ 1.6519). Current Mac speed numbers are in the
[results table](#results-on-three-machines).

## Install

You need Rust 1.88+ (`rustup` is enough). On Linux, see [On Linux](#on-linux)
below for the packages a fresh machine needs.

```bash
cargo add ferrotensor           # the tensor API, in your project
cargo install ferrotensor-cli   # the `ferrotensor` command: plan, fine-tune, chat, merge, pretrain
pip install ferrotensor         # Python bindings (macOS arm64 and Linux x86_64 wheels)
```

On a Mac with Apple silicon you can skip Rust and take the prebuilt binary from
the [latest release](https://github.com/puranikyashaswin/ferrotensor/releases/latest).
Download it with `curl`, as below: macOS marks a file that a browser
downloads, and Gatekeeper then stops the binary because it is not notarized.

```bash
V=0.7.6; T=ferrotensor-cli-v$V-aarch64-apple-darwin
curl -LO https://github.com/puranikyashaswin/ferrotensor/releases/download/v$V/$T.tar.gz
curl -LO https://github.com/puranikyashaswin/ferrotensor/releases/download/v$V/$T.tar.gz.sha256
shasum -a 256 -c $T.tar.gz.sha256 && tar xzf $T.tar.gz
./$T/ferrotensor info --check
```

A release has two more programs that need no Rust. For Linux (x86-64, glibc 2.28
or newer, such as Ubuntu 20.04 or Debian 10) the commands are the same with
`T=ferrotensor-cli-v$V-x86_64-unknown-linux-gnu` and `sha256sum -c`. For Windows
(x86-64) the file is `ferrotensor-cli-v$V-x86_64-pc-windows-msvc.zip`; the
[Qwen4 guide](docs/qwen4.md#windows) has the commands for PowerShell.

If you downloaded the archive in a browser, clear the mark on the archive before
you extract it: `xattr -d com.apple.quarantine $T.tar.gz`, then `tar xzf
$T.tar.gz` into a new folder.

To check your GPU in one command, `ferrotensor info --check` lists the adapters
wgpu can see and runs the matmul, softmax and RMSNorm kernels against a CPU
reference ([details](docs/testing-on-your-gpu.md)). It exits with code 2 when the
adapter it would use is a software rasteriser (llvmpipe, lavapipe or WARP) and
says so; `--allow-software` runs the check there too.

### On Linux

A fresh Ubuntu needs these packages before `cargo install` and before the first run:

```bash
sudo apt-get install -y build-essential pkg-config libvulkan1 mesa-vulkan-drivers
```

`build-essential` gives cargo a C linker; without it `cargo install` stops with
``error: linker `cc` not found``. `libvulkan1` is the Vulkan loader and
`mesa-vulkan-drivers` holds Mesa's Vulkan drivers, including lavapipe, the
software one for a machine with no GPU. NVIDIA cards use NVIDIA's own driver.
Take Rust 1.88+ from [rustup](https://rustup.rs): the `rustc` in Ubuntu's apt
is older. To see which Vulkan devices exist, install `vulkan-tools` and run
`vulkaninfo --summary`; `ferrotensor info --check` then runs the kernel check.
Under WSL2 the GPU has no Vulkan driver of its own; `ferrotensor info` says how to
reach it through Direct3D 12 (`GALLIUM_DRIVER=d3d12`, or Mesa's Dozen Vulkan driver
with `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1`).

Checked on a fresh Ubuntu 24.04 machine (AWS c7i.xlarge, software Vulkan) on
30 November 2026 with release 0.7.3: these packages and a rustup toolchain were
enough for `cargo install ferrotensor-cli --locked`, `info --check`, `finetune`,
`eval`, `chat`, `merge` and `export-gguf`, and Ollama 0.40.17 ran the exported
file. Other GPUs on Linux were not part of that check.

## Quickstart

From a checkout:

```bash
git clone https://github.com/puranikyashaswin/ferrotensor.git
cd ferrotensor
cargo run --release -p ferrotensor --example quickstart
```

Output on an Apple M2 (the device line changes with your hardware):

```
device: Apple M2 (Metal)
x @ w = [7.5, 2.0, 18.0, 2.0] (shape [2, 2])
dL/dw = [5.0, 5.0, 7.0, 7.0, 9.0, 9.0]
```

That is [`ferrotensor/examples/quickstart.rs`](ferrotensor/examples/quickstart.rs): a
matmul and its gradient on the best available device. No GPU? Use
`Device::cpu()`; the same code runs.

In your own code:

```rust
use ferrotensor::prelude::*;

let device = Device::cpu(); // or Device::best() for a GPU when present
let model = nn::Sequential::new(&device)
    .add(nn::Linear::new(2, 16, &device))
    .add(nn::Tanh)
    .add(nn::Linear::new(16, 2, &device));
let mut opt = optim::AdamW::new(model.parameters(), 0.05).weight_decay(0.0);

// XOR
let x = Tensor::from_data(&[0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], &device);
let y = Tensor::from_data(&[0., 1., 1., 0.], &[4], &device);
for _ in 0..200 {
    opt.zero_grad();
    let loss = F::cross_entropy(&model.forward(&x), &y);
    loss.backward();
    opt.step();
}
```

More runnable programs, with their real output, are in
[docs/use-cases.md](docs/use-cases.md): an MLP with a `DataLoader`, a
character-level transformer trained from scratch, a CPU-vs-GPU matmul and
attention comparison, and similarity search.

## Python

The `ferrotensor-py` crate binds the tensor API to Python (PyTorch-style
tensors, autograd, `nn`, `optim`, safetensors; CPU or GPU). No NumPy needed.

```bash
pip install ferrotensor
# or, from a checkout of this repository:
pip install ./ferrotensor-py
```

```python
import ferrotensor as ft
from ferrotensor import nn, optim
import ferrotensor.nn.functional as F

model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
opt = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
x = ft.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
for _ in range(200):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), [0, 1, 1, 0])  # XOR
    loss.backward()
    opt.step()
print(model(x).argmax(dim=1).tolist())  # [0.0, 1.0, 1.0, 0.0]
```

Devices, the full list of what is covered, and the differences from PyTorch
are in [ferrotensor-py/README.md](ferrotensor-py/README.md).

## Feature matrix

"Stable" means implemented, covered by tests, and used by the examples; the
API can still change before 1.0. "Experimental" means it runs but is less
tested, incomplete, or only checked on one machine.

Arithmetic and trainable parameters are f32; the CLI stores frozen LoRA base
weights as f16 by default to save memory (`--f32-weights` keeps them f32).

| Area | Status | Notes |
|------|--------|-------|
| `Tensor` on GPU (wgpu) and CPU | **Stable** | `f32`; broadcasting element-wise ops, reductions, batched matmul, softmax, permute, slice/cat, gathers. Whole-tensor reductions and `argmax`/`argmin` run fully on the GPU |
| Autograd | **Stable** | Reverse mode; op gradients are checked against finite differences on the CPU, and GPU gradients against the CPU. The LoRA training path is also checked against PyTorch autograd (`ferrotensor-trainer/tests/gradient_parity.rs`) |
| `nn` layers | **Stable** | `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`, causal `MultiHeadAttention` with a KV cache, activations, `Sequential` |
| Optimizers and LR schedules | **Stable** | `SGD` (momentum, Nesterov), `AdamW`, gradient clipping, constant/step/cosine/warmup schedules |
| Safetensors save/load, state dicts | **Stable** | `ferrotensor::serialize` |
| `DataLoader` | **Stable** | Batching, seeded shuffling, optional prefetching on a background thread (`epoch_prefetched`) |
| Reproducible randomness | **Stable** | `manual_seed` (Rust and Python) seeds random tensors, layer initialisation and dropout |
| LoRA fine-tuning of Llama-style models (`ferrotensor-cli`) | **Experimental** | Measured with SmolLM2-135M, 360M and 1.7B on an NVIDIA A10G (24 GB), Qwen2.5-0.5B-Instruct on the A10G (one 30-step run), and SmolLM2-135M on an Apple M2 (8 GB) with a 0.4 build; see the [LoRA walkthrough](docs/examples/lora-sft.md). Larger models are untested |
| Llama / LFM2-style blocks (`ferrotensor-graph`) | **Experimental** | Attention with RoPE, SwiGLU MLP, RMSNorm, KV cache. Qwen2 checkpoints (biased query, key and value projections, tied embeddings) load: a tiny random `Qwen2ForCausalLM` gives the logits and LoRA gradients of Hugging Face transformers in CI; the real Qwen2.5-0.5B-Instruct checkpoint loads on an A10G (held-out loss 1.3359, and greedy `generate` answers "The capital of France is Paris."; one run, [results](benchmarks/RESULTS.md#real-hardware-run-16-november-2026)). Llama 3 RoPE scaling (`rope_type: "llama3"`) is supported: on an NVIDIA A10G (24 GB), Llama-3.2-1B (the `unsloth/Llama-3.2-1B` mirror) gives f32 logits within 4.4e-5 (largest absolute difference over 8 prompts) of transformers 5.23.0 in float32, and a 250-step `finetune --no-chat-template` (batch 1 x 8, sequence length 256, rank 8) took the held-out loss from 1.8367 to 1.3300, against 1.3221 for the PyTorch + PEFT twin (one run each). Llama 3 tokenizers get the Llama 3 chat template (without the date lines that the 3.1 and 3.2 templates add to the system header). Qwen3-style per-head q/k norms are implemented and checked on a small synthetic model against a CPU reference; real Qwen3 checkpoints are not measured yet. Granite checkpoints (`model_type: "granite"`) load with their embedding, residual, attention and logits scaling multipliers; a tiny random `GraniteForCausalLM` parity test is in `ferrotensor-trainer/tests/family_parity.rs`, and no real Granite checkpoint is measured yet |
| Flash attention kernels (`ferrotensor-backend`) | **Experimental** | Forward v2 and a backward kernel; see the `flash_attention_*` cases in `ferrotensor-autograd/tests/grad_check.rs` |
| Checkpoint/resume (`ferrotensor-trainer`) | **Experimental** | Saved on a second thread while training goes on; SIGTERM and SIGUSR1 save and exit with 0; `--resume` continues bit for bit with the same data and flags on the same machine, tested on a software GPU ([details](ferrotensor-cli/README.md#stopping-a-run-and-resuming-it)) |
| Loss scaler (`GradScaler` in `ferrotensor-trainer`) | **Experimental** | `Trainer` and `ClassifierTrainer`, and with them every training command, start with one where the cooperative-matrix kernels run; `with_grad_scaler` replaces it, and `pretrain --precision f16-mixed` always has one. Gradients are stored in f32, but these kernels round them to f16, where small ones vanish; the scale lifts them over that. It also skips a step whose gradients overflow |
| Mixed-precision training (`pretrain --precision f16-mixed`) | **Experimental** | f32 master weights and optimizer state, an f16 copy of each linear weight for the matmuls, f32 sums, dynamic loss scale; activations and gradients stay f32 ([details](ferrotensor-cli/README.md#mixed-precision---precision-f16-mixed)). No run has measured speed, memory or loss against f32. Frozen LoRA base weights are stored in f16 by default (4-bit with `--q4-weights`, experimental, [changes the results](ferrotensor-cli/README.md#frozen-base-weights-f16-f32-or-4-bit-experimental)); f16 activations and gradients are Planned |
| Terminal monitor, Hugging Face cache helpers | **Experimental** | `ferrotensor-monitor`, `ferrotensor-hub` |
| `f16` / `bf16` tensors in the `ferrotensor` API | Planned | |
| Convolutions, sort/top-k, cumsum in the `ferrotensor` API | Planned | |
| Batched GPU dispatch in the `ferrotensor` API | **Stable** | Ops submit together at each read back; `char_transformer` trains faster on the GPU than the CPU, but chains of tiny ops are still faster on the CPU ([numbers](benchmarks/RESULTS.md#ferrotensor-tensor-api-cpu-and-gpu-devices)) |
| Python bindings (`ferrotensor-py`) | **Experimental** | Tensors, autograd, `nn`, `optim`, safetensors; wheels for macOS arm64 and Linux x86_64 on PyPI |
| GPU report and kernel self-check (`ferrotensor info`) | **Experimental** | Lists adapters and checks matmul, softmax and RMSNorm against the CPU; passes on an Apple M2 (Metal), an NVIDIA A10G and a Tesla T4 (Vulkan; the T4 at the commit in [benchmarks/RESULTS.md](benchmarks/RESULTS.md#nvidia-gpus-through-vulkan)), and software Vulkan in CI; also passes in CI through Metal on a virtualised Apple GPU and through DX12 on the software adapter WARP. One AMD integrated GPU (Radeon 880M, Vulkan RADV) passed `info --check` on 0.7.4 (3 of 3 checks); other AMD GPUs, Intel GPUs, and DX12 on real hardware are untested ([help test it](docs/testing-on-your-gpu.md)) |
| Op fusion in the `ferrotensor` API | **Experimental** | On by default: chains of same-size element-wise ops run as one dispatch, bit-identical to unfused in the GPU tests; `FERROTENSOR_FUSION=0` turns it off ([design](docs/design/op-fusion.md)). Large and repeated chains get a compiled kernel of their own, compared with unfused results on software Vulkan only so far |
| Multi-GPU / distributed training | Planned | `ferrotensor-cli` has a file-based gradient sync flag (`--world-size`) that is a prototype |

## Architecture

```mermaid
flowchart TD
    cli[ferrotensor-cli] --> trainer[ferrotensor-trainer]
    cli --> monitor[ferrotensor-monitor]
    cli --> hub[ferrotensor-hub]
    monitor --> trainer
    trainer --> graphc[ferrotensor-graph]
    trainer --> autograd[ferrotensor-autograd]
    trainer --> loader[ferrotensor-loader]
    graphc --> autograd
    graphc --> loader
    autograd --> backend[ferrotensor-backend]
    loader --> backend
    graphc --> backend
    backend --> wgpu[wgpu: Metal / Vulkan / DX12]

    ferrotensor["ferrotensor (Tensor, autograd, nn, optim)"] --> kernels["own WGSL kernels + CPU reference"]
    kernels --> wgpu
```

The workspace has two layers. The **`ferrotensor`** crate is the PyTorch-style tensor
API (it carries its own small set of generic kernels and a CPU device). The
**LLM stack** (`ferrotensor-backend` through `ferrotensor-cli`) has purpose-built kernels
for Llama-style models and the LoRA fine-tuning CLI. Details, including how a
tensor op reaches a WGSL kernel, are in [docs/architecture.md](docs/architecture.md).

| Crate | What it is |
|-------|------------|
| [`ferrotensor`](ferrotensor) | Tensor, autograd, `nn`, `optim`, `serialize`, `data` |
| [`ferrotensor-backend`](ferrotensor-backend) | wgpu context, WGSL kernels (matmul, RoPE, RMSNorm, flash attention, AdamW, ...), buffer pool |
| [`ferrotensor-autograd`](ferrotensor-autograd) | Gradient tape for the backend tensors |
| [`ferrotensor-graph`](ferrotensor-graph) | Transformer building blocks and the Llama/LFM2-style model builder |
| [`ferrotensor-loader`](ferrotensor-loader) | Safetensors (single and sharded) and tokenizer loading |
| [`ferrotensor-trainer`](ferrotensor-trainer) | Training loops, LoRA, checkpoints, PEFT export, adapter merging, GGUF export, from-scratch initialisation, an optional `GradScaler` |
| [`ferrotensor-cli`](ferrotensor-cli) | The `ferrotensor` command: `info`, `plan`, `finetune`, `train`, `eval`, `generate` (alias `infer`), `chat`, `export-adapter`, `merge`, `export-gguf`, `pack`, `q4-report`, `pretrain`, `classify-train`, `classify-predict`, `monitor`, `demo`, `benchmark` |
| [`ferrotensor-monitor`](ferrotensor-monitor) | Terminal dashboard |
| [`ferrotensor-hub`](ferrotensor-hub) | Finds a model in the local Hugging Face cache and reads its `config.json`; downloads nothing |
| [`ferrotensor-py`](ferrotensor-py) | Python bindings for the `ferrotensor` crate (not published to crates.io) |
| [`benchmarks`](benchmarks) | GPU kernel and tensor-API benchmarks |

## Fine-tuning a model

`ferrotensor-cli` fine-tunes small Llama-style models with LoRA (response-only loss
and a chat template for SFT) and can run short pretraining on `.txt` or packed
`.bin` token files:

```bash
# raw rows (prompt/response, instruction/input/output, messages or text) to a
# training file and a held-out file, with invalid rows and duplicates left out
cargo run -p ferrotensor-cli --release -- data ./raw/rows.json --out ./data

ferrotensor finetune --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --data rows.csv --hold-out 200 --out outputs/run

# then talk to the result, one message per line
ferrotensor chat --model outputs/run/merged
```

`rows.csv` has the columns `prompt` and `response` (and `system`, if you want
one), or `instruction`, `input` and `output`; JSONL and JSON files with the same
names work too. `--hold-out 200` keeps 200 of the rows out of the training and
measures the loss on them before and after. The command says what it is doing
and stops with a plain message before anything expensive when something is
wrong. It leaves three things in `outputs/run`: the adapter, the merged model in
`merged/`, and its model card, `merged/README.md`, with the base model and its
licence, the settings, the data file and the losses. The merged model takes as
much room as the base (269 MB for this one, 988 MB for Qwen2.5-0.5B), and the
download the same again; `--no-merge` leaves it out.

A model that is not in the Hugging Face cache is downloaded with Hugging Face's
own `hf` program. It comes from pipx, which is `sudo apt-get install -y pipx` on
Ubuntu and `brew install pipx` on a Mac. After these two lines open a new
terminal, so that `hf` is found:

```bash
pipx install "huggingface_hub[cli]"
pipx ensurepath
```

Only `finetune` downloads. The other commands take a model directory, or an id
that is in the cache already (`HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME` or
`~/.cache/huggingface/hub`, as `hf` uses).

`chat` uses the model's shipped Jinja chat template (`chat_template.jinja` or
`tokenizer_config.json`) when present, and otherwise needs a built-in template
it knows: ChatML (SmolLM2 has it), Llama 3, Mistral v0.3, or `<|user|>` and
`<|assistant|>` markers that are tokens (in the published TinyLlama tokenizer
they are not); `generate --raw` works with any model.

`finetune` picks the batch size, sequence length, gradient accumulation and
block checkpointing that fit this machine's GPU memory, and prints that plan
before it trains. `train` sets nothing for you; use it to choose every setting
by hand.

For scripts and coding agents, `plan`, `finetune`, `train`, `pretrain`, `merge`,
`export-gguf`, `pack`, `eval`, `generate`, `q4-report` and `info` take `--json` and print one JSON object (`chat` prints
one per reply), and exit codes are the same across commands;
[AGENTS.md](AGENTS.md) lists both.

`--help` lists every flag. A step-by-step walkthrough with real output is in
[docs/examples/lora-sft.md](docs/examples/lora-sft.md).
This path is experimental. On 16 November 2026 one A10G (24 GB) ran `plan`,
`finetune`, `chat`, `merge`, `export-gguf` and byte-level `pretrain` once each
at commit `8b814c1`. SmolLM2-1.7B went from held-out loss 2.6474 to 1.0612 in
250 steps with the planner's 4 × 2 batch
([all numbers](benchmarks/RESULTS.md#real-hardware-run-16-november-2026)).
That is one GPU and one run.

`pretrain` trains a small model from random weights on a text file, with a
byte-level tokenizer or (`--tokenizer bpe --vocab-size N`) a BPE tokenizer
learned from the same file, for learning and experiments (f32, tied
embeddings, defaults not tuned), and leaves a model directory that
`generate` loads
([CLI docs](ferrotensor-cli/README.md#train-from-scratch-pretrain)):

```bash
cargo run -p ferrotensor-cli --release -- pretrain --data corpus.txt --out ./outputs/tiny
cargo run -p ferrotensor-cli --release -- generate \
  --model ./outputs/tiny --raw --prompt "Once upon a time"
```

## How it compares with candle, burn and tch-rs

Each fits a different need. How they compare as of this writing:

| | Ferrotensor | [candle](https://github.com/huggingface/candle) | [burn](https://github.com/tracel-ai/burn) | [tch-rs](https://github.com/LaurentMazare/tch-rs) |
|---|---|---|---|---|
| What it is | Rust framework for training and fine-tuning on wgpu, with its own kernels | Minimalist Rust ML framework from Hugging Face | Full Rust deep-learning framework with swappable backends | Rust bindings to libtorch (PyTorch's C++ library) |
| GPU story | wgpu: Metal, Vulkan, DX12 | NVIDIA and Apple GPUs, plus CPU | wgpu, NVIDIA, Metal, CPU and others through backends | Whatever libtorch supports, mainly NVIDIA |
| Maturity | pre-1.0 (0.7.6) | Widely used, many reference model implementations | Widely used, training-focused, large API | Mature, full PyTorch op coverage |
| Model zoo / ecosystem | Llama-style families: SmolLM2, TinyLlama, Qwen2 | Large | Growing | The whole PyTorch ecosystem via TorchScript/weights |

Choose candle for inference of popular models, burn for a mature all-Rust
training framework, tch-rs when you need exact PyTorch semantics.
Choose Ferrotensor to fine-tune or train on a Mac, an NVIDIA card or another
wgpu GPU with one Rust toolchain, and to read and change every layer down to
the kernel. It does not yet match their op coverage or model support, and it
has not been benchmarked against them. Kernel-level numbers for Ferrotensor alone are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md).

## Roadmap

### Done

- Rebuilt tensor core with a CPU device, checked autograd, differentiable `nn` layers, LR schedules, safetensors state dicts
- Reliable end-to-end LoRA SFT run, documented ([walkthrough](docs/examples/lora-sft.md))
- Published kernel benchmarks ([benchmarks/RESULTS.md](benchmarks/RESULTS.md))
- Batched GPU dispatch for many small ops ([before/after numbers](benchmarks/RESULTS.md#ferrotensor-tensor-api-cpu-and-gpu-devices))
- Python bindings (`ferrotensor-py`)
- Python wheels on PyPI
- Fuse element-wise op chains into one kernel (on by default; `FERROTENSOR_FUSION=0` turns it off)
- Tested on NVIDIA GPUs through Vulkan, and the GPU suites run in CI on software Vulkan, on Metal (a virtualised Apple GPU) and on DX12 (WARP, without the CLI end-to-end tests) ([results](benchmarks/RESULTS.md))
- LoRA measured up to SmolLM2-1.7B, with the backward passes and the loss on the GPU ([walkthrough](docs/examples/lora-sft.md#on-an-nvidia-gpu-three-model-sizes))
- Lower host memory when loading models (SmolLM2-1.7B LoRA peak host memory 5,087 MiB before, 1,575 MiB after)
- Batched LoRA training and f16 base weights ([measured](docs/examples/lora-sft.md#batching-f16-base-weights-and-lower-host-memory-06))
- Gradient parity with PyTorch autograd in CI, PEFT adapter export
- Lower GPU memory for LoRA: gradients released early, freed buffers reused, `--checkpoint-blocks`
- More model families: GPT-2 (LayerNorm, learned positions), OPT (LayerNorm, learned positions with offset 2, ReLU) and Llama 3 RoPE scaling load, with parity tests against tiny checkpoints from Hugging Face `transformers` (`ferrotensor-trainer/tests/family_parity.rs`), and Qwen3 attention (a norm on each query and key head) is in the model builder, checked on a synthetic model against a CPU reference (real checkpoints are not measured)
- Qwen4-35B-A3B on a machine with less memory than the model: `ferrotensor pack` writes a 4-bit FerroPack file ([ready to download](https://huggingface.co/puranikyashaswinsharma/qwen4-35b-a3b-ferrotensor-q4), 32.3 GB), and `generate --raw`, `chat` and `serve` run it from a small pool of experts on the GPU ([guide](docs/qwen4.md)); `chat --fast` replies 3 to 5 times as fast on an 8 GB Mac and less exactly ([measured](docs/qwen4.md#fast-mode))
- `ferrotensor serve`, a local OpenAI-style chat completions server, and `ferrotensor pack`, a model (with an adapter, if given) as one FerroPack file that `plan`, `finetune`, `train`, `eval`, `generate`, `chat` and `serve` take as `--model` ([CLI README](ferrotensor-cli/README.md))
- 8-bit frozen base weights (`--q8-weights`, measured in [benchmarks/RESULTS.md](benchmarks/RESULTS.md)) and an experimental 4-bit option (`--q4-weights`, which still fails its quality gate)
- Parallel-reduction row kernels: softmax, RMSNorm and LayerNorm reduce each row in one 256-thread workgroup ([timings](benchmarks/RESULTS.md))

### Next

- The GPU test suite every night on real GPUs through Vulkan (NVIDIA T4, A10G, L4 and T4G on Arm64, and AMD Radeon Pro V520) and on pull requests that change kernels, with results kept per commit
- DX12 on real GPUs (NVIDIA T4 and AMD Radeon Pro V520)
- The cause of the `Buffer is not mapped` failure in the full DX12 run on WARP
- Op fusion measured on each of these GPUs as it is now, on by default with a compiled kernel per chain shape (the A10G and T4 figures are from before both)
- Release benchmarks on four GPU types (A10G, L4, L40S and V520), against PyTorch + PEFT on the NVIDIA GPUs, with a matched memory comparison
- More model families: Llama, Mistral, Qwen2, Qwen3, Granite, SmolLM3, BLOOM, GPT-2, GPT-Neo, GPT-NeoX, OPT, StarCoder2 and Qwen4 load today (released LFM2 checkpoints are rejected because per-head q/k layernorm and conv B/C gating are not wired up yet)
- LoRA measured on models larger than 1.7B on a 48 GB GPU
- `f16`/`bf16` tensors in the `ferrotensor` API and f16/bf16 training, convolutions, sort/top-k
- Linux arm64 wheels and CLI, tested on Arm64 with an NVIDIA GPU
- Multi-GPU data-parallel LoRA on one machine, replacing the `--world-size` prototype
- Unify the `ferrotensor` tensor API with the LLM stack
- A tested guide to LoRA fine-tuning on cloud GPU instances
- Results from Intel GPUs ([reports welcome](docs/testing-on-your-gpu.md))

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup,
tests and the PR process; [the issue tracker](https://github.com/puranikyashaswin/ferrotensor/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
lists concrete starting points; [docs/writing-a-kernel.md](docs/writing-a-kernel.md)
walks through adding a GPU op.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution
intentionally submitted for inclusion in the work by you, as defined in the
Apache-2.0 license, shall be dual licensed as above, without any additional
terms or conditions.

## Acknowledgments

[wgpu](https://github.com/gfx-rs/wgpu) for the cross-platform GPU layer,
[safetensors](https://github.com/huggingface/safetensors) for the weight
format, and [FlashAttention](https://arxiv.org/abs/2205.14135) for the
attention algorithm.
