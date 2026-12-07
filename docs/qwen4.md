# Running Qwen4-35B-A3B

Qwen4-35B-A3B is a mixture-of-experts language model with 35 billion
parameters. For each token the router picks 8 of the 256 experts of a layer,
so a token touches only a small part of the weights. Ferrotensor packs the
model at 4 bits, keeps a small pool of experts per layer on the GPU and reads
the other experts from disk when a token needs them. That is why the model
runs on machines whose GPU memory is far below the size of the model: the
measured peak GPU memory of the run below is 2.5 to 2.7 GB.

This page covers Linux, Windows and macOS. Every number comes from a run in
the [Tested](#tested) table, with the machine named.

## Requirements

- A GPU that wgpu reaches through Vulkan, Metal or DX12, with f16 support.
  `ferrotensor info --check` must select that GPU and pass its checks (see
  [Build and check](#build-and-check)). A CPU adapter such as llvmpipe or
  `Microsoft Basic Render Driver` does not count.
- RAM: the runs below used 8 GB (Apple M2, shared with the GPU) and 16 GB
  (a machine with a 24 GB GPU).
- Free disk: the original checkpoint is 106 GB (55 files) and the pack is
  32,305,540,729 bytes (30.1 GiB). Both exist while you pack, so plan for
  about 140 GB, and delete the original afterwards if you like. The pack
  needs only its own 30.1 GiB to run.
- A fast internal SSD. On every token the runtime reads the experts that are
  not in the pool. In the first Linux run below, about 1.0 s of the 1.16 s
  of a token was waiting for these reads.
- Rust 1.88 or newer, and a C toolchain for your system.

## Get the weights

Download the original public checkpoint and pack it. Nothing needs a login.
The command below uses the revision that the runs in this page used.

```bash
pip install -U huggingface_hub
hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d --local-dir ./Qwen4-35B-A3B
ferrotensor pack --model ./Qwen4-35B-A3B --out qwen4-35b-a3b-q4.ft.gguf --json
```

`pack` reads the checkpoint by memory map and writes the 4-bit file in
chunks, so its memory use is that of the biggest layer of fused experts plus
64 MiB. It needs no GPU. `--out` must not exist. `--json` prints the layout
(on the Linux run: 1,053 tensors, 333 left out, 40 layers of 256 experts).
The pack stores its own `tokenizer.json`.

`pack` also takes `--hot-map FILE`, a JSON file of the form
`{"layers": [[expert ids, hottest first], ...]}` that orders the experts of
each layer in the file. It is optional. The first Linux run in the table below
used one; the second did not and gave the same text. This page does not claim
an effect of it on speed.

## Build and check

From a checkout of this repository:

```bash
cargo build --release -p ferrotensor-cli
./target/release/ferrotensor info --check --json
```

The binary is `target/release/ferrotensor` (`ferrotensor.exe` on Windows).
The examples below call it `ferrotensor`.

In the output of `info`, the GPU you want to use must have `"selected": true`
and every entry of `checks` must have `"passed": true`. If the wrong adapter
is selected, restrict the backend with `WGPU_BACKEND` (`vulkan`, `metal`,
`dx12` or `gl`) and run the check again.

## First test

Close programs that use the GPU or a lot of memory, then run:

```bash
ferrotensor generate --raw \
  --model qwen4-35b-a3b-q4.ft.gguf \
  --prompt "The capital of France is" --max-new-tokens 32 --temperature 0 \
  --hyper-q4 --no-q8-sidecar --expert-slots 8 \
  --read-ahead predict --read-threads 2 --json
```

The `text` in the JSON should continue the sentence with Paris. The first run
loads the model and is the slowest. `tokens_per_second` is the decode speed
and `prefill_seconds` the time to read the prompt.

What the flags do:

- `--hyper-q4` holds the low-rank matrices of the hyper-connections as 4 bits.
  It saves about 490 MiB of GPU memory and moves the logits slightly.
- `--no-q8-sidecar` runs the pack as it is. A pack made by the commands above
  has no `.q8` file next to it, so the flag changes nothing there; the runs
  below used it.
- `--expert-slots N` keeps N experts per layer on the GPU. More slots mean
  fewer reads from disk and more GPU memory.
- `--read-ahead predict --read-threads 2` reads the experts that the next
  layer will probably need while the current layer computes. The router still
  decides, so the output does not change.

## Chat

```bash
ferrotensor chat \
  --model qwen4-35b-a3b-q4.ft.gguf \
  --hyper-q4 --no-q8-sidecar --expert-slots 8 \
  --read-ahead predict --read-threads 2 \
  --temperature 0.7 --top-p 0.8 --top-k 20 --max-new-tokens 512
```

Type a message and press Enter. `/reset` clears the conversation and `/exit`
ends it. The conversation can hold up to 8,192 tokens by default (`--context`).

## Settings for small GPUs

`--expert-slots` sets the size of the pool. Start from this table and change
one value at a time.

| GPU memory | `--expert-slots` | Basis |
|---|---|---|
| 4 GB | 4 | A starting point. Not measured on a 4 GB card. |
| 6 GB | 8 | 8 slots peaked at 2.5 to 2.7 GB of GPU memory on a 24 GB card. Not yet measured on a 6 GB card. |
| 8 GB and more | 8 | Measured, as above. |
| Apple M2, 8 GB (shared with the system) | 8 or 32 | 8 slots: footprint 2.2 to 2.4 GB. 32 slots with `--hyper-q4`: about 4.1 GB and the fastest setting measured on that machine. 40 slots ran into critical memory pressure. |

- `--expert-slots auto` (the default) starts from the free memory and grows
  or shrinks the pool as the machine allows. It works where the program can
  read the memory of the machine (macOS and Linux). On Windows it cannot, and
  the run exits with code 2 until you give a number. On a card with its own
  memory that `nvidia-smi` cannot read, give the size with `--vram-mib MIB`.
- With a fixed `--expert-slots`, `--vram-mib` had no visible effect in the
  one test of it (8 slots on a 24 GB card with `--vram-mib 6000`: same text,
  same slots).
- If a run ends with exit code 101, a panic, "device lost" or an out-of-memory
  message, lower `--expert-slots` to 4, then to 2.
- `--prefill-chunk N` (default 16) sets how many prompt tokens go through a
  layer together. `--context TOKENS` sets the longest sequence of the run;
  its KV cache costs 20 KiB per token.

## Linux

- NVIDIA: install the proprietary driver, which includes Vulkan, plus the
  Vulkan loader and `vulkaninfo`. On Arch based systems the packages are
  `vulkan-icd-loader`, `vulkan-tools` and `nvidia-utils`. On Ubuntu they are
  `libvulkan1` and `vulkan-tools`. `vulkaninfo --summary` must list the GPU.
- Build tools: `base-devel` on Arch based systems, `build-essential
  pkg-config git curl` on Ubuntu, then Rust from `rustup`.
- AMD: the Mesa RADV driver provides Vulkan. On one Arch based system the
  program found no Vulkan driver until `VK_DRIVER_FILES` named the ICD file
  of the card (`/usr/share/vulkan/icd.d/radeon_icd.json`; the file name
  differs between distributions). The Radeon 880M passed the 3 basic checks of
  `info --check` this way. Qwen4 has not been run on an AMD GPU.
- Machines with an integrated and a discrete GPU list both in `info`. Use
  `WGPU_BACKEND=vulkan` and check which one has `"selected": true`.
- Mesa's software adapter (llvmpipe) is also listed on many systems. It is
  never the one to use.

## Windows

Run everything natively in PowerShell. Do not use WSL2 (see the table).

```powershell
winget install --id Git.Git -e
winget install --id Rustlang.Rustup -e
winget install --id Python.Python.3.12 -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Open a new PowerShell window, then:

```powershell
rustup default stable-x86_64-pc-windows-msvc
cargo build --release -p ferrotensor-cli
$env:WGPU_BACKEND = "vulkan"
.\target\release\ferrotensor.exe info --check --json
$env:WGPU_BACKEND = "dx12"
.\target\release\ferrotensor.exe info --check --json
Remove-Item Env:WGPU_BACKEND
```

Use the backend that passes, Vulkan first, and set `WGPU_BACKEND` to it in the
same window before `generate` and `chat`. The NVIDIA Windows driver includes
Vulkan. Always pass a number to `--expert-slots` on Windows. Download the
weights with `python -m pip install -U huggingface_hub`, then the `hf download`
and `ferrotensor.exe pack` commands above. Qwen4 has not been run on Windows
yet.

## macOS

Metal is the backend. Install the Xcode command line tools and Rust, then
build and run as above. The Apple M2 with 8 GB is the smallest machine
measured. Its GPU shares the system memory, so `--expert-slots auto` sizes the
pool from the memory the machine has free and shrinks it when macOS reports
memory pressure. `FERROTENSOR_GPU_CLOCK_HOLD=1` (off by default) keeps the GPU
awake between submissions; the Mac rows below say where it was on.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `info --check` shows a raw wgpu error that names `COMPUTE_SHADER` | Vulkan found no driver, and wgpu fell back to OpenGL, which has no compute. Check `vulkaninfo --summary` and the driver packages (on AMD, `VK_DRIVER_FILES`). |
| The selected adapter is a CPU device (llvmpipe, `Microsoft Basic Render Driver`) or the wrong GPU | The GPU was not reached. Set `WGPU_BACKEND=vulkan` (or `dx12` on Windows) and run the check again. Inside WSL2 this is what happens; use native Windows. |
| Exit code 2 that names `--expert-slots` | Give a number, for example `--expert-slots 8`. `auto` does not run where the memory cannot be read (Windows). |
| Exit code 2 that names `--vram-mib` | The program guessed the GPU memory too low. Give the size with `--vram-mib MIB`. |
| Exit code 101, "device lost" or out of memory | Lower `--expert-slots` to 4, then 2, and close other programs that use the GPU. |
| A shader or pipeline error on Vulkan (Windows) | Set `WGPU_BACKEND=dx12` and run the check and the test again. If both fail, report it with the output of `info --check --json`. |
| Build error about `link.exe` or MSVC (Windows) | The C++ build tools are missing. Run the Build Tools line again, open a new window and build again. |
| Other build errors | Run `rustup update stable` and build again. |
| Slow replies | The first reply is the slowest. If every reply is slow, check that no other program uses the GPU (`nvidia-smi`) and that the pack is on the internal SSD. |
| `hf download` warns about a missing token | Harmless for this public repository. |
| `generate` or `chat` prints warnings that a token "was expected to have ID" a number "but was given ID 'None'" | Printed while the tokenizer stored in the pack loads. In the second Linux run below the text was the same as in the first, which used a separate tokenizer file. |
| A warning that `huggingface_hub` has no `cli` extra | Harmless. The `hf` command still works. |
| `generate` says it cannot find `tokenizer.json` | A pack made by an older version keeps it in a folder named like the pack plus `.tokenizer`, for example `qwen4-35b-a3b-q4.ft.gguf.tokenizer/`. Pack again with this version. |

## Tested

| Machine | OS | GPU | What was run | Result |
|---|---|---|---|---|
| AWS g6.xlarge: 4 vCPU, 16 GB RAM, checkpoint and pack on local NVMe | Ubuntu 24.04, NVIDIA driver 595.112.07, Rust 1.100.1 | NVIDIA L4 (24 GB), Vulkan | The steps of this page, commit 8668a6b, no token. Pack made with a hot map. | Build 117 s, passed. `info --check`: 8 of 8 passed. `hf download` of 106 GB in 567 s. `pack` in 310 s, 32,305,540,729 bytes. `generate`, 32 tokens, 8 slots, answered "Paris": 0.85 tok/s on the first run (prefill 5.09 s) and 0.95 tok/s with `--vram-mib 6000` (prefill 2.87 s). Chat, 2 turns: 1.25 and 1.19 tok/s. Peak GPU memory 2.5 to 2.7 GB (`nvidia-smi`). About 1.0 s of 1.16 s per token was disk wait. |
| AWS g6.xlarge: 4 vCPU, 16 GB RAM, checkpoint and pack on local NVMe (a second box) | Same as above | NVIDIA L4 (24 GB), Vulkan | The commands of this page exactly as written, commit 8668a6b, no token. Pack made without a hot map. No tokenizer file next to the pack. | Build 117 s, passed. `info --check`: 8 of 8 passed. `hf download` in 568 s. `pack` in 296 s, 32,305,540,729 bytes. First test answered "Paris" with the same 32 tokens as the run above: 4.17 tok/s, prefill 5.12 s. Chat, 2 turns, both correct: 9.40 and 7.84 tok/s. Peak GPU memory 2,532 MiB (`nvidia-smi`). |
| Apple M2 Air, 8 GB | macOS, Metal | Apple M2 (8 GB shared) | `generate --raw`, the flags of this page, 8 slots, 32 tokens, earlier commits of this work (d76fa53 to 4b885ae), other programs open, `FERROTENSOR_GPU_CLOCK_HOLD=1` | Decode 4.7 to 6.1 tok/s over runs (one run each, noise about 20%). Peak footprint 2.2 to 2.4 GB. |
| Apple M2 Air, 8 GB | macOS, Metal | Apple M2 (8 GB shared) | `generate --raw --hyper-q4 --no-q8-sidecar --expert-slots 32 --read-ahead predict`, 96 tokens, earlier commit, other programs open | Median 7.0 tok/s without the clock hold and 7.8 tok/s with it (17 pairs of runs). Footprint about 4.1 GB. 40 slots ended in a stop for critical memory pressure. |
| Laptop, 22.6 GiB RAM | Linux (CachyOS), NVIDIA driver 620.85.02, Mesa 26.3.1 | NVIDIA RTX 4050 Laptop (6 GB), Vulkan | `info --check` on 0.7.4 | Passed: 8 of 8 checks. Qwen4 was not run. |
| Same laptop | Same | AMD Radeon 880M (integrated), Vulkan RADV | `info --check` on 0.7.4, with `VK_DRIVER_FILES` set | Passed: 3 of 3 basic checks. Qwen4 was not run. |
| Laptop with an NVIDIA RTX 3050 Laptop GPU | Windows 11 with WSL2 (Arch), driver 621.14 | RTX 3050 Laptop, not reached | `info --check` on 0.7.4 | WSL2 gave wgpu no GPU: the only adapter was the llvmpipe CPU renderer. Qwen4 was not run. |
| Windows machine | Windows 11, native | Any | The steps of this page | Not yet tested. |

The two L4 runs gave the same text, but the second decoded about 5 times
faster. The pack order, the box and the file cache differ between them, and
the cause is not isolated.

The Mac rows come from runs of the earlier local branches this work grew
from, not from the commit of the Linux row.
