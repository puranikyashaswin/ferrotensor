# Running Qwen4-35B-A3B

Qwen4-35B-A3B is a mixture-of-experts language model with 35 billion
parameters. For each token the router picks 8 of the 256 experts of a layer,
so a token touches only a small part of the weights. Ferrotensor packs the
model at 4 bits, keeps a small pool of experts per layer on the GPU and reads
the other experts from disk when a token needs them. That is why the model
runs on machines whose GPU memory is far below the size of the model: on a
24 GB card, the measured peak GPU memory of the run below is 2.5 to 2.7 GB.

This page covers Linux, Windows and macOS. Every number comes from a run, with
the machine named; the runs are in the [Tested](#tested) table. On a machine
with little memory, `chat --fast` replies sooner and less exactly than the exact
model: see [Fast mode](#fast-mode).

## In short

From nothing to a chat on a Mac with Apple silicon. It needs Python for the
download of the model.

```bash
mkdir qwen4-chat && cd qwen4-chat
V=0.7.6; T=ferrotensor-cli-v$V-aarch64-apple-darwin
curl -LO https://github.com/puranikyashaswin/ferrotensor/releases/download/v$V/$T.tar.gz
tar xzf $T.tar.gz && cp $T/ferrotensor .
python3 -m venv hf
./hf/bin/pip install -U huggingface_hub
./hf/bin/hf download puranikyashaswinsharma/qwen4-35b-a3b-ferrotensor-q4 --local-dir qwen4
./ferrotensor chat --model qwen4/qwen4-35b-a3b-q4.ft.gguf --fast
```

On Linux (x86-64, glibc 2.28 or newer) the second line is
`V=0.7.6; T=ferrotensor-cli-v$V-x86_64-unknown-linux-gnu`, and the GPU needs its
Vulkan driver. Ubuntu also needs `sudo apt install python3-venv curl libvulkan1`
first: see [Linux](#linux). Windows has its [own steps](#windows).

The model is a download of 32.3 GB, already packed at 4 bits. You can also
[pack it yourself](#get-the-weights) from the original checkpoint. `--fast`
came with release 0.7.6 and has been measured on an Apple M2 only. On a GPU
with 6 GB or less of its own memory, add `--expert-slots 8` to the last command
(not measured with `--fast`).

The sections below have each step, the exact model without `--fast`, and what
was measured. They call the program `./ferrotensor`. If you
[build it yourself](#build-it-yourself), it is `./target/release/ferrotensor`.

## Requirements

- A GPU that wgpu reaches through Vulkan, Metal or DX12, with f16 support.
  `ferrotensor info --check` must select that GPU and pass its checks (see
  [Check the GPU](#check-the-gpu)). A CPU adapter such as llvmpipe or
  `Microsoft Basic Render Driver` does not count.
- RAM: the runs below used 8 GB (Apple M2, shared with the GPU) and 16 GB
  (a machine with a 24 GB GPU).
- Free disk: 32.3 GB (30.1 GiB) for the packed model. Packing it yourself
  needs about 140 GB until you are done, because the original checkpoint
  (106 GB, 55 files) and the pack exist side by side.
- A fast internal SSD. On every token the runtime reads the experts that are
  not in the pool. In the first Linux run below, about 1.0 s of the 1.16 s
  of a token was waiting for these reads.
- To build the program yourself: Git, Rust 1.88 or newer and a C toolchain for
  your system. The released programs need none of these.

## Check the GPU

```bash
./ferrotensor info --check --json
```

In the output, the GPU you want to use must have `"selected": true`
and every entry of `checks` must have `"passed": true`. If the wrong adapter
is selected, restrict the backend with `WGPU_BACKEND` (`vulkan`, `metal`,
`dx12` or `gl`) and run the check again.

## Build it yourself

For the newest changes, or for a system that has no released program:

```bash
git clone -b develop https://github.com/puranikyashaswin/ferrotensor
cd ferrotensor
cargo build --release -p ferrotensor-cli
./target/release/ferrotensor info --check --json
```

The binary is `target/release/ferrotensor` (`ferrotensor.exe` on Windows).
`develop` is the branch with the newest changes; `main` has the last release.

## Get the weights

There are two ways, and neither needs a login. The short one is to download
the packed model:

```bash
python3 -m venv hf
./hf/bin/pip install -U huggingface_hub
./hf/bin/hf download puranikyashaswinsharma/qwen4-35b-a3b-ferrotensor-q4 --local-dir qwen4
```

The folder then holds the pack and a folder with its tokenizer. Keep both
names, because the program finds the tokenizer by the name of the pack. The
[model page](https://huggingface.co/puranikyashaswinsharma/qwen4-35b-a3b-ferrotensor-q4)
has the checksums. The Mac runs with macOS 27.3 in the [table](#tested) used
this file.

The other way is to pack the original checkpoint yourself. The command uses the
revision that the Linux runs on this page used. On the first of those machines
the download took about 10 minutes and the pack about 5.

```bash
mkdir -p qwen4
./hf/bin/hf download Qwen/Qwen4-35B-A3B --revision 849378c8db0d --local-dir ./Qwen4-35B-A3B
./ferrotensor pack --model ./Qwen4-35B-A3B --out qwen4/qwen4-35b-a3b-q4.ft.gguf --json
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

## First test

Close programs that use the GPU or a lot of memory, then run:

```bash
./ferrotensor generate --raw \
  --model qwen4/qwen4-35b-a3b-q4.ft.gguf \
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
./ferrotensor chat \
  --model qwen4/qwen4-35b-a3b-q4.ft.gguf \
  --hyper-q4 --no-q8-sidecar --expert-slots 8 \
  --read-ahead predict --read-threads 2 \
  --temperature 0.7 --top-p 0.8 --top-k 20 --max-new-tokens 512
```

Type a message and press Enter. `/reset` clears the conversation and `/exit`
ends it. The conversation can hold up to 8,192 tokens by default (`--context`).
A message that no longer fits is refused, and the chat stays open for `/reset`.
With `--json` the chat ends there with exit code 2.
On the two Linux machines of the table a reply ran at 1.2 to 9.4 tok/s.

## Fast mode

With a small pool, most of the time of a token goes into waiting for experts
from the disk. `--fast` reads fewer of them, and reads them while other work
runs, so that most of that wait goes away:

```bash
./ferrotensor chat --model qwen4/qwen4-35b-a3b-q4.ft.gguf --fast
```

This is the whole command. `--fast` sets the pool, the reads and the chunks of
the prompt itself, and a reply of `chat` may take half of `--context`. It needs
about 4.9 GB of memory, does not check that so much is free, and keeps its pool
at one size. With less GPU memory than that, add
`--expert-slots 8`, the smallest pool that the model takes; that was not
measured with `--fast`. `generate --raw` takes it too; `serve` runs the exact
model only.

What happens in a reply:

- A layer runs the experts that it wants and that are in memory. A missing
  expert that matters enough is read while the next layer runs, and its output
  is added one layer late. When the read takes longer than that work, the reply
  waits for it. A layer reads at most 8 missing experts. The others are left
  out. In a pass of one token, an expert matters enough with at least 12% of
  the routing weight of its layer. In a pass of several tokens the squares of
  its shares are added up over the tokens, those of later tokens count less,
  and the sum must reach the square of 12%. Adding an expert late is the
  expert deferral of
  [KTransformers](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf);
  here the late experts come from the disk.
- A pass of the model takes up to 4 tokens: the last one and guesses of the
  next ones. The guesses are copied from the conversation when it repeats
  itself, or made by the draft head of Qwen4 (`mtp.*`, which `pack` keeps).
  The model checks each guess and picks every token itself. Which missing
  experts are read is decided over all tokens of the pass, so the guesses can
  still change a reply a little.
- On a Mac the GPU does not lower its clock between two passes, and with macOS
  15 or newer the weights stay in memory while a reply is written.

The prompt runs with all its experts. The same conversation gives the same
replies in every run, as long as the temperature is 0 (the default here).

**Speed** on an Apple M2 Air with 8 GB, on mains power with other programs
open: one chat of three questions with replies of up to 300 tokens, run twice
in each mode. Both modes kept 32 experts per layer in memory.

| Question | `--fast` | Exact model |
|---|---|---|
| A Python function that merges two sorted lists | 25.6 and 14.1 tok/s | 5.6 and 5.8 tok/s |
| Why the sky is blue | 19.8 and 11.7 tok/s | 3.1 and 3.7 tok/s |
| The average speed of a train | 22.3 and 16.8 tok/s | 6.6 and 5.3 tok/s |

A reply of 1,024 tokens (merge sort in assembly) ran at 24.4 and 23.0 tok/s.
With `--fast` it took 2.0 to 6.1 s to read a question. Two runs of the same
question differ by up to a factor of 1.8. The heat of the machine and the
memory that other programs use both change the speed, and the runs do not
separate the two. Close large programs first.

**The reply is not that of the exact model.** To see how far it is off, eight
replies of the exact model were fed to the fast mode, and at each token its own
choice was compared:

| Reply of the exact model | Tokens | Same next token |
|---|---|---|
| Two of code | 600 | 95% |
| Two of maths | 363 | 98% |
| Two explanations | 489 | 85% |
| A short text | 157 | 83% |
| A table | 241 | 88% |
| Together | 1,850 | 91% |

A different token is not always a worse one, but the reply goes its own way
after it. Tool calls and long conversations were not measured. When an answer
matters, leave `--fast` out and run the exact model.

| Setting | What it does |
|---|---|
| `--fast-floor SHARE` | The least share of the routing weight for which a missing expert is read in a pass of one token, 0.12 by default. Lower is closer to the exact model and slower. At 0.14 some replies had misspelled words. |
| `--expert-slots N` | Experts per layer in memory, 32 with `--fast`. Each further one takes 71 MB. On a machine with more free memory a larger number means fewer missing experts; this has only been measured on 8 GB. |
| `--temperature T` | 0 with `--fast`. The numbers on this page are for 0; other values were not measured. |
| `MallocLargeCache=0` in front of the command (macOS) | Took 0.2 to 0.4 GB less memory in one run: a peak of 4.47 GB against 4.71 and 4.83 GB. The long reply ran at 22.9 tok/s with it, against 24.4 and 23.0 without. |

## Many clients: `serve`

```bash
./ferrotensor serve --model qwen4/qwen4-35b-a3b-q4.ft.gguf
```

On a card with its own memory that holds all experts, this answers many clients at once.
The weights take about 20.7 GB, and the cache at least 0.34 GB: 66 MB for each state of a
conversation, of which a running one has two and keeps up to three, and 21 KiB a token.
`--cache-gb` sets the size of the cache, and `--context` (default 8192) the longest
conversation. Where the program cannot read the memory of the card, `--vram-mib` gives it.

With less memory the server answers one request at a time from a pool of experts, as `chat`
does. It also does so with a flag of that pool, such as `--expert-slots N` or
`--prompt-cache DIR`, and on a GPU that shares the memory of the machine, for instance on a
Mac: there the pool gives memory back when other programs need it. `--cache-gb` asks for
many clients on such a machine. That was not tried on a Mac yet. A line at the start says
which way was taken and why.

Both ways run the exact model. But with several clients the same question at temperature 0
can get another text than alone. In each layer a token takes the 8 experts that the router
likes best. Where the 8th and the 9th are almost tied, the rounding decides, and it depends
on how many tokens run in the step. The reply can then go another way. On an H100, eight
questions were asked one by one and then all at once, with 256 tokens for each reply. The
three of 30 tokens got the same text, and so did one of the three of 300 tokens. The two
others and both of 3,168 tokens went another way after 10 to 65 tokens. The long questions
were pages made of sentences from a novel, and what happens in them. What the other clients
write has no influence: with other words in their conversations every router value stayed
the same.

## Settings for small GPUs

`--expert-slots` sets the size of the pool. Start from this table and change
one value at a time.

| GPU memory | `--expert-slots` | Basis |
|---|---|---|
| 4 GB | 8 | The smallest pool that the model takes. Not measured on a 4 GB card. |
| 6 GB | 8 | 8 slots peaked at 2.5 to 2.7 GB of GPU memory on a 24 GB card. Not yet measured on a 6 GB card. |
| 8 GB and more | 8 | Measured on a 24 GB card only, as above. |
| Apple M2, 8 GB (shared with the system) | 8 or 32 | 8 slots: footprint 2.2 to 2.4 GB. 32 slots with `--hyper-q4`: about 4.1 GB and the fastest setting measured on that machine. 40 slots ran into critical memory pressure. |
| Mac with 16 GB or more | the default | Not measured. |

- `--expert-slots auto` (the default without `--fast`) starts from the free
  memory and grows or shrinks the pool as the machine allows. It works where
  the program can read the memory of the machine (macOS and Linux). On Windows
  it cannot, and the run exits with code 2 until you give a number. On a card
  with its own memory that `nvidia-smi` cannot read, give the size with
  `--vram-mib MIB`.
- With a fixed `--expert-slots`, `--vram-mib` had no visible effect in the
  one test of it (8 slots on a 24 GB card with `--vram-mib 6000`: same text,
  same slots).
- If a run ends with exit code 101, a panic, "device lost" or an out-of-memory
  message, lower `--expert-slots`, down to 8, and then `--context`.
- `--prefill-chunk N` (default 16) sets how many prompt tokens go through a
  layer together. `--context TOKENS` sets the longest sequence of the run;
  its KV cache costs 20 KiB per token.

## Linux

- NVIDIA: install the proprietary driver, which includes Vulkan, plus the
  Vulkan loader and `vulkaninfo`. On Arch based systems the packages are
  `vulkan-icd-loader`, `vulkan-tools` and `nvidia-utils`. On Ubuntu they are
  `libvulkan1` and `vulkan-tools`. `vulkaninfo --summary` must list the GPU.
- For the download of the model, Ubuntu needs `python3-venv` and `curl`.
- To build the program yourself: `base-devel` on Arch based systems,
  `build-essential pkg-config git curl` on Ubuntu, then Rust from `rustup`.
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
mkdir qwen4-chat; cd qwen4-chat
$V = "0.7.6"; $T = "ferrotensor-cli-v$V-x86_64-pc-windows-msvc"
curl.exe -LO "https://github.com/puranikyashaswin/ferrotensor/releases/download/v$V/$T.zip"
Expand-Archive "$T.zip" .
Copy-Item "$T\ferrotensor.exe" .
$env:WGPU_BACKEND = "vulkan"
.\ferrotensor.exe info --check --json
$env:WGPU_BACKEND = "dx12"
.\ferrotensor.exe info --check --json
```

Use the backend that passes, Vulkan first; the NVIDIA Windows driver includes
Vulkan. The download of the model needs Python (`winget install --id
Python.Python.3.12 -e`, then a new window in the same folder):

```powershell
$env:WGPU_BACKEND = "vulkan"  # or "dx12"
python -m venv hf
.\hf\Scripts\pip install -U huggingface_hub
.\hf\Scripts\hf download puranikyashaswinsharma/qwen4-35b-a3b-ferrotensor-q4 --local-dir qwen4
.\ferrotensor.exe chat --model qwen4\qwen4-35b-a3b-q4.ft.gguf --fast
```

Without `--fast`, always pass a number to `--expert-slots` on Windows. Qwen4 has
not been run on Windows yet.

To build the program yourself, install the tools, open a new window, and build:

```powershell
winget install --id Git.Git -e
winget install --id Rustlang.Rustup -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

```powershell
git clone -b develop https://github.com/puranikyashaswin/ferrotensor
cd ferrotensor
rustup default stable-x86_64-pc-windows-msvc
cargo build --release -p ferrotensor-cli
```

## macOS

Metal is the backend. To build the program yourself, install the Xcode command
line tools and Rust. The Apple M2 with 8 GB is the smallest machine measured. Its
GPU shares the system memory, so `--expert-slots auto` sizes the pool from the
memory the machine has free and shrinks it when macOS reports memory pressure.
`FERROTENSOR_GPU_CLOCK_HOLD=1` (off by default) keeps the GPU awake between
submissions; the Mac rows below say where it was on. `--fast` turns it on, and on
macOS 15 and newer it also keeps the weights in memory while a reply is written.
`FERROTENSOR_GPU_CLOCK_HOLD=0` and `FERROTENSOR_PIN=0` turn these two off.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `info --check` shows a raw wgpu error that names `COMPUTE_SHADER` | Vulkan found no driver, and wgpu fell back to OpenGL, which has no compute. Check `vulkaninfo --summary` and the driver packages (on AMD, `VK_DRIVER_FILES`). |
| The selected adapter is a CPU device (llvmpipe, `Microsoft Basic Render Driver`) or the wrong GPU | The GPU was not reached. Set `WGPU_BACKEND=vulkan` (or `dx12` on Windows) and run the check again. Inside WSL2 this is what happens; use native Windows. |
| Exit code 2 that names `--expert-slots` | Give a number, for example `--expert-slots 8`. `auto` does not run where the memory cannot be read (Windows). |
| Exit code 2 that names `--vram-mib` | The program guessed the GPU memory too low. Give the size with `--vram-mib MIB`. |
| Exit code 101, "device lost" or out of memory | Lower `--expert-slots`, down to 8, and then `--context`, and close other programs that use the GPU. |
| A shader or pipeline error on Vulkan (Windows) | Set `WGPU_BACKEND=dx12` and run the check and the test again. If both fail, report it with the output of `info --check --json`. |
| macOS or Windows refuses to start the program | The browser marked the download. Take the file with `curl` as above, or remove the mark: `xattr -d com.apple.quarantine ferrotensor` on a Mac, `Unblock-File .\ferrotensor.exe` on Windows. |
| Build error about `link.exe` or MSVC (Windows) | The C++ build tools are missing. Run the Build Tools line again, open a new window and build again. |
| Other build errors | Run `rustup update stable` and build again. |
| Slow replies | The first reply is the slowest. If every reply is slow, check that no other program uses the GPU (`nvidia-smi`) and that the pack is on the internal SSD. |
| `hf download` warns about a missing token | Harmless for this public repository. |
| `generate` or `chat` prints warnings that a token "was expected to have ID" a number "but was given ID 'None'" | Printed by the tokenizer library while it loads, up to version 0.7.5. In the second Linux run below the text was the same as in the first, which used a separate tokenizer file. |
| A warning that `huggingface_hub` has no `cli` extra | Harmless. The `hf` command still works. |
| `generate` says it cannot find `tokenizer.json` | The downloaded pack keeps it in a folder named like the pack plus `.tokenizer`: `qwen4/qwen4-35b-a3b-q4.ft.gguf.tokenizer/`. Both must sit side by side under these names. A pack that you make yourself has it inside. |

## Tested

| Machine | OS | GPU | What was run | Result |
|---|---|---|---|---|
| AWS g6.xlarge: 4 vCPU, 16 GB RAM, checkpoint and pack on local NVMe | Ubuntu 24.04, NVIDIA driver 595.112.07, Rust 1.100.1 | NVIDIA L4 (24 GB), Vulkan | The steps of this page, commit 8668a6b, no token. Pack made with a hot map. | Build 117 s, passed. `info --check`: 8 of 8 passed. `hf download` of 106 GB in 567 s. `pack` in 310 s, 32,305,540,729 bytes. `generate`, 32 tokens, 8 slots, answered "Paris": 0.85 tok/s on the first run (prefill 5.09 s) and 0.95 tok/s with `--vram-mib 6000` (prefill 2.87 s). Chat, 2 turns: 1.25 and 1.19 tok/s. Peak GPU memory 2.5 to 2.7 GB (`nvidia-smi`). About 1.0 s of 1.16 s per token was disk wait. |
| AWS g6.xlarge: 4 vCPU, 16 GB RAM, checkpoint and pack on local NVMe (a second box) | Same as above | NVIDIA L4 (24 GB), Vulkan | The commands of this page exactly as written, commit 8668a6b, no token. Pack made without a hot map. No tokenizer file next to the pack. | Build 117 s, passed. `info --check`: 8 of 8 passed. `hf download` in 568 s. `pack` in 296 s, 32,305,540,729 bytes. First test answered "Paris" with the same 32 tokens as the run above: 4.17 tok/s, prefill 5.12 s. Chat, 2 turns, both correct: 9.40 and 7.84 tok/s. Peak GPU memory 2,532 MiB (`nvidia-smi`). |
| Apple M2 Air, 8 GB | macOS, Metal | Apple M2 (8 GB shared) | `generate --raw`, the flags of this page, 8 slots, 32 tokens, earlier commits of this work (d76fa53 to 4b885ae), other programs open, `FERROTENSOR_GPU_CLOCK_HOLD=1` | Decode 4.7 to 6.1 tok/s over runs (one run each, noise about 20%). Peak footprint 2.2 to 2.4 GB. |
| Apple M2 Air, 8 GB | macOS, Metal | Apple M2 (8 GB shared) | `generate --raw --hyper-q4 --no-q8-sidecar --expert-slots 32 --read-ahead predict`, 96 tokens, earlier commit, other programs open | Median 7.0 tok/s without the clock hold and 7.8 tok/s with it (17 pairs of runs). Footprint about 4.1 GB. 40 slots ended in a stop for critical memory pressure. |
| Apple M2 Air, 8 GB | macOS 27.3, Metal | Apple M2 (8 GB shared) | `chat --fast`: three questions with up to 300 tokens each (two runs) and one reply of 1,024 tokens (two runs), on mains, other programs open | 11.7 to 25.6 tok/s on the three questions, 24.4 and 23.0 tok/s on the long reply. Prompts read in 2.0 to 6.1 s. Peak footprint 4.7 to 4.9 GB. The same next token as the exact model in 91% of 1,850 places (an earlier commit). |
| Apple M2 Air, 8 GB | macOS 27.3, Metal | Apple M2 (8 GB shared) | `chat --hyper-q4 --expert-slots 8 --read-ahead predict --temperature 0 --max-new-tokens 60`, the same three questions, 0.7.6 and 0.7.5, both built from source, in turns, two runs each | 4.8 to 5.4 tok/s with 0.7.6 and 4.0 to 4.5 tok/s with 0.7.5, the same text. Peak footprint 2.9 GB and 2.5 to 2.6 GB. |
| Apple M2 Air, 8 GB | macOS 27.3, Metal | Apple M2 (8 GB shared) | The same three questions without `--fast`: `chat --hyper-q4 --no-q8-sidecar --expert-slots 32 --read-ahead predict --temperature 0`, `FERROTENSOR_GPU_CLOCK_HOLD=1`, two runs | 3.1 to 6.6 tok/s. Peak footprint 4.6 GB. |
| Laptop, 22.6 GiB RAM | Linux (CachyOS), NVIDIA driver 620.85.02, Mesa 26.3.1 | NVIDIA RTX 4050 Laptop (6 GB), Vulkan | `info --check` on 0.7.4 | Passed: 8 of 8 checks. Qwen4 was not run. |
| Same laptop | Same | AMD Radeon 880M (integrated), Vulkan RADV | `info --check` on 0.7.4, with `VK_DRIVER_FILES` set | Passed: 3 of 3 basic checks. Qwen4 was not run. |
| Laptop with an NVIDIA RTX 3050 Laptop GPU | Windows 11 with WSL2 (Arch), driver 621.14 | RTX 3050 Laptop, not reached | `info --check` on 0.7.4 | WSL2 gave wgpu no GPU: the only adapter was the llvmpipe CPU renderer. Qwen4 was not run. |
| Windows machine | Windows 11, native | Any | The steps of this page | Not yet tested. |

The two L4 runs gave the same text, but the second decoded about 5 times
faster. The pack order, the box and the file cache differ between them, and
the cause is not isolated.

The first two Mac rows come from runs of the earlier local branches this work
grew from, not from the commit of the Linux rows. The three rows with macOS 27.3
come from the work on release 0.7.6.
