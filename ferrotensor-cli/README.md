# ferrotensor-cli

Ferrotensor trains, fine-tunes and runs language models on your own GPU. This is
its command line, `ferrotensor-cli` (see the [main README](../README.md)): a GPU
check (`info`), memory planning (`plan`), LoRA fine-tuning (`finetune`, `train`),
evaluation (`eval`), sampling (`generate`, alias `infer`), conversation (`chat`),
a local OpenAI-style HTTP server (`serve`), adapter export and merging (`export-adapter`, `merge`), GGUF export for
llama.cpp and Ollama (`export-gguf`) and training a small
model from scratch (`pretrain`), for
small Llama-style models such as SmolLM2 and TinyLlama, on the GPU through
wgpu (Vulkan, Metal or DX12). It also has `classify-train` and
`classify-predict` (text classification), `monitor`, `demo` and `benchmark`.
It has been tested on an NVIDIA A10G (24 GB)
through Vulkan, an Apple M2 (8 GB) through Metal, and software Vulkan (Mesa
lavapipe) in CI; other GPUs are untested, and
[reports are welcome](../docs/testing-on-your-gpu.md).
On 16 November 2026 one A10G ran `plan`, `finetune`, `eval`, `chat`, `merge`,
`export-gguf` and byte-level `pretrain` once each; the numbers are in
[benchmarks/RESULTS.md](../benchmarks/RESULTS.md#real-hardware-run-16-november-2026).

Install it from crates.io (the binary is called `ferrotensor`), or run it from
a checkout with `cargo run -p ferrotensor-cli --release --`:

```bash
cargo install ferrotensor-cli
ferrotensor --help
```

On Linux, run `sudo apt-get install -y build-essential pkg-config libvulkan1
mesa-vulkan-drivers` first (a C linker for cargo, the Vulkan loader and Mesa's
Vulkan drivers; NVIDIA cards use NVIDIA's own driver) and take Rust 1.88+ from
[rustup](https://rustup.rs). `vulkaninfo --summary` (package `vulkan-tools`)
checks Vulkan. The full note is in the
[README](https://github.com/puranikyashaswin/ferrotensor#on-linux).

```bash
cargo run -p ferrotensor-cli --release -- --help            # commands
cargo run -p ferrotensor-cli --release -- train --help      # every training flag

# Check the GPU and the kernels on it
cargo run -p ferrotensor-cli --release -- info --check

# What fits this machine, without training
cargo run -p ferrotensor-cli --release -- plan --model ./data/models/SmolLM2-135M

# The short path: LoRA SFT with batch size, sequence length, gradient
# accumulation and checkpointing picked to fit this machine, then the merged
# model and its card; it also takes a hub id and downloads it (see below)
cargo run -p ferrotensor-cli --release -- finetune \
  --model ./data/models/SmolLM2-135M \
  --data ./data/alpaca/train.jsonl --out ./data/runs/sft

# The explicit path: LoRA SFT (response-only loss, ChatML template) with
# every setting chosen by hand
cargo run -p ferrotensor-cli --release -- train \
  --model ./data/models/SmolLM2-135M \
  --data ./data/alpaca/train.jsonl --eval-data ./data/alpaca/val.jsonl \
  --out ./data/runs/sft --max-steps 250 --grad-accum 8 --lr 5e-4

# Sample from the fine-tuned adapter (rank/alpha/targets are read from the file)
cargo run -p ferrotensor-cli --release -- generate \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --prompt "Give three tips for staying healthy." --temperature 0.7 --top-p 0.9

# Talk to the fine-tuned model, one message per line (see below)
cargo run -p ferrotensor-cli --release -- chat \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors

# Held-out loss and perplexity
cargo run -p ferrotensor-cli --release -- eval \
  --model ./data/models/SmolLM2-135M --data ./data/alpaca/val.jsonl \
  --lora ./data/runs/sft/lora_adapters.safetensors

# A standalone model directory with the adapter folded in (see below)
cargo run -p ferrotensor-cli --release -- merge \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --out ./data/models/SmolLM2-135M-sft

# Or a PEFT adapter directory for PyTorch
cargo run -p ferrotensor-cli --release -- export-adapter \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --output ./data/runs/sft/peft

# Train a tiny byte-level model from random weights (see below)
cargo run -p ferrotensor-cli --release -- pretrain \
  --data corpus.txt --out ./data/models/tiny
```

A full walkthrough with measured numbers is in
[docs/examples/lora-sft.md](../docs/examples/lora-sft.md).

## Model directory or Hugging Face id

Every command's `--model` takes a model directory or a Hugging Face model id
such as `HuggingFaceTB/SmolLM2-135M` that is already in the local cache:

```bash
hf download HuggingFaceTB/SmolLM2-135M
ferrotensor chat --model HuggingFaceTB/SmolLM2-135M
```

On Ubuntu, get `hf` with `sudo apt-get install -y pipx`, then
`pipx install "huggingface_hub[cli]"` and `pipx ensurepath`.

- An existing directory always wins, so `--model org/name` uses `./org/name`
  when it exists.
- Otherwise an id (`org/name`, letters, digits, `-`, `_` and `.`) is looked up
  in the Hugging Face cache, and stderr shows the snapshot it chose once:
  `model: org/name (<snapshot path>)`. The cache is `HF_HUB_CACHE`, else
  `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
  `~/.cache/huggingface/hub`. The snapshot is the one `refs/main` points to,
  or the smallest snapshot name when there is no `refs/main`. A snapshot
  without `config.json` exits with 2 and says the download looks incomplete.
- An id that is not cached exits with 2 and names the cache directory and the
  fetch command, `hf download org/name` (`huggingface-cli download org/name`
  on older installs). `finetune` is the one command that runs it for you
  ([below](#fine-tune-in-one-command-finetune)); the others download nothing.
- A `config.json` whose `model_type` is not in the supported list (`bloom`,
  `gpt2`, `gpt_neo`, `gpt_neox`, `granite`, `lfm2`, `llama`, `mistral`, `opt`,
  `phi`, `phi3`, `qwen2`, `qwen3`, `smollm3`, `starcoder2`, plus `qwen4_moe` on its own path) or is not a string exits with 2 before weights
  load, naming the rejected value and the supported list. A config that omits
  `model_type` keeps loading (`lfm2` when `layer_types` is non-empty, otherwise
  `llama`) with one stderr note (suppressed in the full-screen `chat` UI).
- After a LoRA `train` or `finetune`, stderr ends with a `next:` block: the
  `chat` and `merge` commands for this run, with `--model` as given (or the
  snapshot directory when `finetune --revision` was passed), or after a
  `finetune` that merged, the commands that use the merged model.

- SFT data: `.jsonl` (one object per line) or a `.json` array of
  `{"prompt": ..., "response": ...}` objects, optional `"system"`, or of
  `{"instruction": ..., "input": ..., "output": ...}` objects, where a non-empty
  `input` follows the instruction after an empty line.
- SFT data as `.csv`: the same names as columns, in any order, in the first
  line: `prompt`, `response` and an optional `system`, or `instruction`, an
  optional `input` and `output`. The form is RFC 4180: commas, a field with a
  comma, a quote or a line break in double quotes, a quote inside it written
  twice, LF or CRLF, UTF-8 with or without a byte order mark. Another column, a
  row with too few or too many fields and an empty prompt or response exit with 2
  and name the line; nothing is guessed, and rows whose prompt does not fit
  `--seq-len` are skipped and counted.
- Pretraining data (`--task pretrain`): `.txt` lines, a `.json` array of
  strings or token ids, or packed little-endian `u32` tokens in `.bin`
  (with `--loss-mask FILE`, one byte per token, 1 where the token is a loss
  target). `pretrain --data` also takes chat rows: see
  [Chat rows](#a-chat-model-from-scratch-chat-rows).
- Preference data (`--task dpo`): `.jsonl` or a `.json` array of
  `{"prompt": ..., "chosen": ..., "rejected": ...}` objects, optional
  `"system"`. See [Preference tuning](#preference-tuning---task-dpo).
- Multiple choice data (`eval --task choices`): `.jsonl`. See
  [Multiple choice](#multiple-choice-eval---task-choices).
- Prompts to answer (`eval --task generate`): `.jsonl`. See
  [Written answers](#written-answers-eval---task-generate).
- Outputs in `--out`: `lora_adapters.safetensors` (+ `.state.json` and
  `.state.safetensors` for `--resume`; with `--train-modules` other than `lora` the file is
  `trained_weights.safetensors` and holds the f32 base weights that
  trained, which `eval --lora`, `generate --lora` and `--resume` load),
  `metrics.jsonl` (one line per logged step / eval) and
  `training_state.json` (read by `ferrotensor monitor`). A first Ctrl-C during
  `train`, `finetune` or `pretrain` finishes the current optimizer step, saves
  the adapter and its state, prints the step and the `--resume FILE` to pass,
  and exits with 130; a second Ctrl-C ends the process at once. SIGTERM and
  SIGUSR1 save and exit with 0 (see
  [Stopping a run and resuming it](#stopping-a-run-and-resuming-it)).
- `--train-modules` picks what trains: `lora` (the default), or base weights
  by group: `attn`, `mlp`, `norm`, `head`, `all` (every base weight but the
  token embedding), `embed` (only the token embedding) and `full` (`all`
  plus the embedding). A trained embedding costs a gradient and two AdamW
  moments of `vocab x hidden` f32 values each on the GPU, and the table is
  read back to the host for every forward pass while it trains. With tied
  embeddings `lm_head` is a separate copy, so training the embedding does
  not change `lm_head` and training `head` does not change the embedding.
- When base weights train, `--optimizer muon` updates the hidden matrices
  with Muon and every other trained tensor with AdamW; see
  [Muon](#muon---optimizer-muon).
- `classify-train` fine-tunes the model with LoRA as a text classifier from
  JSONL `{"text", "label"}` lines and `classify-predict` writes per-line
  class probabilities; see
  [docs/examples/classify.md](../docs/examples/classify.md). Its weight
  decay is fixed at 0.01 and no longer applies to the head's norm scales
  (one-dimensional tensors, see
  [Pretraining](#train-from-scratch-pretrain)), so its
  results differ from earlier versions.
- `ferrotensor demo` (or `--demo`) plays a simulated training UI; it does not
  train anything. `ferrotensor monitor` (or `--monitor`) is the terminal
  dashboard, and `ferrotensor benchmark` prints how to run the kernel
  benchmarks.

## LoRA variants: `--rslora` and `--lora-plus-ratio`

Both are off by default, for `train` and `finetune` with `--train-modules
lora`. `pretrain` has neither, and either flag with another
`--train-modules` exits with 2.

- `--rslora` scales the adapter by `alpha / sqrt(rank)` instead of
  `alpha / rank` (rsLoRA, arXiv 2312.03732). The adapter file stores the
  effective alpha, `--lora-alpha` times `sqrt(rank)`, in its `alpha`
  metadata. Every reader (`merge`, `export-adapter`, `export-gguf`, `eval`,
  `generate` and `chat`) takes `alpha / rank` from the file, so a merged
  model holds `W + alpha / sqrt(rank) * (A B)^T` with no flag on the reader.
  `export-adapter` writes that stored alpha as `lora_alpha` with
  `use_rslora: false`, and PEFT computes the same scale. `--resume` builds
  the adapter from the flags, so a file whose scale is the other one (trained
  with `--rslora`, resumed without it, or the reverse) exits with 2 and names
  the flag to pass. A file that differs by `--lora-alpha` or `--lora-rank`
  only prints a warning.
- `--lora-plus-ratio F` gives each `lora_B` matrix `F` times the learning
  rate of `lora_A` (LoRA+, arXiv 2402.12354). A value that is not finite or
  not above 0 exits with 2, and so does a run in which no `lora_B` matrix
  trains. stderr shows `lora+:  N B matrices train at ...`. Only the
  optimizer changes, so the adapter file has the usual layout. The ratio is
  saved in `.state.json` (a state without it reads as 1), and `--resume`
  with another ratio exits with 2 and names the saved one. The weight decay of `lora_B` uses the same scaled
  rate, and the run takes the per-tensor AdamW step instead of the single
  flat dispatch.

## PiSSA start: `--lora-init pissa`

`--lora-init default` (the default) starts the adapter from a random `A` and a
zero `B`. `--lora-init pissa` (PiSSA, Meng, Wang and Zhang, arXiv 2404.02948)
starts `A` and `B` from the top `--lora-rank` singular components of each
targeted weight and replaces the weight with what is left, so the model at
step 0 is the base model and training moves the part of the weight that
carries the most. It applies to `train` and `finetune` with `--train-modules
lora`; `pretrain` has no such flag.

- The SVD runs on the host in f64 (randomized subspace iteration with a fixed
  seed, no GPU and no new dependency), one weight at a time, and `A` and `B`
  carry the adapter scale so that the adapter output at step 0 is exactly
  `U_r S_r V_r^T`. stderr shows `pissa:  N weights factored ...` when it is
  done.
- The residual weights (f32, only the targeted modules, under the
  checkpoint's tensor names) are written next to the adapter as
  `<adapter>.pissa_base.safetensors`, and the adapter file records that name
  in its `pissa_base` metadata. `train`, `eval`, `generate`, `chat`, `serve`,
  `merge` and `export-gguf` read that file in place of the checkpoint's own
  tensors of those modules, so an adapter is always used with the weights it
  was trained on. Keep the two files together. A model built with the default
  f16 base weights holds the residual rounded to f16; `--f32-weights` keeps
  it as it is.
- `merge` and `export-gguf` write `W_res + alpha / rank * (A B)^T`; the merged
  tensors of the targeted modules are f32. `export-adapter` refuses a PiSSA
  adapter with exit code 2, since a PEFT adapter is added to the original
  weights.
- `--resume` of a PiSSA adapter needs `--lora-init pissa` and copies the
  residual file next to the new adapter without a new SVD; the other
  combination exits with 2.
- Exit code 2: 4-bit or 8-bit base weights, a `--train-modules` other than
  `lora`, `--task dpo` (its reference is the base with the adapter off),
  `--world-size` above 1, a GPT-2 model, a target that reaches a `lm_head`
  tied to the embeddings, a rank above the smaller side of a targeted weight,
  or a weight that is not finite.

## Scripting: `--json` and exit codes

`plan`, `finetune`, `train`, `eval`, `generate`, `chat`, `merge`,
`export-gguf`, `pack`, `pretrain`, `data` and `info` take `--json`: stdout then carries one JSON object when the
command ends, and progress and other text go to stderr (`generate` and `chat`
stream their text there too). On an error stdout carries
`{"error": "<message>"}`. `chat --json` and `eval --json` with `--task choices` or `--task generate` are the
exceptions: they print one JSON object per reply or item, each on its own line. `classify-train`, `classify-predict`,
`export-adapter`, `monitor`, `demo` and `benchmark` take no `--json`. The keys
of each object are listed in [AGENTS.md](../AGENTS.md#json-output).

Every command exits with 0 on success, 1 on a runtime error (I/O, the GPU, a
kernel that does not compile or is out of tolerance) and 2 when the input is
invalid or this machine cannot meet the request: a missing model or data file,
a flag value out of range, no GPU adapter, or no configuration that fits.
clap's usage errors also exit with 2. A training run that a first Ctrl-C stopped after saving
exits with 130; with `--json` its error object also has `step`, `saved` and
`resume`. A training run that SIGTERM or SIGUSR1 stopped after saving exits
with 0; with `--json` stdout carries
`{"preempted", "step", "saved", "resume"}`.

## Frozen base weights: f16, f32 or 4-bit (experimental)

By default the frozen linear-layer weights (attention, MLP and `lm_head`)
are stored as f16 and every product is computed in f32; `--f32-weights`
keeps them f32. Both compute the same model up to f16 rounding of the
weights.

`--q4-weights` (on every command that loads a model, off by default) is
experimental and changes the model's outputs. By default it stores
the frozen weights of every decoder-block projection (`q/k/v/o_proj`,
`gate/up/down_proj`) at 4 bits: affine codes in groups of 64 along the
input dimension, one f16 scale and one f16 minimum per group, about 4.5
bits per weight. They are quantised on the host while the model loads,
from the f16/f32/bf16 safetensors, and the matmul decodes them and
computes in f32. `lm_head` stays f16 and the frozen embedding table is f16; the
norms and the LoRA adapters stay f32.

`FERROTENSOR_COOP_QUANT=1` (off by default) sends the matmuls against 4-bit
and 8-bit base weights (`--q4-weights`, `--q8-weights`) to cooperative
matrices, on a device that runs the cooperative-matrix kernels (below). The
decoded weight and the input are then rounded to f16 and the sums are f32, so
the outputs differ from the kernels above by that rounding. Unset, or with any
other value, nothing changes.

This is not the same model. It computes with the decoded weights, so its
logits, loss and gradients differ from the f16 or f32 base, and from
PyTorch on the original checkpoint. The tests check that the 4-bit model
equals, to f32 tolerance, the same model loaded in f32 from weights that
were quantised and decoded on the host.

Measured on an NVIDIA A10G (24 GB) with the
[walkthrough recipe](../docs/examples/lora-sft.md) (250 steps, batch 1 × 8-step
accumulation), the held-out loss after training is worse than with f16 base
weights, and peak GPU memory (`nvidia-smi`, with `--checkpoint-blocks`) is lower:

| Model | Held-out loss after 250 steps, f16 | 4-bit | Peak GPU memory, f16 | 4-bit |
|---|---:|---:|---:|---:|
| SmolLM2-135M | 1.6521 | 1.8000 | 1,890 MiB | 1,698 MiB |
| SmolLM2-360M | 1.3228 | 1.4087 | 2,783 MiB | 1,998 MiB |
| SmolLM2-1.7B | 1.0640 | 1.1198 | 5,281 MiB | 3,741 MiB |

These are 250-step runs in separate sessions. In the 30-step confirmation run of
merged `main`, SmolLM2-1.7B with `--checkpoint-blocks` peaked at 5,313 MiB with f16 base
weights and 3,741 MiB with `--q4-weights`, and the held-out loss after 30 steps was
1.6245 with 4-bit weights against 1.4560 with f16 (2.6474 and 3.7470 before
training): 4-bit is still worse. Peaks for the same setting vary between sessions by
up to about 70 MiB.

The format is plain round-to-nearest in groups of 64, not the NF4 format
of QLoRA.

- `--q4-weights` conflicts with `--f32-weights`, and is an error when base
  weights train (`--train-modules` other than `lora`): 4-bit weights are
  never trainable.
- An adapter trained with `--q4-weights` learned to work with the 4-bit
  weights, quantisation error included. Evaluate and sample it with
  `--q4-weights` too. Loading it on the f16 or f32 base works (the shapes
  are the same) but gives a different model from the one that was
  trained, usually close to it; nothing checks or warns about this.
- Checkpoints that are already quantised (MLX-style `<name>.scales`
  tensors) are rejected with an error; load the f16/f32/bf16 checkpoint and
  pass `--q4-weights` instead.
- With `--memory-report`, the 4-bit weights appear under base weights as
  "of which 4-bit".

### Finding where the 4-bit loss comes from

4-bit weights still fail their quality gate: the untouched base model already
has a higher held-out loss with `--q4-weights` than with f16, most of all
SmolLM2-1.7B ([A10G run, 16 November 2026](../benchmarks/RESULTS.md#4-bit-weights-the-gap-is-there-before-training)).
These flags exist to find out which weights carry that damage and whether
smaller groups help. They change nothing without `--q4-weights`, and need it.

- `--q4-modules KEYS` picks the linear weights stored at 4 bits, as
  comma-separated keys matched like `--train-modules`: `attn`, `mlp`, `head`
  (`lm_head`, also when tied to the embedding), `all`, `layers.N`,
  `layers.A-B`, or a name part such as `q_proj` or `down_proj`. The default
  `layers` is every decoder-block projection, what `--q4-weights` stored
  before. The other linear weights stay f16. The token embedding is a host
  lookup table and is never 4-bit. A selection that matches no weight exits
  with 2.
- `--q4-skip KEYS` keeps the weights it matches out, even when
  `--q4-modules` selects them.
- `--q4-group N` sets how many weights share one scale and minimum: 16, 32,
  64 (the default), 128 or 256, so 6, 5, 4.5, 4.25 or 4.125 bits per weight.
- `train` writes the choice and the number of 4-bit tensors into
  `training_state.json` and the adapter's `.state.json`, and `train --json`
  adds it as `q4_weights` (`modules`, `skip`, `group`, `tensors`). Without
  `--q4-weights` the key is absent. `plan` and `finetune` still estimate
  memory for the default selection and groups of 64.

```bash
ferrotensor eval --model DIR --data val.jsonl --q4-weights --q4-modules mlp --json
ferrotensor eval --model DIR --data val.jsonl --q4-weights --q4-skip layers.0-1,head --json
ferrotensor eval --model DIR --data val.jsonl --q4-weights --q4-group 32 --json
```

`ferrotensor q4-report --model DIR [--q4-group N] [--json]` needs no GPU. It
reads the checkpoint one tensor at a time, applies the 4-bit round trip to
every 2-D weight on the host, and prints per tensor its name, its shape as
stored (`[out, in]`), the relative error `‖W − Ŵ‖ / ‖W‖` (Frobenius norms),
the largest `|W − Ŵ|`, and the share of groups whose range at least halves
when their one value farthest from the group mean is left out (one outlier
sets most of the step). This outlier test works for every group size; a
6-standard-deviation test could not, since in a group of `n` values no value
lies more than `√(n − 1)` standard deviations from the mean (3.9 for 16). With
`--json` it prints one object: `model`, `group` and a `tensors` list with
`name`, `shape`, `relative_error`, `max_abs_error`, `groups`,
`outlier_groups` and `outlier_fraction`. The embedding is reported too: with
tied embeddings it is also `lm_head`.

## Preference tuning: `--task dpo`

`train --task dpo` runs Direct Preference Optimization on a LoRA adapter. Each
line of the data file holds a prompt and two answers:

```json
{"prompt": "Name a prime above 10.", "chosen": "11 is prime.", "rejected": "12 is prime."}
{"system": "Answer in one line.", "prompt": "Capital of France?", "chosen": "Paris.", "rejected": "Lyon."}
```

```bash
ferrotensor train --model DIR --task dpo --data prefs.jsonl --eval-data prefs-val.jsonl \
  --batch-size 2 --grad-accum 4 --seq-len 256 --dpo-beta 0.1 --json
ferrotensor eval --model DIR --task dpo --data prefs-val.jsonl \
  --lora outputs/run/lora_adapters.safetensors --json
```

The loss of a pair is `-log sigmoid(beta * ((policy_chosen - ref_chosen) -
(policy_rejected - ref_rejected)))`, where each term is the summed log
probability of the response tokens and the prompt is masked. The reference is
the frozen base model with the adapter switched off, so no second copy of the
weights is loaded. `--dpo-beta` defaults to 0.1. `--batch-size` counts pairs,
and one forward pass holds at most 4 of them.

Every logged step adds `rewards_chosen`, `rewards_rejected` (`beta` times the
log-ratio, averaged over the logged window), `reward_accuracy` (the share of
pairs with a higher chosen reward) and `dpo_beta` to `metrics.jsonl`, and the
last window to the `--json` object. `eval --task dpo` reports the same keys
over the whole file, with the loss in place of `perplexity`.

DPO needs `--train-modules lora` and one process (`--world-size 1`).
`finetune --task dpo` exits with 2, because the planner does not count the
reference pass; set `--batch-size`, `--grad-accum` and `--seq-len` on `train`.

## Multiple choice: `eval --task choices`

Scores given answers by the rules of lm-evaluation-harness for its
`loglikelihood` requests, so a multiple choice test can run on this engine.
Each line of the data file holds an id (any JSON value), a context and the
answers:

```json
{"id": "q1", "context": "Question: What is 2 + 2?\nAnswer:", "choices": [" 4", " 5"]}
```

```bash
ferrotensor eval --model DIR --task choices --data items.jsonl --json
```

With `--json`, stdout has one line per item:

```json
{"id":"q1","choices":[{"logprob":-1.2,"greedy":true,"tokens":2},{"logprob":-6.3,"greedy":false,"tokens":2}]}
```

`logprob` is the sum of the natural log probabilities of the answer's tokens,
`greedy` says whether each of them is the most likely token at its position,
and `tokens` is their number. Without `--json` a table is printed. The command
picks no answer and computes no accuracy. Other keys on an input line are
ignored.

- No chat template is applied, and `--seq-len` is not used.
- Whitespace at the end of the context moves to the front of each answer. The
  answer's tokens are those of context plus answer past the number of tokens
  of the context alone.
- An empty context is the one token bos, or eos if the tokenizer has no bos.
- A context that already starts with that token, as one from a chat template
  may, gets no special tokens before it.
- A context too long for the model is cut from the left, with a note on
  stderr. The answer is never cut.
- These exit with 2 and name the line, before anything is scored: a bad line,
  an empty `choices` list, an id used twice, an answer with no tokens and an
  answer longer than the model takes.
- Only the positions that predict an answer reach the output head, within
  `--head-memory-mib`. `--lora` scores with an adapter.
- Each choice is one forward pass; choices are not batched.

`scripts/choices.py` makes the requests of MMLU, HellaSwag and ARC (tasks
`mmlu`, `hellaswag`, `arc_easy` and `arc_challenge` of the harness, no
examples) from their data files and counts the right picks: `acc` takes the
likeliest answer, `acc_norm` the likeliest per character. The harness reports
only `acc` for MMLU. Parquet files need `pyarrow`:

```bash
python scripts/choices.py items --task arc_easy --data test.parquet --out items.jsonl
ferrotensor eval --model DIR --task choices --data items.jsonl --json > answers.jsonl
python scripts/choices.py score --items items.jsonl --answers answers.jsonl
```

`--limit` takes the first questions only, for MMLU the first of each subject.

## Written answers: `eval --task generate`

Writes a greedy answer to each prompt by the rules of lm-evaluation-harness
for its `generate_until` requests, so a test with written answers, such as
GSM8K, can run on this engine. Each line of the data file holds an id (any
JSON value) and a prompt. The stop texts and the longest answer in tokens
(256 when missing) are optional:

```json
{"id": "q1", "context": "The capital of France is", "until": ["."], "max_new_tokens": 64}
```

With `--json`, stdout has one line per item:

```json
{"id":"q1","text":" Paris","prompt_tokens":5,"new_tokens":2,"stopped":"text"}
```

`stopped` is `text` at a stop text, `token` at an end token of the model or at a
stop text that is a special token such as `<|im_end|>`, and `length` at
`max_new_tokens`. The text ends before the stop text, holds no special tokens
and is not trimmed.

- No chat template is applied, and `--seq-len` is not used. A prompt that
  already starts with bos gets no second one.
- A prompt longer than the model's positions minus `max_new_tokens` is cut from
  the left, with a note on stderr.
- These exit with 2 and name the line, before anything is written: a bad line,
  an id used twice, a prompt with no tokens, and a `max_new_tokens` that is 0 or
  leaves no room for the prompt.
- The end tokens are those of `config.json`, `generation_config.json` and the
  tokenizer.
- A stop text of a special token and other text together never matches.
- Prompts run one after another; they are not batched.

`scripts/gsm8k.py` makes the prompts of GSM8K (version 3.0 of the harness's
task, five examples) from its two data files and scores the answers with the
harness's two filters:

```bash
python scripts/gsm8k.py prompts --train train.jsonl --test test.jsonl --out items.jsonl
ferrotensor eval --model DIR --task generate --data items.jsonl --json > answers.jsonl
python scripts/gsm8k.py score --test test.jsonl --answers answers.jsonl
```

## Clean and split raw data: `data`

`data` turns raw files into a training file and a held-out file that
`finetune` and `train` read with no edit (and `train.txt` for `pretrain`), and
counts every row it reads.

```bash
ferrotensor data raw1.jsonl raw2.json more/ --out data/ --eval-fraction 0.05 --seed 0
ferrotensor finetune --model DIR --data data/train.jsonl --eval-data data/eval.jsonl
```

- Input: `.jsonl` (one object a line) and `.json` (one array) with
  `prompt`/`response`[/`system`], `instruction`[/`input`]/`output` (the
  prompt is the instruction, then a blank line and the input when there is
  one; a blank `instruction` is invalid even when `input` is filled),
  `messages` (one user and one assistant turn, an optional system turn
  first), or `text`; `.csv` (RFC 4180, UTF-8) whose first line names
  `prompt`, `response` and an optional `system`, or `instruction`, an
  optional `input` and `output` (in any order, no other columns; broken
  quoting, invalid UTF-8, an empty file or another header exits with 2 and
  names the line); `.txt` with one document a line. A folder stands for
  every such file in it and its subfolders, in path order; hidden entries,
  other extensions, blank `.json` files and already-visited symlinked folders
  are left out and listed in the report as `skipped_files` (no folder is
  followed twice). `--out` inside an input folder is refused with exit 2. A
  UTF-8 byte order mark at the start of a file is skipped.
- Rows with a prompt and a response are written as `train.jsonl` and
  `eval.jsonl`, `{"prompt", "response"[, "system"]}` a line. Documents are
  written as `train.txt` and `eval.txt`, each followed by a line feed (a
  document keeps its own line breaks). One run takes one kind: files that
  begin with different kinds exit with 2, and a row of the other kind inside
  a file is invalid (`other_kind`).
- A row stops at the first step that drops it: invalid, too short or too long
  (`--min-chars`, `--max-chars`, both off by default), an exact duplicate, a
  near duplicate. There is no language filter (`dropped_language` is 0).
- An invalid row is counted, skipped and named, and the run goes on: raw
  data often holds a few broken lines, and stopping at the first would leave
  a folder of raw text unusable. When no row survives, exit 2 names the
  invalid reasons with their counts, the first file and line, and the
  expected shape. The reasons are `not_utf8`, `not_json`, `not_an_object`,
  `unknown_shape`, `missing_field`, `not_text` (a field that is not a
  string), `empty` (a blank prompt, instruction, response or document),
  `bad_conversation`, `long_conversation` (chats of more than one exchange
  are left out; `finetune` trains on one exchange), `other_kind`,
  `broken_text` (`U+FFFD` replacement characters or control characters other
  than tab, line feed, carriage return and form feed `\x0c`) and
  `wrong_columns` (a CSV row with fewer or more fields than its header). A
  blank line is not a row; `blank_lines` counts them.
- Exact duplicates have the same XXH64 hash of their normalised text, as in
  DataTrove 0.11.0's exact deduplication with `simplify_text`. Rows of a
  prompt and a response are compared on the normalised prompt and normalised
  response with a NUL boundary between them (the system prompt is left out,
  and moving words across the prompt/response border never collapses two
  rows) with only whitespace collapsed: case, punctuation, accents and
  numbers count, as `x < y` and `x > y`, or `TRUE` and `True`, are different
  answers. Documents are compared as DataTrove compares them, in lower case,
  with punctuation made spaces, whitespace collapsed and accents removed
  (`TextNormConfig(norm_numbers=False)`), keeping numbers. The first row of a
  cluster is kept.
- Near duplicates are found by MinHash with DataTrove 0.11.0's
  `MinhashConfig()`: the normalised text is split into words as spaCy's blank
  English tokenizer splits it (its prefix, suffix, infix, URL and
  special-case rules, taken from spaCy 3.8.21), five words make a shingle,
  hashed with XXH64, 112 permutations from numpy's `RandomState(1)` make 14
  bands of 8, and rows that share a band are joined in DataTrove's order
  (band by band, by band value, union by size); the first row of the first
  pair wins a tie and is kept. A text of fewer than five words has no
  shingle and is never a near duplicate. Plain documents keep exact DataTrove
  rules. Whenever more than a fifth (`> 20%`) of rows are dropped as near
  duplicates, stderr prints a warning with the count and one example pair.

  For prompt and response rows, a boundary token separates prompt and
  response shingles, and 5-word shingles appearing in 8 or more kept rows are
  ignored so shared instructions, passages and boilerplate replies do not
  merge unrelated rows. Candidate pairs merge only when their responses and
  full texts each share a band, at most 1 word in 20 differs across the
  aligned prompts and responses, and any change of more than 2 words in a
  prompt or response spans at most a quarter of the differing middle after
  stripping common prefix and suffix words. On purpose, a row that comes back
  eight times or more, each time with another small change, cannot be told
  from different rows behind one instruction and is kept. Two questions about
  the same text that differ in only one or two words and have the same answer
  count as near duplicates while fewer than eight rows share the text; the
  warning shows such a pair.
- The split is seeded and row-independent: the same input, settings and seed
  give the same bytes in every file, with any valid `--threads` (default: all
  available CPUs, refused above the worker limit). For two or more kept rows,
  each row goes to the held-out file independently when its seeded hash falls
  below `--eval-fraction`, so the held-out share stays close to
  `--eval-fraction` and a row keeps its side whenever other rows are added or
  removed. With a single kept row, `--eval-fraction` below 0.5 writes it to
  training and 0.5 or above is refused; any run where no row lands on the
  training side exits with 2 and writes nothing. Kept rows are written in
  input order.
- `dropped.jsonl` holds one line per row that was not written: `file`,
  `line` (or `item` in a `.json` array), `reason` (an invalid reason,
  `too_short`, `too_long`, `exact_duplicate` or `near_duplicate`), and for a
  duplicate `duplicate_of`: for an exact duplicate the first row with the
  same text (which a near duplicate can drop in turn), for a near duplicate
  the row its cluster keeps, which is written. `report.json` holds the report
  (`--json` prints it with `seconds` and `threads`). Nothing is written when
  an output file exists already, and nothing is left behind on an error:
  files are written under unique per-run temporary names and placed into
  their final paths only after all four are complete, rolling back any placed
  file if a later move fails.
- Limits:
  - Chats with more than one user/assistant exchange (`messages` longer than
    one turn pair plus optional system message) are left out as
    `long_conversation`.
  - Near-duplicate detection uses spaCy's blank English word splitting, which
    splits on spaces and punctuation; in scripts without spaces between words
    such as Chinese, Japanese and Thai, only exact duplicates are found.
  - There is no language filter (`dropped_language` is always `0`).
  - A `.json` array is read into memory in full, and pass 1 keeps per-row
    hashes, band keys and thread chunk buffers in memory (plus signatures for
    near-duplicate candidates). On a dual-socket AMD EPYC 7513 host with 32
    threads, single-file runs on 1/4, 1/2 and full English C4 shard-00000
    (89,079, 178,158 and 356,317 documents, 821,282,490 bytes total) took
    3.95 s, 7.10 s and 13.34 s with peak process-tree PSS of 333 MiB,
    388 MiB and 441 MiB. On 32 files of that same 356,317-document shard with
    32 threads/tasks across three alternating runs, `ferrotensor data` ran in
    13.92 s, 14.10 s and 14.48 s (median 14.10 s; peak PSS 501, 596 and
    452 MiB, median 501 MiB) against DataTrove 0.11.0 at 157.93 s, 160.44 s
    and 156.96 s (median 157.93 s; peak PSS 3,576, 3,624 and 3,642 MiB,
    median 3,624 MiB): 11.2x faster with 7.2x lower PSS, and zero cluster or
    kept-row differences across all 353,817 usable documents (2/2 exact and
    1,190/1,190 near-duplicate clusters, 3,330 near duplicates dropped).

## Fine-tune in one command: `finetune`

```bash
ferrotensor finetune --model HuggingFaceTB/SmolLM2-135M-Instruct --data rows.csv --hold-out 200 --out outputs/run
ferrotensor chat --model outputs/run/merged
```

`finetune` goes from a model id and a data file to a merged model with its card,
and says on stderr which of the six stages begins:

1. `download`: a hub id (`org/name`) that is not in the Hugging Face cache is
   fetched with the `hf` program: config, tokenizer, README and licence first,
   then the safetensors weights of the same commit. Files are asked for by name,
   so no pickle file and no code of the repository reaches the machine.
   `--revision` takes a branch, a tag or a commit. A second run downloads
   nothing; one that was killed goes on with the files that are missing.
   Without `hf`, for a gated model this machine has no access to, and for an
   unknown model or revision it exits with 2 and says what to do; without a
   network it exits with 1.
2. `check`: the model type, the data, whether the GPU can bind the largest
   weight (`lm_head.weight`, 272 MB for Qwen2.5-0.5B in f16, where the software
   Vulkan driver takes 134 MB), and the room on the disks for the download, the
   adapter and the merged model. All of it runs before the weights are fetched.
3. `plan`: the memory settings, as `plan` below.
4. `train`: as `train`, whose flags work here except `--lite` and `--task dpo`
   (both exit with 2).
5. `merge`: the adapter folded into the base, in `OUT/merged`. It takes as much
   disk as the base. The `merged` of an earlier run is replaced only once the
   new one is whole, so a second run into the same `--out` needs room for both
   (delete `OUT/merged` first or pass `--no-merge` when disk space is tight); a
   folder with other files in it is refused before training.
6. `card`: `OUT/merged/README.md` in the form the Hugging Face hub reads, with
   the base model, its commit and licence, the name and SHA-256 of the data,
   the settings as the run used them, the steps taken and skipped, the
   Ferrotensor version, the GPU, and the losses. What was not measured says so.

- `--hold-out ROWS` takes that many rows out of `--data`, spread evenly over the
  file, does not train on them, and measures the loss on them before and after.
  Without it (and without `--eval-data`) no rows are held out and every usable
  row (up to `--max-samples`) is trained on.
- `--no-merge` stops after training. A pack file, `--train-modules` other than
  `lora`, a GPT-2 model and a Phi-3 model cannot be merged: they train as
  before, and one line says why no merged model is written.
- A BLOOM model, a GPT-Neo model, a GPT-NeoX model and an OPT model are refused, because the plan does not model
  their MLP. `train` takes them.
- A run that is stopped and continued with `--resume` ends with the same
  adapter, merged model and card as one that never stopped.
- The disk check reads `df`. Where there is none (Windows) one line says that
  the room was not checked. macOS can count less as free there than Finder does.
- The plan sets `--batch-size`, `--seq-len`, `--checkpoint-blocks` and
  `--grad-accum` (8 sequences per step), each only when it is not given.
  A given `--batch-size`, `--seq-len` or `--checkpoint-blocks` is kept and
  the plan is chosen around it. `--f32-weights`, `--q4-weights` and
  `--lora-rank` are passed to the plan as they are. A stderr line says
  which values came from the plan and which from the command line.
- When no configuration fits, it prints the estimate and the budget that
  would fit, exits with code 2 and does not train. `--force` trains anyway
  with the smallest configuration.
- `--autotune-plan` runs short GPU trial steps across memory-fitting
  `(batch_size, grad_accum, checkpoint_blocks)` plans on identical sequence
  draws (within `--autotune-budget-secs`, up to 300 s) and replaces the
  default plan when a candidate is more than 3% faster within budget.
- After training it prints the estimated peak, the measured peak of the
  GPU buffers Ferrotensor tracks (without the driver context), and the
  difference in percent.
- `--memory-mib`, `--vram-mib` and `--force` are its own flags for the plan.
- `--lite` is refused; it sets memory flags itself.

On one A10G (16 November 2026, 30 steps, no memory flags) it chose 8 × 1 for
SmolLM2-135M and 360M, and 4 × 2 for SmolLM2-1.7B, which peaked at 15,064 MiB;
a budget of 3,000 MiB on SmolLM2-1.7B was refused with exit code 2. A 250-step
run of the one-command path on SmolLM2-1.7B (`--lr 5e-4 --warmup-steps 20`)
took the held-out loss from 2.6474 to 1.0612. The full table is in
[benchmarks/RESULTS.md](../benchmarks/RESULTS.md#real-hardware-run-16-november-2026).

## Stopping a run and resuming it

`train`, `finetune` and `pretrain` write checkpoints on a second thread. A
save asks the GPU for one copy of the values and training goes on at once: the
second thread waits for the copy and writes the files, one write at a time. The
copy shares the GPU's one queue with training, so the step after a save takes
longer: about 0.29 s for the 1.2 GB of a 100 million parameter model on one
NVIDIA L4. A save that comes due while one is still being written waits for it.
A save holds the values in host memory until it has written them: up to 16 bytes
for each trained value (the weight, its two optimizer moments and the gradient
of an open accumulation window, in f32), and up to 24 for a moment while they
are read back. With `--save-every` of 100 or less, the buffers the copy goes
into stay from one save to the next, so that they are not made anew. Each file
is written under a temporary name, synced and renamed.
`<adapter>.state.safetensors` is renamed first and holds the whole checkpoint
(weights, optimizer moments, the gradients of an open accumulation window and
the position in the data), so a kill during a write leaves the checkpoint
before it, and `--resume` rewrites the adapter
from the state file when a kill came between the renames. It rewrites only the
files that save was replacing. When it finds others beside the state file
(another run's, or an older adapter copied back), it changes nothing and names
them: with a `.state.json` among them it exits with code 2, and without one it
goes on from the weights in the adapter alone. The weights are therefore on
disk twice.

- SIGTERM or SIGUSR1 (Unix: what a preempted SLURM job or cloud spot instance
  gets) finishes the micro-batch that is running and any save in flight, saves,
  prints one line with the `--resume` to pass and exits with 0. A second SIGTERM
  or SIGUSR1 changes nothing. A signal during an evaluation is honoured once it
  has finished.
  A signal that arrives before training starts (while `pretrain` tokenizes
  its data or `finetune` plans) ends the process as before, and so do the
  signals with `--world-size` above 1.
- A first Ctrl-C (SIGINT) finishes the optimizer step, saves and exits with
  130; a second one ends the process at once.
- `--resume` with the same data and flags on the same machine continues bit for
  bit: the next steps log the losses and train the weights of a run that never
  stopped. The tests check this with real signals on a software GPU. A resume
  with another batch size, accumulation, task or data, and a checkpoint from
  0.7.6 or earlier, instead skips the data of the trained steps and says on
  stderr that it is not bit for bit. `FERROTENSOR_AUTOTUNE` can pick other
  kernels after a resume, which changes the rounding.

## Calibrate to this GPU: `tune`

`ferrotensor tune` runs four compute probes (memory roofline, verified
matrix-core tiles, decode matvecs, and Flash attention / QKV / GateUp
fusion) and caches the result in `calibrate.txt` beside `autotune.txt`
(override with `--cache PATH` or `FERROTENSOR_CALIBRATE_CACHE`). Pass
`--retune` to re-measure, `--json` for structured output, and
`--allow-software` on a software Vulkan adapter.

- `FERROTENSOR_CALIBRATE=0` disables loading cached calibration in training and
  inference commands, while `ferrotensor tune` still reads its stored result
  unless `--retune` is passed. `finetune --autotune-plan` runs the `tune`
  measurements first when no cache exists and stores them for later runs
  (skipped when `FERROTENSOR_CALIBRATE=0`). `FERROTENSOR_CALIBRATE=1` also
  seeds cooperative matmuls without `FERROTENSOR_AUTOTUNE`, and explicit kernel
  environment variables always win over cached calibration.
- `ferrotensor info` and `ferrotensor info --json` also report host
  `power_source`, `power_mode`, `thermal`, and `gpu_clock_mhz`.
- The first run on a discrete NVIDIA GPU times whether products of few rows need
  many workgroups there, and keeps the answer. `info --json` shows it as
  `needs_many_workgroups` (null when there is none). To have it asked again,
  delete `coop-check.txt` in `~/.cache/ferrotensor` (on Windows
  `%LOCALAPPDATA%\ferrotensor`).

## Keep the best adapter: `--keep-best` and `--patience`

On a small data set the held-out loss reaches its lowest value long before
the last step and then rises as the adapter memorizes the training rows.
`--keep-best` saves the adapter of the step with the lowest held-out loss
instead of the adapter of the last step; `--patience K` also stops the run
when K evaluations in a row gave no new lowest loss. Both `train` and
`finetune` take them.

```bash
ferrotensor finetune --model ./data/models/SmolLM2-135M-Instruct \
  --data me.jsonl --eval-data me_test.jsonl --lr 2e-3 --max-steps 150 \
  --eval-every 5 --keep-best --patience 4 --json
```

- `--keep-best` needs `--eval-data` and `--eval-every N` with N above 0;
  `--patience` needs `--keep-best` and K of at least 1. A request that breaks
  one of these exits with code 2 and trains nothing. `--world-size` above 1 is
  refused with `--keep-best`.
- After every evaluation the loss is compared with the lowest so far; only a
  strictly lower, finite loss counts. The evaluation before the first step
  does not count, so the kept adapter is always a trained step. The adapter
  is written at the moment of the new lowest loss, to the default path or to
  `--save-lora`, with its state files.
- The JSON gets `best_step`, `best_eval_loss` and `stopped_early`, and only
  with `--keep-best`. `steps` is the number of steps that ran and
  `eval_loss_after` the loss after the last of them, so after an early stop
  they describe the step where the run ended, not the kept adapter. stderr
  has one line `kept:   step N (eval loss X) as PATH`. If no step beat the
  loss before training, a warning says so.
- Without the flags nothing changes: same files, same JSON.

`--resume` after a `--keep-best` run continues from the file you give it.
The adapter file and its `.state.json` and `.state.safetensors` are one
checkpoint of the kept step, so resuming from the adapter file continues from
that step and drops the later ones. `--save-every` and the Ctrl-C, SIGTERM
and SIGUSR1 saves of a `--keep-best` run go to a second checkpoint, the
adapter path with `.last` before the extension
(`lora_adapters.last.safetensors`), because the adapter path holds the best
step. To continue an interrupted run from the step where it stopped, use
`--resume` with the `.last` file.

The adapter file of the best step also carries that step and its held-out
loss in its own metadata (`keep_best_step` and `keep_best_eval_loss`), and every
state file records the best step, its loss and the number of evaluations since
then. A resume with `--keep-best` takes the best from the adapter file at the
adapter path, so the run keeps the best of all its parts: an evaluation after
the resume replaces the kept adapter only when its loss is lower than the best
loss of the whole run, and `best_step` and `best_eval_loss` in the JSON name
that best, even when it came before the resume. When the state file names an
older step or has no record (a crash between the two writes, or an older build),
the adapter file wins and stderr says so. Resume with the same `--eval-data`
and the same output folder, because the stored loss was measured on that data
and the kept adapter lives in that folder. An adapter without the two values
(no `--keep-best` run wrote it, or an older build) starts the best empty, stderr
says so in one line, and the first evaluation of the new run counts as the best.

On one NVIDIA A10G (9 December 2026), SmolLM2-135M-Instruct, 90 training rows
and 10 held-out rows, `--lr 2e-3 --max-steps 150 --eval-every 5 --keep-best
--patience 4`: the held-out loss was 3.4264 before training and fell to
2.2795 at step 25, then rose (2.3099, 2.3233, 2.4078, 2.5679 at steps 30 to
45). The run stopped at step 45 (`stopped_early` true) and kept step 25. The
kept adapter, scored again with `eval`, gave 2.2792 (the two values differ by
0.0003, from the f16 evaluation path). The adapter of the last step that ran (step 45)
scored 2.5679.

## What fits this machine: `plan`

`plan` estimates the peak GPU memory of LoRA training and prints the
largest configuration expected to fit, with the `train` line to run it. It
reads only the model's `config.json` and does not train.

```bash
ferrotensor plan --model ./data/models/SmolLM2-360M
ferrotensor plan --model ./data/models/SmolLM2-360M --memory-mib 3000 --json
ferrotensor plan                 # the documented SmolLM2 sizes and which fit
```

- Budget: `--memory-mib` wins; else `--vram-mib`; else, on a GPU that
  shares system RAM (integrated GPUs, Apple silicon), 60% of the system
  RAM; else, on an NVIDIA GPU, the smallest `memory.total` that
  `nvidia-smi` lists; else an assumed 4,096 MiB, because wgpu does not
  report the memory of a discrete GPU. The output says which (`measured`,
  `assumed`, `user`).
- Choice: the longer sequence first (256, then 128, or only `--seq-len`),
  then no checkpointing before `--checkpoint-blocks`, then the larger batch
  (8, 4, 2, 1), keeping 15% of the budget free. Sequence length comes first
  because a shorter one cuts longer examples, which changes what is
  trained; batch size only changes speed, and the train line keeps 8
  sequences per step. Seq 128 is used only when nothing fits at 256, and a
  note says so. `--weights f16|f32|q4` (default f16) and `--lora-rank`
  (default 8) are fixed by the flags.
- Exit code 0 when a configuration fits, 2 when none does or the input is
  invalid, 1 on a runtime error.
- `--json` prints one object with the keys `adapter`, `backend`,
  `device_type`, `budget_mib`, `budget_source`, `model`, `parameters`,
  `chosen` (`batch_size`, `seq_len`, `rank`, `precision`,
  `checkpoint_blocks`), `estimated_peak_mib`, `margin`, `fits`,
  `train_command` and `notes`. Without `--model` the per-model keys are in
  a `models` array instead.

The peak is an estimate: base weights at their precision, LoRA adapters
with gradients and AdamW state, activations kept for backward (every op
output of every decoder block, or only block inputs with
`--checkpoint-blocks`), the logits and their gradient at the model's
vocabulary size, and a fixed 1,600 MiB for the driver context, buffer pool
and allocator slack. Activations count 0.92 times their f32 size plus 13
values per token and block per unit of key/value width (SmolLM2-1.7B,
whose keys and values are as wide as its queries, keeps more than the
counted tensors), and 20% more again when a step accumulates several
forward passes: each pass is padded to its own longest sequence and nothing
waits for the GPU between them, so the peak keeps growing for more than 30
steps. These constants are fitted to 24 peaks with 8 sequences per step, 15
on an A10G (24 GB) and 9 on a T4 (16 GB) (SmolLM2 135M, 360M and 1.7B and
Qwen2.5-0.5B, f16 weights, sequence length 256 and 128). The estimate is at
most 4.6% below each of them and at most 12% above the 250-step and
single-pass peaks; it is up to 35% above 30-step runs that accumulate
passes, which have not reached their peak. The trainer keeps the logits of
`lm_head` and their gradient within a bound (see
[`--head-memory-mib`](#the-head-and-the-loss---head-memory-mib)) and the
estimate counts one chunk of them at most. The peaks above were measured
before the bound was lowered from 1 GiB to its present default, so they do not
check that term. Other GPUs, f32 and 4-bit weights and LFM2 models are not
calibrated. `plan` refuses LFM2 models with convolution layers.

### Planning a pretraining run: `plan --task pretrain`

`plan --task pretrain` prints what `pretrain` would choose for a shape and a
budget, with no GPU run and no `--data`. It takes the shape flags of
`pretrain` (`--params`, or `--layers`, `--hidden`, `--heads` and
`--mlp-hidden`; `--context`, `--seq-len`, `--tokenizer`, `--vocab-size`),
`--batch-size`, `--grad-accum`, `--checkpoint-blocks`, `--precision`,
`--optimizer`, `--no-tie-embeddings` and the budget flags of `plan`. Without `--task pretrain`,
`plan` is unchanged. A flag of the other task (`--model`, `--weights` and
`--lora-rank` for pretraining; the pretraining flags above for `--task sft`)
exits with code 2 and names the flag and the task, and a `--batch-size` or
`--grad-accum` of 0 exits with code 2 as in `pretrain`.

```bash
ferrotensor plan --task pretrain --params 1b --tokenizer bpe --vocab-size 8192 --context 512 --json
```

`--json` prints `task`, `parameters`, `shape`, `chosen` (`batch_size`,
`seq_len`, `precision`, `checkpoint_blocks`), `grad_accum`, `budget_mib`,
`estimated_peak_mib`, `needed_budget_mib` (the estimate plus the margin that
the untracked memory needs), `margin`, `fits`, `train_command` (the `pretrain`
command that runs the plan, with every setting spelled out) and `notes`. A
plan that does not fit a known budget exits with 2 and `notes` holds the refusal text. On an assumed budget the exit is 0 and `notes` holds the note.

## Batches by length: `--no-length-buckets`

SFT batches are cut by length. Each epoch of `train` and `finetune` with
`--task sft` shuffles the examples with the run seed, sorts them by token
count (a stable sort, so equal lengths keep their shuffled order), cuts the
sorted list into batches of `--batch-size` and shuffles the order of the
batches with the same seed. A batch then holds examples of nearly one length
and pads little. MLX-LM batches the same way (`iterate_batches` in
`mlx_lm/tuner/trainer.py`).

- Every example is in exactly one batch per epoch; the last batch of the
  sorted list holds the longest examples and can be shorter than the rest.
- The order depends only on `--seed` and the epoch, so a rerun or a
  `--resume` sees the same batches.
- The loss does not change in meaning: each sequence still contributes its
  own mean loss over its supervised tokens, and an optimizer step still falls
  after `--batch-size` x `--grad-accum` sequences, and the last one of a run of
  whole epochs after those that are left. Only which sequences share a step
  changes, so the losses of a run differ from those of the plain
  shuffle, as they do from one seed to another.
- One batch of each epoch holds the longest examples, so the measured peak
  can be above that of the plain shuffle (1,979 against 1,697 MiB for
  SmolLM2-135M-Instruct at batch 8 on the M2,
  [results](../benchmarks/RESULTS.md#batches-cut-by-length-on-the-m2)).
  `plan` already sizes its estimate on the longest batch.
- `--no-length-buckets` brings back the plain shuffle of every earlier
  release. `pretrain`, `--task pretrain` and `--task dpo` always use it, and
  so does a run of several processes (`--world-size` above 1).
- `eval` scores one example at a time and has no padding to save.

## One dispatch per tensor: `--fused-optim`

With `--grad-accum 1`, `train`, `finetune` and `pretrain` run the AdamW step
fused: one dispatch per trained tensor reads the gradient, applies the
`--grad-clip` factor and updates the weight and both moments in place. It makes
no packed copy of the gradients and no copy of the weights. The weights are
those of the standard step, up to rounding. The scaled gradient is rounded in
memory before the moments use it, as the standard step rounds it; on a device
where a probe at the start still finds other bits, the fused step keeps two
dispatches per tensor.

`--no-fused-optim` takes the standard step, and `--fused-optim` asks for the
fused one at a larger `--grad-accum` too. `train` defaults to `--grad-accum 4`
and `pretrain` to 1, which its memory plan can raise; `finetune` takes it from
its memory plan. `--optimizer muon` keeps its own step.

## Less GPU memory: `--checkpoint-blocks`

`train --checkpoint-blocks` (off by default) keeps only each decoder
block's input during the forward pass and recomputes the block's forward
during backward, instead of keeping all its activations. It trades time for
memory. Measured on an NVIDIA A10G (24 GB) with SmolLM2, f16 base weights,
sequence length 256 and 30 optimizer steps, all in one session on merged
`main` (peak from `nvidia-smi`, seconds per step as the median over the 30 steps):

| Model | Peak GPU memory, off → on | Seconds per step, off → on |
|---|---:|---:|
| SmolLM2-135M, batch 1 × accum 8 | 2,306 → 1,890 MiB | 1.17 → 1.47 (+26%) |
| SmolLM2-360M, batch 1 × accum 8 | 3,579 → 2,783 MiB | 1.56 → 2.04 (+31%) |
| SmolLM2-1.7B, batch 1 × accum 8 | 8,142 → 5,313 MiB | 2.275 → 3.155 (+39%) |
| SmolLM2-135M, batch 8 × accum 8 | 9,441 → 2,767 MiB | 2.645 → 3.135 (+19%) |

The training loss and gradient norm, as printed at every step, and the
held-out loss were identical with the flag on and off. The unit tests in
`ferrotensor-trainer/tests/block_checkpointing.rs` compare the loss (to a
relative 1e-5) and the gradients (to 1e-6 plus a relative 1e-4) with and
without checkpointing.

## The head and the loss: `--head-memory-mib`

`lm_head` turns each position into one value for every token of the
vocabulary. For 8 sequences of 256 tokens over 49,152 classes those logits
take 384 MiB, and their gradient takes as much again. `train`, `finetune` and
`pretrain` keep the two within a bound: `--head-memory-mib` when you give it,
and else 128 MiB, or what 256 rows take where that is more (297 MiB at 151,936
classes), because narrower chunks made steps slower. The bound is never less
than one row. When the positions that carry a loss need more, the head and the
loss run over chunks of rows, and only one chunk's logits are alive at a time.
A chunk has at most 512 rows. Where at least 128 fit, the number is rounded
down to a multiple of 64, because a matmul computes 64 rows of output at a
time: by default 320 rows at 49,152 classes and 256 at 151,936, and 110 there
with `--head-memory-mib 128`. Positions without a loss, the prompt of an
example and the padding, do not reach the head at all. The loss and the
gradients are those of the whole computation.
The flag also bounds the `--eval-data` loss, and `eval` takes it too. A larger
value means fewer, larger chunks and more memory. A bound above what the GPU
can bind is lowered to it, the default included.

## Where GPU memory goes: `--memory-report`

`train --memory-report` prints a table of GPU memory by category after the
model loads and after each of the first 3 optimizer steps
(`--memory-report=N` for N steps), and writes the same numbers in bytes to
`OUT/memory_report.json`. Without the flag nothing is printed and training
is unchanged. `pretrain` takes this flag and `--profile` too.

```bash
cargo run -p ferrotensor-cli --release -- train \
  --model ./data/models/SmolLM2-135M --data ./data/alpaca/train.jsonl \
  --out ./data/runs/mem --max-steps 3 --memory-report
```

Each table has two columns: the bytes at the highest point of that phase
(the model load, or one optimizer step of `--batch-size` x `--grad-accum`
sequences) and at the highest point seen so far in the run. The rows:

| Row | What it holds |
|---|---|
| base weights (frozen) | Model weights uploaded when the model is built, split into f16 (linear layers and the frozen embedding table with the default f16 weights), 4-bit (the weights `--q4-weights` selects, by default the decoder-block projections) and f32 (norms, or every weight with `--f32-weights`; the embedding too when it trains) |
| trainable parameters | The LoRA adapters, or the base weights `--train-modules` selects |
| optimizer state | The AdamW moments, two f32 tensors per trainable tensor; with `--optimizer muon`, one momentum buffer for each hidden matrix in place of its two moments |
| activations | Forward outputs and intermediates, kept by the autograd graph until the step's backward is done |
| parameter gradients | Gradients of the trainable parameters |
| backward scratch | Everything else created during backward: gradients of activations and kernel temporaries |
| loss (vocab-sized) | The logits, `d loss / d logits` and the logits' gradient |
| readback staging | Buffers that copy results to the host |
| other | Buffers created outside these phases (e.g. gradient-norm partial sums) |
| pool slack (larger buffers) | Bytes a pooled buffer has beyond what its tensor asked for: the rounding up to a size class, or an idle buffer of a larger class (up to four times) that served the request. The rows above count what the tensors asked for |
| total (live tensors) | The sum of the rows above, which is the bytes of the live buffers |
| pool idle (base cap 128 MiB) | Freed buffers the pool keeps for reuse; still allocated on the GPU. Active-cycle working-set buffers stay pooled across consecutive readback cycles when shapes match; stale buffers untouched for a full cycle, completed earlier-cycle buffers on a new-cycle miss, and buffers at an explicit synchronize or caller-set cap are trimmed down to the base cap shown (see below) |
| total held (live + pool idle) | The highest live plus pool-idle bytes of the phase, and of the run so far |
| freed, awaiting GPU | Buffers Ferrotensor has dropped but wgpu may not have destroyed yet (see below); the highest of the phase and of the run |
| total incl. awaiting GPU | The highest live plus pool-idle plus awaiting-GPU bytes of the phase and of the run: the closest figure to what the GPU holds |

The rows down to pool idle are taken at the moment the live tensors peaked.
The last three are the highest each value reached, so they can come from
other moments and need not add up with the rows above. A second block below
the table splits the moment the total incl. awaiting GPU was highest (its
rows add up), which shows what fills that peak when it is not the moment the
live tensors peaked (`at_total_peak` in the JSON).

A buffer Ferrotensor drops stays on the GPU until wgpu destroys it, which
it does only after the work using it has run and the device is maintained
(on every batch submission and device poll). Kernels are recorded and
submitted in batches, and the host usually records well ahead of the GPU.
Every tensor the pool does not keep (created from host data, or beyond its
cap with pool overflow off), every per-dispatch uniform, dummy and scratch
buffer, the readback copy after the read, and the temporary buffer of a
quantised weight upload stay on the GPU until the batch recorded when they
were dropped has finished; the report counts them as awaiting GPU until
that is known (at a later submission, or at the latest the next wait for
the GPU).

Pool overflow and cycle retention: dropping a buffer frees nothing until the
GPU has finished the work recorded before the drop, so freed tensor buffers
beyond the base cap stay reusable while the GPU runs, and active-cycle
working-set buffers stay pooled for the next cycle so steady-state steps reuse
them and their cached bind groups. On a new-cycle miss, when buffers go
untouched for a full cycle, or on an explicit synchronize, completed buffers
are trimmed down to the base cap (128 MiB by default). Results are the same
either way. Set `FERROTENSOR_POOL_OVERFLOW=0` to drop buffers beyond the cap
as they are freed instead, e.g. to compare the two with `--memory-report`; a
short micro-batch then finds no buffers of a long one to run in.

With `--memory-report`, every point where the report samples (after the
model load, before the first step and after each reported step) waits for
the GPU first, so the numbers are taken with no work in flight. This adds
waits that a run without the flag does not have: it can change timing,
never results. Without the flag there is no added wait.

Below the table: how much of the live bytes the tensors' shapes need
(wgpu rounds every buffer up to 4 bytes, and the pool slack is counted
separately), the bytes held right after the
sample (live, pool idle, awaiting GPU), and the 10 largest live buffers at
the phase peak with their category, dtype and shape.

The report counts only buffers Ferrotensor allocated through wgpu, so it is
lower than `nvidia-smi` or Activity Monitor. Not counted: the driver's
context and its allocator's blocks, alignment and slack, compiled
pipelines, shaders and bind groups, the staging copies wgpu makes for
uploads (released every 256 MiB of uploads), and buffers of the
`ferrotensor` tensor API. A buffer is
counted under the phase that created it; the logits, the loss gradient and
the parameter gradients are moved to their own rows when the trainer knows
what they are, and the phase peak is corrected for that move.

## Where step time goes: `--profile`

`train --profile` counts the GPU work of every optimizer step. After the
run it prints the step with the median wall time and writes the same
numbers to `OUT/profile.json` (times in seconds, counts as
`<name>_per_step`). Counting adds a few atomic adds per op and no waits for
the GPU, so it does not change results. `--memory-report` waits for the
GPU in the first steps it reports, so leave it off when profiling.

```text
profile: median of <steps> optimizer steps by wall time
  step wall time             <ms> ms
  waiting on the GPU         <ms> ms
  in readbacks               <ms> ms
  recording dispatches       <ms> ms
  encoding passes            <ms> ms
  in queue submit            <ms> ms
  creating pool buffers      <ms> ms
  in device polls            <ms> ms
  other host work            <ms> ms
  GPU first to last stamp    <ms> ms
  GPU idle between kernels   <ms> ms
  dispatches                 <count> /step
  compute passes             <count> /step
  bind groups                <count> /step
  uniform buffers            <count> /step
  uniform bytes              <bytes> /step
  submits                    <count> /step
  device polls               <count> /step
  synchronizes               <count> /step
  forced synchronizes        <count> /step
  upload bytes               <bytes> /step
  readbacks                  <count> /step
  readback bytes             <bytes> /step
  pool buffers created       <count> /step
  pool buffers reused        <count> /step
  empty dispatch floor       <ms> ms (<n> dispatches x <us> us, one-element add)
```

The host times are measured only under `--profile` (the context counts
them from the first step; without `--profile` each place costs one relaxed
load). `recording dispatches` is the time to prepare each dispatch (bind
group lookup or creation, uniform buffers) before it is queued; `encoding
passes` is the time to write the queued dispatches into compute passes;
`in queue submit` is `finish` and `queue.submit`, in which wgpu also runs
its device maintenance; `creating pool buffers` is the time in
`create_buffer` for requests no idle buffer served. `in device polls` is
inside the waits as well as outside them, so it is not part of the sum.
`other host work` is the step wall time minus recording, encoding, submit,
pool creation and the wait for the GPU: the data loader, the autograd graph
and the optimizer's host code. `GPU first to last stamp` and `GPU idle
between kernels` come from the timestamps (zero without them): the first is
the GPU time from the first to the last timestamp of each submission, the
second the part of it between one dispatch's end and the next one's start.
The empty dispatch floor is the wall time of one add of two one-element
tensors, measured after the run from 2,048 of them in one submission,
times the dispatches of the step: the cheapest the step's dispatch count can
be on that context.

On an adapter that gives each dispatch its own pass for timestamps (Apple
GPUs), the timestamps change the host times. `FERROTENSOR_PROFILE_KERNEL_TIMES=0`
keeps `--profile` but writes no timestamps, so the host times are those of
a normal run; the kernel table is then empty.

The values in angle brackets are placeholders. Step time minus the time
waiting on the GPU is roughly the time the host spends recording work;
waiting includes the wait inside each readback, and forced synchronizes
are the waits that free upload staging memory every 256 MiB of uploads.
Up to 8 consecutive dispatches share one compute pass, which a copy or a
submit ends early;
device polls are the polls made while waiting for the GPU (each submit
also runs wgpu's device maintenance).

### GPU time by kernel

When the adapter has timestamp queries, `--profile` also times every
kernel dispatch on the GPU and prints, after the totals, a table of the
median step sorted by GPU time:

```text
profile: kernel timestamps before and after each dispatch, inside passes of up to 128 dispatches
profile: GPU time by kernel in that step
  kernel                                       dispatches       GPU ms   share
  <kernel>                                          <n>         <ms>     <%>
  ...
  sum of kernel times <ms> ms; waiting on the GPU <ms> ms
```

`profile.json` gets `kernel_timing`, `kernel_gpu_seconds_per_step` and a
`kernels` array of `name`, `dispatches_per_step` and
`gpu_seconds_per_step`, longest first. A kernel is named by its WGSL entry
point; matmul also by layout (`a@b`, `a@bT` for `b` transposed, `aT@b` for
`a` transposed) and a size class. `matmul_blocked` (the 64x64-tile kernel)
uses `m<=4` (few rows), `min dim<=64` (LoRA-rank shapes), and otherwise
fewer (`out<1M`) or at least (`out>=1M`) 2^20 output elements;
`matmul_blocked_h` reads f16 weights and `matmul_blocked_q4` 4-bit weights.
`matmul_thin` and `matmul_thin_h` (f16 weights) run products whose output
has at most 64 rows (`m<=64`) or, with f32 `b`, at most 64 columns
(`n<=64`, such as LoRA `x @ A`). A one-row product `a@b` runs as `matvec`,
`matvec_h` or `matvec_q4` instead, one-query attention as
`flash_attention_decode_split` (with `flash_attention_decode_reduce` after it
when the keys fill more than one chunk), or as `flash_attention_decode` for
the shapes the split kernels refuse, and greedy picks as `argmax_rows`; in
`generate --profile` these make up most of the decode table.

`generate --profile` prints the same table for the prefill (one pass over
the prompt) and per decode token (the mean of the one-token passes), and
with `--json` adds a `profile` object: `kernel_timing`, `prefill`
(`gpu_wait_seconds`, `kernel_gpu_seconds`, `kernels` of `name`,
`dispatches`, `gpu_seconds`) and `decode` (`tokens`,
`gpu_wait_seconds_per_token`, `kernel_gpu_seconds_per_token`, `kernels` of
`name`, `dispatches_per_token`, `gpu_seconds_per_token`).

`kernel_timing` says how the timestamps were taken. `inside_passes`
writes one before and one after each dispatch, inside the usual passes of
up to 128 dispatches. `pass_boundaries` is for adapters that cannot write
timestamps inside a pass (Apple GPUs among them): each dispatch then gets
its own pass, timed at its start and end, so compute passes and wall
times differ from a run without `--profile`. It is `null`, with one line
on stderr and an empty `kernels` array, when the adapter has no timestamp
queries; `ferrotensor info` shows which mode an adapter supports. The
timestamps are read back at the waits the step already makes; nothing
waits for them, and without `--profile` no timestamps are written.

A timestamp records when the GPU reached that point of its work, so a
kernel's time includes the barrier wgpu puts before it, and the sum over
kernels leaves out time the GPU sat idle between dispatches and
submissions. The table attributes GPU time to kernels; it is not an exact
budget. Its sum is printed next to the time the host waited for the GPU.
The wait leaves out GPU work done while the host was still recording, so
the sum can be above it; a sum far below it points at idle gaps rather
than at any one kernel.

## A standalone model: `merge`

`merge` folds a LoRA adapter into the base weights and writes a model
directory that loads without `--lora`, here and in Hugging Face
Transformers:

```bash
cargo run -p ferrotensor-cli --release -- merge \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --out ./data/models/SmolLM2-135M-sft
```

Every adapted weight becomes `W + alpha / rank * (A B)^T`, computed in f32
and stored in the base's dtype (F32, F16 or BF16); every other tensor is
copied byte for byte into one `model.safetensors`, also when the base is
sharded. `config.json`, `generation_config.json` and the tokenizer files are
copied unchanged. An adapter on `lm_head` of a model with tied embeddings
(SmolLM2) writes a separate `lm_head.weight` and sets
`tie_word_embeddings` to false, since the embeddings stay as they were.

The merge runs on the host without a GPU and streams: one tensor is read,
changed row by row and written before the next, so host memory stays near
one row plus the adapter instead of the model. `--lora` takes a Ferrotensor
adapter file or a PEFT adapter directory. `--out` must be new or empty.
`--json` prints `{"out_dir", "merged", "copied"}` (tensor counts).
Quantized bases (`quantization` or `quantization_config` in `config.json`,
or `.scales` tensors), files of trained base weights, and adapter tensors
whose base weight is missing or has another shape are refused before
anything is written.

On the A10G run of 16 November 2026, `merge` of the SmolLM2-1.7B adapter wrote
96 merged and 122 copied tensors. `eval` gave 1.0605 on the merged model and
1.0612 with the adapter on the base; the merged weights are rounded to the
base's f16. `chat` gave the same three greedy replies from both
([results](../benchmarks/RESULTS.md#real-hardware-run-16-november-2026)).

## llama.cpp and Ollama: `export-gguf`

`export-gguf` writes a Llama-style model directory, such as a `merge`
output, as one GGUF version 3 file:

```bash
cargo run -p ferrotensor-cli --release -- export-gguf \
  --model ./data/models/SmolLM2-135M-sft --out ./data/SmolLM2-135M-sft.gguf
```

To run the file in Ollama, write a `Modelfile` that holds `FROM ./model.gguf`, then
`ollama create NAME -f Modelfile` and `ollama run NAME`. Ollama picks the chat
template from the file (checked with Ollama 0.40.17).

2-D weights are stored in f16 and 1-D tensors and norms in f32, as
llama.cpp's converter does; `--f32` stores every tensor in f32. The tensor
names, the dimension order, the reordered query and key rows and the
metadata keys follow llama.cpp's `convert_hf_to_gguf.py`. `--lora` adds an
adapter while writing, with the same maths as `merge` (the sum is rounded
once, to the file's type, not first to the base's). The export runs on the host and streams
one row at a time, like `merge`. `--json` prints
`{"out_file", "tensors", "merged"}`.

`--adapter-only` (with `--lora`) writes the adapter alone, as llama.cpp's
`convert_lora_to_gguf.py` writes one, to apply over the model's own GGUF
with llama.cpp's `--lora FILE`:

```bash
cargo run -p ferrotensor-cli --release -- export-gguf --model ./data/models/SmolLM2-360M-Instruct \
  --lora ./runs/sft/lora_adapters.safetensors --adapter-only --out ./data/sft-adapter.gguf
llama-server -m ./data/SmolLM2-360M-Instruct.gguf --lora ./data/sft-adapter.gguf
```

The file holds `general.type` `adapter`, `adapter.type` `lora` and
`adapter.lora.alpha`, and for each adapted weight `<tensor>.lora_a`
(`[rank, in]`) and `<tensor>.lora_b` (`[out, rank]`) in f32, named after
the weight's tensor in the model's GGUF; for `llama` the rows of `lora_b`
of the query and key projections move as the weights' rows do. llama.cpp
adds `alpha / rank * lora_b lora_a` to each weight, which is what the merged
export adds. The adapter holds no positions, so a scaled RoPE or a sliding
window in `config.json` does not stop it, and it carries no activation, so an
activation other than SiLU does not either. A PiSSA adapter (trained on
residual weights the model's GGUF does not hold), an adapter of the
embeddings, one of an `lm_head` tied to them and one with alpha 0 (which
llama.cpp reads as scale 1) are refused with exit code 2: export those
merged. `--json` prints `{"out_file", "tensors", "adapted"}`.

`model_type` `llama`, `qwen2` and `qwen3` are written, each as the llama.cpp
architecture of that name. A `qwen2` file also holds the query, key and value
biases (`blk.N.attn_q.bias` and so on). A `qwen3` file also holds the per-head
query and key norms (`blk.N.attn_q_norm.weight` and
`blk.N.attn_k_norm.weight`) and no biases. Both keep the query and key rows in
the Hugging Face order, which is the order llama.cpp rotates for `qwen2`. No
`qwen3` file of this export has been run in llama.cpp yet: the tests read it
back with their own parser.

The tokenizer must be byte-level BPE with the pre-tokenizer of GPT-2, of
SmolLM or of Qwen2 (llama.cpp `gpt-2`, `smollm` and `qwen2`), or SentencePiece
in the form of TinyLlama's `tokenizer.json`: BPE with byte fallback, no
pre-tokenizer, and a normalizer that puts `▁` in front of the text and turns
each space into `▁` (llama.cpp `llama`). `tokenizer.json` keeps no
SentencePiece scores, so the export gives each token minus one more than the
rank of the first merge that makes it; llama.cpp then merges in the order of
the merge list, as `tokenizers` does. A Metaspace pre-tokenizer is refused: it
leaves out the leading `▁` where llama.cpp puts one, before text that starts
with a space and, with `prepend_scheme` `first`, after a special token. An
existing `--out`, any other
`model_type`, a scaled `rope_scaling` or `rope_parameters` (Llama 3.1 and
later: the training and `generate` paths run it, the GGUF file does not carry it), a sliding window (Qwen2 with `use_sliding_window`: the training and `generate` paths apply it, the GGUF file does not carry it), a `sliding_attention` entry in the `layer_types` of a `qwen3` config, a `hidden_act` other than SiLU (the forward pass also runs `gelu`, `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast` and `relu`; llama.cpp runs a `llama` or `qwen2` MLP with SiLU), any other bias (every bias of a `llama`
or `qwen3` model), a quantized base and tensors without a llama.cpp name (a fused `qkv_proj` or `gate_up_proj`, which the forward pass loads) are refused too,
with exit code 2. The file is written to the GGUF v3 specification.
On the A10G run of 16 November 2026, llama.cpp (commit `9fba51d`, CPU build,
`llama-simple`) loaded the SmolLM2-1.7B file of 218 tensors, and its greedy
completion of "The capital of France is" (" Paris.") matched
`ferrotensor generate`. That compares two tokens of one prompt. `scripts/check_gguf.sh` runs this
comparison; the numbers are in
[benchmarks/RESULTS.md](../benchmarks/RESULTS.md#real-hardware-run-16-november-2026).
For Qwen2.5-0.5B-Instruct the script matched 16 tokens on each of three prompts, with
llama.cpp at `244640b` (CPU build) and `generate` on an NVIDIA H100 NVL.

## One file for every runtime: `pack`

`pack` writes the same model directory as `export-gguf` does, as a FerroPack
file, named `FILE.ft.gguf`: a valid GGUF version 3 file with a Ferrotensor
tail after its data region.

```bash
cargo run -p ferrotensor-cli --release -- pack \
  --model ./data/models/SmolLM2-135M-sft --out ./data/SmolLM2-135M-sft.ft.gguf
```

llama.cpp, Ollama, LM Studio and Lemonade load the file as any GGUF file and
ignore the tail, so `llama-cli -m FILE.ft.gguf` and an Ollama `Modelfile` with
`FROM ./FILE.ft.gguf` work as with an `export-gguf` file. The GGUF part holds
the same tensors, in f16 for 2-D weights and f32 for norms and biases, with
`general.alignment` 16384 and the extra keys `ferrotensor.format`,
`ferrotensor.version`, `ferrotensor.min_reader`, `ferrotensor.tail.offset`,
`ferrotensor.tail.size` and `ferrotensor.tail.hash`.

The tail holds a 64-byte header (`FTPK`), a JSON index and blobs that each
start on a 16 KiB boundary. The blobs are an own `[K, N]` f16 copy of every
linear weight, which is the layout the loader uploads (the transpose of the
Hugging Face `[out, in]` rows, rounded to f16), the bytes of `tokenizer.json`
and `config.json`, and, with `--lora`, the adapter unmerged (f32 tensors and a
`lora.json`). The embedding, the norms and the biases have no second copy: the
index points into the GGUF part. A tied head has no tensor of its own; an
untied `lm_head` is a linear and has a copy. The hash fields are placeholders
that readers ignore. `--lora` keeps the adapter next to the base model, so
llama.cpp and Ollama run the base model; use `export-gguf --lora` for a
merged file. A PiSSA adapter, an existing `--out`, a tokenizer that
`export-gguf` refuses and the other inputs `export-gguf` refuses (such as a
`hidden_act` other than SiLU) exit with code 2. `--json` prints
`{"out_file", "gguf_tensors", "tail_tensors", "tail_bytes", "file_bytes"}`.

### Qwen4 mixture-of-experts models

For a `qwen4_moe` checkpoint `pack` writes a 4-bit pack for models that are
larger than the memory of the machine. The file is a FerroPack file with no
GGUF tensors, so only `ferrotensor_loader::q4pack::Q4Pack` opens it; the
Llama-style reader says so. `--model` takes the model directory as for any
model, and `--hot-map FILE` orders the experts:

```bash
ferrotensor pack --model ./Qwen4-35B-A3B --out qwen4-q4.ft.gguf --hot-map hotmap.json
```

A step-by-step guide for Linux, Windows and macOS, with settings for small
GPUs and the tested machines, is in [docs/qwen4.md](../docs/qwen4.md).
`generate` and `chat` take `--fast` for such a pack: a layer reads only a
few of the experts that are not in memory, and a pass of the model takes up to 4 tokens.
The replies are not those of the exact model; the
[guide](../docs/qwen4.md#fast-mode) has the measured speed and difference.

- Each (layer, expert) is one entry that holds the gate, up and down matrices
  as 4-bit codes with an f16 scale and minimum per group of 64 values (32 or
  16 when 64 does not divide the widths; f16 when none does). The matrices
  start on multiples of 256 bytes and the entry starts on a 16 KiB boundary,
  so one `pread` brings an expert in. The checkpoint can hold the experts as
  one fused tensor per layer or as one tensor per expert; both give the same
  entries.
- The names follow the real `Qwen/Qwen4-35B-A3B` checkpoint (revision
  849378c8): the text model is stored under `model.language_model.`, the
  language-model head is at the top and the draft head for multi-token
  prediction is `mtp.*`. The pack keeps the text-only names
  (`model.language_model.X` becomes `model.X`; `lm_head.weight` and `mtp.*`
  keep their names) and each entry records the checkpoint name. The
  vision tower (`model.visual.*`) is left out, because the runtime is text
  only; the pack JSON lists what was left out and why under `skipped`. The
  `mtp.*` tensors are packed, the fused experts of the draft head as 4-bit
  matrices, and only `--fast` and `--speculate mtp` read them. A checkpoint with
  `model.layers.N` names packs the same way.
- The tokenizer: the repository keeps its standard fast tokenizer in
  `tokenizer-compat/`, and the writer stores `tokenizer-compat/tokenizer.json`
  (and the config and chat template of that folder when the top level has
  none) in the pack tail. A pack made before that holds no `tokenizer.json`;
  `generate` then reads `tokenizer.json` (and `tokenizer_config.json`) from the
  folder next to the pack named after it plus `.tokenizer`, for example
  `qwen4-q4.ft.gguf.tokenizer/`, and says where to look when that is empty.
- `generate --hyper-q4` quantizes the low-rank matrices of the hyper-connections
  (f16 in the pack) to 4 bits when it loads them, which takes about 490 MiB
  off the GPU memory of the 35B model (655 to 190 MiB on an M2 Air run). The
  logits move: on one 16-token greedy prompt the text matched the f16 run for
  3 tokens and then differed. Without the flag they stay f16.
- `--hot-map` is a JSON file `{"layers": [[expert ids, hottest first], ...]}`
  with one list per layer. The experts of a layer are written in that order,
  so the hot ones sit together. A short list is completed with the other ids
  in ascending order; a repeated or out-of-range id is refused.
- The dense weights, the embedding, the language-model head and the n-gram
  table are 4-bit too, in rows that are read one at a time. The router, the
  shared-expert gate, the hyper-connection weights, `in_proj_a`, `in_proj_b`
  and the indexer stay f16 because they are small and decide the routing.
  Norms and other 1-D or 3-D tensors are f32; integer tensors are kept as
  they are.
- The writer reads the safetensors files by memory map and converts a matrix
  in chunks of 16 million values, so its memory is that of the biggest layer
  of fused experts plus 64 MiB, not that of the model.
- `--lora` is refused. `--json` prints `{"out_file", "layers", "experts",
  "expert_bytes", "expert_layout", "tensors", "skipped" (tensors left out),
  "mtp_tensors", "hot_ordered", "file_bytes"}`.

`ferrotensor_loader::expert_store::ExpertStore` serves the experts of a pack
to the GPU from a fixed pool of slots per layer, with the first experts of
each layer's order pinned, and `ferrotensor_loader::admission` sizes that
pool from the free memory, the memory pressure and the swap, refuses a
machine that cannot hold the smallest pool, and tells the run when to shrink
it. The run of a Qwen4 model does not use `ExpertStore` yet: it keeps its own
slot table.

### Run a model from the file

`--model` of `plan`, `finetune`, `train`, `eval`, `generate`, `chat`, `serve`,
`classify-train`, `classify-predict` and `export-adapter` takes a `FILE.ft.gguf`
in place of a model directory.

```bash
ferrotensor generate --model ./data/SmolLM2-135M-sft.ft.gguf --raw --prompt "Hello" --json
```

The config and the tokenizer come from the `config.json`, `tokenizer.json` and
`tokenizer_config.json` blobs of the tail (a file written before the tail kept
`tokenizer_config.json` has no bos token and uses `<|im_start|>`, with a note on
stderr), the embedding, the norms and the biases from the GGUF part, and an
adapter packed with `--lora` is loaded as the adapter of the run (a `--lora`
flag on the command line wins). A frozen f16 linear weight goes to the GPU
buffer from the tail's own `f16_kn` bytes as they are: no widening to f32, no
transpose and no second rounding. Every other mode (trainable weights, 8-bit or
4-bit weights, f32 weights) reads the same tensors through the f32 path.
`pack`, `export-gguf`, `merge`, `q4-report` and `pretrain` need a model
directory and exit with code 2 for a GGUF file.

On one NVIDIA A10G (AWS g5.xlarge, Vulkan, driver 595.112.07) with SmolLM2-1.7B,
`generate --raw --prompt "The capital of France is" --max-new-tokens 1`, which
times the process start, the GPU setup, the load and one token, took a median of
9.62 s from the pack and 16.58 s from the model directory with both in the page
cache (5 runs each in alternating order: 9.59 to 9.66 s and 16.41 to 16.74 s).
With the page cache dropped before each run it took 34.04 s and 33.88 s: the
disk read decides there. `eval` on a fixed 30-example file gave the loss
5.2048297 from both. The pack file is 6.65 GB; the bf16 `model.safetensors` is
3.42 GB.

The loader refuses a file it cannot trust, with exit code 2 and no panic: a
`hash_alg` it does not know, a required layout it does not know, an entry whose
bytes do not fill its shape, a linear weight without an `f16_kn` copy, a
truncated file, a GGUF file with no Ferrotensor tail, and tensors whose shapes
disagree with the `config.json` in the tail.

## Train from scratch: `pretrain`

`pretrain` trains a small Llama-style model from random weights on a text
file, with a byte-level tokenizer or a BPE tokenizer learned from the same
file, and leaves a model directory that `generate --raw` loads. It
is meant for learning and experiments: f32 weights, tied embeddings,
training defaults that are conservative and not tuned, and no claim about
speed or about quality beyond the CI test and the measured runs below.

```bash
cargo run -p ferrotensor-cli --release -- pretrain \
  --data corpus.txt --out ./data/models/tiny
cargo run -p ferrotensor-cli --release -- generate \
  --model ./data/models/tiny --raw --prompt "Once upon a time"
# The same with a 4096-token BPE tokenizer learned from corpus.txt
cargo run -p ferrotensor-cli --release -- pretrain \
  --data corpus.txt --out ./data/models/tiny-bpe --tokenizer bpe --vocab-size 4096
# A model of about 100 million parameters, sizes picked for you
cargo run -p ferrotensor-cli --release -- pretrain \
  --data corpus.txt --out ./data/models/m100 --params 100m \
  --tokenizer bpe --vocab-size 8192
```

In order, it

1. writes `tokenizer.json`. With `--tokenizer byte` (the default) it is
   byte-level: `<pad>` 0, `<s>` 1, `</s>` 2, then byte `b` as token `b + 3`
   (259 tokens), a BPE model without merges over the `ByteLevel`
   characters. Any UTF-8 text encodes to its bytes and decodes back
   exactly; `<s>` in the text stays three bytes. With `--tokenizer bpe` it
   learns a byte-level BPE of `--vocab-size` tokens (default 4096) from
   `--data`, which must be UTF-8: the same 259 tokens at the same ids, then
   one token per merge of the most frequent adjacent pair within the words
   the `ByteLevel` pre-tokenizer cuts each line into, a tie going to the
   pair of lowest ids. The same corpus and size give the same file, every
   text still decodes back exactly, and a `--vocab-size` of 259 or less, or
   more than the corpus has pairs for, exits with 2;
2. writes `config.json` and, in `init/`, the initial model in the Hugging
   Face Llama layout from `--layers` (default 4), `--hidden` (128), `--heads` (4),
   `--mlp-hidden` (4 x hidden) and `--context` (256, written as
   `max_position_embeddings`): norm scales are ones, every other weight is
   drawn from a normal distribution with standard deviation 0.02 by a
   generator seeded with `--seed`, so a seed always gives the same model.
   The head size `--hidden / --heads` must be even and at most 128. The
   embedding table is also the output head: it is trained as one tensor on
   the sum of both gradients and saved once, and `config.json` says
   `tie_word_embeddings`. `--no-tie-embeddings` gives the head weights of
   its own, as earlier versions did. The defaults give 1,082,880 parameters
   (1,116,032 with `--no-tie-embeddings`). `--params SIZE` replaces those four
   flags: it takes `100m`, `1b`, `350M`, `1.5b` or a whole number (`k`, `m`
   and `b` in either case), from 1 million to 2 billion, and conflicts with
   `--layers`, `--hidden`, `--heads` and `--mlp-hidden`; another value, or
   a conflict, exits with 2. The count includes the embedding table, vocabulary
   x width weights, once (twice with `--no-tie-embeddings`), so the vocabulary
   changes the shape. The widths are the multiples of 64 from 128
   to 2048, tried from the one nearest to the cube root of SIZE / 0.1875
   outwards. At each width the head size is 64, the MLP is 8/3 of the width
   rounded to a multiple of 64, and the layer count (at least 2) is the one
   that brings the parameter count closest to SIZE. The first width whose
   count is within 5 percent of SIZE is used. When none is, `pretrain` exits
   with 2 and the message names the nearest count and the smallest count
   that can be built at that vocabulary; a smaller `--vocab-size` lowers it.
   Before training it prints one line,
   for example `98,794,176 parameters: 11 layers, hidden 832, 13 heads, MLP 2240`
   for `--params 100m --vocab-size 8192`;
3. writes `--data` as token ids in `tokens.bin` (little-endian u32,
   newlines kept, the file read once; the BPE tokenizer encodes it line by
   line, as it learned);
4. runs `train --task pretrain --train-modules full` from `init/`:
   every weight and the embedding train in f32 on windows of `--seq-len`
   tokens (default `--context`), with `--lr 1e-3`, `--warmup-steps 100`,
   `--max-steps 2000`, `--batch-size 8`, `--grad-accum 1` and
   `--save-every 500` unless given;
5. writes the trained weights as `model.safetensors`, linears transposed
   back to `[out, in]`. `trained_weights.safetensors` and the training state
   stay in `--out` for `--resume`.

`--resume` keeps the embeddings of the run it continues tied or not, as its
`config.json` says, whatever `--no-tie-embeddings` asks for; a run made before
they were tied goes on with a head of its own.

`--resume` continues a run in the same `--out` from its
`trained_weights.safetensors` and training state; pass the flags of the
first run, with `--max-steps` counting the steps before the resume. A resume
reuses the saved `tokenizer.json` and never learns it again; when its size
differs from what `--tokenizer` and `--vocab-size` ask for, it exits with 2.
Without
`--resume`, an `--out` that already holds `model.safetensors` or `init/` is
refused. A run that stops early (Ctrl-C, SIGTERM, a crash) leaves no
`model.safetensors`, so `generate` refuses the directory and names
`pretrain --resume`; a resume with `--max-steps` at or below the step in
`training_state.json` trains nothing and exports the weights saved at that
step.
`--json` prints every `train` key plus `parameters`, `vocab_size`,
`tokenizer` (`"byte"` or `"bpe"`), `optimizer` (`"adamw"` or `"muon"`),
`precision` (see [Mixed precision](#mixed-precision---precision-f16-mixed))
and `shape` (`layers`, `hidden`, `heads`, `mlp_hidden` and `context` of the
model that was built, also when the four size flags chose it).
`--device`, `--checkpoint-blocks`, `--head-memory-mib`, `--grad-clip`,
`--weight-decay`, `--adam-beta2` and `--log-every` work as in `train`, and
`--seed` also seeds the initial weights; `pretrain --help` lists every flag
and default.

Weight decay applies only to tensors of two or more dimensions: weight
matrices, the embedding table and LoRA matrices. A tensor of one dimension
(an RMSNorm scale, a bias) is no longer decayed, as in nanoGPT and llm.c.
This is a change from earlier versions, which decayed every tensor: it
affects `train`, `finetune` and `pretrain` when `--weight-decay` is above 0
and the run trains norm scales (`--train-modules all`, `norm` or `full`, so
every `pretrain` run), `classify-train` (see below) and library code that
calls `AdamW::new`, whose default weight decay is 0.01. With
`--weight-decay 0` nothing changes, and a LoRA run (`--train-modules lora`)
has no one-dimensional tensor. `--adam-beta2 F` sets AdamW's decay of the
second moment (default 0.999; above 0 and below 1, else exit code 2). Recipes
for language models often use 0.95. With `--optimizer muon` it applies to the
AdamW that updates the tensors Muon leaves out. `--resume` takes beta2 and the
weight decay saved with the optimizer state, so the flags do not change them.

### A chat model from scratch: chat rows

`pretrain --data FILE.jsonl` (or a `.json` array) takes the rows that
`finetune` takes, `{"prompt": ..., "response": ...}` with an optional
`"system"`, and also conversations,
`{"messages": [{"role": "user" | "assistant" | "system", "content": ...}, ...]}`
(an optional system message first, then user and assistant turns in turn,
the last one from the assistant). The result is a normal model directory
that `chat`, `finetune` and `eval` read:

```bash
cargo run -p ferrotensor-cli --release -- pretrain \
  --data rows.jsonl --out ./data/models/tiny-chat --tokenizer bpe \
  --vocab-size 2048 --context 128 --seq-len 128 --layers 4 --hidden 256 --heads 4 \
  --batch-size 32 --max-steps 488 --lr 1e-3 --warmup-steps 50
cargo run -p ferrotensor-cli --release -- chat \
  --model ./data/models/tiny-chat --max-new-tokens 40
```

- The tokenizer holds `<|im_start|>` and `<|im_end|>` as single ids, the last
  two of the vocabulary (259 and 260 for the byte-level tokenizer, 2046 and
  2047 at `--vocab-size 2048`; the count includes them). With `--tokenizer
  bpe` the merges are learned from the text of the rows, role words and line
  breaks included, with the two markers left out.
- Every row is rendered as `finetune` renders it (one source of code), and a
  conversation as `chat` renders a running conversation: `<|im_start|>role`,
  a line break, the text, `<|im_end|>`, a line break, for each message. The
  rendered rows are packed one after the other into windows of `--seq-len`
  tokens. At `--vocab-size 2048` the frame of one prompt and one response is
  9 tokens, and each further message adds 5.
- The loss mask is written as `loss_mask.bin` (one byte per token) next to
  `tokens.bin`. `--loss-on response` (the default) puts the loss on the
  response tokens and the closing `<|im_end|>`, on every assistant turn of a
  conversation; `--loss-on all` puts it on every token. `--loss-on` with a
  text file exits with 2, and `--json` adds `loss_on`.
- A `.jsonl` file is read line by line in two passes: the first checks every
  row and counts the words for BPE, the second renders and writes the token
  files, so the size of the file does not set the memory use. A `.json` array
  is read whole, on both passes. `finetune` still reads only prompt and
  response rows: a `messages` row exits with 2.
- Rows are recognised by the first record: an object with `prompt` or
  `messages`. Every other file, whatever its extension, is read as text, as
  before: a `.json` file with `["hello"]` trains on those nine bytes. When the
  first record is an object with neither key, one note on stderr says that
  the file is read as plain text. A first record that starts with `{` goes to
  the row reader, so a broken first line exits with 2 and names the line. A
  `.json` file that does not parse (a trailing comma, say) exits with 2 and
  the parser's message, and a `.json` or `.jsonl` file with no record (blank
  lines, `[]`) exits with 2 with "holds no usable examples".
- One UTF-8 byte order mark at the start of the file, which editors on Windows
  write, is skipped, for rows and for text alike.
- `--resume` reuses the saved `tokenizer.json` and encodes the rows again
  into `tokens.bin` and `loss_mask.bin`.

Measured on one NVIDIA A10G (shared AWS g5.4xlarge, Vulkan), data of 47,993
rows (1,284,502 tokens), BPE vocabulary 2048, context 128, batch 32:

| Model | Steps | Loss on | Train seconds | Loss first to final |
|---|---:|---|---:|---|
| 4 x 256, 4 heads (5,245,184 parameters) | 488 | response | 15.0 | 4.9394 to 0.2007 |
| 4 x 256, 4 heads | 488 | all | 15.5 | 4.8232 to 0.6020 |
| 6 x 320, 5 heads (11,145,280 parameters) | 977 | response | 55.4 | 4.7215 to 0.1636 |
| 6 x 320, 5 heads | 977 | all | 55.3 | 4.5808 to 0.5060 |

The final loss with `--loss-on all` is higher because the prompts are in it.
Scale check on the same machine: 811,618 conversations of 4 to 10 messages
(500,000,712 bytes of `.jsonl`), `--tokenizer bpe --vocab-size 8192
--context 512 --layers 2 --hidden 64 --heads 2 --batch-size 4`, 2 steps:
reading and counting 105.2 s, learning the merges 3.1 s, encoding 177.8 s,
105,534,774 tokens (`tokens.bin` 422,139,096 bytes, `loss_mask.bin`
105,534,774 bytes), peak resident memory 2.35 GB.

### Which `--params` presets have run

Only `100m` has run, with each head. The run with a head of its own was made
before embeddings were tied; `--no-tie-embeddings` picks its shape. The shapes
are the ones `--params` picks at vocabulary 8192.

Default (tied):

| `--params` | Shape | Parameters | Run |
|---|---|---:|---|
| 10m | 4 layers, hidden 384, 6 heads, MLP 1024 | 10,227,072 | not yet run |
| 100m | 11 layers, hidden 832, 13 heads, MLP 2240 | 98,794,176 | 20 steps on one NVIDIA L4 (23,034 MiB, Vulkan): f32, batch size 8, sequence length 512, a 22 MB text file with `--tokenizer bpe --vocab-size 8192`; measured peak 4,369 MiB, loss 9.16 to 5.90 |
| 350m | 19 layers, hidden 1216, 19 heads, MLP 3264 | 348,621,120 | not yet run |
| 1b | 28 layers, hidden 1728, 27 heads, MLP 4608 | 1,017,544,896 | not yet run |
| 2b | 40 layers, hidden 2048, 32 heads, MLP 5440 | 2,024,966,144 | not yet run |

With `--no-tie-embeddings`:

| `--params` | Shape | Parameters | Run |
|---|---|---:|---|
| 10m | 2 layers, hidden 384, 6 heads, MLP 1024 | 9,832,320 | not yet run |
| 100m | 10 layers, hidden 832, 13 heads, MLP 2240 | 97,248,320 | 20 steps on one NVIDIA A10G (23,028 MiB, Vulkan): f32, batch size 8, sequence length 512, a 22 MB text file with `--tokenizer bpe --vocab-size 8192`; measured peak 4,158 MiB, loss 8.23 to 5.86 |
| 350m | 19 layers, hidden 1216, 19 heads, MLP 3264 | 358,582,592 | not yet run |
| 1b | 27 layers, hidden 1728, 27 heads, MLP 4608 | 995,865,408 | not yet run |
| 2b | 39 layers, hidden 2048, 32 heads, MLP 5440 | 1,991,538,688 | not yet run; refused on a 24 GB card (see below) |

Two shapes near the 350m and 1b sizes, each with a head of its own, ran on one A10G of an AWS g5.4xlarge, in
f32 at sequence length 512 for 50 steps on the same kind of text file. They are
not the presets. A shape of 369,685,440 parameters (32 layers, hidden 960,
batch size 4) had a measured peak of 10,652 MiB. A shape of 1,031,700,672
parameters (28 layers, hidden 1728) had a measured peak of 18,749 MiB at batch
size 1. At batch size 2 it stopped after 24 steps with a wgpu Out of Memory
panic and exit code 101; with `--checkpoint-blocks` batch size 2 ran, with a
measured peak of 17,946 MiB.

A tied shape that is not a preset (10 layers, hidden 832, vocabulary 16,384,
97,248,320 parameters) ran 300 steps at sequence length 256 on the L4, with
measured peaks of 3,024 MiB in f32 and 3,273 MiB with `--precision f16-mixed`.

### The memory check

Before it reads `--data`, `pretrain` counts the least GPU memory the model
needs: four f32 copies of every weight (the weight, its gradient and the two
AdamW moments, 16 bytes per weight). `--optimizer muon` keeps one moment for
each decoder projection, which is 12 bytes for those weights.
`--precision f16-mixed` adds an f16 copy, 2 bytes, of each decoder
projection and of the output head. With tied embeddings the table is the
head: it is counted once, and its f16 copy is the head's. Activations, the batch and temporary
buffers come on top, so a run that passes the check can still run out of
memory. When the count is larger than a known memory budget (a flag, the
`nvidia-smi` total or the share of system RAM of a GPU that shares it),
`pretrain` exits with 2 and the message names the needed MiB, the budget,
where the budget came from and the largest `--params` preset that fits. The
budget is read as in `plan` and `finetune`:
`--memory-mib`, else `--vram-mib`, else 60% of the system RAM on a GPU that
shares it, else the `nvidia-smi` total on an NVIDIA GPU, else an assumed
4,096 MiB. An assumed budget never refuses and never changes a run: `pretrain` keeps
the settings that the flags and defaults ask for, prints one note on stderr
that names `--vram-mib` and `--memory-mib`, and leaves the plan keys out of
its `--json` object. `plan --task pretrain` on an assumed budget exits 0 and
reports the same settings, with `fits` as computed. `--force` trains anyway. With no GPU adapter and no
budget flag there is no budget to compare with, and the check is skipped.

### The memory plan

With a known budget, `pretrain` also estimates the peak GPU memory of the
run it was asked for (the weights, gradients and optimizer state, the
activations kept for the backward pass, the logits, and the buffer pool; the
`estimate_pretrain` function of the CLI crate holds the formula) and adds a
margin for the memory that Ferrotensor does not track: 15% on a Vulkan GPU
with memory of its own, 25% on every other backend and on a GPU that shares
system RAM, plus 400 MiB, plus a quarter of the gradient bytes when they are
over 512 MiB.

- When the settings that the flags and defaults give (`--batch-size` 8,
  `--grad-accum` 1, no checkpointing unless `--checkpoint-blocks`) fit, nothing
  changes.
- When they do not fit and none of `--batch-size`, `--grad-accum` and
  `--checkpoint-blocks` is given, the plan lowers the micro-batch and raises
  the accumulation so that the sequences per optimizer step stay the same,
  and turns on block checkpointing only when micro-batch 1 still does not fit.
  An optimizer step covers the same number of sequences under every split,
  also across the end of a pass over the data, and each sequence counts with
  its own mean over its supervised tokens. The sums run in another order, so
  the losses can differ in the last digits.
- A given `--batch-size`, `--grad-accum` or `--checkpoint-blocks` is kept, and
  the plan fills in the rest. A given batch size or accumulation fixes the
  micro-batch, and the plan only adds checkpointing. A given
  `--checkpoint-blocks` keeps checkpointing on and leaves the micro-batch free,
  so the plan may still lower it.
- When nothing fits a known budget, `pretrain` exits with 2 before it reads
  `--data`. The message names the budget the smallest configuration needs,
  the largest `--params` preset that fits, and a shorter `--seq-len` when one
  fits. When a given `--batch-size` or `--grad-accum` is the reason, because
  the run fits without it, the message names the flag and the settings that
  fit. When a new run is tied and the same `--params` fits with
  `--no-tie-embeddings`, the message says so, with the count and the budget it
  needs. `plan --task pretrain` prints the same text. `--force` trains the
  smallest configuration anyway.
- One stderr line says what was chosen, and after the run another line gives
  the estimated and the measured peak. With `--json` the object gains
  `chosen`, `grad_accum`, `budget_mib`, `estimated_peak_mib` and `fits`.

The estimate is fitted to 13 runs of five shapes at 512 tokens on one NVIDIA
A10G, ten without checkpointing for the fit and three with it as a check. On
those runs it is at most 5% below and at most 10% above the measured peak.
Other sequence lengths, other GPUs and Muon are not in the fit. Those runs had
an output head of their own; for tied embeddings the estimate takes the head's
weights out. No tied run is in the fit; one was checked against it, the tied
`100m` preset in f32 on an NVIDIA L4, where the estimate was 6.0% above the
measured peak. At vocabulary 8192 the tied
`--params 1b` shape has 28 layers to the untied shape's 27, and with
`--precision f16-mixed` it needs a budget of 23,375 MiB, more than the 23,028
MiB of an A10G, where the untied one needs 22,868 MiB.

Measured on one NVIDIA A10G (23,028 MiB, Vulkan), 10 December 2026, corpus of
2.1 MB, byte-level BPE of 8,192 tokens, `--context 512 --seq-len 512`, with a
head of its own (add `--no-tie-embeddings` to repeat a row):

| Command | Result |
|---|---|
| `pretrain --params 1b --max-steps 40`, no batch flags | micro-batch 1 x accumulation 8, no checkpointing; estimated peak 18,125 MiB, measured 18,039 MiB (-0.5%); 1,361 tokens per second |
| the same with `--memory-mib 12000` | exit 2: the weights, gradients and optimizer state alone need 15,196 MiB |
| `pretrain --params 2b` | exit 2: they need 30,389 MiB against 23,028 MiB |
| `pretrain --params 100m --max-steps 60` | batch 8 as asked; 17.78 s and the same loss (5.8705) before and after the planner, three runs each |

### Mixed precision: `--precision f16-mixed`

`--precision f32` (the default) changes nothing. With `--precision f16-mixed`
the master weights and the optimizer state stay f32, and every linear weight
of the decoder blocks and the output head (seven matrices per block, plus the
head) also gets an f16 copy. The matmuls of the forward pass and of the input
gradient read the copy. The weight gradient is the product of the f32 input
and the output gradient dY, and it lands on the f32 master. On a Vulkan NVIDIA
GPU with 16x16 f16 cooperative matrices it runs on the cooperative-matrix
kernel: the input is read as stored and rounded to f16, dY is rounded to f16
once into a temporary copy, and the sum is f32. By default only that kind of
device runs it (the allowlist leaves out DX12), so Metal, DX12 and Vulkan
without those matrices use an f32 product. With `FERROTENSOR_EXPERIMENTAL=1`
any adapter that offers 16x16 f16 matrices with 32-wide subgroups, DX12
included, runs it as well; Metal uses 8x8 matrices, so it stays f32. After every
optimizer step the copies are written again from the masters on the GPU, and
a resume or a weight load does the same. Products and sums in every matmul,
attention and norm are f32. With tied embeddings the head's copy is a copy of
the embedding table, written again after every step like the others; the
lookup reads the f32 table. The norm scales and the
activations stay f32, so the activation memory does not shrink.

The loss scaler (`GradScaler`) runs with the loss scaled by 65536: the loss
gradient is scaled, the gradients are unscaled in the same read that
computes the clip, and a step whose gradient norm is not finite is skipped,
halves the scale and leaves the weights and the optimizer state unchanged.
The scale doubles after 2,000 clean steps, up to 2^24, and does not go below 1.
The activations and the gradients are stored as f32, but a matmul on the
cooperative kernel rounds its operands to f16, and dY is one of them in the
weight gradient (the input gradient rounds it too). So the scaler does two
jobs here: it keeps dY below 65504, and it lifts small gradients into the range
that f16 keeps. After scaling, the smallest nonzero magnitude that survives
is 2^-24 (5.96e-8, the smallest f16 subnormal): a dY entry of at most 2^-25
(2.98e-8) becomes 0 and does not reach the weight gradient, and an entry
below 6.1e-5 (2^-14) keeps fewer than 11 significant bits. Seen from the
gradient the optimizer step uses, an entry is lost when its magnitude is at
most 2^-25 divided by the scale: 4.5e-13 at 65536 and 1.8e-15 at 2^24. A dY
above 65504, an infinity or a NaN is not clamped: the f16 copy holds an
infinity, the weight gradient is not finite, the overflow is counted in
`loss_scaler.f16_overflows`, and the step is skipped like any other overflow.
The cast of dY makes an f16 copy of the size of dY (K by N, 2 bytes an
entry): 128 MiB (134 MB) for the output head at 8,192 tokens and a vocabulary
of 8,192, 32 MiB for a 2,048-wide projection. The copy is live only during
the product and then stays in the buffer pool, so the memory a run holds
rises once by the largest copy.
A finite weight above 65504 is stored as 65504 in the weight copy (that store
saturates), so a weight cannot become an infinity there. AdamW and Muon both
see the unscaled f32 gradients.

`--resume` needs the precision of the first run (the other one exits with 2).
`--json` adds `precision` and, for `f16-mixed`, `f16_tensors` (15 for the two
blocks of the CI model) next to `loss_scaler`. The tests compare the matmul
and its two gradients with an f64 product on weights rounded by the `half`
crate, one step of the mixed model with an f32 step, 30 steps of both, an
injected overflow, and a resume. No run has measured the step time, the
memory or the loss curve against `f32` on a real GPU.

### Muon: `--optimizer muon`

`--optimizer adamw` (the default) updates every trained tensor with AdamW.
`--optimizer muon` (also written `--optim muon`) updates the 2-D hidden weight
matrices with Muon and every other trained tensor with AdamW: the embedding
table, the output head (the same tensor when tied), the norm scales and every
other tensor of one dimension (AdamW does not decay those). In a Llama-style
model the matrices are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
`up_proj` and `down_proj` of each block. The split reads the shape and the parts
of the parameter's name (embedding, norm, router, gate, head, classifier,
convolution or LoRA factor stay with AdamW), never the model's name. `pretrain`
takes it, and so do `train` and `finetune` when they train base weights
(`--train-modules` other than `lora`). A run that trains no hidden matrix, as a
LoRA run does, exits with code 2.

The step is that of Keller Jordan's implementation,
[`muon.py`](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
(commit `f98f1ca`), for each matrix:

1. the momentum is `m = 0.95 * m + g` (his is 1 - 0.95 times this one, which
   the norm below removes), and the update is the Nesterov one,
   `u = g + 0.95 * m`. 0.95 is `--muon-momentum` (at least 0, below 1), and
   with `--no-muon-nesterov` the update is `m` itself;
2. `u` is divided by its Frobenius norm plus 1e-7 and passed through five
   Newton-Schulz iterations, `X = a X + (b A + c A A) X` with `A = X X^T`
   (or `A = X^T X` and the product on the other side, whichever `A` is
   smaller) and `(a, b, c) = (3.4445, -4.7750, 2.0315)`. It runs on the GPU in
   f32 with kernels of its own: matrices of one shape go through it together,
   up to 64 MiB of scratch at a time, no transpose is written, and Muon reads
   nothing back from the GPU. A matrix at least twice as long as it is wide
   goes through the same iterations on the Gram matrix `A` of its shorter side
   and is multiplied by the collected factor after the third and the fifth;
3. the weight is multiplied by `1 - rate * weight_decay` when the decay of the
   matrices (`--muon-weight-decay`, else `--weight-decay`) is above 0, then
   changes by `-rate * sqrt(max(1, out / in)) * O`, where `O`
   is the orthogonalised update and `in` and `out` are the two sides of the
   matrix.

`rate` is `--muon-lr`, 0.02 by default as in the reference. With `--optimizer
muon`, `--lr` is the rate of the AdamW side and defaults to 3e-4; the schedule
scales both rates by the same factor, which is read against `--lr`, so `--lr`
must be above 0 (else exit code 2). 0.02 is the reference's rate for training
from random weights. Both rates matter: compare a few values of `--muon-lr` and
`--lr` on a held-out set, above all when fine-tuning trained weights. The
iteration count and the coefficients are fixed. The run prints how many matrices
Muon took and how many tensors stayed with AdamW.

A matrix keeps one momentum buffer (4 bytes per weight) where AdamW keeps two
moments (8 bytes). The iteration's scratch buffers are released after the step.
All of Muon is f32 (WGSL has no bf16); with `--precision f16-mixed` it updates
the f32 weights and the f16 copies follow. Muon has no flat step, so the
global-norm clip is applied to one tensor at a time. `--resume` needs the optimizer of the
first run (the state of the other one exits with 2) and continues the momentum
buffers and the AdamW moments bit for bit, with the saved value of
`--muon-momentum`. The rates, the Nesterov form and the decay come from the
flags, so pass the same `--lr`, `--muon-lr`, `--no-muon-nesterov` and
`--muon-weight-decay` again.

The samples hold 4.0 bytes of host memory per token of the corpus: the token
ids once, shared by every copy of the data set, plus one byte per token of
the loss mask with chat rows (counted from the sizes of the
structures by a unit test on an NVIDIA A10G machine, not timed; the model, the
tokenizer and the batches come on top). GPU memory is the f32 weights, their gradients
and the optimizer state plus activations: with AdamW two moments (16 bytes
per parameter in all); with `--optimizer muon` the hidden matrices keep one
momentum buffer instead (12 bytes per parameter of those matrices), and the
Newton-Schulz scratch during the step. `plan --task pretrain` estimates memory
for `pretrain` (see [Planning a pretraining run](#planning-a-pretraining-run-plan---task-pretrain)).
Not included: document boundaries (the corpus is one stream).

The CI test trains a tiny tied model (2 layers, hidden 64, 4 heads, context 64,
147,968 parameters) on one sentence repeated 100 times, on software Vulkan
(llvmpipe): with `--lr 3e-3`, `--warmup-steps 20` and 150 steps the logged
training loss was 4.06 at step 25 and 0.0149 at step 150 (uniform guessing is
ln 259 = 5.56), and greedy `generate --raw` continued "the quick brown" with
" fox jumps". This shows the path learns; it says nothing about quality on real
text. The exported directory gives the same eval loss as the trained weights it
came from. CI also checks that a `pretrain` export loads in Transformers with
the loss `eval` reports, within 1e-3.

On one NVIDIA A10G (16 November 2026, byte-level tokenizer, a 1 MB English text
file built from the Alpaca training examples) the defaults (1,116,032
parameters, 2,000 steps) took the loss from 4.5239 at the first logged step to
1.2271 in 51.1 s, peaking at 431 MiB; 8 blocks, width 384 and 6 heads
(19,079,808 parameters, 3,000 steps) went from 3.5511 to 0.7507 in 385.1 s,
peaking at 1,672 MiB. `generate --raw` from both produced English-like text,
and `--resume` at the saved step trained 0 steps and exported. `--tokenizer bpe`
was not run on that machine
([results](../benchmarks/RESULTS.md#real-hardware-run-16-november-2026)).

## Sample from a model: `generate`

`generate` stops with exit code 2 when the prompt encodes to no tokens or is
longer than the model's `max_position_embeddings`. When the prompt fits but
the prompt plus `--max-new-tokens` does not, it lowers the number of new
tokens to what fits and says so on stderr. A model without a
`max_position_embeddings` entry is not checked.

Without `--raw` the prompt is wrapped in the tokenizer's chat template (see
[`chat`](#talk-to-a-model-chat); ChatML when none is detected), and the reply
also ends at the template's end-of-turn token when the tokenizer has it,
whatever EOS the config names; with
`--raw` it ends at the tokenizer's EOS, the config's `eos_token_id` (one id
or a list) or `<|endoftext|>`. The stats line on stderr gives the prompt and
new token counts, the prefill time (running the prompt) and the decode speed,
which counts the one-token forward passes after the prompt and leaves the
prefill out; `--json` reports them as `prefill_seconds` and
`tokens_per_second` (null when no such pass ran).

`--speculate ngram` (with `--draft-tokens N`, default 8) lets greedy decoding
with a KV cache check guessed tokens: the drafter looks up the last 3, 2 or 1
tokens of the prompt and the reply so far earlier in that text and guesses the
tokens that followed, one pass of the model checks the guesses, and the ones
that equal the model's own picks are kept. The tokens are those of decoding one
token per pass, up to rounding in the kernels that run more than one row, and
a text that repeats takes fewer passes than tokens. `--json` reports
`draft_tokens_proposed` and `draft_tokens_accepted`, both 0 without the flag;
the stats line adds them when guesses were made. A run with a temperature or
with `--no-kv-cache` says on stderr that it cannot use the flag and decodes as
usual. `tokens_per_second` still counts the tokens picked after the first.

Each decode step runs one token through the model. Its linear layers use a
matrix-vector kernel (f32, f16 and 4-bit weights) and its attention a kernel
whose threads split the cached keys, instead of the kernels training uses
for many rows. Greedy decoding (`--temperature 0` or `--top-k 1`) picks the
token on the GPU and reads back only its id, 4 bytes per step; other
sampling reads the logits back and samples on the host as before.

## Talk to a model: `chat`

`chat` holds a multi-turn conversation with a base model or, with `--lora`,
a fine-tuned one. In a terminal (stdin and stdout are both terminals, and
neither `--json` nor `--plain` is given) it opens a full-screen chat, described
next. Otherwise it reads one user message per line of stdin and streams each
reply as it is generated, as the rest of this section describes. A `qwen4_moe`
model always uses this line chat, in a terminal too, and `--plain` is accepted
there and changes nothing:

```bash
cargo run -p ferrotensor-cli --release -- chat \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --system "Answer in one sentence."
```

`/reset` clears the conversation, and `/exit`, `/quit` or the end of input
ends it. After each reply stderr gets the same line `generate` prints (prompt
tokens, new tokens, prefill time, decode speed). `--temperature`, `--top-k`,
`--top-p`, `--seed` and `--max-new-tokens` work as in `generate`. Without
`--max-new-tokens` a reply gets at most 128 new tokens, or half of the model's
positions when that is fewer, in every mode but `--fast` (a model trained from
scratch can have 128 positions, and 128 new tokens would leave no room for a
question). With `--fast` it gets at most half of `--context`. A
value you give is used as it is: when the conversation does not fit next to
it, `chat` exits with code 2. A model with 256 positions or more keeps 128.

Each turn encodes the whole conversation in the chat template: the system
message, then the user and assistant turns, then the assistant header (Mistral
writes the system message before the last user message and has no header). The KV cache
is kept across turns, so each turn processes only the new tokens: the new
message in the template, then the reply. When the conversation and
`--max-new-tokens` no longer fit the model's `max_position_embeddings`
(from `config.json`), the oldest exchanges are dropped, the system message
is kept, and stderr says so once; the cache then keeps only the start the
trimmed conversation shares with it and runs the rest. A single message
that does not fit alone is an error (exit code 2). A model without a
`max_position_embeddings` entry is not trimmed.

`generate`, `chat` and `train --sample-prompt` keep the KV cache in f16: two
values per 32-bit word, each rounded to nearest even as it is written, and
attention still adds in f32. The cache takes half the bytes of an f32 one.
Rounding changes each stored key and value by at most 2^-11 of its size when
that size is from 2^-14 to 65504. Smaller values are f16 subnormals with a
fixed step of 2^-24 and lose more precision, and a finite value above 65504 is
stored as 65504 with its sign. Logits differ slightly, and a greedy token at a
near tie can differ. `--f32-kv-cache` (a flag of `generate`, `chat` and
`train`, where it applies to `--sample-prompt`) keeps the cache in f32. A layer
whose head size is not a multiple of 4 or is above 128, or whose query head
count is not divisible by its KV head count, keeps f32 either way (groups with
more than 8 query heads per KV head are split into equal parts of at most 8
query heads), and so does every layer on a device whose adapter lacks the f16
loads in shaders (wgpu's `SHADER_F16_IN_F32` downlevel flag).

The chat template is picked from the special tokens of the tokenizer:

| Template | Tokens the tokenizer must have | End of a turn |
|---|---|---|
| ChatML (SmolLM2, Qwen2) | `<\|im_start\|>`, `<\|im_end\|>` | `<\|im_end\|>` |
| Llama 3 | `<\|start_header_id\|>`, `<\|end_header_id\|>`, `<\|eot_id\|>` | `<\|eot_id\|>` |
| Zephyr | `<\|user\|>`, `<\|assistant\|>`, `</s>`, and no `<\|end\|>` | `</s>` |
| Mistral v0.3 | `[INST]`, `[/INST]`, `<s>`, `</s>` | `</s>` |

For Llama 3, Zephyr and Mistral the prompt starts with exactly one
beginning-of-text token. The Llama 3.1 and 3.2 templates also write a system
header with "Cutting Knowledge Date" and "Today Date"; ferrotensor does not, so
its prompt is not equal to theirs. The published TinyLlama-Chat and Zephyr
tokenizers hold `<\|user\|>` as plain text, not as a token, and are not detected.
Phi-3 ends its turns with `<\|end\|>` and is not supported. For a tokenizer
with none of these, `chat` exits with 2, and `generate --raw` takes a prompt
verbatim.

Input can be piped, which is how scripts and the tests drive it. With
`--json` each reply is one JSON object per line on stdout,
`{"reply", "prompt_tokens", "cached_tokens", "new_tokens", "tokens_per_second", "prefill_seconds", "draft_tokens_proposed", "draft_tokens_accepted"}`
(`cached_tokens`: prompt tokens taken from the cache, not run again, so the
prefill runs only the rest; the draft counts are those of `--speculate ngram`,
which `chat` takes as `generate` does), and the
streamed text goes to stderr.

### The full-screen chat

The start screen shows the name over an input box. A message goes with
Enter; the reply streams in below it, with one grey line under it that names
the model, the seconds and the tokens per second. The line under the input
shows the model, the adapter, the context use (`ctx 65/8192`, red above 90
percent) and the last speed. The footer has `ctrl+p commands` and, while a
reply runs, a spinner with `esc interrupt`.

| Key | What it does |
|---|---|
| Enter | send the message |
| Shift+Enter, Alt+Enter, Ctrl-J | add a new line (Shift+Enter needs a terminal that reports it) |
| Esc, then Esc again | stop a streaming reply; the first press asks for the second |
| Ctrl-C | clear the input; stop a streaming reply; quit when pressed twice on an empty input |
| Ctrl-D | quit |
| Up, Down | walk the input history |
| PageUp, PageDown, mouse wheel | scroll the conversation |
| `/` or Ctrl-P | list the commands |

The commands are `/help`, `/clear`, `/system TEXT`, `/compare` (only with
`--lora`), `/stats`, `/save FILE` (the conversation as Markdown) and `/quit`.
`/compare` answers each message twice in a new conversation: first with the
base model (blue bar), then with the adapter (orange bar). It loads the base
model next to the adapter the first time, which takes extra GPU memory. The
screen counts the weights of two copies (f16, as `plan` does) against the same
GPU memory budget as `plan` less its 15% margin. When they do not fit it
shows one red line, loads nothing and the session goes on without
`/compare`. When the size of the GPU memory is only a guess (a discrete GPU
that `nvidia-smi` cannot read) the check is skipped and the load is tried; if
the driver then runs out of memory, wgpu panics, the screen restores the
terminal and `chat` ends with code 101 as in the exit-code table of
`AGENTS.md`.

Known limit: on a console without bracketed paste (the legacy Windows
console), the screen still opens, but a pasted line break arrives as Enter and
sends the message.

The screen draws in 24-bit colour, 256 colours or 16 colours by `COLORTERM`,
`WT_SESSION` (Windows Terminal) and `TERM`, and without colour when `NO_COLOR`
is set. It works from 80 by 24 columns and follows a resize. The terminal is restored on exit, on an error
and on a panic. An error is one red line in the conversation. Text from the
model, from the keyboard or a paste, and names, paths and error messages are
cleaned before they are drawn: a control character (an escape sequence, DEL, a
C1 character) or a bidirectional override becomes a visible mark (U+FFFD, the replacement character) and a
tab becomes four spaces, so that no reply can drive the terminal. Piped input,
`--json` and `--plain` keep the line protocol described above, byte for byte.

## Serve a model over HTTP: `serve`

`serve` loads one model once and answers the OpenAI chat completions API on a
local port, so an editor, an agent or `curl` can use it:

```bash
cargo run -p ferrotensor-cli --release -- serve \
  --model ./data/models/SmolLM2-135M \
  --lora ./data/runs/sft/lora_adapters.safetensors \
  --port 8080
```

It prints `listening on http://127.0.0.1:8080` to stderr once the model is
loaded. A request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Name a fruit."}], "max_tokens": 32}'
```

With `"stream": true` the reply is a stream of server-sent events: `data:`
lines with `chat.completion.chunk` objects (a first chunk with the role, then
the text as `delta.content`, then a chunk with the `finish_reason`) and a
last line `data: [DONE]`. `"stream_options": {"include_usage": true}` adds a
chunk with the token counts before `[DONE]`.

| Endpoint | Answer |
|---|---|
| `POST /v1/chat/completions` | A `chat.completion` object with `choices[0].message`, `finish_reason` (`stop`, `length` or `tool_calls`) and `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`), or the event stream. |
| `GET /v1/models` | The one loaded model: the name of its directory, or the id as given. |
| `GET /health` | `{"status": "ok"}`, also while a reply is being generated. |

A request takes `messages` (roles `system`, `user` and `assistant`; `developer`
counts as `system`; `content` is a string or an array of `text` parts; the last
message must be a `user` message), `max_tokens` or `max_completion_tokens`,
`temperature` (0 to 2), `top_p` (0 to 1), `seed`, `stop` (a string or up to four
strings), `stream` and `stream_options`. `top_k` is an addition to the OpenAI
API. A field that is left out takes the value of the flag of the same name
(`--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`). `model`
is ignored, since one model is loaded. `n` above 1, images and log
probabilities are not supported. `tools` depend on the model, see
[below](#tools-in-a-request).

The prompt is the chat template of `chat`, and the KV cache is kept across
requests, so shared prefixes and earlier turns run only the new tokens (after a
multi-client batch, a lone client on the single-conversation cache re-reads its
prompt on its first solo turn). Attention-only models serve multiple requests
concurrently over a paged KV cache (up to 256 queued, 512 open connections;
single active requests use the contiguous fast path; `--cache-gb GB` sets the
paged budget and is rejected on `qwen4_moe`); other models fall back to one
request at a time (16 queued, 64 open connections) and log why at startup. When
the GPU refuses memory, fewer conversations run at once, and the server tries
for more again after some time. A server that runs one request at a time answers
that request with a 500 and goes on. With `qwen4_moe` it then loads the model
again, and requests get a 503 while there is no memory for that. A stop string
ends the decoding as soon as it appears, and the text before it is the reply. A
client that goes away ends the decoding: a streamed reply notices it at the next
write (a write that stalls for 5 seconds counts as gone), a reply that is not
streamed checks the connection every 16 tokens, and a request whose client left
while it waited in the queue is skipped. A client that closes only its sending
side after the request counts as gone too, so keep the connection open until the
answer arrives (`curl` does).

On a GPU with 16x16 cooperative matrices, a prompt of a client that is alone runs
on the pages when more than 4,096 of its tokens are missing in the contiguous
cache and the model's heads do not have 64 values. What the pages would read again
of a kept conversation counts against that. With Qwen3-8B on an H100 NVL,
18,000 tokens then take 7.0 s to the first word in place of 40.7, and each token
of the reply takes 1.3 ms more.

`--max-tokens-cap N` (default 2048) cuts `max_tokens` and
`max_completion_tokens` to at most `N`, whatever the request asks for.
`--max-context N` (default 4096) is the context length of a model whose
`config.json` has no `max_position_embeddings`; with that value or the one of
the config, a conversation that leaves no room for one reply token gets a 400
with the code `context_length_exceeded`, so the prompt of one request is never
longer than the context. `--request-timeout SECS` (default 300) limits the time
one reply may take to generate: when it runs out the reply ends where it is,
with the finish reason `length` (the OpenAI API says `length` for output that
was cut off), and a streamed reply still ends with its finish chunk and
`[DONE]`. The time a request waits in the queue does not count, and the prompt
is not interrupted once it runs.

Errors have the OpenAI shape, `{"error": {"message", "type", "param", "code"}}`,
with the status 400 (a bad request), 403 (a `Host` or `Origin` that is not
local), 404 (an unknown path), 405 (the wrong method, with an `Allow` header),
413 (a body over 1 MiB), 415 (a chat request that is not `application/json`),
500 or 503. The HTTP side reads a request line, headers and a body with a `Content-Length`; a
chunked request body gets a 411. Each connection answers one request and
closes (`Connection: close`).

The server has no authentication. It listens on `127.0.0.1` unless `--host`
says otherwise, and with any other address it prints a warning to stderr:
everyone who can reach the port can use the model. `--port 0` picks a free
port. A port that is already in use exits with code 2 before the model loads,
as does a model without a chat template that `chat` supports.
`--f32-kv-cache` and the model flags work as in `chat`.

### Tools in a request

`tools`, `tool_choice` (`auto` or `none`), `parallel_tool_calls`, assistant
messages with `tool_calls` and messages with the role `tool` work for every
model whose own chat template has a form for tools. The template is tried at the
start with a test tool, and the line `tools:` on stderr says whether the model
takes them. The prompt is the one that `apply_chat_template` of transformers
makes; with `tool_choice` `none` it has no tools, and no call is read.

| Checked with the template of | A call in the reply |
|---|---|
| Qwen2.5 and Qwen2.5-Coder, Qwen3, Granite 4.1, SmolLM3 | JSON between `<tool_call>` and `</tool_call>` |
| Llama 3.2 | JSON alone, one call in a turn |
| Qwen4 | `<function=NAME>` between the same tags |

Any other template with one of these forms works the same way. A template
without a form for tools, or with another one (Mistral's `[TOOL_CALLS]`), gets a
400 with the reason.

- JSON without tags is a call for all but Qwen4 when it starts a line or a code
  block, names a tool of the request and has only the keys of a call; a list of
  such objects is as many calls. Qwen2.5-Coder writes its calls that way. So a
  reply that only shows how a call would look is read as a call, and a call in
  the middle of a line stays text.
- A `<tool_call>` in a thought is text, unless the reply ends with it and the
  thought was never closed, as Qwen3 writes in later turns. Then it is a call,
  it goes out at the end of the reply, and `</think>` is written before it.
- A stream sends text at once and a call when it is whole: first a piece with
  `index`, `id` and the name, then one with the arguments. While a call is held
  back, a comment goes out every 5 seconds. After a `<tool_call>` that is never
  closed the rest of the text waits for the end of the reply. A stop string
  counts in the text and not inside a call.
- A call that is no valid JSON or not whole comes back as the text that it was.
  When `max_tokens` or the time limit ends a reply, the `finish_reason` is
  `length`, also behind a whole call.
- The arguments are valid JSON, but they are not checked against the schema of
  the tool, also with `"strict": true`.
- `tool_choice` `required` or with a function gets a 400, because the server
  cannot hold a model to a call. With `"parallel_tool_calls": false` the reply
  ends after its first call.
- The template of SmolLM3 leaves the calls of earlier turns out of the prompt;
  the model sees only the answers.
- Llama 3.2 ends a call with `<|eom_id|>`, at which the server does not stop. A
  whole call ends the reply; after a broken one the model writes on.
- A whole number beyond 64 bits in a tool or in an earlier call is a rounded one
  in the prompt. In a reply the arguments are the text of the model.

### Web pages cannot use the server

A web page in the browser of the person who runs `serve` can send requests to
`127.0.0.1`. Three checks keep such a page out, and the server sends no
`Access-Control-Allow-*` header, so a browser never lets a page of another
origin read an answer. First, the `Host` header must name the server:
`localhost`, `127.0.0.1`, `[::1]` or the bound address, with the bound port
(without a port, 80). This stops DNS rebinding, where a page's own name is
pointed at `127.0.0.1`. Any other `Host` gets a 403, and so does a request
without one. When `--host` is not a loopback address, every `Host` is taken,
because clients use the name or address of the machine. Second, an `Origin`
header, which browsers add to cross-site requests, must be a `http` or `https`
origin on `localhost`, `127.0.0.1`, `[::1]` or the bound address, else 403; this
holds for every `--host`. Third, a chat request needs `Content-Type:
application/json` (parameters such as `; charset=utf-8` are fine), else 415. A
page can send `text/plain` or a form without asking first, but a request of
type JSON from another origin needs a CORS preflight, and the server never
approves one (an `OPTIONS` request gets 403 or 405). A command-line client sends
no `Origin`, so `curl` with `-H 'Content-Type: application/json'` is not
affected.

### Limits of this server

- A GPU device loss, or a panic in the GPU code, ends the whole server
  process: the model runs on the main thread and nothing restarts it. The limits
  above bound the size of the prompt (it must fit the context, which is the
  one in `config.json` when it has one, so a model with a long context accepts
  a long prompt) and of the reply (`--max-tokens-cap`). A supervisor such as
  `systemd` or `docker --restart` can restart the process.
- Control tokens inside user text and inside the answer of a tool are tokenized
  as special tokens: a ChatML message that contains `<|im_start|>system` can open
  a new turn of its own, as with other servers. Do not give the server to users
  whose messages you must keep from posing as the system, and take such tokens
  out of a tool's answer when it holds text from the web.
- There is no authentication and no limit per client; one client can fill the
  queue.
