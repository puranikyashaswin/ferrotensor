# AGENTS.md

Ferrotensor trains, fine-tunes and runs language models on your own GPU: a Rust
framework for tensors, autograd and LoRA fine-tuning of small language models,
through wgpu and hand-written WGSL kernels (Vulkan, Metal or DX12). The `ferrotensor` command (crate
`ferrotensor-cli`) plans, trains, evaluates, samples and merges LoRA adapters
for Llama-style models such as SmolLM2, TinyLlama and Qwen2, and trains a small
model from scratch with a byte-level or a learned BPE tokenizer. One A10G run
of the commands, with the numbers, is in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md#real-hardware-run-16-november-2026).

## Install

```bash
cargo install ferrotensor-cli   # Rust 1.88+; the binary is `ferrotensor`
ferrotensor info --check --json # the GPU wgpu uses, and a kernel self-check
```

From a checkout, replace `ferrotensor` with `cargo run -p ferrotensor-cli --release --`.

On Linux, install the C linker and the Vulkan packages first, and take Rust
1.88+ from [rustup](https://rustup.rs) (Ubuntu's apt `rustc` is older):

```bash
sudo apt-get install -y build-essential pkg-config libvulkan1 mesa-vulkan-drivers
```

Without `build-essential`, `cargo install` stops with ``error: linker `cc` not found``.
`mesa-vulkan-drivers` includes the software Vulkan driver for a machine with no
GPU; NVIDIA cards use NVIDIA's own driver. `vulkaninfo --summary` (package
`vulkan-tools`) lists the Vulkan devices. The full note and the machine that
checked it are in the [README](README.md#on-linux).

A model is a Hugging Face checkpoint directory with `config.json`,
`tokenizer.json` and `*.safetensors`. `--model` also takes a Hugging Face model
id that is already in the cache (`hf download HuggingFaceTB/SmolLM2-135M`, then
`--model HuggingFaceTB/SmolLM2-135M`); an existing directory of that name wins.
Only `finetune` downloads an id that is not cached, by running `hf download`;
every other command exits with 2. On Ubuntu, get `hf` with `sudo apt-get install -y pipx`,
`pipx install "huggingface_hub[cli]"` and `pipx ensurepath`.

## The one-command path

```bash
ferrotensor data raw.jsonl raw.json --out data --json      # invalid rows, exact and near duplicates out, split: data/train.jsonl and data/eval.jsonl
ferrotensor plan --model DIR --json                       # what fits this GPU
ferrotensor finetune --model ORG/NAME --data rows.csv --hold-out 200 --json # download, check, plan, train, merge into outputs/run/merged, write its model card
ferrotensor chat --model outputs/run/merged --json < questions.txt
ferrotensor finetune --model DIR --data train.jsonl --no-merge --json # the adapter only
ferrotensor eval --model DIR --data val.jsonl --lora outputs/run/lora_adapters.safetensors --json
ferrotensor chat --model DIR --lora outputs/run/lora_adapters.safetensors --json < questions.txt
ferrotensor serve --model DIR --lora outputs/run/lora_adapters.safetensors --port 8080  # OpenAI chat API on localhost
ferrotensor merge --model DIR --lora outputs/run/lora_adapters.safetensors --out outputs/merged --json
ferrotensor export-gguf --model outputs/merged --out model.gguf --json  # for llama.cpp and Ollama
ferrotensor pack --model outputs/merged --out model.ft.gguf --json  # the same GGUF plus a Ferrotensor tail
ferrotensor generate --model model.ft.gguf --raw --prompt Hello --json  # --model takes the pack file too
ferrotensor pretrain --data corpus.txt --out outputs/tiny --json  # from random weights; generate --raw loads it
ferrotensor pretrain --data corpus.txt --out outputs/tiny-bpe --tokenizer bpe --vocab-size 4096 --json  # BPE learned from the corpus
ferrotensor pretrain --data corpus.txt --out outputs/m100 --params 100m --tokenizer bpe --vocab-size 8192 --json  # sizes picked for about 100M parameters
ferrotensor pretrain --data rows.jsonl --out outputs/tiny-chat --tokenizer bpe --vocab-size 2048 --context 128 --json  # a chat model from scratch, on the rows `finetune` takes; then `chat --model outputs/tiny-chat`
ferrotensor pretrain --data corpus.txt --out outputs/tiny-muon --optimizer muon --json  # Muon on the hidden matrices, AdamW on the rest
ferrotensor train --model DIR --data train.jsonl --train-modules all --optimizer muon --json  # Muon on the hidden matrices
ferrotensor pretrain --data corpus.txt --out outputs/tiny-mixed --precision f16-mixed --json  # f32 weights, f16 copies for the matmuls, dynamic loss scale
```

To run the GGUF file in Ollama, write a `Modelfile` that holds `FROM ./model.gguf`,
then `ollama create NAME -f Modelfile` and `ollama run NAME`. Ollama takes the chat
template from the file (checked with Ollama 0.40.26).

`export-gguf` writes `model_type` `gpt2`, `llama`, `mistral`, `phi3`, `qwen2` and
`qwen3`; `pack` writes the same without `gpt2` and `phi3`.
A model with a sliding attention window (`mistral`, `phi3`, and `qwen2` with
`use_sliding_window`) gives a file that handles fewer tokens than the model: the
file ends at the window, for example 2047 tokens where Phi-3-mini-4k handles 4096,
because llama.cpp and Ollama do not apply the window and would answer differently
beyond it. Both programs cap the context at the file's length, also when `-c` or
`num_ctx` asks for more. `llama-server --override-kv` lifts the cap, and beyond the
window the answers are then not the model's. `scripts/check_gguf.py` compares a
file with Ferrotensor by token ids in both programs.

A `.ft.gguf` file from `pack` can stand in for the model directory in `--model` of
`plan`, `finetune`, `train`, `eval`, `generate`, `chat`, `serve`, `classify-train`,
`classify-predict` and `export-adapter`: the config, the tokenizer and an adapter
come from its tail, and a frozen f16 linear is uploaded from the tail's `f16_kn`
copy. `pack`, `export-gguf`, `merge`, `q4-report` and `pretrain` need a directory
and exit with code 2 for a GGUF file; a pack that is hostile or does not match its
`config.json` also exits with 2.

`chat` and `serve` use the model's shipped Jinja chat template
(`chat_template.jinja` or `tokenizer_config.json`) when present, and otherwise
need a built-in template they know: ChatML (SmolLM2, Qwen2), Llama 3, Mistral
with `[INST]` tokens (v0.3), or `<|user|>`, `<|assistant|>` and `</s>` when the
markers are tokens (the published TinyLlama and Zephyr tokenizers hold them as
plain text and are only handled through their shipped Jinja template).
`finetune`, `train` (`--task sft` and `--task dpo`), `eval` and `generate`
format with the same template, falling back to ChatML when none is shipped or
detected. `generate --raw` works with any model.

In a terminal (stdin and stdout both terminals, no `--json`, no `--plain`) `chat`
opens a full-screen chat (Enter sends, Esc twice stops a reply, `/` or Ctrl-P lists
the commands); piped input, `--json` and `--plain` keep the line protocol below.
A `qwen4_moe` model always uses the line chat, in a terminal too, and `--plain` is
accepted there and changes nothing.
Without `--max-new-tokens`, `chat` replies with at most 128 new tokens or half of the
model's positions, whichever is fewer, in every mode but `--fast`, where it is half of
`--context`; a value you give stays strict and exits with 2 when the message cannot fit
next to it. `--fast` is for a `qwen4_moe` pack in `generate` and `chat`: it writes
replies faster and less exactly, and `docs/qwen4.md` has the measured difference.

`serve` loads one model with such a chat template once and answers the OpenAI chat completions
API with the standard library only: `POST /v1/chat/completions` (`messages`,
`max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `seed`, `stream`; a
stream is server-sent events that end with `data: [DONE]`), `GET /v1/models`
and `GET /health`. It listens on `--host 127.0.0.1` and `--port 8080` (`--port
0` picks a free one), prints `listening on http://ADDR` to stderr when the model
is loaded, and warns on stderr when `--host` is not a loopback address, because
the server has no authentication. Attention-only models batch concurrent
requests over the paged KV cache (reusing shared prefixes and earlier turns,
sized from free GPU memory or `--cache-gb`, with up to 256 waiting and 512 open
connections, and a single-conversation fast path when alone); models that cannot
run paged (such as conv-block or `qwen4_moe`) fall back to one request at a time
(up to 16 waiting, 64 open connections) and print one line at startup saying so.
Errors are `{"error": {"message", "type"}}` objects with
the status 400, 403, 404, 405, 413, 415, 500 or 503. A body over 1 MiB gets 413
and a chunked request body 411; every connection closes after one answer. A
request is refused with 403 when its `Host` header does not name the server
(`localhost`, `127.0.0.1`, `[::1]` or the bound address, with the bound port;
any `Host` is taken when `--host` is not a loopback address) or when it has an
`Origin` header that is not a loopback origin, and a chat request is refused with
415 unless its `Content-Type` is `application/json` (parameters such as
`; charset=utf-8` are fine). No CORS headers are sent. `--max-tokens-cap N`
(default 2048) cuts `max_tokens`, `--max-context N` (default 4096) is the
context length of a model whose `config.json` has none, and a prompt that
leaves no room for one reply token gets 400. `--request-timeout SECS` (default
300) ends a reply that takes longer with the finish reason `length`. A client
that goes away is noticed before its request starts and while it generates, and
the model stops. Sampling flags give the defaults of a request that sets none.
`serve` has no `--json`.
See [ferrotensor-cli/README.md](ferrotensor-cli/README.md#serve-a-model-over-http-serve).

`finetune` writes into `--out` (default `outputs/run`): `lora_adapters.safetensors`,
its `.state.json` and `.state.safetensors` for `--resume`, `metrics.jsonl`,
`training_state.json` and `merged/`, the merged model with its model card
`README.md` and the licence files of the base. `merged/` appears when it is
whole; until then it is `merged.partial`, which a later run deletes. A `merged/`
that an earlier `finetune` wrote is replaced. `--no-merge` leaves it out. stderr
has one line per stage: `[1/6] download`, `check`, `plan`, `train`, `merge`,
`[6/6] card` (`[n/4]` with `--no-merge`). `--hold-out ROWS` measures the loss on
rows of `--data` that are not trained on; without it and `--eval-data` the card
and `eval_loss_after` have no held-out loss.

`finetune` and `train` save the adapter of the last step. With `--eval-data` and
`--eval-every N`, `--keep-best` saves the adapter of the step with the lowest
held-out loss instead, and `--patience K` stops the run after K evaluations in a
row without a new lowest loss. Use them on small data sets, where the loss is
lowest long before the last step. The kept adapter carries its step and loss in
its metadata, and every state file records them with the count for `--patience`;
`--resume` with `--keep-best` takes the best from the adapter file (the state
record only adds the count when they agree), so the run keeps the best of all
its parts. An adapter without these values starts the best empty. `--save-every` and Ctrl-C write
`lora_adapters.last.safetensors` beside the adapter, which holds the best step.
See
[ferrotensor-cli/README.md](ferrotensor-cli/README.md#keep-the-best-adapter---keep-best-and---patience).

## Data format

- SFT (default `--task sft`): `.jsonl`, one `{"prompt": ..., "response": ...}`
  object per line with an optional `"system"`, or a `.json` array of them.
  Loss is on response tokens only; prompts are wrapped in the tokenizer's chat
  template (ChatML when none is detected) unless `--no-chat-template`.
  `{"instruction": ..., "input": ..., "output": ...}` rows (`input` optional)
  are read too. So is `.csv` (RFC 4180, UTF-8), whose first line names the same
  columns and no others: `prompt`, `response`, optional `system`, or
  `instruction`, optional `input`, `output`.
- Pretraining (`--task pretrain`): `.txt` lines, a `.json` array of strings or
  token ids, or packed little-endian `u32` tokens in `.bin`. A `.bin` may come
  with a loss mask, one byte per token, through `--loss-mask FILE`: only the
  tokens whose byte is 1 are loss targets.
- Chat rows for `pretrain --data` (`.jsonl`, or a `.json` array): the rows of
  the SFT format above, or `{"messages": [{"role": "system" | "user" |
  "assistant", "content": ...}, ...]}` with an optional system message first,
  then user and assistant turns in turn, ending with an assistant turn. Each row
  is rendered as `finetune` and `chat` render a ChatML model, ChatML around every message,
  and the rows are packed one after the other. The tokenizer holds
  `<|im_start|>` and `<|im_end|>` as its last two ids. `pretrain` writes the
  loss mask as `loss_mask.bin` next to `tokens.bin`: the default
  `--loss-on response` puts the loss on the response and its closing
  `<|im_end|>` (every assistant turn of a `messages` row); `--loss-on all`
  puts it on every token. `finetune` reads only prompt and response rows, not
  `messages`. Rows are recognised by the first record, an object with `prompt`
  or `messages`; any other file is read as text. A first record that starts
  with `{` but is not valid goes to the row reader (exit 2, with the line); a
  `.json` file that does not parse, or a file with no record, exits with 2.
  A `.jsonl` file is read line by
  line, in two passes (check and count, then encode), so its size does not set
  the memory use; a `.json` array is read whole, on both passes. One UTF-8 byte order mark at the
  start of the file is skipped.
- Multiple choice (`--task choices`, `eval` only): `.jsonl`, one
  `{"id": ..., "context": ..., "choices": [...]}` object per line. No chat
  template. See
  [Multiple choice](ferrotensor-cli/README.md#multiple-choice-eval---task-choices).
- Prompts to answer (`--task generate`, `eval` only): `.jsonl`, one
  `{"id": ..., "context": ...}` object per line with an optional `"until"`
  (stop texts) and `"max_new_tokens"`. No chat template. See
  [Written answers](ferrotensor-cli/README.md#written-answers-eval---task-generate).
- Preferences (`--task dpo`, with `train` and `eval`): `.jsonl`, one
  `{"prompt": ..., "chosen": ..., "rejected": ...}` object per line with an
  optional `"system"`, or a `.json` array of them. Wrapped in the chat template
  as for SFT unless `--no-chat-template`. `--dpo-beta` (default 0.1) is the
  temperature of the loss. DPO trains LoRA adapters only: the reference is the
  frozen base with the adapter off, so no second copy of the weights is kept.
  `--batch-size` counts pairs; a forward pass holds at most 4 pairs, and a
  larger batch runs in several passes.

## JSON output

With `--json`, stdout carries exactly one JSON object when the command ends;
progress and human text go to stderr. A float that was never measured (NaN)
is `null`. On an error stdout carries `{"error": "<message>"}` instead.

| Command | Keys |
|---|---|
| `plan` | `adapter`, `backend`, `device_type`, `budget_mib`, `budget_source`, `model`, `parameters`, `chosen`, `estimated_peak_mib`, `margin`, `fits`, `train_command`, `notes`; without `--model` the per-model keys are in a `models` array; with `--task pretrain` the plan for `pretrain`: `task`, `parameters`, `shape`, `chosen` (`batch_size`, `seq_len`, `precision`, `checkpoint_blocks`), `grad_accum`, `budget_mib`, `estimated_peak_mib`, `needed_budget_mib`, `margin`, `fits`, `train_command`, `notes`, and no `model` key |
| `finetune` | `chosen` (`batch_size`, `seq_len`, `rank`, `precision`, `checkpoint_blocks`), `grad_accum`, `budget_mib`, `estimated_peak_mib`, `fits`, then every `train` key, then `base_model` (hub id, or the name of the directory), `revision` (the commit; null when the model did not come from the hub), `data_sha256`, `merged` (the merged model directory, or null), `model_card` (its `README.md`, or null) and, only when `merged` is null, `not_merged` (why) |
| `train` | `steps`, `first_loss`, `final_loss`, `eval_loss_before`, `eval_loss_after` (null without `--eval-data` or `--hold-out`), `measured_peak_mib`, `seconds`, `out_dir`, `adapter` (null on ranks above 0, which save nothing), and with `--keep-best` only, `best_step` (the step whose adapter was saved), `best_eval_loss` (its held-out loss) and `stopped_early` (true when `--patience` ended the run before the last step; `steps` still counts the steps that ran and `eval_loss_after` is the loss after the last of them), and with `--q4-weights` only, `q4_weights` (`modules`, `skip`, `group`, `tensors`: the 4-bit selection and how many tensors it stored at 4 bits), and with `--q8-weights` only, `q8_weights` (`tensors`: how many tensors it stored at 8 bits), and when the cooperative-matrix kernels run only, `loss_scaler` (`scale`, `skipped_steps`, `f16_overflows`: the dynamic loss scale at the end, the optimizer steps it skipped on overflow, and the matmul workgroups that clamped an input past the f16 range), and with `FERROTENSOR_AUTOTUNE` on in that setting only, `autotune` (`mode`, `seconds` spent on trials, `shapes_tuned`, `shapes_cached`, `shapes_open`, `shapes_settled_at_end`, `budget_exhausted`, `cache_file`), and with `--task dpo` only, `rewards_chosen` and `rewards_rejected` (`dpo_beta` times the log-ratio of the policy to the reference, the mean over the pairs of the last logged window), `reward_accuracy` (the share of those pairs whose chosen reward is above the rejected one) and `dpo_beta`; `first_loss`, `final_loss` and the eval losses are then DPO losses; a `train`, `finetune` or `pretrain` run that SIGTERM or SIGUSR1 stopped after saving has, in place of all of these, only `preempted` (`SIGTERM` or `SIGUSR1`), `step` (optimizer steps done), `saved` (the file it wrote) and `resume` (how to continue) |
| `eval` | `examples`, `tokens`, `loss`, `perplexity`, `seconds`, `f16_overflows` (staging threads of the cooperative-matrix kernels that went past the f16 range, which made an example run again on the f32 kernels; 0 when none did; absent with `--task dpo`); with `--task dpo`, `examples` counts pairs, `loss` is the DPO loss, `perplexity` is absent, and `rewards_chosen`, `rewards_rejected`, `reward_accuracy` and `dpo_beta` are the means over the whole file; with `--task choices`, instead of one object, one per item and line: `id` (as in the data) and `choices`, per answer `logprob` (the sum over its tokens), `greedy` and `tokens`; with `--task generate`, also one per item and line: `id`, `text`, `prompt_tokens`, `new_tokens` and `stopped` (`text`, `token` or `length`) |
| `generate` | `text`, `prompt_tokens`, `new_tokens`, `tokens_per_second` (decode speed: tokens picked after the first per second of decode time, prompt time left out; null when none were), `prefill_seconds` (time to run the prompt), `kv_cache`, `f16_overflows` (as for `eval`, for the pass over the prompt), `draft_tokens_proposed` and `draft_tokens_accepted` (guessed tokens that went into a pass with `--speculate`, and the ones that were the model's own pick; both 0 without it), and with `--profile` only, `profile` (`kernel_timing`, `prefill` and `decode`: see [GPU time by kernel](#gpu-time-by-kernel---profile)) |
| `generate` (a `qwen4_moe` model) | `text`, `prompt_tokens`, `new_tokens`, `token_ids`, `tokens_per_second`, `prefill_seconds`, `prefill_chunk` (prompt tokens that went through a layer together; 1 is token by token), `expert_slots` (per layer, on the GPU, when the run ended), `slot_resizes` (how often the pool changed its size; 0 with `--expert-slots N`), `slot_sizes` (the slots per layer in order, the start first), `experts` (per layer), `expert_hits`, `expert_misses`; with `--fast` also `fast`: `weight_late` and `weight_left_out` (the share of the routing weight whose experts were added a layer late or not at all), `mb_read_per_token` and `passes` (`rows`, `passes`, `tokens`, `tokens_per_pass`, `ms_per_pass`, `ms_gpu_wait_per_pass`, `ms_drafts_per_pass`, and for the guesses of the `head` and those by `copy`: `passes`, `ran`, `judged` and `right` per depth) |
| `chat` (a `qwen4_moe` model) | the `chat` keys, then `prefill_chunk`, `experts_per_token`, `expert_slots` (per layer, after the reply) and `slot_resizes` (during this turn); with `--fast` also `fast`, as for `generate` |
| `chat` | one object per reply, each on its own line: `reply`, `prompt_tokens` (the whole conversation), `cached_tokens` (prompt tokens taken from the KV cache of earlier turns, not run again), `new_tokens`, `tokens_per_second`, `prefill_seconds`, `f16_overflows`, `draft_tokens_proposed` and `draft_tokens_accepted` (as for `generate`; with the kept cache the prefill runs only the uncached tokens) |
| `merge` | `out_dir`, `merged` (tensors with the adapter added), `copied` (tensors copied byte for byte) |
| `export-gguf` | `out_file`, `tensors` (tensors in the GGUF file), `merged` (tensors with the `--lora` adapter added; 0 without it); `context_length` (the tokens the file handles: the model's, or its sliding attention window when that is shorter); with `--adapter-only`, `adapted` (the weights the adapter changes, each written as a `lora_a` and a `lora_b` tensor) in place of `merged` and `context_length` |
| `pack` | `out_file`, `gguf_tensors` (tensors in the GGUF part), `tail_tensors` (own copies and adapter tensors in the tail), `tail_bytes`, `file_bytes`, `context_length` (the tokens the GGUF part handles: the model's, or its sliding attention window when that is shorter; Ferrotensor still reads the full `config.json` from the tail) |
| `pretrain` | every `train` key, then, when a memory budget is known, `chosen` (`batch_size`, `seq_len`, `precision`, `checkpoint_blocks`), `grad_accum`, `budget_mib`, `estimated_peak_mib` (the plan's estimate of the peak, to compare with `measured_peak_mib`) and `fits`; then `parameters`, `vocab_size` (259 for the byte-level tokenizer, `--vocab-size` for BPE), `tokenizer` (`"byte"` or `"bpe"`), `loss_on` (`"response"` or `"all"` for chat rows; absent for text) and `optimizer` (`"adamw"` or `"muon"`), `precision` (`"f32"` or `"f16-mixed"`), `shape` (`layers`, `hidden`, `heads`, `mlp_hidden`, `context` of the model built; `--params SIZE` picks the first four, otherwise `--layers`, `--hidden`, `--heads` and `--mlp-hidden` set them) and, with `--precision f16-mixed` only, `f16_tensors` (the weights that have an f16 copy); `loss_scaler` (`scale`, `skipped_steps`, `f16_overflows`) is present when a loss scaler ran |
| `data` | `rows_read`, `invalid`, `exact_duplicates`, `near_duplicates`, `dropped_language` (0: there is no language filter), `dropped_length`, `written_train`, `written_eval` (the seven after `rows_read` add up to it), `kind` (`"rows"` or `"documents"`), `invalid_reasons` (a count per reason: `not_utf8`, `not_json`, `not_an_object`, `unknown_shape`, `missing_field`, `not_text`, `empty`, `bad_conversation`, `long_conversation`, `other_kind`, `broken_text`, `wrong_columns`), `first_invalid` (the first 20: `file`, `line` or `item`, `reason`), `too_short`, `too_long`, `exact_clusters`, `near_clusters`, `blank_lines`, `files` (`path`, `rows`), `skipped_files` (`path`, `reason`), `settings` (`eval_fraction`, `seed`, `min_chars`, `max_chars`), `out` (`train`, `eval`, `dropped`, `report`), `seconds`, `threads`; `report.json` holds the same without the last two |
| `info` | `ferrotensor`, `os`, `arch`, `adapters` (one object per GPU, `selected` marks the one used, `kernel_timing` the mode `--profile` would time kernels in, or null, `cooperative_matrix` the cooperative-matrix shapes it offers: `m`, `n`, `k`, `ab_type`, `cr_type`, `saturating_accumulation`; the device asks for them by default only on a Vulkan NVIDIA GPU, and on any GPU with `FERROTENSOR_EXPERIMENTAL=1`), `coop_default` (`"on"`, `"off"`, `"forced"` or `"refused by self-check"`: whether the cooperative-matrix kernels run on the selected GPU), `checks` (null without `--check`; with it, one entry per kernel check, the cooperative-matrix ones included, or, when a core kernel does not compile, only one entry `compile <entry point>` per such kernel), `status` (`"ok"`, `"software_adapter"` when the selected adapter has device type `Cpu`, with `--allow-software` too, `"check_failed"`, `"no_adapter_selected"` or `"no_adapter"`), `hidden_adapters` (the adapters that wgpu found and left out: `name`, `backend`, `device_type`, `reason`), `warnings` (one string for each path in a driver-file variable of the Vulkan loader that does not exist), `hints` (under WSL, when the selected adapter has device type `Cpu` or none was selected, one string naming the two routes to the GPU through Direct3D 12; empty otherwise), and `error` only on failure |
| `q4-report` | `model`, `group`, `tensors` (one object per 2-D weight, by name: `name`, `shape` as stored, `relative_error`, `max_abs_error`, `groups`, `outlier_groups`, `outlier_fraction`) |

`chat` is the one command that prints more than one object: it reads one
user message per line of stdin and writes one JSON line per reply, so read
stdout line by line. An error ends the session with a one-line
`{"error": ...}` object.

### GPU time by kernel (`--profile`)

`train --profile` writes `OUT/profile.json` with the median step's totals
(`step_seconds`, `gpu_wait_seconds`, `<count>_per_step`) and, from
timestamp queries, `kernel_timing` (`"inside_passes"`, `"pass_boundaries"`
or null when the adapter has none), `kernel_gpu_seconds_per_step` and
`kernels`: one object per kernel, longest GPU time first, with `name`,
`dispatches_per_step` and `gpu_seconds_per_step`. `generate --profile
--json` adds `profile` with `kernel_timing`, `prefill` (`gpu_wait_seconds`,
`kernel_gpu_seconds`, `kernels` of `name`, `dispatches`, `gpu_seconds`) and
`decode` (`tokens`, `gpu_wait_seconds_per_token`,
`kernel_gpu_seconds_per_token`, `kernels` of `name`, `dispatches_per_token`,
`gpu_seconds_per_token`). The kernel sum attributes GPU time; it leaves out
idle gaps and is not an exact budget (see
[ferrotensor-cli/README.md](ferrotensor-cli/README.md#gpu-time-by-kernel)).

A run that finishes with more than half of its optimizer steps skipped
prints one warning on stderr with the counts and still exits with 0; read
`final_loss` and `loss_scaler.skipped_steps` before shipping its adapter.

`measured_peak_mib` counts the GPU buffers Ferrotensor tracks, not the driver
context, so it is below what `nvidia-smi` shows. `classify-train`,
`classify-predict`, `export-adapter`, `serve`, `monitor`, `demo` and `benchmark` take
no `--json`.

## Exit codes

| Code | Meaning | What to do |
|---|---|---|
| 0 | Success; also a `train`, `finetune` or `pretrain` run that got SIGTERM or SIGUSR1 (Unix), finished the micro-batch that was running and saved its checkpoint (with `--json`: `preempted`, `step`, `saved` and `resume`). A second such signal changes nothing. With `--world-size` above 1, and before training starts, the signals end the process as before. | Read the JSON on stdout. If it has `preempted`, the run is not finished: continue with `--resume FILE`, the saved file (for `pretrain`, `pretrain --resume` with the same flags). |
| 1 | Runtime error: I/O, the network in the download of `finetune`, the GPU, a kernel that does not compile or is out of tolerance, or a wait for the GPU that ran past `FERROTENSOR_GPU_TIMEOUT_SECS`; or `train`, `finetune` or `pretrain` stopped because 32 optimizer steps in a row were skipped (non-finite gradients) or had a non-finite loss | Read `error`; retrying with the same input gives the same result, except after a timeout: check the driver (`nvidia-smi`, `dmesg`), or raise the limit (whole seconds, default 600, `0` for none). For a stopped run, lower `--lr`, set `--grad-clip`, or check the data for huge values. No adapter is saved. |
| 2 | The request cannot be met on this machine, or the input is invalid | Change the request: fix the path or flag named in `error`; when nothing fits, use a smaller model, `--q4-weights`, or `--force` to try the smallest configuration. |
| 101 | A panic, with no JSON on stdout | wgpu panics when the GPU device is lost, most often because it ran out of memory (stderr then ends with a hint). Lower `--batch-size` or `--seq-len`, or use `finetune`. |
| 130 | `train`, `finetune` or `pretrain` got a first Ctrl-C (SIGINT), finished the current optimizer step and saved the adapter and its state; `error` is `interrupted at step N`, with `step`, `saved` and `resume` (stderr names the step and the flag to pass). A second Ctrl-C ends the process at once, with code 130 and nothing more saved. | Continue with `--resume FILE`, the saved adapter (for `pretrain`, `pretrain --resume` with the same flags). |

Code 2 covers: a missing model directory, `config.json` or data file; a
checkpoint the model builder cannot load (a missing or misshapen weight, or a
`config.json` feature the forward pass lacks: a `hidden_act` other than `silu`,
`swish`, `gelu_new`, `gelu_pytorch_tanh`, `gelu_fast`, `gelu` or `relu`
(for `gpt2`, an `activation_function` other than `gelu_new`, `gelu_pytorch_tanh`,
`gelu_fast`, `gelu`, `relu` or `silu`, and `scale_attn_by_inverse_layer_idx`,
`reorder_and_upcast_attn` or `scale_attn_weights: false`),
a `rope_scaling` or `rope_parameters` type other than `default` and `llama3`
(linear, dynamic, yarn and longrope are refused), a `llama3` object without
`factor`, `low_freq_factor` or `high_freq_factor`, or with no context length
(`original_max_position_embeddings` in the object or the config, else
`max_position_embeddings`), `use_sliding_window: true` for a `model_type` other than
`mistral`, `phi3` and `qwen2`, a `sliding_attention` layer without a window, a head size above 128); a model
id that is not in the Hugging Face cache or whose snapshot has no `config.json` (`error` names the cache and
`hf download <id>`); in `finetune`, a model that has to be downloaded and `hf` not
found, a gated model this machine has no access to, a model, `--revision` or token
the hub does not accept, a repository without `config.json`, `tokenizer.json` or
safetensors weights, a weights file cut short, a disk without room for the
download, the adapter and the merged model, an `OUT/merged` that `finetune` did
not write, and a `--hold-out` that leaves no row to train on or is given with a
`--task` other than `sft`; a CSV file with other columns, a row of another length
or an empty prompt or response (`error` names the line); a model whose
`lm_head.weight` is larger than what a shader of the GPU reads of one buffer
(`max_storage_buffer_binding_size` in `info --json`), in every command that
trains or decodes and in `plan` without `--memory-mib`; a flag
value out of range; `serve` finding its address in use or not bindable (the
message names it, and the model is not loaded) or a model whose tokenizer has no
supported chat template; `--task dpo` with `finetune` (the planner does not count
two sequences per pair or the reference pass yet; use `train`), with
`--train-modules` other than `lora`, with `--world-size` above 1, with a
`--dpo-beta` that is not a positive number, with a `.txt` or `.bin` file, with
a record that lacks `prompt`, `chosen` or `rejected`, or with no usable pair;
a `--q4-modules` / `--q4-skip` selection that matches no
weight; `--q8-weights` with a file of trained base weights or with `--task dpo`;
a dataset with no usable examples or with a line that does not parse (`error` names the line); `data`
refusing its request (an input that does not exist, a file given by name that is not `.jsonl`, `.json`,
`.csv` or `.txt`, a `.json` file that is not one array, a `.csv` file that is empty, not UTF-8, has
other columns or broken RFC 4180 quoting, files that begin with
different kinds (rows and documents), `--out` inside an input directory, an output file in `--out`
that exists already, an `--eval-fraction` outside 0 to below 1, `--min-chars` above `--max-chars`,
`--threads` of 0 or above the worker limit, no row left to write, or no row left for training;
invalid rows themselves are counted and skipped); no GPU adapter;
`info --check` when the adapter it would use is a software rasteriser (device
type `Cpu`: llvmpipe, lavapipe, WARP) and `--allow-software` is not given, or
when no adapter could be selected;
`plan` or `finetune` finding no configuration that fits; `train` or
`finetune` with a `--lora-plus-ratio` that is not finite and above 0, with
`--rslora` or `--lora-plus-ratio` and a `--train-modules` other than `lora`,
with `--lora-plus-ratio` when no `lora_B` matrix trains, or with `--resume`
from an adapter trained with the other `--rslora` setting, from a state
saved with another `--lora-plus-ratio`, or with a `--hold-out` that differs
from the checkpoint's saved held-out split (including `--resume` with
`--hold-out` when the checkpoint has no saved `--hold-out` or no `.state.json`); a `--resume` whose `.state.json` and
adapter are not those of the save that its `.state.safetensors` holds (files of
different saves or runs put together; nothing is changed); `train` or
`finetune` with
`--lora-init pissa` and 4-bit or 8-bit base weights, a `--train-modules` other
than `lora`, `--task dpo`, `--world-size` above 1, a GPT-2 model, a target that
reaches a tied `lm_head`, a rank above the smaller side of a targeted weight,
or a `--resume` whose file was made with the other `--lora-init`;
`--muon-lr`, `--muon-momentum`, `--no-muon-nesterov` or `--muon-weight-decay`
without `--optimizer muon`, a `--muon-lr` not above 0, a `--muon-momentum`
outside 0 to below 1, a negative `--muon-weight-decay`, and `--optimizer muon`
on a run that trains no 2-D hidden matrix (a LoRA run); `export-adapter` of a
PiSSA adapter; `generate` with a
prompt that encodes to no tokens or is longer than the model's context; `chat`
refusing a tokenizer without a supported chat template or a message longer than the
model's context; and `merge`
refusing its input (a non-empty `--out`, a quantized base, an unsupported
`model_type` including `gpt_neo`, `gpt_neox` and `opt`, an adapter that does not
match the base or its `config.json` fused slice sizes, a `config.json` load error
when merging a fused projection, an adapted weight with a zero dimension, or a
non-finite weight value or f16 overflow); `export-gguf` refusing its input (an `--out` that
exists, a `model_type` other than `gpt2`, `llama`, `mistral`, `phi3`, `qwen2` or
`qwen3` (`lfm2` because llama.cpp's needs per-head query and key norms), a config `family_spec`
refuses, `phi3` with `partial_rotary_factor` other than 1 or
`num_attention_heads * head_dim != hidden_size`, `rope_type` `llama3` on a model other than `llama` and `mistral` (the builder runs it,
llama.cpp reads the factors for `llama` only), a
`sliding_attention` entry in the `layer_types` of a `qwen3` config, an activation
other than the one llama.cpp runs (SiLU, and `gelu_new` in its three names for `gpt2`;
`pack` refuses it too), a bias other than those of `gpt2` and the query, key and value biases of a
`qwen2` model, a quantized base, a missing required tensor (including `lm_head.weight`
when `tie_word_embeddings` is false and the query, key and value biases of `qwen2`), a
tensor whose shape disagrees with `config.json` or has a zero dimension, an extra tensor
`config.json` does not describe, a non-finite weight value or f16 overflow (found while
writing, removing the unfinished temporary file), a tokenizer that
is neither byte-level BPE with the GPT-2, SmolLM, Qwen2 or Llama 3 pre-tokenizer nor SentencePiece in
the form of TinyLlama or Mistral v0.3, a `model.ignore_merges` that llama.cpp reads otherwise,
an added token with `lstrip` or `single_word`, or with `rstrip` where the set is not that of Phi-3,
`add_bos_token: true` with no BOS token id, an adapter that
does not match the base; with `--adapter-only`, which writes the adapter
alone, a scaled RoPE, a sliding window, an activation, a bias and the tokenizer do not stop
the export, and it refuses a PiSSA adapter, an adapter of the embeddings or
of an `lm_head` tied to them, one of a projection that `phi3` or `gpt2` keeps in a
fused weight, and alpha 0, which llama.cpp reads as scale
1); `pack` refusing what `export-gguf` refuses and `gpt2` and `phi3`; and `pretrain` refusing a `--params` outside 1m to 2b or given with
`--layers`, `--hidden`, `--heads` or `--mlp-hidden`, or one that no shape reaches
within 5 percent at the `--vocab-size` (the embedding table alone, or with
`--no-tie-embeddings` the two tables, can be above it; `error` names the nearest
and the smallest count), a model whose weights,
gradients and optimizer state alone are larger than a known memory budget, or for
which no micro-batch, accumulation and checkpointing fit it (a flag, the NVIDIA query
or the system RAM share of a GPU that shares it; `error` names what would fit: a
smaller `--params` or `--seq-len`, or `--no-tie-embeddings` when only the tied
model of that `--params` does not fit; an assumed budget keeps the asked settings and prints a note;
`--force` trains anyway), a model size the kernels
cannot run (`--hidden` not a multiple of `--heads`, an odd head size or one
above 128), a `--seq-len` above `--context`, an `--out` that already holds
`model.safetensors` or `init/` without `--resume`, `--resume` without
`trained_weights.safetensors` or with a saved tokenizer of another size than
the flags ask for, `--vocab-size` without `--tokenizer bpe`, and for `bpe` a
`--vocab-size` of 259 or less, one the corpus has too few pairs for, or a
corpus that is not UTF-8, and a `--resume` whose saved training state
comes from the other `--optimizer` or the other `--precision`, and `--precision f16-mixed` on a model with no trainable f32 weight to copy. clap's usage errors
also exit with 2, with the usage text on stderr and nothing on stdout.

## LoRA variants: rsLoRA and LoRA+

Both are off by default and apply to `train` and `finetune` with
`--train-modules lora`; `pretrain` has neither. Either flag with another
`--train-modules` exits with 2.

- `--rslora` scales the adapter by `alpha / sqrt(rank)` in place of
  `alpha / rank` (arXiv 2312.03732). The file stores the effective alpha,
  `--lora-alpha` times `sqrt(rank)`, so `merge`, `export-adapter`,
  `export-gguf`, `eval`, `generate` and `chat` all read `alpha / rank` as
  before and get the rsLoRA scale. `--resume` builds the adapter from the
  flags, so a resume whose saved scale is the other one exits with 2 and
  names the flag to pass: `--rslora` for an adapter trained with it, none
  for one trained without. `export-adapter`
  writes `lora_alpha` as that stored alpha with `use_rslora: false`, which
  PEFT scales to the same value.
- `--lora-plus-ratio F` trains each `lora_B` matrix at `F` times the
  learning rate of `lora_A` (arXiv 2402.12354). `F` must be finite and above
  0, else exit code 2, and so does a run in which no `lora_B` matrix trains.
  It changes the optimizer only, so the adapter file is unchanged. The scale
  also applies to the weight decay of `lora_B`, and a run that sets it uses
  the per-tensor AdamW step. The ratio is saved in `.state.json` (a state
  without it reads as 1), and a `--resume` with another ratio exits with 2
  and names the saved one.

## PiSSA start

`--lora-init pissa` on `train` and `finetune` (default `default`: random `A`,
zero `B`) starts the adapter of each targeted weight from its top
`--lora-rank` singular components (arXiv 2404.02948), computed on the host in
f64, and replaces the weight with the residual, so the model at step 0 is the
base model. The residual weights (f32, targeted modules only) are saved as
`<adapter>.pissa_base.safetensors` next to the adapter, and the adapter's
`pissa_base` metadata names that file; every command that loads the adapter
reads it in place of the checkpoint's own tensors of those modules, and
`merge` and `export-gguf` write `W_res + alpha / rank * (A B)^T` with f32
tensors for those modules. It needs f16 or f32 base weights and
`--train-modules lora`. `export-adapter` refuses a PiSSA adapter, and a
`--resume` needs the same `--lora-init` as the file.

## Picking a model

Run `ferrotensor plan --json` (no `--model`) to see which documented SmolLM2
size fits; it decides from the GPU memory budget. `--memory-mib` sets the
budget; else on a GPU that shares system RAM (Apple silicon, integrated GPUs)
it is 60% of system RAM, on an NVIDIA GPU the `nvidia-smi` total, and
otherwise an assumed 4,096 MiB, so pass `--vram-mib` for other discrete GPUs.

Measured peak GPU memory (`nvidia-smi`, MiB) on one NVIDIA A10G (24 GB), f16
base weights, batch 1 x 8-step accumulation, sequence length 256:

| Model | Default | `--checkpoint-blocks` |
|---|---:|---:|
| SmolLM2-135M | 2,306 | 1,890 |
| SmolLM2-360M | 3,579 | 2,783 |
| SmolLM2-1.7B | 8,142 | 5,313 |

- 8 GB: an Apple M2 (8 GB) fine-tuned SmolLM2-135M with a 0.4 build; there are
  no current memory numbers for the Mac. Start with SmolLM2-135M.
- 16 GB: on an NVIDIA Tesla T4 (16 GB) the planner chose batch 2 x
  accumulation 4 for SmolLM2-1.7B, which peaked at 11,138 MiB over 250 steps
  ([second card](benchmarks/RESULTS.md#second-card-nvidia-tesla-t4-16-gb)).
  `plan` adds `--checkpoint-blocks` when the default does not fit.
- 24 GB: all three sizes were measured on the A10G (24 GB). Models larger than
  SmolLM2-1.7B are untested. A 16 November 2026 run of
  `finetune` with no memory flags on the A10G is in
  [benchmarks/RESULTS.md](benchmarks/RESULTS.md#real-hardware-run-16-november-2026):
  SmolLM2-1.7B chose batch 4 x accumulation 2 and peaked at 15,064 MiB, and a
  budget of 3,000 MiB was refused with exit code 2.

The `plan` estimate is fitted to 24 peaks with 8 sequences per step, 15 on the
A10G and 9 on the T4: these, and batch 2, 4 and 8 runs of SmolLM2 and
Qwen2.5-0.5B. It is at most 4.6% below them and at most 12% above the 250-step
and single-pass peaks; 30-step runs that accumulate passes have not reached
their peak, and it is up to 35% above those. They were all measured with the
logits of `lm_head` and their gradient formed whole. The trainer now keeps the
two within `--head-memory-mib` (by default 128 MiB, or 256 rows of logits where
those take more), in chunks of at most 512 rows, and the estimate counts one
chunk at most; no GPU run has measured that term. Other GPUs, f32 and 4-bit
weights and LFM2 models are not calibrated. Those peaks were measured when the
frozen embedding table was f32; the estimate now counts it at 2 bytes with f16
or 4-bit weights, which no GPU run has measured yet.

`finetune` and `plan --data` estimate for the rows the data pads to, not for
`--seq-len`: the 99th percentile of the tokenized lengths sets the margin
check, and a batch of the longest sequences must fit the budget without the
margin. On the A10G, SmolLM2-1.7B at batch 8 x 1 on a 2,000-example Alpaca
split (longest sequence 214 tokens) peaked at 19,296 MiB, and the estimate for
8 x 214 rows is 20,409 MiB, 5.8% above it.

## KV cache type

`generate`, `chat` and `train --sample-prompt` keep the KV cache in f16 by
default. Each key and value is rounded to f16 as it is written, and attention
adds in f32. A stored value is within 2^-11 of its size when that size is from
2^-14 to 65504; smaller values are subnormals and lose more, and a finite value
above 65504 is stored as 65504 with its sign. Logits differ slightly from the
f32 cache, and a greedy token at a near tie can differ from earlier runs.
`--f32-kv-cache` (a flag of `generate`, `chat` and `train`) keeps the f32 cache.
A layer whose shape the split decode kernel cannot read (a head size that is
not a multiple of 4 or is above 128, or a query head count not divisible by the
KV head count), or a device without the f16 loads in shaders (wgpu's
`SHADER_F16_IN_F32` downlevel flag), keeps f32 whatever the flag says. Groups
with more than 8 query heads per KV head are split into equal parts of at most
8 query heads.

## Speculative decoding

`generate` and `chat` take `--speculate ngram` (off by default) and
`--draft-tokens N` (default 8, used with `--speculate`). At each step the
drafter takes the last 3, then 2, then 1 tokens of the prompt and the reply so
far, finds the latest earlier copy, and guesses the tokens that followed it, at
most N. One pass of the model runs the last picked token and the guesses over
the KV cache. The guesses that equal the model's own picks are kept, with the
pick after the last of them, so a repeated text takes fewer passes than tokens.
The tokens are those of decoding one token per pass, up to rounding in the
kernels that run more than one row. Only greedy decoding with a KV cache
(`--temperature 0`, not `--no-kv-cache`) uses it; a run that cannot says so on
stderr and decodes as usual. The loop reads the ids of each pass before it
builds the next one, so it does not record steps ahead as the plain greedy loop
does. A stop token ends the run when it is picked or kept as a guess, a stop string
or a cancel (as in `serve`) ends it at the token where plain decoding ends,
`--max-new-tokens` cuts the guesses of the last pass short, and the cache ends with the ids that
plain decoding leaves, so `chat` reuses it as before. `tokens_per_second` stays
the tokens picked after the first per second of decode time.

## 4-bit weights (experimental)

`--q4-weights` still fails its quality gate: the untouched base model has a
higher held-out loss with it than with f16. On the WikiText-2 test text (500
windows of 256 tokens, one NVIDIA A10G, 30 November 2026) SmolLM2-1.7B-Instruct
has 2.6880 with f16, 2.6879 with `--q8-weights` and 2.8965 with `--q4-weights`;
SmolLM2-135M-Instruct has 3.4037, 3.4076 and 3.7047
([A10G run](benchmarks/RESULTS.md#held-out-loss-with-f16-8-bit-and-4-bit-weights)).
`--q8-weights` is within 0.0039 of f16 on both models. A rounding test puts the
whole 4-bit gap in the format: weights rounded to it on the host and run as f16
give 2.8965 on the 1.7B model, the same as `--q4-weights`. An earlier run (16
November 2026, SmolLM2-1.7B, held-out examples of the fine-tuning set, so a
different text and build) gave 2.6474 with f16 and 3.7470 with 4-bit
([A10G run](benchmarks/RESULTS.md#4-bit-weights-the-gap-is-there-before-training)).
Use 4-bit only when nothing else fits. `--q4-modules KEYS`, `--q4-skip KEYS`
(keys as `--train-modules`, plus `layers.N` and `layers.A-B`) and
`--q4-group 16|32|64|128|256` exist to study where that loss comes from, and
`ferrotensor q4-report --model DIR --json` measures the 4-bit error of every
weight matrix on the host, without a GPU. See
[ferrotensor-cli/README.md](ferrotensor-cli/README.md#finding-where-the-4-bit-loss-comes-from).

## 8-bit weights (experimental)

`--q8-weights` stores every frozen linear weight, `lm_head` included (a tied
head is made from the embedding table), as symmetric int8 codes with one f16
scale per 32 weights along the input dimension, about 8.5 bits per weight. The
embedding table stays f16, and norms and LoRA adapters stay f32. It changes the
model's outputs, since the product runs on the decoded weights. It works on
`eval`, `generate`, `chat` and `classify-predict`, with or without `--lora`, and
LoRA adapters train on it with `train`, `finetune` and `classify-train`: the
forward pass reads the codes, the backward pass reads the same tensor
transposed for the input gradient, and the base weights get no gradient.
A file of trained base weights and `--task dpo` are refused with exit code 2;
training the base weights themselves (`--train-modules` other than `lora`) is
an error from the model builder, with exit code 1.
It conflicts with `--f32-weights` and `--q4-weights`. A checkpoint that is
already quantised is rejected, as with `--q4-weights`. One row of the input
(decoding one token) runs on a matvec that reads four codes per `u32`; other
shapes, every backward product and a device that refuses that shader run on a
tile kernel with the same decoding. `train --json` adds `q8_weights`
(`tensors`, how many tensors it stored at 8 bits) when the flag is set.
`plan --weights q8` and `finetune --q8-weights` count a decoder or `lm_head`
weight at 1.0625 bytes; that estimate is not fitted to a measured peak. No GPU
run has measured the loss after training or the peak memory of 8-bit training
yet. On one NVIDIA A10G (30 November 2026, f16 weights as the baseline)
decoding is 2.071 and 2.069 times as fast on
Llama-3.2-1B and 2.072 and 1.966 times as fast on SmolLM2-1.7B (short and long
prompt), 1.204 and 1.210 times on Qwen2.5-0.5B, and no faster on
SmolLM2-135M (0.989 and 1.000). Prefill is slower: the median prefill time of a
short prompt is 2.790 to 3.382 times that of f16, and of a 1,557-token prompt
1.018 to 1.094 times
([A10G run](benchmarks/RESULTS.md#8-bit-weights---q8-weights)).

## Cooperative-matrix matmuls and attention

On a GPU whose adapter offers 16x16x16 f16 cooperative matrices with f32
accumulation and 32-thread subgroups, matmuls against f16 base weights (at
least 32 rows) round their f32 input to f16 and run on those matrices, and
attention of head size 64 with at least 32 query rows runs on them too; LoRA's
thin matmuls stay in f32. They are on by default on a Vulkan NVIDIA GPU (PCI
vendor 0x10de) and, with 8x8x8 matrices, on an Apple GPU on Metal. They are off
on every other adapter: DX12, software rasterisers and other vendors keep the
f32 kernels. `FERROTENSOR_EXPERIMENTAL=0`
keeps the f32 kernels everywhere and does not ask wgpu for the experimental
feature; `FERROTENSOR_EXPERIMENTAL=1` turns the kernels on for any adapter
that offers those matrices, with no self-check; any other value of the variable
counts as `0`. `FERROTENSOR_FLASH_COOP=0` keeps the f32 attention kernels
whatever the policy. Training, `classify-train` too, scales its loss when the kernels
run (start 65536, x2 after 2,000 good steps, x0.5 and a skipped step on
overflow); `train` reports it as `loss_scaler`.

By default, the first run on an adapter, driver and Ferrotensor version checks
the kernels against the f32 ones: a matmul that runs in one pass, a matmul that
splits K, and (when cooperative flash attention is on) the attention forward
pass, on tiny shapes. The verdict is stored in `coop-check.txt` next to the
autotune cache file. Optional quantized and MoE cooperative checks store their
separate verdict in `coop-quant-check.txt`: with `FERROTENSOR_COOP_QUANT=1`
they run at startup during the first-use check; with the variable unset,
quantized/MoE cooperative routing stays off in all CLI commands (no command
calls `ComputeEngine::enable_inference_coop_quant` yet) so those checks do not
run unless a library caller opts in via `enable_inference_coop_quant`, in which
case they run lazily on first quantized cooperative dispatch. A failure there
turns off only quantized/MoE cooperative routing while leaving core f16 kernels
on. A core failure turns the kernels off with one warning on stderr, and later runs
on that driver skip them without a recheck. `ferrotensor info --json` reports
`coop_default` (`on`, `off`, `forced`, or `refused by self-check`), and
`info --check` runs the checks for kernels that are switched on (omitting
flash attention when `FERROTENSOR_FLASH_COOP=0` switches it off, and still
running quantized/MoE checks if the first-use check refused them) and reports
each one.

Matmuls against 4-bit and 8-bit base weights have cooperative-matrix kernels
too, off by default: `FERROTENSOR_COOP_QUANT=1`, read once when the engine is
built, sends them there where those kernels run; any other value counts as
off. Off, they run on the kernels that decode the weight in f32. On, the
weight is decoded in f32 and rounded to f16, the input is rounded to f16 and
the sums are f32; a value past the f16 range is clamped, counted as above, and
marks its overflowing output row with a NaN (or every row of its output tile
when a decoded weight overflows). The doc comment of `COOP_QUANT_ENV` in
`ferrotensor-backend/src/engine/coop/mod.rs` states the error bound that
`tests/gpu_coop.rs` checks. Those tests skip on an adapter without the
matrices.

The tile and K split of each of those matmuls come from static rules that were
measured on one GPU. `FERROTENSOR_AUTOTUNE=1` times candidates instead, inside
the training step: each product (layout, kernel variant, rows rounded up to a
bucket, N and K) runs three timed trials per candidate as real work, read back
from GPU timestamp queries, and then keeps the fastest unless the static pick
is within 3%. Above 256 rows a product runs one timed trial at a time, a
candidate's time is its fastest trial (up to 256 rows, the median), and the
candidates are the largest tiles first, with K whole or split into 2 or 4
slices or to fill the GPU. The choices are saved to `autotune.txt` in the
platform's cache directory (`FERROTENSOR_AUTOTUNE_CACHE` sets the path), keyed
by adapter, driver and Ferrotensor version, and a later run starts from them; a
file for another adapter or a corrupt file is ignored with a warning on stderr.
`FERROTENSOR_AUTOTUNE=retune` ignores the file, and
`FERROTENSOR_AUTOTUNE_BUDGET` (seconds, default 30) stops new products from
starting trials once that much time went into them. A trial's K split sums its
slices in a different order, so the first steps of a tuning run differ from an
untuned run by rounding; with a cache they do not. Any other value, no
timestamp queries or no cooperative matrices keep the static rules exactly.

Under the same setting, `train` runs the q, k and v projections of an
attention block, and the gate and up projections of a feed-forward, as one
matmul each when every one is a bias-free frozen f16 weight with a LoRA
adapter. `FERROTENSOR_FUSE_QKV` and `FERROTENSOR_FUSE_GATEUP` (`on`, `off` or
`auto`, read once at start, default `auto`) choose per kind; `auto` fuses q, k
and v always and gate and up only when their summed width is at most 8,192
(SmolLM2-135M and 360M; on one A10G the gate and up group was 3% to 6% faster
than the separate projections at 360M and 5% slower at 1.7B); `off` runs the
unfused layers of before, bit for bit, and any other value is `auto` with a
warning. A fused group keeps the only copy of its weights, so the model holds
them once; the adapter file, `merge` and `export-gguf` still use the original
tensors and layout, and a pass with a KV cache copies the weights back out of
the group once.

`FERROTENSOR_DECODE_MATVEC` (`wide` or `single`, read once when the engine is
built, default `wide`) picks the kernel that runs one token of `generate` or
`chat` against an f32 or f16 weight: `wide` takes a wide-tile kernel for
products with at least 64 workgroups of 32 or 64 columns, and `single` runs
the earlier kernels. On one NVIDIA A10G (30 November 2026) `wide` decoded
faster for every model and prompt measured
([A10G run](benchmarks/RESULTS.md)). Any other value keeps the default with a
warning.

## Working on the code

- Agents branch from `develop` and open pull requests into `develop`. `main`
  changes only by a release pull request from `develop`. No proof, measurement
  or scratch branches go to the public repo.
- GitHub CI is the reference build: `cargo fmt --all -- --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`,
  docs and MSRV. Format with `cargo fmt --all` before every commit.
- GPU tests are skipped unless `FERROTENSOR_RUN_GPU_TESTS=1`; CLI tests that
  need a GPU are `#[ignore]` and run in CI with `--ignored` on software Vulkan,
  on Metal (GitHub's Apple silicon runners) and on DX12 (WARP; there without
  the `ferrotensor-cli` tests, which take too long, and on pull requests only
  the backend kernel and parity tests; the rest runs on `main` and `develop`, weekly and by
  `workflow_dispatch`).
  The family parity tests (`ferrotensor-trainer/tests/family_parity.rs`, one
  set per row of `scripts/gen_family_fixtures.py`) also read
  `FERROTENSOR_FAMILY_FIXTURES` (CI sets it) and skip with a message when it
  is unset.
  The Qwen4 tests read one family of variables and skip with a message when
  the one they need is unset (in `ferrotensor-backend/tests/gpu_qwen4_moe.rs`,
  `FERROTENSOR_REQUIRE_FIXTURES=1` turns a missing fixture into a failure,
  which CI sets in `gpu-qwen4`; the other Qwen4 test
  suites still skip when their variable is unset):
  `FERROTENSOR_QWEN4_TINY_FIXTURE` (the tiny
  random checkpoint with its transformers reference: `config.json`,
  `model.safetensors` and one `.npy` file per array),
  `FERROTENSOR_QWEN4_TINY_PACK` (that checkpoint packed with
  `ferrotensor pack`), `FERROTENSOR_QWEN4_TINY_MODEL` (a tiny checkpoint
  directory with a `tokenizer.json`, for the CLI tests),
  `FERROTENSOR_QWEN4_DRAFT_FIXTURE` (the tiny checkpoint with a draft head from
  `scripts/gen_qwen4_draft_fixture.py` and its pack `model.ft.gguf`, for the
  tests of `--fast`),
  `FERROTENSOR_QWEN4_COMPAT_DIR` (the real `tokenizer-compat` directory) and
  `FERROTENSOR_QWEN4_TOKENIZER_JSON` (the real `tokenizer.json`).
- No `unwrap`, `expect` or `panic!` outside tests; propagate errors with `?`.
  No `let _ =`, `.ok()` or `unwrap_or_default()` to silence a `Result`.
- In library code a lint is suppressed with `#[expect(lint, reason = "...")]`.
  Test and example files carry one `#![allow(...)]` at the top, or one
  `#[allow(...)]` on `mod tests`.
- `unsafe` is denied, except the loader's two documented memory-map sites and
  `enable_experimental_features` in `ferrotensor-backend/src/adapters.rs`, which
  opts in to wgpu's experimental features when the cooperative-matrix feature is
  requested: with `FERROTENSOR_EXPERIMENTAL=1`, or with the variable unset on a
  Vulkan NVIDIA adapter that offers 16x16x16 f16 matrices and 32-thread
  subgroups (never with `FERROTENSOR_EXPERIMENTAL=0`),
  and `ShaderChecks::module` in `ferrotensor-backend/src/shader_checks.rs`, which
  builds the crate's own WGSL kernels with `create_shader_module_trusted`
  without naga's forced loop bounding, and without the other runtime checks
  `FERROTENSOR_SHADER_CHECKS` leaves out (`default` keeps all of wgpu's). With
  that variable unset, the cooperative-matrix kernel of products of 256 rows or
  more is also built without bounds checks: each of its accesses has its own
  guard (see `Coop::kernel`), and the `fcntl(F_NOCACHE)` call in
  `ferrotensor-loader/src/nocache.rs`, which makes the reads of expert entries
  skip the page cache on macOS, and `ferrotensor-backend/src/metal.rs`, which
  makes Metal buffers through wgpu's `as_hal`: buffers in memory that the host
  writes directly, and a residency set that keeps the weights in memory.
- A comment says why the code does something. A doc comment is one summary sentence, plus
  `# Errors`, `# Panics` or `# Safety` when they apply.
- No new dependency without the maintainer's approval. One concern per PR.
- Tests assert concrete values against an independent reference.
- Every number in the docs comes from a run, with the machine named.
- The PR body says what changed and how it was tested, and ends with a
  `Changelog:` line that summarizes the change in one sentence.
