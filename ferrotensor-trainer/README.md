# ferrotensor-trainer

Training loops for [Ferrotensor](../README.md)'s LLM stack: `Trainer` (response-masked
cross-entropy, gradient accumulation averaged over the window, global
gradient-norm clipping, learning-rate schedules, a `GradScaler` where the
kernels round gradients to f16),
SFT and pretraining datasets with a seeded `DataLoader`, LoRA adapter
save/load (safetensors with rank/alpha/targets metadata), PEFT adapter
export and import (`peft`), folding an adapter into base weights (`merge`),
random initialisation and export for `ferrotensor pretrain` (`pretrain`) and
resumable training checkpoints, plus a file-based gradient sync prototype for
multi-process runs. **Experimental.**

Most people use it through `ferrotensor-cli`:

```bash
cargo run -p ferrotensor-cli --release -- train \
  --model ./data/models/SmolLM2-135M \
  --data ./data/alpaca/train.jsonl --out ./data/runs/sft
```

A walkthrough with measured numbers is in
[docs/examples/lora-sft.md](../docs/examples/lora-sft.md). For the library API
see `Trainer::new`, `Trainer::train_step_masked`, `masked_cross_entropy` and
the `checkpoint` module.

GPU tests (a tiny random model trained for a few steps, resume round trip,
KV-cache decoding) are ignored by default:

```bash
cargo test -p ferrotensor-trainer --test gpu_training -- --ignored --test-threads=1
```
