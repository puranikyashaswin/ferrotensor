#!/usr/bin/env python3
"""Check a Ferrotensor LoRA adapter exported to PEFT against PyTorch + PEFT.

Loads the base model with transformers, applies the exported adapter with
peft.PeftModel.from_pretrained, runs the token ids stored in the logits file
and compares the logits with the ones Ferrotensor computed for the same
adapter. Exits non-zero when they differ by more than --tolerance, when the
adapter does not load completely, or when the adapter barely changes the
logits (the comparison would then prove nothing).

With --merged, also loads the directory written by `ferrotensor merge` as an
ordinary transformers checkpoint and compares its logits the same way.

With --pretrained and --pretrained-eval, also loads the directory written by
`ferrotensor pretrain`, requires every weight to load with none left over,
and compares its loss on the first window of the directory's tokens.bin with
the loss `ferrotensor eval --json --max-samples 1` reported for that window.

    cargo run --release -p ferrotensor-trainer --example peft_fixture -- out
    cargo run --release -p ferrotensor-cli -- export-adapter \\
        --lora out/adapter.safetensors --model out/model --output out/peft
    cargo run --release -p ferrotensor-cli -- merge \\
        --lora out/adapter.safetensors --model out/model --out out/merged
    python scripts/check_peft_export.py \\
        --model out/model --adapter out/peft --logits out/logits.json \\
        --merged out/merged

Needs torch, transformers, peft and safetensors (CI pins torch 2.14.1 CPU,
transformers 5.20.2, peft 0.21.2, safetensors 0.8.0).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM


# Each check asks whether a difference is good and calls this otherwise: a
# NaN compares false with everything, so a NaN difference fails.
def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def check_pretrained(model_dir: Path, eval_path: Path, tolerance: float) -> None:
    """Compare the loss of a `pretrain` directory in transformers with `eval`'s."""
    reported = json.loads(eval_path.read_text())
    # A window of n tokens gives n - 1 predicted tokens.
    window = reported["tokens"] + 1
    ids = list(struct.unpack(f"<{window}I", (model_dir / "tokens.bin").read_bytes()[: 4 * window]))
    model, info = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    if info["missing_keys"] or info["unexpected_keys"]:
        fail(f"pretrained weights do not match the model: {info}")
    model.eval()
    input_ids = torch.tensor([ids])
    with torch.no_grad():
        loss = model(input_ids, labels=input_ids).loss.item()
    diff = abs(loss - reported["loss"])
    print(
        f"pretrained loss on {window} tokens: transformers {loss:.6f}, "
        f"Ferrotensor {reported['loss']:.6f}, difference {diff:.3e} (tolerance {tolerance:g})"
    )
    if not diff <= tolerance:
        fail("the pretrained model gives a different loss in transformers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="base model directory")
    parser.add_argument("--adapter", required=True, help="PEFT adapter directory")
    parser.add_argument("--logits", required=True, help="logits.json written by Ferrotensor")
    parser.add_argument("--merged", help="model directory written by `ferrotensor merge`")
    parser.add_argument("--pretrained", help="model directory written by `ferrotensor pretrain`")
    parser.add_argument("--pretrained-eval", help="`ferrotensor eval --json` output for it")
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()

    expected = json.loads(Path(args.logits).read_text())
    ids = expected["input_ids"]
    vocab = expected["vocab_size"]
    reference = torch.tensor(expected["logits"], dtype=torch.float32).reshape(len(ids), vocab)

    torch.manual_seed(0)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    )
    base.eval()
    input_ids = torch.tensor([ids])
    with torch.no_grad():
        base_logits = base(input_ids).logits[0]

    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    # Every tensor of the file reached the model, and the model has no
    # adapter tensor the file lacks.
    saved = load_file(str(Path(args.adapter) / "adapter_model.safetensors"))
    # save_embedding_layers=False: with lm_head among the targets PEFT would
    # otherwise add the base lm_head weight, which is not part of an adapter.
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if set(saved) != set(loaded):
        fail(
            "adapter keys differ: only in file "
            f"{sorted(set(saved) - set(loaded))}, only in model {sorted(set(loaded) - set(saved))}"
        )
    for name, tensor in saved.items():
        if tensor.shape != loaded[name].shape or not torch.equal(tensor, loaded[name].cpu()):
            fail(f"{name} was not loaded as stored")
    print(f"peft loaded all {len(saved)} adapter tensors from {args.adapter}")

    with torch.no_grad():
        logits = model(input_ids).logits[0]
    diff = (logits - reference).abs().max().item()
    base_diff = (base_logits - reference).abs().max().item()
    print(
        f"max |logits(PyTorch + PEFT) - logits(Ferrotensor)| = {diff:.3e} "
        f"over {reference.numel()} values (tolerance {args.tolerance:g})"
    )
    print(f"without the adapter the difference is {base_diff:.3e}")
    if not base_diff > 10 * args.tolerance:
        fail("the adapter changes the logits too little for this comparison to mean anything")
    if not diff <= args.tolerance:
        fail("PyTorch + PEFT and Ferrotensor disagree")

    if args.merged:
        merged = AutoModelForCausalLM.from_pretrained(
            args.merged, dtype=torch.float32, attn_implementation="eager"
        )
        merged.eval()
        with torch.no_grad():
            merged_logits = merged(input_ids).logits[0]
        merged_diff = (merged_logits - reference).abs().max().item()
        print(
            f"max |logits(merged, PyTorch) - logits(Ferrotensor)| = {merged_diff:.3e} "
            f"(tolerance {args.tolerance:g})"
        )
        if not merged_diff <= args.tolerance:
            fail("the merged model and Ferrotensor with the adapter disagree")
    if args.pretrained:
        check_pretrained(Path(args.pretrained), Path(args.pretrained_eval), args.tolerance)
    print("OK")


if __name__ == "__main__":
    main()
