#!/usr/bin/env python3
"""What `transformers` computes for Qwen3.5's text model, as a fixture for tests/gpu_qwen35.rs and
tests/gpu_paged_model.rs of ferrotensor-graph.

Usage: python3 qwen35_reference.py OUT_DIR
       python3 qwen35_reference.py OUT_DIR --checkpoint MODEL_DIR IDS

The first form writes a small random model in the layout of the released checkpoints (the text model
under `text_config` and `model.language_model.`) with config.json, model.safetensors and
expected.safetensors: `ids`, and the logits of every position in `logits`. The second runs a released
checkpoint on the comma-separated token ids IDS and writes expected.safetensors only, with the logits
of the last position. Both run in float64, apart from the steps that the library itself takes in
float32 (its norms and the delta rule).

Needs torch, transformers 5.20 or later, and safetensors.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

TINY = {
    "model_type": "qwen3_5_text", "vocab_size": 300, "hidden_size": 64, "intermediate_size": 128,
    "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
    "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "attn_output_gate": True, "hidden_act": "silu",
    "rms_norm_eps": 1e-6, "max_position_embeddings": 4096, "tie_word_embeddings": False,
    "attention_bias": False, "attention_dropout": 0.0, "eos_token_id": 2,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
}
TOKENS = 90


def model_of(text):
    config = Qwen3_5TextConfig(**{k: v for k, v in text.items() if k != "model_type"})
    config._attn_implementation = "eager"
    return Qwen3_5ForCausalLM(config).double().eval()


def logits_of(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def tiny(out):
    torch.manual_seed(20261222)
    model = model_of(TINY)
    state = {}
    for name, p in model.named_parameters():
        short = name.rsplit(".", 2)[-2:]
        if name.endswith("A_log"):
            w = torch.log(torch.rand_like(p) * 4 + 0.05)
        elif name.endswith("dt_bias"):
            w = torch.randn_like(p)
        elif name.endswith("linear_attn.norm.weight"):
            w = 1 + 0.2 * torch.randn_like(p)
        elif short[0].endswith("norm"):
            w = 0.1 * torch.randn_like(p)
        elif "conv1d" in name:
            w = 0.6 * torch.randn_like(p)
        elif "embed_tokens" in name:
            w = torch.randn_like(p)
        else:
            w = 0.15 * torch.randn_like(p)
        # The reference computes with the values that the file holds.
        w = w.float()
        p.data = w.double()
        state[name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name] = w
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    released = {"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": TINY}
    (out / "config.json").write_text(json.dumps(released, indent=1))
    ids = torch.randint(0, TINY["vocab_size"], (TOKENS,)).tolist()
    logits = logits_of(model, ids)
    save_file({"ids": torch.tensor(ids), "logits": logits.contiguous()}, out / "expected.safetensors")
    print(f"{len(state)} tensors, {TOKENS} tokens, largest logit {logits.abs().max():.2f}")


def released(out, folder, ids):
    released = json.loads((folder / "config.json").read_text())
    text = released.get("text_config", released)
    model = model_of(text)
    names = {}
    for file in sorted(folder.glob("*.safetensors")):
        for name, w in load_file(file).items():
            if name.startswith("model.language_model.") or name == "lm_head.weight":
                names[name.replace("model.language_model.", "model.", 1)] = w.double()
    missing, unread = model.load_state_dict(names, strict=False)
    assert not unread and set(missing) <= {"lm_head.weight"}, (missing, unread)
    model.tie_weights()
    logits = logits_of(model, ids)[-1:]
    save_file({"ids": torch.tensor(ids), "logits": logits.contiguous().clone()}, out / "expected.safetensors")
    best = torch.topk(logits[0], 5)
    print("best", list(zip(best.indices.tolist(), [round(v, 3) for v in best.values.tolist()])))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[2] == "--checkpoint":
        released(out, Path(sys.argv[3]), [int(i) for i in sys.argv[4].split(",")])
    else:
        tiny(out)
