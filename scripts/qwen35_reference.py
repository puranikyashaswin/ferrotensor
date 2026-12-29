#!/usr/bin/env python3
"""What `transformers` computes for the text models of Qwen3.5 and for Qwen3 with experts, as a
fixture for tests/gpu_qwen35.rs and tests/gpu_paged_model.rs of ferrotensor-graph.

Usage: python3 qwen35_reference.py OUT_DIR [qwen3_5 | qwen3_5_moe | qwen3_moe]
       python3 qwen35_reference.py OUT_DIR --checkpoint MODEL_DIR IDS

The first form writes a small random model of that kind in the layout of the released checkpoints
(for Qwen3.5 the text model under `text_config` and `model.language_model.`) with config.json,
model.safetensors and expected.safetensors: `ids`, and the logits of every position in `logits`. The
second runs a released Qwen3.5 without experts on the comma-separated token ids IDS and writes
expected.safetensors only, with the logits of the last position. Both run in float64, apart from the
steps that the library itself takes in float32 (norms, the delta rule, the softmax of a router).

Needs torch, transformers 5.20 or later, and safetensors.
"""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

DECODER = {
    "vocab_size": 300, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 32, "hidden_act": "silu", "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
    "tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0.0, "eos_token_id": 2,
}
HYBRID = {
    **DECODER, "num_hidden_layers": 5, "attn_output_gate": True,
    "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
}
EXPERTS = {"num_experts": 12, "num_experts_per_tok": 3, "moe_intermediate_size": 64}
KINDS = {
    "qwen3_5": (Qwen3_5TextConfig, Qwen3_5ForCausalLM,
                {"model_type": "qwen3_5_text", **HYBRID, "intermediate_size": 128}),
    "qwen3_5_moe": (Qwen3_5MoeTextConfig, Qwen3_5MoeForCausalLM,
                    {"model_type": "qwen3_5_moe_text", **HYBRID, **EXPERTS, "shared_expert_intermediate_size": 64}),
    "qwen3_moe": (Qwen3MoeConfig, Qwen3MoeForCausalLM,
                  {"model_type": "qwen3_moe", **DECODER, **EXPERTS, "num_hidden_layers": 3, "intermediate_size": 128,
                   "norm_topk_prob": True, "decoder_sparse_step": 1, "mlp_only_layers": [], "rope_theta": 10000.0,
                   "rope_scaling": None, "use_sliding_window": False, "sliding_window": None}),
}
# Spans 3 KV pages (PAGE = 128) so automatic CI checks exercise multi-page attention and chunking.
TOKENS = 300


def model_of(kind, text):
    config, model, _ = KINDS[kind]
    config = config(**{k: v for k, v in text.items() if k != "model_type"})
    config._attn_implementation = "eager"
    # The library's fast way through the experts has no float64.
    config._experts_implementation = "eager"
    return model(config).double().eval()


def logits_of(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def stored(kind, name, w):
    """The tensors that a released checkpoint has for the parameter `name`."""
    if kind != "qwen3_moe":
        return {name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name: w}
    fused = re.fullmatch(r"(.*\.experts)\.(gate_up|down)_proj", name)
    if not fused:
        return {name: w}
    parts = {}
    for e, of in enumerate(w):
        named = zip(("gate_proj", "up_proj"), of.chunk(2)) if fused[2] == "gate_up" else [("down_proj", of)]
        parts.update({f"{fused[1]}.{e}.{part}.weight": v.clone() for part, v in named})
    return parts


def q4_roundtrip_rows(w, group=64):
    """Matches ferrotensor_backend::q4::quantize_rows + dequantize with Q4Group::DEFAULT."""
    shape = w.shape
    v = w.float().contiguous().view(-1, group)
    mn = v.min(dim=1, keepdim=True).values
    mx = v.max(dim=1, keepdim=True).values
    s16 = ((mx - mn) / 15.0).half().float()
    m16 = mn.half().float()
    scaled = torch.where(s16 > 0, (v - m16) / s16, torch.zeros_like(v))
    # Rust f32::round rounds halfway away from zero; compute in f64 so 0.49999997 + 0.5 does not round to 1.
    q = torch.sign(scaled) * torch.floor(scaled.abs().double() + 0.5)
    q = q.float().clamp(0.0, 15.0)
    return (q * s16 + m16).view(shape)


def tiny(out, kind):
    torch.manual_seed(20261222)
    text = KINDS[kind][2]
    model = model_of(kind, text)
    state = {}
    q4_params = {}
    steers = ("in_proj_a.", "in_proj_b.", ".gate.", "expert_gate.", "conv1d.")
    for name, p in model.named_parameters():
        short = name.rsplit(".", 2)[-2:]
        if name.endswith("A_log"):
            w = torch.log(torch.rand_like(p) * 4 + 0.05)
        elif name.endswith("dt_bias"):
            w = torch.randn_like(p)
        elif name.endswith("linear_attn.norm.weight"):
            w = 1 + 0.2 * torch.randn_like(p)
        elif short[0].endswith("norm"):
            w = 0.1 * torch.randn_like(p) + (kind == "qwen3_moe")
        elif "conv1d" in name:
            w = 0.6 * torch.randn_like(p)
        elif "embed_tokens" in name:
            w = torch.randn_like(p)
        else:
            w = 0.15 * torch.randn_like(p)
        # The reference computes with the values that the file holds. Experts are stored as f16 on the GPU.
        w = w.half().float() if "expert" in name else w.float()
        p.data = w.double()
        state.update(stored(kind, name, w))
        kept = w.ndim < 2 or any(part in name for part in steers)
        q4_params[name] = q4_roundtrip_rows(w).double() if (".layers." in name and not kept) else w.double()
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    released = text if kind == "qwen3_moe" else {"model_type": kind, "tie_word_embeddings": False, "text_config": text}
    (out / "config.json").write_text(json.dumps(released, indent=1))
    ids = torch.randint(0, text["vocab_size"], (TOKENS,)).tolist()
    logits = logits_of(model, ids)
    model.load_state_dict(q4_params, strict=True)
    logits_q4 = logits_of(model, ids)
    model_f32 = model_of(kind, text).float()
    model_f32.load_state_dict({k: v.float() for k, v in q4_params.items()}, strict=True)
    logits_q4_f32 = logits_of(model_f32, ids).double()
    denom = max(float(logits_q4.abs().max().item()), 1e-12)
    q4_f32_rel = float((logits_q4_f32 - logits_q4).abs().max().item()) / denom
    save_file(
        {
            "ids": torch.tensor(ids),
            "logits": logits.contiguous(),
            "logits_q4": logits_q4.contiguous(),
            "q4_f32_rel": torch.tensor([q4_f32_rel], dtype=torch.float64),
        },
        out / "expected.safetensors",
    )
    print(
        f"{kind}: {len(state)} tensors, {TOKENS} tokens, largest logit {logits.abs().max():.2f}, "
        f"q4 f32-vs-f64 {q4_f32_rel:.2e}"
    )


def released(out, folder, ids):
    released = json.loads((folder / "config.json").read_text())
    text = released.get("text_config", released)
    model = model_of("qwen3_5", text)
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
        tiny(out, sys.argv[2] if len(sys.argv) > 2 else "qwen3_5")
