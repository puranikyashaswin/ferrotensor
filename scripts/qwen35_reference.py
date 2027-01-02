#!/usr/bin/env python3
"""What `transformers` computes for the text models of Qwen3.5 and for Qwen3 with experts, as a
fixture for tests/gpu_qwen35.rs of ferrotensor-graph.

Usage: python3 qwen35_reference.py OUT_DIR [qwen3_5 | qwen3_5_moe | qwen3_moe]

Writes a small random model of that kind in the layout of the released checkpoints (for Qwen3.5 the
text model under `text_config` and `model.language_model.`): config.json, model.safetensors, and
expected.safetensors with three texts in `ids` and the logits of all their positions in `logits`. The
second text has nothing in common with the first; the third starts like the first. `logits_f16_cache`
are the same with every key and value rounded to f16, as in an f16 cache. It runs in float64,
apart from the steps that the library itself takes in float32 (norms, the delta rule, the softmax of a
router). Every weight is an f16 value, so that a model with f16 weights has the same logits.
`logits_q4` are those of the first text with the projections of the layers rounded to 4 bits as
Ferrotensor rounds them.

Needs torch, transformers (run with 5.24.1) and safetensors.
"""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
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
                   "rope_scaling": None, "use_sliding_window": False, "sliding_window": None,
                   # One of the three has the token table for its head.
                   "tie_word_embeddings": True}),
}
# Spans 3 KV pages (PAGE = 128) so automatic CI checks exercise multi-page attention and chunking.
TOKENS = 300
# The tokens that the third text shares with the first: more than a page and not a whole number of them.
SHARED = 140
# The lengths of the prompts taken from each text, and how many tokens the model then writes.
PROMPTS, WRITTEN = (21, 91, 131, 171, 201, 281), 4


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


def greedy_of(model, texts):
    """A row for each prompt: the number of its text, its length and the most likely tokens, one after the other.
    Without those where one leads the next by less than any kernel rounds, or ends the reply."""
    rows = []
    for number, text in enumerate(texts):
        for length in PROMPTS:
            ids, leads = text[:length].tolist(), []
            for _ in range(WRITTEN):
                last = logits_of(model, ids)[-1]
                first, second = last.topk(2).values
                leads.append((first - second) / last.abs().max())
                ids.append(int(last.argmax()))
            if min(leads) > 0.01 and DECODER["eos_token_id"] not in ids[length:]:
                rows.append([number, length, *ids[length:]])
    return torch.tensor(rows)


def with_f16_cache(model, run):
    """What `run` gives while the attention of `model` sees keys and values rounded to f16."""
    module = sys.modules[type(model).__module__]
    plain = module.eager_attention_forward

    def rounded(layer, query, key, value, *args, **kwargs):
        return plain(layer, query, key.half().to(key), value.half().to(value), *args, **kwargs)

    module.eager_attention_forward = rounded
    try:
        return run()
    finally:
        module.eager_attention_forward = plain


def set_weights(model, weights):
    """Sets every parameter by its name; a tied head has none of its own."""
    for name, p in model.named_parameters():
        p.data = weights[name].to(p.dtype)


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
    """The sizes of the weights keep the logits from hanging on the f16 rounding of an operand, as those of a
    released model do not: small projections, and routers whose nearly tied experts have little weight."""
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
        elif name.endswith("mlp.gate.weight"):
            w = 1.2 * torch.randn_like(p)
        else:
            w = 0.07 * torch.randn_like(p)
        w = w.half().float()
        p.data = w.double()
        state.update(stored(kind, name, w))
        kept = w.ndim < 2 or any(part in name for part in steers)
        q4_params[name] = q4_roundtrip_rows(w).double() if (".layers." in name and not kept) else w.double()
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    released = text if kind == "qwen3_moe" else {"model_type": kind, "tie_word_embeddings": False, "text_config": text}
    (out / "config.json").write_text(json.dumps(released, indent=1))
    ids = torch.randint(0, text["vocab_size"], (3, TOKENS))
    ids[2, :SHARED] = ids[0, :SHARED]
    texts = lambda: torch.stack([logits_of(model, row.tolist()) for row in ids])
    logits, logits_f16_cache = texts(), with_f16_cache(model, texts)
    greedy = greedy_of(model, ids)
    set_weights(model, q4_params)
    logits_q4 = logits_of(model, ids[0].tolist())
    save_file(
        {
            "ids": ids.contiguous(),
            "logits": logits.contiguous(),
            "logits_f16_cache": logits_f16_cache.contiguous(),
            "logits_q4": logits_q4.contiguous(),
            "greedy": greedy,
            "greedy_q4": greedy_of(model, ids),
        },
        out / "expected.safetensors",
    )
    print(
        f"{kind}: {len(state)} tensors, 3 texts of {TOKENS} tokens, largest logit {logits.abs().max():.2f}, "
        f"{len(greedy)} greedy replies"
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tiny(out, sys.argv[2] if len(sys.argv) > 2 else "qwen3_5")
