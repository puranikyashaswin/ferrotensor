#!/usr/bin/env python3
"""What `transformers` computes for a reduced Qwen4, as a fixture for tests/gpu_qwen4_paged.rs of
ferrotensor-graph.

Usage: python3 qwen4_reference.py OUT_DIR

Writes a small random model in the layout of the released checkpoint (the text model under `text_config`
and `model.language_model.`, the n-gram table in shards): config.json, model.safetensors, and
expected.safetensors with three texts in `ids` and the logits of all their positions in `logits`. The
second text has nothing in common with the first; the third starts like the first. The indexer keeps
64 tokens, so that most tokens of a text choose the keys that they see. `logits_f16_cache` are the same
with every key and value rounded to f16, as in an f16 cache. `logits_q4` are those of the first text
with the weights rounded to 4 bits that a pack has in 4 bits. It runs in float64, apart from the steps
that the library itself takes in float32 (norms, the delta rule, the scores of the indexer, the softmax
of a router). Every weight is an f16 value, so that a model with f16 weights has the same logits.

Needs torch, transformers (run with 5.26.0) and safetensors.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as library
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

TEXT = {
    "vocab_size": 300, "hidden_size": 64, "num_hidden_layers": 6, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 32, "hidden_act": "silu", "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
    "tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0.0, "eos_token_id": 2,
    "layer_types": ["linear_attention", "linear_attention", "indexed_attention"] * 2,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4, "output_gate_type": "sigmoid",
    "num_experts": 12, "num_experts_per_tok": 3, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 128,
    "norm_topk_prob": True, "hc_count": 4, "hc_lowrank": 16,
    "ple_layer_ids": [2], "ple_embed_dim": 32, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
    "ngram_vocab_size_base": 64, "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 4,
    "indexer_n_heads": 3, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 64,
    "indexer_compress_ratio": 4, "mtp_num_hidden_layers": 0,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                        "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
}
# Spans 3 KV pages (PAGE = 128).
TOKENS = 300
# The tokens that the third text shares with the first: more than a page and not a whole number of them.
SHARED = 142
# Where the first text has the token that ends a document: the last token of a step of 33, and the last
# but one of another. An n-gram does not reach over it.
ENDS = [32, 64]
# Texts whose closest choice of keys is closer than this are drawn again.
CLOSEST = 1e-5
# What a pack keeps in f16, and what no pack has in 4 bits.
KEPT = ("mlp.gate.", "shared_expert_gate.", "hyper_connection", "in_proj_a.", "in_proj_b.", "indexer.",
        "conv1d.", "ngram_embedding.")


class Choices:
    """How the indexer chooses. Two groups that none of its heads likes both have the score 0, and `topk`
    promises no order for them; the library has another way, a stable sort, which takes the first of them, as
    Ferrotensor does. `closest` is the least lead of the last group that a token takes over the first that it
    does not, as a part of the largest score: under the error of f32 the choice hangs on rounding."""

    def __init__(self):
        self.closest, self.choose = 1.0, library.select_topk_indices
        library.select_topk_indices = self

    def __call__(self, scores, budget):
        if scores.shape[-1] > budget:
            ranked = scores.sort(dim=-1, descending=True).values
            last, next_one = ranked[..., budget - 1], ranked[..., budget]
            contested = (next_one >= 0) & (last > 0)
            lead = ((last - next_one) / ranked[..., 0])[contested]
            self.closest = min([self.closest, *lead.tolist()])
        return self.choose(scores, budget, deterministic=True)


def logits_of(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def with_f16_cache(run):
    """What `run` gives while attention sees keys and values rounded to f16."""
    plain = library.eager_attention_forward

    def rounded(layer, query, key, value, *args, **kwargs):
        return plain(layer, query, key.half().to(key), value.half().to(value), *args, **kwargs)

    library.eager_attention_forward = rounded
    try:
        return run()
    finally:
        library.eager_attention_forward = plain


def q4_roundtrip_rows(w):
    """Matches ferrotensor_backend::q4::quantize_rows + dequantize with the largest group of a row."""
    group = next(g for g in (64, 32, 16) if w.shape[-1] % g == 0)
    v = w.float().contiguous().view(-1, group)
    mn = v.min(dim=1, keepdim=True).values
    mx = v.max(dim=1, keepdim=True).values
    s16 = ((mx - mn) / 15.0).half().float()
    m16 = mn.half().float()
    scaled = torch.where(s16 > 0, (v - m16) / s16, torch.zeros_like(v))
    # Rust f32::round rounds halfway away from zero; compute in f64 so 0.49999997 + 0.5 does not round to 1.
    q = torch.sign(scaled) * torch.floor(scaled.abs().double() + 0.5)
    q = q.float().clamp(0.0, 15.0)
    return (q * s16 + m16).view(w.shape)


def weight_like(name, p):
    """The sizes of the weights keep the logits from hanging on the f16 rounding of an operand, as those of a
    released model do not: small projections, routers whose nearly tied experts have little weight, and
    attention that adds little where rounding changes the keys that a token sees."""
    if name.endswith("A_log"):
        return torch.log(torch.rand_like(p) * 4 + 0.05)
    if name.endswith("dt_bias"):
        return torch.randn_like(p)
    if name.endswith("linear_attn.norm.weight"):
        return 1 + 0.2 * torch.randn_like(p)
    if p.ndim == 1:
        return 0.1 * torch.randn_like(p)
    if "conv1d" in name:
        return 0.6 * torch.randn_like(p)
    if "embed" in name:
        return torch.randn_like(p)
    if name.endswith("mlp.gate.weight"):
        return 1.2 * torch.randn_like(p)
    if name.endswith("self_attn.o_proj.weight"):
        return 0.02 * torch.randn_like(p)
    return 0.07 * torch.randn_like(p)


def stored(name, w):
    """The tensors that a released checkpoint has for the parameter `name`."""
    name = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
    if not name.endswith("ngram_embedding.weight"):
        return {name: w}
    shards = w.chunk(TEXT["split_ngram_parts"])
    assert len({shard.shape for shard in shards}) == 1
    return {name.replace(".weight", f".shard_{s}.weight"): shard.clone() for s, shard in enumerate(shards)}


def main(out):
    torch.manual_seed(20261231)
    config = Qwen4MoeTextConfig(**TEXT)
    config._attn_implementation = "eager"
    # The library's fast way through the experts has no float64.
    config._experts_implementation = "eager"
    model = library.Qwen4MoeForCausalLM(config).double().eval()
    state, q4 = {}, {}
    for name, p in model.named_parameters():
        w = weight_like(name, p.float()).half().float()
        p.data = w.double()
        state.update(stored(name, w))
        if ".layers." in name and w.ndim > 1 and not any(part in name for part in KEPT):
            q4[name] = q4_roundtrip_rows(w).double()
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    text = {"model_type": "qwen4_moe_text", **TEXT}
    released = {"model_type": "qwen4_moe", "tie_word_embeddings": False, "text_config": text}
    (out / "config.json").write_text(json.dumps(released, indent=1))
    texts = lambda: torch.stack([logits_of(model, row.tolist()) for row in ids])
    while True:
        ids = torch.randint(3, TEXT["vocab_size"], (3, TOKENS))
        ids[0, ENDS] = TEXT["eos_token_id"]
        ids[2, :SHARED] = ids[0, :SHARED]
        choices = Choices()
        logits, logits_f16_cache = texts(), with_f16_cache(texts)
        library.select_topk_indices = choices.choose
        if choices.closest > CLOSEST:
            break
    choices = Choices()
    for name, p in model.named_parameters():
        p.data = q4.get(name, p.data)
    expected = {"ids": ids, "logits": logits, "logits_f16_cache": logits_f16_cache,
                "logits_q4": logits_of(model, ids[0].tolist())}
    save_file({k: v.contiguous() for k, v in expected.items()}, out / "expected.safetensors")
    print(f"{len(state)} tensors, {len(q4)} of them also in 4 bits, 3 texts of {TOKENS} tokens, "
          f"largest logit {logits.abs().max():.2f}, closest choice of keys {choices.closest:.1e}")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    main(out)
