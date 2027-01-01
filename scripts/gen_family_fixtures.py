#!/usr/bin/env python3
"""Write a tiny random checkpoint per model family and its Hugging Face
transformers logits and gradients.

Each row of FAMILIES is one family: a transformers class, the config values
the family changes, a seed and a function that asserts, on the transformers
model, that the feature under test is live. Every weight, including biases
and norm scales, is random and of order 0.1 to 1, so a dropped bias or a
missing RoPE scaling moves the logits visibly. The config is written in the
layout of the configs on the Hugging Face hub and read back by transformers,
so both sides load the same file. A row has its own generator, so adding a row
does not change the others. The bloom, gpt2, gpt_neo, gpt_neox and opt rows have
their own writers too: BLOOM uses `transformer.word_embeddings`,
`transformer.word_embeddings_layernorm`, `transformer.h.N.self_attention.*` with
head-interleaved `query_key_value`, `self_attention.dense`, ALiBi position
biases and a tied head; GPT-2 names, fused `c_attn` and Conv1D weights stored as
[in, out] differ from the Llama layout of the other rows, GPT-Neo uses
`transformer.h.N.attn.attention.*` and `transformer.h.N.mlp.*` with unscaled
attention scores and per-layer global or local attention, GPT-NeoX uses
`gpt_neox.layers.N.*` with head-interleaved `attention.query_key_value`,
`attention.dense`, partial RoPE, parallel or sequential residuals and
`embed_out.weight`, OPT uses `model.decoder.*` names with a fixed `+2`
offset on `embed_positions.weight`, and StarCoder2 uses `model.layers.N.*`
with LayerNorm, GQA, full RoPE, a sliding window, biases on all six block
linears and a plain GELU-tanh MLP (`mlp.c_fc`, `mlp.c_proj`), and Phi uses
`model.layers.N.*` with a single shared LayerNorm, parallel residuals, partial
RoPE, `self_attn.dense`, biases on all six block linears and on `lm_head`, a
plain GELU-new MLP (`mlp.fc1`, `mlp.fc2`) and an untied head, and Falcon (7b
form) uses `transformer.h.N.*` with a single shared LayerNorm, parallel
residuals, full RoPE, contiguous MQA `self_attention.query_key_value`,
`self_attention.dense`, a plain GELU MLP (`mlp.dense_h_to_4h`,
`mlp.dense_4h_to_h`), no linear biases and a tied head, and StableLM uses
`model.layers.N.*` with LayerNorm, GQA, partial RoPE, optional QKV biases,
optional parallel residuals sharing `input_layernorm`, a SwiGLU MLP without
biases and an untied head, and OLMo 2 uses `model.layers.N.*` with RMSNorm
after attention and MLP, whole-width q and k norms, GQA, no linear biases, an
untied head and a RoPE base of 500000.

`ferrotensor-trainer/tests/family_parity.rs` loads each checkpoint on the GPU
and compares its logits, and the gradients of its LoRA adapters, with the
ones written here. CI runs this script and passes the output directory to
that test as FERROTENSOR_FAMILY_FIXTURES.

Usage (torch, transformers and safetensors installed):

    python scripts/gen_family_fixtures.py OUT_DIR [--only NAME ...]
    python scripts/gen_family_fixtures.py --real MODEL_DIR OUT_DIR

Output, for each family NAME:
    OUT_DIR/NAME/model/config.json         the checkpoint config
    OUT_DIR/NAME/model/model.safetensors   weights in Hugging Face layout,
                                           f32, without lm_head.weight when
                                           the embeddings are tied (bloom and
                                           bloom_six_heads: the
                                           `transformer.word_embeddings`,
                                           `transformer.word_embeddings_layernorm`,
                                           `transformer.h.N.*` and
                                           `transformer.ln_f` names; gpt2: the
                                           names of the hub checkpoint, with no
                                           `transformer.` prefix, and the
                                           `attn.bias` and `attn.masked_bias`
                                           buffers; gpt_neo: the
                                           `transformer.h.N.*` names and the
                                           `attn.attention.bias` and
                                           `attn.attention.masked_bias` buffers;
                                           gpt_neox and gpt_neox_sequential: the
                                           `gpt_neox.layers.N.*` names,
                                           `embed_out.weight` and the
                                           `attention.bias`,
                                           `attention.masked_bias` and
                                           `attention.rotary_emb.inv_freq`
                                           buffers; opt: the `model.decoder.*`
                                           names of OPTForCausalLM)
    OUT_DIR/NAME/expected.safetensors      `logits` [1, seq, vocab] and
                                           `grad.<name>` [out, in] of the
                                           loss below for every decoder-block
                                           linear weight (bloom, bloom_six_heads,
                                           gpt_neox and gpt_neox_sequential: in
                                           the Ferrotensor `model.layers.N.*`
                                           names, with head-interleaved
                                           `query_key_value` split per head into
                                           q, k and v; gpt2: in the
                                           Ferrotensor names, with `c_attn`
                                           split into q, k and v and every
                                           Conv1D weight transposed; gpt_neo
                                           and opt: in the Ferrotensor
                                           `model.layers.N.*` names)
    OUT_DIR/NAME/cases.json                input ids, targets, loss, versions

`--real` records transformers' float32 logits of a real checkpoint on 8
prompts instead: OUT_DIR holds `cases.json` (the token ids of each prompt,
from the checkpoint's own tokenizer, with the BOS token the tokenizer adds)
and `logits.safetensors` (`logits.<n>`: the `[tokens, vocab]` logits of prompt
n). `ferrotensor-trainer/tests/llama3_rope.rs` compares Ferrotensor's logits
with these.
"""

import argparse
import copy
import json
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import transformers
from safetensors.torch import save_file

VOCAB = 96
HIDDEN = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = HIDDEN // HEADS
LAYERS = 2
FFN = 128

# Qwen3 uses head_dim * heads different from hidden_size, as in the released
# models.
QWEN3_HEAD_DIM = 32

IDS = [3, 17, 5, 29, 0, 11, 23, 8, 60, 42, 7, 51]
TARGETS = IDS[1:] + [33]

# GPT-2: vocabulary of 97 (odd, so no kernel can rely on a multiple of 4) and
# an MLP of 4 * HIDDEN, which is what `n_inner: null` means.
GPT2_VOCAB = 97
GPT2_POSITIONS = 128
GPT2_EPS = 1e-5
GPT2_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.c_proj",
                "mlp.c_fc", "mlp.c_proj"]

# GPT-Neo: learned positions, LayerNorm epsilon 1e-5, unscaled attention
# scores, alternating global/local attention layers and an MLP of 4 * HIDDEN,
# which is what `intermediate_size: null` means.
GPT_NEO_POSITIONS = 128
GPT_NEO_EPS = 1e-5
GPT_NEO_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                   "self_attn.out_proj", "mlp.c_fc", "mlp.c_proj"]

# GPT-NeoX: LayerNorm epsilon 1e-5, partial RoPE (rotary_pct 0.5),
# head-interleaved query_key_value, attention.dense and optional parallel
# attention and MLP residuals.
GPT_NEOX_POSITIONS = 128
GPT_NEOX_EPS = 1e-5
GPT_NEOX_ROTARY_PCT = 0.5
GPT_NEOX_ROTARY_DIM = int(HEAD_DIM * GPT_NEOX_ROTARY_PCT)
GPT_NEOX_THETA = 10_000.0
GPT_NEOX_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                    "self_attn.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]

# BLOOM: LayerNorm with bias (including word_embeddings_layernorm), ALiBi
# position biases, head-interleaved query_key_value, self_attention.dense and
# a plain MLP of 4 * hidden_size. The six-head row uses hidden_size 96 so
# head_dim stays 16 while testing the non-power-of-two slope formula.
BLOOM_EPS = 1e-5
BLOOM_SIX_HEADS = 6
BLOOM_SIX_HIDDEN = BLOOM_SIX_HEADS * HEAD_DIM
BLOOM_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                 "self_attn.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]

# OPT: learned positions with fixed offset 2, LayerNorm epsilon 1e-5 and a
# plain ReLU MLP.
OPT_POSITIONS = 128
OPT_POSITION_OFFSET = 2
OPT_EPS = 1e-5
OPT_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
               "fc1", "fc2"]

# StarCoder2: LayerNorm epsilon 1e-5, GQA, full RoPE, sliding window shorter
# than IDS, biases on all six block linears and a plain GELU-tanh MLP.
STARCODER2_POSITIONS = 128
STARCODER2_EPS = 1e-5
STARCODER2_THETA = 100_000.0
STARCODER2_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.o_proj", "mlp.c_fc", "mlp.c_proj"]

# Phi: single shared LayerNorm, parallel residuals, partial RoPE (0.4,
# rotary_dim 8 of head_dim 20), biases on all six block linears and on
# lm_head, plain GELU-new MLP and an untied head.
PHI_HEADS = 2
PHI_KV_HEADS = 2
PHI_HEAD_DIM = 20
PHI_HIDDEN = PHI_HEADS * PHI_HEAD_DIM
PHI_FFN = 64
PHI_POSITIONS = 128
PHI_EPS = 1e-5
PHI_THETA = 10_000.0
PHI_ROTARY_FACTOR = 0.4
PHI_ROTARY_DIM = int(PHI_HEAD_DIM * PHI_ROTARY_FACTOR)
PHI_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.dense", "mlp.fc1", "mlp.fc2"]

# Falcon (7b form): single shared LayerNorm, parallel residuals, full RoPE,
# contiguous MQA query_key_value, self_attention.dense, no linear biases,
# plain GELU MLP of ffn_hidden_size (non-4x to prove the key is read) and a
# tied head.
FALCON_POSITIONS = 128
FALCON_EPS = 1e-5
FALCON_THETA = 50_000.0
FALCON_LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                  "self_attn.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"]

# StableLM: LayerNorm with bias, GQA, partial RoPE (0.25, rotary_dim 4 of
# head_dim 16), optional QKV biases, optional parallel residuals sharing
# input_layernorm, SwiGLU MLP without biases and an untied head.
STABLELM_POSITIONS = 128
STABLELM_EPS = 1e-5
STABLELM_THETA = 10_000.0
STABLELM_ROTARY_FACTOR = 0.25
STABLELM_ROTARY_DIM = int(HEAD_DIM * STABLELM_ROTARY_FACTOR)

# OLMo 2: RMSNorm after attention and MLP, whole-width q and k norms, GQA,
# no linear biases, untied head and RoPE base 500000.
OLMO2_POSITIONS = 128
OLMO2_EPS = 1e-6
OLMO2_ALT_EPS = 1e-1
OLMO2_THETA = 500_000.0

LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

# What every row shares; a row adds or replaces keys.
BASE_CONFIG = {
    "attention_dropout": 0.0,
    "bos_token_id": 62,
    "eos_token_id": 63,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "initializer_range": 0.02,
    "intermediate_size": FFN,
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "num_key_value_heads": KV_HEADS,
    "tie_word_embeddings": True,
    "torch_dtype": "float32",
    "use_cache": False,
    "vocab_size": VOCAB,
}

QWEN2_THETA = 1_000_000.0
QWEN2_EPS = 1e-6
SMOLLM3_THETA = 2_000_000.0

# A window of 4 tokens over the 12 of IDS: from the 5th token on, a token
# cannot see the whole sequence.
WINDOW = 4

MISTRAL_THETA = 10_000.0

GRANITE_EMBEDDING_MULT = 3.5
GRANITE_RESIDUAL_MULT = 0.4
# Distinct from 1 / sqrt(HEAD_DIM) = 0.25.
GRANITE_ATTENTION_MULT = 0.125
GRANITE_LOGITS_SCALING = 2.5

LLAMA3_THETA = 500_000.0
LLAMA3_SCALING = {
    "factor": 8.0,
    "high_freq_factor": 4.0,
    "low_freq_factor": 1.0,
    "original_max_position_embeddings": 64,
    "rope_type": "llama3",
}


def uniform(shape, scale, generator):
    return (torch.rand(shape, generator=generator) * 2 - 1) * scale


def check_qwen2(model, config):
    """Biased query, key and value projections and a RoPE base of 1e6."""
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is not None and attn.k_proj.bias is not None
    assert attn.v_proj.bias is not None and attn.o_proj.bias is None
    assert attn.q_proj.bias.abs().max() > 0.1, "the biases are not random"
    expected_inv_freq = 1.0 / QWEN2_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected_inv_freq)


def check_qwen3(model, config):
    """Qwen3: bias-free projections, per-head q/k norms, head_dim != hidden/heads,
    tied embeddings, and a RoPE base of 1e6."""
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is None and attn.o_proj.bias is None
    assert attn.q_norm.weight.shape == (QWEN3_HEAD_DIM,)
    assert attn.k_norm.weight.shape == (QWEN3_HEAD_DIM,)
    assert attn.q_norm.weight.abs().max() > 0.1
    assert attn.k_norm.weight.abs().max() > 0.1
    assert HEADS * QWEN3_HEAD_DIM != HIDDEN
    assert model.config.head_dim == QWEN3_HEAD_DIM
    expected_inv_freq = 1.0 / QWEN2_THETA ** (
        torch.arange(0, QWEN3_HEAD_DIM, 2, dtype=torch.float32) / QWEN3_HEAD_DIM)
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected_inv_freq)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_norms = model(input_ids=ids).logits
        plain = copy.deepcopy(model)
        for layer in plain.model.layers:
            layer.self_attn.q_norm = torch.nn.Identity()
            layer.self_attn.k_norm = torch.nn.Identity()
        without_norms = plain(input_ids=ids).logits
    moved = (with_norms - without_norms).abs().max().item()
    assert moved > 0.05, f"q_norm/k_norm weights do not change the logits ({moved})"


def check_llama3(model, config):
    """No biases, and the Llama 3 scaling is really applied: the table differs
    from plain RoPE in the divided pairs and in the blended one, and agrees in
    the kept one."""
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is None and attn.o_proj.bias is None
    plain = 1.0 / LLAMA3_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    ratio = model.model.rotary_emb.inv_freq / plain
    assert getattr(model.model.rotary_emb, "rope_type", "llama3") == "llama3"
    assert abs(ratio[0].item() - 1.0) < 1e-6, ratio
    assert abs(ratio[-1].item() - 1.0 / LLAMA3_SCALING["factor"]) < 1e-6, ratio
    assert (ratio[1].item() - 1.0 / LLAMA3_SCALING["factor"]) > 0.05 and ratio[1].item() < 0.95, ratio


def logits_without_window(model, window_layers):
    """The logits of `model` and of a copy with the window switched off.

    `window_layers` are the layers whose window must be live. The asserts
    read the window off the transformers layers themselves, and the second
    forward pass shows that it changes the output, so a config key that
    transformers ignored cannot pass."""
    for index, layer in enumerate(model.model.layers):
        expected = WINDOW if index in window_layers else None
        # Mistral's attention reads the window from the config at each call.
        actual = getattr(layer.self_attn, "sliding_window", model.config.sliding_window)
        assert actual == expected, (index, actual)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_window = model(input_ids=ids).logits
        plain = copy.deepcopy(model)
        plain.config.sliding_window = None
        plain.config.use_sliding_window = False
        plain.config.layer_types = ["full_attention"] * LAYERS
        for layer in plain.model.layers:
            layer.self_attn.sliding_window = None
            if hasattr(layer, "attention_type"):
                layer.attention_type = "full_attention"
        if hasattr(plain.model, "has_sliding_layers"):
            plain.model.has_sliding_layers = False
        full = plain(input_ids=ids).logits
    moved = (with_window - full).abs().max().item()
    assert moved > 0.05, f"the window of {WINDOW} tokens does not change the logits ({moved})"
    # The first WINDOW tokens see everything either way.
    torch.testing.assert_close(with_window[0, :WINDOW], full[0, :WINDOW])
    return moved


def check_mistral(model, config):
    """No biases, and a window of 4 tokens on every layer: Mistral applies
    `sliding_window` whenever it is set."""
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is None and attn.o_proj.bias is None
    assert config.sliding_window == WINDOW
    expected_inv_freq = 1.0 / MISTRAL_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected_inv_freq)
    logits_without_window(model, window_layers=set(range(LAYERS)))


def check_phi3(model, config):
    """Phi-3 keeps its fused qkv and gate_up weights, an untied lm_head and a
    window of 4 tokens on every layer."""
    attn = model.model.layers[0].self_attn
    assert attn.qkv_proj.weight.shape == (
        HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM, HIDDEN)
    assert model.model.layers[0].mlp.gate_up_proj.weight.shape == (2 * FFN, HIDDEN)
    assert getattr(attn, "qkv_proj").bias is None and attn.o_proj.bias is None
    assert config.sliding_window == WINDOW
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    logits_without_window(model, window_layers=set(range(LAYERS)))


def check_qwen2_window(model, config):
    """Qwen2 with `use_sliding_window` and `max_window_layers` 1: layer 0
    attends to the whole sequence and layer 1 to a window of 4 tokens."""
    assert config.use_sliding_window and config.sliding_window == WINDOW
    assert list(config.layer_types) == ["full_attention", "sliding_attention"], config.layer_types
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is not None and attn.q_proj.bias.abs().max() > 0.1
    logits_without_window(model, window_layers={1})


def check_granite(model, config):
    """Granite: all four scaling multipliers match the config and each one
    alone moves the logits."""
    attn = model.model.layers[0].self_attn
    assert attn.q_proj.bias is None and attn.o_proj.bias is None
    assert model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr()
    assert config.embedding_multiplier == GRANITE_EMBEDDING_MULT
    assert config.residual_multiplier == GRANITE_RESIDUAL_MULT
    assert config.attention_multiplier == GRANITE_ATTENTION_MULT
    assert config.logits_scaling == GRANITE_LOGITS_SCALING
    assert attn.scaling == GRANITE_ATTENTION_MULT, attn.scaling
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_scales = model(input_ids=ids).logits
        checks = []
        plain = copy.deepcopy(model)
        plain.config.embedding_multiplier = 1.0
        plain.model.embedding_multiplier = 1.0
        checks.append(("embedding_multiplier", plain(input_ids=ids).logits))

        plain = copy.deepcopy(model)
        plain.config.residual_multiplier = 1.0
        for layer in plain.model.layers:
            layer.residual_multiplier = 1.0
        checks.append(("residual_multiplier", plain(input_ids=ids).logits))

        plain = copy.deepcopy(model)
        default_scale = HEAD_DIM ** -0.5
        plain.config.attention_multiplier = default_scale
        for layer in plain.model.layers:
            layer.self_attn.scaling = default_scale
        checks.append(("attention_multiplier", plain(input_ids=ids).logits))

        plain = copy.deepcopy(model)
        plain.config.logits_scaling = 1.0
        plain.logits_scaling = 1.0
        checks.append(("logits_scaling", plain(input_ids=ids).logits))
    for name, without in checks:
        moved = (with_scales - without).abs().max().item()
        assert moved > 0.05, f"granite {name} does not change the logits ({moved})"


def check_smollm3(model, config):
    """Layer 0 uses RoPE, layer 1 is NoPE, base theta is 2e6, and turning
    RoPE on for layer 1 moves the logits."""
    attn0 = model.model.layers[0].self_attn
    attn1 = model.model.layers[1].self_attn
    assert attn0.q_proj.bias is None and attn0.o_proj.bias is None
    assert attn0.use_rope == 1, attn0.use_rope
    assert attn1.use_rope == 0, attn1.use_rope
    expected_inv_freq = 1.0 / SMOLLM3_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected_inv_freq)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_nope = model(input_ids=ids).logits
        all_rope = copy.deepcopy(model)
        all_rope.model.layers[1].self_attn.use_rope = 1
        with_all_rope = all_rope(input_ids=ids).logits
    moved = (with_nope - with_all_rope).abs().max().item()
    assert moved > 0.05, f"NoPE on layer 1 does not change the logits ({moved})"


def check_gpt2(model, config):
    """GELU tanh, LayerNorm with epsilon 1e-5 and biases, a fused `c_attn`
    and learned positions that move the logits."""
    block = model.transformer.h[0]
    assert config.activation_function == "gelu_new" and config.n_inner is None
    assert type(block.mlp.act).__name__ == "NewGELUActivation", type(block.mlp.act)
    assert block.ln_1.eps == GPT2_EPS and model.transformer.ln_f.eps == GPT2_EPS
    assert block.ln_1.bias is not None and block.ln_1.bias.abs().max() > 0.1
    assert block.attn.c_attn.weight.shape == (HIDDEN, 3 * HIDDEN)
    assert block.attn.c_attn.bias.abs().max() > 0.1, "the biases are not random"
    assert block.mlp.c_fc.weight.shape == (HIDDEN, 4 * HIDDEN)
    assert model.transformer.wpe.weight.shape == (GPT2_POSITIONS, HIDDEN)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_positions = model(input_ids=ids).logits
        saved = model.transformer.wpe.weight.clone()
        model.transformer.wpe.weight.zero_()
        without_positions = model(input_ids=ids).logits
        model.transformer.wpe.weight.copy_(saved)
    moved = (with_positions - without_positions).abs().max().item()
    assert moved > 0.05, f"the position table does not change the logits ({moved})"


def check_gpt_neo(model, config):
    """GPT-Neo: LayerNorm with bias, learned positions, unscaled attention,
    global layer 0 and local layer 1 with window 4, no q/k/v biases, biased
    out_proj and MLP, and 4 * HIDDEN intermediate size."""
    decoder = model.transformer
    block0 = decoder.h[0]
    block1 = decoder.h[1]
    attn0 = block0.attn.attention
    attn1 = block1.attn.attention
    assert list(config.attention_layers) == ["global", "local"], config.attention_layers
    assert config.window_size == WINDOW, config.window_size
    assert config.activation_function == "gelu_new" and config.intermediate_size is None
    assert type(block0.mlp.act).__name__ == "NewGELUActivation", type(block0.mlp.act)
    assert block0.ln_1.eps == GPT_NEO_EPS and decoder.ln_f.eps == GPT_NEO_EPS
    assert block0.ln_1.bias is not None and block0.ln_1.bias.abs().max() > 0.1
    assert attn0.attention_type == "global", attn0.attention_type
    assert attn1.attention_type == "local", attn1.attention_type
    assert getattr(attn1, "window_size", config.window_size) == WINDOW
    assert attn0.q_proj.bias is None and attn0.k_proj.bias is None and attn0.v_proj.bias is None
    assert attn0.out_proj.bias is not None and attn0.out_proj.bias.abs().max() > 0.1
    assert block0.mlp.c_fc.bias is not None and block0.mlp.c_proj.bias is not None
    assert block0.mlp.c_fc.weight.shape == (4 * HIDDEN, HIDDEN)
    assert block0.mlp.c_proj.weight.shape == (HIDDEN, 4 * HIDDEN)
    assert decoder.wpe.weight.shape == (GPT_NEO_POSITIONS, HIDDEN)
    assert len(IDS) > WINDOW

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        no_window = copy.deepcopy(model)
        for layer in no_window.transformer.h:
            bias = layer.attn.attention.bias
            layer.attn.attention.bias = torch.tril(torch.ones_like(bias))
        without_window = no_window(input_ids=ids).logits

        # q_proj has no bias, so scaling q_proj.weight scales attention scores
        # by 1 / sqrt(HEAD_DIM) without relying on internal scaling fields.
        scaled = copy.deepcopy(model)
        factor = HEAD_DIM ** -0.5
        for layer in scaled.transformer.h:
            layer.attn.attention.q_proj.weight.mul_(factor)
        with_scaled_scores = scaled(input_ids=ids).logits

    moved_window = (base - without_window).abs().max().item()
    assert moved_window > 0.05, (
        f"the local window of {WINDOW} does not change the logits ({moved_window})"
    )
    torch.testing.assert_close(base[0, :WINDOW], without_window[0, :WINDOW])

    moved_scale = (base - with_scaled_scores).abs().max().item()
    assert moved_scale > 0.05, (
        f"scaling attention scores does not change the logits ({moved_scale})"
    )


def _gpt_neox_variant(model, config, *, use_parallel_residual=None, rotary_pct=None):
    """Build a fresh GPTNeoXForCausalLM from a modified config and load
    `model`'s weights, since `rotary_ndims` and `inv_freq` are set in __init__."""
    alt_dict = config.to_dict()
    if use_parallel_residual is not None:
        alt_dict["use_parallel_residual"] = use_parallel_residual
    if rotary_pct is not None:
        alt_dict["rotary_pct"] = rotary_pct
        if isinstance(alt_dict.get("rope_parameters"), dict):
            alt_dict["rope_parameters"] = {
                **alt_dict["rope_parameters"],
                "partial_rotary_factor": rotary_pct,
            }
    alt_config = transformers.GPTNeoXConfig.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.GPTNeoXForCausalLM(alt_config).to(torch.float32).eval()
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".inv_freq")}
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all(k.endswith(".inv_freq") for k in result.missing_keys), result.missing_keys
    return alt


def check_gpt_neox(model, config):
    """GPT-NeoX: LayerNorm with bias, partial RoPE (rotary_dim = head_dim / 2),
    head-interleaved query_key_value, attention.dense, plain GELU MLP, and
    both use_parallel_residual and partial_rotary_factor move the logits."""
    backbone = model.gpt_neox
    block0 = backbone.layers[0]
    attn0 = block0.attention
    assert config.hidden_act == "gelu", config.hidden_act
    assert type(block0.mlp.act).__name__ in ("GELUActivation", "GELU"), type(block0.mlp.act)
    assert block0.input_layernorm.eps == GPT_NEOX_EPS
    assert backbone.final_layer_norm.eps == GPT_NEOX_EPS
    assert block0.input_layernorm.bias is not None and block0.input_layernorm.bias.abs().max() > 0.1
    assert block0.use_parallel_residual is config.use_parallel_residual
    assert attn0.query_key_value.weight.shape == (3 * HIDDEN, HIDDEN)
    assert attn0.query_key_value.bias is not None and attn0.query_key_value.bias.abs().max() > 0.1
    assert attn0.dense.bias is not None and attn0.dense.bias.abs().max() > 0.1
    assert block0.mlp.dense_h_to_4h.bias is not None and block0.mlp.dense_4h_to_h.bias is not None
    assert block0.mlp.dense_h_to_4h.weight.shape == (FFN, HIDDEN)
    assert block0.mlp.dense_4h_to_h.weight.shape == (HIDDEN, FFN)
    assert attn0.rotary_ndims == GPT_NEOX_ROTARY_DIM, attn0.rotary_ndims
    expected_inv_freq = 1.0 / GPT_NEOX_THETA ** (
        torch.arange(0, GPT_NEOX_ROTARY_DIM, 2, dtype=torch.float32) / GPT_NEOX_ROTARY_DIM)
    torch.testing.assert_close(backbone.rotary_emb.inv_freq, expected_inv_freq)

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        flipped = _gpt_neox_variant(
            model, config, use_parallel_residual=not config.use_parallel_residual)
        assert flipped.gpt_neox.layers[0].use_parallel_residual is (not config.use_parallel_residual)
        with_flipped = flipped(input_ids=ids).logits

        full_rope = _gpt_neox_variant(model, config, rotary_pct=1.0)
        assert full_rope.gpt_neox.layers[0].attention.rotary_ndims == HEAD_DIM
        assert full_rope.gpt_neox.rotary_emb.inv_freq.shape == (HEAD_DIM // 2,)
        with_full_rope = full_rope(input_ids=ids).logits

    moved_parallel = (base - with_flipped).abs().max().item()
    assert moved_parallel > 0.05, (
        f"flipping use_parallel_residual does not change the logits ({moved_parallel})"
    )
    moved_rope = (base - with_full_rope).abs().max().item()
    assert moved_rope > 0.05, (
        f"changing partial_rotary_factor to 1.0 does not change the logits ({moved_rope})"
    )


def check_bloom(model, config):
    """BLOOM: LayerNorm with bias (including word_embeddings_layernorm),
    head-interleaved query_key_value, self_attention.dense, a plain 4x MLP,
    and ALiBi slopes that move the logits."""
    hidden = config.hidden_size
    n_heads = config.n_head
    assert config.n_layer == LAYERS, config.n_layer
    assert n_heads in (HEADS, BLOOM_SIX_HEADS), n_heads
    assert hidden == n_heads * HEAD_DIM, (hidden, n_heads)
    assert config.apply_residual_connection_post_layernorm is False
    transformer = model.transformer
    block0 = transformer.h[0]
    attn0 = block0.self_attention
    assert transformer.word_embeddings.weight.shape == (VOCAB, hidden)
    assert transformer.word_embeddings_layernorm.eps == BLOOM_EPS
    assert transformer.word_embeddings_layernorm.bias is not None
    assert transformer.word_embeddings_layernorm.bias.abs().max() > 0.1
    assert block0.input_layernorm.eps == BLOOM_EPS
    assert transformer.ln_f.eps == BLOOM_EPS
    assert block0.input_layernorm.bias is not None
    assert block0.input_layernorm.bias.abs().max() > 0.1
    assert attn0.query_key_value.weight.shape == (3 * hidden, hidden)
    assert attn0.query_key_value.bias is not None and attn0.query_key_value.bias.abs().max() > 0.1
    assert attn0.dense.weight.shape == (hidden, hidden)
    assert attn0.dense.bias is not None and attn0.dense.bias.abs().max() > 0.1
    assert block0.mlp.dense_h_to_4h.weight.shape == (4 * hidden, hidden)
    assert block0.mlp.dense_h_to_4h.bias is not None
    assert block0.mlp.dense_4h_to_h.weight.shape == (hidden, 4 * hidden)
    assert block0.mlp.dense_4h_to_h.bias is not None
    sample = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32)
    torch.testing.assert_close(
        block0.mlp.gelu_impl(sample),
        torch.nn.functional.gelu(sample, approximate="tanh"),
        atol=1e-6,
        rtol=0.0,
    )

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits
        calls = [0] * len(transformer.h)
        hooks = []

        def make_hook(index):
            def zero_alibi(_module, args, kwargs):
                alibi = kwargs["alibi"]
                assert alibi is not None, f"layer {index} got alibi=None"
                calls[index] += 1
                return args, {**kwargs, "alibi": torch.zeros_like(alibi)}

            return zero_alibi

        try:
            for index, block in enumerate(transformer.h):
                hooks.append(
                    block.self_attention.register_forward_pre_hook(
                        make_hook(index), with_kwargs=True
                    )
                )
            without_alibi = model(input_ids=ids).logits
        finally:
            for hook in hooks:
                hook.remove()

    assert all(count == 1 for count in calls), (
        f"expected one ALiBi hook call per layer, got {calls}"
    )
    moved = (base - without_alibi).abs().max().item()
    assert moved > 0.05, f"zeroing ALiBi slopes does not change the logits ({moved})"


def check_opt(model, config):
    """OPT: learned positions with offset 2, ReLU, pre-LN and biases."""
    decoder = model.model.decoder
    block = decoder.layers[0]
    assert config.activation_function == "relu"
    assert config.do_layer_norm_before is True
    assert isinstance(block.activation_fn, torch.nn.ReLU), type(block.activation_fn)
    assert block.self_attn_layer_norm.eps == OPT_EPS
    assert decoder.final_layer_norm.eps == OPT_EPS
    assert block.self_attn_layer_norm.bias is not None
    assert block.self_attn_layer_norm.bias.abs().max() > 0.1
    assert block.self_attn.q_proj.bias is not None
    assert block.self_attn.q_proj.bias.abs().max() > 0.1
    assert block.self_attn.out_proj.bias is not None
    assert block.fc1.bias is not None and block.fc2.bias is not None
    assert block.fc1.weight.shape == (FFN, HIDDEN)
    assert block.fc2.weight.shape == (HIDDEN, FFN)
    assert decoder.embed_positions.weight.shape == (OPT_POSITIONS + OPT_POSITION_OFFSET, HIDDEN)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        with_offset = model(input_ids=ids).logits
        saved = decoder.embed_positions.weight.clone()
        # Shift right by 2 so OPT's +2 lookup reads saved[p] (offset 0).
        shifted = torch.zeros_like(saved)
        shifted[OPT_POSITION_OFFSET:] = saved[:-OPT_POSITION_OFFSET]
        decoder.embed_positions.weight.copy_(shifted)
        without_offset = model(input_ids=ids).logits
        decoder.embed_positions.weight.copy_(saved)
    moved = (with_offset - without_offset).abs().max().item()
    assert moved > 0.05, f"the OPT position offset does not change the logits ({moved})"


def _starcoder2_variant(model, config, drop_biases=False, **overrides):
    """Build a fresh Starcoder2ForCausalLM from a modified config and load
    `model`'s weights, so window, epsilon, activation and bias changes rebuild
    the layers cleanly."""
    alt_dict = config.to_dict()
    alt_dict.update(overrides)
    if "sliding_window" in overrides and overrides["sliding_window"] is None:
        alt_dict.pop("layer_types", None)
    alt_config = transformers.Starcoder2Config.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.Starcoder2ForCausalLM(alt_config).to(torch.float32).eval()
    dropped = set()
    if drop_biases:
        dropped = {
            f"model.layers.{layer}.{linear}.bias"
            for layer in range(LAYERS)
            for linear in STARCODER2_LINEARS
        }
    state = {
        k: v for k, v in model.state_dict().items()
        if not k.endswith(".inv_freq") and k not in dropped
    }
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all(k.endswith(".inv_freq") for k in result.missing_keys), result.missing_keys
    return alt


def check_starcoder2(model, config):
    """StarCoder2: LayerNorm with bias, GQA, full RoPE, sliding window shorter
    than IDS, biases on all six block linears, plain GELU-tanh MLP, and
    window, epsilon, activation and biases each move the logits."""
    backbone = model.model
    block0 = backbone.layers[0]
    attn0 = block0.self_attn
    assert len(IDS) > WINDOW
    assert config.sliding_window == WINDOW, config.sliding_window
    for index, layer in enumerate(backbone.layers):
        actual = getattr(layer.self_attn, "sliding_window", config.sliding_window)
        assert actual == WINDOW, (index, actual)
    assert config.hidden_act == "gelu_pytorch_tanh", config.hidden_act
    sample = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32)
    torch.testing.assert_close(
        block0.mlp.act(sample),
        torch.nn.functional.gelu(sample, approximate="tanh"),
        atol=1e-6,
        rtol=0.0,
    )
    assert block0.input_layernorm.eps == STARCODER2_EPS
    assert block0.post_attention_layernorm.eps == STARCODER2_EPS
    assert backbone.norm.eps == STARCODER2_EPS
    assert block0.input_layernorm.bias is not None and block0.input_layernorm.bias.abs().max() > 0.1
    for linear in STARCODER2_LINEARS:
        mod = model.get_submodule(f"model.layers.0.{linear}")
        assert mod.bias is not None and mod.bias.abs().max() > 0.1, f"{linear} has no random bias"
    assert model.lm_head.bias is None
    assert attn0.q_proj.weight.shape == (HEADS * HEAD_DIM, HIDDEN)
    assert attn0.k_proj.weight.shape == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert block0.mlp.c_fc.weight.shape == (FFN, HIDDEN)
    assert block0.mlp.c_proj.weight.shape == (HIDDEN, FFN)
    expected_inv_freq = 1.0 / STARCODER2_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(backbone.rotary_emb.inv_freq, expected_inv_freq)

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        no_window = _starcoder2_variant(model, config, sliding_window=None)
        for index, layer in enumerate(no_window.model.layers):
            actual = getattr(layer.self_attn, "sliding_window", no_window.config.sliding_window)
            assert actual is None, (index, actual)
        without_window = no_window(input_ids=ids).logits

        alt_eps = _starcoder2_variant(model, config, norm_epsilon=1e-1)
        assert alt_eps.model.norm.eps == 1e-1
        assert alt_eps.model.layers[0].input_layernorm.eps == 1e-1
        with_alt_eps = alt_eps(input_ids=ids).logits

        alt_act = _starcoder2_variant(model, config, hidden_act="relu")
        with_alt_act = alt_act(input_ids=ids).logits

        no_bias = _starcoder2_variant(model, config, drop_biases=True, use_bias=False)
        for linear in STARCODER2_LINEARS:
            assert no_bias.get_submodule(f"model.layers.0.{linear}").bias is None, linear
        assert no_bias.model.layers[0].input_layernorm.bias is not None
        without_bias = no_bias(input_ids=ids).logits

    moved_window = (base - without_window).abs().max().item()
    assert moved_window > 0.05, (
        f"the sliding window of {WINDOW} does not change the logits ({moved_window})"
    )
    torch.testing.assert_close(base[0, :WINDOW], without_window[0, :WINDOW])

    moved_eps = (base - with_alt_eps).abs().max().item()
    assert moved_eps > 0.05, (
        f"changing norm_epsilon does not change the logits ({moved_eps})"
    )

    moved_act = (base - with_alt_act).abs().max().item()
    assert moved_act > 0.05, (
        f"changing hidden_act does not change the logits ({moved_act})"
    )

    moved_bias = (base - without_bias).abs().max().item()
    assert moved_bias > 0.05, (
        f"dropping use_bias does not change the logits ({moved_bias})"
    )


def _phi_variant(model, config, **overrides):
    """Build a fresh PhiForCausalLM from a modified config and load
    `model`'s weights, since `inv_freq` and norm eps are set in __init__."""
    alt_dict = config.to_dict()
    alt_dict.update(overrides)
    if "partial_rotary_factor" in overrides:
        for key in ("rope_parameters", "rope_scaling"):
            if isinstance(alt_dict.get(key), dict):
                alt_dict[key] = {
                    **alt_dict[key],
                    "partial_rotary_factor": overrides["partial_rotary_factor"],
                }
    alt_config = transformers.PhiConfig.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.PhiForCausalLM(alt_config).to(torch.float32).eval()
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".inv_freq")}
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all(k.endswith(".inv_freq") for k in result.missing_keys), result.missing_keys
    return alt


def check_phi(model, config):
    """Phi: single shared LayerNorm with bias, parallel residuals, partial RoPE
    (0.4, rotary_dim 8 of head_dim 20), biases on all six block linears and on
    lm_head, plain GELU-new MLP, untied head, and partial RoPE, epsilon,
    lm_head bias and shared LayerNorm each move the logits."""
    backbone = model.model
    block0 = backbone.layers[0]
    attn0 = block0.self_attn
    assert not hasattr(block0, "post_attention_layernorm")
    assert config.hidden_act == "gelu_new", config.hidden_act
    assert config.qk_layernorm is False, config.qk_layernorm
    rope = config.rope_parameters
    assert rope["partial_rotary_factor"] == PHI_ROTARY_FACTOR, rope
    sample = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32)
    torch.testing.assert_close(
        block0.mlp.activation_fn(sample),
        torch.nn.functional.gelu(sample, approximate="tanh"),
        atol=1e-6,
        rtol=0.0,
    )
    assert block0.input_layernorm.eps == PHI_EPS
    assert backbone.final_layernorm.eps == PHI_EPS
    assert block0.input_layernorm.bias is not None and block0.input_layernorm.bias.abs().max() > 0.1
    assert backbone.final_layernorm.bias is not None
    for linear in PHI_LINEARS:
        mod = model.get_submodule(f"model.layers.0.{linear}")
        assert mod.bias is not None and mod.bias.abs().max() > 0.1, f"{linear} has no random bias"
    assert model.lm_head.bias is not None and model.lm_head.bias.abs().max() > 0.1
    assert attn0.q_proj.weight.shape == (PHI_HEADS * PHI_HEAD_DIM, PHI_HIDDEN)
    assert attn0.k_proj.weight.shape == (PHI_KV_HEADS * PHI_HEAD_DIM, PHI_HIDDEN)
    assert block0.mlp.fc1.weight.shape == (PHI_FFN, PHI_HIDDEN)
    assert block0.mlp.fc2.weight.shape == (PHI_HIDDEN, PHI_FFN)
    expected_inv_freq = 1.0 / PHI_THETA ** (
        torch.arange(0, PHI_ROTARY_DIM, 2, dtype=torch.float32) / PHI_ROTARY_DIM)
    torch.testing.assert_close(backbone.rotary_emb.inv_freq, expected_inv_freq)

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        half_rope = _phi_variant(model, config, partial_rotary_factor=0.5)
        assert half_rope.model.rotary_emb.inv_freq.shape == (PHI_HEAD_DIM // 4,)
        with_half_rope = half_rope(input_ids=ids).logits

        full_rope = _phi_variant(model, config, partial_rotary_factor=1.0)
        assert full_rope.model.rotary_emb.inv_freq.shape == (PHI_HEAD_DIM // 2,)
        with_full_rope = full_rope(input_ids=ids).logits

        alt_eps = _phi_variant(model, config, layer_norm_eps=1e-1)
        assert alt_eps.model.final_layernorm.eps == 1e-1
        assert alt_eps.model.layers[0].input_layernorm.eps == 1e-1
        with_alt_eps = alt_eps(input_ids=ids).logits

        no_head_bias = copy.deepcopy(model)
        no_head_bias.lm_head.bias.zero_()
        without_head_bias = no_head_bias(input_ids=ids).logits

        no_attn = copy.deepcopy(model)
        for layer in no_attn.model.layers:
            layer.self_attn.dense.weight.zero_()
            layer.self_attn.dense.bias.zero_()
        mlp_only = no_attn(input_ids=ids).logits
        for layer in no_attn.model.layers:
            layer.input_layernorm.bias.zero_()
        mlp_only_no_ln_bias = no_attn(input_ids=ids).logits

        no_mlp = copy.deepcopy(model)
        for layer in no_mlp.model.layers:
            layer.mlp.fc2.weight.zero_()
            layer.mlp.fc2.bias.zero_()
        attn_only = no_mlp(input_ids=ids).logits
        for layer in no_mlp.model.layers:
            layer.input_layernorm.bias.zero_()
        attn_only_no_ln_bias = no_mlp(input_ids=ids).logits

    moved_half = (base - with_half_rope).abs().max().item()
    assert moved_half > 0.05, (
        f"changing partial_rotary_factor to 0.5 does not change the logits ({moved_half})"
    )
    moved_full = (base - with_full_rope).abs().max().item()
    assert moved_full > 0.05, (
        f"changing partial_rotary_factor to 1.0 does not change the logits ({moved_full})"
    )
    moved_eps = (base - with_alt_eps).abs().max().item()
    assert moved_eps > 0.05, (
        f"changing layer_norm_eps does not change the logits ({moved_eps})"
    )
    expected_shift = model.lm_head.bias.view(1, 1, -1).expand_as(base)
    torch.testing.assert_close(base - without_head_bias, expected_shift, atol=1e-6, rtol=1e-6)
    moved_head_bias = (base - without_head_bias).abs().max().item()
    assert moved_head_bias > 0.05, (
        f"zeroing lm_head.bias does not change the logits ({moved_head_bias})"
    )
    moved_shared_mlp = (mlp_only - mlp_only_no_ln_bias).abs().max().item()
    assert moved_shared_mlp > 0.05, (
        f"input_layernorm.bias does not reach the MLP branch ({moved_shared_mlp})"
    )
    moved_shared_attn = (attn_only - attn_only_no_ln_bias).abs().max().item()
    assert moved_shared_attn > 0.05, (
        f"input_layernorm.bias does not reach the attention branch ({moved_shared_attn})"
    )


def _falcon_variant(model, config, **overrides):
    """Build a fresh FalconForCausalLM from a modified config and load
    `model`'s weights, since `inv_freq` and norm eps are set in __init__."""
    alt_dict = config.to_dict()
    alt_dict.update(overrides)
    if "rope_theta" in overrides:
        for key in ("rope_parameters", "rope_scaling"):
            if isinstance(alt_dict.get(key), dict):
                alt_dict[key] = {
                    **alt_dict[key],
                    "rope_theta": overrides["rope_theta"],
                }
    alt_config = transformers.FalconConfig.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.FalconForCausalLM(alt_config).to(torch.float32).eval()
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".inv_freq")}
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all(k.endswith(".inv_freq") for k in result.missing_keys), result.missing_keys
    return alt


def check_falcon(model, config):
    """Falcon (7b form): single shared LayerNorm with bias, parallel residuals,
    contiguous MQA query_key_value, full RoPE with non-default rope_theta, no
    linear biases, plain GELU MLP with explicit non-4x ffn_hidden_size, tied
    head, and rope_theta, epsilon and shared LayerNorm each move the logits."""
    transformer = model.transformer
    block0 = transformer.h[0]
    attn0 = block0.self_attention
    assert not hasattr(block0, "post_attention_layernorm")
    assert config.multi_query is True, config.multi_query
    assert config.parallel_attn is True, config.parallel_attn
    assert config.new_decoder_architecture is False, config.new_decoder_architecture
    assert config.alibi is False, config.alibi
    assert config.bias is False, config.bias
    assert config.num_ln_in_parallel_attn in (None, 1), config.num_ln_in_parallel_attn
    assert attn0.num_kv_heads == 1, attn0.num_kv_heads
    assert config.ffn_hidden_size == FFN, config.ffn_hidden_size
    assert config.activation == "gelu", config.activation
    # transformers 5.27.1 keeps rope values in config.rope_parameters.
    rope = config.rope_parameters
    assert rope["rope_theta"] == FALCON_THETA, rope
    sample = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32)
    torch.testing.assert_close(
        block0.mlp.act(sample),
        torch.nn.functional.gelu(sample, approximate="none"),
        atol=1e-6,
        rtol=0.0,
    )
    assert block0.input_layernorm.eps == FALCON_EPS
    assert transformer.ln_f.eps == FALCON_EPS
    assert block0.input_layernorm.bias is not None and block0.input_layernorm.bias.abs().max() > 0.1
    assert transformer.ln_f.bias is not None
    assert attn0.query_key_value.weight.shape == (HIDDEN + 2 * HEAD_DIM, HIDDEN)
    assert attn0.query_key_value.bias is None
    assert attn0.dense.weight.shape == (HIDDEN, HIDDEN)
    assert attn0.dense.bias is None
    assert block0.mlp.dense_h_to_4h.weight.shape == (FFN, HIDDEN)
    assert block0.mlp.dense_h_to_4h.bias is None
    assert block0.mlp.dense_4h_to_h.weight.shape == (HIDDEN, FFN)
    assert block0.mlp.dense_4h_to_h.bias is None
    assert model.lm_head.bias is None
    expected_inv_freq = 1.0 / FALCON_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(transformer.rotary_emb.inv_freq, expected_inv_freq)

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        alt_rope = _falcon_variant(model, config, rope_theta=10_000.0)
        default_inv_freq = 1.0 / 10_000.0 ** (
            torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
        torch.testing.assert_close(alt_rope.transformer.rotary_emb.inv_freq, default_inv_freq)
        with_alt_rope = alt_rope(input_ids=ids).logits

        alt_eps = _falcon_variant(model, config, layer_norm_epsilon=1e-1)
        assert alt_eps.transformer.ln_f.eps == 1e-1
        assert alt_eps.transformer.h[0].input_layernorm.eps == 1e-1
        with_alt_eps = alt_eps(input_ids=ids).logits

        no_attn = copy.deepcopy(model)
        for layer in no_attn.transformer.h:
            layer.self_attention.dense.weight.zero_()
        mlp_only = no_attn(input_ids=ids).logits
        for layer in no_attn.transformer.h:
            layer.input_layernorm.bias.zero_()
        mlp_only_no_ln_bias = no_attn(input_ids=ids).logits

        no_mlp = copy.deepcopy(model)
        for layer in no_mlp.transformer.h:
            layer.mlp.dense_4h_to_h.weight.zero_()
        attn_only = no_mlp(input_ids=ids).logits
        for layer in no_mlp.transformer.h:
            layer.input_layernorm.bias.zero_()
        attn_only_no_ln_bias = no_mlp(input_ids=ids).logits

    moved_rope = (base - with_alt_rope).abs().max().item()
    assert moved_rope > 0.05, (
        f"changing rope_theta to 10000.0 does not change the logits ({moved_rope})"
    )
    moved_eps = (base - with_alt_eps).abs().max().item()
    assert moved_eps > 0.05, (
        f"changing layer_norm_epsilon does not change the logits ({moved_eps})"
    )
    moved_shared_mlp = (mlp_only - mlp_only_no_ln_bias).abs().max().item()
    assert moved_shared_mlp > 0.05, (
        f"input_layernorm.bias does not reach the MLP branch ({moved_shared_mlp})"
    )
    moved_shared_attn = (attn_only - attn_only_no_ln_bias).abs().max().item()
    assert moved_shared_attn > 0.05, (
        f"input_layernorm.bias does not reach the attention branch ({moved_shared_attn})"
    )


def _stablelm_variant(model, config, **overrides):
    """Build a fresh StableLmForCausalLM from a modified config and load
    `model`'s weights, since `inv_freq`, norm eps and layer structure are set
    in __init__."""
    alt_dict = config.to_dict()
    alt_dict.update(overrides)
    if "partial_rotary_factor" in overrides:
        for key in ("rope_parameters", "rope_scaling"):
            if isinstance(alt_dict.get(key), dict):
                alt_dict[key] = {
                    **alt_dict[key],
                    "partial_rotary_factor": overrides["partial_rotary_factor"],
                }
    alt_config = transformers.StableLmConfig.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.StableLmForCausalLM(alt_config).to(torch.float32).eval()
    dropped = set()
    if overrides.get("use_parallel_residual") is True:
        for layer in range(LAYERS):
            dropped.add(f"model.layers.{layer}.post_attention_layernorm.weight")
            dropped.add(f"model.layers.{layer}.post_attention_layernorm.bias")
    state = {
        k: v for k, v in model.state_dict().items()
        if not k.endswith(".inv_freq") and k not in dropped
    }
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    allowed_missing = {
        f"model.layers.{layer}.post_attention_layernorm.{part}"
        for layer in range(LAYERS)
        for part in ("weight", "bias")
    } if overrides.get("use_parallel_residual") is False else set()
    for key in result.missing_keys:
        assert key.endswith(".inv_freq") or key in allowed_missing, key
    return alt


def check_stablelm(model, config):
    """StableLM: LayerNorm with bias, GQA, partial RoPE (0.25, rotary_dim 4 of
    head_dim 16), optional QKV biases, optional parallel residuals sharing
    input_layernorm, SwiGLU MLP without biases, untied head, and partial RoPE,
    QKV biases, parallel residual and epsilon each move the logits."""
    backbone = model.model
    block0 = backbone.layers[0]
    attn0 = block0.self_attn
    assert config.hidden_act == "silu", config.hidden_act
    assert config.qk_layernorm is False, config.qk_layernorm
    rope = config.rope_parameters
    assert rope["partial_rotary_factor"] == STABLELM_ROTARY_FACTOR, rope
    assert block0.input_layernorm.eps == STABLELM_EPS
    assert backbone.norm.eps == STABLELM_EPS
    assert block0.input_layernorm.bias is not None and block0.input_layernorm.bias.abs().max() > 0.1
    assert backbone.norm.bias is not None
    post_ln = getattr(block0, "post_attention_layernorm", None)
    if config.use_parallel_residual:
        assert post_ln is None, post_ln
    else:
        assert post_ln is not None
        assert post_ln.eps == STABLELM_EPS
        assert post_ln.bias is not None and post_ln.bias.abs().max() > 0.1
    if config.use_qkv_bias:
        for proj in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(attn0, proj)
            assert mod.bias is not None and mod.bias.abs().max() > 0.1, f"{proj} has no bias"
    else:
        for proj in ("q_proj", "k_proj", "v_proj"):
            assert getattr(attn0, proj).bias is None, f"{proj} must not have a bias"
    assert attn0.o_proj.bias is None
    assert block0.mlp.gate_proj.bias is None
    assert block0.mlp.up_proj.bias is None
    assert block0.mlp.down_proj.bias is None
    assert model.lm_head.bias is None
    assert attn0.q_proj.weight.shape == (HEADS * HEAD_DIM, HIDDEN)
    assert attn0.k_proj.weight.shape == (KV_HEADS * HEAD_DIM, HIDDEN)
    assert block0.mlp.gate_proj.weight.shape == (FFN, HIDDEN)
    assert block0.mlp.up_proj.weight.shape == (FFN, HIDDEN)
    assert block0.mlp.down_proj.weight.shape == (HIDDEN, FFN)
    expected_inv_freq = 1.0 / STABLELM_THETA ** (
        torch.arange(0, STABLELM_ROTARY_DIM, 2, dtype=torch.float32) / STABLELM_ROTARY_DIM)
    torch.testing.assert_close(backbone.rotary_emb.inv_freq, expected_inv_freq)

    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        full_rope = _stablelm_variant(model, config, partial_rotary_factor=1.0)
        assert full_rope.model.rotary_emb.inv_freq.shape == (HEAD_DIM // 2,)
        with_full_rope = full_rope(input_ids=ids).logits

        alt_eps = _stablelm_variant(model, config, layer_norm_eps=1e-1)
        assert alt_eps.model.norm.eps == 1e-1
        assert alt_eps.model.layers[0].input_layernorm.eps == 1e-1
        with_alt_eps = alt_eps(input_ids=ids).logits

        flipped = _stablelm_variant(
            model, config, use_parallel_residual=not config.use_parallel_residual)
        flipped_post_ln = getattr(flipped.model.layers[0], "post_attention_layernorm", None)
        assert (flipped_post_ln is None) is (not config.use_parallel_residual)
        with_flipped = flipped(input_ids=ids).logits

        moved_bias = None
        if config.use_qkv_bias:
            no_bias = copy.deepcopy(model)
            for layer in no_bias.model.layers:
                layer.self_attn.q_proj.bias.zero_()
                layer.self_attn.k_proj.bias.zero_()
                layer.self_attn.v_proj.bias.zero_()
            without_bias = no_bias(input_ids=ids).logits
            moved_bias = (base - without_bias).abs().max().item()

        if config.use_parallel_residual:
            no_attn = copy.deepcopy(model)
            for layer in no_attn.model.layers:
                layer.self_attn.o_proj.weight.zero_()
            mlp_only = no_attn(input_ids=ids).logits
            for layer in no_attn.model.layers:
                layer.input_layernorm.bias.zero_()
            mlp_only_no_ln_bias = no_attn(input_ids=ids).logits

            no_mlp = copy.deepcopy(model)
            for layer in no_mlp.model.layers:
                layer.mlp.down_proj.weight.zero_()
            attn_only = no_mlp(input_ids=ids).logits
            for layer in no_mlp.model.layers:
                layer.input_layernorm.bias.zero_()
            attn_only_no_ln_bias = no_mlp(input_ids=ids).logits

            moved_shared_mlp = (mlp_only - mlp_only_no_ln_bias).abs().max().item()
            assert moved_shared_mlp > 0.05, (
                f"input_layernorm.bias does not reach the MLP branch ({moved_shared_mlp})"
            )
            moved_shared_attn = (attn_only - attn_only_no_ln_bias).abs().max().item()
            assert moved_shared_attn > 0.05, (
                f"input_layernorm.bias does not reach the attention branch ({moved_shared_attn})"
            )

    moved_rope = (base - with_full_rope).abs().max().item()
    assert moved_rope > 0.05, (
        f"changing partial_rotary_factor to 1.0 does not change the logits ({moved_rope})"
    )
    moved_eps = (base - with_alt_eps).abs().max().item()
    assert moved_eps > 0.05, (
        f"changing layer_norm_eps does not change the logits ({moved_eps})"
    )
    moved_parallel = (base - with_flipped).abs().max().item()
    assert moved_parallel > 0.05, (
        f"flipping use_parallel_residual does not change the logits ({moved_parallel})"
    )
    if moved_bias is not None:
        assert moved_bias > 0.05, (
            f"zeroing QKV biases does not change the logits ({moved_bias})"
        )


class _PerHeadRms(torch.nn.Module):
    """RMSNorm over each 16-value head with the per-value weights of a
    whole-width norm, instead of one RMS over the whole width."""

    def __init__(self, weight, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone())
        self.eps = eps

    def forward(self, x):
        shape = x.shape
        heads = shape[-1] // HEAD_DIM
        heads_x = x.view(*shape[:-1], heads, HEAD_DIM)
        var = heads_x.pow(2).mean(-1, keepdim=True)
        w = self.weight.view(heads, HEAD_DIM)
        return (w * heads_x * torch.rsqrt(var + self.eps)).view(shape)


def _olmo2_pre_norm_forward(self, hidden_states, attention_mask=None,
                            position_ids=None, cache=None, use_cache=False,
                            position_embeddings=None, **kwargs):
    """The OLMo 2 block with both norms moved in front of attention and MLP."""
    residual = hidden_states
    normed = self.post_attention_layernorm(hidden_states)
    hidden_states, _ = self.self_attn(
        hidden_states=normed,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        use_cache=use_cache,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = residual + hidden_states
    residual = hidden_states
    normed = self.post_feedforward_layernorm(hidden_states)
    hidden_states = self.mlp(normed)
    hidden_states = residual + hidden_states
    return hidden_states


def _olmo2_variant(model, config, **overrides):
    """Build a fresh Olmo2ForCausalLM from a modified config and load
    `model`'s weights, since eps and rope are set in __init__."""
    alt_dict = config.to_dict()
    alt_dict.update(overrides)
    alt_config = transformers.Olmo2Config.from_dict(alt_dict)
    alt_config._attn_implementation = "eager"
    alt = transformers.Olmo2ForCausalLM(alt_config).to(torch.float32).eval()
    state = {k: v for k, v in model.state_dict().items() if not k.endswith(".inv_freq")}
    result = alt.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, result.unexpected_keys
    assert all(k.endswith(".inv_freq") for k in result.missing_keys), result.missing_keys
    return alt


def check_olmo2(model, config):
    """OLMo 2: whole-width q/k norms, RMSNorm after attention and MLP, GQA,
    no biases, untied head and rope_theta 500000. Each of the two q/k norms,
    a per-head norm instead of the whole-width norm, pre-norm instead of
    post-norm, and rms_norm_eps each move the logits by more than 0.05."""
    backbone = model.model
    block0 = backbone.layers[0]
    attn0 = block0.self_attn
    assert config.hidden_act == "silu", config.hidden_act
    assert config.attention_bias is False, config.attention_bias
    assert config.rms_norm_eps == OLMO2_EPS, config.rms_norm_eps
    assert model.lm_head.weight.data_ptr() != backbone.embed_tokens.weight.data_ptr()
    assert attn0.q_norm.weight.shape == (HIDDEN,), attn0.q_norm.weight.shape
    assert attn0.k_norm.weight.shape == (KV_HEADS * HEAD_DIM,), attn0.k_norm.weight.shape
    for norm in (attn0.q_norm, attn0.k_norm):
        assert norm.variance_epsilon == OLMO2_EPS
        assert norm.weight.max() - norm.weight.min() > 0.3, "q/k norm weights are too flat"
    for proj in (attn0.q_proj, attn0.k_proj, attn0.v_proj, attn0.o_proj):
        assert proj.bias is None, "projection has a bias"
    for proj in (block0.mlp.gate_proj, block0.mlp.up_proj, block0.mlp.down_proj):
        assert proj.bias is None, "MLP projection has a bias"
    # The q and k rows differ in size from head to head, so a per-head norm
    # gives other logits.
    for proj, heads in ((attn0.q_proj, HEADS), (attn0.k_proj, KV_HEADS)):
        rows = proj.weight.reshape(heads, HEAD_DIM, HIDDEN)
        sizes = rows.pow(2).mean(dim=(1, 2)).sqrt()
        assert (sizes.max() - sizes.min()) / sizes.mean() > 0.1, sizes
    assert block0.post_attention_layernorm.variance_epsilon == OLMO2_EPS
    assert block0.post_feedforward_layernorm.variance_epsilon == OLMO2_EPS
    assert backbone.norm.variance_epsilon == OLMO2_EPS
    assert not hasattr(block0, "input_layernorm"), "OLMo 2 has no input_layernorm"
    assert not any("input_layernorm" in k for k in model.state_dict())
    expected_inv_freq = 1.0 / OLMO2_THETA ** (
        torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    torch.testing.assert_close(backbone.rotary_emb.inv_freq, expected_inv_freq)
    ids = torch.tensor([IDS])
    with torch.no_grad():
        base = model(input_ids=ids).logits

        identity = copy.deepcopy(model)
        for layer in identity.model.layers:
            layer.self_attn.q_norm = torch.nn.Identity()
            layer.self_attn.k_norm = torch.nn.Identity()
        without_norms = identity(input_ids=ids).logits

        per_head = copy.deepcopy(model)
        for layer in per_head.model.layers:
            layer.self_attn.q_norm = _PerHeadRms(
                layer.self_attn.q_norm.weight, OLMO2_EPS)
            layer.self_attn.k_norm = _PerHeadRms(
                layer.self_attn.k_norm.weight, OLMO2_EPS)
        with_per_head = per_head(input_ids=ids).logits

        pre_norm = copy.deepcopy(model)
        for layer in pre_norm.model.layers:
            layer.forward = types.MethodType(_olmo2_pre_norm_forward, layer)
        with_pre_norm = pre_norm(input_ids=ids).logits

        alt_eps = _olmo2_variant(model, config, rms_norm_eps=OLMO2_ALT_EPS)
        assert alt_eps.model.layers[0].post_attention_layernorm.variance_epsilon == OLMO2_ALT_EPS
        with_alt_eps = alt_eps(input_ids=ids).logits

    for name, logits in (
        ("q_norm/k_norm", without_norms),
        ("per-head q/k norm", with_per_head),
        ("pre-norm blocks", with_pre_norm),
        ("rms_norm_eps 1e-1", with_alt_eps),
    ):
        moved = (base - logits).abs().max().item()
        assert moved > 0.05, f"{name} does not change the logits ({moved})"


@dataclass
class Row:
    """One family: its transformers class, config and live-feature check."""

    cls: str
    config: dict
    check: Callable
    seed: int = 0
    kind: str = "llama"


FAMILIES = {
    # Biased query, key and value projections, tied embeddings, a RoPE base of
    # 1e6, RMSNorm epsilon 1e-6, grouped-query attention with a head size of
    # 16, in the layout of the Qwen2.5 configs.
    "qwen2": Row(
        cls="Qwen2ForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["Qwen2ForCausalLM"],
            "max_position_embeddings": 128,
            "max_window_layers": LAYERS,
            "model_type": "qwen2",
            "rms_norm_eps": QWEN2_EPS,
            "rope_theta": QWEN2_THETA,
            "sliding_window": 128,
            "use_sliding_window": False,
        },
        check=check_qwen2,
    ),
    # Qwen2 with the sliding window on: `max_window_layers` 1 leaves layer 0
    # on full attention and puts layer 1 on a window of 4 tokens, which
    # transformers derives as `layer_types`.
    "qwen2_window": Row(
        cls="Qwen2ForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["Qwen2ForCausalLM"],
            "max_position_embeddings": 128,
            "max_window_layers": 1,
            "model_type": "qwen2",
            "rms_norm_eps": QWEN2_EPS,
            "rope_theta": QWEN2_THETA,
            "sliding_window": WINDOW,
            "use_sliding_window": True,
        },
        check=check_qwen2_window,
        seed=1,
    ),
    # Mistral: no biases, untied-style layout of Mistral-7B-v0.1 (here tied),
    # a RoPE base of 1e4 and a window of 4 tokens on every layer.
    "mistral": Row(
        cls="MistralForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["MistralForCausalLM"],
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 128,
            "model_type": "mistral",
            "rms_norm_eps": 1e-5,
            "rope_theta": MISTRAL_THETA,
            "sliding_window": WINDOW,
        },
        check=check_mistral,
        seed=2,
    ),
    # The Llama 3 RoPE scaling and a RoPE base of 500000, as in Llama-3.2-1B.
    # `original_max_position_embeddings` 64 puts the 8 frequency pairs of a
    # head in all three regimes (kept, blended, divided by the factor), and
    # the 12 positions of the test input see the difference: unscaled RoPE
    # moves the logits visibly.
    "llama3": Row(
        cls="LlamaForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["LlamaForCausalLM"],
            "attention_bias": False,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 4096,
            "mlp_bias": False,
            "model_type": "llama",
            "pretraining_tp": 1,
            "rms_norm_eps": 1e-5,
            "rope_scaling": LLAMA3_SCALING,
            "rope_theta": LLAMA3_THETA,
        },
        check=check_llama3,
    ),
    # Qwen3: no biases, per-head q/k norms, head_dim different from hidden_size
    # divided by heads, tied embeddings, and a RoPE base of 1e6.
    "qwen3": Row(
        cls="Qwen3ForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": False,
            "head_dim": QWEN3_HEAD_DIM,
            "max_position_embeddings": 128,
            "model_type": "qwen3",
            "rms_norm_eps": QWEN2_EPS,
            "rope_theta": QWEN2_THETA,
            "tie_word_embeddings": True,
        },
        check=check_qwen3,
        seed=4,
    ),
    # Phi-3: fused qkv_proj and gate_up_proj, an untied lm_head, a window of 4
    # tokens on every layer, and special token ids inside the small vocabulary.
    "phi3": Row(
        cls="Phi3ForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["Phi3ForCausalLM"],
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "max_position_embeddings": 128,
            "model_type": "phi3",
            "rms_norm_eps": 1e-5,
            "rope_theta": 10_000.0,
            "sliding_window": WINDOW,
            "tie_word_embeddings": False,
        },
        check=check_phi3,
        seed=5,
    ),
    # Granite: Llama-style weights with an untied lm_head and all four
    # multipliers set away from their Llama values.
    "granite": Row(
        cls="GraniteForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["GraniteForCausalLM"],
            "attention_bias": False,
            "attention_multiplier": GRANITE_ATTENTION_MULT,
            "embedding_multiplier": GRANITE_EMBEDDING_MULT,
            "logits_scaling": GRANITE_LOGITS_SCALING,
            "max_position_embeddings": 128,
            "mlp_bias": False,
            "model_type": "granite",
            "residual_multiplier": GRANITE_RESIDUAL_MULT,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "tie_word_embeddings": False,
        },
        check=check_granite,
        seed=6,
    ),
    # SmolLM3: Llama layout with per-layer NoPE (layer 0 RoPE, layer 1 NoPE),
    # default RoPE base of 2e6, rms_norm_eps 1e-6 and tied embeddings.
    "smollm3": Row(
        cls="SmolLM3ForCausalLM",
        config={
            **BASE_CONFIG,
            "architectures": ["SmolLM3ForCausalLM"],
            "attention_bias": False,
            "max_position_embeddings": 128,
            "mlp_bias": False,
            "model_type": "smollm3",
            "no_rope_layer_interval": 2,
            "no_rope_layers": [1, 0],
            "pad_token_id": 0,
            "rms_norm_eps": QWEN2_EPS,
            "rope_theta": SMOLLM3_THETA,
            "sliding_window": None,
            "tie_word_embeddings": True,
            "use_sliding_window": False,
        },
        check=check_smollm3,
        seed=7,
    ),
    # GPT-2 as in openai-community/gpt2, small: LayerNorm with a bias,
    # learned positions, no RoPE, biases on every projection, a fused
    # `c_attn`, Conv1D weights stored [in, out], an MLP of 4 * HIDDEN with
    # GELU tanh and a tied head. The vocabulary of 97 is odd.
    "gpt2": Row(
        cls="GPT2LMHeadModel",
        config={
            "activation_function": "gelu_new",
            "architectures": ["GPT2LMHeadModel"],
            "attn_pdrop": 0.0,
            "bos_token_id": 95,
            "embd_pdrop": 0.0,
            "eos_token_id": 96,
            "initializer_range": 0.02,
            "layer_norm_epsilon": GPT2_EPS,
            "model_type": "gpt2",
            "n_embd": HIDDEN,
            "n_head": HEADS,
            "n_inner": None,
            "n_layer": LAYERS,
            "n_positions": GPT2_POSITIONS,
            "reorder_and_upcast_attn": False,
            "resid_pdrop": 0.0,
            "scale_attn_by_inverse_layer_idx": False,
            "scale_attn_weights": True,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": GPT2_VOCAB,
        },
        check=check_gpt2,
        seed=3,
        kind="gpt2",
    ),
    # GPT-Neo: LayerNorm with bias, learned positions, no RoPE, unscaled
    # attention scores, global layer 0 and local layer 1 with window 4, no
    # bias on q/k/v, biases on out_proj and MLP, and an MLP of 4 * HIDDEN.
    "gpt_neo": Row(
        cls="GPTNeoForCausalLM",
        config={
            "activation_function": "gelu_new",
            "architectures": ["GPTNeoForCausalLM"],
            "attention_dropout": 0.0,
            "attention_layers": ["global", "local"],
            "attention_types": [[["global", "local"], 1]],
            "bos_token_id": 62,
            "embed_dropout": 0.0,
            "eos_token_id": 63,
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": None,
            "layer_norm_epsilon": GPT_NEO_EPS,
            "max_position_embeddings": GPT_NEO_POSITIONS,
            "model_type": "gpt_neo",
            "num_heads": HEADS,
            "num_layers": LAYERS,
            "pad_token_id": 64,
            "resid_dropout": 0.0,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
            "window_size": WINDOW,
        },
        check=check_gpt_neo,
        seed=9,
        kind="gpt_neo",
    ),
    # GPT-NeoX: LayerNorm with bias, partial RoPE (rotary_pct 0.5, rotary_dim 8
    # of head_dim 16), parallel attention and MLP residuals, head-interleaved
    # query_key_value, attention.dense, plain GELU MLP and untied embed_out.
    "gpt_neox": Row(
        cls="GPTNeoXForCausalLM",
        config={
            "architectures": ["GPTNeoXForCausalLM"],
            "attention_bias": True,
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_act": "gelu",
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "layer_norm_eps": GPT_NEOX_EPS,
            "max_position_embeddings": GPT_NEOX_POSITIONS,
            "model_type": "gpt_neox",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "pad_token_id": 64,
            "rotary_emb_base": GPT_NEOX_THETA,
            "rotary_pct": GPT_NEOX_ROTARY_PCT,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "use_parallel_residual": True,
            "vocab_size": VOCAB,
        },
        check=check_gpt_neox,
        seed=10,
        kind="gpt_neox",
    ),
    # GPT-NeoX with sequential attention and MLP residuals.
    "gpt_neox_sequential": Row(
        cls="GPTNeoXForCausalLM",
        config={
            "architectures": ["GPTNeoXForCausalLM"],
            "attention_bias": True,
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_act": "gelu",
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "layer_norm_eps": GPT_NEOX_EPS,
            "max_position_embeddings": GPT_NEOX_POSITIONS,
            "model_type": "gpt_neox",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "pad_token_id": 64,
            "rotary_emb_base": GPT_NEOX_THETA,
            "rotary_pct": GPT_NEOX_ROTARY_PCT,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "use_parallel_residual": False,
            "vocab_size": VOCAB,
        },
        check=check_gpt_neox,
        seed=11,
        kind="gpt_neox",
    ),
    # BLOOM: LayerNorm with bias (including word_embeddings_layernorm), ALiBi
    # position biases with 4 heads (power of two), no RoPE, head-interleaved
    # query_key_value, self_attention.dense, a plain 4x MLP and a tied head.
    "bloom": Row(
        cls="BloomForCausalLM",
        config={
            "apply_residual_connection_post_layernorm": False,
            "architectures": ["BloomForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "layer_norm_epsilon": BLOOM_EPS,
            "model_type": "bloom",
            "n_head": HEADS,
            "n_layer": LAYERS,
            "pad_token_id": 64,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_bloom,
        seed=12,
        kind="bloom",
    ),
    # BLOOM with 6 heads (non-power-of-two ALiBi slopes) and hidden_size 96 so
    # head_dim stays 16.
    "bloom_six_heads": Row(
        cls="BloomForCausalLM",
        config={
            "apply_residual_connection_post_layernorm": False,
            "architectures": ["BloomForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_dropout": 0.0,
            "hidden_size": BLOOM_SIX_HIDDEN,
            "layer_norm_epsilon": BLOOM_EPS,
            "model_type": "bloom",
            "n_head": BLOOM_SIX_HEADS,
            "n_layer": LAYERS,
            "pad_token_id": 64,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_bloom,
        seed=13,
        kind="bloom",
    ),
    # OPT: pre-LN LayerNorm with bias, learned positions with fixed offset 2,
    # no RoPE, biases on every projection, a plain ReLU MLP and a tied head.
    # `pad_token_id` 1 is not in IDS, so padding_idx does not mask an input.
    "opt": Row(
        cls="OPTForCausalLM",
        config={
            "_remove_final_layer_norm": False,
            "activation_function": "relu",
            "architectures": ["OPTForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 2,
            "do_layer_norm_before": True,
            "dropout": 0.0,
            "enable_bias": True,
            "eos_token_id": 2,
            "ffn_dim": FFN,
            "hidden_size": HIDDEN,
            "layer_norm_elementwise_affine": True,
            "layerdrop": 0.0,
            "max_position_embeddings": OPT_POSITIONS,
            "model_type": "opt",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "pad_token_id": 1,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
            "word_embed_proj_dim": HIDDEN,
        },
        check=check_opt,
        seed=8,
        kind="opt",
    ),
    # StarCoder2: LayerNorm with bias, GQA, full RoPE, sliding window 4 on
    # every layer, biases on all six block linears, plain GELU-tanh MLP and a
    # tied head. `pad_token_id` 64 is not in IDS.
    "starcoder2": Row(
        cls="Starcoder2ForCausalLM",
        config={
            "architectures": ["Starcoder2ForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "embedding_dropout": 0.0,
            "eos_token_id": 63,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "max_position_embeddings": STARCODER2_POSITIONS,
            "mlp_type": "default",
            "model_type": "starcoder2",
            "norm_epsilon": STARCODER2_EPS,
            "norm_type": "layer_norm",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS,
            "pad_token_id": 64,
            "residual_dropout": 0.0,
            "rope_theta": STARCODER2_THETA,
            "sliding_window": WINDOW,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_bias": True,
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_starcoder2,
        seed=14,
        kind="starcoder2",
    ),
    # Phi: single shared LayerNorm with bias, parallel residuals, partial RoPE
    # (0.4, rotary_dim 8 of head_dim 20), biases on all six block linears and
    # on lm_head, plain GELU-new MLP and an untied head. `pad_token_id` 64 is
    # not in IDS.
    "phi": Row(
        cls="PhiForCausalLM",
        config={
            "architectures": ["PhiForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "embd_pdrop": 0.0,
            "eos_token_id": 63,
            "hidden_act": "gelu_new",
            "hidden_size": PHI_HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": PHI_FFN,
            "layer_norm_eps": PHI_EPS,
            "max_position_embeddings": PHI_POSITIONS,
            "model_type": "phi",
            "num_attention_heads": PHI_HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": PHI_KV_HEADS,
            "pad_token_id": 64,
            "partial_rotary_factor": PHI_ROTARY_FACTOR,
            "qk_layernorm": False,
            "resid_pdrop": 0.0,
            "rope_theta": PHI_THETA,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_phi,
        seed=15,
        kind="phi",
    ),
    # Falcon (7b form): single shared LayerNorm with bias, parallel residuals,
    # contiguous MQA query_key_value, full RoPE with non-default rope_theta,
    # no linear biases, plain GELU MLP with non-4x ffn_hidden_size and a tied
    # head. `pad_token_id` 64 is not in IDS.
    "falcon": Row(
        cls="FalconForCausalLM",
        config={
            "activation": "gelu",
            "alibi": False,
            "apply_residual_connection_post_layernorm": False,
            "architectures": ["FalconForCausalLM"],
            "attention_dropout": 0.0,
            "bias": False,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "ffn_hidden_size": FFN,
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "layer_norm_epsilon": FALCON_EPS,
            "max_position_embeddings": FALCON_POSITIONS,
            "model_type": "falcon",
            "multi_query": True,
            "new_decoder_architecture": False,
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "pad_token_id": 64,
            "parallel_attn": True,
            "rope_theta": FALCON_THETA,
            "tie_word_embeddings": True,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_falcon,
        seed=16,
        kind="falcon",
    ),
    # StableLM: LayerNorm with bias, GQA, partial RoPE (0.25, rotary_dim 4 of
    # head_dim 16), QKV biases only, sequential residuals, SwiGLU MLP without
    # biases and an untied head. `pad_token_id` 64 is not in IDS.
    "stablelm": Row(
        cls="StableLmForCausalLM",
        config={
            "architectures": ["StableLmForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_act": "silu",
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "layer_norm_eps": STABLELM_EPS,
            "max_position_embeddings": STABLELM_POSITIONS,
            "model_type": "stablelm",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS,
            "pad_token_id": 64,
            "partial_rotary_factor": STABLELM_ROTARY_FACTOR,
            "qk_layernorm": False,
            "rope_theta": STABLELM_THETA,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "use_parallel_residual": False,
            "use_qkv_bias": True,
            "vocab_size": VOCAB,
        },
        check=check_stablelm,
        seed=17,
        kind="stablelm",
    ),
    # StableLM with parallel residuals (shared input_layernorm, no
    # post_attention_layernorm) and no QKV biases.
    "stablelm_parallel": Row(
        cls="StableLmForCausalLM",
        config={
            "architectures": ["StableLmForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_act": "silu",
            "hidden_dropout": 0.0,
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "layer_norm_eps": STABLELM_EPS,
            "max_position_embeddings": STABLELM_POSITIONS,
            "model_type": "stablelm",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS,
            "pad_token_id": 64,
            "partial_rotary_factor": STABLELM_ROTARY_FACTOR,
            "qk_layernorm": False,
            "rope_theta": STABLELM_THETA,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "use_parallel_residual": True,
            "use_qkv_bias": False,
            "vocab_size": VOCAB,
        },
        check=check_stablelm,
        seed=18,
        kind="stablelm",
    ),
    # OLMo 2: whole-width q and k RMSNorm (weights that differ strongly per
    # value), RMSNorm after attention and MLP, no input_layernorm, GQA, no
    # linear biases, untied head, rms_norm_eps 1e-6 and rope_theta 500000.
    # `pad_token_id` 64 is not in IDS.
    "olmo2": Row(
        cls="Olmo2ForCausalLM",
        config={
            "architectures": ["Olmo2ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 62,
            "eos_token_id": 63,
            "hidden_act": "silu",
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": FFN,
            "max_position_embeddings": OLMO2_POSITIONS,
            "model_type": "olmo2",
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS,
            "pad_token_id": 64,
            "rms_norm_eps": OLMO2_EPS,
            "rope_theta": OLMO2_THETA,
            "tie_word_embeddings": False,
            "torch_dtype": "float32",
            "use_cache": False,
            "vocab_size": VOCAB,
        },
        check=check_olmo2,
        seed=19,
        kind="olmo2",
    ),
}


def write_family(name, row, out):
    if row.kind == "bloom":
        write_bloom(name, row, out)
        return
    if row.kind == "falcon":
        write_falcon(name, row, out)
        return
    if row.kind == "gpt2":
        write_gpt2(name, row, out)
        return
    if row.kind == "gpt_neo":
        write_gpt_neo(name, row, out)
        return
    if row.kind == "gpt_neox":
        write_gpt_neox(name, row, out)
        return
    if row.kind == "opt":
        write_opt(name, row, out)
        return
    if row.kind == "olmo2":
        write_olmo2(name, row, out)
        return
    if row.kind == "phi":
        write_phi(name, row, out)
        return
    if row.kind == "stablelm":
        write_stablelm(name, row, out)
        return
    if row.kind == "starcoder2":
        write_starcoder2(name, row, out)
        return
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Init by name suffix: norm scales near 1, biases and the embedding wide,
    # everything else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name == "model.embed_tokens.weight":
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    # The properties the Rust side relies on, checked on the transformers
    # model: the class is the row's, tying is as declared, and the feature
    # under test reached the model (a config key transformers ignored would
    # make the fixture test nothing).
    assert type(model).__name__ == row.cls, type(model).__name__
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    attn = model.model.layers[0].self_attn
    expected_head_dim = row.config.get("head_dim", HEAD_DIM)
    if row.config["model_type"] == "phi3":
        assert attn.qkv_proj.weight.shape == (
            HEADS * expected_head_dim + 2 * KV_HEADS * expected_head_dim, HIDDEN)
    else:
        assert attn.q_proj.weight.shape == (HEADS * expected_head_dim, HIDDEN)
    assert model.model.norm.variance_epsilon == row.config["rms_norm_eps"]
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    # Mean cross-entropy over every position, as masked_cross_entropy with a
    # full mask computes it.
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        if row.config["model_type"] == "phi3":
            prefix = f"model.layers.{layer}"
            qkv = model.get_parameter(f"{prefix}.self_attn.qkv_proj.weight").grad
            assert qkv is not None and qkv.abs().max() > 0, f"zero gradient for {prefix}.qkv_proj"
            q_out = HEADS * HEAD_DIM
            kv_out = KV_HEADS * HEAD_DIM
            parts = {
                "self_attn.q_proj": qkv[:q_out],
                "self_attn.k_proj": qkv[q_out:q_out + kv_out],
                "self_attn.v_proj": qkv[q_out + kv_out:],
                "self_attn.o_proj": model.get_parameter(f"{prefix}.self_attn.o_proj.weight").grad,
            }
            gate_up = model.get_parameter(f"{prefix}.mlp.gate_up_proj.weight").grad
            assert gate_up is not None and gate_up.abs().max() > 0, f"zero gradient for {prefix}.gate_up_proj"
            parts["mlp.gate_proj"] = gate_up[:FFN]
            parts["mlp.up_proj"] = gate_up[FFN:]
            parts["mlp.down_proj"] = model.get_parameter(f"{prefix}.mlp.down_proj.weight").grad
            for linear in LINEARS:
                grad = parts[linear]
                assert grad is not None and grad.abs().max() > 0, f"zero gradient for {prefix}.{linear}"
                expected[f"grad.{prefix}.{linear}.weight"] = grad.contiguous()
        else:
            for linear in LINEARS:
                weight = f"model.layers.{layer}.{linear}.weight"
                grad = model.get_parameter(weight).grad
                assert grad is not None and grad.abs().max() > 0, f"zero gradient for {weight}"
                expected[f"grad.{weight}"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as embed_tokens"
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_gpt2(name, row, out):
    """The GPT-2 fixture: same files as `write_family`, GPT-2 layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and both embedding tables wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith((".ln_1.weight", ".ln_2.weight", "ln_f.weight")):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith(("wte.weight", "wpe.weight")):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == GPT2_VOCAB and max(IDS) < GPT2_VOCAB
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr(), \
        f"{name}: GPT-2 ties lm_head to wte"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    # The gradients in the [out, in] layout of Ferrotensor's weights: a
    # Conv1D weight is stored [in, out], and `c_attn` holds q, k and v side
    # by side as column blocks.
    expected = {"logits": logits.detach().contiguous()}

    def record(internal, grad):
        assert grad is not None and grad.abs().max() > 0, f"zero gradient for {internal}"
        expected[f"grad.model.layers.{layer}.{internal}.weight"] = grad.t().contiguous()

    for layer, block in enumerate(model.transformer.h):
        c_attn = block.attn.c_attn.weight.grad
        assert c_attn is not None and c_attn.shape == (HIDDEN, 3 * HIDDEN)
        for part, proj in enumerate(["q_proj", "k_proj", "v_proj"]):
            record(f"self_attn.{proj}", c_attn[:, part * HIDDEN:(part + 1) * HIDDEN])
        record("self_attn.c_proj", block.attn.c_proj.weight.grad)
        record("mlp.c_fc", block.mlp.c_fc.weight.grad)
        record("mlp.c_proj", block.mlp.c_proj.weight.grad)

    # The names of the hub checkpoint of gpt2: no `transformer.` prefix, no
    # lm_head, and the two attention buffers that older checkpoints store and
    # that the model does not read.
    weights = {}
    for param_name, param in model.named_parameters():
        assert param_name.startswith(("transformer.", "lm_head.")), param_name
        if not param_name.startswith("lm_head."):
            weights[param_name.removeprefix("transformer.")] = param.detach().contiguous()
    causal = torch.tril(torch.ones(GPT2_POSITIONS, GPT2_POSITIONS)).view(
        1, 1, GPT2_POSITIONS, GPT2_POSITIONS)
    for layer in range(LAYERS):
        weights[f"h.{layer}.attn.bias"] = causal.clone()
        weights[f"h.{layer}.attn.masked_bias"] = torch.tensor(-1e4)
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_gpt_neo(name, row, out):
    """The GPT-Neo fixture: same files as `write_family`, GPT-Neo layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and both embedding tables wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith((".ln_1.weight", ".ln_2.weight", "ln_f.weight")):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith(("wte.weight", "wpe.weight")):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(config, key)
        assert val is not None and 0 <= val < VOCAB, f"{name}: {key}={val} outside vocab {VOCAB}"
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    # Checkpoint weights are under `transformer.h.N.attn.attention.*` and
    # `transformer.h.N.mlp.*`, stored [out, in]; Ferrotensor names them
    # `model.layers.N.self_attn.*` and `model.layers.N.mlp.*`.
    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in GPT_NEO_LINEARS:
            ckpt_linear = linear.replace("self_attn.", "attn.attention.")
            ckpt_name = f"transformer.h.{layer}.{ckpt_linear}.weight"
            grad = model.get_parameter(ckpt_name).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {ckpt_name}"
            expected[f"grad.model.layers.{layer}.{linear}.weight"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as wte"
    # Old checkpoints store these two buffers, which the model does not read;
    # transformers 5 marks them non-persistent, so write them explicitly.
    causal = torch.tril(torch.ones(GPT_NEO_POSITIONS, GPT_NEO_POSITIONS)).view(
        1, 1, GPT_NEO_POSITIONS, GPT_NEO_POSITIONS)
    for layer in range(LAYERS):
        weights[f"transformer.h.{layer}.attn.attention.bias"] = causal.clone()
        weights[f"transformer.h.{layer}.attn.attention.masked_bias"] = torch.tensor(
            -1e9, dtype=torch.float32)
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def record_interleaved_qkv_grads(expected, layer, qkv_grad, heads, head_dim, hidden):
    """Split head-interleaved query_key_value [heads, 3, head_dim, hidden]
    into q, k and v gradients matching the loader's un-interleaved weights."""
    assert qkv_grad is not None and qkv_grad.shape == (3 * hidden, hidden)
    qkv_heads = qkv_grad.reshape(heads, 3, head_dim, hidden)
    for part, proj in enumerate(["q_proj", "k_proj", "v_proj"]):
        grad = qkv_heads[:, part].reshape(hidden, hidden)
        assert grad.abs().max() > 0, f"zero gradient for layer {layer} self_attn.{proj}"
        expected[f"grad.model.layers.{layer}.self_attn.{proj}.weight"] = grad.contiguous()


def write_gpt_neox(name, row, out):
    """The GPT-NeoX fixture: same files as `write_family`, GPT-NeoX layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith("embed_in.weight"):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(config, key)
        assert val is not None and 0 <= val < VOCAB, f"{name}: {key}={val} outside vocab {VOCAB}"
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    head = getattr(model, "embed_out", None)
    if head is None:
        head = model.lm_head
    tied = head.weight.data_ptr() == model.gpt_neox.embed_in.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    # Split head-interleaved query_key_value [HEADS, 3, HEAD_DIM, HIDDEN]
    # into q, k and v gradients matching the loader's un-interleaved weights.
    expected = {"logits": logits.detach().contiguous()}
    for layer, block in enumerate(model.gpt_neox.layers):
        record_interleaved_qkv_grads(
            expected, layer, block.attention.query_key_value.weight.grad,
            HEADS, HEAD_DIM, HIDDEN)
        for internal, param in [
            ("self_attn.dense", block.attention.dense.weight),
            ("mlp.dense_h_to_4h", block.mlp.dense_h_to_4h.weight),
            ("mlp.dense_4h_to_h", block.mlp.dense_4h_to_h.weight),
        ]:
            grad = param.grad
            assert grad is not None and grad.abs().max() > 0, (
                f"zero gradient for gpt_neox.layers.{layer}.{internal}"
            )
            expected[f"grad.model.layers.{layer}.{internal}.weight"] = grad.contiguous()

    # Save the output head as embed_out.weight, matching published checkpoints.
    weights = {}
    for param_name, param in model.named_parameters():
        out_name = "embed_out.weight" if param_name == "lm_head.weight" else param_name
        weights[out_name] = param.detach().contiguous()
    assert "embed_out.weight" in weights and "lm_head.weight" not in weights
    # Old checkpoints store these three buffers, which the model does not read;
    # transformers 5 marks them non-persistent, so write them explicitly.
    causal = torch.tril(torch.ones(GPT_NEOX_POSITIONS, GPT_NEOX_POSITIONS)).view(
        1, 1, GPT_NEOX_POSITIONS, GPT_NEOX_POSITIONS)
    inv_freq = model.gpt_neox.rotary_emb.inv_freq.detach().contiguous()
    for layer in range(LAYERS):
        weights[f"gpt_neox.layers.{layer}.attention.bias"] = causal.clone()
        weights[f"gpt_neox.layers.{layer}.attention.masked_bias"] = torch.tensor(
            -1e9, dtype=torch.float32)
        weights[f"gpt_neox.layers.{layer}.attention.rotary_emb.inv_freq"] = inv_freq.clone()
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_bloom(name, row, out):
    """The BLOOM fixture: same files as `write_family`, BLOOM layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith(("norm.weight", ".ln_f.weight")):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith("word_embeddings.weight"):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    hidden = config.hidden_size
    n_heads = config.n_head
    head_dim = hidden // n_heads
    assert type(model).__name__ == row.cls, type(model).__name__
    assert config.vocab_size == VOCAB and max(IDS) < VOCAB
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(config, key)
        assert val is not None and 0 <= val < VOCAB, f"{name}: {key}={val} outside vocab {VOCAB}"
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.transformer.word_embeddings.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer, block in enumerate(model.transformer.h):
        record_interleaved_qkv_grads(
            expected, layer, block.self_attention.query_key_value.weight.grad,
            n_heads, head_dim, hidden)
        for internal, param in [
            ("self_attn.dense", block.self_attention.dense.weight),
            ("mlp.dense_h_to_4h", block.mlp.dense_h_to_4h.weight),
            ("mlp.dense_4h_to_h", block.mlp.dense_4h_to_h.weight),
        ]:
            grad = param.grad
            assert grad is not None and grad.abs().max() > 0, (
                f"zero gradient for transformer.h.{layer}.{internal}"
            )
            expected[f"grad.model.layers.{layer}.{internal}.weight"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as word_embeddings"
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_opt(name, row, out):
    """The OPT fixture: same files as `write_family`, OPT layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and both embedding tables wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith(("embed_tokens.weight", "embed_positions.weight")):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.model.decoder.embed_tokens.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    # Checkpoint weights are under `model.decoder.layers.N.*`, while
    # Ferrotensor names them `model.layers.N.*`.
    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in OPT_LINEARS:
            ckpt_name = f"model.decoder.layers.{layer}.{linear}.weight"
            grad = model.get_parameter(ckpt_name).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {ckpt_name}"
            expected[f"grad.model.layers.{layer}.{linear}.weight"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as embed_tokens"
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_starcoder2(name, row, out):
    """The StarCoder2 fixture: same files as `write_family`, StarCoder2 layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name == "model.embed_tokens.weight":
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in STARCODER2_LINEARS:
            weight = f"model.layers.{layer}.{linear}.weight"
            grad = model.get_parameter(weight).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {weight}"
            expected[f"grad.{weight}"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as embed_tokens"
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_olmo2(name, row, out):
    """The OLMo 2 fixture: same files as `write_family`, OLMo 2 layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name == "model.embed_tokens.weight":
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    # q_norm and k_norm weights differ strongly from value to value, and the
    # rows of q_proj and k_proj differ in size from head to head, so a
    # whole-width norm gives other logits than a per-head norm.
    with torch.no_grad():
        for layer in model.model.layers:
            for norm, width in (
                (layer.self_attn.q_norm, HEADS),
                (layer.self_attn.k_norm, KV_HEADS),
            ):
                v = torch.linspace(-1.0, 1.0, width * HEAD_DIM)
                v = v[torch.randperm(v.numel(), generator=generator)]
                norm.weight.copy_(1 + v.to(torch.float32))
            for proj, heads in (
                (layer.self_attn.q_proj, HEADS),
                (layer.self_attn.k_proj, KV_HEADS),
            ):
                rows = proj.weight.view(heads, HEAD_DIM, HIDDEN)
                for h in range(heads):
                    rows[h].mul_(1 + 0.1 * (h - (heads - 1) / 2))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert not tied and not row.config["tie_word_embeddings"]
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in LINEARS:
            weight = f"model.layers.{layer}.{linear}.weight"
            grad = model.get_parameter(weight).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {weight}"
            expected[f"grad.{weight}"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    assert "lm_head.weight" in weights
    assert not any("input_layernorm" in k for k in weights)
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_phi(name, row, out):
    """The Phi fixture: same files as `write_family`, Phi layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name == "model.embed_tokens.weight":
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert not tied and not row.config["tie_word_embeddings"]
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in PHI_LINEARS:
            weight = f"model.layers.{layer}.{linear}.weight"
            grad = model.get_parameter(weight).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {weight}"
            expected[f"grad.{weight}"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    assert "lm_head.weight" in weights and "lm_head.bias" in weights
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_falcon(name, row, out):
    """The Falcon (7b form) fixture: same files as `write_family`, Falcon layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith(("norm.weight", ".ln_f.weight")):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name.endswith("word_embeddings.weight"):
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert config.vocab_size == VOCAB and max(IDS) < VOCAB
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(config, key)
        assert val is not None and 0 <= val < VOCAB, f"{name}: {key}={val} outside vocab {VOCAB}"
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.transformer.word_embeddings.weight.data_ptr()
    assert tied == row.config["tie_word_embeddings"], f"{name}: tying is not as declared"
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    # Split contiguous MQA query_key_value [Q(hidden), K(head_dim), V(head_dim)]
    # into q, k and v gradients matching the loader's split weights.
    expected = {"logits": logits.detach().contiguous()}
    q_out = HIDDEN
    kv_out = HEAD_DIM
    for layer, block in enumerate(model.transformer.h):
        qkv_grad = block.self_attention.query_key_value.weight.grad
        assert qkv_grad is not None and qkv_grad.shape == (q_out + 2 * kv_out, HIDDEN)
        parts = {
            "self_attn.q_proj": qkv_grad[:q_out],
            "self_attn.k_proj": qkv_grad[q_out:q_out + kv_out],
            "self_attn.v_proj": qkv_grad[q_out + kv_out:],
            "self_attn.dense": block.self_attention.dense.weight.grad,
            "mlp.dense_h_to_4h": block.mlp.dense_h_to_4h.weight.grad,
            "mlp.dense_4h_to_h": block.mlp.dense_4h_to_h.weight.grad,
        }
        for internal in FALCON_LINEARS:
            grad = parts[internal]
            assert grad is not None and grad.abs().max() > 0, (
                f"zero gradient for transformer.h.{layer}.{internal}"
            )
            expected[f"grad.model.layers.{layer}.{internal}.weight"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    if tied:
        assert "lm_head.weight" not in weights, "tied lm_head is listed once, as word_embeddings"
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


def write_stablelm(name, row, out):
    """The StableLM fixture: same files as `write_family`, StableLM layout."""
    family_dir = out / name
    model_dir = family_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(row.config, indent=2) + "\n")

    config = transformers.AutoConfig.from_pretrained(model_dir, attn_implementation="eager")
    model = getattr(transformers, row.cls)(config).to(torch.float32).eval()

    # Norm scales near 1, biases and the token embedding wide, everything
    # else of order 0.1.
    generator = torch.Generator().manual_seed(row.seed)
    with torch.no_grad():
        for param_name, param in model.named_parameters():
            if param_name.endswith("norm.weight"):
                param.copy_(1 + uniform(param.shape, 0.25, generator))
            elif param_name.endswith(".bias"):
                param.copy_(uniform(param.shape, 0.5, generator))
            elif param_name == "model.embed_tokens.weight":
                param.copy_(uniform(param.shape, 0.5, generator))
            else:
                param.copy_(uniform(param.shape, 0.2, generator))

    assert type(model).__name__ == row.cls, type(model).__name__
    assert model.config.vocab_size == VOCAB and max(IDS) < VOCAB
    assert config.pad_token_id not in IDS, f"{name}: input id hits pad_token_id {config.pad_token_id}"
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    assert not tied and not row.config["tie_word_embeddings"]
    row.check(model, config)

    ids = torch.tensor([IDS])
    logits = model(input_ids=ids).logits
    loss = torch.nn.functional.cross_entropy(logits[0], torch.tensor(TARGETS))
    loss.backward()

    expected = {"logits": logits.detach().contiguous()}
    for layer in range(LAYERS):
        for linear in LINEARS:
            weight = f"model.layers.{layer}.{linear}.weight"
            grad = model.get_parameter(weight).grad
            assert grad is not None and grad.abs().max() > 0, f"zero gradient for {weight}"
            expected[f"grad.{weight}"] = grad.contiguous()

    weights = {n: p.detach().contiguous() for n, p in model.named_parameters()}
    assert "lm_head.weight" in weights and "lm_head.bias" not in weights
    has_post_ln = "model.layers.0.post_attention_layernorm.weight" in weights
    assert has_post_ln is (not row.config["use_parallel_residual"])
    has_q_bias = "model.layers.0.self_attn.q_proj.bias" in weights
    assert has_q_bias is row.config["use_qkv_bias"]
    save_file(weights, model_dir / "model.safetensors")
    save_file(expected, family_dir / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_family_fixtures.py",
        "family": name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ids": IDS,
        "targets": TARGETS,
        "loss": loss.item(),
    }
    (family_dir / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {family_dir}: loss {loss.item():.6f}, logits |max| {logits.abs().max().item():.3f}")


PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "def fibonacci(n):\n    if n < 2:\n        return n",
    "Once upon a time, in a small village by the sea, there lived",
    "The derivative of x squared with respect to x is",
    "Translate to German: Good morning, how are you?",
    "In 1969, the first humans walked on the surface of the",
    "A long sentence about the weather, the seasons, and how people feel about rain "
    "after many dry weeks in the middle of summer, which goes on for a while and ends here.",
]


def write_real_logits(model_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()
    ids, tensors = [], {}
    for n, prompt in enumerate(PROMPTS):
        encoded = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            logits = model(**encoded).logits[0].float().contiguous()
        ids.append(encoded["input_ids"][0].tolist())
        tensors[f"logits.{n}"] = logits
    (out_dir / "cases.json").write_text(json.dumps({"ids": ids}))
    save_file(tensors, str(out_dir / "logits.safetensors"))
    print(f"wrote {len(ids)} prompts to {out_dir}; vocab {logits.shape[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--only", nargs="+", choices=sorted(FAMILIES), metavar="NAME",
                        help="write these families only")
    parser.add_argument("--real", type=Path, metavar="MODEL_DIR",
                        help="record the logits of the real checkpoint in MODEL_DIR instead")
    args = parser.parse_args()

    if args.real:
        write_real_logits(args.real, args.out_dir)
        return
    torch.use_deterministic_algorithms(True)
    for name in args.only or FAMILIES:
        write_family(name, FAMILIES[name], args.out_dir)


if __name__ == "__main__":
    main()
