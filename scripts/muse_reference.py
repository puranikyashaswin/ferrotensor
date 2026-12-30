#!/usr/bin/env python3
"""A float64 NumPy reference for Muse Glimmer 1.5's text model at reduced size, written as a fixture:
a checkpoint directory (config.json in the released layout, with the text model under text_config,
and model.safetensors with the released tensor names) plus expected.safetensors holding input ids and
the logits of every position.

The arithmetic follows the released model code (MuseGlimmerTextModel and its decoder layer):
- embedding, then an RMSNorm without weights;
- per layer: x + post_attn_norm(attn(input_norm(x))), then x + post_ff_norm(mlp(pre_ff_norm(x))),
  every one of those four norms "centered": x / rms(x) * (1 + w), the post norms with post_norm_eps;
- attention: q, k, v projections; an RMSNorm without weights on each head of q and k, q times
  qk_scale_factor; RoPE (rotate-half) on layers whose layer_rope_theta is not 0, none on the others;
  softmax(q k^T / sqrt(head_dim)) with a causal mask, and on sliding layers only the last
  sliding_window positions (the current one included); the output times sigmoid(gate_proj(normed
  input)) before o_proj;
- MLP: down(silu(gate x) * up x);
- head: an RMSNorm with weights (x / rms(x) * w), lm_head, logits * output_multiplier, then
  cap * tanh(logits / cap).
With --int4 the widths are multiples of 256 and every linear, the embedding and the head are stored as
Meta's INT4 build stores them: 4-bit codes (U8 [n, k / 2], the even column in the low nibble) with an
F16 scale and an F16 fractional zero point per 256 inputs, w = (q + offset) * scale. The scales are
powers of two and the zero points multiples of 1/8, so every w and every offset * scale is exact in
f16 and the reference's weights are the stored ones exactly.

expected.safetensors also holds the outputs of the layers ("states", [layers, tokens, hidden], of the layers
"state_layers"), which a draft head reads, and the logits of a second text of the same length ("other_ids",
"other_logits"), for two conversations in one step.
Usage: python3 -I muse_reference.py OUT_DIR [--int4]
"""
import json, os, struct, sys

INT4 = "--int4" in sys.argv[2:]
import numpy as np

# The head has more values than the four input projections of an attention together, so that a test can split the one and
# not the others. The tokens fill more than a page of 128 of the paged cache, and more than the 32 rows from which on
# products run on cooperative matrices.
V, H, NQ, NKV, D, I, L, T = (660, 256, 8, 2, 32, 512, 4, 136) if INT4 else (660, 64, 8, 2, 16, 128, 4, 136)
WINDOW, THETA, QK_SCALE = 8, 500000.0, 3.87
OUT_MULT, CAP, EPS, POST_EPS = 0.19611613513818404, 20.0, 1e-5, 1e-8
LAYER_TYPES = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
LAYER_THETA = [THETA, THETA, THETA, 0]
rng = np.random.default_rng(20261221)
f32 = lambda a: np.asarray(a, np.float32)

W = {"model.language_model.embed_tokens.weight": f32(rng.normal(0, 1.0, (V, H))),
     "model.language_model.norm.weight": f32(1 + rng.normal(0, 0.1, H)),
     "lm_head.weight": f32(rng.normal(0, 5.0, (V, H)))}
for l in range(L):
    p = f"model.language_model.layers.{l}."
    W[p + "self_attn.q_proj.weight"] = f32(rng.normal(0, 0.15, (NQ * D, H)))
    W[p + "self_attn.k_proj.weight"] = f32(rng.normal(0, 0.15, (NKV * D, H)))
    W[p + "self_attn.v_proj.weight"] = f32(rng.normal(0, 0.15, (NKV * D, H)))
    W[p + "self_attn.gate_proj.weight"] = f32(rng.normal(0, 0.15, (NQ * D, H)))
    W[p + "self_attn.o_proj.weight"] = f32(rng.normal(0, 0.1, (H, NQ * D)))
    W[p + "mlp.gate_proj.weight"] = f32(rng.normal(0, 0.1, (I, H)))
    W[p + "mlp.up_proj.weight"] = f32(rng.normal(0, 0.1, (I, H)))
    W[p + "mlp.down_proj.weight"] = f32(rng.normal(0, 0.1, (H, I)))
    for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        W[p + n + ".weight"] = f32(rng.normal(0, 0.1, H))
ids, other_ids = rng.integers(0, V, (2, T))
STORED = {}   # name -> (array, dtype) as written to model.safetensors


def int4(name, rows, cols, exp):
    """Meta's INT4 parts of a [rows, cols] weight, and the weight they decode to."""
    q = rng.integers(0, 16, (rows, cols)).astype(np.uint8)
    scale = (2.0 ** -rng.integers(exp, exp + 2, (rows, cols // 256))).astype(np.float16)
    # Near minus the middle code: a zero point far from it would make its row the best token everywhere.
    offset = (rng.integers(-68, -52, (rows, cols // 256)) / 8.0).astype(np.float16)
    w = (q.astype(np.float64) + np.repeat(offset.astype(np.float64), 256, 1)) * np.repeat(scale.astype(np.float64), 256, 1)
    base = name[: -len(".weight")]
    STORED[base + ".weight_packed"] = ((q[:, 1::2] << 4) | q[:, 0::2], "U8")
    STORED[base + ".weight_scale"] = (scale, "F16")
    STORED[base + ".weight_offset"] = (offset, "F16")
    return w


if INT4:
    for name, w in list(W.items()):
        if w.ndim == 2:
            W[name] = int4(name, w.shape[0], w.shape[1], 3 if "embed" in name or "lm_head" in name else 6).astype(np.float32)
        else:
            STORED[name] = (w, "F32")
else:
    STORED = {name: (w, "F32") for name, w in W.items()}


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rope(x, theta):
    """x: [T, heads, D], rotate-half with positions 0..T-1."""
    inv = 1.0 / theta ** (np.arange(0, D, 2) / D)
    ang = np.arange(x.shape[0])[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([ang, ang], -1))[:, None, :], np.sin(np.concatenate([ang, ang], -1))[:, None, :]
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return x * cos + np.concatenate([-x2, x1], -1) * sin


def forward(ids, table, vector, linear):
    """The logits of every position, and the output of every layer. table(ids): embedding rows;
    vector(name): a norm's weight; linear(name, x): x times the transposed weight."""
    T, states = len(ids), []
    x = rms(table(ids), EPS)
    for l in range(L):
        p = f"model.language_model.layers.{l}."
        h = rms(x, EPS) * (1 + vector(p + "input_layernorm"))
        q = linear(p + "self_attn.q_proj", h).reshape(T, NQ, D)
        k = linear(p + "self_attn.k_proj", h).reshape(T, NKV, D)
        v = linear(p + "self_attn.v_proj", h).reshape(T, NKV, D)
        q, k = rms(q, EPS) * QK_SCALE, rms(k, EPS)
        if LAYER_THETA[l]:
            q, k = rope(q, LAYER_THETA[l]), rope(k, LAYER_THETA[l])
        out = np.zeros((T, NQ, D))
        for hq in range(NQ):
            kv = hq // (NQ // NKV)
            s = q[:, hq, :] @ k[:, kv, :].T / np.sqrt(D)
            i, j = np.arange(T)[:, None], np.arange(T)[None, :]
            allowed = j <= i
            if LAYER_TYPES[l] == "sliding_attention":
                allowed &= (i - j) < WINDOW
            s = np.where(allowed, s, -np.inf)
            a = np.exp(s - s.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
            out[:, hq, :] = a @ v[:, kv, :]
        gate = 1 / (1 + np.exp(-linear(p + "self_attn.gate_proj", h)))
        attn = linear(p + "self_attn.o_proj", out.reshape(T, NQ * D) * gate)
        x = x + rms(attn, POST_EPS) * (1 + vector(p + "post_attention_layernorm"))
        h = rms(x, EPS) * (1 + vector(p + "pre_feedforward_layernorm"))
        gt, up = linear(p + "mlp.gate_proj", h), linear(p + "mlp.up_proj", h)
        mlp = linear(p + "mlp.down_proj", gt / (1 + np.exp(-gt)) * up)
        x = x + rms(mlp, POST_EPS) * (1 + vector(p + "post_feedforward_layernorm"))
        states.append(x)
    x = rms(x, EPS) * vector("model.language_model.norm")
    logits = linear("lm_head", x) * OUT_MULT
    return CAP * np.tanh(logits / CAP), states


def write_st(path, tensors):
    """tensors: name -> (array, "F32" | "F16" | "BF16" (its bits) | "U8")."""
    header, blobs, off = {}, [], 0
    for name, (a, dtype) in tensors.items():
        b = np.ascontiguousarray(a, {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "U8": "u1"}[dtype]).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h))); fh.write(h); fh.write(b"".join(blobs))


out_dir = sys.argv[1]
g = {k: v.astype(np.float64) for k, v in W.items()}
(logits, states), (other_logits, _) = (
    forward(text, lambda i: g["model.language_model.embed_tokens.weight"][i],
            lambda name: g[name + ".weight"], lambda name, x: x @ g[name + ".weight"].T) for text in (ids, other_ids))
os.makedirs(out_dir, exist_ok=True)
config = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer", "dtype": "float32",
          "text_config": {"model_type": "muse_glimmer_text", "vocab_size": V, "hidden_size": H, "intermediate_size": I,
                          "num_hidden_layers": L, "num_attention_heads": NQ, "num_key_value_heads": NKV, "head_dim": D,
                          "hidden_activation": "silu", "rms_norm_eps": EPS, "post_norm_eps": POST_EPS,
                          "qk_scale_factor": QK_SCALE, "output_multiplier": OUT_MULT, "final_logit_softcapping": CAP,
                          "layer_types": LAYER_TYPES, "layer_rope_theta": LAYER_THETA, "sliding_window": WINDOW,
                          "rope_parameters": {"rope_theta": THETA, "rope_type": "default"}, "max_position_embeddings": 4096,
                          "attention_bias": False, "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2,
                          "pad_token_id": 0}}
if INT4:
    config["quantization_config"] = {"quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256}
json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
write_st(os.path.join(out_dir, "model.safetensors"), STORED)
write_st(os.path.join(out_dir, "expected.safetensors"),
         {"input_ids": (f32(ids), "F32"), "logits": (f32(logits), "F32"),
          "other_ids": (f32(other_ids), "F32"), "other_logits": (f32(other_logits), "F32"),
          "state_layers": (f32(range(L)), "F32"), "states": (f32(np.stack(states)), "F32")})
print(f"wrote {out_dir}: {L} layers ({LAYER_TYPES}), {T} tokens, window {WINDOW}; "
      f"logits range {logits.min():.3f} to {logits.max():.3f}, capped at {CAP}")
