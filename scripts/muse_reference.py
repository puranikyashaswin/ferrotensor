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
Usage: python3 -I muse_reference.py OUT_DIR [--int4]
"""
import json, os, struct, sys
import numpy as np

INT4 = "--int4" in sys.argv[2:]
V, H, NQ, NKV, D, I, L, T = (300, 256, 8, 2, 32, 512, 4, 20) if INT4 else (300, 64, 8, 2, 16, 128, 4, 20)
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
ids = rng.integers(0, V, T)
STORED = {}   # name -> (array, dtype) as written to model.safetensors


def int4(name, rows, cols, exp):
    """Meta's INT4 parts of a [rows, cols] weight, and the weight they decode to."""
    q = rng.integers(0, 16, (rows, cols)).astype(np.uint8)
    scale = (2.0 ** -rng.integers(exp, exp + 2, (rows, cols // 256))).astype(np.float16)
    offset = (rng.integers(-96, -32, (rows, cols // 256)) / 8.0).astype(np.float16)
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
g = {k: v.astype(np.float64) for k, v in W.items()}


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rope(x, theta):
    """x: [T, heads, D], rotate-half with positions 0..T-1."""
    inv = 1.0 / theta ** (np.arange(0, D, 2) / D)
    ang = np.arange(x.shape[0])[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([ang, ang], -1))[:, None, :], np.sin(np.concatenate([ang, ang], -1))[:, None, :]
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return x * cos + np.concatenate([-x2, x1], -1) * sin


x = rms(g["model.language_model.embed_tokens.weight"][ids], EPS)
for l in range(L):
    p = f"model.language_model.layers.{l}."
    h = rms(x, EPS) * (1 + g[p + "input_layernorm.weight"])
    q = (h @ g[p + "self_attn.q_proj.weight"].T).reshape(T, NQ, D)
    k = (h @ g[p + "self_attn.k_proj.weight"].T).reshape(T, NKV, D)
    v = (h @ g[p + "self_attn.v_proj.weight"].T).reshape(T, NKV, D)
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
    gate = 1 / (1 + np.exp(-(h @ g[p + "self_attn.gate_proj.weight"].T)))
    attn = (out.reshape(T, NQ * D) * gate) @ g[p + "self_attn.o_proj.weight"].T
    x = x + rms(attn, POST_EPS) * (1 + g[p + "post_attention_layernorm.weight"])
    h = rms(x, EPS) * (1 + g[p + "pre_feedforward_layernorm.weight"])
    gt, up = h @ g[p + "mlp.gate_proj.weight"].T, h @ g[p + "mlp.up_proj.weight"].T
    mlp = (gt / (1 + np.exp(-gt)) * up) @ g[p + "mlp.down_proj.weight"].T
    x = x + rms(mlp, POST_EPS) * (1 + g[p + "post_feedforward_layernorm.weight"])
x = rms(x, EPS) * g["model.language_model.norm.weight"]
logits = x @ g["lm_head.weight"].T * OUT_MULT
logits = CAP * np.tanh(logits / CAP)


def write_st(path, tensors):
    """tensors: name -> (array, "F32" | "F16" | "U8")."""
    header, blobs, off = {}, [], 0
    for name, (a, dtype) in tensors.items():
        b = np.ascontiguousarray(a, {"F32": "<f4", "F16": "<f2", "U8": "u1"}[dtype]).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h))); fh.write(h); fh.write(b"".join(blobs))


out_dir = sys.argv[1]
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
json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
write_st(os.path.join(out_dir, "model.safetensors"), STORED)
write_st(os.path.join(out_dir, "expected.safetensors"), {"input_ids": (f32(ids), "F32"), "logits": (f32(logits), "F32")})
print(f"wrote {out_dir}: {L} layers ({LAYER_TYPES}), {T} tokens, window {WINDOW}; "
      f"logits range {logits.min():.3f} to {logits.max():.3f}, capped at {CAP}")
