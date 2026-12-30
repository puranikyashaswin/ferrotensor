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

With --checkpoint, OUT_DIR already holds a checkpoint in the released layout (config.json and the
safetensors files, in BF16 or INT4) and only expected.safetensors is written, for the comma-separated
IDS. --cut RELEASED_DIR first makes that checkpoint from a downloaded one: its first 4 layers and final
norm, and 4,096 rows of its embedding and head (row 0 is the start token's, row i that of id i - 1).
An INT4 weight is decoded twice: by the released formula, which rounds (q + offset) * scale to bf16
("released_logits"), and as Ferrotensor's 4-bit format holds it, offset * scale rounded to f16 once per
group and nothing else rounded ("logits"). The embedding rows follow the released formula in both.
expected.safetensors also holds the outputs of some layers ("states", [layers, tokens, hidden], of the
layers "state_layers"), which a draft head reads: every layer of a small model, five of the released one.
Usage: python3 -I muse_reference.py OUT_DIR [--int4]
       python3 -I muse_reference.py OUT_DIR [--cut RELEASED_DIR] --checkpoint IDS
"""
import json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor

INT4 = "--int4" in sys.argv[2:]
CHECKPOINT = "--checkpoint" in sys.argv[2:]
if CHECKPOINT:  # the rows are shared out over threads, so each product runs on one
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

# The head has more values than the four input projections of an attention together, so that a test can split the one and
# not the others, and there are more tokens than the 32 from which on products run on cooperative matrices.
V, H, NQ, NKV, D, I, L, T = (660, 256, 8, 2, 32, 512, 4, 40) if INT4 else (660, 64, 8, 2, 16, 128, 4, 40)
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


class Checkpoint:
    """The tensors of a checkpoint directory, decoded to float64 a block of rows at a time."""

    def __init__(self, path):
        index = os.path.join(path, "model.safetensors.index.json")
        files = set(json.load(open(index))["weight_map"].values()) if os.path.exists(index) else ["model.safetensors"]
        self.header, self.file = {}, {}
        for f in sorted(files):
            data = np.memmap(os.path.join(path, f), np.uint8, "r")
            n = int(data[:8].view("<u8")[0])
            for name, t in json.loads(bytes(data[8:8 + n])).items():
                self.header[name], self.file[name] = t, (data, 8 + n)

    def raw(self, name):
        t, (data, base) = self.header[name], self.file[name]
        a, b = t["data_offsets"]
        kind = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "U8": "u1"}[t["dtype"]]
        return data[base + a:base + b].view(kind).reshape(t["shape"]), t["dtype"]

    def rows(self, name, pick, released):
        """Rows `pick` of a weight: an INT4 one by the released formula or as Ferrotensor holds it."""
        if name + ".weight" in self.header:
            w, dtype = self.raw(name + ".weight")
            w = w[pick]
            return ((w.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else w).astype(np.float64)
        codes = self.raw(name + ".weight_packed")[0][pick]
        q = np.empty((codes.shape[0], 2 * codes.shape[1]), np.float32)
        q[:, 0::2], q[:, 1::2] = codes & 15, codes >> 4
        scale, offset = (np.repeat(self.raw(name + part)[0][pick].astype(np.float32), 256, 1)
                         for part in (".weight_scale", ".weight_offset"))
        if released:
            bits = ((q + offset) * scale).view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32).astype(np.float64)
        return q.astype(np.float64) * scale + (offset * scale).astype(np.float16)

    def logits(self, ids, released):
        def linear(name, x):
            n = self.header.get(name + ".weight_packed", self.header.get(name + ".weight"))["shape"][0]
            blocks = [slice(i, min(i + 256, n)) for i in range(0, n, 256)]
            return np.concatenate(list(pool.map(lambda b: x @ self.rows(name, b, released).T, blocks)), -1)
        with ThreadPoolExecutor() as pool:
            return forward(ids, lambda i: self.rows("model.language_model.embed_tokens", i, True),
                           lambda name: self.rows(name, slice(None), released), linear)


def cut(released_dir, out_dir, layers=4, rows=4096):
    """Writes the small checkpoint of --cut."""
    c = json.load(open(os.path.join(released_dir, "config.json")))
    t = c["text_config"]
    rows = min(rows, t["vocab_size"])
    pick = np.r_[t["bos_token_id"], 0:rows - 1]
    released, kept = Checkpoint(released_dir), {}
    for name in released.header:
        part = name.removeprefix("model.language_model.").split(".")
        if part[0] in ("embed_tokens", "lm_head"):
            a, dtype = released.raw(name)
            kept[name] = (a[pick], dtype)
        elif part[0] == "norm" or part[0] == "layers" and int(part[1]) < layers:
            kept[name] = released.raw(name)
    t.update(num_hidden_layers=layers, vocab_size=rows, bos_token_id=0, eos_token_id=1, pad_token_id=2,
             layer_types=t["layer_types"][:layers], layer_rope_theta=t["layer_rope_theta"][:layers])
    os.makedirs(out_dir, exist_ok=True)
    json.dump(c, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    write_st(os.path.join(out_dir, "model.safetensors"), kept)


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
if CHECKPOINT:
    if "--cut" in sys.argv:
        cut(sys.argv[sys.argv.index("--cut") + 1], out_dir)
    c = json.load(open(os.path.join(out_dir, "config.json")))["text_config"]
    L, NQ, NKV, D = (c[k] for k in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim"))
    WINDOW, QK_SCALE, OUT_MULT, CAP = (c[k] for k in ("sliding_window", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"))
    EPS, POST_EPS, LAYER_TYPES, LAYER_THETA = (c[k] for k in ("rms_norm_eps", "post_norm_eps", "layer_types", "layer_rope_theta"))
    ids = np.array([int(i) for i in sys.argv[sys.argv.index("--checkpoint") + 1].split(",")])
    ckpt = Checkpoint(out_dir)
    (logits, states), (released, _) = ckpt.logits(ids, False), ckpt.logits(ids, True)
    kept = [1, 13, 25, 37, 49] if L == 52 else list(range(L))
    write_st(os.path.join(out_dir, "expected.safetensors"),
             {"input_ids": (f32(ids), "F32"), "logits": (f32(logits), "F32"), "released_logits": (f32(released), "F32"),
              "state_layers": (f32(kept), "F32"), "states": (f32(np.stack([states[i] for i in kept])), "F32")})
    print(f"wrote expected.safetensors: {L} layers, {len(ids)} tokens; logits {logits.min():.3f} to {logits.max():.3f}; "
          f"against the released formula: largest difference {abs(logits - released).max() / abs(released).max():.3e} of the largest logit, "
          f"mean {abs(logits - released).mean():.3e}, same top token at {(logits.argmax(-1) == released.argmax(-1)).sum()} of {len(ids)} positions")
    sys.exit()
g = {k: v.astype(np.float64) for k, v in W.items()}
logits, states = forward(ids, lambda i: g["model.language_model.embed_tokens.weight"][i],
                         lambda name: g[name + ".weight"], lambda name, x: x @ g[name + ".weight"].T)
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
write_st(os.path.join(out_dir, "expected.safetensors"),
         {"input_ids": (f32(ids), "F32"), "logits": (f32(logits), "F32"),
          "state_layers": (f32(range(L)), "F32"), "states": (f32(np.stack(states)), "F32")})
print(f"wrote {out_dir}: {L} layers ({LAYER_TYPES}), {T} tokens, window {WINDOW}; "
      f"logits range {logits.min():.3f} to {logits.max():.3f}, capped at {CAP}")
