#!/usr/bin/env python3
"""A NumPy reference for the draft head of Muse Glimmer 1.5 (DFlash-2), which proposes the next block_size - 1
tokens in one pass from the outputs of five of Muse's layers.

The arithmetic follows vLLM's DFlash2Qwen3Model and its speculator, for the options of the released configuration:
- context: the outputs of Muse's layers target_layer_ids at every accepted token, side by side, times fc, then an RMSNorm
  with weights. Each draft layer projects its keys and values of those tokens from that, with an RMSNorm with weights on
  each key head and RoPE (rotate-half) at the token's position;
- block: the last accepted token and block_size - 1 mask tokens, as rows of Muse's embedding table, without the norm that
  Muse applies to them;
- per layer: x + conv(attn(conv(norm(x)))), then x + conv(mlp(conv(norm(x)))). The two convolutions around a sublayer take
  row r and the row before it in the block, r - 1: y[r] = c0 * x[r] + c1 * x[r - 1], where every c is the layer's
  base_kernel plus a share of 16 channels that kernel_projection computes from the sublayer's normed input at row r;
- attention: RMSNorms with weights on each query and key head, RoPE, and a softmax over the context keys fewer than
  sliding_window positions back and over every row of the block, later ones included;
- a final RMSNorm, Muse's output head without its multiplier and softcap, and the selector_top_k best tokens of each mask
  row. The token drafted at a row is the candidate c with the largest logit(c) + sum(previous[p] * hidden * next[c]), with p
  the token drafted before it, hidden the row times hidden_projection, and previous and next the two codebooks.

Usage: python3 -I muse_draft_reference.py OUT_DIR --muse MUSE_DIR
  writes a reduced head for the reduced INT4 Muse that muse_reference.py wrote to MUSE_DIR: config.json and
  model.safetensors in the released INT4 layout (4-bit codes with F16 scales and zero points for fc and the layers'
  projections, BF16 for the rest), and expected.safetensors with the draft after some of its tokens.
       python3 -I muse_draft_reference.py HEAD_DIR --muse MUSE_DIR --states FILE [LAST]
  runs a released head on the layer outputs in FILE ("tokens", "prompt_and_first", "layers", "states") and prints how many
  of the drafted tokens are the ones that Muse decoded next, for the first LAST new tokens (all by default). MUSE_DIR
  needs the tensors of the embedding table and the output head only.
"""
import json, os, struct, sys
from concurrent.futures import ThreadPoolExecutor

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

STATES = "--states" in sys.argv
REAL = np.float32 if STATES else np.float64  # a released head has 3e9 weights
KIND = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "U8": "u1", "U32": "<u4"}


def to_bf16(x):
    bits = np.asarray(x, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


class Checkpoint:
    """The tensors of a directory of safetensors files, decoded a block of rows at a time."""

    def __init__(self, path):
        self.header, self.file = {}, {}
        for f in sorted(x for x in os.listdir(path) if x.endswith(".safetensors") and x != "expected.safetensors"):
            data = np.memmap(os.path.join(path, f), np.uint8, "r")
            n = int(data[:8].view("<u8")[0])
            for name, t in json.loads(bytes(data[8:8 + n])).items():
                if name != "__metadata__":
                    self.header[name], self.file[name] = t, (data, 8 + n)

    def raw(self, name):
        t, (data, base) = self.header[name], self.file[name]
        a, b = t["data_offsets"]
        return data[base + a:base + b].view(KIND[t["dtype"]]).reshape(t["shape"]), t["dtype"]

    def rows(self, name, pick):
        """Rows `pick` of a weight. An INT4 one is decoded as Ferrotensor holds it: offset * scale rounded to f16
        once per group, and nothing else rounded."""
        if name in self.header or name + ".weight" in self.header:
            w, dtype = self.raw(name if name in self.header else name + ".weight")
            return (from_bf16(w[pick]) if dtype == "BF16" else w[pick]).astype(REAL)
        codes = self.raw(name + ".weight_packed")[0][pick]
        q = np.empty((codes.shape[0], 2 * codes.shape[1]), REAL)
        q[:, 0::2], q[:, 1::2] = codes & 15, codes >> 4
        scale, offset = (np.repeat(self.raw(name + part)[0][pick].astype(np.float32), 256, 1)
                         for part in (".weight_scale", ".weight_offset"))
        return q * scale + (offset * scale).astype(np.float16)

    def embedding(self, name, ids):
        """Rows of an INT4 table by the released formula, which rounds them to bf16."""
        codes = self.raw(name + ".weight_packed")[0][ids]
        q = np.empty((len(ids), 2 * codes.shape[1]), np.float32)
        q[:, 0::2], q[:, 1::2] = codes & 15, codes >> 4
        scale, offset = (np.repeat(self.raw(name + part)[0][ids].astype(np.float32), 256, 1)
                         for part in (".weight_scale", ".weight_offset"))
        return from_bf16(to_bf16((q + offset) * scale)).astype(REAL)

    def linear(self, name, x):
        """x [.., K] times the transposed weight [N, K], a block of columns on each thread."""
        n = self.header.get(name + ".weight_packed", self.header.get(name + ".weight"))["shape"][0]
        flat = x.reshape(-1, x.shape[-1])
        blocks = [slice(i, min(i + 256, n)) for i in range(0, n, 256)]
        out = np.concatenate(list(POOL.map(lambda b: flat @ self.rows(name, b).T, blocks)), -1)
        return out.reshape(*x.shape[:-1], n)


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rope(x, positions, theta):
    """x [.., heads, D], rotate-half at `positions` (the shape of x without its last two dimensions)."""
    D = x.shape[-1]
    ang = np.asarray(positions, np.float64)[..., None] / theta ** (np.arange(0, D, 2) / D)
    cos, sin = np.cos(ang)[..., None, :].astype(x.dtype), np.sin(ang)[..., None, :].astype(x.dtype)
    a, b = x[..., : D // 2], x[..., D // 2:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


class Head:
    def __init__(self, path, muse):
        c = json.load(open(os.path.join(path, "config.json")))
        d = c["dflash_config"]
        assert c["architectures"] == ["DFlash2DraftModel"] and c["is_causal"] is False and d["conv_kernel_size"] == 2
        self.ckpt, self.muse = Checkpoint(path), muse
        self.layers, self.nq, self.nkv, self.D = (c[k] for k in (
            "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim"))
        self.eps, self.theta, self.window = c["rms_norm_eps"], c["rope_parameters"]["rope_theta"], c["sliding_window"]
        self.block, self.mask, self.targets, self.group, self.top = (d[k] for k in (
            "block_size", "mask_token_id", "target_layer_ids", "conv_group_size", "selector_top_k"))

    def norm(self, name, x):
        return rms(x, self.eps) * self.ckpt.rows(name, slice(None))

    def context(self, states):
        """Keys and values of every layer for `states` [targets, T, H], the first at position `first`."""
        joined = np.concatenate(list(states), -1).astype(REAL)
        return self.norm("hidden_norm", self.ckpt.linear("fc", joined))

    def keys(self, layer, x, positions):
        p = f"layers.{layer}.self_attn."
        k, v = (self.ckpt.linear(p + n, x).reshape(*x.shape[:-1], self.nkv, self.D) for n in ("k_proj", "v_proj"))
        return rope(self.norm(p + "k_norm", k), positions, self.theta), v

    def conv(self, layer, name, x, normed, side):
        """The convolution before (side 0) or after (1) a sublayer whose normed input was `normed` [P, B, H]."""
        p, P, B, H = f"layers.{layer}.{name}.", *x.shape
        base = self.ckpt.rows(p + "base_kernel", slice(None))[side]
        share = self.ckpt.linear(p + "kernel_projection", normed).reshape(P, B, 2, 2, H // self.group)[:, :, side]
        c = base + np.repeat(share, self.group, -1)
        before = np.concatenate([np.zeros((P, 1, H), x.dtype), x[:, :-1]], 1)
        return c[:, :, 0] * x + c[:, :, 1] * before

    def attention(self, layer, x, context, at, first):
        """x [P, B, H], the blocks that start at positions `at`; context: (k, v) [T, heads, D] from position `first`."""
        p, P, B, D = f"layers.{layer}.self_attn.", x.shape[0], x.shape[1], self.D
        pos = at[:, None] + np.arange(B)
        q = self.ckpt.linear(p + "q_proj", x).reshape(P, B, self.nq, D)
        q = rope(self.norm(p + "q_norm", q), pos, self.theta)
        k, v = self.keys(layer, x, pos)
        out = np.zeros((P, B, self.nq, D), x.dtype)
        T = np.arange(context[0].shape[0]) + first
        for i in range(P):
            seen = (T < at[i]) & (T > pos[i][:, None] - self.window)  # [B, T]
            for h in range(self.nq):
                g = h // (self.nq // self.nkv)
                s = np.concatenate([np.where(seen, q[i, :, h] @ context[0][:, g].T, -np.inf), q[i, :, h] @ k[i, :, g].T], 1)
                s = s / np.sqrt(D)
                a = np.exp(s - s.max(-1, keepdims=True))
                a /= a.sum(-1, keepdims=True)
                out[i, :, h] = a @ np.concatenate([context[1][:, g], v[i, :, g]])
        return self.ckpt.linear(p + "o_proj", out.reshape(P, B, -1))

    def draft(self, tokens, at, context, first):
        """For each position in `at`, whose token is the last accepted one: the final norm's output for its block, the
        candidates of each mask row with their logits, and the drafted tokens. context: ``context`` of the tokens from
        position `first` on; those from `at` on are not looked at."""
        at = np.asarray(at)
        ids = np.full((len(at), self.block), self.mask)
        ids[:, 0] = tokens[at]
        x = self.muse.embedding("model.language_model.embed_tokens", ids.reshape(-1)).reshape(*ids.shape, -1)
        for l in range(self.layers):
            kv = self.keys(l, context, np.arange(len(context)) + first)
            h = self.norm(f"layers.{l}.input_layernorm", x)
            a = self.attention(l, self.conv(l, "attention_conv", h, h, 0), kv, at, first)
            x = x + self.conv(l, "attention_conv", a, h, 1)
            h = self.norm(f"layers.{l}.post_attention_layernorm", x)
            m, p = self.conv(l, "mlp_conv", h, h, 0), f"layers.{l}.mlp."
            gate = self.ckpt.linear(p + "gate_proj", m)
            m = self.ckpt.linear(p + "down_proj", gate / (1 + np.exp(-gate)) * self.ckpt.linear(p + "up_proj", m))
            x = x + self.conv(l, "mlp_conv", m, h, 1)
        x = self.norm("norm", x)
        rows = x[:, 1:]
        logits = self.muse.linear("lm_head", rows)
        best = np.argsort(-logits, -1, kind="stable")[..., : self.top]
        unary = np.take_along_axis(logits, best, -1)
        hidden = self.ckpt.linear("candidate_selector.hidden_projection", rows)
        previous, following = (self.ckpt.rows("candidate_selector." + n, slice(None)) for n in (
            "predecessor_codebook", "successor_codebook"))
        drafted = np.zeros(best.shape[:2], np.int64)
        for i in range(len(at)):
            token = ids[i, 0]
            for r in range(self.block - 1):
                score = unary[i, r] + following[best[i, r]] @ (previous[token] * hidden[i, r])
                token = drafted[i, r] = best[i, r][score.argmax()]
        return x, best, unary, drafted


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, (a, dtype) in tensors.items():
        b = np.ascontiguousarray(a, KIND[dtype]).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h))); fh.write(h); fh.write(b"".join(blobs))


def reduced(out_dir, muse_dir):
    """Writes the reduced head: half as many sizes as the released one allows, and a window shorter than the block."""
    text = json.load(open(os.path.join(muse_dir, "config.json")))["text_config"]
    H, V, D = text["hidden_size"], text["vocab_size"], 32
    I, layers, nq, nkv, groups, rank, targets = 2 * H, 2, 8, 2, H // 16, 16, [0, 2, 3]
    rng, stored = np.random.default_rng(20261222), {}

    def int4(name, rows, cols, exp):
        q = rng.integers(0, 16, (rows, cols)).astype(np.uint8)
        stored[name + ".weight_packed"] = ((q[:, 1::2] << 4) | q[:, 0::2], "U8")
        stored[name + ".weight_scale"] = ((2.0 ** -rng.integers(exp, exp + 2, (rows, cols // 256))).astype(np.float16), "F16")
        stored[name + ".weight_offset"] = ((rng.integers(-96, -32, (rows, cols // 256)) / 8.0).astype(np.float16), "F16")

    def bf16(name, mean, spread, *shape):
        stored[name] = (to_bf16(mean + rng.normal(0, spread, shape)), "BF16")

    int4("fc", H, len(targets) * H, 7)
    bf16("hidden_norm.weight", 1, 0.1, H)
    bf16("norm.weight", 1, 0.1, H)
    for l in range(layers):
        p = f"layers.{l}."
        for n, rows, cols in (("q_proj", nq * D, H), ("k_proj", nkv * D, H), ("v_proj", nkv * D, H), ("o_proj", H, nq * D)):
            int4(p + "self_attn." + n, rows, cols, 6)
        for n, rows, cols in (("gate_proj", I, H), ("up_proj", I, H), ("down_proj", H, I)):
            int4(p + "mlp." + n, rows, cols, 6)
        for n in ("q_norm", "k_norm"):
            bf16(p + f"self_attn.{n}.weight", 1.5, 0.2, D)
        for n in ("input_layernorm", "post_attention_layernorm"):
            bf16(p + n + ".weight", 1, 0.1, H)
        for n in ("attention_conv", "mlp_conv"):
            stored[p + n + ".base_kernel"] = (to_bf16(np.array([[[1.0], [0.2]]] * 2) + rng.normal(0, 0.1, (2, 2, H))), "BF16")
            bf16(p + n + ".kernel_projection.weight", 0, 0.02, 4 * groups, H)
    bf16("candidate_selector.hidden_projection.weight", 0, 0.06, rank, H)
    for n in ("predecessor_codebook", "successor_codebook"):
        bf16("candidate_selector." + n, 0, 1.0, V, rank)
    config = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": H, "intermediate_size": I,
              "num_hidden_layers": layers, "num_attention_heads": nq, "num_key_value_heads": nkv, "head_dim": D,
              "rms_norm_eps": 1e-5, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": V,
              "max_position_embeddings": 4096, "hidden_act": "silu", "attention_bias": False, "tie_word_embeddings": False,
              "is_causal": False, "num_target_layers": text["num_hidden_layers"], "sliding_window": 6,
              "layer_types": ["sliding_attention"] * layers,
              "dflash_config": {"block_size": 8, "mask_token_id": V - 2, "target_layer_ids": targets, "conv_kernel_size": 2,
                                "conv_group_size": 16, "selector_rank": rank, "selector_top_k": 4},
              "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256, "format": "packed"}}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    write_st(os.path.join(out_dir, "model.safetensors"), stored)


def read_st(path):
    data = np.memmap(path, np.uint8, "r")
    n = int(data[:8].view("<u8")[0])
    out = {}
    for name, t in json.loads(bytes(data[8:8 + n])).items():
        if name != "__metadata__":
            a, b = t["data_offsets"]
            w = data[8 + n + a:8 + n + b].view(KIND[t["dtype"]]).reshape(t["shape"])
            out[name] = from_bf16(w) if t["dtype"] == "BF16" else np.asarray(w)
    return out


POOL = ThreadPoolExecutor()
out_dir, muse_dir = sys.argv[1], sys.argv[sys.argv.index("--muse") + 1]
if not STATES:
    reduced(out_dir, muse_dir)
    head = Head(out_dir, Checkpoint(muse_dir))
    given = read_st(os.path.join(muse_dir, "expected.safetensors"))
    tokens = given["input_ids"].astype(np.int64)
    layers = given["state_layers"].astype(int).tolist()
    states = given["states"][[layers.index(t) for t in head.targets]].astype(np.float64)
    # Blocks after one token, inside the window, and past it, up to one that starts at the last token.
    at = [1, 4, 11, len(tokens) - 1]
    context = head.context(states)
    x, best, unary, drafted = head.draft(tokens, at, context, 0)
    f32 = lambda a: (np.asarray(a, np.float32), "F32")
    write_st(os.path.join(out_dir, "expected.safetensors"),
             {"tokens": f32(tokens), "states": f32(states), "at": f32(at), "context": f32(context), "hidden": f32(x),
              "candidates": f32(best), "logits": f32(unary), "drafted": f32(drafted)})
    print(f"wrote {out_dir}: {head.layers} layers, blocks of {head.block} at {at}; drafted {drafted.tolist()}")
else:
    path = sys.argv[sys.argv.index("--states") + 1]
    rest = sys.argv[sys.argv.index("--states") + 2:]
    given = read_st(path)
    head, tokens = Head(out_dir, Checkpoint(muse_dir)), given["tokens"].astype(np.int64)
    prompt, first = (int(v) for v in given["prompt_and_first"])
    assert given["layers"].tolist() == head.targets, "the file holds the outputs of other layers"
    end = min(len(tokens), prompt + int(rest[0])) if rest else len(tokens)
    # Every new token but the last can be the last accepted one.
    at = np.arange(prompt, end - 1)
    # Its context is the tokens before it: the outputs of a token's own row predict the next one.
    drafted = head.draft(tokens, at, head.context(given["states"]), first)[3]
    accepted = []
    for p, row in zip(at, drafted):
        ahead = tokens[p + 1: end][: len(row)]
        same = row[: len(ahead)] == ahead
        accepted.append(int(same.argmin()) if not same.all() else len(ahead))
    rounds, p = [], 0
    while p < len(at):
        rounds.append(accepted[p] + 1)
        p += accepted[p] + 1
    print(f"{len(at)} positions: {np.mean(accepted):.2f} drafted tokens accepted on average, "
          f"the first at {np.mean([a > 0 for a in accepted]):.0%} of them")
    print(f"one round after the other: {len(rounds)} rounds for {sum(rounds)} tokens, {sum(rounds) / len(rounds):.2f} a round; {rounds}")
