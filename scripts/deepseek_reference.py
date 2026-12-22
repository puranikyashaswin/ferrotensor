#!/usr/bin/env python3
"""A float64 NumPy reference for DeepSeek-V4.1-Flash's text model at reduced size, written as a checkpoint and
its expected outputs: python3 -I scripts/deepseek_reference.py OUT_DIR

The arithmetic follows the released inference code (inference/model.py, kernel.py, engram.py), one pass over the
whole sequence. A token at position t gets there what a decode step at t gives it.

- The residual stream is `hc_mult` copies. A sublayer reads a weighted sum of them and adds its output to all;
  the weights and the mixing of the copies come from the stream itself, the mixing made doubly stochastic. The
  weights a sublayer computes are used by the next one.
- Attention: low-rank queries, one key-value vector a position that all heads share (its key is its value), RoPE
  on the last `rope_head_dim` values, a learned sink in the softmax, a grouped low-rank output. A query sees the
  last `window_size` positions, and in layers with a ratio up to `index_topk` positions of a store that a source
  layer has pooled `ratio` to 1.
- The index of a source layer scores the positions of the store; the layers after it use its choice. From
  `candidate_source_layer` on it chooses in two levels, blocks first.
- Experts: sqrt(softplus) scores, a bias that only picks, a clamped SwiGLU.
- N-gram lookups gated into the stream at a few layers.

Roundings, in three levels, whose logits are all written:
- `exact`: none.
- `stores`: the window's keys in FP8, the pooled store and the index in FP4. This is what a cache holds.
- `released`: also every input of a product with an FP8 or FP4 weight in FP8.
Weights are written decoded, in F32, which holds every value of the published formats exactly.
"""
import json
import math
import os
import struct
import sys

import numpy as np

A = dict(
    vocab_size=96, dim=64, n_layers=6, moe_inter_dim=32, n_routed_experts=8, n_activated_experts=2, route_scale=1.5,
    swiglu_limit=10.0, n_heads=4, head_dim=32, rope_head_dim=16, q_lora_rank=32, o_groups=2, o_lora_rank=32,
    norm_eps=1e-20, window_size=8, compress_ratios=[0, 0, 2, 2, 1, 1], kv_source_layers=[2, 4],
    index_source_layers=[2, 4, 5], rope_theta=10000.0, compress_rope_theta=160000.0, original_seq_len=16,
    rope_factor=16.0, beta_fast=32, beta_slow=1, index_n_heads=8, index_head_dim=32, index_topk=6,
    candidate_source_layer=4, candidate_topk_blocks=3, candidate_block_size=4, hc_mult=4, hc_sinkhorn_iters=20,
    hc_eps=1e-6, engram_layer_ids=[1, 3], engram_max_ngram_size=4, engram_vocab_size=50, engram_n_heads=2,
    engram_head_dim=32, engram_pad_id=2, engram_compressed_vocab_size=60)
T = 40


# ---------------------------------------------------------------- the published number formats
def e4m3_values():
    b = np.arange(0x7F)
    e, m = b >> 3, (b & 7).astype(np.float64)
    return np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7))


E4M3 = e4m3_values()
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float64)


def nearest(v, grid):
    """The nearest value of the format, ties to the even code."""
    a = np.abs(v)
    j = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
    low, high = grid[j - 1], grid[j]
    up = (a - low > high - a) | ((a - low == high - a) & (j % 2 == 0))
    return np.sign(v) * np.where(up, high, low)


def by_blocks(x, size, most, least, grid, fp8_scale=False):
    """`x` rounded with a scale for every `size` values of the last axis."""
    b = x.reshape(-1, size)
    top = np.maximum(np.abs(b).max(axis=1, keepdims=True), least)
    scale = nearest(top / most, E4M3) if fp8_scale else 2.0 ** np.ceil(np.log2(top / most))
    return (nearest(np.clip(b / scale, -most, most), grid) * scale).reshape(x.shape)


def fp8(x):
    return by_blocks(x, 32, 448.0, 1e-4, E4M3)


def fp4_index(x):
    return by_blocks(x, 32, 6.0, 6 * 2.0 ** -126, E2M1)


def fp4_store(x):
    return by_blocks(x, 16, 6.0, 6 * 2.0 ** -9, E2M1, fp8_scale=True)


def bf16(x):
    bits = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32).astype(np.float64)


# ---------------------------------------------------------------- the weights
def weights(rng):
    a, w = A, {}
    d, hc = a["dim"], a["hc_mult"]

    def normal(rows, cols, size=1.0):
        return rng.normal(0, size / math.sqrt(cols), (rows, cols))

    def w_fp8(rows, cols, size=1.0):   # one scale for every 32 x 32 tile
        v, out = normal(rows, cols, size), np.zeros((rows, cols))
        for i in range(0, rows, 32):
            for j in range(0, cols, 32):
                t = v[i:i + 32, j:j + 32]
                s = 2.0 ** math.ceil(math.log2(np.abs(t).max() / 448))
                out[i:i + 32, j:j + 32] = nearest(t / s, E4M3) * s
        return out

    def w_fp4(rows, cols, size=1.0):
        return by_blocks(normal(rows, cols, size), 32, 6.0, 1e-30, E2M1)

    def norm(n):
        return bf16(1 + rng.normal(0, 0.1, n))

    w["embed.weight"] = bf16(rng.normal(0, 1, (a["vocab_size"], d)))
    w["head.weight"] = bf16(normal(a["vocab_size"], d))
    w["norm.weight"] = norm(d)
    heads, hd, rank = a["n_heads"], a["head_dim"], a["q_lora_rank"]
    for l in range(a["n_layers"]):
        p = f"layers.{l}."
        w[p + "attn_norm.weight"], w[p + "ffn_norm.weight"] = norm(d), norm(d)
        for part in ("attn", "ffn"):
            w[p + f"hc_{part}_fn"] = rng.normal(0, 0.05, ((2 + hc) * hc, hc * d))
            w[p + f"hc_{part}_base"] = rng.normal(0, 0.7, (2 + hc) * hc)
            w[p + f"hc_{part}_scale"] = rng.uniform(0.5, 1.5, 3)
        w[p + "attn.attn_sink"] = rng.normal(0, 1, heads)
        w[p + "attn.wq_a.weight"] = w_fp8(rank, d)
        w[p + "attn.q_norm.weight"] = norm(rank)
        w[p + "attn.wq_b.weight"] = w_fp8(heads * hd, rank, 1.5)
        w[p + "attn.wkv.weight"] = w_fp8(hd, d)
        w[p + "attn.kv_norm.weight"] = norm(hd)
        w[p + "attn.wo_a.weight"] = bf16(w_fp8(a["o_groups"] * a["o_lora_rank"], heads * hd // a["o_groups"]))
        w[p + "attn.wo_b.weight"] = w_fp8(d, a["o_groups"] * a["o_lora_rank"], 1.5)
        if l in a["kv_source_layers"]:
            w[p + "attn.compressor.wkv.weight"] = bf16(normal(hd, d))
            w[p + "attn.compressor.norm.weight"] = norm(hd)
            if a["compress_ratios"][l] > 1:
                w[p + "attn.compressor.wgate.weight"] = bf16(normal(hd, d, 2.0))
            w[p + "attn.indexer.wk.weight"] = bf16(normal(a["index_head_dim"], hd))
            w[p + "attn.indexer.k_norm.weight"] = norm(a["index_head_dim"])
        if l in a["index_source_layers"]:
            w[p + "attn.indexer.wq_b.weight"] = w_fp8(a["index_n_heads"] * a["index_head_dim"], rank)
            w[p + "attn.indexer.weights_proj.weight"] = bf16(np.abs(normal(a["index_n_heads"], d)) * 0.2 + normal(a["index_n_heads"], d))
        w[p + "ffn.gate.weight"] = bf16(normal(a["n_routed_experts"], d, 2.0))
        w[p + "ffn.gate.bias"] = np.float64(np.float32(rng.normal(0, 0.2, a["n_routed_experts"])))
        for e in list(range(a["n_routed_experts"])) + ["shared"]:
            q = p + ("ffn.shared_experts." if e == "shared" else f"ffn.experts.{e}.")
            make = w_fp8 if e == "shared" else w_fp4
            w[q + "w1.weight"], w[q + "w3.weight"] = make(a["moe_inter_dim"], d, 3.0), make(a["moe_inter_dim"], d, 3.0)
            w[q + "w2.weight"] = make(d, a["moe_inter_dim"])
    for i, l in enumerate(a["engram_layer_ids"]):
        p, cols = f"layers.{l}.engram.", (a["engram_max_ngram_size"] - 1) * a["engram_n_heads"]
        rows = sum(sum(per) for per in PRIMES[i])
        w[p + "embed.weight"] = np.concatenate([w_fp8(min(32, rows - r), a["engram_head_dim"], 5.0) for r in range(0, rows, 32)])
        w[p + "wkv.weight"] = w_fp8(d * (hc + 1), cols * a["engram_head_dim"])
        w[p + "q_weight"], w[p + "k_weight"] = bf16(1 + rng.normal(0, 0.1, (hc, d))), bf16(1 + rng.normal(0, 0.1, (hc, d)))
    return {k: np.float64(np.float32(v)) for k, v in w.items()}


# ---------------------------------------------------------------- the n-gram tables
def layout():
    prime = lambda n: n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))
    seen, out = set(), []
    for _ in A["engram_layer_ids"]:
        layer = []
        for _ in range(A["engram_max_ngram_size"] - 1):
            sizes, now = [], A["engram_vocab_size"] - 1
            for _ in range(A["engram_n_heads"]):
                now += 1
                while not prime(now) or now in seen:
                    now += 1
                seen.add(now)
                sizes.append(now)
            layer.append(sizes)
        out.append(layer)
    return out


PRIMES = layout()


def multipliers():
    bound = max(1, (np.iinfo(np.int64).max // A["engram_compressed_vocab_size"]) // 2)
    of = lambda l: np.random.default_rng(10007 * l).integers(0, bound, (A["engram_max_ngram_size"],), np.int64) * 2 + 1
    return np.stack([of(l) for l in A["engram_layer_ids"]])


def hash_ids(ids, token_map):
    """[positions, lookup layers, columns]"""
    seq, pad, mult = token_map[ids], token_map[A["engram_pad_id"]], multipliers()
    out = np.zeros((len(ids), len(PRIMES), (A["engram_max_ngram_size"] - 1) * A["engram_n_heads"]), np.int64)
    for i, primes in enumerate(PRIMES):
        flat = [p for per in primes for p in per]
        offsets = np.cumsum([0] + flat[:-1])
        for t in range(len(ids)):
            back = [int(seq[t - s]) if t >= s else int(pad) for s in range(A["engram_max_ngram_size"])]
            rolling, col = back[0] * int(mult[i, 0]), 0
            for n in range(1, A["engram_max_ngram_size"]):
                rolling ^= back[n] * int(mult[i, n])
                for p in primes[n - 1]:
                    out[t, i, col] = rolling % p + offsets[col]
                    col += 1
    return out


# ---------------------------------------------------------------- the pass
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def angles(theta, original):
    """One row of angles a position; with `original` positions of training YaRN stretches the slow ones."""
    dim = A["rope_head_dim"]
    f = 1.0 / theta ** (np.arange(0, dim, 2) / dim)
    if original > 0:
        at = lambda turns: dim * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(theta))
        low, high = max(math.floor(at(A["beta_fast"])), 0), min(math.ceil(at(A["beta_slow"])), dim - 1)
        smooth = 1 - np.clip((np.arange(dim // 2) - low) / max(high - low, 1e-3), 0, 1)
        f = f / A["rope_factor"] * (1 - smooth) + f * smooth
    return np.outer(np.arange(T), f)


def rotate(x, angle, back=False):
    """The last `rope_head_dim` values of `x` turned, neighbours as a pair; `angle` broadcasts to the pairs."""
    rd, out = A["rope_head_dim"], x.copy()
    tail = x[..., -rd:].reshape(*x.shape[:-1], rd // 2, 2)
    c, s = np.cos(angle), np.sin(angle) * (-1 if back else 1)
    out[..., -rd:] = np.stack([tail[..., 0] * c - tail[..., 1] * s, tail[..., 0] * s + tail[..., 1] * c], -1).reshape(*x.shape[:-1], rd)
    return out


def rms(x, w):
    return w * x / np.sqrt(np.mean(x * x, -1, keepdims=True) + A["norm_eps"])


def mixes(h, fn, scale, base):
    """The weights of the copies for the next sublayer, those of the output, and the mixing."""
    hc, eps = A["hc_mult"], A["hc_eps"]
    x = h.reshape(len(h), -1)
    m = x @ fn.T / np.sqrt(np.mean(x * x, -1, keepdims=True) + A["norm_eps"])
    pre = sigmoid(m[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * sigmoid(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = (m[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(-1, hc, hc)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + eps
    c = c / (c.sum(-2, keepdims=True) + eps)
    for _ in range(A["hc_sinkhorn_iters"] - 1):
        c = c / (c.sum(-1, keepdims=True) + eps)
        c = c / (c.sum(-2, keepdims=True) + eps)
    return pre, post, c


def spread(x, residual, post, comb):
    return post[:, :, None] * x[:, None, :] + np.einsum("tjk,tjd->tkd", comb, residual)


class Pass:
    def __init__(self, w, level):
        self.w = w
        self.stores = level != "exact"
        self.inputs = fp8 if level == "released" else (lambda x: x)
        self.notes = {}
        self.gap = np.inf
        self.kv = self.keys = self.choice = self.candidates = None

    def product(self, x, name):
        return self.inputs(x) @ self.w[name].T

    def index(self, l, x, qr, latent, turn):
        """The positions of the store that every query sees, -1 for none: [T, index_topk]"""
        a, w, p, ratio = A, self.w, f"layers.{l}.attn.indexer.", A["compress_ratios"][l]
        round_ = fp4_index if self.stores else (lambda v: v)
        n, seen = T // ratio, (np.arange(T) + 1) // ratio
        if latent is not None:
            k = rms(latent @ w[p + "wk.weight"].T, w[p + "k_norm.weight"])
            self.keys = round_(rotate(k, turn[: n * ratio: ratio]))
        q = self.product(qr, p + "wq_b.weight").reshape(T, a["index_n_heads"], a["index_head_dim"])
        q = round_(rotate(q, turn[:, None, :]))
        by_head = (x @ w[p + "weights_proj.weight"].T) * (a["index_head_dim"] * a["index_n_heads"]) ** -0.5
        score = np.einsum("thj,th->tj", np.maximum(np.einsum("thd,jd->thj", q, self.keys), 0), by_head)
        score = np.where(np.arange(n)[None] < seen[:, None], score, -np.inf)
        if l == a["candidate_source_layer"]:
            size = a["candidate_block_size"]
            blocks = np.pad(score, ((0, 0), (0, -n % size)), constant_values=-np.inf).reshape(T, -1, size).max(-1)
            newest = (seen - 1) // size
            blocks[np.arange(blocks.shape[1])[None] == newest[:, None]] = np.inf
            keep = np.zeros_like(blocks, bool)
            for t in range(T):
                best = np.argsort(-blocks[t], kind="stable")[: a["candidate_topk_blocks"]]
                keep[t, best] = blocks[t, best] > -np.inf
            self.candidates = np.repeat(keep, size, axis=1)[:, :n]
        elif 0 <= a["candidate_source_layer"] < l:
            score = np.where(self.candidates, score, -np.inf)
        top = min(a["index_topk"], n)
        out = np.full((T, a["index_topk"]), -1)
        for t in range(T):
            order = np.argsort(-score[t], kind="stable")
            picked = np.sort([j for j in order[:top] if j < seen[t]])
            out[t, : len(picked)] = picked
            # A choice that hangs on the last bits is no test.
            if top < n and score[t, order[top]] > -np.inf:
                self.gap = min(self.gap, score[t, order[top - 1]] - score[t, order[top]])
        return out

    def attention(self, l, x):
        a, w, p, ratio = A, self.w, f"layers.{l}.attn.", A["compress_ratios"][l]
        turn = angles(a["compress_rope_theta"], a["original_seq_len"]) if ratio else angles(a["rope_theta"], 0)
        heads, hd = a["n_heads"], a["head_dim"]
        qr = rms(self.product(x, p + "wq_a.weight"), w[p + "q_norm.weight"])
        q = rotate(self.product(qr, p + "wq_b.weight").reshape(T, heads, hd), turn[:, None, :])
        window = rotate(rms(self.product(x, p + "wkv.weight"), w[p + "kv_norm.weight"]), turn)
        window = fp8(window) if self.stores else window
        if ratio:
            latent, n = None, T // ratio
            if l in a["kv_source_layers"]:
                c = p + "compressor."
                v = x @ w[c + "wkv.weight"].T
                if ratio > 1:
                    g = (x @ w[c + "wgate.weight"].T)[: n * ratio].reshape(n, ratio, hd)
                    g = np.exp(g - g.max(1, keepdims=True))
                    v = (v[: n * ratio].reshape(n, ratio, hd) * g / g.sum(1, keepdims=True)).sum(1)
                latent = rms(v, w[c + "norm.weight"])
            if l in a["index_source_layers"]:
                self.choice = self.index(l, x, qr, latent, turn)
                self.notes[f"layers.{l}.choice"] = self.choice.copy()
            if latent is not None:
                # A latent stands at the first position of its group.
                self.kv = rotate(latent, turn[: n * ratio: ratio])
                self.kv = fp4_store(self.kv) if self.stores else self.kv
        o = np.zeros((T, heads, hd))
        for t in range(T):
            sees = window[max(0, t - a["window_size"] + 1): t + 1]
            if ratio:
                sees = np.concatenate([sees, self.kv[self.choice[t][self.choice[t] >= 0]]])
            s = q[t] @ sees.T * hd ** -0.5
            sink = w[p + "attn_sink"][:, None]
            top = np.maximum(s.max(1, keepdims=True), sink)
            e = np.exp(s - top)
            o[t] = e @ sees / (e.sum(1, keepdims=True) + np.exp(sink - top))
        o = self.inputs(rotate(o, turn[:, None, :], back=True).reshape(T, a["o_groups"], -1))
        o = np.einsum("tgd,grd->tgr", o, w[p + "wo_a.weight"].reshape(a["o_groups"], a["o_lora_rank"], -1))
        return self.product(o.reshape(T, -1), p + "wo_b.weight")

    def expert(self, x, p, weight=None):
        g = np.minimum(self.product(x, p + "w1.weight"), A["swiglu_limit"])
        u = np.clip(self.product(x, p + "w3.weight"), -A["swiglu_limit"], A["swiglu_limit"])
        h = g * sigmoid(g) * u
        return self.product(h if weight is None else h * weight, p + "w2.weight")

    def experts(self, l, x):
        w, p = self.w, f"layers.{l}.ffn."
        z = x @ w[p + "gate.weight"].T
        score = np.sqrt(np.where(z > 20, z, np.log1p(np.exp(np.minimum(z, 20)))))
        y = self.expert(x, p + "shared_experts.")
        for t in range(T):
            order = np.argsort(-(score[t] + w[p + "gate.bias"]), kind="stable")[: A["n_activated_experts"]]
            share = score[t, order] / (score[t, order].sum() + 1e-20) * A["route_scale"]
            for e, s in zip(order, share):
                y[t] += self.expert(x[t: t + 1], f"{p}experts.{e}.", s)[0]
        return y

    def lookup(self, l, h, ids):
        w, p, d, hc = self.w, f"layers.{l}.engram.", A["dim"], A["hc_mult"]
        kv = self.product(w[p + "embed.weight"][ids].reshape(T, -1), p + "wkv.weight")
        key, value = kv[:, : hc * d].reshape(T, hc, d), kv[:, hc * d:]
        size = lambda v: np.sqrt(np.mean(v * v, -1) + A["norm_eps"])
        dot = (h * w[p + "q_weight"] * w[p + "k_weight"] * key).sum(-1) / size(h) / size(key) * d ** -0.5
        gate = sigmoid(np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot))
        return h + gate[:, :, None] * value[:, None, :]

    def start(self, ids):
        """The stream before the first layer, and the weights that merge its copies there: the first one."""
        weigh = np.zeros((T, A["hc_mult"]))
        weigh[:, 0] = 1
        return np.repeat(self.w["embed.weight"][ids][:, None, :], A["hc_mult"], axis=1), weigh

    def merge(self, h, weigh, norm):
        return rms(np.einsum("tk,tkd->td", weigh, h), self.w[norm])

    def layer(self, l, h, weigh, hashes):
        w, p = self.w, f"layers.{l}."
        if l in A["engram_layer_ids"]:
            h = self.lookup(l, h, hashes[:, A["engram_layer_ids"].index(l)])
            self.notes[p + "after_lookup"] = h
        pre, post, comb = mixes(h, w[p + "hc_attn_fn"], w[p + "hc_attn_scale"], w[p + "hc_attn_base"])
        x = self.attention(l, self.merge(h, weigh, p + "attn_norm.weight"))
        self.notes[p + "attention"] = x
        h = spread(x, h, post, comb)
        after, post, comb = mixes(h, w[p + "hc_ffn_fn"], w[p + "hc_ffn_scale"], w[p + "hc_ffn_base"])
        x = self.experts(l, self.merge(h, pre, p + "ffn_norm.weight"))
        self.notes[p + "experts"] = x
        h = spread(x, h, post, comb)
        self.notes[p + "out"] = h
        return h, after

    def run(self, ids, hashes):
        h, weigh = self.start(ids)
        for l in range(A["n_layers"]):
            h, weigh = self.layer(l, h, weigh, hashes)
        return self.merge(h, weigh, "norm.weight") @ self.w["head.weight"].T


# ---------------------------------------------------------------- the files
def save(path, tensors):
    header, blobs, at = {}, [], 0
    for name, v in tensors.items():
        kind = "I64" if np.asarray(v).dtype.kind == "i" else "F32"
        b = np.ascontiguousarray(v, "<i8" if kind == "I64" else "<f4").tobytes()
        header[name] = {"dtype": kind, "shape": list(np.shape(v)), "data_offsets": [at, at + len(b)]}
        blobs.append(b)
        at += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def main(out):
    os.makedirs(out, exist_ok=True)
    for seed in range(20261222, 20261322):
        rng = np.random.default_rng(seed)
        w = weights(rng)
        ids = rng.integers(3, A["vocab_size"], T)
        ids[20:26] = ids[4:10]   # n-grams that come again
        token_map = np.concatenate([np.arange(3), rng.integers(3, A["engram_compressed_vocab_size"], A["vocab_size"] - 3)])
        hashes = hash_ids(ids, token_map)
        runs = {level: Pass(w, level) for level in ("exact", "stores", "released")}
        logits = {level: run.run(ids, hashes) for level, run in runs.items()}
        if min(run.gap for run in runs.values()) > 1e-4:
            break
    else:
        sys.exit("no seed whose choices are clear")
    config = dict(A, model_type="deepseek_v41_text", engram_primes=PRIMES, seed=seed)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    save(os.path.join(out, "model.safetensors"), w)
    expected = {"input_ids": ids, "token_map": token_map, "hash_ids": hashes, "hash_multipliers": multipliers()}
    expected.update({f"logits.{level}": v for level, v in logits.items()})
    for level in ("exact", "stores"):
        expected.update({f"{level}.{k}": v for k, v in runs[level].notes.items()})
    save(os.path.join(out, "expected.safetensors"), expected)
    top = np.abs(logits["exact"]).max()
    apart = lambda a, b: np.abs(logits[a] - logits[b]).max() / top
    same = lambda a, b: int((logits[a].argmax(1) == logits[b].argmax(1)).sum())
    print(f"seed {seed}: {T} tokens, {len(w)} tensors, largest logit {top:.3f}, the closest choice {min(r.gap for r in runs.values()):.1e} apart")
    print(f"  rounding the stores moves the logits by {apart('stores', 'exact'):.1e} of the largest, {same('stores', 'exact')} of {T} first choices the same")
    print(f"  rounding the inputs too: {apart('released', 'exact'):.1e}, {same('released', 'exact')} of {T}")


if __name__ == "__main__":
    main(sys.argv[1])
