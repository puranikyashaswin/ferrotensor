#!/usr/bin/env python3
"""A float64 NumPy reference for one DeepSeek-V4 MoE layer at reduced size, written as a fixture
for ferrotensor-backend/tests/gpu_deepseek_moe.rs.

The arithmetic follows the reference inference code (inference/model.py: Gate, Expert, MoE):
- scores = sqrt(softplus(x @ router^T)) (PyTorch's softplus: x itself above 20);
- the top_k experts by scores + bias (the bias picks, it does not weigh; ties to the lower index);
- weights = picked scores / (their sum + 1e-20) * route_scale;
- each expert: gate = w1 x, up = w3 x; up clamped to [-limit, limit], gate to at most limit;
  h = silu(gate) * up; the routed experts add weight * (w2 h), the shared expert adds w2 h.
Routed experts are MXFP4 (E2M1 codes, the even column in the low nibble, one E8M0 scale per 32
inputs), the shared expert FP8 E4M3 with one E8M0 scale per 32 x 32 tile, as published.

`y` is exact float64 arithmetic on the decoded weights. `y_fp8act` adds the reference's rounding of
every activation to FP8 E4M3 (one power-of-two scale per 32 values, 2^ceil(log2(amax / 448)))
before each FP8 or FP4 product, for comparison only.

All tensors are stored as F32 (byte codes as their values), in a safetensors file the test's
reader understands: python3 -I deepseek_moe_reference.py OUT_DIR_OR_FILE
"""
import json, os, struct, sys
import numpy as np

H, I, E, K, T = 64, 32, 16, 6, 5
ROUTE_SCALE, LIMIT = 1.5, 10.0
rng = np.random.default_rng(20261221)

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def e4m3(b):
    b = np.asarray(b, np.int64)
    s = np.where(b & 0x80, -1.0, 1.0); e = (b >> 3) & 15; m = (b & 7).astype(np.float64)
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7))
    return s * v


def e8m0(e):
    return 2.0 ** (np.asarray(e, np.float64) - 127)


def mxfp4(codes, scales, rows, cols):
    c = codes.reshape(rows, cols // 2)
    nib = np.stack([c & 15, c >> 4], axis=-1).reshape(rows, cols)
    return E2M1[nib] * np.repeat(e8m0(scales.reshape(rows, cols // 32)), 32, axis=1)


def fp8_blocks(vals, scales, rows, cols, block=32):
    sc = e8m0(scales.reshape(-(-rows // block), -(-cols // block)))
    sc = np.repeat(np.repeat(sc, block, axis=0), block, axis=1)[:rows, :cols]
    return e4m3(vals.reshape(rows, cols)) * sc


POS = np.sort(e4m3(np.arange(0x7F)))   # the 127 finite non-negative E4M3 values, codes 0 .. 0x7E


def round_e4m3(v):
    """Round to the nearest E4M3 value, ties to the even code."""
    a = np.abs(v); j = np.clip(np.searchsorted(POS, a), 1, len(POS) - 1)
    lo, hi = POS[j - 1], POS[j]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & (j % 2 == 0))
    return np.sign(v) * np.where(pick_hi, hi, lo)


def act_quant(x, block=32):
    xb = x.reshape(-1, block)
    amax = np.abs(xb).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, 2.0 ** np.ceil(np.log2(np.maximum(amax, 1e-300) / 448.0)), 1.0)
    return (round_e4m3(xb / scale) * scale).reshape(x.shape)


def swiglu(g, u):
    u = np.clip(u, -LIMIT, LIMIT); g = np.minimum(g, LIMIT)
    return g / (1 + np.exp(-g)) * u


def softplus(z):
    return np.where(z > 20, z, np.log1p(np.exp(np.minimum(z, 20))))


# ---------------------------------------------------------------- weights as published
def rand_mxfp4(rows, cols):
    codes = rng.integers(0, 256, rows * cols // 2, dtype=np.uint8)
    scales = rng.integers(127 - 8, 127 - 1, rows * cols // 32, dtype=np.uint8)
    return codes, scales


def rand_fp8(rows, cols):
    vals = rng.integers(0, 256, rows * cols, dtype=np.uint8)
    vals[(vals & 0x7F) == 0x7F] = 0x38                       # no NaN codes
    scales = rng.integers(127 - 12, 127 - 5, (-(-rows // 32)) * (-(-cols // 32)), dtype=np.uint8)
    return vals, scales


routed = [(rand_mxfp4(I, H), rand_mxfp4(I, H), rand_mxfp4(H, I)) for _ in range(E)]
shared = (rand_fp8(I, H), rand_fp8(I, H), rand_fp8(H, I))
router_w = rng.normal(0, 0.3, (E, H)).astype(np.float32)
router_b = rng.normal(0, 0.2, E).astype(np.float32)
x = rng.uniform(-2, 2, (T, H)).astype(np.float32)

W = [(mxfp4(*a, I, H), mxfp4(*b, I, H), mxfp4(*c, H, I)) for a, b, c in routed]
SW = (fp8_blocks(*shared[0], I, H), fp8_blocks(*shared[1], I, H), fp8_blocks(*shared[2], H, I))


def layer(xv, quant):
    q = act_quant if quant else (lambda v: v)
    logits = router_w.astype(np.float64) @ xv.astype(np.float64)
    s = np.sqrt(softplus(logits)); keys = s + router_b.astype(np.float64)
    idx = np.argsort(-keys, kind="stable")[:K]
    w = s[idx] / (s[idx].sum() + 1e-20) * ROUTE_SCALE
    xin = q(xv.astype(np.float64)); y = np.zeros(H)
    for j, e in enumerate(idx):
        w1, w3, w2 = W[e]
        h = swiglu(w1 @ xin, w3 @ xin) * w[j]
        y += w2 @ q(h)
    s1, s3, s2 = SW
    y += s2 @ q(swiglu(s1 @ xin, s3 @ xin))
    return idx, w, y


rows = [layer(x[t], False) for t in range(T)]
rows_q = [layer(x[t], True) for t in range(T)]
clamped = sum(int((np.abs(W[e][1] @ x[t]) > LIMIT).sum() + ((W[e][0] @ x[t]) > LIMIT).sum())
              for t in range(T) for e in rows[t][0])

f = lambda a: np.asarray(a, np.float32)
tensors = {
    "config": f([H, I, E, K, ROUTE_SCALE, LIMIT, T]),
    "x": f(x), "router_w": f(router_w), "router_bias": f(router_b),
    "w1_codes": f([r[0][0] for r in routed]), "w1_scales": f([r[0][1] for r in routed]),
    "w3_codes": f([r[1][0] for r in routed]), "w3_scales": f([r[1][1] for r in routed]),
    "w2_codes": f([r[2][0] for r in routed]), "w2_scales": f([r[2][1] for r in routed]),
    "sw1": f(shared[0][0]), "sw1_scales": f(shared[0][1]), "sw3": f(shared[1][0]), "sw3_scales": f(shared[1][1]),
    "sw2": f(shared[2][0]), "sw2_scales": f(shared[2][1]),
    "experts": f([r[0] for r in rows]), "weights": f([r[1] for r in rows]),
    "y": f([r[2] for r in rows]), "y_fp8act": f([r[2] for r in rows_q]),
}
header, blobs, off = {}, [], 0
for name, a in tensors.items():
    b = np.ascontiguousarray(a, "<f4").tobytes()
    header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
    blobs.append(b); off += len(b)
h = json.dumps(header, separators=(",", ":")).encode()
h += b" " * (-len(h) % 8)
out = sys.argv[1]
if not out.endswith(".safetensors"):
    os.makedirs(out, exist_ok=True)
    out = os.path.join(out, "deepseek_moe.safetensors")
with open(out, "wb") as fh:
    fh.write(struct.pack("<Q", len(h))); fh.write(h); fh.write(b"".join(blobs))
gap = max(float(np.abs(rows[t][2] - rows_q[t][2]).max()) for t in range(T))
print(f"wrote {out}: {T} tokens, {clamped} clamped gate or up values, "
      f"largest |y| {max(float(np.abs(r[2]).max()) for r in rows):.3f}, FP8-activation gap {gap:.3e}")
