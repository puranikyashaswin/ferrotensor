#!/usr/bin/env python3
"""Generate the gradient-parity fixtures for Ferrotensor's LoRA training path.

Builds the tiny Llama-style decoder of `ferrotensor-graph/tests/common`
(grouped-query attention, rotate-half RoPE, RMSNorm, SwiGLU MLP, untied LM
head) in plain PyTorch, adds a LoRA adapter to every linear layer exactly as
`Linear::project_2d` does (`y = x W + (x A B) * alpha / rank`), and records
the loss and the autograd gradient of every trainable tensor for a few
batches. `ferrotensor-trainer/tests/gradient_parity.rs` runs the same
batches on the GPU and compares.

The base weights are the ones `tiny_llama_weights()` produces in Rust (the
same xorshift generator, reproduced bit for bit below), so
`ferrotensor-graph/tests/model_correctness.rs` can also check the logits
written here against its independent CPU reference.

No PEFT: the LoRA math is written out so the fixture has no hidden
behaviour. Without `--amp` everything runs on the CPU in float32.

Usage (from the repository root, with torch, safetensors and numpy):

    python scripts/gen_gradient_fixtures.py          # the float32 fixtures
    python scripts/gen_gradient_fixtures.py --amp    # the float16 (AMP) fixtures

Output: ferrotensor-graph/tests/fixtures/gradient_parity/
    config.json            model config (as the Rust fixture writes it)
    model.safetensors      base weights, Hugging Face layout ([out, in])
    adapters.safetensors   LoRA factors in Ferrotensor layout:
                           `<prefix>.lora_a` [in, rank], `<prefix>.lora_b` [rank, out]
    expected.safetensors   `logits.<case>` [batch, seq, vocab] and
                           `grad.<case>.<name>` in Ferrotensor layout
                           (linear weights [in, out], LoRA as above)
    cases.json             input ids, targets, loss masks and expected loss

`--amp` writes the 16-bit reference beside those files and leaves them as they
are. It needs a GPU that torch can use. It runs the same batches, and one of
four sequences (`batch4`), as a PyTorch AMP training step does: float32 master
weights, forward and loss under `torch.autocast(dtype=torch.float16)`, the
loss scaled by `torch.amp.GradScaler` and the gradients unscaled again. It
asserts that gradients computed without a scaler are within two float16 steps
of them. It also runs one batch whose float16 activations overflow, and
asserts that its gradients are not finite and that GradScaler skips the step
and halves the scale.
    expected_amp.safetensors  `logits.<case>` and `grad.<case>.<name>` as above,
                              float32 (the logits are exact float16 values);
                              for `batch4`, which has no float32 fixture above,
                              also `f32.logits.batch4` and
                              `f32.grad.batch4.<name>`
    cases_amp.json            torch version, device, scaler settings, the dtype
                              of every layer's output and of every op, per case
                              the loss, the loss scale and the largest
                              differences from float32 for every tensor, and
                              the overflow batch
`ferrotensor-graph/tests/amp_gradient_fixtures.rs` checks these two files.
"""

import argparse
import contextlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

# Must match ferrotensor-graph/tests/common/mod.rs.
VOCAB = 32
HIDDEN = 32
HEADS = 4
KV_HEADS = 2
HEAD_DIM = HIDDEN // HEADS
LAYERS = 2
FFN = 64
EPS = 1e-6
THETA = 500.0

# Must match `lora_everywhere()` in the same file.
RANK = 4
ALPHA = 8.0
SCALE = ALPHA / RANK

OUT = Path(__file__).resolve().parent.parent / "ferrotensor-graph/tests/fixtures/gradient_parity"

MASK64 = (1 << 64) - 1

LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def pseudo_random(n, seed, scale):
    """`pseudo_random` of ferrotensor-graph/tests/common/mod.rs, bit for bit."""
    s = ((seed * 0x9E3779B97F4A7C15) & MASK64) | 1
    units = np.empty(n, dtype=np.float32)
    for i in range(n):
        s ^= s >> 12
        s ^= (s << 25) & MASK64
        s ^= s >> 27
        units[i] = np.float32(((s * 0x2545F4914F6CDD1D) & MASK64) >> 40)
    units = units / np.float32(1 << 24)
    return (units * np.float32(2.0) - np.float32(1.0)) * np.float32(scale)


def tiny_llama_weights():
    """`tiny_llama_weights()` of the Rust fixture: name -> float32 array."""
    weights = {}
    seed = 1

    def add(name, shape, scale, offset):
        nonlocal seed
        seed += 1
        values = pseudo_random(int(np.prod(shape)), seed, scale) + np.float32(offset)
        weights[name] = values.astype(np.float32).reshape(shape)

    add("model.embed_tokens.weight", [VOCAB, HIDDEN], 0.5, 0.0)
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    for l in range(LAYERS):
        p = f"model.layers.{l}"
        add(f"{p}.self_attn.q_proj.weight", [q, HIDDEN], 0.2, 0.0)
        add(f"{p}.self_attn.k_proj.weight", [kv, HIDDEN], 0.2, 0.0)
        add(f"{p}.self_attn.v_proj.weight", [kv, HIDDEN], 0.2, 0.0)
        add(f"{p}.self_attn.o_proj.weight", [HIDDEN, q], 0.2, 0.0)
        add(f"{p}.mlp.gate_proj.weight", [FFN, HIDDEN], 0.2, 0.0)
        add(f"{p}.mlp.up_proj.weight", [FFN, HIDDEN], 0.2, 0.0)
        add(f"{p}.mlp.down_proj.weight", [HIDDEN, FFN], 0.2, 0.0)
        add(f"{p}.input_layernorm.weight", [HIDDEN], 0.25, 1.0)
        add(f"{p}.post_attention_layernorm.weight", [HIDDEN], 0.25, 1.0)
    add("model.norm.weight", [HIDDEN], 0.25, 1.0)
    add("lm_head.weight", [VOCAB, HIDDEN], 0.2, 0.0)
    return weights


def adapter_prefixes():
    return [f"model.layers.{l}.{m}" for l in range(LAYERS) for m in LINEARS] + ["lm_head"]


def make_adapters(weights):
    """Non-zero LoRA factors (a zero B would make every gradient of A zero)."""
    adapters = {}
    seed = 1000
    for prefix in adapter_prefixes():
        out_dim, in_dim = weights[f"{prefix}.weight"].shape
        seed += 2
        a = pseudo_random(in_dim * RANK, seed, 0.3).reshape(in_dim, RANK)
        b = pseudo_random(RANK * out_dim, seed + 1, 0.3).reshape(RANK, out_dim)
        adapters[f"{prefix}.lora_a"] = a
        adapters[f"{prefix}.lora_b"] = b
    return adapters


# ---------------------------------------------------------------------------
# The model, written from the Rust code it mirrors
# ---------------------------------------------------------------------------

def rms_norm(x, g):
    # RMSNorm::forward -> Tensor::rms_norm: x / sqrt(mean(x^2) + eps) * g
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * g


def linear(p, prefix, x):
    # Linear::project_2d: x @ W (W stored [in, out]) + (x @ A @ B) * alpha / rank
    out = x @ p[f"{prefix}.weight"].T
    return out + (x @ p[f"{prefix}.lora_a"] @ p[f"{prefix}.lora_b"]) * SCALE


def rope(x, heads):
    # apply_rope_theta_in_place: within each head, (x[i], x[i + d/2]) is
    # rotated by pos * theta^(-2i/d); token t of every row sits at position t.
    b, s, _ = x.shape
    x = x.view(b, s, heads, HEAD_DIM)
    half = HEAD_DIM // 2
    i = torch.arange(half, dtype=torch.float32)
    freq = torch.tensor(THETA, dtype=torch.float32).pow(-2.0 * i / HEAD_DIM)
    angle = torch.arange(s, dtype=torch.float32)[:, None] * freq[None, :]
    cos, sin = angle.cos()[None, :, None, :], angle.sin()[None, :, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).view(b, s, heads * HEAD_DIM)


def attention(q, k, v):
    # Tensor::flash_attention with causal = true, no mask, no dropout;
    # query head h reads key/value head h / (HEADS / KV_HEADS).
    b, s, _ = q.shape
    q = q.view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
    k = k.view(b, s, KV_HEADS, HEAD_DIM).transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
    v = v.view(b, s, KV_HEADS, HEAD_DIM).transpose(1, 2).repeat_interleave(HEADS // KV_HEADS, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(HEAD_DIM)
    causal = torch.ones(s, s, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    out = scores.softmax(-1) @ v
    return out.transpose(1, 2).reshape(b, s, HEADS * HEAD_DIM)


def forward(p, ids):
    # Lfm2Model::forward / forward_batch for an all-attention (Llama) model.
    x = p["model.embed_tokens.weight"][ids]
    for l in range(LAYERS):
        pre = f"model.layers.{l}"
        h = rms_norm(x, p[f"{pre}.input_layernorm.weight"])
        q = rope(linear(p, f"{pre}.self_attn.q_proj", h), HEADS)
        k = rope(linear(p, f"{pre}.self_attn.k_proj", h), KV_HEADS)
        v = linear(p, f"{pre}.self_attn.v_proj", h)
        x = x + linear(p, f"{pre}.self_attn.o_proj", attention(q, k, v))
        h = rms_norm(x, p[f"{pre}.post_attention_layernorm.weight"])
        gate = linear(p, f"{pre}.mlp.gate_proj", h)
        up = linear(p, f"{pre}.mlp.up_proj", h)
        x = x + linear(p, f"{pre}.mlp.down_proj", torch.nn.functional.silu(gate) * up)
    return linear(p, "lm_head", rms_norm(x, p["model.norm.weight"]))


def loss_fn(logits, targets, masks):
    # masked_cross_entropy (one row) and masked_cross_entropy_batch: each
    # sequence is averaged over its supervised positions, and the batch loss
    # is the sum of those means.
    per_pos = torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), targets.reshape(-1), reduction="none"
    ).view(targets.shape)
    m = masks.to(torch.float32)
    return ((per_pos * m).sum(-1) / m.sum(-1)).sum()


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

ROW0 = [3, 17, 5, 29, 0, 11, 23, 8]  # IDS of model_correctness.rs
ROW1 = [30, 2, 19, 7, 7, 26, 1, 14]  # its second batch row
TARGET0 = [17, 5, 29, 0, 11, 23, 8, 12]
TARGET1 = [2, 19, 7, 7, 26, 1, 14, 31]
FULL = [1] * 8
MASK0 = [0, 0, 1, 1, 1, 0, 1, 1]  # 5 supervised positions
MASK1 = [0, 1, 1, 1, 1, 1, 1, 0]  # 6, so the per-sequence means differ in weight

CASES = {
    # One sequence through Lfm2Model::forward + masked_cross_entropy.
    "single": dict(rows=[ROW0], targets=[TARGET0], masks=[FULL], trainable_base=False),
    # Two sequences through forward_batch + masked_cross_entropy_batch.
    "batch": dict(rows=[ROW0, ROW1], targets=[TARGET0, TARGET1], masks=[FULL, FULL],
                  trainable_base=False),
    # The same, with ignored positions.
    "masked": dict(rows=[ROW0, ROW1], targets=[TARGET0, TARGET1], masks=[MASK0, MASK1],
                   trainable_base=False),
    # The masked batch with trainable base weights: gradients of every
    # weight except the embedding (its lookup runs on the host and is not
    # differentiable in Ferrotensor).
    "full": dict(rows=[ROW0, ROW1], targets=[TARGET0, TARGET1], masks=[MASK0, MASK1],
                 trainable_base=True),
}


def params(weights, adapters, spec):
    """The float32 tensors of one case, and the names of the trainable ones."""
    p = {n: torch.tensor(v) for n, v in {**weights, **adapters}.items()}
    for name, factor in spec.get("scaled_weights", {}).items():
        p[name] = p[name] * factor
    trainable = [n for n in p if n.endswith(".lora_a") or n.endswith(".lora_b")]
    if spec["trainable_base"]:
        trainable += [n for n in weights if n != "model.embed_tokens.weight"]
    for n in trainable:
        p[n].requires_grad_(True)
    return p, trainable


def run(p, spec):
    """Logits and loss of one case."""
    ids = torch.tensor(spec["rows"], dtype=torch.long)
    targets = torch.tensor(spec["targets"], dtype=torch.long)
    masks = torch.tensor(spec["masks"], dtype=torch.long)
    logits = forward(p, ids)
    return logits, loss_fn(logits, targets, masks)


def ferrotensor_layout(name, grad):
    """Linear weights are [out, in] in PyTorch and [in, out] in Ferrotensor."""
    if name.endswith(".weight") and grad.dim() == 2:
        return grad.T.contiguous()
    return grad.contiguous()


def main():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    weights = tiny_llama_weights()
    adapters = make_adapters(weights)

    expected = {}
    cases_json = {}
    for case, spec in CASES.items():
        p, trainable = params(weights, adapters, spec)
        logits, loss = run(p, spec)
        loss.backward()

        expected[f"logits.{case}"] = logits.detach().contiguous()
        for n in sorted(trainable):
            g = p[n].grad
            assert g is not None and g.abs().max() > 0, f"{case}: zero gradient for {n}"
            expected[f"grad.{case}.{n}"] = ferrotensor_layout(n, g)
        cases_json[case] = dict(spec, loss=loss.item())
        print(f"{case:7s} loss {loss.item():.6f}  logits |max| {logits.abs().max().item():.3f}  "
              f"{len(trainable)} gradients, smallest |max| "
              f"{min(p[n].grad.abs().max().item() for n in trainable):.2e}")

    # Ferrotensor runs the base model without adapters too: base logits for
    # the first row, for the CPU-reference check in model_correctness.rs.
    with torch.no_grad():
        p = {n: torch.tensor(v) for n, v in weights.items()}
        p.update({n: torch.zeros_like(torch.tensor(v)) for n, v in adapters.items()})
        expected["logits.base"] = forward(p, torch.tensor([ROW0])).contiguous()

    OUT.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "num_hidden_layers": LAYERS,
        "vocab_size": VOCAB,
        "rms_norm_eps": EPS,
        "rope_theta": THETA,
        "tie_word_embeddings": False,
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file({n: torch.tensor(v) for n, v in weights.items()}, OUT / "model.safetensors")
    save_file({n: torch.tensor(v) for n, v in adapters.items()}, OUT / "adapters.safetensors")
    save_file(expected, OUT / "expected.safetensors")
    meta = {
        "generator": "scripts/gen_gradient_fixtures.py",
        "torch": torch.__version__,
        "lora_rank": RANK,
        "lora_alpha": ALPHA,
        "cases": cases_json,
    }
    (OUT / "cases.json").write_text(json.dumps(meta, indent=2) + "\n")
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"wrote {OUT} ({total / 1024:.0f} KiB)")


# ---------------------------------------------------------------------------
# --amp: the same batches as a PyTorch AMP training step computes them
# ---------------------------------------------------------------------------

# GradScaler's defaults: training starts at this loss scale and multiplies it by
# the backoff factor after a step with a gradient that is not finite.
INIT_SCALE = 65536.0
BACKOFF = 0.5
# Relative differences are taken where |f32| is above this, as `diff` in
# ferrotensor-trainer/tests/gradient_parity.rs takes them.
REL_FLOOR = 1e-3
# Without a scaler, small values of the float16 backward pass fall below float16's
# normal range and lose bits; a power-of-two scale changes nothing else. So the
# gradients without a scaler are near the unscaled ones, not equal to them: each
# tensor has to agree within this fraction of its largest gradient, two float16
# steps.
DIRECT_BOUND = 2.0 ** -9

ROW2 = [9, 4, 22, 13, 31, 6, 18, 27]
ROW3 = [24, 10, 0, 15, 3, 28, 12, 21]
TARGET2 = [4, 22, 13, 31, 6, 18, 27, 9]
TARGET3 = [10, 0, 15, 3, 28, 12, 21, 24]

AMP_CASES = {
    **CASES,
    "batch4": dict(rows=[ROW0, ROW1, ROW2, ROW3],
                   targets=[TARGET0, TARGET1, TARGET2, TARGET3],
                   masks=[FULL] * 4, trainable_base=False),
}

# The batch case with one frozen weight times 2^18. The weight still fits
# float16 (its values are below 0.2 * 2^18 = 52429) but sums of 32 such
# products do not, so layer 0's up projection returns inf. Token ids alone
# cannot do this with these weights: an RMSNorm or a softmax bounds what every
# matrix product reads.
OVERFLOW = dict(CASES["batch"], scaled_weights={"model.layers.0.mlp.up_proj.weight": 2.0 ** 18})


def dtype_name(t):
    return str(t.dtype).removeprefix("torch.")


@contextlib.contextmanager
def layer_hooks(p, seen):
    """Forward hooks for the model above: every layer appends
    `(name, dtype, all finite)` of what it returns to `seen`."""
    names = {id(t): n for n, t in p.items()}
    plain = dict(linear=linear, rms_norm=rms_norm, attention=attention)
    blocks = []

    def note(name, t):
        seen.append((name, dtype_name(t), bool(torch.isfinite(t).all())))
        return t

    def hooked_linear(p, prefix, x):
        return note(prefix, plain["linear"](p, prefix, x))

    def hooked_rms_norm(x, g):
        note(f"{names[id(g)]} input", x)
        return note(names[id(g)], plain["rms_norm"](x, g))

    def hooked_attention(q, k, v):
        block = f"model.layers.{len(blocks)}.self_attn"
        blocks.append(block)
        note(f"{block}.q after RoPE", q)
        note(f"{block}.k after RoPE", k)
        return note(f"{block}.attention", plain["attention"](q, k, v))

    globals().update(linear=hooked_linear, rms_norm=hooked_rms_norm, attention=hooked_attention)
    try:
        yield
    finally:
        globals().update(plain)


class OpDtypes(torch.overrides.TorchFunctionMode):
    """The dtypes of the floating tensors each torch function returned."""

    # These only move values around.
    SHAPE_OPS = {"__get__", "__getitem__", "view", "reshape", "transpose", "repeat_interleave"}

    def __init__(self):
        super().__init__()
        self.seen = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.__name__
        if name not in self.SHAPE_OPS and isinstance(out, torch.Tensor) and out.is_floating_point():
            self.seen.setdefault(name, set()).add(dtype_name(out))
        return out


def amp_run(p, spec, device):
    """Forward and loss under float16 autocast."""
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        return run(p, spec)


def amp_gradients(weights, adapters, spec, device):
    """One AMP training step up to the optimizer step: scale the loss, run the
    backward pass, unscale. A gradient that is not finite skips the step and
    lowers the scale, and the step runs again."""
    p, trainable = params(weights, adapters, spec)
    optimizer = torch.optim.SGD([p[n] for n in trainable], lr=0.1)
    scaler = torch.amp.GradScaler(device.type, init_scale=INIT_SCALE, backoff_factor=BACKOFF)
    for skipped in range(16):
        optimizer.zero_grad()
        logits, loss = amp_run(p, spec, device)
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if all(bool(torch.isfinite(p[n].grad).all()) for n in trainable):
            return logits.detach(), loss.item(), {n: p[n].grad for n in trainable}, scale, skipped
        scaler.step(optimizer)
        scaler.update()
        assert scaler.get_scale() == scale * BACKOFF
    raise AssertionError("the gradients are not finite at any loss scale tried")


def direct_gradients(weights, adapters, spec, device):
    """The same gradients without a scaler."""
    p, trainable = params(weights, adapters, spec)
    _, loss = amp_run(p, spec, device)
    loss.backward()
    return {n: p[n].grad for n in trainable}


def f32_reference(weights, adapters, spec):
    """Logits, loss and gradients of one case in float32 on the CPU."""
    p, trainable = params(weights, adapters, spec)
    logits, loss = run(p, spec)
    loss.backward()
    return logits.detach(), loss.item(), {n: p[n].grad for n in trainable}


def overflow_case(weights, adapters, device):
    """The batch whose float16 activations overflow: its gradients are not
    finite, and GradScaler skips the step and halves the scale."""
    _, f32_loss, f32_grads = f32_reference(weights, adapters, OVERFLOW)
    finite = all(bool(torch.isfinite(g).all()) for g in f32_grads.values())
    assert finite and math.isfinite(f32_loss), "the overflow batch is not finite in float32 either"
    with torch.device(device):
        p, trainable = params(weights, adapters, OVERFLOW)
        unstepped = {n: p[n].detach().clone() for n in trainable}
        optimizer = torch.optim.SGD([p[n] for n in trainable], lr=0.1)
        scaler = torch.amp.GradScaler(device.type, init_scale=INIT_SCALE, backoff_factor=BACKOFF)
        seen = []
        with layer_hooks(p, seen):
            _, loss = amp_run(p, OVERFLOW, device)
        before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        non_finite = sorted(n for n in trainable if not torch.isfinite(p[n].grad).all())
        assert non_finite, "the gradients of the overflow batch are finite"
        scaler.step(optimizer)
        scaler.update()
        after = scaler.get_scale()
        assert after == before * BACKOFF, f"loss scale {before} -> {after}"
        assert all(torch.equal(p[n], unstepped[n]) for n in trainable), "the step was not skipped"
    name, dtype = next((name, dtype) for name, dtype, finite in seen if not finite)
    assert dtype == "float16", f"{name} overflowed in {dtype}"
    print(f"overflow  first non-finite output {name} ({dtype}); "
          f"{len(non_finite)} of {len(trainable)} gradients not finite; "
          f"loss scale {before:g} -> {after:g}, step skipped")
    amp_loss = loss.item() if math.isfinite(loss.item()) else None
    return dict(OVERFLOW, loss=amp_loss, f32_loss=f32_loss, overflow_at=name,
                non_finite_gradients=non_finite, loss_scale_before=before,
                loss_scale_after=after)


def host(t):
    """A float32 numpy copy of a tensor."""
    return t.detach().to("cpu", torch.float32).contiguous().numpy()


def difference(amp, f32):
    """Largest absolute and relative difference of two float32 arrays."""
    a, e = amp.astype(np.float64), f32.astype(np.float64)
    d, size = np.abs(a - e), np.abs(e)
    rel = d[size > REL_FLOOR] / size[size > REL_FLOOR]
    return {"max_abs": float(d.max()), "max_rel": float(rel.max(initial=0.0)),
            "max_f32": float(size.max())}


def tensor_class(name):
    if name.endswith((".lora_a", ".lora_b")):
        return name.rsplit(".", 1)[1]
    return "norm weight" if "norm" in name else "linear weight"


def fnv1a64(data):
    """FNV-1a of the bytes, which the Rust test recomputes."""
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & MASK64
    return f"{h:016x}"


def main_amp():
    # cuBLAS is deterministic only with a fixed workspace.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    if accelerator is None:
        sys.exit("--amp needs a GPU that torch can use")
    device = torch.device(accelerator.type)
    backend = getattr(torch, device.type)
    device_name = backend.get_device_name() if hasattr(backend, "get_device_name") else device.type

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    weights = tiny_llama_weights()
    adapters = make_adapters(weights)

    # The committed float32 fixtures are the reference; they are not rewritten.
    committed = load_file(OUT / "expected.safetensors")
    committed_cases = json.loads((OUT / "cases.json").read_text())["cases"]

    tensors = {}
    cases_json = {}
    direct_abs, direct_rel = 0.0, 0.0
    for case, spec in AMP_CASES.items():
        f32_logits, f32_loss, f32_grads = f32_reference(weights, adapters, spec)
        f32 = {"logits": host(f32_logits),
               **{n: host(ferrotensor_layout(n, g)) for n, g in f32_grads.items()}}
        if case in CASES:
            committed_spec = {k: committed_cases[case][k] for k in spec}
            assert committed_spec == spec, f"{case}: not the committed batch"
            f32_loss = committed_cases[case]["loss"]
            for name, value in f32.items():
                key = f"logits.{case}" if name == "logits" else f"grad.{case}.{name}"
                stored = committed[key].numpy()
                close = np.allclose(value, stored, rtol=1e-5, atol=1e-5)
                assert close, f"{key}: not what is committed"
                f32[name] = stored
        else:
            for name, value in f32.items():
                key = f"f32.logits.{case}" if name == "logits" else f"f32.grad.{case}.{name}"
                tensors[key] = torch.from_numpy(value)

        with torch.device(device):
            logits, loss, grads, scale, skipped = amp_gradients(weights, adapters, spec, device)
            direct = direct_gradients(weights, adapters, spec, device)
        assert logits.dtype == torch.float16, f"{case}: the logits are {logits.dtype}"
        for n, g in grads.items():
            size = g.abs().max().item()
            assert size > 0, f"{case}: zero gradient for {n}"
            gap = (direct[n] - g).abs().max().item()
            assert gap <= DIRECT_BOUND * size, \
                f"{case}: {n}: gradients with and without the scaler differ by {gap:.3e}"
            direct_abs, direct_rel = max(direct_abs, gap), max(direct_rel, gap / size)

        amp = {"logits": host(logits),
               **{n: host(ferrotensor_layout(n, grads[n])) for n in sorted(grads)}}
        for name, value in amp.items():
            key = f"logits.{case}" if name == "logits" else f"grad.{case}.{name}"
            tensors[key] = torch.from_numpy(value)
        differences = {name: difference(value, f32[name]) for name, value in amp.items()}
        cases_json[case] = dict(spec, loss=loss, f32_loss=f32_loss,
                                loss_difference=abs(loss - f32_loss), loss_scale=scale,
                                skipped_steps=skipped, differences=differences)
        worst = max((n for n in differences if n != "logits"),
                    key=lambda n: differences[n]["max_abs"])
        print(f"{case:8s} loss {loss:.6f} (f32 {f32_loss:.6f})  "
              f"loss scale {scale:g} after {skipped} skipped  "
              f"logits max abs {differences['logits']['max_abs']:.2e}  "
              f"worst gradient {worst} max abs {differences[worst]['max_abs']:.2e}")

    # The dtype of every layer and op, recorded once on the batch case.
    spec = CASES["batch"]
    seen, ops = [], OpDtypes()
    with torch.device(device):
        p, _ = params(weights, adapters, spec)
        with layer_hooks(p, seen), ops:
            logits, _ = amp_run(p, spec, device)
    unchanged = np.array_equal(host(logits), tensors["logits.batch"].numpy())
    assert unchanged, "the hooks changed the result"

    overflow = overflow_case(weights, adapters, device)

    # The largest difference of each class of tensor over all cases.
    classes = {}
    for case, entry in cases_json.items():
        for name, d in entry["differences"].items():
            kind = "logits" if name == "logits" else tensor_class(name)
            worst = classes.setdefault(
                kind, {"max_abs": 0.0, "max_abs_at": "", "max_rel": 0.0, "max_rel_at": ""})
            for metric in ("max_abs", "max_rel"):
                if d[metric] >= worst[metric]:
                    worst[metric], worst[f"{metric}_at"] = d[metric], f"{case} {name}"
    gradients = {k: v for k, v in classes.items() if k != "logits"}
    largest = {m: max(v[m] for v in gradients.values()) for m in ("max_abs", "max_rel")}
    for kind, worst in classes.items():
        print(f"{kind:14s} max abs {worst['max_abs']:.3e} ({worst['max_abs_at']})  "
              f"max rel {worst['max_rel']:.3e} ({worst['max_rel_at']})")
    print(f"largest gradient difference from f32: abs {largest['max_abs']:.3e}, "
          f"rel {largest['max_rel']:.3e}; with and without the scaler: abs {direct_abs:.3e}, "
          f"of the tensor's largest {direct_rel:.3e}")

    path = OUT / "expected_amp.safetensors"
    save_file(tensors, path)
    meta = {
        "generator": "scripts/gen_gradient_fixtures.py --amp",
        "torch": torch.__version__,
        "device": device_name,
        "dtype": "float16",
        "master_weights": "float32",
        "lora_rank": RANK,
        "lora_alpha": ALPHA,
        "grad_scaler": {"init_scale": INIT_SCALE, "backoff_factor": BACKOFF},
        "with_and_without_scaler": {"bound_of_tensor_max": DIRECT_BOUND, "max_abs": direct_abs,
                                    "max_of_tensor_max": direct_rel},
        "rel_floor": REL_FLOOR,
        "largest_gradient_difference": largest,
        "differences_by_class": classes,
        "layer_dtypes": {name: dtype for name, dtype, _ in seen},
        "op_dtypes": {name: sorted(dtypes) for name, dtypes in sorted(ops.seen.items())},
        "expected_amp_fnv1a64": fnv1a64(path.read_bytes()),
        "cases": cases_json,
        "overflow": overflow,
    }
    (OUT / "cases_amp.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    total = sum(f.stat().st_size for f in (path, OUT / "cases_amp.json"))
    print(f"wrote {OUT} ({total / 1024:.0f} KiB of AMP files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the gradient-parity fixtures.")
    parser.add_argument("--amp", action="store_true",
                        help="write the float16 (PyTorch AMP) fixtures; needs a GPU")
    if parser.parse_args().amp:
        main_amp()
    else:
        main()
