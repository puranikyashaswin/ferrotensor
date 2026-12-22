"""The tiny Qwen4 checkpoint of gen_qwen4_fixture.py with a draft head, for the tests of --fast.

usage: python -I scripts/gen_qwen4_draft_fixture.py SRC_DIR OUT_DIR
SRC_DIR is an output directory of scripts/gen_qwen4_fixture.py. Needs numpy only.

OUT_DIR gets config.json, model.safetensors and tokenizer.json; pack them with
`ferrotensor pack --model OUT_DIR --out OUT_DIR/model.ft.gguf` and name OUT_DIR
in FERROTENSOR_QWEN4_DRAFT_FIXTURE. The head (mtp.*, one more full-attention
layer) has random weights. The fast mode reads the three matrices of an expert
as one record of 4-bit groups, which needs experts of 64 inner values, so the
experts of all layers are drawn again at that width.
"""
import json, os, shutil, struct, sys

import numpy as np

INNER = 64
MODEL = "model.language_model."

source, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)


def bf16(values):
    return (np.ascontiguousarray(values, "<f4").view("<u4") >> 16).astype("<u2").tobytes()


def drawn(shape, scale):
    return "BF16", list(shape), bf16(rng.standard_normal(shape).astype("<f4") * scale)


def near_one(shape, spread):
    return "BF16", list(shape), bf16(1 + spread * rng.standard_normal(shape).astype("<f4"))


with open(os.path.join(source, "model.safetensors"), "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
    data = f.read()
header.pop("__metadata__", None)
tensors = {}
for name, entry in header.items():
    start, end = entry["data_offsets"]
    tensors[name] = (entry["dtype"], entry["shape"], data[start:end])

with open(os.path.join(source, "config.json")) as f:
    config = json.load(f)
text = config["text_config"]
hidden, experts, streams = text["hidden_size"], text["num_experts"], text["hc_count"]

for name in tensors:
    if ".mlp.experts.gate_up_proj" in name:
        tensors[name] = drawn([experts, 2 * INNER, hidden], 0.1)
    elif ".mlp.experts.down_proj" in name:
        tensors[name] = drawn([experts, hidden, INNER], 0.1)
    elif ".mlp.shared_expert." in name:
        shape = [hidden, INNER] if "down_proj" in name else [INNER, hidden]
        tensors[name] = drawn(shape, 0.1)

# The layer of the head has the tensors of a full-attention layer of the model.
full = text["layer_types"].index("indexed_attention")
copied = {
    "%slayers.%d." % (MODEL, full): "mtp.layers.0.",
    MODEL + "hyper_connection_mixer.": "mtp.hyper_connection_mixer.",
}
for name in list(tensors):
    for start, new in copied.items():
        if name.startswith(start):
            shape = tensors[name][1]
            weight = near_one(shape, 0.1) if len(shape) == 1 else drawn(shape, 0.05)
            tensors[new + name[len(start) :]] = weight
tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = drawn([experts, 2 * INNER, hidden], 0.1)
tensors["mtp.layers.0.mlp.experts.down_proj"] = drawn([experts, hidden, INNER], 0.1)
tensors["mtp.pre_fc_norm_embedding.weight"] = near_one([hidden], 0)
tensors["mtp.pre_fc_norm_hidden.weight"] = near_one([streams * hidden], 0)
for name in ("fc_embedding", "fc_hidden"):
    tensors["mtp.%s.weight" % name] = drawn([hidden, hidden], 0.1)

index, parts, at = {}, [], 0
for name, (dtype, shape, data) in sorted(tensors.items()):
    index[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + len(data)]}
    parts.append(data)
    at += len(data)
head = json.dumps(index, separators=(",", ":")).encode()
head += b" " * (-len(head) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head + b"".join(parts))
text.update(moe_intermediate_size=INNER, shared_expert_intermediate_size=INNER, mtp_num_hidden_layers=1)
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
shutil.copy(os.path.join(source, "tokenizer.json"), out)
