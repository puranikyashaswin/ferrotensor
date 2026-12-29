"""A random Qwen4 checkpoint with the structure of Qwen/Qwen4-35B-A3B and small widths, for counting GPU work.

usage: python -I scripts/gen_qwen4_random.py OUT_DIR [--layers 40] [--experts 256] [--experts-per-token 8] [--seed 0] [--real-widths]
Needs the standard library only. Then
    ferrotensor pack --model OUT_DIR --out model.ft.gguf

The config is ferrotensor-loader/tests/data/qwen4_real_config.json with the
values of SHRUNK replaced, and the layer types repeat the real pattern. Head
counts, head sizes, the indexer, the linear attention, the hyper-connection
count, the n-gram heads and the draft head stay those of the real model. With
--real-widths the hidden, expert and hyper-connection widths stay real too, the
sizes that the fused kernels are written for. The weights are noise: the replies
mean nothing.

OUT_DIR holds config.json and model.safetensors in the layout of the real
checkpoint (BF16, text tensors under model.language_model., fused experts) and
a byte-level tokenizer.json with the chat markers `serve` needs.
"""
import argparse, json, math, os, random, struct

SHRUNK = {
    "hidden_size": 128,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "hc_lowrank": 32,
    "vocab_size": 4096,
    "ple_embed_dim": 256,
    "ngram_vocab_size_base": 4096,
}
MARKERS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
END = 256 + MARKERS.index("<|im_end|>")

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("out")
parser.add_argument("--layers", type=int, default=40)
parser.add_argument("--experts", type=int, default=256)
parser.add_argument("--experts-per-token", type=int, default=8)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--real-widths", action="store_true")
args = parser.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "..", "ferrotensor-loader", "tests", "data", "qwen4_real_config.json")) as f:
    config = json.load(f)
text = config["text_config"]
pattern = text["layer_types"][: text["full_attention_interval"]]
if args.real_widths:
    for width in ["hidden_size", "moe_intermediate_size", "shared_expert_intermediate_size", "hc_lowrank"]:
        del SHRUNK[width]
text.update(SHRUNK)
text.update(
    num_hidden_layers=args.layers,
    layer_types=[pattern[i % len(pattern)] for i in range(args.layers)],
    num_experts=args.experts,
    num_experts_per_tok=args.experts_per_token,
    bos_token_id=END,
    eos_token_id=END,
)

hidden, streams, lowrank = text["hidden_size"], text["hc_count"], text["hc_lowrank"]
experts, inter, shared = text["num_experts"], text["moe_intermediate_size"], text["shared_expert_intermediate_size"]
heads, kv_heads, head_dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
key_heads, key_dim = text["linear_num_key_heads"], text["linear_key_head_dim"]
value_heads, value_dim = text["linear_num_value_heads"], text["linear_value_head_dim"]
channels = 2 * key_heads * key_dim + value_heads * value_dim
values = value_heads * value_dim
index_heads, index_dim = text["indexer_n_heads"], text["indexer_head_dim"]
total = streams * hidden

# (name, shape, what): `what` is the high byte of the positive values of a
# noise tensor, or None for a tensor of ones.
tensors = []


def noise(name, *shape, scale=0x3C):
    tensors.append((name, list(shape), scale))


def ones(name, *shape):
    tensors.append((name, list(shape), None))


def hyper(prefix, inject=True):
    ones(prefix + ".hc_norm.weight", total)
    noise(prefix + ".input_mix_weight_down.weight", lowrank, total)
    noise(prefix + ".input_mix_weight_up.weight", total, lowrank)
    if inject:
        noise(prefix + ".block_inject_weight.weight", streams, total)


def attention(prefix):
    attn = prefix + ".self_attn."
    noise(attn + "q_proj.weight", heads * head_dim * 2, hidden)
    noise(attn + "k_proj.weight", kv_heads * head_dim, hidden)
    noise(attn + "v_proj.weight", kv_heads * head_dim, hidden)
    noise(attn + "o_proj.weight", hidden, heads * head_dim)
    ones(attn + "q_norm.weight", head_dim)
    ones(attn + "k_norm.weight", head_dim)
    noise(attn + "indexer.index_qk_proj.weight", (index_heads + 1) * index_dim, hidden)
    ones(attn + "indexer.q_layernorm.weight", index_dim)
    ones(attn + "indexer.k_layernorm.weight", index_dim)


def linear(prefix):
    attn = prefix + ".linear_attn."
    noise(attn + "in_proj_qkv.weight", channels, hidden)
    noise(attn + "in_proj_z.weight", values, hidden)
    noise(attn + "in_proj_b.weight", value_heads, hidden)
    noise(attn + "in_proj_a.weight", value_heads, hidden)
    noise(attn + "out_proj.weight", hidden, values)
    noise(attn + "conv1d.weight", channels, 1, text["linear_conv_kernel_dim"], scale=0x3E)
    noise(attn + "A_log", value_heads)
    noise(attn + "dt_bias", value_heads)
    ones(attn + "norm.weight", value_dim)


def moe(prefix):
    mlp = prefix + ".mlp."
    noise(mlp + "gate.weight", experts, hidden)
    noise(mlp + "shared_expert_gate.weight", hidden)
    noise(mlp + "shared_expert.gate_proj.weight", shared, hidden)
    noise(mlp + "shared_expert.up_proj.weight", shared, hidden)
    noise(mlp + "shared_expert.down_proj.weight", hidden, shared)
    noise(mlp + "experts.gate_up_proj", experts, 2 * inter, hidden)
    noise(mlp + "experts.down_proj", experts, hidden, inter)


# The rows of the n-gram table: one prime per hash head, each above the base,
# then padded to the divisor, as NgramHasher builds them.
ngram_heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]


def primes_from(n):
    while True:
        if n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1)):
            yield n
        n += 1


found = primes_from(text["ngram_vocab_size_base"])
divisor = text["make_ngram_vocab_size_divisible_by"]
table_rows = -(-sum(next(found) for _ in range(ngram_heads)) // divisor) * divisor
shards = text["split_ngram_parts"]
assert table_rows % shards == 0

root = "model.language_model."
noise(root + "embed_tokens.weight", text["vocab_size"], hidden, scale=0x3E)
for i, kind in enumerate(text["layer_types"]):
    layer = root + "layers.%d" % i
    hyper(layer + ".attn_hyper_connection")
    hyper(layer + ".mlp_hyper_connection")
    if kind == "linear_attention":
        linear(layer)
    else:
        attention(layer)
    moe(layer)
    if i + 1 in text["ple_layer_ids"]:
        ple = layer + ".ple."
        noise(ple + "key_proj.weight", total, text["ple_embed_dim"])
        noise(ple + "value_proj.weight", hidden, text["ple_embed_dim"])
        ones(ple + "norm_key.weight", total)
        ones(ple + "norm_query.weight", total)
        ones(ple + "norm_conv.weight", total)
        noise(ple + "conv1d.weight", total, 1, text["ple_conv_kernel_size"], scale=0x3E)
        for s in range(shards):
            name = ple + "ple_embedding.ngram_embedding.shard_%d.weight" % s
            noise(name, table_rows // shards, text["ple_embed_dim"] // ngram_heads, scale=0x3E)
hyper(root + "hyper_connection_mixer", inject=False)
noise("lm_head.weight", text["vocab_size"], hidden, scale=0x3E)
if text["mtp_num_hidden_layers"]:
    ones("mtp.pre_fc_norm_embedding.weight", hidden)
    ones("mtp.pre_fc_norm_hidden.weight", total)
    noise("mtp.fc_embedding.weight", hidden, hidden, scale=0x3D)
    noise("mtp.fc_hidden.weight", hidden, hidden, scale=0x3D)
    hyper("mtp.layers.0.attn_hyper_connection")
    hyper("mtp.layers.0.mlp_hyper_connection")
    attention("mtp.layers.0")
    moe("mtp.layers.0")
    hyper("mtp.hyper_connection_mixer", inject=False)

index, size = {}, 0
for name, shape, _ in tensors:
    end = size + 2 * math.prod(shape)
    index[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [size, end]}
    size = end
header = json.dumps(index, separators=(",", ":")).encode()
header += b" " * (-len(header) % 8)

os.makedirs(args.out, exist_ok=True)
rng = random.Random(args.seed)
with open(os.path.join(args.out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(header)) + header)
    for _, shape, scale in tensors:
        n = math.prod(shape)
        if scale is None:
            f.write(struct.pack("<H", 0x3F80) * n)
            continue
        # A BF16 value with a random low byte and a fixed high byte lies in
        # one octave; a random bit of the high byte is its sign.
        # In parts: randbytes takes less than 256 MB at once.
        for start in range(0, 2 * n, 1 << 24):
            data = bytearray(rng.randbytes(min(1 << 24, 2 * n - start)))
            data[1::2] = data[1::2].translate(bytes([scale]) * 128 + bytes([scale | 0x80]) * 128)
            f.write(data)
with open(os.path.join(args.out, "config.json"), "w") as f:
    json.dump(config, f, indent=2)

# The byte symbols of the ByteLevel alphabet, the markers, then filler up to
# the vocabulary so that every id the model can pick has a text.
printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
symbols = [chr(b) for b in printable] + [chr(256 + i) for i in range(256 - len(printable))]
symbols += MARKERS
symbols += ["<%d>" % i for i in range(len(symbols), text["vocab_size"])]
level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
marker = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
tokenizer = {
    "version": "1.0",
    "added_tokens": [{"id": 256 + i, "content": m, **marker} for i, m in enumerate(MARKERS)],
    "pre_tokenizer": level,
    "decoder": level,
    "model": {"type": "BPE", "vocab": {s: i for i, s in enumerate(symbols)}, "merges": []},
}
with open(os.path.join(args.out, "tokenizer.json"), "w") as f:
    json.dump(tokenizer, f)
print("%s: %d tensors, %.2f GB" % (args.out, len(tensors), size / 1e9))
