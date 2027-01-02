"""A tiny random Qwen4 checkpoint with the transformers reference arrays, for the Qwen4 parity tests.

usage: python -I scripts/gen_qwen4_fixture.py OUT_DIR
Run with transformers 5.26.0 on a CPU. The sizes are small (4 layers, 8 experts,
vocabulary 256) and the rest of the config is that of Qwen/Qwen4-35B-A3B, read
from ferrotensor-loader/tests/data/qwen4_real_config.json.

OUT_DIR holds what the tests read through FERROTENSOR_QWEN4_TINY_FIXTURE and
FERROTENSOR_QWEN4_TINY_MODEL: config.json and model.safetensors in the layout
of the real checkpoint (text tensors under model.language_model., fused
experts, a small vision stub), a byte-level tokenizer.json, and one .npy file
per reference array: tokens (two sequences of 16 tokens), logits_I,
hidden_I_L (the streams after layer L) and ngram_rows_I_layer1 (the rows read
from the n-gram table). Weights are rounded to bf16 once and stored as bf16;
the reference runs in f32 on exactly those values.
"""
import copy, json, os, re, shutil, struct, sys, tempfile

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoConfig, Qwen4MoeForCausalLM

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
real_config = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "ferrotensor-loader", "tests", "data", "qwen4_real_config.json"
)
work = tempfile.mkdtemp()
shutil.copy(real_config, os.path.join(work, "config.json"))
cfg = AutoConfig.from_pretrained(work, trust_remote_code=False).text_config
cfg.hidden_size = 128
cfg.num_hidden_layers = 4
cfg.layer_types = ["linear_attention"] * 3 + ["indexed_attention"]
cfg.num_attention_heads = 1
cfg.num_key_value_heads = 1
cfg.head_dim = 256
cfg.num_experts = 8
cfg.num_experts_per_tok = 2
cfg.moe_intermediate_size = 16
cfg.shared_expert_intermediate_size = 16
cfg.hc_lowrank = 16
cfg.linear_num_key_heads = 2
cfg.linear_num_value_heads = 2
cfg.linear_key_head_dim = 16
cfg.linear_value_head_dim = 16
cfg.vocab_size = 256
cfg.bos_token_id = 1
cfg.eos_token_id = 1
cfg.ple_embed_dim = 32
cfg.ngram_vocab_size_base = 64
cfg.mtp_num_hidden_layers = 0
cfg.indexer_n_heads = 1
cfg.indexer_head_dim = 64

torch.manual_seed(1234)
model = Qwen4MoeForCausalLM(cfg).eval()
with torch.no_grad():
    for p in model.parameters():
        p.copy_(p.to(torch.bfloat16).to(p.dtype))
model = model.float()
bf16 = copy.deepcopy(model).to(torch.bfloat16)
bf16.save_pretrained(os.path.join(work, "model"), safe_serialization=True)
del bf16

# Two fixed prompts of 16 tokens; the first holds an EOS (id 1) at position 6.
tokens = np.random.RandomState(5).randint(2, 256, size=(2, 16)).astype(np.int64)
tokens[0, 6] = 1
rows = {}
for index, layer in enumerate(model.model.layers):
    if getattr(layer, "ple", None) is not None:
        def keep_rows(module, args, index=index):
            rows[index] = args[0].to(torch.int32).cpu().numpy()  # [batch, tokens, heads]
        layer.ple.ple_embedding.ngram_embedding.register_forward_pre_hook(keep_rows)
np.save(os.path.join(out, "tokens.npy"), tokens)
for run in range(2):
    rows.clear()
    with torch.no_grad():
        result = model(input_ids=torch.from_numpy(tokens[run : run + 1]), output_hidden_states=True, use_cache=False)
    np.save(os.path.join(out, "logits_%d.npy" % run), result.logits.float().numpy()[0])
    for layer, state in enumerate(result.hidden_states):
        np.save(os.path.join(out, "hidden_%d_%d.npy" % (run, layer)), state.float().numpy()[0])
    for layer, array in rows.items():
        np.save(os.path.join(out, "ngram_rows_%d_layer%d.npy" % (run, layer)), array[0])

# Byte-level tokenizer: the byte symbols and no merges. The tags of the chat template, which the
# server needs, stand in place of the last six symbols, since the vocabulary has 256 entries.
tags = ["</think>", "<think>", "</tool_call>", "<tool_call>", "<|im_start|>", "<|im_end|>"]
symbols = sorted(pre_tokenizers.ByteLevel.alphabet())[: -len(tags)]
vocab = {symbol: i for i, symbol in enumerate(symbols + tags)}
tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
tokenizer.add_special_tokens(tags)
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.save(os.path.join(out, "tokenizer.json"))

# The checkpoint in the layout of the real one, byte for byte on the weights:
# text tensors move under model.language_model., the per-expert gate, up and
# down matrices become the fused experts.gate_up_proj [E, 2 * inter, hidden]
# (gate rows first) and experts.down_proj [E, hidden, inter], two small
# model.visual.* tensors are added, and config.json is nested under text_config.
source = os.path.join(work, "model")
with open(os.path.join(source, "model.safetensors"), "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
    base = 8 + size
    header.pop("__metadata__", None)

    def raw(name):
        entry = header[name]
        start, end = entry["data_offsets"]
        f.seek(base + start)
        return entry["dtype"], entry["shape"], f.read(end - start)

    tensors = {}
    experts = {}
    per_expert = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
    for name in sorted(header):
        match = per_expert.match(name)
        if match:
            experts.setdefault(int(match[1]), {}).setdefault(int(match[2]), {})[match[3]] = raw(name)
        elif name.startswith("model."):
            tensors["model.language_model." + name[len("model.") :]] = raw(name)
        else:
            tensors[name] = raw(name)
for layer, per in experts.items():
    count = len(per)
    assert sorted(per) == list(range(count))
    gate_up, down = b"", b""
    for e in range(count):
        gate_up += per[e]["gate"][2] + per[e]["up"][2]
        down += per[e]["down"][2]
    dtype, (inter, hidden), _ = per[0]["gate"]
    prefix = "model.language_model.layers.%d.mlp.experts." % layer
    tensors[prefix + "gate_up_proj"] = (dtype, [count, 2 * inter, hidden], gate_up)
    tensors[prefix + "down_proj"] = (dtype, [count, hidden, inter], down)
tensors["model.visual.patch_embed.proj.weight"] = ("BF16", [6, 3, 2], bytes(72))
tensors["model.visual.blocks.0.attn.qkv.bias"] = ("BF16", [9], bytes(18))
index, blob = {}, b""
for name in sorted(tensors):
    dtype, shape, data = tensors[name]
    index[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
    blob += data
text = json.dumps(index, separators=(",", ":")).encode()
text += b" " * (-len(text) % 8)
with open(os.path.join(out, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(text)) + text + blob)
text_config = json.load(open(os.path.join(source, "config.json")))
nested = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "text_config": text_config,
    "tie_word_embeddings": False,
    "vision_config": {"model_type": "qwen4_moe_vision", "depth": 1, "hidden_size": 6},
}
with open(os.path.join(out, "config.json"), "w") as f:
    json.dump(nested, f, indent=2)
shutil.rmtree(work)
