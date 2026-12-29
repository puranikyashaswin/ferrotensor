#!/usr/bin/env python3
"""Write a tiny random checkpoint for every kind of model that `ferrotensor
export-gguf` writes, and the GGUF file llama.cpp's own converter makes of it.

`ferrotensor-trainer/src/gguf/converter_tests.rs` exports the same checkpoints and
compares keys, tensor names, shapes, types and bytes with these files. They were
made with llama.cpp at commit 7b923e60af99239b876f33c192b736623ab573cf and the
packages its converter asks for (torch 2.11.0, transformers 4.57.6).

Usage: python scripts/gen_gguf_fixtures.py LLAMA_CPP_DIR OUT_DIR

Output, for each kind NAME:
    OUT_DIR/NAME/config.json, model.safetensors   the checkpoint
    OUT_DIR/NAME/tokenizer.json, tokenizer_config.json
    OUT_DIR/NAME/converter.gguf                   convert_hf_to_gguf.py --outtype f16

The converter knows a byte-level tokenizer by a hash over ids of the released
vocabulary, which a tiny one cannot have, so the name it would find for the
released model is given to it here. Everything else is its own work.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import sentencepiece
import torch
import transformers
import transformers.convert_slow_tokenizer
from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)

CORPUS = [
    "the lighthouse on the north point was built in 1868, after three ships had been lost",
    "def add(a, b):\n    return a + b\n\nprint(add(12, 345))\n",
    "Élodie a mangé une crêpe à Besançon. Größe, Straße, Übermut. Москва и Αθήνα.",
    "I'm sure they'll say we've done it; it's 50% off -- isn't it?",
] * 20

QWEN2 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
LLAMA3 = QWEN2.replace(r"|\p{N}|", r"|\p{N}{1,3}|")


def split(regex):
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(regex), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def bos_first(token, id):
    return processors.TemplateProcessing(
        single=f"{token} $A", pair=f"{token} $A {token}:1 $B:1", special_tokens=[(token, id)]
    )


def byte_level(out, pre, specials, config, normalizer=None, ignore_merges=False, bos=None):
    """A byte-level BPE tokenizer of 300 tokens and `specials` behind them."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre
    if normalizer:
        tokenizer.normalizer = normalizer
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    tokenizer.train_from_iterator(
        CORPUS, trainers.BpeTrainer(vocab_size=300, initial_alphabet=alphabet, show_progress=False)
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(specials)
    tokenizer.post_processor = (
        bos_first(bos, tokenizer.token_to_id(bos)) if bos else processors.ByteLevel(trim_offsets=False)
    )
    text = json.loads(tokenizer.to_str())
    text["model"]["ignore_merges"] = ignore_merges
    (out / "tokenizer.json").write_text(json.dumps(text, ensure_ascii=False))
    write_config(out, {"tokenizer_class": "PreTrainedTokenizerFast", **config})


def sentence_piece(out, legacy, config, strip=()):
    """A SentencePiece BPE tokenizer with byte fallback. `legacy` puts `▁` in
    front by a normalizer, as TinyLlama's; otherwise a Metaspace step does, as
    in Mistral v0.3. `strip` are added tokens that swallow the space behind
    them, as Phi-3's do."""
    with tempfile.TemporaryDirectory() as folder:
        text = Path(folder) / "corpus.txt"
        text.write_text("\n".join(CORPUS), "utf-8")
        sentencepiece.SentencePieceTrainer.train(
            input=str(text),
            model_prefix=str(Path(folder) / "tokenizer"),
            model_type="bpe",
            vocab_size=380,
            byte_fallback=True,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            minloglevel=2,
        )
        shutil.copy(Path(folder) / "tokenizer.model", out / "tokenizer.model")
    # As transformers turns such a model into tokenizer.json.
    model = sentencepiece.SentencePieceProcessor(str(out / "tokenizer.model"))
    scores = {model.id_to_piece(i): model.get_score(i) for i in range(model.vocab_size())}
    extractor = transformers.convert_slow_tokenizer.SentencePieceExtractor(str(out / "tokenizer.model"))
    vocab, merges = extractor.extract(list(scores.items()))
    tokenizer = Tokenizer(
        models.BPE(vocab, merges, unk_token="<unk>", fuse_unk=True, byte_fallback=True)
    )
    if legacy:
        steps = [normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")]
        tokenizer.normalizer = normalizers.Sequence(steps)
    else:
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace("\u2581", "first", split=False)
    if config["add_bos_token"]:
        tokenizer.post_processor = bos_first("<s>", 1)
    for token in ["<unk>", "<s>", "</s>", *strip]:
        rstrip = bool(strip) and token not in ("<unk>", "<s>", "<|endoftext|>")
        tokenizer.add_special_tokens([AddedToken(token, rstrip=rstrip, normalized=False)])
    text = json.loads(tokenizer.to_str())
    (out / "tokenizer.json").write_text(json.dumps(text, ensure_ascii=False))
    added = {str(token["id"]): {k: v for k, v in token.items() if k != "id"} for token in text["added_tokens"]}
    kind = {"tokenizer_class": "LlamaTokenizer", "legacy": legacy, "added_tokens_decoder": added}
    write_config(out, {**kind, **config})


def write_config(out, config):
    (out / "tokenizer_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))


SIZES = {
    "hidden_size": 8,
    "intermediate_size": 12,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "max_position_embeddings": 128,
}
TEMPLATE = "{{ bos_token }}{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
LLAMA3_ROPE = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,
}
PHI3_TOKENS = ["<|endoftext|>", "<|assistant|>", "<|system|>", "<|end|>", "<|user|>"]


def llama(out):
    specials = ["<|begin_of_text|>", "<|eot_id|>"]
    ends = {"bos_token": specials[0], "eos_token": specials[1], "clean_up_tokenization_spaces": True}
    ends["chat_template"] = TEMPLATE
    byte_level(out, split(LLAMA3), specials, ends, ignore_merges=True, bos=specials[0])
    config = transformers.LlamaConfig(
        **SIZES, vocab_size=304, rope_theta=500000.0, rope_scaling=LLAMA3_ROPE, tie_word_embeddings=True
    )
    return transformers.LlamaForCausalLM(config).to(torch.bfloat16)


def smollm(out):
    pre = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    specials = ["<|im_start|>", "<|im_end|>"]
    ends = {"bos_token": specials[0], "eos_token": specials[1], "chat_template": TEMPLATE}
    byte_level(out, pre, specials, ends)
    config = transformers.LlamaConfig(**SIZES, vocab_size=302, tie_word_embeddings=False)
    return transformers.LlamaForCausalLM(config)


def qwen(out):
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    ends = {"bos_token": None, "eos_token": specials[2], "pad_token": specials[0]}
    ends |= {"add_bos_token": False, "chat_template": TEMPLATE}
    byte_level(out, split(QWEN2), specials, ends, normalizer=normalizers.NFC())


def qwen2(out):
    qwen(out)
    config = transformers.Qwen2Config(**SIZES, vocab_size=304, rope_theta=1000000.0, tie_word_embeddings=True)
    return transformers.Qwen2ForCausalLM(config)


def qwen3(out):
    qwen(out)
    config = transformers.Qwen3Config(**SIZES, vocab_size=304, head_dim=6, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(config).to(torch.float16)


SPM_ENDS = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "add_eos_token": False}


def mistral(out):
    sentence_piece(out, True, {**SPM_ENDS, "add_bos_token": True, "chat_template": TEMPLATE})
    config = transformers.MistralConfig(**SIZES, vocab_size=380, sliding_window=None)
    return transformers.MistralForCausalLM(config)


def mistral_v3(out):
    sentence_piece(out, False, {**SPM_ENDS, "add_bos_token": True})
    config = transformers.MistralConfig(**SIZES, vocab_size=380, head_dim=4, sliding_window=None)
    return transformers.MistralForCausalLM(config)


def phi3(out):
    ends = {**SPM_ENDS, "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "add_bos_token": False}
    sentence_piece(out, True, {**ends, "chat_template": TEMPLATE}, strip=PHI3_TOKENS)
    config = transformers.Phi3Config(
        **SIZES, vocab_size=388, pad_token_id=380, sliding_window=None, original_max_position_embeddings=128
    )
    return transformers.Phi3ForCausalLM(config)


def gpt2(out):
    byte_level(out, pre_tokenizers.ByteLevel(add_prefix_space=False), ["<|endoftext|>"], {})
    # The released file is older than the type of the model.
    text = json.loads((out / "tokenizer.json").read_text())
    del text["model"]["type"]
    (out / "tokenizer.json").write_text(json.dumps(text, ensure_ascii=False))
    config = transformers.GPT2Config(
        vocab_size=301, n_positions=128, n_ctx=128, n_embd=8, n_layer=2, n_head=2, bos_token_id=300, eos_token_id=300
    )
    return transformers.GPT2LMHeadModel(config)


# The kind, and the pre-tokenizer the converter finds in the released model.
KINDS = {
    llama: "llama-bpe",
    smollm: "smollm",
    qwen2: "qwen2",
    qwen3: "qwen2",
    mistral: None,
    mistral_v3: None,
    phi3: None,
    gpt2: "gpt-2",
}


# The files this script writes into each OUT_DIR/NAME directory. Only these
# files are replaced on a re-run; unrelated files or subdirectories already
# under OUT_DIR are never removed.
GENERATED_FILES = (
    "config.json",
    "converter.gguf",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)


def main():
    llama_cpp, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path[:0] = [str(llama_cpp), str(llama_cpp / "gguf-py")]
    import convert_hf_to_gguf
    from conversion.base import TextModel

    for seed, (kind, pre) in enumerate(KINDS.items(), 1):
        with tempfile.TemporaryDirectory(prefix="gen_gguf_fixtures.") as tmp:
            stage = Path(tmp) / kind.__name__
            stage.mkdir()
            torch.manual_seed(seed)
            model = kind(stage)
            for name, parameter in model.named_parameters():
                torch.nn.init.normal_(parameter, mean=1.0 if "norm" in name else 0.0, std=0.3)
            model.save_pretrained(stage, safe_serialization=True)
            (stage / "generation_config.json").unlink(missing_ok=True)
            TextModel.get_vocab_base_pre = lambda self, tokenizer, pre=pre: pre
            sys.argv[1:] = [
                str(stage),
                "--outtype",
                "f16",
                "--outfile",
                str(stage / "converter.gguf"),
            ]
            convert_hf_to_gguf.main()
            (stage / "tokenizer.model").unlink(missing_ok=True)

            out = out_dir / kind.__name__
            out.mkdir(parents=True, exist_ok=True)
            for name in GENERATED_FILES:
                dst = out / name
                if dst.is_dir():
                    raise IsADirectoryError(f"refusing to overwrite existing directory {dst}")
                if dst.is_file() or dst.is_symlink():
                    dst.unlink()
                shutil.copy2(stage / name, dst)
                dst.chmod(0o644)
            print(kind.__name__, sum((out / name).stat().st_size for name in GENERATED_FILES), "bytes")


if __name__ == "__main__":
    main()
