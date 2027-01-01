#!/usr/bin/env python3
"""Generate independent `transformers` reference fixtures for
`ferrotensor-trainer/tests/chat_template_parity.rs`.

Assistant reply borders are taken directly from `transformers`:
- `return_assistant_tokens_mask=True` where the template marks `{% generation %}`
- `apply_chat_template(..., tokenize=False)` followed by `encode(..., add_special_tokens=True)`
  for `tinyllama_zephyr_sp` (whose template omits `{{ bos_token }}`, so `transformers`
  `apply_chat_template(tokenize=True)` drops the leading `<s>` while `encode(...,
  add_special_tokens=True)`, `llama.cpp`, and SentencePiece keep it)
- two-turn `apply_chat_template(..., tokenize=True)` token-id diff otherwise.

Usage:
  uv run --with jinja2 --with 'transformers<5' --with 'tokenizers<1' \
      python3 scripts/gen_training_chat_reference.py \
      > ferrotensor-trainer/tests/fixtures/chat_template_reference.json
"""
import json
import sys

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast


def byte_level_chars():
    """GPT-2 ByteLevel byte-to-unicode mapping (256 bytes -> printable chars)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_CHARS = byte_level_chars()


def added_special(tok_id, content):
    return {
        "id": tok_id,
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    }


def make_byte_tokenizer(specials, bos_post=None):
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2}
    for b in range(256):
        vocab[BYTE_CHARS[b]] = b + 3
    added = []
    next_id = 259
    for sp in specials:
        if sp in vocab:
            tid = vocab[sp]
        else:
            tid = next_id
            next_id += 1
            vocab[sp] = tid
        added.append(added_special(tid, sp))
    if bos_post is not None:
        bos_id = vocab[bos_post]
        post = {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": bos_post, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": bos_post, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {
                bos_post: {"id": bos_post, "ids": [bos_id], "tokens": [bos_post]}
            },
        }
    else:
        post = {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        }
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "post_processor": post,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }


def make_metaspace_tokenizer():
    base_tokens = (
        ["<unk>", "<s>", "</s>", "\u2581"]
        + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        + [str(d) for d in range(10)]
        + [".", ",", "!", "?", ":", ";", "/", "-", "'", '"', " ", "\n"]
        + ["hi", "yo", "ok", "\u2581hi", "\u2581yo", "\u2581ok"]
        + ["<|system|>", "<|user|>", "<|assistant|>"]
    )
    vocab = {tok: i for i, tok in enumerate(base_tokens)}
    added = [added_special(vocab[s], s) for s in ["<s>", "</s>", "<|system|>", "<|user|>", "<|assistant|>"]]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
            ],
            "pair": [
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "<s>", "type_id": 0}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [1], "tokens": ["<s>"]}},
        },
        "decoder": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "always",
            "split": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": ["h i", "y o", "o k", "\u2581 hi", "\u2581 yo", "\u2581 ok"],
        },
    }


def make_hf_tokenizer(tok_json, cfg):
    rtok = Tokenizer.from_str(json.dumps(tok_json))
    if hasattr(rtok, "compile"):
        rtok = rtok.compile()
    kwargs = {"tokenizer_object": rtok, "chat_template": cfg["chat_template"]}
    if cfg.get("bos_token") is not None:
        kwargs["bos_token"] = cfg["bos_token"]
    if cfg.get("eos_token") is not None:
        kwargs["eos_token"] = cfg["eos_token"]
    return PreTrainedTokenizerFast(**kwargs)


def build_case(name, tok_json, cfg, stop_tok, ex_sys, ex_prompt, ex_response, *, use_gen_mask=False, add_specials=False):
    hf = make_hf_tokenizer(tok_json, cfg)
    stop_id = hf.convert_tokens_to_ids(stop_tok)
    assert isinstance(stop_id, int) and stop_id >= 0, f"{name}: missing stop token {stop_tok!r}"

    prompt_msgs = ([] if ex_sys is None else [{"role": "system", "content": ex_sys}]) + [
        {"role": "user", "content": ex_prompt}
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": ex_response}]

    if use_gen_mask:
        out = hf.apply_chat_template(
            full_msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
        )
        full_ids = list(out["input_ids"])
        amask = list(out["assistant_masks"])
        prompt_ids = list(hf.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True))
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"{name}: transformers prompt_ids is not a prefix of full_ids")
        # Take the assistant reply tokens directly from transformers' assistant_masks,
        # starting at len(prompt_ids) when the generation prompt already opened part of the block.
        reply_ids = [
            tid for idx, (tid, m) in enumerate(zip(full_ids, amask)) if m == 1 and idx >= len(prompt_ids)
        ]
    elif add_specials:
        p_txt = hf.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        f_txt = hf.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = list(hf.encode(p_txt, add_special_tokens=True))
        full_ids = list(hf.encode(f_txt, add_special_tokens=True))
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"{name}: prompt_ids is not a prefix of full_ids")
        reply_ids = full_ids[len(prompt_ids) :]
    else:
        prompt_ids = list(hf.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True))
        full_ids = list(hf.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False))
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise RuntimeError(f"{name}: transformers prompt_ids is not a prefix of full_ids")
        reply_ids = full_ids[len(prompt_ids) :]

    # Trim trailing post-turn separator tokens (such as `\n` or trailing post-conversation `eos_token`)
    # after the assistant turn's stop token.
    if stop_id not in reply_ids:
        raise RuntimeError(f"{name}: stop token {stop_tok!r} ({stop_id}) not in reply_ids {reply_ids}")
    last_stop = len(reply_ids) - 1 - reply_ids[::-1].index(stop_id)
    reply_ids = reply_ids[: last_stop + 1]

    return {
        "name": name,
        "tokenizer_json": tok_json,
        "tokenizer_config": cfg,
        "exchange": {
            "system": ex_sys,
            "prompt": ex_prompt,
            "response": ex_response,
            "prompt_ids": prompt_ids,
            "reply_ids": reply_ids,
        },
    }


def main():
    qwen3_tpl = (
        "{%- if messages[0].role == 'system' %}{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}{%- endif %}"
        "{%- set ns = namespace(last_query_index=messages|length - 1) %}"
        "{%- for message in messages %}{%- if message.role == 'user' %}{%- set ns.last_query_index = loop.index0 %}{%- endif %}{%- endfor %}"
        "{%- for message in messages %}"
        "{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}"
        "{%- elif message.role == 'assistant' %}"
        "{%- set content = message.content %}{%- set reasoning_content = '' %}"
        "{%- if '</think>' in content %}"
        "{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}"
        "{%- set content = content.split('</think>')[-1].lstrip('\n') %}"
        "{%- endif %}"
        "{%- if loop.index0 > ns.last_query_index %}"
        "{{- '<|im_start|>assistant\n<think>\n' + reasoning_content + '\n</think>\n\n' + content + '<|im_end|>\n' }}"
        "{%- else %}{{- '<|im_start|>assistant\n' + content + '<|im_end|>\n' }}{%- endif %}"
        "{%- endif %}{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
    )
    qwen3_tok = make_byte_tokenizer(["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"])
    qwen3_cfg = {
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "add_bos_token": False,
        "chat_template": qwen3_tpl,
    }

    gen_block_cfg = {
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "add_bos_token": False,
        "chat_template": (
            "{%- for message in messages %}"
            "{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}"
            "{%- elif message.role == 'assistant' %}{{- '<|im_start|>assistant\n' }}"
            "{%- generation %}{{- message.content + '<|im_end|>' }}{%- endgeneration %}{{- '\n' }}"
            "{%- endif %}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
        ),
    }

    gen_think_cfg = {
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "add_bos_token": False,
        "chat_template": (
            "{%- for message in messages %}"
            "{%- if message.role == 'user' %}{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}"
            "{%- elif message.role == 'assistant' %}"
            "{%- set content = message.content %}{%- set reasoning_content = '' %}"
            "{%- if '</think>' in content %}"
            "{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}"
            "{%- set content = content.split('</think>')[-1].lstrip('\n') %}"
            "{%- endif %}"
            "{{- '<|im_start|>assistant\n' }}"
            "{%- generation %}{{- '<think>\n' + reasoning_content + '\n</think>\n\n' + content + '<|im_end|>' }}{%- endgeneration %}{{- '\n' }}"
            "{%- endif %}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}"
        ),
    }

    tiny_cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "chat_template": (
            "{% for message in messages %}\n"
            "{% if message['role'] == 'user' %}\n"
            "{{ '<|user|>\n' + message['content'] + eos_token }}\n"
            "{% elif message['role'] == 'system' %}\n"
            "{{ '<|system|>\n' + message['content'] + eos_token }}\n"
            "{% elif message['role'] == 'assistant' %}\n"
            "{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n"
            "{% endif %}\n"
            "{% if loop.last and add_generation_prompt %}\n"
            "{{ '<|assistant|>' }}\n"
            "{% endif %}\n"
            "{% endfor %}"
        ),
    }

    mistral_cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "chat_template": (
            "{{ bos_token }}"
            "{%- set ns = namespace(sys='', has_sys=false, last_user=-1) %}"
            "{%- for m in messages %}"
            "{%- if m['role'] == 'system' %}{%- set ns.sys = m['content'] %}{%- set ns.has_sys = true %}"
            "{%- elif m['role'] == 'user' %}{%- set ns.last_user = loop.index0 %}{%- endif %}"
            "{%- endfor %}"
            "{%- for m in messages %}"
            "{%- if m['role'] == 'user' %}"
            "{%- if loop.index0 == ns.last_user and ns.has_sys %}[INST] {{ ns.sys }}\n\n{{ m['content'] }} [/INST]"
            "{%- else %}[INST] {{ m['content'] }} [/INST]{%- endif %}"
            "{%- elif m['role'] == 'assistant' %} {{ m['content'] }}{{ eos_token }}{%- endif %}"
            "{%- endfor %}"
        ),
    }
    mistral_tok = make_byte_tokenizer(["<s>", "</s>", "[INST]", "[/INST]"], bos_post="<s>")

    llama3_cfg = {
        "bos_token": "<|begin_of_text|>",
        "eos_token": "<|end_of_text|>",
        "chat_template": (
            "{{ bos_token }}{% for m in messages %}"
            "<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>"
            "{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
        ),
    }
    llama3_tok = make_byte_tokenizer(
        ["<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
        bos_post="<|begin_of_text|>",
    )

    chatml_cfg = {
        "bos_token": "<s>",
        "eos_token": "<|im_end|>",
        "chat_template": (
            "{{ bos_token }}{% for m in messages %}"
            "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        ),
    }
    chatml_tok = make_byte_tokenizer(["<s>", "<|im_start|>", "<|im_end|>"], bos_post="<s>")

    phi3_cfg = {
        "bos_token": "<s>",
        "eos_token": "<|endoftext|>",
        "add_bos_token": False,
        "chat_template": (
            "{% for m in messages %}"
            "{% if m['role'] == 'user' %}<|user|>\n{{ m['content'] }}<|end|>\n"
            "{% elif m['role'] == 'assistant' %}<|assistant|>\n{{ m['content'] }}<|end|>\n"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>\n{% else %}{{ eos_token }}{% endif %}"
        ),
    }
    phi3_tok = make_byte_tokenizer(["<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"])

    ds_cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "add_bos_token": False,
        "chat_template": (
            "{{ bos_token }}{% for m in messages %}"
            "{% if m['role'] == 'user' %}### Instruction:\n{{ m['content'] }}\n"
            "{% else %}### Response:\n{{ m['content'] }}\n<|EOT|>\n{% endif %}"
            "{% endfor %}{% if add_generation_prompt %}### Response:{% endif %}"
        ),
    }
    ds_tok = make_byte_tokenizer(["<s>", "</s>", "<|EOT|>"])

    cases = [
        build_case("qwen3_think", qwen3_tok, qwen3_cfg, "<|im_end|>", "Be brief.", "2+2?", "<think>\n2+2=4\n</think>\n\n4"),
        build_case("qwen3_plain", qwen3_tok, qwen3_cfg, "<|im_end|>", None, "hi", "ok"),
        build_case("gen_block_mask", qwen3_tok, gen_block_cfg, "<|im_end|>", None, "hi", "yo", use_gen_mask=True),
        build_case("gen_think_mask", qwen3_tok, gen_think_cfg, "<|im_end|>", None, "2+2?", "<think>\ncheck step\n</think>\n\nFINAL_ANS", use_gen_mask=True),
        build_case("tinyllama_zephyr_sp", make_metaspace_tokenizer(), tiny_cfg, "</s>", "sys", "hi", "yo", add_specials=True),
        build_case("mistral_sys", mistral_tok, mistral_cfg, "</s>", "Be brief.", "hi", "yo"),
        build_case("llama3", llama3_tok, llama3_cfg, "<|eot_id|>", "Be brief.", "hi", "yo"),
        build_case("chatml_bos", chatml_tok, chatml_cfg, "<|im_end|>", None, "hi", "yo"),
        build_case("phi3", phi3_tok, phi3_cfg, "<|end|>", None, "hi", "yo"),
        build_case("deepseek_coder", ds_tok, ds_cfg, "<|EOT|>", None, "hi", "yo"),
    ]

    sys.stdout.write('{"cases":[\n')
    for idx, case in enumerate(cases):
        sep = "," if idx + 1 < len(cases) else ""
        sys.stdout.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + sep + "\n")
    sys.stdout.write("]}\n")


if __name__ == "__main__":
    main()
