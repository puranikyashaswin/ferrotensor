#!/usr/bin/env python3
"""Generate independent Jinja2 + HuggingFace `tokenizers` reference fixtures for
`ferrotensor-trainer/tests/chat_template_parity.rs`.

Usage:
  uv run --with jinja2 --with 'tokenizers<1' python3 scripts/gen_training_chat_reference.py \
      > ferrotensor-trainer/tests/fixtures/chat_template_reference.json
"""
import json
import sys

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer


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


def jinja_env():
    return jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols],
    )


ENV = jinja_env()


def render(cfg, messages, add_generation_prompt):
    tpl = ENV.from_string(cfg["chat_template"])
    kwargs = {"messages": messages, "add_generation_prompt": add_generation_prompt}
    for key in ("bos_token", "eos_token"):
        if cfg.get(key) is not None:
            kwargs[key] = cfg[key]
    return tpl.render(**kwargs)


def strip_turn_sep(text, stops, eos):
    if eos and text.endswith(eos):
        before = text[: -len(eos)].rstrip("\r\n")
        if any(s != eos and before.endswith(s) for s in stops):
            return before
    trimmed = text.rstrip("\r\n")
    if len(trimmed) < len(text) and any(trimmed.endswith(s) for s in stops):
        return trimmed
    return text


def encode_with_offsets(tok, cfg, text):
    add_bos = cfg.get("add_bos_token")
    if add_bos is False:
        enc = tok.encode(text, add_special_tokens=False)
        return list(enc.ids), [tuple(o) for o in enc.offsets]
    enc = tok.encode(text, add_special_tokens=True)
    ids, offsets = list(enc.ids), [tuple(o) for o in enc.offsets]
    bos_tok = cfg.get("bos_token")
    bos_id = tok.token_to_id(bos_tok) if bos_tok else None
    if bos_id is not None and len(ids) >= 2 and ids[0] == bos_id and offsets[0] == (0, 0):
        if ids[1] == bos_id:
            ids.pop(0)
            offsets.pop(0)
    return ids, offsets


def build_case(name, tok_json, cfg, stops, ex_sys, ex_prompt, ex_response, conv_messages, conv_reply_spans):
    tok = Tokenizer.from_str(json.dumps(tok_json))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    eos = cfg.get("eos_token")

    prompt_msgs = ([] if ex_sys is None else [{"role": "system", "content": ex_sys}]) + [
        {"role": "user", "content": ex_prompt}
    ]
    p_true = render(cfg, prompt_msgs, True)
    full_ex = strip_turn_sep(
        render(cfg, prompt_msgs + [{"role": "assistant", "content": ex_response}], False),
        stops,
        eos,
    )
    if full_ex.startswith(p_true):
        full_text = full_ex
        reply_offset = len(p_true)
    else:
        raise RuntimeError(f"{name}: rendered exchange does not start with chat prompt")
    ex_ids, ex_offs = encode_with_offsets(tok, cfg, full_text)
    split = next((i for i, (_, oe) in enumerate(ex_offs) if oe > reply_offset), len(ex_ids))
    prompt_ids = ex_ids[:split]
    reply_ids = ex_ids[split:]

    conv_raw = render(cfg, conv_messages, False)
    conv_trimmed = strip_turn_sep(conv_raw, stops, eos)
    conv_ids, conv_offs = encode_with_offsets(tok, cfg, conv_trimmed)
    loss_mask = [0] * len(conv_ids)
    for rs, re_ in conv_reply_spans:
        for i, (os_, oe) in enumerate(conv_offs):
            if (os_, oe) != (0, 0) and os_ >= rs and oe <= re_:
                loss_mask[i] = 1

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
        "conversation": {
            "messages": conv_messages,
            "rendered_trimmed": conv_trimmed,
            "tokens": conv_ids,
            "loss_mask": loss_mask,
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

    q3_think_conv = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "<think>\n1+1=2\n</think>\n\n2"},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>\n2+2=4\n</think>\n\n4"},
    ]
    q3_think_text = strip_turn_sep(render(qwen3_cfg, q3_think_conv, False), ["<|im_end|>"], "<|im_end|>")
    a1_s = q3_think_text.index("2<|im_end|>")
    a2_s = q3_think_text.index("<think>\n2+2=4")

    q3_plain_conv = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    q3_plain_text = strip_turn_sep(render(qwen3_cfg, q3_plain_conv, False), ["<|im_end|>"], "<|im_end|>")
    q3_plain_s = q3_plain_text.index("<think>\n\n</think>")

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
    tiny_conv = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": "hi"},
    ]
    tiny_text = strip_turn_sep(render(tiny_cfg, tiny_conv, False), ["</s>"], "</s>")
    tiny_s1 = tiny_text.index("yo</s>")
    tiny_s2 = tiny_text.rindex("hi</s>")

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
    mistral_conv = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "done"},
    ]
    mistral_text = strip_turn_sep(render(mistral_cfg, mistral_conv, False), ["</s>"], "</s>")
    m_s1 = mistral_text.index(" yo</s>")
    m_s2 = mistral_text.index(" done</s>")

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
    conv4 = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    l3_text = strip_turn_sep(render(llama3_cfg, conv4, False), ["<|eot_id|>"], "<|end_of_text|>")
    l3_s1 = l3_text.index("yo<|eot_id|>")
    l3_s2 = l3_text.index("b<|eot_id|>")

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
    cm_text = strip_turn_sep(render(chatml_cfg, conv4, False), ["<|im_end|>"], "<|im_end|>")
    cm_s1 = cm_text.index("yo<|im_end|>")
    cm_s2 = cm_text.index("b<|im_end|>")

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
    p3_text = strip_turn_sep(render(phi3_cfg, conv4, False), ["<|end|>", "<|endoftext|>"], "<|endoftext|>")
    p3_s1 = p3_text.index("yo<|end|>")
    p3_s2 = p3_text.index("b<|end|>")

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
    ds_text = strip_turn_sep(render(ds_cfg, conv4, False), ["<|EOT|>"], "</s>")
    ds_s1 = ds_text.index("\nyo\n<|EOT|>")
    ds_s2 = ds_text.index("\nb\n<|EOT|>")

    cases = [
        build_case(
            "qwen3_think",
            qwen3_tok,
            qwen3_cfg,
            ["<|im_end|>"],
            "Be brief.",
            "2+2?",
            "<think>\n2+2=4\n</think>\n\n4",
            q3_think_conv,
            [(a1_s, a1_s + len("2<|im_end|>")), (a2_s, len(q3_think_text))],
        ),
        build_case(
            "qwen3_plain",
            qwen3_tok,
            qwen3_cfg,
            ["<|im_end|>"],
            None,
            "hi",
            "ok",
            q3_plain_conv,
            [(q3_plain_s, len(q3_plain_text))],
        ),
        build_case(
            "tinyllama_zephyr_sp",
            make_metaspace_tokenizer(),
            tiny_cfg,
            ["</s>"],
            "sys",
            "hi",
            "yo",
            tiny_conv,
            [(tiny_s1, tiny_s1 + len("yo</s>")), (tiny_s2, len(tiny_text))],
        ),
        build_case(
            "mistral_sys",
            mistral_tok,
            mistral_cfg,
            ["</s>"],
            "Be brief.",
            "hi",
            "yo",
            mistral_conv,
            [(m_s1, m_s1 + len(" yo</s>")), (m_s2, len(mistral_text))],
        ),
        build_case(
            "llama3",
            llama3_tok,
            llama3_cfg,
            ["<|eot_id|>"],
            "Be brief.",
            "hi",
            "yo",
            conv4,
            [(l3_s1, l3_s1 + len("yo<|eot_id|>")), (l3_s2, len(l3_text))],
        ),
        build_case(
            "chatml_bos",
            chatml_tok,
            chatml_cfg,
            ["<|im_end|>"],
            None,
            "hi",
            "yo",
            conv4,
            [(cm_s1, cm_s1 + len("yo<|im_end|>")), (cm_s2, len(cm_text))],
        ),
        build_case(
            "phi3",
            phi3_tok,
            phi3_cfg,
            ["<|end|>", "<|endoftext|>"],
            None,
            "hi",
            "yo",
            conv4,
            [(p3_s1, p3_s1 + len("yo<|end|>")), (p3_s2, len(p3_text))],
        ),
        build_case(
            "deepseek_coder",
            ds_tok,
            ds_cfg,
            ["<|EOT|>"],
            None,
            "hi",
            "yo",
            conv4,
            [(ds_s1, ds_s1 + len("\nyo\n<|EOT|>")), (ds_s2, len(ds_text))],
        ),
    ]

    sys.stdout.write('{"cases":[\n')
    for idx, case in enumerate(cases):
        sep = "," if idx + 1 < len(cases) else ""
        sys.stdout.write(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + sep + "\n")
    sys.stdout.write("]}\n")


if __name__ == "__main__":
    main()
