#!/usr/bin/env python3
"""Shared held-out token cross-entropy evaluator for Ferrotensor and comparison tools.

Evaluates a base model (optionally with a Hugging Face PEFT adapter directory or
a Ferrotensor native `lora_adapters.safetensors` file) on a held-out SFT JSONL
file (such as the 256 held-out rows of S1/S4 or the 64 held-out rows of S2).

Formatting, template detection, response-only masking, and token-weighted mean
cross-entropy follow `ferrotensor_trainer::build_sft_example` and
`ferrotensor eval` so adapters trained by Ferrotensor, Unsloth, and
PyTorch + PEFT are scored identically. Both native and PEFT adapters are merged
in FP32 before any optional cast to reduced precision, and supervised cross-entropy
is evaluated on selected supervised positions only on CPU float64 so masked
positions cannot contaminate the sum and MPS backends stay supported.

Example:

    python3 benchmarks/workloads/eval_heldout.py \\
        --model data/models/SmolLM2-135M \\
        --adapter runs/s1/peft \\
        --data data/workloads/s1/heldout.jsonl \\
        --seq-len 512 --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

_CHAT_MARKERS = (
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|begin_of_text|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|assistant|>",
    "<|user|>",
    "<|system|>",
    "<|end|>",
    "[/INST]",
    "[INST]",
    "<s>",
    "</s>",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant {token!r} is not allowed")


def _parse_json_strict(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_object,
    )


def _load_json_file(path: Path) -> Any:
    return _parse_json_strict(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fingerprint_directory(directory: Path, suffixes: tuple[str, ...]) -> str:
    entries: list[list[str]] = []
    for item in sorted(directory.rglob("*")):
        if not item.is_file():
            continue
        if suffixes and item.suffix not in suffixes:
            continue
        rel = item.relative_to(directory).as_posix()
        entries.append([rel, sha256_file(item)])
    canonical = json.dumps(
        entries,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def load_sft_rows(path: Path) -> list[dict[str, Any]]:
    """Load SFT rows `{prompt, response, system?}` using physical newline splitting."""
    raw_text = path.read_text(encoding="utf-8-sig")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.strip()
    if not stripped:
        return []
    if stripped[0] == "[":
        try:
            raw = _parse_json_strict(stripped)
        except ValueError as exc:
            raise ValueError(f"{path.name}: invalid JSON: {exc}") from exc
        if not isinstance(raw, list):
            raise ValueError(f"{path.name}: expected a JSON array")
        indexed_items = list(enumerate(raw))
    else:
        indexed_items = []
        for line_no, raw_line in enumerate(normalized.split("\n"), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                indexed_items.append((line_no - 1, _parse_json_strict(line)))
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc

    rows: list[dict[str, Any]] = []
    for idx, item in indexed_items:
        if not isinstance(item, dict) or "prompt" not in item or "response" not in item:
            raise ValueError(
                f"{path.name}: row {idx} must be an object with 'prompt' and 'response'"
            )
        for field in ("prompt", "response"):
            value = item[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{path.name}: row {idx} field {field!r} must be a non-empty string"
                )
        system = item.get("system")
        if system is not None and not isinstance(system, str):
            raise ValueError(
                f"{path.name}: row {idx} field 'system' must be a string or null"
            )
        rows.append(
            {
                "prompt": item["prompt"],
                "response": item["response"],
                "system": system,
            }
        )
    return rows


def _extract_declared_token_string(cfg: dict[str, Any], key: str) -> str | None:
    raw = cfg.get(key)
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw if raw else None
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str) and content:
            return content
        raise ValueError(f"tokenizer_config.json field {key!r} has invalid content")
    raise ValueError(f"tokenizer_config.json field {key!r} must be a string, object, or null")


def _resolve_declared_special_id(
    tok_cfg: dict[str, Any] | None,
    model_cfg: dict[str, Any] | None,
    vocab: dict[str, int],
    kind: str,
) -> int | None:
    """Resolve declared BOS or EOS token ID from tokenizer_config.json or config.json."""
    vocab_ids = set(vocab.values())
    tok_key = f"{kind}_token"
    id_key = f"{kind}_token_id"

    if tok_cfg is not None:
        tok_str = _extract_declared_token_string(tok_cfg, tok_key)
        if tok_str is not None:
            if tok_str not in vocab:
                raise ValueError(
                    f"declared {tok_key} {tok_str!r} is not in tokenizer vocabulary"
                )
            return int(vocab[tok_str])

    if model_cfg is not None and model_cfg.get(id_key) is not None:
        raw_id = model_cfg[id_key]
        if _is_int(raw_id):
            if raw_id not in vocab_ids:
                raise ValueError(
                    f"declared {id_key} {raw_id} is not in tokenizer vocabulary"
                )
            return int(raw_id)
        if (
            kind == "eos"
            and isinstance(raw_id, list)
            and raw_id
            and all(_is_int(v) and v in vocab_ids for v in raw_id)
        ):
            return int(raw_id[0])
        raise ValueError(
            f"declared {id_key} {raw_id!r} in config.json is invalid or absent from vocabulary"
        )

    return None


def _encode_plain_vocab(
    vocab: dict[str, int],
    text: str,
    add_special_tokens: bool,
    bos_token_id: int | None,
) -> list[int]:
    """Minimal fallback encoder with explicit special-marker splitting."""
    ids: list[int] = [bos_token_id] if (add_special_tokens and bos_token_id is not None) else []
    unk_id = vocab.get("<unk>", 0)

    present_markers = sorted((m for m in _CHAT_MARKERS if m in vocab), key=len, reverse=True)

    def encode_segment(segment: str) -> None:
        for word in segment.split():
            if word in vocab:
                ids.append(vocab[word])
            elif f"\u0120{word}" in vocab:
                ids.append(vocab[f"\u0120{word}"])
            else:
                for ch in word:
                    ids.append(vocab.get(ch, unk_id))

    if not present_markers:
        encode_segment(text)
        return ids

    marker_re = re.compile("|".join(re.escape(m) for m in present_markers))
    pos = 0
    for match in marker_re.finditer(text):
        if match.start() > pos:
            encode_segment(text[pos : match.start()])
        ids.append(vocab[match.group(0)])
        pos = match.end()
    if pos < len(text):
        encode_segment(text[pos:])
    return ids


def load_tokenizer_bundle(model_or_tok_path: Path) -> dict[str, Any]:
    """Load `tokenizer.json`, disable padding/truncation, and detect its chat template."""
    tok_path = (
        model_or_tok_path / "tokenizer.json"
        if model_or_tok_path.is_dir()
        else model_or_tok_path
    )
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found at {tok_path}")

    raw_json = _load_json_file(tok_path)
    if not isinstance(raw_json, dict):
        raise ValueError(f"{tok_path.name}: expected a JSON object")
    model_section = raw_json.get("model", {})
    if not isinstance(model_section, dict):
        raise ValueError(f"{tok_path.name}: 'model' section must be a JSON object")
    model_kind = model_section.get("type")

    tok_cfg_path = tok_path.parent / "tokenizer_config.json"
    tok_cfg: dict[str, Any] | None = None
    if tok_cfg_path.is_file():
        loaded_tok_cfg = _load_json_file(tok_cfg_path)
        if not isinstance(loaded_tok_cfg, dict):
            raise ValueError(f"{tok_cfg_path.name}: expected a JSON object")
        tok_cfg = loaded_tok_cfg

    model_cfg_path = tok_path.parent / "config.json"
    model_cfg: dict[str, Any] | None = None
    if model_cfg_path.is_file():
        loaded_model_cfg = _load_json_file(model_cfg_path)
        if not isinstance(loaded_model_cfg, dict):
            raise ValueError(f"{model_cfg_path.name}: expected a JSON object")
        model_cfg = loaded_model_cfg

    hf_tok = None
    tokenizer_lib_version: str | None = None
    vocab: dict[str, int] = {}
    if model_kind is None and isinstance(model_section.get("vocab"), dict):
        vocab = {str(k): int(v) for k, v in model_section["vocab"].items()}
        for added in raw_json.get("added_tokens", []):
            if isinstance(added, dict) and "content" in added and "id" in added:
                vocab[str(added["content"])] = int(added["id"])
    else:
        try:
            import tokenizers
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "the `tokenizers` package is required to load this tokenizer.json"
            ) from exc
        tokenizer_lib_version = getattr(tokenizers, "__version__", None)
        hf_tok = HFTokenizer.from_file(str(tok_path))
        hf_tok.no_padding()
        hf_tok.no_truncation()
        vocab = hf_tok.get_vocab(with_added_tokens=True)

    bos_id = _resolve_declared_special_id(tok_cfg, model_cfg, vocab, "bos")
    if bos_id is None:
        for candidate in ("<|im_start|>", "<s>", "<|begin_of_text|>"):
            if candidate in vocab:
                bos_id = int(vocab[candidate])
                break

    eos_id = _resolve_declared_special_id(tok_cfg, model_cfg, vocab, "eos")
    if eos_id is None:
        for candidate in ("<|im_end|>", "<|eot_id|>", "</s>", "<|endoftext|>"):
            if candidate in vocab:
                eos_id = int(vocab[candidate])
                break

    def encode_text(text: str, add_special_tokens: bool = False) -> list[int]:
        if hf_tok is not None:
            return list(hf_tok.encode(text, add_special_tokens=add_special_tokens).ids)
        return _encode_plain_vocab(vocab, text, add_special_tokens, bos_id)

    detected = detect_chat_template(vocab, hf_tok is not None, encode_text)
    stop_token_map = {
        "ChatML": "<|im_end|>",
        "Llama 3": "<|eot_id|>",
        "Zephyr": "</s>",
        "Mistral": "</s>",
    }
    if detected is not None:
        marker = stop_token_map[detected]
        if marker not in vocab:
            raise ValueError(
                f"detected template {detected!r} is missing required stop token {marker!r}"
            )
        stop_id: int | None = int(vocab[marker])
    else:
        stop_id = eos_id

    return {
        "vocab": vocab,
        "encode": encode_text,
        "has_hf_tokenizer": hf_tok is not None,
        "tokenizer_path": tok_path,
        "tokenizer_sha256": sha256_file(tok_path),
        "tokenizer_config_sha256": (
            sha256_file(tok_cfg_path) if tok_cfg_path.is_file() else None
        ),
        "config_sha256": (
            sha256_file(model_cfg_path) if model_cfg_path.is_file() else None
        ),
        "tokenizer_lib_version": tokenizer_lib_version,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "stop_token_id": stop_id,
        "detected_template": detected,
        "chat_template": detected,
        "chat_template_fallback": False,
    }


def detect_chat_template(
    vocab: dict[str, int],
    has_hf_tokenizer: bool,
    encode_fn: Any,
) -> str | None:
    """Detect ChatML, Llama 3, Zephyr, or Mistral with atomic marker verification."""

    def has_atomic_marker(token: str) -> bool:
        if token not in vocab:
            return False
        return encode_fn(token, False) == [vocab[token]]

    if has_atomic_marker("<|im_start|>") and has_atomic_marker("<|im_end|>"):
        return "ChatML"

    def has_marker(token: str) -> bool:
        if not has_hf_tokenizer or token not in vocab:
            return False
        return encode_fn(token, False) == [vocab[token]]

    if (
        has_marker("<|begin_of_text|>")
        and has_marker("<|start_header_id|>")
        and has_marker("<|end_header_id|>")
        and has_marker("<|eot_id|>")
    ):
        return "Llama 3"
    if (
        has_marker("<|user|>")
        and has_marker("<|assistant|>")
        and has_marker("<s>")
        and has_marker("</s>")
        and "<|end|>" not in vocab
    ):
        return "Zephyr"
    if (
        has_marker("[INST]")
        and has_marker("[/INST]")
        and has_marker("<s>")
        and has_marker("</s>")
    ):
        return "Mistral"
    return None


def format_chat_prompt(template: str, prompt: str, system: str | None) -> str:
    """Format a single user turn (with optional system turn) for `template`."""
    messages: list[tuple[str, str]] = []
    if system is not None:
        messages.append(("system", system))
    messages.append(("user", prompt))

    if template == "ChatML":
        out = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in messages)
        return out + "<|im_start|>assistant\n"
    if template == "Llama 3":
        out = "".join(
            f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"
            for role, text in messages
        )
        return out + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    if template == "Zephyr":
        out = "".join(f"<|{role}|>\n{text}</s>\n" for role, text in messages)
        return out + "<|assistant|>\n"
    if template == "Mistral":
        if system is not None:
            return f"[INST] {system}\n\n{prompt}[/INST]"
        return f"[INST] {prompt}[/INST]"
    raise ValueError(f"unsupported chat template: {template!r}")


def sft_example_from_tokens(
    prompt_tokens: list[int],
    response_tokens: list[int],
    max_len: int,
) -> tuple[list[int], list[int], list[int]] | None:
    """Build `(input_ids, target_ids, loss_mask)` matching `ferrotensor_trainer`."""
    if not prompt_tokens or not response_tokens:
        return None
    if max_len < 2 or len(prompt_tokens) > max_len:
        return None

    full = prompt_tokens + response_tokens
    input_ids = full[:-1]
    target_ids = full[1:]
    loss_mask = [0] * len(target_ids)
    for idx in range(len(prompt_tokens) - 1, len(target_ids)):
        loss_mask[idx] = 1

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        target_ids = target_ids[:max_len]
        loss_mask = loss_mask[:max_len]

    if len(input_ids) < 2 or 1 not in loss_mask:
        return None
    return input_ids, target_ids, loss_mask


def build_sft_example(
    tokenizer_bundle: dict[str, Any],
    prompt: str,
    response: str,
    system: str | None,
    max_len: int,
    use_chat_template: bool = True,
    allow_chatml_fallback: bool = False,
) -> tuple[list[int], list[int], list[int]] | None:
    """Tokenize one SFT row with explicit BOS/EOS control and no stop-only targets."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty string")

    encode_fn = tokenizer_bundle["encode"]
    bos_id = tokenizer_bundle["bos_token_id"]

    if use_chat_template:
        detected = tokenizer_bundle["detected_template"]
        if detected is None:
            if not allow_chatml_fallback:
                raise ValueError(
                    "unsupported chat template; pass --allow-chatml-fallback to match "
                    "default ChatML formatting or use --no-chat-template"
                )
            template = "ChatML"
            stop_id = tokenizer_bundle["vocab"].get(
                "<|im_end|>", tokenizer_bundle["eos_token_id"]
            )
        else:
            template = detected
            stop_id = tokenizer_bundle["stop_token_id"]

        if stop_id is None:
            raise ValueError(
                f"cannot determine stop token ID for chat template {template!r}"
            )

        formatted = format_chat_prompt(template, prompt, system)
        # Always encode without implicit post-processor special tokens so an
        # unexpected trailing EOS cannot corrupt the prompt/response boundary.
        prompt_tokens = encode_fn(formatted, False)
        if template != "ChatML" and bos_id is not None and (
            not prompt_tokens or prompt_tokens[0] != bos_id
        ):
            prompt_tokens = [bos_id] + prompt_tokens

        reply_text = f" {response}" if detected == "Mistral" else response
        content_tokens = encode_fn(reply_text, False)
        if not content_tokens:
            return None
        response_tokens = content_tokens + [stop_id]
    else:
        prompt_tokens = encode_fn(prompt, False)
        if bos_id is not None and (not prompt_tokens or prompt_tokens[0] != bos_id):
            prompt_tokens = [bos_id] + prompt_tokens
        content_tokens = encode_fn(response, False)
        if not content_tokens:
            return None
        response_tokens = content_tokens

    return sft_example_from_tokens(prompt_tokens, response_tokens, max_len)


def compute_masked_nll_pure(
    logits_rows: list[list[float]],
    target_ids: list[int],
    loss_mask: list[int],
) -> tuple[float, int]:
    """Cancellation-free pure-Python float64 reference for masked token NLL sum and count."""
    if not (len(logits_rows) == len(target_ids) == len(loss_mask)):
        raise ValueError("logits_rows, target_ids, and loss_mask must have the same length")
    total_nll = 0.0
    total_tokens = 0
    for row, target, keep in zip(logits_rows, target_ids, loss_mask):
        if not keep:
            continue
        if not row:
            raise ValueError("logits row must be non-empty")
        if not all(math.isfinite(v) for v in row):
            raise ValueError("non-finite logits at supervised response position")
        max_logit = max(row)
        nll_i = (max_logit - row[target]) + math.log(
            math.fsum(math.exp(v - max_logit) for v in row)
        )
        if not math.isfinite(nll_i):
            raise ValueError("non-finite supervised cross-entropy")
        total_nll += nll_i
        if not math.isfinite(total_nll):
            raise ValueError("non-finite accumulated cross-entropy")
        total_tokens += 1
    return total_nll, total_tokens


def compute_masked_nll_torch(
    logits: Any,
    targets: Any,
    mask: Any,
    chunk_size: int = 256,
) -> tuple[float, int]:
    """Compute exact masked token NLL sum in CPU float64 on supervised positions only."""
    import torch
    import torch.nn.functional as F

    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    keep = mask.bool()
    total_tokens = int(keep.sum().item())
    if total_tokens == 0:
        return 0.0, 0

    # Select supervised positions BEFORE casting/cross-entropy so masked NaN/Inf
    # logits never contaminate the loss, peak memory stays bounded, and MPS
    # never executes unsupported float64 ops.
    selected_logits = logits[keep]
    selected_targets = targets[keep]

    chunk_sums: list[float] = []
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        chunk_logits = selected_logits[start:end].detach().cpu().double()
        chunk_targets = selected_targets[start:end].detach().cpu().long()
        if not bool(torch.isfinite(chunk_logits).all().item()):
            raise ValueError("non-finite logits at supervised response position")
        nll = F.cross_entropy(chunk_logits, chunk_targets, reduction="none")
        if not bool(torch.isfinite(nll).all().item()):
            raise ValueError("non-finite supervised cross-entropy")
        chunk_sum = float(nll.sum().item())
        if not math.isfinite(chunk_sum):
            raise ValueError("non-finite supervised cross-entropy sum")
        chunk_sums.append(chunk_sum)

    total_nll = math.fsum(chunk_sums)
    if not math.isfinite(total_nll):
        raise ValueError("non-finite accumulated cross-entropy")
    return total_nll, total_tokens


def _resolve_submodule(model: Any, dotted_path: str) -> Any:
    current = model
    for part in dotted_path.split("."):
        if part.isdigit():
            current = current[int(part)]
        else:
            current = getattr(current, part)
    return current


def _parse_scaling_mode(meta: dict[str, str]) -> str:
    scaling_mode: str | None = None
    if "scaling_mode" in meta:
        raw_mode = meta["scaling_mode"].strip().lower()
        if raw_mode not in {"lora", "rslora"}:
            raise ValueError(
                f"unsupported scaling_mode {meta['scaling_mode']!r}; expected 'lora' or 'rslora'"
            )
        scaling_mode = raw_mode

    use_rslora: bool | None = None
    if "use_rslora" in meta:
        raw_flag = meta["use_rslora"].strip().lower()
        if raw_flag in {"true", "1"}:
            use_rslora = True
        elif raw_flag in {"false", "0"}:
            use_rslora = False
        else:
            raise ValueError(
                f"invalid use_rslora metadata {meta['use_rslora']!r}; expected boolean"
            )

    if scaling_mode is not None and use_rslora is not None:
        if (scaling_mode == "rslora") != use_rslora:
            raise ValueError(
                "conflicting scaling_mode and use_rslora metadata in native adapter"
            )
    if scaling_mode is not None:
        return scaling_mode
    if use_rslora is True:
        return "rslora"
    return "lora"


def apply_ferrotensor_lora(model: Any, adapter_file: Path) -> dict[str, Any]:
    """Transactionally merge a Ferrotensor native `lora_adapters.safetensors` file.

    Ferrotensor stores `lora_A` as `[in, rank]` and `lora_B` as `[rank, out]`,
    computing `x @ W^T + scale * (x @ A) @ B` where `scale` is `alpha / rank`
    for conventional LoRA or `alpha / sqrt(rank)` for rsLoRA. On standard
    `torch.nn.Linear` `[out, in]` weights, the update is
    `W <- W + scale * (B^T @ A^T)`.

    All metadata, pairs, ranks, alphas, target module types, and shapes are
    validated completely before ANY model weight is mutated.
    """
    import torch
    from safetensors import safe_open

    tensors: dict[str, Any] = {}
    with safe_open(str(adapter_file), framework="pt", device="cpu") as fh:
        meta = fh.metadata() or {}
        for key in fh.keys():
            tensors[key] = fh.get_tensor(key)

    if meta.get("trained_modules"):
        raise ValueError(
            f"{adapter_file.name}: holds trained base weights, not LoRA adapters"
        )
    if meta.get("pissa_base"):
        raise ValueError(
            f"{adapter_file.name}: PiSSA adapters require residual base weights; merge first"
        )

    scaling_mode = _parse_scaling_mode(meta)

    meta_rank: int | None = None
    if "rank" in meta:
        try:
            meta_rank = int(meta["rank"])
        except ValueError as exc:
            raise ValueError(
                f"{adapter_file.name}: invalid rank metadata {meta['rank']!r}"
            ) from exc
        if meta_rank <= 0:
            raise ValueError(
                f"{adapter_file.name}: LoRA rank must be positive, got {meta_rank}"
            )

    meta_alpha: float | None = None
    if "alpha" in meta:
        try:
            meta_alpha = float(meta["alpha"])
        except ValueError as exc:
            raise ValueError(
                f"{adapter_file.name}: invalid alpha metadata {meta['alpha']!r}"
            ) from exc
        if not math.isfinite(meta_alpha):
            raise ValueError(
                f"{adapter_file.name}: LoRA alpha must be finite, got {meta_alpha!r}"
            )

    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in tensors.items():
        if key.endswith(".lora_A.weight"):
            mod_path = key[: -len(".lora_A.weight")]
            pairs.setdefault(mod_path, {})["A"] = tensor
        elif key.endswith(".lora_B.weight"):
            mod_path = key[: -len(".lora_B.weight")]
            pairs.setdefault(mod_path, {})["B"] = tensor
        else:
            raise ValueError(f"{adapter_file.name}: unexpected tensor key {key!r}")

    if not pairs:
        raise ValueError(f"{adapter_file.name}: contains no LoRA adapter tensors")

    # Phase 1: Validate every target module, tensor pair, and delta before mutation.
    pending: list[tuple[Any, Any]] = []
    seen_weight_ids: set[int] = set()
    observed_ranks: set[int] = set()

    for mod_path, ab in sorted(pairs.items()):
        if "A" not in ab or "B" not in ab:
            raise ValueError(
                f"{adapter_file.name}: incomplete LoRA pair for {mod_path!r}"
            )
        a_mat = ab["A"].float()
        b_mat = ab["B"].float()
        if a_mat.ndim != 2 or b_mat.ndim != 2 or a_mat.shape[1] != b_mat.shape[0]:
            raise ValueError(
                f"{adapter_file.name}: incompatible LoRA shapes for {mod_path!r}: "
                f"A={tuple(a_mat.shape)}, B={tuple(b_mat.shape)}"
            )
        rank = int(a_mat.shape[1])
        if rank <= 0:
            raise ValueError(
                f"{adapter_file.name}: LoRA rank must be positive for {mod_path!r}, got {rank}"
            )
        if meta_rank is not None and meta_rank != rank:
            raise ValueError(
                f"{adapter_file.name}: rank mismatch for {mod_path!r} "
                f"(metadata {meta_rank}, tensor {rank})"
            )
        if not bool(torch.isfinite(a_mat).all().item()) or not bool(
            torch.isfinite(b_mat).all().item()
        ):
            raise ValueError(
                f"{adapter_file.name}: non-finite LoRA tensor values for {mod_path!r}"
            )

        alpha = meta_alpha if meta_alpha is not None else float(rank)
        if not math.isfinite(alpha):
            raise ValueError(
                f"{adapter_file.name}: LoRA alpha must be finite for {mod_path!r}"
            )
        denom = math.sqrt(float(rank)) if scaling_mode == "rslora" else float(rank)
        scale = alpha / denom
        if not math.isfinite(scale):
            raise ValueError(
                f"{adapter_file.name}: LoRA scale must be finite for {mod_path!r}"
            )

        try:
            module = _resolve_submodule(model, mod_path)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(
                f"{adapter_file.name}: target module {mod_path!r} not found"
            ) from exc

        if type(module) is not torch.nn.Linear:
            raise ValueError(
                f"{adapter_file.name}: target module {mod_path!r} must be a standard "
                f"torch.nn.Linear, got {type(module).__name__}"
            )

        weight = module.weight
        if id(weight) in seen_weight_ids:
            raise ValueError(
                f"{adapter_file.name}: duplicate target weight alias for {mod_path!r}"
            )
        seen_weight_ids.add(id(weight))

        delta = (b_mat.t() @ a_mat.t()) * scale
        if tuple(delta.shape) != tuple(weight.shape):
            raise ValueError(
                f"{adapter_file.name}: delta shape {tuple(delta.shape)} does not match "
                f"{mod_path}.weight shape {tuple(weight.shape)}"
            )
        if not bool(torch.isfinite(delta).all().item()):
            raise ValueError(
                f"{adapter_file.name}: non-finite merged delta for {mod_path!r}"
            )

        observed_ranks.add(rank)
        pending.append((weight, delta))

    # Phase 2: Commit all validated updates.
    with torch.no_grad():
        for weight, delta in pending:
            if weight.dtype == torch.float32:
                weight.data.add_(delta.to(device=weight.device, dtype=torch.float32))
            else:
                merged = weight.detach().float() + delta.to(
                    device=weight.device, dtype=torch.float32
                )
                weight.data.copy_(merged.to(dtype=weight.dtype))

    resolved_rank: int | list[int] | None
    if meta_rank is not None:
        resolved_rank = meta_rank
    elif len(observed_ranks) == 1:
        resolved_rank = next(iter(observed_ranks))
    else:
        resolved_rank = sorted(observed_ranks)

    return {
        "adapter_kind": "ferrotensor",
        "modules_merged": len(pending),
        "rank": resolved_rank,
        "alpha": meta_alpha,
        "scaling_mode": scaling_mode,
        "adapter_sha256": sha256_file(adapter_file),
    }


def _resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(name: str) -> Any:
    import torch

    return {"f32": torch.float32, "bf16": torch.bfloat16, "f16": torch.float16}[name]


def _load_pretrained_with_dtype(model_path: str | Path, dtype: Any) -> Any:
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(str(model_path), dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=dtype)


def load_model_with_optional_adapter(
    model_path: str | Path,
    adapter_path: Path | None,
    device: str,
    dtype_name: str,
) -> tuple[Any, str, dict[str, Any]]:
    """Load base causal LM and merge any PEFT or native adapter in FP32 before casting."""
    import torch

    target_dtype = _resolve_dtype(dtype_name)
    adapter_kind = "none"
    adapter_info: dict[str, Any] = {
        "adapter_sha256": None,
        "adapter_merge_dtype": None,
        "adapter_scaling_mode": None,
        "adapter_rank": None,
        "adapter_alpha": None,
        "adapter_modules_merged": None,
    }

    if adapter_path is None:
        model = _load_pretrained_with_dtype(model_path, target_dtype)
    else:
        # Common FP32 adapter merge policy so native and PEFT follow identical math.
        model = _load_pretrained_with_dtype(model_path, torch.float32)
        if adapter_path.is_dir() and (adapter_path / "adapter_config.json").is_file():
            from peft import PeftModel

            peft_cfg = _load_json_file(adapter_path / "adapter_config.json")
            if not isinstance(peft_cfg, dict):
                raise ValueError("adapter_config.json must be a JSON object")
            peft_model = PeftModel.from_pretrained(model, str(adapter_path))
            model = peft_model.merge_and_unload()
            adapter_kind = "peft"
            adapter_info = {
                "adapter_sha256": _fingerprint_directory(
                    adapter_path, (".json", ".safetensors", ".bin")
                ),
                "adapter_merge_dtype": "f32",
                "adapter_scaling_mode": (
                    "rslora" if bool(peft_cfg.get("use_rslora", False)) else "lora"
                ),
                "adapter_rank": peft_cfg.get("r"),
                "adapter_alpha": peft_cfg.get("lora_alpha"),
                "adapter_modules_merged": None,
            }
        elif adapter_path.is_file() and adapter_path.suffix == ".safetensors":
            native_meta = apply_ferrotensor_lora(model, adapter_path)
            adapter_kind = "ferrotensor"
            adapter_info = {
                "adapter_sha256": native_meta["adapter_sha256"],
                "adapter_merge_dtype": "f32",
                "adapter_scaling_mode": native_meta["scaling_mode"],
                "adapter_rank": native_meta["rank"],
                "adapter_alpha": native_meta["alpha"],
                "adapter_modules_merged": native_meta["modules_merged"],
            }
        else:
            raise ValueError(
                f"unsupported adapter path {adapter_path}: expected a PEFT directory "
                f"containing adapter_config.json or a Ferrotensor .safetensors file"
            )

        if target_dtype != torch.float32:
            model = model.to(dtype=target_dtype)

    model = model.to(device)
    model.eval()
    return model, adapter_kind, adapter_info


def _forward_logits(model: Any, input_ids: Any, attention_mask: Any) -> Any:
    try:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    except TypeError as exc:
        if "use_cache" not in str(exc):
            raise
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    return outputs.logits


def evaluate_examples(
    model: Any,
    examples: list[tuple[list[int], list[int], list[int]]],
    device: str,
    dtype_name: str = "f32",
    batch_size: int = 1,
) -> dict[str, Any]:
    """Compute exact token-weighted mean cross-entropy loss over SFT examples."""
    import torch

    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError("batch_size must be an integer >= 1")
    if not examples:
        raise ValueError("no valid examples to evaluate")

    dtype = _resolve_dtype(dtype_name)
    use_autocast = dtype != torch.float32 and device in {"cuda", "cpu"}
    batch_nlls: list[float] = []
    total_tokens = 0

    model.eval()
    ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad()
    with ctx:
        for start in range(0, len(examples), batch_size):
            chunk = examples[start : start + batch_size]
            max_seq = max(len(ex[0]) for ex in chunk)
            bsz = len(chunk)
            input_ids = torch.zeros((bsz, max_seq), dtype=torch.long)
            attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long)
            targets = torch.zeros((bsz, max_seq), dtype=torch.long)
            loss_mask = torch.zeros((bsz, max_seq), dtype=torch.long)

            for i, (inp, tgt, msk) in enumerate(chunk):
                seq_n = len(inp)
                input_ids[i, :seq_n] = torch.tensor(inp, dtype=torch.long)
                attention_mask[i, :seq_n] = 1
                targets[i, :seq_n] = torch.tensor(tgt, dtype=torch.long)
                loss_mask[i, :seq_n] = torch.tensor(msk, dtype=torch.long)

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)
            loss_mask = loss_mask.to(device)

            if use_autocast:
                with torch.autocast(device_type=device, dtype=dtype):
                    logits = _forward_logits(model, input_ids, attention_mask)
            else:
                logits = _forward_logits(model, input_ids, attention_mask)

            batch_nll, batch_tokens = compute_masked_nll_torch(logits, targets, loss_mask)
            del logits
            if not math.isfinite(batch_nll):
                raise ValueError("non-finite supervised cross-entropy")
            batch_nlls.append(batch_nll)
            total_tokens += batch_tokens

    if total_tokens == 0:
        raise ValueError("evaluated examples contained zero supervised response tokens")

    total_nll = math.fsum(batch_nlls)
    if not math.isfinite(total_nll):
        raise ValueError("non-finite total supervised cross-entropy")

    mean_loss = total_nll / float(total_tokens)
    if not math.isfinite(mean_loss):
        raise ValueError("non-finite mean supervised cross-entropy")

    try:
        ppl_val = math.exp(mean_loss)
    except OverflowError:
        perplexity: float | None = None
        perplexity_overflow = True
    else:
        if math.isfinite(ppl_val):
            perplexity = ppl_val
            perplexity_overflow = False
        else:
            perplexity = None
            perplexity_overflow = True

    return {
        "examples_evaluated": len(examples),
        "response_tokens": total_tokens,
        "total_nll": total_nll,
        "mean_loss": mean_loss,
        "perplexity": perplexity,
        "perplexity_overflow": perplexity_overflow,
    }


def evaluate_heldout(
    model_path: str | Path,
    data_path: Path,
    adapter_path: Path | None = None,
    seq_len: int = 512,
    batch_size: int = 1,
    dtype_name: str = "f32",
    device_name: str = "auto",
    use_chat_template: bool = True,
    max_samples: int | None = None,
    model_revision: str | None = None,
    allow_chatml_fallback: bool = False,
) -> dict[str, Any]:
    """End-to-end held-out evaluation returning a structured metrics dictionary."""
    if not _is_int(seq_len) or seq_len < 2:
        raise ValueError(f"seq_len must be an integer >= 2, got {seq_len!r}")
    if not _is_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if max_samples is not None and (not _is_int(max_samples) or max_samples < 1):
        raise ValueError(f"max_samples must be an integer >= 1 or None, got {max_samples!r}")
    if model_revision is not None and (
        not isinstance(model_revision, str) or not model_revision.strip()
    ):
        raise ValueError("model_revision must be a non-empty string or None")

    model_dir = Path(model_path)
    resolved_revision = model_revision
    if not model_dir.is_dir():
        from huggingface_hub import snapshot_download

        model_dir = Path(
            snapshot_download(
                str(model_path),
                revision=model_revision,
                allow_patterns=["*.json", "*.safetensors"],
            )
        )
        if resolved_revision is None and "snapshots" in model_dir.parts:
            resolved_revision = model_dir.name

    tokenizer_bundle = load_tokenizer_bundle(model_dir)
    chat_template_fallback = False
    effective_template = "none"
    if use_chat_template:
        if tokenizer_bundle["detected_template"] is None:
            if not allow_chatml_fallback:
                raise ValueError(
                    "unsupported chat template; pass --allow-chatml-fallback to match "
                    "default ChatML formatting or use --no-chat-template"
                )
            chat_template_fallback = True
            effective_template = "ChatML"
        else:
            effective_template = tokenizer_bundle["detected_template"]

    rows = load_sft_rows(data_path)
    if max_samples is not None:
        rows = rows[:max_samples]

    examples: list[tuple[list[int], list[int], list[int]]] = []
    skipped = 0
    for row in rows:
        ex = build_sft_example(
            tokenizer_bundle,
            row["prompt"],
            row["response"],
            row.get("system"),
            max_len=seq_len,
            use_chat_template=use_chat_template,
            allow_chatml_fallback=allow_chatml_fallback,
        )
        if ex is None:
            skipped += 1
        else:
            examples.append(ex)

    device = _resolve_device(device_name)
    model, adapter_kind, adapter_info = load_model_with_optional_adapter(
        model_dir, adapter_path, device, dtype_name
    )
    metrics = evaluate_examples(
        model,
        examples,
        device=device,
        dtype_name=dtype_name,
        batch_size=batch_size,
    )
    metrics.update(
        {
            "examples_total": len(rows),
            "examples_skipped": skipped,
            "max_samples": max_samples,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "dtype": dtype_name,
            "device": device,
            "model_revision": resolved_revision,
            "model_sha256": _fingerprint_directory(model_dir, (".json", ".safetensors")),
            "tokenizer_sha256": tokenizer_bundle["tokenizer_sha256"],
            "tokenizer_config_sha256": tokenizer_bundle["tokenizer_config_sha256"],
            "model_config_sha256": tokenizer_bundle["config_sha256"],
            "tokenizer_lib_version": tokenizer_bundle["tokenizer_lib_version"],
            "bos_token_id": tokenizer_bundle["bos_token_id"],
            "eos_token_id": tokenizer_bundle["eos_token_id"],
            "stop_token_id": (
                tokenizer_bundle["vocab"].get("<|im_end|>", tokenizer_bundle["eos_token_id"])
                if chat_template_fallback
                else tokenizer_bundle["stop_token_id"]
            ),
            "detected_template": tokenizer_bundle["detected_template"],
            "chat_template": effective_template,
            "chat_template_fallback": chat_template_fallback,
            "adapter_kind": adapter_kind,
            "data_sha256": sha256_file(data_path),
        }
    )
    metrics.update(adapter_info)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shared held-out mean token cross-entropy evaluator for SFT LoRA adapters."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="local Hugging Face model directory or repo id",
    )
    parser.add_argument(
        "--model-revision",
        help="optional pinned Hugging Face model commit or tag",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="held-out JSONL or JSON file in Ferrotensor {prompt, response, system?} format",
    )
    parser.add_argument(
        "--adapter",
        help="optional PEFT adapter directory or Ferrotensor lora_adapters.safetensors file",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="maximum input sequence length in tokens (default: 512)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="evaluation batch size (default: 1)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="optional maximum number of rows to evaluate (>= 1)",
    )
    parser.add_argument(
        "--dtype",
        choices=("f32", "bf16", "f16"),
        default="f32",
        help="model evaluation dtype (default: f32)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="execution device (default: auto)",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="evaluate raw prompt and response tokens without chat template wrapping",
    )
    parser.add_argument(
        "--allow-chatml-fallback",
        action="store_true",
        help="allow fallback to ChatML when the tokenizer lacks a detected chat template",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write metrics as a single JSON object on stdout",
    )
    parser.add_argument(
        "--out",
        help="write metrics JSON to this path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = evaluate_heldout(
            model_path=args.model,
            data_path=Path(args.data),
            adapter_path=Path(args.adapter) if args.adapter else None,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            dtype_name=args.dtype,
            device_name=args.device,
            use_chat_template=not args.no_chat_template,
            max_samples=args.max_samples,
            model_revision=args.model_revision,
            allow_chatml_fallback=bool(args.allow_chatml_fallback),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, allow_nan=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        _atomic_write_text(Path(args.out), payload + "\n")

    if args.json:
        print(payload)
    else:
        ppl_str = (
            f"{result['perplexity']:.4f}"
            if result["perplexity"] is not None
            else "overflow"
        )
        print(
            f"held-out loss {result['mean_loss']:.6f} "
            f"(ppl {ppl_str}, "
            f"{result['examples_evaluated']}/{result['examples_total']} examples, "
            f"{result['response_tokens']} response tokens, adapter={result['adapter_kind']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
