#!/usr/bin/env python3
"""Shared held-out token cross-entropy evaluator for Ferrotensor and comparison tools.

Evaluates a base model (optionally with a Hugging Face PEFT adapter directory or
a Ferrotensor native `lora_adapters.safetensors` file converted via
`ferrotensor export-adapter --format peft`) on a held-out SFT JSONL file.

Formatting, template detection, response-only masking, and token-weighted mean
cross-entropy follow `ferrotensor_trainer::build_sft_example` and
`ferrotensor eval`. Adapters merge in FP32 after untying shared output
embeddings so `lm_head` adapters leave input embeddings intact, and supervised
cross-entropy accumulates on CPU float64 on supervised positions only.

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
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_BENCH_DIR = str(Path(__file__).resolve().parents[1])
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common
from _common import atomic_write_text, is_int, load_json_file, load_json_rows, sha256_file


def _fingerprint_directory(directory: Path, suffixes: tuple[str, ...]) -> str:
    entries: list[list[str]] = []
    for item in sorted(directory.rglob("*")):
        if not item.is_file() or (suffixes and item.suffix not in suffixes):
            continue
        entries.append([item.relative_to(directory).as_posix(), sha256_file(item)])
    canonical = json.dumps(entries, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_sft_rows(path: Path) -> list[dict[str, Any]]:
    """Load SFT rows `{prompt, response, system?}` using physical newline splitting."""
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(load_json_rows(path)):
        if "prompt" not in item or "response" not in item:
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
            raise ValueError(f"{path.name}: row {idx} field 'system' must be a string or null")
        rows.append({"prompt": item["prompt"], "response": item["response"], "system": system})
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


def _config_eos_token_ids(model_cfg: dict[str, Any]) -> list[int]:
    """The `eos_token_id` values of a `config.json`: one id or a list of ids."""
    raw = model_cfg.get("eos_token_id")
    items = raw if isinstance(raw, list) else [raw]
    return [
        item
        for item in items
        if isinstance(item, int) and not isinstance(item, bool) and 0 <= item <= 0xFFFFFFFF
    ]


def load_tokenizer_bundle(model_or_tok_path: Path) -> dict[str, Any]:
    """Load `tokenizer.json` with `tokenizers`, disable padding/truncation, and detect its chat template."""
    tok_path = model_or_tok_path / "tokenizer.json" if model_or_tok_path.is_dir() else model_or_tok_path
    if not tok_path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found at {tok_path}")

    tok_cfg_path = tok_path.parent / "tokenizer_config.json"
    tok_cfg: dict[str, Any] | None = None
    if tok_cfg_path.is_file():
        loaded = load_json_file(tok_cfg_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"{tok_cfg_path.name}: expected a JSON object")
        tok_cfg = loaded

    model_cfg_path = tok_path.parent / "config.json"
    config_eos_ids: list[int] = []
    if model_cfg_path.is_file():
        loaded = load_json_file(model_cfg_path)
        if not isinstance(loaded, dict):
            raise ValueError(f"{model_cfg_path.name}: expected a JSON object")
        config_eos_ids = _config_eos_token_ids(loaded)

    try:
        import tokenizers
        from tokenizers import Tokenizer as HFTokenizer
    except ImportError as exc:
        raise RuntimeError("the `tokenizers` package is required to load tokenizer.json") from exc

    hf_tok = HFTokenizer.from_file(str(tok_path))
    hf_tok.no_padding()
    hf_tok.no_truncation()
    vocab = hf_tok.get_vocab(with_added_tokens=True)
    vocab_ids = set(vocab.values())

    bos_id: int | None = None
    if tok_cfg is not None:
        declared_bos = _extract_declared_token_string(tok_cfg, "bos_token")
        if declared_bos is not None and declared_bos in vocab:
            bos_id = int(vocab[declared_bos])
    if bos_id is None:
        for candidate in ("<|im_start|>", "<s>", "<|begin_of_text|>"):
            if candidate in vocab:
                bos_id = int(vocab[candidate])
                break
    if bos_id is None and 1 in vocab_ids:
        bos_id = 1

    # Same order as `ferrotensor_loader::Tokenizer`: the declared `eos_token`,
    # the known end markers, the `eos_token_id` of `config.json`, then id 2.
    eos_id: int | None = None
    if tok_cfg is not None:
        declared_eos = _extract_declared_token_string(tok_cfg, "eos_token")
        if declared_eos is not None and declared_eos in vocab:
            eos_id = int(vocab[declared_eos])
    if eos_id is None:
        for candidate in ("<|im_end|>", "</s>", "<|eot_id|>", "<|endoftext|>", "<|end|>"):
            if candidate in vocab:
                eos_id = int(vocab[candidate])
                break
    if eos_id is None:
        for candidate_id in config_eos_ids:
            if candidate_id in vocab_ids:
                eos_id = candidate_id
                break
    if eos_id is None and 2 in vocab_ids:
        eos_id = 2

    def encode_text(text: str, add_special_tokens: bool = False) -> list[int]:
        return list(hf_tok.encode(text, add_special_tokens=add_special_tokens).ids)

    detected = detect_chat_template(vocab, encode_text)
    stop_token_map = {
        "ChatML": "<|im_end|>",
        "Llama 3": "<|eot_id|>",
        "Zephyr": "</s>",
        "Mistral": "</s>",
    }
    if detected is not None:
        marker = stop_token_map[detected]
        stop_id: int | None = int(vocab[marker]) if marker in vocab else eos_id
    else:
        stop_id = eos_id

    return {
        "vocab": vocab,
        "encode": encode_text,
        "tokenizer_path": tok_path,
        "tokenizer_sha256": sha256_file(tok_path),
        "tokenizer_config_sha256": sha256_file(tok_cfg_path) if tok_cfg_path.is_file() else None,
        "config_sha256": sha256_file(model_cfg_path) if model_cfg_path.is_file() else None,
        "tokenizer_lib_version": getattr(tokenizers, "__version__", None),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "stop_token_id": stop_id,
        "detected_template": detected,
        "chat_template": detected,
        "chat_template_fallback": False,
    }


def detect_chat_template(vocab: dict[str, int], encode_fn: Any) -> str | None:
    """Detect ChatML, Llama 3, Zephyr, or Mistral with atomic marker verification."""

    def has_marker(token: str) -> bool:
        return token in vocab and encode_fn(token, False) == [vocab[token]]

    if "<|im_start|>" in vocab and "<|im_end|>" in vocab:
        return "ChatML"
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
    if has_marker("[INST]") and has_marker("[/INST]") and has_marker("<s>") and has_marker("</s>"):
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
        return f"[INST] {system}\n\n{prompt}[/INST]" if system is not None else f"[INST] {prompt}[/INST]"
    raise ValueError(f"unsupported chat template: {template!r}")


def sft_example_from_tokens(
    prompt_tokens: list[int],
    response_tokens: list[int],
    max_len: int,
) -> tuple[list[int], list[int], list[int]] | None:
    """Build `(input_ids, target_ids, loss_mask)` matching `ferrotensor_trainer`."""
    if not prompt_tokens or not response_tokens or max_len < 2 or len(prompt_tokens) > max_len:
        return None
    full = prompt_tokens + response_tokens
    input_ids, target_ids = full[:-1], full[1:]
    loss_mask = [0] * len(target_ids)
    for idx in range(len(prompt_tokens) - 1, len(target_ids)):
        loss_mask[idx] = 1
    if len(input_ids) > max_len:
        input_ids, target_ids, loss_mask = input_ids[:max_len], target_ids[:max_len], loss_mask[:max_len]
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
    """Tokenize one SFT row matching `ferrotensor_trainer::build_sft_example`."""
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
            stop_id = tokenizer_bundle["stop_token_id"]
        else:
            template = detected
            stop_id = tokenizer_bundle["stop_token_id"]

        if stop_id is None:
            raise ValueError(f"cannot determine stop token ID for chat template {template!r}")

        formatted = format_chat_prompt(template, prompt, system)
        prompt_tokens = encode_fn(formatted, True)
        if template != "ChatML" and bos_id is not None and (not prompt_tokens or prompt_tokens[0] != bos_id):
            prompt_tokens = [bos_id] + prompt_tokens
        reply_text = f" {response}" if detected == "Mistral" else response
        content_tokens = encode_fn(reply_text, False)
        if not content_tokens:
            return None
        response_tokens = content_tokens + [stop_id]
    else:
        prompt_tokens = encode_fn(prompt, True)
        content_tokens = encode_fn(response, False)
        if not content_tokens:
            return None
        response_tokens = content_tokens

    return sft_example_from_tokens(prompt_tokens, response_tokens, max_len)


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


def resolve_ferrotensor_bin(explicit: str | Path | None = None) -> str:
    """Locate the `ferrotensor` CLI executable for converting native `.safetensors` adapters."""
    if explicit is not None:
        raw = str(explicit).strip()
        p = Path(raw) if raw else None
        if p is None or not (p.is_file() and os.access(p, os.X_OK)):
            raise FileNotFoundError(f"--ferrotensor-bin is not an executable file: {explicit}")
        return str(p)
    candidates: list[Path | str | None] = [
        os.environ.get("FERROTENSOR_BIN"),
        Path(__file__).resolve().parents[2] / "target" / "release" / "ferrotensor",
        shutil.which("ferrotensor"),
    ]
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    raise RuntimeError(
        "ferrotensor binary not found; pass --ferrotensor-bin or set FERROTENSOR_BIN "
        "to evaluate a native .safetensors adapter"
    )


def _untie_output_embeddings(model: Any) -> None:
    """Clone tied output embeddings before adapter merge so input embeddings remain unchanged."""
    import torch

    in_emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if (
        in_emb is not None
        and out_emb is not None
        and getattr(in_emb, "weight", None) is not None
        and getattr(out_emb, "weight", None) is getattr(in_emb, "weight", None)
    ):
        out_emb.weight = torch.nn.Parameter(out_emb.weight.detach().clone())
        if hasattr(model, "config") and hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


def _export_native_adapter_to_peft(
    adapter_file: Path, model_path: str | Path, out_dir: Path, ferrotensor_bin: str | Path | None = None
) -> None:
    cmd = [
        resolve_ferrotensor_bin(ferrotensor_bin), "export-adapter",
        "--lora", str(adapter_file), "--model", str(model_path), "--output", str(out_dir), "--format", "peft",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ValueError(f"ferrotensor export-adapter failed for {adapter_file.name}: {detail}")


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


def _merge_peft_directory(
    model: Any,
    peft_dir: Path,
    *,
    adapter_kind: str,
    adapter_sha256: str,
) -> tuple[Any, dict[str, Any]]:
    from peft import PeftConfig, PeftModel
    from peft.auto import MODEL_TYPE_TO_PEFT_MODEL_MAPPING

    peft_cfg = load_json_file(peft_dir / "adapter_config.json")
    if not isinstance(peft_cfg, dict):
        raise ValueError("adapter_config.json must be a JSON object")
    peft_config = PeftConfig.from_pretrained(str(peft_dir))
    peft_config.inference_mode = True
    _untie_output_embeddings(model)
    peft_cls = MODEL_TYPE_TO_PEFT_MODEL_MAPPING.get(peft_config.task_type, PeftModel)
    peft_model = peft_cls(model, peft_config, "default")
    load_result = peft_model.load_adapter(str(peft_dir), "default", is_trainable=False)
    missing = [
        k for k in load_result.missing_keys
        if "vblora_vector_bank" not in k and "prompt_encoder" not in k and ".tinylora_v." not in k
    ]
    unexpected = list(load_result.unexpected_keys)
    merged_modules = sum(
        1 for _, m in peft_model.named_modules()
        if hasattr(m, "lora_A") and "default" in getattr(m, "lora_A", {})
    )
    if missing or unexpected or merged_modules == 0:
        raise ValueError(
            f"adapter tensors in {peft_dir} do not match model "
            f"(merged_modules={merged_modules}, missing={missing[:4]}, unexpected={unexpected[:4]})"
        )
    merged = peft_model.merge_and_unload()
    return merged, {
        "adapter_sha256": adapter_sha256,
        "adapter_merge_dtype": "f32",
        "adapter_scaling_mode": "rslora" if bool(peft_cfg.get("use_rslora", False)) else "lora",
        "adapter_rank": peft_cfg.get("r"),
        "adapter_alpha": peft_cfg.get("lora_alpha"),
        "adapter_modules_merged": merged_modules,
    }


def load_model_with_optional_adapter(
    model_path: str | Path,
    adapter_path: Path | None,
    device: str,
    dtype_name: str,
    ferrotensor_bin: str | Path | None = None,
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
        model = _load_pretrained_with_dtype(model_path, torch.float32)
        if adapter_path.is_dir() and (adapter_path / "adapter_config.json").is_file():
            adapter_kind = "peft"
            model, adapter_info = _merge_peft_directory(
                model,
                adapter_path,
                adapter_kind=adapter_kind,
                adapter_sha256=_fingerprint_directory(adapter_path, (".json", ".safetensors", ".bin")),
            )
        elif adapter_path.is_file() and adapter_path.suffix == ".safetensors":
            adapter_kind = "ferrotensor"
            with tempfile.TemporaryDirectory(prefix="ft-export-peft-") as tmp_dir:
                peft_dir = Path(tmp_dir) / "peft"
                _export_native_adapter_to_peft(adapter_path, model_path, peft_dir, ferrotensor_bin)
                model, adapter_info = _merge_peft_directory(
                    model,
                    peft_dir,
                    adapter_kind=adapter_kind,
                    adapter_sha256=sha256_file(adapter_path),
                )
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
        return model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    except TypeError as exc:
        if "use_cache" not in str(exc):
            raise
        return model(input_ids=input_ids, attention_mask=attention_mask).logits


def evaluate_examples(
    model: Any,
    examples: list[tuple[list[int], list[int], list[int]]],
    device: str,
    dtype_name: str = "f32",
    batch_size: int = 1,
) -> dict[str, Any]:
    """Compute exact token-weighted mean cross-entropy loss over SFT examples."""
    import torch

    if not is_int(batch_size) or batch_size < 1:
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

            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            targets, loss_mask = targets.to(device), loss_mask.to(device)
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
        perplexity, perplexity_overflow = None, True
    else:
        perplexity, perplexity_overflow = (ppl_val, False) if math.isfinite(ppl_val) else (None, True)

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
    ferrotensor_bin: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end held-out evaluation returning a structured metrics dictionary."""
    if not is_int(seq_len) or seq_len < 2:
        raise ValueError(f"seq_len must be an integer >= 2, got {seq_len!r}")
    if not is_int(batch_size) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if max_samples is not None and (not is_int(max_samples) or max_samples < 1):
        raise ValueError(f"max_samples must be an integer >= 1 or None, got {max_samples!r}")
    if model_revision is not None and (not isinstance(model_revision, str) or not model_revision.strip()):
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
            chat_template_fallback, effective_template = True, "ChatML"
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
        model_dir,
        adapter_path,
        device,
        dtype_name,
        ferrotensor_bin=ferrotensor_bin,
    )
    metrics = evaluate_examples(model, examples, device=device, dtype_name=dtype_name, batch_size=batch_size)
    metrics.update({
        "examples_total": len(rows), "examples_skipped": skipped, "max_samples": max_samples,
        "seq_len": seq_len, "batch_size": batch_size, "dtype": dtype_name, "device": device,
        "model_revision": resolved_revision,
        "model_sha256": _fingerprint_directory(model_dir, (".json", ".safetensors")),
        "tokenizer_sha256": tokenizer_bundle["tokenizer_sha256"],
        "tokenizer_config_sha256": tokenizer_bundle["tokenizer_config_sha256"],
        "model_config_sha256": tokenizer_bundle["config_sha256"],
        "tokenizer_lib_version": tokenizer_bundle["tokenizer_lib_version"],
        "bos_token_id": tokenizer_bundle["bos_token_id"],
        "eos_token_id": tokenizer_bundle["eos_token_id"],
        "stop_token_id": tokenizer_bundle["stop_token_id"],
        "detected_template": tokenizer_bundle["detected_template"],
        "chat_template": effective_template, "chat_template_fallback": chat_template_fallback,
        "adapter_kind": adapter_kind, "data_sha256": sha256_file(data_path),
    })
    metrics.update(adapter_info)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shared held-out mean token cross-entropy evaluator for SFT LoRA adapters."
    )
    parser.add_argument("--model", required=True, help="local Hugging Face model directory or repo id")
    parser.add_argument("--model-revision", help="optional pinned Hugging Face model commit or tag")
    parser.add_argument("--data", required=True, help="held-out JSONL or JSON file in Ferrotensor format")
    parser.add_argument("--adapter", help="optional PEFT directory or Ferrotensor .safetensors file")
    parser.add_argument("--ferrotensor-bin", help="optional path to ferrotensor binary for native adapters")
    parser.add_argument("--seq-len", type=int, default=512, help="maximum input sequence length (default: 512)")
    parser.add_argument("--batch-size", type=int, default=1, help="evaluation batch size (default: 1)")
    parser.add_argument("--max-samples", type=int, help="optional maximum number of rows to evaluate (>= 1)")
    parser.add_argument("--dtype", choices=("f32", "bf16", "f16"), default="f32", help="evaluation dtype")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="device")
    parser.add_argument("--no-chat-template", action="store_true", help="evaluate raw prompt/response tokens")
    parser.add_argument("--allow-chatml-fallback", action="store_true", help="fall back to ChatML if undetected")
    parser.add_argument("--json", action="store_true", help="write metrics as a single JSON object on stdout")
    parser.add_argument("--out", help="write metrics JSON to this path")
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
            ferrotensor_bin=args.ferrotensor_bin,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, allow_nan=False))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        atomic_write_text(Path(args.out), payload + "\n")
    if args.json:
        print(payload)
    else:
        ppl_str = f"{result['perplexity']:.4f}" if result["perplexity"] is not None else "overflow"
        print(
            f"held-out loss {result['mean_loss']:.6f} (ppl {ppl_str}, "
            f"{result['examples_evaluated']}/{result['examples_total']} examples, "
            f"{result['response_tokens']} response tokens, adapter={result['adapter_kind']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
