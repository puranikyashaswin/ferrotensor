#!/usr/bin/env python3
"""Prepare deterministic S1, S2, and S4 SFT splits in Ferrotensor JSONL format.

Reads either a local JSON/JSONL file (Alpaca `{instruction, input, output}` or
Ferrotensor `{prompt, response, system}` rows) or downloads a pinned Hugging
Face dataset file on demand, then writes deterministic seed-0 splits:

  S1  1,600 train + 256 held-out (default seq_len 512)
  S2  2,000 train +  64 held-out (max 500 chars, default seq_len 256)
  S4  1,600 train + 256 held-out (default seq_len 1024)

Each split is written as UTF-8 JSONL with keys `prompt`, `response`, and
`system` (null when absent, matching Ferrotensor's SFT loader), accompanied by
`manifest.json` recording SHA-256 digests, row counts, source provenance,
isolation policy, and optional tokenizer provenance and effective token counts
when `--tokenizer` is given.

Isolation policy (S2 vs S1/S4):
  Each workload filters the usable pool by its own `max_chars` rule and
  shuffles independently with the same seed so historical seed-0 splits stay
  reproducible. Train and held-out splits are strictly disjoint in canonical
  `(system, prompt, response)` content within every workload. Because S2 uses
  a smaller held-out slice (64 rows) than S1 and S4 (256 rows), rows in S1/S4
  held-out splits can appear in S2 training. Do NOT share checkpoints, tuning
  decisions, or cross-workload held-out claims between S2 and S1/S4.

Works completely offline with Python 3 standard library only when `--input` is
provided and `--tokenizer` is omitted:

    python3 -I benchmarks/workloads/prepare_s1_s4.py \\
        --input data/alpaca_data_cleaned.json --out data/workloads
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1

ISOLATION_POLICY_PER_WORKLOAD = (
    "per_workload_independent: each workload shuffles its filtered pool "
    "independently with the same seed. Train and held-out splits are strictly "
    "disjoint in canonical (system, prompt, response) content within each "
    "workload. S2 training MUST NOT be shared with S1 or S4 checkpoints, "
    "tuning decisions, or cross-workload held-out claims because S2 takes a "
    "smaller held-out slice than S1 and S4."
)

DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "S1": {"train": 1600, "heldout": 256, "max_chars": None, "seq_len": 512},
    "S2": {"train": 2000, "heldout": 64, "max_chars": 500, "seq_len": 256},
    "S4": {"train": 1600, "heldout": 256, "max_chars": None, "seq_len": 1024},
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_COUNT_KEYS = (
    "effective_examples",
    "dropped_examples",
    "effective_input_tokens",
    "effective_response_tokens",
)
_MANIFEST_REQUIRED_KEYS = frozenset(
    {"schema_version", "seed", "isolation_policy", "source", "tokenizer", "workloads"}
)
_SOURCE_REQUIRED_KEYS = frozenset(
    {
        "input_name",
        "input_sha256",
        "total_input_rows",
        "usable_input_rows",
        "dataset_id",
        "dataset_revision",
        "unpinned_download",
    }
)
_TOKENIZER_REQUIRED_KEYS = frozenset(
    {
        "file_name",
        "sha256",
        "tokenizer_config_sha256",
        "config_sha256",
        "files",
        "bos_token_id",
        "eos_token_id",
        "stop_token_id",
        "tokenizer_lib_version",
        "detected_template",
        "chat_template",
        "chat_template_fallback",
        "use_chat_template",
    }
)
_WORKLOAD_REQUIRED_KEYS = frozenset({"max_chars", "seq_len", "train", "heldout"})
_SPLIT_REQUIRED_KEYS = frozenset({"path", "rows", "sha256", "bytes"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value.strip()) > 0


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def example_key(row: dict[str, Any]) -> tuple[str | None, str, str]:
    """Canonical content identity used for train/held-out disjointness checks."""
    return (row.get("system"), row["prompt"], row["response"])


def check_split_disjointness(
    train_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    label: str = "split",
) -> None:
    """Reject any canonical `(system, prompt, response)` overlap between splits."""
    train_keys = {example_key(r) for r in train_rows}
    heldout_keys = {example_key(r) for r in heldout_rows}
    overlap = train_keys & heldout_keys
    if overlap:
        raise ValueError(
            f"{label}: training and held-out examples overlap "
            f"({len(overlap)} duplicate canonical example(s))"
        )


def _validate_split_params(
    train_count: int,
    heldout_count: int,
    seed: int,
    max_chars: int | None,
    seq_len: int | None = None,
) -> None:
    if not _is_int(train_count) or train_count < 1:
        raise ValueError(f"train_count must be an integer >= 1, got {train_count!r}")
    if not _is_int(heldout_count) or heldout_count < 1:
        raise ValueError(f"heldout_count must be an integer >= 1, got {heldout_count!r}")
    if not _is_int(seed) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
    if max_chars is not None and (not _is_int(max_chars) or max_chars < 1):
        raise ValueError(f"max_chars must be an integer >= 1 or None, got {max_chars!r}")
    if seq_len is not None and (not _is_int(seq_len) or seq_len < 2):
        raise ValueError(f"seq_len must be an integer >= 2, got {seq_len!r}")


def load_raw_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array file or JSONL file using physical newline splitting.

    Normalizes CRLF/CR to LF and splits strictly on `\\n` so Unicode line and
    paragraph separators (U+2028, U+2029) inside JSON strings round-trip cleanly.
    """
    raw_text = path.read_text(encoding="utf-8-sig")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.strip()
    if not stripped:
        return []
    if stripped[0] == "[":
        try:
            data = _parse_json_strict(stripped)
        except ValueError as exc:
            raise ValueError(f"{path.name}: invalid JSON: {exc}") from exc
        if not isinstance(data, list):
            raise ValueError(f"{path.name}: expected a JSON array of objects")
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"{path.name}: element {idx} is not a JSON object")
        return data

    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(normalized.split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = _parse_json_strict(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{line_no}: expected a JSON object")
        rows.append(item)
    return rows


def normalize_row(
    row: dict[str, Any],
    row_index: int | None = None,
) -> dict[str, Any] | None:
    """Convert an Alpaca or Ferrotensor row into `{prompt, response, system}`."""
    prefix = f"row {row_index}: " if row_index is not None else ""

    raw_system = row.get("system")
    if raw_system is not None and not isinstance(raw_system, str):
        raise ValueError(
            f"{prefix}field 'system' must be a string or null, got {type(raw_system).__name__}"
        )

    if "instruction" in row and "output" in row:
        inp = row.get("input")
        if inp is not None and not isinstance(inp, str):
            raise ValueError(
                f"{prefix}field 'input' must be a string or null, got {type(inp).__name__}"
            )
        instruction = row["instruction"]
        output = row["output"]
        if not isinstance(instruction, str) or not isinstance(output, str):
            return None
        prompt = instruction.strip()
        if isinstance(inp, str) and inp.strip():
            prompt = f"{prompt}\n\n{inp.strip()}"
        response = output.strip()
    elif "prompt" in row and "response" in row:
        raw_prompt = row["prompt"]
        raw_response = row["response"]
        if not isinstance(raw_prompt, str) or not isinstance(raw_response, str):
            return None
        prompt = raw_prompt.strip()
        response = raw_response.strip()
    else:
        raise ValueError(
            f"{prefix}row must have either {{instruction, output}} or {{prompt, response}} fields"
        )

    if not prompt or not response:
        return None

    if isinstance(raw_system, str) and raw_system.strip():
        system: str | None = raw_system.strip()
    else:
        system = None

    return {"prompt": prompt, "response": response, "system": system}


def normalize_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        norm = normalize_row(row, row_index=idx)
        if norm is not None:
            out.append(norm)
    return out


def build_split(
    rows: list[dict[str, Any]],
    train_count: int,
    heldout_count: int,
    seed: int = 0,
    max_chars: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically filter, shuffle, and slice `(train, heldout)` rows.

    Matches `scripts/lora-run.sh` and `benchmarks/baselines/pytorch_lora.py`:
    filter by `len(prompt) + len(response) <= max_chars` when `max_chars` is
    set, shuffle with `random.Random(seed)`, take the first `heldout_count`
    rows for held-out evaluation and the next `train_count` rows for training.

    Rejects non-positive counts, negative seeds, non-positive `max_chars`, and
    any canonical `(system, prompt, response)` overlap between train and
    held-out splits.

    Note: S1, S2, and S4 shuffle independently with the same seed. Because S2
    takes a smaller held-out slice (64) than S1/S4 (256), S2 training must NOT
    be mixed with S1/S4 checkpoints or held-out claims.
    """
    _validate_split_params(train_count, heldout_count, seed, max_chars)

    if max_chars is not None:
        pool = [
            r for r in rows if len(r["prompt"]) + len(r["response"]) <= max_chars
        ]
    else:
        pool = list(rows)

    needed = heldout_count + train_count
    if len(pool) < needed:
        limit_note = f" with max_chars={max_chars}" if max_chars is not None else ""
        raise ValueError(
            f"insufficient usable rows{limit_note}: need {needed} "
            f"({train_count} train + {heldout_count} heldout), found {len(pool)}"
        )

    random.Random(seed).shuffle(pool)
    heldout = pool[:heldout_count]
    train = pool[heldout_count : heldout_count + train_count]
    check_split_disjointness(train, heldout, label="split")
    return train, heldout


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = []
    for row in rows:
        ordered = {
            "prompt": row["prompt"],
            "response": row["response"],
            "system": row["system"],
        }
        lines.append(json.dumps(ordered, ensure_ascii=False, allow_nan=False))
    content = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(path, content)


def _load_eval_module() -> Any:
    path = Path(__file__).resolve().parent / "eval_heldout.py"
    spec = importlib.util.spec_from_file_location("_ferrotensor_eval_heldout", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count_effective_tokens(
    rows: list[dict[str, Any]],
    tokenizer_bundle: dict[str, Any],
    seq_len: int,
    use_chat_template: bool,
    allow_chatml_fallback: bool = False,
) -> dict[str, int]:
    """Count usable examples, input tokens, and response tokens using Ferrotensor rules."""
    eval_mod = _load_eval_module()
    effective_examples = 0
    dropped_examples = 0
    input_tokens = 0
    response_tokens = 0

    for row in rows:
        example = eval_mod.build_sft_example(
            tokenizer_bundle,
            row["prompt"],
            row["response"],
            row.get("system"),
            max_len=seq_len,
            use_chat_template=use_chat_template,
            allow_chatml_fallback=allow_chatml_fallback,
        )
        if example is None:
            dropped_examples += 1
            continue
        inputs, _targets, mask = example
        effective_examples += 1
        input_tokens += len(inputs)
        response_tokens += sum(mask)

    return {
        "effective_examples": effective_examples,
        "dropped_examples": dropped_examples,
        "effective_input_tokens": input_tokens,
        "effective_response_tokens": response_tokens,
    }


def resolve_input_file(args: argparse.Namespace) -> tuple[Path, str, str | None, bool]:
    """Return `(local_path, dataset_id, dataset_revision, unpinned_download)`."""
    if args.input:
        path = Path(args.input)
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
        dataset_id = args.dataset_id or path.name
        return path, dataset_id, args.dataset_revision, False

    hf_revision = args.hf_revision
    if hf_revision is not None and not _is_non_empty_str(hf_revision):
        raise ValueError("--hf-revision must be a non-empty string")
    allow_unpinned = bool(getattr(args, "allow_unpinned_download", False))
    if not hf_revision and not allow_unpinned:
        raise ValueError(
            "--hf-revision is required when downloading from Hugging Face; "
            "pass --allow-unpinned-download for a noncanonical unpinned download"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required when --input is omitted; pass --input FILE for offline use"
        ) from exc

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=args.hf_dataset,
        filename=args.hf_file,
        repo_type="dataset",
        revision=hf_revision,
        local_dir=str(cache_dir),
    )
    dataset_id = args.dataset_id or args.hf_dataset
    dataset_revision = args.dataset_revision or hf_revision
    return Path(downloaded), dataset_id, dataset_revision, (hf_revision is None)


def _publish_staged_dir(stage_dir: Path, out_dir: Path) -> None:
    """Atomically replace `out_dir` with `stage_dir`, rolling back on failure."""
    if not out_dir.exists():
        os.replace(stage_dir, out_dir)
        return

    backup_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{out_dir.name}.backup-",
            dir=str(out_dir.parent),
        )
    )
    # Remove empty placeholder so os.replace can move the directory onto it.
    backup_dir.rmdir()
    moved_old = False
    try:
        os.replace(out_dir, backup_dir)
        moved_old = True
        os.replace(stage_dir, out_dir)
    except BaseException:
        if moved_old and not out_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, out_dir)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def prepare_workloads(
    input_path: Path,
    out_dir: Path,
    specs: dict[str, dict[str, Any]],
    seed: int = 0,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
    tokenizer_path: Path | None = None,
    use_chat_template: bool = True,
    allow_chatml_fallback: bool = False,
    unpinned_download: bool = False,
) -> dict[str, Any]:
    """Generate requested splits atomically and write `manifest.json` under `out_dir`."""
    if not specs:
        raise ValueError("specs must contain at least one workload")
    for wid, spec in sorted(specs.items()):
        if wid not in DEFAULT_SPECS:
            raise ValueError(f"unsupported workload {wid!r}; expected one of {sorted(DEFAULT_SPECS)}")
        _validate_split_params(
            spec["train"],
            spec["heldout"],
            seed,
            spec["max_chars"],
            seq_len=spec["seq_len"],
        )

    out_resolved = out_dir.resolve()
    in_resolved = input_path.resolve()
    if out_resolved == in_resolved or out_resolved in in_resolved.parents:
        raise ValueError(
            f"output directory {out_dir} must not contain input file {input_path}"
        )

    raw_rows = load_raw_rows(input_path)
    usable_rows = normalize_rows(raw_rows)
    input_sha256 = sha256_file(input_path)

    tokenizer_bundle: dict[str, Any] | None = None
    tokenizer_meta: dict[str, Any] | None = None
    if tokenizer_path is not None:
        eval_mod = _load_eval_module()
        tok_file = (
            tokenizer_path / "tokenizer.json"
            if tokenizer_path.is_dir()
            else tokenizer_path
        )
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found at {tok_file}")
        tokenizer_bundle = eval_mod.load_tokenizer_bundle(tokenizer_path)

        chat_template_fallback = False
        effective_template: str | None = tokenizer_bundle["detected_template"]
        if use_chat_template:
            if effective_template is None:
                if not allow_chatml_fallback:
                    raise ValueError(
                        "unsupported chat template; pass --allow-chatml-fallback to match "
                        "default ChatML formatting or use --no-chat-template"
                    )
                effective_template = "ChatML"
                chat_template_fallback = True
            stop_id = tokenizer_bundle["stop_token_id"]
            if chat_template_fallback:
                stop_id = tokenizer_bundle["vocab"].get(
                    "<|im_end|>", tokenizer_bundle["eos_token_id"]
                )
            if stop_id is None:
                raise ValueError(
                    f"cannot determine stop token ID for chat template {effective_template!r}"
                )
        else:
            stop_id = tokenizer_bundle["stop_token_id"]

        tok_cfg_file = tok_file.parent / "tokenizer_config.json"
        model_cfg_file = tok_file.parent / "config.json"
        files_map: dict[str, str | None] = {
            "tokenizer.json": sha256_file(tok_file),
            "tokenizer_config.json": (
                sha256_file(tok_cfg_file) if tok_cfg_file.is_file() else None
            ),
            "config.json": (
                sha256_file(model_cfg_file) if model_cfg_file.is_file() else None
            ),
        }
        tokenizer_meta = {
            "file_name": tok_file.name,
            "sha256": files_map["tokenizer.json"],
            "tokenizer_config_sha256": files_map["tokenizer_config.json"],
            "config_sha256": files_map["config.json"],
            "files": files_map,
            "bos_token_id": tokenizer_bundle["bos_token_id"],
            "eos_token_id": tokenizer_bundle["eos_token_id"],
            "stop_token_id": stop_id,
            "tokenizer_lib_version": tokenizer_bundle["tokenizer_lib_version"],
            "detected_template": tokenizer_bundle["detected_template"],
            "chat_template": effective_template,
            "chat_template_fallback": chat_template_fallback,
            "use_chat_template": bool(use_chat_template),
        }

    # Build and validate ALL splits in memory before touching the filesystem.
    built_splits: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    token_stats: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for wid in sorted(specs):
        spec = specs[wid]
        train_rows, heldout_rows = build_split(
            usable_rows,
            train_count=spec["train"],
            heldout_count=spec["heldout"],
            seed=seed,
            max_chars=spec["max_chars"],
        )
        check_split_disjointness(train_rows, heldout_rows, label=wid)
        built_splits[wid] = (train_rows, heldout_rows)
        if tokenizer_bundle is not None:
            tr_tok = count_effective_tokens(
                train_rows,
                tokenizer_bundle,
                spec["seq_len"],
                use_chat_template,
                allow_chatml_fallback=allow_chatml_fallback,
            )
            ho_tok = count_effective_tokens(
                heldout_rows,
                tokenizer_bundle,
                spec["seq_len"],
                use_chat_template,
                allow_chatml_fallback=allow_chatml_fallback,
            )
            token_stats[wid] = (tr_tok, ho_tok)

    # Stage everything in a sibling temp directory, verify it, then swap atomically.
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{out_dir.name}.staging-",
            dir=str(out_dir.parent),
        )
    )
    try:
        workloads_manifest: dict[str, Any] = {}
        for wid in sorted(specs):
            spec = specs[wid]
            train_rows, heldout_rows = built_splits[wid]
            subdir = wid.lower()
            train_rel = f"{subdir}/train.jsonl"
            heldout_rel = f"{subdir}/heldout.jsonl"
            train_path = stage_dir / train_rel
            heldout_path = stage_dir / heldout_rel
            write_jsonl(train_path, train_rows)
            write_jsonl(heldout_path, heldout_rows)

            train_info: dict[str, Any] = {
                "path": train_rel,
                "rows": len(train_rows),
                "sha256": sha256_file(train_path),
                "bytes": train_path.stat().st_size,
            }
            heldout_info: dict[str, Any] = {
                "path": heldout_rel,
                "rows": len(heldout_rows),
                "sha256": sha256_file(heldout_path),
                "bytes": heldout_path.stat().st_size,
            }
            if wid in token_stats:
                train_info.update(token_stats[wid][0])
                heldout_info.update(token_stats[wid][1])

            workloads_manifest[wid] = {
                "max_chars": spec["max_chars"],
                "seq_len": spec["seq_len"],
                "train": train_info,
                "heldout": heldout_info,
            }

        manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "seed": seed,
            "isolation_policy": ISOLATION_POLICY_PER_WORKLOAD,
            "source": {
                "input_name": input_path.name,
                "input_sha256": input_sha256,
                "total_input_rows": len(raw_rows),
                "usable_input_rows": len(usable_rows),
                "dataset_id": dataset_id or input_path.name,
                "dataset_revision": dataset_revision,
                "unpinned_download": bool(unpinned_download),
            },
            "tokenizer": tokenizer_meta,
            "workloads": workloads_manifest,
        }
        manifest_path = stage_dir / "manifest.json"
        _atomic_write_text(
            manifest_path,
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        )

        staged_errors = verify_manifest(
            manifest_path,
            expected_workloads=set(specs.keys()),
        )
        if staged_errors:
            raise ValueError(
                "staged manifest failed self-verification: " + "; ".join(staged_errors)
            )

        _publish_staged_dir(stage_dir, out_dir)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    return manifest


def _validate_sft_split_rows(
    rows: list[dict[str, Any]],
    label: str,
    max_chars: int | None,
) -> list[str]:
    errors: list[str] = []
    expected_keys = {"prompt", "response", "system"}
    for idx, row in enumerate(rows):
        if set(row.keys()) != expected_keys:
            errors.append(
                f"{label}: row {idx} must have exact keys {sorted(expected_keys)}"
            )
            continue
        prompt = row["prompt"]
        response = row["response"]
        system = row["system"]
        if not _is_non_empty_str(prompt):
            errors.append(f"{label}: row {idx} field 'prompt' must be a non-empty string")
        if not _is_non_empty_str(response):
            errors.append(f"{label}: row {idx} field 'response' must be a non-empty string")
        if system is not None and not _is_non_empty_str(system):
            errors.append(
                f"{label}: row {idx} field 'system' must be null or a non-empty string"
            )
        if (
            max_chars is not None
            and isinstance(prompt, str)
            and isinstance(response, str)
            and len(prompt) + len(response) > max_chars
        ):
            errors.append(
                f"{label}: row {idx} exceeds max_chars={max_chars}"
            )
    return errors


def _validate_source_section(source: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(source, dict):
        return ["manifest.source must be a JSON object"]
    missing = sorted(_SOURCE_REQUIRED_KEYS - set(source.keys()))
    extra = sorted(set(source.keys()) - _SOURCE_REQUIRED_KEYS)
    if missing:
        errors.append(f"manifest.source: missing required keys {missing}")
    if extra:
        errors.append(f"manifest.source: unexpected keys {extra}")
    if "input_name" in source and not _is_non_empty_str(source["input_name"]):
        errors.append("manifest.source.input_name must be a non-empty string")
    if "input_sha256" in source and not _is_sha256(source["input_sha256"]):
        errors.append("manifest.source.input_sha256 must be a 64-character hex SHA-256")
    total_rows = source.get("total_input_rows")
    usable_rows = source.get("usable_input_rows")
    if "total_input_rows" in source and (not _is_int(total_rows) or total_rows < 0):
        errors.append("manifest.source.total_input_rows must be an integer >= 0")
    if "usable_input_rows" in source and (not _is_int(usable_rows) or usable_rows < 0):
        errors.append("manifest.source.usable_input_rows must be an integer >= 0")
    if (
        _is_int(total_rows)
        and _is_int(usable_rows)
        and usable_rows > total_rows
    ):
        errors.append("manifest.source.usable_input_rows must be <= total_input_rows")
    if "dataset_id" in source and not _is_non_empty_str(source["dataset_id"]):
        errors.append("manifest.source.dataset_id must be a non-empty string")
    if (
        "dataset_revision" in source
        and source["dataset_revision"] is not None
        and not _is_non_empty_str(source["dataset_revision"])
    ):
        errors.append("manifest.source.dataset_revision must be null or a non-empty string")
    if "unpinned_download" in source and not isinstance(source["unpinned_download"], bool):
        errors.append("manifest.source.unpinned_download must be a boolean")
    return errors


def _validate_tokenizer_section(tok: Any) -> list[str]:
    if tok is None:
        return []
    errors: list[str] = []
    if not isinstance(tok, dict):
        return ["manifest.tokenizer must be null or a JSON object"]
    missing = sorted(_TOKENIZER_REQUIRED_KEYS - set(tok.keys()))
    extra = sorted(set(tok.keys()) - _TOKENIZER_REQUIRED_KEYS)
    if missing:
        errors.append(f"manifest.tokenizer: missing required keys {missing}")
    if extra:
        errors.append(f"manifest.tokenizer: unexpected keys {extra}")
    if "file_name" in tok and not _is_non_empty_str(tok["file_name"]):
        errors.append("manifest.tokenizer.file_name must be a non-empty string")
    if "sha256" in tok and not _is_sha256(tok["sha256"]):
        errors.append("manifest.tokenizer.sha256 must be a 64-character hex SHA-256")
    for field in ("tokenizer_config_sha256", "config_sha256"):
        if field in tok and tok[field] is not None and not _is_sha256(tok[field]):
            errors.append(f"manifest.tokenizer.{field} must be null or a 64-character hex SHA-256")
    if "files" in tok:
        files_map = tok["files"]
        if not isinstance(files_map, dict) or "tokenizer.json" not in files_map:
            errors.append("manifest.tokenizer.files must be an object containing 'tokenizer.json'")
        else:
            for k, v in files_map.items():
                if not _is_non_empty_str(k) or (v is not None and not _is_sha256(v)):
                    errors.append(
                        f"manifest.tokenizer.files[{k!r}] must be null or a 64-character hex SHA-256"
                    )
            if "sha256" in tok and files_map.get("tokenizer.json") != tok["sha256"]:
                errors.append("manifest.tokenizer.files['tokenizer.json'] must match sha256")
    for id_field in ("bos_token_id", "eos_token_id", "stop_token_id"):
        val = tok.get(id_field)
        if id_field in tok and val is not None and (not _is_int(val) or val < 0):
            errors.append(f"manifest.tokenizer.{id_field} must be null or an integer >= 0")
    for str_field in ("tokenizer_lib_version", "detected_template", "chat_template"):
        if str_field in tok and tok[str_field] is not None and not _is_non_empty_str(tok[str_field]):
            errors.append(f"manifest.tokenizer.{str_field} must be null or a non-empty string")
    for bool_field in ("chat_template_fallback", "use_chat_template"):
        if bool_field in tok and not isinstance(tok[bool_field], bool):
            errors.append(f"manifest.tokenizer.{bool_field} must be a boolean")
    return errors


def _validate_workload_relative_path(
    root: Path,
    wid: str,
    rel: Any,
    label: str,
) -> tuple[Path | None, str | None]:
    if not _is_non_empty_str(rel):
        return None, f"{label}: path must be a non-empty string"
    if "\\" in rel or rel.startswith("/"):
        return None, f"{label}: path must be relative POSIX path under {wid.lower()}/"
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None, f"{label}: path must not escape {wid.lower()}/"
    if len(rel_path.parts) < 2 or rel_path.parts[0] != wid.lower():
        return None, f"{label}: path must reside under {wid.lower()}/ (got {rel!r})"
    expected_dir = (root / wid.lower()).resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(expected_dir)
    except ValueError:
        return None, f"{label}: resolved path escapes {wid.lower()}/"
    return target, None


def verify_manifest(
    manifest_path: Path,
    expected_workloads: set[str] | None = None,
    expected_digest: str | None = None,
) -> list[str]:
    """Strictly validate `manifest.json` structure, split files, SFT rows, and disjointness."""
    errors: list[str] = []
    if not manifest_path.is_file():
        return [f"manifest not found: {manifest_path}"]

    if expected_digest is not None:
        norm_expected = expected_digest.strip().lower()
        if not _is_sha256(norm_expected):
            return ["expected manifest digest must be a 64-character hex SHA-256"]
        try:
            actual_manifest_sha = sha256_file(manifest_path)
        except OSError as exc:
            return [f"cannot read manifest {manifest_path}: {exc}"]
        if actual_manifest_sha != norm_expected:
            return [
                f"manifest sha256 mismatch (expected {norm_expected}, got {actual_manifest_sha})"
            ]

    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"cannot read manifest {manifest_path}: {exc}"]
    try:
        manifest = _parse_json_strict(manifest_text)
    except ValueError as exc:
        return [f"invalid manifest JSON: {exc}"]

    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]

    missing_top = sorted(_MANIFEST_REQUIRED_KEYS - set(manifest.keys()))
    extra_top = sorted(set(manifest.keys()) - _MANIFEST_REQUIRED_KEYS)
    if missing_top:
        errors.append(f"manifest: missing required keys {missing_top}")
    if extra_top:
        errors.append(f"manifest: unexpected keys {extra_top}")

    sv = manifest.get("schema_version")
    if "schema_version" in manifest and (not _is_int(sv) or sv != MANIFEST_SCHEMA_VERSION):
        errors.append(
            f"manifest.schema_version must be integer {MANIFEST_SCHEMA_VERSION}, got {sv!r}"
        )

    seed = manifest.get("seed")
    if "seed" in manifest and (not _is_int(seed) or seed < 0):
        errors.append(f"manifest.seed must be an integer >= 0, got {seed!r}")

    if "isolation_policy" in manifest and not _is_non_empty_str(manifest["isolation_policy"]):
        errors.append("manifest.isolation_policy must be a non-empty string")

    if "source" in manifest:
        errors.extend(_validate_source_section(manifest["source"]))
    if "tokenizer" in manifest:
        errors.extend(_validate_tokenizer_section(manifest["tokenizer"]))

    workloads = manifest.get("workloads")
    if "workloads" not in manifest:
        return errors
    if not isinstance(workloads, dict) or not workloads:
        errors.append("manifest.workloads must be a non-empty JSON object")
        return errors

    if expected_workloads is not None:
        actual_wids = set(workloads.keys())
        if actual_wids != expected_workloads:
            errors.append(
                f"manifest.workloads mismatch: expected {sorted(expected_workloads)}, "
                f"got {sorted(actual_wids)}"
            )

    root = manifest_path.parent
    global_seen_paths: dict[Path, str] = {}

    for wid, entry in sorted(workloads.items()):
        if not isinstance(wid, str) or wid not in DEFAULT_SPECS:
            errors.append(
                f"manifest.workloads: unsupported workload {wid!r}; "
                f"expected one of {sorted(DEFAULT_SPECS)}"
            )
            continue
        if not isinstance(entry, dict):
            errors.append(f"{wid}: workload entry must be a JSON object")
            continue

        missing_w = sorted(_WORKLOAD_REQUIRED_KEYS - set(entry.keys()))
        extra_w = sorted(set(entry.keys()) - _WORKLOAD_REQUIRED_KEYS)
        if missing_w:
            errors.append(f"{wid}: missing required keys {missing_w}")
        if extra_w:
            errors.append(f"{wid}: unexpected keys {extra_w}")

        max_chars = entry.get("max_chars")
        if "max_chars" in entry and max_chars is not None and (not _is_int(max_chars) or max_chars < 1):
            errors.append(f"{wid}.max_chars must be null or an integer >= 1")
            max_chars = None
        seq_len = entry.get("seq_len")
        if "seq_len" in entry and (not _is_int(seq_len) or seq_len < 2):
            errors.append(f"{wid}.seq_len must be an integer >= 2")

        resolved_paths: dict[str, Path] = {}
        loaded_splits: dict[str, list[dict[str, Any]]] = {}

        for split_name in ("train", "heldout"):
            label = f"{wid}.{split_name}"
            info = entry.get(split_name)
            if not isinstance(info, dict):
                errors.append(f"{label}: split entry must be a JSON object")
                continue

            allowed_split_keys = _SPLIT_REQUIRED_KEYS | set(_TOKEN_COUNT_KEYS)
            missing_s = sorted(_SPLIT_REQUIRED_KEYS - set(info.keys()))
            extra_s = sorted(set(info.keys()) - allowed_split_keys)
            if missing_s:
                errors.append(f"{label}: missing required keys {missing_s}")
            if extra_s:
                errors.append(f"{label}: unexpected keys {extra_s}")

            present_tok_keys = [k for k in _TOKEN_COUNT_KEYS if k in info]
            if present_tok_keys and len(present_tok_keys) != len(_TOKEN_COUNT_KEYS):
                errors.append(f"{label}: incomplete token count metadata")
            for k in present_tok_keys:
                if not _is_int(info[k]) or info[k] < 0:
                    errors.append(f"{label}.{k} must be an integer >= 0")

            expected_rows = info.get("rows")
            if "rows" in info and (not _is_int(expected_rows) or expected_rows < 1):
                errors.append(f"{label}.rows must be an integer >= 1")
            expected_bytes = info.get("bytes")
            if "bytes" in info and (not _is_int(expected_bytes) or expected_bytes < 0):
                errors.append(f"{label}.bytes must be an integer >= 0")
            expected_sha = info.get("sha256")
            if "sha256" in info and not _is_sha256(expected_sha):
                errors.append(f"{label}.sha256 must be a 64-character hex SHA-256")

            target, path_err = _validate_workload_relative_path(
                root, wid, info.get("path"), label
            )
            if path_err is not None or target is None:
                errors.append(path_err or f"{label}: invalid path")
                continue

            if target in global_seen_paths:
                errors.append(
                    f"{label}: path resolves to the same file as {global_seen_paths[target]}"
                )
            else:
                global_seen_paths[target] = label
            resolved_paths[split_name] = target

            if not target.is_file():
                errors.append(f"{label}: missing file {info.get('path')}")
                continue

            try:
                actual_bytes = target.stat().st_size
                if _is_int(expected_bytes) and actual_bytes != expected_bytes:
                    errors.append(
                        f"{label}: byte size mismatch (expected {expected_bytes}, got {actual_bytes})"
                    )
                actual_sha = sha256_file(target)
                if _is_sha256(expected_sha) and actual_sha != expected_sha:
                    errors.append(
                        f"{label}: sha256 mismatch (expected {expected_sha}, got {actual_sha})"
                    )
                rows = load_raw_rows(target)
            except (OSError, ValueError) as exc:
                errors.append(f"{label}: {exc}")
                continue

            if _is_int(expected_rows) and len(rows) != expected_rows:
                errors.append(
                    f"{label}: row count mismatch (expected {expected_rows}, got {len(rows)})"
                )

            row_errs = _validate_sft_split_rows(rows, label, max_chars)
            errors.extend(row_errs)
            if not row_errs:
                loaded_splits[split_name] = rows

        if (
            "train" in resolved_paths
            and "heldout" in resolved_paths
            and resolved_paths["train"] == resolved_paths["heldout"]
        ):
            errors.append(f"{wid}: train and heldout paths must be distinct")
        elif "train" in loaded_splits and "heldout" in loaded_splits:
            try:
                check_split_disjointness(
                    loaded_splits["train"], loaded_splits["heldout"], label=wid
                )
            except ValueError as exc:
                errors.append(str(exc))

    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic seed-0 S1, S2, and S4 SFT splits and manifest.json."
    )
    parser.add_argument(
        "--input",
        help="local JSON array or JSONL file (Alpaca or Ferrotensor format); runs offline",
    )
    parser.add_argument(
        "--hf-dataset",
        default="yahma/alpaca-cleaned",
        help="Hugging Face dataset repo id when --input is omitted (default: yahma/alpaca-cleaned)",
    )
    parser.add_argument(
        "--hf-file",
        default="alpaca_data_cleaned.json",
        help="filename inside --hf-dataset (default: alpaca_data_cleaned.json)",
    )
    parser.add_argument(
        "--hf-revision",
        help="pinned Hugging Face dataset commit or tag (required for downloads unless --allow-unpinned-download)",
    )
    parser.add_argument(
        "--allow-unpinned-download",
        action="store_true",
        help="allow downloading from Hugging Face without --hf-revision (noncanonical)",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/alpaca-cleaned",
        help="download cache directory when --input is omitted",
    )
    parser.add_argument(
        "--out",
        help="output directory for s1/, s2/, s4/, and manifest.json",
    )
    parser.add_argument(
        "--verify",
        help="verify an existing manifest.json instead of generating splits",
    )
    parser.add_argument(
        "--expected-workloads",
        help="optional comma-separated workload set required when verifying (e.g. S1,S2,S4)",
    )
    parser.add_argument(
        "--expected-sha256",
        help="optional trusted SHA-256 hex digest of manifest.json when verifying",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="deterministic shuffle seed (default: 0)",
    )
    parser.add_argument(
        "--workloads",
        default="S1,S2,S4",
        help="comma-separated subset of S1,S2,S4 (default: S1,S2,S4)",
    )
    parser.add_argument(
        "--dataset-id",
        help="dataset identifier to record in manifest.json",
    )
    parser.add_argument(
        "--dataset-revision",
        help="dataset revision to record in manifest.json",
    )
    parser.add_argument(
        "--tokenizer",
        help="optional tokenizer.json or model directory for effective token count checks",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="count tokens without chat template wrapping when --tokenizer is provided",
    )
    parser.add_argument(
        "--allow-chatml-fallback",
        action="store_true",
        help="allow fallback to ChatML when --tokenizer lacks a detected chat template",
    )
    for wid, defaults in DEFAULT_SPECS.items():
        low = wid.lower()
        parser.add_argument(
            f"--{low}-train",
            type=int,
            default=defaults["train"],
            help=f"training rows for {wid} (default: {defaults['train']})",
        )
        parser.add_argument(
            f"--{low}-heldout",
            type=int,
            default=defaults["heldout"],
            help=f"held-out rows for {wid} (default: {defaults['heldout']})",
        )
        parser.add_argument(
            f"--{low}-max-chars",
            type=int,
            default=defaults["max_chars"],
            help=f"optional max prompt+response characters for {wid} (default: {defaults['max_chars']})",
        )
        parser.add_argument(
            f"--{low}-seq-len",
            type=int,
            default=defaults["seq_len"],
            help=f"sequence length for {wid} token checks (default: {defaults['seq_len']})",
        )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the generated manifest JSON to stdout",
    )
    return parser.parse_args(argv)


def _parse_workload_list(raw: str, flag_name: str) -> list[str]:
    requested = [w.strip().upper() for w in raw.split(",") if w.strip()]
    unknown = [w for w in requested if w not in DEFAULT_SPECS]
    if unknown or not requested:
        raise ValueError(
            f"{flag_name} must choose from {sorted(DEFAULT_SPECS)}, got {raw!r}"
        )
    return requested


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify:
        try:
            expected_set = (
                set(_parse_workload_list(args.expected_workloads, "--expected-workloads"))
                if args.expected_workloads
                else None
            )
            errors = verify_manifest(
                Path(args.verify),
                expected_workloads=expected_set,
                expected_digest=args.expected_sha256,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(f"OK: {args.verify}")
        return 0

    if not args.out:
        print("ERROR: --out is required unless --verify is passed", file=sys.stderr)
        return 2

    try:
        requested = _parse_workload_list(args.workloads, "--workloads")
        specs: dict[str, dict[str, Any]] = {}
        for wid in requested:
            low = wid.lower()
            spec = {
                "train": getattr(args, f"{low}_train"),
                "heldout": getattr(args, f"{low}_heldout"),
                "max_chars": getattr(args, f"{low}_max_chars"),
                "seq_len": getattr(args, f"{low}_seq_len"),
            }
            _validate_split_params(
                spec["train"],
                spec["heldout"],
                args.seed,
                spec["max_chars"],
                seq_len=spec["seq_len"],
            )
            specs[wid] = spec
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        input_path, dataset_id, dataset_revision, unpinned = resolve_input_file(args)
        tok_path = Path(args.tokenizer) if args.tokenizer else None
        manifest = prepare_workloads(
            input_path=input_path,
            out_dir=Path(args.out),
            specs=specs,
            seed=args.seed,
            dataset_id=dataset_id,
            dataset_revision=dataset_revision,
            tokenizer_path=tok_path,
            use_chat_template=not args.no_chat_template,
            allow_chatml_fallback=bool(args.allow_chatml_fallback),
            unpinned_download=unpinned,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(f"wrote {Path(args.out) / 'manifest.json'}")
        for wid, entry in sorted(manifest["workloads"].items()):
            tr = entry["train"]
            ho = entry["heldout"]
            print(
                f"  {wid}: train {tr['rows']} rows ({tr['sha256'][:12]}), "
                f"heldout {ho['rows']} rows ({ho['sha256'][:12]})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
