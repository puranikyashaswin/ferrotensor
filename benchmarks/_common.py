"""Shared standard-library helpers for benchmark scripts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

NON_EMPTY_STR_RE = re.compile(r"[^\s\u001c-\u001f\u0085\ufeff]")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and NON_EMPTY_STR_RE.search(value) is not None


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant {token!r} is not allowed")


def parse_json_strict(text: str) -> Any:
    """Parse JSON strictly, rejecting duplicate object keys and NaN/Infinity."""
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_object,
    )


def load_json_file(path: Path) -> Any:
    return parse_json_strict(path.read_text(encoding="utf-8"))


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSON array or JSONL file using physical newline splitting."""
    raw_text = path.read_text(encoding="utf-8-sig")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.strip()
    if not stripped:
        return []
    if stripped[0] == "[":
        try:
            data = parse_json_strict(stripped)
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
            item = parse_json_strict(line)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{line_no}: expected a JSON object")
        rows.append(item)
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=str(path.parent))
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
