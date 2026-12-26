#!/usr/bin/env python3
"""Validate benchmark result files against benchmarks/results_schema.json.

Checks structure, required groups and fields, strict lexical integer
serialization (rejecting booleans and floats such as 1.0), finite IEEE 754
binary64 numeric values, enumerations, numeric ranges, cross-field invariants
(including bidirectional LoRA metadata, startup_seconds <= total_seconds, and
peak_mib_method whenever peak_mib is present), run-series consistency across
proof.series_id, duplicate JSON object members, allowlisted environment
switches, and defense-in-depth privacy hygiene without echoing raw identifiers,
keys, or offending strings in diagnostics.

Runs with Python 3 standard library only:

    python3 -I benchmarks/check_results.py benchmarks/results.json

Exit codes:
    0  every input file is valid
    1  one or more validation or parse errors were found
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_RUN_COUNT = 1000
MAX_JSON_DEPTH = 64

REQUIRED_GROUPS = (
    "identity",
    "machine",
    "path",
    "state",
    "job",
    "result",
    "proof",
)

GROUP_FIELDS: dict[str, tuple[str, ...]] = {
    "identity": ("record_id", "date", "workload_id", "tool", "tool_version"),
    "machine": ("gpu_name", "gpu_memory_mib", "driver_version", "os_kernel", "cpu", "ram_mib"),
    "path": ("backend", "adapter_type", "coop_matrix", "env_switches"),
    "state": ("power_source", "power_mode", "thermal_start", "thermal_end", "other_gpu_load"),
    "job": (
        "model_id",
        "model_revision",
        "data_id",
        "data_revision",
        "seed",
        "seq_len",
        "batch_size",
        "grad_accum",
        "steps",
        "lora_rank",
        "lora_targets",
        "base_precision",
    ),
    "result": (
        "startup_seconds",
        "steady_rate",
        "steady_unit",
        "total_seconds",
        "peak_mib",
        "peak_mib_method",
        "held_out_loss",
        "status",
        "error_message",
    ),
    "proof": ("command", "series_id", "run_index", "run_count", "raw_log"),
}

KNOWN_SCHEMA_KEYS = frozenset(REQUIRED_GROUPS) | frozenset().union(*GROUP_FIELDS.values())

WORKLOAD_IDS = frozenset({"S1", "S2", "S3", "S4", "kernel", "data", "eval"})
TRAINING_WORKLOADS = frozenset({"S1", "S2", "S4"})
MODEL_WORKLOADS = frozenset({"S1", "S2", "S3", "S4", "eval"})
DATA_WORKLOADS = frozenset({"S1", "S2", "S4", "eval", "data"})
PRECISION_WORKLOADS = frozenset({"S1", "S2", "S3", "S4", "eval", "kernel"})
BACKENDS = frozenset({"vulkan", "metal", "dx12", "cuda", "cpu"})
ADAPTER_TYPES = frozenset({"real", "software"})
POWER_SOURCES = frozenset({"mains", "battery", "unknown"})
POWER_MODES = frozenset({"normal", "low", "unknown"})
THERMAL_STATES = frozenset({"nominal", "fair", "serious", "critical", "unknown"})
STEADY_UNITS = frozenset({"s/step", "tok/s", "s"})
STATUSES = frozenset({"ok", "failed", "oom"})

NON_EMPTY_STR_RE = re.compile(r"[^\s\u001c-\u001f\u0085\ufeff]")
RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)
ISO_UTC_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|\+00:00)$",
    re.ASCII,
)

# Exact-match allowlisted environment variables and their permitted value domains.
_DEVICE_LIST_RE = re.compile(
    r"^(?:|none|-1|[0-9]{1,3}(?:,[0-9]{1,3})*)$",
    re.ASCII,
)
_BOOL_FLAG_RE = re.compile(
    r"^(?:[Tt][Rr][Uu][Ee]|[Ff][Aa][Ll][Ss][Ee]|0|1|[Yy][Ee][Ss]|[Nn][Oo]|[Oo][Nn]|[Oo][Ff][Ff])$"
)
_POS_INT_RE = re.compile(r"^[1-9][0-9]{0,4}$")

ALLOWED_EXACT_ENV_VARS: dict[str, re.Pattern[str]] = {
    "VK_ICD_FILENAMES": re.compile(
        r"^(?:[Pp][Rr][Ee][Ss][Ee][Nn][Tt]|[Ss][Ee][Tt]|[Uu][Nn][Ss][Ee][Tt]|"
        r"[Tt][Rr][Uu][Ee]|[Ff][Aa][Ll][Ss][Ee]|0|1|"
        r"[Nn][Vv][Ii][Dd][Ii][Aa]|[Mm][Ee][Ss][Aa]|[Ll][Vv][Pp]|[Rr][Aa][Dd][Vv]|"
        r"[Aa][Nn][Vv]|[Ll][Aa][Vv][Aa][Pp][Ii][Pp][Ee]|[Ss][Ww][Ii][Ff][Tt][Ss][Hh][Aa][Dd][Ee][Rr]|"
        r"[Mm][Oo][Ll][Tt][Ee][Nn][Vv][Kk]|[Kk][Oo][Ss][Mm][Ii][Cc][Kk][Rr][Ii][Ss][Pp])$"
    ),
    "CUDA_VISIBLE_DEVICES": _DEVICE_LIST_RE,
    "HIP_VISIBLE_DEVICES": _DEVICE_LIST_RE,
    "ROCR_VISIBLE_DEVICES": _DEVICE_LIST_RE,
    "TOKENIZERS_PARALLELISM": _BOOL_FLAG_RE,
    "OMP_NUM_THREADS": _POS_INT_RE,
    "MKL_NUM_THREADS": _POS_INT_RE,
    "TORCH_COMPILE_BACKEND": re.compile(r"^[A-Za-z0-9_.-]{1,64}$"),
    "TORCH_LOGS": re.compile(r"^[+-]?[A-Za-z0-9_]+(?:,[+-]?[A-Za-z0-9_]+)*$"),
    "PYTORCH_CUDA_ALLOC_CONF": re.compile(
        r"^[A-Za-z0-9_]+:[A-Za-z0-9_.-]+(?:,[A-Za-z0-9_]+:[A-Za-z0-9_.-]+)*$"
    ),
    "MESA_VK_DEVICE_SELECT": re.compile(r"^(?:list|[0-9a-fA-F:]+!?)$"),
    "DRI_PRIME": re.compile(
        r"^(?:[0-9]{1,3}|[0-9a-fA-F]{4}:[0-9a-fA-F]{4}|pci-[0-9a-fA-F_]+!?)$"
    ),
}

ALLOWED_PREFIX_ENV_RE = re.compile(
    r"^(?!.*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|"
    r"CREDENTIAL|AUTH|COOKIE|PROXY|HOST|HOME|USER|LOGNAME|SSH_))"
    r"(?:FERROTENSOR|WGPU|VLLM|LLAMA|UNSLOTH|TRITON)_[A-Z0-9_]{1,64}$"
)
ALLOWED_PREFIX_ENV_VALUE_RE = re.compile(r"^[A-Za-z0-9_.,:+-]{1,128}$")

FORBIDDEN_ENV_KEY_TOKENS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "ACCESS_KEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "PROXY",
    "HOST",
    "HOME",
    "USER",
    "LOGNAME",
    "SSH_",
)

_CREDENTIAL_KEY_TOKENS = (
    "TOKEN",
    "SECRETS?",
    "PASSWORD",
    "PASSWD",
    "API[_-]KEY",
    "ACCESS[_-]KEY",
    "PRIVATE[_-]KEY",
    "CREDENTIALS?",
    "AUTH",
    "COOKIES?",
)
_CREDENTIAL_KEY_ALT = "|".join(_CREDENTIAL_KEY_TOKENS)

# Defense-in-depth privacy patterns scanned across every string value and
# non-schema key inside every record.
PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Hugging Face token",
        re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}"),
    ),
    (
        "secret key token",
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{4,}"),
    ),
    (
        "GitHub token",
        re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9_]{4,}|github_pat_[A-Za-z0-9_]{4,})"),
    ),
    (
        "AWS access key",
        re.compile(r"(?<![A-Za-z0-9])(?:AKIA[0-9A-Z]{4,}|ASIA[0-9A-Z]{16})"),
    ),
    (
        "API key or Slack token",
        re.compile(r"(?<![A-Za-z0-9_])(?:AIza[0-9A-Za-z_-]{10,}|xox[baprs]-[A-Za-z0-9-]{6,})"),
    ),
    (
        "Bearer credential",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    ),
    (
        "private key header",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ),
    (
        "credential assignment",
        re.compile(
            r"(?:^|[\s,;\"'])(?:"
            r"(?:-{1,2})?(?:[A-Z0-9_-]*[_-])?"
            r"(?:" + _CREDENTIAL_KEY_ALT + r")(?:[_-][A-Z0-9_-]*)?\s*=\s*\S+"
            r"|"
            r"-{1,2}(?:[A-Z0-9_-]*[_-])?"
            r"(?:" + _CREDENTIAL_KEY_ALT + r")"
            r"(?:[_-](?:KEY|ID|VALUE|TOKEN|SECRET|HEADER|FILE))?\s+\S+"
            r")",
            re.IGNORECASE | re.ASCII,
        ),
    ),
    (
        "URL credentials",
        re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@"),
    ),
    (
        "Linux home path",
        re.compile(r"(?<![A-Za-z0-9_])/(?:home|root|var/home)/"),
    ),
    (
        "macOS home path",
        re.compile(r"(?<![A-Za-z0-9_])/Users/"),
    ),
    (
        "Windows home path",
        re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.IGNORECASE),
    ),
    (
        "email or user@host identifier",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z][A-Za-z0-9.-]*"),
    ),
    (
        "local or internal hostname",
        re.compile(
            r"\b[A-Za-z0-9][A-Za-z0-9-]*\.(?:local|lan|internal|home\.arpa|corp|compute\.internal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cloud or OS default hostname",
        re.compile(
            r"(?<![A-Za-z0-9_-])(?:ip-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}|"
            r"ec2-\d{1,3}-\d{1,3}-\d{1,3}-\d{1,3}|"
            r"DESKTOP-[A-Z0-9]{6,}|LAPTOP-[A-Z0-9]{6,}|WIN-[A-Z0-9]{8,})\b",
            re.ASCII,
        ),
    ),
    (
        "private IPv4 address",
        re.compile(
            r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|"
            r"192\.168(?:\.\d{1,3}){2}|"
            r"172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2})(?![0-9.])",
            re.ASCII,
        ),
    ),
    (
        "host or user environment assignment",
        re.compile(
            r"(?:^|[\s,;\"'])(?:USER|USERNAME|LOGNAME|HOSTNAME|COMPUTERNAME|"
            r"HOME|USERPROFILE|HOMEPATH)\s*=\s*\S+"
        ),
    ),
)

FORBIDDEN_ENV_IDENTITY_KEYS = frozenset(
    {
        "USER",
        "USERNAME",
        "LOGNAME",
        "HOME",
        "HOMEPATH",
        "USERPROFILE",
        "HOST",
        "HOSTNAME",
        "COMPUTERNAME",
        "SSH_CLIENT",
        "SSH_CONNECTION",
        "SSH_TTY",
    }
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and NON_EMPTY_STR_RE.search(value) is not None


def _valid_iso_utc(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    match = ISO_UTC_RE.fullmatch(value)
    if match is None:
        return False
    base, frac = match.group(1), match.group(2)
    if frac is not None:
        frac6 = (frac + "000000")[:6]
        normalized = f"{base}.{frac6}+00:00"
    else:
        normalized = f"{base}+00:00"
    try:
        dt = datetime.datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return dt.utcoffset() == datetime.timedelta(0)


def config_fingerprint(
    rec: dict[str, Any],
    *,
    include_peak_method: bool = True,
) -> tuple[str, str]:
    """Return `(sha256_hex, canonical_json)` for all controlled benchmark fields."""
    ident = rec["identity"]
    mach = rec["machine"]
    path = rec["path"]
    state = rec["state"]
    job = rec["job"]
    res = rec["result"]

    canonical_obj: dict[str, Any] = {
        "workload_id": ident["workload_id"],
        "gpu_name": mach["gpu_name"],
        "gpu_memory_mib": float(mach["gpu_memory_mib"]),
        "driver_version": mach["driver_version"],
        "os_kernel": mach["os_kernel"],
        "cpu": mach["cpu"],
        "ram_mib": float(mach["ram_mib"]),
        "backend": path["backend"],
        "adapter_type": path["adapter_type"],
        "coop_matrix": bool(path["coop_matrix"]),
        "env_switches": sorted([k, v] for k, v in path["env_switches"].items()),
        "power_source": state["power_source"],
        "power_mode": state["power_mode"],
        "other_gpu_load": state["other_gpu_load"],
        "model_id": job["model_id"],
        "model_revision": job["model_revision"],
        "data_id": job["data_id"],
        "data_revision": job["data_revision"],
        "seed": job["seed"],
        "seq_len": job["seq_len"],
        "batch_size": job["batch_size"],
        "grad_accum": job["grad_accum"],
        "steps": job["steps"],
        "lora_rank": job["lora_rank"] or 0,
        "lora_targets": sorted(job["lora_targets"]),
        "base_precision": job["base_precision"],
        "tool": ident["tool"],
        "tool_version": ident["tool_version"],
        "steady_unit": res["steady_unit"],
    }
    if include_peak_method:
        canonical_obj["peak_mib_method"] = res["peak_mib_method"]
    canonical_json = json.dumps(
        canonical_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return digest, canonical_json


def _validate_env_switch(key: str, value: str) -> str | None:
    """Validate an env_switches entry against the allowlist; return error reason or None."""
    if not _is_non_empty_str(key):
        return "disallowed or empty variable name"
    exact_re = ALLOWED_EXACT_ENV_VARS.get(key)
    if exact_re is not None:
        if not exact_re.fullmatch(value):
            return "value does not match allowed domain"
        return None
    upper = key.upper()
    if upper in FORBIDDEN_ENV_IDENTITY_KEYS or any(
        tok in upper for tok in FORBIDDEN_ENV_KEY_TOKENS
    ):
        return "disallowed or credential-bearing variable"
    if not ALLOWED_PREFIX_ENV_RE.fullmatch(key):
        return "disallowed or credential-bearing variable"
    if not ALLOWED_PREFIX_ENV_VALUE_RE.fullmatch(value):
        return "value does not match allowed domain"
    return None


def _check_privacy(
    obj: Any,
    location: str,
    errors: list[str],
    extra_forbidden: tuple[str, ...] = (),
    *,
    allowed_keys: frozenset[str] = frozenset(),
    nested_allowed_keys: dict[str, frozenset[str]] | None = None,
    depth: int = 0,
) -> None:
    """Recursively scan all strings and keys without echoing raw secrets or names."""
    if depth > MAX_JSON_DEPTH:
        errors.append(f"{location}: JSON nesting depth exceeds limit ({MAX_JSON_DEPTH})")
        return
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
        except UnicodeEncodeError:
            errors.append(f"{location}: string contains invalid UTF-8 surrogate code point")
        for label, pattern in PRIVACY_PATTERNS:
            if pattern.search(obj):
                errors.append(f"{location}: possible privacy leak ({label})")
        folded = obj.casefold()
        for literal in extra_forbidden:
            if literal and literal.casefold() in folded:
                errors.append(f"{location}: forbidden identifier present")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_privacy(
                item,
                f"{location}[{idx}]",
                errors,
                extra_forbidden,
                depth=depth + 1,
            )
        return
    if isinstance(obj, dict):
        for entry_idx, (key, val) in enumerate(obj.items()):
            if isinstance(key, str) and key in allowed_keys:
                child_loc = f"{location}.{key}"
                child_allowed = (
                    nested_allowed_keys.get(key, frozenset())
                    if nested_allowed_keys is not None
                    else frozenset()
                )
            else:
                child_loc = f"{location}[entry {entry_idx}]"
                child_allowed = frozenset()
                if isinstance(key, str):
                    _check_privacy(
                        key,
                        f"{location}[entry {entry_idx}] (key)",
                        errors,
                        extra_forbidden,
                        depth=depth + 1,
                    )
            _check_privacy(
                val,
                child_loc,
                errors,
                extra_forbidden,
                allowed_keys=child_allowed,
                depth=depth + 1,
            )


def _check_group_keys(
    group: Any,
    group_name: str,
    prefix: str,
    errors: list[str],
) -> bool:
    if not isinstance(group, dict):
        errors.append(f"{prefix}: {group_name} must be an object")
        return False
    expected = GROUP_FIELDS[group_name]
    expected_set = set(expected)
    missing = [k for k in expected if k not in group]
    for k in missing:
        errors.append(f"{prefix}: missing required field {group_name}.{k}")
    for entry_idx, key in enumerate(group):
        if key not in expected_set:
            errors.append(f"{prefix}: unexpected field in {group_name} at entry {entry_idx}")
    return len(missing) == 0


def validate_record(
    record: Any,
    index: int,
    seen_ids: dict[str, int],
    extra_forbidden: tuple[str, ...] = (),
) -> tuple[list[str], tuple[str, int, int] | None]:
    """Validate one benchmark record and return `(errors, series_tuple)`."""
    errors: list[str] = []
    prefix = f"record[{index}]"
    if not isinstance(record, dict):
        return [f"{prefix}: must be a JSON object"], None

    required_set = set(REQUIRED_GROUPS)
    for g in REQUIRED_GROUPS:
        if g not in record:
            errors.append(f"{prefix}: missing required group {g!r}")
    for entry_idx, key in enumerate(record):
        if key not in required_set:
            errors.append(f"{prefix}: unexpected top-level group at entry {entry_idx}")

    workload_id: str | None = None
    series_entry: tuple[str, int, int] | None = None

    # 1. identity
    if "identity" in record and _check_group_keys(record["identity"], "identity", prefix, errors):
        ident = record["identity"]
        rid = ident["record_id"]
        if not isinstance(rid, str) or not RECORD_ID_RE.fullmatch(rid):
            errors.append(
                f"{prefix}: identity.record_id must match {RECORD_ID_RE.pattern}"
            )
        elif rid in seen_ids:
            errors.append(
                f"{prefix}: duplicate identity.record_id (first seen at record[{seen_ids[rid]}])"
            )
        else:
            seen_ids[rid] = index

        if not _valid_iso_utc(ident["date"]):
            errors.append(
                f"{prefix}: identity.date must be an ISO-8601 UTC timestamp "
                "(for example 2026-12-26T09:00:00Z)"
            )

        wid = ident["workload_id"]
        if not isinstance(wid, str) or wid not in WORKLOAD_IDS:
            errors.append(
                f"{prefix}: identity.workload_id must be one of {sorted(WORKLOAD_IDS)}"
            )
        else:
            workload_id = wid

        for field in ("tool", "tool_version"):
            if not _is_non_empty_str(ident[field]):
                errors.append(f"{prefix}: identity.{field} must be a non-empty string")

    # 2. machine
    if "machine" in record and _check_group_keys(record["machine"], "machine", prefix, errors):
        mach = record["machine"]
        for field in ("gpu_name", "driver_version", "os_kernel", "cpu"):
            if not _is_non_empty_str(mach[field]):
                errors.append(f"{prefix}: machine.{field} must be a non-empty string")
        if not _is_finite_number(mach["gpu_memory_mib"]) or mach["gpu_memory_mib"] < 0:
            errors.append(f"{prefix}: machine.gpu_memory_mib must be a finite number >= 0")
        if not _is_finite_number(mach["ram_mib"]) or mach["ram_mib"] <= 0:
            errors.append(f"{prefix}: machine.ram_mib must be a finite number > 0")

    # 3. path
    if "path" in record and _check_group_keys(record["path"], "path", prefix, errors):
        path = record["path"]
        if not isinstance(path["backend"], str) or path["backend"] not in BACKENDS:
            errors.append(f"{prefix}: path.backend must be one of {sorted(BACKENDS)}")
        if not isinstance(path["adapter_type"], str) or path["adapter_type"] not in ADAPTER_TYPES:
            errors.append(
                f"{prefix}: path.adapter_type must be one of {sorted(ADAPTER_TYPES)}"
            )
        if not isinstance(path["coop_matrix"], bool):
            errors.append(f"{prefix}: path.coop_matrix must be a boolean")
        env = path["env_switches"]
        if not isinstance(env, dict):
            errors.append(f"{prefix}: path.env_switches must be an object")
        else:
            for entry_idx, (k, v) in enumerate(env.items()):
                if not isinstance(k, str):
                    errors.append(
                        f"{prefix}.path.env_switches[entry {entry_idx}]: variable name must be a string"
                    )
                    continue
                if not isinstance(v, str):
                    errors.append(
                        f"{prefix}.path.env_switches[entry {entry_idx}]: value must be a string"
                    )
                    continue
                reason = _validate_env_switch(k, v)
                if reason is not None:
                    errors.append(f"{prefix}.path.env_switches[entry {entry_idx}]: {reason}")

    # 4. state
    if "state" in record and _check_group_keys(record["state"], "state", prefix, errors):
        st = record["state"]
        if not isinstance(st["power_source"], str) or st["power_source"] not in POWER_SOURCES:
            errors.append(
                f"{prefix}: state.power_source must be one of {sorted(POWER_SOURCES)}"
            )
        if not isinstance(st["power_mode"], str) or st["power_mode"] not in POWER_MODES:
            errors.append(
                f"{prefix}: state.power_mode must be one of {sorted(POWER_MODES)}"
            )
        for field in ("thermal_start", "thermal_end"):
            if not isinstance(st[field], str) or st[field] not in THERMAL_STATES:
                errors.append(
                    f"{prefix}: state.{field} must be one of {sorted(THERMAL_STATES)}"
                )
        if not _is_non_empty_str(st["other_gpu_load"]):
            errors.append(f"{prefix}: state.other_gpu_load must be a non-empty string")

    # 5. job
    if "job" in record and _check_group_keys(record["job"], "job", prefix, errors):
        job = record["job"]
        is_training = workload_id in TRAINING_WORKLOADS
        require_model = workload_id in MODEL_WORKLOADS
        require_data = workload_id in DATA_WORKLOADS
        require_precision = workload_id in PRECISION_WORKLOADS

        for field in ("model_id", "model_revision"):
            val = job[field]
            if val is None:
                if require_model:
                    errors.append(f"{prefix}: job.{field} must be a non-empty string")
            elif not _is_non_empty_str(val):
                errors.append(f"{prefix}: job.{field} must be a non-empty string")

        for field in ("data_id", "data_revision"):
            val = job[field]
            if val is None:
                if require_data:
                    errors.append(f"{prefix}: job.{field} must be a non-empty string")
            elif not _is_non_empty_str(val):
                errors.append(f"{prefix}: job.{field} must be a non-empty string")

        seed = job["seed"]
        if seed is None:
            if require_model:
                errors.append(f"{prefix}: job.seed must be an integer >= 0")
        elif not _is_int(seed) or seed < 0:
            errors.append(f"{prefix}: job.seed must be an integer >= 0")

        for field in ("seq_len", "batch_size"):
            val = job[field]
            if val is None:
                if require_model:
                    errors.append(f"{prefix}: job.{field} must be an integer >= 1")
            elif not _is_int(val) or val < 1:
                errors.append(f"{prefix}: job.{field} must be an integer >= 1")

        grad_accum = job["grad_accum"]
        if grad_accum is None:
            if is_training:
                errors.append(f"{prefix}: job.grad_accum must be an integer >= 1")
        elif not _is_int(grad_accum) or grad_accum < 1:
            errors.append(f"{prefix}: job.grad_accum must be an integer >= 1")

        steps = job["steps"]
        if steps is None:
            if is_training:
                errors.append(f"{prefix}: job.steps must be an integer >= 1")
        elif not _is_int(steps) or (is_training and steps < 1) or steps < 0:
            min_steps = 1 if is_training else 0
            errors.append(f"{prefix}: job.steps must be an integer >= {min_steps}")

        lora_rank = job["lora_rank"]
        valid_rank = lora_rank is None or (_is_int(lora_rank) and lora_rank >= 0)
        if not valid_rank:
            errors.append(f"{prefix}: job.lora_rank must be an integer >= 0 or null")

        targets = job["lora_targets"]
        valid_targets = isinstance(targets, list) and all(_is_non_empty_str(t) for t in targets)
        if not valid_targets:
            errors.append(f"{prefix}: job.lora_targets must be a list of non-empty strings")
        elif valid_rank:
            lora_enabled = _is_int(lora_rank) and lora_rank > 0
            if lora_enabled != bool(targets):
                errors.append(
                    f"{prefix}: job.lora_targets must be non-empty if and only if job.lora_rank > 0"
                )

        base_prec = job["base_precision"]
        if base_prec is None:
            if require_precision:
                errors.append(f"{prefix}: job.base_precision must be a non-empty string")
        elif not _is_non_empty_str(base_prec):
            errors.append(f"{prefix}: job.base_precision must be a non-empty string")

    # 6. result
    if "result" in record and _check_group_keys(record["result"], "result", prefix, errors):
        res = record["result"]
        status = res["status"]
        valid_status = isinstance(status, str) and status in STATUSES
        if not valid_status:
            errors.append(f"{prefix}: result.status must be one of {sorted(STATUSES)}")
        if not isinstance(res["steady_unit"], str) or res["steady_unit"] not in STEADY_UNITS:
            errors.append(
                f"{prefix}: result.steady_unit must be one of {sorted(STEADY_UNITS)}"
            )

        is_ok = valid_status and status == "ok"
        is_failed = valid_status and status in {"failed", "oom"}

        startup = res["startup_seconds"]
        if startup is None:
            if is_ok:
                errors.append(f"{prefix}: result.startup_seconds must be a finite number >= 0")
        elif not _is_finite_number(startup) or startup < 0:
            errors.append(f"{prefix}: result.startup_seconds must be a finite number >= 0")

        steady = res["steady_rate"]
        if steady is None:
            if is_ok:
                errors.append(f"{prefix}: result.steady_rate must be a finite number > 0")
        elif not _is_finite_number(steady) or steady <= 0:
            errors.append(f"{prefix}: result.steady_rate must be a finite number > 0")

        total = res["total_seconds"]
        if total is None:
            if is_ok:
                errors.append(f"{prefix}: result.total_seconds must be a finite number > 0")
        elif not _is_finite_number(total) or (is_ok and total <= 0) or total < 0:
            bound = "> 0" if is_ok else ">= 0"
            errors.append(f"{prefix}: result.total_seconds must be a finite number {bound}")

        if (
            _is_finite_number(startup)
            and _is_finite_number(total)
            and startup > total
        ):
            errors.append(
                f"{prefix}: result.startup_seconds must be <= result.total_seconds"
            )

        peak = res["peak_mib"]
        if peak is None:
            if is_ok:
                errors.append(f"{prefix}: result.peak_mib must be a finite number >= 0")
        elif not _is_finite_number(peak) or peak < 0:
            errors.append(f"{prefix}: result.peak_mib must be a finite number >= 0")

        peak_method = res["peak_mib_method"]
        if peak_method is None:
            if is_ok or peak is not None:
                errors.append(f"{prefix}: result.peak_mib_method must be a non-empty string")
        elif not _is_non_empty_str(peak_method):
            errors.append(f"{prefix}: result.peak_mib_method must be a non-empty string")

        held_out = res["held_out_loss"]
        if held_out is None:
            if is_ok and workload_id in TRAINING_WORKLOADS:
                errors.append(
                    f"{prefix}: result.held_out_loss is required for training workload {workload_id}"
                )
        elif not _is_finite_number(held_out) or held_out < 0:
            errors.append(f"{prefix}: result.held_out_loss must be a finite number >= 0 or null")

        err_msg = res["error_message"]
        if is_ok and err_msg is not None:
            errors.append(f"{prefix}: result.error_message must be null when status is 'ok'")
        elif is_failed and not _is_non_empty_str(err_msg):
            errors.append(
                f"{prefix}: result.error_message must be a non-empty string when status is {status!r}"
            )
        elif err_msg is not None and not _is_non_empty_str(err_msg):
            errors.append(f"{prefix}: result.error_message must be null or a non-empty string")

    # 7. proof
    if "proof" in record and _check_group_keys(record["proof"], "proof", prefix, errors):
        proof = record["proof"]
        for field in ("command", "series_id", "raw_log"):
            if not _is_non_empty_str(proof[field]):
                errors.append(f"{prefix}: proof.{field} must be a non-empty string")
        run_index = proof["run_index"]
        run_count = proof["run_count"]
        if not _is_int(run_index) or run_index < 1 or run_index > MAX_RUN_COUNT:
            errors.append(
                f"{prefix}: proof.run_index must be an integer between 1 and {MAX_RUN_COUNT}"
            )
        if not _is_int(run_count) or run_count < 1 or run_count > MAX_RUN_COUNT:
            errors.append(
                f"{prefix}: proof.run_count must be an integer between 1 and {MAX_RUN_COUNT}"
            )
        if _is_int(run_index) and _is_int(run_count) and run_index > run_count:
            errors.append(
                f"{prefix}: proof.run_index ({run_index}) must be <= proof.run_count ({run_count})"
            )
        if (
            _is_non_empty_str(proof["series_id"])
            and _is_int(run_index)
            and 1 <= run_index <= MAX_RUN_COUNT
            and _is_int(run_count)
            and 1 <= run_count <= MAX_RUN_COUNT
            and run_index <= run_count
        ):
            series_entry = (proof["series_id"], run_index, run_count)

    # Defense-in-depth privacy scan across the entire record.
    _check_privacy(
        record,
        prefix,
        errors,
        extra_forbidden=extra_forbidden,
        allowed_keys=frozenset(REQUIRED_GROUPS),
        nested_allowed_keys={g: frozenset(fs) for g, fs in GROUP_FIELDS.items()},
    )

    return errors, series_entry


def validate_document(
    data: Any,
    extra_forbidden: tuple[str, ...] = (),
    *,
    require_complete_series: bool = True,
) -> list[str]:
    """Validate a parsed results JSON document and return all errors."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["top-level document must be a JSON object"]

    expected_top = {"schema_version", "records"}
    for k in sorted(expected_top - set(data)):
        errors.append(f"missing top-level key {k!r}")
    for entry_idx, key in enumerate(data):
        if key not in expected_top:
            errors.append(f"unexpected top-level key at entry {entry_idx}")

    if "schema_version" in data:
        sv = data["schema_version"]
        if not _is_int(sv) or sv != SCHEMA_VERSION:
            errors.append(
                f"schema_version must be integer {SCHEMA_VERSION}, got {type(sv).__name__}"
            )

    if "records" in data:
        records = data["records"]
        if not isinstance(records, list):
            errors.append("records must be a JSON array")
        else:
            seen_ids: dict[str, int] = {}
            series_state: dict[str, dict[str, Any]] = {}
            for idx, rec in enumerate(records):
                rec_errors, series_entry = validate_record(
                    rec, idx, seen_ids, extra_forbidden=extra_forbidden
                )
                errors.extend(rec_errors)
                if series_entry is not None:
                    series_id, run_index, run_count = series_entry
                    series_fp: tuple[str, str] | None = None
                    if not rec_errors:
                        series_fp = config_fingerprint(rec, include_peak_method=False)
                    info = series_state.get(series_id)
                    if info is None:
                        series_state[series_id] = {
                            "first_record": idx,
                            "run_count": run_count,
                            "consistent_count": True,
                            "indices": {run_index: idx},
                            "fingerprint": series_fp,
                        }
                    else:
                        if run_count != info["run_count"]:
                            info["consistent_count"] = False
                            errors.append(
                                f"record[{idx}]: proof.run_count ({run_count}) does not match "
                                f"series started at record[{info['first_record']}] ({info['run_count']})"
                            )
                        if run_index in info["indices"]:
                            errors.append(
                                f"record[{idx}]: duplicate proof.run_index ({run_index}) in "
                                f"series started at record[{info['first_record']}] "
                                f"(first seen at record[{info['indices'][run_index]}])"
                            )
                        else:
                            info["indices"][run_index] = idx
                        if series_fp is not None:
                            if info["fingerprint"] is None:
                                info["fingerprint"] = series_fp
                            elif series_fp != info["fingerprint"]:
                                errors.append(
                                    f"record[{idx}]: configuration does not match "
                                    f"series started at record[{info['first_record']}]"
                                )

            if require_complete_series:
                for info in series_state.values():
                    if not info["consistent_count"]:
                        continue
                    missing_count = info["run_count"] - len(info["indices"])
                    if missing_count > 0:
                        errors.append(
                            f"record[{info['first_record']}]: incomplete run series; "
                            f"missing {missing_count} of {info['run_count']} runs"
                        )

    return errors


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant {token!r} is not allowed")


def load_results_file(path: Path) -> Any:
    """Parse a JSON file strictly, rejecting duplicate members and NaN/Infinity."""
    text = path.read_text(encoding="utf-8")
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_object,
    )


def validate_file(
    path: Path,
    extra_forbidden: tuple[str, ...] = (),
    *,
    require_complete_series: bool = True,
) -> list[str]:
    """Load and validate a results JSON file, returning formatted errors."""
    try:
        data = load_results_file(path)
    except OSError as exc:
        return [f"{path}: cannot read file: {exc}"]
    except (ValueError, RecursionError) as exc:
        return [f"{path}: invalid JSON: {exc}"]
    return [
        f"{path}: {err}"
        for err in validate_document(
            data,
            extra_forbidden=extra_forbidden,
            require_complete_series=require_complete_series,
        )
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_path = Path(__file__).resolve().parent / "results.json"
    parser = argparse.ArgumentParser(
        description="Validate benchmark results JSON files against the schema and privacy rules."
    )
    parser.add_argument(
        "files",
        nargs="*",
        default=[str(default_path)],
        help="results JSON file(s) to check (default: benchmarks/results.json)",
    )
    parser.add_argument(
        "--forbid",
        action="append",
        default=[],
        metavar="TEXT",
        help="additional literal identifier to reject anywhere in a record (repeatable)",
    )
    parser.add_argument(
        "--allow-partial-series",
        action="store_true",
        help="allow incomplete proof.series_id run coverage (duplicates and count mismatches still fail)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress ok status output on stdout",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    extra_forbidden = tuple(s for s in args.forbid if s)
    require_complete = not args.allow_partial_series
    all_errors: list[str] = []
    checked_counts: list[tuple[str, int]] = []

    for raw_path in args.files:
        path = Path(raw_path)
        try:
            doc = load_results_file(path)
        except OSError as exc:
            all_errors.append(f"{path}: cannot read file: {exc}")
            continue
        except (ValueError, RecursionError) as exc:
            all_errors.append(f"{path}: invalid JSON: {exc}")
            continue
        errs = validate_document(
            doc,
            extra_forbidden=extra_forbidden,
            require_complete_series=require_complete,
        )
        if errs:
            all_errors.extend(f"{path}: {err}" for err in errs)
        else:
            checked_counts.append((str(path), len(doc["records"])))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if not args.quiet:
        for path_str, count in checked_counts:
            noun = "record" if count == 1 else "records"
            print(f"OK: {path_str} ({count} {noun})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
