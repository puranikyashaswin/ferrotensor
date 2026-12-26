#!/usr/bin/env python3
"""Validate benchmark result files against declarative field and privacy rules.

Checks structure, required groups and fields, strict integer serialization,
finite IEEE 754 binary64 numbers, enumerations, numeric ranges, cross-field
invariants, run-series consistency across proof.series_id, duplicate JSON
object members, allowlisted environment switches, and privacy hygiene without
echoing raw identifiers, keys, or offending strings in diagnostics.

Runs with Python 3 standard library only:

    python3 -I benchmarks/check_results.py benchmarks/results.json
    python3 -I benchmarks/check_results.py --print-schema

Exit codes:
    0  every input file is valid (or schema printed)
    1  one or more validation or parse errors were found
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common
from _common import NON_EMPTY_STR_RE, is_finite_number, is_int, is_non_empty_str

SCHEMA_VERSION = 1
MAX_RUN_COUNT = 1000
MAX_JSON_DEPTH = 64

REQUIRED_GROUPS = ("identity", "machine", "path", "state", "job", "result", "proof")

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

RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$", re.ASCII)
ISO_UTC_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(?:Z|\+00:00)$",
    re.ASCII,
)

# Declarative field rules: (group, field, kind, param, nullable_when).
FIELD_RULES: tuple[tuple[str, str, str, Any, str], ...] = (
    ("identity", "record_id", "record_id", RECORD_ID_RE.pattern, "never"),
    ("identity", "date", "iso_utc", None, "never"),
    ("identity", "workload_id", "enum", WORKLOAD_IDS, "never"),
    ("identity", "tool", "str", None, "never"),
    ("identity", "tool_version", "str", None, "never"),
    ("machine", "gpu_name", "str", None, "never"),
    ("machine", "gpu_memory_mib", "num_ge", 0, "never"),
    ("machine", "driver_version", "str", None, "never"),
    ("machine", "os_kernel", "str", None, "never"),
    ("machine", "cpu", "str", None, "never"),
    ("machine", "ram_mib", "num_gt", 0, "never"),
    ("path", "backend", "enum", BACKENDS, "never"),
    ("path", "adapter_type", "enum", ADAPTER_TYPES, "never"),
    ("path", "coop_matrix", "bool", None, "never"),
    ("path", "env_switches", "env_map", None, "never"),
    ("state", "power_source", "enum", POWER_SOURCES, "never"),
    ("state", "power_mode", "enum", POWER_MODES, "never"),
    ("state", "thermal_start", "enum", THERMAL_STATES, "never"),
    ("state", "thermal_end", "enum", THERMAL_STATES, "never"),
    ("state", "other_gpu_load", "str", None, "never"),
    ("job", "model_id", "str", None, "not_model"),
    ("job", "model_revision", "str", None, "not_model"),
    ("job", "data_id", "str", None, "not_data"),
    ("job", "data_revision", "str", None, "not_data"),
    ("job", "seed", "int_min", 0, "not_model"),
    ("job", "seq_len", "int_min", 1, "not_model"),
    ("job", "batch_size", "int_min", 1, "not_model"),
    ("job", "grad_accum", "int_min", 1, "not_training"),
    ("job", "steps", "steps_min", 0, "not_training"),
    ("job", "lora_rank", "int_min", 0, "always"),
    ("job", "lora_targets", "str_list", None, "never"),
    ("job", "base_precision", "str", None, "not_precision"),
    ("result", "startup_seconds", "num_ge", 0, "not_ok"),
    ("result", "steady_rate", "num_gt", 0, "not_ok"),
    ("result", "steady_unit", "enum", STEADY_UNITS, "never"),
    ("result", "total_seconds", "total_seconds", 0, "not_ok"),
    ("result", "peak_mib", "num_ge", 0, "not_ok"),
    ("result", "peak_mib_method", "str", None, "not_ok"),
    ("result", "held_out_loss", "num_ge", 0, "not_ok_training"),
    ("result", "status", "enum", STATUSES, "never"),
    ("result", "error_message", "str", None, "always"),
    ("proof", "command", "str", None, "never"),
    ("proof", "series_id", "str", None, "never"),
    ("proof", "run_index", "int_range", (1, MAX_RUN_COUNT), "never"),
    ("proof", "run_count", "int_range", (1, MAX_RUN_COUNT), "never"),
    ("proof", "raw_log", "str", None, "never"),
)

GROUP_FIELDS: dict[str, tuple[str, ...]] = {
    group: tuple(field for grp, field, *_ in FIELD_RULES if grp == group)
    for group in REQUIRED_GROUPS
}

_DEVICE_LIST_RE = re.compile(r"^(?:|none|-1|[0-9]{1,3}(?:,[0-9]{1,3})*)$", re.ASCII)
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

_CREDENTIAL_KEY_ALT = (
    "TOKEN|SECRETS?|PASSWORD|PASSWD|API[_-]KEY|ACCESS[_-]KEY|"
    "PRIVATE[_-]KEY|CREDENTIALS?|AUTH|COOKIES?"
)

PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{20,}")),
    ("secret key token", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{4,}")),
    ("GitHub token", re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9_]{4,}|github_pat_[A-Za-z0-9_]{4,})")),
    ("AWS access key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA[0-9A-Z]{4,}|ASIA[0-9A-Z]{16})")),
    ("API key or Slack token", re.compile(r"(?<![A-Za-z0-9_])(?:AIza[0-9A-Za-z_-]{10,}|xox[baprs]-[A-Za-z0-9-]{6,})")),
    ("Bearer credential", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)),
    ("private key header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "credential assignment",
        re.compile(
            r"(?:^|[\s,;\"'])(?:(?:-{1,2})?(?:[A-Z0-9_-]*[_-])?(?:" + _CREDENTIAL_KEY_ALT
            + r")(?:[_-][A-Z0-9_-]*)?\s*=\s*\S+|-?(?:-[A-Z0-9_-]*[_-])?(?:" + _CREDENTIAL_KEY_ALT
            + r")(?:[_-](?:KEY|ID|VALUE|TOKEN|SECRET|HEADER|FILE))?\s+\S+)",
            re.IGNORECASE | re.ASCII,
        ),
    ),
    ("URL credentials", re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")),
    ("Linux home path", re.compile(r"(?<![A-Za-z0-9_])/(?:home|root|var/home)/")),
    ("macOS home path", re.compile(r"(?<![A-Za-z0-9_])/Users/")),
    ("Windows home path", re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.IGNORECASE)),
    ("email or user@host identifier", re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z][A-Za-z0-9.-]*")),
    ("local or internal hostname", re.compile(r"\b[A-Za-z0-9][A-Za-z0-9-]*\.(?:local|lan|internal|home\.arpa|corp|compute\.internal)\b", re.IGNORECASE)),
    ("cloud or OS default hostname", re.compile(r"(?<![A-Za-z0-9_-])(?:(?:ip|ec2)(?:-\d{1,3}){4}|(?:DESKTOP|LAPTOP)-[A-Z0-9]{6,}|WIN-[A-Z0-9]{8,})\b", re.ASCII)),
    ("private IPv4 address", re.compile(r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2})(?![0-9.])", re.ASCII)),
    ("host or user environment assignment", re.compile(r"(?:^|[\s,;\"'])(?:USER|USERNAME|LOGNAME|HOSTNAME|COMPUTERNAME|HOME|USERPROFILE|HOMEPATH)\s*=\s*\S+")),
)


def _valid_iso_utc(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    match = ISO_UTC_RE.fullmatch(value)
    if match is None:
        return False
    base, frac = match.group(1), match.group(2)
    normalized = f"{base}.{(frac + '000000')[:6]}+00:00" if frac is not None else f"{base}+00:00"
    try:
        dt = datetime.datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return dt.utcoffset() == datetime.timedelta(0)


def schema_description() -> dict[str, Any]:
    """Return a JSON-serializable view of the declarative benchmark record rules."""
    fields_out: list[dict[str, Any]] = []
    for group, field, kind, param, nullable_when in FIELD_RULES:
        entry: dict[str, Any] = {
            "group": group,
            "field": field,
            "kind": kind,
            "nullable_when": nullable_when,
        }
        if isinstance(param, frozenset):
            entry["values"] = sorted(param)
        elif isinstance(param, tuple):
            entry["range"] = list(param)
        elif param is not None:
            entry["param"] = param
        fields_out.append(entry)

    return {
        "schema_version": SCHEMA_VERSION,
        "max_run_count": MAX_RUN_COUNT,
        "non_empty_string_pattern": NON_EMPTY_STR_RE.pattern,
        "required_groups": list(REQUIRED_GROUPS),
        "group_fields": {g: list(fs) for g, fs in GROUP_FIELDS.items()},
        "workload_sets": {
            "all": sorted(WORKLOAD_IDS),
            "training": sorted(TRAINING_WORKLOADS),
            "model": sorted(MODEL_WORKLOADS),
            "data": sorted(DATA_WORKLOADS),
            "precision": sorted(PRECISION_WORKLOADS),
        },
        "fields": fields_out,
        "cross_field_rules": [
            "identity.record_id must be unique across all records",
            "job.lora_targets must be non-empty if and only if job.lora_rank > 0",
            "result.startup_seconds must be <= result.total_seconds when both are present",
            "result.peak_mib_method must be a non-empty string whenever result.peak_mib is present",
            "result.error_message must be null when result.status is 'ok'",
            "result.error_message must be a non-empty string when result.status is 'failed' or 'oom'",
            "proof.run_index must be <= proof.run_count",
            "proof.series_id runs must match run_count, configuration fingerprint, and unique run_index",
        ],
        "allowed_exact_env_vars": sorted(ALLOWED_EXACT_ENV_VARS),
        "allowed_prefix_env_pattern": ALLOWED_PREFIX_ENV_RE.pattern,
    }


def config_fingerprint(rec: dict[str, Any], *, include_peak_method: bool = True) -> tuple[str, str]:
    """Return `(sha256_hex, canonical_json)` for all controlled benchmark fields."""
    ident, mach, path, state, job, res = (rec[g] for g in ("identity", "machine", "path", "state", "job", "result"))
    canonical_obj: dict[str, Any] = {
        "workload_id": ident["workload_id"], "tool": ident["tool"], "tool_version": ident["tool_version"],
        "gpu_name": mach["gpu_name"], "gpu_memory_mib": float(mach["gpu_memory_mib"]),
        "driver_version": mach["driver_version"], "os_kernel": mach["os_kernel"],
        "cpu": mach["cpu"], "ram_mib": float(mach["ram_mib"]),
        "backend": path["backend"], "adapter_type": path["adapter_type"], "coop_matrix": bool(path["coop_matrix"]),
        "env_switches": sorted([k, v] for k, v in path["env_switches"].items()),
        "power_source": state["power_source"], "power_mode": state["power_mode"], "other_gpu_load": state["other_gpu_load"],
        "model_id": job["model_id"], "model_revision": job["model_revision"],
        "data_id": job["data_id"], "data_revision": job["data_revision"],
        "seed": job["seed"], "seq_len": job["seq_len"], "batch_size": job["batch_size"],
        "grad_accum": job["grad_accum"], "steps": job["steps"], "lora_rank": job["lora_rank"] or 0,
        "lora_targets": sorted(job["lora_targets"]), "base_precision": job["base_precision"],
        "steady_unit": res["steady_unit"],
    }
    if include_peak_method:
        canonical_obj["peak_mib_method"] = res["peak_mib_method"]
    canonical_json = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(), canonical_json


def _validate_env_switch(key: str, value: str) -> str | None:
    if not is_non_empty_str(key):
        return "disallowed or empty variable name"
    exact_re = ALLOWED_EXACT_ENV_VARS.get(key)
    if exact_re is not None:
        return None if exact_re.fullmatch(value) else "value does not match allowed domain"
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
            _check_privacy(item, f"{location}[{idx}]", errors, extra_forbidden, depth=depth + 1)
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


def _check_group_keys(group: Any, group_name: str, prefix: str, errors: list[str]) -> bool:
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


def _validate_field_value(
    prefix: str,
    group: str,
    field: str,
    kind: str,
    param: Any,
    nullable_when: str,
    val: Any,
    *,
    is_training: bool,
    is_ok: bool,
    is_failed: bool,
    workload_id: str | None,
    allow_null: bool,
    errors: list[str],
) -> None:
    if group == "result" and field == "error_message":
        if is_ok or is_failed:
            return
        if val is not None and not is_non_empty_str(val):
            errors.append(f"{prefix}: result.error_message must be null or a non-empty string")
        return

    if val is None:
        if allow_null:
            return
        if group == "result" and field == "held_out_loss":
            errors.append(
                f"{prefix}: result.held_out_loss is required for training workload {workload_id}"
            )
            return
    if kind == "record_id":
        if not isinstance(val, str) or not RECORD_ID_RE.fullmatch(val):
            errors.append(f"{prefix}: identity.record_id must match {RECORD_ID_RE.pattern}")
    elif kind == "iso_utc":
        if not _valid_iso_utc(val):
            errors.append(
                f"{prefix}: {group}.{field} must be an ISO-8601 UTC timestamp "
                "(for example 2026-12-26T09:00:00Z)"
            )
    elif kind == "enum":
        if not isinstance(val, str) or val not in param:
            errors.append(f"{prefix}: {group}.{field} must be one of {sorted(param)}")
    elif kind == "str":
        if not is_non_empty_str(val):
            errors.append(f"{prefix}: {group}.{field} must be a non-empty string")
    elif kind == "bool":
        if not isinstance(val, bool):
            errors.append(f"{prefix}: {group}.{field} must be a boolean")
    elif kind == "str_list":
        if not isinstance(val, list) or not all(is_non_empty_str(t) for t in val):
            errors.append(f"{prefix}: {group}.{field} must be a list of non-empty strings")
    elif kind == "env_map":
        if not isinstance(val, dict):
            errors.append(f"{prefix}: {group}.{field} must be an object")
            return
        for entry_idx, (k, v) in enumerate(val.items()):
            if not isinstance(k, str):
                errors.append(f"{prefix}.path.env_switches[entry {entry_idx}]: variable name must be a string")
            elif not isinstance(v, str):
                errors.append(f"{prefix}.path.env_switches[entry {entry_idx}]: value must be a string")
            else:
                reason = _validate_env_switch(k, v)
                if reason is not None:
                    errors.append(f"{prefix}.path.env_switches[entry {entry_idx}]: {reason}")
    elif kind == "int_min":
        if not is_int(val) or val < param:
            tail = " or null" if nullable_when == "always" else ""
            errors.append(f"{prefix}: {group}.{field} must be an integer >= {param}{tail}")
    elif kind == "steps_min":
        min_steps = 1 if is_training else 0
        if not is_int(val) or val < min_steps:
            errors.append(f"{prefix}: {group}.{field} must be an integer >= {min_steps}")
    elif kind == "int_range":
        lo, hi = param
        if not is_int(val) or val < lo or val > hi:
            errors.append(f"{prefix}: {group}.{field} must be an integer between {lo} and {hi}")
    elif kind == "num_ge":
        if not is_finite_number(val) or val < param:
            tail = " or null" if nullable_when == "not_ok_training" else ""
            errors.append(f"{prefix}: {group}.{field} must be a finite number >= {param}{tail}")
    elif kind == "num_gt":
        if not is_finite_number(val) or val <= param:
            errors.append(f"{prefix}: {group}.{field} must be a finite number > {param}")
    elif kind == "total_seconds":
        bad = (not is_finite_number(val)) or (is_ok and val <= 0) or val < 0
        if bad:
            bound = "> 0" if is_ok else ">= 0"
            errors.append(f"{prefix}: {group}.{field} must be a finite number {bound}")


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

    valid_groups: dict[str, dict[str, Any]] = {}
    for g in REQUIRED_GROUPS:
        if g in record and _check_group_keys(record[g], g, prefix, errors):
            valid_groups[g] = record[g]

    ident = valid_groups.get("identity")
    raw_wid = ident["workload_id"] if ident is not None else None
    workload_id = raw_wid if isinstance(raw_wid, str) and raw_wid in WORKLOAD_IDS else None

    res = valid_groups.get("result")
    raw_status = res["status"] if res is not None else None
    valid_status = isinstance(raw_status, str) and raw_status in STATUSES
    is_ok = valid_status and raw_status == "ok"
    is_failed = valid_status and raw_status in {"failed", "oom"}
    is_training = workload_id in TRAINING_WORKLOADS

    null_allowed = {
        "never": False,
        "always": True,
        "not_model": workload_id not in MODEL_WORKLOADS,
        "not_data": workload_id not in DATA_WORKLOADS,
        "not_training": not is_training,
        "not_precision": workload_id not in PRECISION_WORKLOADS,
        "not_ok": not is_ok,
        "not_ok_training": not (is_ok and is_training),
    }

    for group, field, kind, param, nullable_when in FIELD_RULES:
        if group not in valid_groups:
            continue
        _validate_field_value(
            prefix,
            group,
            field,
            kind,
            param,
            nullable_when,
            valid_groups[group][field],
            is_training=is_training,
            is_ok=is_ok,
            is_failed=is_failed,
            workload_id=workload_id,
            allow_null=null_allowed[nullable_when],
            errors=errors,
        )

    # Cross-field checks.
    if ident is not None:
        rid = ident["record_id"]
        if isinstance(rid, str) and RECORD_ID_RE.fullmatch(rid):
            if rid in seen_ids:
                errors.append(
                    f"{prefix}: duplicate identity.record_id (first seen at record[{seen_ids[rid]}])"
                )
            else:
                seen_ids[rid] = index

    job = valid_groups.get("job")
    if job is not None:
        lora_rank, targets = job["lora_rank"], job["lora_targets"]
        valid_rank = lora_rank is None or (is_int(lora_rank) and lora_rank >= 0)
        valid_targets = isinstance(targets, list) and all(is_non_empty_str(t) for t in targets)
        if valid_rank and valid_targets:
            if (is_int(lora_rank) and lora_rank > 0) != bool(targets):
                errors.append(
                    f"{prefix}: job.lora_targets must be non-empty if and only if job.lora_rank > 0"
                )

    if res is not None:
        startup, total = res["startup_seconds"], res["total_seconds"]
        if is_finite_number(startup) and is_finite_number(total) and startup > total:
            errors.append(f"{prefix}: result.startup_seconds must be <= result.total_seconds")
        if not is_ok and res["peak_mib"] is not None and res["peak_mib_method"] is None:
            errors.append(f"{prefix}: result.peak_mib_method must be a non-empty string")
        err_msg = res["error_message"]
        if is_ok and err_msg is not None:
            errors.append(f"{prefix}: result.error_message must be null when status is 'ok'")
        elif is_failed and not is_non_empty_str(err_msg):
            errors.append(
                f"{prefix}: result.error_message must be a non-empty string when status is {raw_status!r}"
            )

    series_entry: tuple[str, int, int] | None = None
    proof = valid_groups.get("proof")
    if proof is not None:
        run_index, run_count = proof["run_index"], proof["run_count"]
        if is_int(run_index) and is_int(run_count) and run_index > run_count:
            errors.append(
                f"{prefix}: proof.run_index ({run_index}) must be <= proof.run_count ({run_count})"
            )
        if (
            is_non_empty_str(proof["series_id"])
            and is_int(run_index)
            and 1 <= run_index <= MAX_RUN_COUNT
            and is_int(run_count)
            and 1 <= run_count <= MAX_RUN_COUNT
            and run_index <= run_count
        ):
            series_entry = (proof["series_id"], run_index, run_count)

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
        if not is_int(sv) or sv != SCHEMA_VERSION:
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
                    series_fp = (
                        config_fingerprint(rec, include_peak_method=False)
                        if not rec_errors
                        else None
                    )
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


def load_results_file(path: Path) -> Any:
    """Parse a JSON file strictly, rejecting duplicate members and NaN/Infinity."""
    return _common.load_json_file(path)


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
    parser = argparse.ArgumentParser(description="Validate benchmark results JSON files against declarative rules.")
    parser.add_argument("files", nargs="*", default=[str(default_path)], help="results JSON file(s) to check")
    parser.add_argument("--forbid", action="append", default=[], metavar="TEXT", help="literal identifier to reject")
    parser.add_argument("--allow-partial-series", action="store_true", help="allow incomplete proof.series_id coverage")
    parser.add_argument("--print-schema", action="store_true", help="print declarative schema rules as JSON and exit")
    parser.add_argument("--quiet", action="store_true", help="suppress ok status output on stdout")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.print_schema:
        print(json.dumps(schema_description(), indent=2, ensure_ascii=True, allow_nan=False))
        return 0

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
