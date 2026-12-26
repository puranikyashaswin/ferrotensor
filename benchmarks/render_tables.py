#!/usr/bin/env python3
"""Render deterministic Markdown summary tables from benchmarks/results.json.

Groups successful runs by a canonical configuration fingerprint covering all
controlled hardware, path, environment, power, model, dataset, hyperparameter,
precision, tool, steady-unit, and peak-memory-method fields. Reports median
(computed with an overflow-safe midpoint) and min to max ranges alongside a
short configuration tag, dates, and record IDs. Failed and OOM runs are emitted
in a separate section so they never skew numeric medians.

Runs with Python 3 standard library only:

    python3 -I benchmarks/render_tables.py benchmarks/results.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

WORKLOAD_ORDER = ("S1", "S2", "S3", "S4", "kernel", "data", "eval")
_MD_ESCAPE_CHARS = ("|", "<", ">", "`", "*", "_", "[", "]", "~", "$")
_WWW_AUTOLINK_RE = re.compile(r"(?i)(?<![A-Za-z0-9])(www)\.")
_VALIDATOR_CACHE: Any = None


def _load_validator() -> Any:
    global _VALIDATOR_CACHE
    if _VALIDATOR_CACHE is not None:
        return _VALIDATOR_CACHE
    script_dir = Path(__file__).resolve().parent
    path = script_dir / "check_results.py"
    spec = importlib.util.spec_from_file_location("_ferrotensor_check_results", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load validator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _VALIDATOR_CACHE = module
    return module


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object member")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant {token!r} is not allowed")


def _escape_cell(text: str) -> str:
    """Escape Markdown table, HTML entity, math, strikethrough, and autolink syntax."""
    normalized = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").strip()
    normalized = normalized.replace("\\", "\\\\")
    normalized = normalized.replace("&", "&amp;")
    for ch in _MD_ESCAPE_CHARS:
        normalized = normalized.replace(ch, f"\\{ch}")
    normalized = normalized.replace("://", r":\//")
    normalized = _WWW_AUTOLINK_RE.sub(r"\1\\.", normalized)
    return normalized


def _display_opt(value: str | None) -> str:
    return value if value is not None else "n/a"


def _opt_str_key(value: str | None) -> tuple[int, str]:
    """Keep None distinct from literal strings (including 'n/a') when sorting."""
    return (0, "") if value is None else (1, value)


def _safe_median(values: list[float]) -> float:
    """Compute the median without summing two large finite floats first."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    a = ordered[mid - 1]
    b = ordered[mid]
    if (a < 0.0) != (b < 0.0):
        return a / 2.0 + b / 2.0
    return a + (b - a) / 2.0


def _format_num(value: float, precision: int) -> str:
    """Keep significant figures on small positive values instead of rounding to zero."""
    if 0.0 < value < 1.0:
        sig = max(precision, 3)
        return f"{value:#.{sig}g}"
    return f"{value:.{precision}f}"


def _format_range(values: list[float], precision: int, unit: str = "") -> str:
    if not values:
        return "n/a"
    med = _safe_median(values)
    lo = min(values)
    hi = max(values)
    suffix = f" {unit}" if unit else ""
    med_s = _format_num(med, precision)
    if len(values) == 1:
        return f"{med_s}{suffix}"
    return f"{med_s} ({_format_num(lo, precision)} to {_format_num(hi, precision)}){suffix}"


def _format_dates(dates: list[str]) -> str:
    days = sorted({d[:10] for d in dates})
    if len(days) == 1:
        return days[0]
    return f"{days[0]} to {days[-1]}"


def _workload_sort_key(workload_id: str) -> tuple[int, str]:
    try:
        return (WORKLOAD_ORDER.index(workload_id), workload_id)
    except ValueError:
        return (len(WORKLOAD_ORDER), workload_id)


def _tool_rank(tool: str) -> tuple[int, str]:
    lower = tool.lower()
    return (0 if lower == "ferrotensor" else 1, lower)


def _path_label(path_obj: dict[str, Any]) -> str:
    parts = [path_obj["backend"], path_obj["adapter_type"]]
    if path_obj["coop_matrix"]:
        parts.append("coop")
    return ", ".join(parts)


def config_fingerprint(rec: dict[str, Any]) -> tuple[str, str]:
    """Return `(sha256_hex, canonical_json)` for all controlled benchmark fields."""
    return _load_validator().config_fingerprint(rec, include_peak_method=True)


def render_markdown(
    document: dict[str, Any],
    workloads: set[str] | None = None,
    include_failed: bool = True,
) -> str:
    """Render deterministic Markdown tables from a validated results document."""
    records = list(document.get("records", []))
    if workloads is not None:
        records = [r for r in records if r["identity"]["workload_id"] in workloads]

    lines: list[str] = ["# Benchmark Summary", ""]
    if not records:
        lines.append("No benchmark records present.")
        return "\n".join(lines) + "\n"

    ok_records = [r for r in records if r["result"]["status"] == "ok"]
    bad_records = [r for r in records if r["result"]["status"] != "ok"]

    if not ok_records and not include_failed:
        lines.append("No successful benchmark records present.")
        return "\n".join(lines) + "\n"

    by_workload: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in ok_records:
        by_workload[rec["identity"]["workload_id"]].append(rec)

    for wid in sorted(by_workload, key=_workload_sort_key):
        lines.append(f"## Workload {_escape_cell(str(wid))}")
        lines.append("")
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in by_workload[wid]:
            fp_key = config_fingerprint(rec)
            groups[fp_key].append(rec)

        def group_sort_key(
            item: tuple[tuple[str, str], list[dict[str, Any]]],
        ) -> tuple[Any, ...]:
            (fp_hash, canonical_json), items = item
            rep = items[0]
            ident = rep["identity"]
            mach = rep["machine"]
            path = rep["path"]
            job = rep["job"]
            res = rep["result"]
            return (
                mach["gpu_name"],
                _opt_str_key(job["model_id"]),
                _opt_str_key(job["base_precision"]),
                _tool_rank(ident["tool"]),
                ident["tool"],
                ident["tool_version"],
                path["backend"],
                path["adapter_type"],
                bool(path["coop_matrix"]),
                res["steady_unit"],
                _opt_str_key(res["peak_mib_method"]),
                fp_hash,
                canonical_json,
            )

        lines.append(
            "| Tool | Version | Config | Machine | Path | Model | Precision | Runs | "
            "Steady rate (median, min to max) | Peak MiB (median, min to max) | "
            "Peak method | Held-out loss (median, min to max) | Date | Record IDs |"
        )
        lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---|---:|---|---|")

        for (fp_hash, _canonical_json), items in sorted(groups.items(), key=group_sort_key):
            rep = items[0]
            ident = rep["identity"]
            mach = rep["machine"]
            job = rep["job"]
            res = rep["result"]
            unit = res["steady_unit"]

            rates = [float(r["result"]["steady_rate"]) for r in items]
            peaks = [float(r["result"]["peak_mib"]) for r in items]
            losses = [
                float(r["result"]["held_out_loss"])
                for r in items
                if r["result"]["held_out_loss"] is not None
            ]
            dates = [r["identity"]["date"] for r in items]
            record_ids = sorted(r["identity"]["record_id"] for r in items)

            rate_precision = 1 if unit == "tok/s" else 3
            loss_display = _format_range(losses, 4)
            if 0 < len(losses) < len(items):
                loss_display += f" (n={len(losses)})"

            row = [
                _escape_cell(ident["tool"]),
                _escape_cell(ident["tool_version"]),
                fp_hash[:8],
                _escape_cell(mach["gpu_name"]),
                _escape_cell(_path_label(rep["path"])),
                _escape_cell(_display_opt(job["model_id"])),
                _escape_cell(_display_opt(job["base_precision"])),
                str(len(items)),
                _format_range(rates, rate_precision, _escape_cell(str(unit))),
                _format_range(peaks, 1),
                _escape_cell(_display_opt(res["peak_mib_method"])),
                loss_display,
                _escape_cell(_format_dates(dates)),
                _escape_cell(", ".join(record_ids)),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    if include_failed and bad_records:
        lines.append("## Failed and OOM Runs")
        lines.append("")
        lines.append(
            "| Workload | Tool | Version | Machine | Model | Precision | Status | Error | Date | Record ID |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")

        def bad_sort_key(rec: dict[str, Any]) -> tuple[Any, ...]:
            ident = rec["identity"]
            return (
                _workload_sort_key(ident["workload_id"]),
                rec["machine"]["gpu_name"],
                _tool_rank(ident["tool"]),
                ident["tool"],
                ident["tool_version"],
                ident["record_id"],
            )

        for rec in sorted(bad_records, key=bad_sort_key):
            ident = rec["identity"]
            mach = rec["machine"]
            job = rec["job"]
            res = rec["result"]
            row = [
                _escape_cell(ident["workload_id"]),
                _escape_cell(ident["tool"]),
                _escape_cell(ident["tool_version"]),
                _escape_cell(mach["gpu_name"]),
                _escape_cell(_display_opt(job["model_id"])),
                _escape_cell(_display_opt(job["base_precision"])),
                _escape_cell(res["status"]),
                _escape_cell(res["error_message"] if res["error_message"] is not None else ""),
                _escape_cell(str(ident["date"])[:10]),
                _escape_cell(ident["record_id"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_path = Path(__file__).resolve().parent / "results.json"
    parser = argparse.ArgumentParser(
        description="Render deterministic Markdown tables from a benchmark results JSON file."
    )
    parser.add_argument(
        "results",
        nargs="?",
        default=str(default_path),
        help="path to results JSON file (default: benchmarks/results.json)",
    )
    parser.add_argument(
        "--output",
        help="write Markdown output to this file instead of stdout",
    )
    parser.add_argument(
        "--workload",
        action="append",
        dest="workloads",
        help="restrict output to the given workload_id (repeatable)",
    )
    parser.add_argument(
        "--omit-failed",
        action="store_true",
        help="omit the Failed and OOM Runs section",
    )
    parser.add_argument(
        "--allow-partial-series",
        action="store_true",
        help="allow incomplete proof.series_id run coverage when validating",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="skip schema validation before rendering",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = Path(args.results)
    if not args.no_validate:
        validator = _load_validator()
        try:
            doc = validator.load_results_file(path)
        except OSError as exc:
            print(f"ERROR: {path}: cannot read file: {exc}", file=sys.stderr)
            return 1
        except (ValueError, RecursionError) as exc:
            print(f"ERROR: {path}: invalid JSON: {exc}", file=sys.stderr)
            return 1
        errors = validator.validate_document(
            doc,
            require_complete_series=not args.allow_partial_series,
        )
        if errors:
            for err in errors:
                print(f"ERROR: {path}: {err}", file=sys.stderr)
            return 1
    else:
        try:
            doc = json.loads(
                path.read_text(encoding="utf-8"),
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_object,
            )
        except (OSError, ValueError, RecursionError) as exc:
            print(f"ERROR: {path}: {exc}", file=sys.stderr)
            return 1

    workload_filter = set(args.workloads) if args.workloads else None
    try:
        markdown = render_markdown(
            doc,
            workloads=workload_filter,
            include_failed=not args.omit_failed,
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        print(f"ERROR: {path}: malformed document: {exc}", file=sys.stderr)
        return 1
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
