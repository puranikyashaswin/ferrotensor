#!/usr/bin/env python3
"""Prepare deterministic S1, S2, and S4 SFT splits in Ferrotensor JSONL format.

Reads either a local JSON/JSONL file (Alpaca `{instruction, input, output}` or
Ferrotensor `{prompt, response, system}` rows) or downloads the pinned Hugging
Face dataset file (`yahma/alpaca-cleaned` at revision `12567cab`), then writes
deterministic seed-0 splits:

  S1  1,600 train + 256 held-out (seq_len 512)
  S2  2,000 train +  64 held-out (max 500 chars, seq_len 256)
  S4  1,600 train + 256 held-out (seq_len 1024)

Each split is written in place as UTF-8 JSONL with keys `prompt`, `response`,
and `system` (null when absent), followed by `manifest.json` recording SHA-256
digests, byte sizes, row counts, source provenance, and isolation policy.
Generating a subset of workloads preserves other workloads and files already in
`--out`.

Works offline with Python 3 standard library only when `--input` is provided:

    python3 -I benchmarks/workloads/prepare_s1_s4.py \\
        --input data/alpaca_data_cleaned.json --out data/workloads
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

_BENCH_DIR = str(Path(__file__).resolve().parents[1])
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import _common
from _common import atomic_write_text, is_int, is_non_empty_str, is_sha256, sha256_file

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_HF_DATASET = "yahma/alpaca-cleaned"
DEFAULT_HF_FILE = "alpaca_data_cleaned.json"
DEFAULT_HF_REVISION = "12567cab"
DEFAULT_CACHE_DIR = "data/alpaca-cleaned"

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

load_raw_rows = _common.load_json_rows


def example_key(row: dict[str, Any]) -> tuple[str | None, str, str]:
    """Canonical content identity used for train/held-out disjointness checks."""
    return (row.get("system"), row["prompt"], row["response"])


def check_split_disjointness(
    train_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    label: str = "split",
) -> None:
    """Reject any canonical `(system, prompt, response)` overlap between splits."""
    overlap = {example_key(r) for r in train_rows} & {example_key(r) for r in heldout_rows}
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
    if not is_int(train_count) or train_count < 1:
        raise ValueError(f"train_count must be an integer >= 1, got {train_count!r}")
    if not is_int(heldout_count) or heldout_count < 1:
        raise ValueError(f"heldout_count must be an integer >= 1, got {heldout_count!r}")
    if not is_int(seed) or seed < 0:
        raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
    if max_chars is not None and (not is_int(max_chars) or max_chars < 1):
        raise ValueError(f"max_chars must be an integer >= 1 or None, got {max_chars!r}")
    if seq_len is not None and (not is_int(seq_len) or seq_len < 2):
        raise ValueError(f"seq_len must be an integer >= 2, got {seq_len!r}")


def normalize_row(row: dict[str, Any], row_index: int | None = None) -> dict[str, Any] | None:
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
        instruction, output = row["instruction"], row["output"]
        if not isinstance(instruction, str) or not isinstance(output, str):
            return None
        prompt = instruction.strip()
        if isinstance(inp, str) and inp.strip():
            prompt = f"{prompt}\n\n{inp.strip()}"
        response = output.strip()
    elif "prompt" in row and "response" in row:
        raw_prompt, raw_response = row["prompt"], row["response"]
        if not isinstance(raw_prompt, str) or not isinstance(raw_response, str):
            return None
        prompt, response = raw_prompt.strip(), raw_response.strip()
    else:
        raise ValueError(
            f"{prefix}row must have either {{instruction, output}} or {{prompt, response}} fields"
        )

    if not prompt or not response:
        return None
    system = raw_system.strip() if isinstance(raw_system, str) and raw_system.strip() else None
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
    """Deterministically filter, shuffle, and slice `(train, heldout)` rows."""
    _validate_split_params(train_count, heldout_count, seed, max_chars)
    if max_chars is not None:
        pool = [r for r in rows if len(r["prompt"]) + len(r["response"]) <= max_chars]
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        json.dumps(
            {"prompt": r["prompt"], "response": r["response"], "system": r["system"]},
            ensure_ascii=False,
            allow_nan=False,
        )
        for r in rows
    ]
    atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def resolve_input_file(input_arg: str | None) -> tuple[Path, str, str | None]:
    """Return `(local_path, dataset_id, dataset_revision)` for local or pinned Hub input."""
    if input_arg:
        path = Path(input_arg)
        if not path.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
        return path, path.name, None

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required when --input is omitted; pass --input FILE for offline use"
        ) from exc

    cache_dir = Path(DEFAULT_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=DEFAULT_HF_DATASET,
        filename=DEFAULT_HF_FILE,
        repo_type="dataset",
        revision=DEFAULT_HF_REVISION,
        local_dir=str(cache_dir),
    )
    return Path(downloaded), DEFAULT_HF_DATASET, DEFAULT_HF_REVISION


def _carry_over_workloads(
    out_dir: Path,
    specs: dict[str, dict[str, Any]],
    seed: int,
    input_sha256: str,
) -> dict[str, Any]:
    """Preserve untouched workload entries from an existing compatible manifest, or refuse silent drops."""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    is_subset = set(specs) < set(DEFAULT_SPECS)
    try:
        existing = _common.load_json_file(manifest_path)
    except (OSError, ValueError) as exc:
        if is_subset:
            raise ValueError(
                f"cannot update subset {sorted(specs)} in {out_dir}: existing manifest.json is unreadable ({exc})"
            ) from exc
        return {}
    if not isinstance(existing, dict) or not isinstance(existing.get("workloads"), dict):
        if is_subset:
            raise ValueError(
                f"cannot update subset {sorted(specs)} in {out_dir}: existing manifest.json has invalid structure"
            )
        return {}

    prev_workloads = existing["workloads"]
    untouched = sorted(wid for wid in prev_workloads if wid not in specs)
    if not untouched:
        return {}

    prev_seed = existing.get("seed")
    if prev_seed != seed:
        raise ValueError(
            f"cannot update subset {sorted(specs)} with seed {seed}: existing manifest in {out_dir} "
            f"tracks {untouched} built with seed {prev_seed}; pass --seed {prev_seed}, regenerate all "
            f"tracked workloads, or write to a separate --out directory"
        )
    src = existing.get("source")
    if not isinstance(src, dict) or src.get("input_sha256") != input_sha256:
        raise ValueError(
            f"cannot update subset {sorted(specs)} with a different input file: existing manifest in "
            f"{out_dir} tracks {untouched} built from another input; reuse the original --input, "
            f"regenerate all tracked workloads, or write to a separate --out directory"
        )

    kept: dict[str, Any] = {}
    for wid in untouched:
        entry = prev_workloads[wid]
        tr = entry.get("train") if isinstance(entry, dict) else None
        ho = entry.get("heldout") if isinstance(entry, dict) else None
        if not (
            wid in DEFAULT_SPECS
            and isinstance(tr, dict)
            and isinstance(ho, dict)
            and is_non_empty_str(tr.get("path"))
            and is_non_empty_str(ho.get("path"))
            and (out_dir / tr["path"]).is_file()
            and (out_dir / ho["path"]).is_file()
        ):
            raise ValueError(
                f"cannot preserve untouched workload {wid!r} from {manifest_path}: entry or split files are missing"
            )
        kept[wid] = entry
    return kept


def prepare_workloads(
    input_path: Path,
    out_dir: Path,
    specs: dict[str, dict[str, Any]] | None = None,
    seed: int = 0,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Generate requested splits in place and write `manifest.json` last."""
    active_specs = DEFAULT_SPECS if specs is None else specs
    if not active_specs:
        raise ValueError("specs must contain at least one workload")
    for wid, spec in sorted(active_specs.items()):
        if wid not in DEFAULT_SPECS:
            raise ValueError(f"unsupported workload {wid!r}; expected one of {sorted(DEFAULT_SPECS)}")
        _validate_split_params(
            spec["train"],
            spec["heldout"],
            seed,
            spec["max_chars"],
            seq_len=spec["seq_len"],
        )

    out_resolved, in_resolved = out_dir.resolve(), input_path.resolve()
    if out_resolved == in_resolved or out_resolved in in_resolved.parents:
        raise ValueError(f"output directory {out_dir} must not contain input file {input_path}")

    raw_rows = load_raw_rows(input_path)
    usable_rows = normalize_rows(raw_rows)
    input_sha256 = sha256_file(input_path)

    # Build and validate all splits in memory before writing any file.
    built_splits: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for wid in sorted(active_specs):
        spec = active_specs[wid]
        train_rows, heldout_rows = build_split(
            usable_rows,
            train_count=spec["train"],
            heldout_count=spec["heldout"],
            seed=seed,
            max_chars=spec["max_chars"],
        )
        check_split_disjointness(train_rows, heldout_rows, label=wid)
        built_splits[wid] = (train_rows, heldout_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    workloads_manifest = _carry_over_workloads(out_dir, active_specs, seed, input_sha256)

    for wid in sorted(active_specs):
        spec = active_specs[wid]
        train_rows, heldout_rows = built_splits[wid]
        subdir = wid.lower()
        train_rel, heldout_rel = f"{subdir}/train.jsonl", f"{subdir}/heldout.jsonl"
        train_path, heldout_path = out_dir / train_rel, out_dir / heldout_rel
        write_jsonl(train_path, train_rows)
        write_jsonl(heldout_path, heldout_rows)
        workloads_manifest[wid] = {
            "max_chars": spec["max_chars"],
            "seq_len": spec["seq_len"],
            "train": {"path": train_rel, "rows": len(train_rows), "sha256": sha256_file(train_path), "bytes": train_path.stat().st_size},
            "heldout": {"path": heldout_rel, "rows": len(heldout_rows), "sha256": sha256_file(heldout_path), "bytes": heldout_path.stat().st_size},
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
        },
        "workloads": {wid: workloads_manifest[wid] for wid in sorted(workloads_manifest)},
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_text(
        manifest_path,
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )

    errors = verify_manifest(manifest_path, expected_workloads=set(manifest["workloads"]))
    if errors:
        raise ValueError("manifest failed self-verification: " + "; ".join(errors))
    return manifest


def _resolve_split_path(root: Path, wid: str, rel: Any, label: str) -> tuple[Path | None, str | None]:
    if not is_non_empty_str(rel) or "\\" in rel or rel.startswith("/"):
        return None, f"{label}: path must be a relative POSIX path under {wid.lower()}/"
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts or len(rel_path.parts) < 2 or rel_path.parts[0] != wid.lower():
        return None, f"{label}: path must not escape {wid.lower()}/"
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
    """Re-hash split files, validate SFT row format and bounds, and check split disjointness."""
    if not manifest_path.is_file():
        return [f"manifest not found: {manifest_path}"]
    if expected_digest is not None:
        norm = expected_digest.strip().lower()
        if not is_sha256(norm):
            return ["expected manifest digest must be a 64-character hex SHA-256"]
        actual = sha256_file(manifest_path)
        if actual != norm:
            return [f"manifest sha256 mismatch (expected {norm}, got {actual})"]
    try:
        manifest = _common.load_json_file(manifest_path)
    except (OSError, ValueError) as exc:
        return [f"invalid manifest JSON: {exc}"]
    if not isinstance(manifest, dict):
        return ["manifest must be a JSON object"]

    errors: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION or not is_int(manifest.get("schema_version")):
        errors.append(f"manifest.schema_version must be integer {MANIFEST_SCHEMA_VERSION}")
    if not is_int(manifest.get("seed")) or manifest["seed"] < 0:
        errors.append("manifest.seed must be an integer >= 0")

    workloads = manifest.get("workloads")
    if not isinstance(workloads, dict) or not workloads:
        errors.append("manifest.workloads must be a non-empty JSON object")
        return errors
    if expected_workloads is not None and set(workloads) != expected_workloads:
        errors.append(
            f"manifest.workloads mismatch: expected {sorted(expected_workloads)}, got {sorted(workloads)}"
        )

    root = manifest_path.parent
    seen_paths: dict[Path, str] = {}
    expected_row_keys = {"prompt", "response", "system"}

    for wid, entry in sorted(workloads.items()):
        if wid not in DEFAULT_SPECS or not isinstance(entry, dict):
            errors.append(f"manifest.workloads: invalid workload entry {wid!r}")
            continue
        max_chars = entry.get("max_chars")
        if max_chars is not None and (not is_int(max_chars) or max_chars < 1):
            errors.append(f"{wid}.max_chars must be null or an integer >= 1")
            max_chars = None

        split_paths: dict[str, Path] = {}
        split_rows: dict[str, list[dict[str, Any]]] = {}
        for split_name in ("train", "heldout"):
            label = f"{wid}.{split_name}"
            info = entry.get(split_name)
            if not isinstance(info, dict):
                errors.append(f"{label}: split entry must be a JSON object")
                continue
            target, path_err = _resolve_split_path(root, wid, info.get("path"), label)
            if path_err is not None or target is None:
                errors.append(path_err or f"{label}: invalid path")
                continue
            if target in seen_paths:
                errors.append(f"{label}: path resolves to the same file as {seen_paths[target]}")
            else:
                seen_paths[target] = label
            split_paths[split_name] = target
            if not target.is_file():
                errors.append(f"{label}: missing file {info.get('path')}")
                continue

            try:
                actual_bytes = target.stat().st_size
                actual_sha = sha256_file(target)
                rows = load_raw_rows(target)
            except (OSError, ValueError) as exc:
                errors.append(f"{label}: {exc}")
                continue
            if actual_bytes != info.get("bytes"):
                errors.append(f"{label}: byte size mismatch (expected {info.get('bytes')}, got {actual_bytes})")
            if actual_sha != info.get("sha256"):
                errors.append(f"{label}: sha256 mismatch (expected {info.get('sha256')}, got {actual_sha})")
            if len(rows) != info.get("rows"):
                errors.append(f"{label}: row count mismatch (expected {info.get('rows')}, got {len(rows)})")

            row_bad = False
            for idx, row in enumerate(rows):
                if set(row.keys()) != expected_row_keys or not is_non_empty_str(row["prompt"]) or not is_non_empty_str(row["response"]):
                    errors.append(f"{label}: row {idx} has invalid SFT fields")
                    row_bad = True
                    continue
                if row["system"] is not None and not is_non_empty_str(row["system"]):
                    errors.append(f"{label}: row {idx} field 'system' must be null or a non-empty string")
                    row_bad = True
                if max_chars is not None and len(row["prompt"]) + len(row["response"]) > max_chars:
                    errors.append(f"{label}: row {idx} exceeds max_chars={max_chars}")
                    row_bad = True
            if not row_bad:
                split_rows[split_name] = rows

        if "train" in split_paths and "heldout" in split_paths and split_paths["train"] == split_paths["heldout"]:
            errors.append(f"{wid}: train and heldout paths must be distinct")
        elif "train" in split_rows and "heldout" in split_rows:
            try:
                check_split_disjointness(split_rows["train"], split_rows["heldout"], label=wid)
            except ValueError as exc:
                errors.append(str(exc))

    return errors


def _parse_workload_list(raw: str, flag_name: str) -> list[str]:
    requested = [w.strip().upper() for w in raw.split(",") if w.strip()]
    if not requested or any(w not in DEFAULT_SPECS for w in requested):
        raise ValueError(f"{flag_name} must choose from {sorted(DEFAULT_SPECS)}, got {raw!r}")
    return requested


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic seed-0 S1, S2, and S4 SFT splits and manifest.json."
    )
    parser.add_argument("--input", help="local JSON array or JSONL file; runs offline")
    parser.add_argument("--out", help="output directory for s1/, s2/, s4/, and manifest.json")
    parser.add_argument("--verify", help="verify an existing manifest.json")
    parser.add_argument("--expected-workloads", help="comma-separated workload set required when verifying")
    parser.add_argument("--expected-sha256", help="trusted SHA-256 hex digest of manifest.json when verifying")
    parser.add_argument("--seed", type=int, default=0, help="deterministic shuffle seed (default: 0)")
    parser.add_argument("--workloads", default="S1,S2,S4", help="comma-separated subset of S1,S2,S4")
    parser.add_argument("--json", action="store_true", help="print the generated manifest JSON to stdout")
    return parser.parse_args(argv)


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
    if args.seed < 0:
        print(f"ERROR: seed must be an integer >= 0, got {args.seed!r}", file=sys.stderr)
        return 2

    try:
        requested = _parse_workload_list(args.workloads, "--workloads")
        specs = {wid: dict(DEFAULT_SPECS[wid]) for wid in requested}
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        input_path, dataset_id, dataset_revision = resolve_input_file(args.input)
        manifest = prepare_workloads(
            input_path=input_path,
            out_dir=Path(args.out),
            specs=specs,
            seed=args.seed,
            dataset_id=dataset_id,
            dataset_revision=dataset_revision,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(f"wrote {Path(args.out) / 'manifest.json'}")
        for wid, entry in sorted(manifest["workloads"].items()):
            tr, ho = entry["train"], entry["heldout"]
            print(
                f"  {wid}: train {tr['rows']} rows ({tr['sha256'][:12]}), "
                f"heldout {ho['rows']} rows ({ho['sha256'][:12]})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
