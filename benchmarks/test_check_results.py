#!/usr/bin/env python3
"""Unit tests for check_results.py, rivals pins, and render_tables.py."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from typing import Any
from unittest import mock

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import _common


def _load_module(name: str, filename: str) -> Any:
    path = BENCH_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_results = _load_module("ferrotensor_check_results", "check_results.py")
render_tables = _load_module("ferrotensor_render_tables", "render_tables.py")


def make_valid_record(
    *,
    record_id: str = "s1-ft-a10g-r1",
    workload_id: str = "S1",
    tool: str = "ferrotensor",
    tool_version: str = "0.7.6",
    date: str = "2026-12-26T09:00:00Z",
    steady_rate: float | None = 0.412,
    steady_unit: str = "s/step",
    peak_mib: float | None = 3420.5,
    held_out_loss: float | None = 1.4125,
    status: str = "ok",
    error_message: str | None = None,
    series_id: str | None = None,
    run_index: int = 1,
    run_count: int = 1,
) -> dict[str, Any]:
    return {
        "identity": {
            "record_id": record_id,
            "date": date,
            "workload_id": workload_id,
            "tool": tool,
            "tool_version": tool_version,
        },
        "machine": {
            "gpu_name": "NVIDIA A10G",
            "gpu_memory_mib": 24576,
            "driver_version": "570.124.06",
            "os_kernel": "Linux 6.8.0-51-generic x86_64",
            "cpu": "AMD EPYC 7R32",
            "ram_mib": 65536,
        },
        "path": {
            "backend": "vulkan",
            "adapter_type": "real",
            "coop_matrix": True,
            "env_switches": {"WGPU_BACKEND": "vulkan"},
        },
        "state": {
            "power_source": "mains",
            "power_mode": "normal",
            "thermal_start": "nominal",
            "thermal_end": "nominal",
            "other_gpu_load": "none",
        },
        "job": {
            "model_id": "HuggingFaceTB/SmolLM2-135M",
            "model_revision": "a1b2c3d4e5f6",
            "data_id": "yahma/alpaca-cleaned",
            "data_revision": "0123456789abcdef",
            "seed": 0,
            "seq_len": 512,
            "batch_size": 1,
            "grad_accum": 8,
            "steps": 200,
            "lora_rank": 8,
            "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "base_precision": "f16",
        },
        "result": {
            "startup_seconds": 4.2,
            "steady_rate": steady_rate,
            "steady_unit": steady_unit,
            "total_seconds": 95.8,
            "peak_mib": peak_mib,
            "peak_mib_method": "ferrotensor_measured_peak_mib",
            "held_out_loss": held_out_loss,
            "status": status,
            "error_message": error_message,
        },
        "proof": {
            "command": "ferrotensor train --model models/SmolLM2-135M --data workloads/s1/train.jsonl --steps 200",
            "series_id": series_id if series_id is not None else f"series-{record_id}",
            "run_index": run_index,
            "run_count": run_count,
            "raw_log": "logs/s1-ft-a10g-r1.log",
        },
    }


def wrap_records(*records: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": 1, "records": list(records)}


class TestSchemaAndRepoFiles(unittest.TestCase):
    def test_initial_results_json_is_valid(self) -> None:
        results_path = BENCH_DIR / "results.json"
        self.assertTrue(results_path.is_file())
        self.assertEqual(check_results.validate_file(results_path), [])

    def test_cli_validates_initial_results_json(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(BENCH_DIR / "check_results.py"),
                str(BENCH_DIR / "results.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OK:", proc.stdout)

    def test_print_schema_cli_and_no_duplicate_json_files(self) -> None:
        self.assertFalse((BENCH_DIR / "results_schema.json").exists())
        self.assertFalse((BENCH_DIR / "rivals" / "VERSIONS.json").exists())

        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                str(BENCH_DIR / "check_results.py"),
                "--print-schema",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        schema = _common.parse_json_strict(proc.stdout)
        self.assertEqual(schema["schema_version"], 1)
        self.assertEqual(schema["max_run_count"], 1000)
        self.assertEqual(schema["non_empty_string_pattern"], r"[^\s\u001c-\u001f\u0085\ufeff]")
        self.assertEqual(tuple(schema["required_groups"]), check_results.REQUIRED_GROUPS)
        for group, fields in check_results.GROUP_FIELDS.items():
            self.assertEqual(tuple(schema["group_fields"][group]), fields)
        self.assertEqual(
            len(schema["fields"]),
            sum(len(fs) for fs in check_results.GROUP_FIELDS.values()),
        )

    def test_schema_and_validator_workload_nullability_parity(self) -> None:
        schema = check_results.schema_description()
        wsets = schema["workload_sets"]
        job_rules = {
            entry["field"]: entry["nullable_when"]
            for entry in schema["fields"]
            if entry["group"] == "job"
        }

        def expected_non_null(workload_id: str, nullable_when: str) -> bool:
            if nullable_when == "not_model":
                return workload_id in wsets["model"]
            if nullable_when == "not_data":
                return workload_id in wsets["data"]
            if nullable_when == "not_training":
                return workload_id in wsets["training"]
            if nullable_when == "not_precision":
                return workload_id in wsets["precision"]
            return False

        job_nullable_fields = (
            "model_id",
            "model_revision",
            "data_id",
            "data_revision",
            "seed",
            "seq_len",
            "batch_size",
            "grad_accum",
            "steps",
            "base_precision",
        )
        for wid in sorted(check_results.WORKLOAD_IDS):
            for field in job_nullable_fields:
                rec = make_valid_record(
                    record_id=f"null-{wid.lower()}-{field}",
                    workload_id=wid,
                    steady_unit="tok/s" if wid == "S3" else "s",
                    held_out_loss=1.0 if wid in check_results.TRAINING_WORKLOADS else None,
                )
                rec["job"][field] = None
                errors = check_results.validate_document(wrap_records(rec))
                field_rejected = any(f"job.{field}" in e for e in errors)
                self.assertEqual(
                    field_rejected,
                    expected_non_null(wid, job_rules[field]),
                    msg=f"parity mismatch for workload={wid}, field={field}: errors={errors}",
                )

    def test_rivals_requirements_and_binaries_pins(self) -> None:
        rivals_dir = BENCH_DIR / "rivals"
        binaries_path = rivals_dir / "binaries.txt"
        self.assertTrue(binaries_path.is_file())
        binary_lines = [
            ln.strip()
            for ln in binaries_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        self.assertEqual(
            binary_lines,
            [
                "llama.cpp==v1.2.0@7b923e60af99239b876f33c192b736623ab573cf",
                "ollama==0.40.26@e26e8ad74e547a85e3c723c7410cee2ffe87cedf",
                "qvac-fabric==b9257",
            ],
        )

        req_files = [
            rivals_dir / "unsloth.txt",
            rivals_dir / "pytorch_peft.txt",
            rivals_dir / "lm_eval.txt",
            rivals_dir / "datatrove.txt",
            rivals_dir / "vllm.txt",
            (rivals_dir / "../../scripts/bench_mac_requirements.txt").resolve(),
        ]
        for req_file in req_files:
            self.assertTrue(req_file.is_file(), msg=f"missing {req_file}")
            req_lines = [
                ln.strip()
                for ln in req_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            self.assertTrue(req_lines, msg=f"empty requirements file {req_file}")
            for line in req_lines:
                self.assertIn("==", line, msg=f"unpinned requirement in {req_file}: {line}")


class TestCheckResultsValidation(unittest.TestCase):
    def test_valid_training_record(self) -> None:
        self.assertEqual(check_results.validate_document(wrap_records(make_valid_record())), [])

    def test_valid_non_training_records_allow_null_held_out_loss(self) -> None:
        for wid in ("S3", "kernel", "data", "eval"):
            rec = make_valid_record(
                record_id=f"rec-{wid.lower()}",
                workload_id=wid,
                steady_unit="tok/s" if wid == "S3" else "s",
                held_out_loss=None,
            )
            rec["job"]["lora_rank"] = None
            rec["job"]["lora_targets"] = []
            if wid in ("kernel", "data"):
                for f in ("model_id", "model_revision", "seed", "seq_len", "batch_size", "grad_accum", "steps"):
                    rec["job"][f] = None
            if wid == "data":
                rec["job"]["base_precision"] = None
            if wid in ("kernel", "S3"):
                rec["job"]["data_id"] = None
                rec["job"]["data_revision"] = None
            self.assertEqual(check_results.validate_document(wrap_records(rec)), [], msg=f"failed for {wid}")

    def test_run_series_consistency_and_completeness(self) -> None:
        r1 = make_valid_record(record_id="s1-r1", series_id="ser-a", run_index=1, run_count=2)
        r2 = make_valid_record(record_id="s1-r2", series_id="ser-a", run_index=2, run_count=2)
        self.assertEqual(check_results.validate_document(wrap_records(r1, r2)), [])

        dup = make_valid_record(record_id="s1-r2-dup", series_id="ser-a", run_index=1, run_count=2)
        self.assertTrue(any("duplicate proof.run_index" in e for e in check_results.validate_document(wrap_records(r1, dup))))

        mismatch = make_valid_record(record_id="s1-r2-mis", series_id="ser-a", run_index=2, run_count=5)
        self.assertTrue(any("proof.run_count" in e for e in check_results.validate_document(wrap_records(r1, mismatch))))

        self.assertTrue(any("incomplete run series" in e for e in check_results.validate_document(wrap_records(r1))))
        self.assertEqual(check_results.validate_document(wrap_records(r1), require_complete_series=False), [])

        huge = make_valid_record(record_id="s1-huge", series_id="ser-huge", run_index=1, run_count=1_000_000_000)
        self.assertTrue(any("proof.run_count" in e for e in check_results.validate_document(wrap_records(huge))))

        mixed = make_valid_record(
            record_id="s1-r2-mixed",
            tool="pytorch-peft",
            series_id="ser-a",
            run_index=2,
            run_count=2,
        )
        self.assertTrue(
            any("configuration does not match series" in e for e in check_results.validate_document(wrap_records(r1, mixed)))
        )

        with tempfile.TemporaryDirectory() as tmp:
            inc_path = Path(tmp) / "partial.json"
            inc_path.write_text(json.dumps(wrap_records(r1)), encoding="utf-8")
            proc_ok = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "check_results.py"), "--allow-partial-series", str(inc_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr)

            dup_path = Path(tmp) / "dup.json"
            dup_path.write_text(json.dumps(wrap_records(r1, dup)), encoding="utf-8")
            proc_bad = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "check_results.py"), "--allow-partial-series", str(dup_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1)
            self.assertIn("duplicate proof.run_index", proc_bad.stderr)

    def test_missing_each_required_group(self) -> None:
        for group in check_results.REQUIRED_GROUPS:
            rec = make_valid_record()
            del rec[group]
            errors = check_results.validate_document(wrap_records(rec))
            self.assertTrue(any(f"missing required group {group!r}" in e for e in errors), msg=str(errors))

    def test_missing_every_required_field(self) -> None:
        for group, fields in check_results.GROUP_FIELDS.items():
            for field in fields:
                rec = make_valid_record()
                del rec[group][field]
                errors = check_results.validate_document(wrap_records(rec))
                self.assertTrue(any(f"missing required field {group}.{field}" in e for e in errors), msg=str(errors))

    def test_unexpected_group_and_field_rejected_without_echoing_names(self) -> None:
        rec = make_valid_record()
        rec["extra_secret_group"] = {}
        rec["identity"]["extra_secret_field"] = "nope"
        errors = check_results.validate_document(wrap_records(rec))
        self.assertTrue(any("unexpected top-level group at entry" in e for e in errors))
        self.assertTrue(any("unexpected field in identity at entry" in e for e in errors))
        joined = "\n".join(errors)
        self.assertNotIn("extra_secret_group", joined)
        self.assertNotIn("extra_secret_field", joined)

    def test_duplicate_record_id_and_trailing_newline_rejected(self) -> None:
        doc = wrap_records(make_valid_record(record_id="dup-1"), make_valid_record(record_id="dup-1"))
        self.assertTrue(any("duplicate identity.record_id" in e for e in check_results.validate_document(doc)))
        rec_nl = make_valid_record(record_id="valid-id\n")
        self.assertTrue(any("identity.record_id" in e for e in check_results.validate_document(wrap_records(rec_nl))))

    def test_date_must_be_iso_utc(self) -> None:
        for good in (
            "2026-12-26T09:00:00Z",
            "2026-12-26T09:00:00.5Z",
            "2026-12-26T09:00:00.123456Z",
            "2026-12-26T09:00:00.123456789Z",
            "2026-12-26T09:00:00+00:00",
        ):
            self.assertEqual(check_results.validate_document(wrap_records(make_valid_record(date=good))), [])
        for bad in (
            "2026-12-26",
            "2026-12-26T09:00:00+02:00",
            "2026-13-40T00:00:00Z",
            "\u0662\u0660\u0662\u0666-12-26T09:00:00Z",
            "not-a-date",
        ):
            errors = check_results.validate_document(wrap_records(make_valid_record(date=bad)))
            self.assertTrue(any("identity.date" in e for e in errors), msg=f"bad date {bad!r}")

    def test_invalid_enums_and_unhashable_status_rejected(self) -> None:
        cases = [
            ("identity", "workload_id", "S99"),
            ("path", "backend", "rocm"),
            ("path", "adapter_type", "virtual"),
            ("state", "power_source", "solar"),
            ("state", "power_mode", "turbo"),
            ("state", "thermal_start", "melting"),
            ("state", "thermal_end", "warm"),
            ("result", "steady_unit", "ms/iter"),
            ("result", "status", "timeout"),
            ("result", "status", []),
            ("result", "status", {}),
        ]
        for group, field, bad_val in cases:
            rec = make_valid_record()
            rec[group][field] = bad_val
            errors = check_results.validate_document(wrap_records(rec))
            self.assertTrue(any(f"{group}.{field}" in e for e in errors), msg=f"{group}.{field}={bad_val!r}")

    def test_failed_and_oom_records_and_peak_method_rule(self) -> None:
        for status in ("failed", "oom"):
            rec = make_valid_record(
                record_id=f"s1-{status}-r1",
                status=status,
                error_message="Vulkan allocation failed: out of device memory",
                steady_rate=None,
                held_out_loss=None,
            )
            rec["result"]["startup_seconds"] = None
            rec["result"]["total_seconds"] = 12.4
            rec["result"]["peak_mib"] = None
            rec["result"]["peak_mib_method"] = None
            self.assertEqual(check_results.validate_document(wrap_records(rec)), [])

            bad_peak = copy.deepcopy(rec)
            bad_peak["result"]["peak_mib"] = 12000.0
            bad_peak["result"]["peak_mib_method"] = None
            self.assertTrue(any("result.peak_mib_method" in e for e in check_results.validate_document(wrap_records(bad_peak))))

            bad_peak["result"]["peak_mib_method"] = "nvidia_smi_used"
            self.assertEqual(check_results.validate_document(wrap_records(bad_peak)), [])

            bad = copy.deepcopy(rec)
            bad["result"]["error_message"] = None
            self.assertTrue(any("result.error_message" in e for e in check_results.validate_document(wrap_records(bad))))

    def test_ok_record_with_error_message_or_missing_training_loss_rejected(self) -> None:
        rec = make_valid_record(error_message="should be null")
        self.assertTrue(any("result.error_message must be null" in e for e in check_results.validate_document(wrap_records(rec))))

        rec2 = make_valid_record(held_out_loss=None)
        self.assertTrue(any("result.held_out_loss is required" in e for e in check_results.validate_document(wrap_records(rec2))))

    def test_range_type_bidirectional_lora_and_timing_guards(self) -> None:
        rec = make_valid_record(run_index=4, run_count=3)
        self.assertTrue(any("proof.run_index" in e for e in check_results.validate_document(wrap_records(rec))))

        rec2 = make_valid_record()
        rec2["job"]["seed"] = True
        self.assertTrue(any("job.seed" in e for e in check_results.validate_document(wrap_records(rec2))))

        for bad_rank, bad_targets in ((8, []), (0, ["q_proj", "v_proj"]), (None, ["q_proj"])):
            rec_lora = make_valid_record()
            rec_lora["job"]["lora_rank"] = bad_rank
            rec_lora["job"]["lora_targets"] = bad_targets
            errs = check_results.validate_document(wrap_records(rec_lora))
            self.assertTrue(any("job.lora_targets must be non-empty if and only if" in e for e in errs))

        rec_no_lora = make_valid_record()
        rec_no_lora["job"]["lora_rank"] = 0
        rec_no_lora["job"]["lora_targets"] = []
        self.assertEqual(check_results.validate_document(wrap_records(rec_no_lora)), [])

        rec_time = make_valid_record()
        rec_time["result"]["startup_seconds"] = 120.0
        rec_time["result"]["total_seconds"] = 10.0
        self.assertTrue(any("startup_seconds must be <=" in e for e in check_results.validate_document(wrap_records(rec_time))))

        rec_huge = make_valid_record()
        rec_huge["result"]["peak_mib"] = 10**400
        self.assertTrue(any("result.peak_mib" in e for e in check_results.validate_document(wrap_records(rec_huge))))

        self.assertTrue(any("schema_version" in e for e in check_results.validate_document({"schema_version": 1.0, "records": []})))

        for bad_str in ("   ", "\u0085", "\ufeff"):
            rec_ws = make_valid_record()
            rec_ws["identity"]["tool_version"] = bad_str
            self.assertTrue(any("identity.tool_version" in e for e in check_results.validate_document(wrap_records(rec_ws))))

        rec_surr = make_valid_record()
        rec_surr["proof"]["raw_log"] = "logs/\ud800.log"
        self.assertTrue(any("surrogate" in e for e in check_results.validate_document(wrap_records(rec_surr))))

    def test_rejects_nan_duplicate_keys_and_deep_recursion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "nan.json"
            raw = json.dumps(wrap_records(make_valid_record())).replace("0.412", "NaN")
            bad_path.write_text(raw, encoding="utf-8")
            self.assertTrue(any("invalid JSON" in e for e in check_results.validate_file(bad_path)))

            dup_path = Path(tmp) / "dup_keys.json"
            dup_path.write_text('{"schema_version": 1, "schema_version": 1, "records": []}', encoding="utf-8")
            self.assertTrue(any("duplicate JSON object member" in e for e in check_results.validate_file(dup_path)))

            nested: Any = "leaf"
            for _ in range(check_results.MAX_JSON_DEPTH + 10):
                nested = {"a": nested}
            rec_deep = make_valid_record()
            rec_deep["extra_nested"] = nested
            self.assertTrue(any("nesting depth exceeds limit" in e for e in check_results.validate_document(wrap_records(rec_deep))))

            dummy_path = Path(tmp) / "dummy.json"
            dummy_path.write_text("{}", encoding="utf-8")
            with mock.patch.object(_common.json, "loads", side_effect=RecursionError("max depth")):
                self.assertTrue(any("invalid JSON" in e for e in check_results.validate_file(dummy_path)))
                err_buf = io.StringIO()
                with mock.patch.object(sys, "stderr", err_buf):
                    rc = render_tables.main([str(dummy_path)])
            self.assertEqual(rc, 1)
            self.assertIn("ERROR:", err_buf.getvalue())

    def test_privacy_leak_detection_and_redacted_diagnostics(self) -> None:
        leaks = [
            ("proof", "command", "ferrotensor train --token hf_abc12345678901234567890"),
            ("proof", "command", "ferrotensor serve --password=hunter2"),
            ("proof", "command", "ferrotensor serve --api-key abc123"),
            ("proof", "command", "CLIENT_SECRET=abc python bench.py"),
            ("proof", "command", "PASSWD=x python bench.py"),
            ("proof", "command", "curl -H 'Authorization: Bearer sk-live1234567890'"),
            ("proof", "command", "git clone https://ghp_1234567890abcdef@example.com/repo"),
            ("proof", "command", "export AWS_KEY=AKIAIOSFODNN7EXAMPLE"),
            ("proof", "command", "ferrotensor train --model /home/alice/models/smol"),
            ("proof", "raw_log", "/Users/bob/ferrotensor/logs/run.log"),
            ("proof", "raw_log", r"C:\Users\carol\bench\run.log"),
            ("proof", "command", "python /root/work/run.py"),
            ("machine", "os_kernel", "Linux 6.8.0 ip-10-0-1-42 x86_64"),
            ("machine", "cpu", "host.local AMD EPYC"),
            ("state", "other_gpu_load", "alice@gpu-box running job"),
            ("proof", "command", "ssh 192.168.1.20 benchmark"),
        ]
        for group, field, bad_value in leaks:
            rec = make_valid_record()
            rec[group][field] = bad_value
            errors = check_results.validate_document(wrap_records(rec))
            self.assertTrue(any("privacy leak" in e for e in errors), msg=f"{group}.{field}={bad_value!r}")

        secret_key, secret_id = "MY_PRIVATE_TOKEN_XYZ", "alice@secret.local"
        rec_sec = make_valid_record(record_id=secret_id)
        rec_sec["path"]["env_switches"] = {secret_key: "supersecretvalue"}
        joined = "\n".join(check_results.validate_document(wrap_records(rec_sec)))
        self.assertTrue(joined)
        self.assertNotIn(secret_key, joined)
        self.assertNotIn("supersecretvalue", joined)
        self.assertNotIn(secret_id, joined)

        rec_forbid = make_valid_record()
        rec_forbid["state"]["other_gpu_load"] = "Alice running idle check"
        errs_forbid = check_results.validate_document(wrap_records(rec_forbid), extra_forbidden=("alice",))
        self.assertTrue(any("forbidden identifier present" in e for e in errs_forbid))

    def test_privacy_env_allowlist_and_no_false_positives(self) -> None:
        for env in ({"HF_TOKEN": "redacted"}, {"USER": "runner"}, {"ARBITRARY_CUSTOM_FLAG": "1"}):
            rec = make_valid_record()
            rec["path"]["env_switches"] = env
            self.assertTrue(
                any("disallowed or credential-bearing variable" in e for e in check_results.validate_document(wrap_records(rec)))
            )

        for env in (
            {"TOKENIZERS_PARALLELISM": "maybe"},
            {"VK_ICD_FILENAMES": "/usr/share/vulkan/icd.d/nvidia_icd.json"},
            {"OMP_NUM_THREADS": "0"},
            {"FERROTENSOR_TOKEN": "abc"},
            {"CUDA_VISIBLE_DEVICES": "GPU-12345678-1234-1234-1234-1234567890ab"},
        ):
            rec_bad = make_valid_record()
            rec_bad["path"]["env_switches"] = env
            self.assertTrue(check_results.validate_document(wrap_records(rec_bad)), msg=str(env))

        clean = make_valid_record()
        clean["path"]["env_switches"] = {
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "8",
            "CUDA_VISIBLE_DEVICES": "0,1",
            "VK_ICD_FILENAMES": "nvidia",
            "TORCH_LOGS": "graph_breaks",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "FERROTENSOR_EXPERIMENTAL": "1",
        }
        clean["proof"]["command"] = (
            "TOKENIZERS_PARALLELISM=false python -c hf_hub_download "
            "--tokenizer models/tok --max-tokens 128 --task-1 --mask-prompt"
        )
        self.assertEqual(check_results.validate_document(wrap_records(clean)), [])

    def test_single_read_in_validator_and_renderer_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.json"
            path.write_text(json.dumps(wrap_records(make_valid_record())), encoding="utf-8")

            orig_load = check_results.load_results_file
            with mock.patch.object(check_results, "load_results_file", wraps=orig_load) as spy_check:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(check_results.main([str(path)]), 0)
                self.assertEqual(spy_check.call_count, 1)

            fake_mod = mock.MagicMock()
            fake_mod.load_results_file.side_effect = orig_load
            fake_mod.validate_document.side_effect = check_results.validate_document
            fake_mod.config_fingerprint.side_effect = check_results.config_fingerprint
            with mock.patch.object(render_tables, "_load_validator", return_value=fake_mod):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(render_tables.main([str(path)]), 0)
                self.assertEqual(fake_mod.load_results_file.call_count, 1)

    def test_cli_exit_code_one_on_invalid_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.json"
            rec = make_valid_record()
            rec["proof"]["raw_log"] = "/home/user/run.log"
            bad_path.write_text(json.dumps(wrap_records(rec)), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "check_results.py"), str(bad_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("privacy leak", proc.stderr)


class TestRenderTables(unittest.TestCase):
    def test_render_empty_and_all_failed_omit_failed(self) -> None:
        md = render_tables.render_markdown(wrap_records())
        self.assertIn("# Benchmark Summary", md)
        self.assertIn("No benchmark records present.", md)

        oom = make_valid_record(
            record_id="s1-oom",
            status="oom",
            error_message="out of memory",
            steady_rate=None,
            peak_mib=None,
            held_out_loss=None,
        )
        oom["result"]["startup_seconds"] = None
        oom["result"]["peak_mib_method"] = None
        self.assertIn("No successful benchmark records present.", render_tables.render_markdown(wrap_records(oom), include_failed=False))

    def test_render_deterministic_summary_and_failed_section(self) -> None:
        r1 = make_valid_record(
            record_id="s1-ft-r1", date="2026-12-25T10:00:00Z", steady_rate=0.400, peak_mib=3400.0, held_out_loss=1.4100,
            series_id="s1-ft", run_index=1, run_count=3,
        )
        r2 = make_valid_record(
            record_id="s1-ft-r2", date="2026-12-26T10:00:00Z", steady_rate=0.420, peak_mib=3420.0, held_out_loss=1.4200,
            series_id="s1-ft", run_index=2, run_count=3,
        )
        r3 = make_valid_record(
            record_id="s1-ft-r3", date="2026-12-26T11:00:00Z", steady_rate=0.450, peak_mib=3450.0, held_out_loss=1.4300,
            series_id="s1-ft", run_index=3, run_count=3,
        )
        r3["job"]["lora_targets"] = list(reversed(r3["job"]["lora_targets"]))

        rival = make_valid_record(
            record_id="s1-pt-r1", tool="pytorch-peft", tool_version="2.16.0+peft-0.22.0", date="2026-12-26T12:00:00Z",
            steady_rate=0.380, peak_mib=4120.0, held_out_loss=1.4150, series_id="s1-pt", run_index=1, run_count=1,
        )
        rival["path"]["backend"] = "cuda"
        rival["path"]["coop_matrix"] = False

        oom = make_valid_record(
            record_id="s4-unsloth-oom", workload_id="S4", tool="unsloth", tool_version="2026.12.16",
            date="2026-12-26T13:00:00Z", steady_rate=None, peak_mib=None, held_out_loss=None,
            status="oom", error_message="CUDA out of memory", series_id="s4-oom", run_index=1, run_count=1,
        )
        oom["result"]["startup_seconds"] = None
        oom["result"]["total_seconds"] = 8.0
        oom["result"]["peak_mib_method"] = None

        doc_a = wrap_records(r1, r2, r3, rival, oom)
        doc_b = wrap_records(oom, rival, r3, r1, r2)
        self.assertEqual(check_results.validate_document(doc_a), [])
        md_a = render_tables.render_markdown(doc_a)
        self.assertEqual(md_a, render_tables.render_markdown(doc_b))
        self.assertIn("0.420 (0.400 to 0.450) s/step", md_a)
        self.assertIn("3420.0 (3400.0 to 3450.0)", md_a)
        self.assertIn("1.4200 (1.4100 to 1.4300)", md_a)
        self.assertIn("2026-12-25 to 2026-12-26", md_a)
        self.assertIn("s1-ft-r1, s1-ft-r2, s1-ft-r3", md_a)
        self.assertIn("## Failed and OOM Runs", md_a)
        self.assertNotIn("\u2014", md_a)
        self.assertLess(md_a.index("| ferrotensor |"), md_a.index("| pytorch-peft |"))

    def test_configuration_fingerprint_separates_incompatible_runs(self) -> None:
        base = make_valid_record(record_id="r-base")
        mutations = [
            lambda r: r["job"].__setitem__("seq_len", 2048),
            lambda r: r["job"].__setitem__("batch_size", 16),
            lambda r: r["job"].__setitem__("grad_accum", 2),
            lambda r: r["job"].__setitem__("steps", 500),
            lambda r: r["job"].__setitem__("lora_rank", 64),
            lambda r: r["job"].__setitem__("data_revision", "deadbeef"),
            lambda r: r["job"].__setitem__("model_revision", "cafebabe"),
            lambda r: r["machine"].__setitem__("driver_version", "575.00"),
            lambda r: r["machine"].__setitem__("os_kernel", "Linux 6.11.0-generic x86_64"),
            lambda r: r["machine"].__setitem__("gpu_memory_mib", 49152),
            lambda r: r["machine"].__setitem__("cpu", "Intel Xeon"),
            lambda r: r["machine"].__setitem__("ram_mib", 131072),
            lambda r: r["state"].__setitem__("power_mode", "low"),
            lambda r: r["state"].__setitem__("other_gpu_load", "display compositor"),
            lambda r: r["job"].__setitem__("seed", 42),
            lambda r: r["path"]["env_switches"].__setitem__("OMP_NUM_THREADS", "4"),
            lambda r: r["result"].__setitem__("peak_mib_method", "device_total_mib"),
        ]
        base_fp = render_tables.config_fingerprint(base)
        for mutate in mutations:
            other = copy.deepcopy(base)
            other["identity"]["record_id"] = "r-other"
            mutate(other)
            self.assertNotEqual(render_tables.config_fingerprint(other), base_fp)
            md = render_tables.render_markdown(wrap_records(base, other))
            self.assertEqual(len([ln for ln in md.splitlines() if ln.startswith("| ferrotensor |")]), 2)

        no_lora_zero = make_valid_record(record_id="r-nl-0")
        no_lora_zero["job"]["lora_rank"] = 0
        no_lora_zero["job"]["lora_targets"] = []
        no_lora_null = copy.deepcopy(no_lora_zero)
        no_lora_null["identity"]["record_id"] = "r-nl-null"
        no_lora_null["job"]["lora_rank"] = None
        self.assertEqual(render_tables.config_fingerprint(no_lora_zero), render_tables.config_fingerprint(no_lora_null))

    def test_median_precision_escaping_tiebreak_loss_count_and_null_vs_na(self) -> None:
        self.assertEqual(median([1.0, 2.0, 4.0]), 2.0)
        self.assertEqual(render_tables._format_range([1.0, 3.0], 2), "2.00 (1.00 to 3.00)")
        self.assertEqual(render_tables._format_num(0.0014, 3), "0.00140")
        self.assertEqual(render_tables._format_num(0.0006, 3), "0.000600")
        self.assertEqual(render_tables._format_num(0.00004, 3), "4.00e-05")

        escaped = render_tables._escape_cell(
            "a|b<c>`d`*e*_f_[g]\\h~i~$j$&lt; https://example.com www.example.com\nk\rl"
        )
        for seq in (r"\|", r"\<", r"\>", r"\`", r"\*", r"\_", r"\[", r"\]", r"\\", r"\~", r"\$", "&amp;lt;", r"https:\//example.com", r"www\.example.com"):
            self.assertIn(seq, escaped)
        self.assertNotIn("\n", escaped)
        self.assertNotIn("\r", escaped)

        upper = make_valid_record(record_id="u1", tool="PyTorch")
        lower = make_valid_record(record_id="l1", tool="pytorch")
        self.assertEqual(
            render_tables.render_markdown(wrap_records(upper, lower)),
            render_tables.render_markdown(wrap_records(lower, upper)),
        )

        ev1 = make_valid_record(record_id="ev-1", workload_id="eval", steady_unit="s", held_out_loss=1.25, series_id="ev-s", run_index=1, run_count=2)
        ev2 = make_valid_record(record_id="ev-2", workload_id="eval", steady_unit="s", held_out_loss=None, series_id="ev-s", run_index=2, run_count=2)
        self.assertIn("1.2500 (n=1)", render_tables.render_markdown(wrap_records(ev1, ev2)))

        m_none = make_valid_record(record_id="k-none", workload_id="kernel", steady_unit="s", held_out_loss=None)
        for f in ("model_id", "model_revision", "data_id", "data_revision", "seed", "seq_len", "batch_size", "grad_accum", "steps", "lora_rank"):
            m_none["job"][f] = None
        m_none["job"]["lora_targets"] = []
        m_lit = copy.deepcopy(m_none)
        m_lit["identity"]["record_id"] = "k-lit"
        m_lit["proof"]["series_id"] = "series-k-lit"
        m_lit["job"]["model_id"] = "n/a"
        md_k = render_tables.render_markdown(wrap_records(m_none, m_lit))
        self.assertEqual(len([ln for ln in md_k.splitlines() if ln.startswith("| ferrotensor |")]), 2)

    def test_render_cli_isolated_mode_and_mandatory_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "results.json"
            out_path = Path(tmp) / "tables.md"
            in_path.write_text(json.dumps(wrap_records(make_valid_record())), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "render_tables.py"), str(in_path), "--output", str(out_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("## Workload S1", content)
            self.assertIn("s1-ft-a10g-r1", content)

            dup_path = Path(tmp) / "dup.json"
            dup_path.write_text('{"schema_version": 1, "records": [], "records": []}', encoding="utf-8")
            proc_dup = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "render_tables.py"), str(dup_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_dup.returncode, 1)
            self.assertIn("duplicate JSON object member", proc_dup.stderr)

            bad_struct = Path(tmp) / "malformed.json"
            bad_struct.write_text('{"schema_version": 1, "records": [{}]}', encoding="utf-8")
            proc_bad = subprocess.run(
                [sys.executable, "-I", str(BENCH_DIR / "render_tables.py"), str(bad_struct)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1)
            self.assertIn("ERROR:", proc_bad.stderr)
            self.assertNotIn("Traceback", proc_bad.stderr)


if __name__ == "__main__":
    unittest.main()
