#!/usr/bin/env python3
"""Unit tests for prepare_s1_s4.py and eval_heldout.py.

Pure-stdlib tests run everywhere (including `python3 -I`). PyTorch,
transformers, peft, and safetensors tests run on a synthetic tiny offline Llama
model when those packages are installed (for example in the PyTorch test
venv), with zero network access.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

WORKLOADS_DIR = Path(__file__).resolve().parent


def _load_module(name: str, filename: str) -> Any:
    path = WORKLOADS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_s1_s4 = _load_module("ferrotensor_prepare_s1_s4", "prepare_s1_s4.py")
eval_heldout = _load_module("ferrotensor_eval_heldout", "eval_heldout.py")


def _has_torch_stack() -> bool:
    for mod in ("torch", "transformers", "peft", "tokenizers", "safetensors"):
        if importlib.util.find_spec(mod) is None:
            return False
    return True


HAS_TORCH_STACK = _has_torch_stack()


def _write_alpaca_fixture(path: Path, count: int = 2300) -> list[dict[str, Any]]:
    """Create a deterministic offline Alpaca JSON array with short and long rows."""
    rows: list[dict[str, Any]] = []
    for i in range(count):
        if i % 15 == 0:
            rows.append(
                {
                    "instruction": f"Explain topic {i} in detail.",
                    "input": "Context " + ("alpha beta gamma " * 25),
                    "output": f"Detailed answer for item {i}. " + ("word " * 40),
                }
            )
        else:
            rows.append(
                {
                    "instruction": f"Summarize item {i}.",
                    "input": f"Detail {i % 7}" if i % 3 == 0 else "",
                    "output": f"Short answer {i}.",
                }
            )
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _write_plain_vocab_tokenizer(
    path: Path,
    *,
    include_chatml: bool = True,
    tokenizer_config: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
) -> Path:
    vocab = {
        "<pad>": 0,
        "<s>": 1,
        "</s>": 2,
        "<unk>": 3,
        "user": 6,
        "assistant": 7,
        "system": 8,
        "Summarize": 9,
        "item": 10,
        "Short": 11,
        "answer": 12,
        "alpha": 13,
        "beta": 14,
        "gamma": 15,
    }
    if include_chatml:
        vocab["<|im_start|>"] = 4
        vocab["<|im_end|>"] = 5
    tok_json = {"model": {"vocab": vocab}}
    tok_file = path / "tokenizer.json"
    tok_file.write_text(json.dumps(tok_json), encoding="utf-8")
    if tokenizer_config is not None:
        (path / "tokenizer_config.json").write_text(
            json.dumps(tokenizer_config), encoding="utf-8"
        )
    if model_config is not None:
        (path / "config.json").write_text(json.dumps(model_config), encoding="utf-8")
    return tok_file


class TestPrepareS1S4(unittest.TestCase):
    def test_deterministic_seed0_splits_and_sha256_stability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "alpaca.json"
            raw_rows = _write_alpaca_fixture(fixture, count=2350)

            out_a = root / "out_a"
            out_b = root / "out_b"

            m_a = prepare_s1_s4.prepare_workloads(
                fixture, out_a, prepare_s1_s4.DEFAULT_SPECS, seed=0
            )
            m_b = prepare_s1_s4.prepare_workloads(
                fixture, out_b, prepare_s1_s4.DEFAULT_SPECS, seed=0
            )

            self.assertEqual(m_a, m_b)
            self.assertIn("per_workload_independent", m_a["isolation_policy"])
            self.assertEqual(
                prepare_s1_s4.verify_manifest(
                    out_a / "manifest.json",
                    expected_workloads={"S1", "S2", "S4"},
                    expected_digest=prepare_s1_s4.sha256_file(out_a / "manifest.json"),
                ),
                [],
            )

            self.assertEqual(m_a["workloads"]["S1"]["train"]["rows"], 1600)
            self.assertEqual(m_a["workloads"]["S1"]["heldout"]["rows"], 256)
            self.assertEqual(m_a["workloads"]["S2"]["train"]["rows"], 2000)
            self.assertEqual(m_a["workloads"]["S2"]["heldout"]["rows"], 64)
            self.assertEqual(m_a["workloads"]["S4"]["train"]["rows"], 1600)
            self.assertEqual(m_a["workloads"]["S4"]["heldout"]["rows"], 256)

            for wid in ("S1", "S2", "S4"):
                sub = wid.lower()
                for split in ("train.jsonl", "heldout.jsonl"):
                    self.assertEqual(
                        (out_a / sub / split).read_bytes(),
                        (out_b / sub / split).read_bytes(),
                    )
                train_rows = prepare_s1_s4.load_raw_rows(out_a / sub / "train.jsonl")
                held_rows = prepare_s1_s4.load_raw_rows(out_a / sub / "heldout.jsonl")
                self.assertIsNone(
                    prepare_s1_s4.check_split_disjointness(train_rows, held_rows, label=wid)
                )
                for row in train_rows[:5] + held_rows[:5]:
                    self.assertEqual(set(row.keys()), {"prompt", "response", "system"})
                    self.assertIsNone(row["system"])

            expected_s2 = []
            for r in raw_rows:
                p = r["instruction"].strip()
                if r.get("input", "").strip():
                    p += "\n\n" + r["input"].strip()
                resp = r["output"].strip()
                if len(p) + len(resp) <= 500 and resp:
                    expected_s2.append({"prompt": p, "response": resp, "system": None})
            random.Random(0).shuffle(expected_s2)
            s2_held = prepare_s1_s4.load_raw_rows(out_a / "s2" / "heldout.jsonl")
            s2_train = prepare_s1_s4.load_raw_rows(out_a / "s2" / "train.jsonl")
            self.assertEqual(s2_held, expected_s2[:64])
            self.assertEqual(s2_train, expected_s2[64:2064])

    def test_overlap_rejection_and_positive_bounds(self) -> None:
        dup_rows = [
            {"prompt": "same", "response": "ans", "system": None},
            {"prompt": "same", "response": "ans", "system": None},
            {"prompt": "other", "response": "ans2", "system": None},
        ]
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_s1_s4.build_split(dup_rows, train_count=2, heldout_count=1, seed=0)

        valid_rows = [
            {"prompt": f"p{i}", "response": f"r{i}", "system": None} for i in range(10)
        ]
        for kwargs in (
            {"train_count": -2, "heldout_count": 1},
            {"train_count": 0, "heldout_count": 1},
            {"train_count": 1, "heldout_count": 0},
            {"train_count": 1, "heldout_count": -1},
            {"train_count": 1, "heldout_count": 1, "seed": -1},
            {"train_count": 1, "heldout_count": 1, "max_chars": 0},
            {"train_count": 1, "heldout_count": 1, "max_chars": -5},
        ):
            with self.assertRaises(ValueError):
                prepare_s1_s4.build_split(valid_rows, **kwargs)

    def test_unicode_line_separators_round_trip_and_strict_optional_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "prompt": "line1\u2028line2\u2029line3",
                    "response": "ans\u2028ok\u2029end",
                    "system": "sys\u2028note",
                },
                {"prompt": "plain", "response": "resp", "system": None},
            ]
            jsonl_path = root / "unicode.jsonl"
            prepare_s1_s4.write_jsonl(jsonl_path, rows)
            self.assertEqual(prepare_s1_s4.load_raw_rows(jsonl_path), rows)
            self.assertEqual(eval_heldout.load_sft_rows(jsonl_path), rows)

            # Duplicate JSON object member rejected.
            dup_path = root / "dup.jsonl"
            dup_path.write_text(
                '{"prompt": "a", "prompt": "b", "response": "c"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON object member"):
                prepare_s1_s4.load_raw_rows(dup_path)
            with self.assertRaisesRegex(ValueError, "duplicate JSON object member"):
                eval_heldout.load_sft_rows(dup_path)

            # Non-string non-null input and system rejected with row number.
            with self.assertRaisesRegex(ValueError, "row 2: .*'input'"):
                prepare_s1_s4.normalize_rows(
                    [
                        {"instruction": "ok", "input": None, "output": "yes"},
                        {"instruction": "bad", "input": ["a", "b"], "output": "no"},
                    ]
                )
            with self.assertRaisesRegex(ValueError, "row 1: .*'system'"):
                prepare_s1_s4.normalize_rows(
                    [{"prompt": "p", "response": "r", "system": 123}]
                )

    def test_jsonl_input_preserves_system_field_and_tokenizer_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "sft.jsonl"
            lines = [
                json.dumps(
                    {
                        "prompt": f"Summarize item {i}",
                        "response": f"Short answer {i}",
                        "system": "Be concise." if i % 2 == 0 else None,
                    }
                )
                for i in range(60)
            ]
            fixture.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tok_dir = root / "tok"
            tok_dir.mkdir()
            tok_file = _write_plain_vocab_tokenizer(
                tok_dir,
                tokenizer_config={"bos_token": "<s>", "eos_token": "<|im_end|>"},
                model_config={"eos_token_id": 5},
            )

            specs = {
                "S1": {"train": 20, "heldout": 10, "max_chars": None, "seq_len": 128},
                "S2": {"train": 25, "heldout": 5, "max_chars": 500, "seq_len": 128},
            }
            out_dir = root / "out"
            manifest = prepare_s1_s4.prepare_workloads(
                fixture, out_dir, specs, seed=0, tokenizer_path=tok_dir
            )
            tok_meta = manifest["tokenizer"]
            self.assertIsNotNone(tok_meta)
            self.assertEqual(tok_meta["chat_template"], "ChatML")
            self.assertFalse(tok_meta["chat_template_fallback"])
            self.assertEqual(tok_meta["sha256"], prepare_s1_s4.sha256_file(tok_file))
            self.assertEqual(
                tok_meta["tokenizer_config_sha256"],
                prepare_s1_s4.sha256_file(tok_dir / "tokenizer_config.json"),
            )
            self.assertEqual(
                tok_meta["config_sha256"],
                prepare_s1_s4.sha256_file(tok_dir / "config.json"),
            )
            self.assertEqual(tok_meta["bos_token_id"], 1)
            self.assertEqual(tok_meta["eos_token_id"], 5)
            self.assertEqual(tok_meta["stop_token_id"], 5)

            s1_train = manifest["workloads"]["S1"]["train"]
            self.assertEqual(s1_train["effective_examples"], 20)
            self.assertGreater(s1_train["effective_response_tokens"], 0)
            self.assertGreater(
                s1_train["effective_input_tokens"], s1_train["effective_response_tokens"]
            )
            self.assertEqual(prepare_s1_s4.verify_manifest(out_dir / "manifest.json"), [])

    def test_verify_manifest_strict_checks_and_no_traceback_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "small.jsonl"
            fixture.write_text(
                "\n".join(
                    json.dumps({"prompt": f"p{i}", "response": f"r{i}", "system": None})
                    for i in range(10)
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            specs = {"S1": {"train": 4, "heldout": 2, "max_chars": None, "seq_len": 64}}
            prepare_s1_s4.prepare_workloads(fixture, out_dir, specs, seed=0)
            manifest_path = out_dir / "manifest.json"
            self.assertEqual(prepare_s1_s4.verify_manifest(manifest_path), [])

            # Tampered split file detected.
            target = out_dir / "s1" / "heldout.jsonl"
            orig_bytes = target.read_bytes()
            target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            errors = prepare_s1_s4.verify_manifest(manifest_path)
            self.assertTrue(any("sha256 mismatch" in e for e in errors))
            target.write_bytes(orig_bytes)

            # Train and heldout referencing the same file rejected.
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            same_manifest = json.loads(json.dumps(manifest))
            same_manifest["workloads"]["S1"]["heldout"] = dict(
                same_manifest["workloads"]["S1"]["train"]
            )
            same_path = out_dir / "same.json"
            same_path.write_text(json.dumps(same_manifest), encoding="utf-8")
            errs_same = prepare_s1_s4.verify_manifest(same_path)
            self.assertTrue(any("distinct" in e or "same file" in e for e in errs_same))

            # Empty workloads and missing schema_version rejected.
            empty_path = out_dir / "empty.json"
            empty_manifest = json.loads(json.dumps(manifest))
            empty_manifest["workloads"] = {}
            empty_path.write_text(json.dumps(empty_manifest), encoding="utf-8")
            self.assertTrue(
                any("non-empty JSON object" in e for e in prepare_s1_s4.verify_manifest(empty_path))
            )

            # Expected workload mismatch rejected.
            self.assertTrue(
                any(
                    "mismatch" in e
                    for e in prepare_s1_s4.verify_manifest(
                        manifest_path, expected_workloads={"S1", "S2"}
                    )
                )
            )

            # Wrong expected digest rejected.
            self.assertTrue(
                any(
                    "sha256 mismatch" in e
                    for e in prepare_s1_s4.verify_manifest(
                        manifest_path, expected_digest="0" * 64
                    )
                )
            )

            # Overlapping content inside verified files rejected even with valid hashes.
            ov_dir = root / "ov"
            (ov_dir / "s1").mkdir(parents=True)
            row_dup = [{"prompt": "dup", "response": "ans", "system": None}]
            prepare_s1_s4.write_jsonl(ov_dir / "s1" / "train.jsonl", row_dup)
            prepare_s1_s4.write_jsonl(ov_dir / "s1" / "heldout.jsonl", row_dup)
            ov_manifest = json.loads(json.dumps(manifest))
            for split_name in ("train", "heldout"):
                fp = ov_dir / "s1" / f"{split_name}.jsonl"
                ov_manifest["workloads"]["S1"][split_name] = {
                    "path": f"s1/{split_name}.jsonl",
                    "rows": 1,
                    "sha256": prepare_s1_s4.sha256_file(fp),
                    "bytes": fp.stat().st_size,
                }
            ov_manifest_path = ov_dir / "manifest.json"
            ov_manifest_path.write_text(json.dumps(ov_manifest), encoding="utf-8")
            self.assertTrue(
                any("overlap" in e for e in prepare_s1_s4.verify_manifest(ov_manifest_path))
            )

            # Path traversal rejected.
            trav_manifest = json.loads(json.dumps(manifest))
            trav_manifest["workloads"]["S1"]["heldout"]["path"] = "../outside.jsonl"
            trav_path = out_dir / "trav.json"
            trav_path.write_text(json.dumps(trav_manifest), encoding="utf-8")
            self.assertTrue(
                any("escape" in e for e in prepare_s1_s4.verify_manifest(trav_path))
            )

            # Truncated manifest via CLI exits 1 with clean ERROR, no traceback.
            trunc_path = out_dir / "trunc.json"
            trunc_path.write_text("{bad json", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(WORKLOADS_DIR / "prepare_s1_s4.py"),
                    "--verify",
                    str(trunc_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("ERROR:", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_atomic_generation_preserves_existing_dir_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "data.jsonl"
            fixture.write_text(
                "\n".join(
                    json.dumps({"prompt": f"p{i}", "response": f"r{i}", "system": None})
                    for i in range(10)
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            ok_specs = {"S1": {"train": 4, "heldout": 2, "max_chars": None, "seq_len": 64}}
            prepare_s1_s4.prepare_workloads(fixture, out_dir, ok_specs, seed=0)
            old_manifest = (out_dir / "manifest.json").read_bytes()
            old_train = (out_dir / "s1" / "train.jsonl").read_bytes()

            bad_specs = {
                "S1": {"train": 4, "heldout": 2, "max_chars": None, "seq_len": 64},
                "S2": {"train": 50, "heldout": 10, "max_chars": 500, "seq_len": 64},
            }
            with self.assertRaisesRegex(ValueError, "insufficient usable rows"):
                prepare_s1_s4.prepare_workloads(fixture, out_dir, bad_specs, seed=1)

            self.assertEqual((out_dir / "manifest.json").read_bytes(), old_manifest)
            self.assertEqual((out_dir / "s1" / "train.jsonl").read_bytes(), old_train)
            self.assertFalse((out_dir / "s2").exists())

    def test_hub_download_requires_revision_unless_allowed(self) -> None:
        ns = argparse.Namespace(
            input=None,
            hf_dataset="yahma/alpaca-cleaned",
            hf_file="alpaca_data_cleaned.json",
            hf_revision=None,
            allow_unpinned_download=False,
            cache_dir="data/cache",
            dataset_id=None,
            dataset_revision=None,
        )
        with self.assertRaisesRegex(ValueError, "--hf-revision is required"):
            prepare_s1_s4.resolve_input_file(ns)

    def test_cli_offline_insufficient_rows_and_negative_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small = root / "small.jsonl"
            small.write_text(
                json.dumps({"prompt": "hi", "response": "hello"}) + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(WORKLOADS_DIR / "prepare_s1_s4.py"),
                    "--input",
                    str(small),
                    "--out",
                    str(root / "out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("insufficient usable rows", proc.stderr)

            proc_neg = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(WORKLOADS_DIR / "prepare_s1_s4.py"),
                    "--input",
                    str(small),
                    "--out",
                    str(root / "out2"),
                    "--s1-train",
                    "-2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_neg.returncode, 2)
            self.assertIn("train_count", proc_neg.stderr)


class TestPureLossAndTokenizerRules(unittest.TestCase):
    def test_pure_masked_nll_exact_cancellation_free_and_masked_nan_safe(self) -> None:
        logits = [
            [float("nan"), 0.0, 0.0],  # masked out (must not contaminate)
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ]
        targets = [0, 2, 0]
        mask = [0, 1, 1]
        total_nll, count = eval_heldout.compute_masked_nll_pure(logits, targets, mask)
        expected = (math.log(math.exp(1.0) + math.exp(2.0) + math.exp(3.0)) - 3.0) + math.log(3.0)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(total_nll, expected, places=12)

        # Catastrophic cancellation regression: [[1e20, 1e20]] target 0 => log(2).
        nll_big, cnt_big = eval_heldout.compute_masked_nll_pure([[1e20, 1e20]], [0], [1])
        self.assertEqual(cnt_big, 1)
        self.assertAlmostEqual(nll_big, math.log(2.0), places=14)

        # Supervised NaN rejected.
        with self.assertRaisesRegex(ValueError, "non-finite"):
            eval_heldout.compute_masked_nll_pure([[float("nan"), 0.0]], [0], [1])

    def test_sft_example_truncation_masking_and_row_validation(self) -> None:
        ex = eval_heldout.sft_example_from_tokens([10, 11, 12], [20, 21, 22], max_len=16)
        self.assertEqual(ex, ([10, 11, 12, 20, 21], [11, 12, 20, 21, 22], [0, 0, 1, 1, 1]))

        trunc = eval_heldout.sft_example_from_tokens([10, 11, 12], [20, 21, 22], max_len=4)
        self.assertEqual(trunc, ([10, 11, 12, 20], [11, 12, 20, 21], [0, 0, 1, 1]))

        dropped = eval_heldout.sft_example_from_tokens([10, 11, 12, 13, 14], [20], max_len=4)
        self.assertIsNone(dropped)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_row in (
                {"prompt": "hi", "response": None},
                {"prompt": None, "response": "hi"},
                {"prompt": "hi", "response": "   "},
                {"prompt": "   ", "response": "hi"},
                {"prompt": ["hi"], "response": "ok"},
            ):
                fp = root / "bad.jsonl"
                fp.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    eval_heldout.load_sft_rows(fp)

    def test_plain_vocab_markers_template_fallback_and_declared_eos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Plain vocab WITH ChatML markers encodes markers atomically.
            chatml_dir = root / "chatml"
            chatml_dir.mkdir()
            _write_plain_vocab_tokenizer(chatml_dir, include_chatml=True)
            bundle = eval_heldout.load_tokenizer_bundle(chatml_dir)
            self.assertEqual(bundle["detected_template"], "ChatML")
            enc = bundle["encode"]("<|im_start|>user\nalpha beta<|im_end|>\n<|im_start|>assistant\n", False)
            self.assertEqual(enc, [4, 6, 13, 14, 5, 4, 7])

            # Plain vocab WITHOUT ChatML markers fails closed unless fallback is allowed.
            no_tpl_dir = root / "notpl"
            no_tpl_dir.mkdir()
            _write_plain_vocab_tokenizer(no_tpl_dir, include_chatml=False)
            bundle_none = eval_heldout.load_tokenizer_bundle(no_tpl_dir)
            self.assertIsNone(bundle_none["detected_template"])
            with self.assertRaisesRegex(ValueError, "unsupported chat template"):
                eval_heldout.build_sft_example(
                    bundle_none, "alpha", "beta", None, max_len=32, use_chat_template=True
                )
            fb_ex = eval_heldout.build_sft_example(
                bundle_none,
                "alpha",
                "beta",
                None,
                max_len=128,
                use_chat_template=True,
                allow_chatml_fallback=True,
            )
            self.assertIsNotNone(fb_ex)

            # Empty content tokens produce None (no stop-only supervision).
            empty_tok_bundle = dict(bundle)
            empty_tok_bundle["encode"] = lambda text, add_special_tokens=False: (
                [4, 6] if "<|im_start|>" in text else []
            )
            self.assertIsNone(
                eval_heldout.build_sft_example(
                    empty_tok_bundle, "alpha", "beta", None, max_len=32
                )
            )

            # Declared custom EOS honored; missing EOS stays None (never guessed as 2).
            custom_eos_dir = root / "custom_eos"
            custom_eos_dir.mkdir()
            (custom_eos_dir / "tokenizer.json").write_text(
                json.dumps({"model": {"vocab": {"<pad>": 0, "alpha": 1, "<custom_eos>": 42}}}),
                encoding="utf-8",
            )
            (custom_eos_dir / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<custom_eos>"}),
                encoding="utf-8",
            )
            custom_bundle = eval_heldout.load_tokenizer_bundle(custom_eos_dir)
            self.assertEqual(custom_bundle["eos_token_id"], 42)

            no_eos_dir = root / "no_eos"
            no_eos_dir.mkdir()
            (no_eos_dir / "tokenizer.json").write_text(
                json.dumps({"model": {"vocab": {"<pad>": 0, "alpha": 1, "beta": 2}}}),
                encoding="utf-8",
            )
            no_eos_bundle = eval_heldout.load_tokenizer_bundle(no_eos_dir)
            self.assertIsNone(no_eos_bundle["eos_token_id"])
            self.assertIsNone(no_eos_bundle["bos_token_id"])

    def test_chatml_requires_atomic_encoding_and_bounds(self) -> None:
        # Vocabulary contains markers, but encoder splits them -> must NOT detect ChatML.
        vocab = {"<|im_start|>": 4, "<|im_end|>": 5}
        detected = eval_heldout.detect_chat_template(
            vocab,
            has_hf_tokenizer=True,
            encode_fn=lambda text, add_special_tokens=False: [9, 10],
        )
        self.assertIsNone(detected)

        # Bad eval bounds fail before loading model.
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "d.jsonl"
            data.write_text('{"prompt":"a","response":"b"}\n', encoding="utf-8")
            for kwargs in (
                {"seq_len": 1},
                {"batch_size": 0},
                {"max_samples": 0},
                {"max_samples": -1},
            ):
                with self.assertRaises(ValueError):
                    eval_heldout.evaluate_heldout(Path(tmp), data, **kwargs)


@unittest.skipUnless(HAS_TORCH_STACK, "requires torch, transformers, peft, tokenizers, safetensors")
class TestEvalHeldoutWithSyntheticLlama(unittest.TestCase):
    def _build_synthetic_model_dir(self, root: Path) -> tuple[Path, list[dict[str, Any]]]:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import LlamaConfig, LlamaForCausalLM

        vocab_tokens = [
            "<pad>",
            "<s>",
            "</s>",
            "<unk>",
            "<|im_start|>",
            "<|im_end|>",
            "system",
            "user",
            "assistant",
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "zeta",
            "eta",
            "theta",
            "iota",
            "kappa",
            "lambda",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "cat",
            "dog",
        ]
        vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.pre_tokenizer = WhitespaceSplit()
        tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])

        model_dir = root / "tiny_llama"
        model_dir.mkdir(parents=True, exist_ok=True)
        tok.save(str(model_dir / "tokenizer.json"))

        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=vocab["<|im_start|>"],
            eos_token_id=vocab["<|im_end|>"],
            pad_token_id=vocab["<pad>"],
        )
        model = LlamaForCausalLM(config)
        model.eval()
        model.save_pretrained(str(model_dir), safe_serialization=True)

        rows = [
            {"prompt": "alpha beta", "response": "gamma delta epsilon", "system": None},
            {"prompt": "zeta eta theta", "response": "iota kappa", "system": "one two"},
            {"prompt": "cat dog", "response": "three four five six", "system": None},
            {"prompt": "seven eight", "response": "nine ten lambda", "system": None},
            {"prompt": "alpha gamma", "response": "beta delta eta", "system": "three"},
            {"prompt": "dog cat alpha", "response": "one five nine", "system": None},
        ]
        return model_dir, rows

    def test_padding_truncation_disabled_and_post_processor_ignored(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from tokenizers.processors import TemplateProcessing

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vocab = {
                "<pad>": 0,
                "<s>": 1,
                "</s>": 2,
                "<unk>": 3,
                "<|im_start|>": 4,
                "<|im_end|>": 5,
                "system": 6,
                "user": 7,
                "assistant": 8,
                "alpha": 9,
                "beta": 10,
            }
            tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
            tok.pre_tokenizer = WhitespaceSplit()
            tok.add_special_tokens(["<|im_start|>", "<|im_end|>"])
            tok.enable_padding(pad_id=0, pad_token="<pad>", length=32)
            tok.enable_truncation(max_length=4)
            tok.post_processor = TemplateProcessing(
                single="$A </s>",
                special_tokens=[("</s>", 2)],
            )
            tok.save(str(root / "tokenizer.json"))

            bundle = eval_heldout.load_tokenizer_bundle(root)
            ex = eval_heldout.build_sft_example(
                bundle, "alpha beta alpha beta", "beta", None, max_len=64
            )
            assert ex is not None
            inp, tgt, msk = ex
            # No padding (0), no premature truncation at 4, and no trailing </s> (2) before response.
            self.assertNotIn(0, inp)
            self.assertNotIn(2, inp)
            self.assertGreater(len(inp), 4)
            self.assertEqual(tgt[-1], 5)
            self.assertEqual(sum(msk), 2)

    def test_masked_nll_torch_precision_masked_nan_and_overflow_ppl(self) -> None:
        import torch

        # Masked NaN must not contaminate, and [0.0, -18.0] must match float64 pure ref.
        logits = torch.tensor(
            [[[float("nan"), 0.0], [0.0, -18.0]]],
            dtype=torch.float32,
        )
        targets = torch.tensor([[0, 0]], dtype=torch.long)
        mask = torch.tensor([[0, 1]], dtype=torch.long)
        nll, count = eval_heldout.compute_masked_nll_torch(logits, targets, mask)
        ref_nll, ref_count = eval_heldout.compute_masked_nll_pure(
            [[0.0, 0.0], [0.0, -18.0]], [0, 0], [0, 1]
        )
        self.assertEqual(count, ref_count)
        self.assertGreater(nll, 0.0)
        self.assertAlmostEqual(nll, ref_nll, places=12)

        # Supervised NaN rejected.
        with self.assertRaisesRegex(ValueError, "non-finite"):
            eval_heldout.compute_masked_nll_torch(
                logits, targets, torch.tensor([[1, 1]], dtype=torch.long)
            )

        # Extreme finite loss causes perplexity overflow -> None + perplexity_overflow=True.
        class _HugeLossModel:
            def __init__(self) -> None:
                self.saw_use_cache_false = False

            def eval(self) -> None:
                pass

            def __call__(self, input_ids: Any, attention_mask: Any, use_cache: bool = True) -> Any:
                self.saw_use_cache_false = use_cache is False
                bsz, seq_len = input_ids.shape
                out = torch.zeros((bsz, seq_len, 4), dtype=torch.float32)
                out[:, :, 0] = -800.0
                out[:, :, 1] = 0.0

                class _Out:
                    logits = out

                return _Out()

        dummy = _HugeLossModel()
        res = eval_heldout.evaluate_examples(
            dummy,
            [([1, 2, 3], [0, 0, 0], [0, 0, 1])],
            device="cpu",
            dtype_name="f32",
        )
        self.assertTrue(dummy.saw_use_cache_false)
        self.assertIsNone(res["perplexity"])
        self.assertTrue(res["perplexity_overflow"])
        self.assertTrue(math.isfinite(res["mean_loss"]))
        json.dumps(res, allow_nan=False)

    def test_eval_loss_matches_direct_pytorch_cross_entropy_and_batches(self) -> None:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root)
            data_path = root / "heldout.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)

            res_b1 = eval_heldout.evaluate_heldout(
                model_dir, data_path, seq_len=64, batch_size=1, dtype_name="f32", device_name="cpu"
            )
            res_b4 = eval_heldout.evaluate_heldout(
                model_dir, data_path, seq_len=64, batch_size=4, dtype_name="f32", device_name="cpu"
            )

            bundle = eval_heldout.load_tokenizer_bundle(model_dir)
            ref_model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
            ref_model.eval()

            all_logits_flat = []
            all_labels_flat = []
            pure_nll = 0.0
            pure_tokens = 0
            with torch.no_grad():
                for row in rows:
                    ex = eval_heldout.build_sft_example(
                        bundle, row["prompt"], row["response"], row["system"], max_len=64
                    )
                    assert ex is not None
                    inp, tgt, msk = ex
                    logits = ref_model(input_ids=torch.tensor([inp], dtype=torch.long)).logits[0]
                    labels = [t if m == 1 else -100 for t, m in zip(tgt, msk)]
                    all_logits_flat.append(logits.double())
                    all_labels_flat.append(torch.tensor(labels, dtype=torch.long))
                    nll_i, tok_i = eval_heldout.compute_masked_nll_pure(
                        logits.double().tolist(), tgt, msk
                    )
                    pure_nll += nll_i
                    pure_tokens += tok_i

            cat_logits = torch.cat(all_logits_flat, dim=0)
            cat_labels = torch.cat(all_labels_flat, dim=0)
            expected_loss = F.cross_entropy(
                cat_logits, cat_labels, ignore_index=-100, reduction="mean"
            ).item()

            self.assertEqual(res_b1["examples_evaluated"], len(rows))
            self.assertEqual(res_b1["response_tokens"], pure_tokens)
            self.assertAlmostEqual(res_b1["mean_loss"], expected_loss, places=10)
            self.assertAlmostEqual(res_b1["mean_loss"], pure_nll / pure_tokens, places=10)
            self.assertAlmostEqual(res_b4["mean_loss"], expected_loss, places=5)
            self.assertFalse(res_b1["perplexity_overflow"])
            self.assertAlmostEqual(res_b1["perplexity"], math.exp(res_b1["mean_loss"]), places=12)
            self.assertFalse(res_b1["chat_template_fallback"])
            self.assertEqual(res_b1["detected_template"], "ChatML")
            self.assertEqual(len(res_b1["model_sha256"]), 64)
            self.assertEqual(len(res_b1["tokenizer_sha256"]), 64)
            self.assertEqual(res_b1["bos_token_id"], 4)
            self.assertEqual(res_b1["eos_token_id"], 5)
            self.assertEqual(res_b1["stop_token_id"], 5)

    def test_native_adapter_safety_rslora_and_transactional_merge(self) -> None:
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            class _NonLinear(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.ones((4, 4)))

            class _ToyModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.a = torch.nn.Linear(4, 4, bias=False)
                    self.b = torch.nn.Linear(4, 4, bias=False)
                    self.custom = _NonLinear()
                    with torch.no_grad():
                        self.a.weight.copy_(torch.eye(4))
                        self.b.weight.copy_(torch.eye(4))

            # rsLoRA scaling: alpha / sqrt(rank).
            model = _ToyModel()
            rslora_file = root / "rslora.safetensors"
            a_mat = torch.ones((4, 4), dtype=torch.float32)
            b_mat = torch.ones((4, 4), dtype=torch.float32)
            save_file(
                {"a.lora_A.weight": a_mat, "a.lora_B.weight": b_mat},
                str(rslora_file),
                metadata={"rank": "4", "alpha": "8.0", "scaling_mode": "rslora"},
            )
            info = eval_heldout.apply_ferrotensor_lora(model, rslora_file)
            self.assertEqual(info["scaling_mode"], "rslora")
            expected_delta = (b_mat.t() @ a_mat.t()) * (8.0 / math.sqrt(4.0))
            self.assertTrue(torch.allclose(model.a.weight, torch.eye(4) + expected_delta))

            # Zero-rank rejected.
            zero_file = root / "zero.safetensors"
            save_file(
                {
                    "a.lora_A.weight": torch.zeros((4, 0)),
                    "a.lora_B.weight": torch.zeros((0, 4)),
                },
                str(zero_file),
                metadata={"alpha": "4.0"},
            )
            with self.assertRaisesRegex(ValueError, "positive"):
                eval_heldout.apply_ferrotensor_lora(_ToyModel(), zero_file)

            # Non-finite alpha and unknown scaling_mode rejected.
            nan_alpha_file = root / "nan_alpha.safetensors"
            save_file(
                {"a.lora_A.weight": a_mat, "a.lora_B.weight": b_mat},
                str(nan_alpha_file),
                metadata={"rank": "4", "alpha": "nan"},
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                eval_heldout.apply_ferrotensor_lora(_ToyModel(), nan_alpha_file)

            bad_mode_file = root / "bad_mode.safetensors"
            save_file(
                {"a.lora_A.weight": a_mat, "a.lora_B.weight": b_mat},
                str(bad_mode_file),
                metadata={"rank": "4", "alpha": "4.0", "scaling_mode": "unknown"},
            )
            with self.assertRaisesRegex(ValueError, "scaling_mode"):
                eval_heldout.apply_ferrotensor_lora(_ToyModel(), bad_mode_file)

            # Non-torch.nn.Linear rejected.
            custom_file = root / "custom.safetensors"
            save_file(
                {"custom.lora_A.weight": a_mat, "custom.lora_B.weight": b_mat},
                str(custom_file),
                metadata={"rank": "4", "alpha": "4.0"},
            )
            with self.assertRaisesRegex(ValueError, "torch.nn.Linear"):
                eval_heldout.apply_ferrotensor_lora(_ToyModel(), custom_file)

            # Transactional merge: failing 2nd target leaves 1st target untouched.
            tx_model = _ToyModel()
            before_a = tx_model.a.weight.detach().clone()
            tx_file = root / "tx.safetensors"
            save_file(
                {
                    "a.lora_A.weight": a_mat,
                    "a.lora_B.weight": b_mat,
                    "custom.lora_A.weight": a_mat.clone(),
                    "custom.lora_B.weight": b_mat.clone(),
                },
                str(tx_file),
                metadata={"rank": "4", "alpha": "4.0"},
            )
            with self.assertRaises(ValueError):
                eval_heldout.apply_ferrotensor_lora(tx_model, tx_file)
            self.assertTrue(torch.equal(tx_model.a.weight, before_a))

    def test_peft_and_ferrotensor_native_adapters_score_identically_f32_and_bf16(self) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import save_file
        from transformers import AutoModelForCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root)
            data_path = root / "heldout.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)

            base = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
            lora_cfg = LoraConfig(
                r=4,
                lora_alpha=8,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(base, lora_cfg)
            torch.manual_seed(7)
            ft_tensors: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for name, param in peft_model.named_parameters():
                    if ".lora_A." in name or ".lora_B." in name:
                        param.copy_(torch.randn_like(param) * 0.25)
                        stripped = name.removeprefix("base_model.model.").replace(
                            ".default.weight", ".weight"
                        )
                        ft_tensors[stripped] = param.detach().cpu().t().contiguous()

            peft_dir = root / "peft_adapter"
            peft_model.save_pretrained(str(peft_dir))

            ft_file = root / "lora_adapters.safetensors"
            save_file(
                ft_tensors,
                str(ft_file),
                metadata={
                    "format": "ferrotensor-lora",
                    "rank": "4",
                    "alpha": "8.0",
                    "target_modules": "q_proj,v_proj",
                },
            )

            base_res = eval_heldout.evaluate_heldout(
                model_dir, data_path, seq_len=64, dtype_name="f32", device_name="cpu"
            )
            peft_res = eval_heldout.evaluate_heldout(
                model_dir,
                data_path,
                adapter_path=peft_dir,
                seq_len=64,
                dtype_name="f32",
                device_name="cpu",
            )
            ft_res = eval_heldout.evaluate_heldout(
                model_dir,
                data_path,
                adapter_path=ft_file,
                seq_len=64,
                dtype_name="f32",
                device_name="cpu",
            )

            self.assertEqual(peft_res["adapter_kind"], "peft")
            self.assertEqual(ft_res["adapter_kind"], "ferrotensor")
            self.assertEqual(peft_res["adapter_merge_dtype"], "f32")
            self.assertEqual(ft_res["adapter_merge_dtype"], "f32")
            self.assertEqual(peft_res["adapter_scaling_mode"], "lora")
            self.assertEqual(ft_res["adapter_scaling_mode"], "lora")
            self.assertEqual(len(peft_res["adapter_sha256"]), 64)
            self.assertEqual(len(ft_res["adapter_sha256"]), 64)
            self.assertGreater(abs(peft_res["mean_loss"] - base_res["mean_loss"]), 1e-3)
            self.assertAlmostEqual(peft_res["mean_loss"], ft_res["mean_loss"], places=6)
            self.assertEqual(peft_res["response_tokens"], ft_res["response_tokens"])

            # Common FP32 merge policy also keeps PEFT and native identical in bf16.
            peft_bf16 = eval_heldout.evaluate_heldout(
                model_dir,
                data_path,
                adapter_path=peft_dir,
                seq_len=64,
                dtype_name="bf16",
                device_name="cpu",
            )
            ft_bf16 = eval_heldout.evaluate_heldout(
                model_dir,
                data_path,
                adapter_path=ft_file,
                seq_len=64,
                dtype_name="bf16",
                device_name="cpu",
            )
            self.assertAlmostEqual(peft_bf16["mean_loss"], ft_bf16["mean_loss"], places=5)

            # Verify CLI end-to-end with --json and --out, and prepare_s1_s4 token counts.
            out_json = root / "eval_out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WORKLOADS_DIR / "eval_heldout.py"),
                    "--model",
                    str(model_dir),
                    "--adapter",
                    str(peft_dir),
                    "--data",
                    str(data_path),
                    "--seq-len",
                    "64",
                    "--device",
                    "cpu",
                    "--json",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertAlmostEqual(cli_payload["mean_loss"], peft_res["mean_loss"], places=6)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), cli_payload)

            prep_out = root / "prep"
            specs = {"S1": {"train": 2, "heldout": 4, "max_chars": None, "seq_len": 64}}
            manifest = prepare_s1_s4.prepare_workloads(
                data_path, prep_out, specs, seed=0, tokenizer_path=model_dir
            )
            held_eval = eval_heldout.evaluate_heldout(
                model_dir,
                prep_out / "s1" / "heldout.jsonl",
                seq_len=64,
                dtype_name="f32",
                device_name="cpu",
            )
            self.assertEqual(
                manifest["workloads"]["S1"]["heldout"]["effective_response_tokens"],
                held_eval["response_tokens"],
            )


if __name__ == "__main__":
    unittest.main()
