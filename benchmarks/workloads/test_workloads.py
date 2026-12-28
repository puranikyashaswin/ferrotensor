#!/usr/bin/env python3
"""Unit tests for prepare_s1_s4.py and eval_heldout.py.

Pure-stdlib tests run everywhere (including `python3 -I`). Tokenizer, PyTorch,
PEFT, and `ferrotensor eval` parity tests run offline on synthetic tiny models
when the corresponding packages and binary are present.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

WORKLOADS_DIR = Path(__file__).resolve().parent
BENCH_DIR = WORKLOADS_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))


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

HAS_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
HAS_TORCH_STACK = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("torch", "transformers", "peft", "tokenizers", "safetensors")
)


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
        if not row or not all(math.isfinite(v) for v in row):
            raise ValueError("non-finite logits at supervised response position")
        max_logit = max(row)
        nll_i = (max_logit - row[target]) + math.log(math.fsum(math.exp(v - max_logit) for v in row))
        if not math.isfinite(nll_i):
            raise ValueError("non-finite supervised cross-entropy")
        total_nll += nll_i
        if not math.isfinite(total_nll):
            raise ValueError("non-finite accumulated cross-entropy")
        total_tokens += 1
    return total_nll, total_tokens


def _require_ferrotensor_bin(testcase: unittest.TestCase) -> str:
    try:
        return eval_heldout.resolve_ferrotensor_bin()
    except RuntimeError as exc:
        if os.environ.get("FERROTENSOR_REQUIRE_CLI_PARITY") == "1":
            testcase.fail(f"FERROTENSOR_REQUIRE_CLI_PARITY=1 but {exc}")
        testcase.skipTest(str(exc))
        raise AssertionError("unreachable")


def _write_alpaca_fixture(path: Path, count: int = 2300) -> list[dict[str, Any]]:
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


class TestPrepareS1S4(unittest.TestCase):
    def test_deterministic_seed0_splits_and_sha256_stability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "alpaca.json"
            raw_rows = _write_alpaca_fixture(fixture, count=2350)

            out_a, out_b = root / "out_a", root / "out_b"
            m_a = prepare_s1_s4.prepare_workloads(fixture, out_a, prepare_s1_s4.DEFAULT_SPECS, seed=0)
            m_b = prepare_s1_s4.prepare_workloads(fixture, out_b, prepare_s1_s4.DEFAULT_SPECS, seed=0)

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
                    self.assertEqual((out_a / sub / split).read_bytes(), (out_b / sub / split).read_bytes())
                train_rows = prepare_s1_s4.load_raw_rows(out_a / sub / "train.jsonl")
                held_rows = prepare_s1_s4.load_raw_rows(out_a / sub / "heldout.jsonl")
                self.assertIsNone(prepare_s1_s4.check_split_disjointness(train_rows, held_rows, label=wid))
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
            self.assertEqual(prepare_s1_s4.load_raw_rows(out_a / "s2" / "heldout.jsonl"), expected_s2[:64])
            self.assertEqual(prepare_s1_s4.load_raw_rows(out_a / "s2" / "train.jsonl"), expected_s2[64:2064])

    def test_fault1_prepare_subset_preserves_existing_workloads_and_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "data.jsonl"
            src.write_text(
                "\n".join(json.dumps({"prompt": f"p{i}", "response": f"r{i}", "system": None}) for i in range(40))
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "workloads"
            s12 = {
                "S1": {"train": 6, "heldout": 2, "max_chars": None, "seq_len": 64},
                "S2": {"train": 6, "heldout": 2, "max_chars": 500, "seq_len": 64},
            }
            prepare_s1_s4.prepare_workloads(src, out_dir, s12, seed=0)
            s1_before = (out_dir / "s1" / "train.jsonl").read_bytes()
            s2_before = (out_dir / "s2" / "train.jsonl").read_bytes()
            keep_file = out_dir / "runs" / "keep.json"
            keep_file.parent.mkdir(parents=True, exist_ok=True)
            keep_file.write_text('{"ok": true}\n', encoding="utf-8")

            s4 = {"S4": {"train": 6, "heldout": 2, "max_chars": None, "seq_len": 64}}
            manifest = prepare_s1_s4.prepare_workloads(src, out_dir, s4, seed=0)

            self.assertEqual((out_dir / "s1" / "train.jsonl").read_bytes(), s1_before)
            self.assertEqual((out_dir / "s2" / "train.jsonl").read_bytes(), s2_before)
            self.assertTrue((out_dir / "s4" / "train.jsonl").is_file())
            self.assertEqual(keep_file.read_text(encoding="utf-8"), '{"ok": true}\n')
            self.assertEqual(set(manifest["workloads"]), {"S1", "S2", "S4"})
            self.assertEqual(
                prepare_s1_s4.verify_manifest(out_dir / "manifest.json", expected_workloads={"S1", "S2", "S4"}),
                [],
            )

    def test_prepare_subset_rejects_mismatched_seed_or_input_instead_of_dropping_s1_s2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "data_a.jsonl"
            src_b = root / "data_b.jsonl"
            src_a.write_text(
                "\n".join(json.dumps({"prompt": f"pa{i}", "response": f"ra{i}", "system": None}) for i in range(40))
                + "\n",
                encoding="utf-8",
            )
            src_b.write_text(
                "\n".join(json.dumps({"prompt": f"pb{i}", "response": f"rb{i}", "system": None}) for i in range(40))
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "workloads"
            s12 = {
                "S1": {"train": 6, "heldout": 2, "max_chars": None, "seq_len": 64},
                "S2": {"train": 6, "heldout": 2, "max_chars": 500, "seq_len": 64},
            }
            s4 = {"S4": {"train": 6, "heldout": 2, "max_chars": None, "seq_len": 64}}
            prepare_s1_s4.prepare_workloads(src_a, out_dir, s12, seed=0)
            manifest_before = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

            with self.assertRaisesRegex(ValueError, "seed"):
                prepare_s1_s4.prepare_workloads(src_a, out_dir, s4, seed=7)
            self.assertEqual(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")), manifest_before)

            with self.assertRaisesRegex(ValueError, "input"):
                prepare_s1_s4.prepare_workloads(src_b, out_dir, s4, seed=0)
            self.assertEqual(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")), manifest_before)

            # Regenerating all tracked workloads with a new seed leaves zero untouched entries and succeeds.
            rebuilt = prepare_s1_s4.prepare_workloads(src_a, out_dir, s12, seed=7)
            self.assertEqual(rebuilt["seed"], 7)
            self.assertEqual(set(rebuilt["workloads"]), {"S1", "S2"})

    def test_overlap_rejection_and_positive_bounds(self) -> None:
        dup_rows = [
            {"prompt": "same", "response": "ans", "system": None},
            {"prompt": "same", "response": "ans", "system": None},
            {"prompt": "other", "response": "ans2", "system": None},
        ]
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_s1_s4.build_split(dup_rows, train_count=2, heldout_count=1, seed=0)

        valid_rows = [{"prompt": f"p{i}", "response": f"r{i}", "system": None} for i in range(10)]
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
                {"prompt": "line1\u2028line2\u2029line3", "response": "ans\u2028ok\u2029end", "system": "sys\u2028note"},
                {"prompt": "plain", "response": "resp", "system": None},
            ]
            jsonl_path = root / "unicode.jsonl"
            prepare_s1_s4.write_jsonl(jsonl_path, rows)
            self.assertEqual(prepare_s1_s4.load_raw_rows(jsonl_path), rows)
            self.assertEqual(eval_heldout.load_sft_rows(jsonl_path), rows)

            dup_path = root / "dup.jsonl"
            dup_path.write_text('{"prompt": "a", "prompt": "b", "response": "c"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate JSON object member"):
                prepare_s1_s4.load_raw_rows(dup_path)
            with self.assertRaisesRegex(ValueError, "duplicate JSON object member"):
                eval_heldout.load_sft_rows(dup_path)

            with self.assertRaisesRegex(ValueError, "row 2: .*'input'"):
                prepare_s1_s4.normalize_rows(
                    [{"instruction": "ok", "input": None, "output": "yes"}, {"instruction": "bad", "input": ["a"], "output": "no"}]
                )
            with self.assertRaisesRegex(ValueError, "row 1: .*'system'"):
                prepare_s1_s4.normalize_rows([{"prompt": "p", "response": "r", "system": 123}])

    def test_jsonl_input_preserves_system_field(self) -> None:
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
                for i in range(40)
            ]
            fixture.write_text("\n".join(lines) + "\n", encoding="utf-8")
            specs = {"S1": {"train": 16, "heldout": 8, "max_chars": None, "seq_len": 128}}
            out_dir = root / "out"
            prepare_s1_s4.prepare_workloads(fixture, out_dir, specs, seed=0)
            rows = prepare_s1_s4.load_raw_rows(out_dir / "s1" / "train.jsonl")
            self.assertTrue(any(r["system"] == "Be concise." for r in rows))
            self.assertTrue(any(r["system"] is None for r in rows))
            self.assertEqual(prepare_s1_s4.verify_manifest(out_dir / "manifest.json"), [])

    def test_verify_manifest_strict_checks_and_no_traceback_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "small.jsonl"
            fixture.write_text(
                "\n".join(json.dumps({"prompt": f"p{i}", "response": f"r{i}", "system": None}) for i in range(10))
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "out"
            specs = {"S1": {"train": 4, "heldout": 2, "max_chars": None, "seq_len": 64}}
            prepare_s1_s4.prepare_workloads(fixture, out_dir, specs, seed=0)
            manifest_path = out_dir / "manifest.json"
            self.assertEqual(prepare_s1_s4.verify_manifest(manifest_path), [])

            target = out_dir / "s1" / "heldout.jsonl"
            orig_bytes = target.read_bytes()
            target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertTrue(any("sha256 mismatch" in e for e in prepare_s1_s4.verify_manifest(manifest_path)))
            target.write_bytes(orig_bytes)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            same_manifest = json.loads(json.dumps(manifest))
            same_manifest["workloads"]["S1"]["heldout"] = dict(same_manifest["workloads"]["S1"]["train"])
            same_path = out_dir / "same.json"
            same_path.write_text(json.dumps(same_manifest), encoding="utf-8")
            self.assertTrue(any("distinct" in e or "same file" in e for e in prepare_s1_s4.verify_manifest(same_path)))

            empty_manifest = json.loads(json.dumps(manifest))
            empty_manifest["workloads"] = {}
            empty_path = out_dir / "empty.json"
            empty_path.write_text(json.dumps(empty_manifest), encoding="utf-8")
            self.assertTrue(any("non-empty JSON object" in e for e in prepare_s1_s4.verify_manifest(empty_path)))

            self.assertTrue(any("mismatch" in e for e in prepare_s1_s4.verify_manifest(manifest_path, expected_workloads={"S1", "S2"})))
            self.assertTrue(any("sha256 mismatch" in e for e in prepare_s1_s4.verify_manifest(manifest_path, expected_digest="0" * 64)))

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
            ov_path = ov_dir / "manifest.json"
            ov_path.write_text(json.dumps(ov_manifest), encoding="utf-8")
            self.assertTrue(any("overlap" in e for e in prepare_s1_s4.verify_manifest(ov_path)))

            trav_manifest = json.loads(json.dumps(manifest))
            trav_manifest["workloads"]["S1"]["heldout"]["path"] = "../outside.jsonl"
            trav_path = out_dir / "trav.json"
            trav_path.write_text(json.dumps(trav_manifest), encoding="utf-8")
            self.assertTrue(any("escape" in e for e in prepare_s1_s4.verify_manifest(trav_path)))

            trunc_path = out_dir / "trunc.json"
            trunc_path.write_text("{bad json", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(WORKLOADS_DIR / "prepare_s1_s4.py"), "--verify", str(trunc_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("ERROR:", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_in_place_generation_preserves_existing_dir_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "data.jsonl"
            fixture.write_text(
                "\n".join(json.dumps({"prompt": f"p{i}", "response": f"r{i}", "system": None}) for i in range(10))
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

    def test_pinned_hf_defaults_and_cli_bounds(self) -> None:
        self.assertEqual(prepare_s1_s4.DEFAULT_HF_DATASET, "yahma/alpaca-cleaned")
        self.assertEqual(prepare_s1_s4.DEFAULT_HF_REVISION, "12567cab")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            small = root / "small.jsonl"
            small.write_text(json.dumps({"prompt": "hi", "response": "hello"}) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-I", str(WORKLOADS_DIR / "prepare_s1_s4.py"), "--input", str(small), "--out", str(root / "out")],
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
                    "--seed",
                    "-1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_neg.returncode, 2)
            self.assertIn("seed", proc_neg.stderr)


class TestPureLossAndFormattingRules(unittest.TestCase):
    def test_pure_masked_nll_exact_cancellation_free_and_masked_nan_safe(self) -> None:
        logits = [[float("nan"), 0.0, 0.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
        total_nll, count = compute_masked_nll_pure(logits, [0, 2, 0], [0, 1, 1])
        expected = (math.log(math.exp(1.0) + math.exp(2.0) + math.exp(3.0)) - 3.0) + math.log(3.0)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(total_nll, expected, places=12)

        nll_big, cnt_big = compute_masked_nll_pure([[1e20, 1e20]], [0], [1])
        self.assertEqual(cnt_big, 1)
        self.assertAlmostEqual(nll_big, math.log(2.0), places=14)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            compute_masked_nll_pure([[float("nan"), 0.0]], [0], [1])

    def test_sft_example_truncation_masking_and_row_validation(self) -> None:
        self.assertEqual(
            eval_heldout.sft_example_from_tokens([10, 11, 12], [20, 21, 22], max_len=16),
            ([10, 11, 12, 20, 21], [11, 12, 20, 21, 22], [0, 0, 1, 1, 1]),
        )
        self.assertEqual(
            eval_heldout.sft_example_from_tokens([10, 11, 12], [20, 21, 22], max_len=4),
            ([10, 11, 12, 20], [11, 12, 20, 21], [0, 0, 1, 1]),
        )
        self.assertIsNone(eval_heldout.sft_example_from_tokens([10, 11, 12, 13, 14], [20], max_len=4))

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

    def test_chat_template_detection_and_bounds(self) -> None:
        chatml_vocab = {"<|im_start|>": 4, "<|im_end|>": 5}
        self.assertEqual(
            eval_heldout.detect_chat_template(chatml_vocab, lambda text, add_special_tokens=False: [9, 10]),
            "ChatML",
        )
        llama3_vocab = {
            "<|begin_of_text|>": 1,
            "<|start_header_id|>": 2,
            "<|end_header_id|>": 3,
            "<|eot_id|>": 4,
        }
        self.assertIsNone(
            eval_heldout.detect_chat_template(llama3_vocab, lambda text, add_special_tokens=False: [9, 10])
        )

        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "d.jsonl"
            data.write_text('{"prompt":"a","response":"b"}\n', encoding="utf-8")
            for kwargs in ({"seq_len": 1}, {"batch_size": 0}, {"max_samples": 0}, {"max_samples": -1}):
                with self.assertRaises(ValueError):
                    eval_heldout.evaluate_heldout(Path(tmp), data, **kwargs)


@unittest.skipUnless(HAS_TOKENIZERS, "requires tokenizers")
class TestTokenizerRules(unittest.TestCase):
    def test_fault3_bpe_tokenizer_without_model_type_applies_bpe_merges(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok = Tokenizer(
                BPE(
                    vocab={"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "ab": 5, "cd": 6},
                    merges=[("a", "b"), ("c", "d")],
                )
            )
            tok_path = root / "tokenizer.json"
            tok.save(str(tok_path))
            raw = json.loads(tok_path.read_text(encoding="utf-8"))
            raw["model"].pop("type", None)
            tok_path.write_text(json.dumps(raw), encoding="utf-8")

            bundle = eval_heldout.load_tokenizer_bundle(root)
            self.assertEqual(bundle["encode"]("abcd", False), [5, 6])

    def test_tokenizer_template_fallback_declared_eos_and_no_manual_bos(self) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_vocab = {
                "<|endoftext|>": 0,
                "<unk>": 1,
                "user": 2,
                "assistant": 3,
                "alpha": 4,
                "beta": 5,
                "<custom_eos>": 6,
            }
            tok = Tokenizer(WordLevel(vocab=base_vocab, unk_token="<unk>"))
            tok.pre_tokenizer = WhitespaceSplit()
            no_tpl_dir = root / "notpl"
            no_tpl_dir.mkdir()
            tok.save(str(no_tpl_dir / "tokenizer.json"))
            (no_tpl_dir / "tokenizer_config.json").write_text(
                json.dumps({"bos_token": "<|endoftext|>", "eos_token": "<custom_eos>"}),
                encoding="utf-8",
            )

            bundle = eval_heldout.load_tokenizer_bundle(no_tpl_dir)
            self.assertIsNone(bundle["detected_template"])
            self.assertEqual(bundle["bos_token_id"], 0)
            self.assertEqual(bundle["eos_token_id"], 6)
            with self.assertRaisesRegex(ValueError, "unsupported chat template"):
                eval_heldout.build_sft_example(bundle, "alpha", "beta", None, max_len=32, use_chat_template=True)
            fb_ex = eval_heldout.build_sft_example(
                bundle, "alpha", "beta", None, max_len=64, use_chat_template=True, allow_chatml_fallback=True
            )
            self.assertIsNotNone(fb_ex)

            # With use_chat_template=False and no post_processor BOS, no manual BOS (0) is prepended.
            raw_ex = eval_heldout.build_sft_example(
                bundle, "alpha beta", "beta alpha", None, max_len=32, use_chat_template=False
            )
            assert raw_ex is not None
            self.assertEqual(raw_ex[0], [4, 5, 5])
            self.assertEqual(raw_ex[1], [5, 5, 4])
            self.assertEqual(raw_ex[2], [0, 1, 1])

            empty_tok_bundle = dict(bundle)
            empty_tok_bundle["encode"] = lambda text, add_special_tokens=False: [4, 5] if "<|im_start|>" in text else []
            self.assertIsNone(
                eval_heldout.build_sft_example(empty_tok_bundle, "alpha", "beta", None, max_len=32, allow_chatml_fallback=True)
            )

    def test_padding_truncation_disabled_and_post_processor_bos_preserved_in_chat_mode(self) -> None:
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
            tok.add_special_tokens(["<s>", "<|im_start|>", "<|im_end|>"])
            tok.enable_padding(pad_id=0, pad_token="<pad>", length=32)
            tok.enable_truncation(max_length=4)
            tok.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
            tok.save(str(root / "tokenizer.json"))

            bundle = eval_heldout.load_tokenizer_bundle(root)
            ex = eval_heldout.build_sft_example(bundle, "alpha beta alpha beta", "beta", None, max_len=64)
            assert ex is not None
            inp, tgt, msk = ex
            self.assertEqual(inp[0], 1)
            self.assertNotIn(0, inp)
            self.assertGreater(len(inp), 4)
            self.assertNotIn(1, tgt[-2:])
            self.assertEqual(tgt[-1], 5)
            self.assertEqual(sum(msk), 2)


@unittest.skipUnless(HAS_TORCH_STACK, "requires torch, transformers, peft, tokenizers, safetensors")
class TestEvalHeldoutWithSyntheticLlama(unittest.TestCase):
    def _build_synthetic_model_dir(
        self,
        root: Path,
        *,
        tie_word_embeddings: bool = True,
    ) -> tuple[Path, list[dict[str, Any]]]:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import LlamaConfig, LlamaForCausalLM

        vocab_tokens = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<unk>",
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
        ]
        vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
        tok.pre_tokenizer = WhitespaceSplit()
        tok.add_special_tokens(["<|endoftext|>", "<|im_start|>", "<|im_end|>"])

        model_dir = root / ("tiny_llama_tied" if tie_word_embeddings else "tiny_llama_untied")
        model_dir.mkdir(parents=True, exist_ok=True)
        tok.save(str(model_dir / "tokenizer.json"))
        (model_dir / "tokenizer_config.json").write_text(
            json.dumps({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"}),
            encoding="utf-8",
        )

        torch.manual_seed(42)
        config = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=0,
            eos_token_id=0,
            pad_token_id=0,
            tie_word_embeddings=tie_word_embeddings,
        )
        model = LlamaForCausalLM(config)
        model.eval()
        model.save_pretrained(str(model_dir), safe_serialization=True)

        rows = [
            {"prompt": "alpha beta", "response": "gamma delta epsilon", "system": None},
            {"prompt": "zeta eta theta", "response": "iota kappa", "system": "one two"},
            {"prompt": "three four", "response": "five six lambda", "system": None},
            {"prompt": "alpha gamma", "response": "beta delta eta", "system": "three"},
        ]
        return model_dir, rows

    def _make_peft_and_native_adapters(
        self,
        model_dir: Path,
        root: Path,
        target_modules: list[str],
        *,
        seed: int = 7,
    ) -> tuple[Path, Path]:
        import torch
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import save_file
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base, lora_cfg)
        torch.manual_seed(seed)
        ft_tensors: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in peft_model.named_parameters():
                if ".lora_A." in name or ".lora_B." in name:
                    param.copy_(torch.randn_like(param) * 0.35)
                    stripped = name.removeprefix("base_model.model.").replace(".default.weight", ".weight")
                    ft_tensors[stripped] = param.detach().cpu().t().contiguous()

        peft_dir = root / f"peft_{'_'.join(target_modules)}"
        peft_model.save_pretrained(str(peft_dir), save_embedding_layers=False)

        ft_file = root / f"native_{'_'.join(target_modules)}.safetensors"
        save_file(
            ft_tensors,
            str(ft_file),
            metadata={
                "format": "ferrotensor-lora",
                "rank": "4",
                "alpha": "8.0",
                "target_modules": ",".join(target_modules),
            },
        )
        return peft_dir, ft_file

    def _run_ferrotensor_eval(
        self,
        ft_bin: str,
        model_dir: Path,
        data_path: Path,
        *,
        seq_len: int = 64,
        adapter_path: Path | None = None,
        use_chat_template: bool = True,
    ) -> dict[str, Any]:
        cmd = [
            ft_bin,
            "eval",
            "--model",
            str(model_dir),
            "--data",
            str(data_path),
            "--seq-len",
            str(seq_len),
            "--f32-weights",
            "--json",
        ]
        if adapter_path is not None:
            cmd.extend(["--lora", str(adapter_path)])
        if not use_chat_template:
            cmd.append("--no-chat-template")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=f"ferrotensor eval failed:\n{proc.stderr}\n{proc.stdout}")
        return json.loads(proc.stdout)

    def test_masked_nll_torch_precision_masked_nan_and_overflow_ppl(self) -> None:
        import torch

        logits = torch.tensor([[[float("nan"), 0.0], [0.0, -18.0]]], dtype=torch.float32)
        targets = torch.tensor([[0, 0]], dtype=torch.long)
        mask = torch.tensor([[0, 1]], dtype=torch.long)
        nll, count = eval_heldout.compute_masked_nll_torch(logits, targets, mask)
        ref_nll, ref_count = compute_masked_nll_pure([[0.0, 0.0], [0.0, -18.0]], [0, 0], [0, 1])
        self.assertEqual(count, ref_count)
        self.assertAlmostEqual(nll, ref_nll, places=12)

        with self.assertRaisesRegex(ValueError, "non-finite"):
            eval_heldout.compute_masked_nll_torch(logits, targets, torch.tensor([[1, 1]], dtype=torch.long))

        class _HugeLossModel:
            def __init__(self) -> None:
                self.saw_use_cache_false = False

            def eval(self) -> None:
                pass

            def __call__(self, input_ids: Any, attention_mask: Any, use_cache: bool = True) -> Any:
                self.saw_use_cache_false = use_cache is False
                out = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4), dtype=torch.float32)
                out[:, :, 0] = -800.0

                class _Out:
                    logits = out

                return _Out()

        dummy = _HugeLossModel()
        res = eval_heldout.evaluate_examples(dummy, [([1, 2, 3], [0, 0, 0], [0, 0, 1])], device="cpu", dtype_name="f32")
        self.assertTrue(dummy.saw_use_cache_false)
        self.assertIsNone(res["perplexity"])
        self.assertTrue(res["perplexity_overflow"])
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

            res_b1 = eval_heldout.evaluate_heldout(model_dir, data_path, seq_len=64, batch_size=1, dtype_name="f32", device_name="cpu")
            res_b4 = eval_heldout.evaluate_heldout(model_dir, data_path, seq_len=64, batch_size=4, dtype_name="f32", device_name="cpu")

            bundle = eval_heldout.load_tokenizer_bundle(model_dir)
            ref_model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
            ref_model.eval()
            all_logits, all_labels = [], []
            pure_nll, pure_tokens = 0.0, 0
            with torch.no_grad():
                for row in rows:
                    ex = eval_heldout.build_sft_example(bundle, row["prompt"], row["response"], row["system"], max_len=64)
                    assert ex is not None
                    inp, tgt, msk = ex
                    logits = ref_model(input_ids=torch.tensor([inp], dtype=torch.long)).logits[0]
                    all_logits.append(logits.double())
                    all_labels.append(torch.tensor([t if m == 1 else -100 for t, m in zip(tgt, msk)], dtype=torch.long))
                    nll_i, tok_i = compute_masked_nll_pure(logits.double().tolist(), tgt, msk)
                    pure_nll += nll_i
                    pure_tokens += tok_i

            expected_loss = F.cross_entropy(torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0), ignore_index=-100).item()
            self.assertEqual(res_b1["examples_evaluated"], len(rows))
            self.assertEqual(res_b1["response_tokens"], pure_tokens)
            self.assertAlmostEqual(res_b1["mean_loss"], expected_loss, places=10)
            self.assertAlmostEqual(res_b1["mean_loss"], pure_nll / pure_tokens, places=10)
            self.assertAlmostEqual(res_b4["mean_loss"], expected_loss, places=5)
            self.assertAlmostEqual(res_b1["perplexity"], math.exp(res_b1["mean_loss"]), places=12)
            self.assertEqual(res_b1["detected_template"], "ChatML")

    def test_fault2_no_chat_template_omits_manual_bos_and_matches_ferrotensor_eval(self) -> None:
        ft_bin = _require_ferrotensor_bin(self)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root, tie_word_embeddings=True)
            row_path = root / "row0.jsonl"
            prepare_s1_s4.write_jsonl(row_path, [rows[0]])

            pt = eval_heldout.evaluate_heldout(
                model_dir, row_path, seq_len=64, dtype_name="f32", device_name="cpu", use_chat_template=False
            )
            ft = self._run_ferrotensor_eval(ft_bin, model_dir, row_path, use_chat_template=False)
            self.assertEqual(pt["examples_evaluated"], ft["examples"])
            self.assertEqual(pt["response_tokens"], ft["tokens"])
            self.assertLessEqual(abs(pt["mean_loss"] - ft["loss"]), 1e-4)

    def test_fault4_tied_embeddings_lm_head_adapter_preserves_input_embeddings(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        ft_bin = _require_ferrotensor_bin(self)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root, tie_word_embeddings=True)
            data_path = root / "heldout.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)

            peft_dir, ft_file = self._make_peft_and_native_adapters(
                model_dir, root, ["q_proj", "v_proj", "lm_head"], seed=11
            )

            base_before = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
            orig_embed = base_before.get_input_embeddings().weight.detach().clone()

            # Unmerged PeftModel reference leaves input embeddings untouched.
            ref_pm = PeftModel.from_pretrained(base_before, str(peft_dir))
            ref_pm.eval()
            bundle = eval_heldout.load_tokenizer_bundle(model_dir)
            examples = [
                eval_heldout.build_sft_example(bundle, r["prompt"], r["response"], r["system"], max_len=64)
                for r in rows
            ]
            ref_res = eval_heldout.evaluate_examples(ref_pm, [e for e in examples if e is not None], device="cpu", dtype_name="f32")

            merged_model, _, _ = eval_heldout.load_model_with_optional_adapter(
                model_dir, peft_dir, device="cpu", dtype_name="f32"
            )
            self.assertTrue(torch.equal(merged_model.get_input_embeddings().weight.detach(), orig_embed))
            self.assertFalse(merged_model.get_input_embeddings().weight is merged_model.get_output_embeddings().weight)

            pt_peft = eval_heldout.evaluate_heldout(model_dir, data_path, adapter_path=peft_dir, seq_len=64, dtype_name="f32", device_name="cpu")
            pt_native = eval_heldout.evaluate_heldout(
                model_dir, data_path, adapter_path=ft_file, seq_len=64, dtype_name="f32", device_name="cpu", ferrotensor_bin=ft_bin
            )
            ft_native = self._run_ferrotensor_eval(ft_bin, model_dir, data_path, adapter_path=ft_file)

            self.assertLessEqual(abs(pt_peft["mean_loss"] - ref_res["mean_loss"]), 1e-5)
            self.assertLessEqual(abs(pt_native["mean_loss"] - ref_res["mean_loss"]), 1e-5)
            self.assertEqual(pt_native["response_tokens"], ft_native["tokens"])
            self.assertLessEqual(abs(pt_native["mean_loss"] - ft_native["loss"]), 1e-4)

    def test_peft_and_ferrotensor_native_adapters_score_identically_f32_and_bf16(self) -> None:
        ft_bin = _require_ferrotensor_bin(self)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root, tie_word_embeddings=False)
            data_path = root / "heldout.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)
            peft_dir, ft_file = self._make_peft_and_native_adapters(model_dir, root, ["q_proj", "v_proj"])

            base_res = eval_heldout.evaluate_heldout(model_dir, data_path, seq_len=64, dtype_name="f32", device_name="cpu")
            peft_res = eval_heldout.evaluate_heldout(model_dir, data_path, adapter_path=peft_dir, seq_len=64, dtype_name="f32", device_name="cpu")
            ft_res = eval_heldout.evaluate_heldout(
                model_dir, data_path, adapter_path=ft_file, seq_len=64, dtype_name="f32", device_name="cpu", ferrotensor_bin=ft_bin
            )

            self.assertEqual(peft_res["adapter_kind"], "peft")
            self.assertEqual(ft_res["adapter_kind"], "ferrotensor")
            self.assertGreater(abs(peft_res["mean_loss"] - base_res["mean_loss"]), 1e-3)
            self.assertAlmostEqual(peft_res["mean_loss"], ft_res["mean_loss"], places=6)
            self.assertEqual(peft_res["response_tokens"], ft_res["response_tokens"])

            peft_bf16 = eval_heldout.evaluate_heldout(model_dir, data_path, adapter_path=peft_dir, seq_len=64, dtype_name="bf16", device_name="cpu")
            ft_bf16 = eval_heldout.evaluate_heldout(
                model_dir, data_path, adapter_path=ft_file, seq_len=64, dtype_name="bf16", device_name="cpu", ferrotensor_bin=ft_bin
            )
            self.assertAlmostEqual(peft_bf16["mean_loss"], ft_bf16["mean_loss"], places=5)

            out_json = root / "eval_out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(WORKLOADS_DIR / "eval_heldout.py"),
                    "--model",
                    str(model_dir),
                    "--adapter",
                    str(ft_file),
                    "--ferrotensor-bin",
                    ft_bin,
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
            self.assertAlmostEqual(cli_payload["mean_loss"], ft_res["mean_loss"], places=6)
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), cli_payload)

            # Corrupt native adapter rejected via export-adapter error.
            bad_ft = root / "bad.safetensors"
            bad_ft.write_bytes(b"not a safetensors file")
            with self.assertRaisesRegex(ValueError, "export-adapter failed"):
                eval_heldout.evaluate_heldout(
                    model_dir, data_path, adapter_path=bad_ft, seq_len=64, dtype_name="f32", device_name="cpu", ferrotensor_bin=ft_bin
                )

    def test_tiny_model_row_by_row_judge_parity_with_ferrotensor_eval(self) -> None:
        ft_bin = _require_ferrotensor_bin(self)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, rows = self._build_synthetic_model_dir(root, tie_word_embeddings=True)
            full_path = root / "all_rows.jsonl"
            prepare_s1_s4.write_jsonl(full_path, rows)
            peft_dir, ft_file = self._make_peft_and_native_adapters(
                model_dir, root, ["q_proj", "v_proj", "lm_head"], seed=19
            )

            row_paths: list[tuple[str, Path]] = []
            for idx, row in enumerate(rows):
                rp = root / f"row_{idx}.jsonl"
                prepare_s1_s4.write_jsonl(rp, [row])
                row_paths.append((f"row_{idx}", rp))
            row_paths.append(("all_rows", full_path))

            # Row-by-row parity on base model (ChatML and --no-chat-template).
            for use_chat in (True, False):
                for label, path in row_paths:
                    pt = eval_heldout.evaluate_heldout(
                        model_dir, path, seq_len=64, dtype_name="f32", device_name="cpu", use_chat_template=use_chat
                    )
                    ft = self._run_ferrotensor_eval(ft_bin, model_dir, path, use_chat_template=use_chat)
                    self.assertEqual(pt["examples_evaluated"], ft["examples"], msg=f"base chat={use_chat} {label}")
                    self.assertEqual(pt["response_tokens"], ft["tokens"], msg=f"base chat={use_chat} {label}")
                    self.assertLessEqual(
                        abs(pt["mean_loss"] - ft["loss"]),
                        1e-4,
                        msg=f"base chat={use_chat} {label}: pt={pt['mean_loss']} ft={ft['loss']}",
                    )
                    if ft.get("perplexity") and pt.get("perplexity"):
                        rel_ppl = abs(pt["perplexity"] - ft["perplexity"]) / ft["perplexity"]
                        self.assertLessEqual(rel_ppl, 1e-4, msg=f"base chat={use_chat} {label} ppl")

            # Adapted parity (q_proj, v_proj, lm_head on tied embeddings): PEFT dir and native file.
            for adapter_label, adapter in (("peft", peft_dir), ("native", ft_file)):
                for use_chat in (True, False):
                    for label, path in (row_paths[0], row_paths[1], row_paths[-1]):
                        pt = eval_heldout.evaluate_heldout(
                            model_dir,
                            path,
                            adapter_path=adapter,
                            seq_len=64,
                            dtype_name="f32",
                            device_name="cpu",
                            use_chat_template=use_chat,
                            ferrotensor_bin=ft_bin,
                        )
                        ft = self._run_ferrotensor_eval(
                            ft_bin, model_dir, path, adapter_path=adapter, use_chat_template=use_chat
                        )
                        self.assertEqual(pt["examples_evaluated"], ft["examples"], msg=f"{adapter_label} chat={use_chat} {label}")
                        self.assertEqual(pt["response_tokens"], ft["tokens"], msg=f"{adapter_label} chat={use_chat} {label}")
                        self.assertLessEqual(
                            abs(pt["mean_loss"] - ft["loss"]),
                            1e-4,
                            msg=f"{adapter_label} chat={use_chat} {label}: pt={pt['mean_loss']} ft={ft['loss']}",
                        )

    def test_chat_mode_preserves_tokenizer_bos_and_stop_token_matching_ferrotensor_eval(self) -> None:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from tokenizers.processors import TemplateProcessing
        from transformers import LlamaConfig, LlamaForCausalLM

        ft_bin = _require_ferrotensor_bin(self)
        words = ["system", "user", "assistant", "alpha", "beta", "gamma", "delta", "epsilon", "one", "two"]
        rows = [
            {"prompt": "alpha beta", "response": "gamma delta epsilon", "system": None},
            {"prompt": "alpha one", "response": "beta two", "system": "one"},
        ]

        def make_model(
            model_dir: Path,
            vocab_tokens: list[str],
            specials: list[str],
            *,
            bos_post_token: str | None = None,
            tok_cfg: dict[str, Any] | None = None,
        ) -> Path:
            vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
            tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
            tok.pre_tokenizer = WhitespaceSplit()
            if specials:
                tok.add_special_tokens(specials)
            if bos_post_token is not None:
                tok.post_processor = TemplateProcessing(
                    single=f"{bos_post_token} $A",
                    special_tokens=[(bos_post_token, vocab[bos_post_token])],
                )
            model_dir.mkdir(parents=True, exist_ok=True)
            tok.save(str(model_dir / "tokenizer.json"))
            if tok_cfg is not None:
                (model_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")
            torch.manual_seed(17)
            cfg = LlamaConfig(
                vocab_size=len(vocab),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                bos_token_id=0,
                eos_token_id=0,
                pad_token_id=0,
                tie_word_embeddings=True,
            )
            model = LlamaForCausalLM(cfg)
            model.eval()
            model.save_pretrained(str(model_dir), safe_serialization=True)
            return model_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_path = root / "rows.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)

            # Case A: ChatML tokenizer whose post_processor prepends <s>.
            chatml_dir = make_model(
                root / "chatml_bos",
                ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"] + words,
                ["<s>", "</s>", "<|im_start|>", "<|im_end|>"],
                bos_post_token="<s>",
            )
            chatml_bundle = eval_heldout.load_tokenizer_bundle(chatml_dir)
            ex = eval_heldout.build_sft_example(chatml_bundle, "alpha beta", "gamma delta", None, max_len=64)
            assert ex is not None
            self.assertEqual(ex[0][0], 1)
            self.assertNotIn(1, ex[1][-3:])
            pt_a = eval_heldout.evaluate_heldout(chatml_dir, data_path, seq_len=64, dtype_name="f32", device_name="cpu")
            ft_a = self._run_ferrotensor_eval(ft_bin, chatml_dir, data_path)
            self.assertEqual(pt_a["examples_evaluated"], ft_a["examples"])
            self.assertEqual(pt_a["response_tokens"], ft_a["tokens"])
            self.assertLessEqual(abs(pt_a["mean_loss"] - ft_a["loss"]), 1e-4)

            # Case B: TinyLlama-style fallback tokenizer whose post_processor prepends <s>.
            tiny_dir = make_model(
                root / "tinyllama_fb",
                ["<unk>", "<s>", "</s>"] + words,
                ["<s>", "</s>"],
                bos_post_token="<s>",
                tok_cfg={"bos_token": "<s>", "eos_token": "</s>"},
            )
            pt_b = eval_heldout.evaluate_heldout(
                tiny_dir, data_path, seq_len=64, dtype_name="f32", device_name="cpu", allow_chatml_fallback=True
            )
            ft_b = self._run_ferrotensor_eval(ft_bin, tiny_dir, data_path)
            self.assertEqual(pt_b["examples_evaluated"], ft_b["examples"])
            self.assertEqual(pt_b["response_tokens"], ft_b["tokens"])
            self.assertLessEqual(abs(pt_b["mean_loss"] - ft_b["loss"]), 1e-4)

            # Case C: GPT-2-style fallback tokenizer without <|im_end|>, </s>, or <|eot_id|>;
            # its declared eos_token <|endoftext|> (id 0) is the stop token.
            gpt2_dir = make_model(
                root / "gpt2_fb",
                ["<|endoftext|>", "<unk>", "user", "assistant", "system"] + words[3:],
                ["<|endoftext|>"],
                tok_cfg={"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"},
            )
            pt_c = eval_heldout.evaluate_heldout(
                gpt2_dir, data_path, seq_len=64, dtype_name="f32", device_name="cpu", allow_chatml_fallback=True
            )
            ft_c = self._run_ferrotensor_eval(ft_bin, gpt2_dir, data_path)
            self.assertEqual(pt_c["stop_token_id"], 0)
            self.assertEqual(pt_c["examples_evaluated"], ft_c["examples"])
            self.assertEqual(pt_c["response_tokens"], ft_c["tokens"])
            self.assertLessEqual(abs(pt_c["mean_loss"] - ft_c["loss"]), 1e-4)

    def test_explicit_bad_ferrotensor_bin_and_mismatched_peft_tensors_rejected(self) -> None:
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                eval_heldout.resolve_ferrotensor_bin(root / "nonexistent-ferrotensor")
            with self.assertRaises(FileNotFoundError):
                eval_heldout.resolve_ferrotensor_bin("")

            model_dir, rows = self._build_synthetic_model_dir(root, tie_word_embeddings=True)
            data_path = root / "heldout.jsonl"
            prepare_s1_s4.write_jsonl(data_path, rows)
            peft_dir, _ = self._make_peft_and_native_adapters(model_dir, root, ["q_proj", "v_proj"], seed=23)

            weights_path = peft_dir / "adapter_model.safetensors"
            tensors = load_file(str(weights_path))
            mismatched = {
                k.replace("layers.0.", "layers.98.").replace("layers.1.", "layers.99."): v
                for k, v in tensors.items()
            }
            save_file(mismatched, str(weights_path))

            with self.assertRaisesRegex(ValueError, "do not match model"):
                eval_heldout.evaluate_heldout(
                    model_dir, data_path, adapter_path=peft_dir, seq_len=64, dtype_name="f32", device_name="cpu"
                )


if __name__ == "__main__":
    unittest.main()
