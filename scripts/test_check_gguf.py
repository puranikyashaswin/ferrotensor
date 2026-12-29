#!/usr/bin/env python3
"""Unit tests for scripts/check_gguf.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_gguf  # noqa: E402


def _ollama_step(token, top):
    return {"token": token, "top_logprobs": [{"token": k, "logprob": v} for k, v in top.items()]}


class CheckOllamaTextTests(unittest.TestCase):
    def test_identical_text_ending_in_replacement_char_matches(self):
        # Regression test: when both /api/generate and its llama-server runner
        # end with U+FFFD (broken UTF-8 sequence) and all token steps match,
        # stripping U+FFFD from only one side caused a false mismatch.
        reply = " \ub300\ud55c\ufffd" * 16
        runner_steps = [(" \ub300\ud55c", {" \ub300\ud55c": -0.1})]
        ollama_logprobs = [_ollama_step(" \ub300\ud55c", {" \ub300\ud55c": -0.1})]
        self.assertEqual(
            check_gguf.check_ollama_text(reply, ollama_logprobs, reply, runner_steps),
            [],
        )

    def test_trailing_and_interior_replacement_chars_match_when_steps_agree(self):
        runner_steps = [("hello", {"hello": -0.1}), (" world", {" world": -0.2})]
        ollama_logprobs = [
            _ollama_step("hello", {"hello": -0.1}),
            _ollama_step(" world", {" world": -0.2}),
        ]
        self.assertEqual(
            check_gguf.check_ollama_text("hello world", ollama_logprobs, "hello world\ufffd", runner_steps),
            [],
        )
        self.assertEqual(
            check_gguf.check_ollama_text("hello\ufffd\ufffd world", ollama_logprobs, "hello\ufffd world\ufffd", runner_steps),
            [],
        )
        # Missing/empty logprobs from /api/generate must not crash when replies agree.
        self.assertEqual(
            check_gguf.check_ollama_text("hello world", [], "hello world", runner_steps),
            [],
        )

    def test_real_text_difference_still_raises_mismatch(self):
        runner_steps = [("Oslo", {"Oslo": -0.1})]
        ollama_logprobs = [_ollama_step("Oslo", {"Oslo": -0.1})]
        with self.assertRaises(check_gguf.Mismatch):
            check_gguf.check_ollama_text("Oslo.", ollama_logprobs, "Oslo", runner_steps)

    def test_step_divergence_reports_near_tie_or_raises_mismatch(self):
        runner_steps = [("a", {"a": -0.500, "b": -0.501})]
        near_logprobs = [_ollama_step("b", {"b": -0.500, "a": -0.502})]
        notes = check_gguf.check_ollama_text("b", near_logprobs, "a", runner_steps)
        self.assertEqual(len(notes), 1)
        self.assertIn("near tie", notes[0])

        far_logprobs = [_ollama_step("b", {"b": -0.10, "a": -0.90})]
        with self.assertRaises(check_gguf.Mismatch):
            check_gguf.check_ollama_text("b", far_logprobs, "a", runner_steps)

    def test_compare_reply_64_matching_ids_passes_and_respects_largest_bound(self):
        class FakeProgram:
            def __init__(self, delta):
                self.delta = delta

            def complete(self, ids, count, **extra):
                out_ids = list(range(100, 100 + count))
                steps = [{tok: -0.1 + self.delta} for tok in out_ids]
                return out_ids, steps, ("ok", [])

        ref = {
            "prompt_ids": [1, 2, 3],
            "ids": list(range(100, 164)),
            "top": [[(tok, -0.1)] for tok in range(100, 164)],
        }
        _, ties, largest = check_gguf.compare_reply(ref, FakeProgram(0.05))
        self.assertEqual(ties, [])
        self.assertAlmostEqual(largest, 0.05, places=6)
        self.assertLessEqual(largest, check_gguf.LARGEST)

        _, _, big_largest = check_gguf.compare_reply(ref, FakeProgram(0.30))
        self.assertGreater(big_largest, check_gguf.LARGEST)


if __name__ == "__main__":
    unittest.main()
