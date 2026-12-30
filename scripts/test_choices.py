#!/usr/bin/env python3
"""Checks choices.py. The expected texts were worked out by hand from the rules
of lm-evaluation-harness 0.4.13.

    python3 -I scripts/test_choices.py
"""

import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("choices", Path(__file__).with_name("choices.py"))
choices = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choices)


def mmlu_row(subject, question="Which? "):
    return {"subject": subject, "question": question, "choices": ["1", "2 ", "3", "4"], "answer": 2}


class Choices(unittest.TestCase):
    def test_mmlu(self):
        (item,) = choices.make_items("mmlu", [mmlu_row("high_school_us_history")], None)
        self.assertEqual(
            item,
            {
                "id": "mmlu_high_school_us_history/0",
                "context": "The following are multiple choice questions (with answers) about"
                " high school us history.\n\nWhich?\nA. 1\nB. 2 \nC. 3\nD. 4\nAnswer:",
                "choices": [" A", " B", " C", " D"],
                "gold": 2,
            },
        )

    def test_the_limit_counts_each_subject_of_mmlu(self):
        rows = [mmlu_row(s) for s in ("a", "a", "b", "a", "b", "c")]
        ids = [item["id"] for item in choices.make_items("mmlu", rows, 2)]
        self.assertEqual(ids, ["mmlu_a/0", "mmlu_a/1", "mmlu_b/0", "mmlu_b/1", "mmlu_c/0"])

    def test_hellaswag(self):
        row = {
            "activity_label": "Making tea",
            "ctx_a": "[header] How to make tea [title] Boil Water.",
            "ctx_b": "then SHE",
            "endings": [" pours it. ", "[step] sits  down.", "a [title] b", "x"],
            "label": "1",
        }
        (item,) = choices.make_items("hellaswag", [row], None)
        # The mark leaves its spaces, two of them become one, the second text part
        # loses its capitals. " [title]" becomes a full stop.
        self.assertEqual(item["context"], "Making tea: How to make tea. Boil Water. Then she")
        self.assertEqual(item["choices"], [" pours it.", "  sits down.", " a. b", " x"])
        self.assertEqual(item["gold"], 1)

    def test_arc_takes_the_answer_by_its_label(self):
        row = {
            "question": "What is wet?",
            "choices": {"text": ["fire", "water", "sand"], "label": ["1", "2", "3"]},
            "answerKey": "2",
        }
        (item,) = choices.make_items("arc_easy", [row], None)
        self.assertEqual(item["context"], "Question: What is wet?\nAnswer:")
        self.assertEqual((item["choices"], item["gold"]), ([" fire", " water", " sand"], 1))

    def test_score(self):
        items = [
            # -4 is the likeliest, but -6 over ten letters beats -4 over two.
            {"id": "a", "choices": [" ab", " abcdefghij"], "gold": 1},
            # equal values: the first wins, as in numpy
            {"id": "b", "choices": [" x", " y"], "gold": 0},
        ]
        answers = [
            {"id": "b", "choices": [{"logprob": -1.0}, {"logprob": -1.0}]},
            {"id": "a", "choices": [{"logprob": -4.0}, {"logprob": -6.0}]},
        ]
        summary, details = choices.score(items, answers)
        self.assertEqual(summary, {"scored": 2, "acc": 0.5, "acc_norm": 1.0})
        self.assertEqual([(d["pick"], d["pick_norm"]) for d in details], [(0, 1), (0, 0)])

    def test_bad_answers_end_the_run(self):
        items = [{"id": "a", "choices": [" x", " y"], "gold": 0}]
        one = {"logprob": -1.0}
        for answers in (
            [],
            [{"id": "a", "choices": [one]}],
            [{"id": "a", "choices": [one, one]}] * 2,
            [{"id": "a", "choices": [one, one]}, {"id": "z", "choices": [one]}],
        ):
            with self.subTest(answers=answers), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    choices.score(items, answers)
                self.assertEqual(stop.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
