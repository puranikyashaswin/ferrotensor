#!/usr/bin/env python3
"""Checks gsm8k.py. The expected values were worked out by hand from the rules
of lm-evaluation-harness 0.4.13.

    python3 -I scripts/test_gsm8k.py
"""

import contextlib
import importlib.util
import io
import random
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("gsm8k", Path(__file__).with_name("gsm8k.py"))
gsm8k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gsm8k)

# text, reference, strict find, strict right, flexible find, flexible right
CASES = [
    # plain
    (" 3+4=7\n#### 7", "3+4=<<3+4=7>>7\n#### 7", "7", 1, "7", 1),
    # the sign of money is not in the strict set
    ("It costs $18.\n#### $18", "x\n#### 18", "[invalid]", 0, "$18", 1),
    # comma in the find and in the reference
    ("#### 1,200", "x\n#### 1200", "1,200", 1, "1,200", 1),
    ("#### 1200", "x\n#### 1,200", "1200", 1, "1200", 1),
    # one full stop at the end goes, two leave one
    ("#### 42.", "x\n#### 42", "42.", 1, "42.", 1),
    ("#### 42..", "x\n#### 42", "42..", 0, "42..", 0),
    # 42.0 is not 42
    ("#### 42.0", "x\n#### 42", "42.0", 0, "42.0", 0),
    # strict takes the first, flexible the last
    ("#### 5\n\nThen #### 9", "x\n#### 9", "5", 0, "9", 1),
    # no marks: only flexible
    ("The answer is 12 apples.", "x\n#### 12", "[invalid]", 0, "12", 1),
    # a single digit: the first pattern needs two signs, the second takes it
    ("So 3 apples", "x\n#### 3", "[invalid]", 0, "3", 1),
    # "..." matches the first flexible pattern, the comparison sees ".."
    ("It is 12...", "x\n#### 12", "[invalid]", 0, "12...", 0),
    ("It is 12 or so ...", "x\n#### 12", "[invalid]", 0, "...", 0),
    # negative
    ("#### -4", "x\n#### -4", "-4", 1, "-4", 1),
    # a hyphen in a range is taken as a sign
    ("between 3-14", "x\n#### 14", "[invalid]", 0, "-14", 0),
    # nothing at all
    ("", "x\n#### 1", "[invalid]", 0, "[invalid]", 0),
    ("I do not know", "x\n#### 1", "[invalid]", 0, "[invalid]", 0),
    # two spaces after the marks
    ("####  8", "x\n#### 8", "[invalid]", 0, "8", 1),
    # five marks still hold four and a space
    ("##### 8", "x\n#### 8", "8", 1, "8", 1),
    # digits of another script are not digits here
    ("#### \u0663", "x\n#### 3", "[invalid]", 0, "[invalid]", 0),
    # a fraction: the last number
    ("#### 1/2", "x\n#### 2", "1", 0, "2", 1),
    # only a comma: nothing is left after the removal
    ("#### ,", "x\n#### 1", ",", 0, "[invalid]", 0),
    # "$" before the number inside the flexible find goes
    ("Total $1,050.00", "x\n#### 1050.00", "[invalid]", 0, "$1,050.00", 1),
]


def rows(name, count):
    return [{"question": f"{name}{i}?", "answer": f"so\n#### {i}"} for i in range(count)]


class Gsm8k(unittest.TestCase):
    def test_cases_scored_by_hand(self):
        for text, reference, strict, strict_right, flexible, flexible_right in CASES:
            with self.subTest(text=text, reference=reference):
                self.assertEqual(gsm8k.extract(text, "strict-match"), strict)
                self.assertEqual(gsm8k.is_right(strict, reference), bool(strict_right))
                self.assertEqual(gsm8k.extract(text, "flexible-extract"), flexible)
                self.assertEqual(gsm8k.is_right(flexible, reference), bool(flexible_right))

    def test_the_prompt_letter_by_letter(self):
        shot = {"question": "One and one?", "answer": "1+1=2\n#### 2"}
        question = {"question": "Two and two?", "answer": "4\n#### 4"}
        self.assertEqual(
            gsm8k.make_context([shot, shot], question),
            "Question: One and one?\nAnswer: 1+1=2\n#### 2\n\n"
            "Question: One and one?\nAnswer: 1+1=2\n#### 2\n\n"
            "Question: Two and two?\nAnswer:",
        )

    def test_one_generator_draws_the_examples_of_all_questions(self):
        train = rows("train", 40)
        test = rows("test", 3)
        items = gsm8k.make_prompts(train, test, 5, 1234, 256)
        rnd = random.Random(1234)
        for item, question in zip(items, test):
            self.assertEqual(item["context"], gsm8k.make_context(rnd.sample(train, 5), question))
        # A shorter run asks its questions with the same examples.
        self.assertEqual(gsm8k.make_prompts(train, test[:2], 5, 1234, 256), items[:2])

    def test_scores_and_the_note_on_a_sample(self):
        answers = [{"id": 1, "text": "it is 1 or 7"}, {"id": 0, "text": "#### 0"}]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            summary, _ = gsm8k.score_answers(rows("test", 4), answers)
        strict, flexible = summary["filters"]["strict-match"], summary["filters"]["flexible-extract"]
        self.assertEqual(strict, {"right": 1, "invalid": 1, "score": 0.5})
        self.assertEqual(flexible, {"right": 1, "invalid": 0, "score": 0.5})
        self.assertIn("sample of 2 of 4", err.getvalue())

    def test_bad_answers_end_the_run(self):
        for answers in (
            [{"id": 0}],
            [{"id": 9, "text": ""}],
            [{"id": 1, "text": ""}],
            [{"id": 0, "text": ""}, {"id": 0, "text": ""}],
        ):
            with self.subTest(answers=answers), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    gsm8k.score_answers(rows("test", 3), answers)
                self.assertEqual(stop.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
