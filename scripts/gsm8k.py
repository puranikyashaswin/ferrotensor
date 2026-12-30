#!/usr/bin/env python3
"""Build GSM8K prompts and score answers like lm-evaluation-harness 0.4.13.

The rules follow task gsm8k version 3.0:
tasks/gsm8k/gsm8k.yaml, filters/extraction.py, filters/selection.py,
api/samplers.py, api/metrics.py, api/task.py and evaluator.py.

    python scripts/gsm8k.py prompts --train train.jsonl --test test.jsonl --out items.jsonl
    python scripts/gsm8k.py score --test test.jsonl --answers answers.jsonl --details details.jsonl
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable


FALLBACK = "[invalid]"
UNTIL = ["Question:", "</s>", "<|im_end|>"]
FILTERS = {
    "strict-match": {
        "pattern": r"#### (\-?[0-9\.\,]+)",
        "group": 0,
    },
    "flexible-extract": {
        "pattern": r"(-?[$0-9.,]{2,})|(-?[0-9]+)",
        "group": -1,
    },
}
# tasks/gsm8k/gsm8k.yaml, metric_list regexes_to_ignore
REGEXES_TO_IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]


def fail(message: str) -> None:
    print(f"gsm8k: {message}", file=sys.stderr)
    sys.exit(1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a .jsonl file, or a .parquet file with pyarrow when present."""
    if path.name.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError:
            fail("reading .parquet needs pyarrow (install pyarrow or use JSONL)")
        return pq.read_table(path).to_pylist()
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                fail(f"{path}: line {line_number}: {error}")
            if not isinstance(row, dict):
                fail(f"{path}: line {line_number}: expected a JSON object")
            rows.append(row)
    return rows


def require_question_answer(rows: Iterable[dict[str, Any]], path: Path) -> list[dict[str, str]]:
    result = []
    for index, row in enumerate(rows):
        if "question" not in row or "answer" not in row:
            fail(f"{path}: row {index + 1} lacks question or answer")
        result.append({"question": row["question"], "answer": row["answer"]})
    return result


def format_example(example: dict[str, str]) -> str:
    return f"Question: {example['question']}\nAnswer: {example['answer']}\n\n"


def format_question(example: dict[str, str]) -> str:
    return f"Question: {example['question']}\nAnswer:"


def make_context(shots: list[dict[str, str]], question: dict[str, str]) -> str:
    """Build one context as api/task.py fewshot_context and build_qa_turn do."""
    return "".join(format_example(shot) for shot in shots) + format_question(question)


def make_prompts(
    train: list[dict[str, str]],
    test: list[dict[str, str]],
    shots: int,
    seed: int | None,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """Sample few-shot prompts once per test item in file order."""
    rnd = random.Random(seed)
    items = []
    for index, question in enumerate(test):
        if shots:
            examples = rnd.sample(train, shots)
        else:
            examples = []
        items.append(
            {
                "id": index,
                "context": make_context(examples, question),
                "until": list(UNTIL),
                "max_new_tokens": max_new_tokens,
            }
        )
    return items


def extract(text: str, name: str) -> str:
    """Apply the yaml regex filter and take_first, as filters/extraction.py does."""
    spec = FILTERS[name]
    match = re.findall(spec["pattern"], text)
    if match:
        match = match[spec["group"]]
        if isinstance(match, tuple):
            values = [value for value in match if value]
            match = values[0] if values else FALLBACK
        match = match.strip()
    else:
        match = FALLBACK
    return match


def normalize(value: str) -> str:
    """Apply exact_match_hf_evaluate with the yaml ignore regexes and lower case."""
    for pattern in REGEXES_TO_IGNORE:
        value = re.sub(pattern, "", value)
    return value.lower()


def is_right(prediction: str, reference: str) -> bool:
    return normalize(prediction) == normalize(reference)


def score_answers(
    test: list[dict[str, str]],
    answers: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score answer objects by their id; return summary and per-id details."""
    by_id: dict[int, str] = {}
    for line_number, answer in enumerate(answers, 1):
        if not isinstance(answer, dict) or "id" not in answer:
            fail(f"answers line {line_number}: missing id")
        answer_id = answer["id"]
        if not isinstance(answer_id, int) or isinstance(answer_id, bool):
            fail(f"answers line {line_number}: id must be an integer")
        if answer_id in by_id:
            fail(f"answers line {line_number}: id {answer_id} used twice")
        if not 0 <= answer_id < len(test):
            fail(f"answers line {line_number}: unknown id {answer_id}")
        if not isinstance(answer.get("text"), str):
            fail(f"answers line {line_number}: missing text")
        by_id[answer_id] = answer["text"]

    expected_ids = list(range(len(by_id)))
    if set(by_id) != set(expected_ids):
        missing = next(i for i in expected_ids if i not in by_id)
        fail(f"answers missing id {missing}")
    if 0 < len(by_id) < len(test):
        print(
            f"gsm8k: scoring a sample of {len(by_id)} of {len(test)} test questions",
            file=sys.stderr,
        )

    counts = {
        name: {"right": 0, "invalid": 0}
        for name in FILTERS
    }
    details = []
    for answer_id in expected_ids:
        text = by_id[answer_id]
        reference = test[answer_id]["answer"]
        detail = {"id": answer_id, "filters": {}}
        for name in FILTERS:
            found = extract(text, name)
            right = is_right(found, reference)
            counts[name]["right"] += int(right)
            counts[name]["invalid"] += int(found == FALLBACK)
            detail["filters"][name] = {"find": found, "right": right}
        details.append(detail)

    scored = len(expected_ids)
    summary = {
        "scored": scored,
        "test_questions": len(test),
        "filters": {
            name: {
                "right": counts[name]["right"],
                "invalid": counts[name]["invalid"],
                "score": counts[name]["right"] / scored if scored else None,
            }
            for name in FILTERS
        },
    }
    return summary, details


def run_prompts(args: argparse.Namespace) -> None:
    train_rows = require_question_answer(read_jsonl(Path(args.train)), Path(args.train))
    test_rows = require_question_answer(read_jsonl(Path(args.test)), Path(args.test))
    print(f"read {len(train_rows)} train questions and {len(test_rows)} test questions", file=sys.stderr)
    if args.limit is not None:
        test_rows = test_rows[: args.limit]
    if args.shots > len(train_rows):
        fail(f"cannot choose {args.shots} shots from {len(train_rows)} train questions")
    items = make_prompts(train_rows, test_rows, args.shots, args.seed, args.max_new_tokens)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def run_score(args: argparse.Namespace) -> None:
    test_rows = require_question_answer(read_jsonl(Path(args.test)), Path(args.test))
    answers = read_jsonl(Path(args.answers))
    summary, details = score_answers(test_rows, answers)
    if args.details:
        with Path(args.details).open("w", encoding="utf-8") as handle:
            for detail in details:
                handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    prompts = commands.add_parser("prompts")
    prompts.add_argument("--train", required=True)
    prompts.add_argument("--test", required=True)
    prompts.add_argument("--out", required=True)
    prompts.add_argument("--limit", type=int)
    prompts.add_argument("--shots", type=int, default=5)
    prompts.add_argument("--seed", type=int, default=1234)
    prompts.add_argument("--max-new-tokens", type=int, default=256)
    prompts.set_defaults(run=run_prompts)

    score = commands.add_parser("score")
    score.add_argument("--test", required=True)
    score.add_argument("--answers", required=True)
    score.add_argument("--details")
    score.set_defaults(run=run_score)

    args = parser.parse_args()
    if args.command == "prompts" and args.shots < 0:
        fail("--shots must not be negative")
    if args.command == "prompts" and args.limit is not None and args.limit < 0:
        fail("--limit must not be negative")
    args.run(args)


if __name__ == "__main__":
    main()
