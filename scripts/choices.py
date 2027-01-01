#!/usr/bin/env python3
"""Build the requests of MMLU, HellaSwag and ARC and score them like lm-evaluation-harness 0.4.13.

The rules follow the harness's tasks mmlu, hellaswag, arc_easy and arc_challenge
(tasks/*/*.yaml, tasks/hellaswag/utils.py) without examples, and process_results
in api/task.py. The data are the files of cais/mmlu (all/test), Rowan/hellaswag
(validation) and allenai/ai2_arc (test).

    python scripts/choices.py items --task arc_easy --data test.parquet --out items.jsonl
    ferrotensor eval --model DIR --task choices --data items.jsonl --json > answers.jsonl
    python scripts/choices.py score --items items.jsonl --answers answers.jsonl
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

TASKS = ("mmlu", "hellaswag", "arc_easy", "arc_challenge")
LETTERS = ["A", "B", "C", "D"]


def fail(message: str) -> None:
    print(f"choices: {message}", file=sys.stderr)
    sys.exit(1)


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a .jsonl file, or a .parquet file with pyarrow when present."""
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            fail("reading .parquet needs pyarrow (install pyarrow or use JSONL)")
        return pq.read_table(path).to_pylist()
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                fail(f"{path}: line {number}: {error}")
    return rows


def mmlu(row: dict[str, Any]) -> tuple[str, list[str], int]:
    subject = row["subject"].replace("_", " ")
    options = "".join(f"{letter}. {text}\n" for letter, text in zip(LETTERS, row["choices"]))
    context = (
        f"The following are multiple choice questions (with answers) about {subject}.\n\n"
        f"{row['question'].strip()}\n{options}Answer:"
    )
    return context, LETTERS, int(row["answer"])


def clean(text: str) -> str:
    """preprocess of tasks/hellaswag/utils.py: the marks of WikiHow go."""
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def hellaswag(row: dict[str, Any]) -> tuple[str, list[str], int]:
    context = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}"
    return clean(context), [clean(ending) for ending in row["endings"]], int(row["label"])


def arc(row: dict[str, Any]) -> tuple[str, list[str], int]:
    gold = row["choices"]["label"].index(row["answerKey"])
    return f"Question: {row['question']}\nAnswer:", row["choices"]["text"], gold


def make_items(task: str, rows: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """One item per question. For MMLU the limit counts for each subject, as in the harness."""
    build = {"mmlu": mmlu, "hellaswag": hellaswag}.get(task, arc)
    taken: dict[str, int] = {}
    items = []
    for number, row in enumerate(rows, 1):
        try:
            name = f"mmlu_{row['subject']}" if task == "mmlu" else task
            index = taken.get(name, 0)
            if limit is not None and index >= limit:
                continue
            context, answers, gold = build(row)
        except (KeyError, ValueError, TypeError) as error:
            fail(f"row {number} is no {task} question: {error!r}")
        taken[name] = index + 1
        items.append(
            {
                "id": f"{name}/{index}",
                "context": context,
                "choices": [f" {answer}" for answer in answers],
                "gold": gold,
            }
        )
    return items


def first_best(values: list[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def score(
    items: list[dict[str, Any]], answers: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """acc takes the likeliest answer, acc_norm the likeliest per character of the answer."""
    by_id = {}
    for number, answer in enumerate(answers, 1):
        if not isinstance(answer, dict) or not isinstance(answer.get("choices"), list):
            fail(f"answers line {number}: no list of choices")
        if answer.get("id") in by_id:
            fail(f"answers line {number}: id {answer['id']} used twice")
        by_id[answer.get("id")] = [choice["logprob"] for choice in answer["choices"]]
    details = []
    for item in items:
        values = by_id.pop(item["id"], None)
        if values is None:
            fail(f"no answer for id {item['id']}")
        if len(values) != len(item["choices"]):
            fail(f"id {item['id']}: {len(values)} values for {len(item['choices'])} choices")
        # The harness counts the characters without the space it puts before an answer.
        # numpy gives an empty answer minus infinity here; so does this.
        lengths = [len(choice) - 1 for choice in item["choices"]]
        per_letter = [v / n if n else float("-inf") for v, n in zip(values, lengths)]
        pick, pick_norm = first_best(values), first_best(per_letter)
        details.append(
            {
                "id": item["id"],
                "pick": pick,
                "pick_norm": pick_norm,
                "acc": pick == item["gold"],
                "acc_norm": pick_norm == item["gold"],
            }
        )
    if by_id:
        fail(f"answer for the unknown id {next(iter(by_id))}")
    count = len(details)
    summary = {
        "scored": count,
        "acc": sum(d["acc"] for d in details) / count if count else None,
        "acc_norm": sum(d["acc_norm"] for d in details) / count if count else None,
    }
    return summary, details


def write_rows(path: str, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    items = commands.add_parser("items", help="write the requests for eval --task choices")
    items.add_argument("--task", required=True, choices=TASKS)
    items.add_argument("--data", required=True, type=Path)
    items.add_argument("--out", required=True)
    items.add_argument("--limit", type=int, help="first questions only, for MMLU of each subject")
    scores = commands.add_parser("score", help="count acc and acc_norm")
    scores.add_argument("--items", required=True, type=Path)
    scores.add_argument("--answers", required=True, type=Path)
    scores.add_argument("--details")
    args = parser.parse_args()
    if args.command == "items":
        if args.limit is not None and args.limit < 1:
            fail("--limit must be at least 1")
        made = make_items(args.task, read_rows(args.data), args.limit)
        write_rows(args.out, made)
        print(f"wrote {len(made)} questions", file=sys.stderr)
    else:
        summary, details = score(read_rows(args.items), read_rows(args.answers))
        if args.details:
            write_rows(args.details, details)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
