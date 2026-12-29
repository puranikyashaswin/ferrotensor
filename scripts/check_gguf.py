#!/usr/bin/env python3
"""Checks that a GGUF file from `ferrotensor export-gguf` gives in llama.cpp and
in Ollama the token ids that Ferrotensor gives on the model it came from.

    scripts/check_gguf.py MODEL_DIR FILE.gguf [--prompts FILE] \\
        [--llama-server PATH] [--ollama PATH] [--reference FILE]

For every prompt it compares the ids of the prompt, then the next 64 greedy
ids. Ferrotensor's ids come from the example `greedy_ids`, which this script
runs with cargo, or from a file that example wrote earlier (`--reference`), on
a machine with a graphics card for instance. The conversations among the prompts
go through the chat template in the file as well, and the date that some
templates print is set back to the day of Ferrotensor's rendering.

At the first id that differs, both programs' log-probabilities after the same
ids are compared (a log-probability is the logit less one number for the whole
step, so order and gaps are those of the logits). The step is a near tie when
the two ids lie no further apart than twice the largest difference between the
programs, and that difference is at most 1e-2, the f16 tolerance of
`ferrotensor-trainer/tests/family_parity.rs`. A near tie is reported and the
comparison goes on from Ferrotensor's id; anything else is a mismatch. So is a
largest difference above 0.2 where all ids agree: the right files of nine models
stay below 0.12, and a norm epsilon that is off by a factor of ten gives 0.36
and more, or changes an id. One wrong file stays below it: SmolLM2-135M with an
epsilon of 1e-6 for 1e-5 gives 0.08 and passes.

Exit code 0: everything matches; 1: a mismatch; 2: a program could not run.
Needs Python 3.9 and nothing beside it.
"""

import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-2
LARGEST = 0.2
CANDIDATES = 20
STARTUP_TIMEOUT = 120.0
REQUEST_TIMEOUT = 300.0
SHUTDOWN_TIMEOUT = 10.0
# How chat templates write the date.
DATES = ("%d %b %Y", "%d %B %Y", "%B %d, %Y", "%Y-%m-%d")
# Nothing but the largest logit decides: llama.cpp's and Ollama's penalties
# would change it.
GREEDY = {"temperature": 0, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0}


class CannotRun(Exception):
    """A program or a file this check needs does not work."""


class Mismatch(Exception):
    """The two programs do not give the same ids."""


def post(url, body, timeout=REQUEST_TIMEOUT):
    if timeout <= 0:
        raise CannotRun(f"{url}: timeout must be positive, got {timeout}")
    data = json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    deadline = time.monotonic() + timeout
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            chunks = []
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out after {timeout:g}s")
                raw = getattr(answer, "fp", None)
                sock = getattr(getattr(raw, "raw", None), "_sock", None)
                if sock is not None:
                    sock.settimeout(remaining)
                chunk = answer.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return json.loads(b"".join(chunks))
    except urllib.error.HTTPError as error:
        raise CannotRun(f"{url}: {error.code} {error.read().decode(errors='replace')}") from error
    except (OSError, TimeoutError) as error:
        raise CannotRun(f"{url}: {error}") from error


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def server(
    command,
    log,
    health,
    env=None,
    startup_timeout=STARTUP_TIMEOUT,
    shutdown_timeout=SHUTDOWN_TIMEOUT,
):
    """Runs `command` until the block ends, waiting at most `startup_timeout`
    seconds for `health` to answer."""
    if startup_timeout <= 0:
        raise CannotRun(f"startup timeout must be positive, got {startup_timeout}")
    with open(log, "wb") as out:
        try:
            process = subprocess.Popen(command, stdout=out, stderr=out, env=env)
        except OSError as error:
            raise CannotRun(f"cannot start {command[0]}: {error}") from error
    try:
        deadline = time.monotonic() + startup_timeout
        while True:
            if process.poll() is not None:
                tail = "\n".join(Path(log).read_text(errors="replace").splitlines()[-15:])
                raise CannotRun(f"{command[0]} ended with code {process.returncode}:\n{tail}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = "\n".join(Path(log).read_text(errors="replace").splitlines()[-15:])
                raise CannotRun(
                    f"{command[0]} did not answer {health} within {startup_timeout:g}s:\n{tail}"
                )
            try:
                urllib.request.urlopen(health, timeout=min(5.0, remaining)).close()
                break
            except (OSError, TimeoutError):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    tail = "\n".join(Path(log).read_text(errors="replace").splitlines()[-15:])
                    raise CannotRun(
                        f"{command[0]} did not answer {health} within {startup_timeout:g}s:\n{tail}"
                    )
                time.sleep(min(0.2, remaining))
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=shutdown_timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class LlamaServer:
    """The HTTP interface of llama.cpp's `llama-server`."""

    def __init__(self, port, timeout=REQUEST_TIMEOUT):
        self.url = f"http://127.0.0.1:{port}"
        self.timeout = timeout

    def tokenize(self, text):
        body = {"content": text, "add_special": True, "parse_special": True}
        return post(self.url + "/tokenize", body, timeout=self.timeout)["tokens"]

    def without_bos(self, text, ids):
        """`text`, whose ids are `ids`, less a BOS that the program would add
        once more."""
        if self.tokenize(text) != ids[:1] + ids:
            return text
        detok = post(self.url + "/detokenize", {"tokens": ids[:1]}, timeout=self.timeout)
        return text.removeprefix(detok["content"])

    def complete(self, ids, count, **extra):
        """Up to `count` greedy ids after `ids`, and for each the
        log-probabilities of the best candidates; then the text, and the same
        steps as text, as Ollama's own interface gives them."""
        body = {
            **GREEDY,
            "prompt": ids,
            "n_predict": count,
            "n_probs": CANDIDATES,
            "return_tokens": True,
            "cache_prompt": False,
            **extra,
        }
        answer = post(self.url + "/completion", body, timeout=self.timeout)
        listed = [
            (step["id"], {c["id"]: c["logprob"] for c in step["top_logprobs"]})
            for step in answer.get("completion_probabilities", [])
        ]
        # The server lists no step whose text ends inside a character. When one
        # id makes both the start and the end of a character, it lists the end,
        # so match from the last step back.
        steps = []
        for token in reversed(answer["tokens"]):
            found = listed and listed[-1][0] == token
            steps.append(listed.pop()[1] if found else None)
        shown = as_text(answer.get("completion_probabilities", []))
        return answer["tokens"], steps[::-1], (answer["content"], shown)

    def candidates(self, ids):
        """The log-probabilities of the best candidates after `ids`."""
        # They are read before sampling, so forcing a token of plain text
        # makes the server list the step whatever the best token is.
        plain = post(
            self.url + "/tokenize",
            {"content": "a", "add_special": False},
            timeout=self.timeout,
        )["tokens"][0]
        return self.complete(ids, 1, logit_bias=[[plain, 1000.0]])[1][0]


def rendered_ids(program, text, reference):
    """The ids of `text`, which a chat template has just printed, with the day
    of the reference in place of today, by the local clock as by UTC."""
    then = datetime.fromtimestamp(reference["time"], timezone.utc)
    for today in {date.today(), datetime.now(timezone.utc).date()}:
        for form in DATES:
            text = text.replace(today.strftime(form), then.strftime(form))
    return program.tokenize(text)


def expect_ids(expected, got, what):
    """Raises a Mismatch that names the first of the ids `got` that differs."""
    if got == expected:
        return
    at = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), None)
    at = min(len(expected), len(got)) if at is None else at
    raise Mismatch(
        f"{what} has {len(expected)} ids in Ferrotensor and {len(got)} here; from id "
        f"{at + 1} on {expected[at:at + 5]} and {got[at:at + 5]}"
    )


def as_text(steps):
    """The token of each of the listed `steps` with its candidates, all as text."""
    return [
        (step["token"], {c["token"]: c["logprob"] for c in step["top_logprobs"]}) for step in steps
    ]


def check_ollama_text(response, response_logprobs, runner_text, runner_steps):
    """Compares Ollama's `/api/generate` text with its runner's text. Both can
    represent incomplete or invalid UTF-8 byte tokens differently (trailing or
    interior U+FFFD) even when every generated token id matches; two runs of
    one program can also part at a near tie."""
    if response == runner_text:
        return []
    pairs = enumerate(zip(runner_steps, as_text(response_logprobs)), 1)
    parted = next(((n, a, b) for n, (a, b) in pairs if a[0] != b[0]), None)
    if parted is not None:
        step, (pick, ours), (other, theirs) = parted
        where = f"text {step} of /api/generate: {other!r}, its runner {pick!r}"
        return ["near tie at " + near_tie(where, ours, theirs, pick, other, ours_err=Mismatch)[0]]
    if response.replace("\ufffd", "") != runner_text.replace("\ufffd", ""):
        raise Mismatch(f"/api/generate gave {response!r}, not {runner_text!r}")
    return []


def _finite_logprob(value, who, where, err_cls):
    """Returns `float(value)` when `value` is a finite number, else raises
    `err_cls` naming `who`, `where`, and the bad value (such as JSON `null`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise err_cls(f"{who} log-probability at {where} is {value!r}, not a finite number")
    return float(value)


def _finite_map(mapping, who, where, err_cls):
    return {k: _finite_logprob(v, who, f"{where} (token {k!r})", err_cls) for k, v in mapping.items()}


def near_tie(where, ours, theirs, pick, other, ours_err=CannotRun):
    """The report of a step where one program picks `pick` by its candidates
    `ours` and the other `other` by `theirs`, with the largest difference; a
    Mismatch when it is no near tie."""
    if not theirs or other not in ours or pick not in theirs:
        raise Mismatch(f"{where}, which is not among the other's {CANDIDATES} best")
    ours = _finite_map(ours, "reference", where, ours_err)
    theirs = _finite_map(theirs, "server", where, Mismatch)
    difference = max(abs(ours[i] - theirs[i]) for i in ours.keys() & theirs.keys())
    gap = max(ours[pick] - ours[other], theirs[other] - theirs[pick])
    where += f", gap {gap:.2e}, largest difference {difference:.2e}"
    if gap > 2 * difference or difference > TOLERANCE:
        raise Mismatch(where)
    return where, difference


def compare_reply(reference, program):
    """Compares the reply of `program` with `reference`; returns its first run
    as text, the near ties, the largest log-probability difference seen, and
    the number of steps whose log-probabilities were compared."""
    prompt, ids = reference["prompt_ids"], reference["ids"]
    top = reference["top"]
    if len(top) < len(ids):
        raise Mismatch(f"reference has {len(top)} candidate tables for {len(ids)} tokens")
    done, ties, largest, compared, text = 0, [], 0.0, 0, None
    while done < len(ids):
        got, steps, shown = program.complete(prompt + ids[:done], len(ids) - done)
        text = shown if text is None else text
        if not got:
            raise Mismatch(f"no token after {done} of {len(ids)}")
        if len(got) != len(steps):
            raise Mismatch(f"server returned {len(got)} tokens and {len(steps)} probability tables")
        if len(got) > len(ids) - done:
            raise Mismatch(
                f"server returned {len(got)} tokens when at most {len(ids) - done} were requested"
            )
        for token, candidates in zip(got, steps):
            step_where = f"token {done + 1}"
            ours = _finite_map(dict(top[done]), "reference", step_where, CannotRun)
            if token == ids[done]:
                if candidates:
                    shared = ours.keys() & candidates.keys()
                    if shared:
                        compared += 1
                        step_diff = max(
                            abs(
                                ours[i]
                                - _finite_logprob(
                                    candidates[i],
                                    "server",
                                    f"{step_where} (token {i!r})",
                                    Mismatch,
                                )
                            )
                            for i in shared
                        )
                        largest = max(largest, step_diff)
                done += 1
                continue
            theirs = candidates or program.candidates(prompt + ids[:done]) or {}
            where = f"token {done + 1}: Ferrotensor {ids[done]}, here {token}"
            where, difference = near_tie(where, ours, theirs, ids[done], token)
            ties.append(where)
            compared += 1
            largest = max(largest, difference)
            done += 1
            break
    if compared == 0:
        raise Mismatch(f"no step of {len(ids)} had log-probabilities to compare")
    return text, ties, largest, compared


def check(name, prompts, references, program, extra):
    """Runs every prompt in `program` and prints a line for each; `extra` is
    called with what only this program can compare and returns its notes.
    Returns whether all prompts match."""
    matched, all_ties, largest, total_compared, total_steps = 0, 0, 0.0, 0, 0
    for number, (prompt, reference) in enumerate(zip(prompts, references), 1):
        try:
            if "raw" in prompt:
                got = program.tokenize(prompt["raw"])
                expect_ids(reference["prompt_ids"], got, "the prompt")
            text, ties, difference, compared = compare_reply(reference, program)
            if difference > LARGEST:
                raise Mismatch(f"all ids agree, but the largest difference is {difference:.2e}")
            notes = extra(prompt, reference, text)
        except Mismatch as fault:
            print(f"{name}: prompt {number}: MISMATCH: {fault}", flush=True)
            continue
        matched += 1
        all_ties += len(ties)
        total = len(reference["ids"])
        exact = total - len(ties)
        total_compared += compared
        total_steps += total
        largest = max(largest, difference)
        if ties:
            tie_word = "near tie" if len(ties) == 1 else "near ties"
            ids_summary = f"{exact} of {total} greedy ids match ({len(ties)} {tie_word})"
        else:
            ids_summary = f"{total} greedy ids match"
        print(
            f"{name}: prompt {number}: {len(reference['prompt_ids'])} prompt ids and "
            f"{ids_summary}, largest difference {difference:.2e} "
            f"({compared} of {total} steps compared)",
            flush=True,
        )
        for tie in ties:
            print(f"{name}: prompt {number}: near tie at {tie}", flush=True)
        for note in notes:
            print(f"{name}: prompt {number}: note: {note}", flush=True)
    print(
        f"{name}: {matched} of {len(prompts)} prompts match, {all_ties} near ties, "
        f"{total_compared} of {total_steps} steps compared, "
        f"largest difference of a log-probability {largest:.2e}",
        flush=True,
    )
    return matched == len(prompts) and total_compared > 0


def messages_of(prompt):
    system = [{"role": "system", "content": prompt["system"]}] if "system" in prompt else []
    turns = enumerate(prompt["chat"])
    return system + [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in turns]


def run_llama_server(
    path,
    gguf,
    context,
    folder,
    prompts,
    references,
    startup_timeout=STARTUP_TIMEOUT,
    request_timeout=REQUEST_TIMEOUT,
):
    port = free_port()
    command = [path, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port)]
    command += ["-c", str(context), "-np", "1"]
    program = LlamaServer(port, timeout=request_timeout)

    def chat_template(prompt, reference, _):
        if "chat" in prompt:
            body = {"messages": messages_of(prompt)}
            text = post(program.url + "/apply-template", body, timeout=request_timeout)["prompt"]
            got = rendered_ids(program, text, reference)
            expect_ids(reference["prompt_ids"], got, "the rendered conversation")
        return []

    with server(
        command,
        folder / "llama-server.log",
        program.url + "/health",
        startup_timeout=startup_timeout,
    ):
        return check("llama.cpp", prompts, references, program, chat_template)


def run_ollama(
    path,
    gguf,
    context,
    folder,
    prompts,
    references,
    startup_timeout=STARTUP_TIMEOUT,
    request_timeout=REQUEST_TIMEOUT,
):
    port, log = free_port(), folder / "ollama.log"
    url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "OLLAMA_HOST": f"127.0.0.1:{port}",
        "OLLAMA_MODELS": str(folder / "ollama"),
        "OLLAMA_NUM_PARALLEL": "1",
    }
    (folder / "Modelfile").write_text(f"FROM {gguf}\n")
    with server(
        [path, "serve"],
        log,
        url + "/api/version",
        env,
        startup_timeout=startup_timeout,
    ):
        create = [path, "create", "check", "-f", str(folder / "Modelfile")]
        try:
            made = subprocess.run(
                create,
                env=env,
                capture_output=True,
                text=True,
                timeout=startup_timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise CannotRun(f"ollama create timed out after {startup_timeout:g}s") from error
        if made.returncode != 0:
            raise CannotRun(f"ollama create: {made.stderr[-2000:]}")
        options = {**GREEDY, "num_ctx": context, "top_p": 1, "min_p": 0, "seed": 0}

        def generate(text, count):
            body = {"model": "check", "prompt": text, "raw": True, "stream": False}
            body["options"] = {**options, "num_predict": count}
            body |= {"logprobs": True, "top_logprobs": CANDIDATES, "keep_alive": -1}
            return post(url + "/api/generate", body, timeout=request_timeout)

        generate("a", 1)
        # Ollama's own interface gives text and no ids. The ids come from the
        # llama-server it has started for the model, with the flags it gave it.
        ports = re.findall(r"--port[ =]+(\d+)", log.read_text(errors="replace"))
        if not ports:
            raise CannotRun("ollama's log names no port of its runner")

        program = LlamaServer(int(ports[-1]), timeout=request_timeout)

        def own_interface(prompt, reference, text):
            ids = reference["prompt_ids"]
            if "chat" in prompt:
                body = {"model": "check", "messages": messages_of(prompt), "options": options}
                body |= {"stream": False, "_debug_render_only": True, "keep_alive": -1}
                shown = post(url + "/api/chat", body, timeout=request_timeout)["_debug_info"][
                    "rendered_template"
                ]
                expect_ids(ids, rendered_ids(program, shown, reference), "/api/chat's prompt")
            answer = generate(program.without_bos(reference["text"], ids), len(reference["ids"]))
            count = answer.get("prompt_eval_count")
            if count != len(ids):
                raise Mismatch(f"/api/generate read {count} prompt ids, not {len(ids)}")
            return check_ollama_text(
                answer["response"], answer.get("logprobs") or [], text[0], text[1]
            )

        return check("ollama", prompts, references, program, own_interface)


def make_reference(model, prompts, tokens, out):
    command = ["cargo", "run", "--release", "--quiet", "-p", "ferrotensor-trainer"]
    command += ["--example", "greedy_ids", "--", str(model), str(prompts), str(out), str(tokens)]
    try:
        code = subprocess.run(command, cwd=HERE.parent).returncode
    except OSError as error:
        raise CannotRun(f"cannot start cargo: {error}") from error
    if code != 0:
        raise CannotRun(f"the example greedy_ids ended with code {code}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="the model directory the file came from")
    parser.add_argument("gguf", type=Path)
    parser.add_argument("--prompts", type=Path, default=HERE / "gguf_prompts.jsonl")
    parser.add_argument("--reference", type=Path, help="ids greedy_ids wrote for these prompts")
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="greedy tokens per prompt when generating a reference (default: 64; cannot be combined with --reference)",
    )
    parser.add_argument("--llama-server", metavar="PATH", help="llama.cpp's llama-server")
    parser.add_argument("--ollama", metavar="PATH", help="the ollama program")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=STARTUP_TIMEOUT,
        help="seconds to wait for a server to become healthy",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=REQUEST_TIMEOUT,
        help="seconds to wait for each HTTP request/completion",
    )
    args = parser.parse_args(argv)
    if not (args.llama_server or args.ollama):
        parser.error("name --llama-server, --ollama or both")
    if args.reference is not None and args.tokens is not None:
        parser.error(
            "--tokens cannot be used with --reference (reply length comes from the reference file)"
        )
    tokens = 64 if args.tokens is None else args.tokens
    if tokens <= 0:
        parser.error("--tokens must be at least 1")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    folder = Path(tempfile.mkdtemp(prefix="check_gguf."))
    try:
        reference = args.reference
        if reference is None:
            reference = folder / "reference.jsonl"
            make_reference(args.model.resolve(), args.prompts.resolve(), tokens, reference)
        prompts = [json.loads(line) for line in args.prompts.read_text("utf-8").splitlines()]
        references = [json.loads(line) for line in reference.read_text("utf-8").splitlines()]
        if not prompts:
            raise CannotRun(f"{args.prompts} has no prompts")
        if len(prompts) != len(references):
            raise CannotRun(f"{reference} holds {len(references)} replies to {len(prompts)} prompts")
        for idx, reply in enumerate(references, 1):
            if not reply.get("prompt_ids"):
                raise CannotRun(f"{reference}: prompt {idx} has no prompt_ids")
            if not reply.get("ids"):
                raise CannotRun(f"{reference}: prompt {idx} has an empty reply")
            for step_idx, table in enumerate(reply.get("top", []), 1):
                for tok_id, lp in table:
                    _finite_logprob(
                        lp,
                        "reference",
                        f"{reference} prompt {idx} step {step_idx} (token {tok_id!r})",
                        CannotRun,
                    )
        longest = max(len(r["prompt_ids"]) + len(r["ids"]) for r in references)
        run = (
            args.gguf.resolve(),
            longest + 1,
            folder,
            prompts,
            references,
            args.startup_timeout,
            args.request_timeout,
        )
        matches = []
        if args.llama_server:
            matches.append(run_llama_server(args.llama_server, *run))
        if args.ollama:
            matches.append(run_ollama(args.ollama, *run))
    except (CannotRun, OSError, ValueError, KeyError) as error:
        print(f"check_gguf: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return 0 if all(matches) else 1


if __name__ == "__main__":
    sys.exit(main())
