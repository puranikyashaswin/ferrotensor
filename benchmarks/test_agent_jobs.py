#!/usr/bin/env python3
"""Tests of agent_jobs.py against a stand-in server. No model, no GPU.

    python3 benchmarks/test_agent_jobs.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_jobs  # noqa: E402

TALK = "I think the file is fine."
# What the model of the "bad" script sends, one call a turn: none of them can be done.
BAD_CALLS = [
    ("read_file", "{not json"),
    ("unknown_tool", "{}"),
    ("read_file", '{"path": "../../etc/passwd"}'),
    ("run_check", ""),
    ("read_file", "[1]"),
    ("edit_file", '{"path": "ticket_01/check.py", "old_text": "assert", "new_text": "pass #"}'),
]


def setUpModule():
    for name, value in (("SPREAD_SECONDS", 0.2), ("FAILURE_PAUSE", 0.01)):
        patch = mock.patch.object(agent_jobs, name, value)
        patch.start()
        unittest.addModuleCleanup(patch.stop)


def ticket_of(messages: list) -> tuple:
    """The ticket in work, its folder, and the replies the model has given to it so far."""
    for place in range(len(messages) - 1, -1, -1):
        text = messages[place].get("content") or ""
        if messages[place]["role"] == "user" and text.startswith("Ticket: "):
            row = next(i for i, row in enumerate(agent_jobs.TICKETS) if row[3] in text)
            ticket = agent_jobs.Ticket(row, agent_jobs.TICKETS[row])
            folder = re.search(r"`(ticket_\d+)`", text).group(1)
            return ticket, folder, sum(m["role"] == "assistant" for m in messages[place:])
    raise AssertionError("no ticket in the prompt")


class StandIn(ThreadingHTTPServer):
    """Plays a scripted agent: perfect, done, talk, bad, loop or think. `fault` "busy" fails the first request."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, script="perfect", fault=None, pace=0.0, pieces=1, tokens=None, cached=None, finish="stop",
                 new=2, stall=0.0):
        super().__init__(("127.0.0.1", 0), Answer)
        self.script, self.fault, self.pace, self.pieces = script, fault, pace, pieces
        self.tokens, self.cached, self.finish = tokens, cached, finish
        self.new, self.stall = new, stall
        self.bodies = []
        self.lock = threading.Lock()
        self.busy = self.most = self.closed = 0

    def handle_error(self, request, client_address):
        """A cut stream is part of the tests."""

    def reply(self, body: dict) -> tuple[str, str, list]:
        """Thought, text and calls of a reply. A call is a name and its arguments as sent."""
        ticket, folder, step = ticket_of(body["messages"])
        path = f"{folder}/{agent_jobs.source_name(ticket.module)}"
        if self.script == "talk":
            return "", TALK, []
        if self.script == "loop":
            return "", "", [("read_file", json.dumps({"path": path, "last_line": 5}))]
        if self.script == "bad":
            return ("", "", [BAD_CALLS[step]]) if step < len(BAD_CALLS) else ("", TALK, [])
        if step == 0:
            call = ("read_file", json.dumps({"path": path, "last_line": 5}))
        elif step == 1:
            call = ("edit_file", json.dumps({"path": path, "old_text": ticket.new, "new_text": ticket.old}))
        elif self.script == "done":
            return "", f"I repaired {path}.", []
        else:
            call = ("run_check", "{}")
        return "thought" if self.script == "think" else "", "", [call]


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, data):
        raw = f"data: {data if isinstance(data, str) else json.dumps(data)}\r\n\r\n".encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
        self.wfile.flush()

    def start_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def end_stream(self):
        self.send("[DONE]")
        self.wfile.write(b"0\r\n\r\n")

    def do_POST(self):
        server = self.server
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        if body["messages"][0]["role"] != "system":
            self.start_stream()
            self.send({"choices": [{"delta": {"content": "Hello."}}]})
            self.end_stream()
            return
        with server.lock:
            server.bodies.append(body)
            first = len(server.bodies) == 1
            server.busy += 1
            server.most = max(server.most, server.busy)
        self.in_flight = True
        try:
            if server.fault == "busy" and first:
                text = b'{"error": {"message": "no room in /home/someone/models/x at 10.1.2.3:80"}}'
                self.send_response(503)
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)
                return
            self.stream(body, len(raw))
        except OSError:
            with server.lock:
                server.closed += 1
        finally:
            self.leave()

    def leave(self):
        """Before the end of the reply is sent, so that the next request is not counted with it."""
        with self.server.lock:
            self.server.busy -= self.in_flight
            self.in_flight = False

    def stream(self, body, size):
        server = self.server
        thought, text, calls = server.reply(body)
        self.start_stream()
        time.sleep(server.pace)
        if "tools" not in body:
            text = "".join(
                '```json\n{"tool": "%s", "arguments": %s}\n```' % (name, arguments or "{}")
                for name, arguments in calls) or text
            calls = []
        if thought:
            self.send({"choices": [{"delta": {"reasoning_content": thought}}]})
        for piece in range(server.pieces if text else 0):
            self.send({"choices": [{"delta": {"content": text if not piece else " more"}}]})
            time.sleep(server.pace + (server.stall if not piece else 0))
        for index, (name, arguments) in enumerate(calls):
            call = {"index": index, "id": "call_1", "type": "function",
                    "function": {"name": name, "arguments": arguments}}
            self.send({"choices": [{"delta": {"tool_calls": [call]}}]})
        self.send({"choices": [{"delta": {}, "finish_reason": server.finish}]})
        prompt = server.tokens(body) if server.tokens else size // 4
        usage = {"prompt_tokens": prompt, "completion_tokens": server.new}
        if server.cached is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": server.cached}
        self.send({"choices": [], "usage": usage})
        self.leave()
        self.end_stream()


@contextlib.contextmanager
def serving(server: StandIn):
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def call_main(args: list) -> tuple[int, str, str]:
    out, errors = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(errors):
        code = agent_jobs.main(args)
    return code, out.getvalue(), errors.getvalue()


def run_jobs(server: StandIn, *options: str, jobs: int | None = 1) -> tuple[int, dict, str]:
    """Runs one ticket a job with one agent, unless the options say something else."""
    with serving(server) as url, tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.json"
        args = ["--url", url, "--no-sandbox", "--agents", "1", "--turns", "6", "--tickets", "1",
                "--stop-share", "0", "--out", str(out)]
        if jobs:
            args += ["--jobs", str(jobs)]
        code, printed, errors = call_main(args + list(options))
        report = json.loads(out.read_text(encoding="utf-8"))
        report["file"] = out.read_text(encoding="utf-8")
    return code, report, printed


def check(code: str, timeout: float = 20, files: dict | None = None):
    with tempfile.TemporaryDirectory() as folder:
        for name, text in (files or {}).items():
            (Path(folder) / name).write_text(text, encoding="utf-8")
        return agent_jobs.run_check_process(code, Path(folder), None, timeout)


class Jobs(unittest.TestCase):
    def test_ticket_table_holds(self):
        self.assertGreaterEqual(len(agent_jobs.prepared_tickets()), 20)

    def test_perfect_native_and_text(self):
        for tools in ("native", "text"):
            with self.subTest(tools=tools):
                server = StandIn()
                code, report, _ = run_jobs(server, "--tools", tools, "--tickets", "2")
                self.assertEqual(report["failures"], [])
                self.assertEqual((code, report["finished"], report["tickets_solved"]), (0, 1, 2))
                # A solved ticket ends once the model has had the result, whatever --turns is.
                self.assertEqual(len(server.bodies), 6)

    def test_history_only_grows_and_the_ticket_is_in_it_once(self):
        for tools in ("native", "text"):
            with self.subTest(tools=tools):
                server = StandIn()
                run_jobs(server, "--tools", tools, "--tickets", "3")
                prompts = [body["messages"] for body in server.bodies]
                for before, after in zip(prompts, prompts[1:]):
                    self.assertEqual(json.dumps(after[:len(before)]), json.dumps(before))
                tickets = [m for m in prompts[-1] if m["content"].startswith("Ticket: ")]
                self.assertEqual(len(tickets), 3)
                self.assertTrue(all(prompt[-1]["role"] in ("user", "tool") for prompt in prompts))

    def test_native_calls_go_back_with_their_ids(self):
        server = StandIn()
        run_jobs(server, "--tickets", "2")
        messages = server.bodies[-1]["messages"]
        ids = []
        for place, message in enumerate(messages):
            if message["role"] == "assistant":
                call = message["tool_calls"][0]
                self.assertEqual(messages[place + 1]["tool_call_id"], call["id"])
                ids.append(call["id"])
        self.assertEqual(ids[0], "call_1")
        self.assertEqual(messages[2]["tool_calls"][0]["function"]["name"], "read_file")

    def test_talk_only(self):
        server = StandIn("talk")
        code, report, printed = run_jobs(server, "--turns", "6")
        # The second reply without a call ends the ticket, long before --turns.
        self.assertEqual((code, report["failed"], report["tickets_solved"], len(server.bodies)), (0, 0, 0, 2))
        self.assertEqual((report["given_up"], report["repeated_replies"], report["stuck"]), (1, 1, 0))
        self.assertEqual([body["messages"][-1]["role"] for body in server.bodies], ["user"] * 2)
        self.assertIn("the check does not pass yet", server.bodies[1]["messages"][-1]["content"])
        self.assertIn("equal to an earlier one of their job: 1 of 2 (50%); jobs stuck: 0, tickets given up: 1", printed)

    def test_a_model_that_says_it_is_done_after_the_repair_is_not_told_otherwise(self):
        server = StandIn("done")
        code, report, _ = run_jobs(server, "--tickets", "2")
        self.assertEqual((code, report["tickets_solved"], report["given_up"], len(server.bodies)), (0, 2, 0, 6))
        self.assertNotIn("does not pass yet", json.dumps(server.bodies[-1]))

    def test_the_same_reply_three_times_in_a_row_ends_the_job(self):
        for tools in ("native", "text"):
            with self.subTest(tools=tools):
                server = StandIn("loop")
                code, report, printed = run_jobs(server, "--tools", tools)
                self.assertEqual((code, report["failed"], report["stuck"], len(server.bodies)), (1, 1, 1, 3))
                self.assertEqual((report["repeated_replies"], report["whole_replies"]), (2, 3))
                self.assertIn("stuck: the same reply 3 times in a row", printed)

    def test_the_released_sampling_is_sent_and_named(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generation_config.json"
            path.write_text('{"do_sample": true, "temperature": 0.7, "top_p": 0.8, "top_k": 20, '
                            '"repetition_penalty": 1.1, "eos_token_id": [1, 2]}', encoding="utf-8")
            cases = [([], {}, "none, the server took its own"),
                     (["--generation-config", str(path)], {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
                      "temperature 0.7, top_p 0.8, top_k 20; released with, but not sent: repetition_penalty 1.1"),
                     (["--generation-config", str(path), "--temperature", "0"],
                      {"temperature": 0, "top_p": 0.8, "top_k": 20}, "temperature 0, top_p 0.8, top_k 20")]
            for arguments, sent, named in cases:
                with self.subTest(arguments=arguments[2:]):
                    server = StandIn()
                    _, report, printed = run_jobs(server, *arguments)
                    self.assertEqual(report["sampling"], sent)
                    self.assertIn("sampling asked for: " + named, printed)
                    keys = ("temperature", "top_p", "top_k", "repetition_penalty")
                    for body in server.bodies:
                        self.assertEqual({key: body[key] for key in keys if key in body}, sent)

    def test_each_request_has_a_seed_that_comes_back_in_the_next_run(self):
        first, again, other = StandIn(), StandIn(), StandIn()
        for server, seed in ((first, "1"), (again, "1"), (other, "2")):
            run_jobs(server, "--seed", seed)
        seeds = [[body["seed"] for body in server.bodies] for server in (first, again, other)]
        self.assertEqual(len(set(seeds[0])), 3)
        self.assertEqual(seeds[0], seeds[1])
        self.assertFalse(set(seeds[0]) & set(seeds[2]))

    def test_calls_that_differ_are_no_repeats(self):
        _, report, _ = run_jobs(StandIn())
        self.assertEqual((report["repeated_replies"], report["whole_replies"]), (0, 3))

    def test_texts_hold_every_reply_and_whole_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "texts.jsonl"
            path.write_text("old\n", encoding="utf-8")
            with mock.patch.object(agent_jobs.Tools, "run", lambda *_: "x" * 90000):
                _, report, _ = run_jobs(StandIn(), "--turns", "2", "--texts", str(path))
            lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([line["kind"] for line in lines], ["reply", "tool"] * 2)
        self.assertEqual(lines[1]["result"], "Tool result:\n" + "x" * 90000)
        self.assertEqual([line["turn"] for line in lines], [1, 1, 2, 2])
        self.assertNotIn("xxxx", report["file"])

    def test_broken_tool_calls_count_and_go_back_in_a_form_a_server_reads(self):
        server = StandIn("bad")
        code, report, _ = run_jobs(server, "--turns", "7")
        self.assertEqual((code, report["failed"], report["tickets_solved"]), (0, 0, 0))
        # All but run_check with its empty arguments, which is a good call.
        self.assertEqual((report["tool_calls"], report["tool_bad"]), (6, 5))
        sent = [call["function"]["arguments"] for message in server.bodies[-1]["messages"]
                for call in message.get("tool_calls", [])]
        self.assertTrue(all(isinstance(json.loads(arguments), dict) for arguments in sent))
        self.assertEqual(json.loads(sent[0]), {"invalid_arguments": "{not json"})
        self.assertEqual(sent[3], "{}")
        results = [m["content"] for m in server.bodies[-1]["messages"] if m["role"] == "tool"]
        self.assertIn("leaves the folder", results[2])
        self.assertIn("check files cannot be changed", results[5])

    def test_history_full_and_dropped(self):
        for history in ("full", "dropped"):
            with self.subTest(history=history):
                server = StandIn("think")
                code, _, _ = run_jobs(server, "--history", history)
                replies = [m for m in server.bodies[-1]["messages"] if m["role"] == "assistant"]
                self.assertEqual(code, 0)
                self.assertEqual([m.get("reasoning_content") for m in replies],
                                 ["thought" if history == "full" else None] * 2)
                # A reply without text stays without: the thought must not take its place.
                self.assertEqual([m["content"] for m in replies], ["", ""])

    def test_a_failed_request_is_listed_and_the_place_goes_on(self):
        code, report, printed = run_jobs(StandIn(fault="busy"), jobs=3)
        self.assertEqual((code, report["joined"], report["failed"], report["finished"]), (1, 3, 1, 2))
        self.assertIn("HTTP 503: no room in <path> at <hidden>", report["failures"][0]["reason"])
        self.assertIn("failed: job 1, turn 1", printed)
        for private in ("127.0.0.1", "/home/", "/tmp/", "10.1.2.3", str(Path.home()) + "/"):
            self.assertNotIn(private, report["file"])

    def test_places_stay_full_until_the_time_is_up(self):
        server = StandIn("talk", pace=0.05)
        start = time.perf_counter()
        code, report, _ = run_jobs(server, "--agents", "3", "--minutes", "0.04", "--turns", "2", jobs=None)
        self.assertLess(time.perf_counter() - start, 8)
        self.assertEqual((code, server.most, report["failed"]), (0, 3, 0))
        self.assertGreater(report["joined"], 6)
        self.assertEqual(report["joined"], report["finished"] + report["cut"])
        self.assertLessEqual(report["cut"], 3)
        self.assertTrue(all(turn["started"] < 0.04 * 60 for turn in report["turns"]))

    def test_jobs_caps_the_number_of_jobs(self):
        code, report, _ = run_jobs(StandIn("talk"), "--agents", "2", "--turns", "1", jobs=5)
        self.assertEqual((code, report["joined"], report["finished"]), (0, 5, 5))

    def test_one_at_a_time_runs_the_same_jobs(self):
        many, one = StandIn(), StandIn()
        _, first, _ = run_jobs(many, "--agents", "4", "--tickets", "2", jobs=4)
        _, second, _ = run_jobs(one, "--agents", "4", "--tickets", "2", "--one-at-a-time", jobs=4)
        kept = [[(j["job"], j["tickets_tried"], j["tickets_solved"]) for j in r["jobs"]] for r in (first, second)]
        self.assertEqual(kept[0], kept[1])
        self.assertEqual((one.most, second["agents"], second["tickets_solved"]), (1, 1, 8))

    def test_stopped_jobs_break_off_in_a_stream(self):
        server = StandIn("talk", pace=0.02, pieces=30)
        code, report, _ = run_jobs(server, "--stop-share", "1", jobs=3)
        self.assertEqual((code, report["failed"], report["stopped"], report["broken_off"]), (0, 0, 3, 3))
        self.assertEqual(report["failures"], [])
        deadline = time.perf_counter() + 5
        while server.closed < 3 and time.perf_counter() < deadline:
            time.sleep(0.02)
        self.assertEqual(server.closed, 3)

    def test_context_grows_past_30000_and_ends_the_job_as_finished(self):
        def tokens(body):
            return 2000 + 3500 * sum(m["role"] == "assistant" for m in body["messages"])

        with serving(StandIn(tokens=tokens)) as url, tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.json"
            code, printed, _ = call_main(["--url", url, "--no-sandbox", "--agents", "1", "--jobs", "1",
                                          "--stop-share", "0", "--out", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual((code, report["finished"], report["failed"]), (0, 1, 0))
        self.assertGreater(report["turns_above_30000"], 0)
        # One step of the stand-in's counts above the limit at most.
        self.assertLessEqual(report["largest_prompt"], 43500)
        self.assertGreater(report["first_text_by_prompt"]["above_30000"]["turns"], 0)
        self.assertGreater(len(report["jobs"][0]["tickets_tried"]), 2)

    def test_cached_tokens(self):
        code, report, printed = run_jobs(StandIn(cached=7, tokens=lambda body: 100))
        self.assertEqual((code, report["cached_lower_turns"], report["cache_compared_turns"]), (0, 2, 2))
        self.assertEqual([turn["cached_tokens"] for turn in report["turns"]], [7, 7, 7])
        self.assertIn("2 of 2", printed)
        _, report, printed = run_jobs(StandIn())
        self.assertIsNone(report["cached_share_median"])
        self.assertIn("the server does not say", printed)

    def test_replies_cut_at_max_tokens_are_counted(self):
        _, report, _ = run_jobs(StandIn("talk", finish="length"), "--turns", "2")
        self.assertEqual(report["cut_at_max_tokens"], 2)

    def test_a_stall_shows_in_the_gap_and_in_the_slowest_replies(self):
        _, report, printed = run_jobs(StandIn("talk", pieces=3, stall=0.3, new=16), "--turns", "2")
        self.assertGreaterEqual(report["longest_gap"]["worst"], 0.3)
        self.assertEqual((report["slowest_5_percent"]["slow"], report["slowest_5_percent"]["replies"]), (1, 2))
        self.assertLess(report["slowest_5_percent"]["tokens_per_second"], 15 / 0.3)
        self.assertIn("longest gap between two pieces", printed)

    def test_slowest_replies_leave_out_short_ones(self):
        row = {"error": None, "broken": False, "new_tokens": 101, "writing_seconds": 1.0}
        rows = [dict(row) for _ in range(38)] + [{**row, "writing_seconds": 20.0}, {**row, "writing_seconds": 10.0}]
        rows.append({**row, "new_tokens": 3, "writing_seconds": 60.0})
        # Two of 40: 200 tokens in 30 seconds. The reply of 3 tokens has no say.
        slow = agent_jobs.slow_replies(rows)
        self.assertEqual((slow["slow"], slow["replies"]), (2, 40))
        self.assertAlmostEqual(slow["tokens_per_second"], 200 / 30)

    def test_many_cut_replies_get_a_line(self):
        _, report, printed = run_jobs(StandIn("talk", finish="length"), "--turns", "2")
        self.assertEqual((report["cut_at_max_tokens"], report["whole_replies"]), (2, 2))
        self.assertIn("2 of 2 replies (100%) ended at --max-tokens", printed)
        self.assertIn("solved count is too low", printed)
        for cut, said in ((5, False), (6, True)):
            text = agent_jobs.table({**report, "cut_at_max_tokens": cut, "whole_replies": 100})
            self.assertEqual("ended at --max-tokens" in text, said)

    def test_2048_new_tokens_and_the_context_limit(self):
        def tokens(body):
            return 1000

        server = StandIn("think", tokens=tokens, new=2048)
        _, report, _ = run_jobs(server, "--max-context", "3000")
        self.assertEqual(server.bodies[0]["max_tokens"], 2048)
        # The reply goes back with its thought, so the next prompt would pass the limit.
        self.assertEqual((report["finished"], len(server.bodies)), (1, 1))
        # Without the thought it is short, and the ticket goes on.
        server = StandIn("think", tokens=tokens, new=2048)
        _, report, _ = run_jobs(server, "--max-context", "3000", "--history", "dropped")
        self.assertEqual((report["tickets_solved"], len(server.bodies)), (1, 3))

    def test_cores_and_seconds_of_checks(self):
        _, report, printed = run_jobs(StandIn())
        self.assertEqual(report["cores"], os.cpu_count())
        self.assertGreater(report["check_seconds"], 0)
        self.assertEqual(report["search_seconds"], 0)
        self.assertIn(f"cores of this machine: {os.cpu_count()}; seconds in checks", printed)

    def test_seconds_of_searches(self):
        server = StandIn("bad")
        with mock.patch.dict(globals(), BAD_CALLS=[("search", '{"pattern": "def "}')]):
            _, report, _ = run_jobs(server, "--turns", "2")
        self.assertGreater(report["search_seconds"], 0)

    def test_memory_is_the_highest_of_samples_during_the_run(self):
        values = iter([100, 900])
        with mock.patch.object(agent_jobs, "SAMPLE_SECONDS", 0.01), \
                mock.patch.object(agent_jobs, "gpu_mib", lambda: next(values, 200)):
            _, report, _ = run_jobs(StandIn("talk", pace=0.05), "--turns", "2", "--gpu-memory",
                                    "--server-pid", str(os.getpid()))
        self.assertEqual(report["gpu_peak_mib"], 900)
        if sys.platform == "linux":
            self.assertGreater(report["server_peak_mib"], 1)

    def test_first_and_last_ten_minutes(self):
        row = {"error": None, "broken": False, "place": 1, "new_tokens": 11, "writing_seconds": 1.0,
               "seconds": 2.0, "first_text_seconds": 1.0, "prompt_tokens": 10, "cached_tokens": None,
               "finish_reason": "stop", "tokens_counted_from": "usage", "turn": 1}
        job = agent_jobs.new_job(1, 1)
        job["turns"] = [{**row, "started": 10}, {**row, "started": 900, "writing_seconds": 5.0},
                        {**row, "started": 1700, "writing_seconds": 2.0}]
        options = agent_jobs.parse_options(["--url", "http://x", "--minutes", "30"])
        report = agent_jobs.report_of(options, [job], 1810.0, {"server_peak_mib": None, "gpu_peak_mib": None})
        self.assertEqual([(p["name"], p["median"]) for p in report["phases"]], [("first_ten", 10.0), ("last_ten", 5.0)])
        self.assertIn("first ten", agent_jobs.table(report))

    def test_95th_percentile(self):
        rows = [{"first_text_seconds": value} for value in (9.0, 1.0)]
        self.assertEqual(agent_jobs.seconds_stats(rows)["p95"], 9.0)

    def test_same_seed_same_jobs(self):
        one, two, other = (agent_jobs.parse_options(["--url", "http://x", "--seed", seed, "--stop-share", "0.5"])
                           for seed in ("5", "5", "6"))
        for options in (one, two, other):
            options.active_tickets = agent_jobs.prepared_tickets()
        plan = [[([t.index for t in agent_jobs.job_tickets(o, n)], agent_jobs.stop_turn(o, n))
                 for n in range(1, 9)] for o in (one, two, other)]
        self.assertEqual(plan[0], plan[1])
        self.assertNotEqual(plan[0], plan[2])


class Start(unittest.TestCase):
    def test_refuses_to_run_model_code_without_a_choice(self):
        code, _, errors = call_main(["--url", "http://127.0.0.1:1"])
        self.assertEqual(code, 2)
        self.assertIn("--sandbox COMMAND, or --no-sandbox", errors)
        self.assertEqual(call_main(["--url", "http://x", "--check-tickets"])[0], 0)

    def test_sandbox_that_runs_nothing_and_server_that_is_not_there(self):
        code, _, errors = call_main(["--url", "http://127.0.0.1:1", "--sandbox", "false"])
        self.assertEqual(code, 2)
        self.assertIn("--sandbox", errors)
        code, _, errors = call_main(["--url", "http://127.0.0.1:1", "--sandbox", "env", "--timeout", "5"])
        self.assertEqual(code, 2)
        self.assertIn("does not answer", errors)

    def test_wrong_option(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            agent_jobs.parse_options(["--url", "http://x", "--stop-share", "2"])
        self.assertEqual(raised.exception.code, 2)

    def test_generation_config_that_is_greedy_or_broken(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generation_config.json"
            path.write_text('{"eos_token_id": 2}', encoding="utf-8")
            self.assertEqual(agent_jobs.released_sampling(str(path)), ({"temperature": 0}, {}))
            for text in ("[1]", "{", '{"do_sample": true, "top_p": "high"}'):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), contextlib.redirect_stderr(io.StringIO()) as errors:
                    with self.assertRaises(SystemExit) as raised:
                        agent_jobs.parse_options(["--url", "http://x", "--generation-config", str(path)])
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("--generation-config", errors.getvalue())


class Check(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "the address space limit works on Linux")
    def test_memory_limit(self):
        self.assertEqual(check("x = bytearray(64 << 20)\n").returncode, 0)
        done = check("x = bytearray(1 << 30)\n")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("MemoryError", done.stdout)

    def test_endless_loop_and_endless_output_end(self):
        started = time.perf_counter()
        self.assertNotEqual(check("while True:\n    pass\n", timeout=0.5).returncode, 0)
        done = check("while True:\n    print('x' * 65536)\n", timeout=1)
        self.assertNotEqual(done.returncode, 0)
        self.assertLessEqual(len(done.stdout), 70000)
        self.assertLess(time.perf_counter() - started, 8)

    def test_an_exit_in_the_module_does_not_pass(self):
        for text in ("raise SystemExit(0)\n", "import os\nos._exit(0)\n"):
            with self.subTest(text=text):
                self.assertNotEqual(check("import changed\n", files={"changed.py": text}).returncode, 0)

    def test_an_edit_of_the_same_size_is_seen(self):
        with tempfile.TemporaryDirectory() as folder:
            for value in ("1", "2"):
                (Path(folder) / "changed.py").write_text(f"A = {value}\n", encoding="utf-8")
                code = f"import changed\nassert changed.A == {value}\n"
                self.assertEqual(agent_jobs.run_check_process(code, Path(folder), None).returncode, 0)


class ToolsOfAnAgent(unittest.TestCase):
    def setUp(self):
        self.folder, outside = (tempfile.TemporaryDirectory() for _ in range(2))
        self.addCleanup(self.folder.cleanup)
        self.addCleanup(outside.cleanup)
        self.root = Path(self.folder.name)
        self.ticket = agent_jobs.Ticket(0, agent_jobs.TICKETS[0])
        self.work = self.root / "ticket_01"
        self.ticket.place(self.work)
        (Path(outside.name) / "secret.txt").write_text("secret", encoding="utf-8")
        (self.root / "link.py").symlink_to(Path(outside.name) / "secret.txt")
        (self.root / "checks.py").symlink_to(self.work / "check.py")
        self.tools = agent_jobs.Tools(self.root, self.work, self.ticket, None)

    def test_paths_out_of_the_folder_are_refused(self):
        for path in ("link.py", "../../etc/passwd", "/etc/passwd"):
            self.assertIn("leaves the folder", self.tools.call("read_file", {"path": path}))
        self.assertNotIn("secret", self.tools.call("search", {"pattern": "secret"}))

    def test_search(self):
        (self.work / "long.txt").write_text("needle " + "x" * 5000 + "\n" + "Needle\n" * 80, encoding="utf-8")
        found = self.tools.call("search", {"pattern": "needle"}).splitlines()
        self.assertEqual(found[1], "ticket_01/long.txt:1: needle " + "x" * 293)
        found = self.tools.call("search", {"pattern": "needle", "ignore_case": True, "folder": "ticket_01"})
        self.assertEqual(len(found.splitlines()), 51)
        self.assertIn("ticket_01/textwrap.py:", self.tools.call("search", {"pattern": "def wrap"}))
        self.assertTrue(self.tools.call("search", {"pattern": "("}).startswith("Tool result:\nerror: bad pattern"))

    def test_a_pattern_without_end_is_stopped_and_stops_no_clock(self):
        (self.work / "blow.txt").write_text("a" * 60 + "b\n", encoding="utf-8")
        ticks, done = [time.perf_counter()], threading.Event()

        def tick():
            while not done.wait(0.01):
                ticks.append(time.perf_counter())

        clock = threading.Thread(target=tick)
        clock.start()
        try:
            with mock.patch.object(agent_jobs, "SEARCH_SECONDS", 2.0):
                result = self.tools.call("search", {"pattern": "(a+)+$"})
        finally:
            done.set()
            clock.join()
        ticks.append(time.perf_counter())
        self.assertIn("error: the search did not end", result)
        self.assertGreater(ticks[-1] - ticks[0], 1.9)
        # With re in this process the clock would stand still for the whole search.
        self.assertLess(max(after - before for before, after in zip(ticks, ticks[1:])), 1.0)

    def test_a_list_pattern_of_many_stars_ends_at_once(self):
        (self.work / ("a" * 200)).write_text("", encoding="utf-8")
        started = time.perf_counter()
        self.assertEqual(self.tools.call("list_files", {"pattern": "*a" * 40 + "*b"}),
                         "Tool result:\nno file matches")
        self.assertLess(time.perf_counter() - started, 1)

    def test_list_files(self):
        self.assertEqual(self.tools.call("list_files", {"pattern": "text*"}), "Tool result:\nticket_01/textwrap.py")
        self.assertIn("ticket_01/check.py", self.tools.call("list_files", {}))
        both = "Tool result:\nticket_01/check.py\nticket_01/textwrap.py"
        for pattern in ("ticket_01/*", "./ticket_01/*", "ticket_01/", "ticket_01", "ticket_*/*.py"):
            self.assertEqual(self.tools.call("list_files", {"pattern": pattern}), both, pattern)
        for pattern in (".", "", "./"):
            self.assertEqual(self.tools.call("list_files", {"pattern": pattern}), self.tools.call("list_files", {}))
        self.assertEqual(self.tools.call("list_files", {"pattern": "ticket_02/*"}), "Tool result:\nno file matches")

    def test_the_check_cannot_be_changed(self):
        for path in ("ticket_01/check.py", "checks.py"):
            result = self.tools.call("edit_file", {"path": path, "old_text": "assert", "new_text": "pass #"})
            self.assertIn("cannot be changed", result)
        # Even a check file that was changed by other means is not the one that runs.
        (self.work / "check.py").write_text("pass\n", encoding="utf-8")
        self.assertIn("exit_code: 1", self.tools.call("run_check", {}))

    def test_a_call_without_effect_says_so(self):
        path = self.work / "textwrap.py"
        before = path.read_bytes()
        call = {"path": "ticket_01/textwrap.py"}
        for old, new, told in (("class TextWrapper:", "class TextWrapper:", "old and new text are the same"),
                               ("1: def wrap(", "x", "occurs 0 times, nothing changed. Read the file and copy"),
                               ("def ", "x", "nothing changed. Give more lines")):
            result = self.tools.call("edit_file", {**call, "old_text": old, "new_text": new})
            self.assertTrue(result.startswith("Tool result:\nerror: "), result)
            self.assertIn(told, result)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(self.tools.call("search", {"pattern": "in no file at all"}), "Tool result:\nno line matches")

    def test_results_do_not_name_the_temporary_folder(self):
        for result in (self.tools.call("run_check", {}), self.tools.call("read_file", {"path": "no.py"}),
                       self.tools.call("edit_file", {"path": "no.py"})):
            self.assertNotIn(self.folder.name, result)


if __name__ == "__main__":
    unittest.main()
