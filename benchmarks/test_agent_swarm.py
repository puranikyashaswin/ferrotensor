#!/usr/bin/env python3
"""Tests of agent_swarm.py against a stand-in server. No model, no GPU.

    python3 benchmarks/test_agent_swarm.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_swarm  # noqa: E402


class StandIn(ThreadingHTTPServer):
    """Writes `words` pieces of text, `pace` seconds apart. `fault` hits agent 2."""

    daemon_threads = True
    request_queue_size = 128

    def __init__(self, words=5, pace=0.0, usage=True, fault=None, key="content"):
        super().__init__(("127.0.0.1", 0), Answer)
        self.words, self.pace, self.usage, self.fault, self.key = words, pace, usage, fault, key
        self.bodies = []

    def handle_error(self, request, client_address):
        """A cut stream is part of the tests."""


class Answer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, data, end="\r\n"):
        raw = (f"data: {data if isinstance(data, str) else json.dumps(data)}" + end * 2).encode()
        self.wfile.write(b"%x\r\n%s\r\n" % (len(raw), raw))
        self.wfile.flush()

    def do_POST(self):
        server = self.server
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw)
        server.bodies.append((self.path, raw))
        first = body["messages"][1]["content"] if len(body["messages"]) > 1 else ""
        fault = server.fault if first.split(":")[0].split("-")[1:2] == ["2"] else None
        if fault == "busy":
            text = b'{"error": {"message": "too many requests"}}'
            self.send_response(503)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        time.sleep(server.pace * 3)
        if fault == "error":
            self.send({"error": {"message": "out of memory"}})
        elif fault != "empty":
            for word in range(server.words):
                if word:
                    time.sleep(server.pace)
                self.send({"choices": [{"delta": {server.key: f"w{word} "}}]}, end="\n")
                if fault == "cut":
                    self.close_connection = True
                    return
        self.send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        if server.usage:
            self.send({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": server.words}})
        self.send("[DONE]")
        self.wfile.write(b"0\r\n\r\n")


def swarm(server: StandIn, *options: str) -> tuple[int, dict, str]:
    """Runs the script. Returns the exit code, the JSON report and the printed text."""
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    printed = io.StringIO()
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.json"
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            code = agent_swarm.main(["--url", url, "--out", str(out), "--timeout", "10", *options])
        report = json.loads(out.read_text(encoding="utf-8"))
    server.shutdown()
    server.server_close()
    return code, report, printed.getvalue()


class AgentSwarm(unittest.TestCase):
    def test_the_speed_is_the_pace_of_the_server(self):
        code, report, _ = swarm(StandIn(words=20, pace=0.03), "--agents", "1,4", "--turns", "2")
        self.assertEqual(code, 0)
        for one in report["rounds"]:
            self.assertEqual(one["finished"], one["agents"])
            self.assertEqual(one["new_tokens"], one["agents"] * 40)
            # 19 gaps. The start, with its empty piece, lies before the first text.
            for key in ("slowest", "median", "fastest"):
                # A busy machine writes slower than the pace, never faster.
                self.assertLess(one[key], 1.05 / 0.03)
                self.assertGreater(one[key], 0.6 / 0.03)
            self.assertLess(one["slowest_with_waiting"], one["slowest"])
            self.assertGreaterEqual(one["first_text_first_turn"]["median"], 0.09)

    def test_fifty_agents_finish(self):
        code, report, _ = swarm(StandIn(pace=0.001), "--agents", "50", "--turns", "3")
        self.assertEqual((code, report["rounds"][0]["finished"]), (0, 50))

    def test_a_fault_stops_one_agent_and_is_named(self):
        reasons = {
            "busy": "HTTP 503: too many requests",
            "cut": "",
            "error": "error in the stream: out of memory",
            "empty": "empty reply",
        }
        for fault, reason in reasons.items():
            with self.subTest(fault=fault):
                code, report, printed = swarm(StandIn(pace=0.001, fault=fault), "--agents", "3", "--turns", "2")
                one = report["rounds"][0]
                self.assertEqual((code, one["finished"], len(one["failures"])), (1, 2, 1))
                self.assertEqual((one["failures"][0]["agent"], one["failures"][0]["turn"]), (2, 1))
                self.assertIn(reason, one["failures"][0]["reason"])
                self.assertIn("failed: 3 agents, agent 2, turn 1", printed)
                self.assertNotIn("no token counts", printed)
                self.assertIsNone(one["slowest"])

    def test_without_usage_the_pieces_count(self):
        _, report, printed = swarm(StandIn(usage=False, pace=0.001), "--agents", "1", "--turns", "1")
        one = report["rounds"][0]
        self.assertEqual((one["new_tokens"], one["tokens_counted_from"]), (5, "chunks"))
        self.assertIn("each piece of text counts as one token", printed)

    def test_thoughts_count_as_text(self):
        for key in ("reasoning_content", "reasoning"):
            code, report, _ = swarm(StandIn(key=key, pace=0.001), "--agents", "1", "--turns", "2")
            self.assertEqual((code, report["rounds"][0]["new_tokens"]), (0, 10))

    def test_the_work_is_the_same_in_every_run(self):
        runs = []
        for _ in range(2):
            server = StandIn()
            swarm(server, "--agents", "2,3", "--turns", "3", "--seed", "7", "--extra-body", '{"ignore_eos": true}')
            runs.append(sorted(server.bodies))
        self.assertEqual(runs[0], runs[1])
        bodies = [json.loads(raw) for _, raw in runs[0]]
        self.assertTrue(all(body["ignore_eos"] and body["seed"] == 7 for body in bodies))
        bodies = [body for body in bodies if len(body["messages"]) > 1]
        self.assertEqual({body["messages"][0]["content"] for body in bodies}, {agent_swarm.SYSTEM_PROMPT})
        self.assertEqual(len({body["messages"][1]["content"] for body in bodies}), 5)
        longest = max(bodies, key=lambda body: len(body["messages"]))["messages"]
        self.assertEqual([message["role"] for message in longest[1:]], ["user", "assistant"] * 2 + ["user"])
        self.assertTrue(longest[3]["content"].startswith("Tool result:\n"))

    def test_min_speed(self):
        self.assertEqual(swarm(StandIn(pace=0.02), "--agents", "2", "--turns", "1", "--min-speed", "500")[0], 1)
        self.assertEqual(swarm(StandIn(pace=0.02), "--agents", "2", "--turns", "1", "--min-speed", "5")[0], 0)

    def test_the_report_has_no_address(self):
        _, report, _ = swarm(StandIn(), "--agents", "1", "--turns", "1")
        self.assertNotIn("127.0.0.1", json.dumps(report))

    def test_options(self):
        for url in ("http://a:1", "http://a:1/", "http://a:1/v1", "http://a:1/v1/"):
            self.assertEqual(agent_swarm.endpoint(url), ("http", "a", 1, "/v1/chat/completions"))
        self.assertEqual(agent_swarm.endpoint("https://a/x")[2:], (443, "/x/v1/chat/completions"))
        for bad in (["--url", "a:1"], ["--agents", "0"], ["--turns", "0"], ["--extra-body", "[]"], ["--min-speed", "nan"]):
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                agent_swarm.parse_options(["--url", "http://a", *bad])
            self.assertEqual(stop.exception.code, 2)

    def test_no_server(self):
        with StandIn() as server:
            port = server.server_address[1]
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(agent_swarm.main(["--url", f"http://127.0.0.1:{port}"]), 2)


if __name__ == "__main__":
    unittest.main()
