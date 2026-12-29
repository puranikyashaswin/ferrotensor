#!/usr/bin/env python3
"""Unit tests for scripts/check_gguf.py."""

import contextlib
import io
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_gguf  # noqa: E402


def _ollama_step(token, top):
    return {"token": token, "top_logprobs": [{"token": k, "logprob": v} for k, v in top.items()]}


def _ref_64():
    return {
        "prompt_ids": [1, 2, 3],
        "ids": list(range(100, 164)),
        "top": [[(tok, -0.1), (tok + 1000, -0.5)] for tok in range(100, 164)],
    }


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
            check_gguf.check_ollama_text(
                "hello world", ollama_logprobs, "hello world\ufffd", runner_steps
            ),
            [],
        )
        self.assertEqual(
            check_gguf.check_ollama_text(
                "hello\ufffd\ufffd world",
                ollama_logprobs,
                "hello\ufffd world\ufffd",
                runner_steps,
            ),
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


class CompareAndCheckTests(unittest.TestCase):
    def test_check_passes_within_largest_bound_and_fails_above_largest(self):
        # Exercises check() directly so deleting the `difference > LARGEST`
        # refusal fails this test.
        class FakeProgram:
            def __init__(self, delta):
                self.delta = delta

            def tokenize(self, text):
                return [1, 2, 3]

            def complete(self, ids, count, **extra):
                out_ids = list(range(100, 100 + count))
                steps = [{tok: -0.1 + self.delta} for tok in out_ids]
                return out_ids, steps, ("ok", [])

        ref = _ref_64()
        prompts = [{"raw": "hi"}]

        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            ok = check_gguf.check("test", prompts, [ref], FakeProgram(0.05), lambda *_: [])
        self.assertTrue(ok)
        self.assertIn("64 greedy ids match", buf_ok.getvalue())
        self.assertIn("64 of 64 steps compared", buf_ok.getvalue())

        buf_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_bad):
            bad = check_gguf.check("test", prompts, [ref], FakeProgram(0.30), lambda *_: [])
        self.assertFalse(bad)
        self.assertIn("MISMATCH: all ids agree, but the largest difference is", buf_bad.getvalue())
        self.assertIn("0 of 1 prompts match", buf_bad.getvalue())

    def test_near_tie_prints_63_of_64_and_never_64_greedy_ids_match(self):
        # Pt 7: when 1 of 64 tokens differs via a near tie, print "63 of 64"
        # and the near tie, never "64 greedy ids match".
        ref = _ref_64()
        # Token 13 (index 12): Ferrotensor picks 112 (-0.500), runner-up 1112 (-0.501).
        ref["top"][12] = [(112, -0.500), (1112, -0.501)]

        class NearTieProgram:
            def tokenize(self, text):
                return [1, 2, 3]

            def complete(self, ids, count, **extra):
                start = len(ids) - len(ref["prompt_ids"])
                out_ids = []
                steps = []
                for idx in range(start, start + count):
                    if idx == 12 and start == 0:
                        out_ids.append(1112)
                        steps.append({1112: -0.500, 112: -0.502})
                    else:
                        tok = ref["ids"][idx]
                        out_ids.append(tok)
                        steps.append({tok: -0.1})
                return out_ids, steps, ("ok", [])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = check_gguf.check("llama.cpp", [{"raw": "hi"}], [ref], NearTieProgram(), lambda *_: [])
        out = buf.getvalue()
        self.assertTrue(ok, out)
        self.assertIn("63 of 64 greedy ids match (1 near tie)", out)
        self.assertNotIn("and 64 greedy ids match", out)
        self.assertIn("near tie at token 13: Ferrotensor 112, here 1112", out)
        self.assertIn("64 of 64 steps compared", out)

    def test_step_probability_count_and_zero_compared_fails(self):
        # Pt 8: count steps with compared log-probabilities, print the count,
        # and fail when 0 steps were compared.
        ref = _ref_64()

        class PartialProbsProgram:
            def __init__(self, every):
                self.every = every

            def tokenize(self, text):
                return [1, 2, 3]

            def complete(self, ids, count, **extra):
                out_ids = list(range(100, 100 + count))
                if self.every == 0:
                    steps = [None] * count
                else:
                    steps = [
                        ({tok: -0.12} if i % self.every == 0 else None)
                        for i, tok in enumerate(out_ids)
                    ]
                return out_ids, steps, ("ok", [])

        # Partial probabilities: 32 of 64 steps compared -> passes and prints count.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = check_gguf.check(
                "llama.cpp", [{"raw": "hi"}], [ref], PartialProbsProgram(2), lambda *_: []
            )
        out = buf.getvalue()
        self.assertTrue(ok, out)
        self.assertIn("32 of 64 steps compared", out)

        # Zero probabilities compared: compare_reply raises Mismatch and check() fails.
        with self.assertRaises(check_gguf.Mismatch):
            check_gguf.compare_reply(ref, PartialProbsProgram(0))
        buf_zero = io.StringIO()
        with contextlib.redirect_stdout(buf_zero):
            ok_zero = check_gguf.check(
                "llama.cpp", [{"raw": "hi"}], [ref], PartialProbsProgram(0), lambda *_: []
            )
        self.assertFalse(ok_zero)
        self.assertIn("MISMATCH: no step of 64 had log-probabilities to compare", buf_zero.getvalue())

        # Disjoint candidate keys (no shared token id) also counts as 0 steps compared.
        class DisjointProbsProgram:
            def complete(self, ids, count, **extra):
                out_ids = list(range(100, 100 + count))
                steps = [{99999: -0.1} for _ in out_ids]
                return out_ids, steps, ("ok", [])

        with self.assertRaises(check_gguf.Mismatch):
            check_gguf.compare_reply(ref, DisjointProbsProgram())

    def test_refuses_zero_tokens_conflicting_tokens_and_empty_replies(self):
        # Refuse --tokens 0, --tokens combined with --reference, empty prompts,
        # mismatched prompt/reference counts, empty prompt_ids, empty reply,
        # and empty server reply, asserting exact refusal text in stderr.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts_path = root / "prompts.jsonl"
            ref_path = root / "ref.jsonl"
            prompts_path.write_text('{"raw": "hi"}\n', encoding="utf-8")
            ref_path.write_text(json.dumps(_ref_64()) + "\n", encoding="utf-8")

            # --tokens 0 rejected by argument validation (exit code 2).
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    check_gguf.main(
                        [
                            str(root),
                            str(root / "m.gguf"),
                            "--prompts",
                            str(prompts_path),
                            "--tokens",
                            "0",
                            "--llama-server",
                            "/bin/true",
                        ]
                    )
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("--tokens must be at least 1", stderr.getvalue())

            # --tokens given together with --reference is refused (exit code 2).
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as ctx:
                    check_gguf.main(
                        [
                            str(root),
                            str(root / "m.gguf"),
                            "--prompts",
                            str(prompts_path),
                            "--reference",
                            str(ref_path),
                            "--tokens",
                            "16",
                            "--llama-server",
                            "/bin/true",
                        ]
                    )
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("--tokens cannot be used with --reference", stderr.getvalue())

            # Empty reference reply rejected (exit code 2) with exact reason.
            empty_ref = root / "empty_ref.jsonl"
            empty_ref.write_text(
                json.dumps({"prompt_ids": [1, 2], "ids": [], "top": []}) + "\n",
                encoding="utf-8",
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = check_gguf.main(
                    [
                        str(root),
                        str(root / "m.gguf"),
                        "--prompts",
                        str(prompts_path),
                        "--reference",
                        str(empty_ref),
                        "--llama-server",
                        "/bin/true",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("has an empty reply", stderr.getvalue())

            # Empty reference prompt_ids rejected (exit code 2) with exact reason.
            no_prompt_ref = root / "no_prompt_ref.jsonl"
            no_prompt_ref.write_text(
                json.dumps({"prompt_ids": [], "ids": [100], "top": [[(100, -0.1)]]}) + "\n",
                encoding="utf-8",
            )
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = check_gguf.main(
                    [
                        str(root),
                        str(root / "m.gguf"),
                        "--prompts",
                        str(prompts_path),
                        "--reference",
                        str(no_prompt_ref),
                        "--llama-server",
                        "/bin/true",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("has no prompt_ids", stderr.getvalue())

            # Empty prompts file rejected (exit code 2) with exact reason.
            empty_prompts = root / "empty_prompts.jsonl"
            empty_prompts.write_text("", encoding="utf-8")
            empty_refs = root / "empty_refs.jsonl"
            empty_refs.write_text("", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = check_gguf.main(
                    [
                        str(root),
                        str(root / "m.gguf"),
                        "--prompts",
                        str(empty_prompts),
                        "--reference",
                        str(empty_refs),
                        "--llama-server",
                        "/bin/true",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("has no prompts", stderr.getvalue())

            # Mismatched prompt and reference counts rejected (exit code 2) with exact reason.
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = check_gguf.main(
                    [
                        str(root),
                        str(root / "m.gguf"),
                        "--prompts",
                        str(prompts_path),
                        "--reference",
                        str(empty_refs),
                        "--llama-server",
                        "/bin/true",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("holds 0 replies to 1 prompts", stderr.getvalue())

        # Direct compare_reply check for empty server reply.
        class EmptyReplyProgram:
            def complete(self, ids, count, **extra):
                return [], [], ("", [])

        with self.assertRaises(check_gguf.Mismatch):
            check_gguf.compare_reply(_ref_64(), EmptyReplyProgram())

    def test_null_logprob_gives_clear_error_not_type_error(self):
        # Null log-probability in reference raises CannotRun (not TypeError)
        # in compare_reply and exits 2 in main().
        bad_ref = _ref_64()
        bad_ref["top"][0] = [(100, None), (1100, -0.5)]

        class OkProgram:
            def tokenize(self, text):
                return [1, 2, 3]

            def complete(self, ids, count, **extra):
                out_ids = list(range(100, 100 + count))
                steps = [{tok: -0.1} for tok in out_ids]
                return out_ids, steps, ("ok", [])

        with self.assertRaises(check_gguf.CannotRun) as ctx:
            check_gguf.compare_reply(bad_ref, OkProgram())
        self.assertIn("not a finite number", str(ctx.exception))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts_path = root / "prompts.jsonl"
            ref_path = root / "null_ref.jsonl"
            prompts_path.write_text('{"raw": "hi"}\n', encoding="utf-8")
            ref_path.write_text(json.dumps(bad_ref) + "\n", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = check_gguf.main(
                    [
                        str(root),
                        str(root / "m.gguf"),
                        "--prompts",
                        str(prompts_path),
                        "--reference",
                        str(ref_path),
                        "--llama-server",
                        "/bin/true",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertIn("not a finite number", stderr.getvalue())

        # Null log-probability from server reports MISMATCH cleanly without
        # crashing and still checks remaining prompts.
        class NullFirstPromptProgram:
            def __init__(self):
                self.calls = 0

            def tokenize(self, text):
                return [1, 2, 3]

            def complete(self, ids, count, **extra):
                self.calls += 1
                out_ids = list(range(100, 100 + count))
                if self.calls == 1:
                    steps = [{tok: (None if i == 0 else -0.1)} for i, tok in enumerate(out_ids)]
                else:
                    steps = [{tok: -0.1} for tok in out_ids]
                return out_ids, steps, ("ok", [])

        good_ref = _ref_64()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = check_gguf.check(
                "llama.cpp",
                [{"raw": "one"}, {"raw": "two"}],
                [good_ref, good_ref],
                NullFirstPromptProgram(),
                lambda *_: [],
            )
        out = buf.getvalue()
        self.assertFalse(ok)
        self.assertIn("prompt 1: MISMATCH:", out)
        self.assertIn("not a finite number", out)
        self.assertIn("prompt 2: 3 prompt ids and 64 greedy ids match", out)
        self.assertIn("1 of 2 prompts match", out)


class DeadlineTests(unittest.TestCase):
    def test_server_startup_deadline_aborts_unresponsive_process(self):
        # Pt 10: a server that starts and never opens/answers health must hit
        # startup_timeout instead of hanging forever.
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            port = check_gguf.free_port()
            t0 = time.monotonic()
            with self.assertRaises(check_gguf.CannotRun) as ctx:
                with check_gguf.server(
                    [sys.executable, "-c", "import time; time.sleep(60)"],
                    log,
                    f"http://127.0.0.1:{port}/health",
                    startup_timeout=0.35,
                    shutdown_timeout=1.0,
                ):
                    self.fail("server should not become healthy")
            elapsed = time.monotonic() - t0
            self.assertIn("did not answer", str(ctx.exception))
            self.assertLess(elapsed, 4.0)

    def test_request_deadline_aborts_hanging_completion_server(self):
        # Pt 10: a server that accepts TCP connections and never replies (or
        # sends headers and stalls mid-body) must hit request timeout.
        stop = threading.Event()

        def serve_silent(sock):
            sock.settimeout(0.5)
            conns = []
            while not stop.is_set():
                try:
                    conn, _ = sock.accept()
                    conns.append(conn)
                except socket.timeout:
                    continue
                except OSError:
                    break
            for conn in conns:
                conn.close()

        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            port = srv.getsockname()[1]
            thread = threading.Thread(target=serve_silent, args=(srv,), daemon=True)
            thread.start()
            try:
                client = check_gguf.LlamaServer(port, timeout=0.35)
                t0 = time.monotonic()
                with self.assertRaises(check_gguf.CannotRun):
                    client.complete([1, 2], 4)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 3.0)
            finally:
                stop.set()
                thread.join(timeout=2.0)

    def test_request_deadline_aborts_stalled_body_after_headers(self):
        stop = threading.Event()

        def serve_partial(sock):
            sock.settimeout(0.5)
            conns = []
            while not stop.is_set():
                try:
                    conn, _ = sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conns.append(conn)
                try:
                    conn.recv(4096)
                    conn.sendall(
                        b"HTTP/1.1 200 OK\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 200\r\n\r\n"
                        b'{"tokens":'
                    )
                except OSError:
                    pass
            for conn in conns:
                conn.close()

        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(4)
            port = srv.getsockname()[1]
            thread = threading.Thread(target=serve_partial, args=(srv,), daemon=True)
            thread.start()
            try:
                t0 = time.monotonic()
                with self.assertRaises(check_gguf.CannotRun):
                    check_gguf.post(f"http://127.0.0.1:{port}/completion", {}, timeout=0.35)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 3.0)
            finally:
                stop.set()
                thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
