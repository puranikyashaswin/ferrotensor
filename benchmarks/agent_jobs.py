#!/usr/bin/env python3
"""Real coding jobs against one chat server, with checks and tools.

A ticket copies a standard-library module into the folder of an agent, puts one fault into it, and
asks the model to repair it through file tools and a check. A job is one conversation with tickets
in a row, until its prompt comes near --max-context. --agents jobs run at once: when one ends, a new
agent with an empty history takes its place, for --minutes or until --jobs jobs have run:

    python3 benchmarks/agent_jobs.py --url http://127.0.0.1:8080 --no-sandbox --server-pid 1234

The checks run code that the model wrote. --sandbox puts a command before each of them; with
--no-sandbox they run as this user, with limits on memory, time, files and processes. That is not
a sandbox. --one-at-a-time runs the same seeded jobs with one agent, to compare solved counts.

It prints the jobs and tickets, the tokens/s of the agent places over the whole run and its first
and last ten minutes (halves under 20 minutes), the wait for the first text, also by prompt size,
cached tokens, peak memory and the seconds of checks and searches, which run on the processor of
this machine. --out writes the same and every turn as JSON.

A model can get stuck and write the same again and again. Such replies are cheap for a server that
keeps or guesses text, so the report gives their share: replies that are word for word an earlier
one of their job. Three equal replies in a row end a job as failed. Two replies in a row without a
tool call end a ticket, since the agent says that it is done. --texts keeps all replies and tool
results.

At temperature 0 a model can repeat itself. So the requests ask for the sampling that the model
was released with: --generation-config names its generation_config.json. Without it no sampling is
sent, and the server takes its own values. --temperature 0 asks for the likeliest token. Each request
has a seed of its own, made from --seed, the job and the turn, so a run can be repeated. The report
names what was sent.

A stall shows in two more numbers. "slowest 5%" is the tokens/s while writing of the slowest 5
percent of replies, all their tokens over all their seconds. Only replies of 16 tokens or more
count, since a few tokens say little about a speed. The longest gap is the longest wait between
two pieces of one reply. A server that holds a tool call back until it is whole has long gaps too.

Exit code: 0 when no request failed, and every agent was faster than --min-speed if that is given;
1 when not; 2 for a wrong option or a server that does not answer.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import importlib
import json
import math
import os
import random
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_swarm import SYSTEM_PROMPT, OptionError, ask, endpoint, positive  # noqa: E402

CHECK_SECONDS = 20.0
SEARCH_SECONDS = 5.0
SPREAD_SECONDS = 30.0  # the first agents start over this time
SAMPLE_SECONDS = 5.0  # between two samples of the memory
FAILURE_PAUSE = 1.0
STUCK_REPLIES = 3  # equal replies in a row that end a job
TEXTS_LOCK = threading.Lock()
LARGE_PROMPT = 30000
MIN_RATE_TOKENS = 16  # a shorter reply has no speed worth ranking

# The prompt of agent_swarm.py, with the tools that exist here.
TOOLS_TEXT = """# Tools

list_files(pattern: string = "*")
  Lists the files of your folder. The pattern is a shell pattern for the file name or the path.

read_file(path: string, first_line: integer = 1, last_line: integer = 400)
  Returns the lines of a text file with their numbers, at most 400 in one call. Read the part of a
  large file that you need, and read a file before you change it.

search(pattern: string, folder: string = ".", ignore_case: boolean = false)
  Finds a regular expression in all text files below a folder. At most 50 matches come back.

edit_file(path: string, old_text: string, new_text: string)
  Replaces one passage of a file. The old text must match the file exactly, with its indentation,
  and must occur once. A check file cannot be changed.

run_check()
  Runs the check of the current ticket and returns its exit code and the last 40 lines of its output.

"""
AGENT_PROMPT = (SYSTEM_PROMPT.split("# Tools")[0] + TOOLS_TEXT + "# How to work"
                + SYSTEM_PROMPT.split("# How to work")[1])

# module, old text, new text, user report, check
TICKETS = [
    ("textwrap", "    return w.wrap(text)", "    return w.fill(text)",
     "textwrap.wrap returns one string instead of a list of lines.",
     "import textwrap\nassert textwrap.wrap('one two three', 7) == ['one two', 'three']\n"),
    ("shlex", "    if not comments:\n        lex.commenters = ''", "    if comments:\n        lex.commenters = ''",
     "shlex.split turns off comments even when comments are requested.",
     "import shlex\nassert shlex.split('a # b', comments=True) == ['a']\n"),
    ("fnmatch", "    return match(name) is not None", "    return match(name) is None",
     "fnmatch.fnmatchcase says matching names do not match.",
     "import fnmatch\nassert fnmatch.fnmatchcase('b', '[!a]')\n"),
    ("bisect", "    return lo", "    return lo + 1",
     "bisect_right returns the wrong insertion point for sorted values.",
     "from bisect import bisect_right\nassert bisect_right([1, 3, 5], 3) == 2\n"),
    ("heapq", "        _heapreplace = _heapreplace_max\n        for elem in it:\n            if elem < top:", "        _heapreplace = _heapreplace_max\n        for elem in it:\n            if elem > top:",
     "heapq.nsmallest picks the largest values instead of the smallest.",
     "import heapq\nassert heapq.nsmallest(2, [4, 1, 3, 2]) == [1, 2]\n"),
    ("statistics", "        return (data[i - 1] + data[i]) / 2", "        return data[i - 1]",
     "statistics.median gives the wrong middle value for an even count.",
     "import statistics\nassert statistics.median([1, 3, 5, 7]) == 4.0\n"),
    ("colorsys", "    if minc == maxc:\n        return 0.0, 0.0, v", "    if minc == maxc:\n        return 0.0, 0.0, 0.0",
     "colorsys.rgb_to_hsv loses the brightness of gray colors.",
     "import colorsys\nassert colorsys.rgb_to_hsv(0.5, 0.5, 0.5) == (0.0, 0.0, 0.5)\n"),
    ("string", "    return (sep or ' ').join(map(str.capitalize, s.split(sep)))", "    return (sep or ' ').join(map(str.lower, s.split(sep)))",
     "string.capwords lowercases words instead of capitalizing them.",
     "import string\nassert string.capwords('hello WORLD') == 'Hello World'\n"),
    ("csv", "        d = dict(zip(self.fieldnames, row))", "        d = dict(zip(self.fieldnames, row[::-1]))",
     "csv.DictReader reverses the values in each row.",
     "import csv, io\nrows = list(csv.DictReader(io.StringIO('a,b\\n1,2\\n')))\nassert rows == [{'a': '1', 'b': '2'}]\n"),
    ("configparser", "    _KEYCRE = re.compile(r\"%\\(([^)]+)\\)s\")", "    _KEYCRE = re.compile(r\"%\\(([^)]+)\\)x\")",
     "ConfigParser rejects simple interpolation values.",
     "import configparser\np = configparser.ConfigParser(); p.read_string('[s]\\na = hello\\nb = %(a)s world\\n')\nassert p.get('s', 'b') == 'hello world'\n"),
    ("difflib", "                if k > bestsize:", "                if k < bestsize:",
     "difflib finds the shortest matching block instead of the longest.",
     "import difflib\nassert difflib.SequenceMatcher(None, 'abcd', 'xabcdy').find_longest_match().size == 4\n"),
    ("json.decoder", "        if content:\n            _append(content)", "        if content:\n            _append(content[::-1])",
     "JSON strings with ordinary text come back in reverse order.",
     "import sys, importlib.util, json\nspec = importlib.util.spec_from_file_location('json.decoder', 'json_decoder.py')\nm = importlib.util.module_from_spec(spec); sys.modules['json.decoder'] = m; spec.loader.exec_module(m)\nassert m.py_scanstring('\"hello\"', 1)[0] == 'hello'\n"),
    ("json.encoder", "            if n < 0x10000:", "            if n < 0x1000:",
     "json.dumps encodes a character above U+0FFF as a wrong escape.",
     "import sys, importlib.util, json\nspec = importlib.util.spec_from_file_location('json.encoder', 'json_encoder.py')\nm = importlib.util.module_from_spec(spec); sys.modules['json.encoder'] = m; spec.loader.exec_module(m)\nassert m.py_encode_basestring_ascii('\\u1234') == '\"\\\\u1234\"'\n"),
    ("argparse", "        if action.choices is not None and value not in action.choices:", "        if action.choices is not None and value in action.choices:",
     "argparse accepts values outside the allowed choices.",
     "import argparse\np = argparse.ArgumentParser(); p.add_argument('--choice', choices=['a', 'b'])\nassert p.parse_args(['--choice', 'a']).choice == 'a'\n"),
    ("calendar", "    ndays = mdays[month] + (month == FEBRUARY and isleap(year))", "    ndays = mdays[month] + (month == FEBRUARY and not isleap(year))",
     "calendar.monthrange gives February the wrong number of days in leap years.",
     "import calendar\nassert calendar.monthrange(2024, 2)[1] == 29\n"),
    ("graphlib", "        self.prepare()\n        while self.is_active():", "        self.prepare()\n        while not self.is_active():",
     "graphlib.static_order returns no nodes for a valid graph.",
     "from graphlib import TopologicalSorter\nassert list(TopologicalSorter({'b': {'a'}, 'a': set()}).static_order()) == ['a', 'b']\n"),
    ("ipaddress", "            return (b.network_address <= a.network_address and\n                    b.broadcast_address >= a.broadcast_address)", "            return (b.network_address <= a.network_address and\n                    b.broadcast_address <= a.broadcast_address)",
     "ipaddress says a network is not a subnet of a larger network.",
     "from ipaddress import ip_network\nassert ip_network('192.0.2.0/25').subnet_of(ip_network('192.0.2.0/24'))\n"),
    ("fractions", "        if self._denominator <= max_denominator:", "        if self._denominator < max_denominator:",
     "Fraction.limit_denominator returns a poor approximation.",
     "from fractions import Fraction\nassert Fraction('3.141592653589793').limit_denominator(10) == Fraction(22, 7)\n"),
    ("urllib.parse", "    return string.replace(' ', '+')", "    return string.replace(' ', '')",
     "quote_plus loses spaces instead of using plus signs.",
     "from urllib.parse import quote_plus\nassert quote_plus('a b') == 'a+b'\n"),
    ("html.parser", "        self.cdata_elem = elem.lower()", "        self.cdata_elem = elem.upper()",
     "HTMLParser mishandles script element text when the element name has mixed case.",
     "import sys, importlib.util, html\nspec = importlib.util.spec_from_file_location('html.parser', 'html_parser.py')\nm = importlib.util.module_from_spec(spec); sys.modules['html.parser'] = m; spec.loader.exec_module(m)\nclass P(m.HTMLParser):\n    def __init__(self): super().__init__(); self.data=[]\n    def handle_data(self, d): self.data.append(d)\np=P(); p.feed('<SCRIPT>x</SCRIPT>'); assert ''.join(p.data) == 'x'\n"),
    ("statistics", "    return [value for value, count in counts.items() if count == maxcount]", "    return [value for value, count in counts.items() if count != maxcount]",
     "statistics.multimode returns every value except the most common one.",
     "import statistics\nassert statistics.multimode('aabbbcc') == ['b']\n"),
    ("colorsys", "    if s == 0.0:\n        return v, v, v", "    if s == 0.0:\n        return 0.0, 0.0, 0.0",
     "colorsys.hsv_to_rgb returns black for gray colors.",
     "import colorsys\nassert colorsys.hsv_to_rgb(0.0, 0.0, 0.5) == (0.5, 0.5, 0.5)\n"),
    ("string", "    return (sep or ' ').join(map(str.capitalize, s.split(sep)))", "    return (sep or ' ').join(map(str.upper, s.split(sep)))",
     "string.capwords uppercase every letter instead of title case.",
     "import string\nassert string.capwords('hello WORLD') == 'Hello World'\n"),
    ("calendar", "    if not 1 <= month <= 12:", "    if not 0 <= month <= 12:",
     "calendar.monthrange accepts month zero and returns a value instead of an error.",
     "import calendar\ntry: calendar.monthrange(2024, 0)\nexcept calendar.IllegalMonthError: pass\nelse: raise AssertionError\n"),
    ("difflib", "        return Match(besti, bestj, bestsize)", "        return Match(bestj, besti, bestsize)",
     "difflib swaps the two starting positions of a match.",
     "import difflib\nm = difflib.SequenceMatcher(None, 'abcd', 'xabcdy').find_longest_match()\nassert (m.a, m.b) == (0, 1)\n"),

    ("statistics", "    if n % 2 == 1:\n        return data[n // 2]\n    else:\n        i = n // 2\n        return (data[i - 1] + data[i]) / 2", "    if n % 2 == 1:\n        return data[n // 2]\n    else:\n        i = n // 2\n        return data[i]",
     "statistics.median is not the average of the two middle values.",
     "import statistics\nassert statistics.median([1, 3, 5, 7]) == 4.0\n"),
    ("textwrap", "        if self.max_lines is not None:", "        if self.max_lines is None:",
     "textwrap.wrap ignores the max_lines limit.",
     "import textwrap\nassert len(textwrap.wrap('a b c d', 2, max_lines=2)) == 2\n"),
    ("colorsys", "    return h, s, v", "    return h, s, 1.0",
     "colorsys.rgb_to_hsv always reports full brightness.",
     "import colorsys\nassert colorsys.rgb_to_hsv(0.5, 0.5, 0.5)[2] == 0.5\n"),

]


def module_path(module: str) -> Path:
    """Path of a standard-library module's source file."""
    return Path(importlib.import_module(module).__file__)


def source_name(module: str) -> str:
    return module.replace(".", "_") + ".py"


class Ticket:
    def __init__(self, index: int, row: tuple):
        self.index = index
        self.module, self.old, self.new, self.report, self.check = row

    @property
    def slug(self) -> str:
        return f"ticket_{self.index:02d}"

    def place(self, folder: Path) -> None:
        """Writes the faulty module and a copy of the check, for the agent to read."""
        original = module_path(self.module).read_text(encoding="utf-8")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / source_name(self.module)).write_text(original.replace(self.old, self.new, 1), encoding="utf-8")
        (folder / "check.py").write_text(self.check, encoding="utf-8")

    def prepare(self, folder: Path) -> tuple[bool, str]:
        """Proves that the fault and the check both hold on this Python."""
        try:
            original = module_path(self.module).read_text(encoding="utf-8")
            if original.count(self.old) != 1:
                return False, f"old text occurs {original.count(self.old)} times"
            work = folder / self.slug
            self.place(work)
            if run_check_process(self.check, work, None).returncode == 0:
                return False, "check passes with the fault"
            (work / source_name(self.module)).write_text(original, encoding="utf-8")
            if run_check_process(self.check, work, None).returncode != 0:
                return False, "check fails on the original"
            return True, ""
        except Exception as error:
            return False, str(error)


# Runs in the check process: the limits first, then the check. The mark at the end says that the
# check ran to its end, which an exit inside the changed module does not reach. On Linux all four
# limits count bytes, seconds or processes.
CHECK_RUNNER = """import sys
mark, folder, code, cpu = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.argv = ['check.py']
try:
    import resource
except ImportError:
    resource = None
for name, value in (('RLIMIT_CPU', cpu), ('RLIMIT_AS', 512 << 20), ('RLIMIT_FSIZE', 16 << 20), ('RLIMIT_NPROC', 32)):
    if resource and hasattr(resource, name):
        try:
            kind = getattr(resource, name)
            hard = resource.getrlimit(kind)[1]
            value = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass
sys.path.insert(0, folder)
exec(compile(code, 'check.py', 'exec'), {'__name__': '__main__'})
sys.stdout.write(mark)
"""


def run_check_process(code: str, folder: Path, sandbox: str | None, timeout: float = CHECK_SECONDS) -> subprocess.CompletedProcess:
    """Runs the text of a check on the modules in `folder`, in its own isolated Python process.

    The check is passed as an argument, so no tool of an agent can change it. -B keeps Python
    from reading a .pyc of the text before an edit.
    """
    mark = "passed " + os.urandom(8).hex()
    command = [sys.executable, "-I", "-B", "-c", CHECK_RUNNER, mark, str(folder), code, str(math.ceil(timeout))]
    if sandbox:
        command = split_sandbox(sandbox, folder) + command
    # A file and not a pipe, so that the file size limit also bounds the output.
    with tempfile.TemporaryFile() as output:
        try:
            process = subprocess.Popen(command, cwd=folder, env={}, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            return subprocess.CompletedProcess(command, 126, str(error), "")
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            returncode = 124
        finally:
            # Also what the check started and left behind.
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
            process.kill()
            process.wait()
        output.seek(max(0, output.seek(0, os.SEEK_END) - 65536))
        text = output.read().decode("utf-8", "replace")
    if returncode == 0 and not text.endswith(mark):
        returncode, text = 1, text + "\nthe check did not run to its end"
    return subprocess.CompletedProcess(command, returncode, text.replace(mark, ""), "")


# Runs in a process like a check: a pattern that the model wrote can run without end, and re holds
# the interpreter lock, so in our process it would stop the clocks of all agents.
SEARCH_CODE = """import sys
del sys.path[0]
import re
from pathlib import Path


def find():
    try:
        pattern = re.compile(PATTERN, FLAGS)
    except Exception as error:
        return ['error: bad pattern: %s' % error]
    root, folder, matches = Path(ROOT), Path(FOLDER), []
    for path in sorted(root.rglob('*')) if root.is_dir() else [root]:
        # A link below the folder may lead out of it.
        if path.suffix not in ('.py', '.txt', '.json') or not path.is_file() or folder not in path.resolve().parents:
            continue
        for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            if pattern.search(line):
                matches.append('%s:%d: %s' % (path.relative_to(folder), number, line[:300]))
                if len(matches) >= 50:
                    return matches
    return matches


sys.stdout.buffer.write('\\n'.join(find()).encode('utf-8', 'replace'))
"""


def split_sandbox(command: str, folder: Path) -> list[str]:
    return [part.replace("{dir}", str(folder)) for part in shlex.split(command)]


def tool_result_text(returncode: int, output: str) -> str:
    return "Tool result:\nexit_code: %d\n%s" % (returncode, "\n".join(output.splitlines()[-40:]))


def inside(folder: Path, path: str) -> Path:
    """Resolves a path inside the agent folder, refusing links that leave it."""
    root = folder.resolve()
    candidate = (root / path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"path leaves the folder: {path}") from error
    return candidate


class Tools:
    """The five tools, confined to one agent folder. `work` is the folder of the ticket."""

    def __init__(self, folder: Path, work: Path, ticket: Ticket, sandbox: str | None):
        self.folder = folder.resolve()
        self.work = work.resolve()
        self.ticket = ticket
        self.sandbox = sandbox

    def call(self, name: str, arguments: dict) -> str:
        """The result as the model reads it, without the name of the temporary folder.

        That name differs from run to run, and with it the prompts would differ.
        """
        try:
            result = self.run(name, arguments)
        except Exception as error:
            result = f"error: {error}"
        return "Tool result:\n" + result.replace(str(self.folder) + os.sep, "").replace(str(self.folder), ".")

    def run(self, name: str, arguments: dict) -> str:
        if name == "list_files":
            pattern = str(arguments.get("pattern", "*"))
            pattern = pattern.removeprefix("./").rstrip("/")
            pattern = "*" if pattern in ("", ".") else pattern
            files = sorted(p.relative_to(self.folder).as_posix() for p in self.folder.rglob("*") if p.is_file())
            files = [path for path in files if fnmatch.fnmatch(path.rsplit("/", 1)[-1], pattern)
                     or fnmatch.fnmatch(path, pattern) or path.startswith(pattern + "/")]
            # An empty result reads like a folder that cannot be opened.
            return "\n".join(files)[:4000] or "no file matches"
        if name == "read_file":
            path = inside(self.folder, str(arguments.get("path", "")))
            first = int(arguments.get("first_line", 1))
            last = min(int(arguments.get("last_line", first + 399)), first + 399)
            if not path.is_file():
                return "error: not a file"
            if first < 1 or last < first:
                return "error: bad line range"
            lines = path.read_text(encoding="utf-8").splitlines()
            return "\n".join(f"{n}: {line}" for n, line in enumerate(lines[first - 1:last], first))
        if name == "search":
            root = inside(self.folder, str(arguments.get("folder", ".")))
            given = (str(arguments.get("pattern", "")), int(re.I) if arguments.get("ignore_case") else 0,
                     str(root), str(self.folder))
            # Not under --sandbox: this code is ours, and {dir} there is the folder of one ticket only.
            done = run_check_process("PATTERN, FLAGS, ROOT, FOLDER = %r\n" % (given,) + SEARCH_CODE,
                                     self.folder, None, SEARCH_SECONDS)
            if done.returncode != 0:
                return (f"error: the search did not end within its limits of time ({SEARCH_SECONDS:g} s) "
                        "and memory. Use a simpler pattern.")
            return done.stdout or "no line matches"
        if name == "edit_file":
            path = inside(self.folder, str(arguments.get("path", "")))
            if path.name.lower() == "check.py":
                return "error: check files cannot be changed"
            old, new = str(arguments.get("old_text", "")), str(arguments.get("new_text", ""))
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                how = ("Give more lines around it" if old in text
                       else "Read the file and copy the text exactly, without the line numbers")
                return f"error: old text occurs {text.count(old)} times, nothing changed. {how}."
            if old == new:
                return "error: old and new text are the same, nothing changed."
            # Encoded before the file is opened, so that a text that cannot be written leaves it whole.
            path.write_bytes(text.replace(old, new, 1).encode("utf-8"))
            return "changed"
        if name == "run_check":
            done = run_check_process(self.ticket.check, self.work, self.sandbox)
            return tool_result_text(done.returncode, done.stdout).removeprefix("Tool result:\n")
        return f"error: unknown tool {name}"


def tool_definitions() -> list[dict]:
    def one(name, description, properties, required):
        return {"type": "function", "function": {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}}
    return [
        one("list_files", "List files in the agent folder by a shell pattern for the name or the path.",
            {"pattern": {"type": "string"}}, []),
        one("read_file", "Read lines of a file.", {"path": {"type": "string"}, "first_line": {"type": "integer"}, "last_line": {"type": "integer"}}, ["path"]),
        one("search", "Search a regular expression in files.", {"pattern": {"type": "string"}, "folder": {"type": "string"}, "ignore_case": {"type": "boolean"}}, ["pattern"]),
        one("edit_file", "Replace one exact old text with new text.", {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, ["path", "old_text", "new_text"]),
        one("run_check", "Run the ticket check.", {}, []),
    ]


def parse_tool_call(message: dict, text_mode: bool) -> list[dict]:
    """Returns normalized calls, each with name, arguments, a bad flag and the raw arguments."""
    if text_mode:
        calls = []
        for match in re.finditer(r"```json\s*(.*?)```", message.get("content") or "", re.S):
            raw = match.group(1).strip()
            try:
                value = json.loads(raw)
                if not isinstance(value, dict) or not isinstance(value.get("arguments", {}), dict):
                    raise ValueError
                calls.append({"name": str(value.get("tool") or ""), "arguments": value.get("arguments") or {}, "bad": False, "raw": raw})
            except ValueError:
                calls.append({"name": "", "arguments": {}, "bad": True, "raw": raw})
        return calls
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments") or "{}"
        try:
            parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
            # A call without arguments may come as an empty text.
            if isinstance(parsed, str) and not parsed.strip():
                parsed, raw = {}, "{}"
            if not isinstance(parsed, dict):
                raise ValueError
            bad = False
        except ValueError:
            parsed, bad = {}, True
        calls.append({"name": str(function.get("name") or ""), "arguments": parsed, "bad": bad,
                      "raw": raw if isinstance(raw, str) else json.dumps(raw), "id": call.get("id")})
    return calls


def system_prompt(native: bool) -> str:
    if native:
        return AGENT_PROMPT
    return (AGENT_PROMPT + "\n# Form of a tool call\n\nWrite one JSON object in a ```json block: "
            '{"tool": "name", "arguments": {...}}. The result comes back as a user message.\n')


def build_messages(history: list, native: bool) -> list:
    """The prompt of a turn. It starts with all of the turn before, so a server can reuse it."""
    return [{"role": "system", "content": system_prompt(native)}] + history


def assistant_message(reply: dict, calls: list, options) -> dict:
    """The reply as it goes back to the server. In native mode each call gets an id of its own."""
    message = {"role": "assistant", "content": reply.get("content") or ""}
    if options.history == "full" and reply.get("reasoning_content"):
        message["reasoning_content"] = reply["reasoning_content"]
    if options.tools == "native" and calls:
        seen = set()
        for number, call in enumerate(calls):
            if not call["id"] or call["id"] in seen:
                call["id"] = f"call_{reply['turn']}_{number}"
            seen.add(call["id"])
        message["tool_calls"] = [
            {"id": call["id"], "type": "function", "function": {
                "name": call["name"] or "unknown_tool",
                # A server reads the arguments again and refuses anything but a JSON object.
                "arguments": json.dumps({"invalid_arguments": call["raw"]}) if call["bad"] else call["raw"],
            }}
            for call in calls
        ]
    return message


def released_sampling(path: str) -> tuple[dict, dict]:
    """The sampling of a generation_config.json, and the penalties in it that are not sent.

    A model released without sampling takes the likeliest token.
    """
    with open(path, encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("not a JSON object")
    penalties = {key: config[key] for key in ("repetition_penalty", "no_repeat_ngram_size")
                 if config.get(key) not in (None, 0, 1)}
    if not config.get("do_sample"):
        return {"temperature": 0}, penalties
    sampling = {key: config[key] for key in ("temperature", "top_p", "top_k") if config.get(key) is not None}
    for key, value in sampling.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} is not a number")
    return sampling, penalties


def request_seed(options, state: dict) -> int:
    return random.Random(f"request {options.seed} {state['job']} {state['turn']}").getrandbits(31)


def request_body(options, messages: list, native: bool, seed: int) -> dict:
    body = {"messages": messages, "stream": True, "stream_options": {"include_usage": True},
            **options.sampling, "seed": seed, "max_tokens": options.max_tokens}
    if native:
        body["tools"] = tool_definitions()
    if options.model:
        body["model"] = options.model
    return body


def next_prompt(history: list, state: dict) -> int:
    """About the tokens of the next prompt: the last prompt and reply, and what was added since."""
    prompt, new, sent = state["last"]
    if prompt is None:
        return (len(AGENT_PROMPT) + len(json.dumps(history))) // 4
    return prompt + new + len(json.dumps(history[sent + 1:])) // 4


def keep_text(options, row: dict, kind: str, text: dict) -> None:
    """Adds one line to the file of --texts."""
    if options.texts:
        line = json.dumps({"kind": kind, **{key: row[key] for key in ("job", "place", "ticket", "turn")}, **text})
        with TEXTS_LOCK, open(options.texts, "a", encoding="utf-8") as file:
            file.write(line + "\n")


def time_up(deadline: float | None) -> bool:
    return deadline is not None and time.perf_counter() >= deadline


def run_ticket(options, ticket: Ticket, history: list, folder: Path, work: Path, state: dict) -> tuple[str, bool]:
    """Runs the turns of one ticket. Returns how it ended and whether the check passes.

    The end is "next" when the job can go on, else "full", "cut", "stopped" or "failed".
    """
    tools = Tools(folder, work, ticket, options.sandbox)
    native = options.tools == "native"
    passed = False
    silent = 0  # replies in a row without a tool call
    for _ in range(options.turns):
        if time_up(state["deadline"]):
            return "cut", passed
        if state["last"] and next_prompt(history, state) > options.max_context:
            return "full", passed
        state["turn"] += 1
        leaves = state["turn"] == state["stop_turn"]
        cancel = threading.Event() if leaves else None
        sent = len(history)
        started = time.perf_counter()
        reply = ask(options.target, request_body(options, build_messages(history, native), native,
                                                  request_seed(options, state)),
                    options.timeout, cancel, cancel.set if leaves else None)
        broken = leaves and cancel.is_set()
        row = {"job": state["job"], "place": state["place"], "ticket": ticket.index, "turn": state["turn"],
               "started": started - state["start"], "broken": broken,
               **{key: reply.get(key) for key in ("prompt_tokens", "cached_tokens", "new_tokens", "seconds",
                  "first_text_seconds", "writing_seconds", "longest_gap_seconds", "finish_reason",
                  "tokens_counted_from", "error")}}
        state["turns"].append(row)
        if broken:
            row["error"] = None
            return "stopped", passed
        if reply["error"]:
            return "failed", passed
        state["last"] = (reply.get("prompt_tokens"), reply.get("new_tokens") or 0, sent)
        calls = parse_tool_call(reply, not native)
        said = (reply.get("content") or "", tuple((call["name"], call["raw"]) for call in calls))
        row["repeated"] = said in state["replies"]
        state["replies"].append(said)
        keep_text(options, row, "reply", {"content": said[0], "calls": said[1],
                                          "reasoning": reply.get("reasoning_content") or ""})
        if state["replies"][-STUCK_REPLIES:] == [said] * STUCK_REPLIES:
            state["reason"] = f"stuck: the same reply {STUCK_REPLIES} times in a row"
            state["stuck"] = True
            return "failed", passed
        history.append(assistant_message({**reply, "turn": state["turn"]}, calls, options))
        if options.history == "dropped" and reply.get("reasoning_content"):
            # The thought does not go back, so the token count of the reply would be far too high.
            state["last"] = (reply.get("prompt_tokens"), len(json.dumps(history[sent])) // 4, sent)
        silent = 0 if calls else silent + 1
        if silent == 2:
            state["given_up"] += 1
            return "next", passed
        if silent and not passed:
            # A request cannot end with a reply of the model.
            history.append({"role": "user", "content": "There was no tool call, and the check does not pass yet. "
                            "Go on with a tool call. A second reply without one ends the ticket."})
        changed = False
        for call in calls:
            state["tool_calls"] += 1
            if call["bad"]:
                result = "Tool result:\nerror: arguments are not a JSON object"
            else:
                began = time.perf_counter()
                result = tools.call(call["name"], call["arguments"])
                spent = {"run_check": "check_seconds", "search": "search_seconds"}.get(call["name"])
                if spent:
                    state[spent] += time.perf_counter() - began
                changed = changed or call["name"] in ("edit_file", "run_check")
            if result.startswith("Tool result:\nerror:"):
                state["tool_bad"] += 1
            keep_text(options, row, "tool", {"name": call["name"], "arguments": call["raw"], "result": result})
            if native:
                history.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            else:
                history.append({"role": "user", "content": result})
        # The model has now had the result of the turn after which the check passed.
        had_result = passed
        if changed:
            began = time.perf_counter()
            passed = run_check_process(ticket.check, work, options.sandbox).returncode == 0
            state["check_seconds"] += time.perf_counter() - began
        if had_result and passed:
            break
    return "next", passed


def job_tickets(options, job: int) -> list[Ticket]:
    """The tickets of a job in their order. They depend only on the seed and the job."""
    rng = random.Random(f"jobs {options.seed} {job}")
    pool = list(options.active_tickets)
    rng.shuffle(pool)
    return pool[:options.tickets]


def stop_turn(options, job: int) -> int | None:
    """The turn during which the user of this job leaves, or None."""
    rng = random.Random(f"stop {options.seed} {job}")
    if rng.random() >= options.stop_share:
        return None
    # Early enough that a job reaches it: a solved ticket takes two turns or more.
    return rng.randint(1, min(2, options.turns) * min(options.tickets or 4, 4))


def new_job(job: int, place: int) -> dict:
    return {"job": job, "place": place, "end": "finished", "reason": None, "turns": [], "tool_calls": 0,
            "tool_bad": 0, "replies": [], "stuck": False, "given_up": 0,
            "tickets_tried": [], "tickets_solved": [], "check_seconds": 0.0, "search_seconds": 0.0}


def run_one_job(options, state: dict, start: float, deadline: float | None) -> None:
    """One agent with an empty history: tickets in a row until the context is near its limit."""
    state.update(start=start, deadline=deadline, turn=0, last=None, stop_turn=stop_turn(options, state["job"]))
    history = []
    with tempfile.TemporaryDirectory(prefix="agent_jobs_") as temporary:
        folder = Path(temporary).resolve()
        for number, ticket in enumerate(job_tickets(options, state["job"]), 1):
            # No new ticket close to the limit, so that the one in work has room.
            if state["last"] and next_prompt(history, state) > 0.85 * options.max_context:
                return
            if time_up(deadline):
                state["end"] = "cut"
                return
            work = folder / f"ticket_{number:02d}"
            ticket.place(work)
            history.append({"role": "user", "content": f"Ticket: {ticket.report} The code is in the folder "
                            f"`{work.name}`. Use your tools and run_check."})
            turns = state["turn"]
            end, passed = run_ticket(options, ticket, history, folder, work, state)
            if state["turn"] > turns:
                state["tickets_tried"].append(ticket.index)
                if passed:
                    state["tickets_solved"].append(ticket.index)
            if end != "next":
                state["end"] = "finished" if end == "full" else end
                return


def run_jobs(options) -> tuple[list[dict], float]:
    """Keeps `--agents` places busy: when a job ends, a new one takes its place.

    Returns the jobs and the seconds of the run.
    """
    start = time.perf_counter()
    deadline = start + options.minutes * 60 if options.minutes else None
    lock = threading.Lock()
    jobs = []

    def take(place: int) -> dict | None:
        with lock:
            if time_up(deadline) or (options.jobs is not None and len(jobs) >= options.jobs):
                return None
            jobs.append(new_job(len(jobs) + 1, place))
            return jobs[-1]

    def work(place: int) -> None:
        wait = (place - 1) * min(SPREAD_SECONDS, options.minutes * 6 if options.minutes else SPREAD_SECONDS)
        time.sleep(wait / options.agents)
        while True:
            state = take(place)
            if state is None:
                return
            try:
                run_one_job(options, state, start, deadline)
            except Exception as error:
                state["end"], state["reason"] = "failed", f"{type(error).__name__}: {error}"
            if state["end"] == "failed":
                # A server that is down must not get thousands of jobs.
                time.sleep(FAILURE_PAUSE)

    threads = [threading.Thread(target=work, args=(place,), daemon=True) for place in range(1, options.agents + 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return jobs, time.perf_counter() - start


def gpu_mib() -> int | None:
    """The memory in use on the fullest GPU, or None without nvidia-smi."""
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return max((int(line) for line in output.splitlines() if line.strip().isdigit()), default=None)


def server_mib(pid: int) -> float | None:
    """The peak resident memory of a process so far, or None where /proc does not say."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


class Memory(threading.Thread):
    """Samples server and GPU memory during the run and keeps the highest values."""

    def __init__(self, server_pid: int | None, gpu: bool):
        super().__init__(daemon=True)
        self.server_pid, self.gpu = server_pid, gpu
        self.peaks = {"server_peak_mib": None, "gpu_peak_mib": None}
        self.done = threading.Event()

    def sample(self) -> None:
        values = {"server_peak_mib": server_mib(self.server_pid) if self.server_pid else None,
                  "gpu_peak_mib": gpu_mib() if self.gpu else None}
        for key, value in values.items():
            if value is not None:
                self.peaks[key] = max(value, self.peaks[key] or 0)

    def run(self) -> None:
        self.sample()
        while not self.done.wait(SAMPLE_SECONDS):
            self.sample()

    def stop(self) -> dict:
        self.done.set()
        self.join()
        self.sample()
        return self.peaks


def place_speeds(rows: list[dict]) -> dict:
    """Slowest, median and fastest tokens/s of an agent place over these turns."""
    speeds, waiting = [], []
    for place in sorted({row["place"] for row in rows}):
        mine = [row for row in rows if row["place"] == place and not row["error"] and not row["broken"]]
        timed = [row for row in mine if row["new_tokens"] > 1 and row["writing_seconds"]]
        if timed:
            speeds.append(sum(row["new_tokens"] - 1 for row in timed) / sum(row["writing_seconds"] for row in timed))
        tokens = sum(row["new_tokens"] for row in mine)
        if tokens:
            waiting.append(tokens / sum(row["seconds"] for row in mine))
    return {"places": len(speeds),
            "slowest": min(speeds) if speeds else None,
            "median": statistics.median(speeds) if speeds else None,
            "fastest": max(speeds) if speeds else None,
            "slowest_with_waiting": min(waiting) if waiting else None,
            "median_with_waiting": statistics.median(waiting) if waiting else None}


def slow_replies(rows: list[dict]) -> dict:
    """Tokens/s of the slowest 5 percent of these replies together, while they were written."""
    timed = sorted((row for row in rows if not row["error"] and not row["broken"]
                    and row["new_tokens"] >= MIN_RATE_TOKENS and row["writing_seconds"]),
                   key=lambda row: (row["new_tokens"] - 1) / row["writing_seconds"])
    slow = timed[:math.ceil(len(timed) / 20)]
    return {"replies": len(timed), "slow": len(slow),
            "tokens_per_second": sum(row["new_tokens"] - 1 for row in slow)
            / sum(row["writing_seconds"] for row in slow) if slow else None}


def seconds_stats(rows: list[dict], key: str = "first_text_seconds") -> dict:
    values = sorted(row[key] for row in rows if row.get(key) is not None)
    return {"turns": len(values),
            "median": statistics.median(values) if values else None,
            "p95": values[math.ceil(0.95 * len(values)) - 1] if values else None,
            "worst": values[-1] if values else None}


def scrub(text: str, options) -> str:
    """A text without address, paths, host or user name, so that the report can be published."""
    _, host, port, _ = options.target
    for word in (options.url, f"{host}:{port}", host, socket.gethostname(), Path.home().name):
        if len(word) > 2:
            text = text.replace(word, "<hidden>")
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?", "<hidden>", text)
    return re.sub(r"(?<![\w.>])(?:/[\w.@+~-]+){2,}/?", "<path>", text)


def report_of(options, jobs: list[dict], seconds: float, memory: dict) -> dict:
    turns = [turn for job in jobs for turn in job["turns"]]
    whole = [turn for turn in turns if not turn["error"] and not turn["broken"]]
    end = min(seconds, options.minutes * 60) if options.minutes else seconds
    # Ten minutes from each end, or the halves of a run too short for that.
    length, names = (600, ("first_ten", "last_ten")) if end >= 1200 else (end / 2, ("first_half", "last_half"))
    phases = []
    for name, low, high in ((names[0], 0, length), (names[1], end - length, seconds + 1)):
        inside_window = lambda rows: [turn for turn in rows if low <= turn["started"] < high]
        phases.append({"name": name, **place_speeds(inside_window(turns)),
                       "slowest_5_percent": slow_replies(inside_window(turns)),
                       "first_text": seconds_stats(inside_window(whole))})
    known = [turn for turn in whole if turn["prompt_tokens"] is not None]
    groups = {"below_8000": [t for t in known if t["prompt_tokens"] < 8000],
              "8000_to_30000": [t for t in known if 8000 <= t["prompt_tokens"] <= LARGE_PROMPT],
              "above_30000": [t for t in known if t["prompt_tokens"] > LARGE_PROMPT]}
    shares = [t["cached_tokens"] / t["prompt_tokens"] for t in known
              if t["cached_tokens"] is not None and t["prompt_tokens"]]
    compared = lower = 0
    for job in jobs:
        for before, turn in zip(job["turns"], job["turns"][1:]):
            if turn["cached_tokens"] is not None and before["prompt_tokens"] is not None:
                compared += 1
                lower += turn["cached_tokens"] < before["prompt_tokens"]
    failures = []
    for job in jobs:
        failures += [{"job": job["job"], "turn": t["turn"], "reason": scrub(t["error"], options)}
                     for t in job["turns"] if t["error"]]
        if job["reason"]:
            failures.append({"job": job["job"], "turn": job["turn"], "reason": scrub(job["reason"], options)})
    count = {end: sum(job["end"] == end for job in jobs) for end in ("finished", "stopped", "failed", "cut")}
    return {"agents": options.agents, "joined": len(jobs), **count, "seconds": seconds,
            "tickets_tried": sum(len(job["tickets_tried"]) for job in jobs),
            "tickets_solved": sum(len(job["tickets_solved"]) for job in jobs),
            "tool_calls": sum(job["tool_calls"] for job in jobs), "tool_bad": sum(job["tool_bad"] for job in jobs),
            "broken_off": sum(turn["broken"] for turn in turns),
            "whole_replies": len(whole), "repeated_replies": sum(bool(turn.get("repeated")) for turn in whole),
            "sampling": options.sampling, "sampling_not_sent": options.not_sent,
            "stuck": sum(job["stuck"] for job in jobs), "given_up": sum(job["given_up"] for job in jobs),
            "cut_at_max_tokens": sum(turn["finish_reason"] == "length" for turn in whole),
            "tokens_counted_from": "chunks" if any(t["tokens_counted_from"] == "chunks" for t in whole) else "usage",
            **place_speeds(turns), "slowest_5_percent": slow_replies(turns), "phases": phases,
            "longest_gap": seconds_stats(whole, "longest_gap_seconds"), "first_text": seconds_stats(whole),
            "first_text_by_prompt": {key: seconds_stats(value) for key, value in groups.items()},
            "cores": os.cpu_count(), "check_seconds": sum(job["check_seconds"] for job in jobs),
            "search_seconds": sum(job["search_seconds"] for job in jobs),
            "largest_prompt": max((t["prompt_tokens"] for t in known), default=None),
            "turns_above_30000": sum(t["prompt_tokens"] is not None and t["prompt_tokens"] > LARGE_PROMPT for t in turns),
            "cached_share_median": statistics.median(shares) if shares else None,
            "cache_compared_turns": compared, "cached_lower_turns": lower, **memory, "failures": failures,
            "jobs": [{key: job[key] for key in ("job", "place", "end", "tickets_tried", "tickets_solved")}
                     for job in jobs],
            "turns": [{**turn, "error": turn["error"] and scrub(turn["error"], options)} for turn in turns]}


def table(report: dict) -> str:
    def show(value, digits: int = 1) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    def waits(one: dict) -> str:
        return f"median {show(one['median'], 2)}  p95 {show(one['p95'], 2)}  worst {show(one['worst'], 2)}"

    keys = ("agents", "joined", "finished", "stopped", "failed", "cut", "tickets_tried", "tickets_solved",
            "tool_calls", "tool_bad", "broken_off")
    rows = [["agents", "joined", "finished", "stopped", "failed", "cut", "tickets", "solved", "calls", "bad",
             "broken off"], [str(report[key]) for key in keys]]
    widths = [max(len(row[column]) for row in rows) for column in range(len(keys))]
    lines = ["  ".join(cell.rjust(width) for cell, width in zip(row, widths)) for row in rows]
    lines.append("tokens/s of an agent while it writes, and with waiting")
    for name, one in [("whole run", report)] + [(phase["name"].replace("_", " "), phase) for phase in report["phases"]]:
        lines.append(f"  {name:10}  slowest {show(one['slowest'])}  median {show(one['median'])}  "
                     f"fastest {show(one['fastest'])}  waiting: slowest {show(one['slowest_with_waiting'])}  "
                     f"median {show(one['median_with_waiting'])}"
                     # The slowest of all is a place without a reply to time.
                     + (f"  ({one['places']} of {report['agents']} places)" if one["places"] < report["agents"] else ""))
    parts = [("whole run", report["slowest_5_percent"])]
    parts += [(phase["name"].replace("_", " "), phase["slowest_5_percent"]) for phase in report["phases"]]
    lines.append(f"tokens/s of the slowest 5% of replies of {MIN_RATE_TOKENS} tokens or more: " + ", ".join(
        f"{name} {show(one['tokens_per_second'])} ({one['slow']} of {one['replies']})" for name, one in parts))
    lines.append(f"longest gap between two pieces of a reply, in seconds: {waits(report['longest_gap'])}")
    lines.append("first text in seconds")
    lines.append(f"  {'whole run':13}  {waits(report['first_text'])}")
    for phase in report["phases"]:
        lines.append(f"  {phase['name'].replace('_', ' '):13}  {waits(phase['first_text'])}")
    for key, one in report["first_text_by_prompt"].items():
        lines.append(f"  {key.replace('_', ' '):13}  {waits(one)}  ({one['turns']} turns)")
    lines.append(f"largest prompt {report['largest_prompt'] or '-'}, turns above {LARGE_PROMPT}: "
                 f"{report['turns_above_30000']}, replies cut at --max-tokens: {report['cut_at_max_tokens']}")
    cut, whole = report["cut_at_max_tokens"], report["whole_replies"]
    again = report["repeated_replies"]
    lines.append(f"replies equal to an earlier one of their job: {again} of {whole} ({again / max(whole, 1) * 100:.0f}%); "
                 f"jobs stuck: {report['stuck']}, tickets given up: {report['given_up']}")
    sent = ", ".join(f"{key} {value:g}" for key, value in report["sampling"].items())
    left = ", ".join(f"{key} {value}" for key, value in report["sampling_not_sent"].items())
    lines.append(f"sampling asked for: {sent or 'none, the server took its own'}"
                 + (f"; released with, but not sent: {left}" if left else ""))
    if whole and cut / whole > 0.05:
        lines.append(f"{cut} of {whole} replies ({cut / whole * 100:.0f}%) ended at --max-tokens. A cut thought "
                     "makes no tool call, so the solved count is too low.")
    lines.append(f"cores of this machine: {report['cores']}; seconds in checks {report['check_seconds']:.1f}, "
                 f"in searches {report['search_seconds']:.1f}, summed over the agents")
    share = report["cached_share_median"]
    if share is None:
        lines.append("cached tokens: the server does not say")
    else:
        lines.append(f"cached share of the prompt, median {share * 100:.1f}%; turns with fewer cached tokens than "
                     f"the prompt before: {report['cached_lower_turns']} of {report['cache_compared_turns']}")
    lines.append(f"peak memory in MiB: server {show(report['server_peak_mib'], 0)}, "
                 f"gpu {show(report['gpu_peak_mib'], 0)}")
    lines.append("solved/tried by job: " + ", ".join(
        f"{job['job']}: {len(job['tickets_solved'])}/{len(job['tickets_tried'])} {job['end']}" for job in report["jobs"]))
    return "\n".join(lines)


def share(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise ValueError
    return value


def at_least_zero(text: str) -> float:
    value = float(text)
    if not 0 <= value < float("inf"):
        raise ValueError
    return value


def parse_options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", required=True, help="address of the server, with or without /v1")
    parser.add_argument("--model", help="model name to send (vLLM needs it)")
    parser.add_argument("--agents", type=positive(int), default=8, help="agents at once (default: %(default)s)")
    parser.add_argument("--minutes", type=positive(float), help="length of the run (default: 30, none with --jobs)")
    parser.add_argument("--jobs", type=positive(int), help="end after this many jobs")
    parser.add_argument("--one-at-a-time", action="store_true",
                        help="the same seeded jobs with one agent, to compare solved counts; "
                             "runs --jobs jobs, or as many as --agents")
    parser.add_argument("--tickets", type=positive(int), help="most tickets of a job (default: until the context is full)")
    parser.add_argument("--turns", type=positive(int), default=15, help="most requests a ticket (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the jobs and the requests (default: %(default)s)")
    parser.add_argument("--generation-config", metavar="FILE",
                        help="generation_config.json of the model, for the sampling to ask for "
                             "(default: send none, the server takes its own)")
    parser.add_argument("--temperature", type=at_least_zero, metavar="X",
                        help="ask for this temperature instead; 0 takes the likeliest token")
    parser.add_argument("--max-context", type=positive(int), default=40000,
                        help="a job ends as its prompt comes near this many tokens; the server needs room "
                             "for --max-tokens above it (default: %(default)s)")
    parser.add_argument("--stop-share", type=share, default=0.15,
                        help="share of jobs whose user leaves during a reply (default: %(default)s)")
    parser.add_argument("--tools", choices=("native", "text"), default="native",
                        help="text for a model whose template takes no tools")
    parser.add_argument("--history", choices=("full", "dropped"), default="full",
                        help="whether earlier reasoning goes back to the server (default: %(default)s)")
    parser.add_argument("--sandbox", metavar="COMMAND", help="put before each check; {dir} is the folder of the ticket")
    parser.add_argument("--no-sandbox", action="store_true",
                        help="run code that the model wrote as this user: only on a machine that may be thrown away")
    parser.add_argument("--timeout", type=positive(float), default=600.0, metavar="SECONDS",
                        help="longest wait for the next data of a reply (default: %(default)s)")
    parser.add_argument("--max-tokens", type=positive(int), default=2048, help="new tokens a turn (default: %(default)s)")
    parser.add_argument("--server-pid", type=int, help="process of the server, for its peak memory")
    parser.add_argument("--gpu-memory", action="store_true", help="sample nvidia-smi during the run")
    parser.add_argument("--min-speed", type=positive(float), metavar="X",
                        help="exit code 1 unless every agent writes faster than X tokens/s")
    parser.add_argument("--out", help="write all results as JSON")
    parser.add_argument("--texts", metavar="FILE",
                        help="write every reply and tool result in full, one JSON object a line")
    parser.add_argument("--check-tickets", action="store_true", help="only prove the tickets and list them")
    options = parser.parse_args(argv)
    try:
        options.target = endpoint(options.url)
    except OptionError as error:
        parser.error(str(error))
    options.sampling, options.not_sent = {}, {}
    if options.generation_config:
        try:
            options.sampling, options.not_sent = released_sampling(options.generation_config)
        except (OSError, ValueError) as error:
            parser.error(f"--generation-config: {error}")
    if options.temperature is not None:
        options.sampling["temperature"] = options.temperature
    if options.one_at_a_time:
        options.jobs = options.jobs or options.agents
        options.agents = 1
    if options.minutes is None and options.jobs is None:
        options.minutes = 30.0
    return options


_PREPARED = None


def prepared_tickets() -> list[Ticket]:
    """The tickets that hold on this Python, proved once."""
    global _PREPARED
    if _PREPARED is None:
        active = []
        with tempfile.TemporaryDirectory(prefix="agent_tickets_") as folder:
            for index, row in enumerate(TICKETS):
                ticket = Ticket(index, row)
                ok, reason = ticket.prepare(Path(folder))
                if ok:
                    active.append(ticket)
                else:
                    print(f"ticket {index} left out: {reason}", file=sys.stderr)
        _PREPARED = active
    return _PREPARED


def main(argv: list[str] | None = None) -> int:
    options = parse_options(argv)
    options.active_tickets = prepared_tickets()
    if len(options.active_tickets) < 12:
        print(f"error: only {len(options.active_tickets)} tickets hold", file=sys.stderr)
        return 2
    if options.check_tickets:
        for ticket in options.active_tickets:
            print(f"{ticket.index:02d}  {ticket.module}  {ticket.report}")
        return 0
    if not options.sandbox and not options.no_sandbox:
        print("error: the checks run code that the model wrote. Give --sandbox COMMAND, or --no-sandbox "
              "on a machine that may be thrown away.", file=sys.stderr)
        return 2
    if options.sandbox:
        with tempfile.TemporaryDirectory() as folder:
            probe = run_check_process("assert True\n", Path(folder), options.sandbox)
        if probe.returncode != 0:
            print(f"error: a check does not run under --sandbox: {probe.stdout.strip()[-200:]}", file=sys.stderr)
            return 2
    # Loads the model and is not counted.
    hello = {"messages": [{"role": "user", "content": "Say hello."}], "stream": True, "max_tokens": 8}
    if options.model:
        hello["model"] = options.model
    first = ask(options.target, hello, options.timeout)
    if first["error"] and first["error"] != "empty reply":
        print(f"error: the server does not answer: {first['error']}", file=sys.stderr)
        return 2
    if options.texts:
        open(options.texts, "w", encoding="utf-8").close()
    memory = Memory(options.server_pid, options.gpu_memory)
    memory.start()
    jobs, seconds = run_jobs(options)
    report = report_of(options, jobs, seconds, memory.stop())
    print(table(report))
    if report["tokens_counted_from"] == "chunks":
        print("The server sent no token counts: each piece of text counts as one token.")
    for failure in report["failures"]:
        print(f"failed: job {failure['job']}, turn {failure['turn']}: {failure['reason']}")
    if options.out:
        # Without the address and the paths, so that the file can be published.
        kept = ("agents", "minutes", "tickets", "turns", "seed", "max_context", "max_tokens", "stop_share",
                "tools", "history", "one_at_a_time", "no_sandbox", "timeout", "min_speed")
        settings = {key: getattr(options, key) for key in kept}
        settings.update(job_limit=options.jobs, model=options.model and Path(options.model).name)
        with open(options.out, "w", encoding="utf-8") as file:
            json.dump({"date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                       "options": settings, **report}, file, indent=1)
            file.write("\n")
    good = not report["failures"]
    if options.min_speed:
        places = len({turn["place"] for turn in report["turns"]})
        good = good and places > 0 and report["places"] == places and report["slowest"] > options.min_speed
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
