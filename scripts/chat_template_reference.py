#!/usr/bin/env python3
"""Runs chat templates with Jinja2, set up as Hugging Face Transformers sets it up, for the tests of
ferrotensor-loader/src/chat_template.

Usage: python3 -I scripts/chat_template_reference.py > ferrotensor-loader/tests/data/chat_templates.json
  writes the cases below, small templates that use every statement, filter, test and method the interpreter has.
       python3 -I scripts/chat_template_reference.py TEMPLATE... > CASES.json
  writes cases for released templates (chat_template.jinja files, or tokenizer_config.json files that hold one), each
  with a few conversations. FERROTENSOR_CHAT_TEMPLATE_CASES=CASES.json makes the ignored test compare them.
"""
import datetime
import json
import os
import sys

import jinja2
import jinja2.ext
import jinja2.sandbox

NOW = datetime.datetime(2026, 12, 22, 13, 45, 7, tzinfo=datetime.timezone.utc)


class Generation(jinja2.ext.Extension):
    """The tag that marks the reply for training code; it prints what it holds."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(line)

    def _body(self, caller):
        return caller()


def environment():
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = NOW.strftime
    return env


ENV = environment()


def group(templates, **variables):
    """The outputs of templates by name for the same variables."""
    cases = []
    for name, template in templates.items():
        try:
            expected = ENV.from_string(template).render(**variables)
        except Exception as e:  # any error of the template, of its own or of Python
            print(f"{name}: {type(e).__name__}: {e}", file=sys.stderr)
            expected = None
        cases.append({"name": name, "template": template, "expected": expected})
    return {"variables": variables, "cases": cases}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "The weather in a place, \"now\" or later <b>&</b>.",
        "parameters": {"type": "object", "required": ["place"], "properties": {
            "place": {"type": "string", "description": "A city, e.g. K\u00f6ln \U0001f326"},
            "days": {"type": "integer", "default": 1, "minimum": 0},
            "units": {"type": "string", "enum": ["C", "F"]},
            "limits": {"type": "object", "properties": {"low": {"type": "number", "default": -1.5}}},
            "tags": {"type": "array", "items": {"type": "string"}}}}}},
    {"type": "function", "function": {"name": "now", "description": "The time.", "parameters": {}}},
]
CHAT = [
    {"role": "system", "content": "You are helpful.\nAnswer briefly."},
    {"role": "user", "content": "What is the weather in K\u00f6ln?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {
            "name": "get_weather", "arguments": {"place": "K\u00f6ln", "days": 2, "exact": True, "note": None,
                                                 "limits": {"low": -1.5, "high": 1e16}, "tags": ["a", "b\n"]}}},
        {"id": "call_2", "type": "function", "function": {"name": "now", "arguments": {}}}]},
    {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "{\"sky\": \"rain\"}"},
    {"role": "tool", "tool_call_id": "call_2", "name": "now", "content": "13:45"},
    {"role": "assistant", "content": "  Rain, <|and|> it's 13:45. ", "reasoning_content": "Read both results."},
    {"role": "user", "content": "And tomorrow? \"Maybe\" 100% it's fine\\n"},
]


def own_cases():
    values = {"i": 7, "x": 2.5, "s": " Some text, some MORE text\n", "t": True, "f": False, "n": None, "e": "",
              "l": [3, 1, 2, 1], "w": ["b", "A", "c", "a"], "d": {"b": 1, "a": {"c": [1, 2.0, "x'y"]}, "C": None},
              "big": 12345678901, "tiny": 1e-7, "huge": 1.5e22, "u": "stra\u00dfe \u00e9t\u00e9 \U0001f600",
              "rows": [{"k": "x", "v": 3}, {"k": "Y", "v": 1}, {"k": "z", "v": 2}, {"k": "x"}]}
    lines = {
        "print": ["i", "x", "s", "t", "f", "n", "e", "l", "w", "d", "big", "tiny", "huge", "u", "missing", "rows[3].v",
                  "'a' 'b'", "\"q\\\"\\n\\t\\x41\\u00e9\\\\ \\d\"", "(1, 2)", "()", "[]", "{}", "{'a': 1, 'b': [none]}",
                  "[1, 2,]", "1.0", "1e3", "1_000", "-3", "-x", "+i", "'%'"],
        "arithmetic": ["i + 1", "i - 10", "i * x", "i / 2", "8 / 2", "i // 2", "-i // 2", "i % 4", "-i % 4", "x % 1", "2 ** 10", "2 ** -1",
                       "x ** 2", "'a' + 'b'", "'ab' * 3", "l + [9]", "i ~ 'a' ~ n ~ missing", "1 + 2 * 3 - 4 / 2", "2 * 3 ** 2",
                       "-2 ** 2", "1 ~ 2 + 3", "'a' ~ 1 + 2", "10 - 3 - 2", "i + t", "7.0 // 2", "-7.5 // 2", "i + n", "s + i", "i / 0", "missing + 1"],
        "compare": ["i == 7", "i == 7.0", "i != 7", "1 < 2 < 3", "1 < 3 < 2", "'a' < 'b'", "x >= 2.5", "l == [3, 1, 2, 1]", "t == 1",
                    "n == none", "missing == missing", "missing == none", "1 in l", "'text' in s", "'b' in d", "'z' not in d", "5 not in l",
                    "not t", "not f and t", "t or missing.x", "f and missing.x", "e or 'default'", "n or 0", "l and 'full'", "not i in l", "'a' in missing",
                    "[1, 2] < [1, 3]", "'a' < 1", "n < 1", "d == {'C': none, 'b': 1, 'a': {'c': [1, 2, \"x'y\"]}}"],
        "choice": ["'yes' if t else 'no'", "'yes' if f", "1 if f else 2 if f else 3", "(1 if t else 2) + 1", "'a' if t and not f else 'b'",
                   "d.b if d.b is defined else 0", "i if i is number and x is float else n"],
        "look": ["d.b", "d['b']", "d.a.c[2]", "d.a['c'][-1]", "d.a.c.0", "l[0]", "l[-1]", "l[9]", "s[1]", "s[-2]", "d.nothing", "d['nothing']",
                 "d.nothing.more", "missing.x", "missing['x']", "n.x", "i.x", "l[1:]", "l[:2]", "l[-2:]", "l[::-1]", "l[1:3]", "l[::2]", "l[3:0:-1]", "s[1:5]",
                 "s[:-1]", "s[::-1]", "u[-1]", "l[5:]", "l[-9:2]", "rows[0].k", "rows[0]['v'] + 1", "d.items is defined", "d.get('b')", "d.get('q')", "d.get('q', 5)",
                 "d.items() | list", "d.keys() | list", "d.values() | list", "d.a.get('c')[0]", "d[i]"],
        "text": ["s.strip()", "s.lstrip()", "s.rstrip()", "'xxaxx'.strip('x')", "'xyaxy'.lstrip('yx')", "s.split()", "s.split(',')", "s.split(' ', 1)",
                 "'a,b,c'.rsplit(',', 1)", "' a  b  c '.split(none, 1)", "'a b  c'.rsplit(none, 1)", "s.splitlines()", "'a\\nb\\n'.splitlines()", "'a\\n\\nb'.splitlines()", "''.splitlines()", "s.upper()", "s.lower()",
                 "s.title()", "\"it's a-b\".title()", "s.strip().capitalize()", "s.replace('some', 'any')", "'aaa'.replace('a', 'b', 2)", "s.find('text')", "s.find('zzz')", "s.rfind('text')",
                 "u.find('\u00e9')", "s.count('e')", "', '.join(w)", "s.startswith(' S')", "s.endswith('\\n')", "'abc'.startswith(('x', 'a'))", "'a:b:c'.partition(':')", "'a:b:c'.rpartition(':')", "'abc'.partition(':')",
                 "'abc'.removeprefix('a')", "'abc'.removesuffix('bc')", "'12'.isdigit()", "'1a'.isdigit()", "'ab'.isalpha()", "''.isalpha()", "'AB'.isupper()", "'aB'.islower()", "' '.isspace()", "l.index(2)", "l.count(1)", "l.index(9)",
                 "'abc'.nothing", "'abc'.nothing()", "', '.join(l)"],
        "filters": ["s | trim", "'xax' | trim('x')", "i | trim", "s | upper", "s | lower", "s | title", "'hello-world (foo bar)' | title", "'hELLO wORLD' | capitalize", "s | length", "l | count", "d | length", "missing | length", "i | length",
                    "u | length", "l | first", "l | last", "[] | first", "[] | last", "s | first", "l | join", "l | join(', ')", "rows | join('/', attribute='k')", "w | sort", "w | sort(reverse=true)", "w | sort(case_sensitive=true)",
                    "rows[:3] | sort(attribute='v') | map(attribute='k') | list", "l | sort", "l | unique | list", "w | unique | list", "w | unique(case_sensitive=true) | list", "l | reverse | list", "'abc' | reverse",
                    "l | sum", "rows[:3] | sum(attribute='v')", "l | sum(start=10)", "l | max", "l | min", "w | max", "rows[:3] | max(attribute='v')", "[] | max", "x | round", "2.675 | round(2)", "3.5 | round", "7 | round", "2.1 | round(method='ceil')", "x | int", "'42' | int", "'4.9' | int",
                    "'q' | int", "'q' | int(-1)", "'2.5' | float", "'q' | float", "i | float", "-3 | abs", "(-3) | abs", "i | string + 'a'", "l | string", "n | string", "missing | default('q')", "e | default('q')", "e | default('q', true)", "missing | default", "missing | d(3)", "n | default('q')", "d.nothing | default(d.b)",
                    "d | items | list", "missing | items | list", "d | dictsort", "d | dictsort(true)", "{'x': 2, 'y': 1} | dictsort(by='value')", "{'x': 2, 'y': 1} | dictsort(reverse=true)", "w | map('upper') | list", "w | map('upper') | join('')", "['a-b', 'c'] | map('replace', '-', '+') | list", "rows | map(attribute='v', default=0) | list",
                    "rows | selectattr('v') | list | length", "rows | selectattr('v', 'defined') | map(attribute='v') | list", "rows | selectattr('k', 'equalto', 'x') | list | length", "rows | rejectattr('k', '==', 'x') | map(attribute='k') | list", "l | select('odd') | list", "l | reject('greaterthan', 1) | list", "[0, 1, ''] | select | list", "l | select('in', [1, 2]) | list",
                    "\"<a href='x'>&\\\"\" | escape", "'<' | e", "'<b>' | safe", "'a\\nb\\n\\nc' | indent(2)", "'a\\nb' | indent(2, true)", "'a\\n\\nb' | indent('> ', blank=true)", "s | replace('text', 'word')", "'a b  c' | wordcount", "s | list | length", "l | nothing", "s | trim | lower | replace(' ', '_')", "d.a.c | map('string') | join(' ')", "n | upper", "x | abs"],
        "json": ["d | tojson", "u | tojson", "u | tojson(ensure_ascii=true)", "d | tojson(indent=2)", "l | tojson(indent=1)", "[] | tojson(indent=2)", "{} | tojson(indent=2)", "[[], {}] | tojson(indent=2)", "d | tojson(separators=(',', ':'))", "d | tojson(indent=2, separators=(',', ' : '))", "d | tojson(sort_keys=true)",
                 "'\\n\\t\"\\\\/\\x01\\x7f' | tojson", "x | tojson", "huge | tojson", "tiny | tojson", "big | tojson", "1e16 | tojson", "1e15 | tojson", "0.0001 | tojson", "0.00001 | tojson", "100.0 | tojson", "0.1 + 0.2", "1 / 3", "none | tojson", "true | tojson", "missing | tojson", "s | tojson | length", "(d | tojson)[:-1] ~ ', \"z\": 0}'"],
        "tests": ["i is defined", "missing is defined", "missing is undefined", "missing is not defined", "n is none", "e is none", "n is not none", "t is boolean", "i is boolean", "t is true", "f is false", "i is true", "i is number", "t is number", "s is number", "i is integer", "t is integer", "x is float", "s is string", "l is string",
                  "d is mapping", "l is mapping", "l is sequence", "s is sequence", "d is sequence", "i is sequence", "l is iterable", "s is iterable", "n is iterable", "missing is iterable", "namespace is callable", "f is sameas false", "0 is sameas false", "n is sameas none", "i is eq 7", "i is equalto(7)", "i is ne 7", "i is gt 3", "i is lt(3)", "i is ge 7", "i is le 6", "1 is in l",
                  "i is odd", "i is even", "9 is divisibleby 3", "9 is divisibleby(2)", "'abc' is lower", "'ABC' is upper", "i is odd and x is float", "i is nothing", "not i is odd", "i is not odd or t", "d.b is defined and d.b is number", "'x' if n is none else 'y'"],
        "functions": ["range(3) | list", "range(1, 4) | list", "range(5, 0, -2) | list", "range(0) | list", "range(200000) | length", "dict(a=1, b='x')", "dict({'q': 1}, a=2)", "namespace(a=1).a", "strftime_now('%Y-%m-%d')", "strftime_now('%d %b %Y')", "strftime_now('%A, %B %-d, %Y %H:%M:%S %I %p %j %y %a')", "strftime_now('100%%')",
                      "raise_exception('no')", "nothing()", "s()", "d.b()"],
    }
    prints = {f"{kind}: {e}": "{{ " + e + " }}" for kind, expressions in lines.items() for e in expressions}
    blocks = {
        "whitespace of plain tags": "a\n  {% if t %}\n  b\n  {% endif %}\n c {% if t %} d {% endif %}\n\ne\n",
        "whitespace of marked tags": "a \n {%- if t -%} \n b \n {%- endif -%} \n c {{- i -}} d \n {{ i }}\n\n{{- i }}\n x",
        "whitespace kept by a plus": "a\n  {%+ if t %}\nb\n  {%+ endif +%}\nc",
        "a line of its own prints nothing": "{% set a = 1 %}\n   {% set b = 2 %}\n{{ a + b }}\n",
        "text before a tag keeps its spaces": "x   {% if t %}y{% endif %}   z",
        "a print tag keeps the spaces before it": "a\n   {{ i }}\nb",
        "a tag after a trimmed line end": "{% if t %}\n   {% if t %}\nq{% endif %}{% endif %}",
        "comments": "a {# one #} b\n  {# two\n lines #}\nc {#- three -#} d\n{# #}e",
        "windows line ends": "a\r\n{% if t %}\r\nb\r\n{% endif %}\r\nc\r\n",
        "raw": "{% raw %}{{ i }} {% if %}{% endraw %}|{%- raw -%} {{ x }} {%- endraw -%} |\n  {% raw %}\nq\n  {% endraw %}\nz",
        "braces inside": "{{ {'a': {'b': '}}'}}['a']['b'] }}{{ '%}' }}{% set q = {'a': {}} %}{{ q }}",
        "one line end at the end": "{{ i }}\n\n",
        "if and elif": "{% for k in [1, 2, 3, 4] %}{% if k == 1 %}one{% elif k == 2 %}two{% elif k == 3 %}three{% else %}more{% endif %} {% endfor %}",
        "loop variables": "{% for k in w %}{{ loop.index }}{{ loop.index0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.revindex }}{{ loop.revindex0 }}{{ k }}{{ loop.previtem }}{{ loop.nextitem }};{% endfor %}",
        "loop else": "{% for k in [] %}x{% else %}none{% endfor %}{% for k in l %}{{ k }}{% else %}none{% endfor %}",
        "loop filter": "{% for k in l if k > 1 %}{{ loop.index }}:{{ k }}/{{ loop.length }} {% endfor %}{% for r in rows if r.v is defined and r.v < 3 %}{{ r.k }}{% else %}q{% endfor %}",
        "loop filter that keeps nothing": "{% for k in l if k > 9 %}x{% else %}none{% endfor %}",
        "loop unpacking": "{% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %}{% for k, v in d | items %}{{ k }}{% endfor %}{% for a, (b, c) in [[1, [2, 3]]] %}{{ a + b + c }}{% endfor %}",
        "loop over text, keys and nothing": "{% for c in 'a\u00e9' %}{{ c }}.{% endfor %}{% for k in d %}{{ k }}{% endfor %}{% for k in missing %}x{% endfor %}",
        "loop over a number": "{% for k in i %}x{% endfor %}",
        "loop over none": "{% for k in n %}x{% endfor %}",
        "loop controls": "{% for k in l %}{% if k == 1 %}{% continue %}{% endif %}{% if k == 2 %}{% break %}{% endif %}{{ k }}{% endfor %}!",
        "loop cycle": "{% for k in l %}{{ loop.cycle('a', 'b', 'c') }}{% endfor %}",
        "loops inside loops": "{% for a in [1, 2] %}{% for b in [1, 2] %}{{ loop.index }}{{ a }}{{ b }} {% endfor %}{{ loop.index }}{% endfor %}",
        "a tuple without brackets": "{% for a in 1, 2, 3 %}{{ a }}{% endfor %}{% set a, b = 1, 'x' %}{{ b }}{{ a }}",
        "scope of a loop": "{% set a = 0 %}{% for k in l %}{% set a = a + k %}{{ a }}{% endfor %}{{ a }}{% for k in l %}{% if loop.first %}{% set z = 1 %}{% endif %}{{ z }}{% endfor %}",
        "scope of an if": "{% if t %}{% set a = 5 %}{% endif %}{{ a }}",
        "namespace": "{% set ns = namespace(a=0, seen=[]) %}{% for k in l %}{% set ns.a = ns.a + k %}{% set ns.seen = ns.seen + [k] %}{% endfor %}{{ ns.a }}{{ ns.seen }}{{ ns.other }}{% set ns.other = 1 %}{{ ns.other }}",
        "an attribute of no namespace": "{% set d.b = 2 %}{{ d.b }}",
        "block set": "{% set a %}\n x {{ i }}\n{% endset %}[{{ a }}]{% set b | trim | upper %} y {% endset %}[{{ b }}]",
        "filter block": "{% filter upper | trim %} a{{ i }}b {% endfilter %}|",
        "with": "{% set a = 1 %}{% with a = 2, b = a %}{{ a }}{{ b }}{% endwith %}{{ a }}{{ b }}",
        "macros": "{% macro m(a, b=2, c=none) %}<{{ a }},{{ b }},{{ c }}>{% endmacro %}{{ m(1) }}{{ m(1, c=3) }}{{ m(b=5, a=4) }}{{ m() }}{{ m(m(1)) | length }}",
        "macros with too many arguments": "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, 2) }}",
        "macros with an unknown argument": "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(z=2) }}",
        "macros see the template's variables": "{% set g = 1 %}{% macro m() %}{{ g }}{{ i }}{{ k }}{% endmacro %}{% set g = 2 %}{{ m() }}{% for k in [9] %}{{ m() }}{% endfor %}",
        "macros keep their variables": "{% macro m() %}{% set q = 1 %}{{ q }}{% endmacro %}{{ m() }}{{ q }}",
        "a macro that calls itself": "{% macro m(v) %}{% if v is mapping %}{ {%- for k, w in v.items() %}{{ k }}:{{ m(w) }};{% endfor -%} }{% elif v is sequence and v is not string %}[{% for w in v %}{{ m(w) }}{% if not loop.last %},{% endif %}{% endfor %}]{% else %}{{ v | tojson }}{% endif %}{% endmacro %}{{ m(d) }}",
        "a macro without end": "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}",
        "generation": "a{% generation %}\n b{{ i }}{% set inner = 1 %} {% endgeneration %}\nc{{ inner }}",
        "an unknown tag": "{% nothing %}",
        "an open block": "{% if t %}a",
        "an open tag": "a {{ i ",
        "an extra end": "a{% endif %}",
        "a string without end": "{{ 'abc }}",
    }
    out = [group(prints, **values), group(blocks, **values)]
    chatml = """{%- if tools %}
    {{- '<|im_start|>system\\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\\n\\n' }}
    {%- endif %}
    {{- "# Tools\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools><|im_end|>\\n" }}
{%- elif messages[0].role == 'system' %}
    {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}
{%- endif %}
{%- set ns = namespace(last=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if message.role == 'user' and message.content is string %}
        {%- set ns.last = index %}
        {%- break %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if (message.role == 'user') or (message.role == 'system' and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == 'assistant' %}
        {%- set thought = message.reasoning_content if message.reasoning_content is defined and message.reasoning_content is not none else '' %}
        {{- '<|im_start|>assistant\\n' }}
        {%- if thought and loop.index0 > ns.last - 2 %}{{ '<think>\\n' + thought.strip('\\n') + '\\n</think>\\n\\n' }}{% endif %}
        {{- message.content }}
        {%- if message.tool_calls %}
            {%- for call in message.tool_calls %}
                {%- if (loop.first and message.content) or (not loop.first) %}{{- '\\n' }}{% endif %}
                {%- if call.function %}{%- set call = call.function %}{% endif %}
                {{- '<tool_call>\\n{"name": "' }}{{- call.name }}{{- '", "arguments": ' }}
                {%- if call.arguments is string %}{{- call.arguments }}{%- else %}{{- call.arguments | tojson }}{% endif %}
                {{- '}\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == 'tool' %}
        {%- if loop.first or (messages[loop.index0 - 1].role != 'tool') %}{{- '<|im_start|>user' }}{% endif %}
        {{- '\\n<tool_response>\\n' }}{{- message.content }}{{- '\\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != 'tool') %}{{- '<|im_end|>\\n' }}{% endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{% endif %}
"""
    for name, tools in [("with tools", TOOLS), ("without tools", None)]:
        out.append(group({f"a ChatML template {name}": chatml}, messages=CHAT, tools=tools, add_generation_prompt=True))
    return out


def released_cases(paths):
    out = []
    plain = [{k: v for k, v in m.items() if k in ("role", "content", "reasoning_content")} for m in CHAT
             if m["role"] in ("system", "user") or m.get("content")]
    plain = [m for m in plain if m["role"] != "tool"]
    # Some templates take one call at a time, with an id of nine letters and digits.
    call = {"id": "abcdef123", "type": "function", "function": CHAT[2]["tool_calls"][0]["function"]}
    one_call = CHAT[:2] + [{"role": "assistant", "content": "", "tool_calls": [call]},
                           {"role": "tool", "tool_call_id": call["id"], "name": "get_weather", "content": "rain"}]
    chats = {
        "one message": (CHAT[1:2], None, {}), "system and user": (CHAT[:2], None, {}), "several turns": (plain, None, {}),
        "tools offered": (CHAT[:2], TOOLS, {}), "one tool used": (one_call, TOOLS, {}), "tools used": (CHAT, TOOLS, {}),
        "tool results last": (CHAT[:5], TOOLS, {}), "thinking off": (CHAT[:2], None, {"enable_thinking": False}),
        "low effort": (CHAT[:2], TOOLS, {"reasoning_effort": "low"}),
    }
    for path in paths:
        text, tokens = open(path).read(), {}
        config = os.path.join(os.path.dirname(path), "tokenizer_config.json")
        if os.path.exists(config):
            settings = json.load(open(config))
            for k, v in settings.items():
                v = v.get("content") if isinstance(v, dict) else v
                if k.endswith("_token") and isinstance(v, str):
                    tokens[k] = v
        if path.endswith(".json"):
            text = json.loads(text)["chat_template"]
            if isinstance(text, list):
                text = next(t["template"] for t in text if t["name"] == "default")
        for name, (messages, tools, extra) in chats.items():
            out.append(group({f"{path}: {name}": text}, messages=messages, tools=tools, documents=None,
                             add_generation_prompt=True, **tokens, **extra))
    return out


def text(value):
    return json.dumps(value, ensure_ascii=False)


# A case a line, so that a change shows in the diff.
groups = released_cases(sys.argv[1:]) if sys.argv[1:] else own_cases()
print("[" + ",\n".join('{"variables": ' + text(g["variables"]) + ',\n"cases": [\n'
                       + ",\n".join(map(text, g["cases"])) + "]}" for g in groups) + "]")
