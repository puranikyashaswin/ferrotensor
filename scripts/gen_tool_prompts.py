#!/usr/bin/env python3
"""Prompts with tools as apply_chat_template of transformers writes them, for the tests of
ferrotensor-loader/src/chat_template/tools.rs.

usage: python3 -I scripts/gen_tool_prompts.py MODEL_DIR... > ferrotensor-loader/tests/data/tool_prompts.json

Run with transformers 5.24.1 on a CPU; no model weights are read. MODEL_DIR holds the tokenizer files of a model and the
file .revision with its name and commit. The file in the repository is made from Qwen/Qwen2.5-7B-Instruct,
Qwen/Qwen3-0.6B, ibm-granite/granite-4.1-3b and HuggingFaceTB/SmolLM3-3B, whose templates are under Apache-2.0. The
template of Llama 3.2 is under a licence of its own and stays out: IPYTHON below is a small one written for this test
that takes tools in the same way. A file made from any other model is compared by the ignored test, with
FERROTENSOR_TOOL_PROMPT_CASES=FILE.
"""
import datetime
import json
import re
import sys

import jinja2
import transformers
import transformers.utils.chat_template_utils as template_utils
from transformers import AutoTokenizer

NOW = datetime.datetime(2026, 12, 22, 13, 45, 7)


class FixedClock(datetime.datetime):
    """The clock of strftime_now, which some templates print the date with."""

    @classmethod
    def now(cls, tz=None):
        return NOW


template_utils.datetime = FixedClock

# The tools go into the first user message, a call is JSON without tags and must be the only one of its turn.
IPYTHON = """{{- bos_token }}
{%- if not tools is defined %}{% set tools = none %}{% endif %}
{%- if not day is defined %}{% set day = strftime_now("%d %b %Y") %}{% endif %}
{%- if messages[0]['role'] == 'system' %}
    {%- set system = messages[0]['content'] | trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system = "" %}
{%- endif %}
{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}
{%- if tools is not none %}{{- "Environment: ipython\\n" }}{% endif %}
{{- "Date: " + day + "\\n\\n" + system + "<|eot_id|>" }}
{%- if tools is not none %}
    {%- if messages | length == 0 %}{{- raise_exception("tools need a user message") }}{% endif %}
    {{- '<|start_header_id|>user<|end_header_id|>\\n\\nAnswer with {"name": a function, "parameters": its arguments}.\\n\\n' }}
    {%- for tool in tools %}
        {{- tool | tojson(indent=4) }}
        {{- "\\n\\n" }}
    {%- endfor %}
    {{- messages[0]['content'] | trim + "<|eot_id|>" }}
    {%- set messages = messages[1:] %}
{%- endif %}
{%- for message in messages %}
    {%- if 'tool_calls' in message %}
        {%- if not message.tool_calls | length == 1 %}{{- raise_exception("one call in a turn") }}{% endif %}
        {%- set call = message.tool_calls[0].function %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n{"name": "' + call.name + '", "parameters": ' }}
        {{- call.arguments | tojson }}
        {{- "}<|eot_id|>" }}
    {%- elif message.role == "tool" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\\n\\n" }}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- else %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] | trim + '<|eot_id|>' }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}
"""


def tool(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


def call(number, name, arguments):
    """A call as a client sends it back: the arguments are a text."""
    return {"id": f"call_{number}", "type": "function", "function": {"name": name, "arguments": arguments}}


WEATHER = tool("get_weather", "The weather in a city.", {"city": {"type": "string"}}, ["city"])
CLOCK = tool("get_time", "The time now.", {})
SEARCH = tool("search", "Finds <b>places</b> & \"streets\", e.g. in Köln 🌦.\nOne query at a time.", {
    "query": {"type": "string", "description": "Straße, 東京 or a name"},
    "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
    "area": {"type": "object", "additionalProperties": False, "required": ["center"], "properties": {
        "center": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "radius": {"type": ["number", "null"], "default": 1.5},
        "units": {"type": "string", "enum": ["km", "mi"], "default": None}}},
    "open_now": {"type": "boolean", "default": False}}, ["query"])
ASK = {"role": "user", "content": "How is the weather in Köln?"}
USED = [ASK, {"role": "assistant", "content": None, "tool_calls": [call(1, "get_weather", '{"city": "Köln"}')]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": '{"sky": "rain", "high": 9.5}'}]

# Requests in the form of the chat completions API.
REQUESTS = {
    "one tool": {"tools": [WEATHER], "messages": [ASK]},
    "several tools and a system message": {"tools": [WEATHER, CLOCK], "messages": [
        {"role": "system", "content": "You are a helpful assistant.\nAnswer briefly."}, ASK]},
    "a nested schema": {"tools": [SEARCH], "messages": [{"role": "user", "content": " Cafés near the \"Dom\"? \n"}]},
    "a call and its answer": {"tools": [WEATHER], "messages": USED},
    "a call after a text, then a new question": {"tools": [WEATHER, CLOCK], "messages": USED[:1] + [
        {"role": "assistant", "content": "I look it up.", "refusal": None, "tool_calls": USED[1]["tool_calls"]}, USED[2],
        {"role": "assistant", "content": "It rains, 9.5 °C.", "tool_calls": None},
        {"role": "user", "content": "And what time is it?"}]},
    "two calls in one turn": {"tools": [WEATHER, CLOCK], "messages": [
        {"role": "user", "content": "Weather in Rome, and the time?"},
        {"role": "assistant", "content": None, "tool_calls": [
            call(1, "get_weather", '{"city": "Rome"}'), call(2, "get_time", "{}")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_2", "content": "13:45"}]},
    "arguments of every type": {"tools": [SEARCH], "messages": [
        {"role": "user", "content": "Search."},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "search", json.dumps({
            "query": "a \"b\"\n\tc\\d é 東 🌦", "limit": 3, "area": {"center": [50.94, -6.0], "radius": None, "big": 1e16},
            "open_now": True, "tags": [], "small": 1e-7}))]},
        {"role": "tool", "tool_call_id": "call_1", "content": "line 1\nline 2\n"}]},
    "a call without arguments": {"tools": [CLOCK], "messages": [
        {"role": "user", "content": "The time?"},
        {"role": "assistant", "content": None, "tool_calls": [call(1, "get_time", "")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "13:45"}]},
    "a thought before the call": {"tools": [WEATHER], "messages": [
        ASK, {"role": "assistant", "content": None, "reasoning": "The tool knows.", "tool_calls": USED[1]["tool_calls"]},
        USED[2]]},
    "tool_choice none": {"tools": [WEATHER], "tool_choice": "none", "messages": USED},
}


def template_messages(messages):
    """The messages as a user of transformers has them: the arguments of a call are an object."""
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for one in message.get("tool_calls") or []:
            one["function"]["arguments"] = json.loads(one["function"]["arguments"] or "{}")
    return messages


def prompts(tokenizer, **template):
    """The prompt of every request, or the words with which the template refuses it."""
    out = {}
    for name, request in REQUESTS.items():
        tools = None if request.get("tool_choice") == "none" else request["tools"]
        try:
            out[name] = tokenizer.apply_chat_template(
                template_messages(request["messages"]), tools=tools, tokenize=False, add_generation_prompt=True, **template)
        except jinja2.exceptions.TemplateError as error:
            out[name] = {"refused": str(error)}
    return out


def licence(folder):
    """The licence that the model page names."""
    found = re.search(r"^license: *(\S+)", open(f"{folder}/README.md", encoding="utf-8").read(), re.M)
    return found and found[1]


def main():
    models = []
    for folder in sys.argv[1:]:
        name, revision = open(f"{folder}/.revision").read().split()
        tokenizer = AutoTokenizer.from_pretrained(folder)
        tokens = {k: v for k, v in tokenizer.special_tokens_map.items() if isinstance(v, str)}
        models.append({"model": name, "revision": revision, "licence": licence(folder), "template": tokenizer.chat_template, "tokens": tokens,
                       "prompts": prompts(tokenizer)})
    if not models:
        sys.exit(__doc__)
    tokens = {"bos_token": "<|begin_of_text|>"}
    models.append({"model": "a small template with JSON calls without tags", "revision": None, "licence": None, "template": IPYTHON,
                   "tokens": tokens, "prompts": prompts(tokenizer, chat_template=IPYTHON, **tokens)})

    def line(value):
        return json.dumps(value, ensure_ascii=False)

    def lines(values):
        return "{\n" + ",\n".join(f"{line(k)}: {line(v)}" for k, v in values.items()) + "}"

    # A prompt a line, so that a change shows in the diff.
    print('{"transformers": ' + line(transformers.__version__) + ',\n"requests": ' + lines(REQUESTS) + ',\n"models": [\n'
          + ",\n".join("{" + ",\n".join(f"{line(k)}: {lines(v) if k == 'prompts' else line(v)}" for k, v in m.items()) + "}"
                       for m in models) + "]}")


main()
