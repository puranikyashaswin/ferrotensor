"""Reference token ids of the Qwen4 chat template, tokenizer only (no model).

usage: python -I scripts/gen_qwen4_chat_reference.py SNAPSHOT_DIR > ferrotensor-graph/tests/data/qwen4_chat_reference.json
Run with transformers 5.26.0 on a CPU. SNAPSHOT_DIR holds tokenizer-compat/.
For every case: the rendered text (tokenize=False) and the ids of
apply_chat_template(tokenize=True), the encoder's own ids.
"""
import hashlib, json, sys
import transformers
from transformers import AutoTokenizer

snap = sys.argv[1]
tok = AutoTokenizer.from_pretrained(snap + "/tokenizer-compat", trust_remote_code=False)

def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}},
                   "required": ["city"]}}}
CALC = {"name": "add", "description": "Add two numbers.", "parameters": {"type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}

cases = [
 {"name": "system_user", "messages": [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "Write a Python function that reverses a string."}], "kwargs": {}},
 {"name": "multi_turn_low", "messages": [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "  4\n", "reasoning_content": "  Add the numbers.  "},
    {"role": "user", "content": "And times 3?"},
    {"role": "assistant", "content": "12"},
    {"role": "user", "content": "Thanks. Show it in code:\n```python\nprint((2 + 2) * 3)\n```\né中\U0001f600"}],
    "kwargs": {"reasoning_effort": "low"}},
 {"name": "tool_call_and_result_xhigh", "tools": [WEATHER, CALC], "messages": [
    {"role": "user", "content": "Weather in Paris for 3 days?"},
    {"role": "assistant", "content": "", "tool_calls": [call("c1", "get_weather", {"city": "Paris", "days": 3, "units": {"t": "c", "list": [1, 2.5, True, None]}, "note": "café", "big": 1e16, "small": 1e-07})]},
    {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 12, \"sky\": \"rain\"}"},
    {"role": "assistant", "content": "It is 12 C and rainy.", "reasoning_content": "Use the tool result."},
    {"role": "user", "content": "Thanks"}], "kwargs": {"reasoning_effort": "xhigh"}},
 {"name": "parallel_calls_out_of_order_results", "tools": [CALC], "messages": [
    {"role": "user", "content": "Add 1+2 and 3+4."},
    {"role": "assistant", "content": "I will add both.", "tool_calls": [call("a", "add", {"a": 1, "b": 2}), call("b", "add", {"a": 3, "b": 4})]},
    {"role": "tool", "tool_call_id": "b", "content": "7"},
    {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "3"}]}], "kwargs": {}},
 {"name": "effort_off_developer_parts", "messages": [
    {"role": "developer", "content": [{"type": "text", "text": "Be terse."}, "  extra"]},
    {"role": "user", "content": [{"type": "text", "text": "Describe"}, {"type": "image"}]},
    {"role": "assistant", "content": "A cat."},
    {"role": "user", "content": "ok"}], "kwargs": {"reasoning_effort": "off"}},
 {"name": "enable_thinking_false", "messages": [
    {"role": "user", "content": "hi"}], "kwargs": {"enable_thinking": False}},
 {"name": "preserve_thinking_false", "messages": [
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "one", "reasoning_content": "old thought"},
    {"role": "user", "content": "second"},
    {"role": "assistant", "content": "two", "reasoning": "new thought"},
    {"role": "user", "content": "third"}], "kwargs": {"preserve_thinking": False}},
 {"name": "no_generation_prompt_tool_text_only", "tools": [WEATHER], "messages": [
    {"role": "user", "content": "x"},
    {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "get_weather", "arguments": {}}}]},
    {"role": "tool", "content": "done"}], "kwargs": {}, "add_generation_prompt": False},
]

out = {"transformers": transformers.__version__, "tokenizer_json_sha256": hashlib.sha256(open(snap + "/tokenizer-compat/tokenizer.json", "rb").read()).hexdigest(),
       "template_sha256": hashlib.sha256(open(snap + "/tokenizer-compat/chat_template.jinja", "rb").read()).hexdigest() if __import__("os").path.exists(snap + "/tokenizer-compat/chat_template.jinja") else None,
       "cases": []}
for c in cases:
    gp = c.get("add_generation_prompt", True)
    tools = c.get("tools")
    text = tok.apply_chat_template(c["messages"], tools=tools, tokenize=False, add_generation_prompt=gp, **c["kwargs"])
    enc = tok.apply_chat_template(c["messages"], tools=tools, tokenize=True, add_generation_prompt=gp, return_dict=True, **c["kwargs"])
    ids = list(enc["input_ids"])
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    out["cases"].append({"name": c["name"], "messages": c["messages"], "tools": tools or [], "options": c["kwargs"],
                         "add_generation_prompt": gp, "text": text, "ids": ids,
                         "ids_from_text": tok.encode(text, add_special_tokens=False)})
# the error cases
errs = []
for name, msgs, kw in [("conflict_true_off", [{"role": "user", "content": "x"}], {"enable_thinking": True, "reasoning_effort": "off"}),
                       ("conflict_false_low", [{"role": "user", "content": "x"}], {"enable_thinking": False, "reasoning_effort": "low"}),
                       ("bad_role", [{"role": "robot", "content": "x"}], {})]:
    try:
        tok.apply_chat_template(msgs, tokenize=False, **kw); errs.append({"name": name, "raised": False})
    except Exception as e:
        errs.append({"name": name, "raised": True, "message": str(e)[:200]})
out["errors"] = errs
json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
