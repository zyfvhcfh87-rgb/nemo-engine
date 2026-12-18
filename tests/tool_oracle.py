#!/usr/bin/env python3
"""Golden prompt renders for tool calling (P2), from mistral-common as the oracle.

Pure string/JSON oracle: no weights, no real tekken.json. A toy v15 tekken (256 byte tokens +
the special-token ranks of tests/orch_synth.hpp + a model_settings_builder with reasoning_effort
low/high/max, default high) is written to a temp dir and loaded by mistral-common's Tekkenizer.
Each case is rendered with special tokens kept; the strings are checked in as
tests/tool_goldens.hpp (used by tests/test_serve.cpp test_tool_goldens) and the C++ ChatTemplate + the server's request
mappers must reproduce them byte for byte.

Pinned oracle: mistral-common 2.0.0rc1 (the version src/core/chat_template.cpp ports;
1.8.5 has no InstructTokenizerV15). Run:
    python3 -m venv /tmp/mc && /tmp/mc/bin/pip install mistral-common==2.0.0rc1
    /tmp/mc/bin/python -I tests/tool_oracle.py > tests/tool_goldens.hpp
"""
import base64
import importlib.metadata
import json
import os
import sys
import tempfile

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Tool
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

SPECIALS = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]",
            6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]",
            10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 14: "[PREFIX]",
            15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]",
            19: "[TOOL_CONTENT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]",
            36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
           r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
           r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def toy_tekken(path):
    vocab = [{"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode(), "token_str": None} for b in range(256)]
    specials = [{"rank": r, "token_str": SPECIALS.get(r, f"<SPECIAL_{r}>"),
                 "is_control": SPECIALS.get(r) not in ("[THINK]", "[/THINK]")} for r in range(1000)]
    doc = {"config": {"pattern": PATTERN, "num_vocab_tokens": 1256, "default_vocab_size": 1256,
                      "default_num_special_tokens": 1000, "version": "v15"},
           "vocab": vocab, "special_tokens": specials,
           "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high",
                                                           "values": ["low", "high", "max"]}}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f)


# ---- the cases (OpenAI-shaped, converted the way vLLM's Mistral path does: from_openai) ------
READ_FILE = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path to read"}},
                   "required": ["path"]}}}
# client key order inside parameters is kept; function keys come out in model order; strict dropped;
# non-ASCII kept (ensure_ascii=False); floats repr'd; nested arrays
GREP = {"function": {"parameters": {"required": ["pattern"], "type": "object",
                                    "properties": {"pattern": {"type": "string"},
                                                   "max": {"type": "number", "default": 1.0, "maximum": 1e+16},
                                                   "flags": {"type": "array", "items": {"enum": ["i", "m"]}}}},
                     "strict": True, "name": "grep", "description": "Grep — fast\nsearch"}, "type": "function"}
NOARGS = {"type": "function", "function": {"name": "now"}}   # no description / parameters -> "" / {}


def C(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


CASES = [
    ("tools_simple", dict(messages=[{"role": "user", "content": "hi"}], tools=[READ_FILE])),
    ("tools_two", dict(messages=[{"role": "user", "content": "hi"}], tools=[GREP, NOARGS])),
    ("tools_system", dict(messages=[{"role": "system", "content": "You are terse."},
                                    {"role": "user", "content": "hi"}], tools=[READ_FILE])),
    ("tool_call", dict(messages=[{"role": "user", "content": "read a.txt"},
                                 {"role": "assistant", "content": None,
                                  "tool_calls": [C("call_1", "read_file", '{"path":"a.txt"}')]},
                                 {"role": "tool", "tool_call_id": "call_1", "content": "hello world"}],
                       tools=[READ_FILE])),
    ("tool_result_text_parts", dict(messages=[{"role": "user", "content": "read"},
                                              {"role": "assistant", "content": "Reading.",
                                               "tool_calls": [C("c1", "read_file", '{"path": "b"}')]},
                                              {"role": "tool", "tool_call_id": "c1",
                                               "content": [{"type": "text", "text": "part1"},
                                                           {"type": "text", "text": "part2"}]}],
                                    tools=[READ_FILE])),
    ("multi_turn", dict(messages=[{"role": "system", "content": "S"},
                                  {"role": "user", "content": "read a"},
                                  {"role": "assistant", "content": None,
                                   "tool_calls": [C("c1", "read_file", '{"path": "a"}')]},
                                  {"role": "tool", "tool_call_id": "c1", "content": "A"},
                                  {"role": "assistant", "content": "It says A."},
                                  {"role": "user", "content": "now b"},
                                  {"role": "assistant", "content": None,
                                   "tool_calls": [C("c2", "read_file", '{"path": "b"}')]},
                                  {"role": "tool", "tool_call_id": "c2", "content": "B"}],
                        tools=[READ_FILE])),
    ("parallel_calls", dict(messages=[{"role": "user", "content": "both"},
                                      {"role": "assistant", "content": None,
                                       "tool_calls": [C("c1", "read_file", '{"path": "a"}'),
                                                      C("c2", "grep", '{"pattern":"x","max":2.50,"flags":["i"],"u":"é\\u00e9"}')]},
                                      {"role": "tool", "tool_call_id": "c2", "content": "G"},
                                      {"role": "tool", "tool_call_id": "c1", "content": "R"}],
                            tools=[READ_FILE, GREP])),
    # arguments that are not JSON stay a string and are dumped as one (MC _parse_json_content)
    ("args_not_json", dict(messages=[{"role": "user", "content": "x"},
                                     {"role": "assistant", "content": None,
                                      "tool_calls": [C("c1", "now", "not json"), C("c2", "now", "")]},
                                     {"role": "tool", "tool_call_id": "c1", "content": "1"},
                                     {"role": "tool", "tool_call_id": "c2", "content": "2"}],
                           tools=[NOARGS])),
    # thinking before a tool call in history + reasoning effort low
    ("think_then_call", dict(messages=[{"role": "user", "content": "q"},
                                       {"role": "assistant", "content": None, "reasoning_content": "plan",
                                        "tool_calls": [C("c1", "now", "{}")]},
                                       {"role": "tool", "tool_call_id": "c1", "content": "12:00"}],
                             tools=[NOARGS], reasoning_effort="low")),
    # tools always sit in the FIRST user message (V13+), never move to the last one
    ("tools_two_users", dict(messages=[{"role": "user", "content": "a"},
                                       {"role": "assistant", "content": "b"},
                                       {"role": "user", "content": "c"}], tools=[NOARGS])),
    # json.loads + json.dumps of arguments: number forms, duplicate keys (last value, first
    # position), big ints exact, NaN/Infinity, escapes; a JSON tool result is NOT re-serialized
    ("args_edge", dict(messages=[{"role": "user", "content": "x"},
                                 {"role": "assistant", "content": "ok",
                                  "tool_calls": [C("c1", "now",
                                                   '{"a":1,"b":[1E2,-0.0,1e-7,0.1,123456789012345678901234,-0],'
                                                   '"a":{"x":null,"y":true},"c":"\\t\\u0001\\u2028\\"/","d":NaN,'
                                                   '"e":-Infinity,"f":1.5e300}')]},
                                 {"role": "tool", "tool_call_id": "c1", "content": '{"r":1,  "s":[ ]}'},
                                 {"role": "user", "content": "y"},
                                 {"role": "system", "content": "mid"},
                                 {"role": "user", "content": "z"}],
                       tools=[NOARGS])),
    # an assistant turn with thinking + text + two calls, then the results and a prefix turn
    ("think_text_calls_prefix", dict(messages=[{"role": "user", "content": "go"},
                                               {"role": "assistant", "content": "Let me check.", "reasoning_content": "t",
                                                "tool_calls": [C("c1", "now", "{}"), C("c2", "now", '{"z": 0}')]},
                                               {"role": "tool", "tool_call_id": "c1", "content": "1"},
                                               {"role": "tool", "tool_call_id": "c2", "content": "2"},
                                               {"role": "assistant", "content": "Done: "}],
                                     tools=[NOARGS], continue_final_message=True)),
]


def openai_to_mc(case):
    """OpenAI request dict -> ChatCompletionRequest (vLLM's MistralTokenizer path)."""
    kw = {"reasoning_effort": case["reasoning_effort"]} if "reasoning_effort" in case else {}
    return ChatCompletionRequest.from_openai(case["messages"], tools=case.get("tools"),
                                             continue_final_message=case.get("continue_final_message", False), **kw)


def cxx_literal(text):
    """A C++ narrow string literal of the UTF-8 bytes (controls as 3-digit octal escapes)."""
    o = ['"']
    for b in text.encode("utf-8"):
        c = chr(b)
        if c == '"':
            o.append('\\"')
        elif c == "\\":
            o.append("\\\\")
        elif c == "\n":
            o.append("\\n")
        elif c == "\t":
            o.append("\\t")
        elif b < 0x20 or b == 0x7F:
            o.append("\\%03o" % b)
        elif b < 0x80:
            o.append(c)
        else:
            o.append("\\%03o" % b)
    o.append('"')
    return "".join(o)


def main():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tekken.json")
        toy_tekken(p)
        mt = MistralTokenizer.from_file(p)
        out = {}
        for name, case in CASES:
            rq = openai_to_mc(case)
            tok = mt.encode_chat_completion(rq)
            text = mt.instruct_tokenizer.tokenizer.decode(tok.tokens, special_token_policy=SpecialTokenPolicy.KEEP)
            out[name] = text
        # the tools list alone (what [AVAILABLE_TOOLS] carries), for the pyjson unit goldens
        tools = [Tool.from_openai(t).model_dump(exclude={"function": {"strict": True}}) for t in (READ_FILE, GREP, NOARGS)]
        out["tools_json_three"] = json.dumps(tools, ensure_ascii=False)
    ver = importlib.metadata.version("mistral-common")
    if "--json" in sys.argv:
        print(json.dumps({"mistral_common": ver, "goldens": out}, ensure_ascii=False, indent=1))
        return
    # C++ header (tests/tool_goldens.hpp): {name, OpenAI request body, render with specials kept}
    print(f"// GENERATED by tests/tool_oracle.py with mistral-common {ver} -- do not edit.")
    print("// Regenerate: <venv>/bin/python -I tests/tool_oracle.py > tests/tool_goldens.hpp")
    print("// Toy v15 tekken (256 byte tokens + the special ranks of tests/orch_synth.hpp), reasoning")
    print("// effort default high. Requests are OpenAI-shaped (converted with ChatCompletionRequest.from_openai).")
    print("#pragma once\n")
    print("struct ToolGolden {\n    const char* name;\n    const char* request;\n    const char* render;\n};\n")
    print(f'static const char kToolOracleVersion[] = "mistral-common {ver}";\n')
    print("static const ToolGolden kToolGoldens[] = {")
    for name, case in CASES:
        body = {"messages": case["messages"]}
        if case.get("tools"):
            body["tools"] = case["tools"]
        if "reasoning_effort" in case:
            body["reasoning_effort"] = case["reasoning_effort"]
        print(f'    {{"{name}",\n     {cxx_literal(json.dumps(body))},\n     {cxx_literal(out[name])}}},')
    print("};\n")
    print("// json.dumps of [READ_FILE, GREP, NOARGS] as Tool.from_openai(t).model_dump(exclude strict)")
    print(f'static const char kToolsJsonThree[] =\n    {cxx_literal(out["tools_json_three"])};')


if __name__ == "__main__":
    main()
