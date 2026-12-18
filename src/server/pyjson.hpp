// Python-json canonicalizer for the chat template's tool encoding (design §5.4.1).
//
// The template carries tool definitions and tool-call arguments as Python `json.dumps` text
// (", " / ": " separators, ensure_ascii=False, repr floats, client key order). What
// mistral-common 2.0.0rc1 does with a request (the oracle: tests/tool_oracle.py, goldens in
// tests/test_serve.cpp test_tool_goldens) and what these helpers reproduce:
//
//   tools          Tool.from_openai(t).model_dump(exclude={"function": {"strict": True}}) then
//                  json.dumps(list): [{"type": "function", "function": {"name": N,
//                  "description": D, "parameters": P}}]. Keys in that model order whatever the
//                  client order; description null/absent -> "", parameters null/absent -> {};
//                  `strict` dropped; P (the client's schema) keeps its own key order.
//   arguments      InstructRequestNormalizer._normalize_json_content + InstructTokenizer
//                  _parse_json_content: None or "" -> "{}"; otherwise json.loads(text) ->
//                  json.dumps(value); text that json.loads rejects stays a string and is
//                  dumped AS a string ("not json" -> "\"not json\"").
//   json.loads     strict JSON plus Python's extras: NaN / Infinity / -Infinity literals and
//                  numbers that overflow a double (-> +-Infinity). Duplicate keys collapse like
//                  a dict (first position, last value). Integers keep every digit (Python int);
//                  more than 4300 digits is a ValueError (CPython's int digit limit) -> string.
//   json.dumps     json::dump_python (escapes: \" \\ \n \r \t \b \f, other C0 as \u00XX,
//                  everything else raw UTF-8; floats as Python repr).
// Tool results are NOT re-serialized (V13+ encodes the tool message content verbatim).
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "server/json.hpp"

namespace nemo {
namespace server {

// json.loads(text) -> json.dumps(value) in Python form. false when Python's json.loads would
// raise (out untouched).
bool py_canonical(std::string_view text, std::string* out);

// The [ARGS] text of a tool call whose arguments the client sent as a JSON string (OpenAI).
std::string py_arguments(std::string_view text);
// ... as a JSON value (Anthropic tool_use.input, or OpenAI clients that send an object).
std::string py_arguments(const json::Value& v);

struct ToolDef {
    std::string name;
    std::string description;      // "" when absent / null
    json::Value parameters;       // {} when absent / null
};
// The [AVAILABLE_TOOLS] payload: "" for an empty list.
std::string py_tools_json(const std::vector<ToolDef>& tools);

}  // namespace server
}  // namespace nemo
