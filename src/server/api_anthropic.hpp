// Anthropic-compatible request parsing, response shapes and SSE framing (design §5.2). Pure
// mapping, no engine access; the same Job / Session as the OpenAI API (JobSpec.api = Messages).
//
//   POST /v1/messages (?beta=true and the anthropic-version / anthropic-beta headers ignored)
//     max_tokens      required (400 if missing); clamped to the context later
//     system          string or text blocks -> one system message (blocks joined "\n\n")
//     messages[]      user / assistant, plus system entries kept in place; content string or
//                     blocks: text; thinking -> think chunk (redacted_thinking dropped);
//                     tool_use -> ToolCall (input in json.dumps form); tool_result -> a tool
//                     message (text parts as text chunks: the template joins them with "", as
//                     mistral-common does; is_error prefixes "Error: "), tool results first,
//                     then the message's text as a user message; image / document -> 400
//                     unsupported_content; server-tool blocks (server_tool_use, *_tool_result,
//                     mcp_tool_use) dropped. Empty assistant messages dropped; a trailing
//                     assistant message is a prefix. A tool_result must follow an assistant
//                     tool_use message (or another tool result): 400 otherwise.
//     temperature, top_p, stop_sequences   as OpenAI (temperature 0..2 accepted)
//     thinking / output_config.effort      effort: low -> low, medium / high -> high,
//                     xhigh / max -> max; else thinking.budget_tokens < 4096 -> low, < 32000 ->
//                     high, else max; adaptive (no effort) -> reasoning.default; thinking absent
//                     or disabled -> low. Thinking blocks are returned only for thinking
//                     enabled / adaptive (reasoning.expose = hidden: never); the tokens always
//                     count as output.
//     output_config.format  {type: json_schema, schema} -> template json_schema (prompt-level only)
//     tools           custom tools {name, description, input_schema} -> Mistral function tools;
//                     tools with another `type` (web_search_*, bash_*, ...: server / Anthropic-
//                     defined) are dropped (listed in x-nemo-ignored as tools:<type>)
//     tool_choice     auto honoured, none drops the tools, any / tool -> 400
//                     tool_choice_not_supported (no constrained decoding)
//     stream          SSE (MessagesSse)
//   Accepted and ignored (x-nemo-ignored): top_k, metadata, cache_control (top level, blocks,
//   tools, system), context_management, service_tier, container, mcp_servers, inference_geo,
//   tool_choice.disable_parallel_tool_use; with policy force the client's sampling / effort.
//   POST /v1/messages/count_tokens: the same mapping without max_tokens / sampling.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "server/api_openai.hpp"
#include "server/textstream.hpp"

namespace nemo {
namespace server {

struct MessagesPlan {
    std::string model;                // as requested ("" if absent)
    bool stream = false;
    std::vector<chat::Message> messages;
    std::string effort;               // low | high | max
    bool thinking = false;            // return thinking blocks (thinking enabled / adaptive)
    std::string json_schema;          // output_config.format json_schema (Python json.dumps form)
    std::string tools_json;           // [AVAILABLE_TOOLS] payload, "" if none
    int n_tools = 0;
    SamplingPlan s;
    std::vector<std::string> ignored;
};
// count_tokens: max_tokens is not required and sampling fields are not read.
bool parse_messages_request(const json::Value& body, const GenDefaults& d, bool count_tokens, MessagesPlan* out,
                            ApiError* err);

// 400 invalid_request_error, 401 authentication_error, 403 permission_error, 404 not_found_error,
// 413 request_too_large, 429 rate_limit_error, 529 overloaded_error, other 5xx api_error.
std::string anthropic_error_type(int status);
// {"type":"error","error":{"type","message"},"request_id"}
json::Value anthropic_error(const ApiError& e, const std::string& request_id);
// The context-overflow wording Claude Code matches to compact.
std::string prompt_too_long_message(int64_t prompt_tokens, int64_t max_tokens);

// end_turn | max_tokens | stop_sequence | tool_use from the job's finish (+ the matched stop).
std::string anthropic_stop_reason(const std::string& finish, const std::string& stop_sequence);
// {input_tokens: P - R, cache_creation_input_tokens: 0, cache_read_input_tokens: R, output_tokens: C}
json::Value anthropic_usage_json(const Usage& u);
std::string thinking_signature(const std::string& msg_id);   // nemo:1:<msg id>

// Non-streaming response. Whitespace-only text blocks are left out; thinking blocks only when
// `thinking`. A tool call whose arguments are not a JSON object -> false with *err = 500
// api_error (the client retries; design §5.4.5).
bool messages_response_json(const std::string& id, const std::string& model, const std::vector<OutputStream::Block>& blocks,
                            bool thinking, const std::string& finish, const std::string& stop_sequence, const Usage& u,
                            json::Value* out, ApiError* err);

// Streaming: message_start, ping, content_block_start / _delta (thinking_delta, signature_delta,
// text_delta, input_json_delta) / _stop for thinking, text and tool_use blocks in output order,
// message_delta (stop_reason, stop_sequence, usage), message_stop; errors as event: error.
// Tool arguments stream raw (not validated). Each frame is "event: <type>\ndata: <json>\n\n".
class MessagesSse {
public:
    MessagesSse(std::string id, std::string model, bool thinking);
    // message_start (usage: input_tokens = the prompt; the cached split is only known after the
    // prefill and comes in message_delta) + the first ping.
    std::string start(int64_t prompt_tokens);
    static std::string ping();
    std::string delta(const OutputStream::Delta& d);
    // Closes the open block; message_delta (usage incl. the input / cache split) + message_stop.
    std::string finish(const std::string& stop_reason, const std::string& stop_sequence, const Usage& u);
    static std::string error(const ApiError& e, const std::string& request_id);
    const std::vector<std::string>& tool_ids() const { return tool_ids_; }
    int blocks() const { return index_ + 1; }

private:
    enum class Open { None, Thinking, Text, Tool };
    std::string open_block(Open kind, json::Value block);
    std::string close_block();
    std::string id_, model_;
    bool thinking_;
    int index_ = -1;
    Open open_ = Open::None;
    std::string pending_ws_;          // whitespace-only text not yet shown (dropped before a non-text block)
    std::vector<std::string> tool_ids_;
};

}  // namespace server
}  // namespace nemo
