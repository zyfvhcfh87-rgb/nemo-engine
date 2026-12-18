// OpenAI-compatible request parsing and response shapes (design §5.1). Pure mapping, no
// engine access: request JSON -> a validated plan (chat::Message list, sampling, stops,
// reasoning effort, json_schema) and generated text + usage -> response JSON / SSE chunks.
//
//   POST /v1/chat/completions   messages (system/developer/user/assistant; text parts), temperature,
//                               top_p, min_p (extension), seed, max_tokens | max_completion_tokens,
//                               stop (string | <= 8 strings), reasoning_effort (none/minimal/low -> low,
//                               medium/high -> high, xhigh/max -> max; also reasoning.effort),
//                               stream + stream_options.include_usage, response_format
//                               (json_schema -> template json_schema, json_object -> {"type": "object"};
//                               prompt-level only, NOT enforced), n (> 1 -> 400),
//                               return_token_ids (extension, vLLM-style: prompt_token_ids + token_ids).
//                               P1: non-empty tools / functions, assistant tool_calls and tool messages
//                               -> 400 tools_not_supported; image / audio / file parts -> 400
//                               unsupported_content. Empty assistant messages are dropped; a trailing
//                               assistant message is a prefix (continue_final_message).
//   POST /v1/completions        prompt (string | [string] | [ids] | [[ids]]: one prompt), same sampling /
//                               stop / stream fields; echo, suffix, best_of > 1, n > 1 -> 400.
// Accepted and ignored (listed in the x-nemo-ignored header): top_k, frequency_penalty,
// presence_penalty, repetition_penalty, logit_bias, logprobs, top_logprobs, user, metadata, store,
// cache_control, service_tier, context_management, parallel_tool_calls, tool_choice (no tools); with
// gen.sampling_policy = force also the client's sampling fields, with reasoning.policy = force the
// client's reasoning_effort. Other unknown fields are ignored silently.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "core/chat_template.hpp"
#include "core/sampler.hpp"
#include "server/json.hpp"

namespace nemo {
namespace server {

struct ApiError {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string code;      // "" -> null
    std::string message;
    std::string param;     // "" -> null
};
ApiError api_error(int status, std::string message, std::string code = "", std::string param = "",
                   std::string type = "");
// {"error":{"message","type","param","code"}}
json::Value openai_error(const ApiError& e);

// Live generation defaults (config gen.* / reasoning.*).
struct GenDefaults {
    double temperature = 1.0, top_p = 1.0, min_p = 0.005;
    bool seed_set = false;          // gen.seed null -> random per request
    uint64_t seed = 0;
    int64_t max_tokens = 4096;      // gen.max_tokens_default
    std::vector<std::string> stop;  // gen.stop
    bool force_sampling = false;    // gen.sampling_policy = force
    std::string effort = "high";    // reasoning.default
    bool force_effort = false;      // reasoning.policy = force
};

// none/minimal/low -> low, medium/high -> high, xhigh/max -> max; "" if unknown.
std::string map_reasoning_effort(const std::string& v);

struct SamplingPlan {
    SamplerParams sp;
    bool seed_set = false;
    uint64_t seed = 0;
    int64_t max_tokens = 0;         // requested (or the default); clamped to the context later
    std::vector<std::string> stop;
};

struct ChatPlan {
    std::string model;              // as requested ("" if absent)
    bool stream = false, include_usage = false, return_ids = false;
    std::vector<chat::Message> messages;
    std::string effort;             // low | high | max
    std::string json_schema;        // Python json.dumps form, "" if none
    SamplingPlan s;
    std::vector<std::string> ignored;
};
bool parse_chat_request(const json::Value& body, const GenDefaults& d, ChatPlan* out, ApiError* err);

struct CompletionPlan {
    std::string model;
    bool stream = false, include_usage = false, return_ids = false;
    bool has_ids = false;           // prompt given as token ids
    std::vector<int32_t> prompt_ids;
    std::string prompt;
    SamplingPlan s;
    std::vector<std::string> ignored;
};
bool parse_completion_request(const json::Value& body, const GenDefaults& d, CompletionPlan* out, ApiError* err);

struct Usage {
    int64_t prompt = 0, completion = 0, cached = 0, reasoning = 0;
};
json::Value chat_usage_json(const Usage& u);
json::Value completion_usage_json(const Usage& u);

// Non-streaming chat completion. reasoning: added as message.reasoning_content when non-empty.
json::Value chat_completion_json(const std::string& id, int64_t created, const std::string& model, const std::string& content,
                                 const std::string& reasoning, const std::string& finish, const Usage& u);
// One streaming chunk: choices[0] = {index, delta, finish_reason (null when finish == "")}.
json::Value chat_chunk_json(const std::string& id, int64_t created, const std::string& model, json::Value delta,
                            const std::string& finish);
// The final usage chunk (stream_options.include_usage): choices [] + usage.
json::Value chat_usage_chunk_json(const std::string& id, int64_t created, const std::string& model, const Usage& u);
json::Value text_completion_json(const std::string& id, int64_t created, const std::string& model, const std::string& text,
                                 const std::string& finish, const Usage& u);
json::Value text_chunk_json(const std::string& id, int64_t created, const std::string& model, const std::string& text,
                            const std::string& finish);
json::Value text_usage_chunk_json(const std::string& id, int64_t created, const std::string& model, const Usage& u);

// GET /v1/models: the OpenAI list + Anthropic superset fields (design §5.1).
json::Value models_json(const std::vector<std::string>& ids, int64_t ctx, int64_t created, const std::string& display_name);

// Random [A-Za-z0-9] string (ids: chatcmpl-…, cmpl-…, req_…).
std::string random_alnum(size_t n);

}  // namespace server
}  // namespace nemo
