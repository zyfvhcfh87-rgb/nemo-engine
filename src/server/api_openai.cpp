#include "server/api_openai.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <ctime>
#include <random>

#include "server/pyjson.hpp"
#include "server/sse.hpp"

namespace nemo {
namespace server {

using json::Value;

ApiError api_error(int status, std::string message, std::string code, std::string param, std::string type) {
    ApiError e;
    e.status = status;
    e.message = std::move(message);
    e.code = std::move(code);
    e.param = std::move(param);
    if (!type.empty()) e.type = std::move(type);
    else if (status == 401) e.type = "authentication_error";
    else if (status == 404) e.type = "invalid_request_error";
    else if (status == 429) e.type = "rate_limit_error";
    else if (status >= 500) e.type = "server_error";
    return e;
}

Value openai_error(const ApiError& e) {
    Value er = Value::object();
    er.set("message", e.message);
    er.set("type", e.type);
    er.set("param", e.param.empty() ? Value() : Value(e.param));
    er.set("code", e.code.empty() ? Value() : Value(e.code));
    Value o = Value::object();
    o.set("error", std::move(er));
    return o;
}

std::string map_reasoning_effort(const std::string& v) {
    if (v == "none" || v == "minimal" || v == "low") return "low";
    if (v == "medium" || v == "high") return "high";
    if (v == "xhigh" || v == "max") return "max";
    return "";
}

std::string random_alnum(size_t n) {
    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    thread_local std::mt19937_64 rng{std::random_device{}() ^ (uint64_t(reinterpret_cast<uintptr_t>(&n)) << 1)};
    std::string s(n, 'x');
    for (char& c : s) c = A[rng() % 62];
    return s;
}

namespace {

const char* const kIgnored[] = {"top_k", "frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias",
                                "logprobs", "top_logprobs", "user", "metadata", "store", "cache_control", "service_tier",
                                "context_management", "parallel_tool_calls"};

bool fail(ApiError* err, std::string msg, std::string param = "", std::string code = "", int status = 400) {
    if (err) *err = api_error(status, std::move(msg), std::move(code), std::move(param));
    return false;
}

const Value* present(const Value& body, const char* key) {
    const Value* v = body.find(key);
    return v && !v->is_null() ? v : nullptr;
}

// content: string | [parts] (| null when allow_null). Text parts appended to *texts.
bool content_texts(const Value* c, const std::string& where, bool allow_null, std::vector<std::string>* texts, ApiError* err) {
    if (!c || c->is_null()) {
        if (allow_null) return true;
        return fail(err, where + ".content is required", where + ".content");
    }
    if (c->is_string()) {
        texts->push_back(c->as_string());
        return true;
    }
    if (!c->is_array()) return fail(err, where + ".content must be a string or an array of content parts", where + ".content");
    for (size_t i = 0; i < c->items().size(); ++i) {
        const Value& p = c->items()[i];
        const std::string pw = where + ".content[" + std::to_string(i) + "]";
        if (!p.is_object()) return fail(err, pw + " must be an object", pw);
        const Value* t = p.find("type");
        const std::string type = t && t->is_string() ? t->as_string() : "";
        if (type == "text" || type == "input_text" || type == "output_text") {
            const Value* tx = p.find("text");
            if (!tx || !tx->is_string()) return fail(err, pw + ".text must be a string", pw + ".text");
            texts->push_back(tx->as_string());
        } else if (type == "image_url" || type == "input_image" || type == "image" || type == "input_audio" || type == "audio" ||
                   type == "file" || type == "input_file") {
            return fail(err, "content part type '" + type + "' is not supported by nemo serve (text only; images: nemo chat --image)",
                        pw + ".type", "unsupported_content");
        } else {
            return fail(err, "unknown content part type '" + type + "'", pw + ".type");
        }
    }
    return true;
}

bool number_in(const Value& body, const char* key, double lo, double hi, bool lo_incl, bool hi_incl, double* out, bool* seen,
               ApiError* err) {
    const Value* v = present(body, key);
    if (!v) return true;
    if (!v->is_number()) return fail(err, std::string(key) + " must be a number", key);
    const double x = v->as_number();
    if ((lo_incl ? x < lo : x <= lo) || (hi_incl ? x > hi : x >= hi))
        return fail(err, std::string(key) + " is out of range", key);
    *out = x;
    if (seen) *seen = true;
    return true;
}

// Sampling, max_tokens, stop, seed, n (shared by both endpoints).
bool parse_sampling(const Value& body, const GenDefaults& d, SamplingPlan* s, std::vector<std::string>* ignored, ApiError* err) {
    double t = d.temperature, tp = d.top_p, mp = d.min_p;
    bool seen_t = false, seen_tp = false, seen_mp = false;
    if (!number_in(body, "temperature", 0.0, 2.0, true, true, &t, &seen_t, err)) return false;
    if (!number_in(body, "top_p", 0.0, 1.0, false, true, &tp, &seen_tp, err)) return false;
    if (!number_in(body, "min_p", 0.0, 1.0, true, false, &mp, &seen_mp, err)) return false;
    bool seed_set = d.seed_set;
    uint64_t seed = d.seed;
    bool seen_seed = false;
    if (const Value* v = present(body, "seed")) {
        if (!v->is_integral()) return fail(err, "seed must be an integer", "seed");
        seed = uint64_t(v->as_int());
        seen_seed = true;
    }
    if (d.force_sampling) {
        if (seen_t) ignored->push_back("temperature");
        if (seen_tp) ignored->push_back("top_p");
        if (seen_mp) ignored->push_back("min_p");
        if (seen_seed) ignored->push_back("seed");
        t = d.temperature;
        tp = d.top_p;
        mp = d.min_p;
    } else if (seen_seed) {
        seed_set = true;
    }
    if (d.force_sampling) seed = d.seed;
    s->sp = SamplerParams{float(t), float(tp), float(mp)};
    s->seed_set = seed_set;
    s->seed = seed;
    s->max_tokens = d.max_tokens;
    const Value* mt = present(body, "max_completion_tokens");
    const char* mt_name = "max_completion_tokens";
    if (!mt) {
        mt = present(body, "max_tokens");
        mt_name = "max_tokens";
    }
    if (mt) {
        if (!mt->is_integral() || mt->as_int() < 1) return fail(err, std::string(mt_name) + " must be an integer >= 1", mt_name);
        s->max_tokens = mt->as_int();
    }
    s->stop = d.stop;
    if (const Value* st = present(body, "stop")) {
        s->stop.clear();
        if (st->is_string()) {
            s->stop.push_back(st->as_string());
        } else if (st->is_array()) {
            if (st->items().size() > 8) return fail(err, "stop accepts at most 8 strings", "stop");
            for (const Value& x : st->items()) {
                if (!x.is_string()) return fail(err, "stop must be a string or an array of strings", "stop");
                s->stop.push_back(x.as_string());
            }
        } else {
            return fail(err, "stop must be a string or an array of strings", "stop");
        }
    }
    if (const Value* n = present(body, "n")) {
        if (!n->is_integral() || n->as_int() < 1) return fail(err, "n must be an integer >= 1", "n");
        if (n->as_int() > 1) return fail(err, "n > 1 is not supported (one completion per request)", "n", "n_not_supported");
    }
    for (const char* k : kIgnored)
        if (present(body, k)) ignored->push_back(k);
    return true;
}

bool parse_stream(const Value& body, bool* stream, bool* include_usage, ApiError* err) {
    if (const Value* v = present(body, "stream")) {
        if (!v->is_bool()) return fail(err, "stream must be a boolean", "stream");
        *stream = v->as_bool();
    }
    if (const Value* so = present(body, "stream_options")) {
        if (!so->is_object()) return fail(err, "stream_options must be an object", "stream_options");
        if (const Value* iu = present(*so, "include_usage")) {
            if (!iu->is_bool()) return fail(err, "stream_options.include_usage must be a boolean", "stream_options.include_usage");
            *include_usage = iu->as_bool();
        }
    }
    return true;
}

bool parse_model(const Value& body, std::string* model, ApiError* err) {
    if (const Value* m = present(body, "model")) {
        if (!m->is_string()) return fail(err, "model must be a string", "model");
        *model = m->as_string();
    }
    return true;
}

bool parse_return_ids(const Value& body, bool* out, ApiError* err) {
    if (const Value* v = present(body, "return_token_ids")) {
        if (!v->is_bool()) return fail(err, "return_token_ids must be a boolean", "return_token_ids");
        *out = v->as_bool();
    }
    return true;
}

// tools: [{type: function, function: {name, description, parameters, strict}}] -> ToolDefs.
bool parse_openai_tools(const Value& body, std::vector<ToolDef>* tools, bool* strict, ApiError* err) {
    const Value* t = present(body, "tools");
    if (!t) return true;
    if (!t->is_array()) return fail(err, "tools must be an array", "tools");
    for (size_t i = 0; i < t->items().size(); ++i) {
        const Value& x = t->items()[i];
        const std::string w = "tools[" + std::to_string(i) + "]";
        if (!x.is_object()) return fail(err, w + " must be an object", w);
        const Value* ty = present(x, "type");
        if (ty && (!ty->is_string() || ty->as_string() != "function"))
            return fail(err, w + ".type: only function tools are supported", w + ".type", "unsupported_tool_type");
        const Value* fn = present(x, "function");
        if (!fn || !fn->is_object()) return fail(err, w + ".function must be an object", w + ".function");
        const Value* nm = present(*fn, "name");
        if (!nm || !nm->is_string() || nm->as_string().empty())
            return fail(err, w + ".function.name must be a non-empty string", w + ".function.name");
        ToolDef def;
        def.name = nm->as_string();
        if (const Value* ds = present(*fn, "description")) {
            if (!ds->is_string()) return fail(err, w + ".function.description must be a string", w + ".function.description");
            def.description = ds->as_string();
        }
        def.parameters = Value::object();
        if (const Value* pa = present(*fn, "parameters")) {
            if (!pa->is_object()) return fail(err, w + ".function.parameters must be a JSON schema object", w + ".function.parameters");
            def.parameters = *pa;
        }
        if (const Value* st = present(*fn, "strict"))
            if (st->is_bool() && st->as_bool()) *strict = true;
        tools->push_back(std::move(def));
    }
    return true;
}

}  // namespace

bool parse_chat_request(const Value& body, const GenDefaults& d, ChatPlan* out, ApiError* err) {
    if (!body.is_object()) return fail(err, "request body must be a JSON object");
    ChatPlan p;
    if (!parse_model(body, &p.model, err)) return false;
    // legacy function calling: refuse rather than silently ignore (use tools)
    if (const Value* f = present(body, "functions")) {
        if (!f->is_array()) return fail(err, "functions must be an array", "functions");
        if (!f->items().empty())
            return fail(err, "legacy functions are not supported; use tools", "functions", "tools_not_supported");
    }
    std::vector<ToolDef> tools;
    bool strict = false;
    if (!parse_openai_tools(body, &tools, &strict, err)) return false;
    if (const Value* tc = present(body, "tool_choice")) {
        if (tools.empty()) {
            p.ignored.push_back("tool_choice");   // nothing to choose from
        } else if (tc->is_string() && tc->as_string() == "auto") {
        } else if (tc->is_string() && tc->as_string() == "none") {
            tools.clear();   // no tools in the prompt, no tool-call parsing
        } else if ((tc->is_string() && tc->as_string() == "required") || tc->is_object()) {
            return fail(err, "tool_choice other than auto / none is not supported (no constrained decoding)", "tool_choice",
                        "tool_choice_not_supported");
        } else {
            return fail(err, "tool_choice must be auto, none, required or a named function", "tool_choice");
        }
    }
    if (strict && !tools.empty()) p.ignored.push_back("strict");
    p.n_tools = int(tools.size());
    p.tools_json = py_tools_json(tools);
    const Value* msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->items().empty())
        return fail(err, "messages must be a non-empty array", "messages");
    for (size_t i = 0; i < msgs->items().size(); ++i) {
        const Value& m = msgs->items()[i];
        const std::string w = "messages[" + std::to_string(i) + "]";
        if (!m.is_object()) return fail(err, w + " must be an object", w);
        const Value* r = m.find("role");
        if (!r || !r->is_string()) return fail(err, w + ".role must be a string", w + ".role");
        const std::string role = r->as_string();
        std::vector<std::string> texts;
        chat::Message cm;
        if (role == "system" || role == "developer") {
            if (!content_texts(m.find("content"), w, false, &texts, err)) return false;
            cm.role = chat::Role::System;
            for (std::string& t : texts) cm.content.push_back(chat::Chunk::text_(std::move(t)));
            if (cm.content.empty()) cm.content.push_back(chat::Chunk::text_(""));
        } else if (role == "user") {
            if (!content_texts(m.find("content"), w, false, &texts, err)) return false;
            cm.role = chat::Role::User;
            for (std::string& t : texts) cm.content.push_back(chat::Chunk::text_(std::move(t)));
            if (cm.content.empty()) cm.content.push_back(chat::Chunk::text_(""));
        } else if (role == "assistant") {
            if (const Value* tc = present(m, "tool_calls")) {
                if (!tc->is_array()) return fail(err, w + ".tool_calls must be an array", w + ".tool_calls");
                for (size_t j = 0; j < tc->items().size(); ++j) {
                    const Value& c = tc->items()[j];
                    const std::string cw = w + ".tool_calls[" + std::to_string(j) + "]";
                    if (!c.is_object()) return fail(err, cw + " must be an object", cw);
                    const Value* ty = present(c, "type");
                    if (ty && (!ty->is_string() || ty->as_string() != "function"))
                        return fail(err, cw + ".type: only function tool calls are supported", cw + ".type", "unsupported_tool_type");
                    const Value* id = present(c, "id");
                    if (!id || !id->is_string() || id->as_string().empty())
                        return fail(err, cw + ".id must be a non-empty string", cw + ".id");
                    const Value* fn = present(c, "function");
                    if (!fn || !fn->is_object()) return fail(err, cw + ".function must be an object", cw + ".function");
                    const Value* nm = present(*fn, "name");
                    if (!nm || !nm->is_string()) return fail(err, cw + ".function.name must be a string", cw + ".function.name");
                    const Value* args = fn->find("arguments");
                    if (args && !(args->is_null() || args->is_string() || args->is_object()))
                        return fail(err, cw + ".function.arguments must be a JSON string", cw + ".function.arguments");
                    chat::ToolCall call;
                    call.id = id->as_string();
                    call.name = nm->as_string();
                    call.arguments_json = args ? py_arguments(*args) : std::string("{}");
                    cm.tool_calls.push_back(std::move(call));
                }
            }
            if (present(m, "function_call"))
                return fail(err, "legacy function_call is not supported; use tool_calls", w + ".function_call", "tools_not_supported");
            cm.role = chat::Role::Assistant;
            std::string reasoning;
            for (const char* k : {"reasoning_content", "reasoning"}) {
                if (const Value* rv = present(m, k)) {
                    if (!rv->is_string()) return fail(err, w + "." + k + " must be a string", w + "." + k);
                    if (reasoning.empty()) reasoning = rv->as_string();
                }
            }
            if (!reasoning.empty()) cm.content.push_back(chat::Chunk::think(reasoning, true));
            if (!content_texts(m.find("content"), w, true, &texts, err)) return false;
            for (std::string& t : texts)
                if (!t.empty()) cm.content.push_back(chat::Chunk::text_(std::move(t)));
            if (cm.content.empty() && cm.tool_calls.empty()) continue;   // empty assistant message: dropped (the template rejects it)
        } else if (role == "tool") {
            const Value* id = present(m, "tool_call_id");
            if (!id || !id->is_string() || id->as_string().empty())
                return fail(err, w + ".tool_call_id must be a non-empty string", w + ".tool_call_id");
            // mistral-common's order rule: a tool result answers the assistant's tool calls
            const bool after_call = !p.messages.empty() && (p.messages.back().role == chat::Role::Tool ||
                                                            (p.messages.back().role == chat::Role::Assistant &&
                                                             !p.messages.back().tool_calls.empty()));
            if (!after_call)
                return fail(err, w + ": tool messages must follow an assistant message with tool_calls (or another tool message)",
                            w + ".role", "invalid_tool_message");
            if (!content_texts(m.find("content"), w, true, &texts, err)) return false;
            cm.role = chat::Role::Tool;
            cm.tool_call_id = id->as_string();
            for (std::string& t : texts) cm.content.push_back(chat::Chunk::text_(std::move(t)));
            if (cm.content.empty()) cm.content.push_back(chat::Chunk::text_(""));
        } else if (role == "function") {
            return fail(err, "legacy function messages are not supported; use role tool", w + ".role", "tools_not_supported");
        } else {
            return fail(err, "unknown role '" + role + "'", w + ".role");
        }
        p.messages.push_back(std::move(cm));
    }
    if (p.messages.empty()) return fail(err, "messages must contain at least one non-empty message", "messages");
    if (p.messages.back().role == chat::Role::Assistant) p.messages.back().prefix = true;
    // reasoning effort
    p.effort = d.effort;
    std::string req_effort;
    const char* effort_param = "reasoning_effort";
    if (const Value* re = present(body, "reasoning_effort")) {
        if (!re->is_string()) return fail(err, "reasoning_effort must be a string", "reasoning_effort");
        req_effort = re->as_string();
    } else if (const Value* ro = present(body, "reasoning")) {
        effort_param = "reasoning";
        if (ro->is_object()) {
            if (const Value* ef = present(*ro, "effort")) {
                if (!ef->is_string()) return fail(err, "reasoning.effort must be a string", "reasoning.effort");
                req_effort = ef->as_string();
                effort_param = "reasoning.effort";
            }
        }
    }
    if (!req_effort.empty()) {
        if (d.force_effort) {
            p.ignored.push_back(effort_param);
        } else {
            const std::string e = map_reasoning_effort(req_effort);
            if (e.empty())
                return fail(err, "reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max", effort_param);
            p.effort = e;
        }
    }
    // response_format (prompt-level only)
    if (const Value* rf = present(body, "response_format")) {
        if (!rf->is_object()) return fail(err, "response_format must be an object", "response_format");
        const Value* t = rf->find("type");
        const std::string type = t && t->is_string() ? t->as_string() : "";
        if (type == "json_object") {
            Value sch = Value::object();
            sch.set("type", "object");
            p.json_schema = json::dump_python(sch);
        } else if (type == "json_schema") {
            const Value* js = rf->find("json_schema");
            const Value* sch = js && js->is_object() ? js->find("schema") : nullptr;
            if (!sch || !(sch->is_object() || sch->is_bool()))
                return fail(err, "response_format.json_schema.schema must be an object", "response_format.json_schema.schema");
            p.json_schema = json::dump_python(*sch);
        } else if (type != "text") {
            return fail(err, "response_format.type must be text, json_object or json_schema", "response_format.type");
        }
    }
    if (!parse_stream(body, &p.stream, &p.include_usage, err)) return false;
    if (!parse_return_ids(body, &p.return_ids, err)) return false;
    if (!parse_sampling(body, d, &p.s, &p.ignored, err)) return false;
    *out = std::move(p);
    return true;
}

bool parse_completion_request(const Value& body, const GenDefaults& d, CompletionPlan* out, ApiError* err) {
    if (!body.is_object()) return fail(err, "request body must be a JSON object");
    CompletionPlan p;
    if (!parse_model(body, &p.model, err)) return false;
    const Value* pr = body.find("prompt");
    if (!pr || pr->is_null()) return fail(err, "prompt is required", "prompt");
    auto ids_of = [&](const Value& arr) -> bool {
        for (const Value& x : arr.items()) {
            if (!x.is_integral() || x.as_int() < 0 || x.as_int() > INT32_MAX) return fail(err, "prompt token ids must be non-negative integers", "prompt");
            p.prompt_ids.push_back(int32_t(x.as_int()));
        }
        p.has_ids = true;
        return true;
    };
    if (pr->is_string()) {
        p.prompt = pr->as_string();
    } else if (pr->is_array()) {
        const auto& a = pr->items();
        if (a.empty()) return fail(err, "prompt must not be empty", "prompt");
        if (a[0].is_string()) {
            if (a.size() > 1) return fail(err, "multiple prompts per request are not supported", "prompt", "n_not_supported");
            p.prompt = a[0].as_string();
        } else if (a[0].is_array()) {
            if (a.size() > 1) return fail(err, "multiple prompts per request are not supported", "prompt", "n_not_supported");
            if (a[0].items().empty()) return fail(err, "prompt must not be empty", "prompt");
            if (!ids_of(a[0])) return false;
        } else {
            if (!ids_of(*pr)) return false;
        }
    } else {
        return fail(err, "prompt must be a string, an array of one string, or token ids", "prompt");
    }
    if (const Value* e = present(body, "echo")) {
        if (!e->is_bool()) return fail(err, "echo must be a boolean", "echo");
        if (e->as_bool()) return fail(err, "echo is not supported", "echo");
    }
    if (const Value* s = present(body, "suffix")) {
        if (!s->is_string()) return fail(err, "suffix must be a string", "suffix");
        if (!s->as_string().empty()) return fail(err, "suffix (fill-in-the-middle) is not supported", "suffix");
    }
    if (const Value* b = present(body, "best_of")) {
        if (!b->is_integral() || b->as_int() < 1) return fail(err, "best_of must be an integer >= 1", "best_of");
        if (b->as_int() > 1) return fail(err, "best_of > 1 is not supported", "best_of");
    }
    if (!parse_stream(body, &p.stream, &p.include_usage, err)) return false;
    if (!parse_return_ids(body, &p.return_ids, err)) return false;
    if (!parse_sampling(body, d, &p.s, &p.ignored, err)) return false;
    *out = std::move(p);
    return true;
}

// ---- responses ---------------------------------------------------------------------
Value chat_usage_json(const Usage& u) {
    Value o = Value::object();
    o.set("prompt_tokens", u.prompt);
    o.set("completion_tokens", u.completion);
    o.set("total_tokens", u.prompt + u.completion);
    Value pd = Value::object();
    pd.set("cached_tokens", u.cached);
    o.set("prompt_tokens_details", std::move(pd));
    Value cd = Value::object();
    cd.set("reasoning_tokens", u.reasoning);
    o.set("completion_tokens_details", std::move(cd));
    return o;
}

Value completion_usage_json(const Usage& u) {
    Value o = Value::object();
    o.set("prompt_tokens", u.prompt);
    o.set("completion_tokens", u.completion);
    o.set("total_tokens", u.prompt + u.completion);
    Value pd = Value::object();
    pd.set("cached_tokens", u.cached);
    o.set("prompt_tokens_details", std::move(pd));
    return o;
}

static Value envelope(const std::string& id, const char* object, int64_t created, const std::string& model) {
    Value o = Value::object();
    o.set("id", id);
    o.set("object", object);
    o.set("created", created);
    o.set("model", model);
    return o;
}

std::string new_tool_id(const char* prefix, size_t n, std::vector<std::string>* used) {
    for (;;) {
        std::string id = std::string(prefix) + random_alnum(n);
        if (std::find(used->begin(), used->end(), id) == used->end()) {
            used->push_back(id);
            return id;
        }
    }
}

std::vector<ToolCallOut> openai_tool_calls(const std::vector<OutputStream::Block>& blocks) {
    std::vector<ToolCallOut> out;
    std::vector<std::string> used;
    for (const OutputStream::Block& b : blocks)
        if (b.kind == OutputStream::Block::Kind::Tool) out.push_back({new_tool_id("call_", 9, &used), b.name, b.args});
    return out;
}

static Value tool_call_json(const ToolCallOut& c) {
    Value fn = Value::object();
    fn.set("name", c.name);
    fn.set("arguments", c.arguments);
    Value o = Value::object();
    o.set("id", c.id);
    o.set("type", "function");
    o.set("function", std::move(fn));
    return o;
}

Value chat_completion_json(const std::string& id, int64_t created, const std::string& model, const std::string& content,
                           const std::string& reasoning, const std::string& finish, const Usage& u,
                           const std::vector<ToolCallOut>& calls) {
    Value o = envelope(id, "chat.completion", created, model);
    Value msg = Value::object();
    msg.set("role", "assistant");
    msg.set("content", calls.empty() || !content.empty() ? Value(content) : Value());
    if (!reasoning.empty()) msg.set("reasoning_content", reasoning);
    if (!calls.empty()) {
        Value tc = Value::array();
        for (const ToolCallOut& c : calls) tc.push(tool_call_json(c));
        msg.set("tool_calls", std::move(tc));
    }
    Value ch = Value::object();
    ch.set("index", 0);
    ch.set("message", std::move(msg));
    ch.set("logprobs", Value());
    ch.set("finish_reason", finish);
    Value choices = Value::array();
    choices.push(std::move(ch));
    o.set("choices", std::move(choices));
    o.set("usage", chat_usage_json(u));
    return o;
}

Value chat_chunk_json(const std::string& id, int64_t created, const std::string& model, Value delta, const std::string& finish) {
    Value o = envelope(id, "chat.completion.chunk", created, model);
    Value ch = Value::object();
    ch.set("index", 0);
    ch.set("delta", std::move(delta));
    ch.set("logprobs", Value());
    ch.set("finish_reason", finish.empty() ? Value() : Value(finish));
    Value choices = Value::array();
    choices.push(std::move(ch));
    o.set("choices", std::move(choices));
    return o;
}

Value chat_usage_chunk_json(const std::string& id, int64_t created, const std::string& model, const Usage& u) {
    Value o = envelope(id, "chat.completion.chunk", created, model);
    o.set("choices", Value::array());
    o.set("usage", chat_usage_json(u));
    return o;
}

std::string chat_delta_sse(const std::string& id, int64_t created, const std::string& model, const std::string& expose,
                           const OutputStream::Delta& d, ChatSseState* st) {
    std::string out;
    auto frame = [&](Value delta) { out += sse_data(json::dump(chat_chunk_json(id, created, model, std::move(delta), ""))); };
    auto text_frame = [&](const char* key, const std::string& text) {
        Value delta = Value::object();
        delta.set(key, text);
        frame(std::move(delta));
    };
    if (!d.reasoning.empty()) {
        if (expose == "separate") {
            text_frame("reasoning_content", d.reasoning);
        } else if (expose == "inline") {
            text_frame("content", (st->in_think ? "" : "<think>") + d.reasoning);
            st->in_think = true;
        }
    }
    if (!d.content.empty()) {
        if (expose == "inline" && st->in_think) {
            text_frame("content", "</think>" + d.content);
            st->in_think = false;
        } else {
            text_frame("content", d.content);
        }
    }
    for (const OutputStream::Piece& pc : d.seq) {
        if (pc.kind != OutputStream::Piece::Kind::ToolStart && pc.kind != OutputStream::Piece::Kind::ToolArgs) continue;
        Value call = Value::object();
        call.set("index", pc.tool);
        Value fn = Value::object();
        if (pc.kind == OutputStream::Piece::Kind::ToolStart) {
            while (int(st->tool_ids.size()) <= pc.tool) new_tool_id("call_", 9, &st->tool_ids);
            call.set("id", st->tool_ids[size_t(pc.tool)]);
            call.set("type", "function");
            fn.set("name", pc.text);
            fn.set("arguments", "");
        } else {
            fn.set("arguments", pc.text);
        }
        call.set("function", std::move(fn));
        Value calls = Value::array();
        calls.push(std::move(call));
        Value delta = Value::object();
        delta.set("tool_calls", std::move(calls));
        frame(std::move(delta));
    }
    return out;
}

Value text_completion_json(const std::string& id, int64_t created, const std::string& model, const std::string& text,
                           const std::string& finish, const Usage& u) {
    Value o = envelope(id, "text_completion", created, model);
    Value ch = Value::object();
    ch.set("index", 0);
    ch.set("text", text);
    ch.set("logprobs", Value());
    ch.set("finish_reason", finish);
    Value choices = Value::array();
    choices.push(std::move(ch));
    o.set("choices", std::move(choices));
    o.set("usage", completion_usage_json(u));
    return o;
}

Value text_chunk_json(const std::string& id, int64_t created, const std::string& model, const std::string& text,
                      const std::string& finish) {
    Value o = envelope(id, "text_completion", created, model);
    Value ch = Value::object();
    ch.set("index", 0);
    ch.set("text", text);
    ch.set("logprobs", Value());
    ch.set("finish_reason", finish.empty() ? Value() : Value(finish));
    Value choices = Value::array();
    choices.push(std::move(ch));
    o.set("choices", std::move(choices));
    return o;
}

Value text_usage_chunk_json(const std::string& id, int64_t created, const std::string& model, const Usage& u) {
    Value o = envelope(id, "text_completion", created, model);
    o.set("choices", Value::array());
    o.set("usage", completion_usage_json(u));
    return o;
}

Value models_json(const std::vector<std::string>& ids, int64_t ctx, int64_t created, const std::string& display_name) {
    Value data = Value::array();
    char iso[32];
    const time_t tt = time_t(created);
    std::tm tmv{};
    gmtime_r(&tt, &tmv);
    std::strftime(iso, sizeof iso, "%Y-%m-%dT%H:%M:%SZ", &tmv);
    for (const std::string& id : ids) {
        Value m = Value::object();
        m.set("id", id);
        m.set("object", "model");
        m.set("type", "model");
        m.set("created", created);
        m.set("created_at", std::string(iso));
        m.set("owned_by", "nemo-engine");
        m.set("display_name", display_name);
        m.set("context_window", ctx);
        data.push(std::move(m));
    }
    Value o = Value::object();
    o.set("object", "list");
    o.set("has_more", false);
    o.set("first_id", ids.empty() ? Value() : Value(ids.front()));
    o.set("last_id", ids.empty() ? Value() : Value(ids.back()));
    o.set("data", std::move(data));
    return o;
}

}  // namespace server
}  // namespace nemo
