#include "server/api_anthropic.hpp"

#include <algorithm>

#include "server/pyjson.hpp"
#include "server/sse.hpp"

namespace nemo {
namespace server {

using json::Value;

namespace {

bool fail(ApiError* err, std::string msg, std::string param = "", std::string code = "", int status = 400) {
    if (err) *err = api_error(status, std::move(msg), std::move(code), std::move(param));
    return false;
}

const Value* present(const Value& body, const char* key) {
    const Value* v = body.find(key);
    return v && !v->is_null() ? v : nullptr;
}

std::string type_of(const Value& block) {
    const Value* t = block.find("type");
    return t && t->is_string() ? t->as_string() : "";
}

void note(std::vector<std::string>* ignored, const std::string& k) {
    if (std::find(ignored->begin(), ignored->end(), k) == ignored->end()) ignored->push_back(k);
}

bool is_ws(const std::string& s) {
    for (char c : s)
        if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r')) return false;
    return true;
}

// Server-tool artefacts in a history (results of tools the server would have run): dropped.
bool server_tool_block(const std::string& t) {
    return t == "server_tool_use" || t == "mcp_tool_use" || t == "mcp_tool_result" || t == "container_upload" ||
           (t.size() > 12 && t.compare(t.size() - 12, 12, "_tool_result") == 0);
}

// system: string | [text blocks] -> text joined "\n\n" ("" when empty).
bool system_text(const Value& v, const std::string& where, std::string* out, std::vector<std::string>* ignored, ApiError* err) {
    if (v.is_string()) {
        *out = v.as_string();
        return true;
    }
    if (!v.is_array()) return fail(err, where + " must be a string or an array of text blocks", where);
    std::string s;
    bool first = true;
    for (size_t i = 0; i < v.items().size(); ++i) {
        const Value& b = v.items()[i];
        const std::string w = where + "[" + std::to_string(i) + "]";
        if (!b.is_object() || type_of(b) != "text") return fail(err, w + " must be a text block", w);
        const Value* t = b.find("text");
        if (!t || !t->is_string()) return fail(err, w + ".text must be a string", w + ".text");
        if (present(b, "cache_control")) note(ignored, "cache_control");
        if (!first) s += "\n\n";
        s += t->as_string();
        first = false;
    }
    *out = std::move(s);
    return true;
}

bool unsupported(ApiError* err, const std::string& type, const std::string& w) {
    return fail(err, "content block type '" + type + "' is not supported by nemo serve (text only; images: nemo chat --image)",
                w + ".type", "unsupported_content");
}

// tool_result content: string | [blocks] -> text chunks.
bool tool_result_chunks(const Value& b, const std::string& w, chat::Message* m, std::vector<std::string>* ignored, ApiError* err) {
    std::vector<std::string> texts;
    if (const Value* c = present(b, "content")) {
        if (c->is_string()) {
            texts.push_back(c->as_string());
        } else if (c->is_array()) {
            for (size_t i = 0; i < c->items().size(); ++i) {
                const Value& p = c->items()[i];
                const std::string pw = w + ".content[" + std::to_string(i) + "]";
                if (!p.is_object()) return fail(err, pw + " must be an object", pw);
                const std::string t = type_of(p);
                if (t == "text") {
                    const Value* tx = p.find("text");
                    if (!tx || !tx->is_string()) return fail(err, pw + ".text must be a string", pw + ".text");
                    texts.push_back(tx->as_string());
                    if (present(p, "cache_control")) note(ignored, "cache_control");
                } else if (t == "image" || t == "document" || t == "search_result") {
                    return unsupported(err, t, pw);
                } else {
                    return fail(err, "unknown tool_result content block type '" + t + "'", pw + ".type");
                }
            }
        } else {
            return fail(err, w + ".content must be a string or an array of blocks", w + ".content");
        }
    }
    bool is_error = false;
    if (const Value* e = present(b, "is_error")) {
        if (!e->is_bool()) return fail(err, w + ".is_error must be a boolean", w + ".is_error");
        is_error = e->as_bool();
    }
    if (is_error) {
        if (texts.empty()) texts.push_back("");
        texts[0] = "Error: " + texts[0];
    }
    for (std::string& t : texts) m->content.push_back(chat::Chunk::text_(std::move(t)));
    if (m->content.empty()) m->content.push_back(chat::Chunk::text_(""));
    return true;
}

bool after_tool_call(const std::vector<chat::Message>& msgs) {
    return !msgs.empty() && (msgs.back().role == chat::Role::Tool ||
                             (msgs.back().role == chat::Role::Assistant && !msgs.back().tool_calls.empty()));
}

bool parse_messages(const Value& arr, std::vector<chat::Message>* out, std::vector<std::string>* ignored, ApiError* err) {
    for (size_t i = 0; i < arr.items().size(); ++i) {
        const Value& m = arr.items()[i];
        const std::string w = "messages[" + std::to_string(i) + "]";
        if (!m.is_object()) return fail(err, w + " must be an object", w);
        const Value* r = m.find("role");
        if (!r || !r->is_string()) return fail(err, w + ".role must be a string", w + ".role");
        const std::string role = r->as_string();
        const Value* c = m.find("content");
        if (!c || !(c->is_string() || c->is_array())) return fail(err, w + ".content must be a string or an array of blocks", w + ".content");
        if (role == "system") {   // Claude Code sends these in place for unrecognised model ids
            std::string t;
            if (!system_text(*c, w + ".content", &t, ignored, err)) return false;
            if (!t.empty()) out->push_back(chat::Message::system(std::move(t)));
            continue;
        }
        if (role == "user") {
            if (c->is_string()) {
                out->push_back(chat::Message::user(c->as_string()));
                continue;
            }
            chat::Message user;
            user.role = chat::Role::User;
            std::vector<chat::Message> results;
            for (size_t j = 0; j < c->items().size(); ++j) {
                const Value& b = c->items()[j];
                const std::string bw = w + ".content[" + std::to_string(j) + "]";
                if (!b.is_object()) return fail(err, bw + " must be an object", bw);
                const std::string t = type_of(b);
                if (present(b, "cache_control")) note(ignored, "cache_control");
                if (t == "text") {
                    const Value* tx = b.find("text");
                    if (!tx || !tx->is_string()) return fail(err, bw + ".text must be a string", bw + ".text");
                    user.content.push_back(chat::Chunk::text_(tx->as_string()));
                } else if (t == "tool_result") {
                    const Value* id = b.find("tool_use_id");
                    if (!id || !id->is_string() || id->as_string().empty())
                        return fail(err, bw + ".tool_use_id must be a non-empty string", bw + ".tool_use_id");
                    chat::Message tm;
                    tm.role = chat::Role::Tool;
                    tm.tool_call_id = id->as_string();
                    if (!tool_result_chunks(b, bw, &tm, ignored, err)) return false;
                    results.push_back(std::move(tm));
                } else if (t == "image" || t == "document" || t == "search_result" || t == "container_upload") {
                    return unsupported(err, t, bw);
                } else {
                    return fail(err, "content block type '" + t + "' is not valid in a user message", bw + ".type");
                }
            }
            if (!results.empty()) {
                // tool results answer the previous assistant turn's tool_use blocks (mistral-common order rule)
                if (!after_tool_call(*out))
                    return fail(err, w + ": tool_result blocks must follow an assistant message with tool_use blocks",
                                w + ".content", "invalid_tool_message");
                for (chat::Message& tm : results) out->push_back(std::move(tm));
                if (user.content.empty()) continue;   // results only
            }
            if (user.content.empty()) user.content.push_back(chat::Chunk::text_(""));
            out->push_back(std::move(user));
            continue;
        }
        if (role == "assistant") {
            chat::Message a;
            a.role = chat::Role::Assistant;
            if (c->is_string()) {
                if (!c->as_string().empty()) a.content.push_back(chat::Chunk::text_(c->as_string()));
            } else {
                for (size_t j = 0; j < c->items().size(); ++j) {
                    const Value& b = c->items()[j];
                    const std::string bw = w + ".content[" + std::to_string(j) + "]";
                    if (!b.is_object()) return fail(err, bw + " must be an object", bw);
                    const std::string t = type_of(b);
                    if (present(b, "cache_control")) note(ignored, "cache_control");
                    if (t == "text") {
                        const Value* tx = b.find("text");
                        if (!tx || !tx->is_string()) return fail(err, bw + ".text must be a string", bw + ".text");
                        if (!tx->as_string().empty()) a.content.push_back(chat::Chunk::text_(tx->as_string()));
                    } else if (t == "thinking") {
                        const Value* th = b.find("thinking");
                        if (!th || !th->is_string()) return fail(err, bw + ".thinking must be a string", bw + ".thinking");
                        if (!th->as_string().empty()) a.content.push_back(chat::Chunk::think(th->as_string(), true));
                    } else if (t == "redacted_thinking") {
                        // opaque: dropped
                    } else if (t == "tool_use") {
                        const Value* id = b.find("id");
                        const Value* nm = b.find("name");
                        if (!id || !id->is_string() || id->as_string().empty())
                            return fail(err, bw + ".id must be a non-empty string", bw + ".id");
                        if (!nm || !nm->is_string()) return fail(err, bw + ".name must be a string", bw + ".name");
                        chat::ToolCall call;
                        call.id = id->as_string();
                        call.name = nm->as_string();
                        const Value* in = b.find("input");
                        call.arguments_json = in ? py_arguments(*in) : std::string("{}");
                        a.tool_calls.push_back(std::move(call));
                    } else if (server_tool_block(t)) {
                        // server-side tool artefacts: dropped (the tools are not offered here)
                    } else if (t == "image" || t == "document") {
                        return unsupported(err, t, bw);
                    } else {
                        return fail(err, "content block type '" + t + "' is not valid in an assistant message", bw + ".type");
                    }
                }
            }
            if (a.content.empty() && a.tool_calls.empty()) continue;   // empty: dropped
            out->push_back(std::move(a));
            continue;
        }
        return fail(err, "unknown role '" + role + "' (user, assistant or system)", w + ".role");
    }
    return true;
}

bool parse_tools(const Value& body, std::vector<ToolDef>* tools, std::vector<std::string>* ignored, ApiError* err) {
    const Value* t = present(body, "tools");
    if (!t) return true;
    if (!t->is_array()) return fail(err, "tools must be an array", "tools");
    for (size_t i = 0; i < t->items().size(); ++i) {
        const Value& x = t->items()[i];
        const std::string w = "tools[" + std::to_string(i) + "]";
        if (!x.is_object()) return fail(err, w + " must be an object", w);
        const std::string ty = type_of(x);
        if (!ty.empty() && ty != "custom") {   // server / Anthropic-defined tools: not offered
            note(ignored, "tools:" + ty);
            continue;
        }
        const Value* nm = present(x, "name");
        if (!nm || !nm->is_string() || nm->as_string().empty()) return fail(err, w + ".name must be a non-empty string", w + ".name");
        ToolDef def;
        def.name = nm->as_string();
        if (const Value* ds = present(x, "description")) {
            if (!ds->is_string()) return fail(err, w + ".description must be a string", w + ".description");
            def.description = ds->as_string();
        }
        const Value* sc = present(x, "input_schema");
        if (!sc || !sc->is_object()) return fail(err, w + ".input_schema must be a JSON schema object", w + ".input_schema");
        def.parameters = *sc;
        if (present(x, "cache_control")) note(ignored, "cache_control");
        tools->push_back(std::move(def));
    }
    return true;
}

bool number_in(const Value& body, const char* key, double lo, double hi, bool lo_incl, double* out, bool* seen, ApiError* err) {
    const Value* v = present(body, key);
    if (!v) return true;
    if (!v->is_number()) return fail(err, std::string(key) + ": must be a number", key);
    const double x = v->as_number();
    if ((lo_incl ? x < lo : x <= lo) || x > hi) return fail(err, std::string(key) + ": out of range", key);
    *out = x;
    *seen = true;
    return true;
}

}  // namespace

bool parse_messages_request(const Value& body, const GenDefaults& d, bool count_tokens, MessagesPlan* out, ApiError* err) {
    if (!body.is_object()) return fail(err, "request body must be a JSON object");
    MessagesPlan p;
    if (const Value* m = present(body, "model")) {
        if (!m->is_string()) return fail(err, "model: must be a string", "model");
        p.model = m->as_string();
    }
    // system + messages
    if (const Value* sy = present(body, "system")) {
        std::string t;
        if (!system_text(*sy, "system", &t, &p.ignored, err)) return false;
        if (!t.empty()) p.messages.push_back(chat::Message::system(std::move(t)));
    }
    const Value* msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->items().empty()) return fail(err, "messages: must be a non-empty array", "messages");
    if (!parse_messages(*msgs, &p.messages, &p.ignored, err)) return false;
    bool any = false;
    for (const chat::Message& m : p.messages) any = any || m.role != chat::Role::System;
    if (!any) return fail(err, "messages: must contain at least one non-empty user or assistant message", "messages");
    if (p.messages.back().role == chat::Role::Assistant) p.messages.back().prefix = true;
    // tools
    std::vector<ToolDef> tools;
    if (!parse_tools(body, &tools, &p.ignored, err)) return false;
    if (const Value* tc = present(body, "tool_choice")) {
        if (!tc->is_object()) return fail(err, "tool_choice: must be an object", "tool_choice");
        const std::string ty = type_of(*tc);
        if (present(*tc, "disable_parallel_tool_use")) note(&p.ignored, "tool_choice.disable_parallel_tool_use");
        if (tools.empty()) {
            note(&p.ignored, "tool_choice");
        } else if (ty == "auto") {
        } else if (ty == "none") {
            tools.clear();
        } else if (ty == "any" || ty == "tool") {
            return fail(err, "tool_choice." + ty + " is not supported (no constrained decoding); use auto", "tool_choice",
                        "tool_choice_not_supported");
        } else {
            return fail(err, "tool_choice.type must be auto, any, tool or none", "tool_choice.type");
        }
    }
    p.n_tools = int(tools.size());
    p.tools_json = py_tools_json(tools);
    // reasoning: output_config.effort > thinking (budget / adaptive / disabled)
    std::string thinking_type;
    int64_t budget = -1;
    if (const Value* th = present(body, "thinking")) {
        if (!th->is_object()) return fail(err, "thinking: must be an object", "thinking");
        thinking_type = type_of(*th);
        if (thinking_type != "enabled" && thinking_type != "disabled" && thinking_type != "adaptive")
            return fail(err, "thinking.type must be enabled, disabled or adaptive", "thinking.type");
        if (const Value* b = present(*th, "budget_tokens")) {
            if (!b->is_integral() || b->as_int() < 0) return fail(err, "thinking.budget_tokens: must be a non-negative integer", "thinking.budget_tokens");
            budget = b->as_int();
        }
    }
    std::string req_effort, effort_param;
    bool client_effort = false;   // the client asked for a level (effort, budget or thinking off)
    if (const Value* oc = present(body, "output_config")) {
        if (!oc->is_object()) return fail(err, "output_config: must be an object", "output_config");
        if (const Value* ef = present(*oc, "effort")) {
            if (!ef->is_string()) return fail(err, "output_config.effort: must be a string", "output_config.effort");
            req_effort = map_reasoning_effort(ef->as_string());
            if (req_effort.empty() || ef->as_string() == "none" || ef->as_string() == "minimal")
                return fail(err, "output_config.effort must be one of low, medium, high, xhigh, max", "output_config.effort");
            effort_param = "output_config.effort";
            client_effort = true;
        }
        if (const Value* fm = present(*oc, "format")) {
            if (!fm->is_object() || type_of(*fm) != "json_schema")
                return fail(err, "output_config.format.type must be json_schema", "output_config.format");
            const Value* sch = present(*fm, "schema");
            if (!sch || !(sch->is_object() || sch->is_bool()))
                return fail(err, "output_config.format.schema must be a JSON schema object", "output_config.format.schema");
            p.json_schema = json::dump_python(*sch);
        }
    }
    if (req_effort.empty()) {
        if (thinking_type == "enabled" && budget >= 0) {
            req_effort = budget < 4096 ? "low" : budget < 32000 ? "high" : "max";
            effort_param = "thinking.budget_tokens";
            client_effort = true;
        } else if (thinking_type == "enabled" || thinking_type == "adaptive") {
            req_effort = "";   // reasoning.default
        } else {
            req_effort = "low";   // thinking absent / disabled: the model still thinks, briefly
            effort_param = "thinking";
            client_effort = thinking_type == "disabled";
        }
    }
    p.effort = d.effort;
    if (!req_effort.empty()) {
        if (!d.force_effort) p.effort = req_effort;
        else if (client_effort) note(&p.ignored, effort_param);   // reasoning.policy = force
    }
    p.thinking = thinking_type == "enabled" || thinking_type == "adaptive";
    // ignored but harmless
    for (const char* k : {"top_k", "metadata", "cache_control", "context_management", "service_tier", "container", "mcp_servers",
                          "inference_geo"})
        if (present(body, k)) note(&p.ignored, k);
    if (count_tokens) {
        *out = std::move(p);
        return true;
    }
    if (const Value* st = present(body, "stream")) {
        if (!st->is_bool()) return fail(err, "stream: must be a boolean", "stream");
        p.stream = st->as_bool();
    }
    // sampling
    const Value* mt = present(body, "max_tokens");
    if (!mt) return fail(err, "max_tokens: Field required", "max_tokens");
    if (!mt->is_integral() || mt->as_int() < 1) return fail(err, "max_tokens: must be an integer >= 1", "max_tokens");
    p.s.max_tokens = mt->as_int();
    double t = d.temperature, tp = d.top_p;
    bool seen_t = false, seen_tp = false;
    if (!number_in(body, "temperature", 0.0, 2.0, true, &t, &seen_t, err)) return false;
    if (!number_in(body, "top_p", 0.0, 1.0, false, &tp, &seen_tp, err)) return false;
    if (d.force_sampling) {
        if (seen_t) note(&p.ignored, "temperature");
        if (seen_tp) note(&p.ignored, "top_p");
        t = d.temperature;
        tp = d.top_p;
    }
    p.s.sp = SamplerParams{float(t), float(tp), float(d.min_p)};
    p.s.seed_set = d.seed_set;
    p.s.seed = d.seed;
    p.s.stop = d.stop;
    if (const Value* ss = present(body, "stop_sequences")) {
        if (!ss->is_array()) return fail(err, "stop_sequences: must be an array of strings", "stop_sequences");
        if (ss->items().size() > 64) return fail(err, "stop_sequences: at most 64", "stop_sequences");
        p.s.stop.clear();
        for (const Value& x : ss->items()) {
            if (!x.is_string()) return fail(err, "stop_sequences: must be an array of strings", "stop_sequences");
            p.s.stop.push_back(x.as_string());
        }
    }
    *out = std::move(p);
    return true;
}

// ---- errors ------------------------------------------------------------------------------
std::string anthropic_error_type(int status) {
    switch (status) {
        case 400: return "invalid_request_error";
        case 401: return "authentication_error";
        case 403: return "permission_error";
        case 404: return "not_found_error";
        case 413: return "request_too_large";
        case 429: return "rate_limit_error";
        case 529: return "overloaded_error";
    }
    return status >= 500 ? "api_error" : "invalid_request_error";
}

Value anthropic_error(const ApiError& e, const std::string& request_id) {
    Value er = Value::object();
    er.set("type", anthropic_error_type(e.status));
    er.set("message", e.message);
    Value o = Value::object();
    o.set("type", "error");
    o.set("error", std::move(er));
    o.set("request_id", request_id);
    return o;
}

std::string prompt_too_long_message(int64_t prompt_tokens, int64_t max_tokens) {
    return "prompt is too long: " + std::to_string(prompt_tokens) + " tokens > " + std::to_string(max_tokens) + " maximum";
}

// ---- responses ---------------------------------------------------------------------------
std::string anthropic_stop_reason(const std::string& finish, const std::string& stop_sequence) {
    if (finish == "tool_calls") return "tool_use";
    if (finish == "length") return "max_tokens";
    if (!stop_sequence.empty()) return "stop_sequence";
    return "end_turn";
}

Value anthropic_usage_json(const Usage& u) {
    Value o = Value::object();
    o.set("input_tokens", u.prompt - u.cached);
    o.set("cache_creation_input_tokens", 0);
    o.set("cache_read_input_tokens", u.cached);
    o.set("output_tokens", u.completion);
    return o;
}

std::string thinking_signature(const std::string& msg_id) { return "nemo:1:" + msg_id; }

bool messages_response_json(const std::string& id, const std::string& model, const std::vector<OutputStream::Block>& blocks,
                            bool thinking, const std::string& finish, const std::string& stop_sequence, const Usage& u,
                            Value* out, ApiError* err) {
    // Hidden reasoning (thinking not requested) does not split a text block: the same blocks as the
    // stream, where a text block stays open across reasoning that is not shown.
    std::vector<OutputStream::Block> shown;
    for (const OutputStream::Block& b : blocks) {
        if (b.kind == OutputStream::Block::Kind::Reasoning && (!thinking || b.text.empty())) continue;
        if (b.kind == OutputStream::Block::Kind::Text && !shown.empty() && shown.back().kind == OutputStream::Block::Kind::Text)
            shown.back().text += b.text;
        else
            shown.push_back(b);
    }
    Value content = Value::array();
    std::vector<std::string> used;
    for (const OutputStream::Block& b : shown) {
        Value c = Value::object();
        if (b.kind == OutputStream::Block::Kind::Reasoning) {
            c.set("type", "thinking");
            c.set("thinking", b.text);
            c.set("signature", thinking_signature(id));
        } else if (b.kind == OutputStream::Block::Kind::Text) {
            if (is_ws(b.text)) continue;
            c.set("type", "text");
            c.set("text", b.text);
        } else {
            Value input;
            if (!json::parse(b.args, &input) || !input.is_object()) {
                if (err)
                    *err = api_error(500, "the model produced tool-call arguments that are not a JSON object (tool '" + b.name +
                                              "'); retry the request", "invalid_tool_arguments", "", "api_error");
                return false;
            }
            c.set("type", "tool_use");
            c.set("id", new_tool_id("toolu_", 24, &used));
            c.set("name", b.name);
            c.set("input", std::move(input));
        }
        content.push(std::move(c));
    }
    Value o = Value::object();
    o.set("id", id);
    o.set("type", "message");
    o.set("role", "assistant");
    o.set("model", model);
    o.set("content", std::move(content));
    o.set("stop_reason", anthropic_stop_reason(finish, stop_sequence));
    o.set("stop_sequence", stop_sequence.empty() ? Value() : Value(stop_sequence));
    o.set("usage", anthropic_usage_json(u));
    *out = std::move(o);
    return true;
}

// ---- SSE ---------------------------------------------------------------------------------
static std::string frame(const char* type, Value data) { return sse_event(type, json::dump(data)); }

static Value typed(const char* type) {
    Value v = Value::object();
    v.set("type", type);
    return v;
}

MessagesSse::MessagesSse(std::string id, std::string model, bool thinking)
    : id_(std::move(id)), model_(std::move(model)), thinking_(thinking) {}

std::string MessagesSse::start(int64_t prompt_tokens) {
    Value usage = Value::object();
    usage.set("input_tokens", prompt_tokens);
    usage.set("cache_creation_input_tokens", 0);
    usage.set("cache_read_input_tokens", 0);
    usage.set("output_tokens", 0);
    Value msg = Value::object();
    msg.set("id", id_);
    msg.set("type", "message");
    msg.set("role", "assistant");
    msg.set("model", model_);
    msg.set("content", Value::array());
    msg.set("stop_reason", Value());
    msg.set("stop_sequence", Value());
    msg.set("usage", std::move(usage));
    Value d = typed("message_start");
    d.set("message", std::move(msg));
    return frame("message_start", std::move(d)) + ping();
}

std::string MessagesSse::ping() { return frame("ping", typed("ping")); }

std::string MessagesSse::open_block(Open kind, Value block) {
    std::string o = close_block();
    ++index_;
    open_ = kind;
    Value d = typed("content_block_start");
    d.set("index", index_);
    d.set("content_block", std::move(block));
    return o + frame("content_block_start", std::move(d));
}

std::string MessagesSse::close_block() {
    if (open_ == Open::None) return "";
    std::string o;
    if (open_ == Open::Thinking) {
        Value dl = typed("signature_delta");
        dl.set("signature", thinking_signature(id_));
        Value d = typed("content_block_delta");
        d.set("index", index_);
        d.set("delta", std::move(dl));
        o += frame("content_block_delta", std::move(d));
    }
    Value d = typed("content_block_stop");
    d.set("index", index_);
    o += frame("content_block_stop", std::move(d));
    open_ = Open::None;
    return o;
}

std::string MessagesSse::delta(const OutputStream::Delta& dl) {
    using K = OutputStream::Piece::Kind;
    std::string o;
    auto block_delta = [&](const char* dtype, const char* key, const std::string& text) {
        Value x = typed(dtype);
        x.set(key, text);
        Value d = typed("content_block_delta");
        d.set("index", index_);
        d.set("delta", std::move(x));
        o += frame("content_block_delta", std::move(d));
    };
    for (const OutputStream::Piece& p : dl.seq) {
        switch (p.kind) {
            case K::Reasoning: {
                if (!thinking_) break;
                pending_ws_.clear();
                if (open_ != Open::Thinking) {
                    Value b = typed("thinking");
                    b.set("thinking", "");
                    b.set("signature", "");
                    o += open_block(Open::Thinking, std::move(b));
                }
                block_delta("thinking_delta", "thinking", p.text);
                break;
            }
            case K::Content: {
                if (open_ != Open::Text) {
                    if (is_ws(p.text)) {   // hold whitespace until real text comes
                        pending_ws_ += p.text;
                        break;
                    }
                    Value b = typed("text");
                    b.set("text", "");
                    o += open_block(Open::Text, std::move(b));
                    block_delta("text_delta", "text", pending_ws_ + p.text);
                    pending_ws_.clear();
                } else {
                    block_delta("text_delta", "text", p.text);
                }
                break;
            }
            case K::ToolStart: {
                pending_ws_.clear();
                const std::string tid = new_tool_id("toolu_", 24, &tool_ids_);
                Value b = typed("tool_use");
                b.set("id", tid);
                b.set("name", p.text);
                b.set("input", Value::object());
                o += open_block(Open::Tool, std::move(b));
                break;
            }
            case K::ToolArgs:
                if (open_ == Open::Tool) block_delta("input_json_delta", "partial_json", p.text);
                break;
            case K::ToolEnd:
                if (open_ == Open::Tool) o += close_block();
                break;
        }
    }
    return o;
}

std::string MessagesSse::finish(const std::string& stop_reason, const std::string& stop_sequence, const Usage& u) {
    std::string o = close_block();
    pending_ws_.clear();
    Value dl = Value::object();
    dl.set("stop_reason", stop_reason);
    dl.set("stop_sequence", stop_sequence.empty() ? Value() : Value(stop_sequence));
    Value d = typed("message_delta");
    d.set("delta", std::move(dl));
    d.set("usage", anthropic_usage_json(u));
    o += frame("message_delta", std::move(d));
    o += frame("message_stop", typed("message_stop"));
    return o;
}

std::string MessagesSse::error(const ApiError& e, const std::string& request_id) {
    return frame("error", anthropic_error(e, request_id));
}

}  // namespace server
}  // namespace nemo
