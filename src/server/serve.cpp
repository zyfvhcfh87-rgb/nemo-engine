// `nemo serve`: the local OpenAI- and Anthropic-compatible API server + admin API (design §2, §5.1,
// §5.2, §5.3, §5.4, §8).
//
//   main thread       args, log, tokenizer, bind (EADDRINUSE -> exit 3), the "listening" line,
//                     then polls the stop flags (SIGTERM / SIGINT / POST /admin/shutdown) and ticks
//                     request_progress; on stop: stop accepting, cancel, join, app::finish (which
//                     saves the warm-start snapshot and prints the summary line; exit 0).
//   acceptor thread   poll + accept; > 64 connections -> 503; reaps finished connection threads.
//   connection        one thread per connection (HTTP/1.1 keep-alive): parse, route, auth, prompt
//   threads           building and admission; streams SSE from the job's delta channel. They never
//                     touch the model.
//   engine thread     Core::engine_main (core.cpp): load / unload / reset-cache / jobs, FIFO.
#include "server/serve.hpp"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "app/engine_host.hpp"
#include "server/api_anthropic.hpp"
#include "server/api_openai.hpp"
#include "server/config.hpp"
#include "server/core.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/locks.hpp"
#include "server/session.hpp"
#include "server/sse.hpp"

#ifndef NEMO_BUILD_ID
#define NEMO_BUILD_ID "dev"
#endif
#ifndef NEMO_VERSION
#define NEMO_VERSION "0.0.0-dev"
#endif

namespace nemo {
namespace server {

using json::Value;
using diag::Level;

namespace {

constexpr int kMaxConnections = 64;
const char* const kDisplayName = "NemoChonk Nano 95B-A7B";

std::atomic<bool> g_shutdown_req{false};

uint64_t random_u64() {
    static std::mutex mu;
    static std::random_device rd;
    static std::mt19937_64 rng((uint64_t(rd()) << 32) ^ rd() ^ uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::lock_guard<std::mutex> g(mu);
    return rng();
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool ct_equal(const std::string& a, const std::string& b) {   // constant-time for equal lengths
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= static_cast<unsigned char>(a[i] ^ b[i]);
    return d == 0;
}

bool is_loopback_host(const std::string& h) { return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]"; }

// Host header -> host name without the port.
std::string host_name(const std::string& v) {
    if (!v.empty() && v[0] == '[') {
        const size_t e = v.find(']');
        return e == std::string::npos ? v : v.substr(0, e + 1);
    }
    const size_t c = v.rfind(':');
    std::string h = c == std::string::npos ? v : v.substr(0, c);
    for (char& ch : h) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    return h;
}

struct Server;

// One request being answered on a connection.
struct Ctx {
    Server& S;
    http::Conn& conn;
    http::Request& rq;
    std::string request_id;
    http::Headers extra;     // CORS, x-nemo-ignored, ...
    bool keep_alive = true;  // false after a mid-stream error / client gone
    bool anthropic = false;  // /v1/messages*: Anthropic error shape (design §5.2)
};

bool anthropic_path(const std::string& p) { return p == "/v1/messages" || p.rfind("/v1/messages/", 0) == 0; }

struct Server {
    Server(Core& c, app::Engine& e) : core(c), E(e) {}
    Core& core;
    app::Engine& E;
    std::string admin_token;    // "" = admin API disabled
    std::atomic<bool> stopping{false};
    std::atomic<int> nconn{0};
    int64_t started_unix = int64_t(std::time(nullptr));
    bool loopback_bind = true;
    int keepalive_ms = 5000;    // SSE comment interval while queued / loading / in prefill (design §8)
    int loading_keepalive_ms = 2000;   // ... while the request waits for a (re)load (design §3)

    struct Worker {
        std::thread t;
        std::shared_ptr<std::atomic<bool>> done;
    };
    std::mutex wmu;
    std::list<Worker> workers;
    std::set<int> open_fds;

    void reap(bool all) {
        std::list<Worker> fin;
        {
            std::lock_guard<std::mutex> g(wmu);
            for (auto it = workers.begin(); it != workers.end();) {
                if (all || it->done->load()) {
                    fin.push_back(std::move(*it));
                    it = workers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& w : fin)
            if (w.t.joinable()) w.t.join();
    }
    void shutdown_open_fds() {
        std::lock_guard<std::mutex> g(wmu);
        for (int fd : open_fds) ::shutdown(fd, SHUT_RDWR);
    }
};

// ---- responses -------------------------------------------------------------------------
http::Headers base_headers(Ctx& c) {
    http::Headers h;
    h.emplace_back("x-request-id", c.request_id);
    for (const auto& kv : c.extra) h.push_back(kv);
    return h;
}

bool send(Ctx& c, int status, const std::string& body, const char* ctype = "application/json",
          http::Headers more = {}) {
    http::Headers h = base_headers(c);
    if (ctype && *ctype) h.emplace_back("content-type", ctype);
    for (auto& kv : more) h.push_back(std::move(kv));
    const bool keep = c.keep_alive && c.rq.keep_alive && !c.S.stopping.load();
    std::string out = http::head(status, h, keep, int64_t(body.size()));
    if (c.rq.method != "HEAD") out += body;
    if (!c.conn.write_all(out)) c.keep_alive = false;
    if (!keep) c.keep_alive = false;
    return c.keep_alive;
}

bool send_json(Ctx& c, int status, const Value& v, http::Headers more = {}) {
    return send(c, status, json::dump(v), "application/json", std::move(more));
}

bool send_error(Ctx& c, const ApiError& e) {
    http::Headers more;
    if (e.status >= 500 && e.status != 503 && e.status != 529) c.S.core.count_error();
    if (c.anthropic) {
        // Anthropic shape; retryable errors carry retry-after (<= 60 s) and x-should-retry
        if (e.status == 429 || e.status == 529 || e.status >= 500) {
            more.emplace_back("retry-after", "5");
            more.emplace_back("x-should-retry", "true");
        }
        return send_json(c, e.status, anthropic_error(e, c.request_id), std::move(more));
    }
    if (e.status == 429 || e.status == 503) more.emplace_back("retry-after", "5");
    return send_json(c, e.status, openai_error(e), std::move(more));
}

// ---- security --------------------------------------------------------------------------
bool origin_allowed(const http::Request& rq, const ServeConfig& cfg, std::string* origin) {
    const std::string* o = rq.header("origin");
    if (!o) return true;
    *origin = *o;
    return std::find(cfg.cors_origins.begin(), cfg.cors_origins.end(), *o) != cfg.cors_origins.end();
}

bool host_allowed(const http::Request& rq, bool required) {
    const std::string* h = rq.header("host");
    if (!h) return !required;
    return is_loopback_host(host_name(*h));
}

bool api_key_ok(const http::Request& rq, const ServeConfig& cfg) {
    if (cfg.api_key.empty()) return true;
    if (const std::string* a = rq.header("authorization")) {
        if (a->size() > 7 && http::iequals(a->substr(0, 7), "bearer ") && ct_equal(a->substr(7), cfg.api_key)) return true;
    }
    if (const std::string* k = rq.header("x-api-key"))
        if (ct_equal(*k, cfg.api_key)) return true;
    return false;
}

// ---- job streaming -----------------------------------------------------------------------
// The job waits for a (re)load: queued while the model is not ready.
bool waiting_for_load(Server& S, const Job& j) {
    if (j.phase.load() != Job::kQueued) return false;
    const State st = S.core.state();
    return st == State::Loading || st == State::Unloaded || st == State::Unloading || st == State::Error;
}

std::string keepalive_text(Server& S, const Job& j, int ahead) {
    const int ph = j.phase.load();
    if (ph == Job::kQueued) {
        if (waiting_for_load(S, j)) return "loading";
        return "queued " + std::to_string(ahead);
    }
    if (ph == Job::kPrefill)
        return "prefill " + std::to_string(j.prefill_pos.load()) + "/" + std::to_string(j.spec.prompt.size());
    return "generating " + std::to_string(j.generated.load());
}

// Waits for a non-streaming job; cancels it if the client goes away. Returns false then.
bool wait_job(Ctx& c, const std::shared_ptr<Job>& job) {
    bool done = false;
    while (!done) {
        job->wait(100, &done);
        if (done) break;
        if (c.conn.peer_closed()) {
            job->request_cancel(Job::kClient);
            c.S.core.withdraw(job);
            c.keep_alive = false;
            return false;
        }
    }
    return true;
}

struct StreamFmt {
    bool chat = true;
    std::string id, model;
    int64_t created = 0;
    bool include_usage = false;
    std::string expose = "separate";
    bool return_ids = false;
};

// Streams a job's output as SSE. Headers go out immediately (queued requests get keep-alives).
void stream_job(Ctx& c, const std::shared_ptr<Job>& job, const StreamFmt& f, int ahead) {
    http::Headers h = base_headers(c);
    h.emplace_back("content-type", "text/event-stream");
    h.emplace_back("cache-control", "no-cache");
    h.emplace_back("x-accel-buffering", "no");
    std::string head = http::head(200, h, c.rq.keep_alive, -1);
    if (f.chat) {
        Value delta = Value::object();
        delta.set("role", "assistant");
        delta.set("content", "");
        head += http::chunk(sse_data(json::dump(chat_chunk_json(f.id, f.created, f.model, delta, ""))));
    }
    auto gone = [&]() {
        job->request_cancel(Job::kClient);
        c.S.core.withdraw(job);
        c.keep_alive = false;
    };
    // waiting for a (re)load (design §3): the first keep-alive goes out with the headers
    if (waiting_for_load(c.S, *job)) head += http::chunk(sse_comment("loading"));
    if (!c.conn.write_all(head)) return gone();
    Clock::time_point last = Clock::now();
    ChatSseState st;
    bool done = false;
    while (!done) {
        const std::vector<OutputStream::Delta> ds = job->wait(50, &done);
        std::string out;
        for (const auto& d : ds) {
            if (f.chat) out += chat_delta_sse(f.id, f.created, f.model, f.expose, d, &st);
            else if (!d.content.empty() || !d.reasoning.empty())
                out += sse_data(json::dump(text_chunk_json(f.id, f.created, f.model, d.reasoning + d.content, "")));
        }
        if (!out.empty()) {
            if (!c.conn.write_all(http::chunk(out))) return gone();
            last = Clock::now();
        }
        if (done) break;
        const int every = waiting_for_load(c.S, *job) ? std::min(c.S.keepalive_ms, c.S.loading_keepalive_ms) : c.S.keepalive_ms;
        if (ms_since(last) >= every) {
            if (!c.conn.write_all(http::chunk(sse_comment(keepalive_text(c.S, *job, ahead))))) return gone();
            last = Clock::now();
        }
        if (c.conn.peer_closed()) return gone();
    }
    const JobResult& r = job->result();
    std::string tail;
    if (!r.ok) {
        // mid-stream error: an error frame, then close (design §5.1)
        tail += sse_data(json::dump(openai_error(r.error)));
        c.conn.write_all(http::chunk(tail) + http::kLastChunk);
        c.keep_alive = false;
        return;
    }
    if (f.chat && f.expose == "inline" && st.in_think) {
        Value delta = Value::object();
        delta.set("content", "</think>");
        tail += sse_data(json::dump(chat_chunk_json(f.id, f.created, f.model, delta, "")));
    }
    if (f.chat) {
        Value last_chunk = chat_chunk_json(f.id, f.created, f.model, Value::object(), r.finish);
        if (f.return_ids) {
            Value ids = Value::array();
            for (int32_t t : r.gen) ids.push(int64_t(t));
            last_chunk.find("choices")->items()[0].set("token_ids", ids);
        }
        tail += sse_data(json::dump(last_chunk));
        if (f.include_usage) tail += sse_data(json::dump(chat_usage_chunk_json(f.id, f.created, f.model, r.usage)));
    } else {
        Value last_chunk = text_chunk_json(f.id, f.created, f.model, "", r.finish);
        if (f.return_ids) {
            Value ids = Value::array();
            for (int32_t t : r.gen) ids.push(int64_t(t));
            last_chunk.find("choices")->items()[0].set("token_ids", ids);
        }
        tail += sse_data(json::dump(last_chunk));
        if (f.include_usage) tail += sse_data(json::dump(text_usage_chunk_json(f.id, f.created, f.model, r.usage)));
    }
    tail += kSseDone;
    if (!c.conn.write_all(http::chunk(tail) + http::kLastChunk)) c.keep_alive = false;
    if (!c.rq.keep_alive) c.keep_alive = false;
}

Value x_nemo(const JobResult& r) {
    Value x = Value::object();
    x.set("ttft_ms", r.ttft_ms);
    x.set("prefill_tok_s", r.prefill_tok_s);
    x.set("decode_tok_s", r.decode_tok_s);
    x.set("queue_ms", r.queue_ms);
    x.set("prefix_path", std::string(1, r.path));
    return x;
}

Value ids_json(const std::vector<int32_t>& ids) {
    Value a = Value::array();
    for (int32_t t : ids) a.push(int64_t(t));
    return a;
}

// Admission common to both endpoints. Returns false after answering.
bool admit(Ctx& c, const std::shared_ptr<Job>& job, int* ahead) {
    switch (c.S.core.submit(job, ahead)) {
        case Core::kAdmitted: return true;
        case Core::kFull:
            if (c.anthropic) send_error(c, api_error(529, "Overloaded: the request queue is full; retry shortly", "overloaded"));
            else send_error(c, api_error(429, "the request queue is full; retry shortly", "rate_limit_exceeded", "", "rate_limit_error"));
            return false;
        case Core::kNotLoaded:
            send_error(c, c.S.core.not_loaded_error());
            return false;
        case Core::kStopping:
            send_error(c, api_error(503, "server is shutting down", "server_shutting_down"));
            return false;
    }
    return false;
}

// Loaded / loading, or unloaded with idle.autoload on (the request will load the model).
bool check_loaded_for_admission(Ctx& c) {
    if (c.S.stopping.load()) {
        send_error(c, api_error(503, "server is shutting down", "server_shutting_down"));
        return false;
    }
    ApiError e;
    if (c.S.core.admissible(&e)) return true;
    send_error(c, e);
    return false;
}

int64_t effective_ctx(Server& S, const ServeConfig& cfg) {
    const int64_t c = S.core.ctx();
    return c > 0 ? c : cfg.eng.ctx;
}

bool parse_body(Ctx& c, Value* body) {
    std::string err;
    if (!json::parse(c.rq.body, body, &err)) {
        send_error(c, api_error(400, "We could not parse the JSON body of your request: " + err, "invalid_json"));
        return false;
    }
    if (!body->is_object()) {
        send_error(c, api_error(400, "the request body must be a JSON object", "invalid_json"));
        return false;
    }
    return true;
}

void set_ignored(Ctx& c, const std::vector<std::string>& ignored) {
    if (ignored.empty()) return;
    std::string v;
    for (const auto& k : ignored) {
        if (v.find(k) != std::string::npos) continue;
        if (!v.empty()) v += ", ";
        v += k;
    }
    c.extra.emplace_back("x-nemo-ignored", v);
}

// ---- POST /v1/chat/completions ---------------------------------------------------------
void handle_chat(Ctx& c) {
    Value body;
    if (!parse_body(c, &body)) return;
    const ServeConfig cfg = c.S.core.config();
    ChatPlan plan;
    ApiError err;
    if (!parse_chat_request(body, cfg.gen, &plan, &err)) return (void)send_error(c, err);
    set_ignored(c, plan.ignored);
    if (!cfg.accept_any_model && !plan.model.empty() && !cfg.known_model(plan.model))
        return (void)send_error(c, api_error(404, "The model '" + plan.model + "' does not exist", "model_not_found", "model"));
    if (!check_loaded_for_admission(c)) return;
    const bool splice = cfg.history == "splice";
    PromptBuild pb;
    try {
        pb = build_chat_prompt(*c.S.core.tmpl, *c.S.core.tok, plan.messages, plan.effort, plan.json_schema, splice,
                               splice ? c.S.core.turn_records() : std::vector<TurnRecord>{}, plan.tools_json);
    } catch (const std::exception& e) {
        return (void)send_error(c, api_error(400, std::string("invalid messages: ") + e.what(), "invalid_messages", "messages"));
    }
    const int64_t ctx = effective_ctx(c.S, cfg);
    const int64_t P = int64_t(pb.ids.size());
    if (P + kMaxDraft + 1 >= ctx)
        return (void)send_error(c, api_error(400, "This model's maximum context length is " + std::to_string(ctx) +
                                                      " tokens. However, your messages resulted in " + std::to_string(P) +
                                                      " tokens (plus " + std::to_string(kMaxDraft + 1) + " reserved).",
                                             "context_length_exceeded", "messages"));
    JobSpec s;
    s.id = "chatcmpl-" + random_alnum(24);
    s.request_id = c.request_id;
    s.api = Api::Chat;
    s.model = plan.model.empty() ? kCanonicalModel : plan.model;
    s.stream = plan.stream;
    s.prompt = std::move(pb.ids);
    s.sp = plan.s.sp;
    s.seed = plan.s.seed_set ? plan.s.seed : random_u64();
    s.max_tokens = std::min<int64_t>(plan.s.max_tokens, ctx - P - (kMaxDraft + 1));
    s.stop = plan.s.stop;
    s.record_turn = true;
    s.msgs = plan.messages;
    s.effort = plan.effort;
    s.json_schema = plan.json_schema;
    s.tools_json = plan.tools_json;
    s.tools = plan.n_tools > 0;
    s.spliced = pb.spliced;
    s.substituted = pb.substituted;
    s.ckpt_hints = std::move(pb.ckpt_hints);
    s.created = int64_t(std::time(nullptr));
    auto job = std::make_shared<Job>(std::move(s));
    int ahead = 0;
    if (!admit(c, job, &ahead)) return;
    const JobSpec& js = job->spec;
    if (plan.stream) {
        StreamFmt f;
        f.chat = true;
        f.id = js.id;
        f.model = js.model;
        f.created = js.created;
        f.include_usage = plan.include_usage;
        f.expose = cfg.expose;
        f.return_ids = plan.return_ids;
        return stream_job(c, job, f, ahead);
    }
    if (!wait_job(c, job)) return;
    const JobResult& r = job->result();
    if (!r.ok) return (void)send_error(c, r.error);
    std::string content = r.content, reasoning = r.reasoning;
    if (cfg.expose == "inline") {
        if (!reasoning.empty()) content = "<think>" + reasoning + "</think>" + content;
        reasoning.clear();
    } else if (cfg.expose == "hidden") {
        reasoning.clear();
    }
    Value v = chat_completion_json(js.id, js.created, js.model, content, reasoning, r.finish, r.usage, openai_tool_calls(r.blocks));
    v.set("x_nemo", x_nemo(r));
    if (plan.return_ids) {
        v.set("prompt_token_ids", ids_json(js.prompt));
        v.find("choices")->items()[0].set("token_ids", ids_json(r.gen));
    }
    send_json(c, 200, v);
}

// ---- POST /v1/completions --------------------------------------------------------------------
void handle_completion(Ctx& c) {
    Value body;
    if (!parse_body(c, &body)) return;
    const ServeConfig cfg = c.S.core.config();
    CompletionPlan plan;
    ApiError err;
    if (!parse_completion_request(body, cfg.gen, &plan, &err)) return (void)send_error(c, err);
    set_ignored(c, plan.ignored);
    if (!cfg.accept_any_model && !plan.model.empty() && !cfg.known_model(plan.model))
        return (void)send_error(c, api_error(404, "The model '" + plan.model + "' does not exist", "model_not_found", "model"));
    if (!check_loaded_for_admission(c)) return;
    const NemoTokenizer& tok = *c.S.core.tok;
    std::vector<int32_t> ids;
    if (plan.has_ids) {
        for (int32_t t : plan.prompt_ids)
            if (t < 0 || uint32_t(t) >= tok.vocab_size())
                return (void)send_error(c, api_error(400, "prompt token id " + std::to_string(t) + " is out of range", "invalid_prompt", "prompt"));
        ids = plan.prompt_ids;
    } else {
        // raw prompt: BOS + encode(prompt), no template (design §5.1)
        ids.push_back(int32_t(tok.bos_id()));
        for (uint32_t t : tok.encode(plan.prompt)) ids.push_back(int32_t(t));
    }
    const int64_t ctx = effective_ctx(c.S, cfg);
    const int64_t P = int64_t(ids.size());
    if (P + kMaxDraft + 1 >= ctx)
        return (void)send_error(c, api_error(400, "This model's maximum context length is " + std::to_string(ctx) +
                                                      " tokens. However, your prompt resulted in " + std::to_string(P) + " tokens.",
                                             "context_length_exceeded", "prompt"));
    JobSpec s;
    s.id = "cmpl-" + random_alnum(24);
    s.request_id = c.request_id;
    s.api = Api::Completion;
    s.model = plan.model.empty() ? kCanonicalModel : plan.model;
    s.stream = plan.stream;
    s.prompt = std::move(ids);
    s.ckpt_hints = checkpoint_hints(tok, s.prompt);   // raw prompts: whatever structure tokens they carry
    s.sp = plan.s.sp;
    s.seed = plan.s.seed_set ? plan.s.seed : random_u64();
    s.max_tokens = std::min<int64_t>(plan.s.max_tokens, ctx - P - (kMaxDraft + 1));
    s.stop = plan.s.stop;
    s.created = int64_t(std::time(nullptr));
    auto job = std::make_shared<Job>(std::move(s));
    int ahead = 0;
    if (!admit(c, job, &ahead)) return;
    const JobSpec& js = job->spec;
    if (plan.stream) {
        StreamFmt f;
        f.chat = false;
        f.id = js.id;
        f.model = js.model;
        f.created = js.created;
        f.include_usage = plan.include_usage;
        f.return_ids = plan.return_ids;
        return stream_job(c, job, f, ahead);
    }
    if (!wait_job(c, job)) return;
    const JobResult& r = job->result();
    if (!r.ok) return (void)send_error(c, r.error);
    Value v = text_completion_json(js.id, js.created, js.model, r.reasoning + r.content, r.finish, r.usage);
    v.set("x_nemo", x_nemo(r));
    if (plan.return_ids) {
        v.set("prompt_token_ids", ids_json(js.prompt));
        v.find("choices")->items()[0].set("token_ids", ids_json(r.gen));
    }
    send_json(c, 200, v);
}

// ---- POST /v1/messages (Anthropic) -------------------------------------------------------------
// Streams a messages job: message_start + ping at once (queued / loading requests get pings every
// keep-alive interval), content blocks per delta, message_delta + message_stop; errors mid-stream
// as event: error, then close.
void stream_messages(Ctx& c, const std::shared_ptr<Job>& job, MessagesSse& fmt) {
    http::Headers h = base_headers(c);
    h.emplace_back("content-type", "text/event-stream");
    h.emplace_back("cache-control", "no-cache");
    h.emplace_back("x-accel-buffering", "no");
    std::string head = http::head(200, h, c.rq.keep_alive, -1);
    head += http::chunk(fmt.start(int64_t(job->spec.prompt.size())));
    auto gone = [&]() {
        job->request_cancel(Job::kClient);
        c.S.core.withdraw(job);
        c.keep_alive = false;
    };
    if (!c.conn.write_all(head)) return gone();
    Clock::time_point last = Clock::now();
    bool done = false;
    while (!done) {
        const std::vector<OutputStream::Delta> ds = job->wait(50, &done);
        std::string out;
        for (const auto& d : ds) out += fmt.delta(d);
        if (!out.empty()) {
            if (!c.conn.write_all(http::chunk(out))) return gone();
            last = Clock::now();
        }
        if (done) break;
        const int every = waiting_for_load(c.S, *job) ? std::min(c.S.keepalive_ms, c.S.loading_keepalive_ms) : c.S.keepalive_ms;
        if (ms_since(last) >= every) {
            if (!c.conn.write_all(http::chunk(MessagesSse::ping()))) return gone();
            last = Clock::now();
        }
        if (c.conn.peer_closed()) return gone();
    }
    const JobResult& r = job->result();
    if (!r.ok) {   // (counted by the core's request accounting)
        c.conn.write_all(http::chunk(MessagesSse::error(r.error, c.request_id)) + http::kLastChunk);
        c.keep_alive = false;
        return;
    }
    const std::string tail = fmt.finish(anthropic_stop_reason(r.finish, r.stop_sequence), r.stop_sequence, r.usage);
    if (!c.conn.write_all(http::chunk(tail) + http::kLastChunk)) c.keep_alive = false;
    if (!c.rq.keep_alive) c.keep_alive = false;
}

// Parses + renders an Anthropic request (shared by messages and count_tokens). false after answering.
bool messages_prompt(Ctx& c, const ServeConfig& cfg, bool count, MessagesPlan* plan, PromptBuild* pb) {
    Value body;
    if (!parse_body(c, &body)) return false;
    ApiError err;
    GenDefaults d = cfg.gen;
    if (!parse_messages_request(body, d, count, plan, &err)) return (void)send_error(c, err), false;
    if (cfg.expose == "hidden") plan->thinking = false;
    set_ignored(c, plan->ignored);
    if (!cfg.accept_any_model && !plan->model.empty() && !cfg.known_model(plan->model))
        return (void)send_error(c, api_error(404, "model: " + plan->model, "model_not_found", "model")), false;
    const bool splice = !count && cfg.history == "splice";
    try {
        *pb = build_chat_prompt(*c.S.core.tmpl, *c.S.core.tok, plan->messages, plan->effort, plan->json_schema, splice,
                                splice ? c.S.core.turn_records() : std::vector<TurnRecord>{}, plan->tools_json);
    } catch (const std::exception& e) {
        return (void)send_error(c, api_error(400, std::string("messages: ") + e.what(), "invalid_messages", "messages")), false;
    }
    return true;
}

void handle_messages(Ctx& c) {
    const ServeConfig cfg = c.S.core.config();
    MessagesPlan plan;
    PromptBuild pb;
    if (!messages_prompt(c, cfg, false, &plan, &pb)) return;
    if (!check_loaded_for_admission(c)) return;
    const int64_t ctx = effective_ctx(c.S, cfg);
    const int64_t P = int64_t(pb.ids.size());
    if (P + kMaxDraft + 1 >= ctx)   // the wording Claude Code matches to compact
        return (void)send_error(c, api_error(400, prompt_too_long_message(P, ctx - (kMaxDraft + 1) - 1), "context_length_exceeded", "messages"));
    JobSpec s;
    s.id = "msg_" + random_alnum(24);
    s.request_id = c.request_id;
    s.api = Api::Messages;
    s.model = plan.model.empty() ? kCanonicalModel : plan.model;
    s.stream = plan.stream;
    s.prompt = std::move(pb.ids);
    s.sp = plan.s.sp;
    s.seed = plan.s.seed_set ? plan.s.seed : random_u64();
    s.max_tokens = std::min<int64_t>(plan.s.max_tokens, ctx - P - (kMaxDraft + 1));
    s.stop = plan.s.stop;
    s.record_turn = true;
    s.msgs = plan.messages;
    s.effort = plan.effort;
    s.json_schema = plan.json_schema;
    s.tools_json = plan.tools_json;
    s.tools = plan.n_tools > 0;
    s.spliced = pb.spliced;
    s.substituted = pb.substituted;
    s.ckpt_hints = std::move(pb.ckpt_hints);
    s.created = int64_t(std::time(nullptr));
    auto job = std::make_shared<Job>(std::move(s));
    int ahead = 0;
    if (!admit(c, job, &ahead)) return;
    const JobSpec& js = job->spec;
    if (plan.stream) {
        MessagesSse fmt(js.id, js.model, plan.thinking);
        return stream_messages(c, job, fmt);
    }
    if (!wait_job(c, job)) return;
    const JobResult& r = job->result();
    if (!r.ok) return (void)send_error(c, r.error);
    Value v;
    ApiError err;
    if (!messages_response_json(js.id, js.model, r.blocks, plan.thinking, r.finish, r.stop_sequence, r.usage, &v, &err))
        return (void)send_error(c, err);
    send_json(c, 200, v);
}

// POST /v1/messages/count_tokens: template + tokenizer only; works while unloaded, never loads.
void handle_count_tokens(Ctx& c) {
    const ServeConfig cfg = c.S.core.config();
    MessagesPlan plan;
    PromptBuild pb;
    if (!messages_prompt(c, cfg, true, &plan, &pb)) return;
    Value v = Value::object();
    v.set("input_tokens", int64_t(pb.ids.size()));
    send_json(c, 200, v);
}

// ---- GET /v1/models -------------------------------------------------------------------------
void handle_models(Ctx& c, const std::string& one) {
    const ServeConfig cfg = c.S.core.config();
    const Value list = models_json(cfg.model_ids(), effective_ctx(c.S, cfg), c.S.started_unix, kDisplayName);
    if (one.empty()) return (void)send_json(c, 200, list);
    if (!cfg.accept_any_model && !cfg.known_model(one))
        return (void)send_error(c, api_error(404, "The model '" + one + "' does not exist", "model_not_found", "model"));
    Value m = list.find("data")->items()[0];
    m.set("id", one);
    send_json(c, 200, m);
}

// ---- /admin/* ----------------------------------------------------------------------------------
void admin_events(Ctx& c) {
    http::Headers h = base_headers(c);
    h.emplace_back("content-type", "text/event-stream");
    h.emplace_back("cache-control", "no-cache");
    auto sub = c.S.core.bus().subscribe();
    std::string first = http::head(200, h, false, -1);
    {
        const Value st = c.S.core.status_json();
        Value d = Value::object();
        d.set("state", *st.find("state"));
        d.set("reason", *st.find("reason"));
        first += http::chunk(sse_event("state", json::dump(d)));
    }
    c.keep_alive = false;
    if (!c.conn.write_all(first)) {
        c.S.core.bus().unsubscribe(sub);
        return;
    }
    Clock::time_point last = Clock::now();
    for (;;) {
        bool gone = false;
        const std::vector<std::string> frames = c.S.core.bus().wait(sub, 250, &gone);
        std::string out;
        for (const auto& f : frames) out += f;
        if (!out.empty()) {
            if (!c.conn.write_all(http::chunk(out))) break;
            last = Clock::now();
        }
        if (gone || c.S.stopping.load()) {
            c.conn.write_all(http::kLastChunk);
            break;
        }
        if (ms_since(last) >= 15000) {
            if (!c.conn.write_all(http::chunk(sse_comment("ping")))) break;
            last = Clock::now();
        }
        if (c.conn.peer_closed()) break;
    }
    c.S.core.bus().unsubscribe(sub);
}

Value msg_json(const std::string& status, const std::string& msg) {
    Value v = Value::object();
    v.set("status", status);
    v.set("message", msg);
    return v;
}

void handle_admin(Ctx& c) {
    const std::string& p = c.rq.path;
    const std::string& m = c.rq.method;
    auto bad_method = [&]() {
        send_error(c, api_error(405, "method " + m + " not allowed on " + p, "method_not_allowed"));
    };
    if (p == "/admin/status") {
        if (m != "GET" && m != "HEAD") return bad_method();
        return (void)send_json(c, 200, c.S.core.status_json());
    }
    if (p == "/admin/events") {
        if (m != "GET") return bad_method();
        return admin_events(c);
    }
    if (p == "/admin/config") {
        if (m == "GET" || m == "HEAD") return (void)send_json(c, 200, config_json(c.S.core.config()));
        if (m != "PUT") return bad_method();
        Value doc;
        std::string err;
        if (!json::parse(c.rq.body, &doc, &err) || !doc.is_object()) {
            ConfigReport r;
            r.errors.emplace_back("", err.empty() ? "the config document must be a JSON object" : err);
            return (void)send_json(c, 400, r.to_json());
        }
        const ConfigReport r = c.S.core.put_config(doc);
        return (void)send_json(c, r.errors.empty() ? 200 : 400, r.to_json());
    }
    if (p == "/admin/logs") {
        if (m != "GET") return bad_method();
        size_t n = 200;
        const std::string t = c.rq.query_param("tail");
        if (!t.empty()) {
            char* e = nullptr;
            const long long v = std::strtoll(t.c_str(), &e, 10);
            if (!e || *e || v < 0) return (void)send_error(c, api_error(400, "tail must be a non-negative integer", "invalid_parameter", "tail"));
            n = size_t(std::min<long long>(v, 2000));
        }
        Value lines = Value::array();
        for (const std::string& l : c.S.core.logs().tail(n)) {
            Value x;
            if (json::parse(l, &x)) lines.push(std::move(x));
            else lines.push(Value(l));
        }
        Value v = Value::object();
        v.set("lines", lines);
        return (void)send_json(c, 200, v);
    }
    if (m != "POST") return bad_method();
    if (p == "/admin/load") {
        const Core::AdminAnswer a = c.S.core.admin_load();
        return (void)send_json(c, a.status, a.body);
    }
    if (p == "/admin/unload" || p == "/admin/reload") {
        // perf2-reload-drain: graceful by default (a busy engine drains first); force=1 in the
        // query or {"force":true} in the body cancels the work in flight and acts at once
        bool force = false;
        const std::string q = c.rq.query_param("force");
        if (!q.empty()) {
            if (q == "1" || q == "true") force = true;
            else if (q != "0" && q != "false")
                return (void)send_error(c, api_error(400, "force must be 1, true, 0 or false", "invalid_parameter", "force"));
        }
        if (!c.rq.body.empty()) {
            Value b;
            if (!json::parse(c.rq.body, &b) || !b.is_object())
                return (void)send_error(c, api_error(400, "body must be a JSON object", "invalid_json"));
            if (const Value* f = b.find("force")) force = force || (f->is_bool() && f->as_bool());
        }
        const Core::AdminAnswer a = p == "/admin/unload" ? c.S.core.admin_unload(force) : c.S.core.admin_reload(force);
        return (void)send_json(c, a.status, a.body);
    }
    if (p == "/admin/shutdown") {
        send_json(c, 202, msg_json("stopping", "shutting down"));
        c.keep_alive = false;
        g_shutdown_req.store(true);
        return;
    }
    if (p == "/admin/cancel") {
        const std::string id = c.S.core.cancel_active();
        Value v = Value::object();
        v.set("cancelled", id.empty() ? Value() : Value(id));
        return (void)send_json(c, 200, v);
    }
    if (p == "/admin/reset-cache") {
        std::string msg;
        const bool ok = c.S.core.reset_cache(&msg);
        return (void)send_json(c, ok ? 200 : 409, msg_json(ok ? "ok" : "error", msg));
    }
    send_error(c, api_error(404, "unknown admin endpoint " + p, "not_found"));
}

// ---- routing ------------------------------------------------------------------------------------
void route(Ctx& c) {
    const ServeConfig cfg = c.S.core.config();
    http::Request& rq = c.rq;
    const std::string& p = rq.path;
    std::string origin;
    const bool origin_ok = origin_allowed(rq, cfg, &origin);
    if (!origin.empty() && origin_ok) {
        c.extra.emplace_back("access-control-allow-origin", origin);
        c.extra.emplace_back("vary", "Origin");
    }
    const bool admin = p == "/admin" || p.rfind("/admin/", 0) == 0;
    if (rq.method == "OPTIONS") {
        if (!origin_ok || origin.empty()) return (void)send(c, 403, "", nullptr);
        http::Headers more = {{"access-control-allow-methods", "GET, POST, PUT, HEAD, OPTIONS"},
                              {"access-control-allow-headers",
                               "authorization, content-type, x-api-key, x-nemo-admin, anthropic-version, anthropic-beta"},
                              {"access-control-max-age", "600"}};
        return (void)send(c, 204, "", nullptr, std::move(more));
    }
    if (p == "/health") {
        if (rq.method != "GET" && rq.method != "HEAD")
            return (void)send_error(c, api_error(405, "method not allowed", "method_not_allowed"));
        Value v = Value::object();
        v.set("status", "ok");
        v.set("state", state_name(c.S.core.state()));
        return (void)send_json(c, 200, v);
    }
    // DNS-rebinding / CSRF guard (design §5.3, §8): a browser page may not drive the server.
    if (!origin_ok)
        return (void)send_error(c, api_error(403, "origin '" + origin + "' is not allowed (network.cors_origins)", "forbidden_origin", "", "permission_error"));
    if ((admin || c.S.loopback_bind) && !host_allowed(rq, admin))
        return (void)send_error(c, api_error(403, "Host header must be 127.0.0.1 or localhost", "forbidden_host", "", "permission_error"));
    if (admin) {
        if (c.S.admin_token.empty())
            return (void)send_error(c, api_error(403, "admin API disabled (NEMO_ADMIN_TOKEN is not set)", "admin_disabled", "", "permission_error"));
        const std::string* t = rq.header("x-nemo-admin");
        if (!t || !ct_equal(*t, c.S.admin_token))
            return (void)send_error(c, api_error(401, "missing or wrong x-nemo-admin token", "invalid_admin_token", "", "authentication_error"));
        return handle_admin(c);
    }
    if (p == "/api/hello") {
        if (rq.method != "HEAD" && rq.method != "GET")
            return (void)send_error(c, api_error(405, "method not allowed", "method_not_allowed"));
        return (void)send(c, 200, "", nullptr);
    }
    const bool v1 = p == "/v1" || p.rfind("/v1/", 0) == 0;
    if (v1 && !api_key_ok(rq, cfg))
        return (void)send_error(c, api_error(401, "Incorrect API key provided", "invalid_api_key", "", "authentication_error"));
    if (p == "/v1/models") {
        if (rq.method != "GET" && rq.method != "HEAD")
            return (void)send_error(c, api_error(405, "method not allowed", "method_not_allowed"));
        return handle_models(c, "");
    }
    if (p.rfind("/v1/models/", 0) == 0 && (rq.method == "GET" || rq.method == "HEAD"))
        return handle_models(c, http::url_decode(p.substr(11)));
    if (p == "/v1/chat/completions" || p == "/v1/completions") {
        if (rq.method != "POST") return (void)send_error(c, api_error(405, "method not allowed; use POST", "method_not_allowed"));
        if (p == "/v1/chat/completions") return handle_chat(c);
        return handle_completion(c);
    }
    if (p == "/v1/messages" || p == "/v1/messages/count_tokens") {
        if (rq.method != "POST") return (void)send_error(c, api_error(405, "method not allowed; use POST", "method_not_allowed"));
        if (p == "/v1/messages") return handle_messages(c);
        return handle_count_tokens(c);
    }
    send_error(c, api_error(404, "Unknown route: " + rq.method + " " + p, "not_found"));
}

void serve_connection(Server* S, int fd, std::shared_ptr<std::atomic<bool>> done) {
    {
        http::Conn conn(fd);
        for (;;) {
            http::Request rq;
            const ServeConfig cfg = S->core.config();
            http::Limits lim;
            lim.max_body = size_t(cfg.max_body_mb) << 20;
            const int r = conn.read_request(rq, lim, S->stopping);
            if (r == http::Conn::kClosed) break;
            Ctx c{*S, conn, rq, "req_" + random_alnum(24), {}, true, anthropic_path(rq.path)};
            if (r != http::Conn::kOk) {
                c.keep_alive = false;
                rq.keep_alive = false;
                const std::string msg = http::reason_phrase(r);
                send_error(c, api_error(r, msg, r == 413 ? "request_too_large" : r == 431 ? "headers_too_large" : r == 408 ? "request_timeout" : "bad_request"));
                conn.linger_close(2000, size_t(16) << 20);
                break;
            }
            try {
                route(c);
            } catch (const std::exception& e) {
                c.keep_alive = false;
                send_error(c, api_error(500, std::string("internal error: ") + e.what(), "server_error", "", "server_error"));
            }
            if (!c.keep_alive || !rq.keep_alive || S->stopping.load() || conn.broken()) break;
        }
        conn.shutdown_rdwr();
        std::lock_guard<std::mutex> g(S->wmu);
        S->open_fds.erase(fd);
    }   // Conn closes the fd
    S->nconn.fetch_sub(1);
    done->store(true);
}

void acceptor(Server* S, int lfd) {
    while (!S->stopping.load()) {
        pollfd p{lfd, POLLIN, 0};
        const int pr = ::poll(&p, 1, 200);
        S->reap(false);
        if (pr <= 0) continue;
        const int fd = ::accept(lfd, nullptr, nullptr);
        if (fd < 0) continue;
        if (S->stopping.load()) {
            ::close(fd);
            break;
        }
        if (S->nconn.load() >= kMaxConnections) {
            // over the connection cap: answer 503 and close (bounded write; the socket is fresh)
            http::Conn c(fd);
            const std::string body = json::dump(openai_error(api_error(503, "too many connections", "too_many_connections")));
            c.write_all(http::head(503, {{"content-type", "application/json"}, {"retry-after", "1"}}, false, int64_t(body.size())) + body);
            continue;
        }
        S->nconn.fetch_add(1);
        auto done = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> g(S->wmu);
        S->open_fds.insert(fd);
        S->workers.push_back(Server::Worker{std::thread(serve_connection, S, fd, done), done});
    }
}

int usage_exit(app::Engine& E, const std::string& what, const std::vector<std::string>& args) {
    if (!E.o.log_file.empty()) {
        std::string err;
        Level lv = Level::Info;
        diag::parse_level(E.o.log_level, &lv);
        E.log.open(E.o.log_file, lv, args, &err);
    }
    std::fprintf(stderr, "nemo serve: %s\n(nemo serve --help for the options)\n", what.c_str());
    E.log.set_stderr_mirror(false);
    E.log.error("usage: " + what);
    E.status = "usage_error";
    E.error = what;
    E.exit_code = 2;
    E.o.cmd = "serve";
    app::write_summary(E);
    return 2;
}

}  // namespace

int serve_main(int argc, char** argv) {
    app::Engine E;
    const std::vector<std::string> args(argv, argv + argc);
    app::install_signals();
    app::g_cmd = "serve";
    ServeConfig cfg = serve_defaults();
    try {
        parse_serve_args(argc, argv, &cfg);
    } catch (const app::UsageError& e) {
        E.o = cfg.eng;
        if (std::string(e.what()) == "help") {
            std::fputs(kServeUsage, stdout);
            return 0;
        }
        return usage_exit(E, e.what(), args);
    }
    E.o = cfg.eng;
    E.o.cmd = "serve";
    if (!is_loopback_host(cfg.host) && cfg.api_key.empty())
        return usage_exit(E, "binding to " + cfg.host + " (not loopback) requires an API key (--api-key or NEMO_API_KEY)", args);
    Level lv = Level::Info;
    diag::parse_level(E.o.log_level, &lv);
    std::string err;
    if (!E.log.open(E.o.log_file, lv, args, &err)) {
        std::fprintf(stderr, "nemo: %s\n", err.c_str());
        E.status = "error";
        E.error = err;
        E.exit_code = 1;
        app::write_summary(E);
        return 1;
    }
    app::g_log_fd = E.log.fd();

    // Single instance (design §2 "Only one model in memory" (2)): the flock on server.lock is held
    // for the process lifetime; another live holder -> exit 4. Taken before the tokenizer / bind so
    // a second instance fails fast; the file names the holder (rewritten with the bound port).
    const std::string admin_env = std::getenv("NEMO_ADMIN_TOKEN") ? std::getenv("NEMO_ADMIN_TOKEN") : "";
    const int64_t started_at = int64_t(std::time(nullptr));
    ServerLock slock;
    {
        Value holder;
        const ServerLock::Result lr = slock.acquire(cfg.lock_file, &holder, &err);
        if (lr != ServerLock::kOk) {
            if (lr == ServerLock::kHeld) {
                const Value* hp = holder.is_object() ? holder.find("pid") : nullptr;
                const Value* pp = holder.is_object() ? holder.find("port") : nullptr;
                err = "another nemo serve is running (pid " + (hp && hp->is_integral() ? std::to_string(hp->as_int()) : std::string("?")) +
                      ", port " + (pp && pp->is_integral() ? std::to_string(pp->as_int()) : std::string("?")) + "; lock " +
                      cfg.lock_file + ")";
            } else {
                err = "server lock: " + err;
            }
            std::fprintf(stderr, "nemo serve: %s\n", err.c_str());
            E.status = "error";
            E.error = err;
            E.exit_code = lr == ServerLock::kHeld ? 4 : 1;
            E.log.error(err, diag::Json().str("lock_file", cfg.lock_file).b("held", lr == ServerLock::kHeld));
            return app::finish(E);
        }
        std::string werr;
        if (!slock.write(server_lock_json(int(getpid()), cfg.host, cfg.port, started_at, NEMO_VERSION, admin_env, NEMO_BUILD_ID), &werr))
            E.log.warn("server lock: " + werr);
    }
    // a second stop signal / a crash skips the teardown: still release the dev real-run lockdir
    app::g_signal_exit_hook = &DevLock::signal_cleanup;

    // Tokenizer + template: loaded once, kept across unload / reload (design §3).
    try {
        const std::string tk = E.o.tekken.empty() ? E.o.weights_dir + "/tekken.json" : E.o.tekken;
        E.phase("tokenizer");
        E.tok = std::make_shared<NemoTokenizer>(tk);
        chat::TemplateConfig tc;
        tc.default_reasoning_effort = cfg.gen.effort;
        tc.allowed_reasoning_efforts = {"low", "high", "max"};
        E.tmpl = std::make_shared<chat::ChatTemplate>(*E.tok, tc);
    } catch (const std::exception& e) {
        E.status = "error";
        E.error = std::string("tokenizer: ") + e.what();
        E.exit_code = 1;
        E.log.error(E.error);
        return app::finish(E);
    }

    Core core(cfg, E);
    core.tok = E.tok;
    core.tmpl = E.tmpl;
    // diag log -> /admin/logs ring + /admin/events (info and above; set before other threads log)
    E.log.set_sink(
        [&core](Level l, const char* ev, const std::string& line) {
            std::string clean = json::sanitize_utf8(line);
            const bool warn = l == Level::Warn || l == Level::Error;
            if (std::strcmp(ev, "token") != 0) {
                Value d;
                if (json::parse(clean, &d)) {
                    core.bus().publish(warn ? "warn" : "log", d);
                }
            }
            core.logs().push(std::move(clean));
        },
        Level::Info);
    // the sink refers to `core`: detach it before `core` goes away (E outlives both)
    struct SinkGuard {
        app::Engine& e;
        ~SinkGuard() { e.log.set_sink(nullptr, Level::Info); }
    } sink_guard{E};

    http::Listener L;
    const int e = L.bind_listen(cfg.host, cfg.port, &err);
    if (e != 0) {
        const bool in_use = e == EADDRINUSE;
        std::fprintf(stderr, "nemo serve: %s\n", err.c_str());
        E.status = "error";
        E.error = err;
        E.exit_code = in_use ? 3 : 1;
        E.log.error(err, diag::Json().str("host", cfg.host).i64("port", cfg.port).b("port_in_use", in_use));
        return app::finish(E);
    }
    core.set_listen(cfg.host, L.port());
    {
        std::string werr;
        if (!slock.write(server_lock_json(int(getpid()), cfg.host, L.port(), started_at, NEMO_VERSION, admin_env, NEMO_BUILD_ID), &werr))
            E.log.warn("server lock: " + werr);
    }
    E.log.emit(Level::Info, "listening", diag::Json().str("host", cfg.host).i64("port", L.port()).b("admin", std::getenv("NEMO_ADMIN_TOKEN") != nullptr)
                                              .b("api_key", !cfg.api_key.empty()).str("lock_file", cfg.lock_file)
                                              .num("idle_min", cfg.idle_min).b("autoload", cfg.autoload)
                                              .b("on_memory_pressure", cfg.on_memory_pressure).i64("slots", cfg.slots)
                                              .b("respect_dev_lock", cfg.respect_dev_lock).str("dev_lock_dir", cfg.dev_lock_dir));
    std::printf("{\"ev\":\"listening\",\"host\":%s,\"port\":%d,\"pid\":%d}\n", json::quote(cfg.host).c_str(), L.port(), int(getpid()));
    std::fflush(stdout);

    Server S(core, E);
    if (const char* t = std::getenv("NEMO_ADMIN_TOKEN")) S.admin_token = t;
    S.loopback_bind = is_loopback_host(cfg.host);
    if (const char* k = std::getenv("NEMO_SERVE_KEEPALIVE_MS")) {   // tests: shorter keep-alive interval
        const int v = std::atoi(k);
        if (v >= 50) S.keepalive_ms = v;
    }
    E.phase("serve");
    core.start(cfg.load_on_start != "lazy");
    std::thread acc(acceptor, &S, L.fd());

    while (app::g_stop.load() == 0 && !g_shutdown_req.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        core.tick();
    }
    const char* trigger = app::g_stop.load() ? "signal" : "admin";
    E.log.emit(Level::Info, "shutdown", diag::Json().str("trigger", trigger));
    // stop accepting, cancel the in-flight generation (terminal SSE frame), fail the queue
    S.stopping.store(true);
    acc.join();
    L.close();
    core.stop();
    // let connection threads write their terminal frames, then force the rest closed
    const Clock::time_point t0 = Clock::now();
    while (S.nconn.load() > 0 && ms_since(t0) < 3000) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    S.shutdown_open_fds();
    S.reap(true);
    // a graceful stop is a normal exit for a server (design §2): status ok, snapshot saved
    E.status = "ok";
    E.exit_code = 0;
    E.phase("exit");
    return app::finish(E);
}

}  // namespace server
}  // namespace nemo
