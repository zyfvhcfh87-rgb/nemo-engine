#include "server/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>

namespace nemo {
namespace server {

using json::Value;

const char* const kCanonicalModel = "nemochonk-nano";

const char* const kServeUsage =
    "usage: nemo serve --weights-dir DIR [options]\n"
    "  OpenAI-compatible API (/v1/models, /v1/chat/completions, /v1/completions), Anthropic-compatible API\n"
    "  (/v1/messages, /v1/messages/count_tokens; e.g. ANTHROPIC_BASE_URL=http://127.0.0.1:6366) and the admin\n"
    "  API (/admin/*) on one port. Tool calling on both APIs (tools / tool_choice auto|none; required / any /\n"
    "  a named tool -> 400: no constrained decoding). Prints {\"ev\":\"listening\",...} on stdout once bound;\n"
    "  the last stdout line is the exit summary. Exit codes: 0 ok (SIGTERM / SIGINT / POST /admin/shutdown),\n"
    "  1 error, 2 usage, 3 port in use.\n"
    "serve options (precedence: flags > --config file > defaults):\n"
    "  --config PATH              config.json (design shape: network.* model.* gen.* reasoning.* idle.* app.*)\n"
    "  --host H                   bind address (default 127.0.0.1)\n"
    "  --port P                   TCP port (default 6366; 0 = any free port, reported in the listening line)\n"
    "  --queue N                  queued requests beyond the active one before 429 (Anthropic: 529) (default 4)\n"
    "  --max-body-mb N            request body cap, MiB (default 64; larger -> 413)\n"
    "  --api-key KEY              require Authorization: Bearer KEY or x-api-key: KEY on /v1/* (default off;\n"
    "                             env NEMO_API_KEY works too and keeps the key out of argv)\n"
    "  --max-tokens N             default max_tokens per request (default 4096; clamped to the context)\n"
    "  --reasoning-effort E       default effort low|high|max (default high)\n"
    "  --reasoning-history H      splice (re-insert the server's own reasoning of the last turn: prefix-cache\n"
    "                             hit) | verbatim (default splice)\n"
    "  --reasoning-expose X       separate (reasoning_content) | inline (<think>..</think> in content) | hidden\n"
    "                             (Anthropic: thinking blocks when thinking is enabled / adaptive, never if hidden)\n"
    "  --sampling-policy P        client (request sampling overrides the defaults) | force (default client)\n"
    "  --accept-any-model on|off  any model name maps to the model (default on; off -> 404 model_not_found)\n"
    "  --alias NAME               extra model alias (repeatable; canonical nemochonk-nano + mistral-5-nano, nemo)\n"
    "  --cors-origin O            allowed browser Origin (repeatable; default none = no CORS headers)\n"
    "  --load-on-start eager|lazy load the model at startup (default eager) or on POST /admin/load\n"
    "  --idle-min N --autoload on|off   accepted; the idle-unload timer is not implemented yet (P4)\n"
    "engine options: the common options of `nemo help` with the same meaning; serve defaults differ:\n"
    "  --backend metal  --ctx 1048576  --arena-mb auto (min(24 GiB, 60% RAM - dense - planned KV), floor 8 GiB)\n"
    "  --temp 1.0 --top-p 1.0 --min-p 0.005 --seed (random per request unless set)\n"
    "admin: env NEMO_ADMIN_TOKEN enables /admin/* (header x-nemo-admin: TOKEN; Host must be 127.0.0.1/localhost).\n";

std::string expand_home(const std::string& p) {
    if (p.size() >= 1 && p[0] == '~' && (p.size() == 1 || p[1] == '/')) {
        const char* h = std::getenv("HOME");
        if (h) return std::string(h) + p.substr(1);
    }
    return p;
}

ServeConfig serve_defaults() {
    ServeConfig c;
    c.eng.cmd = "serve";
    c.eng.backend = "metal";
    c.eng.ctx = 1048576;
    c.eng.reasoning_effort = "high";
    c.gen = GenDefaults{};
    return c;
}

std::vector<std::string> ServeConfig::model_ids() const {
    std::vector<std::string> v{kCanonicalModel};
    for (const std::string& a : aliases)
        if (std::find(v.begin(), v.end(), a) == v.end()) v.push_back(a);
    return v;
}

bool ServeConfig::known_model(const std::string& m) const {
    if (m.empty() || accept_any_model) return true;
    const std::vector<std::string> ids = model_ids();
    return std::find(ids.begin(), ids.end(), m) != ids.end();
}

int64_t auto_arena_mb(const std::string& weights_dir, int64_t ctx) {
    const double gib = double(1ull << 30);
    const uint64_t ram = app::sysctl_u64("hw.memsize");
    if (!ram) return 24576;
    const double dense = double(app::file_size(weights_dir + "/dense.bin"));
    const double planned = double(ctx) * 5940.0 + 60.0 * double(1 << 20);   // KV + indexer + MTP rows, GDP
    double a = std::floor((0.60 * double(ram) - dense - planned) / gib);
    a = std::max(8.0, std::min(24.0, a));
    return int64_t(a) * 1024;
}

// ---- config document ---------------------------------------------------------------
namespace {

struct Doc {
    ConfigReport* r;
    void err(const std::string& k, const std::string& m) { r->errors.emplace_back(k, m); }
    const Value* section(const Value& doc, const char* name) {
        const Value* v = doc.find(name);
        if (!v || v->is_null()) return nullptr;
        if (!v->is_object()) {
            err(name, "must be an object");
            return nullptr;
        }
        return v;
    }
    template <class F>
    void field(const Value* sec, const std::string& prefix, const char* key, F&& f) {
        if (!sec) return;
        const Value* v = sec->find(key);
        if (!v) return;
        const std::string k = prefix + "." + key;
        std::string m;
        if (!f(*v, &m)) err(k, m);
    }
};

std::function<bool(const Value&, std::string*)> int_in(int64_t lo, int64_t hi, std::function<void(int64_t)> set) {
    return [lo, hi, set](const Value& v, std::string* m) {
        if (!v.is_integral()) { *m = "must be an integer"; return false; }
        const int64_t x = v.as_int();
        if (x < lo || x > hi) { *m = "must be in " + std::to_string(lo) + ".." + std::to_string(hi); return false; }
        set(x);
        return true;
    };
}
std::function<bool(const Value&, std::string*)> boolean(std::function<void(bool)> set) {
    return [set](const Value& v, std::string* m) {
        if (!v.is_bool()) { *m = "must be true or false"; return false; }
        set(v.as_bool());
        return true;
    };
}
std::function<bool(const Value&, std::string*)> one_of(std::vector<std::string> allowed, std::function<void(const std::string&)> set) {
    return [allowed, set](const Value& v, std::string* m) {
        std::string list;
        for (const std::string& a : allowed) list += (list.empty() ? "" : "|") + a;
        if (!v.is_string() || std::find(allowed.begin(), allowed.end(), v.as_string()) == allowed.end()) {
            *m = "must be one of " + list;
            return false;
        }
        set(v.as_string());
        return true;
    };
}
std::function<bool(const Value&, std::string*)> string_list(size_t max_n, std::function<void(std::vector<std::string>)> set) {
    return [max_n, set](const Value& v, std::string* m) {
        if (!v.is_array()) { *m = "must be an array of strings"; return false; }
        if (v.items().size() > max_n) { *m = "at most " + std::to_string(max_n) + " entries"; return false; }
        std::vector<std::string> out;
        for (const Value& x : v.items()) {
            if (!x.is_string()) { *m = "must be an array of strings"; return false; }
            out.push_back(x.as_string());
        }
        set(std::move(out));
        return true;
    };
}

}  // namespace

json::Value ConfigReport::to_json() const {
    Value o = Value::object();
    auto arr = [](const std::vector<std::string>& v) {
        Value a = Value::array();
        for (const std::string& s : v) a.push(s);
        return a;
    };
    o.set("applied", arr(applied));
    o.set("needs_reload", arr(needs_reload));
    o.set("needs_restart", arr(needs_restart));
    Value e = Value::array();
    for (const auto& kv : errors) {
        Value x = Value::object();
        x.set("key", kv.first);
        x.set("message", kv.second);
        e.push(std::move(x));
    }
    o.set("errors", std::move(e));
    return o;
}

ConfigReport apply_config_doc(const json::Value& doc, ServeConfig* c) {
    ConfigReport r;
    Doc d{&r};
    if (!doc.is_object()) {
        d.err("", "the configuration must be a JSON object");
        return r;
    }
    if (const Value* net = d.section(doc, "network")) {
        d.field(net, "network", "host", [c](const Value& v, std::string* m) {
            if (!v.is_string() || v.as_string().empty()) { *m = "must be a non-empty string"; return false; }
            c->host = v.as_string();
            return true;
        });
        d.field(net, "network", "port", int_in(1024, 65535, [c](int64_t x) { c->port = int(x); }));
        d.field(net, "network", "api_key_enabled", boolean([](bool) {}));   // the key itself: env only
        d.field(net, "network", "cors_origins", string_list(64, [c](std::vector<std::string> v) { c->cors_origins = std::move(v); }));
        d.field(net, "network", "max_body_mb", int_in(1, 512, [c](int64_t x) { c->max_body_mb = x; }));
        d.field(net, "network", "queue_depth", int_in(0, 16, [c](int64_t x) { c->queue = int(x); }));
    }
    if (const Value* mo = d.section(doc, "model")) {
        d.field(mo, "model", "weights_dir", [c](const Value& v, std::string* m) {
            if (!v.is_string() || v.as_string().empty()) { *m = "must be a non-empty string"; return false; }
            c->eng.weights_dir = expand_home(v.as_string());
            return true;
        });
        d.field(mo, "model", "backend", one_of({"metal", "cpu"}, [c](const std::string& s) { c->eng.backend = s; }));
        d.field(mo, "model", "ctx", int_in(2048, 1048576, [c](int64_t x) { c->eng.ctx = x; }));
        d.field(mo, "model", "arena_mb", [c](const Value& v, std::string* m) {
            if (v.is_string() && v.as_string() == "auto") {
                c->arena_auto = true;
                return true;
            }
            if (!v.is_integral() || v.as_int() < 8192 || v.as_int() > 24576) {
                *m = "must be \"auto\" or an integer in 8192..24576";
                return false;
            }
            c->arena_auto = false;
            c->eng.arena_mb = v.as_int();
            return true;
        });
        d.field(mo, "model", "dense", one_of({"int8", "bf16"}, [c](const std::string& s) { c->eng.dense = s; }));
        d.field(mo, "model", "lm_head", one_of({"int8", "bf16"}, [c](const std::string& s) { c->eng.lm_head = s; }));
        d.field(mo, "model", "spec", one_of({"off", "auto", "mtp", "lookup"}, [c](const std::string& s) { c->eng.spec = s; }));
        d.field(mo, "model", "chunk", int_in(16, 256, [c](int64_t x) { c->eng.chunk = int(x); }));
        d.field(mo, "model", "warm_start", boolean([c](bool b) { c->eng.arena_warm = b; }));
        d.field(mo, "model", "slots", [](const Value& v, std::string* m) {
            if (!v.is_integral() || v.as_int() != 1) { *m = "only 1 slot is supported (2 slots land in P4)"; return false; }
            return true;
        });
        d.field(mo, "model", "aliases", string_list(32, [c](std::vector<std::string> v) { c->aliases = std::move(v); }));
        d.field(mo, "model", "accept_any_model_name", boolean([c](bool b) { c->accept_any_model = b; }));
        if (const Value* adv = mo->find("advanced")) {
            if (!adv->is_object()) {
                d.err("model.advanced", "must be an object");
            } else {
                d.field(adv, "model.advanced", "io_threads", int_in(0, 64, [c](int64_t x) { c->eng.io_threads = int(x); }));
                d.field(adv, "model.advanced", "prefetch", boolean([c](bool b) { c->eng.prefetch = b; }));
                d.field(adv, "model.advanced", "prefetch_depth", int_in(1, 2, [c](int64_t x) { c->eng.prefetch_depth = int(x); }));
                d.field(adv, "model.advanced", "prefetch_width", int_in(0, 512, [c](int64_t x) { c->eng.prefetch_width = int(x); }));
                d.field(adv, "model.advanced", "dense_skip", [c](const Value& v, std::string* m) {
                    if (!v.is_string()) { *m = "must be a string"; return false; }
                    c->eng.dense_skip = v.as_string();
                    return true;
                });
            }
        }
    }
    if (const Value* g = d.section(doc, "gen")) {
        auto num = [](double lo, double hi, bool lo_in, bool hi_in, std::function<void(double)> set) {
            return [=](const Value& v, std::string* m) {
                if (!v.is_number()) { *m = "must be a number"; return false; }
                const double x = v.as_number();
                if ((lo_in ? x < lo : x <= lo) || (hi_in ? x > hi : x >= hi)) { *m = "out of range"; return false; }
                set(x);
                return true;
            };
        };
        d.field(g, "gen", "temperature", num(0, 2, true, true, [c](double x) { c->gen.temperature = x; }));
        d.field(g, "gen", "top_p", num(0, 1, false, true, [c](double x) { c->gen.top_p = x; }));
        d.field(g, "gen", "min_p", num(0, 1, true, false, [c](double x) { c->gen.min_p = x; }));
        d.field(g, "gen", "seed", [c](const Value& v, std::string* m) {
            if (v.is_null()) {
                c->gen.seed_set = false;
                return true;
            }
            if (!v.is_integral() || v.as_int() < 0) { *m = "must be null or a non-negative integer"; return false; }
            c->gen.seed_set = true;
            c->gen.seed = uint64_t(v.as_int());
            return true;
        });
        d.field(g, "gen", "max_tokens_default", int_in(1, 1048576, [c](int64_t x) { c->gen.max_tokens = x; }));
        d.field(g, "gen", "stop", string_list(8, [c](std::vector<std::string> v) { c->gen.stop = std::move(v); }));
        d.field(g, "gen", "sampling_policy", one_of({"client", "force"}, [c](const std::string& s) { c->gen.force_sampling = s == "force"; }));
    }
    if (const Value* re = d.section(doc, "reasoning")) {
        d.field(re, "reasoning", "default", one_of({"low", "high", "max"}, [c](const std::string& s) { c->gen.effort = s; }));
        d.field(re, "reasoning", "policy", one_of({"client", "force"}, [c](const std::string& s) { c->gen.force_effort = s == "force"; }));
        d.field(re, "reasoning", "expose", one_of({"separate", "inline", "hidden"}, [c](const std::string& s) { c->expose = s; }));
        d.field(re, "reasoning", "history", one_of({"splice", "verbatim"}, [c](const std::string& s) { c->history = s; }));
    }
    if (const Value* id = d.section(doc, "idle")) {
        d.field(id, "idle", "minutes", int_in(0, 720, [c](int64_t x) { c->idle_min = int(x); }));
        d.field(id, "idle", "autoload", boolean([c](bool b) { c->autoload = b; }));
        d.field(id, "idle", "load_on_start", one_of({"eager", "lazy"}, [c](const std::string& s) { c->load_on_start = s; }));
        d.field(id, "idle", "on_memory_pressure", boolean([](bool) {}));
    }
    if (const Value* ap = d.section(doc, "app")) {
        d.field(ap, "app", "log_level", one_of({"warn", "info", "debug"}, [c](const std::string& s) { c->eng.log_level = s; }));
    }
    // gen.max_tokens_default > model.ctx is fine: every request is clamped to ctx - prompt - 9
    if (r.errors.empty()) c->doc = doc;
    return r;
}

// Effective configuration (design §4 shape), merged over the last document so unknown keys stay.
json::Value config_json(const ServeConfig& c) {
    Value o = c.doc.is_object() ? c.doc : Value::object();
    auto sec = [&o](const char* name) -> Value& {
        Value* v = o.find(name);
        if (!v || !v->is_object()) return o.set(name, Value::object());
        return *v;
    };
    auto strs = [](const std::vector<std::string>& v) {
        Value a = Value::array();
        for (const std::string& s : v) a.push(s);
        return a;
    };
    if (!o.find("version")) o.set("version", 1);
    Value& net = sec("network");
    net.set("host", c.host);
    net.set("port", int64_t(c.port));
    net.set("api_key_enabled", !c.api_key.empty());
    net.set("cors_origins", strs(c.cors_origins));
    net.set("max_body_mb", c.max_body_mb);
    net.set("queue_depth", int64_t(c.queue));
    Value& mo = sec("model");
    mo.set("weights_dir", c.eng.weights_dir);
    mo.set("backend", c.eng.backend);
    mo.set("ctx", c.eng.ctx);
    mo.set("arena_mb", c.arena_auto ? Value("auto") : Value(c.eng.arena_mb));
    mo.set("dense", c.eng.dense);
    mo.set("lm_head", c.eng.lm_head);
    mo.set("spec", c.eng.spec.empty() ? std::string("off") : c.eng.spec);
    mo.set("chunk", int64_t(c.eng.chunk));
    mo.set("warm_start", c.eng.arena_warm);
    mo.set("slots", 1);
    mo.set("aliases", strs(c.aliases));
    mo.set("accept_any_model_name", c.accept_any_model);
    Value* adv = mo.find("advanced");
    if (!adv || !adv->is_object()) adv = &mo.set("advanced", Value::object());
    adv->set("io_threads", int64_t(c.eng.io_threads));
    adv->set("prefetch", c.eng.prefetch);
    adv->set("prefetch_depth", int64_t(c.eng.prefetch_depth));
    adv->set("prefetch_width", int64_t(c.eng.prefetch_width));
    adv->set("dense_skip", c.eng.dense_skip);
    Value& g = sec("gen");
    g.set("temperature", c.gen.temperature);
    g.set("top_p", c.gen.top_p);
    g.set("min_p", c.gen.min_p);
    g.set("seed", c.gen.seed_set ? Value(c.gen.seed) : Value());
    g.set("max_tokens_default", c.gen.max_tokens);
    g.set("stop", strs(c.gen.stop));
    g.set("sampling_policy", c.gen.force_sampling ? "force" : "client");
    Value& re = sec("reasoning");
    re.set("default", c.gen.effort);
    re.set("policy", c.gen.force_effort ? "force" : "client");
    re.set("expose", c.expose);
    re.set("history", c.history);
    Value& id = sec("idle");
    id.set("minutes", int64_t(c.idle_min));
    id.set("autoload", c.autoload);
    id.set("load_on_start", c.load_on_start);
    Value& ap = sec("app");
    ap.set("log_level", c.eng.log_level);
    return o;
}

static void flatten(const Value& v, const std::string& prefix, std::map<std::string, std::string>* out) {
    if (v.is_object()) {
        for (const auto& m : v.members()) flatten(m.second, prefix.empty() ? m.first : prefix + "." + m.first, out);
        return;
    }
    (*out)[prefix] = json::dump(v);
}

static int tier_of(const std::string& k) {   // 0 live, 1 reload, 2 restart, -1 not reported
    if (k.compare(0, 6, "model.") == 0) return 1;
    if (k == "network.host" || k == "network.port" || k == "network.api_key_enabled" || k.compare(0, 4, "app.") == 0) return 2;
    if (k.compare(0, 8, "network.") == 0 || k.compare(0, 4, "gen.") == 0 || k.compare(0, 10, "reasoning.") == 0 ||
        k.compare(0, 5, "idle.") == 0)
        return 0;
    return -1;
}

ConfigReport put_config(const json::Value& doc, ServeConfig* cur, ServeConfig* next) {
    ServeConfig n = *cur;
    ConfigReport r = apply_config_doc(doc, &n);
    if (!r.errors.empty()) return r;
    std::map<std::string, std::string> a, b;
    flatten(config_json(*cur), "", &a);
    flatten(config_json(n), "", &b);
    for (const auto& kv : b) {
        const auto it = a.find(kv.first);
        if (it != a.end() && it->second == kv.second) continue;
        switch (tier_of(kv.first)) {
            case 0: r.applied.push_back(kv.first); break;
            case 1: r.needs_reload.push_back(kv.first); break;
            case 2: r.needs_restart.push_back(kv.first); break;
            default: break;
        }
    }
    // live fields take effect now
    cur->gen = n.gen;
    cur->expose = n.expose;
    cur->history = n.history;
    cur->cors_origins = n.cors_origins;
    cur->max_body_mb = n.max_body_mb;
    cur->queue = n.queue;
    cur->idle_min = n.idle_min;
    cur->autoload = n.autoload;
    cur->load_on_start = n.load_on_start;
    cur->doc = n.doc;
    if (next) *next = std::move(n);
    return r;
}

// ---- argv --------------------------------------------------------------------------
void parse_serve_args(int argc, char** argv, ServeConfig* c) {
    *c = serve_defaults();
    // pass 1: --config (flags override it)
    for (int i = 2; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--config") c->config_path = argv[i + 1];
    // log flags first, so a config error can still be logged
    for (int i = 2; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--log-file") c->eng.log_file = argv[i + 1];
        else if (a == "--log-level") c->eng.log_level = argv[i + 1];
        else if (a == "--summary-file") c->eng.summary_file = argv[i + 1];
    }
    if (!c->config_path.empty()) {
        std::ifstream in(expand_home(c->config_path), std::ios::binary);
        if (!in) throw app::UsageError("--config: cannot read " + c->config_path);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        Value doc;
        std::string err;
        if (!json::parse(text, &doc, &err)) throw app::UsageError("--config " + c->config_path + ": " + err);
        const ConfigReport r = apply_config_doc(doc, c);
        if (!r.errors.empty())
            throw app::UsageError("--config " + c->config_path + ": " + r.errors[0].first + ": " + r.errors[0].second);
    }
    std::set<std::string> seen;
    std::map<std::string, std::string> raw;
    std::vector<std::string> deferred;
    bool aliases_from_flags = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw app::UsageError("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--config") val();
            else if (a == "--help" || a == "-h") throw app::UsageError("help");
            else if (a == "--host") c->host = val();
            else if (a == "--port") {
                const int64_t p = app::to_i64(a, val());
                if (p < 0 || p > 65535) throw app::UsageError("--port must be 0..65535");
                c->port = int(p);
            } else if (a == "--queue") {
                const int64_t q = app::to_i64(a, val());
                if (q < 0 || q > 64) throw app::UsageError("--queue must be 0..64");
                c->queue = int(q);
            } else if (a == "--max-body-mb") {
                const int64_t m = app::to_i64(a, val());
                if (m < 1 || m > 4096) throw app::UsageError("--max-body-mb must be 1..4096");
                c->max_body_mb = m;
            } else if (a == "--api-key") c->api_key = val();
            else if (a == "--max-tokens") {
                const int64_t m = app::to_i64(a, val());
                if (m < 1) throw app::UsageError("--max-tokens must be >= 1");
                c->gen.max_tokens = m;
            } else if (a == "--reasoning-effort") {
                const std::string e = val();
                if (e != "low" && e != "high" && e != "max") throw app::UsageError("--reasoning-effort must be low, high or max");
                c->gen.effort = e;
                c->eng.reasoning_effort = e;
            } else if (a == "--reasoning-history") {
                const std::string h = val();
                if (h != "splice" && h != "verbatim") throw app::UsageError("--reasoning-history must be splice or verbatim");
                c->history = h;
            } else if (a == "--reasoning-expose") {
                const std::string x = val();
                if (x != "separate" && x != "inline" && x != "hidden")
                    throw app::UsageError("--reasoning-expose must be separate, inline or hidden");
                c->expose = x;
            } else if (a == "--sampling-policy") {
                const std::string x = val();
                if (x != "client" && x != "force") throw app::UsageError("--sampling-policy must be client or force");
                c->gen.force_sampling = x == "force";
            } else if (a == "--accept-any-model") c->accept_any_model = app::on_off(a, val());
            else if (a == "--alias") {
                if (!aliases_from_flags) c->aliases.clear();
                aliases_from_flags = true;
                c->aliases.push_back(val());
            } else if (a == "--cors-origin") c->cors_origins.push_back(val());
            else if (a == "--load-on-start") {
                const std::string x = val();
                if (x != "eager" && x != "lazy") throw app::UsageError("--load-on-start must be eager or lazy");
                c->load_on_start = x;
            } else if (a == "--idle-min") {
                const int64_t m = app::to_i64(a, val());
                if (m < 0 || m > 720) throw app::UsageError("--idle-min must be 0..720");
                c->idle_min = int(m);
            } else if (a == "--autoload") c->autoload = app::on_off(a, val());
            else if (a == "--arena-mb") {
                const std::string v = val();
                if (v == "auto") {
                    c->arena_auto = true;
                } else {
                    c->eng.arena_mb = app::to_i64(a, v);
                    c->arena_auto = false;
                }
            } else {
                std::string raw_val;
                const std::function<std::string()> val_keep = [&]() { return raw_val = val(); };
                if (app::parse_common_option(a, val_keep, c->eng)) {
                    seen.insert(a);
                    raw[a] = raw_val;
                } else {
                    deferred.push_back("unknown option '" + a + "'");
                }
                continue;
            }
        } catch (const app::UsageError& e) {
            if (std::string(e.what()) == "help") throw;
            deferred.push_back(e.what());
        }
    }
    diag::Level lv;
    if (!diag::parse_level(c->eng.log_level, &lv)) {
        deferred.push_back("bad --log-level '" + c->eng.log_level + "'");
        c->eng.log_level = "info";
    }
    if (!deferred.empty()) throw app::UsageError(deferred.front());
    // sampling flags: the decimal value as given (Opts keeps float)
    if (seen.count("--temp")) c->gen.temperature = app::to_f64("--temp", raw["--temp"]);
    if (seen.count("--top-p")) c->gen.top_p = app::to_f64("--top-p", raw["--top-p"]);
    if (seen.count("--min-p")) c->gen.min_p = app::to_f64("--min-p", raw["--min-p"]);
    if (seen.count("--seed")) {
        c->gen.seed_set = true;
        c->gen.seed = c->eng.seed;
    }
    if (c->api_key.empty())
        if (const char* k = std::getenv("NEMO_API_KEY")) c->api_key = k;
    c->eng.cmd = "serve";
    c->eng.weights_dir = expand_home(c->eng.weights_dir);
    app::validate_opts(c->eng);
    if (c->gen.temperature < 0 || c->gen.temperature > 2) throw app::UsageError("--temp must be 0..2");
    if (!(c->gen.top_p > 0 && c->gen.top_p <= 1)) throw app::UsageError("--top-p must be in (0, 1]");
    if (c->gen.min_p < 0 || c->gen.min_p >= 1) throw app::UsageError("--min-p must be in [0, 1)");
    if (c->host.empty()) throw app::UsageError("--host must not be empty");
}

}  // namespace server
}  // namespace nemo
