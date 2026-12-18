#include "server/core.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "server/sse.hpp"

#ifndef NEMO_BUILD_ID
#define NEMO_BUILD_ID "dev"
#endif

namespace nemo {
namespace server {

using json::Value;
using diag::Level;

const char* state_name(State s) {
    switch (s) {
        case State::Unloaded: return "unloaded";
        case State::Loading: return "loading";
        case State::Ready: return "ready";
        case State::Busy: return "busy";
        case State::Unloading: return "unloading";
        case State::Stopping: return "stopping";
        case State::Error: return "error";
    }
    return "?";
}

// ---- EventBus ------------------------------------------------------------------------
std::shared_ptr<EventBus::Sub> EventBus::subscribe() {
    auto s = std::make_shared<Sub>();
    std::lock_guard<std::mutex> g(mu_);
    if (closed_) s->overflow = true;
    subs_.push_back(s);
    return s;
}

void EventBus::unsubscribe(const std::shared_ptr<Sub>& s) {
    std::lock_guard<std::mutex> g(mu_);
    subs_.erase(std::remove(subs_.begin(), subs_.end(), s), subs_.end());
}

void EventBus::publish(const char* event, const Value& data) {
    const std::string frame = sse_event(event, json::dump(data));
    std::lock_guard<std::mutex> g(mu_);
    if (subs_.empty()) return;
    for (auto& s : subs_) {
        if (s->overflow) continue;
        if (s->q.size() >= 4096) {
            s->overflow = true;
            s->q.clear();
            continue;
        }
        s->q.push_back(frame);
    }
    cv_.notify_all();
}

std::vector<std::string> EventBus::wait(const std::shared_ptr<Sub>& s, int timeout_ms, bool* gone) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !s->q.empty() || s->overflow || closed_; });
    std::vector<std::string> out(s->q.begin(), s->q.end());
    s->q.clear();
    *gone = s->overflow || closed_;
    return out;
}

void EventBus::close() {
    std::lock_guard<std::mutex> g(mu_);
    closed_ = true;
    cv_.notify_all();
}

size_t EventBus::subscribers() const {
    std::lock_guard<std::mutex> g(mu_);
    return subs_.size();
}

// ---- LogRing ---------------------------------------------------------------------------
void LogRing::push(std::string line) {
    std::lock_guard<std::mutex> g(mu_);
    q_.push_back(std::move(line));
    while (q_.size() > cap_) q_.pop_front();
}

std::vector<std::string> LogRing::tail(size_t n) const {
    std::lock_guard<std::mutex> g(mu_);
    n = std::min(n, q_.size());
    return std::vector<std::string>(q_.end() - std::ptrdiff_t(n), q_.end());
}

// ---- Core -------------------------------------------------------------------------------
namespace {
std::atomic<Job*> g_active_job{nullptr};
const char* phase_name(int p) {
    return p == Job::kQueued ? "queued" : p == Job::kPrefill ? "prefill" : p == Job::kGenerating ? "generating" : "done";
}
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

Core::Core(ServeConfig cfg, app::Engine& E) : E_(E), session_(E), cfg_(cfg), next_(std::move(cfg)) {}

Core::~Core() { stop(); }

ServeConfig Core::config() const {
    std::lock_guard<std::mutex> g(mu_);
    return cfg_;
}

ConfigReport Core::put_config(const Value& doc) {
    std::lock_guard<std::mutex> g(mu_);
    ServeConfig n;
    ConfigReport r = server::put_config(doc, &cfg_, &n);
    if (r.errors.empty()) {
        next_ = std::move(n);
        pending_reload_ = r.needs_reload;
        pending_restart_ = r.needs_restart;
        if (!r.applied.empty()) session_.clear_record();   // harmless; keeps splice honest after policy changes
    }
    return r;
}

void Core::set_listen(const std::string& host, int port) {
    std::lock_guard<std::mutex> g(mu_);
    listen_host_ = host;
    listen_port_ = port;
}

void Core::set_state(State s, const char* reason) {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (state_ == s && reason_ == (reason ? reason : "")) return;
        state_ = s;
        reason_ = reason ? reason : "";
    }
    Value d = Value::object();
    d.set("state", state_name(s));
    d.set("reason", reason && *reason ? Value(reason) : Value());
    bus_.publish("state", d);
    // lifecycle line on stdout for the supervising GUI (the summary JSON stays the last line);
    // the per-request busy <-> ready toggles are not lifecycle events
    if (s != State::Busy) {
        std::lock_guard<std::mutex> g(mu_);
        if (printed_ != int(s)) {
            printed_ = int(s);
            std::printf("{\"ev\":\"state\",\"state\":\"%s\"}\n", state_name(s));
            std::fflush(stdout);
        }
    }
}

void Core::start(bool load_now) {
    // engine hooks (engine thread only)
    E_.stop_pred = &Session::stop_predicate;
    E_.on_forward_end = [](int, int64_t pos) {
        if (Job* j = g_active_job.load())
            if (j->phase.load() == Job::kPrefill) j->prefill_pos.store(pos);
    };
    E_.on_load_phase = [this](const char* phase, double at_ms, double ms) {
        Value d = Value::object();
        d.set("phase", phase);
        d.set("at_ms", at_ms);
        d.set("ms", ms);
        bus_.publish("load_phase", d);
    };
    E_.token_level = Level::Debug;   // design §2 Logging: per-step token events are debug in serve
    {
        std::lock_guard<std::mutex> g(mu_);
        want_load_ = load_now;
    }
    if (load_now) set_state(State::Loading, nullptr);
    else set_state(State::Unloaded, "startup");
    th_ = std::thread([this] { engine_main(); });
}

void Core::stop() {
    if (!th_.joinable()) return;
    {
        std::lock_guard<std::mutex> g(mu_);
        stopping_.store(true);
        if (active_) active_->request_cancel(Job::kShutdown);
        cv_.notify_all();
    }
    th_.join();
    bus_.close();
}

Core::Admit Core::submit(const std::shared_ptr<Job>& j, int* ahead) {
    std::lock_guard<std::mutex> g(mu_);
    if (stopping_.load() || state_ == State::Stopping) return kStopping;
    if (!(state_ == State::Ready || state_ == State::Busy || state_ == State::Loading)) return kNotLoaded;
    if (want_unload_) return kNotLoaded;
    const int depth = int(queue_.size());
    // --queue = how many requests may wait behind the active one (0: only an idle engine accepts)
    const bool idle = !active_ && queue_.empty() && state_ == State::Ready;
    if (!idle && depth >= cfg_.queue) return kFull;
    *ahead = depth + (active_ ? 1 : 0);
    queue_.push_back(j);
    cv_.notify_all();
    return kAdmitted;
}

bool Core::withdraw(const std::shared_ptr<Job>& j) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = std::find(queue_.begin(), queue_.end(), j);
    if (it == queue_.end()) return false;
    queue_.erase(it);
    return true;
}

int Core::queued() const {
    std::lock_guard<std::mutex> g(mu_);
    return int(queue_.size());
}

int Core::request_load(std::string* msg) {
    std::lock_guard<std::mutex> g(mu_);
    if (stopping_.load()) {
        *msg = "server is stopping";
        return 409;
    }
    if (state_ == State::Ready || state_ == State::Busy) {
        *msg = "already loaded";
        return 200;
    }
    if (state_ == State::Loading || want_load_) {
        *msg = "already loading";
        return 202;
    }
    want_load_ = true;
    cv_.notify_all();
    *msg = "loading";
    return 202;
}

int Core::request_unload(bool force, std::string* msg) {
    std::lock_guard<std::mutex> g(mu_);
    if (stopping_.load()) {
        *msg = "server is stopping";
        return 409;
    }
    if (state_ == State::Unloaded && !want_load_) {
        *msg = "not loaded";
        return 200;
    }
    if ((active_ || !queue_.empty()) && !force) {
        *msg = "a request is active or queued (use {\"force\":true} to cancel it)";
        return 409;
    }
    if (force) {
        if (active_) active_->request_cancel(Job::kUnload);
        for (auto& j : queue_) j->request_cancel(Job::kUnload);
    }
    want_unload_ = true;
    want_load_ = false;
    cv_.notify_all();
    *msg = "unloading";
    return 202;
}

bool Core::reset_cache(std::string* msg) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!(state_ == State::Ready || state_ == State::Busy)) {
        *msg = "model not loaded";
        return false;
    }
    want_reset_ = true;
    const uint64_t my = ++reset_seq_;
    cv_.notify_all();
    if (!cv_.wait_for(lk, std::chrono::seconds(600), [&] { return reset_done_ >= my || stopping_.load(); })) {
        *msg = "timed out waiting for the engine";
        return false;
    }
    if (reset_done_ < my) {
        *msg = "server is stopping";
        return false;
    }
    *msg = "cache reset";
    return true;
}

std::string Core::cancel_active() {
    std::lock_guard<std::mutex> g(mu_);
    if (!active_) return "";
    active_->request_cancel(Job::kAdmin);
    return active_->spec.request_id;
}

State Core::state() const {
    std::lock_guard<std::mutex> g(mu_);
    return state_;
}

bool Core::loaded() const {
    std::lock_guard<std::mutex> g(mu_);
    return facts_.loaded;
}

int64_t Core::ctx() const {
    std::lock_guard<std::mutex> g(mu_);
    return facts_.loaded ? facts_.ctx : 0;
}

void Core::count_error() {
    std::lock_guard<std::mutex> g(mu_);
    ++totals_errors_;
}

void Core::publish_model_facts() {
    Facts f;
    if (E_.m) {
        f.loaded = true;
        f.ctx = E_.o.ctx;
        f.backend = E_.m->backend().name();
        f.spec = E_.spec;
        f.load_ms = E_.load_ms;
        const ArenaWarmInfo& wi = E_.m->warm_start_info();
        f.warm_ok = wi.ok;
        f.warm_restored = wi.restored;
        f.dense = E_.ws ? E_.ws->dense_bytes() : 0;
        if (E_.has_arena()) {
            f.arena_capacity = E_.m->arena().capacity_bytes();
            f.arena_used = E_.arena_used();
        }
        f.arena_clamped = E_.m->arena_budget_info().clamped;
        f.kv_used = E_.kv_bytes();
        const LayerSchedule& sc = E_.m->schedule();
        f.kv_reserved = (sc.n_dsa > 0 ? E_.m->kv().reserved_bytes() : 0) + (sc.n_indexer > 0 ? E_.m->indexer().reserved_bytes() : 0);
        f.slot0_tokens = int64_t(E_.cached.size());
    }
    std::lock_guard<std::mutex> g(mu_);
    f.error = facts_.error;
    facts_ = std::move(f);
}

void Core::do_load() {
    ServeConfig n;
    {
        std::lock_guard<std::mutex> g(mu_);
        n = next_;
        facts_.error.clear();
    }
    set_state(State::Loading, nullptr);
    try {
        app::Opts o = n.eng;
        if (n.arena_auto) o.arena_mb = auto_arena_mb(o.weights_dir, o.ctx);
        // the engine's log/sink and stop hooks stay; only the model options change
        o.cmd = "serve";
        E_.o = o;
        app::load(E_);
        E_.prefix_rollback = E_.spec == "off";
        app::emit_model_phases(E_);
        {
            std::lock_guard<std::mutex> g(mu_);
            cfg_.eng = n.eng;
            cfg_.arena_auto = n.arena_auto;
            cfg_.aliases = n.aliases;
            cfg_.accept_any_model = n.accept_any_model;
            pending_reload_.clear();
        }
        session_.clear_record();
        publish_model_facts();
        last_save_ = std::chrono::steady_clock::now();
        set_state(State::Ready, nullptr);
    } catch (const std::exception& e) {
        E_.log.error(std::string("load failed: ") + e.what(), diag::Json().str("phase", app::g_phase));
        try {
            app::unload(E_, false);
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            facts_ = Facts{};
            facts_.error = e.what();
        }
        Value d = Value::object();
        d.set("message", std::string("load failed: ") + e.what());
        bus_.publish("warn", d);
        set_state(State::Error, "load_failed");
    }
}

void Core::do_unload() {
    set_state(State::Unloading, nullptr);
    try {
        app::unload(E_, true);
    } catch (const std::exception& e) {
        E_.log.error(std::string("unload: ") + e.what());
    }
    session_.clear_record();
    publish_model_facts();
    set_state(State::Unloaded, "manual");
}

void Core::on_job_end(Job& j) {
    const JobResult& r = j.result();
    const JobSpec& s = j.spec;
    diag::Json ev;
    ev.str("id", s.request_id).str("api", s.api == Api::Chat ? "openai.chat" : "openai.completions").str("model", s.model)
        .b("stream", s.stream).i64("prompt_tokens", r.usage.prompt).i64("cached_tokens", r.usage.cached)
        .i64("generated", r.usage.completion).i64("reasoning_tokens", r.usage.reasoning)
        .str("path", std::string(1, r.path)).num("queue_ms", r.queue_ms).num("ttft_ms", r.ttft_ms)
        .num("prefill_ms", r.prefill_ms).num("prefill_tok_s", r.prefill_tok_s).num("decode_tok_s", r.decode_tok_s)
        .num("total_ms", r.total_ms).num("host_us", r.host_us).b("spliced", s.spliced).b("substituted", s.substituted)
        .str("finish", r.ok ? r.finish : r.cancelled ? "cancelled" : "error");
    if (!r.ok) ev.str("error", r.error.message);
    E_.log.emit(Level::Info, "request", ev);
    Value d = Value::object();
    d.set("id", s.request_id);
    d.set("finish", r.ok ? r.finish : r.cancelled ? "cancelled" : "error");
    d.set("prompt_tokens", r.usage.prompt);
    d.set("cached_tokens", r.usage.cached);
    d.set("generated", r.usage.completion);
    d.set("ttft_ms", r.ttft_ms);
    d.set("decode_tok_s", r.decode_tok_s);
    d.set("total_ms", r.total_ms);
    if (!r.ok) d.set("error", r.error.message);
    bus_.publish("request_end", d);
    std::lock_guard<std::mutex> g(mu_);
    ++totals_requests_;
    totals_generated_ += r.usage.completion;
    if (!r.ok && !r.cancelled) ++totals_errors_;
}

void Core::engine_main() {
    for (;;) {
        std::shared_ptr<Job> job;
        enum { kNone, kLoad, kUnload, kReset, kJob, kExit } what = kNone;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] {
                return stopping_.load() || want_unload_ || want_load_ || want_reset_ ||
                       (!queue_.empty() && (state_ == State::Ready || state_ == State::Busy));
            });
            if (stopping_.load()) what = kExit;
            else if (want_unload_) { what = kUnload; want_unload_ = false; }
            else if (want_load_) { what = kLoad; want_load_ = false; }
            else if (want_reset_) { what = kReset; want_reset_ = false; }
            else {
                job = queue_.front();
                queue_.pop_front();
                active_ = job;
                what = kJob;
            }
        }
        if (what == kExit) break;
        if (what == kUnload) {
            // force: queued jobs were cancelled; fail them now
            std::deque<std::shared_ptr<Job>> drop;
            {
                std::lock_guard<std::mutex> g(mu_);
                drop.swap(queue_);
            }
            for (auto& j : drop) {
                j->request_cancel(Job::kUnload);
                session_.run(*j);   // returns immediately: cancelled
                on_job_end(*j);
            }
            if (E_.m) do_unload();
            else set_state(State::Unloaded, "manual");
            continue;
        }
        if (what == kLoad) {
            if (!E_.m) do_load();
            else set_state(State::Ready, nullptr);
            if (!E_.m) {   // failed: queued requests cannot run
                std::deque<std::shared_ptr<Job>> drop;
                {
                    std::lock_guard<std::mutex> g(mu_);
                    drop.swap(queue_);
                }
                for (auto& j : drop) {
                    session_.run(*j);   // model_not_loaded
                    on_job_end(*j);
                }
            }
            continue;
        }
        if (what == kReset) {
            if (E_.m) {
                E_.reset_cache();
                E_.log.emit(Level::Info, "prefix", diag::Json().str("action", "reset").str("trigger", "admin"));
            }
            session_.clear_record();
            publish_model_facts();
            std::lock_guard<std::mutex> g(mu_);
            reset_done_ = reset_seq_;
            cv_.notify_all();
            continue;
        }
        // a job
        set_state(State::Busy, nullptr);
        {
            Value d = Value::object();
            d.set("id", job->spec.request_id);
            d.set("api", job->spec.api == Api::Chat ? "openai.chat" : "openai.completions");
            d.set("model", job->spec.model);
            d.set("stream", job->spec.stream);
            d.set("prompt_tokens", int64_t(job->spec.prompt.size()));
            bus_.publish("request_start", d);
        }
        g_active_job.store(job.get());
        session_.run(*job);
        g_active_job.store(nullptr);
        on_job_end(*job);
        publish_model_facts();
        bool idle;
        {
            std::lock_guard<std::mutex> g(mu_);
            active_.reset();
            idle = queue_.empty();
        }
        if (idle) {
            set_state(State::Ready, nullptr);
            // like chat between turns: refresh the warm-start snapshot every --arena-warm-interval s
            const app::Opts& o = E_.o;
            if (E_.m && o.arena_warm && o.arena_warm_save && o.arena_warm_interval > 0 &&
                ms_since(last_save_) >= 1000.0 * o.arena_warm_interval) {
                app::save_snapshot(E_, "interval");
                last_save_ = std::chrono::steady_clock::now();
            }
        }
        E_.log.flush();
    }
    // shutdown: fail what is still queued (the active job was cancelled by stop())
    std::deque<std::shared_ptr<Job>> drop;
    {
        std::lock_guard<std::mutex> g(mu_);
        drop.swap(queue_);
    }
    for (auto& j : drop) {
        j->request_cancel(Job::kShutdown);
        session_.run(*j);
        on_job_end(*j);
    }
    {
        std::lock_guard<std::mutex> g(mu_);
        reset_done_ = reset_seq_;
        cv_.notify_all();
    }
    set_state(State::Stopping, nullptr);
}

void Core::tick() {
    std::shared_ptr<Job> j;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!active_) return;
        if (ms_since(last_progress_) < 1000) return;
        last_progress_ = std::chrono::steady_clock::now();
        j = active_;
    }
    Value d = Value::object();
    d.set("id", j->spec.request_id);
    d.set("phase", phase_name(j->phase.load()));
    d.set("prompt_tokens", int64_t(j->spec.prompt.size()));
    d.set("prefill_pos", j->prefill_pos.load());
    d.set("cached_tokens", j->cached.load());
    d.set("generated", j->generated.load());
    d.set("tok_s", double(j->tok_s_milli.load()) / 1000.0);
    bus_.publish("request_progress", d);
}

Value Core::status_json() const {
    const diag::ProcMem pm = diag::proc_mem();
    std::lock_guard<std::mutex> g(mu_);
    Value s = Value::object();
    s.set("state", state_name(state_));
    s.set("reason", reason_.empty() ? Value() : Value(reason_));
    s.set("pid", int64_t(getpid()));
    s.set("uptime_s", int64_t(ms_since(t_start_) / 1000.0));
    s.set("build", NEMO_BUILD_ID);
    Value l = Value::object();
    l.set("host", listen_host_);
    l.set("port", listen_port_);
    s.set("listen", l);
    Value m = Value::object();
    m.set("loaded", facts_.loaded);
    m.set("id", kCanonicalModel);
    m.set("ctx", facts_.loaded ? Value(facts_.ctx) : Value(cfg_.eng.ctx));
    m.set("backend", facts_.loaded ? facts_.backend : cfg_.eng.backend);
    m.set("spec", facts_.loaded ? facts_.spec : std::string(cfg_.eng.spec.empty() ? "off" : cfg_.eng.spec));
    m.set("load_ms", facts_.loaded ? Value(facts_.load_ms) : Value());
    Value w = Value::object();
    w.set("ok", facts_.warm_ok);
    w.set("restored", uint64_t(facts_.warm_restored));
    m.set("warm", w);
    m.set("error", facts_.error.empty() ? Value() : Value(facts_.error));
    s.set("model", m);
    Value mem = Value::object();
    mem.set("footprint", uint64_t(pm.footprint));
    mem.set("rss", uint64_t(pm.rss));
    mem.set("dense", uint64_t(facts_.dense));
    mem.set("arena_capacity", uint64_t(facts_.arena_capacity));
    mem.set("arena_used", uint64_t(facts_.arena_used));
    mem.set("arena_clamped", facts_.arena_clamped);
    mem.set("kv_used", uint64_t(facts_.kv_used));
    mem.set("kv_reserved", uint64_t(facts_.kv_reserved));
    mem.set("hw_memsize", uint64_t(app::sysctl_u64("hw.memsize")));
    s.set("memory", mem);
    Value c = Value::object();
    c.set("slot0_tokens", facts_.slot0_tokens);
    s.set("cache", c);
    Value idle = Value::object();
    idle.set("minutes", cfg_.idle_min);
    idle.set("unload_at", Value());
    idle.set("timer", "not_implemented");   // P4
    s.set("idle", idle);
    Value q = Value::object();
    q.set("depth", int64_t(queue_.size()));
    q.set("max", cfg_.queue);
    s.set("queue", q);
    if (active_) {
        const Job& j = *active_;
        Value r = Value::object();
        r.set("id", j.spec.request_id);
        r.set("api", j.spec.api == Api::Chat ? "openai.chat" : "openai.completions");
        r.set("phase", phase_name(j.phase.load()));
        r.set("prompt_tokens", int64_t(j.spec.prompt.size()));
        r.set("prefill_pos", j.prefill_pos.load());
        r.set("cached_tokens", j.cached.load());
        r.set("generated", j.generated.load());
        r.set("tok_s", double(j.tok_s_milli.load()) / 1000.0);
        s.set("request", r);
    } else {
        s.set("request", Value());
    }
    Value t = Value::object();
    t.set("requests", totals_requests_);
    t.set("generated_tokens", totals_generated_);
    t.set("errors", totals_errors_);
    s.set("totals", t);
    Value p = Value::object();
    Value nr = Value::array(), ns = Value::array();
    for (const auto& k : pending_reload_) nr.push(k);
    for (const auto& k : pending_restart_) ns.push(k);
    p.set("needs_reload", nr);
    p.set("needs_restart", ns);
    s.set("config_pending", p);
    return s;
}

}  // namespace server
}  // namespace nemo
