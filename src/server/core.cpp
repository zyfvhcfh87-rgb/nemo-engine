#include "server/core.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>

#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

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

// ---- host memory pressure (perf2-pressure-guard) ------------------------------------------
const char* mem_pressure_name(MemPressure p) {
    switch (p) {
        case MemPressure::Normal: return "normal";
        case MemPressure::Warning: return "warning";
        case MemPressure::Critical: return "critical";
        case MemPressure::Unknown: break;
    }
    return "unknown";
}

MemPressure parse_mem_pressure(const std::string& s) {
    if (s == "normal" || s == "1") return MemPressure::Normal;
    if (s == "warning" || s == "warn" || s == "2") return MemPressure::Warning;
    if (s == "critical" || s == "4") return MemPressure::Critical;
    return MemPressure::Unknown;
}

MemSample sample_host_memory(const std::string& override_spec) {
    MemSample s;
#ifdef __APPLE__
    // dispatch levels (DISPATCH_MEMORYPRESSURE_*): 1 normal, 2 warning, 4 critical
    uint32_t lv = 0;
    size_t n = sizeof(lv);
    if (override_spec.empty() && sysctlbyname("kern.memorystatus_vm_pressure_level", &lv, &n, nullptr, 0) == 0 && n == sizeof(lv))
        s.level = parse_mem_pressure(std::to_string(lv));
    // available = (free + inactive + speculative) pages, the measure the arena budget uses (model.cpp)
    static const mach_port_t host = mach_host_self();   // one send right for the process
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        vm_size_t ps = 0;
        if (host_page_size(host, &ps) != KERN_SUCCESS || ps == 0) ps = 4096;
        s.avail_bytes = (uint64_t(vm.free_count) + uint64_t(vm.inactive_count) + uint64_t(vm.speculative_count)) * uint64_t(ps);
        s.avail_ok = true;
    }
#endif
    if (!override_spec.empty()) {
        if (override_spec.find('/') != std::string::npos) {
            std::ifstream f(override_spec);
            std::string w;
            s.level = (f && (f >> w)) ? parse_mem_pressure(w) : MemPressure::Unknown;
        } else {
            s.level = parse_mem_pressure(override_spec);
        }
    }
    return s;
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

Core::Core(ServeConfig cfg, app::Engine& E) : E_(E), session_(E), cfg_(cfg), next_(std::move(cfg)) {
    // test aid (tests/test_serve.py t_idle): stretch every load so a request waiting for its
    // autoload can be observed (SSE keep-alives); never set in production
    if (const char* d = std::getenv("NEMO_TEST_LOAD_DELAY_MS")) test_load_delay_ms_ = std::max(0, std::min(60000, std::atoi(d)));
    // test aid (tests/test_serve.py t_cancel_prefill): sleep after every prefill forward so a
    // cancel can land mid-prefill on the fast synthetic model; never set in production
    if (const char* d = std::getenv("NEMO_TEST_PREFILL_DELAY_MS")) test_prefill_delay_ms_ = std::max(0, std::min(1000, std::atoi(d)));
    // test aid (perf2-reload-drain): sleep after every decode forward so an admin action can land
    // mid-generation on the fast synthetic model; never set in production
    if (const char* d = std::getenv("NEMO_TEST_DECODE_DELAY_MS")) test_decode_delay_ms_ = std::max(0, std::min(1000, std::atoi(d)));
    // memory-pressure guard: the host sampler; test aids (tests/test_serve.py t_pressure; never set in
    // production): NEMO_TEST_MEM_PRESSURE replaces the sysctl level (a level name or a file holding
    // one), NEMO_TEST_MEM_PRESSURE_MS the sampling period (10..60000 ms)
    const char* ov = std::getenv("NEMO_TEST_MEM_PRESSURE");
    const std::string spec = ov ? ov : "";
    mw_.source = spec.empty() ? "sysctl" : "env";
    mw_.probe = [spec] { return sample_host_memory(spec); };
    if (const char* d = std::getenv("NEMO_TEST_MEM_PRESSURE_MS")) {
        const int ms = std::atoi(d);
        if (ms >= 10 && ms <= 60000) mw_.interval_ms = ms;
    }
}

void Core::set_memory_probe(MemProbe probe, int interval_ms) {
    std::lock_guard<std::mutex> g(mu_);
    mw_.probe = std::move(probe);
    mw_.source = "test";
    if (interval_ms > 0) mw_.interval_ms = interval_ms;
}

Core::~Core() {
    stop();
    release_dev_lock(false);   // after the model teardown (app::finish runs before the Core goes away; the
                               // summary is already the last log line)
}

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
        cv_.notify_all();   // idle.minutes may have changed: the engine thread recomputes its deadline
    }
    return r;
}

void Core::set_listen(const std::string& host, int port) {
    std::lock_guard<std::mutex> g(mu_);
    listen_host_ = host;
    listen_port_ = port;
}

bool Core::set_state_locked(State s, const char* reason) {
    const std::string r = reason ? reason : "";
    if (state_ == s && reason_ == r) return false;
    state_ = s;
    reason_ = r;
    return true;
}

void Core::announce_state(State s, const char* reason) {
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

void Core::set_state(State s, const char* reason) {
    bool changed;
    {
        std::lock_guard<std::mutex> g(mu_);
        changed = set_state_locked(s, reason);
    }
    if (changed) announce_state(s, reason);
}

void Core::arm_idle_locked() {
    idle_armed_ = true;
    idle_since_ = Clock::now();
}

bool Core::idle_deadline_locked(Clock::time_point* dl) const {
    const double s = idle_seconds(cfg_);
    if (!idle_armed_ || s <= 0 || state_ != State::Ready || !queue_.empty() || active_ || want_load_ || want_unload_ ||
        want_reset_ || pend_ != kPendNone || reloading_ || stopping_.load())
        return false;
    *dl = idle_since_ + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s));
    return true;
}

// ---- memory-pressure guard (perf2-pressure-guard) ----------------------------------------
namespace {
double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
}  // namespace

// The idle timer's safety rule: loaded and ready, nothing active / queued, no load / unload /
// reset-cache pending, not stopping.
bool Core::pressure_watch_locked() const {
    return cfg_.on_memory_pressure && state_ == State::Ready && queue_.empty() && !active_ && !want_load_ &&
           !want_unload_ && !want_reset_ && pend_ == kPendNone && !reloading_ && !stopping_.load();
}

bool Core::pressure_deadline_locked(Clock::time_point* t) {
    if (!pressure_watch_locked()) {
        mw_.scheduled = false;
        mw_.streak = 0;
        return false;
    }
    if (!mw_.scheduled) {   // an idle period starts: sample at once
        mw_.scheduled = true;
        mw_.next = Clock::now();
    }
    *t = mw_.next;
    return true;
}

void Core::pressure_log(const MemSample& s, const char* action, int streak, const Job* j) {
    diag::Json ev;
    ev.str("level", mem_pressure_name(s.level)).str("previous", mem_pressure_name(mw_logged_)).str("action", action)
        .i64("critical_samples", streak).i64("unload_after", kPressureCriticalSamples);
    if (s.avail_ok) ev.u64("avail_bytes", s.avail_bytes);
    if (j) ev.str("id", j->spec.request_id);
    E_.log.emit(s.level == MemPressure::Critical ? Level::Warn : Level::Info, "memory_pressure", ev);
    mw_logged_ = s.level;
}

void Core::pressure_sample() {
    const MemSample s = mw_.probe ? mw_.probe() : MemSample{};   // outside the lock (a syscall or two)
    const Clock::time_point now = Clock::now();
    bool unload = false;
    int streak;
    double crit_s;
    {
        std::lock_guard<std::mutex> g(mu_);
        mw_.have = true;
        mw_.s = s;
        mw_.at_unix = unix_now();
        ++mw_.samples;
        if (s.level == MemPressure::Critical) {
            if (mw_.streak == 0) mw_.streak_since = now;
            ++mw_.streak;
        } else {
            mw_.streak = 0;
        }
        mw_.next = now + std::chrono::milliseconds(mw_.interval_ms);
        streak = mw_.streak;
        crit_s = streak > 0 ? std::chrono::duration<double>(now - mw_.streak_since).count() : 0.0;
        // decided under the admission lock (like the idle timer): a request admitted since the
        // sample was scheduled makes the watch ineligible, and from here on a request sees
        // "unloading" (autoload: it queues and reloads after the unload; else 503)
        if (streak >= kPressureCriticalSamples && pressure_watch_locked()) {
            unload = true;
            idle_armed_ = false;
            mw_.scheduled = false;
            mw_.streak = 0;
            set_state_locked(State::Unloading, nullptr);
        }
    }
    if (s.level != mw_logged_ || unload) pressure_log(s, unload ? "unload" : "watch", streak, nullptr);
    if (!unload) return;
    mw_unload_.s = s;
    mw_unload_.samples = streak;
    mw_unload_.critical_s = crit_s;
    announce_state(State::Unloading, nullptr);
    do_unload("pressure");
}

void Core::pressure_at_job(const Job& j) {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (!cfg_.on_memory_pressure) return;
    }
    const MemSample s = mw_.probe ? mw_.probe() : MemSample{};
    const Clock::time_point now = Clock::now();
    {
        std::lock_guard<std::mutex> g(mu_);
        mw_.have = true;
        mw_.s = s;
        mw_.at_unix = unix_now();
        ++mw_.samples;
        mw_.streak = 0;   // the model is in use: the idle streak restarts after this request
        mw_.scheduled = false;
        if (s.level == MemPressure::Critical) ++mw_.deferred;
    }
    if (s.level == MemPressure::Critical) {
        // never cancelled: the request runs; the idle watch decides again once it ends
        if (!mw_defer_any_ || std::chrono::duration<double>(now - mw_defer_logged_).count() >= kPressureDeferLogS) {
            mw_defer_any_ = true;
            mw_defer_logged_ = now;
            pressure_log(s, "deferred", 0, &j);
        } else {
            mw_logged_ = s.level;
        }
    } else if (s.level != mw_logged_) {
        pressure_log(s, "watch", 0, &j);
    }
}

void Core::start(bool load_now) {
    // engine hooks (engine thread only)
    E_.stop_pred = &Session::stop_predicate;
    E_.on_forward_end = [delay = test_prefill_delay_ms_, ddelay = test_decode_delay_ms_](int, int64_t pos) {
        if (Job* j = g_active_job.load()) {
            if (j->phase.load() == Job::kPrefill) {
                j->prefill_pos.store(pos);
                if (delay > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay));
            } else if (ddelay > 0 && j->phase.load() == Job::kGenerating) {
                std::this_thread::sleep_for(std::chrono::milliseconds(ddelay));
            }
        }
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
        load_trigger_ = "startup";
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
        idle_armed_ = false;
        if (active_) active_->request_cancel(Job::kShutdown);
        cv_.notify_all();
    }
    th_.join();
    bus_.close();
}

namespace {
double secs_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
}  // namespace

Core::Admit Core::submit(const std::shared_ptr<Job>& j, int* ahead, bool* autoload) {
    std::lock_guard<std::mutex> g(mu_);
    if (autoload) *autoload = false;
    if (stopping_.load() || state_ == State::Stopping) return kStopping;
    const bool live = live_locked();
    if (!live) {
        // design §3 reload-on-request (idle.autoload); `error`: one retry per kAutoloadRetryS
        if (!cfg_.autoload) return kNotLoaded;
        if (state_ == State::Error && load_failed_ && !want_load_ && secs_since(last_load_fail_) < kAutoloadRetryS)
            return kNotLoaded;
    }
    const int depth = int(queue_.size());
    // --queue = how many requests may wait behind the active one (0: only an idle engine accepts;
    // an unloaded engine with nothing queued counts as idle: the request waits for its load)
    const bool idle = !active_ && queue_.empty();
    if (!idle && depth >= cfg_.queue) return kFull;
    *ahead = depth + (active_ ? 1 : 0);
    queue_.push_back(j);   // behind a pending drain's barrier (drain_ahead_ counts the jobs before it)
    idle_armed_ = false;
    // a pending (drained) unload: the job waits behind it and loads the model again after it
    // (do_unload's tail), like a request admitted during any unload
    if (!live && pend_ != kPendUnload) {
        if (autoload) *autoload = !want_load_;
        want_load_ = true;
        load_trigger_ = "request";
    }
    cv_.notify_all();
    return kAdmitted;
}

ApiError Core::not_loaded_error() const {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ == State::Error && !facts_.error.empty()) {
        std::string m = "model load failed: " + facts_.error;
        if (cfg_.autoload) {
            const double wait = std::max(0.0, kAutoloadRetryS - secs_since(last_load_fail_));
            m += " (the next request retries the load";
            if (wait > 0) m += " in " + std::to_string(int(std::ceil(wait))) + " s";
            m += "; or POST /admin/load)";
        } else {
            m += " (POST /admin/load or the GUI retries it)";
        }
        return api_error(503, m, "model_not_loaded");
    }
    if (pend_ == kPendUnload)
        return api_error(503, "model unload pending: an admin unload is waiting for the active request to finish "
                              "(idle.autoload is off; load it again with POST /admin/load)",
                         "model_not_loaded");
    return api_error(503, "model unloaded: load it from the NemoEngine menu or POST /admin/load (idle.autoload is off)",
                     "model_not_loaded");
}

bool Core::admissible(ApiError* e) const {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (stopping_.load() || state_ == State::Stopping) {
            *e = api_error(503, "server is shutting down", "server_shutting_down");
            return false;
        }
        if (live_locked()) return true;
        if (cfg_.autoload && !(state_ == State::Error && load_failed_ && !want_load_ && secs_since(last_load_fail_) < kAutoloadRetryS))
            return true;
    }
    *e = not_loaded_error();
    return false;
}

bool Core::withdraw(const std::shared_ptr<Job>& j) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = std::find(queue_.begin(), queue_.end(), j);
    if (it == queue_.end()) return false;
    if (it - queue_.begin() < drain_ahead_) --drain_ahead_;   // it was ahead of the pending drain
    queue_.erase(it);
    if (queue_.empty() && !active_ && state_ == State::Ready) arm_idle_locked();
    cv_.notify_all();
    return true;
}

int Core::queued() const {
    std::lock_guard<std::mutex> g(mu_);
    return int(queue_.size());
}

// ---- admin commands (perf2-reload-drain) ------------------------------------------------------
namespace {
const char* pend_name(int p) { return p == 1 ? "unload" : p == 2 ? "reload" : "none"; }
Value answer_body(const char* status, const std::string& msg) {
    Value v = Value::object();
    v.set("status", status);
    v.set("message", msg);
    return v;
}
}  // namespace

bool Core::live_locked() const {
    // a reload's unload + load: the requests admitted meanwhile wait for its load (no 503, no
    // extra load); a pending drained unload: like an unload (autoload queues, else 503)
    if (reloading_) return true;
    return (state_ == State::Ready || state_ == State::Busy || state_ == State::Loading) && !want_unload_ &&
           pend_ != kPendUnload;
}

std::string Core::cancel_all_locked(int r, int* queued) {
    std::string id;
    if (active_) {
        active_->request_cancel(r);
        id = active_->spec.request_id;
    }
    for (auto& j : queue_) j->request_cancel(r);
    *queued = int(queue_.size());
    return id;
}

void Core::drop_pending_locked(const char* why, diag::Json* ev) {
    if (pend_ == kPendNone) return;
    ev->str("action", pend_name(pend_)).str("phase", why).num("waited_ms", ms_since(pend_since_));
    pend_ = kPendNone;
    drain_ahead_ = 0;
    pend_active_.clear();
}

Core::AdminAnswer Core::drain_locked(int a, diag::Json* ev, Value* bus) {
    const char* name = pend_name(a);
    const int prev = pend_;
    if (prev == kPendNone) {
        // the barrier: the active request and everything queued now run first; later admissions
        // queue behind the action
        pend_since_ = Clock::now();
        drain_ahead_ = int(queue_.size());
        pend_active_ = active_ ? active_->spec.request_id : "";
        pend_ran_ = 0;
        pend_requests_ = 0;
    }
    pend_ = a;   // last request wins (the barrier of the first one stays)
    ++pend_requests_;
    idle_armed_ = false;
    cv_.notify_all();
    const int ahead = drain_ahead_ + (active_ ? 1 : 0);
    const int behind = int(queue_.size()) - drain_ahead_;
    const std::string act = active_ ? active_->spec.request_id : "";
    const char* phase = prev == kPendNone ? "pending" : prev == a ? "repeat" : "replaced";
    *bus = Value::object();
    bus->set("action", name);
    bus->set("phase", phase);
    bus->set("ahead", int64_t(ahead));
    bus->set("replaced", prev != kPendNone && prev != a ? Value(pend_name(prev)) : Value());
    ev->str("action", name).str("phase", phase)
        .str("replaced", prev != kPendNone && prev != a ? pend_name(prev) : "").str("active", act).i64("ahead", ahead)
        .i64("queued_behind", behind).num("waited_ms", ms_since(pend_since_));
    AdminAnswer r;
    r.status = 202;
    std::string m = std::string(name) + " pending: waiting for " + std::to_string(ahead) + " request" + (ahead == 1 ? "" : "s") +
                    " in flight to finish (nothing is cancelled; add force=1 or {\"force\":true} to cancel them and " + name +
                    " now)";
    if (prev != kPendNone && prev != a) m += "; replaces the pending " + std::string(pend_name(prev));
    r.body = answer_body("draining", m);
    r.body.set("action", name);
    r.body.set("draining", true);
    r.body.set("forced", false);
    Value w = Value::object();
    w.set("active", act.empty() ? Value() : Value(act));
    w.set("ahead", int64_t(ahead));
    w.set("queued_behind", int64_t(behind));
    r.body.set("waiting", w);
    r.body.set("replaced", prev != kPendNone && prev != a ? Value(pend_name(prev)) : Value());
    return r;
}

namespace {
// drain events: diag log + /admin/events "drain"
void publish_drain(EventBus& bus, diag::EventLog& log, const char* ev, const diag::Json& j, const Value& d) {
    if (j.empty()) return;
    log.emit(Level::Info, ev, j);
    if (!d.is_null()) bus.publish("drain", d);
}
Value drain_event(const char* action, const char* phase, double waited_ms) {
    Value d = Value::object();
    d.set("action", action);
    d.set("phase", phase);
    d.set("waited_ms", waited_ms);
    return d;
}
}  // namespace

Core::AdminAnswer Core::admin_load() {
    AdminAnswer a;
    diag::Json ev;
    Value bev;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (stopping_.load()) return {409, answer_body("error", "server is stopping")};
        if (pend_ != kPendNone) {
            // a load after a pending (drained) unload: the unload becomes a reload (the model is
            // loaded at the end, with the pending reload-tier config: GUI "Reload to apply")
            a = drain_locked(kPendReload, &ev, &bev);
        } else if ((state_ == State::Ready || state_ == State::Busy) && !want_unload_) {
            return {200, answer_body("ok", "already loaded")};
        } else if (state_ == State::Loading || want_load_) {
            return {202, answer_body("loading", "already loading")};
        } else {
            want_load_ = true;
            load_trigger_ = "admin";
            cv_.notify_all();
            return {202, answer_body("loading", "loading")};
        }
    }
    publish_drain(bus_, E_.log, "admin_drain", ev, bev);
    return a;
}

Core::AdminAnswer Core::admin_unload(bool force) {
    AdminAnswer a;
    diag::Json drop, ev;
    const char* ev_name = "admin_action";
    std::string dropped;
    Value bev;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (stopping_.load()) return {409, answer_body("error", "server is stopping")};
        const bool work = active_ || !queue_.empty();
        if (state_ == State::Unloaded && !want_load_ && !reloading_ && pend_ == kPendNone) return {200, answer_body("ok", "not loaded")};
        if (work && !force) {
            a = drain_locked(kPendUnload, &ev, &bev);
            ev_name = "admin_drain";
        } else {
            dropped = pend_name(pend_);
            drop_pending_locked(force ? "forced" : "replaced", &drop);
            int nq = 0;
            std::string cid;
            if (force) cid = cancel_all_locked(Job::kUnload, &nq);
            want_unload_ = true;
            want_load_ = false;
            reloading_ = false;
            idle_armed_ = false;
            unload_reason_ = "manual";
            cv_.notify_all();
            a.status = 202;
            a.body = answer_body("unloading", "unloading");
            a.body.set("action", "unload");
            a.body.set("draining", false);
            a.body.set("forced", force);
            if (force) {
                a.body.set("cancelled", cid.empty() ? Value() : Value(cid));
                a.body.set("cancelled_queued", int64_t(nq));
            }
            ev.str("action", "unload").str("mode", force ? "forced" : "immediate");
            if (force) ev.str("cancelled", cid).i64("cancelled_queued", nq);
        }
    }
    publish_drain(bus_, E_.log, "admin_drain", drop, drain_event(dropped.c_str(), force ? "forced" : "replaced", 0));
    publish_drain(bus_, E_.log, ev_name, ev, bev);
    return a;
}

Core::AdminAnswer Core::admin_reload(bool force) {
    AdminAnswer a;
    diag::Json drop, ev;
    const char* ev_name = "admin_action";
    std::string dropped;
    Value bev;
    {
        std::lock_guard<std::mutex> g(mu_);
        if (stopping_.load()) return {409, answer_body("error", "server is stopping")};
        const bool work = active_ || !queue_.empty();
        if (work && !force) {
            a = drain_locked(kPendReload, &ev, &bev);
            ev_name = "admin_drain";
        } else {
            dropped = pend_name(pend_);
            drop_pending_locked(force ? "forced" : "replaced", &drop);
            int nq = 0;
            std::string cid;
            if (force) cid = cancel_all_locked(Job::kReload, &nq);
            idle_armed_ = false;
            a.status = 202;
            if ((state_ == State::Unloaded || state_ == State::Error) && !want_unload_ && !reloading_) {
                // nothing loaded: a reload is a load
                want_load_ = true;
                load_trigger_ = "admin";
                a.body = answer_body("loading", "not loaded: loading");
            } else {
                want_unload_ = true;
                unload_reason_ = "reload";
                want_load_ = true;
                load_trigger_ = "admin";
                reloading_ = true;
                a.body = answer_body("reloading", "reloading");
            }
            cv_.notify_all();
            a.body.set("action", "reload");
            a.body.set("draining", false);
            a.body.set("forced", force);
            if (force) {
                a.body.set("cancelled", cid.empty() ? Value() : Value(cid));
                a.body.set("cancelled_queued", int64_t(nq));
            }
            ev.str("action", "reload").str("mode", force ? "forced" : "immediate");
            if (force) ev.str("cancelled", cid).i64("cancelled_queued", nq);
        }
    }
    publish_drain(bus_, E_.log, "admin_drain", drop, drain_event(dropped.c_str(), force ? "forced" : "replaced", 0));
    publish_drain(bus_, E_.log, ev_name, ev, bev);
    return a;
}

namespace {
int answer_msg(const Core::AdminAnswer& a, std::string* msg) {
    const Value* m = a.body.find("message");
    *msg = m && m->is_string() ? m->as_string() : "";
    return a.status;
}
}  // namespace

int Core::request_load(std::string* msg) { return answer_msg(admin_load(), msg); }
int Core::request_unload(bool force, std::string* msg) { return answer_msg(admin_unload(force), msg); }
int Core::request_reload(bool force, std::string* msg) { return answer_msg(admin_reload(force), msg); }

bool Core::reset_cache(std::string* msg) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!(state_ == State::Ready || state_ == State::Busy)) {
        // perf-prefix-persist: while unloaded the only prefix cache is the persisted one (plus,
        // perf2-prefix-spill, the spill bank prefix_persist kept)
        if ((cfg_.eng.prefix_persist || cfg_.eng.prefix_spill) && (state_ == State::Unloaded || state_ == State::Error)) {
            int removed = 0;
            for (int k = 0; cfg_.eng.prefix_persist && k < Session::kMaxPersistSlots; ++k) {
                const std::string path = app::prefix_state_path(cfg_.eng, k);
                removed += (remove_prefix_state(path) ? 1 : 0) + remove_prefix_temps(path);
            }
            for (int k = 0; cfg_.eng.prefix_spill && k < Session::kSpillBank; ++k) {
                const std::string path = app::prefix_spill_path(cfg_.eng, k);
                removed += (remove_prefix_state(path) ? 1 : 0) + remove_prefix_temps(path);
            }
            *msg = "persisted prefix cache removed (" + std::to_string(removed) + " files)";
            return true;
        }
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
        f.restore_pct = E_.o.arena_restore_pct;
        f.warm_bytes = wi.warm_bytes;
        f.warm_failed = wi.warm_failed;
        f.dense = E_.ws ? E_.ws->dense_bytes() : 0;
        if (E_.has_arena()) {
            f.arena_capacity = E_.m->arena().capacity_bytes();
            f.arena_used = E_.arena_used();
        }
        const ArenaBudgetInfo& abi = E_.m->arena_budget_info();
        f.arena_clamped = abi.clamped;
        f.arena_reason = abi.reason;
        f.arena_requested = abi.requested_bytes;
        f.avail_at_load = abi.avail_bytes;
        f.headroom_at_load = abi.headroom_bytes;
        const app::GpuMemory gm = app::gpu_memory(E_);
        f.staging_planned = gm.staging;
        f.gpu_dense = gm.gpu_dense;
        f.gpu_bound = gm.gpu_bound;
        f.recommended_working_set = gm.recommended_working_set;
        f.max_buffer = gm.max_buffer;
        f.wired_limit_mb = gm.wired_limit_mb;
        f.kv_used = E_.kv_bytes();
        const LayerSchedule& sc = E_.m->schedule();
        f.kv_reserved = (sc.n_dsa > 0 ? E_.m->kv().reserved_bytes() : 0) + (sc.n_indexer > 0 ? E_.m->indexer().reserved_bytes() : 0);
        f.slots = session_.slot_info();
        f.slot0_tokens = f.slots.empty() ? int64_t(E_.cached.size()) : f.slots[0].tokens;
    }
    std::lock_guard<std::mutex> g(mu_);
    f.error = facts_.error;
    facts_ = std::move(f);
}

void Core::acquire_dev_lock(const ServeConfig& n) {
    int port;
    {
        std::lock_guard<std::mutex> g(mu_);
        port = listen_port_;
    }
    const std::string line = dev_lock_owner_line("nemo serve (port " + std::to_string(port) + ")");
    std::string owner, err;
    const DevLock::Result r = dev_lock_.acquire(n.dev_lock_dir, line, &owner, &err);
    if (r == DevLock::kOk) {
        {
            std::lock_guard<std::mutex> g(mu_);
            dev_held_ = true;
            dev_owner_ = dev_lock_.owner();
            dev_dir_ = n.dev_lock_dir;
        }
        E_.log.emit(Level::Info, "dev_lock", diag::Json().str("action", "acquired").str("dir", n.dev_lock_dir).str("owner", line));
        return;
    }
    if (r == DevLock::kHeld) {
        {
            std::lock_guard<std::mutex> g(mu_);
            dev_held_ = false;
            dev_owner_ = owner;
            dev_dir_ = n.dev_lock_dir;
        }
        E_.log.emit(Level::Info, "dev_lock", diag::Json().str("action", "refused").str("dir", n.dev_lock_dir).str("owner", owner));
        throw std::runtime_error("dev lock held by '" + (owner.empty() ? std::string("unknown owner") : owner) + "' (" +
                                 n.dev_lock_dir + "): a development real-weight run is using the memory; load again when it " +
                                 "is done (model.respect_dev_lock)");
    }
    throw std::runtime_error("dev lock: " + err);
}

void Core::release_dev_lock(bool log) {
    if (!dev_lock_.held()) return;
    const std::string dir = dev_lock_.dir();
    dev_lock_.release();
    {
        std::lock_guard<std::mutex> g(mu_);
        dev_held_ = false;
        dev_owner_.clear();
    }
    if (log) E_.log.emit(Level::Info, "dev_lock", diag::Json().str("action", "released").str("dir", dir));
}

void Core::do_load() {
    ServeConfig n;
    std::string trigger;
    int waiting;
    bool loading_changed;
    {
        std::lock_guard<std::mutex> g(mu_);
        n = next_;
        facts_.error.clear();
        trigger = load_trigger_;
        load_trigger_ = "admin";
        waiting = int(queue_.size());
        // a reload's load: from here on admissions see `loading` (live) without the flag
        reloading_ = false;
        loading_changed = set_state_locked(State::Loading, nullptr);
    }
    if (loading_changed) announce_state(State::Loading, nullptr);
    const char* fail_reason = "load_failed";
    try {
        if (n.respect_dev_lock) {
            fail_reason = "dev_lock";
            acquire_dev_lock(n);
            fail_reason = "load_failed";
        } else {
            release_dev_lock();
        }
        if (test_load_delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(test_load_delay_ms_));
        app::Opts o = n.eng;
        if (n.arena_auto) {
            // "auto": NemoModel applies the 60 % rule at load on the GPU dense set it measures, the
            // caches it allocated (incl. MTP / checkpoints / prefix bank) and the prefill staging bound
            o.arena_size_policy = "auto";
            o.arena_mb = int64_t(kArenaLegacyMaxBytes >> 20);
        }
        // "auto-max": o.arena_policy carries it; NemoModel sizes the request and clamps it to the
        // headroom it measures after the dense load (no 60 % rule, no 24 GiB cap; 38 GiB max)
        // the engine's log/sink and stop hooks stay; only the model options change
        o.cmd = "serve";
        E_.o = o;
        E_.n_slots = n.slots;
        app::load(E_);
        // Path b (rollback to the previous prompt's snapshot): plain decode, and --spec auto
        // with the model's GDP prefix bank (load() allocates it for serve + auto). mtp / lookup
        // start every request cold.
        E_.prefix_rollback = E_.spec == "off" || (E_.spec == "auto" && E_.m->prefix_snapshots());
        app::emit_model_phases(E_);
        {
            std::lock_guard<std::mutex> g(mu_);
            cfg_.eng = n.eng;
            cfg_.arena_auto = n.arena_auto;
            cfg_.aliases = n.aliases;
            cfg_.accept_any_model = n.accept_any_model;
            cfg_.slots = n.slots;
            cfg_.respect_dev_lock = n.respect_dev_lock;
            pending_reload_.clear();
            load_failed_ = false;
        }
        session_.reset_slots(n.slots);
        // perf-prefix-persist: the slots' prefix caches saved at the last unload (consumed here)
        if (E_.o.prefix_persist) {
            const Session::PersistReport pr = session_.restore_prefix();
            if (pr.restored + pr.rejected > 0)
                E_.log.emit(Level::Info, "prefix_restore", diag::Json().i64("restored", pr.restored).i64("rejected", pr.rejected)
                                                              .i64("tokens", pr.tokens).u64("bytes", pr.bytes).num("ms", pr.ms));
        }
        // perf2-prefix-spill: the spill bank of this load (re-validated from disk with prefix_persist)
        if (E_.o.prefix_spill) session_.spill_load();
        publish_model_facts();
        last_save_ = std::chrono::steady_clock::now();
        arena_dirty_ = false;   // nothing ran on this arena yet (an unload before any request writes nothing)
        E_.log.emit(Level::Info, "model_load", diag::Json().str("trigger", trigger).num("ms", E_.load_ms).i64("slots", n.slots)
                                                   .i64("waiting", waiting));
        bool changed;
        {
            std::lock_guard<std::mutex> g(mu_);
            changed = set_state_locked(State::Ready, nullptr);
            if (queue_.empty() && !active_) arm_idle_locked();   // the idle period starts when the load completes
        }
        if (changed) announce_state(State::Ready, nullptr);
    } catch (const std::exception& e) {
        E_.log.error(std::string("load failed: ") + e.what(), diag::Json().str("phase", app::g_phase));
        try {
            app::unload(E_, false);
        } catch (...) {
        }
        release_dev_lock();
        session_.reset_slots(1);
        {
            std::lock_guard<std::mutex> g(mu_);
            facts_ = Facts{};
            facts_.error = e.what();
            load_failed_ = true;
            last_load_fail_ = Clock::now();
        }
        Value d = Value::object();
        d.set("message", std::string("load failed: ") + e.what());
        bus_.publish("warn", d);
        set_state(State::Error, fail_reason);
    }
}

void Core::do_unload(const char* reason) {
    double idle_s = 0, minutes = 0;
    {
        std::lock_guard<std::mutex> g(mu_);
        idle_s = secs_since(idle_since_);
        minutes = cfg_.idle_min;
        idle_armed_ = false;
    }
    set_state(State::Unloading, nullptr);
    // the arena snapshot (warm start of the next load): written unless --arena-warm is off, or the
    // --arena-warm-interval save after the last request already holds this arena ("current")
    const bool want_save = E_.m && E_.o.arena_warm && E_.o.arena_warm_save;
    const bool write = want_save && arena_dirty_;
    bool saved = true;
    const Clock::time_point t0 = Clock::now();
    // perf-prefix-persist: the slots' prefix caches go to disk before the model is destroyed
    const char* prefix = "off";
    if (E_.m && E_.o.prefix_persist) {
        try {
            const Session::PersistReport pr = session_.save_prefix(reason);
            prefix = pr.saved > 0 ? "saved" : "none";
        } catch (const std::exception& e) {
            prefix = "failed";
            E_.log.error(std::string("prefix persist: ") + e.what());
        }
    }
    // perf2-prefix-spill: the bank files go with the model unless prefix_persist keeps them -- and
    // the next load would read them back (a pending config that turns spill / persist off or moves
    // the file would orphan them on disk)
    if (E_.m && E_.o.prefix_spill) {
        bool next_reads;
        {
            std::lock_guard<std::mutex> g(mu_);
            next_reads = next_.eng.prefix_spill && next_.eng.prefix_persist &&
                         app::prefix_spill_path(next_.eng, 0) == app::prefix_spill_path(E_.o, 0);
        }
        session_.spill_unload(reason, next_reads);
    }
    try {
        saved = app::unload(E_, write);
        arena_dirty_ = false;
    } catch (const std::exception& e) {
        saved = false;
        E_.log.error(std::string("unload: ") + e.what());
    }
    release_dev_lock();
    session_.reset_slots(1);
    publish_model_facts();
    const char* snapshot = !want_save ? "off" : !write ? "current" : saved ? "saved" : "failed";
    if (std::strcmp(reason, "idle") == 0)
        E_.log.emit(Level::Info, "idle_unload", diag::Json().num("idle_s", idle_s).num("minutes", minutes).num("unload_ms", ms_since(t0))
                                                    .str("snapshot", snapshot).str("prefix", prefix));
    if (std::strcmp(reason, "pressure") == 0) {
        int interval_ms;
        {
            std::lock_guard<std::mutex> g(mu_);
            ++mw_.unloads;
            mw_.last_unload_unix = unix_now();
            interval_ms = mw_.interval_ms;
        }
        diag::Json ev;
        ev.str("level", mem_pressure_name(mw_unload_.s.level)).i64("samples", mw_unload_.samples)
            .num("critical_s", mw_unload_.critical_s).i64("interval_ms", interval_ms).num("idle_s", idle_s);
        if (mw_unload_.s.avail_ok) ev.u64("avail_bytes", mw_unload_.s.avail_bytes);
        ev.num("unload_ms", ms_since(t0)).str("snapshot", snapshot).str("prefix", prefix);
        E_.log.emit(Level::Warn, "pressure_unload", ev);
    }
    E_.log.flush();
    {
        // requests admitted meanwhile (idle.autoload) load the model again
        std::lock_guard<std::mutex> g(mu_);
        if (!queue_.empty() && !want_load_) {
            want_load_ = true;
            load_trigger_ = "request";
        }
    }
    set_state(State::Unloaded, reason);
}

void Core::fail_queued(const ApiError& e) {
    std::deque<std::shared_ptr<Job>> drop;
    {
        std::lock_guard<std::mutex> g(mu_);
        drop.swap(queue_);
        drain_ahead_ = 0;   // a pending drain no longer waits for them
    }
    for (auto& j : drop) {
        JobResult r;
        r.ok = false;
        r.error = e;
        r.queue_ms = ms_since(j->spec.t_received);
        r.total_ms = r.queue_ms;
        j->finish(std::move(r));
        on_job_end(*j);
    }
}

void Core::on_job_end(Job& j) {
    const JobResult& r = j.result();
    const JobSpec& s = j.spec;
    diag::Json ev;
    ev.str("id", s.request_id).str("api", api_name(s.api)).str("model", s.model)
        .b("stream", s.stream).i64("prompt_tokens", r.usage.prompt).i64("cached_tokens", r.usage.cached)
        .i64("generated", r.usage.completion).i64("reasoning_tokens", r.usage.reasoning)
        .str("path", std::string(1, r.path)).i64("slot", r.slot).num("queue_ms", r.queue_ms).num("ttft_ms", r.ttft_ms)
        .num("prefill_ms", r.prefill_ms).num("prefill_tok_s", r.prefill_tok_s).num("decode_tok_s", r.decode_tok_s)
        .num("total_ms", r.total_ms).num("host_us", r.host_us).b("spliced", s.spliced).b("substituted", s.substituted)
        .i64("tool_calls", r.tool_calls).str("finish", r.ok ? r.finish : r.cancelled ? "cancelled" : "error")
        .i64("prefilled_tokens", r.prefilled);
    if (!r.ok) ev.str("error", r.error.message);
    if (r.cancelled) ev.str("cancel_reason", cancel_name(r.cancel_reason)).str("cancel_phase", r.cancel_phase);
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
    if (r.cancelled) {
        d.set("cancel_reason", cancel_name(r.cancel_reason));
        d.set("cancel_phase", r.cancel_phase);
        d.set("prefill_ms", r.prefill_ms);
    }
    bus_.publish("request_end", d);
    std::lock_guard<std::mutex> g(mu_);
    ++totals_requests_;
    totals_generated_ += r.usage.completion;
    if (!r.ok && !r.cancelled) ++totals_errors_;
    if (r.cancelled) {
        ++totals_cancelled_;
        totals_cancelled_prefill_ms_ += r.cancel_phase == std::string("prefill") ? r.prefill_ms : 0.0;
    }
}

void Core::engine_main() {
    for (;;) {
        std::shared_ptr<Job> job;
        enum { kNone, kLoad, kUnload, kIdle, kPressure, kReset, kJob, kDrain, kExit } what = kNone;
        std::string unload_reason = "manual";
        diag::Json drain_ev;
        Value drain_bus;
        std::deque<std::shared_ptr<Job>> drain_fail;   // admitted behind a reload that became an unload (autoload off)
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                if (stopping_.load()) { what = kExit; break; }
                if (want_unload_) {
                    what = kUnload;
                    want_unload_ = false;
                    unload_reason = unload_reason_;
                    unload_reason_ = "manual";
                    break;
                }
                if (want_load_) { what = kLoad; want_load_ = false; break; }
                if (want_reset_) { what = kReset; want_reset_ = false; break; }
                if (pend_ != kPendNone && drain_ahead_ == 0) {
                    // perf2-reload-drain: the requests in flight at the drain request have finished
                    // (nothing is active here): the pending action becomes the immediate one, decided
                    // under the admission lock (later admissions queue behind it, as for any unload)
                    const bool reload = pend_ == kPendReload;
                    const double waited = ms_since(pend_since_);
                    drain_ev.str("action", pend_name(pend_)).str("phase", "complete").num("waited_ms", waited)
                        .str("waited_for", pend_active_).i64("ran", pend_ran_).i64("requests", pend_requests_)
                        .i64("queued_behind", int64_t(queue_.size()));
                    drain_bus = Value::object();
                    drain_bus.set("action", pend_name(pend_));
                    drain_bus.set("phase", "complete");
                    drain_bus.set("waited_ms", waited);
                    drain_bus.set("ran", int64_t(pend_ran_));
                    pend_ = kPendNone;
                    pend_active_.clear();
                    ++totals_drains_;
                    idle_armed_ = false;
                    want_unload_ = true;
                    want_load_ = reload;
                    unload_reason_ = reload ? "reload" : "manual";
                    if (reload) {
                        load_trigger_ = "admin";
                        reloading_ = true;
                    } else if (!cfg_.autoload) {
                        // requests admitted while a reload was pending, before an unload replaced it:
                        // with autoload off nothing loads the model again for them
                        drain_fail.swap(queue_);
                    }
                    what = kDrain;
                    break;
                }
                if (!queue_.empty() && (state_ == State::Ready || state_ == State::Busy)) {
                    job = queue_.front();
                    queue_.pop_front();
                    if (drain_ahead_ > 0) --drain_ahead_;   // one of the jobs a pending drain waits for
                    active_ = job;
                    what = kJob;
                    break;
                }
                Clock::time_point dl, pt;
                const bool timer = idle_deadline_locked(&dl);
                if (timer && Clock::now() >= dl) {
                    // decided under the admission lock: from here on a request sees "unloading"
                    // (autoload: it queues and reloads after the unload; else 503)
                    what = kIdle;
                    idle_armed_ = false;
                    set_state_locked(State::Unloading, nullptr);
                    break;
                }
                // memory-pressure guard: never true with idle.on_memory_pressure off
                const bool watch = pressure_deadline_locked(&pt);
                if (watch && Clock::now() >= pt) { what = kPressure; break; }
                if (timer && watch) cv_.wait_until(lk, std::min(dl, pt));
                else if (timer) cv_.wait_until(lk, dl);
                else if (watch) cv_.wait_until(lk, pt);
                else cv_.wait(lk);
            }
            // anything but a sample ends the idle period of the pressure watch (restarts its streak)
            if (what != kPressure) {
                mw_.scheduled = false;
                mw_.streak = 0;
            }
        }
        if (what == kExit) break;
        if (what == kPressure) {
            pressure_sample();
            continue;
        }
        if (what == kDrain) {
            publish_drain(bus_, E_.log, "admin_drain", drain_ev, drain_bus);
            for (auto& j : drain_fail) {
                JobResult r;
                r.ok = false;
                r.error = api_error(503, "model unloaded by an admin unload (idle.autoload is off; POST /admin/load)",
                                    "model_not_loaded");
                r.queue_ms = ms_since(j->spec.t_received);
                r.total_ms = r.queue_ms;
                j->finish(std::move(r));
                on_job_end(*j);
            }
            continue;   // want_unload_ (and want_load_ for a reload) are set: the next round acts
        }
        if (what == kIdle) {
            announce_state(State::Unloading, nullptr);
            do_unload("idle");
            continue;
        }
        if (what == kUnload) {
            // force: the jobs queued at the request were cancelled; fail them now. Jobs admitted
            // afterwards (idle.autoload) stay queued and load the model again after the unload.
            std::deque<std::shared_ptr<Job>> drop;
            {
                std::lock_guard<std::mutex> g(mu_);
                std::deque<std::shared_ptr<Job>> keep;
                for (auto& j : queue_) (j->cancel.load() != Job::kNone ? drop : keep).push_back(j);
                queue_.swap(keep);
            }
            for (auto& j : drop) {
                session_.run(*j);   // returns immediately: cancelled
                on_job_end(*j);
            }
            if (E_.m) {
                do_unload(unload_reason.c_str());
            } else {
                release_dev_lock();
                {
                    std::lock_guard<std::mutex> g(mu_);
                    if (!queue_.empty() && !want_load_) {
                        want_load_ = true;
                        load_trigger_ = "request";
                    }
                }
                set_state(State::Unloaded, unload_reason.c_str());
            }
            continue;
        }
        if (what == kLoad) {
            if (!E_.m) {
                do_load();
            } else {
                bool changed;
                {
                    std::lock_guard<std::mutex> g(mu_);
                    reloading_ = false;
                    changed = set_state_locked(State::Ready, nullptr);
                    if (queue_.empty() && !active_ && !idle_armed_) arm_idle_locked();
                }
                if (changed) announce_state(State::Ready, nullptr);
            }
            if (!E_.m) {   // failed: the requests waiting for this load cannot run
                std::string err;
                {
                    std::lock_guard<std::mutex> g(mu_);
                    err = facts_.error;
                }
                fail_queued(api_error(503, "model load failed: " + err, "model_not_loaded"));
            }
            continue;
        }
        if (what == kReset) {
            if (E_.m) {
                session_.reset_all();
                E_.log.emit(Level::Info, "prefix", diag::Json().str("action", "reset").str("trigger", "admin"));
            }
            session_.clear_record();
            // a reset also forgets the prefix caches persisted at the last unload
            if (E_.o.prefix_persist) session_.remove_prefix_files();
            // ... and the spilled ones (perf2-prefix-spill)
            if (E_.o.prefix_spill) session_.spill_remove("admin");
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
            d.set("api", api_name(job->spec.api));
            d.set("model", job->spec.model);
            d.set("stream", job->spec.stream);
            d.set("prompt_tokens", int64_t(job->spec.prompt.size()));
            bus_.publish("request_start", d);
        }
        pressure_at_job(*job);   // critical now: logged ("deferred"), never cancelled
        g_active_job.store(job.get());
        session_.run(*job);
        g_active_job.store(nullptr);
        arena_dirty_ = true;
        on_job_end(*job);
        publish_model_facts();
        bool idle;
        {
            std::lock_guard<std::mutex> g(mu_);
            active_.reset();
            if (pend_ != kPendNone) ++pend_ran_;
            idle = queue_.empty();
            if (idle) arm_idle_locked();   // the last generation finished: the idle period starts
        }
        if (idle) {
            set_state(State::Ready, nullptr);
            // like chat between turns: refresh the warm-start snapshot every --arena-warm-interval s
            const app::Opts& o = E_.o;
            if (E_.m && o.arena_warm && o.arena_warm_save && o.arena_warm_interval > 0 &&
                ms_since(last_save_) >= 1000.0 * o.arena_warm_interval) {
                if (app::save_snapshot(E_, "interval")) arena_dirty_ = false;
                last_save_ = std::chrono::steady_clock::now();
            }
        }
        E_.log.flush();
    }
    // shutdown: fail what is still queued (the active job was cancelled by stop()); a pending
    // drain is dropped (shutdown never waits for it)
    std::deque<std::shared_ptr<Job>> drop;
    diag::Json dropped;
    std::string dropped_name;
    {
        std::lock_guard<std::mutex> g(mu_);
        drop.swap(queue_);
        dropped_name = pend_name(pend_);
        drop_pending_locked("dropped", &dropped);
        reloading_ = false;
    }
    if (!dropped.empty()) dropped.str("reason", "shutdown");
    publish_drain(bus_, E_.log, "admin_drain", dropped, drain_event(dropped_name.c_str(), "dropped", 0));
    for (auto& j : drop) {
        j->request_cancel(Job::kShutdown);
        session_.run(*j);
        on_job_end(*j);
    }
    // perf-prefix-persist: a clean shutdown keeps the prefix caches for the next start
    if (E_.m && E_.o.prefix_persist) {
        try {
            session_.save_prefix("exit");
        } catch (const std::exception& e) {
            E_.log.error(std::string("prefix persist: ") + e.what());
        }
    }
    // perf2-prefix-spill: a clean exit removes the bank files unless prefix_persist keeps them
    if (E_.m && E_.o.prefix_spill) session_.spill_unload("exit");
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
    m.set("slots", int64_t(facts_.loaded ? int64_t(facts_.slots.size()) : int64_t(cfg_.slots)));
    m.set("load_ms", facts_.loaded ? Value(facts_.load_ms) : Value());
    Value w = Value::object();
    w.set("ok", facts_.warm_ok);
    w.set("restored", uint64_t(facts_.warm_restored));
    w.set("restore_pct", int64_t(facts_.loaded ? facts_.restore_pct : cfg_.eng.arena_restore_pct));
    w.set("bytes", facts_.warm_bytes);
    w.set("failed", facts_.warm_failed);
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
    // perf-arena-automax: the configured policy and, once loaded, the load-time budget numbers
    mem.set("arena_policy", cfg_.arena_auto ? std::string("auto")
                            : cfg_.eng.arena_size_policy == kArenaAutoMax ? std::string(kArenaAutoMax) : std::string("manual"));
    mem.set("arena_requested", uint64_t(facts_.arena_requested));
    mem.set("arena_clamp_reason", facts_.arena_reason);
    mem.set("avail_at_load", uint64_t(facts_.avail_at_load));
    mem.set("headroom_at_load", uint64_t(facts_.headroom_at_load));
    mem.set("staging_planned", uint64_t(facts_.staging_planned));
    mem.set("gpu_dense", uint64_t(facts_.gpu_dense));
    mem.set("gpu_bound", uint64_t(facts_.gpu_bound));
    mem.set("recommended_working_set", uint64_t(facts_.recommended_working_set));
    mem.set("max_buffer_length", uint64_t(facts_.max_buffer));
    mem.set("wired_limit_mb", facts_.loaded ? facts_.wired_limit_mb : app::wired_limit_mb());
    mem.set("kv_used", uint64_t(facts_.kv_used));
    mem.set("kv_reserved", uint64_t(facts_.kv_reserved));
    mem.set("hw_memsize", uint64_t(app::sysctl_u64("hw.memsize")));
    s.set("memory", mem);
    Value c = Value::object();
    c.set("slot0_tokens", facts_.slot0_tokens);
    Value sl = Value::array();
    for (const SlotInfo& si : facts_.slots) {
        Value x = Value::object();
        x.set("slot", int64_t(si.slot));
        x.set("tokens", si.tokens);
        x.set("requests", si.requests);
        x.set("last_used_at", si.last_used_unix > 0 ? Value(si.last_used_unix) : Value());
        sl.push(std::move(x));
    }
    c.set("slots", sl);
    s.set("cache", c);
    Value idle = Value::object();
    const double isec = idle_seconds(cfg_);
    idle.set("minutes", int64_t(std::ceil(cfg_.idle_min)));
    idle.set("seconds", isec);
    idle.set("autoload", cfg_.autoload);
    idle.set("load_on_start", cfg_.load_on_start);
    Clock::time_point dl;
    if (idle_deadline_locked(&dl)) {
        // unix seconds (integer, rounded up) of the scheduled unload
        const double left = std::chrono::duration<double>(dl - Clock::now()).count();
        const double now_unix =
            std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        idle.set("unload_at", int64_t(std::ceil(now_unix + std::max(0.0, left))));
    } else {
        idle.set("unload_at", Value());
    }
    idle.set("timer", isec > 0 ? "active" : "off");
    // perf2-pressure-guard (additive): the engine-side memory-pressure watch
    Value mp = Value::object();
    mp.set("enabled", cfg_.on_memory_pressure);
    mp.set("watching", pressure_watch_locked());   // sampling now (ready, idle, nothing pending)
    mp.set("source", mw_.source);
    mp.set("level", mw_.have ? Value(mem_pressure_name(mw_.s.level)) : Value());
    mp.set("available_bytes", mw_.have && mw_.s.avail_ok ? Value(uint64_t(mw_.s.avail_bytes)) : Value());
    mp.set("checked_at", mw_.have ? Value(int64_t(std::floor(mw_.at_unix))) : Value());
    mp.set("critical_samples", int64_t(mw_.streak));
    mp.set("unload_after", int64_t(kPressureCriticalSamples));
    mp.set("interval_s", double(mw_.interval_ms) / 1000.0);
    mp.set("samples", mw_.samples);
    mp.set("deferred", mw_.deferred);
    mp.set("unloads", mw_.unloads);
    mp.set("last_unload_at", mw_.unloads > 0 ? Value(int64_t(std::floor(mw_.last_unload_unix))) : Value());
    idle.set("memory_pressure", mp);
    s.set("idle", idle);
    Value dv = Value::object();
    dv.set("respect", (facts_.loaded ? cfg_ : next_).respect_dev_lock);
    dv.set("held", dev_held_);
    dv.set("owner", dev_owner_.empty() ? Value() : Value(dev_owner_));
    dv.set("path", dev_dir_.empty() ? next_.dev_lock_dir : dev_dir_);
    s.set("dev_lock", dv);
    Value q = Value::object();
    q.set("depth", int64_t(queue_.size()));
    q.set("max", cfg_.queue);
    s.set("queue", q);
    // perf2-reload-drain: the pending admin action (null when none)
    if (pend_ != kPendNone) {
        Value d = Value::object();
        d.set("action", pend_name(pend_));
        const double waited = ms_since(pend_since_);
        const double now_unix = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        d.set("since", int64_t(std::floor(now_unix - waited / 1000.0)));
        d.set("waited_ms", waited);
        d.set("waiting_for", pend_active_.empty() ? Value() : Value(pend_active_));
        d.set("ahead", int64_t(drain_ahead_ + (active_ ? 1 : 0)));
        d.set("queued_behind", int64_t(queue_.size()) - drain_ahead_);
        d.set("requests", int64_t(pend_requests_));
        s.set("drain", d);
    } else {
        s.set("drain", Value());
    }
    if (active_) {
        const Job& j = *active_;
        Value r = Value::object();
        r.set("id", j.spec.request_id);
        r.set("api", api_name(j.spec.api));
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
    t.set("cancelled", totals_cancelled_);
    t.set("cancelled_prefill_ms", totals_cancelled_prefill_ms_);
    t.set("drains", totals_drains_);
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
