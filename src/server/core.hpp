// The serve core (design §2): one engine thread that owns the model, a FIFO job queue
// (depth --queue, full -> 429), lifecycle commands (load / unload / reset-cache / shutdown),
// the /admin/status snapshot, the /admin/events bus and the /admin/logs ring.
//
// Threads: connection threads build prompts with the (const, thread-safe) tokenizer + template
// and submit Jobs; only the engine thread touches app::Engine (model, KV, sampler, log fields).
// Values the connection threads need (state, ctx, model facts, memory) are published into a
// mutex-guarded snapshot by the engine thread after each transition / request.
//
// P4 (design §3): auto-idle + reload-on-request.
//   * Idle timer: armed when the model is loaded, nothing is active or queued, and the last
//     generation finished (or the load completed); deadline = then + idle.minutes. Only job
//     admission disarms it -- /admin/*, /health, /v1/models and count_tokens never reach the
//     core's job path, so they neither reset it nor load. On expiry the engine thread (which
//     decides under the lock that also guards admission, so no request can slip in) saves the
//     arena snapshot (skipped when the --arena-warm-interval save after the last request already
//     holds it: snapshot "current"), destroys model + weight store (app::unload; tokenizer / template stay),
//     releases the dev lock and goes `unloaded` (reason "idle"; diag event idle_unload).
//   * Autoload: with idle.autoload on, a generation request while unloaded (or unloading, or
//     in `error` after a failed load, at most one retry per 5 s) is queued and starts a load;
//     the request waits in the queue (streams already have headers + keep-alives). A failed
//     load fails the waiting requests with 503. Autoload off: 503 model_not_loaded.
//   * Dev lock (model.respect_dev_lock): taken (non-blocking) right before a load, released at
//     unload / shutdown; a held lock fails the load at once with the owner line.
//
// perf2-pressure-guard: the engine side of idle.on_memory_pressure (default on). While the model
// is `ready` and nothing is active, queued or pending (load / unload / reset-cache), the engine
// thread samples the host memory pressure (sysctl kern.memorystatus_vm_pressure_level) every
// kPressureSampleMs. kPressureCriticalSamples consecutive `critical` samples unload the idle model
// through the idle-unload path (reason "pressure"; diag event pressure_unload; the prefix caches
// are persisted when model.advanced.prefix_persist is on), decided under the admission lock like the
// idle timer. A single sample, `warning`, or anything while a request runs never unloads; a request
// that starts under critical pressure runs to completion (memory_pressure action "deferred", at most
// one log line per kPressureDeferLogS) and the streak restarts when it ends. Autoload reloads on the
// next generation request. Off: nothing is sampled (behaviour of the server before this change).
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/engine_host.hpp"
#include "server/config.hpp"
#include "server/json.hpp"
#include "server/locks.hpp"
#include "server/session.hpp"

namespace nemo {
namespace server {

enum class State { Unloaded, Loading, Ready, Busy, Unloading, Stopping, Error };
const char* state_name(State s);

// Host memory pressure (perf2-pressure-guard). The values are the dispatch levels that
// sysctl kern.memorystatus_vm_pressure_level reports: 1 normal, 2 warning, 4 critical.
enum class MemPressure : int { Unknown = 0, Normal = 1, Warning = 2, Critical = 4 };
const char* mem_pressure_name(MemPressure p);   // "unknown" | "normal" | "warning" | "critical"
// "normal" | "warning" (or "warn") | "critical" | "1" | "2" | "4"; anything else -> Unknown.
MemPressure parse_mem_pressure(const std::string& s);
struct MemSample {
    MemPressure level = MemPressure::Unknown;
    uint64_t avail_bytes = 0;   // (free + inactive + speculative) pages x page size (host_statistics64)
    bool avail_ok = false;      // avail_bytes was sampled
};
// One host sample: the sysctl level + available bytes (macOS; elsewhere Unknown / not sampled).
// override_spec (env NEMO_TEST_MEM_PRESSURE, tests only): a level name, or a path (contains '/')
// to a file whose first word is one (re-read on every sample; missing/garbled -> Unknown),
// replaces the sysctl level; available bytes are still the host's.
MemSample sample_host_memory(const std::string& override_spec = std::string());
using MemProbe = std::function<MemSample()>;

// SSE fan-out for /admin/events. Each subscriber has a bounded frame queue (overflow drops the
// subscriber: its connection closes, the GUI reconnects and re-reads /admin/status).
class EventBus {
public:
    struct Sub {
        std::deque<std::string> q;
        bool overflow = false;
    };
    std::shared_ptr<Sub> subscribe();
    void unsubscribe(const std::shared_ptr<Sub>& s);
    void publish(const char* event, const json::Value& data);
    // Frames queued for s (waits up to timeout_ms). *gone: overflow or the bus closed.
    std::vector<std::string> wait(const std::shared_ptr<Sub>& s, int timeout_ms, bool* gone);
    void close();
    size_t subscribers() const;

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::shared_ptr<Sub>> subs_;
    bool closed_ = false;
};

// The last N diag-log lines (JSONL, info and above) for /admin/logs.
class LogRing {
public:
    explicit LogRing(size_t cap = 2000) : cap_(cap) {}
    void push(std::string line);
    std::vector<std::string> tail(size_t n) const;

private:
    mutable std::mutex mu_;
    std::deque<std::string> q_;
    size_t cap_;
};

class Core {
public:
    Core(ServeConfig cfg, app::Engine& E);
    ~Core();

    // ---- configuration (live fields are read per request) --------------------------------
    ServeConfig config() const;
    // PUT /admin/config
    ConfigReport put_config(const json::Value& doc);

    // ---- engine thread -----------------------------------------------------------------
    // Starts the engine thread; with load_on_start eager it loads immediately.
    void start(bool load_now);
    // Stops: cancels the active and queued jobs, ends the engine thread (joined). The model is
    // left loaded for app::finish (which saves the snapshot).
    void stop();
    bool stopping() const { return stopping_.load(); }

    // ---- admission (connection threads) -------------------------------------------------
    enum Admit { kAdmitted, kFull, kNotLoaded, kStopping };
    // kAdmitted while loaded / loading, and while unloaded with idle.autoload on (then the job
    // waits for the load it triggers). *autoload: this admission started a load.
    Admit submit(const std::shared_ptr<Job>& j, int* ahead, bool* autoload = nullptr);
    // Would a generation request be admitted now (before building its prompt)? false: *e is the
    // answer (503 shutting down / model not loaded with the reason).
    bool admissible(ApiError* e) const;
    // The 503 for kNotLoaded (autoload off, or a recent load failure).
    ApiError not_loaded_error() const;
    // Removes a job that is still queued (client went away). Returns true if it was queued.
    bool withdraw(const std::shared_ptr<Job>& j);
    int queued() const;

    // ---- admin commands -------------------------------------------------------------------
    // perf2-reload-drain (docs/serve-api.md §9 "Graceful drain"). Without force, an unload or
    // reload requested while a request is active or queued cancels nothing: it becomes the
    // pending admin action (one at a time, the last request wins) and runs on the engine thread
    // once the requests that were active or queued at the first such request have finished
    // (202, status "draining"). Requests admitted meanwhile wait behind it. force cancels the
    // active and queued requests and acts at once (the P1 behaviour). Idle: acts at once.
    // The answer: HTTP status + JSON body ({"status","message",...}); never blocks.
    struct AdminAnswer {
        int status = 200;
        json::Value body;
    };
    AdminAnswer admin_load();
    AdminAnswer admin_unload(bool force);
    AdminAnswer admin_reload(bool force);
    // The status + message of the answers above. 202 accepted / draining, 200 already in that
    // state, 409 stopping.
    int request_load(std::string* msg);
    int request_unload(bool force, std::string* msg);
    int request_reload(bool force, std::string* msg);
    // Synchronous (waits for the engine thread). false: not loaded / timed out.
    bool reset_cache(std::string* msg);
    // Cancels the active job (reason Job::kAdmin). Returns its id ("" if none).
    std::string cancel_active();

    // ---- observation -------------------------------------------------------------------------
    State state() const;
    bool loaded() const;
    int64_t ctx() const;               // context of the loaded model (0 when unloaded)
    json::Value status_json() const;
    TurnRecord turn_record() const { return session_.record(); }
    std::vector<TurnRecord> turn_records() const { return session_.records(); }
    EventBus& bus() { return bus_; }
    LogRing& logs() { return logs_; }
    // Periodic tick from the main thread: request_progress events.
    void tick();
    // Called by the HTTP layer when a request finishes before reaching the engine (errors).
    void count_error();
    void set_listen(const std::string& host, int port);

    std::shared_ptr<const NemoTokenizer> tok;
    std::shared_ptr<const chat::ChatTemplate> tmpl;

    // Seconds of the idle timer (fractional --idle-min allowed; 0 = off).
    static double idle_seconds(const ServeConfig& c) { return c.idle_min > 0 ? c.idle_min * 60.0 : 0.0; }

    // ---- memory-pressure guard (idle.on_memory_pressure; header comment) ----------------------
    static constexpr int kPressureSampleMs = 2000;        // sampling period while ready + idle
    static constexpr int kPressureCriticalSamples = 3;    // consecutive critical samples -> unload (>= 4 s)
    static constexpr double kPressureDeferLogS = 60;      // "deferred" log throttle (critical at a request start)
    // Tests: replace the host sampler; interval_ms > 0 replaces the sampling period. Call before
    // start() (the engine thread calls the probe). Env NEMO_TEST_MEM_PRESSURE / _MS do the same
    // for the binary (read by the constructor).
    void set_memory_probe(MemProbe probe, int interval_ms = 0);

private:
    void engine_main();
    void do_load();
    void do_unload(const char* reason);
    // memory-pressure guard (engine thread; *_locked under mu_)
    bool pressure_watch_locked() const;                      // sampling allowed right now
    bool pressure_deadline_locked(Clock::time_point* t);     // next sample (schedules the first)
    void pressure_sample();                                  // sample; may unload ("pressure")
    void pressure_at_job(const Job& j);                      // a request starts: sample, restart the streak
    void pressure_log(const MemSample& s, const char* action, int streak, const Job* j);
    void set_state(State s, const char* reason);
    bool set_state_locked(State s, const char* reason);   // under mu_; true if it changed
    void announce_state(State s, const char* reason);     // events + stdout line (not under mu_)
    void publish_model_facts();   // engine thread: refresh the snapshot of model facts
    void on_job_end(Job& j);
    void arm_idle_locked();       // an idle period starts now
    // The idle deadline (under mu_): false when the timer is not running.
    bool idle_deadline_locked(Clock::time_point* dl) const;
    void fail_queued(const ApiError& e);   // engine thread: fail every queued job with e
    // perf2-reload-drain helpers (under mu_)
    bool live_locked() const;              // admissions run on the loaded (or loading / reloading) model
    // Drain: records action a (kPendUnload / kPendReload) as the pending admin action; *ev / *bus
    // get the diag fields and the /admin/events "drain" data. Returns the 202 "draining" answer.
    AdminAnswer drain_locked(int a, diag::Json* ev, json::Value* bus);
    // An immediate or forced action replaces a pending one: clears it (*ev: diag fields, else empty).
    void drop_pending_locked(const char* why, diag::Json* ev);
    // force: cancels the active and queued requests with reason r; returns the active id ("" if none).
    std::string cancel_all_locked(int r, int* queued);
    void acquire_dev_lock(const ServeConfig& n);   // engine thread; throws on a held lock
    void release_dev_lock(bool log = true);

    app::Engine& E_;
    Session session_;
    mutable std::mutex mu_;           // guards everything below except atomics
    std::condition_variable cv_;
    ServeConfig cfg_;                 // live config (engine options of the next load in next_)
    ServeConfig next_;                // config for the next load (PUT /admin/config reload tier)
    std::vector<std::string> pending_reload_, pending_restart_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::shared_ptr<Job> active_;
    State state_ = State::Unloaded;
    std::string reason_ = "init";
    int printed_ = -1;                // last state printed on stdout
    bool want_load_ = false, want_unload_ = false, want_reset_ = false;
    std::string load_trigger_ = "startup";   // startup | admin | request (diag)
    std::string unload_reason_ = "manual";   // reason of the next want_unload_ (manual | reload)
    // perf2-reload-drain: the pending admin action (graceful drain)
    enum Pending : int { kPendNone = 0, kPendUnload = 1, kPendReload = 2 };
    int pend_ = kPendNone;
    Clock::time_point pend_since_{};   // the first drain request of this drain
    int drain_ahead_ = 0;              // queued jobs admitted before the drain (the front of queue_)
    std::string pend_active_;          // the request active at the first drain request
    int pend_ran_ = 0;                 // jobs that ended while the drain was pending
    int pend_requests_ = 0;            // drain requests folded into this one
    bool reloading_ = false;           // a reload's unload is scheduled / running: admissions wait for its load
    int64_t totals_drains_ = 0;        // drains completed
    uint64_t reset_seq_ = 0, reset_done_ = 0;
    std::atomic<bool> stopping_{false};
    std::thread th_;
    // idle timer (design §3)
    bool idle_armed_ = false;
    Clock::time_point idle_since_{};
    Clock::time_point last_load_fail_{};
    bool load_failed_ = false;
    static constexpr double kAutoloadRetryS = 5.0;   // error state: one autoload retry per 5 s
    bool arena_dirty_ = false;        // engine thread: a request ran since the last snapshot save
    int test_load_delay_ms_ = 0;      // env NEMO_TEST_LOAD_DELAY_MS (tests only): sleep before each load
    int test_prefill_delay_ms_ = 0;   // env NEMO_TEST_PREFILL_DELAY_MS (tests only): sleep after each prefill forward
    // memory-pressure guard: probe + settings are fixed before start(); the rest is under mu_
    struct MemWatch {
        MemProbe probe;                     // engine thread only
        std::string source = "sysctl";      // sysctl | env (NEMO_TEST_MEM_PRESSURE) | test
        int interval_ms = kPressureSampleMs;
        bool scheduled = false;             // a sample is scheduled at `next` (this idle period)
        Clock::time_point next{};
        bool have = false;                  // s / at_unix hold a sample
        MemSample s;                        // the last sample
        double at_unix = 0;
        int streak = 0;                     // consecutive critical samples in this idle period
        Clock::time_point streak_since{};
        int64_t samples = 0, unloads = 0, deferred = 0;
        double last_unload_unix = 0;
    } mw_;
    MemPressure mw_logged_ = MemPressure::Unknown;   // engine thread: the level the log last reported
    Clock::time_point mw_defer_logged_{};            // engine thread: last "deferred" log line
    bool mw_defer_any_ = false;
    struct PressureUnload {                          // engine thread: what triggered do_unload("pressure")
        MemSample s;
        int samples = 0;
        double critical_s = 0;
    } mw_unload_;
    int test_decode_delay_ms_ = 0;    // env NEMO_TEST_DECODE_DELAY_MS (tests only): sleep after each decode forward
    // dev lock (engine thread mutates; status reads under mu_)
    DevLock dev_lock_;
    bool dev_held_ = false;
    std::string dev_owner_, dev_dir_;   // ours while held, else the foreign owner of the last refusal
    // published model facts (engine thread writes, under mu_)
    struct Facts {
        bool loaded = false;
        int64_t ctx = 0;
        std::string backend, spec;
        double load_ms = 0;
        bool warm_ok = false;
        uint64_t warm_restored = 0;
        int restore_pct = kDefaultArenaRestorePct;
        uint64_t warm_bytes = 0, warm_failed = 0;
        uint64_t dense = 0, arena_capacity = 0, arena_used = 0, kv_used = 0, kv_reserved = 0;
        bool arena_clamped = false;
        // perf-arena-automax: the load-time budget + GPU memory picture
        std::string arena_reason;
        uint64_t arena_requested = 0, avail_at_load = 0, headroom_at_load = 0, staging_planned = 0;
        uint64_t gpu_dense = 0, gpu_bound = 0, recommended_working_set = 0, max_buffer = 0;
        int64_t wired_limit_mb = -1;
        int64_t slot0_tokens = 0;
        std::vector<SlotInfo> slots;
        std::string error;
    } facts_;
    int64_t totals_requests_ = 0, totals_generated_ = 0, totals_errors_ = 0;
    int64_t totals_cancelled_ = 0;              // cancelled requests (any phase)
    double totals_cancelled_prefill_ms_ = 0;    // prefill wall time lost to cancels during prefill
    std::string listen_host_;
    int listen_port_ = 0;
    std::chrono::steady_clock::time_point t_start_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_progress_{};
    std::chrono::steady_clock::time_point last_save_ = std::chrono::steady_clock::now();   // warm-start interval save
    EventBus bus_;
    LogRing logs_;
};

}  // namespace server
}  // namespace nemo
