// The serve core (design §2): one engine thread that owns the model, a FIFO job queue
// (depth --queue, full -> 429), lifecycle commands (load / unload / reset-cache / shutdown),
// the /admin/status snapshot, the /admin/events bus and the /admin/logs ring.
//
// Threads: connection threads build prompts with the (const, thread-safe) tokenizer + template
// and submit Jobs; only the engine thread touches app::Engine (model, KV, sampler, log fields).
// Values the connection threads need (state, ctx, model facts, memory) are published into a
// mutex-guarded snapshot by the engine thread after each transition / request.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/engine_host.hpp"
#include "server/config.hpp"
#include "server/json.hpp"
#include "server/session.hpp"

namespace nemo {
namespace server {

enum class State { Unloaded, Loading, Ready, Busy, Unloading, Stopping, Error };
const char* state_name(State s);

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
    Admit submit(const std::shared_ptr<Job>& j, int* ahead);
    // Removes a job that is still queued (client went away). Returns true if it was queued.
    bool withdraw(const std::shared_ptr<Job>& j);
    int queued() const;

    // ---- admin commands -------------------------------------------------------------------
    // 202 accepted, 200 already in that state, 409 conflict (busy without force / stopping).
    int request_load(std::string* msg);
    int request_unload(bool force, std::string* msg);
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
    EventBus& bus() { return bus_; }
    LogRing& logs() { return logs_; }
    // Periodic tick from the main thread: request_progress events.
    void tick();
    // Called by the HTTP layer when a request finishes before reaching the engine (errors).
    void count_error();
    void set_listen(const std::string& host, int port);

    std::shared_ptr<const NemoTokenizer> tok;
    std::shared_ptr<const chat::ChatTemplate> tmpl;

private:
    void engine_main();
    void do_load();
    void do_unload();
    void set_state(State s, const char* reason);
    void publish_model_facts();   // engine thread: refresh the snapshot of model facts
    void on_job_end(Job& j);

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
    uint64_t reset_seq_ = 0, reset_done_ = 0;
    std::atomic<bool> stopping_{false};
    std::thread th_;
    // published model facts (engine thread writes, under mu_)
    struct Facts {
        bool loaded = false;
        int64_t ctx = 0;
        std::string backend, spec;
        double load_ms = 0;
        bool warm_ok = false;
        uint64_t warm_restored = 0;
        uint64_t dense = 0, arena_capacity = 0, arena_used = 0, kv_used = 0, kv_reserved = 0;
        bool arena_clamped = false;
        int64_t slot0_tokens = 0;
        std::string error;
    } facts_;
    int64_t totals_requests_ = 0, totals_generated_ = 0, totals_errors_ = 0;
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
