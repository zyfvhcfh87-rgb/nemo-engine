// Structured event log (JSONL) -- THE contract between the `nemo` binary, the live
// diagnostics harness (tools/live_diag.sh -> tools/diag_summary.py) and whoever reads a
// run's logs after the fact. Schema id: "nemo-diag-v1". The full table lives in
// REPORT-diag.md section 1; the summary of the contract:
//
//   * One JSON object per line, UTF-8, no pretty printing, '\n' terminated.
//   * Every line carries
//       "t"    integer microseconds since the log was created (steady_clock: monotonic,
//              and non-decreasing in FILE ORDER -- stamped under the write lock)
//       "ev"   event type (below)
//       "lvl"  "error" | "warn" | "info" | "debug" | "trace"
//   * The first line is always "log_open" with "schema", "wall_epoch_us" (wall clock at
//     t = 0; add t to align with wall-clock samplers such as vm_stat), "pid", "argv".
//   * The last line of a run that did not crash is "summary" (same object as the JSON
//     the binary prints on stdout).
//
//   ev          lvl    emitted by          key fields
//   ----------  -----  ------------------  ------------------------------------------------
//   log_open    info   EventLog::open      schema, wall_epoch_us, pid, argv, build
//   init        info   main                backend, weights_dir, mmap{dense,experts}, arena{..},
//                                          kv{..}, gdp_bytes, schedule{..}, mtp{..}, init_us
//   phase       info   main                name (prefill|decode|turn), tokens, us, tok_s
//   forward     debug  Tracer              fwd, phase, slot, p0, n, us
//   layer       debug  Tracer              fwd, phase, blk, id, kind (gdp|dsa|moe|dense|readout|mtp), n, us
//                                          moe only: union (distinct experts), calls (token,expert
//                                          pairs), miss (arena reads started; wave path), waves
//                                          (experts() ops), route_us (router wait), io_us (expert
//                                          acquire + pin wait) -- ForwardObserver::moe_wave;
//                                          pred / pred_hit (experts prefetched for this layer / of
//                                          them routed), cand / cand_hit (lookahead candidates
//                                          before the vote / top-B filter), vote_all / vote_hit
//                                          [16] (candidates / routed by vote count 1..15, >=16),
//                                          vote_res / vote_res_hit [16] (of those, already resident
//                                          or loading when the prefetch was issued: no read needed)
//   kernel      debug  TimedBackend        fwd, phase, id, kind (layer context), name, n, us, clock [, r, c]
//                                          clock "host": wall time around a synchronous op (CPU);
//                                          clock "gpu": device time of the op's encoder (Metal,
//                                          batched), emitted once its command buffer completed
//                                          (on by default only when backend = metal)
//   token       info   main                step, phase, pos, emitted, ids, us, us_per_tok, fwd0, fwd1,
//                                          arena{hits,misses,pf_issued,pf_hits,evict,read_bytes,
//                                          used_bytes} (deltas for the step, used_bytes absolute),
//                                          hits_total, misses_total, mtp{drafted,accepted,rejected},
//                                          kv_bytes, gdp_bytes, rss, footprint
//   stats       info   main (/stats)       same totals as summary
//   bench       info   main                prompt_tokens, tokens, id_lo (synthetic prompt spec)
//   prefix      info   main (chat), serve  cached, common, action ("reset": cached prefix unusable;
//                                          serve: "rollback" + to (path B), "cancelled_prefill",
//                                          "reset" + trigger admin; spec auto: "reset" + spec auto
//                                          when a prefix kept by a cancel is dropped). cancelled_prefill
//                                          (perf-cancel-metrics): cached (ids kept = KV position), id,
//                                          prompt_tokens, reused, common, tokens (forwarded before the
//                                          cancel), us, tok_s, path (a|b|c|s), reason
//                                          (client|admin|shutdown|unload|overflow), spec [, mtp_rows]
//   reset       info   main (chat /reset)  -
//   residency   info   main (exit)         dense/experts_resident_frac_{start,end} (mincore of the mmaps)
//   arena_warm_save info main (warm-start) ok, trigger (exit|interval|unload), path, entries, us, error
//   listening   info   serve               host, port, admin (token set), api_key (auth on)
//   request     info   serve (per request) id, api, model, stream, prompt_tokens, cached_tokens, generated,
//                                          reasoning_tokens, path (a|b|c|s), queue_ms, ttft_ms, prefill_ms,
//                                          prefill_tok_s, decode_tok_s, total_ms, host_us, spliced,
//                                          substituted, finish (stop|length|cancelled|error),
//                                          prefilled_tokens [, error] [, cancel_reason
//                                          (client|admin|shutdown|unload|overflow), cancel_phase
//                                          (queued|prefill|decode)]. A cancelled prefill reports its
//                                          prompt / cached / path / prefill_ms / prefilled_tokens
//                                          (work done before the cancel); ttft_ms stays 0
//   unload      info   serve               ms (model + weight store teardown)
//   idle_unload info   serve (P4)          idle_s, minutes, unload_ms, snapshot (saved|current|failed|off),
//                                          prefix (saved|none|failed|off: model.advanced.prefix_persist)
//   prefix_persist info|warn serve         action (save|restore|reject|skip), slot, trigger (idle|manual|exit;
//                                          save/skip), ok, tokens, snap_tokens, mtp_rows, bytes, ms, hash_ms,
//                                          record, path, error | reason (perf-prefix-persist)
//   prefix_restore info serve (load)       restored, rejected, tokens, bytes, ms
//   prefix_spill info|warn serve           action: load (enabled, reason, entries, rejected, removed,
//                                          min_tokens, persist, file) | save (trigger reset|checkpoint|
//                                          restore, slot, entry, reason extends|empty|consumed|smallest,
//                                          tokens, keep, snap_tokens, replaced, bytes, ms, hash_ms, record,
//                                          path) | skip (trigger, slot, tokens, keep, reason unchanged|
//                                          keep_larger|covered|embedding overrides) | save_failed (warn:
//                                          ..., error) | restore (slot, entry, tokens, snap_tokens, reuse,
//                                          prev_reuse, bytes, ms, hash_ms, total_ms, record, kept, age_s,
//                                          path) | reject (warn: stage check|import|load, entry, bytes,
//                                          path, error) | remove (trigger, files, entries) | keep (trigger,
//                                          entries) (perf2-prefix-spill)
//   model_load  info   serve (P4)          trigger (startup|admin|request), ms, slots, waiting (queued requests)
//   dev_lock    info   serve (P4)          action (acquired|released|refused), dir, owner
//   shutdown    info   serve               trigger (signal|admin)
//   (serve: per-step token events are debug; prompt text is never logged)
//   eval        info   eval (start)        mode (ppl|mcq), corpus | mcq, corpus_bytes, corpus_tokens, ctx_len,
//                                          stride, windows | format, n_shot, reuse, items, items_total; chunk
//   eval_window info   eval (ppl)          w, begin, end, score_from (targets [begin,end), scored from
//                                          score_from), input, scored, nll_sum, ppl, top1, ms, tok_s
//   eval_item   info   eval (mcq)          i, line, answer, pred, pred_norm, correct, tie, nll[] (per choice),
//                                          tokens[] (continuation tokens), ctx_tokens, forwarded, ms
//   load_phase  debug  main (startup timing) phase, at_ms (from load() start), ms (phase wall),
//                                           teardown adds model_ms; emitted only with --log-level debug
//   warn        warn   anywhere            msg, ctx{..}
//   error       error  anywhere            msg, ctx{..}
//   summary     info   main (exit)         status (ok|error|usage_error|interrupted), cmd, exit_code, ...
//                                          prefilled_tokens / prefill_ms: completed prefills only;
//                                          cancelled_prefills, cancelled_prefilled_tokens,
//                                          cancelled_prefill_ms: prefills interrupted by a cancel / signal
//                                          (serve: exit_code 3 = port in use; a graceful stop is ok / 0)
//
// Levels: an event is written iff its level <= the configured level (error < warn < info
// < debug < trace). warn and error are additionally mirrored to stderr (human readable).
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace nemo {
namespace diag {

enum class Level : uint8_t { Error = 0, Warn = 1, Info = 2, Debug = 3, Trace = 4 };
const char* level_name(Level l);
bool parse_level(const std::string& s, Level* out);

// Minimal JSON object builder (insertion order kept; keys are trusted literals).
class Json {
public:
    Json& num(const char* k, double v);         // non-finite -> null
    Json& i64(const char* k, int64_t v);
    Json& u64(const char* k, uint64_t v);
    Json& b(const char* k, bool v);
    Json& str(const char* k, const std::string& v);
    Json& raw(const char* k, const std::string& json);   // pre-serialized value
    Json& obj(const char* k, const Json& o) { return raw(k, o.text()); }
    Json& ints(const char* k, const std::vector<int32_t>& v);
    // Appends o's fields after this object's (the caller keeps keys unique).
    Json& merge(const Json& o) {
        if (!o.body_.empty()) body_ += (body_.empty() ? "" : ",") + o.body_;
        return *this;
    }
    bool empty() const { return body_.empty(); }
    std::string text() const { return "{" + body_ + "}"; }
    const std::string& body() const { return body_; }
    static std::string escape(const std::string& s);   // quoted JSON string

private:
    void key(const char* k);
    std::string body_;
};

class EventLog {
public:
    static constexpr const char* kSchema = "nemo-diag-v1";
    EventLog();
    ~EventLog();
    EventLog(const EventLog&) = delete;
    EventLog& operator=(const EventLog&) = delete;

    // path "" = no file (warn+ still mirrored to stderr). Writes the log_open line.
    // Returns false (and sets *err) when the file cannot be opened.
    bool open(const std::string& path, Level level, const std::vector<std::string>& argv, std::string* err);
    void set_level(Level l) { level_ = l; }
    Level level() const { return level_; }
    bool enabled(Level l) const { return static_cast<uint8_t>(l) <= static_cast<uint8_t>(level_); }
    void set_stderr_mirror(bool on) { mirror_ = on; }
    // Optional line sink (nemo serve: /admin/logs ring + /admin/events): receives every event
    // at or below sink_level (warn/error always) as its complete JSON line (no '\n'), whether
    // or not a file is open. Called under the log lock, in file order: it must not log. Set it
    // before other threads start logging (the fast-path check reads it without the lock).
    using Sink = std::function<void(Level, const char* ev, const std::string& line)>;
    void set_sink(Sink s, Level sink_level);

    // Writes {"t":..,"ev":ev,"lvl":..,<fields>} if enabled(l). warn/error are always
    // counted and mirrored to stderr (even with no file, even below the level).
    void emit(Level l, const char* ev, const Json& fields = Json());
    void warn(const std::string& msg, const Json& ctx = Json());
    void error(const std::string& msg, const Json& ctx = Json());

    int64_t now_us() const;
    // Events are kept in memory until flush() (the driver calls it at step boundaries, so no
    // disk write lands inside a timed layer); warn/error flush immediately. maybe_flush bounds
    // the buffer during long prefills.
    void flush();
    void maybe_flush(size_t limit);
    uint64_t n_warn() const { return n_warn_; }
    uint64_t n_error() const { return n_error_; }
    const std::string& path() const { return path_; }
    // Raw fd of the log file (-1 if none), for the fatal-signal handler (which appends after
    // the last flush; events still pending in memory at a crash are lost -- at most one step).
    int fd() const;

private:
    void emit_impl(Level l, const char* ev, const Json& fields, const std::string* msg, const Json* ctx);
    void flush_locked();
    std::string pending_;
    std::chrono::steady_clock::time_point t0_;
    int64_t wall0_us_ = 0;
    Level level_ = Level::Info;
    bool mirror_ = true;
    std::FILE* f_ = nullptr;
    Sink sink_;
    Level sink_level_ = Level::Info;
    std::string path_;
    mutable std::mutex mu_;
    uint64_t n_warn_ = 0, n_error_ = 0;
};

// Process memory (mach task_vm_info): resident size and physical footprint, bytes.
struct ProcMem {
    uint64_t rss = 0, footprint = 0;
};
ProcMem proc_mem();

}  // namespace diag
}  // namespace nemo
