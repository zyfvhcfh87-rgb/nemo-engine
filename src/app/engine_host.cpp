// Engine host: see engine_host.hpp. Code moved from src/main.cpp (P0, no behaviour change
// for chat / bench); serve additions are marked "serve:".
#include "app/engine_host.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <thread>

#include "core/image_io.hpp"

namespace nemo {
namespace app {

using diag::Json;
using diag::Level;

int64_t to_i64(const std::string& flag, const std::string& v) {
    char* end = nullptr;
    errno = 0;
    const long long x = std::strtoll(v.c_str(), &end, 10);
    if (errno || !end || *end || v.empty()) throw UsageError("bad integer for " + flag + ": '" + v + "'");
    return x;
}
double to_f64(const std::string& flag, const std::string& v) {
    char* end = nullptr;
    errno = 0;
    const double x = std::strtod(v.c_str(), &end);
    if (errno || !end || *end || v.empty()) throw UsageError("bad number for " + flag + ": '" + v + "'");
    return x;
}

bool on_off(const std::string& flag, const std::string& v) {
    if (v == "on") return true;
    if (v == "off") return false;
    throw UsageError(flag + " must be on or off");
}

bool parse_common_option(const std::string& a, const std::function<std::string()>& val, Opts& o) {
    if (a == "--weights-dir") o.weights_dir = val();
    else if (a == "--backend") o.backend = val();
    else if (a == "--log-file") o.log_file = val();
    else if (a == "--log-level") o.log_level = val();
    else if (a == "--kernel-events") o.kernel_events = val();
    else if (a == "--summary-file") o.summary_file = val();
    else if (a == "--chunk") o.chunk = int(to_i64(a, val()));
    else if (a == "--prefill-block") o.prefill_block = int(to_i64(a, val()));
    else if (a == "--ctx") {
        o.ctx = to_i64(a, val());
        o.ctx_set = true;
    }
    else if (a == "--arena-mb") {
        const std::string v = val();
        if (v == "auto-max") {
            o.arena_size_policy = "auto-max";
            o.arena_mb = kArenaMaxMB;   // the request ceiling; the load-time clamp decides
        } else if (v == "auto") {
            // the serve default: 60 % rule on the exact GPU dense + planned caches + staging, <= 24 GiB
            o.arena_size_policy = "auto";
            o.arena_mb = int64_t(kArenaLegacyMaxBytes >> 20);   // the ceiling; NemoModel resolves it at load
        } else {
            o.arena_mb = to_i64(a, v);
            o.arena_size_policy.clear();
        }
    }
    else if (a == "--memory-target-gb") o.memory_target_gb = to_f64(a, val());
    else if (a == "--memory-reserve-gb") o.memory_reserve_gb = to_f64(a, val());
    else if (a == "--io-threads") o.io_threads = int(to_i64(a, val()));
    else if (a == "--no-prefetch") o.prefetch = false;
    else if (a == "--prefetch-depth") o.prefetch_depth = int(to_i64(a, val()));
    else if (a == "--prefetch-width") {
        o.prefetch_width = int(to_i64(a, val()));
        o.prefetch_width_set = true;
    }
    else if (a == "--prefetch-vote") o.prefetch_vote = int(to_i64(a, val()));
    else if (a == "--prefetch-vote-min-n") o.prefetch_vote_min_n = int(to_i64(a, val()));
    else if (a == "--prefetch-top-b") o.prefetch_top_b = int(to_i64(a, val()));
    else if (a == "--prefetch-budget") o.prefetch_budget = int(to_i64(a, val()));
    else if (a == "--prefetch-first-moe") o.prefetch_first_moe = on_off(a, val());
    else if (a == "--mtp-append") o.mtp_append = val();
    else if (a == "--no-demand-request") o.demand_request = false;
    else if (a == "--demote-unused-prefetch") o.demote_unused = on_off(a, val());
    else if (a == "--io-nocache") o.io_nocache = true;
    else if (a == "--arena-policy") o.arena_policy = val();
    else if (a == "--arena-slru-protected") o.arena_slru_protected = to_f64(a, val());
    else if (a == "--arena-trace") o.arena_trace = val();
    else if (a == "--arena-warm") o.arena_warm = on_off(a, val());
    else if (a == "--no-arena-warm") o.arena_warm = false;
    else if (a == "--arena-warm-file") o.arena_warm_file = val();
    else if (a == "--arena-warm-save") o.arena_warm_save = on_off(a, val());
    else if (a == "--arena-restore-pct") {
        const int64_t pct = to_i64(a, val());
        if (pct < 0 || pct > 100) throw UsageError("--arena-restore-pct must be in 0..100");
        o.arena_restore_pct = int(pct);
    }
    else if (a == "--arena-warm-interval") {
        o.arena_warm_interval = to_f64(a, val());
        o.arena_warm_interval_set = true;
    } else if (a == "--arena-warm-prefetched") o.arena_warm_prefetched = on_off(a, val());
    else if (a == "--dense-warm-threads") o.warm_threads = int(to_i64(a, val()));
    else if (a == "--resident-at-load") o.resident_at_load = on_off(a, val());
    else if (a == "--expert-waves") o.expert_waves = on_off(a, val());
    else if (a == "--grouped-experts") o.grouped_experts = on_off(a, val());
    else if (a == "--tiled-dense") o.tile_dense = on_off(a, val());
    else if (a == "--sw-dense") o.sw_dense = val();
    else if (a == "--mma-dense") {
        const std::string v = val();
        o.mma_dense = v == "off" ? 0 : int(to_i64(a, v));
    }
    else if (a == "--mma-dense-small") {
        const std::string v = val();
        const int64_t n = v == "off" ? 0 : to_i64(a, v);
        if (n < 0 || n > BackendOptions::kMmaSmallMaxN) throw UsageError("--mma-dense-small expects off or 0..16");
        o.mma_dense_small = int(n);
    }
    else if (a == "--mma-xs") o.mma_xs = on_off(a, val());
    else if (a == "--wide-small-tb") o.wide_small_tb = on_off(a, val());
    else if (a == "--mma-experts") {
        const std::string v = val();
        o.mma_experts = v == "off" ? 0 : int(to_i64(a, v));
    }
    else if (a == "--mma-experts-xs") o.mma_experts_xs = on_off(a, val());
    else if (a == "--lm-head") o.lm_head = val();
    else if (a == "--lm-head-check") o.lm_head_check = true;
    else if (a == "--dense") o.dense = val();
    else if (a == "--dense-skip") o.dense_skip = val();
    else if (a == "--dense-wide") o.dense_wide = on_off(a, val());
    else if (a == "--dense-check") o.dense_check = true;
    else if (a == "--mtp") o.mtp = val();
    else if (a == "--mtp-depth") o.mtp_depth = int(to_i64(a, val()));
    else if (a == "--spec") o.spec = val();
    else if (a == "--spec-depth") o.spec_depth = int(to_i64(a, val()));
    else if (a == "--lookup-ngram") o.lookup_ngram = int(to_i64(a, val()));
    else if (a == "--lookup-min-ngram") o.lookup_min_ngram = int(to_i64(a, val()));
    else if (a == "--mtp2-thresh") o.mtp2_thresh = float(to_f64(a, val()));
    else if (a == "--mtp2-q2-thresh") o.mtp2_q2_thresh = float(to_f64(a, val()));
    else if (a == "--spec-cost-d1") o.spec_cost_d1 = to_f64(a, val());
    else if (a == "--spec-cost-d2") o.spec_cost_d2 = to_f64(a, val());
    else if (a == "--spec-gate-close") o.spec_gate_close = to_f64(a, val());
    else if (a == "--spec-gate-close-flat") o.spec_gate_close_flat = to_f64(a, val());
    else if (a == "--spec-cost-calib") o.spec_cost_calib = on_off(a, val());
    else if (a == "--spec-gate-backoff") o.spec_gate_backoff = int(to_i64(a, val()));
    else if (a == "--temp") o.temp = float(to_f64(a, val()));
    else if (a == "--top-p") o.top_p = float(to_f64(a, val()));
    else if (a == "--min-p") o.min_p = float(to_f64(a, val()));
    else if (a == "--seed") o.seed = uint64_t(to_i64(a, val()));
    else if (a == "--kernels-dir") o.kernels_dir = val();
    else if (a == "--tekken") o.tekken = val();
    else if (a == "--stall-factor") o.stall_factor = to_f64(a, val());
    else if (a == "--prefix-checkpoints") o.prefix_checkpoints = int(to_i64(a, val()));
    else if (a == "--prefix-persist") o.prefix_persist = on_off(a, val());
    else if (a == "--prefix-persist-file") o.prefix_persist_file = val();
    else if (a == "--prefix-spill") o.prefix_spill = on_off(a, val());
    else if (a == "--prefix-spill-file") o.prefix_spill_file = val();
    else if (a == "--prefix-spill-min-tokens") o.prefix_spill_min_tokens = to_i64(a, val());
    else return false;
    return true;
}

// nemo eval (src/app/eval.hpp): exactly one mode, mode-specific flags only with their mode,
// window bounds. --ctx: when given it must hold a window; when not, eval sizes it to the run.
static void validate_eval_opts(Opts& o) {
    auto seen = [&](const char* f) { return std::find(o.eval_flags.begin(), o.eval_flags.end(), f) != o.eval_flags.end(); };
    const bool ppl = seen("--corpus"), mcq = seen("--mcq");
    if (ppl && mcq) throw UsageError("--corpus and --mcq are exclusive (one eval mode per run)");
    if (!ppl && !mcq) throw UsageError("eval needs --corpus FILE (perplexity) or --mcq FILE.jsonl (multiple choice)");
    o.eval_mode = ppl ? "ppl" : "mcq";
    static const char* const kPpl[] = {"--ctx-len", "--stride", "--max-windows"};
    static const char* const kMcq[] = {"--n-shot", "--max-items", "--mcq-format", "--mcq-reuse"};
    for (const char* f : kPpl)
        if (mcq && seen(f)) throw UsageError(std::string(f) + " is a --corpus (perplexity) option");
    for (const char* f : kMcq)
        if (ppl && seen(f)) throw UsageError(std::string(f) + " is an --mcq (multiple choice) option");
    if (o.ctx_len < 2) throw UsageError("--ctx-len must be >= 2 (BOS + at least one token)");
    if (seen("--stride") && (o.stride < 1 || o.stride > o.ctx_len))
        throw UsageError("--stride must be 1..--ctx-len (" + std::to_string(o.ctx_len) + "); omit it for disjoint windows");
    if (o.max_windows < 0) throw UsageError("--max-windows must be >= 0 (0 = all)");
    if (o.max_items < 0) throw UsageError("--max-items must be >= 0 (0 = all)");
    if (o.n_shot < 0) throw UsageError("--n-shot must be >= 0");
    if (o.mcq_format != "cloze" && o.mcq_format != "letters") throw UsageError("--mcq-format must be cloze or letters");
    if (ppl && o.ctx_set && o.ctx < o.ctx_len)
        throw UsageError("--ctx-len " + std::to_string(o.ctx_len) + " exceeds --ctx " + std::to_string(o.ctx) +
                         " (the KV capacity): raise --ctx or omit it (eval sizes it to --ctx-len)");
    if ((!o.spec.empty() && o.spec != "off") || o.mtp != "off")
        throw UsageError("eval is teacher-forced: no speculative decoding (--spec / --mtp must be off)");
}

int effective_prefetch_width(const Opts& o) {
    return o.spec == "auto" && !o.prefetch_width_set ? 0 : o.prefetch_width;
}

bool effective_demote_unused(const Opts& o) {
    // --spec auto used to force this on. Opts defaults it on, so the old auto behaviour is kept for every
    // config that does not ask otherwise; an explicit --demote-unused-prefetch off (or the config key false)
    // now wins under auto too (the prefill A/B of REPORT-perf-prefetch-mtp.md §8 Q3 needs the off switch).
    return o.demote_unused;
}

SpecGateConfig spec_gate_config(const Opts& o) {
    SpecGateConfig g;
    g.cost_d1 = o.spec_cost_d1;
    g.cost_d2 = o.spec_cost_d2;
    g.close = o.spec_gate_close;
    g.close_flat = o.spec_gate_close_flat;
    g.calibrate = o.spec_cost_calib;
    g.backoff_max = o.spec_gate_backoff;
    return g;
}

void validate_opts(Opts& o) {
    if (o.weights_dir.empty()) throw UsageError("--weights-dir is required");
    if (o.backend != "cpu" && o.backend != "metal") throw UsageError("--backend must be cpu or metal");
    if (o.kernel_events != "auto" && o.kernel_events != "on" && o.kernel_events != "off")
        throw UsageError("--kernel-events must be auto, on or off");
    if (o.mtp != "auto" && o.mtp != "on" && o.mtp != "off") throw UsageError("--mtp must be auto, on or off");
    if (o.mtp_depth < 1 || o.mtp_depth > kMtpDepth) throw UsageError("--mtp-depth must be 1..3");
    if (!o.spec.empty() && o.spec != "off" && o.spec != "mtp" && o.spec != "lookup" && o.spec != "auto")
        throw UsageError("--spec must be off, mtp, lookup or auto");
    if (o.spec_depth < 0 || o.spec_depth > kMaxDraft) throw UsageError("--spec-depth must be 1..8");
    if (o.spec == "mtp" && o.spec_depth > kMtpDepth) throw UsageError("--spec mtp: --spec-depth must be 1..3");
    if (o.lookup_min_ngram < 1 || o.lookup_ngram < o.lookup_min_ngram) throw UsageError("--lookup-ngram must be >= --lookup-min-ngram >= 1");
    if (o.mtp2_thresh < 0.f || o.mtp2_q2_thresh < 0.f) throw UsageError("--mtp2-thresh / --mtp2-q2-thresh must be >= 0");
    if (!(o.spec_cost_d1 >= 1.0 && o.spec_cost_d1 <= 8.0) || !(o.spec_cost_d2 >= 1.0 && o.spec_cost_d2 <= 8.0))
        throw UsageError("--spec-cost-d1 / --spec-cost-d2 must be 1..8 (plain-step units)");
    if (!(o.spec_gate_close > 0.0 && o.spec_gate_close <= 2.0) || !(o.spec_gate_close_flat > 0.0 && o.spec_gate_close_flat <= 2.0))
        throw UsageError("--spec-gate-close / --spec-gate-close-flat must be in (0, 2]");
    if (o.spec_gate_backoff < 1 || o.spec_gate_backoff > 64) throw UsageError("--spec-gate-backoff must be 1..64");
    if (o.lm_head != "bf16" && o.lm_head != "int8") throw UsageError("--lm-head must be bf16 or int8");
    if (o.sw_dense != "off" && o.sw_dense != "multi" && o.sw_dense != "all") throw UsageError("--sw-dense must be off, multi or all");
    if (o.mma_dense < 0) throw UsageError("--mma-dense must be off or a token count >= 1");
    if (o.mma_dense_small < 0 || o.mma_dense_small > BackendOptions::kMmaSmallMaxN)
        throw UsageError("--mma-dense-small must be off or 1..16 tokens");
    if (o.mma_experts < 0) throw UsageError("--mma-experts must be off or a token count >= 1");
    if (o.lm_head_check && o.lm_head != "int8") throw UsageError("--lm-head-check needs --lm-head int8");
    if (o.dense != "bf16" && o.dense != "int8") throw UsageError("--dense must be bf16 or int8");
    if (o.dense_check && o.dense != "int8") throw UsageError("--dense-check needs --dense int8");
    if ((!o.logits_dump.empty() || !o.logits_ref.empty()) && (o.cmd != "bench" || o.mtp == "on"))
        throw UsageError("--logits-dump / --logits-ref are bench options and need --mtp off");
    if (o.chunk <= 0 || o.ctx <= 0 || o.arena_mb <= 0 || o.io_threads < 0 || o.warm_threads < 0) throw UsageError("sizes must be positive");
    if (o.prefill_block < 0 || o.prefill_block > 8192)
        throw UsageError("--prefill-block must be 0..8192 tokens (0 = off; below 2 x --chunk it has no effect)");
    if (o.arena_mb > kArenaMaxMB)
        throw UsageError("--arena-mb must be at most 38912 MiB (38 GiB): the expert arena is one no-copy MTLBuffer and "
                         "Metal's maxBufferLength is 38.88 GiB on the M5 Max (39 GiB is refused)");
    if (o.ctx > kMaxCtxTokens)
        throw UsageError("--ctx must be at most 1048576 (the model's max_position_embeddings; no rope scaling)");
    if (!(o.memory_target_gb == 0 || (o.memory_target_gb >= 8 && o.memory_target_gb <= 1024)))
        throw UsageError("--memory-target-gb must be 0 (off) or 8..1024");
    if (!(o.memory_reserve_gb >= 4 && o.memory_reserve_gb <= 16)) throw UsageError("--memory-reserve-gb must be 4..16");
    if (o.arena_warm_interval < 0) throw UsageError("--arena-warm-interval must be >= 0");
    if ((o.cmd == "chat" || o.cmd == "serve") && !o.arena_warm_interval_set) o.arena_warm_interval = 60.0;
    if (o.prefetch_depth < 1 || o.prefetch_depth > 2) throw UsageError("--prefetch-depth must be 1 or 2");
    if (o.prefetch_width < 0) throw UsageError("--prefetch-width must be >= 0");
    if (o.prefetch_vote < 0 || o.prefetch_vote > 512) throw UsageError("--prefetch-vote must be 0..512 (0 = plain union)");
    if (o.prefetch_vote_min_n < 1 || o.prefetch_vote_min_n > 65536) throw UsageError("--prefetch-vote-min-n must be 1..65536");
    if (o.prefetch_top_b < 0 || o.prefetch_top_b > 512) throw UsageError("--prefetch-top-b must be 0..512 (0 = no cap)");
    if (o.prefetch_budget < 0 || o.prefetch_budget > 512)
        throw UsageError("--prefetch-budget must be 0..512 (0 = off; reads per layer per prefill forward)");
    if (o.mtp_append != "full" && o.mtp_append != "kv") throw UsageError("--mtp-append must be full or kv");
    if (o.prefix_checkpoints < 0 || o.prefix_checkpoints > 64) throw UsageError("--prefix-checkpoints must be 0..64");
    if (o.prefix_checkpoints > 0 && o.cmd != "serve")
        throw UsageError("--prefix-checkpoints is a serve option (prefix rollback across requests)");
    if ((o.prefix_persist || !o.prefix_persist_file.empty()) && o.cmd != "serve")
        throw UsageError("--prefix-persist is a serve option (prefix cache across unload / reload)");
    if (o.prefix_spill_min_tokens < 1 || o.prefix_spill_min_tokens > kMaxCtxTokens)
        throw UsageError("--prefix-spill-min-tokens must be 1..1048576");
    if ((o.prefix_spill || !o.prefix_spill_file.empty() || o.prefix_spill_min_tokens != Opts{}.prefix_spill_min_tokens) &&
        o.cmd != "serve")
        throw UsageError("--prefix-spill is a serve option (prefix cache spilled to disk across slot reuse)");
    {
        ArenaPolicy ap;
        if (!parse_arena_policy(o.arena_policy, &ap)) throw UsageError("--arena-policy must be lru or slru");
    }
    if (!(o.arena_slru_protected >= 0.05 && o.arena_slru_protected <= 0.95))
        throw UsageError("--arena-slru-protected must be in 0.05..0.95");
    if (o.cmd == "bench" && (o.tokens <= 0 || o.prompt <= 0)) throw UsageError("--tokens and --prompt must be > 0");
    if (o.cmd == "chat" && o.max_tokens <= 0) throw UsageError("--max-tokens must be > 0");
    if (o.cmd == "vision" && (o.image.empty() || o.out.empty())) throw UsageError("vision needs --image and --out");
    if ((o.cmd == "bench" || o.cmd == "eval") && !o.image.empty()) throw UsageError("--image is a chat / vision option");
    if (o.cmd != "vision" && !o.out.empty()) throw UsageError("--out is a vision option");
    if (o.cmd != "vision" && o.cmd != "eval" && o.json) throw UsageError("--json is a vision / eval option");
    if (o.cmd != "eval" && !o.eval_flags.empty()) throw UsageError(o.eval_flags.front() + " is an eval option");
    if (o.cmd == "eval") validate_eval_opts(o);
    // The speculative sessions prefill token ids only (no embedding overrides): an image
    // conversation decodes plainly.
    if (o.cmd == "chat" && !o.image.empty() && ((!o.spec.empty() && o.spec != "off") || o.mtp != "off"))
        throw UsageError("chat --image needs --spec off (speculative decoding does not carry image embeddings)");
}

// =====================================================================================
// signals
// =====================================================================================
std::atomic<int> g_stop{0};
int g_log_fd = -1;
const char* volatile g_phase = "startup";
const char* g_cmd = "?";
std::chrono::steady_clock::time_point g_t0;

// Async-signal-safe: one complete JSON line appended to the log fd with write(2).
static void write_signal_record(const char* what, int sig) {
    char buf[384];
    const long long t = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - g_t0).count();
    const int n = std::snprintf(buf, sizeof buf,
                                "{\"t\":%lld,\"ev\":\"error\",\"lvl\":\"error\",\"msg\":\"%s %d\",\"ctx\":{\"phase\":\"%s\",\"signal\":%d}}\n",
                                t, what, sig, g_phase, sig);
    if (g_log_fd >= 0 && n > 0) (void)!write(g_log_fd, buf, size_t(n));
}

void (*volatile g_signal_exit_hook)() = nullptr;

static void on_stop(int sig) {
    if (g_stop.fetch_add(1) > 0) {   // second signal: record it, then die now
        write_signal_record("second stop signal, exiting without summary: signal", sig);
        if (g_signal_exit_hook) g_signal_exit_hook();
        std::signal(sig, SIG_DFL);
        std::raise(sig);
    }
}

// Crash record: one error line appended to the log (after its last flush -- events still
// pending in memory, at most the current step, are lost) + the crash summary on stdout.
// write(2) from a fixed buffer only: no stdio flush (its locks may be held by the crashed
// thread). alarm(2) is a watchdog in case anything here still blocks. Runs on an alternate
// stack, so a stack overflow is recorded too.
static void on_crash(int sig) {
    alarm(2);
    write_signal_record("fatal signal", sig);
    char buf[384];
    const int n = std::snprintf(buf, sizeof buf, "{\"status\":\"crash\",\"cmd\":\"%s\",\"signal\":%d,\"phase\":\"%s\",\"exit_code\":%d}\n",
                      g_cmd, sig, g_phase, 128 + sig);
    if (n > 0) (void)!write(1, buf, size_t(n));
    if (g_signal_exit_hook) g_signal_exit_hook();
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

void install_signals() {
    struct sigaction sa {};
    sa.sa_handler = on_stop;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;   // no SA_RESTART: a blocked stdin read returns EINTR
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);    // terminal closed: same graceful stop
    std::signal(SIGPIPE, SIG_IGN);      // a dead stdout reader -> EPIPE, not a silent death
    static std::vector<char> alt(size_t(1) << 16);
    stack_t ss {};
    ss.ss_sp = alt.data();
    ss.ss_size = alt.size();
    sigaltstack(&ss, nullptr);
    struct sigaction ca {};
    ca.sa_handler = on_crash;
    sigemptyset(&ca.sa_mask);
    ca.sa_flags = SA_ONSTACK | SA_RESETHAND;
    for (int s : {SIGSEGV, SIGBUS, SIGABRT, SIGILL, SIGFPE}) sigaction(s, &ca, nullptr);
}

bool stop_in_prefill() { return g_stop.load() > 0 && std::strcmp(g_phase, "prefill") == 0; }
// =====================================================================================
// small system probes
// =====================================================================================
uint64_t sysctl_u64(const char* name) {
    uint64_t v = 0;
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return 0;
    return v;
}

int64_t wired_limit_mb() {
    size_t len = 0;
    if (sysctlbyname("iogpu.wired_limit_mb", nullptr, &len, nullptr, 0) != 0 || len == 0 || len > 8) return -1;
    uint64_t v = 0;
    if (sysctlbyname("iogpu.wired_limit_mb", &v, &len, nullptr, 0) != 0) return -1;
    if (len == 4) return int64_t(int32_t(uint32_t(v)));
    return int64_t(v);
}

GpuMemory gpu_memory(const Engine& E) {
    GpuMemory g;
    g.wired_limit_mb = wired_limit_mb();
    if (!E.m) return g;
    const Backend::MemLimits lim = E.m->backend().mem_limits();
    g.max_buffer = lim.max_buffer;
    g.recommended_working_set = lim.recommended_working_set;
    const LayerSchedule& sc = E.m->schedule();
    const ArenaBudgetInfo& abi = E.m->arena_budget_info();
    g.gpu_dense = E.m->gpu_dense_bytes();
    g.arena = E.has_arena() ? E.m->arena().capacity_bytes() : 0;
    g.caches = (sc.n_dsa > 0 ? E.m->kv().reserved_bytes() : 0) + (sc.n_indexer > 0 ? E.m->indexer().reserved_bytes() : 0) +
               E.gdp_bytes();
    if (E.m->has_mtp_caches()) g.caches += E.m->mtp_kv().reserved_bytes() + E.m->mtp_indexer().reserved_bytes();
    g.staging = abi.staging_bytes;   // every budget path computes it (perf2-budget-exact)
    g.gpu_bound = g.gpu_dense + g.arena + g.caches;
    const Backend::StagingInfo st = E.m->backend().staging_info();
    g.staging_now = st.bytes;
    g.staging_peak = st.peak;
    const Backend::ScratchStats ss = E.m->backend().scratch_stats();
    g.scratch_private = uint64_t(ss.dsa_scores) + ss.dsa_topk + ss.mqa_part + ss.mma_part + ss.gdp_scratch + ss.expert_h;
    g.stage_demand_peak = ss.stage_demand_peak;
    const Backend::UnboundRegions ub = E.m->backend().unbound_regions();
    g.unbound_regions = ub.count;
    g.unbound_largest = ub.largest;
    return g;
}

// The prefill scratch bound's terms (init.arena.staging_bound; zeros on CPU).
static diag::Json staging_bound_json(const StagingShape& sh, BackendKind k) {
    const StagingBound b = k == BackendKind::Metal ? prefill_staging_bound(sh) : StagingBound{};
    diag::Json j;
    j.i64("chunk", sh.chunk).i64("block_rows", sh.block_rows).i64("ctx", sh.ctx).u64("shared_demand", b.shared_demand).u64("readout", b.readout)
        .u64("shared", b.shared).u64("gdp", b.gdp).u64("experts", b.experts).u64("dsa_scores", b.dsa_scores)
        .u64("dsa_topk", b.dsa_topk).u64("mqa", b.mqa).u64("mma", b.mma).u64("workspace", b.workspace).u64("margin", b.margin).u64("total", b.total);
    return j;
}

diag::Json gpu_memory_json(const GpuMemory& g) {
    diag::Json j;
    j.u64("gpu_dense_bytes", g.gpu_dense).u64("arena_bytes", g.arena).u64("caches_bytes", g.caches)
        .u64("gpu_bound_bytes", g.gpu_bound).u64("planned_staging_bytes", g.staging)
        .u64("staging_bytes", g.staging_now).u64("staging_peak_bytes", g.staging_peak)
        .u64("scratch_private_bytes", g.scratch_private).u64("stage_demand_peak_bytes", g.stage_demand_peak)
        .u64("max_buffer_length", g.max_buffer).u64("recommended_working_set", g.recommended_working_set)
        .i64("wired_limit_mb", g.wired_limit_mb).u64("unbound_regions", g.unbound_regions)
        .u64("unbound_largest_bytes", g.unbound_largest);
    return j;
}

// Fraction of a mapping resident in memory (mincore: no page is faulted in). The scan is
// chunked over threads: the kernel page-table walk of a 49.6 GB mapping costs ~0.8 s on one
// core at every init/exit diagnostic, ~10x less split over the page-aligned chunks.
double resident_frac(const uint8_t* base, size_t len) {
    if (!base || !len) return 0.0;
    const size_t pg = size_t(getpagesize());
    const size_t np = (len + pg - 1) / pg;
    auto count_chunk = [](const uint8_t* a, size_t pgs, size_t* out) {
        std::vector<char> v(pgs);
        if (mincore(const_cast<uint8_t*>(a), pgs * size_t(getpagesize()), v.data()) != 0) return false;
        size_t r = 0;
        for (char c : v) r += (c & 1) ? 1 : 0;
        *out = r;
        return true;
    };
    if (np < 8192) {
        size_t r = 0;
        if (!count_chunk(base, np, &r)) return -1.0;
        return double(r) / double(np);
    }
    unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    nt = std::min(nt, unsigned(np / 4096));
    const size_t per = (np + nt - 1) / nt;
    std::vector<size_t> counts(nt, 0);
    std::vector<char> ok(nt, 1);
    auto work = [&](unsigned k) {
        const size_t p0 = size_t(k) * per;
        if (p0 >= np) return;
        const size_t p1 = std::min(np, p0 + per);
        ok[k] = count_chunk(base + p0 * pg, p1 - p0, &counts[k]) ? 1 : 0;
    };
    std::vector<std::thread> ts;
    for (unsigned k = 1; k < nt; ++k) ts.emplace_back(work, k);
    work(0);
    for (std::thread& t : ts) t.join();
    size_t r = 0;
    for (unsigned k = 0; k < nt; ++k) {
        if (!ok[k]) return -1.0;
        r += counts[k];
    }
    return double(r) / double(np);
}

uint64_t file_size(const std::string& p) {
    struct stat st {};
    return stat(p.c_str(), &st) == 0 ? uint64_t(st.st_size) : 0;
}

double pct(std::vector<double> v, double q) {   // nearest rank
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t k = size_t(q / 100.0 * double(v.size()) + 0.999999);
    if (k < 1) k = 1;
    if (k > v.size()) k = v.size();
    return v[k - 1];
}

double Stats::LmCheck::median_l2() const {
    if (l2s.empty()) return 0.0;
    std::vector<double> v(l2s);
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(v.size() / 2), v.end());
    return v[v.size() / 2];
}

Engine::~Engine() {
    if (ldump) std::fclose(ldump);
    if (lref) std::fclose(lref);
}

void Engine::phase(const char* p) {
    g_phase = p;
    if (tr) tr->set_phase(p);
}

uint64_t Engine::kv_bytes() const {
    if (!m) return 0;
    uint64_t b = 0;
    const KVCache& kv = m->kv();
    const int ns = std::max(1, n_slots);   // every slot's rows (serve --slots 2)
    for (int s = 0; s < ns; ++s) {
        for (int l = 0; l < kv.n_layers(); ++l) b += uint64_t(kv.length(l, s)) * kv.row_bytes() * 2;
        if (m->schedule().n_indexer > 0) {
            const IndexerCache& ic = m->indexer();
            for (int l = 0; l < ic.n_layers(); ++l) b += uint64_t(ic.length(l, s)) * (ic.key_row_bytes() + 4);
        }
        if (m->has_mtp()) {
            const ref::DsaDims& d = m->params().mtp_dsa;
            b += uint64_t(m->mtp_len(s)) * uint64_t(2 * d.kv_plane_row_bytes() + d.DI + 4);
        }
    }
    return b;
}

// serve: /admin/reset-cache, error recovery.
void Engine::reset_cache() {
    if (m) m->reset(slot);
    cached.clear();
    cached_emb.clear();
    snap = Snapshot{};
    cached_mtp = CachedMtp{};
}

std::string arena_json(const ArenaStats& a) {
    Json j;
    const uint64_t acc = a.hits + a.misses;
    j.u64("hits", a.hits).u64("misses", a.misses).num("hit_rate", acc ? double(a.hits) / double(acc) : 0.0)
        .u64("prefetch_issued", a.prefetch_issued).u64("prefetch_hits", a.prefetch_hits)
        .u64("prefetch_resident", a.prefetch_resident).u64("prefetch_skipped", a.prefetch_skipped)
        .u64("prefetch_over_budget", a.prefetch_over_budget)
        .u64("evictions", a.evictions).u64("bytes_read", a.bytes_read).u64("io_errors", a.io_errors)
        .u64("exhausted", a.exhausted).u64("demand_issued", a.demand_issued).u64("promoted", a.promoted)
        .u64("prefetch_wasted", a.prefetch_wasted).u64("wait_us", a.wait_us).u64("wait_count", a.wait_count)
        .u64("wait_prefetch_us", a.wait_prefetch_us)
        .u64("warm_restored", a.warm_restored).u64("warm_bytes", a.warm_bytes)
        .u64("warm_failed", a.warm_failed).u64("warm_us", a.warm_us)
        .u64("seg_promotions", a.seg_promotions).u64("seg_demotions", a.seg_demotions);
    return j.text();
}

std::string mtp_json(const Engine& E) {
    const MtpStats& s = E.mtp_total;
    Json j;
    j.b("enabled", E.mtp_on).str("mode", E.spec).i64("depth", E.spec_depth).u64("steps", s.steps).u64("drafted", s.drafted).u64("accepted", s.accepted)
        .u64("rejected", s.drafted - s.accepted).num("acceptance", s.acceptance_rate())
        .num("tokens_per_step", s.tokens_per_step());
    std::string at = "[";
    for (int i = 0; i < std::max(1, E.spec_depth); ++i) {
        char b[32];
        std::snprintf(b, sizeof b, "%s%.4f", i ? "," : "", s.acceptance_at(i));
        at += b;
    }
    j.raw("acceptance_at_depth", at + "]").u64("empty_steps", s.empty_steps);
    if (E.spec == "auto") {
        const AutoStats& a = E.auto_stats;
        Json aj;
        aj.u64("lookup_steps", a.lookup_drafted_steps).u64("mtp_steps", a.mtp_drafted_steps)
            .u64("plain_steps", a.plain_steps).u64("lookup_drafted", a.lookup_drafted).u64("lookup_accepted", a.lookup_accepted)
            .u64("mtp_drafted", a.mtp_drafted).u64("mtp_accepted", a.mtp_accepted)
            .u64("lookup_cooldowns", a.lookup_cooldowns).u64("mtp_cooldowns", a.mtp_cooldowns)
            .u64("lookup_probes", a.lookup_probes).u64("mtp_probes", a.mtp_probes)
            .u64("lookup_weak_skips", a.lookup_weak_skips).u64("mtp_lowconf_skips", a.mtp_lowconf_skips)
            .num("prompt_repeat_frac", a.prompt_repeat_frac)
            .i64("start_lookup_depth", a.start_lookup_depth).b("mtp_deferred_start", a.mtp_deferred_start)
            .i64("lookup_depth", a.lookup_depth).u64("mtp2_steps", a.mtp2_steps)
            .b("mtp_calibrated", a.mtp_calibrated).num("mtp_cost_d1", a.mtp_cost_d1).num("mtp_cost_d2", a.mtp_cost_d2)
            .num("mtp_gain_close", a.mtp_gain_close).num("mtp_gain_ema", a.mtp_gain_ema).num("plain_step_us", a.plain_step_us)
            .u64("calib_plain_samples", a.calib_plain_samples).u64("calib_d1_samples", a.calib_d1_samples)
            .u64("calib_d2_samples", a.calib_d2_samples).u64("calib_plain_refs", a.calib_plain_refs);
        j.obj("auto", aj);
    }
    return j.text();
}

static Json lm_check_json(const Stats::LmCheck& c);

// perf-prefix-ckpt: the model's prefix-checkpoint counters + the active slot's valid positions.
static std::string positions_json(const std::vector<int64_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}
static Json prefix_ckpt_json(const Engine& E) {
    const NemoModel::PrefixCkptStats& c = E.m->prefix_checkpoint_stats();
    Json j;
    j.i64("per_slot", E.m->prefix_checkpoint_capacity()).u64("bytes", E.m->prefix_checkpoint_bytes())
        .u64("saves", c.saves).u64("refreshes", c.refreshes).u64("restores", c.restores).u64("evictions", c.evictions)
        .u64("invalidated", c.invalidated).num("save_ms", c.save_us / 1e3).num("restore_ms", c.restore_us / 1e3)
        .i64("restored_tokens", E.st.ckpt_reused).raw("valid", positions_json(E.m->prefix_checkpoint_positions(E.slot)));
    return j;
}

Json vision_json(const Engine& E) {
    const Engine::Vis& v = E.vis;
    Json j;
    j.str("image", E.o.image).i64("image_width", v.image_width).i64("image_height", v.image_height)
        .i64("width_tokens", v.width_tokens).i64("height_tokens", v.height_tokens).i64("tokens", v.tokens).i64("dim", v.dim)
        .i64("resized_width", v.resized_width).i64("resized_height", v.resized_height)
        .num("decode_ms", v.decode_ms).num("preprocess_ms", v.preprocess_ms).num("bind_ms", v.bind_ms)
        .num("prefault_ms", v.prefault_ms).num("attach_ms", v.attach_ms).num("encode_ms", v.encode_ms)
        .u64("weight_bytes", v.weight_bytes).u64("resident_bytes", v.resident_bytes).u64("workspace_bytes", v.workspace_bytes);
    return j;
}

Json summary_json(Engine& E) {
    Stats& s = E.st;
    Json j;
    j.str("status", E.status).str("cmd", E.o.cmd).i64("exit_code", E.exit_code);
    if (!E.error.empty()) j.str("error", E.error);
    if (E.o.cmd == "vision") {
        // The parity-check contract: the grid / shape keys at the top level (zeros on error).
        const Engine::Vis& v = E.vis;
        j.i64("width_tokens", v.width_tokens).i64("height_tokens", v.height_tokens).i64("tokens", v.tokens).i64("dim", v.dim)
            .i64("resized_width", v.resized_width).i64("resized_height", v.resized_height)
            .str("out", E.o.out).str("backend", E.o.backend).str("weights_dir", E.o.weights_dir).str("log_file", E.o.log_file)
            .obj("vision", vision_json(E));
        j.u64("peak_rss", s.peak_rss).u64("peak_footprint", s.peak_fp);
        j.u64("warnings", E.log.n_warn()).u64("errors", E.log.n_error());
        j.num("wall_ms", (E.wall_us_frozen >= 0 ? E.wall_us_frozen : us_since(E.t_start)) / 1e3);
        return j;
    }
    if (E.o.cmd == "eval") {
        // nemo eval (src/app/eval.cpp): the run's inputs + metrics at the top level, then the
        // engine configuration a quality gate compares (quantization / kernel flags).
        const Opts& o = E.o;
        j.merge(E.eval_out);
        j.str("backend", o.backend).str("weights_dir", o.weights_dir)
            .str("tekken", o.tekken.empty() ? o.weights_dir + "/tekken.json" : o.tekken).str("log_file", o.log_file);
        Json c;
        c.str("dense", o.dense).str("dense_skip", o.dense_skip).str("lm_head", o.lm_head).i64("mma_dense", o.mma_dense)
            .b("mma_xs", o.mma_xs).i64("mma_dense_small", o.mma_dense_small).i64("mma_experts", o.mma_experts).b("mma_experts_xs", o.mma_experts_xs)
            .b("dense_wide", o.dense_wide).str("sw_dense", o.sw_dense).b("tiled_dense", o.tile_dense)
            .i64("chunk", o.chunk).i64("ctx", o.ctx);
        j.obj("config", c);
        if (E.m) {
            const DenseQuantInfo& dq = E.m->dense_quant_info();
            Json dj;
            dj.i64("int8_tensors", dq.tensors).u64("bf16_bytes", dq.bf16_bytes).u64("int8_bytes", dq.i8_bytes)
                .i64("wide_tensors", dq.wide_tensors).num("quant_ms", dq.quant_us / 1e3);
            j.obj("dense_quant", dj).str("lm_head_dtype", E.m->lm_head_weight().dt);
        }
        Json pk;
        pk.u64("rss", s.peak_rss).u64("footprint", s.peak_fp);
        j.num("load_ms", E.load_ms).raw("arena", arena_json(E.arena_stats())).obj("peak", pk);
        j.u64("warnings", E.log.n_warn()).u64("errors", E.log.n_error());
        j.num("wall_ms", (E.wall_us_frozen >= 0 ? E.wall_us_frozen : us_since(E.t_start)) / 1e3);
        return j;
    }
    j.str("backend", E.o.backend).str("weights_dir", E.o.weights_dir).str("log_file", E.o.log_file).str("lm_head", E.o.lm_head);
    j.i64("prompt_tokens", s.prompt_tokens).i64("prefilled_tokens", s.prefilled).i64("reused_tokens", s.reused)
        .i64("generated_tokens", s.generated).i64("steps", s.steps);
    if (E.o.cmd == "chat") j.i64("turns", s.turns);
    j.num("prefill_ms", s.prefill_us / 1e3).num("prefill_tok_s", s.prefill_us > 0 ? double(s.prefilled) / (s.prefill_us / 1e6) : 0.0);
    // interrupted prefills (cancel / signal), not in prefilled_tokens / prefill_ms above
    j.i64("cancelled_prefills", s.cancelled_prefills).i64("cancelled_prefilled_tokens", s.cancelled_prefilled)
        .num("cancelled_prefill_ms", s.cancelled_prefill_us / 1e3);
    j.num("ttft_ms", s.ttft_us >= 0 ? s.ttft_us / 1e3 : -1.0);
    const int64_t dec_tok = std::max<int64_t>(0, s.generated - s.turns);   // first token of a turn comes from prefill
    j.num("decode_ms", s.decode_us / 1e3).num("decode_tok_s", s.decode_us > 0 ? double(dec_tok) / (s.decode_us / 1e6) : 0.0);
    Json lat;
    lat.num("p50", pct(s.step_us_per_tok, 50) / 1e3).num("p95", pct(s.step_us_per_tok, 95) / 1e3)
        .num("p99", pct(s.step_us_per_tok, 99) / 1e3)
        .num("max", s.step_us_per_tok.empty() ? 0.0 : *std::max_element(s.step_us_per_tok.begin(), s.step_us_per_tok.end()) / 1e3);
    j.obj("ms_per_token", lat);
    Json ls;
    ls.num("p50", pct(s.step_us, 50) / 1e3).num("p95", pct(s.step_us, 95) / 1e3).num("p99", pct(s.step_us, 99) / 1e3)
        .num("max", s.step_us.empty() ? 0.0 : *std::max_element(s.step_us.begin(), s.step_us.end()) / 1e3);
    j.obj("ms_per_step", ls);
    j.i64("slow_steps", s.slow_steps);
    j.raw("arena", arena_json(E.arena_stats()));
    j.raw("mtp", mtp_json(E));
    Json pk;
    pk.u64("kv_bytes", s.peak_kv).u64("gdp_bytes", E.gdp_bytes()).u64("arena_used_bytes", s.peak_arena_used)
        .u64("rss", s.peak_rss).u64("footprint", s.peak_fp);
    j.obj("peak", pk);
    if (E.m && E.m->prefix_checkpoint_capacity() > 0) j.obj("prefix_checkpoints", prefix_ckpt_json(E));
    if (E.o.lm_head_check) j.obj("lm_head_check", lm_check_json(s.lmc));
    if (E.lref) j.obj("logits_ref_check", lm_check_json(s.lrc));
    j.str("dense", E.o.dense);
    if (E.m) {
        const DenseQuantInfo& dq = E.m->dense_quant_info();
        Json dj;
        dj.i64("int8_tensors", dq.tensors).u64("bf16_bytes", dq.bf16_bytes).u64("int8_bytes", dq.i8_bytes)
            .i64("wide_tensors", dq.wide_tensors).num("quant_ms", dq.quant_us / 1e3).i64("gpu_ranges", dq.gpu_ranges)
            .u64("gpu_dense_bytes", dq.gpu_bytes);
        j.obj("dense_quant", dj);
        const ArenaWarmInfo& wi = E.m->warm_start_info();
        if (wi.enabled) {
            Json wj;
            wj.b("enabled", wi.enabled).str("path", wi.path).b("ok", wi.ok).b("missing", wi.missing)
                .i64("restore_pct", E.o.arena_restore_pct)
                .str("error", wi.error).u64("restored", wi.restored).u64("expected_bytes", wi.expected_bytes)
                .u64("warm_bytes", wi.warm_bytes).u64("warm_failed", wi.warm_failed)
                .u64("created_us", wi.created_unix_us).num("restore_ms", wi.restore_us / 1e3)
                .num("wait_ms", wi.wait_us / 1e3).b("saved", wi.saved).str("save_error", wi.save_error)
                .u64("saved_entries", wi.saved_entries).num("save_ms", wi.save_us / 1e3);
            j.obj("arena_warm", wj);
        }
        const ArenaBudgetInfo& abi = E.m->arena_budget_info();
        if (abi.requested_bytes) {
            Json bj;
            bj.u64("requested_bytes", abi.requested_bytes).u64("effective_bytes", abi.effective_bytes)
                .u64("avail_bytes", abi.avail_bytes).u64("planned_bytes", abi.planned_bytes)
                .u64("reserve_bytes", abi.reserve_bytes).b("sampled", abi.sampled).b("clamped", abi.clamped)
                .str("policy", abi.policy).b("extended", abi.extended).u64("target_bytes", abi.target_bytes)
                .u64("staging_bytes", abi.staging_bytes).u64("mtp_bytes", abi.mtp_bytes)
                .u64("dense_bytes", abi.dense_bytes).u64("ram_bytes", abi.ram_bytes)
                .u64("headroom_bytes", abi.headroom_bytes).str("reason", abi.reason);
            j.obj("arena_budget", bj);
            j.obj("gpu_memory", gpu_memory_json(gpu_memory(E)));
        }
    }
    if (E.vis.done) j.obj("vision", vision_json(E));
    j.u64("warnings", E.log.n_warn()).u64("errors", E.log.n_error());
    j.num("wall_ms", (E.wall_us_frozen >= 0 ? E.wall_us_frozen : us_since(E.t_start)) / 1e3);
    return j;
}

void sample_mem(Engine& E) {
    const diag::ProcMem pm = diag::proc_mem();
    E.st.peak_rss = std::max(E.st.peak_rss, pm.rss);
    E.st.peak_fp = std::max(E.st.peak_fp, pm.footprint);
}

// Emit any NemoModel load_phases appended since the last call (debug-level load_phase events,
// at_ms relative to load() start; the ctor emits its own prefix right after construction).
void emit_model_phases(Engine& E) {
    if (!E.m || !E.log.enabled(Level::Debug)) return;
    const std::vector<LoadPhase>& ps = E.m->load_phases();
    for (size_t i = E.model_phases_emitted; i < ps.size(); ++i)
        E.log.emit(Level::Debug, "load_phase",
                   Json().str("phase", ps[i].name).num("at_ms", (E.model_ctor0_us + ps[i].at_us) / 1e3)
                       .num("ms", ps[i].dur_us / 1e3));
    E.model_phases_emitted = ps.size();
}
// =====================================================================================
// init
// =====================================================================================
void load(Engine& E) {
    const Opts& o = E.o;
    E.phase("load");
    const Clock::time_point t0 = Clock::now();
    // Startup timing: debug load_phase events (phase, at_ms from load() start, ms duration).
    auto phase_ev = [&](const char* name, double at_us, double dur_us) {
        if (E.on_load_phase) E.on_load_phase(name, at_us / 1e3, dur_us / 1e3);   // serve: live progress
        if (E.log.enabled(Level::Debug))
            E.log.emit(Level::Debug, "load_phase",
                       Json().str("phase", name).num("at_ms", at_us / 1e3).num("ms", dur_us / 1e3));
    };
    auto tp = [&](const char* name, Clock::time_point ta) { phase_ev(name, us_since(t0) - us_since(ta), us_since(ta)); };
    Clock::time_point t1 = Clock::now();
    struct stat sd {};
    if (stat(o.weights_dir.c_str(), &sd) != 0 || !S_ISDIR(sd.st_mode))
        throw std::runtime_error("weights dir '" + o.weights_dir + "' does not exist or is not a directory");
    E.ws = std::make_unique<WeightStore>(o.weights_dir);
    tp("ws_open", t1);
    t1 = Clock::now();
    const ModelParams p = ModelParams::load(o.weights_dir + "/params.json");
    tp("params", t1);
    t1 = Clock::now();
    EngineConfig cfg;
    cfg.n_slots = std::max(1, E.n_slots);
    cfg.capacity = o.ctx;
    cfg.prefill_chunk = o.chunk;
    cfg.prefill_block = o.prefill_block;
    cfg.arena_budget = uint64_t(o.arena_mb) << 20;
    cfg.arena_auto_max = o.arena_size_policy == "auto-max";
    cfg.arena_auto = o.arena_size_policy == "auto";
    cfg.memory_target_gb = o.memory_target_gb;
    cfg.memory_reserve_bytes = uint64_t(o.memory_reserve_gb * double(1ull << 30));
    // MTP caches (660 B/token/slot) only when a speculative mode (or the MTP probe) can use them:
    // the same rule load() applies to E.spec below, decided before the model exists.
    cfg.mtp_caches = !(o.spec == "off" || (o.spec.empty() && o.mtp == "off")) || o.mtp_probe;
    cfg.io_threads = o.io_threads;
    cfg.prefetch = o.prefetch;
    cfg.prefetch_depth = o.prefetch_depth;
    cfg.prefetch_width = effective_prefetch_width(o);
    cfg.demand_request = o.demand_request;
    cfg.demote_unused_prefetch = effective_demote_unused(o);
    cfg.prefetch_vote = o.prefetch_vote;
    cfg.prefetch_vote_min_n = o.prefetch_vote_min_n;
    cfg.prefetch_top_b = o.prefetch_top_b;
    cfg.prefetch_budget = o.prefetch_budget;
    cfg.prefetch_first_moe = o.prefetch_first_moe;
    cfg.mtp_append_kv_only = o.mtp_append == "kv";
    if (o.spec == "auto") {
        // --spec auto verify chunks (n = 2..7): predict top_k per token (the actual union scale;
        // effective_prefetch_width: an explicit --prefetch-width still applies, real-traffic A/B
        // tools/prefetch_width_ab.sh). Demotion of mispredicted prefetches (slots stay hot across
        // verify steps) is the Opts default; an explicit off is honoured (effective_demote_unused).
        // serve: prefix path b for auto needs a GDP snapshot that the speculative verify
        // does not overwrite (+1 GDP slot stride per KV slot). chat / bench only use path a.
        cfg.gdp_prefix_bank = o.cmd == "serve";
    }
    cfg.io_nocache = o.io_nocache;
    parse_arena_policy(o.arena_policy, &cfg.arena_policy);   // validated in validate_opts
    cfg.arena_slru_protected = o.arena_slru_protected;
    cfg.arena_trace = o.arena_trace;
    cfg.arena_warmstart = o.arena_warm;
    cfg.arena_warmstart_file = o.arena_warm_file.empty() ? default_arena_warmstart_path() : o.arena_warm_file;
    cfg.warm_io_threads = 8;
    cfg.arena_warmstart_interval_s = o.arena_warm_interval;
    cfg.arena_warmstart_prefetched = o.arena_warm_prefetched;
    cfg.arena_warmstart_save = o.arena_warm_save;
    cfg.arena_restore_pct = o.arena_restore_pct;
    cfg.expert_waves = o.expert_waves;
    cfg.warm_threads = o.warm_threads;
    cfg.resident_at_load = o.resident_at_load;
    cfg.backend_opts.group_experts = o.grouped_experts;
    cfg.backend_opts.tile_dense = o.tile_dense;
    cfg.backend_opts.sw_dense_min = o.sw_dense == "off" ? 0 : o.sw_dense == "all" ? 1 : 2;
    cfg.backend_opts.mma_dense_min = o.mma_dense;
    cfg.backend_opts.mma_dense_xs = o.mma_xs;
    cfg.backend_opts.mma_dense_small = o.mma_dense_small;
    cfg.backend_opts.wide_small_tb = o.wide_small_tb;
    cfg.backend_opts.mma_experts_min = o.mma_experts;
    cfg.backend_opts.mma_experts_xs = o.mma_experts_xs;
    cfg.lm_head = lm_head_of(o.lm_head);
    cfg.lm_head_check = o.lm_head_check;
    cfg.dense_quant = dense_quant_of(o.dense);
    cfg.dense_quant_skip = o.dense_skip;
    cfg.dense_wide = o.dense_wide;
    cfg.dense_check = o.dense_check;
    // Prefix checkpoints serve plain decoding and --spec auto (Generator path k; perf2-ckpt-auto);
    // reserve their GDP slots only for those (--spec off / auto, or no --spec and --mtp off).
    // mtp / lookup sessions always start cold: nothing to roll back to.
    const bool plain_decode = o.spec.empty() ? o.mtp == "off" : o.spec == "off";
    cfg.prefix_checkpoints = plain_decode || o.spec == "auto" ? o.prefix_checkpoints : 0;
    cfg.backend = o.backend == "metal" ? BackendKind::Metal : BackendKind::Cpu;
    cfg.backend_opts.source_root = o.kernels_dir;
    const bool kev = o.kernel_events == "on" || (o.kernel_events == "auto" && o.backend == "metal");
    E.tr = std::make_unique<diag::Tracer>(E.log);
    E.tr->set_stop(E.stop_pred);       // a long prefill is interruptible at forward boundaries
    if (E.on_forward_end) E.tr->set_progress(E.on_forward_end);   // serve: prefill progress
    cfg.observer = E.tr.get();
    cfg.record_events = E.log.enabled(diag::Level::Debug);   // diag: lookahead recall + arena events
    diag::EventLog* lg = &E.log;
    diag::Tracer* tr = E.tr.get();
    const BackendKind bk = cfg.backend;
    const BackendOptions bo = cfg.backend_opts;
    // Timing only when the events are written: on Metal it costs one encoder per op.
    const bool kev_on = kev && E.log.enabled(diag::Level::Debug);
    cfg.backend_factory = [lg, tr, bk, bo, kev_on]() -> std::unique_ptr<Backend> {
        return std::make_unique<diag::TimedBackend>(make_backend(bk, bo), *lg, *tr, kev_on);
    };
    if (E.on_load_phase) {   // serve: the NemoModel constructor's marks, live
        Engine* ep = &E;
        cfg.load_phase_cb = [ep, t0](const LoadPhase& lp) {
            if (ep->on_load_phase) ep->on_load_phase(lp.name.c_str(), us_since(t0) / 1e3, lp.dur_us / 1e3);
        };
    }
    tp("cfg_diag", t1);
    const Clock::time_point t_ctor = Clock::now();
    E.m = std::make_unique<NemoModel>(*E.ws, o.weights_dir, p, cfg);
    E.model_ctor0_us = us_since(t0) - us_since(t_ctor);
    emit_model_phases(E);
    t1 = Clock::now();
    {
        const char magic[8] = {'N', 'E', 'M', 'O', 'L', 'G', '1', 0};
        const int32_t V = int32_t(E.m->vocab());
        if (!o.logits_dump.empty()) {
            E.ldump = std::fopen(o.logits_dump.c_str(), "wb");
            if (!E.ldump || std::fwrite(magic, 1, 8, E.ldump) != 8 || std::fwrite(&V, 4, 1, E.ldump) != 1)
                throw std::runtime_error("--logits-dump: cannot write " + o.logits_dump);
        }
        if (!o.logits_ref.empty()) {
            E.lref = std::fopen(o.logits_ref.c_str(), "rb");
            char m[8] = {};
            int32_t rv = 0;
            if (!E.lref || std::fread(m, 1, 8, E.lref) != 8 || std::memcmp(m, magic, 8) || std::fread(&rv, 4, 1, E.lref) != 1)
                throw std::runtime_error("--logits-ref: cannot read a logits dump from " + o.logits_ref);
            if (rv != V) throw std::runtime_error("--logits-ref: vocab of the dump differs from the model's");
        }
    }
    tp("logits_io", t1);
    t1 = Clock::now();
    E.spec = !o.spec.empty() ? o.spec : (o.mtp == "on" || (o.mtp == "auto" && E.m->has_mtp())) ? "mtp" : "off";
    E.mtp_on = E.spec != "off";
    if (E.spec == "mtp" && !E.m->has_mtp()) throw std::runtime_error("--mtp on / --spec mtp but the model has no MTP head");
    E.spec_depth = E.spec == "off" ? 0 : o.spec_depth > 0 ? o.spec_depth : E.spec == "mtp" ? o.mtp_depth : E.spec == "auto" ? 6 : 3;
    tp("spec_setup", t1);
    t1 = Clock::now();

    // tokenizer: required for chat; optional for bench (keeps synthetic ids off the specials)
    const std::string tk = o.tekken.empty() ? o.weights_dir + "/tekken.json" : o.tekken;
    // serve: the tokenizer + template may already be loaded (kept across unload / reload).
    if (!E.tok && (o.cmd == "chat" || o.cmd == "serve" || file_size(tk) > 0)) {
        E.tok = std::make_unique<NemoTokenizer>(tk);
        if (int(E.tok->vocab_size()) != E.m->vocab())
            E.log.warn("tokenizer vocab != model vocab", Json().i64("tokenizer", E.tok->vocab_size()).i64("model", E.m->vocab()));
        chat::TemplateConfig tc;
        tc.default_reasoning_effort = o.reasoning_effort;
        tc.allowed_reasoning_efforts = {"low", "high", "max"};
        // The [IMG] grid must be the one the encoder produces: take it from the vision
        // params (tekken.json "image" carries the same patch 14 / max 1540 / merge 2 for this
        // checkpoint; NemoTokenizer does not parse it). Text-only requests never read it.
        if (E.m->has_vision()) tc.image = image_config_of(E.m->vision_params());
        E.tmpl = std::make_unique<chat::ChatTemplate>(*E.tok, tc);
    } else if (E.tok && int(E.tok->vocab_size()) != E.m->vocab()) {
        E.log.warn("tokenizer vocab != model vocab", Json().i64("tokenizer", E.tok->vocab_size()).i64("model", E.m->vocab()));
    }
    tp("tokenizer", t1);
    t1 = Clock::now();
    const double init_us = us_since(t0);

    // ---- init event --------------------------------------------------------------------
    const LayerSchedule& sc = E.m->schedule();
    const auto dm = E.ws->mapping("dense");
    const auto xm = E.ws->mapping("experts");
    E.init_dense_res = resident_frac(dm.first, dm.second);
    tp("resident_frac_dense", t1);
    t1 = Clock::now();
    E.init_experts_res = resident_frac(xm.first, xm.second);
    tp("resident_frac_experts", t1);
    t1 = Clock::now();
    Json mm;
    mm.u64("dense_bytes", E.ws->dense_bytes()).u64("experts_bytes", E.ws->experts_bytes())
        .u64("dense_mapped", dm.second).u64("experts_mapped", xm.second)
        .num("dense_resident_frac", E.init_dense_res).num("experts_resident_frac", E.init_experts_res);
    const ArenaBudgetInfo abi = E.m->arena_budget_info();
    const ArenaWarmInfo wi = E.m->warm_start_info();
    Json ar;
    if (E.has_arena()) {
        ExpertArena& a = E.m->arena();
        ar.u64("budget_bytes", abi.effective_bytes ? abi.effective_bytes : cfg.arena_budget)
            .u64("requested_bytes", abi.requested_bytes).b("budget_clamped", abi.clamped)
            .b("avail_sampled", abi.sampled).u64("avail_bytes", abi.avail_bytes)
            .u64("planned_bytes", abi.planned_bytes).u64("reserve_bytes", abi.reserve_bytes)
            .str("budget_policy", abi.policy).b("budget_extended", abi.extended).u64("target_bytes", abi.target_bytes)
            .u64("staging_bytes", abi.staging_bytes).u64("mtp_bytes", abi.mtp_bytes)
            .u64("budget_dense_bytes", abi.dense_bytes).u64("auto_ram_bytes", abi.ram_bytes)
            .obj("staging_bound", staging_bound_json(E.m->staging_shape(), E.m->backend().kind()))
            .u64("headroom_bytes", abi.headroom_bytes).str("clamp_reason", abi.reason)
            .u64("capacity_bytes", a.capacity_bytes()).u64("slots", a.slot_count())
            .u64("slot_bytes", a.slot_bytes()).u64("expert_span_bytes", E.m->expert_layout().span)
            .i64("io_threads", o.io_threads).b("prefetch", o.prefetch).i64("prefetch_depth", o.prefetch_depth).i64("prefetch_width", effective_prefetch_width(o))
            .i64("prefetch_vote", o.prefetch_vote).i64("prefetch_vote_min_n", o.prefetch_vote_min_n)
            .i64("prefetch_top_b", o.prefetch_top_b).i64("prefetch_budget", o.prefetch_budget)
            .b("prefetch_first_moe", o.prefetch_first_moe)
            .b("demand_request", o.demand_request).b("demote_unused_prefetch", effective_demote_unused(o)).b("reader_nocache", o.io_nocache)
            .str("policy", arena_policy_name(a.policy())).num("slru_protected", o.arena_slru_protected)
            .u64("protected_cap", a.protected_cap()).str("trace", o.arena_trace)
            .b("expert_waves", o.expert_waves).b("grouped_experts", o.grouped_experts).b("tiled_dense", o.tile_dense)
            .str("sw_dense", o.sw_dense).i64("mma_dense", o.mma_dense).b("mma_xs", o.mma_xs)
            .i64("mma_dense_small", o.mma_dense_small).i64("mma_dense_small_active", E.m->backend().mma_dense_small())
            .i64("mma_experts", o.mma_experts).b("mma_experts_xs", o.mma_experts_xs)
            .i64("mma_experts_active", E.m->backend().mma_experts_min())   // 0: route off / kernels unavailable
            .b("warmstart", wi.enabled).str("warmstart_path", wi.path).b("warm_ok", wi.ok)
            .i64("warm_restore_pct", cfg.arena_restore_pct)
            .b("warm_missing", wi.missing).str("warm_error", wi.error)
            .u64("warm_entries", wi.restored).u64("warm_expected_bytes", wi.expected_bytes)
            .u64("warm_bytes", wi.warm_bytes).u64("warm_failed", wi.warm_failed)
            .u64("warm_restore_us", uint64_t(wi.restore_us)).u64("warm_wait_us", uint64_t(wi.wait_us))
            .u64("warm_created_us", wi.created_unix_us).i64("warm_io_threads", cfg.warm_io_threads).b("warm_reader_nocache", true);
    } else {
        ar.u64("budget_bytes", 0).u64("slots", 0);
    }
    Json kv;
    const uint64_t kv_res = sc.n_dsa > 0 ? E.m->kv().reserved_bytes() : 0;
    const uint64_t ix_res = sc.n_indexer > 0 ? E.m->indexer().reserved_bytes() : 0;
    const CacheDims cd = E.m->cache_dims(true);
    kv.i64("capacity_tokens", o.ctx).u64("kv_reserved_bytes", kv_res).u64("indexer_reserved_bytes", ix_res)
        .u64("budget_bytes", kv_res + ix_res).u64("kv_bytes_per_token", cd.kv_bytes_per_token())
        .u64("indexer_bytes_per_token", cd.indexer_bytes_per_token()).i64("dsa_layers", sc.n_dsa);
    Json sj;
    sj.i64("sublayers", sc.n_sublayers).i64("blocks", int64_t(sc.blocks.size())).i64("gdp", sc.n_gdp).i64("dsa", sc.n_dsa)
        .i64("moe", sc.n_moe).i64("dense_ffn", sc.n_dense_ffn).i64("indexer", sc.n_indexer).str("pattern", sc.pattern)
        .i64("notes", int64_t(sc.notes.size()));
    Json mt;
    mt.b("present", E.m->has_mtp()).i64("depth", p.mtp_depth).b("enabled", E.mtp_on).str("spec", E.spec)
        .i64("spec_depth", E.spec_depth).str("append", o.mtp_append);
    Json pj;
    pj.i64("dim", p.dim).i64("vocab", p.vocab_size).i64("experts", p.n_experts).i64("top_k", p.top_k)
        .i64("expert_hidden", p.expert_hidden).i64("expert_latent", p.expert_latent);
    Json smp;
    smp.num("temperature", o.temp).num("top_p", o.top_p).num("min_p", o.min_p).u64("seed", o.seed);
    const diag::ProcMem pm = diag::proc_mem();
    const Backend::MqaSplitInfo msi = E.m->backend().mqa_split_info();
    Json mq;   // split-K sparse MQA in effect (mqa round; NEMO_MQA_SPLIT_KEYS / _MIN override it)
    mq.i64("split_keys", msi.keys).i64("split_min", msi.min).i64("nsplit_at_topk_2048", msi.nsplit_at_topk_2048);
    // DSA indexer routes in effect (perf-dsa-indexer round; NEMO_DSA_SCORES_MMA / NEMO_DSA_TOPK_MT_MIN
    // override them); both keep the pre-round selections bit for bit
    const Backend::DsaIndexerInfo dii = E.m->backend().dsa_indexer_info();
    Json di;
    di.b("scores_mma", dii.scores_mma).b("scores_probe", dii.probe).i64("topk_mt_min", dii.topk_mt_min);
    Json j;
    const GpuMemory gm = gpu_memory(E);
    j.str("cmd", o.cmd).str("backend", E.m->backend().name()).str("weights_dir", o.weights_dir).obj("mmap", mm).obj("mqa", mq).obj("dsa_indexer", di)
        .obj("gpu_memory", gpu_memory_json(gm))
        .obj("arena", ar).obj("kv", kv).u64("gdp_bytes", E.gdp_bytes()).obj("schedule", sj).obj("mtp", mt)
        .obj("params", pj).obj("sampler", smp).i64("prefill_chunk", o.chunk).i64("prefill_block", o.prefill_block)
        .str("lm_head", o.lm_head).str("lm_head_dtype", E.m->lm_head_weight().dt).str("dense", o.dense)
        .str("dense_skip", o.dense_skip).b("dense_wide", o.dense_wide)
        .b("kernel_events", kev).b("tokenizer", bool(E.tok)).u64("hw_memsize", sysctl_u64("hw.memsize"))
        .u64("rss", pm.rss).u64("footprint", pm.footprint).num("init_us", init_us);
    if (E.m->prefix_checkpoint_capacity() > 0) {   // perf-prefix-ckpt: only when enabled (log unchanged otherwise)
        Json pc;
        pc.i64("per_slot", E.m->prefix_checkpoint_capacity()).i64("slots", cfg.n_slots)
            .u64("bytes", E.m->prefix_checkpoint_bytes()).u64("bytes_each", E.m->schedule().n_gdp > 0 ? E.m->gdp_state().slot_stride() : 0);
        j.obj("prefix_checkpoints", pc);
    }
    {
        // load-time residency (EngineConfig::resident_at_load): the 4 largest regions + total
        Json rj;
        double tot = 0;
        size_t i = 0;
        std::string top;
        for (const auto& r : E.m->residency()) {
            tot += r.us;
            if (i++ < 4) top += (top.empty() ? "" : " ") + std::to_string(r.bytes >> 20) + "MB:" + std::to_string(int64_t(r.us / 1000)) + "ms";
        }
        rj.b("at_load", o.resident_at_load).u64("regions", E.m->residency().size()).num("us", tot).str("largest", top)
            .i64("warm_threads", o.warm_threads).num("warm_us", E.m->dense_warm_us());
        j.obj("residency", rj);
    }
    E.log.emit(Level::Info, "init", j);
    tp("init_event_build", t1);
    t1 = Clock::now();
    for (const std::string& n : sc.notes) E.log.warn("schedule note", Json().str("note", n));
    if (o.prefix_checkpoints > 0 && E.m->prefix_checkpoint_capacity() == 0)
        E.log.warn("prefix checkpoints need --spec off or --spec auto: disabled",
                   Json().i64("requested", o.prefix_checkpoints).str("spec", E.spec));

    // ---- budget sanity warnings (warn loudly, never refuse) ------------------------------
    const uint64_t mem = sysctl_u64("hw.memsize");
    const uint64_t want = E.ws->dense_bytes() + (E.has_arena() ? E.m->arena().capacity_bytes() : 0) + kv_res + ix_res + E.gdp_bytes();
    constexpr double kGiB = double(1ull << 30);
    if (mem && double(want) > 0.85 * double(mem))
        E.log.warn("planned resident set exceeds 85% of physical memory",
                   Json().u64("planned_bytes", want).u64("hw_memsize", mem).u64("dense", E.ws->dense_bytes())
                       .u64("arena", E.has_arena() ? E.m->arena().capacity_bytes() : 0).u64("kv", kv_res + ix_res));
    // Metal binds the whole arena + the GPU-read dense set as no-copy GPU buffers. Measured on
    // the 64 GB M5 Max (REPORT-arena.md, bf16 dense): arena 24 GiB (planned 57% of RAM) decodes at
    // ~23-24 tok/s; 28 and 32 GiB (planned 64% / 70%) collapse to ~0.3 tok/s (3.4 s/step) under
    // ordinary desktop load -- the VM compresses/pages arena + dense pages and every GPU
    // submission faults them back. Warn well before that cliff. The GPU-bound set counts the dense
    // bytes the GPU actually reads (int8 dense + int8 head ~3.5 GiB, not the 12.72 GiB dense.bin)
    // plus every cache reservation (perf-arena-automax). Extended loads (auto-max / > 24 GiB) were
    // clamped to the measured headroom instead: an info event states it, the risk stays (other
    // apps growing after the load can still push the arena out).
    else if (mem && o.backend == "metal" && !abi.extended && double(gm.gpu_bound) > 0.60 * double(mem))
        E.log.warn("planned GPU-bound set exceeds 60% of physical memory: measured decode collapse (~0.3 tok/s) "
                   "at arena 28 GiB on a 64 GB Mac; lower --arena-mb",
                   Json().u64("planned_bytes", gm.gpu_bound).u64("hw_memsize", mem).u64("dense", gm.gpu_dense)
                       .u64("dense_file", E.ws->dense_bytes())
                       .u64("arena", E.has_arena() ? E.m->arena().capacity_bytes() : 0));
    if (E.has_arena() && abi.extended) {
        char msg[320];
        std::snprintf(msg, sizeof msg,
                      "arena %s: %.2f GiB (requested %.2f; avail %.2f, planned %.2f, staging %.2f, reserve %.2f, headroom %.2f GiB); "
                      "memory pressure after load (other apps) can still collapse decode -- watch swap / compressor",
                      abi.policy.c_str(), double(abi.effective_bytes) / kGiB, double(abi.requested_bytes) / kGiB,
                      double(abi.avail_bytes) / kGiB, double(abi.planned_bytes) / kGiB, double(abi.staging_bytes) / kGiB,
                      double(abi.reserve_bytes) / kGiB, double(abi.headroom_bytes) / kGiB);
        E.log.emit(Level::Info, "arena_budget", Json().str("msg", msg).str("policy", abi.policy)
                                                    .u64("effective_bytes", abi.effective_bytes).u64("gpu_bound_bytes", gm.gpu_bound)
                                                    .u64("hw_memsize", mem));
        if (abi.effective_bytes < kArenaExtWarnBytes)
            E.log.warn("arena below 8 GiB on the extended policy: expect constant misses and slow decode; close other apps or "
                       "lower model.ctx / model.slots",
                       Json().u64("effective_bytes", abi.effective_bytes).u64("headroom_bytes", abi.headroom_bytes));
    }
    // Metal's advertised working-set ceiling (recommendedMaxWorkingSetSize: 51.84 GiB at
    // iogpu.wired_limit_mb = 0 on the 64 GB M5 Max). Raising the sysctl is a session-only ceiling,
    // not more RAM; only worth it when the GPU-bound set truly exceeds the ceiling.
    if (gm.recommended_working_set && gm.gpu_bound + gm.staging > gm.recommended_working_set)
        E.log.warn("GPU-bound set + prefill staging exceeds Metal's recommendedMaxWorkingSetSize: lower --arena-mb / --ctx "
                   "(raising iogpu.wired_limit_mb is a session-only ceiling, resets on reboot, and adds no RAM)",
                   Json().u64("gpu_bound_bytes", gm.gpu_bound).u64("staging_bytes", gm.staging)
                       .u64("recommended_working_set", gm.recommended_working_set).i64("wired_limit_mb", gm.wired_limit_mb));
    if (gm.wired_limit_mb > 0 && uint64_t(gm.wired_limit_mb) << 20 < gm.gpu_bound + gm.staging)
        E.log.warn("iogpu.wired_limit_mb is set below the GPU-bound set + prefill staging: the GPU may not keep the arena "
                   "resident; 0 (the OS default) gives the full recommended working set",
                   Json().i64("wired_limit_mb", gm.wired_limit_mb).u64("gpu_bound_bytes", gm.gpu_bound)
                       .u64("staging_bytes", gm.staging));
    if (E.has_arena() && E.m->arena().slot_count() < size_t(p.top_k) * 2)
        E.log.warn("arena holds fewer than 2 layers' worth of selected experts: expect constant misses",
                   Json().u64("slots", E.m->arena().slot_count()).i64("top_k", p.top_k));
    if (E.has_arena() && abi.clamped) {
        char msg[320];
        if (abi.extended)
            std::snprintf(msg, sizeof msg,
                          "arena clamped from %.2f GiB to %.2f GiB (avail %.2f, planned %.2f, staging %.2f, reserve %.2f; reason %s): "
                          "close apps or lower ctx for a larger arena",
                          double(abi.requested_bytes) / kGiB, double(abi.effective_bytes) / kGiB,
                          double(abi.avail_bytes) / kGiB, double(abi.planned_bytes) / kGiB,
                          double(abi.staging_bytes) / kGiB, double(abi.reserve_bytes) / kGiB, abi.reason.c_str());
        else
            std::snprintf(msg, sizeof msg,
                          "arena clamped from %.2f GiB to %.2f GiB (avail %.2f, planned %.2f, reserve %.2f)",
                          double(abi.requested_bytes) / kGiB, double(abi.effective_bytes) / kGiB,
                          double(abi.avail_bytes) / kGiB, double(abi.planned_bytes) / kGiB,
                          double(abi.reserve_bytes) / kGiB);
        E.log.warn(msg, Json().u64("requested_bytes", abi.requested_bytes).u64("effective_bytes", abi.effective_bytes)
                            .u64("avail_bytes", abi.avail_bytes).u64("planned_bytes", abi.planned_bytes)
                            .u64("reserve_bytes", abi.reserve_bytes).u64("staging_bytes", abi.staging_bytes)
                            .str("reason", abi.reason));
    }
    if (wi.enabled && !wi.ok && !wi.missing)
        E.log.warn("arena warm-start snapshot rejected; cold start",
                   Json().str("path", wi.path).str("error", wi.error));
    if (o.cmd == "bench" && int64_t(o.prompt) + o.tokens + kMaxDraft + 1 > o.ctx)
        E.log.warn("--ctx is smaller than prompt + tokens: the run will hit the capacity limit",
                   Json().i64("ctx", o.ctx).i64("prompt", o.prompt).i64("tokens", o.tokens));
    sample_mem(E);
    tp("load_tail", t1);
    E.load_ms = us_since(t0) / 1e3;
    E.log.flush();
}
// =====================================================================================
// generation (shared by chat and bench)
// =====================================================================================
// Names the MtpDecoder's sub-calls for the tracer (draft | verify | commit).
class PhasedSession final : public SpecSession {
public:
    PhasedSession(SpecSession& s, std::function<uint64_t()> rollbacks, Engine& e) : s_(s), rb_(std::move(rollbacks)), e_(e) {}
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override {
        e_.phase("draft");
        const Clock::time_point t0 = Clock::now();
        s_.propose(seq, max_n, out);
        e_.mtp_phase_us[0] += us_since(t0);
    }
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override {
        e_.phase("verify");
        const Clock::time_point t0 = Clock::now();
        s_.verify(seq, d, p_out);
        e_.mtp_phase_us[1] += us_since(t0);
    }
    const std::vector<int>* const* verify_ids() const override { return s_.verify_ids(); }
    void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) override {
        e_.phase("commit");
        const Clock::time_point t0 = Clock::now();
        const uint64_t rf = rb_();
        s_.commit(seq_after, r);
        e_.mtp_reforwards += rb_() - rf;
        e_.mtp_phase_us[2] += us_since(t0);
        e_.phase("decode");
    }

private:
    SpecSession& s_;
    std::function<uint64_t()> rb_;
    Engine& e_;
};

// --lm-head-check: compare the readout just produced (int8 head) with the bf16 head's.
// rel-L2 / max |d| on the raw logits; argmax agreement (+ the bf16 top-2 margin where they
// differ); total-variation distance between the two processed sampling distributions
// under the run's sampler params (0 = identical sampling behaviour).
// Compare a readout `lg` with reference logits `r`: rel-L2 / max |d| on the raw logits;
// argmax agreement (+ the reference top-2 margin where they differ); total-variation
// distance between the two processed sampling distributions under the run's sampler params
// (0 = identical sampling behaviour).
static void compare_logits(Engine& E, const float* lg, const float* r, const SamplerParams& sp, Stats::LmCheck& c, const char* ev,
                    const char* a_name, const char* b_name) {
    const int V = E.m->vocab();
    double dd = 0, rr = 0, mabs = 0;
    int a = 0, b = 0, b2 = -1;
    for (int i = 0; i < V; ++i) {
        const double d = double(lg[size_t(i)]) - double(r[size_t(i)]);
        dd += d * d;
        rr += double(r[size_t(i)]) * double(r[size_t(i)]);
        mabs = std::max(mabs, std::fabs(d));
        if (lg[size_t(i)] > lg[size_t(a)]) a = i;
        if (r[size_t(i)] > r[size_t(b)]) { b2 = b; b = i; }
        else if (i != b && (b2 < 0 || r[size_t(i)] > r[size_t(b2)])) b2 = i;
    }
    thread_local std::vector<float> p, q;
    p.resize(size_t(V));
    q.resize(size_t(V));
    sampler_probs(lg, V, sp, p.data());
    sampler_probs(r, V, sp, q.data());
    double tv = 0;
    for (int i = 0; i < V; ++i) tv += std::fabs(double(p[size_t(i)]) - double(q[size_t(i)]));
    tv *= 0.5;
    const double l2 = rr > 0 ? std::sqrt(dd / rr) : std::sqrt(dd);
    ++c.n;
    c.argmax_agree += a == b;
    if (a != b && b2 >= 0) c.min_flip_margin = std::min(c.min_flip_margin, double(r[size_t(b)]) - double(r[size_t(b2)]));
    c.sum_l2 += l2;
    c.l2s.push_back(l2);
    c.max_l2 = std::max(c.max_l2, l2);
    c.max_abs = std::max(c.max_abs, mabs);
    c.sum_tv += tv;
    c.max_tv = std::max(c.max_tv, tv);
    E.log.emit(Level::Debug, ev, Json().num("rel_l2", l2).num("max_abs", mabs).b("argmax_agree", a == b)
                                     .num("tv", tv).i64(a_name, a).i64(b_name, b));
}

// --lm-head-check: compare the readout just produced (int8 head) with the bf16 head's.
static void lm_head_check(Engine& E, const std::vector<float>& lg, const SamplerParams& sp) {
    const std::vector<float>* ref = E.m->lm_head_ref_logits();
    if (!ref) return;
    compare_logits(E, lg.data(), ref->data(), sp, E.st.lmc, "lm_head_check", "argmax_int8", "argmax_bf16");
}

// --logits-dump / --logits-ref, after a readout `lg` that produced token `tok`. Dump: record
// (lg, tok). Ref: compare lg with the reference record's logits and return the reference's
// token instead (teacher forcing: both runs then see the same token sequence, so the
// comparison measures this run's function, not a diverged transcript). Past the end of the
// reference file: no comparison, tok unchanged.
static int32_t logits_tap(Engine& E, const std::vector<float>& lg, const SamplerParams& sp, int32_t tok) {
    const int V = E.m->vocab();
    if (E.ldump) {
        if (std::fwrite(lg.data(), 4, size_t(V), E.ldump) != size_t(V) || std::fwrite(&tok, 4, 1, E.ldump) != 1)
            throw std::runtime_error("--logits-dump: write failed");
    }
    if (E.lref && !E.lref_eof) {
        E.lref_buf.resize(size_t(V));
        int32_t rt = 0;
        if (std::fread(E.lref_buf.data(), 4, size_t(V), E.lref) != size_t(V) || std::fread(&rt, 4, 1, E.lref) != 1) {
            E.lref_eof = true;
            return tok;
        }
        ++E.lref_records;
        compare_logits(E, lg.data(), E.lref_buf.data(), sp, E.st.lrc, "logits_ref_check", "argmax", "argmax_ref");
        return rt;
    }
    return tok;
}

static Json lm_check_json(const Stats::LmCheck& c) {
    Json j;
    j.i64("readouts", c.n).i64("argmax_agree", c.argmax_agree).num("rel_l2_mean", c.n ? c.sum_l2 / double(c.n) : 0.0)
        .num("rel_l2_median", c.median_l2()).num("rel_l2_max", c.max_l2).num("max_abs", c.max_abs).num("tv_mean", c.n ? c.sum_tv / double(c.n) : 0.0)
        .num("tv_max", c.max_tv).num("min_flip_margin", c.min_flip_margin < 1e29 ? c.min_flip_margin : -1.0);
    return j;
}

Generator::Generator(Engine& e) : E_(e), sp_{e.o.temp, e.o.top_p, e.o.min_p}, seed_(e.o.seed), sampler_(sp_, e.o.seed) {}

Generator::~Generator() { park_auto(); }

void Generator::park_auto() noexcept {
    if (!asess_) return;
    try {
        if (E_.cached_mtp.valid) asess_->take_pending(E_.cached_mtp.pend_h, E_.cached_mtp.pend_tok);
    } catch (...) {   // allocation failure: the rows are lost -> the prefix is not resumable
        E_.cached_mtp = Engine::CachedMtp{};
    }
    asess_.reset();
}

void Generator::set_sampling(const SamplerParams& sp, uint64_t seed) {
    sp_ = sp;
    seed_ = seed;
    sampler_ = Sampler(sp, seed);
}

// Override pointer at position i (null past the end: an empty vector = no overrides).
static const float* emb_at(const std::vector<const float*>& v, size_t i) { return i < v.size() ? v[i] : nullptr; }

// ---- prefix checkpoints (perf-prefix-ckpt; --spec auto: perf2-ckpt-auto) ----------------
// The hinted checkpoints a prompt still shares (<= the reuse point r0) stay fresh: the
// system/tools head of a conversation is touched by every request that reuses it.
static void touch_hinted_checkpoints(NemoModel& m, int slot, const std::vector<int64_t>& hints, int64_t r0) {
    for (int64_t h : hints) {
        if (h <= 0 || h > r0) continue;
        const int i = m.prefix_checkpoint_find(slot, h);
        if (i >= 0 && m.prefix_checkpoint_pos(slot, i) == h) m.prefix_checkpoint_touch(slot, i);
    }
}
// Checkpoints of the prefill of [r0, end): the hints + the tail save, on the backend's legal splits.
static CkptPrefillPlan checkpoint_plan(const NemoModel& m, int64_t r0, int64_t end, const std::vector<int64_t>& hints) {
    return plan_checkpoint_prefill(r0, end, m.config().prefill_chunk, m.split_min_piece(), hints, kPrefixCkptTailMin);
}
// The per-prefill "prefix_ckpt" info event (`before`: the model's counters before the prefill).
static void emit_prefix_ckpt(Engine& E, char path, int64_t r0, int64_t end, size_t n_hints, const CkptPrefillPlan& plan,
                             const NemoModel::PrefixCkptStats& before) {
    const NemoModel& m = *E.m;
    const NemoModel::PrefixCkptStats& after = m.prefix_checkpoint_stats();
    E.log.emit(Level::Info, "prefix_ckpt",
               Json().str("path", std::string(1, path)).i64("from", r0).i64("to", end)
                   .i64("hints", int64_t(n_hints)).i64("splits", int64_t(plan.splits.size()))
                   .raw("at", positions_json(plan.saves)).u64("copies", after.saves - before.saves)
                   .u64("refreshed", after.refreshes - before.refreshes)
                   .u64("evicted", after.evictions - before.evictions)
                   .num("save_ms", (after.save_us - before.save_us) / 1e3)
                   .raw("valid", positions_json(m.prefix_checkpoint_positions(E.slot))));
}

int32_t Generator::start(const std::vector<int32_t>& prompt, const std::vector<const float*>& emb) {
    Engine& E = E_;
    NemoModel& m = *E.m;
    if (!emb.empty() && (E.spec != "off" || emb.size() != prompt.size()))
        throw std::logic_error("Generator::start: embedding overrides need plain decoding and one entry per token");
    E.phase("prefill");
    E.st.prompt_tokens = int64_t(prompt.size());
    const Clock::time_point t0 = Clock::now();
    size_t reuse = 0;
    int32_t first = 0;
    last_path_ = 's';
    last_reuse_ = 0;
    last_prefill_us_ = 0;
    last_interrupted_ = false;
    last_forwarded_ = 0;
    last_common_ = 0;
    std::vector<int64_t> hints;   // perf-prefix-ckpt: this start()'s checkpoint hints (one use)
    hints.swap(ckpt_hints_);
    // perf2-prefix-spill: E.on_prefix_drop before cached ids are dropped (serve; its disk write is
    // not prefill work, so its wall time is taken out of the prefill time below)
    double drop_us = 0;
    auto prefix_drop = [&](int64_t keep) {
        if (!E.on_prefix_drop) return;
        const Clock::time_point th = Clock::now();
        try {
            E.on_prefix_drop(keep);
        } catch (...) {
        }
        drop_us += us_since(th);
    };
    try {   // diag::Interrupted bookkeeping at the end (body not re-indented)
    // mtp / lookup sessions reset the slot and do not track what they forward: nothing of the
    // slot is reusable afterwards (a later plain / auto start must not trust `cached`).
    auto drop_cache = [&E] {
        E.cached.clear();
        E.cached_emb.clear();
        E.snap.valid = false;
        E.cached_mtp = Engine::CachedMtp{};
    };
    if (E.spec == "auto") {
        first = start_auto(prompt, reuse, hints);
    } else if (E.spec == "mtp") {
        drop_cache();
        sess_ = std::make_unique<MtpSession>(m, E.slot, sp_, seed_ ^ 0x9E3779B97F4A7C15ull);
        MtpSession* s = sess_.get();
        phased_ = std::make_unique<PhasedSession>(*sess_, [s] { return s->reforwards(); }, E);
        dec_ = std::make_unique<MtpDecoder>(*phased_, m.vocab(), seed_ + 1, E.spec_depth);
        seq_ = sess_->start(prompt, sampler_);
        first = seq_.back();
        E.mtp_last = MtpStats{};
    } else if (E.spec == "lookup") {
        drop_cache();
        lsess_ = std::make_unique<LookupSession>(m, E.slot, sp_, E.o.lookup_ngram, E.o.lookup_min_ngram);
        LookupSession* s = lsess_.get();
        phased_ = std::make_unique<PhasedSession>(*lsess_, [s] { return s->reforwards(); }, E);
        dec_ = std::make_unique<MtpDecoder>(*phased_, m.vocab(), seed_ + 1, E.spec_depth);
        seq_ = lsess_->start(prompt, sampler_);
        first = seq_.back();
        E.mtp_last = MtpStats{};
    } else {
        last_path_ = 'a';
        E.cached_mtp = Engine::CachedMtp{};   // plain forwards build no MTP rows (auto cannot resume past this)
        // A cached position is reusable when its id AND its embedding override (vision: the
        // image row pointer, null for text) match; text-only prompts compare null == null.
        while (reuse < E.cached.size() && reuse < prompt.size() && E.cached[reuse] == prompt[reuse] &&
               emb_at(E.cached_emb, reuse) == emb_at(emb, reuse))
            ++reuse;
        last_common_ = reuse;
        // perf-prefix-ckpt: GDP prefix checkpoints (serve, plain decoding with rollback). Off: the
        // a / b / c logic below runs exactly as before.
        const bool ckpt_on = E.prefix_rollback && m.prefix_checkpoint_capacity() > 0;
        if (reuse < E.cached.size() || reuse == prompt.size()) {   // not a strict extension: start over
            const size_t L = E.snap.ids.size();
            auto snap_emb_match = [&] {
                for (size_t i = 0; i < L; ++i)
                    if (emb_at(E.snap.emb, i) != emb_at(emb, i)) return false;
                return true;
            };
            // reuse >= L: the slot's rows [0, L) still hold the snapshot's ids (perf2-ckpt-auto: a
            // path-k restore below L that was cancelled mid-prefill leaves |cached| >= L with other
            // ids there; the snapshot's GDP state would not match them)
            const bool b_ok = E.prefix_rollback && E.snap.valid && L > 0 && prompt.size() >= L && E.cached.size() >= L &&
                              reuse >= L && m.pos(E.slot) >= int64_t(L) &&
                              std::equal(E.snap.ids.begin(), E.snap.ids.end(), prompt.begin()) && snap_emb_match();
            // path k candidate: the deepest valid checkpoint inside the common prefix (ids and
            // overrides match below it) that still leaves >= 1 token to forward (the first token is
            // sampled from that forward's logits)
            int ck = -1;
            int64_t ck_pos = 0;
            if (ckpt_on) {
                const int64_t lim = std::min({int64_t(reuse), int64_t(prompt.size()) - 1, m.pos(E.slot), int64_t(E.cached.size())});
                ck = m.prefix_checkpoint_find(E.slot, lim);
                if (ck >= 0) ck_pos = m.prefix_checkpoint_pos(E.slot, ck);
            }
            if (b_ok && (ck < 0 || int64_t(L) >= ck_pos)) {
                // serve, path B: roll back to the snapshot taken right after the previous prefill.
                E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(reuse))
                                                     .str("action", "rollback").i64("to", int64_t(L)));
                m.truncate(E.slot, int64_t(L));
                if (E.snap.prefix_bank) m.restore_prefix(E.slot);   // taken by an auto start
                else m.restore_gdp(E.slot);
                E.cached.resize(L);
                if (!E.cached_emb.empty()) E.cached_emb.resize(L);
                reuse = L;
                last_path_ = 'b';
            } else if (ck >= 0) {
                // path k: truncate to the checkpoint, its GDP state back, prefill the rest
                E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(reuse))
                                                     .str("action", "rollback_checkpoint").i64("to", ck_pos));
                if (int64_t(E.cached.size()) > ck_pos) prefix_drop(ck_pos);
                m.prefix_checkpoint_restore(E.slot, ck);
                E.cached.resize(size_t(ck_pos));
                if (!E.cached_emb.empty()) E.cached_emb.resize(size_t(ck_pos));
                if (size_t(ck_pos) < L) E.snap.valid = false;   // rows [ck_pos, L) get other ids now
                reuse = size_t(ck_pos);
                E.st.ckpt_reused += ck_pos;
                last_path_ = 'k';
            } else {
                if (!E.cached.empty()) {
                    E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(reuse))
                                                         .str("action", "reset"));
                    prefix_drop(0);
                }
                reuse = 0;
                m.reset(E.slot);
                E.cached.clear();
                E.cached_emb.clear();
                E.snap.valid = false;
                last_path_ = 'c';
            }
        } else if (reuse == 0) {
            last_path_ = 'c';
        }
        const std::vector<int32_t> rest(prompt.begin() + std::ptrdiff_t(reuse), prompt.end());
        if (rest.empty()) {   // path B, identical prompt (regenerate): the snapshot's logits
            const std::vector<float>& lg = E.snap.logits;
            first = logits_tap(E, lg, sp_, sampler_.sample(lg.data(), m.vocab()));
        } else {
            // Overrides at the absolute positions being forwarded: emb[reuse..] (path a: the new
            // tail; b: from the snapshot length L; k: from the checkpoint; c: everything from 0).
            const std::vector<float>* lgp = nullptr;
            if (ckpt_on) {
                const int64_t r0 = int64_t(reuse), end = int64_t(prompt.size());
                touch_hinted_checkpoints(m, E.slot, hints, r0);
                const NemoModel::PrefixCkptStats before = m.prefix_checkpoint_stats();
                const CkptPrefillPlan plan = checkpoint_plan(m, r0, end, hints);
                lgp = &m.prefill_split(rest, E.slot, plan.splits, plan.saves,
                                       emb.empty() ? std::vector<const float*>{}
                                                   : std::vector<const float*>(emb.begin() + std::ptrdiff_t(reuse), emb.end()));
                emit_prefix_ckpt(E, last_path_, r0, end, hints.size(), plan, before);
            } else {
                lgp = emb.empty() ? &m.prefill(rest, E.slot)
                                  : &m.prefill(rest, E.slot, std::vector<const float*>(emb.begin() + std::ptrdiff_t(reuse), emb.end()));
            }
            const std::vector<float>& lg = *lgp;
            lm_head_check(E, lg, sp_);
            first = logits_tap(E, lg, sp_, sampler_.sample(lg.data(), m.vocab()));
            if (E.prefix_rollback) {   // serve: the rollback point for the next request
                m.snapshot_gdp(E.slot);
                E.snap.ids = prompt;
                E.snap.logits = lg;
                E.snap.emb = emb;
                E.snap.prefix_bank = false;
                E.snap.valid = true;
            }
        }
        E.cached = prompt;
        E.cached_emb = emb;
        next_ = first;
    }
    } catch (const diag::Interrupted&) {
        // A cancel / signal at a forward boundary (the tracer stop hook): record the prefill
        // work done so far (the caller decides what the KV keeps), then pass it on.
        const double us = us_since(t0) - drop_us;
        const int64_t p = m.pos(E.slot);
        last_reuse_ = reuse;
        last_prefill_us_ = us;
        last_interrupted_ = true;
        last_forwarded_ = std::max<int64_t>(0, p - int64_t(reuse));
        E.st.cancelled_prefills += 1;
        E.st.cancelled_prefilled += last_forwarded_;
        E.st.cancelled_prefill_us += us;
        throw;
    }
    const double us = us_since(t0) - drop_us;
    const int64_t fwd_tok = int64_t(prompt.size() - reuse);
    last_reuse_ = reuse;
    last_prefill_us_ = us;
    E.st.prefill_us += us;
    E.st.prefilled += fwd_tok;
    E.st.reused += int64_t(reuse);
    if (E.st.ttft_us < 0) E.st.ttft_us = us;
    E.st.peak_kv = std::max(E.st.peak_kv, E.kv_bytes());
    sample_mem(E);
    E.log.emit(Level::Info, "phase",
               Json().str("name", "prefill").i64("tokens", fwd_tok).i64("reused", int64_t(reuse)).i64("us", int64_t(us))
                   .num("tok_s", us > 0 ? double(fwd_tok) / (us / 1e6) : 0.0).i64("first_token", first)
                   .u64("kv_bytes", E.kv_bytes()).raw("arena", arena_json(E.arena_stats())));
    E.arena_last = E.arena_stats();
    E.log.flush();
    E.phase("decode");
    return first;
}

// --spec auto prefill with prefix reuse: the plain path's rules -- a: strict extension of
// `cached`; b: rollback to the snapshot taken right after the previous prompt's prefill;
// c: reset -- plus the MTP head's side (AutoSession keeps MTP rows in lockstep with the
// trunk: rows 0..L-2 for L-1 forwarded tokens, some deferred):
//   a: needs E.cached_mtp.valid (the rows of `cached` were built by auto); the previous
//      session's parked rows are appended first, then AutoSession::start resumes at |cached|;
//   b: needs an auto snapshot (GDP + last hidden in the model's prefix bank -- the verify
//      scratch bank that plain snapshots use is overwritten by every drafted step); KV /
//      indexer are truncated to L, the MTP rows to L-1;
//   k: (serve --prefix-checkpoints N, perf2-ckpt-auto) the deepest prefix checkpoint inside the
//      common prefix that an auto prefill saved (its MTP rows cover it: prefix_checkpoint_find
//      resumable) -- restore (KV / indexer to P, GDP + last hidden back, MTP rows to the
//      record's count), then AutoSession::start resumes at P. b wins when its snapshot is at
//      least as deep (as in plain decoding);
//   c: AutoSession::start(reuse 0) resets the slot.
// Anything else (rows missing, plain / mtp / lookup state, no prefix bank) starts cold, so a
// resume never reads stale state. Auto takes no embedding overrides: a cached position that
// has one (a plain image prompt) never matches. With checkpoints on, the prefill (any path)
// saves checkpoints at the server's hints + the tail, as the plain path does.
int32_t Generator::start_auto(const std::vector<int32_t>& prompt, size_t& reuse, const std::vector<int64_t>& hints) {
    Engine& E = E_;
    NemoModel& m = *E.m;
    const bool mtp = m.has_mtp();
    const int slot = E.slot;
    park_auto();   // chat (one Generator per session): the previous turn's deferred MTP rows
    Engine::CachedMtp& cm = E.cached_mtp;
    reuse = 0;
    while (reuse < E.cached.size() && reuse < prompt.size() && E.cached[reuse] == prompt[reuse] &&
           emb_at(E.cached_emb, reuse) == nullptr)
        ++reuse;
    const size_t common = reuse, L = E.snap.ids.size();
    last_common_ = common;
    // perf2-ckpt-auto: GDP prefix checkpoints (serve with the prefix bank). Off: paths a / b / c
    // below run exactly as before.
    const bool ckpt_on = E.prefix_rollback && m.prefix_checkpoint_capacity() > 0;
    bool resumed = false;
    if (cm.valid && reuse > 0 && reuse == E.cached.size() && reuse < prompt.size()) {   // path a
        const size_t D = size_t(m.params().dim), np = cm.pend_tok.size();
        bool ok = cm.pend_h.size() == np * D;
        if (ok && mtp && np > 0) m.mtp_append(slot, cm.pend_h.data(), cm.pend_tok.data(), int(np));
        ok = ok && m.pos(slot) == int64_t(reuse) && (!mtp || m.mtp_len(slot) >= int64_t(reuse) - 1);
        if (ok) {
            last_path_ = 'a';
            resumed = true;
        }
    }
    // common >= L: the slot's rows [0, L) still hold the snapshot's ids (a cancelled path-k
    // prefill can leave |cached| >= L with other ids there)
    const bool b_ok = !resumed && E.prefix_rollback && E.snap.valid && E.snap.prefix_bank && E.snap.emb.empty() && L > 0 &&
                      prompt.size() >= L && E.cached.size() >= L && common >= L && m.pos(slot) >= int64_t(L) &&
                      (!mtp || m.mtp_len(slot) >= int64_t(L) - 1) && std::equal(E.snap.ids.begin(), E.snap.ids.end(), prompt.begin());
    // path k candidate: the deepest auto-resumable checkpoint inside the common prefix that still
    // leaves >= 1 token to forward (the first token is sampled from that forward's logits)
    int ck = -1;
    int64_t ck_pos = 0;
    if (!resumed && ckpt_on) {
        const int64_t lim = std::min({int64_t(common), int64_t(prompt.size()) - 1, m.pos(slot), int64_t(E.cached.size())});
        ck = m.prefix_checkpoint_find(slot, lim, /*resumable=*/true);
        if (ck >= 0) ck_pos = m.prefix_checkpoint_pos(slot, ck);
    }
    if (b_ok && (ck < 0 || int64_t(L) >= ck_pos)) {
        // path b: roll back to the snapshot taken right after the previous auto prefill
        E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(common))
                                             .str("action", "rollback").i64("to", int64_t(L)));
        m.truncate(slot, int64_t(L));
        m.restore_prefix(slot);
        if (mtp) m.mtp_truncate(slot, int64_t(L) - 1);
        E.cached.resize(L);
        E.cached_emb.clear();
        reuse = L;
        last_path_ = 'b';
        resumed = true;
    } else if (!resumed && ck >= 0) {
        // path k: truncate to the checkpoint, its GDP state + last hidden back, MTP rows to the
        // record's count (>= P-1; AutoSession::start cuts them to P-1 and appends row P-1 with
        // the new token at P), then resume the prefill at P
        E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(common))
                                             .str("action", "rollback_checkpoint").i64("to", ck_pos));
        m.prefix_checkpoint_restore(slot, ck);
        E.cached.resize(size_t(ck_pos));
        E.cached_emb.clear();
        if (size_t(ck_pos) < L) E.snap.valid = false;   // rows [ck_pos, L) get other ids now
        reuse = size_t(ck_pos);
        E.st.ckpt_reused += ck_pos;
        last_path_ = 'k';
        resumed = true;
    }
    if (!resumed) {   // path c: AutoSession::start resets the slot
        if (!E.cached.empty())
            E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(common))
                                                 .str("action", "reset"));
        reuse = 0;
        E.cached.clear();
        E.cached_emb.clear();
        E.snap.valid = false;
        last_path_ = 'c';
    }
    cm = Engine::CachedMtp{};   // parked rows: appended (a) or obsolete (b: past L; c: reset)
    asess_ = std::make_unique<AutoSession>(m, slot, sp_, seed_ ^ 0x9E3779B97F4A7C15ull, seed_ + 1, E.spec_depth,
                                           E.o.lookup_ngram, E.o.lookup_min_ngram, 64, E.o.mtp2_thresh,
                                           E.o.mtp2_q2_thresh, 0.7f, spec_gate_config(E.o));
    auto drop = [&] {
        E.cached.clear();
        E.cached_emb.clear();
        E.snap.valid = false;
        cm = Engine::CachedMtp{};
    };
    // Checkpoints of this prefill (any path; none for a regenerate, which forwards nothing): the
    // server's message-boundary hints + the tail save, on the backend's legal splits. Each save
    // lands after its forward's MTP rows (an auto resume point for the next request's path k).
    const bool plan_on = ckpt_on && reuse < prompt.size();
    CkptPrefillPlan plan;
    NemoModel::PrefixCkptStats before{};
    if (plan_on) {
        touch_hinted_checkpoints(m, slot, hints, int64_t(reuse));
        plan = checkpoint_plan(m, int64_t(reuse), int64_t(prompt.size()), hints);
        before = m.prefix_checkpoint_stats();
    }
    try {
        seq_ = asess_->start(prompt, sampler_, reuse, reuse == prompt.size() ? E.snap.logits.data() : nullptr,
                             plan_on ? &plan : nullptr);
    } catch (const diag::Interrupted&) {
        // serve cancel / SIGTERM: the tracer's stop hook fires after a completed forward, whose
        // MTP rows AutoSession::start still appends. The slot holds prompt[0, pos): keep it
        // resumable when the MTP rows cover it (Session::run keeps `cached` then), else drop it.
        const int64_t p = m.pos(slot);
        if (p > 0 && size_t(p) <= prompt.size() && (!mtp || m.mtp_len(slot) >= p - 1)) {
            E.cached.assign(prompt.begin(), prompt.begin() + std::ptrdiff_t(p));
            E.cached_emb.clear();
            cm.valid = true;
        } else {
            drop();
        }
        throw;
    } catch (...) {   // any other failure: the slot's state is unknown
        drop();
        throw;
    }
    E.cached = prompt;
    E.cached_emb.clear();
    cm.valid = true;
    if (plan_on) emit_prefix_ckpt(E, last_path_, int64_t(reuse), int64_t(prompt.size()), hints.size(), plan, before);
    if (E.prefix_rollback && m.prefix_snapshots() && reuse < prompt.size()) {   // serve: next request's rollback point
        m.snapshot_prefix(slot);
        E.snap.ids = prompt;
        E.snap.logits = m.last_logits();
        E.snap.emb.clear();
        E.snap.prefix_bank = true;
        E.snap.valid = true;
    }
    E.mtp_last = MtpStats{};
    return seq_.back();
}

// One decode step: forwards the pending token(s) and returns the newly emitted ones
// (1 without MTP, 1..depth+1 with).
std::vector<int32_t> Generator::step() {
    Engine& E = E_;
    NemoModel& m = *E.m;
    E.phase("decode");
    const uint64_t fwd0 = E.tr->fwd() + 1;
    const Clock::time_point t0 = Clock::now();
    std::vector<int32_t> out;
    if (E.spec == "auto") {
        const size_t before = seq_.size();
        asess_->step(seq_, sampler_);
        out.assign(seq_.begin() + std::ptrdiff_t(before), seq_.end());
        // The slot now holds seq_[0, size-1) (the last emitted token is not forwarded yet):
        // `cached` follows it, as the plain path's push_back does, for the next request's reuse.
        E.cached.insert(E.cached.end(), seq_.begin() + std::ptrdiff_t(before - 1), seq_.end() - 1);
    } else if (E.mtp_on) {
        const size_t before = seq_.size();
        dec_->step(seq_);
        out.assign(seq_.begin() + std::ptrdiff_t(before), seq_.end());
    } else {
        const std::vector<float>& lg = m.decode_step(E.slot, next_);
        lm_head_check(E, lg, sp_);
        E.cached.push_back(next_);
        if (!E.cached_emb.empty()) E.cached_emb.push_back(nullptr);   // decoded tokens: own embeddings
        next_ = logits_tap(E, lg, sp_, sampler_.sample(lg.data(), m.vocab()));
        out.push_back(next_);
    }
    const double us = us_since(t0);
    E.phase("decode");
    const uint64_t fwd1 = E.tr->fwd();
    Stats& s = E.st;
    s.decode_us += us;
    ++s.steps;
    const double per = us / double(out.size());
    // slow-step detector on RAW step time vs the running median of the last 32 steps. Not
    // per token: with MTP a step's cost is ~constant while it emits 1..4 tokens, so a
    // per-token criterion would flag low-acceptance steps instead of stalls.
    if (s.step_us.size() >= 8) {
        const size_t k = std::min<size_t>(32, s.step_us.size());
        std::vector<double> w(s.step_us.end() - std::ptrdiff_t(k), s.step_us.end());
        std::nth_element(w.begin(), w.begin() + std::ptrdiff_t(k / 2), w.end());
        const double med = w[k / 2];
        if (us > E.o.stall_factor * med) {
            ++s.slow_steps;
            if (s.slow_steps <= 20)
                E.log.warn("slow step", Json().i64("step", s.steps).num("us", us).num("median_us", med)
                                            .num("factor", us / med).i64("emitted", int64_t(out.size()))
                                            .u64("fwd0", fwd0).u64("fwd1", fwd1));
            else if (s.slow_steps == 21)
                E.log.warn("further slow-step warnings suppressed (see token events)");
        }
    }
    s.step_us_per_tok.push_back(per);
    s.step_us.push_back(us);
    // ---- token event ------------------------------------------------------------------
    const ArenaStats a = E.arena_stats();
    const ArenaStats& la = E.arena_last;
    Json aj;
    aj.u64("hits", a.hits - la.hits).u64("misses", a.misses - la.misses)
        .u64("pf_issued", a.prefetch_issued - la.prefetch_issued).u64("pf_hits", a.prefetch_hits - la.prefetch_hits)
        .u64("evict", a.evictions - la.evictions).u64("read_bytes", a.bytes_read - la.bytes_read)
        .u64("wait_us", a.wait_us - la.wait_us).u64("wait_pf_us", a.wait_prefetch_us - la.wait_prefetch_us)
        .u64("wasted", a.prefetch_wasted - la.prefetch_wasted)
        .u64("used_bytes", E.arena_used());
    E.arena_last = a;
    Json mj;
    if (E.mtp_on) {
        const MtpStats& ms = E.spec == "auto" ? asess_->stats() : dec_->stats();
        const MtpStats& lm = E.mtp_last;
        mj.u64("drafted", ms.drafted - lm.drafted).u64("accepted", ms.accepted - lm.accepted)
            .u64("rejected", (ms.drafted - ms.accepted) - (lm.drafted - lm.accepted));
        accumulate_mtp(ms, lm);
        E.mtp_last = ms;
        if (E.spec == "auto") {
            const AutoSession::StepInfo& si = asess_->last_step();
            mj.str("src", std::string(1, si.src)).num("q1", si.q1).num("q2", si.q2);
            for (int i = 0; i < 3; ++i) {
                const double now = asess_->phase_us(i);
                E.mtp_phase_us[i] += now - auto_phase_last_[i];
                auto_phase_last_[i] = now;
            }
            E.mtp_reforwards = asess_->rollbacks();
            E.auto_stats = asess_->auto_stats();
        }
    } else {
        mj.u64("drafted", 0).u64("accepted", 0).u64("rejected", 0);
    }
    const uint64_t kvb = E.kv_bytes();
    const diag::ProcMem pm = diag::proc_mem();
    s.peak_kv = std::max(s.peak_kv, kvb);
    s.peak_rss = std::max(s.peak_rss, pm.rss);
    s.peak_fp = std::max(s.peak_fp, pm.footprint);
    s.peak_arena_used = std::max(s.peak_arena_used, E.arena_used());
    if (!E.log.enabled(E.token_level)) {   // serve: token events at debug (nothing to build)
        E.log.flush();
        return out;
    }
    Json j;
    j.i64("step", s.steps).str("phase", "decode").i64("pos", m.pos(E.slot)).i64("emitted", int64_t(out.size())).ints("ids", out)
        .i64("us", int64_t(us)).num("us_per_tok", per).u64("fwd0", fwd0).u64("fwd1", fwd1).obj("arena", aj)
        .u64("hits_total", a.hits).u64("misses_total", a.misses).obj("mtp", mj).u64("kv_bytes", kvb)
        .u64("gdp_bytes", E.gdp_bytes()).u64("rss", pm.rss).u64("footprint", pm.footprint);
    E.log.emit(E.token_level, "token", j);
    E.log.flush();
    return out;
}

void Generator::accumulate_mtp(const MtpStats& now, const MtpStats& last) {
    MtpStats& t = E_.mtp_total;
    t.steps += now.steps - last.steps;
    t.drafted += now.drafted - last.drafted;
    t.accepted += now.accepted - last.accepted;
    t.emitted += now.emitted - last.emitted;
    t.all_accept_steps += now.all_accept_steps - last.all_accept_steps;
    t.zero_accept_steps += now.zero_accept_steps - last.zero_accept_steps;
    t.empty_steps += now.empty_steps - last.empty_steps;
    for (int i = 0; i < kMaxDraft; ++i) {
        t.drafted_at[i] += now.drafted_at[i] - last.drafted_at[i];
        t.accepted_at[i] += now.accepted_at[i] - last.accepted_at[i];
    }
    for (int i = 0; i <= kMaxDraft; ++i) t.accept_len_hist[i] += now.accept_len_hist[i] - last.accept_len_hist[i];
}

// Bytes to show for one generated token (control specials hidden, [THINK] etc. shown).
std::string token_text(const Engine& E, int32_t id) {
    if (!E.tok || id < 0 || uint32_t(id) >= E.tok->vocab_size()) return "<" + std::to_string(id) + ">";
    if (E.tok->is_control(uint32_t(id))) return "";
    return E.tok->token_bytes(uint32_t(id));
}

void print_stats(Engine& E, std::FILE* f) {
    Json s = summary_json(E);
    E.log.emit(Level::Info, "stats", s);
    const Stats& st = E.st;
    const ArenaStats a = E.arena_stats();
    const uint64_t acc = a.hits + a.misses;
    const diag::LayerTotals& lt = E.tr->totals();
    double tot = 0;
    for (double u : lt.us) tot += u;
    std::fprintf(f, "[stats] prompt %lld tok (reused %lld) | generated %lld tok in %lld steps | prefill %.1f tok/s | decode %.2f tok/s\n",
                 (long long)st.prompt_tokens, (long long)st.reused, (long long)st.generated, (long long)st.steps,
                 st.prefill_us > 0 ? double(st.prefilled) / (st.prefill_us / 1e6) : 0.0,
                 st.decode_us > 0 ? double(std::max<int64_t>(0, st.generated - st.turns)) / (st.decode_us / 1e6) : 0.0);
    std::fprintf(f, "[stats] ms/step p50 %.2f p99 %.2f max %.2f\n", pct(st.step_us, 50) / 1e3, pct(st.step_us, 99) / 1e3,
                 st.step_us.empty() ? 0.0 : *std::max_element(st.step_us.begin(), st.step_us.end()) / 1e3);
    std::fprintf(f, "[stats] ms/token p50 %.2f p95 %.2f p99 %.2f | slow steps %lld | arena hit %.1f%% (%llu/%llu), evictions %llu, read %.1f MB\n",
                 pct(st.step_us_per_tok, 50) / 1e3, pct(st.step_us_per_tok, 95) / 1e3, pct(st.step_us_per_tok, 99) / 1e3,
                 (long long)st.slow_steps, acc ? 100.0 * double(a.hits) / double(acc) : 0.0, (unsigned long long)a.hits,
                 (unsigned long long)acc, (unsigned long long)a.evictions, double(a.bytes_read) / 1e6);
    std::fprintf(f, "[stats] MTP %s: acceptance %.3f, %.2f tok/step | KV %.2f MB | RSS %.1f MB (peak %.1f MB)\n",
                 E.spec == "lookup" ? "lookup" : E.spec == "auto" ? "auto" : E.mtp_on ? "on" : "off",
                 E.mtp_total.acceptance_rate(), E.mtp_total.tokens_per_step(),
                 double(E.kv_bytes()) / 1e6, double(diag::proc_mem().rss) / 1e6, double(st.peak_rss) / 1e6);
    if (E.mtp_on && E.mtp_total.steps) {
        const double n = double(E.mtp_total.steps);
        std::fprintf(f, "[stats] MTP step: draft %.1f ms, verify %.1f ms, commit %.1f ms (per step) | partial-accept rollbacks (GDP replay) %llu/%llu steps"
                        " | steps without a draft %llu | acceptance at depth",
                     E.mtp_phase_us[0] / n / 1e3, E.mtp_phase_us[1] / n / 1e3, E.mtp_phase_us[2] / n / 1e3,
                     (unsigned long long)E.mtp_reforwards, (unsigned long long)E.mtp_total.steps,
                     (unsigned long long)E.mtp_total.empty_steps);
        for (int i = 0; i < std::max(3, E.spec_depth); ++i) std::fprintf(f, " %.3f", E.mtp_total.acceptance_at(i));
        std::fprintf(f, "\n");
    }
    if (E.o.lm_head_check) {
        const Stats::LmCheck& c = st.lmc;
        std::fprintf(f, "[stats] lm-head check (int8 vs bf16, %lld readouts): argmax agree %lld/%lld | logits rel-L2 mean %.2e max %.2e, "
                        "max |d| %.3g | sampling TV mean %.2e max %.2e\n",
                     (long long)c.n, (long long)c.argmax_agree, (long long)c.n, c.n ? c.sum_l2 / double(c.n) : 0.0, c.max_l2, c.max_abs,
                     c.n ? c.sum_tv / double(c.n) : 0.0, c.max_tv);
    }
    if (E.m) {
        const DenseQuantInfo& dq = E.m->dense_quant_info();
        std::fprintf(f, "[stats] dense %s: %d tensors int8 (%.2f GB bf16 -> %.2f GB), quantized in %.0f ms | %d wide | GPU-visible dense.bin %.2f GB (%s)\n",
                     E.o.dense.c_str(), dq.tensors, double(dq.bf16_bytes) / 1e9, double(dq.i8_bytes) / 1e9, dq.quant_us / 1e3,
                     dq.wide_tensors, double(dq.gpu_bytes) / 1e9,
                     dq.gpu_ranges < 0 ? "whole mapping" : (std::to_string(dq.gpu_ranges) + " ranges").c_str());
    }
    if (E.lref) {
        const Stats::LmCheck& c = st.lrc;
        std::fprintf(f, "[stats] logits vs ref (%lld readouts, teacher-forced): argmax agree %lld/%lld | logits rel-L2 mean %.2e median %.2e max %.2e, "
                        "max |d| %.3g | sampling TV mean %.2e max %.2e | min flip margin %.3g\n",
                     (long long)c.n, (long long)c.argmax_agree, (long long)c.n, c.n ? c.sum_l2 / double(c.n) : 0.0, c.median_l2(), c.max_l2,
                     c.max_abs, c.n ? c.sum_tv / double(c.n) : 0.0, c.max_tv, c.min_flip_margin < 1e29 ? c.min_flip_margin : -1.0);
    }
    if (const DenseCheck* dc = E.m ? E.m->dense_check() : nullptr) {
        for (int k = 0; k < int(DenseClass::kN); ++k) {
            const DenseClassStats& c = dc->cls[k];
            if (!c.tensors && !c.x_calls) continue;
            if (!c.tensors) {   // not quantized at load (FP8 / skipped): input range only
                std::fprintf(f, "[dense-check] %-10s not int8 | input max |x| %.3g (%llu calls)\n", dense_class_name(DenseClass(k)),
                             c.x_amax, (unsigned long long)c.x_calls);
                continue;
            }
            std::fprintf(f, "[dense-check] %-10s %3d tensors %6.1f M params | weight rel-L2 %.2e | output rel-L2 mean %.2e max %.2e"
                            " max |d| %.3g (%llu calls, %llu rows) | input max |x| %.3g\n",
                         dense_class_name(DenseClass(k)), c.tensors, double(c.params) / 1e6, c.w_rel_l2(), c.mean_rel(), c.max_rel,
                         c.max_abs, (unsigned long long)c.calls, (unsigned long long)c.rows, c.x_amax);
        }
    }
    if (tot > 0) {
        std::fprintf(f, "[stats] layer time:");
        for (int k = 0; k < 6; ++k)
            if (lt.calls[k])
                std::fprintf(f, " %s %.1f%% (%.0f us/call)", layer_kind_name(LayerKind(k)), 100.0 * lt.us[k] / tot,
                             lt.us[k] / double(lt.calls[k]));
        std::fprintf(f, "\n");
    }
    std::fflush(f);
}

void write_summary(Engine& E) {
    const Json s = E.has_frozen_summary ? E.frozen_summary : summary_json(E);
    E.log.emit(Level::Info, "summary", s);
    E.log.flush();
    if (!E.o.summary_file.empty()) {
        if (std::FILE* f = std::fopen(E.o.summary_file.c_str(), "w")) {
            std::fprintf(f, "%s\n", s.text().c_str());
            std::fclose(f);
        }
    }
    std::fflush(stdout);
    std::printf("%s\n", s.text().c_str());
    std::fflush(stdout);
}

bool save_snapshot(Engine& E, const char* trigger) {
    if (!E.m) return false;
    const bool ok = E.m->save_arena_snapshot();
    const ArenaWarmInfo& wi = E.m->warm_start_info();
    E.log.emit(Level::Info, "arena_warm_save",
               Json().b("ok", ok).str("trigger", trigger).str("path", wi.path)
                   .u64("entries", wi.saved_entries).num("us", wi.save_us).str("error", wi.save_error));
    if (!ok)
        E.log.warn("arena warm-start snapshot save failed",
                   Json().str("path", wi.path).str("error", wi.save_error));
    E.log.flush();
    return ok;
}

// ---- prefix-state persistence ------------------------------------------------------------
#ifndef NEMO_BUILD_ID
#define NEMO_BUILD_ID "dev"
#endif

std::string default_prefix_state_path() {
    const char* home = std::getenv("HOME");
    return std::string(home && *home ? home : ".") + "/.cache/nemo-engine/prefix-state.bin";
}

std::string prefix_state_path(const Opts& o, int slot) {
    return (o.prefix_persist_file.empty() ? default_prefix_state_path() : o.prefix_persist_file) + ".slot" + std::to_string(slot);
}

std::string prefix_state_config(const Engine& E) {
    std::string s = E.m ? E.m->prefix_state_config() : std::string();
    uint64_t h = 0;
    {
        std::FILE* f = std::fopen((E.o.weights_dir + "/params.json").c_str(), "rb");
        if (f) {
            h = 14695981039346656037ull;
            uint8_t buf[1 << 14];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) h = fnv1a64(buf, n, h);
            std::fclose(f);
        }
    }
    char hex[24];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    s += std::string("params_fnv=") + hex + "\n";
    s += std::string("build=") + NEMO_BUILD_ID + "\n";
    s += "spec=" + E.spec + "\n";
    return s;
}

PrefixPersistResult save_prefix_state(Engine& E, int slot, const PrefixSlot& s, const std::string& path) {
    PrefixPersistResult r;
    r.path = path;
    const Clock::time_point t0 = Clock::now();
    try {
        if (!E.m) throw std::runtime_error("no model");
        NemoModel& m = *E.m;
        if (E.spec != "off") throw std::runtime_error("spec " + E.spec + ": only plain decoding keeps a prefix cache");
        if (!m.manifest_hash_ok()) throw std::runtime_error("no manifest hash (manifest.json unreadable)");
        const int64_t len = int64_t(s.cached.size());
        if (len <= 0) throw std::runtime_error("empty slot");
        if (m.pos(slot) != len) throw std::runtime_error("cached ids (" + std::to_string(len) + ") != model position (" +
                                                         std::to_string(m.pos(slot)) + ")");
        const size_t V = size_t(m.vocab());
        bool with_snap = s.snap.valid && !s.snap.ids.empty() && s.snap.ids.size() <= s.cached.size() && s.snap.logits.size() == V &&
                         std::equal(s.snap.ids.begin(), s.snap.ids.end(), s.cached.begin());
        for (const float* e : s.snap.emb) with_snap = with_snap && e == nullptr;
        const int64_t mtp_rows = m.has_mtp() && m.mtp_len(slot) <= len ? m.mtp_len(slot) : 0;
        PrefixStateMeta meta;
        meta.manifest_hash = m.manifest_hash();
        meta.slot = uint32_t(slot);
        meta.capacity = m.config().capacity;
        meta.snap_len = with_snap ? int64_t(s.snap.ids.size()) : 0;
        meta.mtp_len = mtp_rows;
        meta.vocab = uint32_t(V);
        meta.dim = uint32_t(m.params().dim);
        meta.config = prefix_state_config(E);
        meta.ids = s.cached;
        if (with_snap) meta.snap_logits = s.snap.logits;
        meta.aux = s.aux;
        const std::vector<ByteRegion> regions = m.export_slot_state(slot, len, mtp_rows, with_snap);
        std::string err;
        PrefixIoStats st;
        if (!write_prefix_state(path, std::move(meta), regions, &err, &st)) throw std::runtime_error(err);
        r.ok = true;
        r.bytes = st.bytes;
        r.tokens = len;
        r.snap_tokens = with_snap ? int64_t(s.snap.ids.size()) : 0;
        r.mtp_rows = mtp_rows;
        r.hash_ms = st.hash_us / 1e3;
    } catch (const std::exception& e) {
        r.ok = false;
        r.error = e.what();
    }
    r.ms = us_since(t0) / 1e3;
    return r;
}

std::string default_prefix_spill_path() {
    const char* home = std::getenv("HOME");
    return std::string(home && *home ? home : ".") + "/.cache/nemo-engine/prefix-spill.bin";
}

std::string prefix_spill_path(const Opts& o, int entry) {
    return (o.prefix_spill_file.empty() ? default_prefix_spill_path() : o.prefix_spill_file) + "." + std::to_string(entry);
}

PrefixPersistResult load_prefix_state(Engine& E, int slot, const std::string& path, PrefixSlot* out) {
    PrefixPersistResult r;
    PrefixStateReader rd;
    if (check_prefix_state(E, slot, false, path, &rd, &r)) import_prefix_state(E, slot, &rd, out, &r);
    return r;
}

bool check_prefix_state(Engine& E, int slot, bool any_slot, const std::string& path, PrefixStateReader* rdp,
                        PrefixPersistResult* rp) {
    PrefixPersistResult& r = *rp;
    r.path = path;
    const Clock::time_point t0 = Clock::now();
    try {
        if (!E.m) throw std::runtime_error("no model");
        NemoModel& m = *E.m;
        PrefixStateReader& rd = *rdp;
        std::string err;
        if (!rd.open(path, &err)) {
            r.missing = rd.missing();
            throw std::runtime_error(err);
        }
        r.bytes = rd.file_bytes();
        const PrefixStateMeta& mt = rd.meta();
        if (E.spec != "off") throw std::runtime_error("spec " + E.spec + ": prefix cache off");
        if (!m.manifest_hash_ok() || mt.manifest_hash != m.manifest_hash()) throw std::runtime_error("manifest hash mismatch");
        const std::string want = prefix_state_config(E);
        if (mt.config != want) {
            // name the first differing line (the usual case: ctx / dense / build changed)
            std::string a, b;
            size_t i = 0, j = 0;
            while (i < mt.config.size() || j < want.size()) {
                const size_t ie = std::min(mt.config.find('\n', i), mt.config.size()), je = std::min(want.find('\n', j), want.size());
                a = mt.config.substr(i, ie - i);
                b = want.substr(j, je - j);
                if (a != b) break;
                i = ie + 1;
                j = je + 1;
            }
            throw std::runtime_error("config mismatch: file '" + a + "' vs model '" + b + "'");
        }
        if ((!any_slot && mt.slot != uint32_t(slot)) || slot < 0 || slot >= E.m->config().n_slots)
            throw std::runtime_error("slot mismatch");
        if (mt.vocab != uint32_t(m.vocab()) || mt.dim != uint32_t(m.params().dim)) throw std::runtime_error("vocab / dim mismatch");
        if (mt.capacity != m.config().capacity || mt.n_tokens() + kMaxDraft + 1 >= mt.capacity)
            throw std::runtime_error("does not fit the context");
        for (int32_t id : mt.ids)
            if (id < 0 || id >= m.vocab()) throw std::runtime_error("token id out of range");
        const bool with_snap = mt.snap_len > 0;
        if (mt.region_bytes != m.slot_state_layout(mt.n_tokens(), mt.mtp_len, with_snap)) throw std::runtime_error("state layout mismatch");
        r.ok = true;
        r.tokens = mt.n_tokens();
        r.snap_tokens = mt.snap_len;
        r.mtp_rows = mt.mtp_len;
    } catch (const std::exception& e) {
        r.ok = false;
        r.error = e.what();
    }
    r.ms += us_since(t0) / 1e3;
    return r.ok;
}

bool import_prefix_state(Engine& E, int slot, PrefixStateReader* rdp, PrefixSlot* out, PrefixPersistResult* rp) {
    PrefixPersistResult& r = *rp;
    const Clock::time_point t0 = Clock::now();
    bool touched = false;
    try {
        if (!E.m) throw std::runtime_error("no model");
        NemoModel& m = *E.m;
        PrefixStateReader& rd = *rdp;
        const PrefixStateMeta& mt = rd.meta();
        std::string err;
        const bool with_snap = mt.snap_len > 0;
        touched = true;
        const std::vector<ByteRegion> regions = m.import_slot_state(slot, mt.n_tokens(), mt.mtp_len, with_snap);
        PrefixIoStats st;
        if (!rd.read_state(regions, &err, &st)) throw std::runtime_error(err);
        PrefixSlot ps;
        ps.cached = mt.ids;
        if (with_snap) {
            ps.snap.valid = true;
            ps.snap.ids.assign(mt.ids.begin(), mt.ids.begin() + std::ptrdiff_t(mt.snap_len));
            ps.snap.logits = mt.snap_logits;
        }
        ps.aux = mt.aux;
        ps.created_unix_us = mt.created_unix_us;
        r.ok = true;
        r.tokens = mt.n_tokens();
        r.snap_tokens = mt.snap_len;
        r.mtp_rows = mt.mtp_len;
        r.hash_ms = st.hash_us / 1e3;
        if (out) *out = std::move(ps);
    } catch (const std::exception& e) {
        r.ok = false;
        r.error = e.what();
        if (touched && E.m) {
            try {
                E.m->reset(slot);   // half-written state: cold
            } catch (...) {
            }
        }
    }
    r.ms += us_since(t0) / 1e3;
    return r.ok;
}

bool unload(Engine& E, bool save) {
    bool ok = true;
    if (save && E.m && E.o.arena_warm && E.o.arena_warm_save) ok = save_snapshot(E, "unload");
    sample_mem(E);
    E.cached.clear();
    E.cached_emb.clear();
    E.snap = Engine::Snapshot{};
    E.slot = 0;
    const Clock::time_point td = Clock::now();
    E.m.reset();
    E.ws.reset();
    E.tr.reset();
    E.model_phases_emitted = 0;
    E.log.emit(Level::Info, "unload", Json().num("ms", us_since(td) / 1e3));
    E.log.flush();
    return ok;
}

// =====================================================================================
// images (vision / chat --image) -- moved from main.cpp of main bea71af unchanged
// =====================================================================================
chat::ImageConfig image_config_of(const VisionParams& vp) {
    chat::ImageConfig c;
    c.patch_size = vp.patch;
    c.max_image_size = vp.max_image_size;
    c.spatial_merge_size = vp.merge_tokens() > 1 ? vp.merge : 1;
    return c;
}

// Decode --image, size it with the chat template's grid rule (MC _image_to_num_tokens) and
// preprocess it into patches [rows*cols, patch_dim]; fills E.vis's image / grid fields.
std::vector<float> prepare_image(Engine& E, const VisionParams& vp) {
    Engine::Vis& v = E.vis;
    Clock::time_point t = Clock::now();
    const image::Rgb8 img = image::decode_file(E.o.image);
    v.decode_ms = us_since(t) / 1e3;
    v.image_width = img.width;
    v.image_height = img.height;
    chat::ChatTemplate::image_grid(image_config_of(vp), img.width, img.height, &v.width_tokens, &v.height_tokens,
                                   &v.resized_width, &v.resized_height);
    v.tokens = v.width_tokens * v.height_tokens;
    v.dim = vp.text_dim;
    t = Clock::now();
    std::vector<float> patches = image::preprocess_rgb(img, v.resized_width, v.resized_height, vp.patch);
    v.preprocess_ms = us_since(t) / 1e3;
    return patches;
}

void emit_vision_event(Engine& E) {
    Json j = vision_json(E);
    j.str("backend", E.o.backend);
    E.log.emit(Level::Info, "vision", j);
    E.log.flush();
}

// chat --image: encode once before the first turn, then release the tower (its ~3.3 GB of
// weights leave the GPU-registered / resident set again); the embeddings stay in E.vis.emb
// for every later full re-prefill of the conversation.
void encode_chat_image(Engine& E) {
    NemoModel& m = *E.m;
    const VisionParams& vp = m.vision_params();
    if (!vp.present) throw std::runtime_error("chat --image: the checkpoint has no vision encoder (params.json vision_encoder)");
    vp.require();
    if (!E.tmpl) throw std::runtime_error("chat --image needs the tokenizer");
    E.phase("image");
    const std::vector<float> patches = prepare_image(E, vp);
    Engine::Vis& v = E.vis;
    E.phase("vision");
    v.emb.assign(size_t(v.tokens) * size_t(v.dim), 0.0f);
    m.encode_image(patches.data(), v.resized_height / vp.patch, v.resized_width / vp.patch, v.emb.data());
    const NemoModel::VisionInfo& vi = m.vision_info();
    v.bind_ms = vi.bind_ms;
    v.prefault_ms = vi.prefault_ms;
    v.attach_ms = vi.attach_ms;
    v.encode_ms = vi.encode_ms;
    v.weight_bytes = vi.weight_bytes;
    v.resident_bytes = vi.resident_bytes;
    v.workspace_bytes = vi.workspace_bytes;
    sample_mem(E);
    m.release_vision();
    v.done = true;
    emit_vision_event(E);
}

// Per-prompt embedding overrides: E.vis.emb rows at the [IMG] positions of the (one) image
// placement, row-major over the merged grid == the template's [IMG] order (rows of Wt [IMG]
// then one [IMG_BREAK] / [IMG_END]).
std::vector<const float*> image_rows(const Engine& E, const chat::Encoded& enc, const std::vector<int32_t>& ids) {
    const Engine::Vis& v = E.vis;
    if (enc.images.size() != 1 || !v.done || v.emb.empty())
        throw std::runtime_error("chat: one encoded image per conversation is supported");
    const chat::ImagePlacement& pl = enc.images[0];
    if (pl.width_tokens != v.width_tokens || pl.height_tokens != v.height_tokens)
        throw std::runtime_error("chat: the template's image grid differs from the encoder's");
    uint32_t img_id = UINT32_MAX;
    if (!E.tok->special_id("[IMG]", &img_id)) throw std::runtime_error("chat: the tokenizer has no [IMG] token");
    std::vector<const float*> emb(ids.size(), nullptr);
    const size_t W = size_t(pl.width_tokens), D = size_t(v.dim);
    for (size_t y = 0; y < size_t(pl.height_tokens); ++y)
        for (size_t x = 0; x < W; ++x) {
            const size_t pos = pl.offset + y * (W + 1) + x;
            if (pos >= ids.size() || uint32_t(ids[pos]) != img_id) throw std::runtime_error("chat: [IMG] token layout mismatch");
            emb[pos] = v.emb.data() + (y * W + x) * D;
        }
    return emb;
}

int finish(Engine& E) {
    sample_mem(E);
    if (std::string(E.status) == "ok" && E.o.arena_warm && E.o.arena_warm_save && E.m) save_snapshot(E, "exit");
    if (E.ws) {
        const auto dm = E.ws->mapping("dense");
        const auto xm = E.ws->mapping("experts");
        const Clock::time_point tr_ev = Clock::now();
        E.log.emit(Level::Info, "residency",
                   Json().num("dense_resident_frac_start", E.init_dense_res).num("dense_resident_frac_end", resident_frac(dm.first, dm.second))
                       .num("experts_resident_frac_start", E.init_experts_res)
                       .num("experts_resident_frac_end", resident_frac(xm.first, xm.second))
                       .i64("dense_warm_threads", E.o.warm_threads)
                       .num("dense_warm_us", E.m ? E.m->dense_warm_us() : -1.0)
                       .num("dense_warm_wait_us", E.m ? E.m->dense_warm_wait_us() : 0.0));
        if (E.log.enabled(Level::Debug))
            E.log.emit(Level::Debug, "load_phase",
                       Json().str("phase", "residency_event_exit").num("at_ms", us_since(E.t_start) / 1e3)
                           .num("ms", us_since(tr_ev) / 1e3));
    }
    // Freeze the summary (wall + model-dependent fields) before the explicit teardown: same
    // wall_ms semantics as before (summary covers everything up to the exit diagnostics, not
    // destructor time), while the timed teardown can be logged (debug) before the closing
    // summary line.
    E.wall_us_frozen = us_since(E.t_start);
    E.frozen_summary = summary_json(E);
    E.has_frozen_summary = true;
    {
        const Clock::time_point td = Clock::now();
        E.m.reset();
        const double model_ms = us_since(td) / 1e3;
        E.ws.reset();
        E.tok.reset();
        E.tmpl.reset();
        E.tr.reset();
        if (E.log.enabled(Level::Debug))
            E.log.emit(Level::Debug, "load_phase",
                       Json().str("phase", "teardown").num("at_ms", us_since(E.t_start) / 1e3).num("ms", us_since(td) / 1e3)
                           .num("model_ms", model_ms));
    }
    write_summary(E);
    return E.exit_code;
}

}  // namespace app
}  // namespace nemo
