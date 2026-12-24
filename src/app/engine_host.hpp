// Engine host: the engine lifecycle shared by the CLI commands (src/main.cpp: chat, bench, vision)
// and the API server (src/server/serve.cpp: serve). Moved out of main.cpp unchanged (P0 of
// docs/design-gui-app.md §9): options + common flag parsing, the signal / crash protocol,
// Engine (model + tokenizer + template + diag log + run stats), load() with its load-phase
// marks, Generator (prefill with prefix reuse + decode steps, plain / MTP / lookup / auto),
// the exit summary JSON and the exit tail (warm-start save, residency event, teardown).
//
// Additions for serve (no effect on chat / bench, whose defaults leave them off):
//   * Engine::on_load_phase      live load-phase callback (load() marks + NemoModel ctor marks
//                                via EngineConfig::load_phase_cb), invoked on the loading
//                                thread; the receiver must be thread-safe.
//   * Engine::prefix_rollback    prefix-reuse path B (design §5.4.3): snapshot_gdp right after
//                                every plain prefill (+ its logits); a prompt that is not a strict
//                                extension of the cached ids but starts with the snapshot's ids
//                                rolls back with truncate + restore_gdp and prefills the rest.
//                                --spec auto (perf-prefix-auto): the same paths A / B / C, with the
//                                snapshot in the model's GDP prefix bank (snapshot_prefix: verify
//                                overwrites the scratch slot) and the MTP rows kept in step
//                                (Engine::cached_mtp, AutoSession::start(.., reuse)).
//   * Engine::token_level        level of the per-step "token" event (serve: debug).
//   * Engine::stop_pred / on_forward_end   tracer stop predicate and per-forward progress hook.
//   * Generator::set_sampling    per-request SamplerParams + seed (fresh Sampler).
//   * unload()                   save snapshot + destroy model / weights (tokenizer kept).
//
// Vision (merged from main, bea71af; REPORT-vision.md §2.5, REPORT-serve.md §9): the image
// helpers of `nemo vision` / `chat --image` live here next to the engine they feed --
// prepare_image (decode + grid + patches), encode_chat_image (lazy tower, encode once, release),
// image_rows (per-position override rows for one rendered prompt) -- and Generator::start takes
// the per-token embedding overrides (plain decoding only) down to NemoModel::prefill(.., emb),
// sliced to the positions actually prefilled. Text-only runs pass no overrides: same paths.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/chat_template.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"
#include "core/vision.hpp"
#include "core/weights.hpp"
#include "diag/log.hpp"
#include "diag/tracer.hpp"
#include "tokenizer/nemo_tokenizer.hpp"

namespace nemo {
namespace app {

using Clock = std::chrono::steady_clock;
inline double us_since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

// =====================================================================================
// options
// =====================================================================================
struct Opts {
    std::string cmd;
    std::string weights_dir;
    std::string backend = "cpu";
    std::string log_file, summary_file, kernels_dir, tekken;
    std::string log_level = "info";
    std::string kernel_events = "auto";   // auto = on iff backend == metal
    std::string mtp = "off";              // off by default (parent decides any flip). Fixed MTP path
                                          // (REPORT-mtp.md): ~56% depth-1 acceptance on natural text,
                                          // but decode is still below plain (verify cost, see report).
    int chunk = 64;
    int prefill_block = 1024;             // block prefill: long prompts run layer by layer over blocks of up to N
                                          // tokens, one expert pass per layer (0 = off). Real weights, 8K prompt:
                                          // 261 -> 479 tok/s, same tokens (REPORT-prefill-block.md §6)
    int64_t ctx = 8192;
    int64_t arena_mb = 24576;             // 24 GB: measured 21.3 -> 23.3 tok/s decode vs 16 GB; RSS ~24 GB.
                                          // 26/28/32 GB COLLAPSE to ~0.3 tok/s on the 64 GB Mac (memory
                                          // pressure on the GPU-bound set; REPORT-arena.md) -- do not raise.
    // --arena-mb auto-max (perf-arena-automax, docs/serve-api.md "Arena memory policy"): request
    // 38 GiB (or memory_target_gb - planned caches) and clamp it to the measured headroom at load:
    // avail - planned (KV + indexer + GDP + MTP caches) - prefill staging - memory_reserve_gb.
    // Manual --arena-mb above 24576 uses the same clamp; <= 24576 keeps the legacy clamp.
    std::string arena_size_policy;        // "" = --arena-mb MiB | "auto" (60 % rule, resolved at load) | "auto-max"
    double memory_target_gb = 0;          // auto-max: arena + planned caches target, GiB (0 = off)
    double memory_reserve_gb = 6;         // extended clamp reserve, GiB (4..16)
    int io_threads = 4;
    bool prefetch = true;
    int prefetch_depth = 1;
    int prefetch_width = 0;               // 0 = top_k per token (the true union scale). Width 16 caused
                                          // prefetch churn/mispredict evictions: plain en 55.6 -> 65.9 tok/s
                                          // with --demote-unused-prefetch (REPORT-spec-polish.md; round 6)
    bool prefetch_width_set = false;      // --prefetch-width given on the command line: also applies under
                                          // --spec auto (which otherwise uses 0; perf-verify-gate A/B)
    bool demand_request = true;
    bool demote_unused = true;            // demote mispredicted prefetches to LRU (same report);
                                          // --demote-unused-prefetch on|off / model.advanced.demote_unused_prefetch.
                                          // Honoured under --spec auto too (which used to force it on; the
                                          // default is on, so only an explicit off changes anything)
    // Selective prefill prefetch + cheap MTP rows (perf-prefetch-mtp round,
    // REPORT-perf-prefetch-mtp.md). Defaults = the previous behaviour; the parent picks
    // defaults after the real-weight A/B. All are IO scheduling / bitwise-identical rows.
    int prefetch_vote = 0;                // prefill lookahead: experts predicted by >= N chunk tokens (0/1 = union)
    int prefetch_vote_min_n = 16;         // ... only for forwards of >= M tokens (decode / verify keep the union)
    int prefetch_top_b = 0;               // ... and at most B per layer, by votes (0 = no cap)
    int prefetch_budget = 0;              // ... vote-descending, at most B reads per layer per forward (0 = off;
                                          // perf2-prefetch-budget, REPORT-perf2-prefetch-budget.md)
    bool prefetch_first_moe = false;      // cross-chunk prefetch of the first MoE layer (prefill-sized forwards)
    std::string mtp_append = "full";      // cache-only MTP rows: full (DSA mixer, output dropped) | kv (cache rows only)
    bool io_nocache = false;
    std::string arena_policy = "lru";     // lru | slru (REPORT-perf-arena-slru.md; parent decides any flip)
    double arena_slru_protected = 0.67;   // slru: protected segment fraction of the slots, (0, 1)
    std::string arena_trace;              // arena access trace file (offline policy sim); empty = off
    // warm-start arena (CLI default ON; EngineConfig default off so tests are unchanged)
    bool arena_warm = true;
    std::string arena_warm_file;          // empty = ~/.cache/nemo-engine/arena-warmstart.bin
    bool arena_warm_save = true;
    int arena_restore_pct = kDefaultArenaRestorePct;
    double arena_warm_interval = 0.0;     // chat: per-turn save interval seconds (default 60)
    bool arena_warm_interval_set = false;
    bool arena_warm_prefetched = true;
    // serve: persist each KV slot's prefix cache (ids + KV / indexer / GDP / MTP rows + rollback
    // snapshot) at unload and restore it after the next load (perf-prefix-persist; serve default ON:
    // model.advanced.prefix_persist / prefix_persist_file). Plain decoding (spec off) only.
    bool prefix_persist = false;
    std::string prefix_persist_file;      // empty = ~/.cache/nemo-engine/prefix-state.bin; slot k: <file>.slot<k>
    // serve: spill a slot's prefix cache to disk before a request drops >= prefix_spill_min_tokens
    // of its cached ids (path c reset / path k rollback) and restore it when a later prompt
    // matches it (perf2-prefix-spill; serve default ON: model.advanced.prefix_spill / _file /
    // _min_tokens). Same file format and checks as prefix_persist. Plain decoding (spec off) only.
    bool prefix_spill = false;
    std::string prefix_spill_file;        // empty = ~/.cache/nemo-engine/prefix-spill.bin; bank entry k: <file>.<k>
    int64_t prefix_spill_min_tokens = 1024;
    bool expert_waves = true, grouped_experts = true, tile_dense = true;   // prefill expert-union batching (ablation switches)
    std::string sw_dense = "multi";       // metal: shuffle-wide dense kernels (bitwise the per-token kernel; REPORT-spec-decode.md)
                                          // multi = forwards of 2..8 tokens (speculative verify) | all = also n = 1 decode | off
    int mma_dense = 16;                   // metal: tensor-unit int8/fp8 projections for forwards of >= N tokens (0 = off)
    bool mma_xs = false;                  // metal: tensor-unit int8/fp8 projections carry x as fp16 hi + lo
    int mma_dense_small = 0;              // metal: 16-token tensor-unit tiles for int8/fp8/router projections of
                                          // N..15-token forwards (verify; 0 = off; REPORT-spec-verify.md)
    bool wide_small_tb = false;           // metal: 2- / 4-token wide dense passes for n = 2 / 3..4 (verify; bitwise TB 8)
    int mma_experts = 16;                 // metal: tensor-unit routed experts for forwards of >= N tokens (0 = off).
                                          // On by the user's choice (REPORT-prefill-block.md §6); not bitwise the SIMD
                                          // kernels, single-token decode keeps those
    bool mma_experts_xs = false;          // metal: tensor-unit routed experts carry x as fp16 hi + lo
    int warm_threads = 8;                 // dense.bin prefault threads at load (0 = off)
    bool resident_at_load = true;         // metal: make the registered regions resident at load
    std::string lm_head = "int8";         // int8 (quantized at load; default since the lm-head round, REPORT-lmhead.md:
                                          // readout kernel 3.5 -> 1.4 ms GPU, decode p50 step -5 ms, identical real-weight
                                          // greedy and sampled chat transcripts in the checks) | bf16 (exact, as stored)
    bool lm_head_check = false;           // int8: also run the bf16 head per step and report the difference
    std::string dense = "int8";           // dense projections: int8 (BF16 classes quantized at load, per-128-column
                                          // scales, REPORT-dense-quant.md) | bf16 (as stored)
    std::string dense_skip = "router";    // classes kept exact under --dense int8 (comma list; "none" = quantize all).
                                          // router: gates pick the experts; int8 gates moved real-weight sampling TV
                                          // 1.40e-2 -> 1.72e-2 for ~0.1 ms/step (REPORT-dense-quant.md §4)
    bool dense_wide = true;               // metal: vectorized ("wide") kernels for every dense projection
    bool dense_check = false;             // int8: per-class output error vs the BF16 originals (diagnostic, slow)
    std::string logits_dump, logits_ref;  // bench: write / teacher-force-and-compare per-readout logits
    float temp = 1.0f, top_p = 1.0f, min_p = 0.005f;
    uint64_t seed = 1234;
    double stall_factor = 3.0;
    // bench
    int tokens = 128, prompt = 512;
    bool mtp_probe = false;               // bench: teacher-forced MTP draft quality A/B (diagnostic)
    std::string prompt_file;              // bench: tokenize this text as the prompt (else synthetic ids);
                                          // chat: the file is the first user message
    int mtp_depth = 1;                    // drafts per MTP step (1..3); default 1: depth 2-3 lose on prose/code even here
    std::string spec;                     // off | mtp | lookup | auto ("" = from --mtp: on/auto -> mtp). Default off.
    int spec_depth = 0;                   // max drafts per step (0: mtp -> --mtp-depth; lookup -> 3; auto -> 6)
    int lookup_ngram = 3, lookup_min_ngram = 2;   // prompt lookup: longest / shortest suffix n-gram matched
    float mtp2_thresh = 0.6f, mtp2_q2_thresh = 0.35f;  // --spec auto: adaptive MTP depth-2 q_top gates (0 off)
    // serve, --spec off or auto: GDP prefix checkpoints per KV slot (perf-prefix-ckpt round,
    // REPORT-perf-prefix-ckpt.md; auto: REPORT-perf2-ckpt-auto.md). 0 = off (the path a / b / c
    // prefix reuse of before, bit for bit). N > 0 reserves N x 31.65 MB (real model) per slot and
    // lets a prompt that diverges from the cached one roll back to the deepest checkpoint <= the
    // common prefix (path k). mtp / lookup: ignored (warning; those sessions always start cold).
    int prefix_checkpoints = 0;
    // --spec auto MTP gate cost model (perf-verify-gate round, core/spec_gate.hpp). Defaults = the
    // pre-round gate. CLI only (no config.json key yet: defaults pending the real-weight A/B).
    double spec_cost_d1 = 1.58, spec_cost_d2 = 2.1;    // MTP step cost in plain-step units (static / calibration prior)
    double spec_gate_close = 0.88, spec_gate_close_flat = 0.97;   // close the gate below this gain EMA (generic / prose prompt)
    bool spec_cost_calib = false;         // live-calibrate the costs from step wall times (sampled schedule timing-dependent)
    int spec_gate_backoff = 2;            // MTP re-probe cooldown cap after consecutive failed probes (x1, x2, x4 .. <= N)
    // chat
    int max_tokens = 512;
    std::string system, reasoning_effort = "high";
    bool echo = false;
    // vision (and chat --image)
    std::string image;                    // image file (ImageIO: PNG, JPEG, ...)
    std::string out;                      // vision: raw f32 LE [tokens, dim] embeddings
    bool json = false;                    // vision / eval: stdout is the summary JSON line only
    // eval (src/app/eval.hpp; no effect on the other commands, which reject these flags)
    bool ctx_set = false;                 // --ctx given (eval otherwise sizes the KV capacity to the run)
    std::string corpus, mcq;              // perplexity corpus | multiple-choice JSONL
    std::string eval_mode;                // "ppl" | "mcq" (set by validate_opts)
    int64_t ctx_len = 2048;               // positions per perplexity window (BOS included)
    int64_t stride = 0;                   // corpus tokens between window starts (0 = ctx_len: disjoint)
    int64_t max_windows = 0, max_items = 0, n_shot = 0;   // 0 = all / all / zero-shot
    std::string mcq_format = "cloze";     // cloze | letters
    bool mcq_reuse = true;                // forward each item's context once (KV truncate + GDP restore)
    std::vector<std::string> eval_flags;  // eval-only flags seen, in order (validation)
};

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

int64_t to_i64(const std::string& flag, const std::string& v);
double to_f64(const std::string& flag, const std::string& v);
bool on_off(const std::string& flag, const std::string& v);

// The engine flags shared by chat, bench and serve (same names and semantics). Returns true
// when `a` was one of them (its value, if any, taken with val(), which throws UsageError
// when missing).
bool parse_common_option(const std::string& a, const std::function<std::string()>& val, Opts& o);
// The post-scan validation of chat / bench (also used by serve with cmd == "serve").
void validate_opts(Opts& o);
// --spec auto MTP gate configuration from the --spec-cost-* / --spec-gate-* flags.
SpecGateConfig spec_gate_config(const Opts& o);
// The decode prefetch width the engine runs with: --spec auto uses 0 unless --prefetch-width was given.
int effective_prefetch_width(const Opts& o);
// Whether mispredicted prefetches are demoted (EngineConfig::demote_unused_prefetch): --demote-unused-prefetch /
// model.advanced.demote_unused_prefetch, default on, in every mode (--spec auto included: an explicit off wins).
bool effective_demote_unused(const Opts& o);

// =====================================================================================
// signals
// =====================================================================================
extern std::atomic<int> g_stop;          // SIGINT / SIGTERM: finish the current step, then stop
extern int g_log_fd;
extern const char* volatile g_phase;
extern const char* g_cmd;
extern Clock::time_point g_t0;
// Async-signal-safe cleanup run on the paths that skip normal teardown (a second stop signal,
// a fatal signal) right before the process dies. Serve: release the dev real-run lockdir.
extern void (*volatile g_signal_exit_hook)();

void install_signals();
bool stop_in_prefill();

// =====================================================================================
// small system probes
// =====================================================================================
uint64_t sysctl_u64(const char* name);
// sysctl iogpu.wired_limit_mb (0 = OS default; a session-only GPU wired ceiling in MiB); -1 = absent.
int64_t wired_limit_mb();
double resident_frac(const uint8_t* base, size_t len);
uint64_t file_size(const std::string& p);
double pct(std::vector<double> v, double q);   // nearest rank

// =====================================================================================
// run state
// =====================================================================================
struct Stats {
    int64_t prompt_tokens = 0;     // tokens in the (last) prompt
    int64_t prefilled = 0;         // tokens actually forwarded by prefill (prefix reuse skips some)
    int64_t reused = 0;            // prompt tokens served from the cached prefix
    int64_t ckpt_reused = 0;       // ... of which through a prefix-checkpoint restore (path k)
    int64_t generated = 0;
    int64_t steps = 0;
    int64_t turns = 0;
    double prefill_us = 0, decode_us = 0, ttft_us = -1;
    // Prefills interrupted by a cancel / signal (not in prefilled / prefill_us above, which
    // stay the sum of the completed prefill phases): count, tokens forwarded before the
    // interrupt, wall time. Actual prefill compute = prefill_us + cancelled_prefill_us.
    int64_t cancelled_prefills = 0, cancelled_prefilled = 0;
    double cancelled_prefill_us = 0;
    std::vector<double> step_us_per_tok;
    std::vector<double> step_us;   // raw step wall time (stall detection / ranking: MTP-neutral)
    uint64_t peak_kv = 0, peak_rss = 0, peak_fp = 0, peak_arena_used = 0;
    int64_t slow_steps = 0;
    // --lm-head-check: int8 head vs the bf16 head, per single-token readout
    struct LmCheck {
        int64_t n = 0, argmax_agree = 0;
        double sum_l2 = 0, max_l2 = 0, max_abs = 0, sum_tv = 0, max_tv = 0, min_flip_margin = 1e30;
        std::vector<double> l2s;   // per readout (median)
        double median_l2() const;
    } lmc;
    LmCheck lrc;                   // --logits-ref: this run vs the reference file, per readout
};

struct Engine {
    Opts o;
    diag::EventLog log;
    std::unique_ptr<diag::Tracer> tr;
    std::unique_ptr<WeightStore> ws;
    std::unique_ptr<NemoModel> m;
    std::shared_ptr<NemoTokenizer> tok;          // shared: serve keeps it across unload / reload
    std::shared_ptr<chat::ChatTemplate> tmpl;
    bool mtp_on = false;             // speculative decoding on (any drafter; the stats keep the "mtp" name)
    std::string spec = "off";        // off | mtp | lookup
    int spec_depth = 0;
    Stats st;
    MtpStats mtp_total;
    ArenaStats arena_last{};
    MtpStats mtp_last{};
    AutoStats auto_stats{};
    double mtp_phase_us[3] = {};     // draft | verify | commit wall time (MTP on)
    uint64_t mtp_reforwards = 0;
    const char* status = "ok";
    std::string error;
    int exit_code = 0;
    Clock::time_point t_start = Clock::now();
    // KV slots of the model (EngineConfig::n_slots; chat / bench: 1) and the slot the Generator
    // works on. cached / cached_emb / snap describe that slot (serve --slots 2 keeps the other
    // slot's copies and swaps them in when it routes a request there; src/server/session.cpp).
    int n_slots = 1;
    int slot = 0;
    std::vector<int32_t> cached;   // tokens forwarded into the active slot (chat prefix reuse)
    // The embedding override each cached position was forwarded with (vision): empty when no
    // cached position had one, else cached.size() entries (null = the token's own embedding).
    // Prefix reuse matches ids AND these pointers, so a caller must keep an image's rows at
    // one address for as long as the prefix is cached (chat: E.vis.emb until /reset).
    std::vector<const float*> cached_emb;
    double init_dense_res = -1, init_experts_res = -1;
    double wall_us_frozen = -1;   // frozen pre-teardown wall for the summary (startup timing)
    diag::Json frozen_summary;    // summary captured before the explicit teardown
    bool has_frozen_summary = false;
    double model_ctor0_us = 0;    // NemoModel ctor entry offset from load() t0
    size_t model_phases_emitted = 0;
    // --logits-dump / --logits-ref (bench, mtp off): one record per readout = V f32 logits +
    // the int32 token taken next. Header: "NEMOLG1\0" + int32 V.
    std::FILE* ldump = nullptr;
    std::FILE* lref = nullptr;
    std::vector<float> lref_buf;
    int64_t lref_records = 0;
    bool lref_eof = false;
    // ---- serve additions (defaults = chat / bench behaviour) ---------------------------------
    std::function<void(const char* phase, double at_ms, double ms)> on_load_phase;
    bool (*stop_pred)() = stop_in_prefill;       // installed on the tracer by load()
    std::function<void(int, int64_t)> on_forward_end;   // installed on the tracer by load()
    diag::Level token_level = diag::Level::Info;
    bool prefix_rollback = false;  // path B (plain decode; --spec auto with the model's prefix bank)
    // serve, model.advanced.prefix_spill (perf2-prefix-spill): called by Generator::start (plain
    // decoding) right before it drops cached ids of the active slot -- a path-c reset (keep 0) or
    // a path-k checkpoint rollback (keep = the checkpoint position) -- while E.cached / E.snap and
    // the model slot still hold them. Exceptions are swallowed; its wall time is not counted as
    // prefill. Empty (chat / bench / feature off): never called.
    std::function<void(int64_t keep)> on_prefix_drop;
    struct Snapshot {
        bool valid = false;
        std::vector<int32_t> ids;  // the prompt whose prefill ended at the snapshot
        std::vector<float> logits; // its last-token logits (regenerate)
        std::vector<const float*> emb;   // its embedding overrides (empty = none)
        // --spec auto snapshot: GDP + last hidden in the model's prefix bank
        // (NemoModel::snapshot_prefix; speculative verify overwrites the scratch bank that
        // plain snapshots use). Restored with restore_prefix by either decode mode.
        bool prefix_bank = false;
    } snap;
    // --spec auto prefix reuse: the MTP-head side of `cached` (it travels with `cached` /
    // `snap` between serve slots). valid: the slot's MTP rows 0..cached.size()-2 are committed
    // in the model, except the last session's deferred rows parked here (pend_*: appended by
    // the next start that resumes; Generator::park_auto). False after anything that forwards
    // without MTP rows (plain / mtp / lookup start) or resets: resuming would need the hidden
    // states of the whole prefix, so auto then starts cold.
    struct CachedMtp {
        bool valid = false;
        std::vector<float> pend_h;       // parked rows: h [n * dim]
        std::vector<int32_t> pend_tok;   // parked rows: tokens [n]
    } cached_mtp;
    double load_ms = 0;            // last load() wall
    // vision / chat --image: the encoded image (summary + the "vision" event)
    struct Vis {
        bool done = false;
        int image_width = 0, image_height = 0;
        int width_tokens = 0, height_tokens = 0, tokens = 0, dim = 0, resized_width = 0, resized_height = 0;
        double decode_ms = 0, preprocess_ms = 0, bind_ms = 0, prefault_ms = 0, attach_ms = 0, encode_ms = 0;
        uint64_t weight_bytes = 0, resident_bytes = 0, workspace_bytes = 0;
        std::vector<float> emb;            // chat --image: [tokens, dim], kept for re-prefills
    } vis;
    // eval: the run's inputs + metrics so far (src/app/eval.cpp), merged into the exit summary
    diag::Json eval_out;

    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine();

    void phase(const char* p);
    uint64_t kv_bytes() const;
    uint64_t gdp_bytes() const { return m && m->schedule().n_gdp > 0 ? m->gdp_state().reserved_bytes() : 0; }
    bool has_arena() const { return m && !m->schedule().moe_tensor_ids.empty(); }
    ArenaStats arena_stats() const { return has_arena() ? m->arena().stats() : ArenaStats{}; }
    uint64_t arena_used() const { return has_arena() ? uint64_t(m->arena().used_slots()) * m->arena().slot_bytes() : 0; }
    // Drop the active slot's prefix cache (KV, GDP, cached ids + overrides, rollback snapshot).
    void reset_cache();
};

// GPU memory picture of a loaded engine (perf-arena-automax guards / init / summary / status).
struct GpuMemory {
    uint64_t gpu_dense = 0;          // NemoModel::gpu_dense_bytes()
    uint64_t arena = 0;              // arena capacity
    uint64_t caches = 0;             // KV + indexer + GDP + MTP caches reserved
    uint64_t gpu_bound = 0;          // gpu_dense + arena + caches
    uint64_t staging = 0;            // planned worst-case prefill staging (prefill_staging_bytes; Metal)
    uint64_t staging_now = 0, staging_peak = 0;   // backend staging held now / peak
    // measured private reusable scratch (GDP planes, expert hidden, DSA scores + top-k, MQA / MMA
    // partials) and the most bytes one forward staged (Backend::scratch_stats; Metal)
    uint64_t scratch_private = 0, stage_demand_peak = 0;
    uint64_t max_buffer = 0, recommended_working_set = 0;   // Backend::mem_limits()
    int64_t wired_limit_mb = -1;     // sysctl iogpu.wired_limit_mb
    uint64_t unbound_regions = 0, unbound_largest = 0;
};
GpuMemory gpu_memory(const Engine& E);
diag::Json gpu_memory_json(const GpuMemory& g);
std::string arena_json(const ArenaStats& a);
std::string mtp_json(const Engine& E);
diag::Json vision_json(const Engine& E);
diag::Json summary_json(Engine& E);
void sample_mem(Engine& E);
void emit_model_phases(Engine& E);

// Loads weights + model + tokenizer (+ template) per E.o. Throws on failure.
void load(Engine& E);
// =====================================================================================
// prefix-state persistence (serve; core/prefix_state.hpp, REPORT-perf-prefix-persist.md)
// =====================================================================================
// One KV slot's prefix cache outside the model (what Generator::start reuses).
struct PrefixSlot {
    std::vector<int32_t> cached;     // ids the slot holds (== model pos)
    Engine::Snapshot snap;           // path-B rollback point (valid: GDP snapshot slot + logits)
    std::string aux;                 // opaque caller blob (serve: the slot's splice record)
    uint64_t created_unix_us = 0;    // load: when the file was written
};
struct PrefixPersistResult {
    bool ok = false;
    bool missing = false;            // load: no file (silent cold start)
    std::string path, error;
    uint64_t bytes = 0;              // file bytes
    int64_t tokens = 0, snap_tokens = 0, mtp_rows = 0;
    double ms = 0, hash_ms = 0;      // whole call / part spent hashing
};
std::string default_prefix_state_path();                 // ~/.cache/nemo-engine/prefix-state.bin
std::string prefix_state_path(const Opts& o, int slot);  // <prefix_persist_file or default>.slot<k>
// The descriptor a file must match: NemoModel::prefix_state_config() + params.json FNV + build
// id + decoding mode.
std::string prefix_state_config(const Engine& E);
// Writes slot `slot` (s.cached.size() must equal the model position; spec off; no embedding
// overrides -- the caller checks those) atomically to `path`. A snapshot that is not a prefix of
// s.cached is dropped (path b then unavailable). Never throws.
PrefixPersistResult save_prefix_state(Engine& E, int slot, const PrefixSlot& s, const std::string& path);
// Validates `path` against the loaded model (descriptor, manifest hash, layout) and restores it
// into model slot `slot`; *out gets ids / snapshot / aux. Any failure after the model was touched
// resets the slot (cold). Never throws.
PrefixPersistResult load_prefix_state(Engine& E, int slot, const std::string& path, PrefixSlot* out);
// The two phases of load_prefix_state (prefix spill: the evicted state is written between them).
// check_prefix_state opens `path` into *rd and validates it against the loaded model for slot
// `slot` -- the file's own slot must equal it unless any_slot (a spill file restores into any KV
// slot: every slot has the same layout) -- without touching the model. import_prefix_state then
// streams the validated state into model slot `slot`; any failure resets the slot (cold). Both
// fill *r (ok, missing, error, bytes, tokens, ...; ms accumulates) and never throw.
bool check_prefix_state(Engine& E, int slot, bool any_slot, const std::string& path, PrefixStateReader* rd,
                        PrefixPersistResult* r);
bool import_prefix_state(Engine& E, int slot, PrefixStateReader* rd, PrefixSlot* out, PrefixPersistResult* r);
// Prefix spill bank (serve, model.advanced.prefix_spill): ~/.cache/nemo-engine/prefix-spill.bin,
// entry k at <prefix_spill_file or default>.<k>.
std::string default_prefix_spill_path();
std::string prefix_spill_path(const Opts& o, int entry);

// Serve: save the warm-start snapshot (when enabled; trigger "unload"), destroy the model and
// the weight store. The tokenizer and template stay. Returns false if the snapshot save failed.
bool unload(Engine& E, bool save_snapshot);
// Saves the warm-start snapshot and logs "arena_warm_save" with `trigger`. Returns ok.
bool save_snapshot(Engine& E, const char* trigger);

// =====================================================================================
// images (nemo vision / chat --image; REPORT-vision.md)
// =====================================================================================
// The chat template's image grid parameters for the checkpoint's vision encoder.
chat::ImageConfig image_config_of(const VisionParams& vp);
// Decode E.o.image, size it with the chat template's grid rule and preprocess it into patches
// [rows*cols, patch_dim]; fills E.vis's image / grid fields.
std::vector<float> prepare_image(Engine& E, const VisionParams& vp);
// The "vision" info event (vision_json + backend).
void emit_vision_event(Engine& E);
// chat --image: encode E.o.image once with the loaded model's tower (lazy bind), then release
// the tower; the [tokens, dim] rows stay in E.vis.emb for every later prefill.
void encode_chat_image(Engine& E);
// Per-prompt embedding overrides: E.vis.emb rows at the [IMG] positions of the (one) image
// placement of `enc`, null elsewhere (one entry per id).
std::vector<const float*> image_rows(const Engine& E, const chat::Encoded& enc, const std::vector<int32_t>& ids);

// =====================================================================================
// generation (shared by chat, bench and serve)
// =====================================================================================
class PhasedSession;

// Prefix checkpoints (perf-prefix-ckpt): besides the message-boundary hints, every prefill (plain
// or --spec auto) with checkpoints on saves one more at the last forward boundary <= prompt end - this many
// tokens (no extra forward). A successor that diverges in the last few tokens of the prompt (the
// live log's "common = previous prompt - 2" template-tail case) then re-prefills <= chunk + 8.
inline constexpr int64_t kPrefixCkptTailMin = 8;

class Generator {
public:
    explicit Generator(Engine& e);
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // Serve: per-request sampling (a fresh Sampler; spec sessions derive their seeds from it).
    void set_sampling(const SamplerParams& sp, uint64_t seed);
    // Serve (perf-prefix-ckpt): absolute positions of the next prompt worth a prefix checkpoint
    // (message boundaries: server/session.cpp checkpoint_hints). Read by the next start() only
    // when the model has prefix checkpoints and E.prefix_rollback (plain decoding, or --spec auto
    // with the prefix bank: perf2-ckpt-auto); a checkpoint near the prompt end
    // (kPrefixCkptTailMin) is added on its own.
    void set_checkpoint_hints(std::vector<int64_t> h) { ckpt_hints_ = std::move(h); }

    // Prefill `prompt` (reusing the cached prefix when it is an exact prefix; plain decoding
    // and --spec auto -- mtp / lookup always start cold) and sample the first token. Returns
    // it. emb: empty, or one embedding override per prompt token (non-null at the [IMG]
    // positions; NemoModel::prefill) -- plain decoding only. Reuse compares ids and override
    // pointers; the forwarded tail gets emb[reuse..].
    int32_t start(const std::vector<int32_t>& prompt, const std::vector<const float*>& emb = {});
    // One decode step: forwards the pending token(s) and returns the newly emitted ones
    // (1 without MTP, 1..depth+1 with).
    std::vector<int32_t> step();

    // The last start(): prompt tokens served from the cache and how
    // ('a' strict extension, 'b' rollback to the snapshot, 'k' rollback to a prefix checkpoint,
    // 'c' reset / cold -- plain and auto; 's' mtp / lookup session, always cold).
    size_t last_reuse() const { return last_reuse_; }
    char last_path() const { return last_path_; }
    double last_prefill_us() const { return last_prefill_us_; }
    // Also set when start() was interrupted (diag::Interrupted: a cancel / signal at a forward
    // boundary): last_interrupted() then is true, last_prefill_us() is the prefill wall time
    // spent until the interrupt and last_forwarded() the prompt tokens forwarded by then
    // (KV position - reuse). last_common(): common prefix of the cached ids and the prompt
    // before the reuse decision (path c / s: what a prefix cache could have reused).
    bool last_interrupted() const { return last_interrupted_; }
    int64_t last_forwarded() const { return last_forwarded_; }
    size_t last_common() const { return last_common_; }

private:
    void accumulate_mtp(const MtpStats& now, const MtpStats& last);
    int32_t start_auto(const std::vector<int32_t>& prompt, size_t& reuse, const std::vector<int64_t>& hints);
    // Hands the current AutoSession's deferred MTP rows to E.cached_mtp (host only, no GPU
    // work: safe in the destructor) and drops the session. Rows are kept only while
    // E.cached_mtp.valid (the cache they extend is still the slot's).
    void park_auto() noexcept;

    Engine& E_;
    SamplerParams sp_;
    uint64_t seed_;
    Sampler sampler_;
    std::unique_ptr<MtpSession> sess_;
    std::unique_ptr<LookupSession> lsess_;
    std::unique_ptr<AutoSession> asess_;
    std::unique_ptr<PhasedSession> phased_;
    std::unique_ptr<MtpDecoder> dec_;
    double auto_phase_last_[3] = {};
    std::vector<int32_t> seq_;
    std::vector<int64_t> ckpt_hints_;
    int32_t next_ = 0;
    size_t last_reuse_ = 0;
    char last_path_ = 'c';
    double last_prefill_us_ = 0;
    bool last_interrupted_ = false;
    int64_t last_forwarded_ = 0;
    size_t last_common_ = 0;
};

// Bytes to show for one generated token (control specials hidden, [THINK] etc. shown).
std::string token_text(const Engine& E, int32_t id);
void print_stats(Engine& E, std::FILE* f);
void write_summary(Engine& E);

// The exit tail of every command after its run: first_fwd/phase marks, warm-start save on a
// clean ("ok") run, the residency event, the frozen summary, the explicit teardown and the
// closing summary line (stdout + log + --summary-file). Returns E.exit_code.
int finish(Engine& E);

}  // namespace app
}  // namespace nemo
