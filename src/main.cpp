// nemo -- the runnable engine CLI.
//
//   nemo chat  --weights-dir DIR [--backend cpu|metal] [--log-file F] [--chunk N] ...
//   nemo bench --weights-dir DIR --tokens N --prompt T [--backend cpu|metal] ...
//   nemo vision --weights-dir DIR --image PATH --out FILE [--json] [--backend cpu|metal]
//   nemo help
//
// chat   REPL over the orchestrator loop: each stdin line is a user message; the whole
//        conversation is rendered with the Mistral v5 chat template (n4-v6 tokenizer,
//        <weights-dir>/tekken.json), prefilled (reusing the cached prefix when possible),
//        decoded (MTP self-speculation when the model has an MTP head), and the generated
//        text is streamed to stdout. Commands: /stats, /reset, /quit (EOF = /quit).
//        --image PATH: the image is attached to the first user message (a trailing image
//        chunk; the template puts it first) and the vision encoder's embeddings replace
//        the [IMG] token embeddings in every prefill of that conversation (REPORT-vision.md).
// bench  a synthetic prompt of T tokens (deterministic ids, no specials), then N
//        generated tokens; prints throughput. The stutter-diagnosis run.
// vision the vision encoder alone (no text model, arena or KV): decode + preprocess the
//        image, encode it, write the [IMG] embeddings as raw little-endian f32
//        [tokens, dim] to --out. The closing summary line carries width_tokens,
//        height_tokens, tokens, dim, resized_width, resized_height (--json: it is the only
//        stdout line). The parent's real-weight parity check against a reference.
//
// Exit protocol (machine readable, ALSO on error paths): the LAST line of stdout is one
// JSON object {"status": ok|error|usage_error|interrupted, "cmd": .., "exit_code": .., ...};
// the same object is the "summary" event closing the JSONL log, and is written to
// --summary-file when given. A fatal signal writes {"status":"crash","signal":N} instead.
// Exit codes: 0 ok, 1 runtime error, 2 usage error, 130 interrupted, 128+N crash.
//
// Logging: src/diag/log.hpp is the schema (REPORT-diag.md section 1).
// Memory: nothing is read eagerly -- WeightStore mmaps, the arena streams experts.
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/chat_template.hpp"
#include "core/image_io.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"
#include "core/weights.hpp"
#include "diag/log.hpp"
#include "diag/tracer.hpp"
#include "tokenizer/nemo_tokenizer.hpp"

using namespace nemo;
using diag::Json;
using diag::Level;

namespace {

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t0) { return std::chrono::duration<double, std::micro>(Clock::now() - t0).count(); }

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
    int64_t ctx = 8192;
    int64_t arena_mb = 24576;             // 24 GB: measured 21.3 -> 23.3 tok/s decode vs 16 GB; RSS ~24 GB.
                                          // 26/28/32 GB COLLAPSE to ~0.3 tok/s on the 64 GB Mac (memory
                                          // pressure on the GPU-bound set; REPORT-arena.md) -- do not raise.
    int io_threads = 4;
    bool prefetch = true;
    int prefetch_depth = 1;
    int prefetch_width = 0;               // 0 = top_k per token (the true union scale). Width 16 caused
                                          // prefetch churn/mispredict evictions: plain en 55.6 -> 65.9 tok/s
                                          // with --demote-unused-prefetch (REPORT-spec-polish.md; round 6)
    bool demand_request = true;
    bool demote_unused = true;            // demote mispredicted prefetches to LRU (same report)
    bool io_nocache = false;
    // warm-start arena (CLI default ON; EngineConfig default off so tests are unchanged)
    bool arena_warm = true;
    std::string arena_warm_file;          // empty = ~/.cache/nemo-engine/arena-warmstart.bin
    bool arena_warm_save = true;
    double arena_warm_interval = 0.0;     // chat: per-turn save interval seconds (default 60)
    bool arena_warm_interval_set = false;
    bool arena_warm_prefetched = true;
    bool expert_waves = true, grouped_experts = true, tile_dense = true;   // prefill expert-union batching (ablation switches)
    std::string sw_dense = "multi";       // metal: shuffle-wide dense kernels (bitwise the per-token kernel; REPORT-spec-decode.md)
                                          // multi = forwards of 2..8 tokens (speculative verify) | all = also n = 1 decode | off
    int mma_dense = 16;                   // metal: tensor-unit int8/fp8 projections for forwards of >= N tokens (0 = off)
    bool mma_xs = false;                  // metal: tensor-unit int8/fp8 projections carry x as fp16 hi + lo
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
    // chat
    int max_tokens = 512;
    std::string system, reasoning_effort = "high";
    bool echo = false;
    // vision (and chat --image)
    std::string image;                    // image file (ImageIO: PNG, JPEG, ...)
    std::string out;                      // vision: raw f32 LE [tokens, dim] embeddings
    bool json = false;                    // vision: stdout is the summary JSON line only
};

const char* kUsage =
    "usage: nemo chat  --weights-dir DIR [options]\n"
    "       nemo bench --weights-dir DIR [--tokens N] [--prompt T] [options]\n"
    "       nemo vision --weights-dir DIR --image PATH --out FILE [--json] [--backend cpu|metal]\n"
    "       nemo help\n"
    "common options:\n"
    "  --backend cpu|metal        compute backend (default cpu)\n"
    "  --log-file F               JSONL event log (schema nemo-diag-v1)\n"
    "  --log-level L              error|warn|info|debug|trace (default info; layer/kernel events need debug)\n"
    "  --kernel-events auto|on|off  per-backend-op events (auto: on for metal)\n"
    "  --summary-file F           also write the exit summary JSON here\n"
    "  --chunk N                  prefill chunk tokens (default 64)\n"
    "  --ctx N                    KV capacity per sequence, tokens (default 8192)\n"
    "  --arena-mb N               expert arena budget, MiB (default 24576)\n"
    "  --io-threads N             expert read threads, 0 = synchronous (default 4)\n"
    "  --no-prefetch              disable next-layer expert prefetch\n"
    "  --prefetch-depth 1|2       MoE layers of router lookahead (default 1)\n"
    "  --prefetch-width K         experts predicted per token per lookahead layer (default 16; 0 = top_k)\n"
    "  --no-demand-request        fetch a layer's missing experts one blocking read at a time\n"
    "  --demote-unused-prefetch   evict mispredicted prefetches first (default off: plain LRU)\n"
    "  --io-nocache               F_NOCACHE on expert reads (bypass the page cache; default off)\n"
    "  --arena-warm on|off        persist/restore the expert-arena slot map across runs (default on;\n"
    "                             off = cold every run)\n"
    "  --arena-warm-file PATH     snapshot path (default ~/.cache/nemo-engine/arena-warmstart.bin;\n"
    "                             the manifest hash makes a shared path safe)\n"
    "  --arena-warm-save on|off   save the snapshot on clean exit (default on; never on error/interrupt)\n"
    "  --arena-warm-interval S    chat: save at most once per S seconds between turns (default 60; 0 = exit only)\n"
    "  --arena-warm-prefetched on|off  restore prefetched-only entries (default on)\n"
    "  --dense-warm-threads N     prefault dense.bin on N threads during load, joined by the first forward\n"
    "                             (default 8, 0 = off; else the first forward pays the page-in)\n"
    "  --resident-at-load on|off  metal: make weights/arena/caches GPU-resident during load (default on;\n"
    "                             off: the first forward pays it inside a MoE router wait)\n"
    "  --expert-waves on|off      metal: fetch a chunk's expert union as arena-bounded IO waves (default on)\n"
    "  --grouped-experts on|off   metal: one weight read per expert for all its tokens (default on)\n"
    "  --tiled-dense on|off       metal: dense projections read each weight once per 8 tokens (default on)\n"
    "  --sw-dense off|multi|all   metal: shuffle-wide bf16/fp8 projections, bitwise the per-token kernel, ~flat cost\n"
    "                             for 1..4 tokens; multi = 2..8-token forwards (verify; default), all = also decode\n"
    "  --mma-dense N|off          metal: int8/fp8/router projections of forwards of >= N tokens (prefill chunks)\n"
    "                             on the GPU tensor units, 64-token tiles, fp16 inputs / f32 accumulate (default 16)\n"
    "  --mma-xs on|off            with --mma-dense: int8/fp8 inputs as fp16 hi + lo (~f32 inputs, 2x tensor\n"
    "                             work; the router always is) (default off)\n"
    "  --lm-head int8|bf16        lm-head readout weights (default int8: per-128-column scales, quantized\n"
    "                             at load, ~half the readout time, logits ~1e-2 rel-L2 off; bf16 = exact)\n"
    "  --lm-head-check            with --lm-head int8: also run the bf16 head each step; report logit\n"
    "                             rel-L2, argmax agreement and sampling TV distance (diagnostic, slower)\n"
    "  --dense int8|bf16          dense projection weights (default int8: every BF16 projection class not in\n"
    "                             --dense-skip quantized at load to int8 + per-128-column scales; bf16 = as\n"
    "                             stored; the load-time FP8 projections stay FP8 either way)\n"
    "  --dense-skip LIST          comma list of classes kept exact under --dense int8: gdp_qkv gdp_gate\n"
    "                             gdp_out idx_k router latent, or none (default router)\n"
    "  --dense-wide on|off        metal: vectorized loads for the BF16 / FP8 dense projections (default on)\n"
    "  --dense-check              with --dense int8: also run each quantized projection's BF16 original on\n"
    "                             the same input; report per-class output rel-L2 (diagnostic, slow)\n"
    "  --mtp auto|on|off          MTP self-speculative decode (default off; on natural text ~56% depth-1\n"
    "                             acceptance, still slower than off on this engine -- REPORT-mtp.md)\n"
    "  --mtp-depth N              drafts per MTP step, 1..3 (default 1; deeper loses on prose/code)\n"
    "  --spec off|mtp|lookup|auto speculative decode (default off; --mtp on|auto == --spec mtp). lookup: drafts\n"
    "                             copied from the context (prompt-lookup n-grams, no draft model); auto: per-step\n"
    "                             adaptive selection lookup / MTP depth 1 / plain with rolling economics gating\n"
    "  --spec-depth N             max drafts per step (mtp 1..3, default --mtp-depth; lookup 1..8, default 3;\n"
    "                             auto: max lookup depth 1..8, default 6; MTP depth 1, adaptive depth 2 (q_top gates)\n"
    "  --lookup-ngram N           lookup: longest suffix n-gram matched (default 3); --lookup-min-ngram (default 2)\n"
    "  --temp T --top-p P --min-p M --seed S   sampling (defaults 1.0 / 1.0 / 0.005 / 1234)\n"
    "  --kernels-dir DIR          source root holding kernels/*/*.metal (metal)\n"
    "  --tekken PATH              tokenizer (default <weights-dir>/tekken.json)\n"
    "  --stall-factor X           warn when a step is X times slower than the running median (default 3)\n"
    "bench:  --tokens N (generated, default 128)  --prompt T (prompt tokens, default 512)\n"
    "        --mtp-probe (before the run: teacher-forced MTP draft agreement over the prompt,\n"
    "        fixed vs pre-fix shortcut input; diagnostic)\n"
    "        --prompt-file F (BOS + tokenized text of F, cut to --prompt tokens, instead of synthetic ids)\n"
    "        --logits-dump F (write every readout's logits + the token taken next; mtp off)\n"
    "        --logits-ref F (teacher-force the tokens of a --logits-dump file and compare the logits:\n"
    "        rel-L2, argmax agreement, sampling TV; mtp off)\n"
    "chat:   --max-tokens N (per turn, default 512)  --system TEXT  --reasoning-effort low|high|max  --echo\n"
    "        --prompt-file F (the whole file, multi-line, is the first user message; then stdin)\n"
    "        --image PATH (attach the image to the first user message; vision encoder embeddings at\n"
    "        its [IMG] tokens; needs --spec off; /reset drops it)\n"
    "chat commands: /stats  /reset  /quit\n"
    "vision: --image PATH (PNG, JPEG, ... via ImageIO)  --out FILE (raw little-endian f32 [tokens, dim])\n"
    "        --json (stdout is only the closing summary line: width_tokens height_tokens tokens dim\n"
    "        resized_width resized_height + timings)\n";

struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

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

// Fills o as far as it gets before throwing, so an error can still use --log-file etc.
void parse_args(int argc, char** argv, Opts& o) {
    if (argc < 2) throw UsageError("missing command");
    o.cmd = argv[1];
    if (o.cmd == "help" || o.cmd == "--help" || o.cmd == "-h") return;
    if (o.cmd != "chat" && o.cmd != "bench" && o.cmd != "vision") throw UsageError("unknown command '" + o.cmd + "'");
    std::vector<std::string> deferred;   // errors after the scan, so log flags are honoured
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--weights-dir") o.weights_dir = val();
            else if (a == "--backend") o.backend = val();
            else if (a == "--log-file") o.log_file = val();
            else if (a == "--log-level") o.log_level = val();
            else if (a == "--kernel-events") o.kernel_events = val();
            else if (a == "--summary-file") o.summary_file = val();
            else if (a == "--chunk") o.chunk = int(to_i64(a, val()));
            else if (a == "--ctx") o.ctx = to_i64(a, val());
            else if (a == "--arena-mb") o.arena_mb = to_i64(a, val());
            else if (a == "--io-threads") o.io_threads = int(to_i64(a, val()));
            else if (a == "--no-prefetch") o.prefetch = false;
            else if (a == "--prefetch-depth") o.prefetch_depth = int(to_i64(a, val()));
            else if (a == "--prefetch-width") o.prefetch_width = int(to_i64(a, val()));
            else if (a == "--no-demand-request") o.demand_request = false;
            else if (a == "--demote-unused-prefetch") o.demote_unused = true;
            else if (a == "--io-nocache") o.io_nocache = true;
            else if (a == "--arena-warm") o.arena_warm = on_off(a, val());
            else if (a == "--no-arena-warm") o.arena_warm = false;
            else if (a == "--arena-warm-file") o.arena_warm_file = val();
            else if (a == "--arena-warm-save") o.arena_warm_save = on_off(a, val());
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
            else if (a == "--mma-xs") o.mma_xs = on_off(a, val());
            else if (a == "--lm-head") o.lm_head = val();
            else if (a == "--lm-head-check") o.lm_head_check = true;
            else if (a == "--dense") o.dense = val();
            else if (a == "--dense-skip") o.dense_skip = val();
            else if (a == "--dense-wide") o.dense_wide = on_off(a, val());
            else if (a == "--dense-check") o.dense_check = true;
            else if (a == "--logits-dump") o.logits_dump = val();
            else if (a == "--logits-ref") o.logits_ref = val();
            else if (a == "--mtp") o.mtp = val();
            else if (a == "--mtp-probe") o.mtp_probe = true;
            else if (a == "--prompt-file") o.prompt_file = val();
            else if (a == "--mtp-depth") o.mtp_depth = int(to_i64(a, val()));
            else if (a == "--spec") o.spec = val();
            else if (a == "--spec-depth") o.spec_depth = int(to_i64(a, val()));
            else if (a == "--lookup-ngram") o.lookup_ngram = int(to_i64(a, val()));
            else if (a == "--lookup-min-ngram") o.lookup_min_ngram = int(to_i64(a, val()));
            else if (a == "--mtp2-thresh") o.mtp2_thresh = float(to_f64(a, val()));
            else if (a == "--mtp2-q2-thresh") o.mtp2_q2_thresh = float(to_f64(a, val()));
            else if (a == "--temp") o.temp = float(to_f64(a, val()));
            else if (a == "--top-p") o.top_p = float(to_f64(a, val()));
            else if (a == "--min-p") o.min_p = float(to_f64(a, val()));
            else if (a == "--seed") o.seed = uint64_t(to_i64(a, val()));
            else if (a == "--kernels-dir") o.kernels_dir = val();
            else if (a == "--tekken") o.tekken = val();
            else if (a == "--stall-factor") o.stall_factor = to_f64(a, val());
            else if (a == "--tokens") o.tokens = int(to_i64(a, val()));
            else if (a == "--prompt") o.prompt = int(to_i64(a, val()));
            else if (a == "--max-tokens") o.max_tokens = int(to_i64(a, val()));
            else if (a == "--system") o.system = val();
            else if (a == "--reasoning-effort") o.reasoning_effort = val();
            else if (a == "--echo") o.echo = true;
            else if (a == "--image") o.image = val();
            else if (a == "--out") o.out = val();
            else if (a == "--json") o.json = true;
            else deferred.push_back("unknown option '" + a + "'");
        } catch (const UsageError& e) {
            deferred.push_back(e.what());
        }
    }
    Level lv;
    if (!diag::parse_level(o.log_level, &lv)) {
        deferred.push_back("bad --log-level '" + o.log_level + "'");
        o.log_level = "info";
    }
    if (!deferred.empty()) throw UsageError(deferred.front());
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
    if (o.lm_head != "bf16" && o.lm_head != "int8") throw UsageError("--lm-head must be bf16 or int8");
    if (o.sw_dense != "off" && o.sw_dense != "multi" && o.sw_dense != "all") throw UsageError("--sw-dense must be off, multi or all");
    if (o.mma_dense < 0) throw UsageError("--mma-dense must be off or a token count >= 1");
    if (o.lm_head_check && o.lm_head != "int8") throw UsageError("--lm-head-check needs --lm-head int8");
    if (o.dense != "bf16" && o.dense != "int8") throw UsageError("--dense must be bf16 or int8");
    if (o.dense_check && o.dense != "int8") throw UsageError("--dense-check needs --dense int8");
    if ((!o.logits_dump.empty() || !o.logits_ref.empty()) && (o.cmd != "bench" || o.mtp == "on"))
        throw UsageError("--logits-dump / --logits-ref are bench options and need --mtp off");
    if (o.chunk <= 0 || o.ctx <= 0 || o.arena_mb <= 0 || o.io_threads < 0 || o.warm_threads < 0) throw UsageError("sizes must be positive");
    if (o.arena_warm_interval < 0) throw UsageError("--arena-warm-interval must be >= 0");
    if (o.cmd == "chat" && !o.arena_warm_interval_set) o.arena_warm_interval = 60.0;
    if (o.prefetch_depth < 1 || o.prefetch_depth > 2) throw UsageError("--prefetch-depth must be 1 or 2");
    if (o.prefetch_width < 0) throw UsageError("--prefetch-width must be >= 0");
    if (o.cmd == "bench" && (o.tokens <= 0 || o.prompt <= 0)) throw UsageError("--tokens and --prompt must be > 0");
    if (o.cmd == "chat" && o.max_tokens <= 0) throw UsageError("--max-tokens must be > 0");
    if (o.cmd == "vision" && (o.image.empty() || o.out.empty())) throw UsageError("vision needs --image and --out");
    if (o.cmd == "bench" && !o.image.empty()) throw UsageError("--image is a chat / vision option");
    if (o.cmd != "vision" && (!o.out.empty() || o.json)) throw UsageError("--out / --json are vision options");
    // The speculative sessions prefill token ids only (no embedding overrides): an image
    // conversation decodes plainly.
    if (o.cmd == "chat" && !o.image.empty() && ((!o.spec.empty() && o.spec != "off") || o.mtp != "off"))
        throw UsageError("chat --image needs --spec off (speculative decoding does not carry image embeddings)");
}

// =====================================================================================
// signals
// =====================================================================================
std::atomic<int> g_stop{0};          // SIGINT / SIGTERM: finish the current step, then stop
int g_log_fd = -1;
const char* volatile g_phase = "startup";
const char* g_cmd = "?";
std::chrono::steady_clock::time_point g_t0;

// Async-signal-safe: one complete JSON line appended to the log fd with write(2).
void write_signal_record(const char* what, int sig) {
    char buf[384];
    const long long t = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - g_t0).count();
    const int n = std::snprintf(buf, sizeof buf,
                                "{\"t\":%lld,\"ev\":\"error\",\"lvl\":\"error\",\"msg\":\"%s %d\",\"ctx\":{\"phase\":\"%s\",\"signal\":%d}}\n",
                                t, what, sig, g_phase, sig);
    if (g_log_fd >= 0 && n > 0) (void)!write(g_log_fd, buf, size_t(n));
}

void on_stop(int sig) {
    if (g_stop.fetch_add(1) > 0) {   // second signal: record it, then die now
        write_signal_record("second stop signal, exiting without summary: signal", sig);
        std::signal(sig, SIG_DFL);
        std::raise(sig);
    }
}

// Crash record: one error line appended to the log (after its last flush -- events still
// pending in memory, at most the current step, are lost) + the crash summary on stdout.
// write(2) from a fixed buffer only: no stdio flush (its locks may be held by the crashed
// thread). alarm(2) is a watchdog in case anything here still blocks. Runs on an alternate
// stack, so a stack overflow is recorded too.
void on_crash(int sig) {
    alarm(2);
    write_signal_record("fatal signal", sig);
    char buf[384];
    const int n = std::snprintf(buf, sizeof buf, "{\"status\":\"crash\",\"cmd\":\"%s\",\"signal\":%d,\"phase\":\"%s\",\"exit_code\":%d}\n",
                      g_cmd, sig, g_phase, 128 + sig);
    if (n > 0) (void)!write(1, buf, size_t(n));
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

// The chat template's image grid parameters for the checkpoint's vision encoder.
chat::ImageConfig image_config_of(const VisionParams& vp) {
    chat::ImageConfig c;
    c.patch_size = vp.patch;
    c.max_image_size = vp.max_image_size;
    c.spatial_merge_size = vp.merge_tokens() > 1 ? vp.merge : 1;
    return c;
}

// =====================================================================================
// run state
// =====================================================================================
struct Stats {
    int64_t prompt_tokens = 0;     // tokens in the (last) prompt
    int64_t prefilled = 0;         // tokens actually forwarded by prefill (prefix reuse skips some)
    int64_t reused = 0;            // prompt tokens served from the cached prefix
    int64_t generated = 0;
    int64_t steps = 0;
    int64_t turns = 0;
    double prefill_us = 0, decode_us = 0, ttft_us = -1;
    std::vector<double> step_us_per_tok;
    std::vector<double> step_us;   // raw step wall time (stall detection / ranking: MTP-neutral)
    uint64_t peak_kv = 0, peak_rss = 0, peak_fp = 0, peak_arena_used = 0;
    int64_t slow_steps = 0;
    // --lm-head-check: int8 head vs the bf16 head, per single-token readout
    struct LmCheck {
        int64_t n = 0, argmax_agree = 0;
        double sum_l2 = 0, max_l2 = 0, max_abs = 0, sum_tv = 0, max_tv = 0, min_flip_margin = 1e30;
        std::vector<double> l2s;   // per readout (median)
        double median_l2() const {
            if (l2s.empty()) return 0.0;
            std::vector<double> v(l2s);
            std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(v.size() / 2), v.end());
            return v[v.size() / 2];
        }
    } lmc;
    LmCheck lrc;                   // --logits-ref: this run vs the reference file, per readout
};

struct Engine {
    Opts o;
    diag::EventLog log;
    std::unique_ptr<diag::Tracer> tr;
    std::unique_ptr<WeightStore> ws;
    std::unique_ptr<NemoModel> m;
    std::unique_ptr<NemoTokenizer> tok;
    std::unique_ptr<chat::ChatTemplate> tmpl;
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
    std::vector<int32_t> cached;   // tokens forwarded into slot 0 (chat prefix reuse)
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
    // vision / chat --image: the encoded image (summary + the "vision" event)
    struct Vis {
        bool done = false;
        int image_width = 0, image_height = 0;
        int width_tokens = 0, height_tokens = 0, tokens = 0, dim = 0, resized_width = 0, resized_height = 0;
        double decode_ms = 0, preprocess_ms = 0, bind_ms = 0, prefault_ms = 0, attach_ms = 0, encode_ms = 0;
        uint64_t weight_bytes = 0, resident_bytes = 0, workspace_bytes = 0;
        std::vector<float> emb;            // chat --image: [tokens, dim], kept for re-prefills
    } vis;
    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine() {
        if (ldump) std::fclose(ldump);
        if (lref) std::fclose(lref);
    }

    void phase(const char* p) {
        g_phase = p;
        if (tr) tr->set_phase(p);
    }
    uint64_t kv_bytes() const {
        if (!m) return 0;
        uint64_t b = 0;
        const KVCache& kv = m->kv();
        for (int l = 0; l < kv.n_layers(); ++l) b += uint64_t(kv.length(l, 0)) * kv.row_bytes() * 2;
        if (m->schedule().n_indexer > 0) {
            const IndexerCache& ic = m->indexer();
            for (int l = 0; l < ic.n_layers(); ++l) b += uint64_t(ic.length(l, 0)) * (ic.key_row_bytes() + 4);
        }
        if (m->has_mtp()) {
            const ref::DsaDims& d = m->params().mtp_dsa;
            b += uint64_t(m->mtp_len(0)) * uint64_t(2 * d.kv_plane_row_bytes() + d.DI + 4);
        }
        return b;
    }
    uint64_t gdp_bytes() const { return m && m->schedule().n_gdp > 0 ? m->gdp_state().reserved_bytes() : 0; }
    bool has_arena() const { return m && !m->schedule().moe_tensor_ids.empty(); }
    ArenaStats arena_stats() const { return has_arena() ? m->arena().stats() : ArenaStats{}; }
    uint64_t arena_used() const { return has_arena() ? uint64_t(m->arena().used_slots()) * m->arena().slot_bytes() : 0; }
};

std::string arena_json(const ArenaStats& a) {
    Json j;
    const uint64_t acc = a.hits + a.misses;
    j.u64("hits", a.hits).u64("misses", a.misses).num("hit_rate", acc ? double(a.hits) / double(acc) : 0.0)
        .u64("prefetch_issued", a.prefetch_issued).u64("prefetch_hits", a.prefetch_hits)
        .u64("prefetch_resident", a.prefetch_resident).u64("prefetch_skipped", a.prefetch_skipped)
        .u64("evictions", a.evictions).u64("bytes_read", a.bytes_read).u64("io_errors", a.io_errors)
        .u64("exhausted", a.exhausted).u64("demand_issued", a.demand_issued).u64("promoted", a.promoted)
        .u64("prefetch_wasted", a.prefetch_wasted).u64("wait_us", a.wait_us).u64("wait_count", a.wait_count)
        .u64("wait_prefetch_us", a.wait_prefetch_us)
        .u64("warm_restored", a.warm_restored).u64("warm_bytes", a.warm_bytes)
        .u64("warm_failed", a.warm_failed).u64("warm_us", a.warm_us);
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
            .i64("lookup_depth", a.lookup_depth).u64("mtp2_steps", a.mtp2_steps);
        j.obj("auto", aj);
    }
    return j.text();
}

Json lm_check_json(const Stats::LmCheck& c);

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
    j.str("backend", E.o.backend).str("weights_dir", E.o.weights_dir).str("log_file", E.o.log_file).str("lm_head", E.o.lm_head);
    j.i64("prompt_tokens", s.prompt_tokens).i64("prefilled_tokens", s.prefilled).i64("reused_tokens", s.reused)
        .i64("generated_tokens", s.generated).i64("steps", s.steps);
    if (E.o.cmd == "chat") j.i64("turns", s.turns);
    j.num("prefill_ms", s.prefill_us / 1e3).num("prefill_tok_s", s.prefill_us > 0 ? double(s.prefilled) / (s.prefill_us / 1e6) : 0.0);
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
                .u64("reserve_bytes", abi.reserve_bytes).b("sampled", abi.sampled).b("clamped", abi.clamped);
            j.obj("arena_budget", bj);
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
    cfg.n_slots = 1;
    cfg.capacity = o.ctx;
    cfg.prefill_chunk = o.chunk;
    cfg.arena_budget = uint64_t(o.arena_mb) << 20;
    cfg.io_threads = o.io_threads;
    cfg.prefetch = o.prefetch;
    cfg.prefetch_depth = o.prefetch_depth;
    cfg.prefetch_width = o.prefetch_width;
    cfg.demand_request = o.demand_request;
    cfg.demote_unused_prefetch = o.demote_unused;
    if (o.spec == "auto") {
        // --spec auto verify chunks (n = 2..7): predict top_k per token (the actual union scale)
        // and demote mispredicted prefetches to LRU (slots stay hot across verify steps). This is
        // a pure IO-scheduling policy local to auto; plain decode keeps its defaults.
        cfg.prefetch_width = 0;
        cfg.demote_unused_prefetch = true;
    }
    cfg.io_nocache = o.io_nocache;
    cfg.arena_warmstart = o.arena_warm;
    cfg.arena_warmstart_file = o.arena_warm_file.empty() ? default_arena_warmstart_path() : o.arena_warm_file;
    cfg.warm_io_threads = 8;
    cfg.arena_warmstart_interval_s = o.arena_warm_interval;
    cfg.arena_warmstart_prefetched = o.arena_warm_prefetched;
    cfg.arena_warmstart_save = o.arena_warm_save;
    cfg.expert_waves = o.expert_waves;
    cfg.warm_threads = o.warm_threads;
    cfg.resident_at_load = o.resident_at_load;
    cfg.backend_opts.group_experts = o.grouped_experts;
    cfg.backend_opts.tile_dense = o.tile_dense;
    cfg.backend_opts.sw_dense_min = o.sw_dense == "off" ? 0 : o.sw_dense == "all" ? 1 : 2;
    cfg.backend_opts.mma_dense_min = o.mma_dense;
    cfg.backend_opts.mma_dense_xs = o.mma_xs;
    cfg.lm_head = lm_head_of(o.lm_head);
    cfg.lm_head_check = o.lm_head_check;
    cfg.dense_quant = dense_quant_of(o.dense);
    cfg.dense_quant_skip = o.dense_skip;
    cfg.dense_wide = o.dense_wide;
    cfg.dense_check = o.dense_check;
    cfg.backend = o.backend == "metal" ? BackendKind::Metal : BackendKind::Cpu;
    cfg.backend_opts.source_root = o.kernels_dir;
    const bool kev = o.kernel_events == "on" || (o.kernel_events == "auto" && o.backend == "metal");
    E.tr = std::make_unique<diag::Tracer>(E.log);
    E.tr->set_stop(stop_in_prefill);   // a long prefill is interruptible at forward boundaries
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
    if (o.cmd == "chat" || file_size(tk) > 0) {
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
            .u64("capacity_bytes", a.capacity_bytes()).u64("slots", a.slot_count())
            .u64("slot_bytes", a.slot_bytes()).u64("expert_span_bytes", E.m->expert_layout().span)
            .i64("io_threads", o.io_threads).b("prefetch", o.prefetch).i64("prefetch_depth", o.prefetch_depth).i64("prefetch_width", o.prefetch_width)
            .b("demand_request", o.demand_request).b("demote_unused_prefetch", o.demote_unused).b("reader_nocache", o.io_nocache)
            .b("expert_waves", o.expert_waves).b("grouped_experts", o.grouped_experts).b("tiled_dense", o.tile_dense)
            .str("sw_dense", o.sw_dense).i64("mma_dense", o.mma_dense).b("mma_xs", o.mma_xs)
            .b("warmstart", wi.enabled).str("warmstart_path", wi.path).b("warm_ok", wi.ok)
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
        .i64("spec_depth", E.spec_depth);
    Json pj;
    pj.i64("dim", p.dim).i64("vocab", p.vocab_size).i64("experts", p.n_experts).i64("top_k", p.top_k)
        .i64("expert_hidden", p.expert_hidden).i64("expert_latent", p.expert_latent);
    Json smp;
    smp.num("temperature", o.temp).num("top_p", o.top_p).num("min_p", o.min_p).u64("seed", o.seed);
    const diag::ProcMem pm = diag::proc_mem();
    Json j;
    j.str("cmd", o.cmd).str("backend", E.m->backend().name()).str("weights_dir", o.weights_dir).obj("mmap", mm)
        .obj("arena", ar).obj("kv", kv).u64("gdp_bytes", E.gdp_bytes()).obj("schedule", sj).obj("mtp", mt)
        .obj("params", pj).obj("sampler", smp).i64("prefill_chunk", o.chunk)
        .str("lm_head", o.lm_head).str("lm_head_dtype", E.m->lm_head_weight().dt).str("dense", o.dense)
        .str("dense_skip", o.dense_skip).b("dense_wide", o.dense_wide)
        .b("kernel_events", kev).b("tokenizer", bool(E.tok)).u64("hw_memsize", sysctl_u64("hw.memsize"))
        .u64("rss", pm.rss).u64("footprint", pm.footprint).num("init_us", init_us);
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

    // ---- budget sanity warnings (warn loudly, never refuse) ------------------------------
    const uint64_t mem = sysctl_u64("hw.memsize");
    const uint64_t want = E.ws->dense_bytes() + (E.has_arena() ? E.m->arena().capacity_bytes() : 0) + kv_res + ix_res + E.gdp_bytes();
    if (mem && double(want) > 0.85 * double(mem))
        E.log.warn("planned resident set exceeds 85% of physical memory",
                   Json().u64("planned_bytes", want).u64("hw_memsize", mem).u64("dense", E.ws->dense_bytes())
                       .u64("arena", E.has_arena() ? E.m->arena().capacity_bytes() : 0).u64("kv", kv_res + ix_res));
    // Metal binds the whole arena + dense mapping as no-copy GPU buffers. Measured on the
    // 64 GB M5 Max (REPORT-arena.md): arena 24 GiB (planned 57% of RAM) decodes at ~23-24
    // tok/s; 28 and 32 GiB (planned 64% / 70%) collapse to ~0.3 tok/s (3.4 s/step) under
    // ordinary desktop load -- the VM compresses/pages arena + dense pages and every GPU
    // submission faults them back. Warn well before that cliff.
    else if (mem && o.backend == "metal" && double(want) > 0.60 * double(mem))
        E.log.warn("planned GPU-bound set exceeds 60% of physical memory: measured decode collapse (~0.3 tok/s) "
                   "at arena 28 GiB on a 64 GB Mac; lower --arena-mb",
                   Json().u64("planned_bytes", want).u64("hw_memsize", mem).u64("dense", E.ws->dense_bytes())
                       .u64("arena", E.has_arena() ? E.m->arena().capacity_bytes() : 0));
    if (E.has_arena() && E.m->arena().slot_count() < size_t(p.top_k) * 2)
        E.log.warn("arena holds fewer than 2 layers' worth of selected experts: expect constant misses",
                   Json().u64("slots", E.m->arena().slot_count()).i64("top_k", p.top_k));
    if (E.has_arena() && abi.clamped) {
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "arena clamped from %.2f GiB to %.2f GiB (avail %.2f, planned %.2f, reserve %.2f)",
                      double(abi.requested_bytes) / double(1ull << 30), double(abi.effective_bytes) / double(1ull << 30),
                      double(abi.avail_bytes) / double(1ull << 30), double(abi.planned_bytes) / double(1ull << 30),
                      double(abi.reserve_bytes) / double(1ull << 30));
        E.log.warn(msg, Json().u64("requested_bytes", abi.requested_bytes).u64("effective_bytes", abi.effective_bytes)
                            .u64("avail_bytes", abi.avail_bytes).u64("planned_bytes", abi.planned_bytes)
                            .u64("reserve_bytes", abi.reserve_bytes));
    }
    if (wi.enabled && !wi.ok && !wi.missing)
        E.log.warn("arena warm-start snapshot rejected; cold start",
                   Json().str("path", wi.path).str("error", wi.error));
    if (o.cmd == "bench" && int64_t(o.prompt) + o.tokens + kMaxDraft + 1 > o.ctx)
        E.log.warn("--ctx is smaller than prompt + tokens: the run will hit the capacity limit",
                   Json().i64("ctx", o.ctx).i64("prompt", o.prompt).i64("tokens", o.tokens));
    sample_mem(E);
    tp("load_tail", t1);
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
void compare_logits(Engine& E, const float* lg, const float* r, const SamplerParams& sp, Stats::LmCheck& c, const char* ev,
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
void lm_head_check(Engine& E, const std::vector<float>& lg, const SamplerParams& sp) {
    const std::vector<float>* ref = E.m->lm_head_ref_logits();
    if (!ref) return;
    compare_logits(E, lg.data(), ref->data(), sp, E.st.lmc, "lm_head_check", "argmax_int8", "argmax_bf16");
}

// --logits-dump / --logits-ref, after a readout `lg` that produced token `tok`. Dump: record
// (lg, tok). Ref: compare lg with the reference record's logits and return the reference's
// token instead (teacher forcing: both runs then see the same token sequence, so the
// comparison measures this run's function, not a diverged transcript). Past the end of the
// reference file: no comparison, tok unchanged.
int32_t logits_tap(Engine& E, const std::vector<float>& lg, const SamplerParams& sp, int32_t tok) {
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

Json lm_check_json(const Stats::LmCheck& c) {
    Json j;
    j.i64("readouts", c.n).i64("argmax_agree", c.argmax_agree).num("rel_l2_mean", c.n ? c.sum_l2 / double(c.n) : 0.0)
        .num("rel_l2_median", c.median_l2()).num("rel_l2_max", c.max_l2).num("max_abs", c.max_abs).num("tv_mean", c.n ? c.sum_tv / double(c.n) : 0.0)
        .num("tv_max", c.max_tv).num("min_flip_margin", c.min_flip_margin < 1e29 ? c.min_flip_margin : -1.0);
    return j;
}

class Generator {
public:
    explicit Generator(Engine& e)
        : E_(e), sp_{e.o.temp, e.o.top_p, e.o.min_p}, sampler_(sp_, e.o.seed) {}

    // Prefill `prompt` (reusing the cached prefix when it is an exact prefix and MTP is
    // off) and sample the first token. Returns it. emb: empty, or one embedding override
    // per prompt token (non-null at the [IMG] positions; NemoModel::prefill) -- plain
    // decoding only (parse_args rejects --image with a speculative mode).
    int32_t start(const std::vector<int32_t>& prompt, const std::vector<const float*>& emb = {}) {
        Engine& E = E_;
        NemoModel& m = *E.m;
        if (!emb.empty() && (E.spec != "off" || emb.size() != prompt.size()))
            throw std::logic_error("Generator::start: embedding overrides need plain decoding and one entry per token");
        E.phase("prefill");
        E.st.prompt_tokens = int64_t(prompt.size());
        const Clock::time_point t0 = Clock::now();
        size_t reuse = 0;
        int32_t first;
        if (E.spec == "auto") {
            asess_ = std::make_unique<AutoSession>(m, 0, sp_, E.o.seed ^ 0x9E3779B97F4A7C15ull, E.o.seed + 1,
                                                   E.spec_depth, E.o.lookup_ngram, E.o.lookup_min_ngram, 64,
                                                   E.o.mtp2_thresh, E.o.mtp2_q2_thresh);
            seq_ = asess_->start(prompt, sampler_);
            first = seq_.back();
            E.mtp_last = MtpStats{};
        } else if (E.spec == "mtp") {
            sess_ = std::make_unique<MtpSession>(m, 0, sp_, E.o.seed ^ 0x9E3779B97F4A7C15ull);
            MtpSession* s = sess_.get();
            phased_ = std::make_unique<PhasedSession>(*sess_, [s] { return s->reforwards(); }, E);
            dec_ = std::make_unique<MtpDecoder>(*phased_, m.vocab(), E.o.seed + 1, E.spec_depth);
            seq_ = sess_->start(prompt, sampler_);
            first = seq_.back();
            E.mtp_last = MtpStats{};
        } else if (E.spec == "lookup") {
            lsess_ = std::make_unique<LookupSession>(m, 0, sp_, E.o.lookup_ngram, E.o.lookup_min_ngram);
            LookupSession* s = lsess_.get();
            phased_ = std::make_unique<PhasedSession>(*lsess_, [s] { return s->reforwards(); }, E);
            dec_ = std::make_unique<MtpDecoder>(*phased_, m.vocab(), E.o.seed + 1, E.spec_depth);
            seq_ = lsess_->start(prompt, sampler_);
            first = seq_.back();
            E.mtp_last = MtpStats{};
        } else {
            while (reuse < E.cached.size() && reuse < prompt.size() && E.cached[reuse] == prompt[reuse]) ++reuse;
            if (reuse < E.cached.size() || reuse == prompt.size()) {   // not a strict extension: start over
                if (!E.cached.empty())
                    E.log.emit(Level::Info, "prefix", Json().i64("cached", int64_t(E.cached.size())).i64("common", int64_t(reuse))
                                                         .str("action", "reset"));
                reuse = 0;
                m.reset(0);
                E.cached.clear();
            }
            const std::vector<int32_t> rest(prompt.begin() + std::ptrdiff_t(reuse), prompt.end());
            // Token ids alone decide the reuse: the [IMG] ids of the one image a conversation
            // carries always stand for the same embeddings (/reset drops the image).
            const std::vector<float>& lg =
                emb.empty() ? m.prefill(rest, 0)
                            : m.prefill(rest, 0, std::vector<const float*>(emb.begin() + std::ptrdiff_t(reuse), emb.end()));
            lm_head_check(E, lg, sp_);
            first = logits_tap(E, lg, sp_, sampler_.sample(lg.data(), m.vocab()));
            E.cached = prompt;
            next_ = first;
        }
        const double us = us_since(t0);
        const int64_t fwd_tok = int64_t(prompt.size() - reuse);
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

    // One decode step: forwards the pending token(s) and returns the newly emitted ones
    // (1 without MTP, 1..depth+1 with).
    std::vector<int32_t> step() {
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
        } else if (E.mtp_on) {
            const size_t before = seq_.size();
            dec_->step(seq_);
            out.assign(seq_.begin() + std::ptrdiff_t(before), seq_.end());
        } else {
            const std::vector<float>& lg = m.decode_step(0, next_);
            lm_head_check(E, lg, sp_);
            E.cached.push_back(next_);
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
        Json j;
        j.i64("step", s.steps).str("phase", "decode").i64("pos", m.pos(0)).i64("emitted", int64_t(out.size())).ints("ids", out)
            .i64("us", int64_t(us)).num("us_per_tok", per).u64("fwd0", fwd0).u64("fwd1", fwd1).obj("arena", aj)
            .u64("hits_total", a.hits).u64("misses_total", a.misses).obj("mtp", mj).u64("kv_bytes", kvb)
            .u64("gdp_bytes", E.gdp_bytes()).u64("rss", pm.rss).u64("footprint", pm.footprint);
        E.log.emit(Level::Info, "token", j);
        E.log.flush();
        return out;
    }

private:
    void accumulate_mtp(const MtpStats& now, const MtpStats& last) {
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

    Engine& E_;
    SamplerParams sp_;
    Sampler sampler_;
    std::unique_ptr<MtpSession> sess_;
    std::unique_ptr<LookupSession> lsess_;
    std::unique_ptr<AutoSession> asess_;
    std::unique_ptr<PhasedSession> phased_;
    std::unique_ptr<MtpDecoder> dec_;
    double auto_phase_last_[3] = {};
    std::vector<int32_t> seq_;
    int32_t next_ = 0;
};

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

// =====================================================================================
// commands
// =====================================================================================
void run_bench(Engine& E) {
    const Opts& o = E.o;
    const int V = E.m->vocab();
    int lo = std::min(1000, V / 2);
    if (E.tok) lo = int(std::min<uint32_t>(E.tok->num_special_tokens(), uint32_t(V - 1)));
    Rng r(o.seed ^ 0xB5ADull);
    std::vector<int32_t> prompt(size_t(o.prompt));
    for (int32_t& t : prompt) t = int32_t(lo + int(r.next() % uint64_t(V - lo)));
    if (E.tok) prompt[0] = int32_t(E.tok->bos_id());
    if (!o.prompt_file.empty()) {
        if (!E.tok) throw std::runtime_error("--prompt-file needs the tokenizer (tekken.json)");
        std::ifstream in(o.prompt_file, std::ios::binary);
        if (!in) throw std::runtime_error("--prompt-file: cannot read " + o.prompt_file);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        prompt.assign(1, int32_t(E.tok->bos_id()));
        for (const uint32_t t : E.tok->encode(text))
            if (int(prompt.size()) < o.prompt) prompt.push_back(int32_t(t));
    }
    E.log.emit(Level::Info, "bench", Json().i64("prompt_tokens", o.prompt).i64("tokens", o.tokens).i64("id_lo", lo));
    if (o.mtp_probe) {
        if (!E.m->has_mtp()) throw std::runtime_error("--mtp-probe: the model has no MTP head");
        const SamplerParams sp{o.temp, o.top_p, o.min_p};
        MtpSession ps(*E.m, 0, sp, o.seed);
        const std::pair<unsigned, const char*> variants[] = {
            {0, "fork contract (fixed)"},
            {NemoModel::kMtpDbgShortcutPostAttn, "pre-fix: shortcut post-attn"},
            {NemoModel::kMtpDbgSwapConcat, "A/B: concat [h;e]"},
            {NemoModel::kMtpDbgHiddenPreNorm, "A/B: trunk h pre-final-norm"},
            {NemoModel::kMtpDbgNoInputNorms, "A/B: no norm_e/norm_h"},
        };
        for (const auto& [bits, name] : variants) {
            E.m->set_mtp_debug(bits);
            const MtpSession::Probe pr = ps.probe(prompt);
            std::printf("[mtp-probe] %-30s target top1==next %.3f", name, pr.target_true_acc);
            for (int j = 0; j < kMtpDepth; ++j)
                std::printf(" | d%d n=%d greedy %.3f sampled %.3f true %.3f", j + 1, pr.rows[j], pr.argmax_agree[j], pr.exp_accept[j],
                            pr.true_acc[j]);
            std::printf("\n");
            std::fflush(stdout);
            E.log.emit(Level::Info, "mtp_probe", Json().u64("debug_bits", bits).num("d1_greedy", pr.argmax_agree[0])
                                                     .num("d1_sampled", pr.exp_accept[0]).num("d2_greedy", pr.argmax_agree[1])
                                                     .num("d2_sampled", pr.exp_accept[1]).num("d3_greedy", pr.argmax_agree[2])
                                                     .num("d3_sampled", pr.exp_accept[2]));
        }
        E.m->set_mtp_debug(0);
        std::fflush(stdout);
    }
    Generator g(E);
    g.start(prompt);
    E.st.turns = 1;
    E.st.generated = 1;
    while (E.st.generated < o.tokens) {
        if (g_stop.load()) { E.status = "interrupted"; break; }
        const std::vector<int32_t> out = g.step();
        E.st.generated += int64_t(out.size());
    }
    const Stats& s = E.st;
    E.log.emit(Level::Info, "phase",
               Json().str("name", "decode").i64("tokens", s.generated - 1).i64("us", int64_t(s.decode_us))
                   .num("tok_s", s.decode_us > 0 ? double(s.generated - 1) / (s.decode_us / 1e6) : 0.0));
    std::printf("bench: backend %s | prompt %d tok, prefill %.1f ms (%.1f tok/s) | generated %lld tok in %lld steps, decode %.1f ms (%.2f tok/s)\n",
                o.backend.c_str(), o.prompt, s.prefill_us / 1e3, s.prefill_us > 0 ? double(s.prefilled) / (s.prefill_us / 1e6) : 0.0,
                (long long)s.generated, (long long)s.steps, s.decode_us / 1e3,
                s.decode_us > 0 ? double(s.generated - 1) / (s.decode_us / 1e6) : 0.0);
    print_stats(E, stdout);
}

bool read_line(std::string& line) {
    line.clear();
    for (;;) {
        const int c = std::fgetc(stdin);
        if (c == EOF) {
            if (ferror(stdin) && errno == EINTR) return false;
            return !line.empty();
        }
        if (c == '\n') return true;
        line += char(c);
    }
}

// The generated ids as an assistant history message: a leading [THINK] .. [/THINK] span
// becomes a think chunk (unclosed if [/THINK] never came), the rest the text content.
// Returns false (nothing appended) when the reply has no content at all -- the template
// rejects an empty assistant message.
bool append_reply(const Engine& E, const std::vector<int32_t>& reply, std::vector<chat::Message>& history) {
    uint32_t th = UINT32_MAX, eth = UINT32_MAX;
    E.tok->special_id("[THINK]", &th);
    E.tok->special_id("[/THINK]", &eth);
    std::vector<uint32_t> ids(reply.begin(), reply.end());
    chat::Message m;
    m.role = chat::Role::Assistant;
    size_t body = 0;
    if (!ids.empty() && ids[0] == th) {
        size_t end = 1;
        while (end < ids.size() && ids[end] != eth) ++end;
        const std::string think = E.tok->decode(std::vector<uint32_t>(ids.begin() + 1, ids.begin() + std::ptrdiff_t(end)));
        m.content.push_back(chat::Chunk::think(think, end < ids.size()));
        body = std::min(ids.size(), end + 1);
    }
    const std::string text = E.tok->decode(std::vector<uint32_t>(ids.begin() + std::ptrdiff_t(body), ids.end()));
    if (!text.empty()) m.content.push_back(chat::Chunk::text_(text));
    if (m.content.empty()) return false;
    history.push_back(std::move(m));
    return true;
}

// ---- images (vision / chat --image) -----------------------------------------------------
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

// nemo vision: the tower alone -- no NemoModel (no arena, KV, dense quantization, text
// weights or tokenizer); one WeightStore, the backend, the VisionModel.
void run_vision(Engine& E) {
    const Opts& o = E.o;
    E.phase("load");
    struct stat sd {};
    if (stat(o.weights_dir.c_str(), &sd) != 0 || !S_ISDIR(sd.st_mode))
        throw std::runtime_error("weights dir '" + o.weights_dir + "' does not exist or is not a directory");
    // Declaration order = lifetime order: the mapping outlives the backend (its no-copy
    // buffers alias it), the backend outlives the model's registration.
    WeightStore ws(o.weights_dir);
    const VisionParams vp = VisionParams::load(o.weights_dir + "/params.json");
    if (!vp.present) throw std::runtime_error("vision: the checkpoint has no vision encoder (params.json vision_encoder)");
    vp.require();
    E.phase("image");
    const std::vector<float> patches = prepare_image(E, vp);
    Engine::Vis& v = E.vis;
    BackendOptions bo;
    bo.source_root = o.kernels_dir;
    const bool kev = o.kernel_events == "on" || (o.kernel_events == "auto" && o.backend == "metal");
    E.tr = std::make_unique<diag::Tracer>(E.log);
    std::unique_ptr<Backend> be = std::make_unique<diag::TimedBackend>(
        make_backend(o.backend == "metal" ? BackendKind::Metal : BackendKind::Cpu, bo), E.log, *E.tr,
        kev && E.log.enabled(Level::Debug));
    E.phase("vision");
    Clock::time_point t = Clock::now();
    auto vm = std::make_unique<VisionModel>(ws, vp);
    v.bind_ms = us_since(t) / 1e3;
    t = Clock::now();
    vm->prefault(o.warm_threads > 0 ? o.warm_threads : 8);
    v.prefault_ms = us_since(t) / 1e3;
    t = Clock::now();
    vm->attach(*be);
    v.attach_ms = us_since(t) / 1e3;
    v.weight_bytes = vm->weight_bytes();
    for (const auto& [a, b] : vm->ranges()) v.resident_bytes += uint64_t(b - a);
    std::vector<float> out(size_t(v.tokens) * size_t(v.dim));
    t = Clock::now();
    vm->encode(*be, patches.data(), v.resized_height / vp.patch, v.resized_width / vp.patch, out.data());
    v.encode_ms = us_since(t) / 1e3;
    v.workspace_bytes = vm->last_stats().workspace_bytes;
    sample_mem(E);
    vm->detach(*be);
    vm.reset();
    be.reset();
    v.done = true;
    size_t bad = 0;
    for (const float x : out) bad += std::isfinite(x) ? 0 : 1;
    if (bad) E.log.warn("vision: non-finite embedding values", Json().u64("count", bad));
    E.phase("write");
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "--out is written as little-endian f32");
    std::FILE* f = std::fopen(o.out.c_str(), "wb");
    if (!f) throw std::runtime_error("vision: cannot write " + o.out + ": " + std::strerror(errno));
    const bool wrote = std::fwrite(out.data(), sizeof(float), out.size(), f) == out.size();
    if (std::fclose(f) != 0 || !wrote) throw std::runtime_error("vision: write failed: " + o.out);
    emit_vision_event(E);
    if (!o.json) {
        std::printf("vision: %s %dx%d px -> %dx%d px | %d x %d = %d tokens x %d | encode %.1f ms (%s) | wrote %s (%zu bytes)\n",
                    o.image.c_str(), v.image_width, v.image_height, v.resized_width, v.resized_height, v.width_tokens,
                    v.height_tokens, v.tokens, v.dim, v.encode_ms, o.backend.c_str(), o.out.c_str(), out.size() * sizeof(float));
        std::fflush(stdout);
    }
}

void run_chat(Engine& E) {
    const Opts& o = E.o;
    const bool tty = isatty(0);
    std::vector<chat::Message> history;
    if (!o.system.empty()) history.push_back(chat::Message::system(o.system));
    bool image_pending = false;   // --image: attach to the next (first) user message
    if (!o.image.empty()) {
        encode_chat_image(E);
        image_pending = true;
    }
    Generator g(E);
    Clock::time_point last_save = Clock::now();
    std::string line;
    // --prompt-file: the whole file (multi-line allowed, e.g. pasted code) is the first user
    // message; later messages come from stdin as usual (EOF ends the session).
    bool file_msg = !o.prompt_file.empty();
    for (;;) {
        if (file_msg) {
            std::ifstream in(o.prompt_file, std::ios::binary);
            if (!in) throw std::runtime_error("--prompt-file: cannot read " + o.prompt_file);
            line.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) line.pop_back();
            file_msg = false;
            if (line.empty()) throw std::runtime_error("--prompt-file: empty message in " + o.prompt_file);
            if (o.echo) std::printf("> %s\n", line.c_str());
        } else {
            if (tty) { std::fprintf(stderr, "> "); std::fflush(stderr); }
            E.phase("input");
            if (!read_line(line)) {
                if (g_stop.load()) E.status = "interrupted";
                break;
            }
            if (g_stop.load()) { E.status = "interrupted"; break; }
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.empty()) continue;
            if (o.echo) std::printf("> %s\n", line.c_str());
            if (line == "/quit" || line == "/exit") break;
            if (line == "/stats") { print_stats(E, stdout); continue; }
            if (line == "/reset") {
                history.clear();
                if (!o.system.empty()) history.push_back(chat::Message::system(o.system));
                E.m->reset(0);
                E.cached.clear();
                image_pending = false;   // the image belonged to the conversation just dropped
                E.vis.emb.clear();
                E.vis.emb.shrink_to_fit();
                E.log.emit(Level::Info, "reset");
                std::printf("[reset]\n");
                std::fflush(stdout);
                continue;
            }
            if (line[0] == '/') {
                E.log.warn("unknown chat command", Json().str("line", line));
                std::printf("[unknown command %s: /stats /reset /quit]\n", line.c_str());
                continue;
            }
        }
        chat::Message um = chat::Message::user(line);
        if (image_pending) {   // trailing image chunk: the template renders it first (instruct.py:843-852)
            um.content.push_back(chat::Chunk::image(E.vis.image_width, E.vis.image_height));
            image_pending = false;
        }
        history.push_back(std::move(um));
        chat::Request rq;
        rq.messages = history;
        const chat::Encoded enc = E.tmpl->encode(rq);
        const std::vector<int32_t> ids(enc.ids.begin(), enc.ids.end());
        const std::vector<const float*> emb = enc.images.empty() ? std::vector<const float*>{} : image_rows(E, enc, ids);
        const int64_t gen0 = E.st.generated;
        const Clock::time_point t0 = Clock::now();
        ++E.st.turns;
        std::vector<int32_t> reply;
        int32_t t = g.start(ids, emb);
        const uint32_t eos = E.tok->eos_id();
        bool done = false;
        auto emit_tok = [&](int32_t id) {
            if (done) return;
            if (uint32_t(id) == eos) { done = true; return; }
            reply.push_back(id);
            ++E.st.generated;
            const std::string s = token_text(E, id);
            std::fwrite(s.data(), 1, s.size(), stdout);
            if (int(reply.size()) >= o.max_tokens) done = true;
        };
        emit_tok(t);
        std::fflush(stdout);
        while (!done) {
            if (g_stop.load()) { E.status = "interrupted"; break; }
            for (int32_t id : g.step()) emit_tok(id);
            std::fflush(stdout);
        }
        std::printf("\n");
        std::fflush(stdout);
        if (!append_reply(E, reply, history))
            E.log.warn("empty assistant reply: not added to the history (the next user message merges with this one)",
                       Json().i64("turn", E.st.turns).i64("tokens", int64_t(reply.size())));
        const double us = us_since(t0);
        E.log.emit(Level::Info, "phase",
                   Json().str("name", "turn").i64("turn", E.st.turns).i64("prompt_tokens", int64_t(ids.size()))
                       .i64("generated", E.st.generated - gen0).i64("us", int64_t(us))
                       .b("eos", done && int(reply.size()) < o.max_tokens));
        if (std::string(E.status) == "interrupted") break;
        if (g_stop.load()) { E.status = "interrupted"; break; }
        if (o.arena_warm && o.arena_warm_save && o.arena_warm_interval > 0 && E.m) {
            const double since = std::chrono::duration<double>(Clock::now() - last_save).count();
            if (since >= o.arena_warm_interval) {
                const bool ok = E.m->save_arena_snapshot();
                const ArenaWarmInfo& wi = E.m->warm_start_info();
                E.log.emit(Level::Info, "arena_warm_save",
                           Json().b("ok", ok).str("trigger", "interval").i64("turn", E.st.turns)
                               .str("path", wi.path).u64("entries", wi.saved_entries).num("us", wi.save_us)
                               .str("error", wi.save_error));
                last_save = Clock::now();
            }
        }
    }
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

}  // namespace

int main(int argc, char** argv) {
    g_t0 = Clock::now();
    Engine E;
    std::vector<std::string> args(argv, argv + argc);
    install_signals();
    try {
        parse_args(argc, argv, E.o);
    } catch (const UsageError& e) {
        // Honour --log-file / --summary-file even on a usage error, when they were parsed.
        if (!E.o.log_file.empty()) {
            std::string err;
            Level lv = Level::Info;
            diag::parse_level(E.o.log_level, &lv);
            E.log.open(E.o.log_file, lv, args, &err);
        }
        std::fprintf(stderr, "nemo: %s\n%s", e.what(), kUsage);
        E.log.set_stderr_mirror(false);
        E.log.error(std::string("usage: ") + e.what());
        E.status = "usage_error";
        E.error = e.what();
        E.exit_code = 2;
        if (E.o.cmd.empty()) E.o.cmd = "?";
        write_summary(E);
        return 2;
    }
    if (E.o.cmd == "help" || E.o.cmd == "--help" || E.o.cmd == "-h") {
        std::fputs(kUsage, stdout);
        return 0;
    }
    g_cmd = E.o.cmd == "chat" ? "chat" : E.o.cmd == "vision" ? "vision" : "bench";
    Level lv = Level::Info;
    diag::parse_level(E.o.log_level, &lv);
    std::string err;
    if (!E.log.open(E.o.log_file, lv, args, &err)) {
        std::fprintf(stderr, "nemo: %s\n", err.c_str());
        E.status = "error";
        E.error = err;
        E.exit_code = 1;
        write_summary(E);
        return 1;
    }
    g_log_fd = E.log.fd();
    try {
        if (E.o.cmd == "vision") {
            run_vision(E);
        } else {
            load(E);
            if (E.o.cmd == "bench") run_bench(E);
            else run_chat(E);
        }
        emit_model_phases(E);   // first_fwd_prep and anything appended during the run
        if (std::string(E.status) == "interrupted") {
            E.exit_code = 130;
            E.log.warn("interrupted by signal", Json().str("phase", g_phase));
        }
    } catch (const diag::Interrupted&) {
        E.status = "interrupted";
        E.exit_code = 130;
        E.log.warn("interrupted by signal", Json().str("phase", g_phase).i64("pos", E.m ? E.m->pos(0) : 0));
    } catch (const std::exception& e) {
        E.status = "error";
        E.error = e.what();
        E.exit_code = 1;
        Json ctx;
        ctx.str("phase", g_phase).i64("step", E.st.steps).i64("generated", E.st.generated);
        if (E.m) ctx.i64("pos", E.m->pos(0)).i64("capacity", E.o.ctx);
        if (E.tr) ctx.u64("fwd", E.tr->fwd()).i64("layer", E.tr->last_layer()).str("layer_kind", E.tr->last_kind());
        E.log.error(e.what(), ctx);
    }
    sample_mem(E);
    if (std::string(E.status) == "ok" && E.o.arena_warm && E.o.arena_warm_save && E.m) {
        const bool ok = E.m->save_arena_snapshot();
        const ArenaWarmInfo& wi = E.m->warm_start_info();
        E.log.emit(Level::Info, "arena_warm_save",
                   Json().b("ok", ok).str("trigger", "exit").str("path", wi.path)
                       .u64("entries", wi.saved_entries).num("us", wi.save_us).str("error", wi.save_error));
        if (!ok)
            E.log.warn("arena warm-start snapshot save failed",
                       Json().str("path", wi.path).str("error", wi.save_error));
        E.log.flush();
    }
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
