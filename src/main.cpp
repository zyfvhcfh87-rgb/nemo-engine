// nemo -- the runnable engine CLI.
//
//   nemo chat  --weights-dir DIR [--backend cpu|metal] [--log-file F] [--chunk N] ...
//   nemo bench --weights-dir DIR --tokens N --prompt T [--backend cpu|metal] ...
//   nemo vision --weights-dir DIR --image PATH --out FILE [--json] [--backend cpu|metal]
//   nemo eval --weights-dir DIR --corpus FILE | --mcq FILE.jsonl [--json] ...   (src/app/eval.cpp)
//   nemo serve --weights-dir DIR [--host H] [--port P] [--config F] ...   (src/server/serve.cpp)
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
// eval   teacher-forced quality metrics (GitHub issue #1; protocol in src/app/eval.hpp):
//        --corpus: perplexity / bits-per-byte / top-1 over BOS-led windows of the tokenized
//        file; --mcq: multiple-choice accuracy by continuation NLL. No sampling. The closing
//        summary carries the metrics + the quantization config (--json: the only stdout line).
//
// Exit protocol (machine readable, ALSO on error paths): the LAST line of stdout is one
// JSON object {"status": ok|error|usage_error|interrupted, "cmd": .., "exit_code": .., ...};
// the same object is the "summary" event closing the JSONL log, and is written to
// --summary-file when given. A fatal signal writes {"status":"crash","signal":N} instead.
// Exit codes: 0 ok, 1 runtime error, 2 usage error, 130 interrupted, 128+N crash.
//
// Engine lifecycle (Engine, load(), Generator, summary, signals, exit tail) and the image
// helpers (prepare / encode / per-prompt override rows) live in src/app/engine_host.{hpp,cpp},
// shared with `nemo serve`.
// Logging: src/diag/log.hpp is the schema (REPORT-diag.md section 1).
// Memory: nothing is read eagerly -- WeightStore mmaps, the arena streams experts.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "app/engine_host.hpp"
#include "app/eval.hpp"
#include "core/chat_template.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/sampler.hpp"
#include "core/vision.hpp"
#include "core/weights.hpp"
#include "diag/log.hpp"
#include "diag/tracer.hpp"
#include "server/serve.hpp"
#include "tokenizer/nemo_tokenizer.hpp"

using namespace nemo;
using namespace nemo::app;
using diag::Json;
using diag::Level;

namespace {

const char* kUsage =
    "usage: nemo chat  --weights-dir DIR [options]\n"
    "       nemo bench --weights-dir DIR [--tokens N] [--prompt T] [options]\n"
    "       nemo vision --weights-dir DIR --image PATH --out FILE [--json] [--backend cpu|metal]\n"
    "       nemo eval  --weights-dir DIR --corpus FILE [--ctx-len N] [--stride N] [--max-windows N] [--json] [options]\n"
    "       nemo eval  --weights-dir DIR --mcq FILE.jsonl [--n-shot K] [--max-items N] [--json] [options]\n"
    "       nemo serve --weights-dir DIR [options]   (OpenAI-compatible API server; nemo serve --help)\n"
    "       nemo help\n"
    "common options:\n"
    "  --backend cpu|metal        compute backend (default cpu)\n"
    "  --log-file F               JSONL event log (schema nemo-diag-v1)\n"
    "  --log-level L              error|warn|info|debug|trace (default info; layer/kernel events need debug)\n"
    "  --kernel-events auto|on|off  per-backend-op events (auto: on for metal)\n"
    "  --summary-file F           also write the exit summary JSON here\n"
    "  --chunk N                  prefill chunk tokens (default 64)\n"
    "  --prefill-block N          long prompts (256+ tokens): run layer by layer over blocks of up to N tokens and\n"
    "                             read each layer's experts once per block (default 1024, 0 = off, max\n"
    "                             8192; progress and Ctrl-C wait for the block). A 2048 limit allows\n"
    "                             shorter final passes to preserve early decode speed.\n"
    "  --ctx N                    KV capacity per sequence, tokens (default 8192)\n"
    "  --arena-mb N|auto|auto-max expert arena budget, MiB (CLI default 24576; serve default auto-max).\n"
    "                             auto: min(24 GiB, 60% RAM - GPU\n"
    "                             dense - planned caches - prefill staging), floor 8 GiB, resolved at load\n"
    "  --io-threads N             expert read threads, 0 = synchronous (default 4)\n"
    "  --no-prefetch              disable next-layer expert prefetch\n"
    "  --prefetch-depth 1|2       MoE layers of router lookahead (default 1)\n"
    "  --prefetch-width K         experts predicted per token per lookahead layer (default 0 = top_k; --spec auto\n"
    "                             uses 0 unless this flag is given). Values 1..top_k-1 narrow single-row lookahead only.\n"
    "  --prefetch-vote N          prefill lookahead: prefetch only experts predicted by >= N chunk tokens\n"
    "                             (default 0 = every predicted expert)\n"
    "  --prefetch-vote-min-n M    the vote / top-B / budget filter applies to forwards of >= M tokens (default 16)\n"
    "  --prefetch-top-b B         prefill lookahead: at most B experts per layer, most votes first (default 0 = no cap)\n"
    "  --prefetch-budget B        prefill lookahead: issue the selection most votes first and start at most B reads\n"
    "                             per MoE layer per forward (resident experts cost nothing; default 0 = off, 0..512)\n"
    "  --prefetch-first-moe on|off  prefetch the first MoE layer from the previous prefill chunk (default off)\n"
    "  --mtp-append full|kv       cache-only MTP rows: full DSA mixer (default) or the cache rows only (bitwise same)\n"
    "  --no-demand-request        fetch a layer's missing experts one blocking read at a time\n"
    "  --demote-unused-prefetch on|off  evict mispredicted prefetches first (default on, --spec auto included)\n"
    "  --io-nocache               F_NOCACHE on expert reads (bypass the page cache; default off)\n"
    "  --arena-policy lru|slru    expert-arena replacement: lru (default) | slru = segmented LRU, scan\n"
    "                             resistant (outputs identical; IO only; REPORT-perf-arena-slru.md)\n"
    "  --arena-slru-protected F   slru: protected segment share of the slots, 0.05..0.95 (default 0.67)\n"
    "  --arena-trace FILE         record every arena call to FILE for tools/arena_policy_sim (debug)\n"
    "  --arena-warm on|off        persist/restore the expert-arena slot map across runs (default on;\n"
    "                             off = cold every run)\n"
    "  --arena-warm-file PATH     snapshot path (default ~/.cache/nemo-engine/arena-warmstart.bin;\n"
    "                             the manifest hash makes a shared path safe)\n"
    "  --arena-warm-save on|off   save the snapshot on clean exit (default on; never on error/interrupt)\n"
    "  --arena-restore-pct N      restore the hottest N percent of saved entries (0..100, default 50)\n"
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
    "  --mma-dense-small N|off    Metal small-batch dense threshold (1..16, default off). The regular dense\n"
    "                             route takes precedence. With --mma-experts 5, try 6 for long lookup drafts.\n"
    "                             Both options can change logits and sampled output, including prompt tails.\n"
    "  --mma-experts N|off        metal: routed MXFP4 experts of forwards of >= N tokens (prefill chunks) on the\n"
    "                             GPU tensor units, 16-call tiles, exact bf16 weights / fp16 inputs / f32\n"
    "                             accumulate; not bitwise the SIMD kernels (default 16)\n"
    "  --mma-experts-xs on|off    with --mma-experts: expert inputs as fp16 hi + lo (~f32 inputs) (default off)\n"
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
    "  --wide-small-tb on|off     metal: 2- / 4-token passes of the wide dense kernels for 2- / 3..4-token\n"
    "                             forwards (speculative verify) instead of the 8-token pass; bitwise the same\n"
    "                             (default off)\n"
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
    "  --spec-cost-d1 C --spec-cost-d2 C   auto: MTP step cost in plain-step units, 1 / 2 drafts (default 1.58 / 2.1;\n"
    "                             the gate closes when tokens per step / cost falls under --spec-gate-close)\n"
    "  --spec-gate-close G        auto: MTP gate close threshold (default 0.88); --spec-gate-close-flat (prose\n"
    "                             prompts, default 0.97)\n"
    "  --spec-cost-calib on|off   auto: live-calibrate the costs from measured verify / plain step wall times\n"
    "                             (default off; on: the sampled draft schedule depends on timing, greedy unchanged)\n"
    "  --spec-gate-backoff N      auto: MTP re-probe cooldown cap after consecutive failed probes, x1 x2 x4 .. <= N\n"
    "                             (default 2 = x1 then x2)\n"
    "  --temp T --top-p P --min-p M --seed S   sampling (defaults 1.0 / 1.0 / 0.005 / 1234)\n"
    "  --kernels-dir DIR          source root holding kernels/*/*.metal (metal)\n"
    "  --tekken PATH              tokenizer (default <weights-dir>/tekken.json)\n"
    "  --stall-factor X           warn when a step is X times slower than the running median (default 3)\n"
    "  --prefix-checkpoints N     serve, --spec off|auto: GDP prefix checkpoints per KV slot, 0..64 (serve\n"
    "                             default 4; 0 = off). A prompt that diverges from the cached one resumes from the deepest\n"
    "                             checkpoint <= the common prefix (message boundaries + prompt tail) instead\n"
    "                             of a full re-prefill. Memory: N x 31.65 MB per slot on the real model\n"
    "  --prefix-persist on|off    serve, --spec off: persist each slot's prefix cache (KV + GDP + MTP)\n"
    "                             across idle unload / reload (serve default on; file ~/.cache/nemo-engine/prefix-state.bin)\n"
    "  --prefix-persist-file F    --prefix-persist state file (slot k uses F.slot<k>)\n"
    "  --prefix-spill on|off      serve, --spec off: before a request drops a slot's long cached prefix (a\n"
    "                             side request on one slot), write it to disk and restore it when its prompt\n"
    "                             returns (serve default on; file ~/.cache/nemo-engine/prefix-spill.bin)\n"
    "  --prefix-spill-file F      --prefix-spill bank file (2 entries: F.0, F.1)\n"
    "  --prefix-spill-min-tokens N  spill only when >= N cached tokens would be dropped (default 1024)\n"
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
    "        resized_width resized_height + timings)\n"
    "eval:   teacher-forced, deterministic (no sampling; the --temp/--top-p/--min-p/--seed flags have no effect).\n"
    "        Quantization / kernel flags (--dense, --dense-skip, --lm-head, --mma-dense, ...) pass through, so runs\n"
    "        compare variants. --ctx defaults to what the run needs (an explicit smaller --ctx is an error).\n"
    "        Protocol details: src/app/eval.hpp, REPORT-eval.md.\n"
    "  --corpus FILE              perplexity: the file's raw bytes tokenized once (no BOS), split into windows of\n"
    "                             [BOS] + up to --ctx-len - 1 tokens; every token scored once; reports ppl, mean NLL,\n"
    "                             bits-per-byte, top-1, per-window ppl min/median/max, tok/s\n"
    "  --ctx-len N                positions per window incl. BOS (default 2048)\n"
    "  --stride N                 tokens between window starts, 1..--ctx-len (default --ctx-len: disjoint windows;\n"
    "                             smaller = sliding windows, the overlap is context only)\n"
    "  --max-windows N            stop after N windows (default 0 = the whole corpus)\n"
    "  --mcq FILE.jsonl           multiple choice: one {\"question\": s, \"choices\": [s, ..], \"answer\": i | \"A\"} per line;\n"
    "                             argmin continuation NLL; reports accuracy, accuracy_norm, ties, confusion, margins\n"
    "  --mcq-format cloze|letters cloze: \"Question: q\\nAnswer:\" + \" choice\" (default); letters: the choices listed\n"
    "                             as \"A. ..\" lines, continuations \" A\", \" B\", ..\n"
    "  --n-shot K                 the first K items, with their answers, prefix every prompt (not scored; default 0)\n"
    "  --max-items N              score at most N items (default 0 = all)\n"
    "  --mcq-reuse on|off         forward each item's context once, restore it per choice (default on)\n"
    "  --json                     stdout is only the closing summary line\n";

// Fills o as far as it gets before throwing, so an error can still use --log-file etc.
void parse_args(int argc, char** argv, Opts& o) {
    if (argc < 2) throw UsageError("missing command");
    o.cmd = argv[1];
    if (o.cmd == "help" || o.cmd == "--help" || o.cmd == "-h") return;
    if (o.cmd != "chat" && o.cmd != "bench" && o.cmd != "vision" && o.cmd != "eval") throw UsageError("unknown command '" + o.cmd + "'");
    std::vector<std::string> deferred;   // errors after the scan, so log flags are honoured
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw UsageError("missing value for " + a);
            return argv[++i];
        };
        try {
            if (parse_common_option(a, val, o)) {
            } else if (a == "--logits-dump") o.logits_dump = val();
            else if (a == "--logits-ref") o.logits_ref = val();
            else if (a == "--mtp-probe") o.mtp_probe = true;
            else if (a == "--prompt-file") o.prompt_file = val();
            else if (a == "--tokens") o.tokens = int(to_i64(a, val()));
            else if (a == "--prompt") o.prompt = int(to_i64(a, val()));
            else if (a == "--max-tokens") o.max_tokens = int(to_i64(a, val()));
            else if (a == "--system") o.system = val();
            else if (a == "--reasoning-effort") o.reasoning_effort = val();
            else if (a == "--echo") o.echo = true;
            else if (a == "--image") o.image = val();
            else if (a == "--out") o.out = val();
            else if (a == "--json") o.json = true;
            // eval (src/app/eval.hpp); recorded so other commands reject them and eval can
            // reject the other mode's flags
            else if (a == "--corpus") o.eval_flags.push_back(a), o.corpus = val();
            else if (a == "--mcq") o.eval_flags.push_back(a), o.mcq = val();
            else if (a == "--ctx-len") o.eval_flags.push_back(a), o.ctx_len = to_i64(a, val());
            else if (a == "--stride") o.eval_flags.push_back(a), o.stride = to_i64(a, val());
            else if (a == "--max-windows") o.eval_flags.push_back(a), o.max_windows = to_i64(a, val());
            else if (a == "--max-items") o.eval_flags.push_back(a), o.max_items = to_i64(a, val());
            else if (a == "--n-shot") o.eval_flags.push_back(a), o.n_shot = to_i64(a, val());
            else if (a == "--mcq-format") o.eval_flags.push_back(a), o.mcq_format = val();
            else if (a == "--mcq-reuse") o.eval_flags.push_back(a), o.mcq_reuse = on_off(a, val());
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
    validate_opts(o);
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
                E.cached_emb.clear();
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

}  // namespace

int main(int argc, char** argv) {
    g_t0 = Clock::now();
    if (argc >= 2 && std::strcmp(argv[1], "serve") == 0) return nemo::server::serve_main(argc, argv);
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
    g_cmd = E.o.cmd == "chat" ? "chat" : E.o.cmd == "vision" ? "vision" : E.o.cmd == "eval" ? "eval" : "bench";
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
        } else if (E.o.cmd == "eval") {
            run_eval(E);   // input + tokenizer checks, then load(E), then the scoring loop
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
    return finish(E);
}
