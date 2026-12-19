// Split-K sparse MQA microbench (mqa round, REPORT-mqa.md): Metal dsa_sparse_mqa op time at
// the real DSA dims (16 q heads x 256, top-k 2048) for the pre-round single-threadgroup path
// (split off) against split-K + dsa_mqa_merge at every nsplit, over decode (T = 1) and chunk
// geometries, long contexts (4K / 32K / 128K keys, top-2048 spread over the context) and short
// ones (all keys selected).
//
// SYNTHETIC tensors only: 131,072 K/V plane rows (2 x 34.6 MB) encoded from Gaussian vectors;
// never opens weights/**, a real tekken.json / params.json / manifest.json or ~/Downloads/**.
//
// Timing, per (config, geometry), median of --reps:
//   batched  R ops encoded back-to-back into one deferred command buffer (as a decode step
//            issues them), then submit + wait timed: wall / R. Encoding is outside the timed
//            interval; commit / completion latency is amortized over R.
//   events   the backend's per-op kernel events (set_op_timing: one encoder per op, start / end
//            of encoder timestamps): GPU time of the op's dispatches (MQA + merge).
// Every config's outputs are checked against split off: max rel (floor 1e-2 max|ref|) and
// bitwise on the queries with <= split_min keys.
//
// usage: mqa_bench [--quick] [--reps N] [--md FILE]
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "mqa_common.hpp"

using namespace nemo;
using namespace mqa;
using Clock = std::chrono::steady_clock;

namespace {

struct Cfg { const char* name; int keys, min; };
struct Geo { const char* kind; int64_t ctx; int T; };

__attribute__((format(printf, 2, 3))) void appendf(std::string& out, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    out += buf;
}

double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x.empty() ? NAN : x[x.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    int reps = 7;
    std::string md;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") quick = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--md" && i + 1 < argc) md = argv[++i];
        else { std::fprintf(stderr, "usage: mqa_bench [--quick] [--reps N] [--md FILE]\n"); return 2; }
    }
    unsetenv("NEMO_MQA_SPLIT_KEYS");   // the configs below are explicit
    unsetenv("NEMO_MQA_SPLIT_MIN");
    const ref::DsaDims d{};   // real dims: 16 x 256, top-k 2048, group 128
    const int K = d.topk;
    const size_t rb = size_t(d.kv_plane_row_bytes()), qd = size_t(d.HQ) * size_t(d.HD);
    const int64_t ROWS = quick ? 32768 : 131072;
    const int TMAX = 64;

    auto cpu = make_cpu_backend();
    Pages kp(size_t(ROWS) * rb), vp(size_t(ROWS) * rb);
    fill_planes(*cpu, d, ROWS, kp.p, vp.p, 20261219);
    Pages qb(size_t(TMAX) * qd * 4), ib(size_t(TMAX) * size_t(K) * 4), ob(size_t(TMAX) * qd * 4), rb0(size_t(TMAX) * qd * 4);

    const BackendOptions def{};
    std::vector<Cfg> cfgs = {{"off", 0, 0},     {"ns2", 1024, 0}, {"ns4", 512, 0}, {"ns8", 256, 0},
                             {"ns16", 128, 0},  {"ns32", 64, 0},  {"ns64", 32, 0}};
    char defname[64];
    std::snprintf(defname, sizeof defname, "default(%d,%d)", def.mqa_split_keys, def.mqa_split_min);
    cfgs.push_back({defname, def.mqa_split_keys, def.mqa_split_min});
    std::vector<Geo> geos;
    for (int64_t ctx : {int64_t(4096), int64_t(32768), int64_t(131072)}) {
        if (ctx > ROWS) continue;
        for (int T : {1, 2, 4, 7, 48, 64}) {
            if (quick && T != 1 && T != 64) continue;
            geos.push_back({"long", ctx, T});
        }
    }
    for (int64_t ctx : {int64_t(64), int64_t(256), int64_t(576), int64_t(1024), int64_t(1536), int64_t(2048)})
        for (int T : {1, 64}) {
            if (T > ctx || (quick && T != 1)) continue;
            geos.push_back({"short", ctx, T});
        }

    std::vector<std::unique_ptr<Backend>> bes;
    for (const Cfg& c : cfgs) {
        bes.push_back(make_backend(BackendKind::Metal, split_opts(c.keys, c.min)));
        for (const Pages* pg : {&kp, &vp, &qb, &ib, &ob}) bes.back()->register_region(pg->p, pg->n);
    }

    std::map<std::pair<size_t, size_t>, double> batched, events;   // (geo, cfg) -> us
    std::map<std::pair<size_t, size_t>, double> err;
    std::map<std::pair<size_t, size_t>, int> bitwise_rows, small_rows;
    Rng rng(7);
    Gauss g(11);
    for (size_t gi = 0; gi < geos.size(); ++gi) {
        const Geo& G = geos[gi];
        const int T = G.T;
        const int64_t p0 = G.ctx - T;
        float* q = qb.as<float>();
        int32_t* idx = ib.as<int32_t>();
        for (size_t i = 0; i < size_t(T) * qd; ++i) q[i] = 0.5f * g();
        for (int r = 0; r < T; ++r) select_row(p0 + r, K, rng, idx + size_t(r) * size_t(K));
        const int R = std::max(4, 64 / T);
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            Backend& be = *bes[ci];
            float* o = ob.as<float>();
            be.set_deferred(true);
            for (int w = 0; w < 3; ++w) be.dsa_sparse_mqa(d, T, p0, q, kp.p, vp.p, rb, idx, o);
            be.wait(be.submit());
            std::vector<double> bt, ev;
            for (int rep = 0; rep < reps; ++rep) {
                for (int i = 0; i < R; ++i) be.dsa_sparse_mqa(d, T, p0, q, kp.p, vp.p, rb, idx, o);
                const Clock::time_point t0 = Clock::now();
                be.wait(be.submit());
                bt.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / R);
            }
            be.set_op_timing(true);
            for (int rep = 0; rep < reps; ++rep) {
                for (int i = 0; i < R; ++i) be.dsa_sparse_mqa(d, T, p0, q, kp.p, vp.p, rb, idx, o);
                be.wait(be.submit());
                std::vector<Backend::OpTime> ts;
                be.take_op_times(ts);
                for (const auto& t : ts) ev.push_back(t.us);
            }
            be.set_op_timing(false);
            be.set_deferred(false);
            batched[{gi, ci}] = median(bt);
            events[{gi, ci}] = median(ev);
            // correctness vs split off (cfg 0 runs first and leaves its output in rb0)
            if (ci == 0) {
                std::memcpy(rb0.p, o, size_t(T) * qd * 4);
                continue;
            }
            Err e;
            int bw = 0, sm = 0;
            const float* ref0 = rb0.as<float>();
            for (int r = 0; r < T; ++r) {
                e.merge(cmp(o + size_t(r) * qd, ref0 + size_t(r) * qd, qd));
                if (std::min<int64_t>(K, p0 + r + 1) <= cfgs[ci].min || cfgs[ci].keys == 0) {
                    ++sm;
                    bw += std::memcmp(o + size_t(r) * qd, ref0 + size_t(r) * qd, qd * 4) == 0;
                }
            }
            err[{gi, ci}] = e.max_rel;
            bitwise_rows[{gi, ci}] = bw;
            small_rows[{gi, ci}] = sm;
        }
    }

    // ---- report
    std::string out;
#define pr(...) appendf(out, __VA_ARGS__)
    pr("mqa_bench: Metal dsa_sparse_mqa, real dims (16 x 256, top-k %d), synthetic K/V planes (%lld rows); reps %d\n\n", K,
       (long long)ROWS, reps);
    for (int which = 0; which < 2; ++which) {
        const auto& tab = which ? events : batched;
        pr("%s (us per op, median; nsplit = ceil(2048 / split_keys)):\n\n", which ? "events: per-op GPU time (kernel events)"
                                                                                  : "batched: back-to-back in one command buffer");
        pr("| geometry | keys/query |");
        for (const Cfg& c : cfgs) pr(" %s |", c.name);
        pr(" best | best vs off |\n|---|---|");
        for (size_t i = 0; i < cfgs.size() + 2; ++i) pr("---|");
        pr("\n");
        for (size_t gi = 0; gi < geos.size(); ++gi) {
            const Geo& G = geos[gi];
            pr("| %s ctx %lld T=%d | %lld |", G.kind, (long long)G.ctx, G.T, (long long)std::min<int64_t>(K, G.ctx));
            size_t best = 0;
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                pr(" %.1f |", tab.at({gi, ci}));
                if (ci + 1 < cfgs.size() && tab.at({gi, ci}) < tab.at({gi, best})) best = ci;   // sweep configs only
            }
            pr(" %s | %.2fx |\n", cfgs[best].name, tab.at({gi, 0}) / tab.at({gi, best}));
        }
        pr("\n");
    }
    double worst = 0;
    int bw_all = 0, sm_all = 0;
    for (const auto& [k, v] : err) worst = std::max(worst, v);
    for (const auto& [k, v] : bitwise_rows) bw_all += v;
    for (const auto& [k, v] : small_rows) sm_all += v;
    pr("correctness vs split off: max rel %.2e over every config / geometry (tol 5e-4); queries with <= split_min keys "
       "bitwise equal: %d/%d\n", worst, bw_all, sm_all);
#undef pr
    std::fputs(out.c_str(), stdout);
    if (!md.empty()) {
        if (FILE* f = std::fopen(md.c_str(), "w")) {
            std::fputs(out.c_str(), f);
            std::fclose(f);
        }
    }
    for (auto& be : bes)
        for (const Pages* pg : {&kp, &vp, &qb, &ib, &ob}) be->unregister_region(pg->p, pg->n);
    const bool ok = worst < 5e-4 && bw_all == sm_all;
    if (!ok) std::fprintf(stderr, "mqa_bench: CORRECTNESS CHECK FAILED\n");
    return ok ? 0 : 1;
}
