// spec_gate_sim -- synthetic throughput of the --spec auto MTP gate (perf-verify-gate round).
//
// Drives the real MtpGate (src/core/spec_gate.hpp) with synthetic step outcomes: MTP depth 1,
// draft accepted with probability p (iid), true drafted-step cost c (plain-step units) with
// +-noise wall-time jitter and a 0.2% 3x stall tail; plain steps cost 1. Reports tokens per
// plain-step time (1.00 = plain decode) for the static gate (pre-round default) and the
// calibrated gate at several close thresholds, with and without a larger re-probe backoff cap
// (bo8 = backoff_max 8). Pure model of the gate -- no engine, no weights.
//
// build + run (header-only gate):
//   clang++ -std=c++17 -O2 -Isrc tests/spec_gate_sim.cpp -o build/spec_gate_sim && build/spec_gate_sim
#include <cstdio>
#include <vector>

#include "core/spec_gate.hpp"

using nemo::MtpGate;
using nemo::SpecGateConfig;

namespace {
struct Lcg {   // self-contained RNG (no link dependency)
    uint64_t s;
    double u() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return double(s >> 11) * (1.0 / 9007199254740992.0);
    }
};

double run(const SpecGateConfig& c, double p, double cost, uint64_t seed, int steps = 20000) {
    MtpGate g(c, true, 32);
    Lcg r{seed};
    double t = 0.0, tok = 0.0;
    auto jitter = [&](double base) {
        double x = base * (1.0 + 0.10 * (r.u() - 0.5));
        if (r.u() < 0.002) x *= 3.0;   // stall tail (live: 0.13% of time in >3x steps)
        return x;
    };
    for (int s = 1; s <= steps; ++s) {
        g.begin_step(s);
        if (g.active() && !g.want_plain_reference(s)) {
            const int na = r.u() < p ? 1 : 0;
            const double us = jitter(cost) * 1000.0;
            t += us / 1000.0;
            tok += 1 + na;
            g.on_mtp_us(1, us);
            g.update(s, 1, na, 1 + na);
        } else {
            const double us = jitter(1.0) * 1000.0;
            t += us / 1000.0;
            tok += 1;
            g.on_plain_us(s, us);
        }
    }
    return tok / t;
}
}  // namespace

int main() {
    const double ps[] = {0.3, 0.45, 0.56, 0.7, 0.85};
    const double costs[] = {1.6, 2.0, 2.5};
    struct Arm { const char* name; SpecGateConfig c; };
    auto cal = [](double close, int backoff) {
        SpecGateConfig c;
        c.calibrate = true;
        c.close = close;
        c.backoff_max = backoff;
        return c;
    };
    SpecGateConfig st8 = SpecGateConfig{};
    st8.backoff_max = 8;
    const std::vector<Arm> arms = {
        {"static (default)", SpecGateConfig{}},
        {"static bo8", st8},
        {"cal 0.88", cal(0.88, 2)},
        {"cal 0.95", cal(0.95, 2)},
        {"cal 1.00", cal(1.0, 2)},
        {"cal 0.95 bo8", cal(0.95, 8)},
    };
    std::printf("tokens per plain-step time (1.00 = plain decode), MTP d1, 20000 steps x 3 seeds, 10%% jitter + 0.2%% 3x stalls\n");
    std::printf("%-6s %-5s %-6s |", "cost", "p", "ideal");
    for (const Arm& a : arms) std::printf(" %-16s|", a.name);
    std::printf("\n");
    for (double c : costs)
        for (double p : ps) {
            const double ideal = (1.0 + p) / c > 1.0 ? (1.0 + p) / c : 1.0;   // oracle: MTP iff it wins
            std::printf("%-6.2f %-5.2f %-6.3f |", c, p, ideal);
            for (const Arm& a : arms) {
                double s = 0.0;
                for (uint64_t seed = 1; seed <= 3; ++seed) s += run(a.c, p, c, seed * 1000003ull);
                std::printf(" %-16.3f|", s / 3.0);
            }
            std::printf("\n");
        }
    return 0;
}
