// arena_policy_sim: offline replay of expert-arena access traces through the REAL ExpertArena
// (src/core/arena.cpp) under each replacement policy and capacity. No weights, no GPU, no IO:
// slots are 64 B and a null reader completes every read inline, so only the policy decides
// the counters (misses / hits / evictions / prefetch issued / wasted).
//
// Sources:
//   --trace FILE   a trace written by a real run with `--arena-trace FILE` (ArenaConfig::trace_path;
//                  format in src/core/arena.hpp, namespace arena_trace). Parent-run capture only.
//   --synth NAME   a synthetic MoE routing workload (below) replayed the way model.cpp drives the
//                  arena on the Metal waves path: per MoE layer [retire the previous layer's pins]
//                  wave_begin(union) -> prefetch(next layer, predicted union) -> wave_finish ->
//                  end_layer; 64-token prefill chunks, then 1-token decode steps.
//
// Build/run: make -f tests/arena_policy.mk sim   (or arena-sim-report for the report tables).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arena.hpp"
#include "arena_trace_replay.hpp"

using namespace nemo;

namespace {

namespace at = arena_trace;
using arena_replay::kMark;
using arena_replay::Rec;
using arena_replay::load_trace;
using arena_replay::save_trace;

// ---- replay ----------------------------------------------------------------------------------
class NullReader : public ExpertReader {
public:
    bool read(uint64_t, uint64_t, uint8_t*) override { return true; }
};

struct PolicySpec {
    std::string name;
    ArenaPolicy policy = ArenaPolicy::Lru;
    double frac = 0.8;
};

struct ReplayResult {
    std::vector<ArenaStats> phase_end;   // stats at each Mark and at the end
    std::string invariants;
    double ms = 0;
    uint64_t replay_extra_pins_dropped = 0;
};

uint64_t key_of(int l, int e) { return arena_replay::key_of(l, e); }

ReplayResult replay(const std::vector<Rec>& recs, size_t n_slots, const PolicySpec& ps, bool demote, bool with_prefetch) {
    ArenaConfig c;
    c.slot_bytes = 64;
    c.slot_align = 64;
    c.budget_bytes = uint64_t(n_slots) * 64;
    c.demote_unused_prefetch = demote;
    c.policy = ps.policy;
    c.slru_protected = ps.frac;
    SpanResolver res = [](int l, int e, ExpertRange* o) {
        if (l < 0 || e < 0) return false;
        *o = ExpertRange{(uint64_t(l) * 4096 + uint64_t(e)) * 64, 64};
        return true;
    };
    ExpertArena a(c, res, std::make_shared<NullReader>());
    ReplayResult rr;
    const auto t0 = std::chrono::steady_clock::now();
    arena_replay::Result r = arena_replay::replay(recs, a, with_prefetch);
    rr.phase_end = std::move(r.marks);
    rr.replay_extra_pins_dropped = r.extra_pins_dropped;
    rr.invariants = a.check_invariants();
    rr.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return rr;
}

// Belady MIN on the demand stream only (wave / fetch ids; no prefetch): a lower bound on the
// misses of any demand-only policy at this capacity (ignores pins).
std::vector<uint64_t> belady_misses(const std::vector<Rec>& recs, size_t cap) {
    std::vector<uint64_t> seq;
    std::vector<size_t> marks;
    for (size_t i = 0; i < recs.size(); ++i) {
        const Rec& r = recs[i];
        if (r.op == at::WaveBegin) {
            for (uint32_t k = 0; k < r.arg; ++k) seq.push_back(key_of(r.layer, int(recs[i + 1 + k].arg)));
            i += r.arg;
        } else if (r.op == at::Prefetch || r.op == at::Request || r.op == at::ScanLayer) {
            i += r.arg;
        } else if (r.op == at::Fetch || r.op == at::TryFetch) {
            seq.push_back(key_of(r.layer, int(r.arg)));
        } else if (r.op == kMark) {
            marks.push_back(seq.size());
        }
    }
    const size_t n = seq.size();
    std::vector<size_t> next(n);
    std::unordered_map<uint64_t, size_t> last;
    for (size_t i = n; i-- > 0;) {
        auto it = last.find(seq[i]);
        next[i] = it == last.end() ? SIZE_MAX : it->second;
        last[seq[i]] = i;
    }
    std::set<std::pair<size_t, uint64_t>> cache;   // (next use, key)
    std::unordered_map<uint64_t, size_t> pos;      // key -> its next use in `cache`
    std::vector<uint64_t> out;
    uint64_t miss = 0;
    size_t mk = 0;
    for (size_t i = 0; i < n; ++i) {
        while (mk < marks.size() && marks[mk] == i) {
            out.push_back(miss);
            ++mk;
        }
        auto it = pos.find(seq[i]);
        if (it != pos.end()) {
            cache.erase({it->second, seq[i]});
        } else {
            ++miss;
            if (cache.size() >= cap) {
                auto victim = std::prev(cache.end());
                pos.erase(victim->second);
                cache.erase(victim);
            }
        }
        cache.insert({next[i], seq[i]});
        pos[seq[i]] = next[i];
    }
    while (mk++ < marks.size()) out.push_back(miss);
    out.push_back(miss);
    return out;
}

// ---- synthetic workload ----------------------------------------------------------------------
struct SynthParams {
    int layers = 29, experts = 512, top_k = 10, chunk = 64;
    double alpha = 0.6;          // global Zipf exponent of expert popularity (per layer, shuffled)
    int topics = 24;             // content types; each has its own per-layer Zipf over experts
    double topic_alpha = 1.1;    // Zipf exponent inside a topic
    double topic_share = 0.75;   // share of a token's experts drawn from the current topic
    double switch_p = 0.004;     // per-token probability the content switches topic
    double revisit = 0.7;        // a switch returns to one of the recent topics (agentic back-and-forth)
    double recall = 0.80;        // lookahead: an actual expert is predicted with this probability
    double recall_decode = 0.60; // ... during decode (single-token router lookahead)
    int pool = 0;                // per-layer active pool: global/topic Zipfs only cover `pool` experts (0 = all)
    double tail = 0.0;           // share of draws uniform over ALL experts (outside the pool)
    uint64_t seed = 1;
};

struct Phase {
    std::string name;
    int prefill = 0;   // tokens, in chunks
    int decode = 0;    // single-token steps
};

class Gen {
public:
    explicit Gen(const SynthParams& p) : p_(p), rng_(p.seed) {
        const int L = p.layers, E = p.experts;
        glob_.resize(size_t(L));
        topic_.resize(size_t(L));
        for (int l = 0; l < L; ++l) {
            std::vector<int> all(static_cast<size_t>(E));
            for (int i = 0; i < E; ++i) all[size_t(i)] = i;
            std::shuffle(all.begin(), all.end(), rng_);
            if (p.pool > 0 && p.pool < E) all.resize(size_t(p.pool));   // this layer's active pool
            glob_[size_t(l)] = zipf_cdf(all, p.alpha);
            topic_[size_t(l)].resize(size_t(p.topics));
            for (int t = 0; t < p.topics; ++t) topic_[size_t(l)][size_t(t)] = zipf_cdf(all, p.topic_alpha);
        }
        cur_ = 0;
        recent_ = {0};
    }

    // Emit `ph` into recs. Mark records separate phases.
    void emit(const Phase& ph, std::vector<Rec>& recs) {
        for (int t0 = 0; t0 < ph.prefill; t0 += p_.chunk) step(std::min(p_.chunk, ph.prefill - t0), p_.recall, recs);
        for (int d = 0; d < ph.decode; ++d) step(1, p_.recall_decode, recs);
    }

private:
    struct Cdf {
        std::vector<int> perm;
        std::vector<double> cdf;
    };
    Cdf zipf_cdf(const std::vector<int>& support, double a) {
        Cdf c;
        c.perm = support;
        std::shuffle(c.perm.begin(), c.perm.end(), rng_);
        const size_t E = c.perm.size();
        c.cdf.resize(E);
        double s = 0;
        for (size_t i = 0; i < E; ++i) c.cdf[i] = (s += 1.0 / std::pow(double(i + 1), a));
        for (double& x : c.cdf) x /= s;
        return c;
    }
    int draw(const Cdf& c) {
        const double u = uni_(rng_);
        const size_t i = size_t(std::lower_bound(c.cdf.begin(), c.cdf.end(), u) - c.cdf.begin());
        return c.perm[std::min(i, c.perm.size() - 1)];
    }
    int draw_mixed(int l) {
        if (p_.tail > 0 && uni_(rng_) < p_.tail) return int(rng_() % uint64_t(p_.experts));
        return uni_(rng_) < p_.topic_share ? draw(topic_[size_t(l)][size_t(cur_)]) : draw(glob_[size_t(l)]);
    }
    void route_token(std::vector<std::vector<int>>& sel) {   // sel[layer] = top_k distinct ids
        for (int l = 0; l < p_.layers; ++l) {
            std::vector<int>& s = sel[size_t(l)];
            s.clear();
            while (int(s.size()) < p_.top_k) {
                const int e = draw_mixed(l);
                if (std::find(s.begin(), s.end(), e) == s.end()) s.push_back(e);
            }
        }
        if (uni_(rng_) < p_.switch_p) {   // content switch
            if (uni_(rng_) < p_.revisit && recent_.size() > 1) {
                cur_ = recent_[size_t(rng_() % recent_.size())];
            } else {
                cur_ = int(rng_() % uint64_t(p_.topics));
            }
            recent_.erase(std::remove(recent_.begin(), recent_.end(), cur_), recent_.end());
            recent_.push_back(cur_);
            if (recent_.size() > 4) recent_.erase(recent_.begin());
        }
    }
    void step(int n, double recall, std::vector<Rec>& recs) {
        const int L = p_.layers;
        std::vector<std::vector<int>> sel(static_cast<size_t>(L));
        std::vector<std::set<int>> uni(static_cast<size_t>(L)), pred(static_cast<size_t>(L));
        for (int t = 0; t < n; ++t) {
            route_token(sel);
            for (int l = 0; l < L; ++l)
                for (int e : sel[size_t(l)]) {
                    uni[size_t(l)].insert(e);
                    // lookahead router: right with prob `recall`, else a plausible wrong expert
                    pred[size_t(l)].insert(uni_(rng_) < recall ? e : draw_mixed(l));
                }
        }
        for (int l = 0; l < L; ++l) {
            // model.cpp: sync_to retires the previous layer's pins before this layer's wave
            for (int e : prev_pins_) recs.push_back({at::Release, 0, uint16_t(prev_layer_), uint32_t(e)});
            prev_pins_.clear();
            recs.push_back({at::WaveBegin, 0, uint16_t(l), uint32_t(uni[size_t(l)].size())});
            for (int e : uni[size_t(l)]) recs.push_back({at::Id, 0, uint16_t(l), uint32_t(e)});
            if (l + 1 < L) {   // no cross-chunk lookahead for the first MoE layer (as in model.cpp)
                recs.push_back({at::Prefetch, 0, uint16_t(l + 1), uint32_t(pred[size_t(l + 1)].size())});
                for (int e : pred[size_t(l + 1)]) recs.push_back({at::Id, 0, uint16_t(l + 1), uint32_t(e)});
            }
            recs.push_back({at::WaveFinish, 0, uint16_t(l), 0});
            recs.push_back({at::EndLayer, 0, uint16_t(l), 0});
            prev_pins_.assign(uni[size_t(l)].begin(), uni[size_t(l)].end());
            prev_layer_ = l;
        }
    }

    SynthParams p_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uni_{0.0, 1.0};
    std::vector<Cdf> glob_;
    std::vector<std::vector<Cdf>> topic_;
    int cur_ = 0;
    std::vector<int> recent_;
    std::vector<int> prev_pins_;
    int prev_layer_ = 0;
};

// Named workloads. Each phase ends with a Mark so per-phase deltas can be reported.
std::vector<Phase> workload(const std::string& name) {
    if (name == "prefill") return {{"prefill8k", 8192, 0}};   // parent bench shape: cold 8K prefill (+8 decode)
    if (name == "decode") return {{"prefill4k", 4096, 0}, {"decode", 0, 1024}};
    if (name == "agentic") {
        // agentic turns: new prompt tail + short answer; content types revisited across turns
        std::vector<Phase> ph;
        const int tails[] = {6144, 1024, 3072, 512, 2048, 4096, 768, 2560};
        for (int i = 0; i < 8; ++i) {
            ph.push_back({"turn" + std::to_string(i) + ".prefill", tails[i], 0});
            ph.push_back({"turn" + std::to_string(i) + ".decode", 0, 192});
        }
        return ph;
    }
    throw std::runtime_error("unknown --synth workload '" + name + "' (prefill | decode | agentic)");
}

// ---- CLI -------------------------------------------------------------------------------------
std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t b = 0;
    for (;;) {
        const size_t e = s.find(sep, b);
        out.push_back(s.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

PolicySpec parse_policy(const std::string& s) {
    PolicySpec p;
    const auto parts = split(s, ':');
    if (!parse_arena_policy(parts[0], &p.policy)) throw std::runtime_error("bad policy " + s);
    if (parts.size() > 1) p.frac = std::stod(parts[1]);
    p.name = parts[0] == "lru" ? "lru" : "slru:" + (parts.size() > 1 ? parts[1] : std::string("0.8"));
    return p;
}

void usage() {
    std::fprintf(stderr,
                 "usage: arena_policy_sim (--trace FILE | --synth prefill|decode|agentic) [options]\n"
                 "  --slots N,N,...        arena capacities in slots (default 7067,8448,10000,12000)\n"
                 "  --policies P,P,...     lru | slru[:protected_fraction] (default lru,slru:0.5,slru:0.67,slru:0.8)\n"
                 "  --no-demote            replay with demote_unused_prefetch off (default on, as the CLI)\n"
                 "  --no-prefetch          ignore prefetch/request records (demand-only replay)\n"
                 "  --opt                  also report Belady-MIN demand-only misses (lower bound)\n"
                 "  --preset cal-a|cal-b|zipf  synthetic routing fitted to the real 22-32 GiB LRU curve (zipf = defaults)\n"
                 "  --seed N  --alpha A  --topics N  --topic-alpha A  --topic-share F  --switch P  --revisit F\n"
                 "  --recall F  --recall-decode F  --layers N  --experts N  --topk N  --chunk N  --pool N  --tail F  (synthetic knobs)\n"
                 "  --emit-trace FILE      write the synthetic trace in the arena trace format\n"
                 "  --phases               per-phase rows (decode / agentic workloads)\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string trace, synth;
        std::vector<size_t> caps = {7067, 8448, 10000, 12000};
        std::vector<PolicySpec> pols = {parse_policy("lru"), parse_policy("slru:0.5"), parse_policy("slru:0.67"), parse_policy("slru:0.8")};
        bool demote = true, with_pf = true, opt = false, phases = false;
        std::string emit;
        SynthParams sp;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--trace") trace = val();
            else if (a == "--synth") synth = val();
            else if (a == "--slots") {
                caps.clear();
                for (const auto& x : split(val(), ',')) caps.push_back(size_t(std::stoull(x)));
            } else if (a == "--policies") {
                pols.clear();
                for (const auto& x : split(val(), ',')) pols.push_back(parse_policy(x));
            } else if (a == "--no-demote") demote = false;
            else if (a == "--no-prefetch") with_pf = false;
            else if (a == "--opt") opt = true;
            else if (a == "--phases") phases = true;
            else if (a == "--emit-trace") emit = val();
            else if (a == "--preset") {
                // Fits of the real-weight LRU bench curve (22/26/32 GiB, 8K real-text prompt) by
                // tools/arena_sim_calibrate.py; later knobs override. REPORT-perf-arena-slru.md §4.
                const std::string v = val();
                if (v == "cal-a") {
                    sp.alpha = 1.19, sp.topic_alpha = 1.626, sp.topic_share = 0.876, sp.switch_p = 0.00054;
                    sp.revisit = 0.515, sp.topics = 27, sp.recall = 0.707, sp.pool = 412, sp.tail = 0.005;
                } else if (v == "cal-b") {
                    sp.alpha = 1.23, sp.topic_alpha = 1.619, sp.topic_share = 0.704, sp.switch_p = 0.00201;
                    sp.revisit = 0.762, sp.topics = 21, sp.recall = 0.703, sp.pool = 329, sp.tail = 0.023;
                } else if (v != "zipf") {
                    throw std::runtime_error("--preset must be cal-a, cal-b or zipf (the uncalibrated defaults)");
                }
            } else if (a == "--seed") sp.seed = std::stoull(val());
            else if (a == "--alpha") sp.alpha = std::stod(val());
            else if (a == "--topics") sp.topics = std::stoi(val());
            else if (a == "--topic-alpha") sp.topic_alpha = std::stod(val());
            else if (a == "--topic-share") sp.topic_share = std::stod(val());
            else if (a == "--switch") sp.switch_p = std::stod(val());
            else if (a == "--revisit") sp.revisit = std::stod(val());
            else if (a == "--recall") sp.recall = std::stod(val());
            else if (a == "--recall-decode") sp.recall_decode = std::stod(val());
            else if (a == "--layers") sp.layers = std::stoi(val());
            else if (a == "--experts") sp.experts = std::stoi(val());
            else if (a == "--topk") sp.top_k = std::stoi(val());
            else if (a == "--chunk") sp.chunk = std::stoi(val());
            else if (a == "--pool") sp.pool = std::stoi(val());
            else if (a == "--tail") sp.tail = std::stod(val());
            else if (a == "-h" || a == "--help") {
                usage();
                return 0;
            } else throw std::runtime_error("unknown option " + a);
        }
        if (trace.empty() == synth.empty()) {
            usage();
            return 2;
        }
        std::vector<Rec> recs;
        std::vector<std::string> phase_names;
        if (!trace.empty()) {
            uint32_t ns = 0;
            recs = load_trace(trace, &ns);
            std::printf("# trace %s: %zu records, recorded with %u slots\n", trace.c_str(), recs.size(), ns);
            phase_names = {"all"};
        } else {
            Gen g(sp);
            for (const Phase& ph : workload(synth)) {
                g.emit(ph, recs);
                recs.push_back({kMark, 0, 0, uint32_t(phase_names.size())});
                phase_names.push_back(ph.name);
            }
            std::printf("# synth %s: %zu records; layers %d experts %d top_k %d chunk %d alpha %.2f topics %d "
                        "topic_alpha %.2f share %.2f switch %.4f revisit %.2f recall %.2f/%.2f pool %d tail %.3f seed %llu\n",
                        synth.c_str(), recs.size(), sp.layers, sp.experts, sp.top_k, sp.chunk, sp.alpha, sp.topics,
                        sp.topic_alpha, sp.topic_share, sp.switch_p, sp.revisit, sp.recall, sp.recall_decode,
                        sp.pool, sp.tail, (unsigned long long)sp.seed);
            if (!emit.empty()) save_trace(emit, recs, uint32_t(caps.empty() ? 0 : caps[0]));
        }
        {   // shape of the trace: mean wave (union) and prefetch list sizes, distinct experts
            uint64_t nw = 0, sw = 0, np = 0, spf = 0;
            std::set<uint64_t> keys;
            for (size_t i = 0; i < recs.size(); ++i) {
                const Rec& r = recs[i];
                if (r.op == at::WaveBegin || r.op == at::Prefetch || r.op == at::Request) {
                    (r.op == at::WaveBegin ? nw : np) += 1;
                    (r.op == at::WaveBegin ? sw : spf) += r.arg;
                    for (uint32_t k = 0; k < r.arg && i + 1 + k < recs.size(); ++k) keys.insert(key_of(r.layer, int(recs[i + 1 + k].arg)));
                    i += r.arg;
                } else if (r.op == at::Fetch || r.op == at::TryFetch) {
                    keys.insert(key_of(r.layer, int(r.arg)));
                }
            }
            std::printf("# waves %llu (mean union %.1f), prefetch/request lists %llu (mean %.1f), distinct experts %zu\n",
                        (unsigned long long)nw, nw ? double(sw) / double(nw) : 0.0, (unsigned long long)np,
                        np ? double(spf) / double(np) : 0.0, keys.size());
        }
        std::printf("# demote_unused_prefetch %s, prefetch records %s\n", demote ? "on" : "off", with_pf ? "replayed" : "ignored");
        std::printf("| slots | policy | phase | misses | hits | hit %% | reads (miss+pf) | pf issued | pf wasted | evictions | promo | demo | exhausted | Δmiss vs 1st | Δreads vs 1st |\n");
        std::printf("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        bool inv_ok = true;
        auto sub = [](ArenaStats d, const ArenaStats& p0) {
            d.misses -= p0.misses;
            d.hits -= p0.hits;
            d.prefetch_issued -= p0.prefetch_issued;
            d.prefetch_wasted -= p0.prefetch_wasted;
            d.evictions -= p0.evictions;
            d.seg_promotions -= p0.seg_promotions;
            d.seg_demotions -= p0.seg_demotions;
            d.exhausted -= p0.exhausted;
            return d;
        };
        for (size_t cap : caps) {
            std::vector<ArenaStats> base_rows;   // rows of the first policy (the Δ baseline)
            for (size_t pi = 0; pi < pols.size(); ++pi) {
                const PolicySpec& ps = pols[pi];
                ReplayResult rr = replay(recs, cap, ps, demote, with_pf);
                if (!rr.invariants.empty()) {
                    inv_ok = false;
                    std::fprintf(stderr, "INVARIANT %s @%zu: %s\n", ps.name.c_str(), cap, rr.invariants.c_str());
                }
                // rows: one per phase (with --phases; deltas between Marks), then the total
                std::vector<std::pair<std::string, ArenaStats>> rows;
                if (phases)
                    for (size_t k = 0; k + 1 < rr.phase_end.size() && k < phase_names.size(); ++k)
                        rows.push_back({phase_names[k], sub(rr.phase_end[k], k ? rr.phase_end[k - 1] : ArenaStats{})});
                rows.push_back({"total", rr.phase_end.back()});
                if (pi == 0)
                    for (const auto& r : rows) base_rows.push_back(r.second);
                for (size_t k = 0; k < rows.size(); ++k) {
                    const ArenaStats& d = rows[k].second;
                    const ArenaStats& b0 = base_rows[std::min(k, base_rows.size() - 1)];
                    const uint64_t acc = d.hits + d.misses, reads = d.misses + d.prefetch_issued;
                    const uint64_t breads = b0.misses + b0.prefetch_issued;
                    char dm[32] = "", dr[32] = "";
                    if (pi > 0) {
                        std::snprintf(dm, sizeof dm, "%+.1f%%", b0.misses ? 100.0 * (double(d.misses) - double(b0.misses)) / double(b0.misses) : 0.0);
                        std::snprintf(dr, sizeof dr, "%+.1f%%", breads ? 100.0 * (double(reads) - double(breads)) / double(breads) : 0.0);
                    }
                    std::printf("| %zu | %s | %s | %llu | %llu | %.2f | %llu | %llu | %llu | %llu | %llu | %llu | %llu | %s | %s |\n", cap,
                                ps.name.c_str(), rows[k].first.c_str(), (unsigned long long)d.misses, (unsigned long long)d.hits,
                                acc ? 100.0 * double(d.hits) / double(acc) : 0.0, (unsigned long long)reads,
                                (unsigned long long)d.prefetch_issued, (unsigned long long)d.prefetch_wasted,
                                (unsigned long long)d.evictions, (unsigned long long)d.seg_promotions,
                                (unsigned long long)d.seg_demotions, (unsigned long long)d.exhausted, dm, dr);
                }
            }
            if (opt) {
                const std::vector<uint64_t> m = belady_misses(recs, cap);
                std::printf("| %zu | opt (demand-only bound) | total | %llu | | | | | | | | | | | |\n", cap, (unsigned long long)m.back());
            }
        }
        if (!inv_ok) return 1;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arena_policy_sim: %s\n", e.what());
        return 2;
    }
}
