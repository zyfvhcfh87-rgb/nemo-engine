// Arena access-trace IO + replay (shared by tools/arena_policy_sim.cpp and
// tests/test_router_arena.cpp). Format: src/core/arena.hpp, namespace arena_trace.
// Replay drives a caller-built ExpertArena with the recorded calls, in order; at the recorded
// capacity / policy / config it reproduces the recording arena's counters exactly (tested).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/arena.hpp"

namespace nemo {
namespace arena_replay {

namespace at = arena_trace;
constexpr uint8_t kMark = 12;  // sim-only record: phase boundary (arg = phase id); never in arena traces

struct Rec {
    uint8_t op, flag;
    uint16_t layer;
    uint32_t arg;
};

inline uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

inline uint64_t key_of(int l, int e) { return uint64_t(uint32_t(l)) << 32 | uint32_t(e); }

inline std::vector<Rec> load_trace(const std::string& path, uint32_t* n_slots) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open trace " + path);
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    if (b.size() < at::kHeaderBytes || std::memcmp(b.data(), "NEMOAT01", 8) != 0) throw std::runtime_error("not an arena trace: " + path);
    if (rd32(b.data() + 8) != 1) throw std::runtime_error("unsupported trace version");
    if (n_slots) *n_slots = rd32(b.data() + 12);
    std::vector<Rec> r;
    const size_t nrec = (b.size() - at::kHeaderBytes) / at::kRecordBytes;   // a cut-short tail is dropped
    r.reserve(nrec);
    for (size_t i = 0; i < nrec; ++i) {
        const uint8_t* p = b.data() + at::kHeaderBytes + i * at::kRecordBytes;
        r.push_back({p[0], p[1], uint16_t(p[2] | p[3] << 8), rd32(p + 4)});
    }
    // Drop a list call whose Id records were cut off.
    for (size_t i = r.size(); i-- > 0;) {
        const uint8_t op = r[i].op;
        if (op == at::WaveBegin || op == at::Prefetch || op == at::Request || op == at::ScanLayer) {
            if (i + 1 + r[i].arg > r.size()) r.resize(i);
            break;
        }
    }
    return r;
}

inline void save_trace(const std::string& path, const std::vector<Rec>& recs, uint32_t n_slots) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    uint8_t h[at::kHeaderBytes] = {};
    std::memcpy(h, "NEMOAT01", 8);
    h[8] = 1;
    for (int i = 0; i < 4; ++i) h[12 + i] = uint8_t(n_slots >> (8 * i));
    std::fwrite(h, 1, sizeof h, f);
    for (const Rec& r : recs) {
        if (r.op == kMark) continue;
        const uint8_t p[8] = {r.op, r.flag, uint8_t(r.layer & 0xFF), uint8_t(r.layer >> 8),
                              uint8_t(r.arg), uint8_t(r.arg >> 8), uint8_t(r.arg >> 16), uint8_t(r.arg >> 24)};
        std::fwrite(p, 1, 8, f);
    }
    std::fclose(f);
}

struct Result {
    std::vector<ArenaStats> marks;        // stats at each kMark record, then at the end
    uint64_t extra_pins_dropped = 0;      // safety-net releases (see WaveBegin)
};

// Replays `recs` into `a`. with_prefetch=false ignores prefetch/request records (demand-only).
inline Result replay(const std::vector<Rec>& recs, ExpertArena& a, bool with_prefetch = true) {
    Result rr;
    std::unordered_map<uint64_t, int> held;   // pins this replay took (fetch pin / wave_finish)
    ExpertWave w;
    std::vector<int> ids;
    std::vector<const uint8_t*> ptrs;
    for (size_t i = 0; i < recs.size(); ++i) {
        const Rec& r = recs[i];
        const int L = r.layer;
        auto take_ids = [&] {
            ids.clear();
            for (uint32_t k = 0; k < r.arg && i + 1 < recs.size(); ++k) ids.push_back(int(recs[++i].arg));
        };
        switch (r.op) {
        case at::Fetch:
            if (a.fetch(L, int(r.arg), r.flag != 0) && r.flag) ++held[key_of(L, int(r.arg))];
            break;
        case at::TryFetch: a.try_fetch(L, int(r.arg)); break;
        case at::Release: {
            auto it = held.find(key_of(L, int(r.arg)));
            if (it != held.end() && it->second > 0) {
                a.release(L, int(r.arg));
                if (--it->second == 0) held.erase(it);
            }
            break;
        }
        case at::ReleaseAll:
            a.release_all();
            held.clear();
            break;
        case at::WaveBegin:
            take_ids();
            if (w.open) a.wave_abort(w);
            // Safety net for capacities other than the recorded one: model.cpp retires the pins of
            // earlier layers (sync_to) before a new layer's wave; drop any this replay still holds
            // (e.g. ids the recording had deferred and so never released). A no-op on a faithful
            // replay at the recorded capacity.
            for (auto it = held.begin(); it != held.end();) {
                if (int(it->first >> 32) != L) {
                    for (int k = 0; k < it->second; ++k) a.release(int(it->first >> 32), int(uint32_t(it->first)));
                    rr.extra_pins_dropped += uint64_t(it->second);
                    it = held.erase(it);
                } else {
                    ++it;
                }
            }
            a.wave_begin(L, ids, w);
            break;
        case at::WaveFinish:
            if (w.open && a.wave_finish(w, ptrs))
                for (int e : w.ids) ++held[key_of(w.layer, e)];
            break;
        case at::WaveAbort:
            if (w.open) a.wave_abort(w);
            break;
        case at::Prefetch:
            take_ids();
            if (with_prefetch) a.prefetch(L, ids);
            break;
        case at::Request:
            take_ids();
            if (with_prefetch) a.request(L, ids);
            break;
        case at::EndLayer: a.end_layer(L); break;
        case at::ScanLayer: {
            take_ids();
            std::vector<std::pair<int, uint32_t>> uses;
            for (int v : ids) uses.emplace_back(int(uint32_t(v) & 0xFFFF), uint32_t(v) >> 16);
            a.scan_layer(L, uses);
            break;
        }
        case at::ScanEnd: a.end_scan(); break;
        case kMark: rr.marks.push_back(a.stats()); break;
        default: break;   // stray Id / unknown op: ignore
        }
    }
    if (w.open) a.wave_abort(w);
    rr.marks.push_back(a.stats());
    return rr;
}

}  // namespace arena_replay
}  // namespace nemo
