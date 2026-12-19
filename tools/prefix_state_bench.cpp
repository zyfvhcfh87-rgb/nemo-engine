// Synthetic real-scale timing of the prefix-state file (perf-prefix-persist, item 7c).
// Builds the region list of ONE slot with the released checkpoint's cache geometry (8 DSA layers
// x K/V 264 B rows = 4,224 B/token, 8 indexer layers x (128 + 4) B = 1,056 B/token, GDP slot
// 31,653,888 B live + the same for the rollback snapshot, optional MTP rows 660 B/token, last
// hidden 4,096 f32) filled with random bytes, then times write_prefix_state + open + read_state
// to a scratch path. No model, no weights.
//
//   clang++ -std=c++17 -O2 -Isrc tools/prefix_state_bench.cpp src/core/prefix_state.cpp -o build/prefix_state_bench
//   build/prefix_state_bench build/pp-bench/state.bin 100000 [mtp 0|1] [reps]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/prefix_state.hpp"

using namespace nemo;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: prefix_state_bench PATH TOKENS [mtp 0|1] [reps]\n");
        return 2;
    }
    const std::string path = argv[1];
    const int64_t T = std::atoll(argv[2]);
    const bool mtp = argc > 3 && std::atoi(argv[3]) != 0;
    const int reps = argc > 4 ? std::max(1, std::atoi(argv[4])) : 3;
    if (T <= 0 || T > (int64_t(1) << 22)) return 2;
    std::vector<uint64_t> sizes;
    sizes.push_back(4096 * 4);   // last hidden
    for (int l = 0; l < 8; ++l) sizes.insert(sizes.end(), {uint64_t(T) * 264, uint64_t(T) * 264});
    for (int l = 0; l < 8; ++l) sizes.insert(sizes.end(), {uint64_t(T) * 128, uint64_t(T) * 4});
    sizes.insert(sizes.end(), {31653888ull, 31653888ull});
    if (mtp) sizes.insert(sizes.end(), {uint64_t(T) * 264, uint64_t(T) * 264, uint64_t(T) * 128, uint64_t(T) * 4});
    std::vector<std::vector<uint8_t>> src;
    std::vector<ByteRegion> regions;
    uint64_t z = 88172645463325252ull, total = 0;
    for (uint64_t n : sizes) {
        src.emplace_back(size_t(n));
        uint64_t* w = reinterpret_cast<uint64_t*>(src.back().data());
        for (size_t i = 0; i < n / 8; ++i) {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            w[i] = z;
        }
        regions.push_back({src.back().data(), src.back().size()});
        total += n;
    }
    PrefixStateMeta meta;
    meta.capacity = int64_t(1) << 20;
    meta.vocab = 131072;
    meta.dim = 4096;
    meta.snap_len = T;
    meta.snap_logits.assign(meta.vocab, 0.5f);
    meta.ids.assign(size_t(T), 1000);
    meta.config = "bench\n";
    std::printf("tokens %lld  mtp %d  state %.1f MB (%.0f B/token + 2 x 31.65 MB GDP)\n", static_cast<long long>(T), int(mtp),
                double(total) / 1e6, double(total - 2 * 31653888ull - 4096 * 4) / double(T));
    std::vector<std::vector<uint8_t>> dst;
    std::vector<ByteRegion> dregions;
    for (uint64_t n : sizes) dst.emplace_back(size_t(n), 0);
    for (auto& d : dst) dregions.push_back({d.data(), d.size()});
    for (int r = 0; r < reps; ++r) {
        std::string err;
        PrefixIoStats ws, rs;
        if (!write_prefix_state(path, meta, regions, &err, &ws)) {
            std::fprintf(stderr, "write: %s\n", err.c_str());
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        PrefixStateReader rd;
        if (!rd.open(path, &err) || !rd.read_state(dregions, &err, &rs)) {
            std::fprintf(stderr, "read: %s\n", err.c_str());
            return 1;
        }
        const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool eq = [&] {
            for (size_t i = 0; i < src.size(); ++i)
                if (std::memcmp(src[i].data(), dst[i].data(), src[i].size()) != 0) return false;
            return true;
        }();
        std::printf("rep %d: file %.1f MB  write %.0f ms (%.2f GB/s, hash %.0f ms)  read+verify %.0f ms (%.2f GB/s, hash %.0f ms)  %s\n", r,
                    double(ws.bytes) / 1e6, ws.us / 1e3, double(ws.bytes) / ws.us / 1e3, ws.hash_us / 1e3, read_ms,
                    double(rs.bytes) / read_ms / 1e6, rs.hash_us / 1e3, eq ? "bytes equal" : "MISMATCH");
        if (!eq) return 1;
    }
    remove_prefix_state(path);
    return 0;
}
