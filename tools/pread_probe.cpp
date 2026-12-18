// pread_probe: latency of reading one expert-sized span (3,342,336 B) from experts.bin.
// Read-only (O_RDONLY); allocates ~64 MB. Run through tools/realrun_lock.sh so it does not
// overlap a real-weight nemo run. Build:
//   c++ -std=c++17 -O2 -pthread tools/pread_probe.cpp -o build/pread_probe
// Usage: build/pread_probe <experts.bin> [n_samples=64]
// Modes (each on fresh random span-aligned offsets, so mode B/C/D do not reuse A's pages):
//   A  1 thread, whole span per pread                              (current reader)
//   B  whole span, split into k chunks read by k threads in parallel (k = 2, 4, 8)
//   C  F_NOCACHE fd, whole span                                     (page cache bypassed)
//   D  re-read of A's spans (page-cache hot)
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

static const uint64_t kSpan = 3342336;

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool pread_all(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    uint64_t d = 0;
    while (d < n) {
        ssize_t r = ::pread(fd, dst + d, n - d, off_t(off + d));
        if (r <= 0) return false;
        d += uint64_t(r);
    }
    return true;
}

static void report(const char* name, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double s = 0;
    for (double x : v) s += x;
    std::printf("%-34s n=%3zu  p50 %7.0f us  p90 %7.0f us  mean %7.0f us  -> %5.2f GB/s per span\n", name, v.size(),
                v[v.size() / 2], v[v.size() * 9 / 10], s / double(v.size()), double(kSpan) / (v[v.size() / 2] * 1e3));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s experts.bin [n]\n", argv[0]);
        return 2;
    }
    const int n = argc > 2 ? std::atoi(argv[2]) : 64;
    int fd = ::open(argv[1], O_RDONLY);
    int fdn = ::open(argv[1], O_RDONLY);
    if (fd < 0 || fdn < 0) return 1;
    ::fcntl(fdn, F_NOCACHE, 1);
    const off_t size = ::lseek(fd, 0, SEEK_END);
    const uint64_t n_spans = uint64_t(size) / kSpan;
    std::mt19937_64 rng{static_cast<uint64_t>(now_us())};
    auto pick = [&] { return (rng() % n_spans) * kSpan; };
    uint8_t* buf = nullptr;
    if (posix_memalign(reinterpret_cast<void**>(&buf), 16384, kSpan * 8) != 0) return 1;
    std::fill(buf, buf + kSpan * 8, 1);  // commit pages: measure IO, not page faults

    std::vector<uint64_t> a_offs;
    std::vector<double> t;
    for (int i = 0; i < n; ++i) {
        const uint64_t off = pick();
        a_offs.push_back(off);
        double t0 = now_us();
        if (!pread_all(fd, buf, kSpan, off)) return 1;
        t.push_back(now_us() - t0);
    }
    report("A  1 thread whole span", t);
    for (int k : {2, 4, 8}) {
        t.clear();
        for (int i = 0; i < n; ++i) {
            const uint64_t off = pick(), chunk = (kSpan / uint64_t(k) + 16383) & ~uint64_t(16383);
            double t0 = now_us();
            std::vector<std::thread> th;
            for (int c = 0; c < k; ++c) {
                const uint64_t b = uint64_t(c) * chunk, e = std::min(kSpan, b + chunk);
                if (b >= e) break;
                th.emplace_back([&, b, e] { pread_all(fd, buf + b, e - b, off + b); });
            }
            for (auto& x : th) x.join();
            t.push_back(now_us() - t0);
        }
        char name[64];
        std::snprintf(name, sizeof name, "B  split %d threads", k);
        report(name, t);
    }
    t.clear();
    for (int i = 0; i < n; ++i) {
        const uint64_t off = pick();
        double t0 = now_us();
        if (!pread_all(fdn, buf, kSpan, off)) return 1;
        t.push_back(now_us() - t0);
    }
    report("C  F_NOCACHE whole span", t);
    t.clear();
    for (uint64_t off : a_offs) {
        double t0 = now_us();
        if (!pread_all(fd, buf, kSpan, off)) return 1;
        t.push_back(now_us() - t0);
    }
    report("D  re-read A's spans (cache-hot)", t);
    // E: 8 concurrent whole-span reads (one per thread) -- aggregate throughput.
    {
        const int q = 8, rounds = std::max(1, n / q);
        double t0 = now_us();
        for (int r = 0; r < rounds; ++r) {
            std::vector<std::thread> th;
            for (int c = 0; c < q; ++c) {
                const uint64_t off = pick();
                th.emplace_back([&, c, off] { pread_all(fd, buf + uint64_t(c) * kSpan, kSpan, off); });
            }
            for (auto& x : th) x.join();
        }
        const double us = now_us() - t0;
        std::printf("E  8 concurrent whole spans x %d rounds: %.2f GB/s aggregate\n", rounds,
                    double(kSpan) * q * rounds / (us * 1e3));
    }
    std::free(buf);
    return 0;
}
