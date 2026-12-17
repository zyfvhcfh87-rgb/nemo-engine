// Structural self-test for WeightStore. Reads only the manifest and a few KB-MB
// of tensor bytes via mmap (no model weights committed to RAM/GPU).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/weights.hpp"

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); std::exit(1); } \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_weights <weights-dir>\n"); return 2; }
    nemo::WeightStore store(argv[1]);

    // Manifest sanity.
    CHECK(store.tensors().size() == 60861);
    CHECK(store.dense_bytes() > 13e9 && store.dense_bytes() < 14e9);
    CHECK(store.experts_bytes() > 49e9 && store.experts_bytes() < 50e9);

    // 64B alignment of every tensor offset.
    for (const auto& [name, t] : store.tensors()) {
        if (t.off % 64 != 0) { std::fprintf(stderr, "misaligned: %s off=%llu\n", name.c_str(), (unsigned long long)t.off); return 1; }
    }

    // Expert ranges: contiguous, inside experts.bin, and covering their 4 tensors.
    const nemo::TensorMeta* w1 = store.tensor("layers.12.experts.0.w1.weight");
    const nemo::TensorMeta* w1s = store.tensor("layers.12.experts.0.w1.weight_scale");
    const nemo::TensorMeta* w2 = store.tensor("layers.12.experts.0.w2.weight");
    const nemo::TensorMeta* w2s = store.tensor("layers.12.experts.0.w2.weight_scale");
    CHECK(w1 && w1s && w2 && w2s);
    const nemo::ExpertRange* r = store.expert_range(12, 0);
    CHECK(r);
    CHECK(r->off == w1->off);
    CHECK(r->n >= w1->n + w1s->n + w2->n + w2s->n);
    // exact contiguity: each part starts at prev end padded to 64
    uint64_t cur = r->off;
    for (const nemo::TensorMeta* t : {w1, w1s, w2, w2s}) {
        CHECK(t->off >= cur);
        CHECK(t->off - cur <= 64);
        cur = t->off + t->n;
    }
    CHECK(cur <= r->off + r->n);

    // Read a few small tensors through the mapping and sanity-check content.
    const nemo::TensorMeta* norms = store.tensor("layers.0.attention_norm.weight");
    CHECK(norms && norms->n == 3072 * 2);  // BF16
    const uint8_t* p = store.data(*norms);
    CHECK(p);
    // BF16 norms cluster around 1.0: exponent byte 0x3F for values in [0.5,1), 0x40 for [1,2)
    int plausible = 0;
    for (size_t i = 1; i < norms->n; i += 2)
        if (p[i] == 0x3F || p[i] == 0x40) plausible++;
    CHECK(plausible > norms->n / 4);

    const nemo::TensorMeta* rb = store.tensor("layers.12.router_biases");
    CHECK(rb && rb->n == 512 * 4);

    // One expert's first tensor readable end-to-end (1.5 MB read, page-cache only).
    const uint8_t* e0 = store.data(*w1);
    CHECK(e0);
    CHECK(e0[0] != 0 || e0[1] != 0 || e0[2] != 0);

    std::printf("OK: %zu tensors, dense %.2f GB, experts %.2f GB, %zu expert ranges\n",
                store.tensors().size(), store.dense_bytes() / 1e9, store.experts_bytes() / 1e9,
                [&] { size_t c = 0; for (auto& [l, m] : store.expert_ranges()) c += m.size(); return c; }());
    return 0;
}