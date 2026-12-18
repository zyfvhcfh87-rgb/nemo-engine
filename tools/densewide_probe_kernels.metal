// Probe-only kernels for tools/densewide_probe.mm (appended to backend_kernels.metal).

// Load-only ceiling: same grid / lane stride / loads as the wide kernels (1 row per
// simdgroup, uint4 per lane, scale per 16-code vector), no math.
kernel void probe_load_only(device const uint4* W [[buffer(0)]], device const float* S [[buffer(1)]],
                            device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows) return;
    const uint nv = p.cols / 16, bv = (p.cols / p.s_cols) / 16;
    device const uint4* w = W + ulong(row) * nv;
    device const float* srow = S + ulong(row / (p.rows / p.s_rows)) * p.s_cols;
    uint acc = 0;
    for (uint v = lane; v < nv; v += 32) {
        const uint4 q = w[v];
        acc += q.x ^ q.y ^ q.z ^ q.w;
        acc ^= as_type<uint>(srow[v / bv]);
    }
    const uint r = simd_sum(acc);
    if (lane == 0) Y[row] = float(r);
}

kernel void probe_empty(device float* Y [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    if (lane == 0 && Y[0] == 12345.0f) Y[1] = 1.0f;
}

// R rows per simdgroup sharing each x load (bitwise the 1-row kernels per output).
template <uint TB, uint R, bool F8>
inline void probe_rows(device const uint4* W, device const float* S, device const float4* X, device float* Y,
                       constant DenseParams& p, uint row0, uint t0, uint lane) {
    const uint nv = p.cols / 16, nx = p.cols / 4, nt = min(TB, p.n - t0), nr = min(R, p.rows - row0);
    const uint bm = p.rows / p.s_rows, bv = (p.cols / p.s_cols) / 16;
    device const uint4* w[R];
    device const float* srow[R];
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + min(r, nr - 1);
        w[r] = W + ulong(row) * nv;
        srow[r] = S + ulong(row / bm) * p.s_cols;
    }
    device const float4* x = X + ulong(t0) * nx;
    float acc[R][TB];
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) acc[r][t] = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        float4 a[R], b[R], c[R], d[R];
        float s[R];
        for (uint r = 0; r < R; ++r) {
            const uint4 q = w[r][v];
            if (F8) {
                a[r] = fp8x4(q.x); b[r] = fp8x4(q.y); c[r] = fp8x4(q.z); d[r] = fp8x4(q.w);
                s[r] = srow[r][v / bv] * 256.0f;
            } else {
                a[r] = float4(as_type<char4>(q.x)); b[r] = float4(as_type<char4>(q.y));
                c[r] = float4(as_type<char4>(q.z)); d[r] = float4(as_type<char4>(q.w));
                s[r] = srow[r][v / bv];
            }
        }
        for (uint t = 0; t < TB; ++t)
            if (t < nt) {
                device const float4* xt = x + ulong(t) * nx + 4 * v;
                const float4 x0 = xt[0], x1 = xt[1], x2 = xt[2], x3 = xt[3];
                for (uint r = 0; r < R; ++r)
                    acc[r][t] = fma(s[r], dot(a[r], x0) + dot(b[r], x1) + dot(c[r], x2) + dot(d[r], x3), acc[r][t]);
            }
    }
    for (uint r = 0; r < R; ++r)
        for (uint t = 0; t < TB; ++t) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0 && r < nr && t < nt) Y[ulong(t0 + t) * p.rows + row0 + r] = v;
        }
}

#define PROBE_ROWS(NAME, R, F8)                                                                                     \
    kernel void NAME(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]],                  \
                     device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS) {             \
        const uint row0 = (tg.x * nsg + sg) * R, t0 = tg.y;                                                         \
        if (row0 >= p.rows || t0 >= p.n) return;                                                                    \
        probe_rows<1, R, F8>(W, scale, X, Y, p, row0, t0, lane);                                                    \
    }
PROBE_ROWS(probe_i8_r2, 2, false)
PROBE_ROWS(probe_i8_r4, 4, false)
PROBE_ROWS(probe_fp8_r2, 2, true)
PROBE_ROWS(probe_fp8_r4, 4, true)

// Grouped: several weights sharing X in one dispatch. Entry e covers threadgroups
// [tg0, tg0 + ceil(rows / (nsg * R))) of grid.x; byte offsets into the W / S buffers,
// float offset into Y. dt 0 = i8, 1 = fp8.
struct ProbeEntry { DenseParams p; uint dt; ulong w; ulong s; ulong y; uint tg0; uint pad; };
struct ProbeGroupParams { uint n_entries; };

template <uint R>
inline void probe_group(device const uchar* W, device const uchar* S, device const float4* X, device float* Y,
                        constant ProbeEntry* tab, constant ProbeGroupParams& gp, uint2 tg, uint sg, uint nsg, uint lane) {
    uint e = 0;
    while (e + 1 < gp.n_entries && tg.x >= tab[e + 1].tg0) ++e;
    constant ProbeEntry& E = tab[e];
    const uint row0 = ((tg.x - E.tg0) * nsg + sg) * R;
    if (row0 >= E.p.rows || tg.y >= E.p.n) return;
    device const uint4* w = reinterpret_cast<device const uint4*>(W + E.w);
    device const float* s = reinterpret_cast<device const float*>(S + E.s);
    if (E.dt == 1)
        probe_rows<1, R, true>(w, s, X, Y + E.y, E.p, row0, tg.y, lane);
    else
        probe_rows<1, R, false>(w, s, X, Y + E.y, E.p, row0, tg.y, lane);
}

#define PROBE_GROUP(NAME, R)                                                                                        \
    kernel void NAME(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],                      \
                     device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]],                           \
                     constant ProbeGroupParams& gp [[buffer(4)]], constant ProbeEntry* tab [[buffer(5)]],           \
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],         \
                     uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {            \
        probe_group<R>(W, S, X, Y, tab, gp, tg, sg, nsg, lane);                                                     \
    }
PROBE_GROUP(probe_group_r1, 1)
PROBE_GROUP(probe_group_r2, 2)

// Persistent grid: a fixed number of threadgroups; simdgroup g handles rows g, g + G, ...
// (G = all simdgroups of the grid). Same per-row code (bitwise).
kernel void probe_i8_persist(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                             device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS,
                             uint2 ntg [[threadgroups_per_grid]]) {
    const uint G = ntg.x * nsg;
    for (uint row = tg.x * nsg + sg; row < p.rows; row += G) i8_wide_row<1>(W, scale, X, Y, p, row, 0, lane);
}
kernel void probe_fp8_persist(device const uint4* W [[buffer(0)]], device const float* scale [[buffer(1)]],
                              device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS,
                              uint2 ntg [[threadgroups_per_grid]]) {
    const uint G = ntg.x * nsg;
    for (uint row = tg.x * nsg + sg; row < p.rows; row += G) fp8_wide_row<1>(W, scale, X, Y, p, row, 0, lane);
}
// grouped, persistent: global row space over the entries (tg0 = first global row of the entry)
kernel void probe_group_persist(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]],
                                device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]],
                                constant ProbeGroupParams& gp [[buffer(4)]], constant ProbeEntry* tab [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint2 ntg [[threadgroups_per_grid]]) {
    const uint G = ntg.x * nsg;
    const uint last = tab[gp.n_entries - 1].tg0 + tab[gp.n_entries - 1].p.rows;
    uint e = 0;
    for (uint gr = tg.x * nsg + sg; gr < last; gr += G) {
        while (e + 1 < gp.n_entries && gr >= tab[e + 1].tg0) ++e;
        constant ProbeEntry& E = tab[e];
        device const uint4* w = reinterpret_cast<device const uint4*>(W + E.w);
        device const float* s = reinterpret_cast<device const float*>(S + E.s);
        if (E.dt == 1)
            fp8_wide_row<1>(w, s, X, Y + E.y, E.p, gr - E.tg0, 0, lane);
        else
            i8_wide_row<1>(w, s, X, Y + E.y, E.p, gr - E.tg0, 0, lane);
    }
}

// Epilogue-fusion estimates (timing only): matvec + wide_write (S = 3) / + ffn_act in lane 0.
struct ProbeEp { uint S; uint D; float clamp; uint act; float w[3]; float r[3]; };
kernel void probe_i8_ep(device const uint4* W [[buffer(0)]], device const float* S [[buffer(1)]],
                        device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS,
                        constant ProbeEp& ep [[buffer(5)]], device float* ST [[buffer(6)]]) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows) return;
    const uint nv = p.cols / 16, nx = p.cols / 4, bv = (p.cols / p.s_cols) / 16;
    device const uint4* w = W + ulong(row) * nv;
    device const float* srow = S + ulong(row) * p.s_cols;
    float acc = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        const uint4 q = w[v];
        const float4 a = float4(as_type<char4>(q.x)), b = float4(as_type<char4>(q.y));
        const float4 c = float4(as_type<char4>(q.z)), d = float4(as_type<char4>(q.w));
        device const float4* xt = X + 4 * v;
        acc = fma(srow[v / bv], dot(a, xt[0]) + dot(b, xt[1]) + dot(c, xt[2]) + dot(d, xt[3]), acc);
    }
    float y = simd_sum(acc);
    if (lane == 0) {
        if (ep.act) { const float t = ep.clamp * tanh(y / ep.clamp); const float r = max(t, 0.0f); y = r * r; }
        Y[row] = y;
        for (uint s = 0; s < ep.S; ++s) { const ulong i = ulong(s) * ep.D + row; ST[i] = ST[i] * ep.r[s] + y * ep.w[s]; }
    }
}
kernel void probe_fp8_ep(device const uint4* W [[buffer(0)]], device const float* S [[buffer(1)]],
                         device const float4* X [[buffer(2)]], device float* Y [[buffer(3)]], DENSE_ARGS,
                         constant ProbeEp& ep [[buffer(5)]], device float* ST [[buffer(6)]]) {
    const uint row = tg.x * nsg + sg;
    if (row >= p.rows) return;
    const uint nv = p.cols / 16, nx = p.cols / 4, bv = (p.cols / p.s_cols) / 16;
    device const uint4* w = W + ulong(row) * nv;
    device const float* srow = S + ulong(row) * p.s_cols;
    float acc = 0.0f;
    for (uint v = lane; v < nv; v += 32) {
        const uint4 q = w[v];
        const float4 a = fp8x4(q.x), b = fp8x4(q.y), c = fp8x4(q.z), d = fp8x4(q.w);
        device const float4* xt = X + 4 * v;
        acc = fma(srow[v / bv] * 256.0f, dot(a, xt[0]) + dot(b, xt[1]) + dot(c, xt[2]) + dot(d, xt[3]), acc);
    }
    float y = simd_sum(acc);
    if (lane == 0) {
        if (ep.act) { const float t = ep.clamp * tanh(y / ep.clamp); const float r = max(t, 0.0f); y = r * r; }
        Y[row] = y;
        for (uint s = 0; s < ep.S; ++s) { const ulong i = ulong(s) * ep.D + row; ST[i] = ST[i] * ep.r[s] + y * ep.w[s]; }
    }
}
