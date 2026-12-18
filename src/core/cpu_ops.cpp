#include "core/cpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace nemo {
namespace ref {

namespace {
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint16_t load_u16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }
float load_f32le(const uint8_t* p) { uint32_t u = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; return from_bits(u); }
float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) { float v = std::ldexp(float(m), -24); return s ? -v : v; }
    if (e == 31) return from_bits(s | 0x7F800000u | (m << 13));
    return from_bits(s | ((e + 112) << 23) | (m << 13));
}
}  // namespace

// ---- dtype helpers -------------------------------------------------------------
float bf16_to_f32(uint16_t h) { return from_bits(uint32_t(h) << 16); }

uint16_t f32_to_bf16(float f) {
    uint32_t u = bits(f);
    if (std::isnan(f)) return uint16_t((u >> 16) | 0x40);
    u += 0x7FFF + ((u >> 16) & 1);
    return uint16_t(u >> 16);
}

float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

size_t dtype_size(const std::string& dt) {
    if (dt == "BF16" || dt == "F16") return 2;
    if (dt == "F32") return 4;
    if (dt == "U8" || dt == "I8" || dt == "F8_E4M3") return 1;
    throw std::invalid_argument("unsupported dtype " + dt);
}

std::vector<float> to_f32(const uint8_t* p, size_t n, const std::string& dt) {
    std::vector<float> out(n);
    if (dt == "BF16") for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(load_u16(p + 2 * i));
    else if (dt == "F16") for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(load_u16(p + 2 * i));
    else if (dt == "F32") for (size_t i = 0; i < n; ++i) out[i] = load_f32le(p + 4 * i);
    else throw std::invalid_argument("to_f32: unsupported dtype " + dt);
    return out;
}

void matvec(const uint8_t* W, const std::string& dt, int rows, int cols, const float* x, float* y) {
    if (dt == "BF16") {
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = W + size_t(r) * size_t(cols) * 2;
            float acc = 0.f;
            for (int c = 0; c < cols; ++c) acc += bf16_to_f32(load_u16(row + 2 * c)) * x[c];
            y[r] = acc;
        }
    } else if (dt == "F32") {
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = W + size_t(r) * size_t(cols) * 4;
            float acc = 0.f;
            for (int c = 0; c < cols; ++c) acc += load_f32le(row + 4 * c) * x[c];
            y[r] = acc;
        }
    } else {
        throw std::invalid_argument("matvec: unsupported dtype " + dt);
    }
}

WDType wdtype_of(const std::string& dt) {
    if (dt == "BF16") return WDType::BF16;
    if (dt == "F32") return WDType::F32;
    if (dt == "F8_E4M3") return WDType::F8E4M3;
    if (dt == "I8") return WDType::I8;
    throw std::invalid_argument("dense weight: unsupported dtype " + dt);
}

namespace {
struct Fp8Lut {
    float v[256];
    Fp8Lut() { for (int i = 0; i < 256; ++i) v[i] = fp8_e4m3_decode(uint8_t(i)); }
};
const Fp8Lut& fp8_lut() { static const Fp8Lut l; return l; }
}  // namespace

void matvec(const DenseW& W, const float* x, float* y) {
    if (W.dt == WDType::BF16) return matvec(W.p, "BF16", W.rows, W.cols, x, y);
    if (W.dt == WDType::F32) return matvec(W.p, "F32", W.rows, W.cols, x, y);
    if (!W.scale || W.s_rows <= 0 || W.s_cols <= 0 || W.rows % W.s_rows || W.cols % W.s_cols)
        throw std::invalid_argument("matvec: FP8/I8 weight needs a block scale dividing its shape");
    const int bm = W.rows / W.s_rows, bn = W.cols / W.s_cols;
    if (W.dt == WDType::I8) {
        for (int r = 0; r < W.rows; ++r) {
            const int8_t* row = reinterpret_cast<const int8_t*>(W.p) + size_t(r) * size_t(W.cols);
            const float* srow = W.scale + size_t(r / bm) * size_t(W.s_cols);
            float acc = 0.f;
            for (int c = 0; c < W.cols; ++c) acc += (float(row[c]) * srow[c / bn]) * x[c];
            y[r] = acc;
        }
        return;
    }
    const float* lut = fp8_lut().v;
    for (int r = 0; r < W.rows; ++r) {
        const uint8_t* row = W.p + size_t(r) * size_t(W.cols);
        const float* srow = W.scale + size_t(r / bm) * size_t(W.s_cols);
        float acc = 0.f;
        for (int c = 0; c < W.cols; ++c) acc += (lut[row[c]] * srow[c / bn]) * x[c];
        y[r] = acc;
    }
}

void quantize_i8_rows(const uint8_t* bf16, int rows, int cols, int group, int8_t* codes, float* scales, int threads) {
    if (rows <= 0 || cols <= 0 || group <= 0 || cols % group) throw std::invalid_argument("quantize_i8_rows: bad shape/group");
    const int ng = cols / group;
    auto run = [=](int r0, int r1) {
        for (int r = r0; r < r1; ++r)
            for (int g = 0; g < ng; ++g) {
                const size_t i0 = size_t(r) * size_t(cols) + size_t(g) * size_t(group);
                float amax = 0.f;
                for (int c = 0; c < group; ++c) amax = std::max(amax, std::fabs(bf16_to_f32(load_u16(bf16 + 2 * (i0 + size_t(c))))));
                const float s = amax / 127.f;
                scales[size_t(r) * size_t(ng) + size_t(g)] = s;
                for (int c = 0; c < group; ++c) {
                    const float w = bf16_to_f32(load_u16(bf16 + 2 * (i0 + size_t(c))));
                    const float q = s > 0.f ? std::nearbyint(w / s) : 0.f;   // default FP env: round half to even
                    codes[i0 + size_t(c)] = int8_t(std::min(127.f, std::max(-127.f, q)));
                }
            }
    };
    int nt = threads > 0 ? threads : int(std::max(1u, std::thread::hardware_concurrency()));
    nt = std::max(1, std::min(nt, rows / 1024 + 1));
    if (nt == 1) return run(0, rows);
    std::vector<std::thread> ts;
    const int per = (rows + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int r0 = t * per, r1 = std::min(rows, r0 + per);
        if (r0 < r1) ts.emplace_back(run, r0, r1);
    }
    for (std::thread& t : ts) t.join();
}

void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float r = float(1.0 / std::sqrt(ss / n + eps));
    for (int i = 0; i < n; ++i) out[i] = x[i] * r * (w ? w[i] : 1.f);
}

float sigmoid(float x) {
    const float e = std::exp(-std::fabs(x));
    return x >= 0 ? 1.f / (1.f + e) : e / (1.f + e);
}
float silu(float x) { return x * sigmoid(x); }
float softplus(float x) { return std::max(x, 0.f) + std::log1p(std::exp(-std::fabs(x))); }

// ---- fp8 e4m3fn ----------------------------------------------------------------
uint8_t fp8_e4m3_encode(float x) {
    const uint8_t sign = uint8_t((bits(x) >> 24) & 0x80);
    if (std::isnan(x)) return uint8_t(0x7F | sign);
    const float a = std::min(std::fabs(x), 448.f);
    if (a < 0.015625f) {  // 2^-6: subnormal, code = rint(|x| * 2^9), half-to-even
        return uint8_t(uint8_t(std::nearbyint(double(a) * 512.0)) | sign);
    }
    const uint64_t au = bits(a);
    const uint64_t r = (au + 0x7FFFF + ((au >> 20) & 1)) & ~uint64_t(0xFFFFF);
    const int64_t e = int64_t(r >> 23) - 127 + 7;
    const int64_t m = int64_t((r >> 20) & 7);
    return uint8_t(uint8_t((e << 3) | m) | sign);
}

float fp8_e4m3_decode(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0xF && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float mag = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.f + m / 8.f, e - 7);
    return s ? -mag : mag;
}

float pow2_scale(float amax, float floor) {
    amax = std::max(amax, floor);
    const float s = amax / 448.f;
    const uint64_t b = (uint64_t(bits(s)) + 0x7FFFFF) & 0x7F800000;
    return from_bits(uint32_t(b));
}

float quantize_group(const float* x, int n, uint8_t* codes, float floor) {
    float amax = 0.f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float s = pow2_scale(amax, floor);
    const float qs = s == 0.f ? 0.f : 1.f / s;
    for (int i = 0; i < n; ++i) {
        const float y = std::min(std::max(x[i] * qs, -448.f), 448.f);
        codes[i] = fp8_e4m3_encode(y);
    }
    return s;
}

// ---- MXFP4 ---------------------------------------------------------------------
float e2m1_decode(uint8_t c) {
    static const float lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                  -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return lut[c & 0xF];
}
float e8m0_to_f32(uint8_t s) {
    if (s == 0xFF) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.f, int(s) - 127);
}

void mxfp4_matvec(const uint8_t* packed, const uint8_t* scales, int N, int K, const float* x, float* y) {
    if (K % 32) throw std::invalid_argument("mxfp4_matvec: K % 32 != 0");
    const int nb = K / 32;
    for (int n = 0; n < N; ++n) {
        const uint8_t* row = packed + size_t(n) * size_t(K / 2);
        float acc = 0.f;
        for (int b = 0; b < nb; ++b) {
            float part = 0.f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = row[b * 16 + j];
                part += e2m1_decode(byte & 0xF) * x[b * 32 + 2 * j];
                part += e2m1_decode(byte >> 4) * x[b * 32 + 2 * j + 1];
            }
            acc += part * e8m0_to_f32(scales[size_t(n) * size_t(nb) + size_t(b)]);
        }
        y[n] = acc;
    }
}

// ---- GDP -----------------------------------------------------------------------
namespace {
// Causal depthwise conv (kernel K) + SiLU for one token; state rows = previous K-1
// inputs, oldest first. Updates the state in place.
void conv_token(const float* x, const float* w, float* state, int C, int K, float* y) {
    for (int c = 0; c < C; ++c) {
        float acc = 0.f;
        for (int i = 0; i < K - 1; ++i) acc += state[size_t(i) * C + c] * w[size_t(c) * K + i];
        acc += x[c] * w[size_t(c) * K + (K - 1)];
        y[c] = silu(acc);
    }
    for (int i = 0; i + 1 < K - 1; ++i)
        std::memcpy(state + size_t(i) * C, state + size_t(i + 1) * C, size_t(C) * 4);
    if (K > 1) std::memcpy(state + size_t(K - 2) * C, x, size_t(C) * 4);
}
void l2norm(float* v, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += double(v[i]) * v[i];
    const float r = float(1.0 / std::sqrt(ss + eps));
    for (int i = 0; i < n; ++i) v[i] *= r;
}
}  // namespace

float gdp_log_decay(const GdpParams& p, int h, float a) {
    const float g = -std::exp(p.A_log[size_t(h)]) * softplus(a + p.dt_bias[size_t(h)]);
    return p.has_lower_bound ? std::max(g, p.lower_bound) : g;
}

void gdp_core_token(const GdpDims& d, const GdpParams& p, const float* qp, const float* kp,
                    const float* vp, const float* bp, const float* ap, const float* zp,
                    GdpState st, float* y) {
    std::vector<float> q(size_t(d.cq())), k(size_t(d.ck())), v(size_t(d.cv()));
    conv_token(qp, p.q_conv.data(), st.conv_q, d.cq(), d.KCONV, q.data());
    conv_token(kp, p.k_conv.data(), st.conv_k, d.ck(), d.KCONV, k.data());
    conv_token(vp, p.v_conv.data(), st.conv_v, d.cv(), d.KCONV, v.data());
    const float qscale = 1.f / std::sqrt(float(d.DK));
    std::vector<float> u(static_cast<size_t>(d.DV)), o(size_t(d.H) * d.DV);
    for (int h = 0; h < d.H; ++h) {
        float* qh = q.data() + size_t(h) * d.DK;
        l2norm(qh, d.DK, p.l2_eps);
        for (int i = 0; i < d.DK; ++i) qh[i] *= qscale;
        // native (h n d): channel of (head h, step j, dim i) = (h*NH + j)*D + i
        const float g = gdp_log_decay(p, h, ap[h]);
        const float alpha = std::exp(g);
        float* S = st.S + size_t(h) * d.DK * d.DV;
        for (int i = 0; i < d.DK * d.DV; ++i) S[i] *= alpha;          // decay once, before the steps
        for (int j = 0; j < d.NH; ++j) {
            float* kj = k.data() + size_t(h * d.NH + j) * d.DK;
            const float* vj = v.data() + size_t(h * d.NH + j) * d.DV;
            l2norm(kj, d.DK, p.l2_eps);
            const float beta = sigmoid(bp[h * d.NH + j]);                // (h n) order
            for (int c = 0; c < d.DV; ++c) {
                float acc = 0.f;
                for (int i = 0; i < d.DK; ++i) acc += S[size_t(i) * d.DV + c] * kj[i];
                u[size_t(c)] = acc;                                      // S^T k
            }
            for (int i = 0; i < d.DK; ++i)
                for (int c = 0; c < d.DV; ++c)
                    S[size_t(i) * d.DV + c] += beta * kj[i] * (vj[c] - u[size_t(c)]);
        }
        for (int c = 0; c < d.DV; ++c) {
            float acc = 0.f;
            for (int i = 0; i < d.DK; ++i) acc += S[size_t(i) * d.DV + c] * qh[i];
            o[size_t(h) * d.DV + c] = acc;                               // o = S^T q
        }
    }
    // mamba2 gate: y = RMSNorm_{group DV}(o * silu(z)) * o_norm
    for (int h = 0; h < d.H; ++h) {
        float* g = o.data() + size_t(h) * d.DV;
        for (int c = 0; c < d.DV; ++c) g[c] *= silu(zp[h * d.DV + c]);
        rmsnorm(g, p.o_norm.data() + size_t(h) * d.DV, d.DV, p.norm_eps, y + size_t(h) * d.DV);
    }
}

// ---- DSA -----------------------------------------------------------------------
void kv_plane_encode(const DsaDims& d, const float* x, uint8_t* row, float floor) {
    for (int g = 0; g < d.kv_groups(); ++g) {
        const float s = quantize_group(x + g * d.group, d.group, row + g * d.group, floor);
        std::memcpy(row + d.HD + 4 * g, &s, 4);
    }
}

void kv_plane_decode(const DsaDims& d, const uint8_t* row, float* out) {
    for (int g = 0; g < d.kv_groups(); ++g) {
        float s;
        std::memcpy(&s, row + d.HD + 4 * g, 4);
        for (int i = 0; i < d.group; ++i) out[g * d.group + i] = fp8_e4m3_decode(row[g * d.group + i]) * s;
    }
}

void indexer_k_encode(const DsaDims& d, const float* k_raw, const float* ln_w, const float* ln_b,
                      float eps, uint8_t* codes, float* scale) {
    double mu = 0, var = 0;
    for (int i = 0; i < d.DI; ++i) mu += k_raw[i];
    mu /= d.DI;
    for (int i = 0; i < d.DI; ++i) var += (k_raw[i] - mu) * (k_raw[i] - mu);
    var /= d.DI;
    std::vector<float> k(static_cast<size_t>(d.DI));
    for (int i = 0; i < d.DI; ++i)
        k[size_t(i)] = bf16_round(float((k_raw[i] - mu) / std::sqrt(var + eps) * ln_w[i] + ln_b[i]));
    *scale = quantize_group(k.data(), d.DI, codes);
}

void indexer_q_quant(const DsaDims& d, const float* q, const float* w, float* q8, float* wp) {
    const float ws = float(std::pow(double(d.DI), -0.5) * std::pow(double(d.HI), -0.5));
    std::vector<uint8_t> codes(static_cast<size_t>(d.DI));
    for (int h = 0; h < d.HI; ++h) {
        const float s = quantize_group(q + h * d.DI, d.DI, codes.data());
        for (int i = 0; i < d.DI; ++i) q8[h * d.DI + i] = fp8_e4m3_decode(codes[size_t(i)]);
        wp[h] = float(w[h] * s) * ws;
    }
}

void indexer_scores(const DsaDims& d, const float* q8, const float* wp, const uint8_t* key_rows,
                    const float* key_scales, int64_t t, std::vector<double>& out) {
    out.assign(size_t(t + 1), 0.0);
    for (int64_t s = 0; s <= t; ++s) {
        const uint8_t* kr = key_rows + size_t(s) * size_t(d.DI);
        double logit = 0;
        for (int h = 0; h < d.HI; ++h) {
            double dot = 0;
            for (int i = 0; i < d.DI; ++i) dot += double(q8[h * d.DI + i]) * double(fp8_e4m3_decode(kr[i]));
            dot *= double(key_scales[s]);
            logit += std::max(dot, 0.0) * double(wp[h]);
        }
        out[size_t(s)] = logit;
    }
}

void topk_select(const std::vector<double>& scores, int64_t n, int k, std::vector<int32_t>& out) {
    out.assign(size_t(k), -1);
    if (n <= k) {
        for (int64_t i = 0; i < n; ++i) out[size_t(i)] = int32_t(i);
        return;
    }
    std::vector<int32_t> idx(static_cast<size_t>(n));
    std::iota(idx.begin(), idx.end(), 0);
    auto key = [&](int32_t i) { double x = scores[size_t(i)]; return std::isnan(x) ? std::numeric_limits<double>::infinity() : x + 0.0; };
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        const bool na = std::isnan(scores[size_t(a)]), nb = std::isnan(scores[size_t(b)]);
        if (na != nb) return na;
        const double ka = key(a), kb = key(b);
        if (ka != kb) return ka > kb;
        return a < b;
    });
    std::sort(idx.begin(), idx.begin() + k);
    std::copy(idx.begin(), idx.begin() + k, out.begin());
}

void sparse_mqa(const DsaDims& d, const float* q, const uint8_t* k_rows, const uint8_t* v_rows,
                size_t row_bytes, const std::vector<int32_t>& idx, int64_t t, float* out) {
    std::vector<int32_t> sel;
    for (int32_t i : idx)
        if (i >= 0 && i <= t) sel.push_back(i);
    std::fill(out, out + size_t(d.HQ) * d.HD, 0.f);
    if (sel.empty()) return;
    const size_t n = sel.size(), hd = size_t(d.HD);
    std::vector<float> kd(n * hd), vd(n * hd);
    for (size_t j = 0; j < n; ++j) {
        kv_plane_decode(d, k_rows + size_t(sel[j]) * row_bytes, kd.data() + j * hd);
        kv_plane_decode(d, v_rows + size_t(sel[j]) * row_bytes, vd.data() + j * hd);
    }
    const double sm = std::pow(double(d.HD), -0.5);
    std::vector<double> s(n), acc(hd);
    for (int h = 0; h < d.HQ; ++h) {
        const float* qh = q + size_t(h) * hd;
        double mx = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n; ++j) {
            double dot = 0;
            for (size_t i = 0; i < hd; ++i) dot += double(qh[i]) * double(kd[j * hd + i]);
            s[j] = dot * sm;
            mx = std::max(mx, s[j]);
        }
        double den = 0;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (size_t j = 0; j < n; ++j) {
            const double p = std::exp(s[j] - mx);
            den += p;
            for (size_t i = 0; i < hd; ++i) acc[i] += p * double(vd[j * hd + i]);
        }
        for (size_t i = 0; i < hd; ++i) out[size_t(h) * hd + i] = float(acc[i] / den);
    }
}

float ffn_act(float x, float c) {
    // ClampedReLU2 (fork nvidia/mlp.py:32-35): relu(c * tanh(x / c))^2, fp32.
    // c = params.squared_relu_tanh_clamp_scale; c <= 0 disables the clamp (plain relu^2).
    const float y = c > 0.f ? c * std::tanh(x / c) : x;
    const float r = std::max(y, 0.f);
    return r * r;
}

void ffn_dense(const uint8_t* w1, const uint8_t* w2, const std::string& dt, int n_in, int H, int n_out, float c,
               const float* x, float* y) {
    std::vector<float> h(static_cast<size_t>(H));
    matvec(w1, dt, H, n_in, x, h.data());
    for (float& v : h) v = ffn_act(v, c);
    matvec(w2, dt, n_out, H, h.data(), y);
}

void expert_mxfp4(const uint8_t* w1, const uint8_t* w1s, const uint8_t* w2, const uint8_t* w2s, int H, int L, float c,
                  const float* x, float* y) {
    std::vector<float> h(static_cast<size_t>(H));
    mxfp4_matvec(w1, w1s, H, L, x, h.data());
    for (float& v : h) v = ffn_act(v, c);
    mxfp4_matvec(w2, w2s, L, H, h.data(), y);
}

void wide_read_norm(const float* streams, const float* logit, int S, int D, const float* norm_w, float eps, float* out) {
    std::vector<float> mix(static_cast<size_t>(D), 0.f);
    for (int s = 0; s < S; ++s) {
        const float f = sigmoid(logit[s]);
        for (int d = 0; d < D; ++d) mix[size_t(d)] += f * streams[size_t(s) * D + d];
    }
    for (int d = 0; d < D; ++d) mix[size_t(d)] = bf16_round(mix[size_t(d)]);
    rmsnorm(mix.data(), norm_w, D, eps, out);
}

void wide_write(float* streams, const float* write_logit, const float* retention_logit, int S, int D, float max_forget,
                const float* u) {
    for (int s = 0; s < S; ++s) {
        const float w = 2.f * sigmoid(write_logit[s]);
        const float r = 1.f - max_forget * sigmoid(-retention_logit[s]);
        float* x = streams + size_t(s) * D;
        for (int d = 0; d < D; ++d) x[d] = x[d] * r + u[d] * w;
    }
}

void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* out) {
    double mu = 0, var = 0;
    for (int i = 0; i < n; ++i) mu += x[i];
    mu /= n;
    for (int i = 0; i < n; ++i) var += (x[i] - mu) * (x[i] - mu);
    var /= n;
    for (int i = 0; i < n; ++i) out[i] = float((x[i] - mu) / std::sqrt(var + eps) * w[i] + b[i]);
}

// ---- vision encoder ------------------------------------------------------------
void rope_pairs(const float* cs, int pairs, float* x) {
    for (int p = 0; p < pairs; ++p) {
        const float c = cs[2 * p], s = cs[2 * p + 1];
        const float x0 = x[2 * p], x1 = x[2 * p + 1];
        x[2 * p] = x0 * c - x1 * s;
        x[2 * p + 1] = x0 * s + x1 * c;
    }
}

void attention_row(const float* q, const float* k, const float* v, int nk, int head_dim, size_t stride, float scale,
                   float* out) {
    std::vector<float> s(static_cast<size_t>(nk > 0 ? nk : 0));
    float m = -INFINITY;
    for (int j = 0; j < nk; ++j) {
        const float* kj = k + size_t(j) * stride;
        float d = 0.f;
        for (int i = 0; i < head_dim; ++i) d += q[i] * kj[i];
        s[size_t(j)] = d * scale;
        m = std::max(m, s[size_t(j)]);
    }
    std::vector<double> acc(static_cast<size_t>(head_dim), 0.0);
    double l = 0;
    for (int j = 0; j < nk; ++j) {
        const double e = std::exp(double(s[size_t(j)]) - double(m));
        l += e;
        const float* vj = v + size_t(j) * stride;
        for (int i = 0; i < head_dim; ++i) acc[size_t(i)] += e * double(vj[i]);
    }
    for (int i = 0; i < head_dim; ++i) out[i] = nk > 0 ? float(acc[size_t(i)] / l) : 0.f;
}

float gelu_tanh(float x) {
    const double d = x;
    return float(0.5 * d * (1.0 + std::tanh(0.7978845608028654 * (d + 0.044715 * d * d * d))));
}

}  // namespace ref
}  // namespace nemo
