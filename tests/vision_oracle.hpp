// Independent reference for the vision tower (vision round): a direct transcription of
// ref_pixtral.py in double precision, NATURAL patch order, explicit F.unfold gather with the
// stored (unpermuted) merging weight, cos/sin from double frequencies. It shares no code with
// src/core/vision.cpp beyond reading tensors through WeightStore, so it checks the engine's
// token reordering, merging-weight permutation, RoPE table and op wiring. Tests only;
// synthetic weights only.
#pragma once
#include <cmath>
#include <string>
#include <vector>

#include "core/cpu_ops.hpp"
#include "core/vision.hpp"
#include "core/weights.hpp"

namespace vision_oracle {

inline std::vector<double> tensor(const nemo::WeightStore& ws, const std::string& name) {
    const nemo::TensorMeta* t = ws.tensor(name);
    if (!t) throw std::runtime_error("oracle: missing " + name);
    size_t n = 1;
    for (int64_t s : t->shape) n *= size_t(s);
    const std::vector<float> f = nemo::ref::to_f32(ws.data(*t), n, t->dt);
    return std::vector<double>(f.begin(), f.end());
}

// y[n, rows] = x[n, cols] W^T, W [rows, cols]
inline std::vector<double> linear(const std::vector<double>& x, int n, const std::vector<double>& W, int rows, int cols) {
    std::vector<double> y(size_t(n) * size_t(rows), 0.0);
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int c = 0; c < cols; ++c) s += x[size_t(t) * size_t(cols) + size_t(c)] * W[size_t(r) * size_t(cols) + size_t(c)];
            y[size_t(t) * size_t(rows) + size_t(r)] = s;
        }
    return y;
}

inline std::vector<double> rmsnorm(const std::vector<double>& x, int n, int D, const std::vector<double>& w, double eps) {
    std::vector<double> y(x.size());
    for (int t = 0; t < n; ++t) {
        double ss = 0;
        for (int i = 0; i < D; ++i) ss += x[size_t(t) * size_t(D) + size_t(i)] * x[size_t(t) * size_t(D) + size_t(i)];
        const double r = 1.0 / std::sqrt(ss / D + eps);
        for (int i = 0; i < D; ++i) y[size_t(t) * size_t(D) + size_t(i)] = x[size_t(t) * size_t(D) + size_t(i)] * r * w[size_t(i)];
    }
    return y;
}

// patches [rows*cols, 3*p*p] (row-major grid) -> [(rows/s)*(cols/s), text dim]
inline std::vector<float> encode(const nemo::WeightStore& ws, const nemo::VisionParams& p, const float* patches, int rows,
                                 int cols) {
    const int H = p.hidden, hd = p.head_dim, nh = p.heads, I = p.intermediate, T = p.text_dim, PD = p.patch_dim();
    const int N = rows * cols, s = p.merge;
    std::vector<double> x(patches, patches + size_t(N) * size_t(PD));
    x = linear(x, N, tensor(ws, "vision_encoder.patch_conv.weight"), H, PD);
    x = rmsnorm(x, N, H, tensor(ws, "vision_encoder.ln_pre.weight"), 1e-5);
    // precompute_freqs_cis_2d: freqs = 1 / theta^(2i/hd); row pairs use freqs[::2], col pairs freqs[1::2]
    std::vector<double> ang(size_t(N) * size_t(hd / 2));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            for (int k = 0; k < hd / 2; ++k) {
                const int q4 = hd / 4;
                const int i = k < q4 ? 2 * k : 2 * (k - q4) + 1;
                const double f = 1.0 / std::pow(p.rope_theta, double(2 * i) / double(hd));
                ang[(size_t(r) * size_t(cols) + size_t(c)) * size_t(hd / 2) + size_t(k)] = (k < q4 ? r : c) * f;
            }
    auto rope = [&](std::vector<double>& v) {
        for (int t = 0; t < N; ++t)
            for (int h = 0; h < nh; ++h)
                for (int k = 0; k < hd / 2; ++k) {
                    const double a = ang[size_t(t) * size_t(hd / 2) + size_t(k)];
                    double* e = &v[size_t(t) * size_t(H) + size_t(h) * size_t(hd) + size_t(2 * k)];
                    const double x0 = e[0], x1 = e[1];
                    e[0] = x0 * std::cos(a) - x1 * std::sin(a);
                    e[1] = x0 * std::sin(a) + x1 * std::cos(a);
                }
    };
    for (int l = 0; l < p.layers; ++l) {
        const std::string b = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        std::vector<double> xn = rmsnorm(x, N, H, tensor(ws, b + "attention_norm.weight"), 1e-5);
        std::vector<double> q = linear(xn, N, tensor(ws, b + "attention.wq.weight"), H, H);
        std::vector<double> k = linear(xn, N, tensor(ws, b + "attention.wk.weight"), H, H);
        const std::vector<double> v = linear(xn, N, tensor(ws, b + "attention.wv.weight"), H, H);
        rope(q);
        rope(k);
        std::vector<double> a(size_t(N) * size_t(H), 0.0), sc(static_cast<size_t>(N));
        for (int h = 0; h < nh; ++h)
            for (int i = 0; i < N; ++i) {
                double m = -1e300;
                for (int j = 0; j < N; ++j) {
                    double d = 0;
                    for (int e = 0; e < hd; ++e) d += q[size_t(i) * size_t(H) + size_t(h * hd + e)] * k[size_t(j) * size_t(H) + size_t(h * hd + e)];
                    sc[size_t(j)] = d / std::sqrt(double(hd));
                    m = std::max(m, sc[size_t(j)]);
                }
                double z = 0;
                for (int j = 0; j < N; ++j) z += (sc[size_t(j)] = std::exp(sc[size_t(j)] - m));
                for (int j = 0; j < N; ++j)
                    for (int e = 0; e < hd; ++e)
                        a[size_t(i) * size_t(H) + size_t(h * hd + e)] += sc[size_t(j)] / z * v[size_t(j) * size_t(H) + size_t(h * hd + e)];
            }
        const std::vector<double> o = linear(a, N, tensor(ws, b + "attention.wo.weight"), H, H);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        xn = rmsnorm(x, N, H, tensor(ws, b + "ffn_norm.weight"), 1e-5);
        std::vector<double> g = linear(xn, N, tensor(ws, b + "feed_forward.w1.weight"), I, H);
        const std::vector<double> u = linear(xn, N, tensor(ws, b + "feed_forward.w3.weight"), I, H);
        for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
        const std::vector<double> f = linear(g, N, tensor(ws, b + "feed_forward.w2.weight"), H, I);
        for (size_t i = 0; i < x.size(); ++i) x[i] += f[i];
    }
    if (p.pre_mm_norm) x = rmsnorm(x, N, H, tensor(ws, "pre_mm_projector_norm.weight"), double(p.pre_mm_eps));
    // PatchMerger: grid [H, rows, cols] -> F.unfold(kernel s, stride s): v[d*s*s + ki*s + kj]
    const int br = rows / s, bc = cols / s, ntok = br * bc;
    std::vector<double> vm(size_t(ntok) * size_t(s * s * H));
    for (int R = 0; R < br; ++R)
        for (int C = 0; C < bc; ++C)
            for (int d = 0; d < H; ++d)
                for (int ki = 0; ki < s; ++ki)
                    for (int kj = 0; kj < s; ++kj) {
                        const int t = (R * s + ki) * cols + (C * s + kj);
                        vm[(size_t(R) * size_t(bc) + size_t(C)) * size_t(s * s * H) + size_t(d * s * s + ki * s + kj)] =
                            x[size_t(t) * size_t(H) + size_t(d)];
                    }
    std::vector<double> m = linear(vm, ntok, tensor(ws, "patch_merger.merging_layer.weight"), H, s * s * H);
    std::vector<double> h1 = linear(m, ntok, tensor(ws, "vision_language_adapter.w_in.weight"), T, H);
    for (double& e : h1) e = 0.5 * e * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (e + 0.044715 * e * e * e)));
    const std::vector<double> out = linear(h1, ntok, tensor(ws, "vision_language_adapter.w_out.weight"), T, T);
    return std::vector<float>(out.begin(), out.end());
}

}  // namespace vision_oracle
