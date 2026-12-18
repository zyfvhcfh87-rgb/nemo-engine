#include "core/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace nemo {
namespace image {

Rgb8 rgba_over_white(const uint8_t* rgba, int width, int height) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("image: size must be positive");
    Rgb8 out;
    out.width = width;
    out.height = height;
    const size_t n = size_t(width) * size_t(height);
    out.px.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t a = rgba[4 * i + 3];
        for (int c = 0; c < 3; ++c) out.px[3 * i + size_t(c)] = pil_blend(255, rgba[4 * i + size_t(c)], a);
    }
    return out;
}

namespace {
// OpenCV imgproc/resize.cpp interpolateCubic (A = -0.75), float coefficients.
void cubic_coeffs(float x, float* c) {
    const float A = -0.75f;
    c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
}
// resizeGeneric_ source offset + fraction for destination index d (scale = src / dst).
void cubic_tap(int d, double scale, int* s0, float* frac) {
    float f = float((d + 0.5) * scale - 0.5);
    const int s = int(std::floor(f));
    f -= float(s);
    *s0 = s;
    *frac = f;
}
}  // namespace

std::vector<float> resize_bicubic(const float* src, int sw, int sh, int dw, int dh, int ch) {
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || ch <= 0) throw std::invalid_argument("image: resize size must be positive");
    const size_t C = size_t(ch);
    if (sw == dw && sh == dh) return std::vector<float>(src, src + size_t(sw) * size_t(sh) * C);   // cv2: plain copy
    // cv::resize: inv_scale = dsize / ssize, scale = 1. / inv_scale.
    const double scale_x = 1.0 / (double(dw) / double(sw)), scale_y = 1.0 / (double(dh) / double(sh));
    std::vector<int> xo(static_cast<size_t>(dw));
    std::vector<float> xa(size_t(dw) * 4);
    for (int x = 0; x < dw; ++x) {
        float f;
        cubic_tap(x, scale_x, &xo[size_t(x)], &f);
        cubic_coeffs(f, &xa[size_t(x) * 4]);
    }
    // Horizontal pass of every source row (HResizeCubic: ((S0 a0 + S1 a1) + S2 a2) + S3 a3,
    // taps clamped to the row -- replicate border).
    std::vector<float> hrow(size_t(sh) * size_t(dw) * C);
    for (int y = 0; y < sh; ++y) {
        const float* S = src + size_t(y) * size_t(sw) * C;
        float* D = hrow.data() + size_t(y) * size_t(dw) * C;
        for (int x = 0; x < dw; ++x) {
            const float* a = &xa[size_t(x) * 4];
            int sx[4];
            for (int k = 0; k < 4; ++k) sx[k] = std::min(std::max(xo[size_t(x)] - 1 + k, 0), sw - 1);
            for (size_t c = 0; c < C; ++c) {
                float v = S[size_t(sx[0]) * C + c] * a[0];
                v = v + S[size_t(sx[1]) * C + c] * a[1];
                v = v + S[size_t(sx[2]) * C + c] * a[2];
                v = v + S[size_t(sx[3]) * C + c] * a[3];
                D[size_t(x) * C + c] = v;
            }
        }
    }
    // Vertical pass (VResizeCubicVec_32f on arm64 NEON: fused S0 b0 + (S1 b1 + (S2 b2 + S3 b3))).
    std::vector<float> out(size_t(dh) * size_t(dw) * C);
    const size_t row = size_t(dw) * C;
    for (int y = 0; y < dh; ++y) {
        int s0;
        float f, b[4];
        cubic_tap(y, scale_y, &s0, &f);
        cubic_coeffs(f, b);
        const float* R[4];
        for (int k = 0; k < 4; ++k) R[k] = hrow.data() + size_t(std::min(std::max(s0 - 1 + k, 0), sh - 1)) * row;
        float* D = out.data() + size_t(y) * row;
        for (size_t i = 0; i < row; ++i)
            D[i] = std::fma(R[0][i], b[0], std::fma(R[1][i], b[1], std::fma(R[2][i], b[2], R[3][i] * b[3])));
    }
    return out;
}

std::vector<float> normalize_chw(const float* hwc, int width, int height) {
    const size_t n = size_t(width) * size_t(height);
    std::vector<float> out(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < 3; ++c) {
            const float x = hwc[3 * i + c] / 255.0f;   // float32 array / python float -> float32
            out[c * n + i] = float((double(x) - kMean[c]) / kStd[c]);
        }
    return out;
}

std::vector<float> patchify(const float* chw, int width, int height, int patch) {
    if (patch <= 0 || width % patch || height % patch) throw std::invalid_argument("image: size not a multiple of the patch");
    const int pr = height / patch, pc = width / patch;
    const size_t P = size_t(patch), PD = 3 * P * P, plane = size_t(width) * size_t(height);
    std::vector<float> out(size_t(pr) * size_t(pc) * PD);
    for (int r = 0; r < pr; ++r)
        for (int c = 0; c < pc; ++c) {
            float* o = out.data() + (size_t(r) * size_t(pc) + size_t(c)) * PD;
            for (size_t ch = 0; ch < 3; ++ch)
                for (size_t i = 0; i < P; ++i) {
                    const float* src = chw + ch * plane + (size_t(r) * P + i) * size_t(width) + size_t(c) * P;
                    std::memcpy(o + ch * P * P + i * P, src, P * 4);
                }
        }
    return out;
}

std::vector<float> preprocess_rgb(const Rgb8& img, int dw, int dh, int patch) {
    if (img.width <= 0 || img.height <= 0 || img.px.size() != size_t(img.width) * size_t(img.height) * 3)
        throw std::invalid_argument("image: bad RGB buffer");
    std::vector<float> f(img.px.begin(), img.px.end());
    const std::vector<float> r = resize_bicubic(f.data(), img.width, img.height, dw, dh, 3);
    const std::vector<float> n = normalize_chw(r.data(), dw, dh);
    return patchify(n.data(), dw, dh, patch);
}

std::vector<float> preprocess_rgba(const uint8_t* rgba, int width, int height, int dw, int dh, int patch) {
    return preprocess_rgb(rgba_over_white(rgba, width, height), dw, dh, patch);
}

}  // namespace image
}  // namespace nemo
