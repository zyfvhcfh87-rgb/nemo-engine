// CPU reference ops used by the orchestrator's reference backend (NemoModel) and by
// the test's "reference components called directly" golden path.
//
// These are straight C++ ports of the numpy references the kernel children wrote and
// tested against Metal. Nothing here is new math; each function names its source:
//   kernels/mxfp4/mxfp4_ref.py   MXFP4 (E2M1 + E8M0, block 32, interleaved nibbles)
//   kernels/dsa/dsa_ref.py       fp8 e4m3 RNE codec, pow2 scales, KV row codec, indexer
//                                K/Q quantization, exact indexer scores, top-k, sparse MQA
//   kernels/gdp/gdp_ref.py       causal conv k4 + SiLU, gates, Gated DeltaProduct
//                                recurrence (decay before the NH steps), mamba2 out gate
// Dims are parameters (not the module constants of the Python refs) so the synthetic
// mini-model can run the exact same code at small sizes.
//
// Determinism: every op is a fixed-order scalar loop, and per-token results depend
// only on that token's inputs and on cache rows (never on which other tokens share a
// chunk). That is what makes chunked prefill == one-shot == token-by-token bitwise.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {
namespace ref {

// ---- dtype helpers -------------------------------------------------------------
float bf16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float f);           // RNE
float bf16_round(float f);               // f32 -> bf16 -> f32 (RNE)
// Raw tensor bytes -> f32 vector. dtype "BF16" | "F32" | "F16".
std::vector<float> to_f32(const uint8_t* p, size_t n_elems, const std::string& dtype);
size_t dtype_size(const std::string& dtype);

// y[r] = sum_c W[r, c] * x[c]; W row-major [rows, cols] in dtype (BF16 or F32), f32 accumulate.
void matvec(const uint8_t* W, const std::string& dtype, int rows, int cols, const float* x, float* y);

// ---- dense weight view (BF16 / F32 / FP8 e4m3 + block scale) ---------------------
// FP8 projections (params quantization.qformat_weight = fp8_e4m3; the fork's MXFP8
// trunk, configs/mistral.py:277-284 + nvidia/model.py:133-200): W[r, c] =
// e4m3(code[r, c]) * scale[r / (rows/s_rows), c / (cols/s_cols)], scale f32 row-major
// [s_rows, s_cols] (OCP MXFP8 = block (1, 32), power-of-two; [1, 1] = per tensor).
// Decision (metal-wiring): IN-KERNEL decode, no load-time expansion -- the codes stay
// 1 B/weight in memory on both backends. The product e4m3 * pow2-scale is exact in f32,
// so for equal dequantized values the FP8 path is bitwise identical to the BF16 path.
//
// I8 (lm-head round, REPORT-lmhead.md): signed int8 codes with the same f32 block-scale
// grid, W[r, c] = float(int8(code[r, c])) * scale[r / bm, c / bn]. Only produced at load
// time by quantize_i8_rows() (the lm head with --lm-head int8); never read from disk.
//
// wide (lm-head round): a hint for the Metal backend to use the vectorized readout-class
// kernel (several weights per lane per load; same fp32 math, different summation order:
// equal to the plain kernel within fp32 reassociation, not bitwise). The CPU ignores it.
enum class WDType : uint8_t { BF16, F32, F8E4M3, I8 };
WDType wdtype_of(const std::string& dtype);   // "BF16" | "F32" | "F8_E4M3" | "I8"
struct DenseW {
    const uint8_t* p = nullptr;
    WDType dt = WDType::BF16;
    int rows = 0, cols = 0;
    const float* scale = nullptr;   // F8E4M3 / I8 only
    int s_rows = 1, s_cols = 1;
    bool wide = false;
};
void matvec(const DenseW& W, const float* x, float* y);

// Symmetric int8 quantization of a BF16 matrix [rows, cols] with one f32 scale per
// (row, group of `group` columns): scale = amax / 127, code = clamp(rne(w / scale), -127, 127)
// (an all-zero group gets scale 0, codes 0). codes [rows, cols], scales [rows, cols/group].
// cols % group == 0. Rows are split across `threads` workers (deterministic per row).
void quantize_i8_rows(const uint8_t* bf16, int rows, int cols, int group, int8_t* codes, float* scales, int threads = 0);

void rmsnorm(const float* x, const float* w, int n, float eps, float* out);
float sigmoid(float x);
float silu(float x);
float softplus(float x);

// ---- fp8 e4m3fn (dsa_ref.fp8_e4m3_encode / _decode / pow2_scale) ----------------
uint8_t fp8_e4m3_encode(float x);
float fp8_e4m3_decode(uint8_t b);
float pow2_scale(float amax, float floor = 0.f);
// Quantize n values as one group: codes[n], returns the scale (0 for an all-zero group).
float quantize_group(const float* x, int n, uint8_t* codes, float floor = 0.f);

// ---- MXFP4 (mxfp4_ref.py; interleaved nibble order: element 2b low, 2b+1 high) ----
float e2m1_decode(uint8_t code);
float e8m0_to_f32(uint8_t s);
// y = W x, W [N, K] packed uint8 [N, K/2] + scales uint8 [N, K/32]. K % 32 == 0.
void mxfp4_matvec(const uint8_t* packed, const uint8_t* scales, int N, int K, const float* x, float* y);

// ---- GDP (gdp_ref.py) ---------------------------------------------------------
struct GdpDims {
    int H = 24, DK = 128, DV = 64, NH = 3, KCONV = 4;
    int cq() const { return H * DK; }
    int ck() const { return H * NH * DK; }
    int cv() const { return H * NH * DV; }
};
struct GdpParams {            // small per-layer params, converted to f32 at load
    std::vector<float> q_conv, k_conv, v_conv;   // [C, KCONV] (torch [C,1,K] squeezed)
    std::vector<float> A_log, dt_bias;           // [H]
    std::vector<float> o_norm;                   // [H*DV]
    float norm_eps = 1e-5f;                      // o_norm eps = params.norm_eps (crosscheck)
    float l2_eps = 1e-6f;
    // gdp.decay.lower_bound (null in released configs = no clamp): g = max(g, lower_bound)
    // on the LOG decay, fork gdp_log_decay.py:35 / gdp.py:296-298 (metal-wiring, F14).
    bool has_lower_bound = false;
    float lower_bound = 0.f;
};
struct GdpState {             // one (slot, layer) block of GdpStateStore
    float* S;                 // [H, DK, DV]
    float* conv_q;            // [KCONV-1, cq] oldest first
    float* conv_k;            // [KCONV-1, ck] native (h n d)
    float* conv_v;            // [KCONV-1, cv]
};
// Log decay of one head: g = -exp(A_log) * softplus(a + dt_bias), clamped below by the
// lower bound when set.
float gdp_log_decay(const GdpParams& p, int h, float a);
// Projected rows of one token (what wq/wk/wv/w_beta/w_decay/wo_gate produce):
// qp [cq], kp [ck], vp [cv], bp [H*NH] (h n), ap [H], zp [H*DV]. Advances the state by
// one token and writes y [H*DV] (pre-wo). Matches gdp_ref.gdp_core for T = 1.
void gdp_core_token(const GdpDims& d, const GdpParams& p, const float* qp, const float* kp,
                    const float* vp, const float* bp, const float* ap, const float* zp,
                    GdpState st, float* y);

// ---- DSA (dsa_ref.py) ---------------------------------------------------------
struct DsaDims {
    int HQ = 16, HD = 256;      // main attention: query heads x head dim, one K/V head (MQA)
    int HI = 4, DI = 128;       // indexer heads x dim
    int topk = 2048;
    int group = 128;            // fp8 scale group of the main KV (fork: 128)
    int kv_groups() const { return HD / group; }
    // One plane row of our split KV layout: [codes HD | fp32 scale per group].
    int kv_plane_row_bytes() const { return HD + 4 * kv_groups(); }
};
// Encode one K (or V) vector into a plane row [HD codes | kv_groups fp32 scales].
void kv_plane_encode(const DsaDims& d, const float* x, uint8_t* row, float floor = 0.f);
void kv_plane_decode(const DsaDims& d, const uint8_t* row, float* out);
// Indexer key: LayerNorm(k)*w + b (eps), bf16 round, fp8 with one pow2 scale per token.
void indexer_k_encode(const DsaDims& d, const float* k_raw, const float* ln_w, const float* ln_b,
                      float eps, uint8_t* codes, float* scale);
// Indexer query quantization: q [HI*DI], w [HI] -> q8 values [HI*DI] (unscaled e4m3 values),
// wp [HI] = (w*qscale) * DI^-1/2 * HI^-1/2.
void indexer_q_quant(const DsaDims& d, const float* q, const float* w, float* q8, float* wp);
// Exact indexer logits for one query at position t over keys [0, t] (double).
// keys: row s at key_rows + s*DI, scale at key_scales[s].
void indexer_scores(const DsaDims& d, const float* q8, const float* wp, const uint8_t* key_rows,
                    const float* key_scales, int64_t t, std::vector<double>& out);
// Top-k positions of scores[0..n): ascending, -1 padded to k; n <= k selects all.
// Ties -> lower index. (dsa_ref.topk_select, tie="low")
void topk_select(const std::vector<double>& scores, int64_t n, int k, std::vector<int32_t>& out);
// Sparse MQA for one query at position t: q [HQ*HD]; K/V plane rows (row s at base +
// s*row_bytes); idx (-1 / > t ignored). out [HQ*HD]. Empty set -> 0.
void sparse_mqa(const DsaDims& d, const float* q, const uint8_t* k_rows, const uint8_t* v_rows,
                size_t row_bytes, const std::vector<int32_t>& idx, int64_t t, float* out);

// ---- FFN ----------------------------------------------------------------------
// ClampedReLU2 activation on the w1 output: relu(c*tanh(x/c))^2 (fork nvidia/mlp.py:32-35).
float ffn_act(float x, float clamp_scale);
// y = w2 act(w1 x), dense weights in dtype (BF16/F32). w1 [H, n_in], w2 [n_out, H].
void ffn_dense(const uint8_t* w1, const uint8_t* w2, const std::string& dtype, int n_in, int H, int n_out,
               float clamp_scale, const float* x, float* y);
// One routed expert from its raw experts.bin bytes: y[L] = w2 act(w1 x[L]) with MXFP4
// w1 [H, L] and w2 [L, H] (+ ue8m0 scales).
void expert_mxfp4(const uint8_t* w1, const uint8_t* w1s, const uint8_t* w2, const uint8_t* w2s, int H, int L,
                  float clamp_scale, const float* x, float* y);

// ---- wide residual (fork nvidia/wide_residual.py) ------------------------------
// read: sum_s sigmoid(logit_s) * stream_s (s ascending), cast to bf16 (the norm weight
// dtype, read_normed :446-447), then RMSNorm(norm_w, eps). streams [S, D].
void wide_read_norm(const float* streams, const float* read_logit, int S, int D, const float* norm_w, float eps,
                    float* out);
// write (:473-484): stream_s = stream_s * (1 - max_forget*sigmoid(-retention_s)) + u * 2*sigmoid(write_s)
void wide_write(float* streams, const float* write_logit, const float* retention_logit, int S, int D,
                float max_forget, const float* u);
// LayerNorm with weight + bias (indexer q_input_norm), double statistics.
void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* out);

// ---- vision encoder (Pixtral-style tower, ref_pixtral.py; vision round) -----------
// Rotary rotation of consecutive pairs of one head vector x [2*pairs]: pair p = (x0, x1)
// -> (x0 c - x1 s, x0 s + x1 c) with (c, s) = cs[2p], cs[2p+1] -- the complex product of
// apply_rotary (view_as_complex over the last dim, freqs_cis polar(1, angle)).
void rope_pairs(const float* cs, int pairs, float* x);
// One query row of full (bidirectional, unmasked) softmax attention over nk keys of one
// head: s_j = (q . k_j) * scale (f32, sequential dot), p = softmax(s) (double sums),
// out = sum_j p_j v_j (double accumulate). k_j / v_j at k + j*stride / v + j*stride.
void attention_row(const float* q, const float* k, const float* v, int nk, int head_dim, size_t stride, float scale,
                   float* out);
// nn.GELU(approximate="tanh"): 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) (double inside).
float gelu_tanh(float x);

}  // namespace ref
}  // namespace nemo
