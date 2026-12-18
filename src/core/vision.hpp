// Vision encoder (vision round, REPORT-vision.md): the Pixtral-style image tower of the
// checkpoint -- patch embedding, 30 pre-norm transformer blocks with 2D RoPE and full
// bidirectional attention, pre-projector RMSNorm, 2x2 patch merger, GELU adapter -- turning
// one preprocessed image (core/image_io.hpp) into the text model's [IMG] embeddings.
//
// Reference: ref_pixtral.py (VisionTransformer.forward_packed, TransformerBlock, Attention,
// FeedForward, precompute_freqs_cis_2d, PatchMerger, VisionLanguageAdapter,
// _process_image_input) and ref_model.py (checkpoint name mapping, GELU approximation, the
// pre-projector norm eps = text rms_norm_eps). Semantics, all per image:
//   x      = patches [N, C*p*p] @ patch_conv^T        (the conv weight [H, C, p, p] as [H, C*p*p])
//   x      = RMSNorm(x, ln_pre, 1e-5)
//   block  x += wo(attn(rope2d(wq xn), rope2d(wk xn), wv xn)), xn = RMSNorm(x, attention_norm)
//          x += w2(silu(w1 xn) * w3 xn),                       xn = RMSNorm(x, ffn_norm)
//   y      = RMSNorm(x, pre_mm_projector_norm, text norm_eps)   (add_pre_mm_projector_layer_norm)
//   merge  m[t] = merging_layer @ v[t], v[t][s*s*d + j] = y[patch j of merge block t][d]
//          (F.unfold channel-major; j row-major within the s x s block; blocks row-major)
//   out    = w_out(gelu_tanh(w_in(m)))                         [Wt*Ht, text dim], [IMG] order
// 2D RoPE (head_dim hd): f_i = 1 / theta^(2i/hd), i < hd/2; pair k < hd/4 rotates by
// row * f_{2k}, pair hd/4 + k by col * f_{2k+1}; consecutive (even, odd) pairs.
//
// Execution order (exactness-neutral, see REPORT-vision.md §2): the tower runs its tokens in
// MERGE-BLOCK-MAJOR order (the s*s patches of each merge block consecutive). Attention is
// permutation-equivariant (no mask, RoPE by each token's own (row, col)) and every other op
// is per token, so the block outputs are the same values in a different row order -- and
// then the merger input v[t] is simply rows t*s*s .. t*s*s+s*s-1 of y, i.e. y viewed as
// [N/(s*s), s*s*H], contracted with the merging weight's columns permuted once at bind time
// (W'[r][j*H + d] = W[r][d*s*s + j]). No gather, no host round trip between tower and adapter.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/backend.hpp"
#include "core/weights.hpp"

namespace nemo {

// params.json "vision_encoder" (+ the text "dim" / "norm_eps" it needs). Parsing never
// throws for a configuration the engine does not implement: `supported` / `why` record it
// and require() throws when vision is actually used (text-only runs are unaffected).
struct VisionParams {
    bool present = false;          // params.json has a vision_encoder block
    bool supported = false;
    std::string why;               // !supported: what is missing / unsupported
    int hidden = 0, layers = 0, heads = 0, head_dim = 0, intermediate = 0, channels = 3;
    int image_size = 0, max_image_size = 0, patch = 0, merge = 1;
    double rope_theta = 10000.0;
    bool pre_mm_norm = false;      // add_pre_mm_projector_layer_norm
    std::string projector;         // mm_projector_id: "" (none) | "patch_merge"
    bool adapter_bias = true;      // ref default True; this engine implements bias-free adapters
    bool gelu_tanh = false;        // projector_gelu_tanh_approximate
    int image_token_id = -1, image_break_token_id = -1, image_end_token_id = -1;
    float tower_eps = 1e-5f;       // ln_pre + block norms (ref_pixtral.py: RMSNorm(..., eps=1e-5))
    float pre_mm_eps = 1e-5f;      // pre_mm_projector_norm: the TEXT norm_eps (ref_model.py)
    int text_dim = 0;              // adapter output width (params dim)

    int patch_dim() const { return channels * patch * patch; }
    int merge_tokens() const { return projector == "patch_merge" ? merge * merge : 1; }
    void require() const;          // throws std::runtime_error unless present && supported
    static VisionParams from_json_text(const std::string& params_json);
    static VisionParams load(const std::string& params_path);
};

class VisionModel {
public:
    struct Options {
        // CPU backend: tokens are split across this many workers (0 = hardware concurrency).
        // Every op is per token or per query row, so the result is bitwise independent of it.
        int cpu_threads = 0;
        // Metal: mark the BF16 projections "wide" -> the tensor-unit route (x as fp16 hi + lo,
        // ~f32-class; kernels/backend/mma_kernels.metal) when available, else the wide f32
        // kernels. false: the token-tiled f32 kernel (slowest, exact f32 products).
        bool tensor_units = true;
        int mm_chunk = 1024;       // tokens per projection call (bounds the backend's split-K scratch)
        int ffn_chunk = 2048;      // tokens per FFN slice (bounds the [n, intermediate] buffers)
    };

    // Binds every tower tensor by name (ref_model.py raw names accepted as fallbacks) and
    // checks shapes against the params. Touches only the small norm vectors and the merging
    // weight (converted / permuted copies); the big BF16 projections stay in the mapping.
    VisionModel(const WeightStore& ws, VisionParams p, Options o);
    VisionModel(const WeightStore& ws, VisionParams p) : VisionModel(ws, std::move(p), Options{}) {}
    ~VisionModel();
    VisionModel(const VisionModel&) = delete;
    VisionModel& operator=(const VisionModel&) = delete;

    const VisionParams& params() const { return p_; }
    const Options& options() const { return o_; }

    // dense.bin byte ranges the tower reads in place, page-rounded outward and merged.
    const std::vector<std::pair<uintptr_t, uintptr_t>>& ranges() const { return ranges_; }
    uint64_t weight_bytes() const { return weight_bytes_; }     // tensor bytes in dense.bin
    uint64_t owned_bytes() const { return owned_len_; }         // f32 norms + permuted merging weight
    // Fault the weight pages in (one read per page, `threads` readers; 0 = 8).
    void prefault(int threads = 0) const;
    // Register the weight ranges and the owned buffer with `be` (+ make them resident) /
    // undo it. encode() needs neither (it stages otherwise) but Metal wants both.
    void attach(Backend& be);
    void detach(Backend& be);
    bool attached() const { return attached_ != nullptr; }

    // patches: [rows*cols, patch_dim] f32, row-major over the patch grid (image_io output).
    // rows, cols: the patch grid (multiples of merge when the merger is used).
    // out: [(rows/s)*(cols/s), text_dim] f32 (s = merge), merged grid row-major == [IMG] order.
    // Allocates a transient workspace (registered with `be` for the call, then unregistered
    // and unmapped). Returns when `out` is written.
    void encode(Backend& be, const float* patches, int rows, int cols, float* out);
    // Bytes encode() maps for a rows x cols grid.
    size_t workspace_bytes(int rows, int cols) const;

    struct Stats {
        double total_ms = 0, copy_in_ms = 0, gpu_ms = 0;   // gpu_ms: issue-to-ready of the tower + adapter
        size_t workspace_bytes = 0;
        int patches = 0, tokens = 0;
    };
    const Stats& last_stats() const { return st_; }

private:
    struct Layer {
        ref::DenseW wq, wk, wv, wo, w1, w2, w3;
        const float* attn_norm = nullptr;
        const float* ffn_norm = nullptr;
    };
    struct Plan;
    void bind(const WeightStore& ws);
    void run(Backend& be, const Plan& w);

    VisionParams p_;
    Options o_;
    ref::DenseW patch_conv_, merging_, w_in_, w_out_;
    std::vector<Layer> layers_;
    const float* ln_pre_ = nullptr;
    const float* pre_mm_ = nullptr;
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges_;
    uint64_t weight_bytes_ = 0;
    void* owned_ = nullptr;        // page-aligned anon mapping: f32 norms, permuted merging weight
    size_t owned_len_ = 0;
    Backend* attached_ = nullptr;
    std::unique_ptr<Backend> cpu_; // CPU kind: the backend the token-parallel workers call
    Stats st_;
};

}  // namespace nemo
