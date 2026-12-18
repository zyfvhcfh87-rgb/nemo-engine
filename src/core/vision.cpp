#include "core/vision.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "core/json_min.hpp"

namespace nemo {

// =====================================================================================
// params
// =====================================================================================
namespace {
const Value* jfind(const Value& v, const char* key) {
    if (v.t != Value::T::Obj) return nullptr;
    auto it = v.obj->m.find(key);
    return it == v.obj->m.end() || it->second.t == Value::T::Null ? nullptr : &it->second;
}
double jnum(const Value& v, const char* key, double dflt) {
    const Value* x = jfind(v, key);
    return x && x->t == Value::T::Num ? x->as_num() : dflt;
}
int jint(const Value& v, const char* key, int dflt) { return int(jnum(v, key, dflt)); }
bool jflag(const Value& v, const char* key, bool dflt) {
    const Value* x = jfind(v, key);
    return x && x->t == Value::T::Bool ? x->as_bool() : dflt;
}
std::string jstr(const Value& v, const char* key, const std::string& dflt) {
    const Value* x = jfind(v, key);
    return x && x->t == Value::T::Str ? x->as_str() : dflt;
}
}  // namespace

VisionParams VisionParams::from_json_text(const std::string& text) {
    const Value root = Json::parse_object(text);
    VisionParams p;
    p.text_dim = jint(root, "dim", 0);
    p.pre_mm_eps = float(jnum(root, "norm_eps", 1e-5));
    const Value* v = jfind(root, "vision_encoder");
    if (!v || v->t != Value::T::Obj) {
        p.why = "params.json has no vision_encoder block (text-only checkpoint)";
        return p;
    }
    p.present = true;
    p.hidden = jint(*v, "hidden_size", 0);
    p.layers = jint(*v, "num_hidden_layers", 0);
    p.heads = jint(*v, "num_attention_heads", 0);
    p.intermediate = jint(*v, "intermediate_size", 0);
    p.channels = jint(*v, "num_channels", 3);
    p.image_size = jint(*v, "image_size", 0);
    p.max_image_size = jint(*v, "max_image_size", p.image_size);
    p.patch = jint(*v, "patch_size", 0);
    p.merge = jint(*v, "spatial_merge_size", 1);              // VisionEncoderArgs default 1
    p.rope_theta = jnum(*v, "rope_theta", 10000.0);
    p.pre_mm_norm = jflag(*v, "add_pre_mm_projector_layer_norm", false);
    p.projector = jstr(*v, "mm_projector_id", "");
    p.adapter_bias = jflag(*v, "adapter_bias", true);          // VisionEncoderArgs default True
    p.gelu_tanh = jflag(*v, "projector_gelu_tanh_approximate", false);   // ref_model.py default "none"
    p.image_token_id = jint(*v, "image_token_id", -1);
    p.image_break_token_id = jint(*v, "image_break_token_id", -1);
    p.image_end_token_id = jint(*v, "image_end_token_id", -1);
    p.head_dim = p.heads > 0 ? p.hidden / p.heads : 0;

    auto bad = [&](const std::string& why) {
        if (p.why.empty()) p.why = why;
    };
    if (p.hidden <= 0 || p.layers <= 0 || p.heads <= 0 || p.intermediate <= 0 || p.patch <= 0)
        bad("vision_encoder: hidden_size / num_hidden_layers / num_attention_heads / intermediate_size / patch_size missing");
    else if (p.hidden % p.heads) bad("vision_encoder: hidden_size not divisible by num_attention_heads");
    else if (p.head_dim % 4) bad("vision_encoder: head_dim must be a multiple of 4 (2D RoPE: hd/4 pairs per axis)");
    if (p.channels != 3) bad("vision_encoder: num_channels != 3 (the image pipeline produces RGB)");
    if (p.text_dim <= 0) bad("params: dim missing");
    if (p.projector != "" && p.projector != "patch_merge") bad("vision_encoder: mm_projector_id '" + p.projector + "' not implemented");
    if (p.merge < 1) bad("vision_encoder: spatial_merge_size < 1");
    if (p.projector.empty() && p.merge != 1) bad("vision_encoder: spatial_merge_size > 1 without the patch_merge projector");
    if (p.adapter_bias) bad("vision_encoder: adapter_bias = true (adapter biases) not implemented");
    if (!p.gelu_tanh) bad("vision_encoder: projector_gelu_tanh_approximate = false (erf GELU) not implemented");
    if (p.max_image_size <= 0) bad("vision_encoder: image_size / max_image_size missing");
    p.supported = p.why.empty();
    return p;
}

VisionParams VisionParams::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return from_json_text(ss.str());
}

void VisionParams::require() const {
    if (!present || !supported) throw std::runtime_error("vision: " + (why.empty() ? std::string("not available") : why));
}

// =====================================================================================
// binding
// =====================================================================================
namespace {
size_t page_size() { return size_t(getpagesize()); }

const TensorMeta* find_tensor(const WeightStore& ws, const std::string& name) {
    // ref_model.py _trainer_vision_mapper: raw checkpoints carry an "mm_embeddings." prefix and
    // name the adapter vision_language_projection.{0,2}.
    if (const TensorMeta* t = ws.tensor(name)) return t;
    if (const TensorMeta* t = ws.tensor("mm_embeddings." + name)) return t;
    static const std::pair<const char*, const char*> kAlias[] = {
        {"vision_language_adapter.w_in.", "vision_language_projection.0."},
        {"vision_language_adapter.w_out.", "vision_language_projection.2."},
    };
    for (const auto& [now, raw] : kAlias)
        if (name.rfind(now, 0) == 0) {
            const std::string alt = raw + name.substr(std::strlen(now));
            if (const TensorMeta* t = ws.tensor(alt)) return t;
            if (const TensorMeta* t = ws.tensor("mm_embeddings." + alt)) return t;
        }
    return nullptr;
}

const TensorMeta& need(const WeightStore& ws, const std::string& name) {
    const TensorMeta* t = find_tensor(ws, name);
    if (!t) throw std::runtime_error("vision: tensor " + name + " missing from the manifest");
    if (t->file != "dense") throw std::runtime_error("vision: tensor " + name + " is not in dense.bin");
    return *t;
}

int64_t numel(const TensorMeta& t) {
    int64_t n = 1;
    for (int64_t d : t.shape) n *= d;
    return n;
}

std::string shape_str(const TensorMeta& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "," : "") + std::to_string(t.shape[i]);
    return s + "]";
}
}  // namespace

VisionModel::VisionModel(const WeightStore& ws, VisionParams p, Options o) : p_(std::move(p)), o_(o) {
    p_.require();
    if (o_.mm_chunk <= 0) o_.mm_chunk = 1 << 30;
    if (o_.ffn_chunk <= 0) o_.ffn_chunk = 1 << 30;
    bind(ws);
}

VisionModel::~VisionModel() {
    if (attached_) {
        try {
            detach(*attached_);
        } catch (...) {
            // the backend failed at teardown: nothing left to report to
        }
    }
    if (owned_) munmap(owned_, owned_len_);
}

void VisionModel::bind(const WeightStore& ws) {
    const int H = p_.hidden, I = p_.intermediate, T = p_.text_dim, s2 = p_.merge_tokens();
    const auto dm = ws.mapping("dense");
    const uintptr_t mb = reinterpret_cast<uintptr_t>(dm.first), me = mb + dm.second;
    const uintptr_t pg = page_size();
    std::vector<std::pair<uintptr_t, uintptr_t>> live;
    auto check = [&](const TensorMeta& t, const std::string& name, int64_t rows, int64_t cols) {
        if (t.dt != "BF16" && t.dt != "F32") throw std::runtime_error("vision: " + name + " dtype " + t.dt + " (want BF16 or F32)");
        if (t.shape.empty() || t.shape[0] != rows || numel(t) != rows * cols)
            throw std::runtime_error("vision: " + name + " shape " + shape_str(t) + ", want [" + std::to_string(rows) + ", " +
                                     std::to_string(cols) + "]");
        if (t.n != uint64_t(rows * cols) * ref::dtype_size(t.dt)) throw std::runtime_error("vision: " + name + " byte size mismatch");
        weight_bytes_ += t.n;
    };
    auto dense = [&](const std::string& name, int64_t rows, int64_t cols, bool in_place) {
        const TensorMeta& t = need(ws, name);
        check(t, name, rows, cols);
        ref::DenseW w;
        w.p = ws.data(t);
        w.dt = ref::wdtype_of(t.dt);
        w.rows = int(rows);
        w.cols = int(cols);
        w.wide = o_.tensor_units;
        const uintptr_t a = reinterpret_cast<uintptr_t>(w.p);
        if (in_place && a >= mb && a < me) live.push_back({a / pg * pg, std::min<uintptr_t>(me, (a + uintptr_t(t.n) + pg - 1) / pg * pg)});
        return w;
    };
    const std::string pre = "vision_encoder.";
    patch_conv_ = dense(pre + "patch_conv.weight", H, p_.patch_dim(), true);
    layers_.resize(size_t(p_.layers));
    for (int l = 0; l < p_.layers; ++l) {
        const std::string b = pre + "transformer.layers." + std::to_string(l) + ".";
        Layer& L = layers_[size_t(l)];
        L.wq = dense(b + "attention.wq.weight", H, H, true);
        L.wk = dense(b + "attention.wk.weight", H, H, true);
        L.wv = dense(b + "attention.wv.weight", H, H, true);
        L.wo = dense(b + "attention.wo.weight", H, H, true);
        L.w1 = dense(b + "feed_forward.w1.weight", I, H, true);
        L.w3 = dense(b + "feed_forward.w3.weight", I, H, true);
        L.w2 = dense(b + "feed_forward.w2.weight", H, I, true);
    }
    const bool merger = p_.projector == "patch_merge";
    ref::DenseW merging_src;
    if (merger) merging_src = dense("patch_merger.merging_layer.weight", H, int64_t(s2) * H, false);
    w_in_ = dense("vision_language_adapter.w_in.weight", T, H, true);
    w_out_ = dense("vision_language_adapter.w_out.weight", T, T, true);

    // Owned buffer: f32 norm vectors (ln_pre, per layer attention / ffn, pre-projector) then the
    // column-permuted merging weight (same dtype as stored).
    std::vector<std::string> norms{pre + "ln_pre.weight"};
    for (int l = 0; l < p_.layers; ++l) {
        const std::string b = pre + "transformer.layers." + std::to_string(l) + ".";
        norms.push_back(b + "attention_norm.weight");
        norms.push_back(b + "ffn_norm.weight");
    }
    if (p_.pre_mm_norm) norms.push_back("pre_mm_projector_norm.weight");
    const size_t norm_bytes = norms.size() * size_t(H) * 4;
    const size_t es = merger ? ref::dtype_size(merging_src.dt == ref::WDType::BF16 ? "BF16" : "F32") : 0;
    const size_t merge_off = (norm_bytes + 255) / 256 * 256;
    const size_t merge_bytes = merger ? size_t(H) * size_t(s2) * size_t(H) * es : 0;
    owned_len_ = (merge_off + merge_bytes + pg - 1) / pg * pg;
    void* m = mmap(nullptr, owned_len_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (m == MAP_FAILED) throw std::bad_alloc();
    owned_ = m;
    float* nf = static_cast<float*>(owned_);
    std::vector<const float*> nptr;
    for (size_t i = 0; i < norms.size(); ++i) {
        const TensorMeta& t = need(ws, norms[i]);
        check(t, norms[i], H, 1);
        const std::vector<float> v = ref::to_f32(ws.data(t), size_t(H), t.dt);
        std::copy(v.begin(), v.end(), nf + i * size_t(H));
        nptr.push_back(nf + i * size_t(H));
    }
    ln_pre_ = nptr[0];
    for (int l = 0; l < p_.layers; ++l) {
        layers_[size_t(l)].attn_norm = nptr[size_t(1 + 2 * l)];
        layers_[size_t(l)].ffn_norm = nptr[size_t(2 + 2 * l)];
    }
    if (p_.pre_mm_norm) pre_mm_ = nptr.back();
    if (merger) {
        // W'[r][j*H + d] = W[r][d*s2 + j]: the merger input becomes s2 consecutive token rows.
        uint8_t* dst = static_cast<uint8_t*>(owned_) + merge_off;
        const size_t K = size_t(s2) * size_t(H);
        auto permute = [&](auto* out, const auto* in) {
            for (size_t r = 0; r < size_t(H); ++r)
                for (size_t j = 0; j < size_t(s2); ++j)
                    for (size_t d = 0; d < size_t(H); ++d) out[r * K + j * size_t(H) + d] = in[r * K + d * size_t(s2) + j];
        };
        if (es == 2) {
            std::vector<uint16_t> tmp(size_t(H) * K);
            std::memcpy(tmp.data(), merging_src.p, tmp.size() * 2);   // the mapping may be unaligned for u16 reads
            permute(reinterpret_cast<uint16_t*>(dst), tmp.data());
        } else {
            std::vector<uint32_t> tmp(size_t(H) * K);
            std::memcpy(tmp.data(), merging_src.p, tmp.size() * 4);
            permute(reinterpret_cast<uint32_t*>(dst), tmp.data());
        }
        merging_ = merging_src;
        merging_.p = dst;
    }
    std::sort(live.begin(), live.end());
    for (const auto& r : live) {
        if (!ranges_.empty() && r.first <= ranges_.back().second) ranges_.back().second = std::max(ranges_.back().second, r.second);
        else ranges_.push_back(r);
    }
}

void VisionModel::prefault(int threads) const {
    if (threads <= 0) threads = 8;
    const size_t pg = page_size();
    std::vector<std::pair<uintptr_t, uintptr_t>> work;   // split ranges into ~equal pieces
    size_t total = 0;
    for (const auto& r : ranges_) total += r.second - r.first;
    if (!total) return;
    const size_t per = (total / size_t(threads) + pg - 1) / pg * pg + pg;
    for (const auto& [a, b] : ranges_) {
        ::madvise(reinterpret_cast<void*>(a), b - a, MADV_WILLNEED);
        for (uintptr_t x = a; x < b; x += per) work.push_back({x, std::min<uintptr_t>(b, x + per)});
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> ts;
    for (int i = 0; i < threads; ++i)
        ts.emplace_back([&] {
            uint32_t sink = 0;
            for (size_t k; (k = next++) < work.size();)
                for (uintptr_t o = work[k].first; o < work[k].second; o += pg) sink += *reinterpret_cast<const volatile uint8_t*>(o);
            (void)sink;
        });
    for (std::thread& t : ts) t.join();
}

void VisionModel::attach(Backend& be) {
    if (attached_ == &be) return;
    if (attached_) detach(*attached_);
    for (const auto& [a, b] : ranges_) be.register_region(reinterpret_cast<const void*>(a), size_t(b - a));
    be.register_region(owned_, owned_len_);
    for (const auto& r : ranges_) be.make_resident(reinterpret_cast<const void*>(r.first));
    be.make_resident(owned_);
    attached_ = &be;
}

void VisionModel::detach(Backend& be) {
    if (attached_ != &be) return;
    be.flush();
    for (const auto& [a, b] : ranges_) be.unregister_region(reinterpret_cast<const void*>(a), size_t(b - a));
    be.unregister_region(owned_, owned_len_);
    attached_ = nullptr;
}

// =====================================================================================
// encode
// =====================================================================================
struct VisionModel::Plan {
    int rows = 0, cols = 0, N = 0, ntok = 0, ffn = 0;
    float *P = nullptr, *x = nullptr, *xn = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *a = nullptr;
    float *cs = nullptr, *g = nullptr, *u = nullptr, *t1 = nullptr, *t2 = nullptr;
    size_t bytes = 0;
};

namespace {
// Workspace layout in floats (offsets 64-float aligned). Aliases where the lifetimes allow:
// patches P in the attention-output buffer a (dead until the first attention) when it fits,
// the FFN slices g / u in the q|k|v block, the adapter activations t1 / t2 in k / v.
struct Layout {
    size_t P, x, xn, qkv, a, cs, g, u, t1, t2, total;
    int ffn;
};
size_t al64(size_t n) { return (n + 63) / 64 * 64; }
Layout layout(const VisionParams& p, int N, int ntok, int ffn_chunk) {
    const size_t H = size_t(p.hidden), I = size_t(p.intermediate), T = size_t(p.text_dim), n = size_t(N);
    Layout L{};
    size_t off = 0;
    auto take = [&](size_t count) { const size_t o = off; off += al64(count); return o; };
    L.x = take(n * H);
    L.xn = take(n * H);
    L.qkv = take(3 * n * H);
    L.a = take(n * H);
    L.P = n * size_t(p.patch_dim()) <= n * H ? L.a : take(n * size_t(p.patch_dim()));
    L.cs = take(n * size_t(p.head_dim));
    L.ffn = std::max(1, std::min(N, ffn_chunk));
    if (2 * size_t(L.ffn) * I <= 3 * n * H) {
        L.g = L.qkv;
        L.u = L.qkv + size_t(L.ffn) * I;
    } else {
        L.g = take(size_t(L.ffn) * I);
        L.u = take(size_t(L.ffn) * I);
    }
    const size_t tn = size_t(ntok) * T;
    L.t1 = tn <= n * H ? L.qkv + n * H : take(tn);
    L.t2 = tn <= n * H ? L.qkv + 2 * n * H : take(tn);
    L.total = off;
    return L;
}

// Runs the tower's ops on the caller's backend (Metal: queued, chunked by mm_chunk) or, for a
// CPU backend, on a private CpuBackend from `threads` workers that each take a contiguous
// token range (every op is per token / per query row: bitwise independent of the split).
class Exec {
public:
    Exec(Backend& be, Backend* cpu, int threads, int mm_chunk) : be_(be), cpu_(cpu), threads_(std::max(1, threads)), chunk_(mm_chunk) {}

    template <class F>
    void par(size_t n, F&& f) {
        const size_t T = std::min<size_t>(size_t(threads_), n);
        if (T <= 1) {
            if (n) f(size_t(0), n);
            return;
        }
        std::vector<std::thread> ts;
        std::exception_ptr err;
        std::mutex mu;
        for (size_t i = 0; i < T; ++i)
            ts.emplace_back([&, i] {
                try {
                    f(n * i / T, n * (i + 1) / T);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(mu);
                    if (!err) err = std::current_exception();
                }
            });
        for (std::thread& t : ts) t.join();
        if (err) std::rethrow_exception(err);
    }

    void mm(const ref::DenseW& W, const float* X, int n, float* Y) {
        const size_t c = size_t(W.cols), r = size_t(W.rows);
        if (cpu_) {
            par(size_t(n), [&](size_t a, size_t b) { cpu_->matmul(W, X + a * c, int(b - a), Y + a * r); });
            return;
        }
        for (int t0 = 0; t0 < n; t0 += chunk_) be_.matmul(W, X + size_t(t0) * c, std::min(chunk_, n - t0), Y + size_t(t0) * r);
    }
    void rmsnorm(int n, int D, const float* x, const float* w, float eps, float* out) {
        if (!cpu_) return be_.rmsnorm(n, D, x, w, eps, out);
        const size_t d = size_t(D);
        par(size_t(n), [&](size_t a, size_t b) { cpu_->rmsnorm(int(b - a), D, x + a * d, w, eps, out + a * d); });
    }
    void rope(int n, int heads, int hd, const float* cs, float* q, float* k) {
        if (!cpu_) return be_.rope_pairs(n, heads, hd, cs, q, k);
        const size_t ld = size_t(heads) * size_t(hd);
        par(size_t(n), [&](size_t a, size_t b) { cpu_->rope_pairs(int(b - a), heads, hd, cs + a * size_t(hd), q + a * ld, k + a * ld); });
    }
    void attention(int n, int heads, int hd, float scale, const float* q, const float* k, const float* v, float* out) {
        if (!cpu_) return be_.attention(n, n, heads, hd, scale, q, k, v, out);
        const size_t ld = size_t(heads) * size_t(hd);
        par(size_t(n), [&](size_t a, size_t b) { cpu_->attention(int(b - a), n, heads, hd, scale, q + a * ld, k, v, out + a * ld); });
    }
    void add(size_t count, const float* a, const float* b, float* out) {
        if (!cpu_) return be_.add(count, a, b, out);
        par(count, [&](size_t i, size_t j) { cpu_->add(j - i, a + i, b + i, out + i); });
    }
    void silu_mul(size_t count, const float* g, const float* u, float* out) {
        if (!cpu_) return be_.silu_mul(count, g, u, out);
        par(count, [&](size_t i, size_t j) { cpu_->silu_mul(j - i, g + i, u + i, out + i); });
    }
    void gelu(size_t count, float* x) {
        if (!cpu_) return be_.gelu_tanh(count, x);
        par(count, [&](size_t i, size_t j) { cpu_->gelu_tanh(j - i, x + i); });
    }

private:
    Backend& be_;
    Backend* cpu_;
    int threads_;
    int chunk_;
};

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

size_t VisionModel::workspace_bytes(int rows, int cols) const {
    const int N = rows * cols, s2 = p_.merge_tokens();
    const size_t raw = layout(p_, N, N / s2, o_.ffn_chunk).total * 4;
    const size_t pg = page_size();
    return (raw + pg - 1) / pg * pg;
}

void VisionModel::run(Backend& be, const Plan& w) {
    const int N = w.N, H = p_.hidden, hd = p_.head_dim, nh = p_.heads, I = p_.intermediate;
    const float eps = p_.tower_eps, scale = float(1.0 / std::sqrt(double(hd)));
    const bool cpu = be.kind() == BackendKind::Cpu;
    int threads = o_.cpu_threads > 0 ? o_.cpu_threads : int(std::thread::hardware_concurrency());
    if (cpu && !cpu_) cpu_ = make_cpu_backend();
    Exec ex(be, cpu ? cpu_.get() : nullptr, threads, o_.mm_chunk);
    const size_t NH = size_t(N) * size_t(H);

    ex.mm(patch_conv_, w.P, N, w.xn);
    ex.rmsnorm(N, H, w.xn, ln_pre_, eps, w.x);
    for (const Layer& L : layers_) {
        ex.rmsnorm(N, H, w.x, L.attn_norm, eps, w.xn);
        ex.mm(L.wq, w.xn, N, w.q);
        ex.mm(L.wk, w.xn, N, w.k);
        ex.mm(L.wv, w.xn, N, w.v);
        ex.rope(N, nh, hd, w.cs, w.q, w.k);
        ex.attention(N, nh, hd, scale, w.q, w.k, w.v, w.a);
        ex.mm(L.wo, w.a, N, w.q);
        ex.add(NH, w.x, w.q, w.x);
        ex.rmsnorm(N, H, w.x, L.ffn_norm, eps, w.xn);
        for (int c0 = 0; c0 < N; c0 += w.ffn) {
            const int n = std::min(w.ffn, N - c0);
            const float* xi = w.xn + size_t(c0) * size_t(H);
            ex.mm(L.w1, xi, n, w.g);
            ex.mm(L.w3, xi, n, w.u);
            ex.silu_mul(size_t(n) * size_t(I), w.g, w.u, w.g);
            ex.mm(L.w2, w.g, n, w.a);
            ex.add(size_t(n) * size_t(H), w.x + size_t(c0) * size_t(H), w.a, w.x + size_t(c0) * size_t(H));
        }
        be.submit();   // deferred Metal: the GPU starts on this layer while the next one is encoded
    }
    const float* y = w.x;
    if (pre_mm_) {
        ex.rmsnorm(N, H, w.x, pre_mm_, p_.pre_mm_eps, w.xn);
        y = w.xn;
    }
    const float* m = y;
    if (p_.projector == "patch_merge") {
        ex.mm(merging_, y, w.ntok, w.q);   // y as [ntok, s*s*H]: merge blocks are consecutive rows
        m = w.q;
    }
    ex.mm(w_in_, m, w.ntok, w.t1);
    ex.gelu(size_t(w.ntok) * size_t(p_.text_dim), w.t1);
    ex.mm(w_out_, w.t1, w.ntok, w.t2);
    be.flush();
}

void VisionModel::encode(Backend& be, const float* patches, int rows, int cols, float* out) {
    const auto t0 = std::chrono::steady_clock::now();
    const int s = p_.projector == "patch_merge" ? p_.merge : 1, s2 = s * s;
    if (rows <= 0 || cols <= 0 || rows % s || cols % s)
        throw std::invalid_argument("vision: patch grid " + std::to_string(rows) + "x" + std::to_string(cols) +
                                    " is not a positive multiple of the merge size");
    if (int64_t(rows) * cols > (int64_t(1) << 24)) throw std::invalid_argument("vision: patch grid too large");
    const int N = rows * cols, ntok = N / s2, H = p_.hidden, hd = p_.head_dim, PD = p_.patch_dim();
    const Layout L = layout(p_, N, ntok, o_.ffn_chunk);
    const size_t pg = page_size(), bytes = (L.total * 4 + pg - 1) / pg * pg;
    void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem == MAP_FAILED) throw std::bad_alloc();
    // Cleanup on every path: nothing queued may still reference the workspace when it is
    // unregistered and unmapped.
    struct Guard {
        Backend& be;
        void* mem;
        size_t bytes;
        bool was_deferred;
        ~Guard() {
            try {
                be.flush();
            } catch (...) {
                // a failed command buffer: the region goes away regardless
            }
            be.unregister_region(mem, bytes);
            if (!was_deferred) be.set_deferred(false);
            munmap(mem, bytes);
        }
    } guard{be, mem, bytes, be.deferred()};
    be.register_region(mem, bytes);
    if (!guard.was_deferred) be.set_deferred(true);

    float* f = static_cast<float*>(mem);
    Plan w;
    w.rows = rows;
    w.cols = cols;
    w.N = N;
    w.ntok = ntok;
    w.ffn = L.ffn;
    w.P = f + L.P;
    w.x = f + L.x;
    w.xn = f + L.xn;
    w.q = f + L.qkv;
    w.k = w.q + size_t(N) * size_t(H);
    w.v = w.k + size_t(N) * size_t(H);
    w.a = f + L.a;
    w.cs = f + L.cs;
    w.g = f + L.g;
    w.u = f + L.u;
    w.t1 = f + L.t1;
    w.t2 = f + L.t2;
    w.bytes = bytes;

    // Token order: merge-block-major (see vision.hpp). Token tau -> block t = tau / s2, j = tau % s2
    // (row-major in the block), patch (row, col) = (R*s + j/s, C*s + j%s), (R, C) = block grid pos.
    // RoPE table per token: pair k < hd/4 -> row * f[2k], pair hd/4 + k -> col * f[2k+1].
    const int q4 = hd / 4;
    std::vector<float> freqs(size_t(hd / 2));
    for (int i = 0; i < hd / 2; ++i)   // torch: 1.0 / (theta ** (arange(0, hd, 2).float() / hd)), float32
        freqs[size_t(i)] = 1.0f / std::pow(float(p_.rope_theta), float(2 * i) / float(hd));
    const int bc = cols / s;
    for (int tau = 0; tau < N; ++tau) {
        const int t = tau / s2, j = tau % s2;
        const int r = (t / bc) * s + j / s, c = (t % bc) * s + j % s;
        std::memcpy(w.P + size_t(tau) * size_t(PD), patches + (size_t(r) * size_t(cols) + size_t(c)) * size_t(PD), size_t(PD) * 4);
        float* cs = w.cs + size_t(tau) * size_t(hd);
        for (int k = 0; k < hd / 2; ++k) {
            const float ang = k < q4 ? float(r) * freqs[size_t(2 * k)] : float(c) * freqs[size_t(2 * (k - q4) + 1)];
            cs[2 * k] = float(std::cos(double(ang)));
            cs[2 * k + 1] = float(std::sin(double(ang)));
        }
    }
    const double copy_ms = ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    run(be, w);
    st_.gpu_ms = ms_since(t1);
    std::memcpy(out, w.t2, size_t(ntok) * size_t(p_.text_dim) * 4);
    st_.copy_in_ms = copy_ms;
    st_.workspace_bytes = bytes;
    st_.patches = N;
    st_.tokens = ntok;
    st_.total_ms = ms_since(t0);
}

}  // namespace nemo
