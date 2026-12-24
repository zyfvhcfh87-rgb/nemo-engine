#include "core/model.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include <sys/mman.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>
#endif

#include "core/json_min.hpp"

namespace nemo {

std::string default_arena_warmstart_path() {
    const char* home = std::getenv("HOME");
    const std::string base = (home && *home) ? std::string(home) : std::string(".");
    return base + "/.cache/nemo-engine/arena-warmstart.bin";
}

uint64_t clamp_arena_budget(uint64_t requested_bytes, uint64_t avail_bytes, uint64_t planned_bytes,
                            bool sampled, bool* clamped) {
    if (clamped) *clamped = false;
    if (!sampled) return requested_bytes;
    constexpr uint64_t kReserve = 6ull << 30;
    constexpr uint64_t kFloor = 8ull << 30;
    const uint64_t headroom =
        avail_bytes > planned_bytes + kReserve ? avail_bytes - planned_bytes - kReserve : 0;
    const uint64_t allowed = std::max<uint64_t>(headroom, kFloor);
    if (allowed < requested_bytes) {
        if (clamped) *clamped = true;
        return allowed;
    }
    return requested_bytes;
}

namespace {
constexpr uint64_t kMiB = uint64_t(1) << 20;
uint64_t al256(uint64_t b) { return (b + 255) / 256 * 256; }
// grow_private / stage(): doubling from `min_cap` until >= bytes.
uint64_t pow2_cap(uint64_t bytes, uint64_t min_cap) {
    uint64_t c = min_cap;
    while (c < bytes) c *= 2;
    return c;
}
// A private reusable buffer at its largest: cap, plus the replaced half-size buffer that queued
// work still references while the grown one is in use (grow_private keeps it alive via the
// command buffer). No growth above the minimum -> no transient.
uint64_t private_peak(uint64_t bytes, uint64_t min_cap) {
    if (bytes == 0) return 0;
    const uint64_t c = pow2_cap(bytes, min_cap);
    return c > min_cap ? c + c / 2 : c;
}
}  // namespace

StagingBound prefill_staging_bound(const StagingShape& s) {
    StagingBound b;
    if (s.chunk <= 0 || s.ctx <= 0) return b;
    const uint64_t N = uint64_t(s.chunk), ctx = uint64_t(s.ctx);
    const uint64_t rows_out = s.logits_rows < 0 ? N : uint64_t(s.logits_rows);
    // ---- shared staging: what one forward still stages (backend_metal.mm Call::in/out/scratch) ----
    //  * DSA sparse MQA lse (single-split route): N x HQ x 4 per DSA layer
    //  * per MoE layer: experts() call tables (GroupTile / CallXY / MatvecCall, <= 48 B per call
    //    in two pairs) + moe_combine token ids / weights (8 B per call); NC <= N x top_k
    //  * per op: 256-B alignment of every staged argument -- 4 KiB of slack per layer
    uint64_t D = 0;
    D += uint64_t(std::max(0, s.n_dsa)) * al256(N * uint64_t(std::max(0, s.dsa_hq)) * 4);
    const uint64_t nc = N * uint64_t(std::max(0, s.top_k));
    D += uint64_t(std::max(0, s.n_moe)) * (2 * al256(nc * 32) + 2 * al256(nc * 16) + 2 * al256(nc * 4));
    D += uint64_t(std::max(0, s.n_gdp) + std::max(0, s.n_dsa) + std::max(0, s.n_moe) + 4) * 4096;
    const uint64_t B = s.block_rows > 0 ? uint64_t(s.block_rows) : 0, bnc = B * uint64_t(std::max(0, s.top_k));
    if (B) {
        // Block prefill waits for the GPU after every MoE layer, so the staging of at most all DSA
        // layers + one MoE layer is alive at once: per chunk piece the lse and 4 KiB of slack per
        // layer, the call tables of the whole block, and 4 KiB per experts() op.
        const uint64_t pieces = (B + N - 1) / N + 1;
        const uint64_t ops = bnc / uint64_t(kBlockExpertCalls) + 512 / uint64_t(kBlockWaveExperts) + 2;
        uint64_t Db = uint64_t(std::max(0, s.n_dsa)) * pieces * al256(N * uint64_t(std::max(0, s.dsa_hq)) * 4);
        Db += pieces * uint64_t(std::max(0, s.n_gdp) + std::max(0, s.n_dsa) + 4) * 4096;
        if (s.n_moe > 0) Db += 2 * al256(bnc * 32) + 2 * al256(bnc * 16) + 2 * al256(bnc * 4) + (ops + pieces) * 4096;
        D = std::max(D, Db);
        b.workspace = ((B * uint64_t(s.block_row) + N * uint64_t(s.block_part)) * 4 + 64 * 256 + 16383) / 16384 * 16384;
    }
    b.shared_demand = D;
    b.readout = rows_out * uint64_t(std::max(0, s.vocab)) * 4;
    // stage(): a buffer is retired only when a request does not fit (cap_i < used_i + next need),
    // so the buffers held before the readout sum to < 2 D plus the last one; the readout (the
    // last staged request of a forward) adds at most one more buffer. Each cap is a doubling of
    // 4 MiB that fits the largest request, and the buffer kept from an earlier forward is no
    // larger (same shape): held <= 2 D + 2 C(max(D, readout)).
    b.shared = 2 * D + 2 * pow2_cap(std::max(D, b.readout), 4 * kMiB);
    // ---- private reusable buffers ----
    // GDP mixer conv / gate / output planes (6 per call, 256-B aligned), one call at a time.
    if (s.n_gdp > 0 && s.gdp_row > 0) b.gdp = private_peak(N * uint64_t(s.gdp_row) * 4 + 6 * 256, kMiB);
    // Routed-expert hidden h: NC x hidden x 4 per experts() call.
    if (s.n_moe > 0 && s.expert_hidden > 0) b.experts = private_peak(std::max(nc, std::min(bnc, uint64_t(kBlockExpertCalls))) * uint64_t(s.expert_hidden) * 4, kMiB);
    if (s.n_dsa > 0 && s.indexer) {
        // indexer scores: passes of rows x ld(keys) x 4 <= dsa_scores_cap (one row at least)
        const uint64_t ld = (ctx + 3) & ~uint64_t(3);
        b.dsa_scores = private_peak(std::max(std::min(N * ld * 4, s.dsa_scores_cap), ld * 4), kMiB);
        // multi-threadgroup top-k state: <= 16 rows x (5128 + 16 x 256 segments) x 4 B < 1 MiB
        b.dsa_topk = kMiB;
    }
    if (s.n_dsa > 0 && s.mqa_split_keys > 0 && s.dsa_topk > 0 && s.dsa_hq > 0 && s.dsa_hd > 0) {
        // split-K MQA partials: passes of <= 32 MiB (kMqaPartBytes), splits <= 64
        const uint64_t ns = std::min<uint64_t>(64, std::max<uint64_t>(1, (uint64_t(s.dsa_topk) + uint64_t(s.mqa_split_keys) - 1) /
                                                                             uint64_t(s.mqa_split_keys)));
        const uint64_t hq = uint64_t(s.dsa_hq), hd = uint64_t(s.dsa_hd);
        const uint64_t per_q = ns * hq * (hd + 1) * 4;
        const uint64_t rows = std::min<uint64_t>(N, std::max<uint64_t>(1, (uint64_t(32) << 20) / per_q));
        b.mqa = private_peak(al256(rows * ns * hq * hd * 4) + rows * ns * hq * 4, kMiB);
    }
    // split-K tensor-unit projections: n x rows x splits x 4 with rows x splits < 64 x 256
    b.mma = private_peak(N * 65536, 16 * kMiB);
    b.margin = 32 * kMiB;
    b.total = b.shared + b.gdp + b.experts + b.dsa_scores + b.dsa_topk + b.mqa + b.mma + b.workspace + b.margin;
    return b;
}

StagingShape released_staging_shape(int chunk, int64_t ctx, int block) {
    StagingShape s;
    s.chunk = chunk;
    s.ctx = ctx;
    s.n_gdp = 32;
    s.gdp_row = 24 * 128 + 24 * 3 * 128 + 24 * 3 * 64 + 24 * 3 + 24 + 24 * 64;   // 18,528 floats
    s.n_dsa = 8;
    s.dsa_hq = 16;
    s.dsa_hd = 256;
    s.dsa_topk = 2048;
    s.indexer = true;
    s.n_moe = 28;
    s.top_k = 10;
    s.expert_hidden = 4096;
    s.vocab = 262144;
    s.mqa_split_keys = BackendOptions{}.mqa_split_keys;
    s.dsa_scores_cap = BackendOptions{}.dsa_scores_bytes;
    if (block >= 2 * chunk) {
        s.block_rows = int(std::min<int64_t>(ctx, int64_t(block) + EngineConfig{}.prefill_block_min - 1));
        // dim 3072 x 3 residual streams, 512 experts, latent 768 (NemoModel::staging_shape's sums)
        s.block_row = 3 * 3072 + 3 * 512 + 768 + 10 * 768 + 3072;
        // 7 x dim + GDP projections + DSA buffers + 2 x latent + shared expert + dense FFN (<= 16384)
        s.block_part = 7 * 3072 + (18528 + 24 * 64) + (2 * 16 * 256 + 2 * 256 + 128 + 3072 + 4 * 128 + 4 + 2048) + 2 * 768 +
                       4096 + 16384;
    }
    return s;
}

std::vector<PrefillStep> group_prefill_blocks(const std::vector<TokenRange>& fw, const std::vector<int64_t>& stops,
                                              int block, int block_min) {
    std::vector<PrefillStep> out;
    int64_t widest = 0;
    for (const TokenRange& r : fw) widest = std::max(widest, r.n());
    const bool on = block > 0 && int64_t(block) >= 2 * widest;
    const int64_t B = block, lo = std::max(1, std::min(block_min, block));
    for (size_t i = 0; i < fw.size();) {
        size_t j = i + 1;   // [i, j): up to the next stop
        while (j < fw.size() && !std::binary_search(stops.begin(), stops.end(), fw[j - 1].end)) ++j;
        const int64_t rows = fw[j - 1].end - fw[i].begin;
        if (!on || rows < lo) {
            for (; i < j; ++i) out.push_back({i, 1});
        } else if (B == 2048 && lo <= 512 && j == fw.size() && fw[i].begin - fw.front().begin >= B &&
                   widest <= 512 && rows >= 1024 + lo && rows < 2048 + lo) {
            // End a long scan with two shorter passes. Keep chunk boundaries and never
            // split across a checkpoint or strand a sub-minimum suffix.
            size_t k = i + 1;
            while (k < j && fw[k].end - fw[i].begin <= 1024) ++k;
            out.push_back({i, k - i});
            i = k;
        } else if (rows < B + lo) {
            out.push_back({i, j - i});
            i = j;
        } else {
            size_t k = i + 1;
            while (k < j && fw[k].end - fw[i].begin <= B) ++k;
            out.push_back({i, k - i});
            i = k;
        }
    }
    return out;
}

uint64_t auto_arena_bytes(uint64_t ram_bytes, uint64_t dense_bytes, uint64_t planned_bytes, uint64_t staging_bytes) {
    if (!ram_bytes) return kArenaLegacyMaxBytes;
    constexpr double kGiB = double(1ull << 30);
    double a = std::floor((0.60 * double(ram_bytes) - double(dense_bytes) - double(planned_bytes) - double(staging_bytes)) / kGiB);
    a = std::max(8.0, std::min(24.0, a));
    return uint64_t(a) << 30;
}

uint64_t auto_max_request_bytes(double target_gb, uint64_t planned_bytes) {
    constexpr double kGiB = double(1ull << 30);
    if (!(target_gb > 0)) return kArenaMaxBytes;
    const double room = target_gb * kGiB - double(planned_bytes);
    if (room <= 0) return 0;
    const uint64_t a = uint64_t(std::floor(room / kGiB)) << 30;
    return std::min<uint64_t>(a, kArenaMaxBytes);
}

ArenaExtClamp clamp_arena_budget_ext(uint64_t requested_bytes, uint64_t avail_bytes, uint64_t planned_bytes,
                                     uint64_t staging_bytes, uint64_t reserve_bytes, bool sampled) {
    ArenaExtClamp r;
    r.effective = std::min<uint64_t>(requested_bytes, kArenaMaxBytes);
    if (r.effective < requested_bytes) {
        r.clamped = true;
        r.reason = "max_buffer";
    }
    if (sampled) {
        const uint64_t need = planned_bytes + staging_bytes + reserve_bytes;
        r.headroom = avail_bytes > need ? avail_bytes - need : 0;
        const uint64_t allowed = r.headroom >> 30 << 30;   // whole GiB, never above the headroom
        if (allowed < r.effective) {
            r.effective = allowed;
            r.clamped = true;
            r.reason = "headroom";
        }
    }
    if (r.effective < kArenaExtMinBytes) {
        r.fail = true;
        r.reason = r.clamped ? "headroom_below_min" : "request_below_min";
    } else if (r.effective < kArenaExtWarnBytes) {
        r.low = true;
    }
    return r;
}

// =====================================================================================
// params.json
// =====================================================================================
namespace {
constexpr uint64_t kWarmFnvOffset = 14695981039346656037ull;
constexpr uint64_t kWarmFnvPrime = 1099511628211ull;
uint64_t warm_fnv64_update(uint64_t h, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= kWarmFnvPrime;
    }
    return h;
}
// avail = free + inactive + speculative pages * page size from host_statistics64
// (docs/research/residency-set-spike.md §6). Returns false when unavailable.
bool sample_avail_bytes(uint64_t* out) {
#ifdef __APPLE__
    const mach_port_t host = mach_host_self();
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS)
        return false;
    vm_size_t ps = 0;
    if (host_page_size(host, &ps) != KERN_SUCCESS || ps == 0) ps = 4096;
    *out = (uint64_t(vm.free_count) + uint64_t(vm.inactive_count) + uint64_t(vm.speculative_count)) * uint64_t(ps);
    return true;
#else
    (void)out;
    return false;
#endif
}

const Value* find(const Value& v, const char* key) {
    if (v.t != Value::T::Obj) return nullptr;
    auto it = v.obj->m.find(key);
    return it == v.obj->m.end() || it->second.t == Value::T::Null ? nullptr : &it->second;
}
double num(const Value& v, const char* key, double dflt) { const Value* x = find(v, key); return x ? x->as_num() : dflt; }
int inum(const Value& v, const char* key, int dflt) { return int(num(v, key, dflt)); }
bool flag(const Value& v, const char* key, bool dflt) { const Value* x = find(v, key); return x ? x->as_bool() : dflt; }
std::string str(const Value& v, const char* key, const std::string& dflt) { const Value* x = find(v, key); return x ? x->as_str() : dflt; }
std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
void read_dsa(const Value* d, ref::DsaDims& out, float* eps) {
    if (!d) return;
    out.topk = inum(*d, "topk", out.topk);
    out.HI = inum(*d, "n_heads", out.HI);
    out.DI = inum(*d, "head_dim", out.DI);
    if (eps) *eps = float(num(*d, "norm_eps", *eps));
}
}  // namespace

ModelParams ModelParams::from_json_text(const std::string& text) {
    const Value root = Json::parse_object(text);
    ModelParams p;
    p.dim = inum(root, "dim", p.dim);
    p.n_layers = inum(root, "n_layers", p.n_layers);
    p.vocab_size = inum(root, "vocab_size", p.vocab_size);
    p.hidden_dim = inum(root, "hidden_dim", p.hidden_dim);
    p.norm_eps = float(num(root, "norm_eps", p.norm_eps));
    p.max_seq_len = int64_t(num(root, "max_seq_len", double(p.max_seq_len)));
    p.tied_embeddings = flag(root, "tied_embeddings", false);
    p.hybrid_layer_pattern = str(root, "hybrid_layer_pattern", "");
    p.clamp_scale = float(num(root, "squared_relu_tanh_clamp_scale", 0.0));
    p.dsa.HQ = inum(root, "n_heads", p.dsa.HQ);
    p.dsa.HD = inum(root, "head_dim", p.dsa.HD);
    if (inum(root, "n_kv_heads", 1) != 1) throw std::runtime_error("params: DSA attention is MQA, n_kv_heads must be 1");
    p.dsa.group = std::min(128, p.dsa.HD);
    if (const Value* g = find(root, "gdp")) {
        p.gdp.H = inum(*g, "n_qk_heads", p.gdp.H);
        if (inum(*g, "n_v_heads", p.gdp.H) != p.gdp.H) throw std::runtime_error("params: gdp n_v_heads != n_qk_heads");
        p.gdp.DK = inum(*g, "qk_head_dim", p.gdp.DK);
        p.gdp.DV = inum(*g, "v_head_dim", p.gdp.DV);
        p.gdp.NH = inum(*g, "num_householder", p.gdp.NH);
        p.gdp.KCONV = inum(*g, "conv_kernel_size", p.gdp.KCONV);
        const Value* dec = find(*g, "decay");
        const Value* lb = dec ? find(*dec, "lower_bound") : find(*g, "decay_lower_bound");
        if (lb) { p.gdp_has_lower_bound = true; p.gdp_decay_lower_bound = float(lb->as_num()); }
        if (str(*g, "output_gate", "mamba2") != "mamba2") throw std::runtime_error("params: gdp.output_gate must be mamba2");
    }
    if (const Value* r = find(root, "residual")) {
        if (const Value* w = find(*r, "wide_residual")) {
            p.n_residuals = inum(*w, "num_residuals", 1);
            if (const Value* ret = find(*w, "retention")) p.max_forget = float(num(*ret, "max_forget", 0.0));
        }
    }
    if (const Value* m = find(root, "moe")) {
        p.n_experts = inum(*m, "num_experts", p.n_experts);
        p.top_k = inum(*m, "num_experts_per_tok", p.top_k);
        p.expert_hidden = inum(*m, "expert_hidden_dim", p.expert_hidden);
        p.expert_latent = inum(*m, "expert_latent_dim", p.expert_latent);
        p.n_shared = inum(*m, "num_shared_experts", 1);
        p.routed_scale = float(num(*m, "routed_scale", 1.0));
        p.bias_space = str(*m, "router_bias_space", "score") == "logit" ? router::BiasSpace::Logit : router::BiasSpace::Score;
        if (str(*m, "renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID")
            throw std::runtime_error("params: only moe.renorm_strategy NORMALIZED_SIGMOID is implemented");
    }
    if (const Value* d = find(root, "dsa")) {
        read_dsa(d, p.dsa, &p.dsa_norm_eps);
        p.kv_scale_floor = float(num(*d, "fp8_kv_cache_scale_floor", 0.0));
        p.dsa_sharing = str(*d, "sharing", "");
    }
    if (const Value* q = find(root, "quantization")) p.quant_fp8 = str(*q, "qformat_weight", "") == "fp8_e4m3";
    if (const Value* m = find(root, "mtp")) {
        p.has_mtp = true;
        p.mtp_depth = inum(*m, "depth", 0);
        p.mtp_is_moe = flag(*m, "is_moe", false);
        p.mtp_shortcut_moe = flag(*m, "shortcut_moe", false);
        p.mtp_norm_strategy = str(*m, "norm_strategy", "eagle");
        p.mtp_dsa = p.dsa;
        read_dsa(find(*m, "dsa"), p.mtp_dsa, nullptr);
        if (inum(*m, "n_layers", 1) != 1) throw std::runtime_error("params: only a 1-layer MTP head is wired");
    }
    p.vision = VisionParams::from_json_text(text);
    return p;
}

ModelParams ModelParams::load(const std::string& path) { return from_json_text(read_file(path)); }

int TRef::cols() const {
    int64_t c = 1;
    for (size_t i = 1; i < shape.size(); ++i) c *= shape[i];
    return int(c);
}

ref::DenseW TRef::dense() const {
    ref::DenseW w;
    w.p = p;
    w.dt = ref::wdtype_of(dt);
    w.rows = rows();
    w.cols = cols();
    w.scale = scale;
    w.s_rows = s_rows;
    w.s_cols = s_cols;
    w.wide = wide;
    return w;
}

const char* layer_kind_name(LayerKind k) {
    switch (k) {
        case LayerKind::Gdp: return "gdp";
        case LayerKind::Dsa: return "dsa";
        case LayerKind::Moe: return "moe";
        case LayerKind::Dense: return "dense";
        case LayerKind::Readout: return "readout";
        case LayerKind::Mtp: return "mtp";
    }
    return "?";
}

const char* OpProfile::name(int k) {
    static const char* n[kN] = {"GDP mixer", "DSA mixer", "MoE FFN", "dense FFN", "readout", "MTP head"};
    return k >= 0 && k < kN ? n[k] : "?";
}

// =====================================================================================
// weights bound per block
// =====================================================================================
struct ConnW {          // wide-residual connection (reader + writer)
    std::vector<float> read, write, retention;  // [S] fp32 logits
};
struct DsaW {
    TRef wq, wk, wv, wo;
    bool has_indexer = false;
    TRef iwq_b, iwk, iwp;
    std::vector<float> iq_norm_w, iq_norm_b, ik_norm_w, ik_norm_b;
};
struct GdpW {
    TRef wq, wk, wv, w_beta, w_decay, wo_gate, wo;
    ref::GdpParams gp;
};
struct NemoModel::MoeW {
    TRef gate, down, up, sh_w1, sh_w2;
    std::vector<float> bias, lat_norm;
    int layer_id = -1;  // expert_ranges key
};
struct NemoModel::BlockW {
    const Block* b = nullptr;
    std::vector<float> attn_norm, ffn_norm, sc_norm, sc_read;
    ConnW ac, fc;
    GdpW gdp;
    DsaW dsa;
    MoeW moe;
    TRef ffn_w1, ffn_w2;
};
struct NemoModel::MtpW {
    TRef linear;
    std::vector<float> norm_e, norm_h, norm, attn_norm, ffn_norm, sc_norm;
    DsaW dsa;
    MoeW moe;
    bool is_moe = false;
    TRef ffn_w1, ffn_w2;
};
// Deferred load-time BF16 -> FP8 conversion (wref): codes row-independent, filled row-parallel
// in run_fp8_jobs() after bind_weights collects every job.
struct NemoModel::Fp8Job {
    const uint8_t* src = nullptr;   // BF16 rows [R, C]
    const float* scale = nullptr;   // [sr, scn]
    uint8_t* codes = nullptr;       // [R, C]
    int R = 0, C = 0, bm = 1, bn = 1;
};

TRef NemoModel::tref(const std::string& name, bool required) const {
    const TensorMeta* t = ws_.tensor(name);
    if (!t) {
        if (required) throw std::runtime_error("model: missing tensor " + name);
        return TRef{};
    }
    consumed_.push_back(name);
    return TRef{ws_.data(*t), t->dt, t->shape};
}

TRef NemoModel::wref(const std::string& name, bool required) {
    TRef t = tref(name, required);
    if (!t) return t;
    const std::string base = name.size() >= 6 && name.compare(name.size() - 6, 6, "weight") == 0
                                 ? name.substr(0, name.size() - 6) : name + ".";
    if (ws_.tensor(base + "qscale_act")) consumed_.push_back(base + "qscale_act");  // dynamic act scale: not emulated
    std::string sname = base + "qscale_weight";
    const TensorMeta* sc = ws_.tensor(sname);
    if (!sc) { sname = base + "weight_scale"; sc = ws_.tensor(sname); }
    if (!sc) {
        if (t.dt == "F8_E4M3") throw std::runtime_error("model: FP8 weight without qscale_weight/weight_scale: " + name);
        return t;
    }
    consumed_.push_back(sname);
    // BF16 + scale without a quantization block: the fork serves the layer in BF16 and
    // drops the scale (nvidia/model.py:981-1012 bf16_linears; configs/mistral.py:287-316).
    if (t.dt != "F8_E4M3" && !(t.dt == "BF16" && p_.quant_fp8)) return t;
    const size_t ns = sc->n / ref::dtype_size(sc->dt);
    std::vector<float> sv(ns);
    if (sc->dt == "U8") {        // E8M0 exponents (mxfp8_scale_exponents form)
        const uint8_t* e = ws_.data(*sc);
        for (size_t i = 0; i < ns; ++i) sv[i] = ref::e8m0_to_f32(e[i]);
    } else {
        sv = ref::to_f32(ws_.data(*sc), ns, sc->dt);
    }
    int sr = 1, scn = 1;
    if (sc->shape.size() == 2) { sr = int(sc->shape[0]); scn = int(sc->shape[1]); }
    else if (sc->shape.size() == 1 && sc->shape[0] > 1) sr = int(sc->shape[0]);   // per output row
    if (size_t(sr) * size_t(scn) != ns || sr <= 0 || scn <= 0 || t.rows() % sr || t.cols() % scn)
        throw std::runtime_error("model: FP8 scale shape of " + sname + " does not tile " + name);
    float* scale = wmem_->make<float>(sv.size());       // page-aligned, registered: bound in place
    std::copy(sv.begin(), sv.end(), scale);
    t.scale = scale;
    t.s_rows = sr;
    t.s_cols = scn;
    if (t.dt == "BF16") {
        // Load-time quantization, fork quantize_weight_to_mxfp8 (nvidia/model.py:152-181):
        // code = e4m3_rne(clamp(w / scale, -448, 448)). Deferred: run_fp8_jobs() fills the
        // codes row-parallel after bind_weights (each row's codes depend only on that row).
        const int R = t.rows(), C = t.cols(), bm = R / sr, bn = C / scn;
        uint8_t* codes = wmem_->make<uint8_t>(size_t(R) * size_t(C));
        fp8_jobs_.push_back(Fp8Job{t.p, t.scale, codes, R, C, bm, bn});
        fp8_quant_bytes_ += uint64_t(R) * uint64_t(C) * 2;
        t.p = codes;
        t.dt = "F8_E4M3";
    }
    return t;
}

void NemoModel::run_fp8_jobs() {
    if (fp8_jobs_.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    struct Blk { size_t j; int r0, r1; };
    std::vector<Blk> blocks;
    size_t nrows = 0;
    for (size_t j = 0; j < fp8_jobs_.size(); ++j) {
        const Fp8Job& J = fp8_jobs_[j];
        nrows += size_t(J.R);
        for (int r0 = 0; r0 < J.R; r0 += 256) blocks.push_back(Blk{j, r0, std::min(J.R, r0 + 256)});
    }
    std::atomic<size_t> next{0};
    auto worker = [&] {
        for (size_t b; (b = next.fetch_add(1, std::memory_order_relaxed)) < blocks.size();) {
            const Blk& bl = blocks[b];
            const Fp8Job& j = fp8_jobs_[bl.j];
            for (int r = bl.r0; r < bl.r1; ++r) {
                const size_t row = size_t(r) * size_t(j.C);
                const float* sc = j.scale + size_t(r / j.bm) * size_t(j.C / j.bn);
                for (int c = 0; c < j.C; ++c) {
                    const size_t i = row + size_t(c);
                    const float w = ref::bf16_to_f32(uint16_t(j.src[2 * i] | (j.src[2 * i + 1] << 8)));
                    const float q = w / sc[size_t(c / j.bn)];
                    j.codes[i] = ref::fp8_e4m3_encode(std::min(std::max(q, -448.f), 448.f));
                }
            }
        }
    };
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    nt = std::min(nt, std::max(1u, unsigned(blocks.size())));
    if (nrows < 4096) nt = 1;
    std::vector<std::thread> ts;
    for (unsigned i = 1; i < nt; ++i) ts.emplace_back(worker);
    worker();
    for (std::thread& t : ts) t.join();
    fp8_quant_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    fp8_jobs_.clear();
}

const char* lm_head_name(LmHead h) { return h == LmHead::Int8 ? "int8" : "bf16"; }
LmHead lm_head_of(const std::string& s) {
    if (s == "bf16") return LmHead::Bf16;
    if (s == "int8") return LmHead::Int8;
    throw std::invalid_argument("lm head must be bf16 or int8, got '" + s + "'");
}

// Lm-head readout (lm-head round, REPORT-lmhead.md). The matrix is vocab x dim (262144 x
// 3072 = 1.6 GB BF16) and is streamed once per forwarded token, so its kernel is
// bandwidth-bound: mark it `wide` (vectorized Metal kernel) and, with LmHead::Int8,
// replace it by int8 codes + per-(row, group) f32 scales in registered memory (wmem_).
// The BF16 mapping is then never read again by the readout (embeddings still read their
// own rows when tied). A non-BF16 head (FP8 + scale from a quantized checkpoint) is kept
// as is: noted, not re-quantized.
void NemoModel::prepare_lm_head() {
    output_.wide = true;
    if (cfg_.lm_head != LmHead::Int8) return;
    if (output_.dt != "BF16") {
        sched_.notes.push_back("lm head is " + output_.dt + ", not BF16: --lm-head int8 ignored, served as stored");
        return;
    }
    const auto hq0 = std::chrono::steady_clock::now();
    // Scale block: lm_head_group columns, or gcd(group, dim) when it does not divide dim
    // (synthetic dim 64 -> 64). The Metal kernel needs a multiple of 16.
    const int R = output_.rows(), C = output_.cols(), G = cfg_.lm_head_group > 0 ? std::gcd(cfg_.lm_head_group, C) : 0;
    if (G <= 0 || G % 16)
        throw std::invalid_argument("lm head int8: scale block gcd(lm_head_group, dim " + std::to_string(C) + ") must be a positive multiple of 16");
    int8_t* codes = wmem_->make<int8_t>(size_t(R) * size_t(C));
    float* scales = wmem_->make<float>(size_t(R) * size_t(C / G));
    const auto hq1 = std::chrono::steady_clock::now();
    ref::quantize_i8_rows(output_.p, R, C, G, codes, scales);
    load_mark("lm_head_quantize", std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - hq1).count());
    load_mark("lm_head_alloc", std::chrono::duration<double, std::micro>(hq1 - hq0).count());
    if (cfg_.lm_head_check) {
        output_ref_ = output_;           // stays GPU-visible: no hole in register_regions
        logits_ref_.assign(size_t(R), 0.f);
    } else {
        lm_head_src_ = {output_.p, size_t(R) * size_t(C) * 2};   // dead for the GPU from here on (register_regions)
    }
    output_.p = reinterpret_cast<const uint8_t*>(codes);
    output_.dt = "I8";
    output_.scale = scales;
    output_.s_rows = R;
    output_.s_cols = C / G;
}

const char* dense_quant_name(DenseQuant q) { return q == DenseQuant::Int8 ? "int8" : "bf16"; }
DenseQuant dense_quant_of(const std::string& s) {
    if (s == "bf16" || s == "off") return DenseQuant::Off;
    if (s == "int8") return DenseQuant::Int8;
    throw std::invalid_argument("dense quantization must be bf16 or int8, got '" + s + "'");
}
const char* dense_class_name(DenseClass c) {
    static const char* const n[] = {"gdp_qkv", "gdp_gate", "gdp_out", "dsa_attn", "idx_q", "idx_k",
                                    "router", "latent", "shared", "dense_ffn", "mtp_linear"};
    const int k = int(c);
    return k >= 0 && k < int(DenseClass::kN) ? n[k] : "?";
}

// EngineConfig::dense_check: after a quantized matmul, run the BF16 original on the same
// input (staged output: synchronous) and compare per token row.
void DenseCheck::observe(Backend& be, const TRef& W, const float* X, int n, const float* Y) {
    if (W.cls < 0 || n <= 0) return;
    be.flush();   // X, Y (workspace) are host-visible from here
    {   // input range of every dense class (the tensor-unit route rounds x to fp16: |x| < 65504)
        DenseClassStats& c = cls[size_t(W.cls)];
        const size_t nx = size_t(n) * size_t(W.cols());
        for (size_t i = 0; i < nx; ++i) c.x_amax = std::max(c.x_amax, double(std::fabs(X[i])));
        ++c.x_calls;
    }
    if (!W.exact) return;
    const size_t R = size_t(W.rows()), N = size_t(n);
    ref.assign(N * R, 0.f);
    ref::DenseW e;
    e.p = W.exact;
    e.dt = ref::WDType::BF16;
    e.rows = W.rows();
    e.cols = W.cols();
    e.wide = true;
    be.matmul(e, X, n, ref.data());
    DenseClassStats& c = cls[size_t(W.cls)];
    ++c.calls;
    for (size_t t = 0; t < N; ++t) {
        double d2 = 0, r2 = 0;
        for (size_t r = 0; r < R; ++r) {
            const double d = double(Y[t * R + r]) - double(ref[t * R + r]);
            d2 += d * d;
            r2 += double(ref[t * R + r]) * double(ref[t * R + r]);
            c.max_abs = std::max(c.max_abs, std::fabs(d));
        }
        const double rel = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
        c.sum_rel += rel;
        c.max_rel = std::max(c.max_rel, rel);
        ++c.rows;
    }
}

// Every dense projection weight of the model with its class (blocks, then the MTP head).
void NemoModel::for_each_dense(const std::function<void(TRef&, DenseClass)>& f) {
    auto add = [&](TRef& t, DenseClass c) { if (t) f(t, c); };
    auto dsa = [&](DsaW& d) {
        add(d.wq, DenseClass::DsaAttn); add(d.wk, DenseClass::DsaAttn); add(d.wv, DenseClass::DsaAttn); add(d.wo, DenseClass::DsaAttn);
        add(d.iwq_b, DenseClass::IdxQ); add(d.iwk, DenseClass::IdxK); add(d.iwp, DenseClass::IdxK);
    };
    auto moe = [&](MoeW& m) {
        add(m.gate, DenseClass::Router); add(m.down, DenseClass::Latent); add(m.up, DenseClass::Latent);
        add(m.sh_w1, DenseClass::Shared); add(m.sh_w2, DenseClass::Shared);
    };
    for (BlockW& w : blocks_w_) {
        GdpW& g = w.gdp;
        add(g.wq, DenseClass::GdpQkv); add(g.wk, DenseClass::GdpQkv); add(g.wv, DenseClass::GdpQkv);
        add(g.w_beta, DenseClass::GdpGate); add(g.w_decay, DenseClass::GdpGate);
        add(g.wo_gate, DenseClass::GdpOut); add(g.wo, DenseClass::GdpOut);
        dsa(w.dsa);
        moe(w.moe);
        add(w.ffn_w1, DenseClass::DenseFfn); add(w.ffn_w2, DenseClass::DenseFfn);
    }
    if (mtp_) {
        add(mtp_->linear, DenseClass::MtpLinear);
        dsa(mtp_->dsa);
        moe(mtp_->moe);
        add(mtp_->ffn_w1, DenseClass::DenseFfn); add(mtp_->ffn_w2, DenseClass::DenseFfn);
    }
}

// Dense-quant round (REPORT-dense-quant.md): tag every dense projection with its class,
// mark them `wide` (EngineConfig::dense_wide), and with DenseQuant::Int8 replace the BF16
// weights of the classes not skipped by int8 codes + f32 scales [rows, cols / G] (the lm
// head's quantizer: symmetric per (row, G columns), G = gcd(dense_quant_group, cols)), all
// in ONE registered chunk (qmem_). The BF16 originals stay in the mapping for the host
// (and for EngineConfig::dense_check) but are left out of the GPU-visible set
// (register_regions). Rows are quantized in blocks on all cores; each row's result depends
// only on that row, so the codes are independent of the thread count.
void NemoModel::prepare_dense() {
    const auto t0 = std::chrono::steady_clock::now();
    bool skip[size_t(DenseClass::kN)] = {};
    {
        std::stringstream ss(cfg_.dense_quant_skip);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok.erase(0, tok.find_first_not_of(" \t"));
            tok.erase(tok.find_last_not_of(" \t") + 1);
            if (tok.empty() || tok == "none") continue;
            int k = 0;
            while (k < int(DenseClass::kN) && tok != dense_class_name(DenseClass(k))) ++k;
            if (k == int(DenseClass::kN)) throw std::invalid_argument("dense_quant_skip: unknown class '" + tok + "'");
            skip[k] = true;
        }
    }
    if (cfg_.dense_check && cfg_.dense_quant == DenseQuant::Int8) dq_check_ = std::make_unique<DenseCheck>();
    struct Q { TRef* t; int R, C, G; size_t codes_off, scales_off; };
    std::vector<Q> qs;
    std::map<const uint8_t*, size_t> seen;   // a tensor bound twice is quantized once
    std::vector<std::pair<TRef*, size_t>> dups;
    size_t total = 0;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    for_each_dense([&](TRef& t, DenseClass c) {
        t.cls = int8_t(c);
        t.check = dq_check_.get();   // every class: input range; quantized ones also the BF16 comparison
        if (cfg_.dense_wide) { t.wide = true; ++dq_info_.wide_tensors; }
        if (cfg_.dense_quant != DenseQuant::Int8 || skip[size_t(c)] || t.dt != "BF16") return;
        const int R = t.rows(), C = t.cols(), G = cfg_.dense_quant_group > 0 ? std::gcd(cfg_.dense_quant_group, C) : 0;
        if (G <= 0 || G % 16) {
            sched_.notes.push_back("dense int8: " + std::string(dense_class_name(c)) + " weight with " + std::to_string(C) +
                                   " columns kept BF16 (scale block gcd(group, cols) not a multiple of 16)");
            return;
        }
        if (auto it = seen.find(t.p); it != seen.end()) { dups.push_back({&t, it->second}); return; }
        seen[t.p] = qs.size();
        const size_t cb = size_t(R) * size_t(C), sb = size_t(R) * size_t(C / G) * 4;
        qs.push_back(Q{&t, R, C, G, total, total + al(cb)});
        total += al(cb) + al(sb);
    });
    if (qs.empty()) return;
    qmem_ = std::make_unique<PageArena>(total);
    uint8_t* base = static_cast<uint8_t*>(qmem_->alloc(total, 16384));
    // Jobs: (tensor, block of <= 256 rows), claimed by all cores.
    struct Job { size_t q; int r0, r1; double err2 = 0, ref2 = 0; };
    std::vector<Job> jobs;
    for (size_t i = 0; i < qs.size(); ++i)
        for (int r0 = 0; r0 < qs[i].R; r0 += 256) jobs.push_back(Job{i, r0, std::min(qs[i].R, r0 + 256)});
    std::atomic<size_t> next{0};
    const bool measure = dq_check_ != nullptr;
    auto worker = [&] {
        for (size_t j; (j = next.fetch_add(1)) < jobs.size();) {
            Job& b = jobs[j];
            const Q& q = qs[b.q];
            const int ng = q.C / q.G, rows = b.r1 - b.r0;
            const uint8_t* src = q.t->p + size_t(b.r0) * size_t(q.C) * 2;
            int8_t* codes = reinterpret_cast<int8_t*>(base + q.codes_off) + size_t(b.r0) * size_t(q.C);
            float* scales = reinterpret_cast<float*>(base + q.scales_off) + size_t(b.r0) * size_t(ng);
            ref::quantize_i8_rows(src, rows, q.C, q.G, codes, scales, 1);
            if (!measure) continue;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < q.C; ++c) {
                    const size_t i = size_t(r) * size_t(q.C) + size_t(c);
                    const double w = ref::bf16_to_f32(uint16_t(src[2 * i] | (src[2 * i + 1] << 8)));
                    const double d = double(codes[i]) * double(scales[size_t(r) * size_t(ng) + size_t(c / q.G)]) - w;
                    b.err2 += d * d;
                    b.ref2 += w * w;
                }
        }
    };
    const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> ts;
    for (unsigned i = 1; i < nt; ++i) ts.emplace_back(worker);
    worker();
    for (std::thread& t : ts) t.join();
    for (const Q& q : qs) {
        TRef& t = *q.t;
        const DenseClass c = DenseClass(t.cls);
        dq_info_.tensors += 1;
        dq_info_.bf16_bytes += uint64_t(q.R) * uint64_t(q.C) * 2;
        dq_info_.i8_bytes += uint64_t(q.R) * uint64_t(q.C) + uint64_t(q.R) * uint64_t(q.C / q.G) * 4;
        if (dq_check_) {
            DenseClassStats& st = dq_check_->cls[size_t(c)];
            ++st.tensors;
            st.params += uint64_t(q.R) * uint64_t(q.C);
        }
        t.exact = t.p;
        t.p = base + q.codes_off;
        t.dt = "I8";
        t.scale = reinterpret_cast<const float*>(base + q.scales_off);
        t.s_rows = q.R;
        t.s_cols = q.C / q.G;
        t.check = dq_check_.get();
    }
    if (dq_check_)
        for (const Job& b : jobs) {
            DenseClassStats& st = dq_check_->cls[size_t(qs[b.q].t->cls)];
            st.w_err2 += b.err2;
            st.w_ref2 += b.ref2;
        }
    for (auto& [t, qi] : dups) {
        const TRef& src = *qs[qi].t;
        const DenseClass c = DenseClass(t->cls);
        const bool w = t->wide;
        *t = src;
        t->cls = int8_t(c);
        t->wide = w;
    }
    dq_info_.quant_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    load_mark("dense_quant", dq_info_.quant_us);
}

std::vector<float> NemoModel::vecf(const std::string& name, bool required) const {
    const TensorMeta* t = ws_.tensor(name);
    if (!t) {
        if (required) throw std::runtime_error("model: missing tensor " + name);
        return {};
    }
    consumed_.push_back(name);
    return ref::to_f32(ws_.data(*t), t->n / ref::dtype_size(t->dt), t->dt);
}

namespace {
void expect_shape(const TRef& t, int rows, int cols, const std::string& what) {
    if (t.rows() != rows || t.cols() != cols)
        throw std::runtime_error("model: " + what + " shape [" + std::to_string(t.rows()) + "," + std::to_string(t.cols()) +
                                 "] != expected [" + std::to_string(rows) + "," + std::to_string(cols) + "]");
}
void expect_len(const std::vector<float>& v, size_t n, const std::string& what) {
    if (v.size() != n) throw std::runtime_error("model: " + what + " has " + std::to_string(v.size()) + " values, expected " + std::to_string(n));
}
}  // namespace

void NemoModel::bind_weights() {
    const int D = p_.dim, S = p_.n_residuals;
    auto conn = [&](const std::string& pre) {
        ConnW c;
        c.read = vecf(pre + ".reader.read_logit");
        c.write = vecf(pre + ".writer.write_logit");
        c.retention = vecf(pre + ".writer.discount.retention_logit");
        expect_len(c.read, size_t(S), pre);
        return c;
    };
    auto bind_dsa = [&](const std::string& a, const ref::DsaDims& d, bool indexer, DsaW& w) {
        w.wq = wref(a + "wq.weight"); expect_shape(w.wq, d.HQ * d.HD, D, a + "wq");
        w.wk = wref(a + "wk.weight"); expect_shape(w.wk, d.HD, D, a + "wk");
        w.wv = wref(a + "wv.weight"); expect_shape(w.wv, d.HD, D, a + "wv");
        w.wo = wref(a + "wo.weight"); expect_shape(w.wo, D, d.HQ * d.HD, a + "wo");
        w.has_indexer = indexer;
        if (!indexer) return;
        const std::string ix = a + "indexer.";
        w.iwq_b = wref(ix + "wq_b.weight"); expect_shape(w.iwq_b, d.HI * d.DI, D, ix + "wq_b");
        w.iwk = wref(ix + "wk.weight"); expect_shape(w.iwk, d.DI, D, ix + "wk");
        w.iwp = wref(ix + "weights_proj.weight"); expect_shape(w.iwp, d.HI, D, ix + "weights_proj");
        w.iq_norm_w = vecf(ix + "q_input_norm.weight");
        w.iq_norm_b = vecf(ix + "q_input_norm.bias");
        w.ik_norm_w = vecf(ix + "k_norm.weight");
        w.ik_norm_b = vecf(ix + "k_norm.bias");
        expect_len(w.ik_norm_w, size_t(d.DI), ix + "k_norm");
    };
    auto bind_moe = [&](const std::string& l, int layer_id, MoeW& w) {
        w.layer_id = layer_id;
        w.gate = tref(l + "gate.weight"); expect_shape(w.gate, p_.n_experts, D, l + "gate");
        if (w.gate.dt != "BF16") throw std::runtime_error("model: router gate must be BF16 (router_logits contract)");
        // (prepare_dense may later quantize it with DenseQuant::Int8 unless "router" is skipped.)
        w.bias = vecf(l + "router_biases"); expect_len(w.bias, size_t(p_.n_experts), l + "router_biases");
        w.down = wref(l + "routed_expert_down_proj.weight"); expect_shape(w.down, p_.expert_latent, D, l + "down_proj");
        w.lat_norm = vecf(l + "routed_expert_norm.weight"); expect_len(w.lat_norm, size_t(p_.expert_latent), l + "routed_expert_norm");
        w.up = wref(l + "routed_expert_up_proj.weight"); expect_shape(w.up, D, p_.expert_latent, l + "up_proj");
        w.sh_w1 = wref(l + "shared_experts.w1.weight"); expect_shape(w.sh_w1, p_.expert_hidden * p_.n_shared, D, l + "shared.w1");
        w.sh_w2 = wref(l + "shared_experts.w2.weight"); expect_shape(w.sh_w2, D, p_.expert_hidden * p_.n_shared, l + "shared.w2");
    };

    blocks_w_.resize(sched_.blocks.size());
    for (size_t i = 0; i < sched_.blocks.size(); ++i) {
        const Block& b = sched_.blocks[i];
        BlockW& w = blocks_w_[i];
        w.b = &b;
        const std::string m = "layers." + std::to_string(b.mixer_id) + ".";
        w.attn_norm = vecf(m + "attention_norm.weight");
        expect_len(w.attn_norm, size_t(D), m + "attention_norm");
        w.ac = conn(m + "attention_connection");
        const std::string a = m + "attention.";
        if (b.mixer == MixerKind::Gdp) {
            const ref::GdpDims& g = p_.gdp;
            GdpW& G = w.gdp;
            G.wq = wref(a + "wq.weight"); expect_shape(G.wq, g.cq(), D, a + "wq");
            G.wk = wref(a + "wk.weight"); expect_shape(G.wk, g.ck(), D, a + "wk");
            G.wv = wref(a + "wv.weight"); expect_shape(G.wv, g.cv(), D, a + "wv");
            G.w_beta = wref(a + "w_beta.weight"); expect_shape(G.w_beta, g.H * g.NH, D, a + "w_beta");
            G.w_decay = wref(a + "w_decay.weight"); expect_shape(G.w_decay, g.H, D, a + "w_decay");
            G.wo_gate = wref(a + "wo_gate.weight"); expect_shape(G.wo_gate, g.H * g.DV, D, a + "wo_gate");
            G.wo = wref(a + "wo.weight"); expect_shape(G.wo, D, g.H * g.DV, a + "wo");
            G.gp.q_conv = vecf(a + "q_conv1d.weight"); expect_len(G.gp.q_conv, size_t(g.cq() * g.KCONV), a + "q_conv1d");
            G.gp.k_conv = vecf(a + "k_conv1d.weight"); expect_len(G.gp.k_conv, size_t(g.ck() * g.KCONV), a + "k_conv1d");
            G.gp.v_conv = vecf(a + "v_conv1d.weight"); expect_len(G.gp.v_conv, size_t(g.cv() * g.KCONV), a + "v_conv1d");
            G.gp.A_log = vecf(a + "decay.A_log");
            G.gp.dt_bias = vecf(a + "decay.dt_bias");
            G.gp.o_norm = vecf(a + "o_norm.weight"); expect_len(G.gp.o_norm, size_t(g.H * g.DV), a + "o_norm");
            G.gp.norm_eps = p_.norm_eps;
            G.gp.has_lower_bound = p_.gdp_has_lower_bound;   // F14: applied by every backend
            G.gp.lower_bound = p_.gdp_decay_lower_bound;
        } else {
            bind_dsa(a, p_.dsa, b.has_indexer, w.dsa);
        }
        if (b.ffn == FfnKind::None) continue;
        const std::string f = "layers." + std::to_string(b.ffn_tensor_id) + ".";
        w.ffn_norm = vecf(f + "ffn_norm.weight");
        w.fc = conn(f + "ffn_connection");
        if (b.ffn == FfnKind::Dense) {
            w.ffn_w1 = wref(f + "ffn.ffn.w1.weight", false);
            if (!w.ffn_w1) w.ffn_w1 = wref(f + "feed_forward.w1.weight");
            w.ffn_w2 = wref(f + "ffn.ffn.w2.weight", false);
            if (!w.ffn_w2) w.ffn_w2 = wref(f + "feed_forward.w2.weight");
            expect_shape(w.ffn_w1, p_.hidden_dim, D, f + "ffn.w1");
            expect_shape(w.ffn_w2, D, p_.hidden_dim, f + "ffn.w2");
        } else {
            // Shortcut read + norm live on the mixer id (fork test_mistral_large5.py:276-335).
            w.sc_read = vecf(m + "shortcut_moe_reader.read_logit");
            w.sc_norm = vecf(m + "shortcut_moe_pre_norm.weight");
            bind_moe(f, b.ffn_tensor_id, w.moe);
        }
    }
    tok_emb_ = tref("tok_embeddings.weight");
    expect_shape(tok_emb_, p_.vocab_size, D, "tok_embeddings");
    output_ = p_.tied_embeddings ? tok_emb_ : wref("output.weight");
    expect_shape(output_, p_.vocab_size, D, "output");
    prepare_lm_head();
    final_norm_ = vecf("norm.weight");
    readout_ = vecf("wide_residual_readout.read_logit");

    if (p_.has_mtp && ws_.tensor("mtp_linear.weight")) {
        mtp_ = std::make_unique<MtpW>();
        MtpW& M = *mtp_;
        M.linear = wref("mtp_linear.weight");
        expect_shape(M.linear, D, 2 * D, "mtp_linear");
        if (p_.mtp_norm_strategy == "megatron") {
            M.norm_e = vecf("mtp_norm_e.weight");
            M.norm_h = vecf("mtp_norm_h.weight");
        }
        M.norm = vecf("mtp_norm.weight");
        const std::string l = "mtp_layers.0.";
        M.attn_norm = vecf(l + "attention_norm.weight");
        bind_dsa(l + "attention.", p_.mtp_dsa, true, M.dsa);
        M.ffn_norm = vecf(l + "ffn_norm.weight");
        M.is_moe = p_.mtp_is_moe;
        if (M.is_moe) {
            bind_moe(l, 72, M.moe);  // converter: MTP experts are expert_ranges["72"]
            if (p_.mtp_shortcut_moe) M.sc_norm = vecf(l + "shortcut_moe_pre_norm.weight");
        } else {
            M.ffn_w1 = wref(l + "ffn.ffn.w1.weight");
            M.ffn_w2 = wref(l + "ffn.ffn.w2.weight");
        }
    }
    prepare_dense();
    run_fp8_jobs();
}

// =====================================================================================
// construction
// =====================================================================================
NemoModel::NemoModel(const WeightStore& ws, const std::string& weights_dir, ModelParams p, EngineConfig cfg)
    : ws_(ws), p_(std::move(p)), cfg_(cfg) {
    load_t0_ = std::chrono::steady_clock::now();
    if (cfg_.n_slots <= 0 || cfg_.capacity <= 0 || cfg_.prefill_chunk <= 0) throw std::invalid_argument("EngineConfig: bad sizes");
    if (cfg_.prefill_block < 0 || cfg_.prefill_block_min <= 0) throw std::invalid_argument("EngineConfig: bad prefill_block");
    if (cfg_.prefix_checkpoints < 0 || cfg_.prefix_checkpoints > 64)
        throw std::invalid_argument("EngineConfig: prefix_checkpoints must be 0..64");
    start_dense_warm();   // overlaps everything below (binding, load-time FP8, caches, backend)
    load_mark("dense_warm_started");
    try {
        init_rest(weights_dir);
    } catch (...) {
        warm_stop_ = true;
        join_dense_warm();
        throw;
    }
    load_mark("ctor_end");
}

void NemoModel::load_mark(const char* name, double dur_us) {
    const double at = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - load_t0_).count();
    load_phases_.push_back(LoadPhase{name, std::max(0.0, at - dur_us), dur_us});
    if (cfg_.load_phase_cb) cfg_.load_phase_cb(load_phases_.back());
}

void NemoModel::start_dense_warm() {
    const auto dm = ws_.mapping("dense");
    const int nt = cfg_.warm_threads;
    if (nt <= 0 || !dm.first || dm.second == 0) return;
    const size_t page = size_t(getpagesize()), len = dm.second;
    const size_t per = (len / size_t(nt) + page - 1) / page * page;
    const auto t0 = std::chrono::steady_clock::now();
    warm_left_ = nt;
    for (int i = 0; i < nt; ++i) {
        const size_t a = std::min(len, size_t(i) * per), b = std::min(len, a + per);
        warm_.emplace_back([this, base = dm.first, a, b, page, t0] {
            // Read one byte per page: faults the file pages into the unified buffer cache with
            // nt faults in flight (WILLNEED adds kernel read-ahead). Reads only -- the mapping is
            // PROT_READ / MAP_PRIVATE, nothing is written.
            if (b > a) ::madvise(const_cast<uint8_t*>(base) + a, b - a, MADV_WILLNEED);
            uint32_t sink = 0;
            for (size_t o = a; o < b; o += page) {
                if (((o - a) & ((size_t(64) << 20) - 1)) == 0 && warm_stop_.load(std::memory_order_relaxed)) break;
                sink += *reinterpret_cast<const volatile uint8_t*>(base + o);
            }
            (void)sink;
            if (--warm_left_ == 0)
                warm_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        });
    }
}

void NemoModel::join_dense_warm() {
    if (warm_.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    for (std::thread& t : warm_)
        if (t.joinable()) t.join();
    warm_.clear();
    warm_wait_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void NemoModel::init_rest(const std::string& weights_dir) {
    const WeightStore& ws = ws_;
    auto phase = [&](const char* name, std::chrono::steady_clock::time_point t0) {
        load_mark(name, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    };
    auto t = std::chrono::steady_clock::now();
    // Warm-start manifest fingerprint: FNV-1a 64 over <weights_dir>/manifest.json bytes
    // (~10.8 MB, ~10-20 ms), computed once.
    manifest_hash_ = 0;
    manifest_hash_ok_ = false;
    {
        std::ifstream mf(weights_dir + "/manifest.json", std::ios::binary);
        if (mf) {
            uint64_t h = kWarmFnvOffset;
            char buf[1 << 16];
            bool read_ok = true;
            while (mf) {
                mf.read(buf, sizeof buf);
                const std::streamsize got = mf.gcount();
                if (got > 0) h = warm_fnv64_update(h, reinterpret_cast<const uint8_t*>(buf), size_t(got));
                if (mf.bad()) {
                    read_ok = false;
                    break;
                }
            }
            if (read_ok) {
                manifest_hash_ = h;
                manifest_hash_ok_ = true;
            }
        }
    }
    phase("manifest_hash", t);
    t = std::chrono::steady_clock::now();
    // ---- schedule: manifest presence first, pattern as the check ----------------------
    std::vector<std::string> names;
    names.reserve(ws.tensors().size());
    for (const auto& kv : ws.tensors()) names.push_back(kv.first);
    const ManifestCensus census = ManifestCensus::from_names(names, p_.n_layers);
    sched_ = schedule_from_manifest(census, p_.dsa_sharing);
    if (!p_.hybrid_layer_pattern.empty()) {
        if (int(p_.hybrid_layer_pattern.size()) != p_.n_layers)
            throw std::runtime_error("params: len(hybrid_layer_pattern) != n_layers (fork configs/mistral.py:538-542)");
        const std::vector<std::string> mm = reconcile(sched_, p_.hybrid_layer_pattern, p_.dsa_sharing);
        if (!mm.empty()) {
            std::string msg = "schedule: manifest disagrees with hybrid_layer_pattern:";
            for (size_t i = 0; i < mm.size() && i < 8; ++i) msg += "\n  " + mm[i];
            if (cfg_.strict_pattern) throw std::runtime_error(msg);
            sched_.notes.push_back(msg);
        }
    } else {
        sched_.notes.push_back("no hybrid_layer_pattern in params: schedule is manifest-only");
    }
    wmem_ = std::make_unique<PageArena>(size_t(1) << 20);
    act_ = std::make_unique<PageArena>(size_t(4) << 20);
    phase("schedule_alloc", t);
    t = std::chrono::steady_clock::now();
    bind_weights();
    phase("bind_weights", t);
    if (fp8_quant_bytes_ > 0) load_mark("fp8_quant_total", fp8_quant_us_);

    // ---- caches (layer counts come from the schedule, not from n_layers) -------------
    t = std::chrono::steady_clock::now();
    const int n_slots = cfg_.n_slots;
    if (sched_.n_dsa > 0)
        kv_ = std::make_unique<KVCache>(KVCache::Config{sched_.n_dsa, n_slots, cfg_.capacity, 1, p_.dsa.kv_plane_row_bytes()});
    if (sched_.n_indexer > 0)
        idx_ = std::make_unique<IndexerCache>(IndexerCache::Config{sched_.n_indexer, n_slots, cfg_.capacity, 1, p_.dsa.DI});
    if (sched_.n_gdp > 0) {
        GdpStateStore::Config gc;
        gc.n_layers = sched_.n_gdp;
        // [0, n): live, [n, 2n): rollback snapshots (verify scratch), then
        // n * prefix_checkpoints checkpoint slots (prefix-ckpt, indexed from 2n), then
        // n prefix-snapshot slots (EngineConfig::gdp_prefix_bank only) at
        // (2 + prefix_checkpoints) * n + slot.
        gc.n_slots = (2 + cfg_.prefix_checkpoints + (cfg_.gdp_prefix_bank ? 1 : 0)) * n_slots;
        gc.shape = GdpShape{p_.gdp.H, p_.gdp.DK, p_.gdp.DV, p_.gdp.NH, p_.gdp.KCONV};
        gdp_ = std::make_unique<GdpStateStore>(gc);
    }
    ckpt_.assign(size_t(n_slots) * size_t(cfg_.prefix_checkpoints), PrefixCkpt{});
    if (mtp_ && cfg_.mtp_caches) {
        mtp_kv_ = std::make_unique<KVCache>(KVCache::Config{1, n_slots, cfg_.capacity, 1, p_.mtp_dsa.kv_plane_row_bytes()});
        mtp_idx_ = std::make_unique<IndexerCache>(IndexerCache::Config{1, n_slots, cfg_.capacity, 1, p_.mtp_dsa.DI});
    }
    pos_.assign(size_t(n_slots), 0);
    last_h_.assign(size_t(n_slots), std::vector<float>(size_t(p_.dim), 0.f));
    if (cfg_.gdp_prefix_bank) prefix_h_.assign(size_t(n_slots), std::vector<float>(size_t(p_.dim), 0.f));
    phase("caches", t);

    // ---- expert layout + arena ----------------------------------------------------------
    if (!sched_.moe_tensor_ids.empty()) {
        // Budget clamp (docs/research/residency-set-spike.md §6): sample avail AFTER dense is
        // loaded/warmed and dead dense.bin pages are dropped, before the arena is allocated.
        t = std::chrono::steady_clock::now();
        join_dense_warm();
        phase("dense_warm_join", t);
        t = std::chrono::steady_clock::now();
        drop_dead_dense_pages();
        phase("drop_dead_pages_clamp", t);
        t = std::chrono::steady_clock::now();
        uint64_t requested = cfg_.arena_budget;
        ArenaBudgetInfo bi;
        uint64_t effective = requested;
        // One planned set for every path (perf2-budget-exact): KV + indexer + the whole GDP store
        // (live, verify scratch, prefix checkpoints, prefix bank) + MTP caches when allocated,
        // and the prefill scratch bound of this shape (Metal).
        uint64_t planned = 0;
        if (kv_) planned += kv_->reserved_bytes();
        if (idx_) planned += idx_->reserved_bytes();
        if (gdp_) planned += gdp_->reserved_bytes();
        if (mtp_kv_) bi.mtp_bytes += mtp_kv_->reserved_bytes();
        if (mtp_idx_) bi.mtp_bytes += mtp_idx_->reserved_bytes();
        planned += bi.mtp_bytes;
        bi.planned_bytes = planned;
        bi.staging_bytes = cfg_.backend == BackendKind::Metal ? prefill_staging_bytes(staging_shape()) : 0;
        bi.dense_bytes = dense_gpu_plan_bytes();
        if (cfg_.arena_auto && !cfg_.arena_auto_max) {
            // legacy "auto": the 60 % rule on exact numbers; <= 24 GiB -> the legacy clamp below
            bi.policy = "auto";
            bi.ram_bytes = cfg_.auto_ram_bytes;
#ifdef __APPLE__
            if (!bi.ram_bytes) {
                uint64_t mem = 0;
                size_t len = sizeof mem;
                if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) bi.ram_bytes = mem;
            }
#endif
            requested = auto_arena_bytes(bi.ram_bytes, bi.dense_bytes, planned, bi.staging_bytes);
            effective = requested;
        }
        const bool extended = cfg_.arena_auto_max || requested > kArenaLegacyMaxBytes;
        if (!extended) {
            // legacy path (auto / manual <= 24 GiB): 6 GiB reserve, 8 GiB floor
            bi.requested_bytes = requested;
            bi.reserve_bytes = 6ull << 30;  // 6 GiB reserve
            if (sample_avail_bytes(&bi.avail_bytes)) {
                bi.sampled = true;
                bool clamped = false;
                effective = clamp_arena_budget(requested, bi.avail_bytes, planned + bi.staging_bytes, true, &clamped);
                bi.clamped = clamped;
            }
            if (effective == 0) effective = requested;  // defensive (never disable the arena)
        } else {
            // extended path (auto-max / > 24 GiB): no floor
            bi.extended = true;
            bi.policy = cfg_.arena_auto_max ? "auto-max" : "manual";
            bi.reserve_bytes = cfg_.memory_reserve_bytes;
            bi.target_bytes = cfg_.memory_target_gb > 0 ? uint64_t(cfg_.memory_target_gb * double(1ull << 30)) : 0;
            if (cfg_.arena_auto_max) requested = auto_max_request_bytes(cfg_.memory_target_gb, planned);
            bi.requested_bytes = requested;
            bi.sampled = sample_avail_bytes(&bi.avail_bytes);
            const ArenaExtClamp ec = clamp_arena_budget_ext(requested, bi.avail_bytes, planned, bi.staging_bytes,
                                                            bi.reserve_bytes, bi.sampled);
            effective = ec.effective;
            bi.clamped = ec.clamped;
            bi.headroom_bytes = ec.headroom;
            bi.reason = cfg_.arena_auto_max && cfg_.memory_target_gb > 0 && requested < kArenaExtMinBytes
                            ? "target_below_planned" : ec.reason;
            if (ec.fail) {
                constexpr double g = double(1ull << 30);
                char msg[512];
                std::snprintf(msg, sizeof msg,
                              "arena budget: %s arena would be %.2f GiB (< 2 GiB minimum; reason %s): requested %.2f GiB, "
                              "avail %.2f GiB, planned caches %.2f GiB, prefill staging %.2f GiB, reserve %.2f GiB%s -- "
                              "close other apps, lower model.ctx / model.slots / model.chunk, or set a smaller arena",
                              bi.policy.c_str(), double(effective) / g, bi.reason.c_str(), double(requested) / g,
                              double(bi.avail_bytes) / g, double(planned) / g, double(bi.staging_bytes) / g,
                              double(bi.reserve_bytes) / g,
                              bi.target_bytes ? (", memory target " + std::to_string(int64_t(cfg_.memory_target_gb)) + " GiB").c_str() : "");
                throw std::runtime_error(msg);
            }
        }
        bi.effective_bytes = effective;
        budget_info_ = bi;
        phase("budget_clamp", t);
        t = std::chrono::steady_clock::now();

        const int l0 = sched_.moe_tensor_ids[0];
        const std::string e0 = "layers." + std::to_string(l0) + ".experts.0.";
        const TensorMeta* w1 = ws.tensor(e0 + "w1.weight");
        const TensorMeta* w1s = ws.tensor(e0 + "w1.weight_scale");
        const TensorMeta* w2 = ws.tensor(e0 + "w2.weight");
        const TensorMeta* w2s = ws.tensor(e0 + "w2.weight_scale");
        const ExpertRange* r = ws.expert_range(l0, 0);
        if (!w1 || !w1s || !w2 || !w2s || !r) throw std::runtime_error("model: expert 0 of layer " + std::to_string(l0) + " incomplete");
        elay_ = ExpertLayout{w1->off - r->off, w1s->off - r->off, w2->off - r->off, w2s->off - r->off, r->n,
                             int(w1->shape[0]), int(w1->shape[1]) * 2};
        if (elay_.hidden != p_.expert_hidden || elay_.latent != p_.expert_latent)
            throw std::runtime_error("model: expert w1 shape disagrees with moe.expert_hidden_dim/expert_latent_dim");
        uint64_t max_span = 0;
        for (const auto& [lay, m] : ws.expert_ranges())
            for (const auto& [ex, rr] : m) max_span = std::max(max_span, rr.n);
        ArenaConfig ac;
        ac.budget_bytes = effective;
        ac.slot_bytes = max_span;
        ac.moe_layers = sched_.moe_tensor_ids;
        if (mtp_ && mtp_->is_moe) ac.moe_layers.push_back(72);
        const std::string path = weights_dir + "/experts.bin";
        ac.demote_unused_prefetch = cfg_.demote_unused_prefetch;
        ac.policy = cfg_.arena_policy;
        ac.slru_protected = cfg_.arena_slru_protected;
        ac.trace_path = cfg_.arena_trace;
        if (cfg_.io_threads > 0) reader_ = std::make_shared<ThreadedPreadReader>(path, cfg_.io_threads, cfg_.io_nocache);
        else reader_ = std::make_shared<PreadReader>(path, cfg_.io_nocache);
        arena_ = std::make_unique<ExpertArena>(ac, span_resolver(ws), reader_);
        phase("arena_alloc", t);
        t = std::chrono::steady_clock::now();

        // Warm-start restore: private 8-thread F_NOCACHE reader (the arena IS the cache; a
        // cached restore read would evict dense.bin's pages). Async; waited before
        // make_resident / first forward.
        warm_info_ = ArenaWarmInfo{};
        restore_waited_ = false;
        warm_info_.enabled = cfg_.arena_warmstart;
        if (cfg_.arena_warmstart) {
            warm_info_.path = cfg_.arena_warmstart_file.empty() ? default_arena_warmstart_path()
                                                                : cfg_.arena_warmstart_file;
            if (manifest_hash_ok_) {
                const int wt = std::max(1, cfg_.warm_io_threads);
                warm_reader_ = std::make_shared<ThreadedPreadReader>(path, wt, /*no_cache=*/true);
                const auto t0 = std::chrono::steady_clock::now();
                const ArenaRestoreResult rr = arena_->restore_snapshot(
                    warm_info_.path, manifest_hash_, ws.experts_bytes(), warm_reader_,
                    cfg_.arena_warmstart_prefetched, cfg_.arena_restore_pct);
                warm_info_.restore_us =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                warm_info_.ok = rr.ok;
                warm_info_.missing = rr.missing;
                warm_info_.error = rr.error;
                warm_info_.restored = rr.entries;
                warm_info_.expected_bytes = rr.bytes;
                warm_info_.created_unix_us = rr.created_us;
                load_mark("restore_submit", warm_info_.restore_us);
                if (!rr.ok) warm_reader_.reset();
            } else {
                warm_info_.error = "manifest hash unavailable";
            }
        }
        phase("arena_restore_block", t);
    }
    logits_.resize(static_cast<size_t>(p_.vocab_size));

    // ---- compute backend ------------------------------------------------------------------
    t = std::chrono::steady_clock::now();
    be_ = cfg_.backend_factory ? cfg_.backend_factory() : make_backend(cfg_.backend, cfg_.backend_opts);
    if (!be_) throw std::invalid_argument("EngineConfig::backend_factory returned null");
    if (sched_.n_gdp > 0 || sched_.n_dsa > 0) be_->check_dims(p_.gdp, p_.dsa);
    if (mtp_) be_->check_dims(p_.gdp, p_.mtp_dsa);
    phase("backend_create", t);
    t = std::chrono::steady_clock::now();
    register_regions();
    phase("register_regions", t);
    load_mark("init_rest_end");
}

std::vector<std::pair<uintptr_t, uintptr_t>> NemoModel::dense_live_ranges() {
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    const auto dm = ws_.mapping("dense");
    if (!dm.first || !dm.second || dq_info_.tensors <= 0 || cfg_.dense_check) return merged;
    const uintptr_t b = reinterpret_cast<uintptr_t>(dm.first), e = b + dm.second;
    const uintptr_t pg = uintptr_t(getpagesize());
    std::vector<std::pair<uintptr_t, uintptr_t>> live;
    auto add = [&](const TRef& t) {
        if (!t) return;
        const uintptr_t a = reinterpret_cast<uintptr_t>(t.p);
        if (a < b || a >= e) return;
        const size_t bytes = size_t(t.rows()) * size_t(t.cols()) * ref::dtype_size(t.dt);
        live.push_back({a / pg * pg, std::min(e, (a + bytes + pg - 1) / pg * pg)});
    };
    for_each_dense([&](TRef& t, DenseClass) { add(t); });
    add(output_);
    add(output_ref_);   // --lm-head-check keeps the BF16 head GPU-visible
    if (vision_)        // an encoded image's tower stays live until release_vision()
        for (const auto& r : vision_->ranges()) live.push_back({std::max(r.first, b / pg * pg), std::min(r.second, e)});
    std::sort(live.begin(), live.end());
    for (const auto& r : live) {
        if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
        else merged.push_back(r);
    }
    return merged;
}

void NemoModel::drop_dead_dense_pages() {
    if (dq_info_.tensors <= 0 || cfg_.dense_check) return;
    if (dead_dense_dropped_) return;   // idempotent: no dense page was faulted since the clamp drop
    const auto dm = ws_.mapping("dense");
    if (!dm.first || !dm.second) return;
    const auto merged = dense_live_ranges();
    const uintptr_t b = reinterpret_cast<uintptr_t>(dm.first), e = b + dm.second;
    const uintptr_t pg = uintptr_t(getpagesize());
    auto drop = [](uintptr_t x0, uintptr_t x1) {
        if (x1 > x0) ::madvise(reinterpret_cast<void*>(x0), size_t(x1 - x0), MADV_DONTNEED);
    };
    uintptr_t cur = b;
    for (const auto& [r0, r1] : merged) {
        drop(cur, r0);
        cur = std::max(cur, r1);
    }
    drop(cur, (e + pg - 1) / pg * pg);
    dead_dense_dropped_ = true;
}

void NemoModel::wait_restore() {
    if (!arena_ || restore_waited_) return;
    restore_waited_ = true;
    const auto t0 = std::chrono::steady_clock::now();
    arena_->wait_restore();
    warm_info_.wait_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    warm_info_.waited = true;
    const ArenaStats st = arena_->stats();
    warm_info_.warm_bytes = st.warm_bytes;
    warm_info_.warm_failed = st.warm_failed;
    warm_reader_.reset();  // all restore reads are done; release the private IO threads
}

bool NemoModel::save_arena_snapshot(const std::string& path_in) {
    if (!arena_) return false;
    const std::string path = !path_in.empty()
                                 ? path_in
                                 : (cfg_.arena_warmstart_file.empty() ? default_arena_warmstart_path()
                                                                      : cfg_.arena_warmstart_file);
    sync_all();
    wait_restore();
    arena_->wait_idle();
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = arena_->save_snapshot(path, manifest_hash_, ws_.experts_bytes(), &err);
    warm_info_.save_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    warm_info_.saved = ok;
    warm_info_.save_error = ok ? "" : err;
    warm_info_.saved_entries = ok ? uint64_t(arena_->used_slots()) : 0;
    return ok;
}

uint64_t NemoModel::gpu_dense_bytes() const {
    uint64_t b = dq_info_.gpu_bytes;
    if (wmem_) b += uint64_t(wmem_->mapped_bytes());
    if (qmem_) b += uint64_t(qmem_->mapped_bytes());
    return b;
}

// register_regions()' dense accounting, before it runs: the merged live dense.bin ranges with
// dense quantization (bf16: the whole mapping) + the registered load-time copies.
uint64_t NemoModel::dense_gpu_plan_bytes() {
    uint64_t b = 0;
    const auto dm = ws_.mapping("dense");
    if (dm.first && dm.second) {
        if (dq_info_.tensors > 0 && !cfg_.dense_check) {
            for (const auto& [r0, r1] : dense_live_ranges()) b += uint64_t(r1 - r0);
        } else {
            b += uint64_t(dm.second);
        }
    }
    if (wmem_) b += uint64_t(wmem_->mapped_bytes());
    if (qmem_) b += uint64_t(qmem_->mapped_bytes());
    return b;
}

StagingShape NemoModel::staging_shape() const {
    StagingShape s;
    s.chunk = cfg_.prefill_chunk;
    s.ctx = cfg_.capacity;
    s.n_gdp = sched_.n_gdp;
    const ref::GdpDims& g = p_.gdp;
    s.gdp_row = int64_t(g.cq()) + g.ck() + g.cv() + int64_t(g.H) * g.NH + g.H + int64_t(g.H) * g.DV;
    s.n_dsa = sched_.n_dsa;
    s.dsa_hq = p_.dsa.HQ;
    s.dsa_hd = p_.dsa.HD;
    s.dsa_topk = p_.dsa.topk;
    s.indexer = sched_.n_indexer > 0;
    s.n_moe = sched_.n_moe;
    s.top_k = p_.top_k;
    s.expert_hidden = p_.expert_hidden;
    s.vocab = p_.vocab_size;
    s.mqa_split_keys = std::max(0, cfg_.backend_opts.mqa_split_keys);
    s.dsa_scores_cap = cfg_.backend_opts.dsa_scores_bytes;
    // The MTP head's forward (DSA + MoE layer 72) runs after the main forward has synced: its
    // own, smaller staging window. A DSA-only MTP head on a model without DSA layers still
    // needs the DSA terms.
    if (mtp_ && s.n_dsa == 0) {
        s.n_dsa = 1;
        s.dsa_hq = p_.mtp_dsa.HQ;
        s.dsa_hd = p_.mtp_dsa.HD;
        s.dsa_topk = p_.mtp_dsa.topk;
        s.indexer = true;
    }
    if (mtp_ && mtp_->is_moe && s.n_moe == 0) s.n_moe = 1;
    // forward_block's allocations, row by row (test_metal_equiv: mapped <= StagingBound::workspace)
    s.block_rows = block_max_rows();
    const int64_t D = p_.dim, L = p_.expert_latent, k = std::max(1, p_.top_k);
    s.block_row = int64_t(p_.n_residuals) * D + 3 * int64_t(p_.n_experts) + L + k * L + D;
    if (sched_.n_indexer < sched_.n_dsa) s.block_row += p_.dsa.topk;   // dsa.sharing: selections of the whole block
    const ref::DsaDims& d = p_.dsa;
    s.block_part = 7 * D + s.gdp_row + int64_t(g.H) * g.DV + 2 * int64_t(d.HQ) * d.HD + 2 * int64_t(d.HD) + d.DI + D +
                   int64_t(d.HI) * d.DI + d.HI + d.topk + 2 * L +
                   int64_t(p_.expert_hidden) * std::max(1, p_.n_shared) + std::max(1, p_.hidden_dim);
    return s;
}

int NemoModel::block_max_rows() const {
    if (cfg_.prefill_block < 2 * cfg_.prefill_chunk) return 0;
    const int lo = std::min(cfg_.prefill_block_min, cfg_.prefill_block);
    return int(std::min<int64_t>(cfg_.capacity, int64_t(cfg_.prefill_block) + lo - 1));
}

void NemoModel::register_regions() {
    // Everything an op reads or writes in place: dense weights (incl. load-time FP8 codes
    // are model-owned heap -> staged), KV / indexer planes, GDP state, expert arena.
    auto phase = [&](const char* name, std::chrono::steady_clock::time_point t0) {
        load_mark(name, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    };
    auto t = std::chrono::steady_clock::now();
    const auto dm = ws_.mapping("dense");
    if (dm.first && dm.second && dq_info_.tensors > 0 && !cfg_.dense_check) {
        // Dense-quant round: the int8 copies replaced most of what the GPU read from dense.bin.
        // Register only the byte ranges a GPU op still reads in place (dense projections left
        // in BF16, a BF16 lm head), page-rounded outward and merged; the quantized originals,
        // the int8 head's source, embeddings (host lookup), vision and every host-copied
        // small tensor stay out of the GPU-visible set. Same reason as the lm-head hole below
        // (REPORT-lmhead.md §3.3), and it keeps the GPU-bound set ~13.6 GB smaller.
        auto merged = dense_live_ranges();
        dq_info_.gpu_ranges = int(merged.size());
        for (const auto& [r0, r1] : merged) {
            be_->register_region(reinterpret_cast<const void*>(r0), size_t(r1 - r0));
            dq_info_.gpu_bytes += uint64_t(r1 - r0);
        }
        // The load-time warm-up and the quantizer faulted the whole mapping in; outside the live
        // ranges nothing reads it again except the host embedding lookup (one row per token,
        // refaulted from the page cache). Drop those pages from this process (clean, file-backed:
        // MADV_DONTNEED only unmaps them; the file data stays in the unified buffer cache).
        join_dense_warm();
        drop_dead_dense_pages();
    } else if (dm.first && dm.second) {
        dq_info_.gpu_ranges = -1;
        dq_info_.gpu_bytes = dm.second;
        // With an int8 lm head the BF16 original (1.6 GB) is never read by a GPU op again:
        // leave its pages out of the GPU-visible dense region (two regions around a
        // page-rounded hole). Measured (REPORT-lmhead.md §3.3): while those pages, faulted
        // in by the CPU during quantization, stayed inside the no-copy dense MTLBuffer
        // without the GPU touching them, decode steps stalled ~350-450 ms (2.6-13 tok/s),
        // whether or not the int8 codes were mlock()ed; reading the BF16 head every step
        // made the stall go away. Bytes of other tensors inside the rounded hole would be
        // staged per call (correct, just copied); on the real layout the neighbours are
        // norm.weight (host copy) and vision tensors (unused).
        const uintptr_t b = reinterpret_cast<uintptr_t>(dm.first), e = b + dm.second;
        const uintptr_t pg = uintptr_t(getpagesize());
        const uintptr_t h0 = lm_head_src_.second ? reinterpret_cast<uintptr_t>(lm_head_src_.first) / pg * pg : e;
        const uintptr_t h1 = lm_head_src_.second
                                 ? std::min(e, (reinterpret_cast<uintptr_t>(lm_head_src_.first) + lm_head_src_.second + pg - 1) / pg * pg)
                                 : e;
        if (h0 >= b && h0 < e) {
            if (h0 > b) be_->register_region(dm.first, size_t(h0 - b));
            if (e > h1) be_->register_region(reinterpret_cast<const void*>(h1), size_t(e - h1));
        } else {
            be_->register_region(dm.first, dm.second);
        }
    }
    phase("register_dense", t);
    t = std::chrono::steady_clock::now();
    auto kv_regions = [&](const KVCache* kv) {
        if (!kv) return;
        for (int l = 0; l < kv->n_layers(); ++l) {
            be_->register_region(kv->k_base(l), kv->layer_mapped_bytes());
            be_->register_region(kv->v_base(l), kv->layer_mapped_bytes());
        }
    };
    auto ix_regions = [&](const IndexerCache* ic) {
        if (!ic) return;
        for (int l = 0; l < ic->n_layers(); ++l) {
            be_->register_region(ic->key_base(l), ic->key_mapped_bytes());
            be_->register_region(ic->scale_base(l), ic->scale_mapped_bytes());
        }
    };
    kv_regions(kv_.get());
    kv_regions(mtp_kv_.get());
    ix_regions(idx_.get());
    ix_regions(mtp_idx_.get());
    if (gdp_) be_->register_region(gdp_->base(), size_t(gdp_->reserved_bytes()));
    if (arena_) {
        be_->register_region(arena_->base(), size_t(arena_->capacity_bytes()));
        // An arena the backend cannot bind in place (Metal: above maxBufferLength, or a no-copy
        // buffer the driver refuses) would stage every expert span per call with a synchronous
        // flush per op -- an extreme, silent slowdown. Fail the load with the reason instead.
        if (arena_->capacity_bytes() > 0 && !be_->bound_in_place(arena_->base(), size_t(arena_->capacity_bytes()))) {
            arena_->wait_restore();   // no restore read may still target the arena we are about to free
            const Backend::MemLimits lim = be_->mem_limits();
            constexpr double g = double(1ull << 30);
            char msg[400];
            std::snprintf(msg, sizeof msg,
                          "arena %.2f GiB could not be bound as one GPU buffer (maxBufferLength %.2f GiB): the arena "
                          "is a single no-copy MTLBuffer; use at most %lld MiB (38 GiB) or lower --arena-mb",
                          double(arena_->capacity_bytes()) / g, double(lim.max_buffer) / g, (long long)kArenaMaxMB);
            throw std::runtime_error(msg);
        }
    }
    // Activation workspace + load-time FP8 weights: page-aligned chunks, bound in place.
    Backend* be = be_.get();
    wmem_->on_chunk([be](void* b, size_t n) { be->register_region(b, n); });
    if (qmem_) qmem_->on_chunk([be](void* b, size_t n) { be->register_region(b, n); });
    act_->on_chunk([be](void* b, size_t n) { be->register_region(b, n); });
    // Immutable per-layer vectors the glue ops / GDP mixer read: snapshotted once instead of
    // staged per call (they never change while the model lives).
    auto cv = [be](const std::vector<float>& v) { if (!v.empty()) be->register_const(v.data(), v.size() * 4); };
    auto conn = [&](const ConnW& c) { cv(c.read); cv(c.write); cv(c.retention); };
    auto dsa = [&](const DsaW& d) { cv(d.iq_norm_w); cv(d.iq_norm_b); cv(d.ik_norm_w); cv(d.ik_norm_b); };
    for (const BlockW& w : blocks_w_) {
        for (const auto* v : {&w.attn_norm, &w.ffn_norm, &w.sc_norm, &w.sc_read, &w.moe.lat_norm, &w.gdp.gp.q_conv,
                              &w.gdp.gp.k_conv, &w.gdp.gp.v_conv, &w.gdp.gp.A_log, &w.gdp.gp.dt_bias, &w.gdp.gp.o_norm})
            cv(*v);
        conn(w.ac);
        conn(w.fc);
        dsa(w.dsa);
    }
    cv(final_norm_);
    cv(readout_);
    if (mtp_) {
        for (const auto* v : {&mtp_->norm_e, &mtp_->norm_h, &mtp_->norm, &mtp_->attn_norm, &mtp_->ffn_norm, &mtp_->sc_norm,
                              &mtp_->moe.lat_norm})
            cv(*v);
        dsa(mtp_->dsa);
    }
    be_->set_deferred(true);   // no-op on CPU and on wrappers that keep their inner backend synchronous
    phase("register_kv_const", t);
    if (cfg_.resident_at_load) {
        // Wait for the dense warm-up first so the residency pass finds dense.bin's pages in
        // memory instead of faulting them itself; then every region, largest first.
        // (Overlapping the arena's residency with the warm-up measured no better: the two
        // compete for the same driver/VM work.)
        t = std::chrono::steady_clock::now();
        join_dense_warm();
        phase("dense_warm_join_prep", t);
        t = std::chrono::steady_clock::now();
        wait_restore();                 // restore spans written before the residency pass reads them
        phase("restore_wait", t);
        t = std::chrono::steady_clock::now();
        residency_ = be_->make_resident();
        phase("make_resident", t);
    }
}

NemoModel::~NemoModel() {
    if (vision_) {
        try {
            sync_all();
            vision_->detach(*be_);
        } catch (...) {
            // a failed command buffer at teardown: nothing left to report to
        }
        vision_.reset();
    }
    warm_stop_ = true;
    join_dense_warm();
    abort_pending();
    if (arena_) {
        wait_restore();
        arena_->wait_idle();
    }
}

void NemoModel::sync_to(uint64_t t) {
    be_->wait(t);
    size_t k = 0;
    for (; k < pins_.size() && pins_[k].ticket <= t; ++k)
        for (int e : pins_[k].experts) arena_->release(pins_[k].layer, e);
    pins_.erase(pins_.begin(), pins_.begin() + long(k));
}

void NemoModel::sync_all() { sync_to(be_->submit()); }

void NemoModel::abort_pending() noexcept {
    try {
        sync_all();
    } catch (...) {
        // a failed command buffer: the pins below are released regardless
    }
    for (const PendingPins& p : pins_)
        for (int e : p.experts) arena_->release(p.layer, e);
    pins_.clear();
}

CacheDims make_cache_dims(const LayerSchedule& s, const ModelParams& p, bool with_scales) {
    CacheDims d;
    d.dsa_layers = s.n_dsa;                    // 8 for this model: from the schedule, not n_layers
    d.kv_heads = 1;
    d.kv_head_dim = with_scales ? p.dsa.kv_plane_row_bytes() : p.dsa.HD;
    // CacheDims charges the indexer on every DSA layer; that is exact only when every DSA
    // block owns an indexer (no dsa.sharing reuse). See REPORT frictions.
    d.indexer_k_heads = with_scales ? 1 : 0;
    d.indexer_head_dim = p.dsa.DI;
    d.gdp_layers = s.n_gdp;
    d.gdp = GdpShape{p.gdp.H, p.gdp.DK, p.gdp.DV, p.gdp.NH, p.gdp.KCONV};
    return d;
}

CacheDims NemoModel::cache_dims(bool with_scales) const { return make_cache_dims(sched_, p_, with_scales); }

std::vector<std::string> NemoModel::unconsumed_tensors() const {
    std::set<std::string> used(consumed_.begin(), consumed_.end());
    std::vector<std::string> out;
    for (const auto& kv : ws_.tensors()) {
        if (kv.second.role != "dense") continue;  // routed / MTP experts go through the arena
        if (!used.count(kv.first)) out.push_back(kv.first);
    }
    return out;
}

// =====================================================================================
// small helpers
// =====================================================================================
namespace {
// Y[n, rows] = X[n, cols] W^T on the backend.
// EngineConfig::dense_check: the quantized result is compared with the BF16 original's.
void mm(Backend& be, const TRef& W, const float* X, int n, float* Y) {
    be.matmul(W.dense(), X, n, Y);
    if (W.check) W.check->observe(be, W, X, n, Y);
}

// mm() plus the elementwise ops of `ep` (Backend::matmul_ep: one fused dispatch on Metal).
// dense_check observes the raw matmul output before the ops run, so it stays unfused there.
void mm_ep(Backend& be, const TRef& W, const float* X, int n, float* Y, const MatmulEpilogue& ep) {
    if (!W.check) return be.matmul_ep(W.dense(), X, n, Y, ep);
    mm(be, W, X, n, Y);
    be.epilogue_ops(W.rows(), n, Y, ep);
}

// Several projections of the SAME input X (dense-wide round): Backend::matmul_group, one
// dispatch on Metal, bitwise the mm() sequence in list order. Null TRefs are skipped.
struct MmOut { const TRef* w; float* y; };
void mm_group(Backend& be, std::initializer_list<MmOut> outs, const float* X, int n) {
    constexpr int kMax = 8;
    ref::DenseW dw[kMax];
    const ref::DenseW* ws[kMax];
    float* ys[kMax];
    const MmOut* os[kMax];
    int k = 0;
    for (const MmOut& o : outs) {
        if (!o.w || !*o.w) continue;
        if (k == kMax) throw std::logic_error("mm_group: too many projections");
        dw[k] = o.w->dense();
        ws[k] = &dw[k];
        ys[k] = o.y;
        os[k] = &o;
        ++k;
    }
    if (k == 1)
        be.matmul(*ws[0], X, n, ys[0]);
    else if (k > 1)
        be.matmul_group(ws, ys, k, X, n);
    for (int i = 0; i < k; ++i)
        if (os[i]->w->check) os[i]->w->check->observe(be, *os[i]->w, X, n, os[i]->y);
}

// RAII wall timer into OpProfile and/or the ForwardObserver (no-op when both are off).
// On a deferred backend this is the HOST time to issue the layer (plus any wait inside it),
// not GPU time -- device time per op comes from the backend's op timing (kernel events).
struct ProfScope {
    OpProfile* p;
    int k, n;
    ForwardObserver* obs = nullptr;
    int blk = -1, lid = -1;
    LayerKind lk = LayerKind::Readout;
    std::chrono::steady_clock::time_point t0;
    ProfScope(OpProfile* prof, int kind, int ntok, ForwardObserver* o = nullptr, int block = -1, int layer_id = -1,
              LayerKind lkind = LayerKind::Readout)
        : p(prof), k(kind), n(ntok), obs(o), blk(block), lid(layer_id), lk(lkind) {
        if (obs) obs->layer_begin(blk, lid, lk, n);
        if (p || obs) t0 = std::chrono::steady_clock::now();
    }
    ~ProfScope() {
        if (!p && !obs) return;
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (obs) obs->layer_end(blk, lid, lk, n, us);
        if (!p) return;
        p->us[k] += us;
        ++p->calls[k];
        p->tokens[k] += uint64_t(n);
    }
};

// MTP head ops (draft rows, n = 1): shuffle-wide dense kernels even at n = 1 when the backend
// has them enabled at all (BackendOptions::sw_dense_min > 0). They are bitwise the per-token
// kernel, so this changes no output -- only the draft's cost (MTP is off by default; plain
// decode keeps the configured kernel choice).
struct SwDenseScope {
    Backend& b;
    int old;
    explicit SwDenseScope(Backend& be) : b(be), old(be.sw_dense_min()) { if (old > 1) b.set_sw_dense_min(1); }
    ~SwDenseScope() { b.set_sw_dense_min(old); }
    SwDenseScope(const SwDenseScope&) = delete;
    SwDenseScope& operator=(const SwDenseScope&) = delete;
};

// Backend ops issued in this scope belong to (layer id, kind) without a layer call.
struct Attrib {
    ForwardObserver* o;
    Attrib(ForwardObserver* obs, int id, LayerKind k) : o(obs) { if (o) o->attribute_begin(id, k); }
    ~Attrib() { if (o) o->attribute_end(); }
    Attrib(const Attrib&) = delete;
    Attrib& operator=(const Attrib&) = delete;
};

// DSA activations of one chunk, in the workspace. idx is the model-wide top-k buffer
// [n, topk] (fork model.py:711-718): written by indexer blocks, reused by the blocks that
// share their index_source. Reused by every DSA block of the forward (the backend runs
// ops in issue order, so block b+1 overwriting them is ordered after block b read them).
struct DsaBufs {
    float *q, *k, *v, *kraw, *qn, *qi, *wi, *att;
    int32_t* idx;
    int idx_n = 0;   // tokens idx holds selections for (0: none yet in this forward)
    DsaBufs(PageArena& a, const ref::DsaDims& d, int n, int D) {
        const size_t N = size_t(n);
        q = a.make<float>(N * size_t(d.HQ) * size_t(d.HD));
        att = a.make<float>(N * size_t(d.HQ) * size_t(d.HD));
        k = a.make<float>(N * size_t(d.HD));
        v = a.make<float>(N * size_t(d.HD));
        kraw = a.make<float>(N * size_t(d.DI));
        qn = a.make<float>(N * size_t(D));
        qi = a.make<float>(N * size_t(d.HI) * size_t(d.DI));
        wi = a.make<float>(N * size_t(d.HI));
        idx = a.make<int32_t>(N * size_t(d.topk));
    }
};

// One DSA mixer over n tokens at rows [p0, p0+n) of (kv layer, slot). Appends K/V (and
// indexer keys if w.has_indexer, which also rewrites B.idx [n, topk]); attends with B.idx.
void dsa_mixer(Backend& be, DsaBufs& B, const DsaW& w, const ref::DsaDims& d, float ln_eps, float kv_floor, KVCache& kv,
               int kv_layer, IndexerCache* ic, int ic_layer, int slot, int64_t p0, int n, const float* x_in, int D,
               float* out, const MatmulEpilogue* wo_ep = nullptr) {
    const size_t rb = kv.row_bytes();
    // q / k / v and the indexer's k / head-weight projections all read x_in: one group
    // (weights_proj reads the block input, not q_input_norm (S6); its output is used only by
    // the top-k below, so issuing it first changes nothing).
    mm_group(be, {{&w.wq, B.q}, {&w.wk, B.k}, {&w.wv, B.v}, {w.has_indexer ? &w.iwk : nullptr, B.kraw},
                  {w.has_indexer ? &w.iwp : nullptr, B.wi}},
             x_in, n);
    KVSpan span = kv.reserve(kv_layer, slot, n);
    be.dsa_kv_append(d, n, B.k, B.v, span.k, span.v, rb, 448.f * kv_floor);
    if (w.has_indexer) {
        if (!ic) throw std::logic_error("dsa_mixer: indexer block without an indexer cache");
        IndexerSpan is = ic->reserve(ic_layer, slot, n);
        be.dsa_indexer_k_append(d, n, B.kraw, w.ik_norm_w.data(), w.ik_norm_b.data(), ln_eps, is.key, is.scale);
        be.layer_norm(n, D, x_in, w.iq_norm_w.data(), w.iq_norm_b.data(), ln_eps, B.qn);
        mm(be, w.iwq_b, B.qn, n, B.qi);
        const IndexerView iv = ic->view(ic_layer, slot, {0, p0 + n});
        be.dsa_indexer_topk(d, n, p0, B.qi, B.wi, iv.key, iv.scale, B.idx);   // all n x topk written (-1 padded)
        B.idx_n = n;
    }
    if (B.idx_n != n) throw std::logic_error("dsa_mixer: no top-k indices for this chunk");
    const KVView view = kv.view(kv_layer, slot, {0, p0 + n});
    be.dsa_sparse_mqa(d, n, p0, B.q, view.k, view.v, rb, B.idx, B.att);
    if (wo_ep)
        mm_ep(be, w.wo, B.att, n, out, *wo_ep);   // + the block's wide_write (dense-wide round)
    else
        mm(be, w.wo, B.att, n, out);
}

// The cache rows of dsa_mixer only (EngineConfig::mtp_append_kv_only): K/V (+ indexer key)
// rows of n tokens appended at the end of (kv layer, slot). The ops and their inputs are
// exactly dsa_mixer's for these outputs (wk / wv / indexer wk read x_in; Backend::
// matmul_group is bitwise the per-weight matmul whatever else is in the group), so the rows
// are bitwise the same; wq, the indexer query path, top-k, sparse MQA and wo -- which only
// feed the attention output -- are not run.
void dsa_kv_rows(Backend& be, PageArena& A, const DsaW& w, const ref::DsaDims& d, float ln_eps, float kv_floor, KVCache& kv,
                 int kv_layer, IndexerCache* ic, int ic_layer, int slot, int n, const float* x_in) {
    const size_t N = size_t(n);
    float* k = A.make<float>(N * size_t(d.HD));
    float* v = A.make<float>(N * size_t(d.HD));
    float* kraw = w.has_indexer ? A.make<float>(N * size_t(d.DI)) : nullptr;
    mm_group(be, {{&w.wk, k}, {&w.wv, v}, {w.has_indexer ? &w.iwk : nullptr, kraw}}, x_in, n);
    KVSpan span = kv.reserve(kv_layer, slot, n);
    be.dsa_kv_append(d, n, k, v, span.k, span.v, kv.row_bytes(), 448.f * kv_floor);
    if (w.has_indexer) {
        if (!ic) throw std::logic_error("dsa_kv_rows: indexer block without an indexer cache");
        IndexerSpan is = ic->reserve(ic_layer, slot, n);
        be.dsa_indexer_k_append(d, n, kraw, w.ik_norm_w.data(), w.ik_norm_b.data(), ln_eps, is.key, is.scale);
    }
}
}  // namespace

// MoE activations of one chunk, in the workspace.
struct NemoModel::MoeBufs {
    float *rl, *pl, *pl2, *lat, *ys, *r, *rn, *routed, *shared, *sh_h;
    // part: rows of the pieces r / rn / routed / sh_h are used in (block prefill: one chunk; else n)
    MoeBufs(PageArena& a, const ModelParams& p, int n, int part) {
        const size_t N = size_t(n), P = size_t(part), E = size_t(p.n_experts), L = size_t(p.expert_latent), D = size_t(p.dim);
        rl = a.make<float>(N * E);
        pl = a.make<float>(N * E);
        pl2 = a.make<float>(N * E);
        lat = a.make<float>(N * L);
        ys = a.make<float>(N * size_t(std::max(1, p.top_k)) * L);
        r = a.make<float>(P * L);
        rn = a.make<float>(P * L);
        routed = a.make<float>(P * D);
        shared = a.make<float>(N * D);
        sh_h = a.make<float>(P * size_t(p.expert_hidden) * size_t(std::max(1, p.n_shared)));
    }
    // moe_issue's outputs for the chunk starting at row `o`
    MoeBufs at(const ModelParams& p, size_t o) const {
        MoeBufs m = *this;
        for (float** x : {&m.rl, &m.pl, &m.pl2}) *x += o * size_t(p.n_experts);
        m.lat += o * size_t(p.expert_latent);
        return m;
    }
};

void NemoModel::embed(int32_t tok, float* out) const {
    if (tok < 0 || tok >= p_.vocab_size) throw std::out_of_range("model: token id out of range");
    const std::vector<float> row = ref::to_f32(tok_emb_.p + size_t(tok) * p_.dim * ref::dtype_size(tok_emb_.dt), size_t(p_.dim), tok_emb_.dt);
    std::copy(row.begin(), row.end(), out);
}

void NemoModel::logits_of(const float* h, float* out) { mm(*be_, output_, h, 1, out); }

// y = w2 act(w1 x) for n tokens (ref::ffn_dense, batched: same per-token values).
void NemoModel::dense_ffn(const TRef& w1, const TRef& w2, const float* x, int n, float* h, float* y,
                          const MatmulEpilogue* y_ep) {
    MatmulEpilogue act;   // ffn_act fused into w1's store (dense-wide round)
    act.act = true;
    act.act_clamp = p_.clamp_scale;
    mm_ep(*be_, w1, x, n, h, act);
    if (y_ep)
        mm_ep(*be_, w2, h, n, y, *y_ep);
    else
        mm(*be_, w2, h, n, y);
}

// =====================================================================================
// MoE: router -> lookahead prefetch of the next MoE layer -> expert-major compute
// =====================================================================================
void NemoModel::prefetch_selected(int layer, int n, const std::vector<uint32_t>& votes, int min_votes, int top_b) {
    const bool budgeted = prefetch_budget_on(n);
    // Off: ascending ids, the old arena call (event and arena order unchanged).
    // On: vote-descending ids (ties: lower id), at most the layer's remaining reads this forward.
    std::vector<int> ids = budgeted ? router::vote_select_ranked(votes, min_votes, top_b)
                                    : router::vote_select(votes, min_votes, top_b);
    if (cfg_.record_events) {
        events_.push_back({ArenaEvent::Prefetch, layer, -1, int(ids.size())});
        // diag: which candidates need no read (resident / loading) -> vote_res / vote_res_hit
        std::vector<uint8_t> res(votes.size(), 0);
        for (size_t e = 0; e < votes.size(); ++e)
            if (votes[e]) res[e] = arena_->present(layer, int(e)) ? 1 : 0;
        look_res_[layer] = std::move(res);
    }
    PrefetchCall pc;
    if (!budgeted) {
        if (cfg_.record_events) look_pred_[layer] = ids;
        if (cfg_.record_prefetch_calls) {
            pc.kept = ids;
            pc.ids = ids;
        }
        arena_->prefetch(layer, ids);
    } else {
        size_t& used = pf_budget_used_[layer];
        const size_t B = size_t(cfg_.prefetch_budget);
        const size_t left = used < B ? B - used : 0;
        std::vector<int> kept;
        const bool want_kept = cfg_.record_events || cfg_.record_prefetch_calls;
        const size_t issued = arena_->prefetch(layer, ids, left, want_kept ? &kept : nullptr);
        used += issued;
        if (cfg_.record_events) {
            std::vector<int> pred = kept;   // diagnostics binary-search it: ascending
            std::sort(pred.begin(), pred.end());
            look_pred_[layer] = std::move(pred);
        }
        if (cfg_.record_prefetch_calls) {
            pc.budget_left = left;
            pc.issued = issued;
            pc.kept = std::move(kept);
            pc.ids = std::move(ids);
        }
    }
    if (cfg_.record_prefetch_calls) {
        pc.layer = layer;
        pc.n = n;
        pc.fwd = pf_fwd_seq_;
        pc.budgeted = budgeted;
        pc.votes.reserve(pc.ids.size());
        for (int e : pc.ids) pc.votes.push_back(votes[size_t(e)]);
        prefetch_calls_.push_back(std::move(pc));
    }
}

const NemoModel::MoeW* NemoModel::next_moe(int block_index, int skip) const {
    if (!cfg_.prefetch || block_index < 0) return nullptr;
    for (size_t j = size_t(block_index) + 1; j < blocks_w_.size(); ++j)
        if (blocks_w_[j].b->ffn == FfnKind::Moe && skip-- == 0) return &blocks_w_[j].moe;
    return nullptr;
}

uint64_t NemoModel::moe_issue(const MoeW& w, const MoeW* next, const MoeW* next2, int n, const float* sc, const MoeBufs& b) {
    // The BF16 gate through matmul: on CPU ref::matvec == router::router_logits (same f32
    // multiply-add sequence), so the CPU golden is unchanged.
    // One group on the shortcut input: this router, the lookahead routers (N+1's on N's
    // shortcut input; depth 2: N+2's too) and the latent down projection.
    mm_group(*be_, {{&w.gate, b.rl}, {next ? &next->gate : nullptr, b.pl}, {next2 ? &next2->gate : nullptr, b.pl2},
                    {&w.down, b.lat}},
             sc, n);
    return be_->submit();
}

void NemoModel::moe_finish(const MoeW& w, const MoeW* next, const MoeW* next2, int n, uint64_t ticket, MoeBufs& b,
                           float* out, const MatmulEpilogue* out_ep, const std::vector<TokenRange>* parts) {
    const std::vector<TokenRange> one{{0, n}};
    const std::vector<TokenRange>& pieces = parts ? *parts : one;
    const int D = p_.dim, E = p_.n_experts, L = p_.expert_latent, moe_layer = w.layer_id;
    ForwardObserver* obs = cfg_.observer;
    const auto t_wait0 = std::chrono::steady_clock::now();
    sync_to(ticket);   // router logits are on the host now; the mixer may still be running
    const auto t_routed = std::chrono::steady_clock::now();
    // Rows [0, n) on the host: a block's routing (thousands of rows) is spread over helper threads.
    const int workers = parts ? std::max(1, std::min(6, n / 64)) : 1;
    auto each_worker = [&](const std::function<void(int, int, int)>& fn) {   // (worker, first row, end row)
        if (workers == 1) return fn(0, 0, n);
        route_pool_.run(workers, [&](int k) { fn(k, int(int64_t(n) * k / workers), int(int64_t(n) * (k + 1) / workers)); });
    };
    std::vector<router::Selection> sel(static_cast<size_t>(n));
    each_worker([&](int, int t0, int t1) {
        for (int t = t0; t < t1; ++t)
            sel[size_t(t)] = router::select_experts_f32(b.rl + size_t(t) * size_t(E), w.bias.data(), size_t(E), p_.top_k, p_.bias_space);
    });
    std::set<int> used_set;
    for (const auto& s : sel)
        for (const auto& [e, wt] : s) used_set.insert(e);
    const std::vector<int> used(used_set.begin(), used_set.end());
    // ---- 1+2: predict + prefetch the next MoE layer(s) before computing this one ---------
    // An explicit narrow prediction applies to single-row forwards only. Keep the
    // prefill/verify union intact. Actual routing above always selects top_k.
    const int width = cfg_.prefetch_width > 0 ? cfg_.prefetch_width : p_.top_k;
    const int pf_width = std::min(E, n == 1 ? width : std::max(p_.top_k, width));
    // Selective lookahead (EngineConfig::prefetch_vote / prefetch_top_b): a prefill-sized
    // chunk keeps only the experts enough of its tokens predict; smaller forwards (and the
    // default settings) take the plain union, as before. Ids stay in ascending order.
    const bool vote_on = prefetch_filter_on(n);
    // prefetch_budget (prefetch_budget_on(n)): the same selection, vote-descending, at most the
    // layer's remaining read budget (prefetch_selected).
    auto lookahead = [&](const MoeW* nx, const float* lg) {
        std::vector<std::vector<uint32_t>> part_votes(size_t(workers), std::vector<uint32_t>(size_t(E), 0));
        each_worker([&](int k, int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (const auto& [e, wt] : router::select_experts_f32(lg + size_t(t) * size_t(E), nx->bias.data(), size_t(E),
                                                                      pf_width, p_.bias_space))
                    ++part_votes[size_t(k)][size_t(e)];
        });
        std::vector<uint32_t> votes = std::move(part_votes[0]);
        for (size_t k = 1; k < part_votes.size(); ++k)
            for (size_t e = 0; e < votes.size(); ++e) votes[e] += part_votes[k][e];
        prefetch_selected(nx->layer_id, n, votes, vote_on ? cfg_.prefetch_vote : 1, vote_on ? cfg_.prefetch_top_b : 0);
        if (cfg_.record_events) look_votes_[nx->layer_id] = std::move(votes);
    };
    auto prefetch_next = [&] {
        if (next) lookahead(next, b.pl);
        if (next2) lookahead(next2, b.pl2);
    };
    const ExpertShape es{elay_.w1, elay_.w1s, elay_.w2, elay_.w2s, p_.expert_hidden, L, p_.clamp_scale, n};
    const bool deferred = be_->deferred();
    // Canonical call layout: piece by piece; inside one, ascending expert id, then ascending token.
    // moe_combine walks a piece's calls in order, so every token accumulates in ascending expert id
    // whatever batches or waves compute the calls, and a piece's combine is that of the same chunk
    // forwarded alone (bitwise the same result). Call c writes ys row c.
    std::vector<ExpertCall> calls;
    std::vector<int32_t> tok;   // per call: token, relative to its piece
    std::vector<float> wt;      // per call: mixing weight * routed_scale (moe.py:188)
    std::vector<size_t> rank_of(size_t(E), 0);   // expert id -> index in `used`
    for (size_t i = 0; i < used.size(); ++i) rank_of[size_t(used[i])] = i;
    std::vector<std::vector<uint32_t>> calls_of(used.size());   // used[i] -> its calls, ascending
    std::vector<size_t> piece_call{0};                          // piece -> its first call
    {
        std::vector<std::vector<std::pair<int, float>>> by(used.size());   // used[i] -> (token, weight) of a piece
        for (const TokenRange& r : pieces) {
            for (int64_t t = r.begin; t < r.end; ++t)
                for (const auto& [e, swt] : sel[size_t(t)]) by[rank_of[size_t(e)]].push_back({int(t), swt});
            for (size_t i = 0; i < used.size(); ++i) {
                for (const auto& [t, swt] : by[i]) {
                    calls_of[i].push_back(uint32_t(calls.size()));
                    calls.push_back({nullptr, b.lat + size_t(t) * size_t(L), b.ys + calls.size() * size_t(L)});
                    tok.push_back(int32_t(t - r.begin));
                    wt.push_back(swt * p_.routed_scale);
                }
                by[i].clear();
            }
            piece_call.push_back(calls.size());
        }
    }
    std::vector<ExpertCall> wcalls;   // one batch's calls, expert-major
    auto add_calls = [&](int e, const uint8_t* span) {
        for (uint32_t c : calls_of[rank_of[size_t(e)]]) {
            calls[c].span = span;
            wcalls.push_back(calls[c]);
        }
    };
    auto run_calls = [&] {   // one op; a block's batch is split so an op's scratch stays bounded
        const size_t cap = parts ? size_t(kBlockExpertCalls) : std::max<size_t>(1, wcalls.size());
        for (size_t c = 0; c < wcalls.size(); c += cap)
            be_->experts(es, wcalls.data() + c, int(std::min(cap, wcalls.size() - c)));
    };
    // Block prefill: misses evict in scan order from here on (forward_block ends the scan).
    if (parts) {
        std::vector<std::pair<int, uint32_t>> uses;
        // Larger scans evict early layers needed on the first decode steps. An expert
        // used repeatedly in the trailing chunk gets a decaying retention bonus.
        std::vector<int> recent;
        if (cfg_.prefill_block == 2048 && n >= 1024) {
            recent.assign(size_t(E), 0);
            for (int t = n - 64; t < n; ++t)
                for (const auto& e : sel[size_t(t)]) ++recent[size_t(e.first)];
        }
        for (size_t i = 0; i < used.size(); ++i) {
            uint32_t score = uint32_t(calls_of[i].size());
            if (!recent.empty() && recent[size_t(used[i])] >= 3) score += ExpertArena::kRecentBonus;
            uses.emplace_back(used[i], score);
        }
        arena_->scan_layer(moe_layer, uses);
    }
    MoeWaveInfo info;
    info.layer_id = moe_layer;
    info.n = n;
    info.route_wait_us = std::chrono::duration<double, std::micro>(t_routed - t_wait0).count();
    if (cfg_.record_events) {
        auto it = look_pred_.find(moe_layer);
        if (it != look_pred_.end()) {
            info.n_pred = int(it->second.size());
            for (int e : used)
                if (std::binary_search(it->second.begin(), it->second.end(), e)) ++info.n_pred_hit;
            look_pred_.erase(it);
        }
        auto iv = look_votes_.find(moe_layer);
        if (iv != look_votes_.end()) {
            auto ir = look_res_.find(moe_layer);
            const std::vector<uint8_t>* res = ir != look_res_.end() ? &ir->second : nullptr;
            for (size_t e = 0; e < iv->second.size(); ++e) {
                const uint32_t v = iv->second[e];
                if (!v) continue;
                const size_t bk = std::min<size_t>(v, size_t(MoeWaveInfo::kVoteBuckets)) - 1;
                const bool hit = std::binary_search(used.begin(), used.end(), int(e));
                const bool present = res && e < res->size() && (*res)[e];
                ++info.n_cand;
                ++info.vote_all[bk];
                if (present) ++info.vote_res[bk];
                if (hit) {
                    ++info.n_cand_hit;
                    ++info.vote_hit[bk];
                    if (present) ++info.vote_res_hit[bk];
                }
            }
            look_votes_.erase(iv);
            if (ir != look_res_.end()) look_res_.erase(ir);
        }
    }
    // prefetch_first_moe: remember this chunk's routing of the first MoE layer (token counts)
    // for the next prefill-sized forward (see forward()).
    if (first_moe_prefetch_on(n) && moe_layer == sched_.moe_tensor_ids.front()) {
        first_moe_votes_.assign(size_t(E), 0);
        for (const auto& s : sel)
            for (const auto& [e, swt] : s) ++first_moe_votes_[size_t(e)];
    }
    if (!deferred || !cfg_.expert_waves) {
        // ---- synchronous path (CPU) / waves off: demand warm-up, lookahead, expert-major batches ----
        // A batch of B experts (B = backend.expert_batch(): CPU 1 = one pinned slot at a time;
        // Metal 64) is fetched+pinned and computed for every chunk token that selected it.
        // Synchronous backend: released right away. Deferred (waves off): the pins of the LAST
        // batch are held until the GPU is past it (sync_to at the next wait); earlier batches
        // wait in place, since the arena needs their slots back.
        // Per-token accumulation stays in ascending expert id (moe_combine walks calls in order).
        prefetch_next();
        const size_t B = size_t(std::max(1, be_->expert_batch()));
        // ---- 0: demand warm-up. Start the reads of this layer's missing experts (one window
        // ahead of the batch being fetched) at Demand priority, so the misses of a layer are
        // read in parallel on the IO threads instead of one blocking fetch() at a time, and
        // ahead of any queued prefetch.
        const size_t W = std::max<size_t>(B, 8);
        size_t req_end = 0;
        auto request_upto = [&](size_t end) {
            end = std::min(end, used.size());
            if (!cfg_.demand_request || end <= req_end) return;
            const std::vector<int> ids(used.begin() + long(req_end), used.begin() + long(end));
            if (cfg_.record_events) events_.push_back({ArenaEvent::Request, moe_layer, -1, int(ids.size())});
            arena_->request(moe_layer, ids);
            req_end = end;
        };
        request_upto(W);
        for (size_t b0 = 0; b0 < used.size(); b0 += B) {
            const size_t b1 = std::min(used.size(), b0 + B);
            wcalls.clear();
            request_upto(b0 + W);
            const auto t_io0 = std::chrono::steady_clock::now();
            for (size_t i = b0; i < b1; ++i) {
                const int e = used[i];
                if (cfg_.record_events) events_.push_back({ArenaEvent::Fetch, moe_layer, e, 1});
                const uint64_t full0 = arena_->stats().exhausted;
                const uint8_t* sp = arena_->fetch(moe_layer, e, /*pin=*/true);
                if (!sp && arena_->stats().exhausted > full0) {
                    // Every slot is still loading (a lookahead prefetch as large as the arena): let
                    // the reads land -- Ready slots are evictable -- and retry once.
                    arena_->wait_idle();
                    sp = arena_->fetch(moe_layer, e, /*pin=*/true);
                }
                if (!sp) {
                    for (size_t j = b0; j < i; ++j) arena_->release(moe_layer, used[j]);
                    throw std::runtime_error("model: arena fetch failed for layer " + std::to_string(moe_layer) + " expert " + std::to_string(e));
                }
                add_calls(e, sp);
            }
            info.io_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_io0).count();
            ++info.waves;
            request_upto(b1 + W);   // next window's reads overlap this batch's compute
            try {
                run_calls();
            } catch (...) {
                for (size_t i = b0; i < b1; ++i) arena_->release(moe_layer, used[i]);
                throw;
            }
            std::vector<int> batch(used.begin() + long(b0), used.begin() + long(b1));
            if (deferred && b1 == used.size()) {
                pins_.push_back(PendingPins{be_->submit(), moe_layer, std::move(batch)});
            } else {
                if (deferred) sync_all();
                for (int e : batch) arena_->release(moe_layer, e);
            }
        }
        arena_->end_layer(moe_layer);
    } else {
        // ---- deferred path: expert-union waves -----------------------------------------------
        // One wave = every expert of the union the arena can hold at once: resident ones are held,
        // ALL misses are read in parallel, then ONE experts() op (grouped kernel) covers the whole
        // wave. Only if the arena runs out of evictable slots (union + pins > arena) is the rest
        // deferred to a further wave, after this one's GPU work and pins are retired.
        // Block prefill: the union can be the whole layer. Its missing experts are requested up
        // front (all reads in flight), then it is computed in batches of kBlockWaveExperts, resident
        // ones first, so the GPU works while the rest lands; the lookahead prefetch queues behind.
        std::vector<int> todo = used, later;
        std::vector<const uint8_t*> ptrs;
        bool prefetched = false, retried = false;
        if (parts) {
            std::stable_partition(todo.begin(), todo.end(), [&](int e) { return arena_->resident(moe_layer, e); });
            info.misses += int(arena_->request(moe_layer, todo));
            prefetch_next();
            prefetched = true;
        }
        size_t next_id = 0;
        auto next_batch = [&] {   // block prefill: the next batch of `later`
            const size_t e = std::min(later.size(), next_id + size_t(kBlockWaveExperts));
            todo.assign(later.begin() + long(next_id), later.begin() + long(e));
            next_id = e;
        };
        if (parts) {
            later.swap(todo);
            next_batch();
        }
        while (!todo.empty()) {
            ExpertWave wave;
            const auto t_io0 = std::chrono::steady_clock::now();
            arena_->wave_begin(moe_layer, todo, wave);
            bool ok = false;
            try {
                if (!wave.unknown.empty())
                    throw std::runtime_error("model: arena has no expert " + std::to_string(wave.unknown[0]) + " of layer " +
                                             std::to_string(moe_layer));
                // The union is held: the lookahead prefetch can no longer evict it. Its reads
                // queue behind this wave's misses (FIFO reader), so this layer stays first.
                if (!prefetched) {
                    prefetch_next();
                    prefetched = true;
                }
                if (cfg_.record_events)
                    for (int e : wave.ids) events_.push_back({ArenaEvent::Fetch, moe_layer, e, 1});
                ok = arena_->wave_finish(wave, ptrs);
            } catch (...) {
                arena_->wave_abort(wave);
                throw;
            }
            info.io_wait_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_io0).count();
            info.misses += int(wave.misses);
            if (!ok) throw std::runtime_error("model: expert read failed in layer " + std::to_string(moe_layer));
            if (wave.ids.empty()) {
                // Nothing evictable: earlier pins (the previous layer's, or this layer's last
                // wave) or in-flight reads (the lookahead prefetch) hold every slot. Retire the
                // pins, let the reads land (Ready slots are evictable), retry once.
                if (retried)
                    throw std::runtime_error("model: expert arena exhausted (layer " + std::to_string(moe_layer) + ": " +
                                             std::to_string(todo.size()) + " experts left, " +
                                             std::to_string(arena_->slot_count()) + " slots)");
                sync_all();
                arena_->wait_idle();
                retried = true;
                continue;
            }
            retried = false;
            ++info.waves;
            wcalls.clear();
            for (size_t k = 0; k < wave.ids.size(); ++k) add_calls(wave.ids[k], ptrs[k]);
            try {
                run_calls();
            } catch (...) {
                for (int e : wave.ids) arena_->release(moe_layer, e);
                throw;
            }
            // Pins live until a wait covers this dispatch; a further wave needs the slots back
            // now, so it retires this one first (the arena is smaller than the union).
            pins_.push_back(PendingPins{be_->submit(), moe_layer, wave.ids});
            todo = std::move(wave.deferred);
            if (!todo.empty()) sync_all();
            else if (parts) next_batch();
        }
        arena_->end_layer(moe_layer);
    }
    info.n_union = int(used.size());
    info.n_calls = int(calls.size());
    if (obs) obs->moe_wave(info);
    if (w.up.rows() != D) throw std::logic_error("moe_finish: up projection rows != dim");
    for (size_t i = 0; i < pieces.size(); ++i) {
        const int m = int(pieces[i].n());
        const size_t off = size_t(pieces[i].begin), c0 = piece_call[i];
        be_->moe_combine(m, L, int(piece_call[i + 1] - c0), tok.data() + c0, wt.data() + c0, b.ys + c0 * size_t(L), b.r);
        be_->rmsnorm(m, L, b.r, w.lat_norm.data(), p_.norm_eps, b.rn);
        // out = routed + shared (+ the caller's wide_write): fused into the up projection's store.
        MatmulEpilogue ep = out_ep ? *out_ep : MatmulEpilogue{};
        if (ep.ww_streams) ep.ww_streams += off * size_t(ep.ww_S) * size_t(D);
        ep.add = b.shared + off * size_t(D);
        ep.add_out = out;
        mm_ep(*be_, w.up, b.rn, m, b.routed, ep);
    }
    if (parts) sync_all();   // releases this layer's pins and staging (prefill_staging_bound counts on it)
}

// =====================================================================================
// forward
// =====================================================================================
// Every activation lives in the registered workspace (act_), so on a deferred backend the
// whole forward is enqueued without a single readback except, per MoE block, the router
// logits (the arena is host-managed: the host must know which experts to pin). The MoE
// block issues its router before its mixer and waits only after the mixer + shared expert
// are queued too, so the GPU computes those while the host routes. One more wait at the
// end (logits). CPU: the same op sequence, executed immediately -> bitwise the old golden.
void NemoModel::forward(const int32_t* tokens, int n, int slot, std::vector<float>* logits_all,
                        std::vector<float>* hidden_all, const float* const* emb) {
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: bad slot");
    if (n <= 0) throw std::invalid_argument("model: empty forward");
    const int64_t p0 = pos_[size_t(slot)];
    if (p0 + n > cfg_.capacity) throw std::length_error("model: slot capacity exceeded");
    OpProfile* prof = cfg_.profile ? &prof_ : nullptr;
    ForwardObserver* obs = cfg_.observer;
    std::chrono::steady_clock::time_point fwd_t0;
    if (obs) {
        obs->forward_begin(slot, p0, n);
        fwd_t0 = std::chrono::steady_clock::now();
    }
    try {
        const int D = p_.dim, S = p_.n_residuals;
        const float eps = p_.norm_eps;
        const size_t N = size_t(n);
        const auto ft0 = std::chrono::steady_clock::now();
        join_dense_warm();              // first forward: the dense prefault is done (no-op after)
        wait_restore();                 // warm-start spans landed before any MoE op reads them
        sync_all();                     // nothing queued may still use the workspace
        if (!first_fwd_done_) {
            first_fwd_done_ = true;
            first_fwd_prep_us_ =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ft0).count();
            load_mark("first_fwd_prep", first_fwd_prep_us_);
        }
        act_->reset();
        const bool cap = gdp_capture_;
        cap_.valid = false;
        cap_.blocks.clear();
        if (cfg_.record_events) {
            look_pred_.clear();
            look_votes_.clear();
            look_res_.clear();
        }
        // prefetch_first_moe: the first MoE layer has no router lookahead; start the reads of
        // the experts the previous prefill-sized chunk routed there (vote / top-B filtered)
        // now, so they overlap the embedding + the blocks before it. Pins of the previous
        // forward are retired (sync_all above) and a prefetch never evicts a pinned / loading
        // slot, so this only changes IO timing.
        pf_budget_used_.clear();   // prefetch_budget: a fresh read budget per layer per forward
        ++pf_fwd_seq_;
        if (first_moe_prefetch_on(n) && !first_moe_votes_.empty()) {
            const int l0 = sched_.moe_tensor_ids.front();
            prefetch_selected(l0, n, first_moe_votes_, cfg_.prefetch_vote, cfg_.prefetch_top_b);
            if (cfg_.record_events) look_votes_[l0] = first_moe_votes_;
        }
        PageArena& A = *act_;
        float* streams = A.make<float>(N * size_t(S) * size_t(D));
        {
            std::vector<float> e(static_cast<size_t>(D));
            for (int t = 0; t < n; ++t) {
                // Vision round: an override row (image features at an [IMG] position) replaces
                // the token embedding in every stream; text-only forwards (emb == nullptr) run
                // exactly the old loop.
                const float* src = emb ? emb[t] : nullptr;
                if (!src) {
                    embed(tokens[t], e.data());
                    src = e.data();
                }
                for (int s = 0; s < S; ++s) std::copy(src, src + D, streams + (size_t(t) * size_t(S) + size_t(s)) * size_t(D));
            }
        }
        float *x_in = A.make<float>(N * D), *sc = A.make<float>(N * D), *mix = A.make<float>(N * D);
        float *xffn = A.make<float>(N * D), *u = A.make<float>(N * D), *hs = A.make<float>(N * D);
        const ref::GdpDims& g = p_.gdp;
        float *qp = nullptr, *kp = nullptr, *vp = nullptr, *bp = nullptr, *ap = nullptr, *zp = nullptr, *gy = nullptr;
        if (sched_.n_gdp > 0) {
            qp = A.make<float>(N * size_t(g.cq()));
            kp = A.make<float>(N * size_t(g.ck()));
            vp = A.make<float>(N * size_t(g.cv()));
            bp = A.make<float>(N * size_t(g.H * g.NH));
            ap = A.make<float>(N * size_t(g.H));
            zp = A.make<float>(N * size_t(g.H * g.DV));
            gy = A.make<float>(N * size_t(g.H * g.DV));
        }
        std::unique_ptr<DsaBufs> dsa;
        if (sched_.n_dsa > 0) dsa = std::make_unique<DsaBufs>(A, p_.dsa, n, D);
        std::unique_ptr<MoeBufs> moe;
        if (!sched_.moe_tensor_ids.empty()) moe = std::make_unique<MoeBufs>(A, p_, n, n);
        float* ffn_h = A.make<float>(N * size_t(std::max(1, p_.hidden_dim)));

        // A block's residual write (wide_write of its mixer / FFN output), fused into the
        // projection that produces that output (dense-wide round; bitwise the separate op).
        auto ww_ep = [&](const auto& conn) {
            MatmulEpilogue e;
            e.ww_streams = streams;
            e.ww_S = S;
            e.ww_write = conn.write.data();
            e.ww_retention = conn.retention.data();
            e.ww_max_forget = p_.max_forget;
            return e;
        };
        for (size_t bi = 0; bi < blocks_w_.size(); ++bi) {
            const BlockW& w = blocks_w_[bi];
            const Block& b = *w.b;
            const MoeW* nxt = nullptr;
            const MoeW* nxt2 = nullptr;
            uint64_t route = 0;
            bool x_in_read = false;     // the mixer's input already read (paired with the shortcut read)
            if (b.ffn == FfnKind::Moe) {
                Attrib at(obs, b.ffn_tensor_id, LayerKind::Moe);
                // shortcut read: PRE-mixer streams (model.py:436-443). The mixer's attention read
                // takes the same pre-mixer streams: both in one op (dense-wide round; the
                // reads are independent, so the values are those of two wide_read_norm calls).
                be_->wide_read_norm2(n, S, D, streams, eps, w.sc_read.data(), w.sc_norm.data(), sc, w.ac.read.data(),
                                     w.attn_norm.data(), x_in);
                x_in_read = true;
                nxt = next_moe(int(bi));
                nxt2 = cfg_.prefetch_depth >= 2 ? next_moe(int(bi), 1) : nullptr;
                route = moe_issue(w.moe, nxt, nxt2, n, sc, *moe);
            }
            if (b.mixer == MixerKind::Gdp) {
                ProfScope ps(prof, OpProfile::GdpMixer, n, obs, int(bi), b.mixer_id, LayerKind::Gdp);
                if (!x_in_read) be_->wide_read_norm(n, S, D, streams, w.ac.read.data(), w.attn_norm.data(), eps, x_in);
                GdpProj pj{qp, kp, vp, bp, ap, zp};
                if (cap) {              // verify forward: this layer's projections stay alive for rollback_verify
                    float *cq = A.make<float>(N * size_t(g.cq())), *ck = A.make<float>(N * size_t(g.ck())),
                          *cv = A.make<float>(N * size_t(g.cv())), *cb = A.make<float>(N * size_t(g.H * g.NH)),
                          *ca = A.make<float>(N * size_t(g.H)), *cz = A.make<float>(N * size_t(g.H * g.DV));
                    pj = GdpProj{cq, ck, cv, cb, ca, cz};
                    cap_.blocks.push_back({bi, pj});
                }
                mm_group(*be_, {{&w.gdp.wq, const_cast<float*>(pj.q)}, {&w.gdp.wk, const_cast<float*>(pj.k)},
                                 {&w.gdp.wv, const_cast<float*>(pj.v)}, {&w.gdp.w_beta, const_cast<float*>(pj.b)},
                                 {&w.gdp.w_decay, const_cast<float*>(pj.a)}, {&w.gdp.wo_gate, const_cast<float*>(pj.z)}},
                         x_in, n);
                const ref::GdpState st{gdp_->S(slot, b.gdp_slot), gdp_->conv_q(slot, b.gdp_slot), gdp_->conv_k(slot, b.gdp_slot),
                                       gdp_->conv_v(slot, b.gdp_slot)};
                be_->gdp_mixer(g, w.gdp.gp, n, pj, st, gy);
                const MatmulEpilogue we = ww_ep(w.ac);
                mm_ep(*be_, w.gdp.wo, gy, n, mix, we);   // + wide_write(mix)
            } else {
                ProfScope ps(prof, OpProfile::DsaMixer, n, obs, int(bi), b.mixer_id, LayerKind::Dsa);
                if (!x_in_read) be_->wide_read_norm(n, S, D, streams, w.ac.read.data(), w.attn_norm.data(), eps, x_in);
                const MatmulEpilogue we = ww_ep(w.ac);   // wo + wide_write(mix), one op
                dsa_mixer(*be_, *dsa, w.dsa, p_.dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *kv_, b.dsa_slot, idx_.get(),
                          b.indexer_slot, slot, p0, n, x_in, D, mix, &we);
            }
            if (b.ffn == FfnKind::None) continue;
            if (b.ffn == FfnKind::Dense) {
                ProfScope ps(prof, OpProfile::DenseFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Dense);
                be_->wide_read_norm(n, S, D, streams, w.fc.read.data(), w.ffn_norm.data(), eps, xffn);
                const MatmulEpilogue we = ww_ep(w.fc);   // w2 + wide_write(u), one op
                dense_ffn(w.ffn_w1, w.ffn_w2, xffn, n, ffn_h, u, &we);
            } else {
                ProfScope ps(prof, OpProfile::MoeFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Moe);
                be_->wide_read_norm(n, S, D, streams, w.fc.read.data(), w.ffn_norm.data(), eps, xffn);
                dense_ffn(w.moe.sh_w1, w.moe.sh_w2, xffn, n, moe->sh_h, moe->shared);
                be_->submit();          // GPU: mixer + shared expert, while the host routes
                const MatmulEpilogue we = ww_ep(w.fc);   // up + add(shared) + wide_write(u), one op
                moe_finish(w.moe, nxt, nxt2, n, route, *moe, u, &we);
            }
        }
        // ---- readout ------------------------------------------------------------------------
        {
            ProfScope ps(prof, OpProfile::Readout, n, obs, -1, -1, LayerKind::Readout);
            be_->wide_read_norm(n, S, D, streams, readout_.data(), final_norm_.data(), eps, hs);
            if (logits_all) {
                logits_all->assign(N * size_t(p_.vocab_size), 0.f);
                mm(*be_, output_, hs, n, logits_all->data());   // host output: the op flushes
                std::copy(logits_all->end() - p_.vocab_size, logits_all->end(), logits_.begin());
            } else {
                logits_of(hs + (N - 1) * size_t(D), logits_.data());
                if (output_ref_) mm(*be_, output_ref_, hs + (N - 1) * size_t(D), 1, logits_ref_.data());
            }
            sync_all();                 // hs is read below; releases the last expert pins
            if (hidden_all) hidden_all->assign(hs, hs + N * size_t(D));
            last_h_[size_t(slot)].assign(hs + (N - 1) * size_t(D), hs + N * size_t(D));
            pos_[size_t(slot)] = p0 + n;
            if (cap) {
                cap_.hidden.assign(hs, hs + N * size_t(D));
                cap_.slot = slot;
                cap_.p0 = p0;
                cap_.n = n;
                cap_.valid = true;
            }
        }
    } catch (...) {
        abort_pending();
        throw;
    }
    if (obs)
        obs->forward_end(slot, p0, n, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fwd_t0).count());
}

// =====================================================================================
// block prefill (EngineConfig::prefill_block, REPORT-prefill-block.md)
// =====================================================================================
// forward() over the chunks `parts` of one block, layer by layer: a layer runs every chunk before
// the next layer starts. A layer reads only its own state (KV / indexer rows, GDP state) and its
// input rows, and the chunks go through it in order, so each chunk sees exactly what it would see
// in a whole-model forward of its own: the same ops on the same rows, only reordered. The MoE
// layers are where the order pays: the block is routed at once and each expert is read once.
//   per MoE block: routers of all chunks -> mixer + shared expert of all chunks (the GPU works on
//   them while the host routes and reads) -> moe_finish(parts): scan-order eviction, all misses
//   requested, expert batches, combine + up projection per chunk, wait.
// Host memory: the streams, router logits, latents and expert outputs of the whole block; the rest
// is one chunk's (blk_act_, sized for the largest block up front).
void NemoModel::forward_block(const int32_t* tokens, const std::vector<TokenRange>& parts, int slot,
                              std::vector<float>* hidden_all, const float* const* emb) {
    const int n = int(parts.back().end);
    int C = 0;
    for (const TokenRange& r : parts) C = std::max(C, int(r.n()));
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: bad slot");
    const int64_t p0 = pos_[size_t(slot)];
    if (p0 + n > cfg_.capacity) throw std::length_error("model: slot capacity exceeded");
    OpProfile* prof = cfg_.profile ? &prof_ : nullptr;
    ForwardObserver* obs = cfg_.observer;
    const auto fwd_t0 = std::chrono::steady_clock::now();
    if (obs) obs->forward_begin(slot, p0, n);
    try {
        const int D = p_.dim, S = p_.n_residuals;
        const float eps = p_.norm_eps;
        const size_t N = size_t(n), P = size_t(C), SD = size_t(S) * size_t(D);
        join_dense_warm();
        wait_restore();
        sync_all();
        if (!first_fwd_done_) {
            first_fwd_done_ = true;
            first_fwd_prep_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fwd_t0).count();
            load_mark("first_fwd_prep", first_fwd_prep_us_);
        }
        cap_.valid = false;
        cap_.blocks.clear();
        if (cfg_.record_events) {
            look_pred_.clear();
            look_votes_.clear();
            look_res_.clear();
        }
        pf_budget_used_.clear();
        ++pf_fwd_seq_;
        if (first_moe_prefetch_on(n) && !first_moe_votes_.empty()) {
            const int l0 = sched_.moe_tensor_ids.front();
            prefetch_selected(l0, n, first_moe_votes_, cfg_.prefetch_vote, cfg_.prefetch_top_b);
            if (cfg_.record_events) look_votes_[l0] = first_moe_votes_;
        }
        if (!blk_act_) {
            blk_act_ = std::make_unique<PageArena>(size_t(prefill_staging_bound(staging_shape()).workspace));
            Backend* be = be_.get();
            blk_act_->on_chunk([be](void* b, size_t len) { be->register_region(b, len); });
        }
        blk_act_->reset();
        PageArena& A = *blk_act_;
        float* streams = A.make<float>(N * SD);
        std::unique_ptr<MoeBufs> moe;
        if (!sched_.moe_tensor_ids.empty()) moe = std::make_unique<MoeBufs>(A, p_, n, C);
        const bool idx_shared = sched_.n_indexer < sched_.n_dsa;   // dsa.sharing: later layers reuse selections
        int32_t* idx_all = idx_shared ? A.make<int32_t>(N * size_t(p_.dsa.topk)) : nullptr;
        bool idx_ready = false;
        std::unique_ptr<DsaBufs> dsa;
        if (sched_.n_dsa > 0) dsa = std::make_unique<DsaBufs>(A, p_.dsa, C, D);
        float *x_in = A.make<float>(P * D), *sc = A.make<float>(P * D), *mix = A.make<float>(P * D);
        float *xffn = A.make<float>(P * D), *u = A.make<float>(P * D), *hs = A.make<float>(P * D);
        const ref::GdpDims& g = p_.gdp;
        GdpProj pj{};
        float* gy = nullptr;
        if (sched_.n_gdp > 0) {
            float *q = A.make<float>(P * size_t(g.cq())), *k = A.make<float>(P * size_t(g.ck())),
                  *v = A.make<float>(P * size_t(g.cv())), *bt = A.make<float>(P * size_t(g.H * g.NH)),
                  *a = A.make<float>(P * size_t(g.H)), *z = A.make<float>(P * size_t(g.H * g.DV));
            pj = GdpProj{q, k, v, bt, a, z};
            gy = A.make<float>(P * size_t(g.H * g.DV));
        }
        float* ffn_h = A.make<float>(P * size_t(std::max(1, p_.hidden_dim)));
        {
            std::vector<float> e(static_cast<size_t>(D));
            for (int t = 0; t < n; ++t) {
                const float* src = emb ? emb[t] : nullptr;
                if (!src) {
                    embed(tokens[t], e.data());
                    src = e.data();
                }
                for (int s = 0; s < S; ++s) std::copy(src, src + D, streams + size_t(t) * SD + size_t(s) * size_t(D));
            }
        }
        auto ww_ep = [&](const auto& conn, float* rows) {
            MatmulEpilogue e;
            e.ww_streams = rows;
            e.ww_S = S;
            e.ww_write = conn.write.data();
            e.ww_retention = conn.retention.data();
            e.ww_max_forget = p_.max_forget;
            return e;
        };
        for (size_t bi = 0; bi < blocks_w_.size(); ++bi) {
            const BlockW& w = blocks_w_[bi];
            const Block& b = *w.b;
            const bool is_moe = b.ffn == FfnKind::Moe;
            const MoeW *nxt = nullptr, *nxt2 = nullptr;
            uint64_t route = 0;
            if (is_moe) {
                Attrib at(obs, b.ffn_tensor_id, LayerKind::Moe);
                nxt = next_moe(int(bi));
                nxt2 = cfg_.prefetch_depth >= 2 ? next_moe(int(bi), 1) : nullptr;
                for (const TokenRange& r : parts) {   // PRE-mixer streams of every chunk
                    const size_t o = size_t(r.begin);
                    be_->wide_read_norm(int(r.n()), S, D, streams + o * SD, w.sc_read.data(), w.sc_norm.data(), eps, sc);
                    route = moe_issue(w.moe, nxt, nxt2, int(r.n()), sc, moe->at(p_, o));
                }
            }
            auto mixer = [&](const TokenRange& r) {
                const int m = int(r.n());
                float* rows = streams + size_t(r.begin) * SD;
                be_->wide_read_norm(m, S, D, rows, w.ac.read.data(), w.attn_norm.data(), eps, x_in);
                const MatmulEpilogue we = ww_ep(w.ac, rows);
                if (b.mixer == MixerKind::Gdp) {
                    mm_group(*be_, {{&w.gdp.wq, const_cast<float*>(pj.q)}, {&w.gdp.wk, const_cast<float*>(pj.k)},
                                     {&w.gdp.wv, const_cast<float*>(pj.v)}, {&w.gdp.w_beta, const_cast<float*>(pj.b)},
                                     {&w.gdp.w_decay, const_cast<float*>(pj.a)}, {&w.gdp.wo_gate, const_cast<float*>(pj.z)}},
                             x_in, m);
                    const ref::GdpState st{gdp_->S(slot, b.gdp_slot), gdp_->conv_q(slot, b.gdp_slot),
                                           gdp_->conv_k(slot, b.gdp_slot), gdp_->conv_v(slot, b.gdp_slot)};
                    be_->gdp_mixer(g, w.gdp.gp, m, pj, st, gy);
                    mm_ep(*be_, w.gdp.wo, gy, m, mix, we);
                } else {
                    if (idx_all) dsa->idx = idx_all + size_t(r.begin) * size_t(p_.dsa.topk);
                    if (!w.dsa.has_indexer) dsa->idx_n = idx_ready ? m : 0;
                    dsa_mixer(*be_, *dsa, w.dsa, p_.dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *kv_, b.dsa_slot, idx_.get(),
                              b.indexer_slot, slot, p0 + r.begin, m, x_in, D, mix, &we);
                }
            };
            auto submit_some = [&](size_t i) {   // keep the GPU fed while the rest is encoded
                if (i % 4 == 3) be_->submit();
            };
            {
                const bool is_gdp = b.mixer == MixerKind::Gdp;
                ProfScope ps(prof, is_gdp ? OpProfile::GdpMixer : OpProfile::DsaMixer, n, obs, int(bi), b.mixer_id,
                             is_gdp ? LayerKind::Gdp : LayerKind::Dsa);
                for (size_t i = 0; i < parts.size(); ++i) {
                    mixer(parts[i]);
                    submit_some(i);
                }
                if (!is_gdp && w.dsa.has_indexer) idx_ready = true;
            }
            if (b.ffn == FfnKind::None) continue;
            if (b.ffn == FfnKind::Dense) {
                ProfScope ps(prof, OpProfile::DenseFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Dense);
                for (size_t i = 0; i < parts.size(); ++i) {
                    const int m = int(parts[i].n());
                    float* rows = streams + size_t(parts[i].begin) * SD;
                    be_->wide_read_norm(m, S, D, rows, w.fc.read.data(), w.ffn_norm.data(), eps, xffn);
                    const MatmulEpilogue we = ww_ep(w.fc, rows);
                    dense_ffn(w.ffn_w1, w.ffn_w2, xffn, m, ffn_h, u, &we);
                    submit_some(i);
                }
            } else {
                ProfScope ps(prof, OpProfile::MoeFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Moe);
                for (size_t i = 0; i < parts.size(); ++i) {
                    const size_t o = size_t(parts[i].begin);
                    const int m = int(parts[i].n());
                    be_->wide_read_norm(m, S, D, streams + o * SD, w.fc.read.data(), w.ffn_norm.data(), eps, xffn);
                    dense_ffn(w.moe.sh_w1, w.moe.sh_w2, xffn, m, moe->sh_h, moe->shared + o * size_t(D));
                    submit_some(i);
                }
                be_->submit();
                const MatmulEpilogue we = ww_ep(w.fc, streams);
                moe_finish(w.moe, nxt, nxt2, n, route, *moe, u, &we, &parts);
            }
        }
        arena_->end_scan();
        // ---- readout: the last row's logits; every row's hidden when asked ----------------------
        {
            ProfScope ps(prof, OpProfile::Readout, n, obs, -1, -1, LayerKind::Readout);
            if (hidden_all) hidden_all->resize(N * size_t(D));
            const float* last = hs;
            for (const TokenRange& r : parts) {
                if (!hidden_all && r.end != n) continue;
                const int m = int(r.n());
                be_->wide_read_norm(m, S, D, streams + size_t(r.begin) * SD, readout_.data(), final_norm_.data(), eps, hs);
                last = hs + size_t(m - 1) * size_t(D);
                if (r.end == n) {
                    logits_of(last, logits_.data());
                    if (output_ref_) mm(*be_, output_ref_, last, 1, logits_ref_.data());
                }
                sync_all();
                if (hidden_all) std::copy(hs, hs + size_t(m) * size_t(D), hidden_all->begin() + long(size_t(r.begin) * size_t(D)));
            }
            last_h_[size_t(slot)].assign(last, last + D);
            pos_[size_t(slot)] = p0 + n;
        }
    } catch (...) {
        arena_->end_scan();
        abort_pending();
        throw;
    }
    if (obs)
        obs->forward_end(slot, p0, n, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fwd_t0).count());
}

void NemoModel::forward_step(const int32_t* tokens, const std::vector<TokenRange>& fw, const PrefillStep& st, int slot,
                             std::vector<float>* hidden_all, const float* const* emb) {
    if (st.count == 0 || st.first + st.count > fw.size()) throw std::invalid_argument("model: bad prefill step");
    if (st.count == 1) return forward(tokens, int(fw[st.first].n()), slot, nullptr, hidden_all, emb);
    std::vector<TokenRange> parts;
    for (size_t i = st.first; i < st.first + st.count; ++i)
        parts.push_back({fw[i].begin - fw[st.first].begin, fw[i].end - fw[st.first].begin});
    forward_block(tokens, parts, slot, hidden_all, emb);
}

// The forwards `fw` of one prompt (tokens / emb: the row at fw[0].begin), grouped into blocks, with
// a prefix checkpoint right after each position of `saves`.
void NemoModel::prefill_forwards(const int32_t* tokens, const std::vector<TokenRange>& fw, const std::vector<int64_t>& saves,
                                 int slot, const float* const* emb) {
    for (const PrefillStep& st : prefill_steps(fw, saves)) {
        const size_t o = size_t(fw[st.first].begin - fw.front().begin);
        forward_step(tokens + o, fw, st, slot, nullptr, emb ? emb + o : nullptr);
        if (std::binary_search(saves.begin(), saves.end(), fw[st.first + st.count - 1].end)) prefix_checkpoint_save(slot);
    }
}

const std::vector<float>& NemoModel::prefill(const std::vector<int32_t>& tokens, int slot) {
    if (tokens.empty()) throw std::invalid_argument("model: empty prompt");
    prefill_forwards(tokens.data(), chunk_ranges(0, int64_t(tokens.size()), cfg_.prefill_chunk), {}, slot, nullptr);
    return logits_;
}

void NemoModel::prefill(const std::vector<std::vector<int32_t>>& prompts, const std::vector<int>& slots) {
    if (prompts.size() != slots.size()) throw std::invalid_argument("model: prompts/slots size mismatch");
    for (size_t i = 0; i < prompts.size(); ++i) prefill(prompts[i], slots[i]);
}

const std::vector<float>& NemoModel::prefill(const std::vector<int32_t>& tokens, int slot, const std::vector<const float*>& emb) {
    if (emb.empty()) return prefill(tokens, slot);
    if (tokens.empty()) throw std::invalid_argument("model: empty prompt");
    if (emb.size() != tokens.size()) throw std::invalid_argument("model: one embedding override slot per token");
    prefill_forwards(tokens.data(), chunk_ranges(0, int64_t(tokens.size()), cfg_.prefill_chunk), {}, slot, emb.data());
    return logits_;
}

// =====================================================================================
// vision encoder (lazy)
// =====================================================================================
void NemoModel::encode_image(const float* patches, int rows, int cols, float* out) {
    p_.vision.require();
    if (p_.vision.text_dim != p_.dim) throw std::runtime_error("vision: adapter width != model dim");
    sync_all();   // the tower's ops queue behind nothing of ours; its workspace is its own
    auto ms = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!vision_) {
        join_dense_warm();   // the startup prefault may still be walking dense.bin
        auto t = std::chrono::steady_clock::now();
        vision_ = std::make_unique<VisionModel>(ws_, p_.vision);
        vinfo_.bind_ms = ms(t);
        t = std::chrono::steady_clock::now();
        vision_->prefault(cfg_.warm_threads > 0 ? cfg_.warm_threads : 8);
        vinfo_.prefault_ms = ms(t);
        t = std::chrono::steady_clock::now();
        vision_->attach(*be_);
        vinfo_.attach_ms = ms(t);
        vinfo_.loaded = true;
        vinfo_.weight_bytes = vision_->weight_bytes();
        vinfo_.owned_bytes = vision_->owned_bytes();
        vinfo_.resident_bytes = 0;
        for (const auto& [a, b] : vision_->ranges()) vinfo_.resident_bytes += uint64_t(b - a);
    }
    const auto t = std::chrono::steady_clock::now();
    vision_->encode(*be_, patches, rows, cols, out);
    vinfo_.encode_ms = ms(t);
    vinfo_.workspace_bytes = vision_->last_stats().workspace_bytes;
    ++vinfo_.images;
}

void NemoModel::release_vision() {
    if (!vision_) return;
    sync_all();
    vision_->detach(*be_);
    vision_.reset();
    vinfo_.loaded = false;
    // The tower's pages were faulted after the load-time drop: drop the dead ranges again
    // (int8 dense mode; a no-op when the whole mapping is GPU-registered).
    dead_dense_dropped_ = false;
    drop_dead_dense_pages();
}

const std::vector<float>& NemoModel::decode_step(int slot, int32_t token) {
    forward(&token, 1, slot, nullptr, nullptr);
    return logits_;
}

int64_t NemoModel::pos(int slot) const { return pos_.at(static_cast<size_t>(slot)); }

void NemoModel::reset(int slot) {
    sync_all();                         // host writes below (GDP zeroing): the GPU must be done
    truncate(slot, 0);
    if (gdp_) gdp_->reset(slot);
    if (mtp_) mtp_truncate(slot, 0);
    std::fill(last_h_.at(size_t(slot)).begin(), last_h_[size_t(slot)].end(), 0.f);
}

void NemoModel::truncate(int slot, int64_t len) {
    if (len < 0 || len > pos_.at(size_t(slot))) throw std::out_of_range("model: truncate beyond position");
    if (kv_) kv_->truncate(slot, len);
    if (idx_) idx_->truncate(slot, len);
    pos_[size_t(slot)] = len;
    ckpt_invalidate_above(slot, len);   // rows >= len will be overwritten: those checkpoints are gone
}

// Whole-slot GDP copies, queued on the backend in op order (Metal: one 16 B-vector copy kernel,
// ~0.2 ms for the real 31.65 MB slot instead of a host memcpy behind a full sync), then synced so
// the state is host-visible on return, as before.
void NemoModel::snapshot_gdp(int slot) {
    Attrib at(cfg_.observer, -1, LayerKind::Gdp);   // the copy kernel's events: GDP state
    if (gdp_) be_->copy(gdp_->base() + gdp_->offset(slot + cfg_.n_slots, 0), gdp_->base() + gdp_->offset(slot, 0), gdp_->slot_stride());
    sync_all();
}
void NemoModel::restore_gdp(int slot) {
    Attrib at(cfg_.observer, -1, LayerKind::Gdp);
    if (gdp_) be_->copy(gdp_->base() + gdp_->offset(slot, 0), gdp_->base() + gdp_->offset(slot + cfg_.n_slots, 0), gdp_->slot_stride());
    sync_all();
}
// Prefix bank: slot + (2 + prefix_checkpoints)*n. Same queued copy kernel as the scratch snapshot above.
void NemoModel::snapshot_prefix(int slot) {
    if (!cfg_.gdp_prefix_bank) throw std::logic_error("model: snapshot_prefix needs EngineConfig::gdp_prefix_bank");
    Attrib at(cfg_.observer, -1, LayerKind::Gdp);
    if (gdp_)
        be_->copy(gdp_->base() + gdp_->offset(slot + (2 + cfg_.prefix_checkpoints) * cfg_.n_slots, 0),
                  gdp_->base() + gdp_->offset(slot, 0), gdp_->slot_stride());
    sync_all();
    prefix_h_.at(size_t(slot)) = last_h_.at(size_t(slot));
}
void NemoModel::restore_prefix(int slot) {
    if (!cfg_.gdp_prefix_bank) throw std::logic_error("model: restore_prefix needs EngineConfig::gdp_prefix_bank");
    Attrib at(cfg_.observer, -1, LayerKind::Gdp);
    if (gdp_)
        be_->copy(gdp_->base() + gdp_->offset(slot, 0),
                  gdp_->base() + gdp_->offset(slot + (2 + cfg_.prefix_checkpoints) * cfg_.n_slots, 0),
                  gdp_->slot_stride());
    sync_all();
    last_h_.at(size_t(slot)) = prefix_h_.at(size_t(slot));
    if (cap_.slot == slot) cap_.valid = false;   // a pending verify capture no longer matches the state
}
void NemoModel::forward_verify(const int32_t* tokens, int n, int slot, std::vector<float>* logits_all,
                               std::vector<float>* hidden_all) {
    gdp_capture_ = true;
    try {
        forward(tokens, n, slot, logits_all, hidden_all);
    } catch (...) {
        gdp_capture_ = false;
        throw;
    }
    gdp_capture_ = false;
}

void NemoModel::rollback_verify(int slot, int n_keep) {
    if (!cap_.valid || cap_.slot != slot || pos_.at(size_t(slot)) != cap_.p0 + cap_.n)
        throw std::logic_error("model: rollback_verify without a live forward_verify on this slot");
    if (n_keep < 1 || n_keep > cap_.n) throw std::out_of_range("model: rollback_verify keep out of range");
    try {
        restore_gdp(slot);              // syncs; the captured projections are untouched (no reset since)
        PageArena& A = *act_;
        const ref::GdpDims& g = p_.gdp;
        float* gy = A.make<float>(size_t(n_keep) * size_t(g.H * g.DV));   // output unused: state only
        for (const GdpCapture::Blk& c : cap_.blocks) {
            const Block& b = *blocks_w_[c.bi].b;
            Attrib at(cfg_.observer, b.mixer_id, LayerKind::Gdp);   // kernel events keep their GDP layer context
            const ref::GdpState st{gdp_->S(slot, b.gdp_slot), gdp_->conv_q(slot, b.gdp_slot), gdp_->conv_k(slot, b.gdp_slot),
                                   gdp_->conv_v(slot, b.gdp_slot)};
            be_->gdp_mixer(g, blocks_w_[c.bi].gdp.gp, n_keep, c.pj, st, gy);
        }
        sync_all();
    } catch (...) {
        abort_pending();
        throw;
    }
    truncate(slot, cap_.p0 + n_keep);
    const size_t D = size_t(p_.dim);
    last_h_[size_t(slot)].assign(cap_.hidden.begin() + std::ptrdiff_t(size_t(n_keep - 1) * D),
                                 cap_.hidden.begin() + std::ptrdiff_t(size_t(n_keep) * D));
    cap_.valid = false;
}

const std::vector<float>& NemoModel::last_hidden(int slot) const { return last_h_.at(static_cast<size_t>(slot)); }

// =====================================================================================
// Prefix-state persistence (prefix_state.hpp)
// =====================================================================================
std::string NemoModel::prefix_state_config() const {
    std::string s;
    auto kv = [&s](const char* k, const std::string& v) { s += std::string(k) + "=" + v + "\n"; };
    auto ki = [&kv](const char* k, int64_t v) { kv(k, std::to_string(v)); };
    kv("format", "nemo-prefix-state/1");
    kv("backend", backend_name(cfg_.backend));
    ki("n_layers", p_.n_layers);
    ki("dim", p_.dim);
    ki("vocab", p_.vocab_size);
    ki("n_dsa", sched_.n_dsa);
    ki("n_indexer", sched_.n_indexer);
    ki("n_gdp", sched_.n_gdp);
    kv("dsa_sharing", p_.dsa_sharing);
    ki("kv_row_bytes", kv_ ? int64_t(kv_->row_bytes()) : 0);
    ki("idx_key_row_bytes", idx_ ? int64_t(idx_->key_row_bytes()) : 0);
    ki("idx_k_heads", idx_ ? idx_->k_heads() : 0);
    ki("gdp_slot_stride", gdp_ ? int64_t(gdp_->slot_stride()) : 0);
    ki("gdp_layer_bytes", gdp_ ? int64_t(gdp_->shape().layer_bytes()) : 0);
    ki("mtp", mtp_ ? 1 : 0);
    ki("mtp_kv_row_bytes", mtp_kv_ ? int64_t(mtp_kv_->row_bytes()) : 0);
    ki("mtp_idx_key_row_bytes", mtp_idx_ ? int64_t(mtp_idx_->key_row_bytes()) : 0);
    ki("capacity", cfg_.capacity);
    ki("prefill_chunk", cfg_.prefill_chunk);
    kv("dense_quant", dense_quant_name(cfg_.dense_quant));
    ki("dense_quant_group", cfg_.dense_quant_group);
    kv("dense_quant_skip", cfg_.dense_quant_skip);
    ki("dense_wide", cfg_.dense_wide ? 1 : 0);
    kv("lm_head", lm_head_name(cfg_.lm_head));
    ki("lm_head_group", cfg_.lm_head_group);
    ki("group_experts", cfg_.backend_opts.group_experts ? 1 : 0);
    ki("tile_dense", cfg_.backend_opts.tile_dense ? 1 : 0);
    ki("sw_dense_min", cfg_.backend_opts.sw_dense_min);
    ki("mma_dense_min", cfg_.backend_opts.mma_dense_min);
    ki("mma_dense_xs", cfg_.backend_opts.mma_dense_xs ? 1 : 0);
    if (cfg_.backend_opts.mma_dense_small > 0) ki("mma_dense_small", cfg_.backend_opts.mma_dense_small);   // off: older files stay valid
    ki("mma_experts_min", cfg_.backend_opts.mma_experts_min);
    ki("mma_experts_xs", cfg_.backend_opts.mma_experts_xs ? 1 : 0);
    ki("expert_waves", cfg_.expert_waves ? 1 : 0);
    return s;
}

std::vector<uint64_t> NemoModel::slot_state_layout(int64_t len, int64_t mtp_len, bool with_snap) const {
    std::vector<uint64_t> v;
    v.push_back(uint64_t(p_.dim) * 4);
    if (kv_)
        for (int l = 0; l < kv_->n_layers(); ++l) {
            v.push_back(uint64_t(len) * kv_->row_bytes());
            v.push_back(uint64_t(len) * kv_->row_bytes());
        }
    if (idx_)
        for (int l = 0; l < idx_->n_layers(); ++l) {
            v.push_back(uint64_t(len) * idx_->key_row_bytes());
            v.push_back(uint64_t(len) * uint64_t(idx_->k_heads()) * 4);
        }
    if (gdp_) {
        v.push_back(gdp_->slot_stride());
        if (with_snap) v.push_back(gdp_->slot_stride());
    }
    if (mtp_ && mtp_len > 0) {
        v.push_back(uint64_t(mtp_len) * mtp_kv_->row_bytes());
        v.push_back(uint64_t(mtp_len) * mtp_kv_->row_bytes());
        v.push_back(uint64_t(mtp_len) * mtp_idx_->key_row_bytes());
        v.push_back(uint64_t(mtp_len) * uint64_t(mtp_idx_->k_heads()) * 4);
    }
    return v;
}

std::vector<ByteRegion> NemoModel::export_slot_state(int slot, int64_t len, int64_t mtp_len, bool with_snap) {
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: export_slot_state slot");
    if (len <= 0 || len != pos_.at(size_t(slot))) throw std::logic_error("model: export_slot_state needs len == pos(slot) > 0");
    if (mtp_len < 0 || mtp_len > len || (mtp_len > 0 && (!mtp_ || mtp_len > this->mtp_len(slot))))
        throw std::logic_error("model: export_slot_state mtp_len beyond the MTP rows");
    sync_all();   // the GPU must have finished writing every row / the GDP state
    std::vector<ByteRegion> r;
    r.push_back({reinterpret_cast<uint8_t*>(last_h_[size_t(slot)].data()), size_t(p_.dim) * 4});
    const TokenRange all{0, len};
    if (kv_)
        for (int l = 0; l < kv_->n_layers(); ++l) {
            const KVView v = kv_->view(l, slot, all);
            r.push_back({const_cast<uint8_t*>(v.k), size_t(len) * v.row_bytes});
            r.push_back({const_cast<uint8_t*>(v.v), size_t(len) * v.row_bytes});
        }
    if (idx_)
        for (int l = 0; l < idx_->n_layers(); ++l) {
            const IndexerView v = idx_->view(l, slot, all);
            r.push_back({const_cast<uint8_t*>(v.key), size_t(len) * v.key_row_bytes});
            r.push_back({reinterpret_cast<uint8_t*>(const_cast<float*>(v.scale)), size_t(len) * size_t(v.k_heads) * 4});
        }
    if (gdp_) {
        r.push_back({gdp_->base() + gdp_->offset(slot, 0), gdp_->slot_stride()});
        if (with_snap) r.push_back({gdp_->base() + gdp_->offset(slot + cfg_.n_slots, 0), gdp_->slot_stride()});
    }
    if (mtp_ && mtp_len > 0) {
        const TokenRange m{0, mtp_len};
        const KVView v = mtp_kv_->view(0, slot, m);
        r.push_back({const_cast<uint8_t*>(v.k), size_t(mtp_len) * v.row_bytes});
        r.push_back({const_cast<uint8_t*>(v.v), size_t(mtp_len) * v.row_bytes});
        const IndexerView iv = mtp_idx_->view(0, slot, m);
        r.push_back({const_cast<uint8_t*>(iv.key), size_t(mtp_len) * iv.key_row_bytes});
        r.push_back({reinterpret_cast<uint8_t*>(const_cast<float*>(iv.scale)), size_t(mtp_len) * size_t(iv.k_heads) * 4});
    }
    return r;
}

std::vector<ByteRegion> NemoModel::import_slot_state(int slot, int64_t len, int64_t mtp_len, bool with_snap) {
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: import_slot_state slot");
    if (len <= 0 || len > cfg_.capacity) throw std::out_of_range("model: import_slot_state length beyond capacity");
    if (mtp_len < 0 || mtp_len > len || (mtp_len > 0 && !mtp_)) throw std::out_of_range("model: import_slot_state mtp_len");
    reset(slot);   // syncs; cursors 0, GDP zero, last_h zero
    std::vector<ByteRegion> r;
    r.push_back({reinterpret_cast<uint8_t*>(last_h_[size_t(slot)].data()), size_t(p_.dim) * 4});
    if (kv_)
        for (int l = 0; l < kv_->n_layers(); ++l) {
            const KVSpan s = kv_->reserve(l, slot, len);
            r.push_back({s.k, size_t(len) * s.row_bytes});
            r.push_back({s.v, size_t(len) * s.row_bytes});
        }
    if (idx_)
        for (int l = 0; l < idx_->n_layers(); ++l) {
            const IndexerSpan s = idx_->reserve(l, slot, len);
            r.push_back({s.key, size_t(len) * s.key_row_bytes});
            r.push_back({reinterpret_cast<uint8_t*>(s.scale), size_t(len) * size_t(s.k_heads) * 4});
        }
    if (gdp_) {
        r.push_back({gdp_->base() + gdp_->offset(slot, 0), gdp_->slot_stride()});
        if (with_snap) r.push_back({gdp_->base() + gdp_->offset(slot + cfg_.n_slots, 0), gdp_->slot_stride()});
    }
    if (mtp_ && mtp_len > 0) {
        const KVSpan s = mtp_kv_->reserve(0, slot, mtp_len);
        r.push_back({s.k, size_t(mtp_len) * s.row_bytes});
        r.push_back({s.v, size_t(mtp_len) * s.row_bytes});
        const IndexerSpan is = mtp_idx_->reserve(0, slot, mtp_len);
        r.push_back({is.key, size_t(mtp_len) * is.key_row_bytes});
        r.push_back({reinterpret_cast<uint8_t*>(is.scale), size_t(mtp_len) * size_t(is.k_heads) * 4});
    }
    pos_[size_t(slot)] = len;
    return r;
}

// prefix checkpoints (perf-prefix-ckpt round)
// =====================================================================================
NemoModel::PrefixCkpt& NemoModel::ckpt_at(int slot, int i) {
    if (slot < 0 || slot >= cfg_.n_slots || i < 0 || i >= cfg_.prefix_checkpoints)
        throw std::out_of_range("model: prefix checkpoint slot/index out of range");
    return ckpt_[size_t(slot) * size_t(cfg_.prefix_checkpoints) + size_t(i)];
}
const NemoModel::PrefixCkpt& NemoModel::ckpt_at(int slot, int i) const {
    if (slot < 0 || slot >= cfg_.n_slots || i < 0 || i >= cfg_.prefix_checkpoints)
        throw std::out_of_range("model: prefix checkpoint slot/index out of range");
    return ckpt_[size_t(slot) * size_t(cfg_.prefix_checkpoints) + size_t(i)];
}

void NemoModel::ckpt_invalidate_above(int slot, int64_t len) {
    for (int i = 0; i < cfg_.prefix_checkpoints; ++i) {
        PrefixCkpt& c = ckpt_at(slot, i);
        if (c.valid && c.pos > len) {
            c.valid = false;
            ++ckpt_stats_.invalidated;
        }
    }
}

uint64_t NemoModel::prefix_checkpoint_bytes() const {
    return gdp_ ? uint64_t(cfg_.n_slots) * uint64_t(cfg_.prefix_checkpoints) * uint64_t(gdp_->slot_stride()) : 0;
}

int NemoModel::prefix_checkpoint_save(int slot, bool mtp_rows) {
    if (cfg_.prefix_checkpoints <= 0) throw std::logic_error("model: prefix checkpoints are off (EngineConfig::prefix_checkpoints = 0)");
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: bad slot");
    const int64_t P = pos_[size_t(slot)];
    if (P <= 0) throw std::invalid_argument("model: a prefix checkpoint needs at least one forwarded token");
    const int N = cfg_.prefix_checkpoints;
    // Same position, still valid: rows [0, P) were never truncated since, so the tokens and hence
    // the state are the ones saved -- refresh, no copy. An auto save (mtp_rows) also vouches for
    // the slot's current MTP rows: the record becomes an auto resume point (a plain refresh
    // leaves the record's MTP claim as it was; mtp_truncate keeps it honest).
    for (int i = 0; i < N; ++i) {
        PrefixCkpt& c = ckpt_at(slot, i);
        if (c.valid && c.pos == P) {
            if (mtp_rows) {
                c.mtp_len = mtp_len(slot);
                c.mtp_rows = true;
            }
            c.used = ++ckpt_seq_;
            ++ckpt_stats_.refreshes;
            return i;
        }
    }
    int pick = -1;
    for (int i = 0; i < N && pick < 0; ++i)
        if (!ckpt_at(slot, i).valid) pick = i;
    if (pick < 0) {   // full: evict the least recently used
        pick = 0;
        for (int i = 1; i < N; ++i)
            if (ckpt_at(slot, i).used < ckpt_at(slot, pick).used) pick = i;
        ++ckpt_stats_.evictions;
    }
    const auto t0 = std::chrono::steady_clock::now();
    PrefixCkpt& c = ckpt_at(slot, pick);
    c.valid = false;   // until the copy has landed
    if (gdp_) {
        Attrib at(cfg_.observer, -1, LayerKind::Gdp);   // the copy kernel's events: GDP state
        try {
            be_->copy(gdp_->base() + gdp_->offset(ckpt_gdp_slot(slot, pick), 0), gdp_->base() + gdp_->offset(slot, 0),
                      gdp_->slot_stride());
            sync_all();
        } catch (...) {
            abort_pending();
            throw;
        }
    }
    c.pos = P;
    c.mtp_len = mtp_len(slot);
    c.mtp_rows = mtp_rows;
    c.last_h = last_h_[size_t(slot)];
    c.used = ++ckpt_seq_;
    c.valid = true;
    ++ckpt_stats_.saves;
    ckpt_stats_.save_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    return pick;
}

bool NemoModel::prefix_checkpoint_resumable(int slot, int i) const {
    const PrefixCkpt& c = ckpt_at(slot, i);
    if (!c.valid) return false;
    // AutoSession::start(reuse P): MTP rows 0..P-2 must be the prefix's (no MTP head: nothing to resume)
    return !has_mtp() || (c.mtp_rows && c.mtp_len >= c.pos - 1);
}

int NemoModel::prefix_checkpoint_find(int slot, int64_t max_pos, bool resumable) const {
    int best = -1;
    for (int i = 0; i < cfg_.prefix_checkpoints; ++i) {
        const PrefixCkpt& c = ckpt_at(slot, i);
        if (!c.valid || c.pos > max_pos || (resumable && !prefix_checkpoint_resumable(slot, i))) continue;
        if (best < 0 || c.pos > ckpt_at(slot, best).pos) best = i;
    }
    return best;
}

int64_t NemoModel::prefix_checkpoint_pos(int slot, int i) const {
    const PrefixCkpt& c = ckpt_at(slot, i);
    return c.valid ? c.pos : -1;
}

int64_t NemoModel::prefix_checkpoint_mtp_len(int slot, int i) const {
    const PrefixCkpt& c = ckpt_at(slot, i);
    return c.valid ? c.mtp_len : -1;
}

void NemoModel::prefix_checkpoint_touch(int slot, int i) {
    PrefixCkpt& c = ckpt_at(slot, i);
    if (c.valid) c.used = ++ckpt_seq_;
}

std::vector<int64_t> NemoModel::prefix_checkpoint_positions(int slot) const {
    std::vector<int64_t> v;
    for (int i = 0; i < cfg_.prefix_checkpoints; ++i)
        if (ckpt_at(slot, i).valid) v.push_back(ckpt_at(slot, i).pos);
    std::sort(v.begin(), v.end());
    return v;
}

void NemoModel::prefix_checkpoint_restore(int slot, int i) {
    PrefixCkpt& c = ckpt_at(slot, i);
    if (!c.valid) throw std::logic_error("model: restore of an invalid prefix checkpoint");
    if (c.pos > pos_[size_t(slot)]) throw std::logic_error("model: prefix checkpoint beyond the slot position");
    const auto t0 = std::chrono::steady_clock::now();
    sync_all();
    truncate(slot, c.pos);   // drops the checkpoints above c.pos (their rows get rewritten), keeps c
    if (gdp_) {
        Attrib at(cfg_.observer, -1, LayerKind::Gdp);
        try {
            be_->copy(gdp_->base() + gdp_->offset(slot, 0), gdp_->base() + gdp_->offset(ckpt_gdp_slot(slot, i), 0),
                      gdp_->slot_stride());
            sync_all();
        } catch (...) {
            abort_pending();
            throw;
        }
    }
    last_h_[size_t(slot)] = c.last_h;
    if (mtp_) mtp_truncate(slot, std::min(mtp_len(slot), c.mtp_len));
    if (cap_.slot == slot) cap_.valid = false;   // a verify capture of this slot no longer matches
    c.used = ++ckpt_seq_;
    ++ckpt_stats_.restores;
    ckpt_stats_.restore_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

int NemoModel::split_min_piece() const {
    int mm = be_ ? std::max(be_->mma_dense_min(), be_->mma_experts_min()) : 0;
    if (be_ && be_->mma_dense_small() > 0 && be_->mma_dense_min() == 0) mm = std::max(mm, BackendOptions::kMmaSmallMaxN + 1);
    return mm > 1 ? mm : 1;
}

const std::vector<float>& NemoModel::prefill_split(const std::vector<int32_t>& tokens, int slot,
                                                   const std::vector<int64_t>& splits, const std::vector<int64_t>& saves,
                                                   const std::vector<const float*>& emb) {
    if (tokens.empty()) throw std::invalid_argument("model: empty prompt");
    if (!emb.empty() && emb.size() != tokens.size()) throw std::invalid_argument("model: one embedding override slot per token");
    if (slot < 0 || slot >= cfg_.n_slots) throw std::out_of_range("model: bad slot");
    const int64_t p0 = pos_[size_t(slot)], end = p0 + int64_t(tokens.size());
    // the plan is checked whole before the first forward
    const std::vector<TokenRange> fw = split_forward_ranges(p0, end, splits, saves);
    if (!saves.empty() && saves.front() == p0) prefix_checkpoint_save(slot);
    prefill_forwards(tokens.data(), fw, saves, slot, emb.empty() ? nullptr : emb.data());
    return logits_;
}

std::vector<TokenRange> NemoModel::split_forward_ranges(int64_t p0, int64_t end, const std::vector<int64_t>& splits,
                                                        const std::vector<int64_t>& saves) const {
    if (p0 < 0 || end <= p0) throw std::invalid_argument("model: empty prefill range");
    // segments [cut_k, cut_{k+1}), each chunked from its own start
    std::vector<int64_t> cuts{p0};
    for (int64_t s : splits) {
        if (s <= cuts.back() || s >= end) throw std::invalid_argument("model: prefill split outside (pos, pos+n) or unsorted");
        cuts.push_back(s);
    }
    cuts.push_back(end);
    std::vector<TokenRange> fw;
    for (size_t k = 0; k + 1 < cuts.size(); ++k)
        for (const TokenRange& r : chunk_ranges(cuts[k], cuts[k + 1] - cuts[k], cfg_.prefill_chunk)) fw.push_back(r);
    size_t f = 0;
    int64_t prev = -1;
    for (int64_t s : saves) {
        if (s <= prev || s < p0 || s > end) throw std::invalid_argument("model: prefix checkpoint save outside [pos, pos+n] or unsorted");
        if (s <= 0) throw std::invalid_argument("model: prefix checkpoint save at position 0");
        if (cfg_.prefix_checkpoints <= 0) throw std::logic_error("model: prefix checkpoints are off");
        while (f < fw.size() && fw[f].end < s) ++f;
        if (s != p0 && (f == fw.size() || fw[f].end != s))
            throw std::invalid_argument("model: prefix checkpoint save not on a forward boundary");
        prev = s;
    }
    return fw;
}

CkptPrefillPlan plan_checkpoint_prefill(int64_t r0, int64_t end, int chunk, int min_piece, std::vector<int64_t> hints,
                                        int64_t tail_min) {
    if (chunk <= 0 || r0 < 0 || end < r0) throw std::invalid_argument("plan_checkpoint_prefill: bad range");
    const int64_t C = chunk, mp = std::max(1, min_piece);
    CkptPrefillPlan plan;
    std::vector<int64_t> saves;
    std::sort(hints.begin(), hints.end());
    hints.erase(std::unique(hints.begin(), hints.end()), hints.end());
    int64_t prev = r0;   // start of the current segment
    for (int64_t h : hints) {
        if (h < r0 || h >= end || h <= 0) continue;
        if (h > prev) {
            const int64_t off = (h - prev) % C;   // length of the piece the split would leave
            if (off != 0 && off < mp) h -= off;   // too short for the chunk route: previous boundary
        }
        if (h > prev) {
            plan.splits.push_back(h);
            prev = h;
        }
        if (h > 0) saves.push_back(h);   // h == prev: a split already there, or r0 (before any forward)
    }
    // The last piece: the unsplit prefill's last chunk has rem tokens; with min piece mp, a token
    // keeps its kernel route only if the split plan's last piece is in the same class (>= mp, or
    // the same short remainder). Otherwise drop the last split and move the saves of the merged
    // segment down onto its chunk grid; repeat.
    if (mp > 1) {
        const int64_t rem = (end - r0) % C;
        auto last_ok = [&](int64_t start) {
            const int64_t r2 = (end - start) % C;
            return (rem == 0 || rem >= mp) ? (r2 == 0 || r2 >= mp) : r2 == rem;
        };
        while (!plan.splits.empty() && !last_ok(plan.splits.back())) {
            const int64_t s = plan.splits.back();
            plan.splits.pop_back();
            prev = plan.splits.empty() ? r0 : plan.splits.back();
            for (int64_t& v : saves)
                if (v >= s) v = prev + (v - prev) / C * C;
        }
    }
    if (tail_min > 0 && end - tail_min >= prev) {
        // last forward boundary of the last segment [prev, end) that is <= end - tail_min
        const int64_t q = prev + (end - tail_min - prev) / C * C;
        if (q > 0) saves.push_back(q);
    }
    saves.erase(std::remove_if(saves.begin(), saves.end(), [](int64_t v) { return v <= 0; }), saves.end());
    std::sort(saves.begin(), saves.end());
    saves.erase(std::unique(saves.begin(), saves.end()), saves.end());
    plan.saves = std::move(saves);
    return plan;
}

// =====================================================================================
// MTP head
// =====================================================================================
int64_t NemoModel::mtp_len(int slot) const { return mtp_kv_ ? mtp_kv_->length(0, slot) : 0; }

void NemoModel::mtp_truncate(int slot, int64_t len) {
    if (!mtp_kv_) return;   // no MTP head, or its caches were not allocated (EngineConfig::mtp_caches)
    mtp_kv_->truncate(slot, len);
    mtp_idx_->truncate(slot, len);
    // prefix checkpoints keep claiming only MTP rows that are still intact
    for (int i = 0; i < cfg_.prefix_checkpoints; ++i) {
        PrefixCkpt& c = ckpt_at(slot, i);
        c.mtp_len = std::min(c.mtp_len, std::max<int64_t>(0, len));
    }
}

void NemoModel::mtp_step(int slot, const float* h, int32_t token, float* logits, float* h_out, float* h_pre) {
    mtp_forward(slot, h, &token, 1, logits, h_out, h_pre);
}

void NemoModel::mtp_forward(int slot, const float* h, const int32_t* tokens, int n, float* logits, float* h_out,
                            float* h_pre) {
    if (!mtp_) throw std::logic_error("model: no MTP head");
    if (!mtp_kv_) throw std::logic_error("model: MTP caches not allocated (EngineConfig::mtp_caches = false)");
    if (n <= 0) throw std::invalid_argument("model: empty MTP forward");
    if (mtp_kv_->length(0, slot) + n > cfg_.capacity) throw std::length_error("model: MTP capacity exceeded");
    ProfScope ps(cfg_.profile ? &prof_ : nullptr, OpProfile::MtpHead, n, cfg_.observer, -1, -1, LayerKind::Mtp);
    SwDenseScope sw(*be_);
    try {
        const MtpW& M = *mtp_;
        const int D = p_.dim;
        const size_t N = size_t(n), ND = N * size_t(D);
        const float eps = p_.norm_eps;
        sync_all();                     // the workspace is rewritten below
        act_->reset();
        cap_.valid = false;
        PageArena& A = *act_;
        // [embed(token_t) ; h_t] per row -> mtp_linear (mtp.py:107-117, 288)
        float* cat = A.make<float>(N * size_t(2 * D));
        const bool swap = mtp_debug_ & kMtpDbgSwapConcat;
        for (int t = 0; t < n; ++t) {
            float* row = cat + size_t(t) * size_t(2 * D);
            embed(tokens[t], row + (swap ? D : 0));
            float* hdst = row + (swap ? 0 : D);
            std::copy(h + size_t(t) * size_t(D), h + size_t(t + 1) * size_t(D), hdst);
            if (mtp_debug_ & kMtpDbgHiddenPreNorm)
                for (int i = 0; i < D; ++i) hdst[i] = final_norm_[size_t(i)] != 0.f ? hdst[i] / final_norm_[size_t(i)] : 0.f;
        }
        float *x = A.make<float>(ND), *a = A.make<float>(ND), *att = A.make<float>(ND);
        float *f = A.make<float>(ND), *uu = A.make<float>(ND), *hn = A.make<float>(ND);
        if (!M.norm_e.empty() && !(mtp_debug_ & kMtpDbgNoInputNorms))   // megatron: norm_e(e), norm_h(h) (mtp.py:283-286)
            for (int t = 0; t < n; ++t) {
                float* row = cat + size_t(t) * size_t(2 * D);
                float *ce = row + (swap ? D : 0), *ch = row + (swap ? 0 : D);
                be_->rmsnorm(1, D, ce, M.norm_e.data(), eps, ce);
                be_->rmsnorm(1, D, ch, M.norm_h.data(), eps, ch);
            }
        mm(*be_, M.linear, cat, n, x);
        // Shortcut MoE: the router + routed down-projection read shortcut_norm(block INPUT),
        // i.e. the residual BEFORE the attention update -- fork mtp.py:172-185
        // (`shortcut_in = residual` is taken before post_attention_layernorm adds attn_out),
        // the same pre-mixer read as the trunk's shortcut (model.py:436-443). Issued before
        // the mixer, like the trunk, so the host routes while the GPU runs attention.
        std::unique_ptr<MoeBufs> mb;
        uint64_t route = 0;
        const bool shortcut = M.is_moe && !M.sc_norm.empty();
        if (M.is_moe) mb = std::make_unique<MoeBufs>(A, p_, n, n);
        if (shortcut && !(mtp_debug_ & kMtpDbgShortcutPostAttn)) {
            float* rin = A.make<float>(ND);
            be_->rmsnorm(n, D, x, M.sc_norm.data(), eps, rin);
            route = moe_issue(M.moe, nullptr, nullptr, n, rin, *mb);
        }
        be_->rmsnorm(n, D, x, M.attn_norm.data(), eps, a);
        DsaBufs db(A, p_.mtp_dsa, n, D);
        dsa_mixer(*be_, db, M.dsa, p_.mtp_dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *mtp_kv_, 0, mtp_idx_.get(), 0, slot,
                  mtp_kv_->length(0, slot), n, a, D, att);
        be_->add(ND, x, att, x);                        // single-stream residual (mtp.py:180)
        be_->rmsnorm(n, D, x, M.ffn_norm.data(), eps, f);
        if (M.is_moe) {
            if (!shortcut) {
                route = moe_issue(M.moe, nullptr, nullptr, n, f, *mb);   // no shortcut: routed_in = normed_ffn
            } else if (mtp_debug_ & kMtpDbgShortcutPostAttn) {   // pre-fix A/B only (see header)
                float* rin = A.make<float>(ND);
                be_->rmsnorm(n, D, x, M.sc_norm.data(), eps, rin);
                route = moe_issue(M.moe, nullptr, nullptr, n, rin, *mb);
            }
            dense_ffn(M.moe.sh_w1, M.moe.sh_w2, f, n, mb->sh_h, mb->shared);
            be_->submit();
            moe_finish(M.moe, nullptr, nullptr, n, route, *mb, uu);
        } else {
            float* hh = A.make<float>(N * size_t(M.ffn_w1.rows()));
            dense_ffn(M.ffn_w1, M.ffn_w2, f, n, hh, uu);
        }
        be_->add(ND, uu, x, uu);
        be_->rmsnorm(n, D, uu, M.norm.data(), eps, hn);   // mtp.py:293-297
        if (logits) logits_of(hn + (N - 1) * size_t(D), logits);   // last row only; host output: the op flushes
        sync_all();
        if (h_out) std::copy(hn, hn + ND, h_out);
        if (h_pre) std::copy(uu, uu + ND, h_pre);
    } catch (...) {
        abort_pending();
        throw;
    }
}

// Cache-only MTP rows. A row's persistent effect is its K/V (+ indexer key) row, which
// depends only on [norm_e(embed(tok)) ; norm_h(h)] -> mtp_linear -> attn_norm -> wq/wk/wv/
// indexer projections. The FFN/MoE, mtp_norm and the [V x dim] readout that mtp_step also
// runs only feed its logits/h_out, which the catch-up callers discarded. Every op here is
// per row (matmul = per-row matvec on CPU and Metal), so the n rows are bitwise the rows n
// mtp_step calls would append. Default: the sparse attention over them still runs
// (dsa_mixer), its output dropped. EngineConfig::mtp_append_kv_only (perf-prefetch-mtp
// round) runs only the cache-row ops (dsa_kv_rows: no wq / indexer query / top-k / sparse
// MQA / wo) and normalizes each input half with one strided op instead of one op per row --
// the same rows, bitwise (tests/mtp_append_check.hpp, CPU and Metal).
void NemoModel::mtp_append(int slot, const float* h, const int32_t* tokens, int n) {
    if (!mtp_) throw std::logic_error("model: no MTP head");
    if (!mtp_kv_) throw std::logic_error("model: MTP caches not allocated (EngineConfig::mtp_caches = false)");
    if (n <= 0) return;
    const int64_t p0 = mtp_kv_->length(0, slot);
    if (p0 + n > cfg_.capacity) throw std::length_error("model: MTP slot capacity exceeded");
    ProfScope ps(cfg_.profile ? &prof_ : nullptr, OpProfile::MtpHead, n, cfg_.observer, -1, -1, LayerKind::Mtp);
    try {
        const MtpW& M = *mtp_;
        const int D = p_.dim;
        const size_t N = size_t(n), D2 = size_t(2 * D);
        const float eps = p_.norm_eps;
        sync_all();                     // the workspace is rewritten below
        act_->reset();
        PageArena& A = *act_;
        float* cat = A.make<float>(N * D2);
        for (size_t t = 0; t < N; ++t) {
            embed(tokens[t], cat + t * D2);             // [embed(next token) ; h]  (mtp.py:115)
            std::copy(h + t * size_t(D), h + (t + 1) * size_t(D), cat + t * D2 + D);
        }
        const bool kv_only = cfg_.mtp_append_kv_only;
        if (!M.norm_e.empty()) {
            if (kv_only) {                              // the halves are strided: one op per half
                be_->rmsnorm_strided(n, D, D2, cat, M.norm_e.data(), eps, cat);
                be_->rmsnorm_strided(n, D, D2, cat + D, M.norm_h.data(), eps, cat + D);
            } else {
                for (size_t t = 0; t < N; ++t) {        // the halves are strided: one row per call
                    be_->rmsnorm(1, D, cat + t * D2, M.norm_e.data(), eps, cat + t * D2);
                    be_->rmsnorm(1, D, cat + t * D2 + D, M.norm_h.data(), eps, cat + t * D2 + D);
                }
            }
        }
        float *x = A.make<float>(N * D), *a = A.make<float>(N * D);
        mm(*be_, M.linear, cat, n, x);
        be_->rmsnorm(n, D, x, M.attn_norm.data(), eps, a);
        if (kv_only) {
            dsa_kv_rows(*be_, A, M.dsa, p_.mtp_dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *mtp_kv_, 0, mtp_idx_.get(), 0,
                        slot, n, a);
        } else {
            float* att = A.make<float>(N * D);
            DsaBufs db(A, p_.mtp_dsa, n, D);
            dsa_mixer(*be_, db, M.dsa, p_.mtp_dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *mtp_kv_, 0, mtp_idx_.get(), 0, slot,
                      p0, n, a, D, att);
        }
        sync_all();                     // cache rows written before the caller reads/truncates
    } catch (...) {
        abort_pending();
        throw;
    }
}

// =====================================================================================
// MtpSession
// =====================================================================================
// =====================================================================================
// SpecTarget / LookupSession (spec-decode round)
// =====================================================================================
void SpecTarget::verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) {
    const int V = m_.vocab();
    L_ = int64_t(seq.size());
    if (m_.pos(slot_) != L_ - 1) throw std::logic_error("SpecTarget: cache invariant broken (pos != L-1)");
    in_.assign(size_t(d.n) + 1, 0);
    in_[0] = seq.back();
    for (int i = 0; i < d.n; ++i) in_[size_t(i) + 1] = d.tokens[i];
    if (d.n == 0) {
        // No draft: a plain decode step (same forward as decode_step), nothing to roll back.
        m_.forward(in_.data(), 1, slot_, nullptr, &hidden_);
        lg_.assign(m_.last_logits().begin(), m_.last_logits().end());
    } else {
        m_.snapshot_gdp(slot_);
        m_.forward_verify(in_.data(), int(in_.size()), slot_, &lg_, &hidden_);
    }
    if (p_.size() < in_.size()) p_.resize(in_.size());
    if (scratch_rows_.size() < in_.size()) scratch_rows_.resize(in_.size());
    for (size_t i = 0; i < in_.size(); ++i) {
        p_[i].resize(size_t(V));
        p_out[i] = p_[i].data();
        ids_ptr_[i] = &ids_[i];
    }
    if (in_.size() >= 2) {
        // Rows are independent processed distributions; row 0 on this thread, rows 1..n on the
        // persistent RowPool helpers (no per-verify thread spawn). Bitwise identical per row:
        // sampler_probs is deterministic and each row owns its output + scratch.
        if (!pool_) pool_ = std::make_unique<RowPool>();
        pool_->run(int(in_.size()), [this, V](int i) {
            sampler_probs_ids(lg_.data() + size_t(i) * size_t(V), V, sp_, p_[size_t(i)].data(), &scratch_rows_[size_t(i)], &ids_[i]);
        });
    } else {
        sampler_probs_ids(lg_.data(), V, sp_, p_[0].data(), &scratch_, &ids_[0]);
    }
    n_drafted_ = d.n;
}

void SpecTarget::commit(const VerifyResult& r) {
    const int k = r.n_accepted;
    if (k < n_drafted_) {
        // GDP cannot be truncated: restore the pre-verify snapshot and re-advance the GDP
        // recurrences over the k+1 valid inputs seq[L-1], d_1..d_k from the projections the
        // verify forward captured (kvsam rollback contract; no model re-forward).
        m_.rollback_verify(slot_, k + 1);
        ++rollbacks_;
    } else {
        m_.truncate(slot_, L_ + k);                       // rows L-1 .. L-1+k are valid (no-op: all accepted)
    }
}

LookupSession::LookupSession(NemoModel& m, int slot, SamplerParams sp, int max_ngram, int min_ngram)
    : m_(m), slot_(slot), max_ngram_(max_ngram), min_ngram_(min_ngram), t_(m, slot, sp) {
    if (min_ngram < 1 || max_ngram < min_ngram) throw std::invalid_argument("LookupSession: bad n-gram range");
    for (int32_t& h : q_hot_) h = -1;
}

std::vector<int32_t> LookupSession::start(const std::vector<int32_t>& prompt, Sampler& first) {
    if (prompt.empty()) throw std::invalid_argument("LookupSession: empty prompt");
    m_.reset(slot_);
    const std::vector<float>& lg = m_.prefill(prompt, slot_);
    std::vector<int32_t> seq = prompt;
    seq.push_back(first.sample(lg.data(), m_.vocab()));
    return seq;
}

void LookupSession::propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) {
    const int V = m_.vocab();
    out.n = lookup_draft(seq, std::min(max_n, kMaxDraft), max_ngram_, min_ngram_, out.tokens);
    if (q_.size() < size_t(out.n)) q_.resize(size_t(out.n));
    for (int i = 0; i < out.n; ++i) {
        std::vector<float>& q = q_[size_t(i)];
        if (q.size() != size_t(V)) {
            q.assign(size_t(V), 0.f);
            q_hot_[i] = -1;
        }
        if (q_hot_[i] >= 0) q[size_t(q_hot_[i])] = 0.f;
        q[size_t(out.tokens[i])] = 1.f;
        q_hot_[i] = out.tokens[i];
        out.q[i] = q.data();
    }
}

AutoSession::AutoSession(NemoModel& m, int slot, SamplerParams sp, uint64_t draft_seed, uint64_t verify_seed,
                         int max_lookup_depth, int max_ngram, int min_ngram, int cooldown_steps,
                         float mtp_d2_thresh, float mtp_d2_q2_thresh, float mtp_d2_min_acc, const SpecGateConfig& gate)
    : m_(m), slot_(slot), sp_(sp), max_lookup_depth_(max_lookup_depth), max_ngram_(max_ngram),
      min_ngram_(min_ngram), cooldown_steps_(cooldown_steps), mtp_d2_thresh_(mtp_d2_thresh),
      mtp_d2_q2_thresh_(mtp_d2_q2_thresh), mtp_d2_min_acc_(mtp_d2_min_acc), t_(m, slot, sp), verify_rng_(verify_seed),
      draft_rng_(draft_seed), gate_(gate, m.has_mtp(), cooldown_steps / 2) {
    if (min_ngram < 1 || max_ngram < min_ngram) throw std::invalid_argument("AutoSession: bad n-gram range");
    if (max_lookup_depth < 1 || max_lookup_depth > kMaxDraft) throw std::invalid_argument("AutoSession: bad lookup depth");
    if (cooldown_steps < 0) throw std::invalid_argument("AutoSession: bad cooldown");
    if (mtp_d2_thresh < 0.f || mtp_d2_q2_thresh < 0.f || mtp_d2_min_acc < 0.f)
        throw std::invalid_argument("AutoSession: bad d2 threshold");
    if (!gate.valid()) throw std::invalid_argument("AutoSession: bad MTP gate config");
    lookup_depth_ = 1;
    ast_.lookup_depth = lookup_depth_;
    sync_gate_stats();
}

double AutoSession::now_us() const {
    if (now_us_) return now_us_();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void AutoSession::sync_gate_stats() {
    ast_.mtp_calibrated = gate_.config().calibrate;
    ast_.mtp_cost_d1 = gate_.cost(1);
    ast_.mtp_cost_d2 = gate_.cost(2);
    ast_.mtp_gain_close = gate_.close();
    ast_.mtp_gain_ema = gate_.gain_ema();
    ast_.plain_step_us = gate_.baseline() ? gate_.plain_us() : 0.0;
    ast_.calib_plain_samples = gate_.plain_samples();
    ast_.calib_d1_samples = gate_.drafted_samples(1);
    ast_.calib_d2_samples = gate_.drafted_samples(2);
    ast_.mtp_probes = gate_.probes();
    ast_.mtp_cooldowns = gate_.cooldowns();
}

std::vector<int32_t> AutoSession::start(const std::vector<int32_t>& prompt, Sampler& first, size_t reuse,
                                         const float* logits, const CkptPrefillPlan* ckpt) {
    if (prompt.empty()) throw std::invalid_argument("AutoSession: empty prompt");
    const int64_t R = int64_t(reuse);
    if (reuse > prompt.size()) throw std::invalid_argument("AutoSession: reuse beyond the prompt");
    if (reuse == prompt.size() && !logits) throw std::invalid_argument("AutoSession: regenerate needs the prompt's logits");
    // The prefill's forwards: the plain chunk grid from R, or the checkpoint plan's (checked here,
    // before the slot is touched).
    const int64_t n = int64_t(prompt.size());
    std::vector<TokenRange> fw;
    if (ckpt && R == n && (!ckpt->splits.empty() || !ckpt->saves.empty()))
        throw std::invalid_argument("AutoSession: a checkpoint plan needs tokens to forward");
    if (R < n)
        fw = ckpt ? m_.split_forward_ranges(R, n, ckpt->splits, ckpt->saves) : chunk_ranges(R, n - R, m_.config().prefill_chunk);
    const std::vector<int64_t> no_saves;
    const std::vector<int64_t>& saves = ckpt ? ckpt->saves : no_saves;
    if (reuse == 0) {
        m_.reset(slot_);
    } else {
        // Resume contract (header): the slot holds prompt[0, R) with its MTP rows 0..R-2.
        if (m_.pos(slot_) != R) throw std::logic_error("AutoSession: resume position != slot position");
        if (m_.has_mtp()) {
            if (m_.mtp_len(slot_) < R - 1) throw std::logic_error("AutoSession: resume without the prefix's MTP rows");
            m_.mtp_truncate(slot_, R - 1);
        }
    }
    const int V = m_.vocab();
    // Repetitive prompts (repeated blocks/lines) are where prompt lookup pays immediately:
    // start at the full lookup depth instead of probing at depth 1. Score = fraction of
    // prompt tokens covered by a repeated 6-gram (prose 0, code ~0.06, repeated blocks ~0.55).
    {
        const int np = int(prompt.size()), g = 6;
        double frac = 0.0;
        if (np >= 2 * g) {
            std::unordered_set<uint64_t> seen;
            std::vector<uint8_t> cov(size_t(np), 0);
            for (int i = 0; i + g <= np; ++i) {
                uint64_t hv = 1469598103934665603ull;
                for (int j = 0; j < g; ++j) {
                    hv ^= uint64_t(uint32_t(prompt[size_t(i + j)])) + 0x9e3779b97f4a7c15ull;
                    hv *= 1099511628211ull;
                }
                if (!seen.insert(hv).second)
                    for (int j = 0; j < g; ++j) cov[size_t(i + j)] = 1;
            }
            int c = 0;
            for (uint8_t x : cov) c += x;
            frac = double(c) / double(np);
        }
        ast_.prompt_repeat_frac = frac;
        if (frac >= 0.25) {
            prompt_repetitive_ = true;
            lookup_depth_ = max_lookup_depth_;
        } else if (frac < 0.02 && m_.has_mtp()) {
            // Structurally flat prompt (natural prose): the MTP probe waits one MTP window. Raw
            // prose continuations open with an unpredictable stretch; measured on the 512-token
            // prose bench prompt at 64 tokens: starting MTP at once 0.93x/0.95x plain (temp 1/0),
            // deferring 0.99x/1.05x. Half a window (not b002680's full one) keeps the later
            // predictable stretches of short replies.
            // Prose MTP sits near break-even (d1 acceptance ~0.45-0.55 -> gain ~0.92-0.98), above
            // the generic close threshold: close near break-even instead (sampled raw prose
            // 0.97x -> 1.00x plain; predictable stretches, gain > 1.1, still stay open).
            gate_.set_flat_prompt();
            ast_.mtp_deferred_start = true;
        }
        sync_gate_stats();
        ast_.start_lookup_depth = lookup_depth_;
        ast_.lookup_depth = lookup_depth_;
    }
    std::vector<int32_t> seq = prompt;
    if (R == n) {   // regenerate: the slot already holds the whole prompt
        seq.push_back(first.sample(logits, V));
        return seq;
    }
    if (!m_.has_mtp()) {
        const std::vector<int32_t> rest(prompt.begin() + std::ptrdiff_t(R), prompt.end());
        const std::vector<float>& lg = ckpt ? m_.prefill_split(rest, slot_, ckpt->splits, ckpt->saves) : m_.prefill(rest, slot_);
        seq.push_back(first.sample(lg.data(), V));
        return seq;
    }
    // Chunked prefill of prompt[R..]; each chunk's MTP rows go in right behind it: row p - 1
    // pairs (h_{p-1}, x_p), p = R .. n-1 (cache-only mtp_append). A resumed first chunk also
    // carries row R-1 = (h_{R-1}, x_R): h_{R-1} is the slot's last hidden, x_R the first new
    // token -- one append call, so the row lands in the same-sized batch as a fresh start's.
    const size_t D = size_t(m_.params().dim);
    std::vector<float> hid, hb;
    std::vector<float> h0 = R > 0 ? m_.last_hidden(slot_) : std::vector<float>();
    auto append_chunk = [&](const TokenRange& r, const float* h) {   // h: the hidden rows of [r.begin, r.end)
        const int64_t rows = std::min(r.end, n - 1) - r.begin;   // h_{begin..}, x_{begin+1..}
        if (!h0.empty()) {
            hb.assign(h0.begin(), h0.end());
            hb.insert(hb.end(), h, h + size_t(std::max<int64_t>(rows, 0)) * D);
            m_.mtp_append(slot_, hb.data(), prompt.data() + r.begin, int(rows + 1));
            h0.clear();
        } else if (rows > 0) {
            m_.mtp_append(slot_, h, prompt.data() + r.begin + 1, int(rows));
        }
    };
    auto append_rows = [&](const PrefillStep& st) {   // chunk by chunk, also behind a block
        const int64_t b0 = fw[st.first].begin;
        for (size_t i = st.first; i < st.first + st.count; ++i) append_chunk(fw[i], hid.data() + size_t(fw[i].begin - b0) * D);
    };
    // Prefix checkpoints (ckpt plan): a save at R comes before the first forward (MTP rows R-1,
    // truncated above); every other one right after the forward ending there AND its MTP rows,
    // so the record covers rows 0..P-1 (>= P-1: resumable). An interrupted forward saves nothing.
    size_t si = 0;
    if (si < saves.size() && saves[si] == R) {
        m_.prefix_checkpoint_save(slot_, true);
        ++si;
    }
    for (const PrefillStep& st : m_.prefill_steps(fw, saves)) {   // [R, n)
        const TokenRange r{fw[st.first].begin, fw[st.first + st.count - 1].end};
        try {
            m_.forward_step(prompt.data() + r.begin, fw, st, slot_, &hid);
        } catch (...) {
            // The tracer's stop hook (serve cancel / SIGTERM) throws at forward_end, AFTER the
            // forward completed (pos advanced, hid holds the chunk): append this chunk's MTP
            // rows so the forwarded prefix stays resumable (MTP rows >= pos - 1), then rethrow.
            // Any other failure leaves pos behind; nothing to add (the caller resets).
            if (m_.pos(slot_) == r.end && hid.size() == size_t(r.n()) * D) {
                try {
                    append_rows(st);
                } catch (...) {
                }
            }
            throw;
        }
        append_rows(st);
        if (si < saves.size() && saves[si] == r.end) {
            m_.prefix_checkpoint_save(slot_, true);
            ++si;
        }
    }
    seq.push_back(first.sample(m_.last_logits().data(), V));
    return seq;
}

void AutoSession::take_pending(std::vector<float>& h, std::vector<int32_t>& tokens) {
    h.insert(h.end(), pend_h_.begin(), pend_h_.end());
    tokens.insert(tokens.end(), pend_tok_.begin(), pend_tok_.end());
    pend_h_.clear();
    pend_tok_.clear();
    pend_rows_ = 0;
}

void AutoSession::disable_lookup() {
    lookup_active_ = false;
    lookup_cd_until_ = step_count_ + cooldown_steps_;
    ++ast_.lookup_cooldowns;
}

void AutoSession::flush_mtp_pending() {
    if (pend_rows_ <= 0) return;
    m_.mtp_append(slot_, pend_h_.data(), pend_tok_.data(), pend_rows_);
    pend_h_.clear();
    pend_tok_.clear();
    pend_rows_ = 0;
}

void AutoSession::queue_mtp_rows(const float* h, const int32_t* toks, int n) {
    if (n <= 0 || !m_.has_mtp()) return;
    const size_t D = size_t(m_.params().dim);
    pend_h_.insert(pend_h_.end(), h, h + size_t(n) * D);
    pend_tok_.insert(pend_tok_.end(), toks, toks + n);
    pend_rows_ += n;
    if (pend_rows_ >= 512) flush_mtp_pending();
}

void AutoSession::update_lookup_gate(const VerifyResult& r, int back_match) {
    ++ast_.lookup_drafted_steps;
    ast_.lookup_drafted += uint64_t(r.n_drafted);
    ast_.lookup_accepted += uint64_t(r.n_accepted);
    const double ar = r.n_drafted ? double(r.n_accepted) / double(r.n_drafted) : 0.0;
    lookup_acc_ema_ = 0.8 * lookup_acc_ema_ + 0.2 * ar;
    ++lookup_obs_;
    const bool full = r.n_accepted == r.n_drafted;
    if (full && (back_match >= 7 || (lookup_obs_ >= 5 && lookup_acc_ema_ >= 0.72))) {
        lookup_depth_ = max_lookup_depth_;
    } else if (full && lookup_obs_ >= 2 && lookup_acc_ema_ >= 0.85) {
        lookup_depth_ = std::min(max_lookup_depth_, lookup_depth_ * 2);
    } else if (r.n_accepted == 0 && lookup_acc_ema_ < 0.65 && lookup_depth_ > 1) {
        lookup_depth_ = std::max(1, lookup_depth_ / 2);
    }
    ast_.lookup_depth = lookup_depth_;
    if (lookup_obs_ >= 3 && lookup_acc_ema_ < 0.55) disable_lookup();
}

void AutoSession::update_mtp_gate(const VerifyResult& r, double step_us) {
    ++ast_.mtp_drafted_steps;
    ast_.mtp_drafted += uint64_t(r.n_drafted);
    ast_.mtp_accepted += uint64_t(r.n_accepted);
    // Cost-normalized gain: tokens emitted / step cost in plain-step units. > 1 beats plain
    // decode. Its EMA closes the gate whatever the draft confidence: under sampling the MTP
    // head is often confident (high q_top) on prose it predicts poorly (REPORT-spec-chat.md).
    // The cost is static (1.58 / 2.1) unless live calibration is on (spec_gate.hpp).
    gate_.on_mtp_us(r.n_drafted, step_us);
    gate_.update(step_count_, r.n_drafted, r.n_accepted, r.n_tokens);
    sync_gate_stats();
}

int AutoSession::plain_step(std::vector<int32_t>& seq, Sampler& plain_sampler) {
    const int V = m_.vocab();
    const int64_t L = int64_t(seq.size());
    if (m_.pos(slot_) != L - 1) throw std::logic_error("AutoSession: cache invariant broken (plain)");
    if (m_.has_mtp() && m_.mtp_len(slot_) + pend_rows_ != L - 2)
        throw std::logic_error("AutoSession: MTP rows != L-2 (plain)");
    const bool mtp = m_.has_mtp();
    const std::vector<float> pre_h = mtp ? m_.last_hidden(slot_) : std::vector<float>();
    const int32_t tok_in = seq.back();
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<float>& lg = m_.decode_step(slot_, tok_in);
    phase_us_[1] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const int32_t tok = plain_sampler.sample(lg.data(), V);
    seq.push_back(tok);
    if (mtp) queue_mtp_rows(pre_h.data(), &tok_in, 1);
    VerifyResult r;
    r.n_drafted = 0;
    r.n_accepted = 0;
    r.n_tokens = 1;
    r.tokens[0] = tok;
    stats_.add(r);
    ++ast_.plain_steps;
    return 1;
}

int AutoSession::step(std::vector<int32_t>& seq, Sampler& plain_sampler) {
    if (seq.empty()) throw std::invalid_argument("AutoSession: empty sequence (need a last token)");
    const int V = m_.vocab();
    const int64_t L = int64_t(seq.size());
    ++step_count_;
    ++ast_.steps;
    if (!lookup_active_ && step_count_ >= lookup_cd_until_) {
        lookup_active_ = true;
        lookup_depth_ = 1;
        lookup_acc_ema_ = 0.6;
        lookup_obs_ = 0;
        ast_.lookup_depth = lookup_depth_;
        ++ast_.lookup_probes;
    }
    if (gate_.begin_step(step_count_)) sync_gate_stats();
    const double step_t0 = now_us();
    if (m_.pos(slot_) != L - 1) throw std::logic_error("AutoSession: cache invariant broken (pos != L-1)");
    if (m_.has_mtp() && m_.mtp_len(slot_) + pend_rows_ != L - 2)
        throw std::logic_error("AutoSession: MTP rows != L-2");

    DraftProposal d;
    bool did_lookup = false, did_mtp = false;
    float q_top = 0.f;
    int back = 0;
    last_ = StepInfo{};
    if (lookup_active_) {
        int32_t toks[kMaxDraft] = {};
        int matched_g = 0, match_end = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const int n = lookup_draft(seq, std::min(lookup_depth_, max_lookup_depth_), max_ngram_, min_ngram_, toks,
                                   &matched_g, &match_end);
        phase_us_[0] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        // Skip weak lookup drafts before paying for verify: a prompt already scored repetitive
        // takes any match; otherwise require a long repeated suffix (back >= 7 tokens, i.e. a
        // genuinely repeated line/block, not an accidental 2-gram) or a lookup drafter that has
        // already proven itself. Plain prose has many accidental 2-grams; verifying them costs a
        // 2-token forward for almost no acceptance, and on code they mostly misfire.
        back = 0;
        if (n > 0) {
            int k = 0;
            const int Ls = int(seq.size());
            while (match_end - 1 - k >= 0 && Ls - 1 - k >= 0 &&
                   seq[size_t(match_end - 1 - k)] == seq[size_t(Ls - 1 - k)])
                ++k;
            back = k;
        }
        const bool strong =
            n > 0 && (prompt_repetitive_ || back >= 12 || (lookup_obs_ >= 2 && lookup_acc_ema_ >= 0.72));
        if (n > 0 && !strong) ++ast_.lookup_weak_skips;
        if (strong) {
            did_lookup = true;
            d.n = n;
            if (q_.size() < size_t(n)) {
                q_.resize(size_t(n));
                q_hot_.resize(size_t(n), -1);
            }
            for (int i = 0; i < n; ++i) {
                std::vector<float>& q = q_[size_t(i)];
                if (q.size() != size_t(V)) {
                    q.assign(size_t(V), 0.f);
                    q_hot_[size_t(i)] = -1;
                }
                if (q_hot_[size_t(i)] >= 0) q[size_t(q_hot_[size_t(i)])] = 0.f;
                q[size_t(toks[i])] = 1.f;
                q_hot_[size_t(i)] = toks[i];
                d.tokens[i] = toks[i];
                d.q[i] = q.data();
            }
        }
    }
    // Live cost calibration (off by default): while MTP stays open, take one plain reference
    // step now and then so the plain-step baseline tracks the context (spec_gate.hpp).
    const bool plain_ref = !did_lookup && gate_.active() && m_.has_mtp() && gate_.want_plain_reference(step_count_);
    double flush_us = 0.0;
    bool mtp_tried = false;
    if (!did_lookup && gate_.active() && m_.has_mtp() && !plain_ref) {
        mtp_tried = true;
        const int D = m_.params().dim;
        // Deferred MTP rows of earlier plain / lookup steps: their cost belongs to those steps,
        // not to this draft (excluded from the calibration sample).
        const double tf0 = now_us();
        flush_mtp_pending();
        flush_us = now_us() - tf0;
        if (m_.mtp_len(slot_) != L - 2) throw std::logic_error("AutoSession: MTP rows != L-2 (propose)");
        const auto t0 = std::chrono::steady_clock::now();
        q_mtp_.resize(size_t(V));
        mtp_lg_.resize(size_t(V));
        mtp_hn_.resize(size_t(D));
        mtp_hp_.resize(size_t(D));
        m_.mtp_step(slot_, m_.last_hidden(slot_).data(), seq.back(), mtp_lg_.data(), mtp_hn_.data(), mtp_hp_.data());
        sampler_probs_ids(mtp_lg_.data(), V, sp_, q_mtp_.data(), &mtp_scratch_, &q_mtp_ids_, &q_top);
        phase_us_[0] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        last_.q1 = q_top;
        if (gate_.obs() == 0 && q_top < 0.30f) {
            // Unproven MTP probe whose draft distribution is nearly flat: do not pay for the
            // verify forward. Undo the speculative MTP row and take a plain step; cooldown.
            m_.mtp_truncate(slot_, L - 2);
            ++ast_.mtp_lowconf_skips;
            gate_.disable(step_count_);
            sync_gate_stats();
        } else {
            const int32_t tok = sample_from_probs_ids(q_mtp_.data(), q_mtp_ids_, draft_rng_.uniform());
            d.n = 1;
            d.tokens[0] = tok;
            d.q[0] = q_mtp_.data();
            did_mtp = true;
            // Adaptive MTP depth 2: only draft a second token when the first draft
            // distribution is sharp (q_top >= threshold) and the chained second draft is sharp
            // too (q2_top >= threshold2). On code the sharp steps accept the 2nd draft at
            // 0.75-0.82, so the extra draft+verify pays for itself; flat steps stay depth 1.
            // ... and only while the first draft has been accepted recently (acceptance EMA >=
            // mtp_d2_min_acc_, 0.7): the 2nd draft pays only when d1 lands (P(d1) * P(d2|d1) must
            // cover the ~0.5 plain-step extra cost), so a fresh or failing probe stays depth 1.
            // (0.6 measured: greedy code +2.5%, but sampled code at temp 1.0 -4% -- marginal d2
            // misses drag the gain EMA under the close threshold.)
            if (mtp_d2_thresh_ > 0.f && q_top >= mtp_d2_thresh_ && gate_.acc_ema() >= mtp_d2_min_acc_ &&
                m_.params().mtp_depth >= 2) {
                const auto t2 = std::chrono::steady_clock::now();
                q_mtp2_.resize(size_t(V));
                mtp_lg2_.resize(size_t(V));
                mtp_hn2_.resize(size_t(D));
                mtp_hp2_.resize(size_t(D));
                m_.mtp_step(slot_, mtp_hn_.data(), tok, mtp_lg2_.data(), mtp_hn2_.data(), mtp_hp2_.data());
                float q2_top = 0.f;
                sampler_probs_ids(mtp_lg2_.data(), V, sp_, q_mtp2_.data(), &mtp_scratch_, &q_mtp2_ids_, &q2_top);
                last_.q2 = q2_top;
                phase_us_[0] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t2).count();
                if (q2_top >= mtp_d2_q2_thresh_) {
                    const int32_t tok2 = sample_from_probs_ids(q_mtp2_.data(), q_mtp2_ids_, draft_rng_.uniform());
                    d.n = 2;
                    d.tokens[1] = tok2;
                    d.q[1] = q_mtp2_.data();
                    ++ast_.mtp2_steps;
                } else {
                    m_.mtp_truncate(slot_, L - 1);   // drop the speculative second MTP row
                }
            }
        }
    }
    if (!did_lookup && !did_mtp) {
        const int nt = plain_step(seq, plain_sampler);
        if (plain_ref) ++ast_.calib_plain_refs;
        // A pure plain step (no MTP draft attempted -- a low-confidence skip paid an mtp_step)
        // is the calibration's plain-step reference.
        if (!mtp_tried) {
            gate_.on_plain_us(step_count_, now_us() - step_t0);
            if (gate_.config().calibrate) sync_gate_stats();
        }
        return nt;
    }
    last_.src = did_lookup ? 'l' : 'm';

    std::vector<float> pre_h;
    if (did_lookup && m_.has_mtp()) pre_h = m_.last_hidden(slot_);
    const float* p[kMaxDraft + 1] = {};
    const auto tv0 = std::chrono::steady_clock::now();
    t_.verify(seq, d, p);
    phase_us_[1] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv0).count();
    const VerifyResult r = speculative_verify(d, p, V, verify_rng_, residual_, t_.verify_ids());
    seq.insert(seq.end(), r.tokens, r.tokens + r.n_tokens);
    stats_.add(r);
    const auto tc0 = std::chrono::steady_clock::now();
    if (did_lookup) {
        t_.commit(r);
        if (m_.has_mtp()) {
            const int D = m_.params().dim;
            const int k = r.n_accepted;
            std::vector<float> hb(size_t(k + 1) * size_t(D));
            std::copy(pre_h.begin(), pre_h.end(), hb.begin());
            const std::vector<float>& hid = t_.hidden();
            for (int j = 0; j < k; ++j)
                std::copy(hid.begin() + size_t(j) * size_t(D), hid.begin() + size_t(j + 1) * size_t(D),
                          hb.begin() + size_t(j + 1) * size_t(D));
            std::vector<int32_t> tb(size_t(k + 1));
            tb[0] = seq[size_t(L - 1)];
            for (int j = 0; j < k; ++j) tb[size_t(j + 1)] = r.tokens[j];
            queue_mtp_rows(hb.data(), tb.data(), k + 1);
        }
        update_lookup_gate(r, back);
    } else {
        t_.commit(r);
        if (m_.has_mtp()) {
            m_.mtp_truncate(slot_, L - 1);
            m_.mtp_append(slot_, t_.hidden().data(), seq.data() + L, r.n_accepted);
        }
        update_mtp_gate(r, now_us() - step_t0 - flush_us);
    }
    phase_us_[2] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc0).count();
    return r.n_tokens;
}

MtpSession::MtpSession(NemoModel& m, int slot, SamplerParams sp, uint64_t draft_seed, MtpChain chain)
    : m_(m), slot_(slot), sp_(sp), rng_(draft_seed), chain_(chain), t_(m, slot, sp) {
    if (!m.has_mtp()) throw std::logic_error("MtpSession: model has no MTP head");
    if (m.params().mtp_depth < 1) throw std::logic_error("MtpSession: mtp depth must be >= 1");
}

std::vector<int32_t> MtpSession::start(const std::vector<int32_t>& prompt, Sampler& first_token_sampler) {
    if (prompt.size() < 1) throw std::invalid_argument("MtpSession: empty prompt");
    m_.reset(slot_);
    const int V = m_.vocab();
    const int64_t n = int64_t(prompt.size());
    std::vector<float> hid;
    // Chunked prefill. Only the last prompt token's logits are used, so no chunk asks for
    // all-row logits (forward then reads out just its last row, the same per-row matvec).
    // Each chunk's MTP rows go in right behind it: row p-1 uses (h_{p-1}, x_p), p = 1..n-1,
    // cache-only (mtp_append: no MTP FFN/MoE, no readout -- their outputs were discarded).
    const std::vector<TokenRange> fw = chunk_ranges(0, n, m_.config().prefill_chunk);
    for (const PrefillStep& st : m_.prefill_steps(fw)) {
        const int64_t b0 = fw[st.first].begin;
        m_.forward_step(prompt.data() + b0, fw, st, slot_, &hid);
        for (size_t i = st.first; i < st.first + st.count; ++i) {
            const TokenRange& r = fw[i];
            const int64_t rows = std::min(r.end, n - 1) - r.begin;   // h_{begin..}, x_{begin+1..}
            m_.mtp_append(slot_, hid.data() + size_t(r.begin - b0) * size_t(m_.params().dim), prompt.data() + r.begin + 1, int(rows));
        }
    }
    std::vector<int32_t> seq = prompt;
    seq.push_back(first_token_sampler.sample(m_.last_logits().data(), V));
    return seq;
}

MtpSession::Probe MtpSession::probe(const std::vector<int32_t>& prompt, int max_rows) {
    const int D = m_.params().dim, V = m_.vocab();
    const int n = int(std::min<size_t>(prompt.size(), size_t(std::max(2, max_rows))));
    if (n < 2) throw std::invalid_argument("MtpSession::probe: need >= 2 prompt tokens");
    m_.reset(slot_);
    std::vector<float> all_h, all_p(size_t(n) * size_t(V)), hid, lg;
    for (const TokenRange& r : chunk_ranges(0, int64_t(n), m_.config().prefill_chunk)) {
        m_.forward(prompt.data() + r.begin, int(r.n()), slot_, &lg, &hid);
        all_h.insert(all_h.end(), hid.begin(), hid.end());
        for (int64_t i = 0; i < r.n(); ++i)
            sampler_probs(lg.data() + size_t(i) * size_t(V), V, sp_, all_p.data() + size_t(r.begin + i) * size_t(V));
    }
    auto amax = [V](const float* x) { return int(std::max_element(x, x + V) - x); };
    Probe out;
    std::vector<float> ml(size_t(V), 0.f), q(size_t(V), 0.f), hn(size_t(D), 0.f), hp(size_t(D), 0.f), h(size_t(D), 0.f);
    for (int p = 1; p < n; ++p) {
        m_.mtp_truncate(slot_, p - 1);              // keep only the true rows 0..p-2
        h.assign(all_h.begin() + std::ptrdiff_t(size_t(p - 1) * size_t(D)), all_h.begin() + std::ptrdiff_t(size_t(p) * size_t(D)));
        for (int j = 0; j < kMtpDepth && p + j < n; ++j) {
            m_.mtp_step(slot_, h.data(), prompt[size_t(p + j)], ml.data(), hn.data(), hp.data());
            sampler_probs(ml.data(), V, sp_, q.data());
            const float* pt = all_p.data() + size_t(p + j) * size_t(V);
            double mn = 0.0;
            for (int x = 0; x < V; ++x) mn += std::min(pt[x], q[size_t(x)]);
            ++out.rows[j];
            if (p + j + 1 < int(prompt.size())) out.true_acc[j] += amax(q.data()) == prompt[size_t(p + j + 1)] ? 1.0 : 0.0;
            out.argmax_agree[j] += amax(pt) == amax(q.data()) ? 1.0 : 0.0;
            out.exp_accept[j] += mn;
            h = chain_ == MtpChain::PostNorm ? hn : hp;
        }
    }
    for (int j = 0; j < kMtpDepth; ++j)
        if (out.rows[j]) { out.argmax_agree[j] /= out.rows[j]; out.exp_accept[j] /= out.rows[j]; out.true_acc[j] /= out.rows[j]; }
    int tn = 0;
    for (int p = 0; p + 1 < n; ++p, ++tn) out.target_true_acc += amax(all_p.data() + size_t(p) * size_t(V)) == prompt[size_t(p + 1)] ? 1.0 : 0.0;
    if (tn) out.target_true_acc /= tn;
    m_.reset(slot_);
    return out;
}

void MtpSession::propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) {
    const int D = m_.params().dim, V = m_.vocab();
    const int64_t L = int64_t(seq.size());
    if (m_.pos(slot_) != L - 1) throw std::logic_error("MtpSession: cache invariant broken (pos != L-1)");
    if (m_.mtp_len(slot_) != L - 2) throw std::logic_error("MtpSession: MTP rows != L-2");
    const int n = std::min(max_n, m_.params().mtp_depth);
    if (n < 1) throw std::logic_error("MtpSession: need at least one draft per step (MTP row L-1 is built by draft 1)");
    q_.assign(size_t(n), std::vector<float>(size_t(V)));
    // Draft-hidden-state chaining (see MtpChain): step 1 reads the trunk hidden h_{L-2};
    // step j > 1 reads step j-1's MTP output hidden (post- or pre-mtp_norm).
    std::vector<float> h = m_.last_hidden(slot_), hn(static_cast<size_t>(D)), hp(static_cast<size_t>(D)),
                       lg(static_cast<size_t>(V));
    int32_t tok = seq.back();
    out.n = n;
    for (int i = 0; i < n; ++i) {
        m_.mtp_step(slot_, h.data(), tok, lg.data(), hn.data(), hp.data());
        sampler_probs(lg.data(), V, sp_, q_[size_t(i)].data());
        tok = sample_from_probs(q_[size_t(i)].data(), V, rng_.uniform());
        out.tokens[i] = tok;
        out.q[i] = q_[size_t(i)].data();
        h = chain_ == MtpChain::PostNorm ? hn : hp;
    }
}

void MtpSession::commit_draft(const std::vector<int32_t>& seq_after, const VerifyResult& r) {
    // Keep only the MTP row of position L-1 (true inputs); re-derive the k newly
    // committed positions L..L+k-1 from TRUE trunk hiddens h_{L-1}..h_{L+k-2}.
    // Cache-only (mtp_append): the logits/h_out of these rows were never read.
    const int64_t L = t_.L();
    m_.mtp_truncate(slot_, L - 1);
    m_.mtp_append(slot_, t_.hidden().data(), seq_after.data() + L, r.n_accepted);
}

void MtpSession::verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) {
    t_.verify(seq, d, p_out);
}

void MtpSession::commit_target(const std::vector<int32_t>& /*seq_after*/, const VerifyResult& r) { t_.commit(r); }

void MtpSession::commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) {
    commit_target(seq_after, r);
    commit_draft(seq_after, r);
}

}  // namespace nemo
