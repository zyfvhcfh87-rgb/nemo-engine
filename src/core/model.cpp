#include "core/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "core/json_min.hpp"

namespace nemo {

// =====================================================================================
// params.json
// =====================================================================================
namespace {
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
struct MoeW {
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
    own_f32_.push_back(std::move(sv));
    t.scale = own_f32_.back().data();
    t.s_rows = sr;
    t.s_cols = scn;
    if (t.dt == "BF16") {
        // Load-time quantization, fork quantize_weight_to_mxfp8 (nvidia/model.py:152-181):
        // code = e4m3_rne(clamp(w / scale, -448, 448)).
        const int R = t.rows(), C = t.cols(), bm = R / sr, bn = C / scn;
        std::vector<uint8_t> codes(size_t(R) * size_t(C));
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const size_t i = size_t(r) * size_t(C) + size_t(c);
                const float w = ref::bf16_to_f32(uint16_t(t.p[2 * i] | (t.p[2 * i + 1] << 8)));
                const float q = w / t.scale[size_t(r / bm) * size_t(scn) + size_t(c / bn)];
                codes[i] = ref::fp8_e4m3_encode(std::min(std::max(q, -448.f), 448.f));
            }
        own_u8_.push_back(std::move(codes));
        t.p = own_u8_.back().data();
        t.dt = "F8_E4M3";
    }
    return t;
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
}

// =====================================================================================
// construction
// =====================================================================================
NemoModel::NemoModel(const WeightStore& ws, const std::string& weights_dir, ModelParams p, EngineConfig cfg)
    : ws_(ws), p_(std::move(p)), cfg_(cfg) {
    if (cfg_.n_slots <= 0 || cfg_.capacity <= 0 || cfg_.prefill_chunk <= 0) throw std::invalid_argument("EngineConfig: bad sizes");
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
    bind_weights();

    // ---- caches (layer counts come from the schedule, not from n_layers) -------------
    const int n_slots = cfg_.n_slots;
    if (sched_.n_dsa > 0)
        kv_ = std::make_unique<KVCache>(KVCache::Config{sched_.n_dsa, n_slots, cfg_.capacity, 1, p_.dsa.kv_plane_row_bytes()});
    if (sched_.n_indexer > 0)
        idx_ = std::make_unique<IndexerCache>(IndexerCache::Config{sched_.n_indexer, n_slots, cfg_.capacity, 1, p_.dsa.DI});
    if (sched_.n_gdp > 0) {
        GdpStateStore::Config gc;
        gc.n_layers = sched_.n_gdp;
        gc.n_slots = 2 * n_slots;  // [0, n): live, [n, 2n): rollback snapshots
        gc.shape = GdpShape{p_.gdp.H, p_.gdp.DK, p_.gdp.DV, p_.gdp.NH, p_.gdp.KCONV};
        gdp_ = std::make_unique<GdpStateStore>(gc);
    }
    if (mtp_) {
        mtp_kv_ = std::make_unique<KVCache>(KVCache::Config{1, n_slots, cfg_.capacity, 1, p_.mtp_dsa.kv_plane_row_bytes()});
        mtp_idx_ = std::make_unique<IndexerCache>(IndexerCache::Config{1, n_slots, cfg_.capacity, 1, p_.mtp_dsa.DI});
    }
    pos_.assign(size_t(n_slots), 0);
    last_h_.assign(size_t(n_slots), std::vector<float>(size_t(p_.dim), 0.f));

    // ---- expert layout + arena ----------------------------------------------------------
    if (!sched_.moe_tensor_ids.empty()) {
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
        ac.budget_bytes = cfg_.arena_budget;
        ac.slot_bytes = max_span;
        ac.moe_layers = sched_.moe_tensor_ids;
        if (mtp_ && mtp_->is_moe) ac.moe_layers.push_back(72);
        const std::string path = weights_dir + "/experts.bin";
        if (cfg_.io_threads > 0) reader_ = std::make_shared<ThreadedPreadReader>(path, cfg_.io_threads);
        else reader_ = std::make_shared<PreadReader>(path);
        arena_ = std::make_unique<ExpertArena>(ac, span_resolver(ws), reader_);
    }
    logits_.resize(static_cast<size_t>(p_.vocab_size));

    // ---- compute backend ------------------------------------------------------------------
    be_ = cfg_.backend_factory ? cfg_.backend_factory() : make_backend(cfg_.backend, cfg_.backend_opts);
    if (!be_) throw std::invalid_argument("EngineConfig::backend_factory returned null");
    if (sched_.n_gdp > 0 || sched_.n_dsa > 0) be_->check_dims(p_.gdp, p_.dsa);
    if (mtp_) be_->check_dims(p_.gdp, p_.mtp_dsa);
    register_regions();
}

void NemoModel::register_regions() {
    // Everything an op reads or writes in place: dense weights (incl. load-time FP8 codes
    // are model-owned heap -> staged), KV / indexer planes, GDP state, expert arena.
    const auto dm = ws_.mapping("dense");
    if (dm.first && dm.second) be_->register_region(dm.first, dm.second);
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
    if (arena_) be_->register_region(arena_->base(), size_t(arena_->capacity_bytes()));
}

NemoModel::~NemoModel() {
    if (arena_) arena_->wait_idle();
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
void wide_read_norm(const float* streams, const std::vector<float>& logit, int S, int D,
                    const std::vector<float>& norm_w, float eps, float* out) {
    ref::wide_read_norm(streams, logit.data(), S, D, norm_w.data(), eps, out);
}
void wide_write(float* streams, const ConnW& c, int S, int D, float max_forget, const float* u) {
    ref::wide_write(streams, c.write.data(), c.retention.data(), S, D, max_forget, u);
}
// Y[n, rows] = X[n, cols] W^T on the backend.
void mm(Backend& be, const TRef& W, const float* X, int n, float* Y) { be.matmul(W.dense(), X, n, Y); }

// RAII wall timer into OpProfile and/or the ForwardObserver (no-op when both are off).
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

// One DSA mixer over n tokens at rows [p0, p0+n) of (kv layer, slot). Appends K/V (and
// indexer keys if w.has_indexer, which also rewrites idx_buf [n, topk]); attends with idx_buf.
void dsa_mixer(Backend& be, const DsaW& w, const ref::DsaDims& d, float ln_eps, float kv_floor, KVCache& kv,
               int kv_layer, IndexerCache* ic, int ic_layer, int slot, int64_t p0, int n, const float* x_in, int D,
               std::vector<int32_t>& idx_buf, float* out) {
    const size_t rb = kv.row_bytes(), N = size_t(n);
    std::vector<float> q(N * size_t(d.HQ * d.HD)), k(N * size_t(d.HD)), v(N * size_t(d.HD));
    mm(be, w.wq, x_in, n, q.data());
    mm(be, w.wk, x_in, n, k.data());
    mm(be, w.wv, x_in, n, v.data());
    KVSpan span = kv.reserve(kv_layer, slot, n);
    be.dsa_kv_append(d, n, k.data(), v.data(), span.k, span.v, rb, 448.f * kv_floor);
    if (w.has_indexer) {
        if (!ic) throw std::logic_error("dsa_mixer: indexer block without an indexer cache");
        std::vector<float> kraw(N * size_t(d.DI)), qn(N * size_t(D)), qi(N * size_t(d.HI * d.DI)), wi(N * size_t(d.HI));
        mm(be, w.iwk, x_in, n, kraw.data());
        IndexerSpan is = ic->reserve(ic_layer, slot, n);
        be.dsa_indexer_k_append(d, n, kraw.data(), w.ik_norm_w.data(), w.ik_norm_b.data(), ln_eps, is.key, is.scale);
        for (int t = 0; t < n; ++t)
            ref::layer_norm(x_in + size_t(t) * size_t(D), w.iq_norm_w.data(), w.iq_norm_b.data(), D, ln_eps,
                            qn.data() + size_t(t) * size_t(D));
        mm(be, w.iwq_b, qn.data(), n, qi.data());
        mm(be, w.iwp, x_in, n, wi.data());   // weights_proj reads the block input, not q_input_norm (S6)
        const IndexerView iv = ic->view(ic_layer, slot, {0, p0 + n});
        idx_buf.assign(N * size_t(d.topk), -1);
        be.dsa_indexer_topk(d, n, p0, qi.data(), wi.data(), iv.key, iv.scale, idx_buf.data());
    }
    if (idx_buf.size() != N * size_t(d.topk)) throw std::logic_error("dsa_mixer: no top-k indices for this chunk");
    const KVView view = kv.view(kv_layer, slot, {0, p0 + n});
    std::vector<float> att(N * size_t(d.HQ * d.HD));
    be.dsa_sparse_mqa(d, n, p0, q.data(), view.k, view.v, rb, idx_buf.data(), att.data());
    mm(be, w.wo, att.data(), n, out);
}
}  // namespace

void NemoModel::embed(int32_t tok, float* out) const {
    if (tok < 0 || tok >= p_.vocab_size) throw std::out_of_range("model: token id out of range");
    const std::vector<float> row = ref::to_f32(tok_emb_.p + size_t(tok) * p_.dim * ref::dtype_size(tok_emb_.dt), size_t(p_.dim), tok_emb_.dt);
    std::copy(row.begin(), row.end(), out);
}

void NemoModel::logits_of(const float* h, float* out) { mm(*be_, output_, h, 1, out); }

// y = w2 act(w1 x) for n tokens (ref::ffn_dense, batched: same per-token values).
void NemoModel::dense_ffn(const TRef& w1, const TRef& w2, const float* x, int n, float* y) {
    std::vector<float> h(size_t(n) * size_t(w1.rows()));
    mm(*be_, w1, x, n, h.data());
    for (float& v : h) v = ref::ffn_act(v, p_.clamp_scale);
    mm(*be_, w2, h.data(), n, y);
}

// =====================================================================================
// MoE: router -> lookahead prefetch of the next MoE layer -> expert-major compute
// =====================================================================================
void NemoModel::run_moe(const BlockW& bw, int moe_layer, int block_index, int n, const std::vector<float>& rin,
                        const std::vector<float>& xffn, std::vector<float>& out) {
    const MoeW& w = bw.moe;
    const int D = p_.dim, E = p_.n_experts, L = p_.expert_latent;
    std::vector<router::Selection> sel(static_cast<size_t>(n));
    std::vector<float> lg(static_cast<size_t>(E));
    std::vector<float> lat(size_t(n) * L);
    for (int t = 0; t < n; ++t) {
        const float* u = rin.data() + size_t(t) * D;
        router::router_logits(w.gate.p, u, size_t(E), size_t(D), lg.data());
        sel[size_t(t)] = router::select_experts_f32(lg.data(), w.bias.data(), size_t(E), p_.top_k, p_.bias_space);
    }
    mm(*be_, w.down, rin.data(), n, lat.data());
    // ---- 1+2: predict + prefetch the next MoE layer before computing this one -------------
    if (cfg_.prefetch && block_index >= 0) {
        const BlockW* next = nullptr;
        for (size_t j = size_t(block_index) + 1; j < blocks_w_.size(); ++j)
            if (blocks_w_[j].b->ffn == FfnKind::Moe) { next = &blocks_w_[j]; break; }
        if (next) {
            std::set<int> want;
            for (int t = 0; t < n; ++t) {
                router::router_logits(next->moe.gate.p, rin.data() + size_t(t) * D, size_t(E), size_t(D), lg.data());
                for (const auto& [e, wt] : router::select_experts_f32(lg.data(), next->moe.bias.data(), size_t(E), p_.top_k, p_.bias_space))
                    want.insert(e);
            }
            const std::vector<int> ids(want.begin(), want.end());
            if (cfg_.record_events) events_.push_back({ArenaEvent::Prefetch, next->moe.layer_id, -1, int(ids.size())});
            arena_->prefetch(next->moe.layer_id, ids);
        }
    }
    // ---- 3: expert-major compute, ascending expert id, in pinned batches ------------------
    // A batch of B experts (B = backend.expert_batch(): CPU 1 = one pinned slot at a time;
    // Metal batches one command buffer) is fetched+pinned, computed for every chunk token
    // that selected it, released. Per-token accumulation stays in ascending expert id.
    std::set<int> used_set;
    for (const auto& s : sel)
        for (const auto& [e, wt] : s) used_set.insert(e);
    const std::vector<int> used(used_set.begin(), used_set.end());
    const size_t B = size_t(std::max(1, be_->expert_batch()));
    const ExpertShape es{elay_.w1, elay_.w1s, elay_.w2, elay_.w2s, p_.expert_hidden, L, p_.clamp_scale};
    std::vector<float> r(size_t(n) * L, 0.f), ys;
    std::vector<ExpertCall> calls;
    std::vector<std::pair<int, float>> who;     // (token, mixing weight) per call
    for (size_t b0 = 0; b0 < used.size(); b0 += B) {
        const size_t b1 = std::min(used.size(), b0 + B);
        calls.clear();
        who.clear();
        for (size_t i = b0; i < b1; ++i) {
            const int e = used[i];
            if (cfg_.record_events) events_.push_back({ArenaEvent::Fetch, moe_layer, e, 1});
            const uint8_t* sp = arena_->fetch(moe_layer, e, /*pin=*/true);
            if (!sp) {
                for (size_t j = b0; j < i; ++j) arena_->release(moe_layer, used[j]);
                throw std::runtime_error("model: arena fetch failed for layer " + std::to_string(moe_layer) + " expert " + std::to_string(e));
            }
            for (int t = 0; t < n; ++t)
                for (const auto& [se, wt] : sel[size_t(t)])
                    if (se == e) {
                        calls.push_back({sp, lat.data() + size_t(t) * L, nullptr});
                        who.emplace_back(t, wt);
                    }
        }
        ys.assign(calls.size() * size_t(L), 0.f);
        for (size_t c = 0; c < calls.size(); ++c) calls[c].y = ys.data() + c * size_t(L);
        try {
            be_->experts(es, calls.data(), int(calls.size()));
        } catch (...) {
            for (size_t i = b0; i < b1; ++i) arena_->release(moe_layer, used[i]);
            throw;
        }
        for (size_t i = b0; i < b1; ++i) arena_->release(moe_layer, used[i]);
        for (size_t c = 0; c < calls.size(); ++c) {        // ascending expert, then token
            const float cw = who[c].second * p_.routed_scale;   // routed_scale folded into the weight (moe.py:188)
            float* rt = r.data() + size_t(who[c].first) * L;
            const float* y = calls[c].y;
            for (int i = 0; i < L; ++i) rt[i] += cw * y[i];
        }
    }
    out.assign(size_t(n) * D, 0.f);
    std::vector<float> rn(size_t(n) * L), routed(size_t(n) * D), shared(size_t(n) * D);
    for (int t = 0; t < n; ++t) ref::rmsnorm(r.data() + size_t(t) * L, w.lat_norm.data(), L, p_.norm_eps, rn.data() + size_t(t) * L);
    mm(*be_, w.up, rn.data(), n, routed.data());
    dense_ffn(w.sh_w1, w.sh_w2, xffn.data(), n, shared.data());
    for (size_t i = 0; i < size_t(n) * D; ++i) out[i] = routed[i] + shared[i];
}

// =====================================================================================
// forward
// =====================================================================================
void NemoModel::forward(const int32_t* tokens, int n, int slot, std::vector<float>* logits_all,
                        std::vector<float>* hidden_all) {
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
    const int D = p_.dim, S = p_.n_residuals;
    const size_t N = size_t(n);
    std::vector<float> streams(N * S * D);
    {
        std::vector<float> e(static_cast<size_t>(D));
        for (int t = 0; t < n; ++t) {
            embed(tokens[t], e.data());
            for (int s = 0; s < S; ++s) std::copy(e.begin(), e.end(), streams.begin() + (size_t(t) * S + s) * D);
        }
    }
    std::vector<float> x_in(N * D), sc, mix(N * D), xffn(N * D), u;
    std::vector<int32_t> idx_buf;  // the model-wide top-k buffer [n, topk] (fork model.py:711-718)
    const ref::GdpDims& g = p_.gdp;
    std::vector<float> qp, kp, vp, bp, ap, zp, gy;

    for (size_t bi = 0; bi < blocks_w_.size(); ++bi) {
        const BlockW& w = blocks_w_[bi];
        const Block& b = *w.b;
        for (int t = 0; t < n; ++t)
            wide_read_norm(streams.data() + size_t(t) * S * D, w.ac.read, S, D, w.attn_norm, p_.norm_eps, x_in.data() + size_t(t) * D);
        if (b.ffn == FfnKind::Moe) {
            sc.resize(N * D);
            for (int t = 0; t < n; ++t)  // shortcut read: PRE-mixer streams (model.py:436-443)
                wide_read_norm(streams.data() + size_t(t) * S * D, w.sc_read, S, D, w.sc_norm, p_.norm_eps, sc.data() + size_t(t) * D);
        }
        if (b.mixer == MixerKind::Gdp) {
            ProfScope ps(prof, OpProfile::GdpMixer, n, obs, int(bi), b.mixer_id, LayerKind::Gdp);
            qp.resize(N * g.cq()); kp.resize(N * g.ck()); vp.resize(N * g.cv());
            bp.resize(N * g.H * g.NH); ap.resize(N * g.H); zp.resize(N * g.H * g.DV); gy.resize(N * g.H * g.DV);
            mm(*be_, w.gdp.wq, x_in.data(), n, qp.data());
            mm(*be_, w.gdp.wk, x_in.data(), n, kp.data());
            mm(*be_, w.gdp.wv, x_in.data(), n, vp.data());
            mm(*be_, w.gdp.w_beta, x_in.data(), n, bp.data());
            mm(*be_, w.gdp.w_decay, x_in.data(), n, ap.data());
            mm(*be_, w.gdp.wo_gate, x_in.data(), n, zp.data());
            const ref::GdpState st{gdp_->S(slot, b.gdp_slot), gdp_->conv_q(slot, b.gdp_slot), gdp_->conv_k(slot, b.gdp_slot),
                                   gdp_->conv_v(slot, b.gdp_slot)};
            be_->gdp_mixer(g, w.gdp.gp, n, GdpProj{qp.data(), kp.data(), vp.data(), bp.data(), ap.data(), zp.data()}, st,
                           gy.data());
            mm(*be_, w.gdp.wo, gy.data(), n, mix.data());
        } else {
            ProfScope ps(prof, OpProfile::DsaMixer, n, obs, int(bi), b.mixer_id, LayerKind::Dsa);
            dsa_mixer(*be_, w.dsa, p_.dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *kv_, b.dsa_slot, idx_.get(), b.indexer_slot,
                      slot, p0, n, x_in.data(), D, idx_buf, mix.data());
        }
        for (int t = 0; t < n; ++t) wide_write(streams.data() + size_t(t) * S * D, w.ac, S, D, p_.max_forget, mix.data() + size_t(t) * D);
        if (b.ffn == FfnKind::None) continue;
        for (int t = 0; t < n; ++t)
            wide_read_norm(streams.data() + size_t(t) * S * D, w.fc.read, S, D, w.ffn_norm, p_.norm_eps, xffn.data() + size_t(t) * D);
        if (b.ffn == FfnKind::Dense) {
            ProfScope ps(prof, OpProfile::DenseFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Dense);
            u.resize(N * D);
            dense_ffn(w.ffn_w1, w.ffn_w2, xffn.data(), n, u.data());
        } else {
            ProfScope ps(prof, OpProfile::MoeFfn, n, obs, int(bi), b.ffn_tensor_id, LayerKind::Moe);
            run_moe(w, w.moe.layer_id, int(bi), n, sc, xffn, u);
        }
        for (int t = 0; t < n; ++t) wide_write(streams.data() + size_t(t) * S * D, w.fc, S, D, p_.max_forget, u.data() + size_t(t) * D);
    }
    // ---- readout ------------------------------------------------------------------------
    {
    ProfScope ps(prof, OpProfile::Readout, n, obs, -1, -1, LayerKind::Readout);
    std::vector<float> hs(N * D);
    for (int t = 0; t < n; ++t)
        wide_read_norm(streams.data() + size_t(t) * S * D, readout_, S, D, final_norm_, p_.norm_eps, hs.data() + size_t(t) * D);
    if (hidden_all) hidden_all->assign(hs.begin(), hs.end());
    if (logits_all) {
        logits_all->assign(N * size_t(p_.vocab_size), 0.f);
        mm(*be_, output_, hs.data(), n, logits_all->data());
        std::copy(logits_all->end() - p_.vocab_size, logits_all->end(), logits_.begin());
    } else {
        logits_of(hs.data() + (N - 1) * D, logits_.data());
    }
    last_h_[size_t(slot)].assign(hs.end() - D, hs.end());
    pos_[size_t(slot)] = p0 + n;
    }
    if (obs)
        obs->forward_end(slot, p0, n, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - fwd_t0).count());
}

const std::vector<float>& NemoModel::prefill(const std::vector<int32_t>& tokens, int slot) {
    if (tokens.empty()) throw std::invalid_argument("model: empty prompt");
    for (const TokenRange& r : chunk_ranges(0, int64_t(tokens.size()), cfg_.prefill_chunk))
        forward(tokens.data() + r.begin, int(r.n()), slot, nullptr, nullptr);
    return logits_;
}

void NemoModel::prefill(const std::vector<std::vector<int32_t>>& prompts, const std::vector<int>& slots) {
    if (prompts.size() != slots.size()) throw std::invalid_argument("model: prompts/slots size mismatch");
    for (size_t i = 0; i < prompts.size(); ++i) prefill(prompts[i], slots[i]);
}

const std::vector<float>& NemoModel::decode_step(int slot, int32_t token) {
    forward(&token, 1, slot, nullptr, nullptr);
    return logits_;
}

int64_t NemoModel::pos(int slot) const { return pos_.at(static_cast<size_t>(slot)); }

void NemoModel::reset(int slot) {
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
}

void NemoModel::snapshot_gdp(int slot) { if (gdp_) gdp_->copy(slot, slot + cfg_.n_slots); }
void NemoModel::restore_gdp(int slot) { if (gdp_) gdp_->copy(slot + cfg_.n_slots, slot); }
const std::vector<float>& NemoModel::last_hidden(int slot) const { return last_h_.at(static_cast<size_t>(slot)); }

// =====================================================================================
// MTP head
// =====================================================================================
int64_t NemoModel::mtp_len(int slot) const { return mtp_kv_ ? mtp_kv_->length(0, slot) : 0; }

void NemoModel::mtp_truncate(int slot, int64_t len) {
    if (!mtp_) return;
    mtp_kv_->truncate(slot, len);
    mtp_idx_->truncate(slot, len);
}

void NemoModel::mtp_step(int slot, const float* h, int32_t token, float* logits, float* h_out, float* h_pre) {
    if (!mtp_) throw std::logic_error("model: no MTP head");
    ProfScope ps(cfg_.profile ? &prof_ : nullptr, OpProfile::MtpHead, 1, cfg_.observer, -1, -1, LayerKind::Mtp);
    const MtpW& M = *mtp_;
    const int D = p_.dim;
    std::vector<float> cat(size_t(2 * D)), x(static_cast<size_t>(D)), a(static_cast<size_t>(D)), att(static_cast<size_t>(D)), f(static_cast<size_t>(D)), uu(static_cast<size_t>(D));
    embed(token, cat.data());                       // [embed(next token) ; h]  (mtp.py:115)
    std::copy(h, h + D, cat.begin() + D);
    if (!M.norm_e.empty()) {
        ref::rmsnorm(cat.data(), M.norm_e.data(), D, p_.norm_eps, cat.data());
        ref::rmsnorm(cat.data() + D, M.norm_h.data(), D, p_.norm_eps, cat.data() + D);
    }
    mm(*be_, M.linear, cat.data(), 1, x.data());
    ref::rmsnorm(x.data(), M.attn_norm.data(), D, p_.norm_eps, a.data());
    std::vector<int32_t> idx;
    dsa_mixer(*be_, M.dsa, p_.mtp_dsa, p_.dsa_norm_eps, p_.kv_scale_floor, *mtp_kv_, 0, mtp_idx_.get(), 0, slot,
              mtp_kv_->length(0, slot), 1, a.data(), D, idx, att.data());
    for (int d = 0; d < D; ++d) x[size_t(d)] += att[size_t(d)];   // single-stream residual (mistral.py:897)
    ref::rmsnorm(x.data(), M.ffn_norm.data(), D, p_.norm_eps, f.data());
    if (M.is_moe) {
        std::vector<float> rin(f), xf(f), out;
        if (!M.sc_norm.empty()) ref::rmsnorm(x.data(), M.sc_norm.data(), D, p_.norm_eps, rin.data());
        BlockW tmp;
        tmp.moe = M.moe;
        run_moe(tmp, 72, -1, 1, rin, xf, out);
        std::copy(out.begin(), out.end(), uu.begin());
    } else {
        dense_ffn(M.ffn_w1, M.ffn_w2, f.data(), 1, uu.data());
    }
    for (int d = 0; d < D; ++d) uu[size_t(d)] += x[size_t(d)];
    if (h_pre) std::copy(uu.begin(), uu.end(), h_pre);
    ref::rmsnorm(uu.data(), M.norm.data(), D, p_.norm_eps, h_out);
    logits_of(h_out, logits);
}

// =====================================================================================
// MtpSession
// =====================================================================================
MtpSession::MtpSession(NemoModel& m, int slot, SamplerParams sp, uint64_t draft_seed, MtpChain chain)
    : m_(m), slot_(slot), sp_(sp), rng_(draft_seed), chain_(chain) {
    if (!m.has_mtp()) throw std::logic_error("MtpSession: model has no MTP head");
    if (m.params().mtp_depth < 1) throw std::logic_error("MtpSession: mtp depth must be >= 1");
}

std::vector<int32_t> MtpSession::start(const std::vector<int32_t>& prompt, Sampler& first_token_sampler) {
    if (prompt.size() < 1) throw std::invalid_argument("MtpSession: empty prompt");
    m_.reset(slot_);
    const int D = m_.params().dim, V = m_.vocab();
    std::vector<float> hid, lg;
    // Chunked prefill, collecting every token's hidden for the MTP catch-up.
    std::vector<float> all_h;
    for (const TokenRange& r : chunk_ranges(0, int64_t(prompt.size()), m_.config().prefill_chunk)) {
        m_.forward(prompt.data() + r.begin, int(r.n()), slot_, &lg, &hid);
        all_h.insert(all_h.end(), hid.begin(), hid.end());
    }
    std::vector<float> last(lg.end() - V, lg.end());
    std::vector<int32_t> seq = prompt;
    seq.push_back(first_token_sampler.sample(last.data(), V));
    // MTP rows for positions 1..n-1: row p-1 uses (h_{p-1}, x_p).
    std::vector<float> ml(static_cast<size_t>(V)), mh(static_cast<size_t>(D));
    for (size_t p = 1; p < prompt.size(); ++p) m_.mtp_step(slot_, all_h.data() + (p - 1) * D, prompt[p], ml.data(), mh.data());
    return seq;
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
    const int D = m_.params().dim, V = m_.vocab();
    // Keep only the MTP row of position L-1 (true inputs); re-derive the k newly
    // committed positions L..L+k-1 from TRUE trunk hiddens h_{L-1}..h_{L+k-2}.
    m_.mtp_truncate(slot_, L_ - 1);
    std::vector<float> lg(static_cast<size_t>(V)), hn(static_cast<size_t>(D));
    for (int i = 0; i < r.n_accepted; ++i)
        m_.mtp_step(slot_, verify_hidden_.data() + size_t(i) * D, seq_after[size_t(L_ + i)], lg.data(), hn.data());
}

void MtpSession::verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) {
    const int V = m_.vocab();
    L_ = int64_t(seq.size());
    std::vector<int32_t> in(size_t(d.n) + 1);
    in[0] = seq.back();
    for (int i = 0; i < d.n; ++i) in[size_t(i) + 1] = d.tokens[i];
    m_.snapshot_gdp(slot_);
    std::vector<float> lg;
    m_.forward(in.data(), int(in.size()), slot_, &lg, &verify_hidden_);
    p_.assign(in.size(), std::vector<float>(size_t(V)));
    for (size_t i = 0; i < in.size(); ++i) {
        sampler_probs(lg.data() + i * size_t(V), V, sp_, p_[i].data());
        p_out[i] = p_[i].data();
    }
    n_drafted_ = d.n;
    drafts_.assign(in.begin(), in.end());
}

void MtpSession::commit_target(const std::vector<int32_t>& /*seq_after*/, const VerifyResult& r) {
    const int k = r.n_accepted;
    const int64_t keep = L_ + k;                          // rows L-1 .. L-1+k are valid
    if (k < n_drafted_) {
        // GDP cannot be truncated: restore the pre-verify snapshot and re-advance over
        // the k+1 valid inputs seq[L-1], d_1..d_k (kvsam rollback contract).
        m_.truncate(slot_, L_ - 1);
        m_.restore_gdp(slot_);
        std::vector<float> h;
        m_.forward(drafts_.data(), k + 1, slot_, nullptr, &h);
        ++reforwards_;
    } else {
        m_.truncate(slot_, keep);                         // no-op when all accepted
    }
}

void MtpSession::commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) {
    commit_target(seq_after, r);
    commit_draft(seq_after, r);
}

}  // namespace nemo
