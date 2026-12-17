#include "core/schedule.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace nemo {

const char* role_name(SublayerRole r) {
    switch (r) {
        case SublayerRole::Empty: return "empty";
        case SublayerRole::GdpMixer: return "gdp";
        case SublayerRole::DsaMixer: return "dsa";
        case SublayerRole::MoeFfn: return "moe-ffn";
        case SublayerRole::DenseFfn: return "dense-ffn";
        case SublayerRole::Unknown: return "unknown";
    }
    return "?";
}

char role_char(SublayerRole r) {
    switch (r) {
        case SublayerRole::Empty: return '.';
        case SublayerRole::GdpMixer: return 'M';
        case SublayerRole::DsaMixer: return '*';
        case SublayerRole::MoeFfn: return 'E';
        case SublayerRole::DenseFfn: return '-';
        case SublayerRole::Unknown: return '?';
    }
    return '?';
}

namespace {
bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

std::vector<std::string> expand_sharing(const std::string& sharing, const std::string& pattern) {
    const size_t n = pattern.size();
    std::vector<std::string> modes(n);
    if (sharing.empty()) {
        for (size_t i = 0; i < n; ++i) modes[i] = pattern[i] == '*' ? "full" : "off";
        return modes;
    }
    std::vector<std::string> vals;
    size_t b = 0;
    for (;;) {
        size_t e = sharing.find(',', b);
        std::string v = sharing.substr(b, e == std::string::npos ? std::string::npos : e - b);
        while (!v.empty() && v.front() == ' ') v.erase(v.begin());
        while (!v.empty() && v.back() == ' ') v.pop_back();
        vals.push_back(v);
        if (e == std::string::npos) break;
        b = e + 1;
    }
    if (vals.size() != n && n % vals.size() != 0)
        throw std::invalid_argument("dsa.sharing: cannot expand " + std::to_string(vals.size()) +
                                    " values to " + std::to_string(n) + " sublayers");
    for (size_t i = 0; i < n; ++i) modes[i] = vals[i % vals.size()];
    for (auto& m : modes)
        if (m != "full" && m != "shared" && m != "off") throw std::invalid_argument("dsa.sharing: unknown mode '" + m + "'");
    return modes;
}
}  // namespace

ManifestCensus ManifestCensus::from_names(const std::vector<std::string>& names, int declared) {
    ManifestCensus c;
    int max_id = -1;
    std::vector<std::pair<int, std::string>> parsed;
    for (const auto& name : names) {
        if (starts(name, "mtp_layers.")) { c.has_mtp = true; continue; }
        if (!starts(name, "layers.")) continue;
        const size_t dot = name.find('.', 7);
        if (dot == std::string::npos) continue;
        char* end = nullptr;
        const long id = std::strtol(name.c_str() + 7, &end, 10);
        if (end != name.c_str() + dot || id < 0) continue;
        max_id = std::max(max_id, int(id));
        parsed.emplace_back(int(id), name.substr(dot + 1));
    }
    c.n_ids = std::max(declared, max_id + 1);
    c.layers.resize(size_t(c.n_ids));
    for (int i = 0; i < c.n_ids; ++i) c.layers[size_t(i)].id = i;
    for (const auto& [id, sub] : parsed) {
        LayerCensus& L = c.layers[size_t(id)];
        ++L.n_tensors;
        if (sub.find("conv1d") != std::string::npos) L.conv = true;
        if (starts(sub, "attention.wk.")) L.wk = true;
        if (sub.find("indexer") != std::string::npos) L.indexer = true;
        if (starts(sub, "gate.")) L.gate = true;
        if (sub == "router_biases") L.router_bias = true;
        if (starts(sub, "experts.")) L.experts = true;
        if (starts(sub, "shared_experts.")) L.shared = true;
        if (starts(sub, "feed_forward.") || starts(sub, "ffn.")) L.dense_ffn = true;  // fork model.py:259-262
    }
    if (c.has_mtp) c.mtp_expert_layer = 72;  // converter/convert.py layer_of(): MTP -> 72
    return c;
}

std::vector<PatternBlock> parse_hybrid_layer_pattern(const std::string& pattern, const std::string& sharing) {
    const std::vector<std::string> modes = expand_sharing(sharing, pattern);
    std::vector<PatternBlock> out;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'E' || ch == '-') {
            if (out.empty() || out.back().ffn)
                throw std::invalid_argument(std::string("hybrid_layer_pattern: FFN '") + ch + "' at " +
                                            std::to_string(i) + " without a preceding mixer");
            out.back().ffn = ch;
            out.back().ffn_sublayer = int(i);
            continue;
        }
        if (ch != 'M' && ch != '*')
            throw std::invalid_argument(std::string("hybrid_layer_pattern: unexpected '") + ch + "' at " + std::to_string(i));
        PatternBlock b;
        b.mixer_sublayer = int(i);
        b.mixer = ch == 'M' ? MixerKind::Gdp : MixerKind::Dsa;
        b.sharing = modes[i];
        out.push_back(b);
    }
    return out;
}

LayerSchedule schedule_from_manifest(const ManifestCensus& c, const std::string& sharing, bool allow_unknown) {
    LayerSchedule s;
    s.n_sublayers = c.n_ids;
    s.roles.assign(size_t(c.n_ids), SublayerRole::Empty);
    s.block_of.assign(size_t(c.n_ids), -1);
    std::string mixer_chars(size_t(c.n_ids), '.');
    for (int id = 0; id < c.n_ids; ++id) {
        const LayerCensus& L = c.layers[size_t(id)];
        const MixerKind mk = L.mixer();
        if (mk == MixerKind::Gdp) mixer_chars[size_t(id)] = 'M';
        if (mk == MixerKind::Dsa) mixer_chars[size_t(id)] = '*';
    }
    const std::vector<std::string> modes = expand_sharing(sharing, mixer_chars);

    for (int id = 0; id < c.n_ids; ++id) {
        const LayerCensus& L = c.layers[size_t(id)];
        Block* cur = s.blocks.empty() ? nullptr : &s.blocks.back();
        if (L.n_tensors == 0) {
            // An empty id right after a MoE block whose tensors sit on the mixer id is
            // that block's 'E' sublayer.
            if (cur && cur->ffn == FfnKind::Moe && cur->ffn_sublayer < 0 && cur->ffn_tensor_id == cur->mixer_id &&
                id == cur->mixer_id + 1) {
                cur->ffn_sublayer = id;
                s.roles[size_t(id)] = SublayerRole::MoeFfn;
                s.block_of[size_t(id)] = cur->index;
            }
            continue;
        }
        const MixerKind mk = L.mixer();
        if (mk != MixerKind::None) {
            Block b;
            b.index = int(s.blocks.size());
            b.mixer_id = id;
            b.mixer = mk;
            b.sharing = modes[size_t(id)];
            if (L.moe()) { b.ffn = FfnKind::Moe; b.ffn_tensor_id = id; }
            else if (L.dense_ffn) { b.ffn = FfnKind::Dense; b.ffn_tensor_id = id; }
            s.roles[size_t(id)] = mk == MixerKind::Gdp ? SublayerRole::GdpMixer : SublayerRole::DsaMixer;
            s.block_of[size_t(id)] = b.index;
            s.blocks.push_back(b);
            continue;
        }
        if (L.dense_ffn || L.moe()) {
            if (!cur || cur->ffn_sublayer >= 0 || (cur->ffn != FfnKind::None && cur->ffn_tensor_id != cur->mixer_id))
                throw std::runtime_error("schedule: FFN tensors at layer " + std::to_string(id) +
                                         " but no preceding mixer block without an FFN");
            if (cur->ffn != FfnKind::None)
                throw std::runtime_error("schedule: block at mixer " + std::to_string(cur->mixer_id) +
                                         " already has an FFN on its mixer id; second FFN at " + std::to_string(id));
            cur->ffn = L.moe() ? FfnKind::Moe : FfnKind::Dense;
            cur->ffn_sublayer = id;
            cur->ffn_tensor_id = id;
            s.roles[size_t(id)] = L.moe() ? SublayerRole::MoeFfn : SublayerRole::DenseFfn;
            s.block_of[size_t(id)] = cur->index;
            continue;
        }
        s.roles[size_t(id)] = SublayerRole::Unknown;
        if (!allow_unknown)
            throw std::runtime_error("schedule: layer " + std::to_string(id) + " has " + std::to_string(L.n_tensors) +
                                     " tensors but no recognized signature (conv1d / attention.wk / gate / feed_forward)");
        s.notes.push_back("layer " + std::to_string(id) + ": unknown role, skipped");
    }

    int last_indexer = -1;
    for (Block& b : s.blocks) {
        if (b.mixer == MixerKind::Gdp) b.gdp_slot = s.n_gdp++;
        if (b.mixer == MixerKind::Dsa) {
            b.dsa_slot = s.n_dsa++;
            b.has_indexer = b.sharing == "full";
            if (b.has_indexer) { b.indexer_slot = s.n_indexer++; last_indexer = b.index; }
            b.index_source = last_indexer;
            if (b.index_source < 0)
                throw std::runtime_error("schedule: DSA block at " + std::to_string(b.mixer_id) +
                                         " has no indexer of its own and none precedes it");
        }
        if (b.ffn == FfnKind::Moe) { b.moe_slot = s.n_moe++; s.moe_tensor_ids.push_back(b.ffn_tensor_id); }
        if (b.ffn == FfnKind::Dense) ++s.n_dense_ffn;
        if (b.ffn != FfnKind::None && b.ffn_sublayer < 0)
            s.notes.push_back("block " + std::to_string(b.index) + ": FFN tensors on the mixer id, no separate FFN sublayer");
    }
    for (int id = 0; id < c.n_ids; ++id) {
        if (c.layers[size_t(id)].n_tensors > 0) ++s.n_with_tensors;
        if (s.roles[size_t(id)] == SublayerRole::Empty) ++s.n_empty;
    }
    s.pattern.resize(size_t(c.n_ids));
    for (int id = 0; id < c.n_ids; ++id) s.pattern[size_t(id)] = role_char(s.roles[size_t(id)]);
    return s;
}

std::vector<std::string> reconcile(const LayerSchedule& s, const std::string& pattern, const std::string& sharing) {
    std::vector<std::string> mm;
    std::vector<PatternBlock> pb;
    try {
        pb = parse_hybrid_layer_pattern(pattern, sharing);
    } catch (const std::exception& e) {
        mm.push_back(std::string("pattern parse: ") + e.what());
        return mm;
    }
    if (int(pattern.size()) != s.n_sublayers)
        mm.push_back("pattern length " + std::to_string(pattern.size()) + " != manifest sublayer span " +
                     std::to_string(s.n_sublayers));
    if (pb.size() != s.blocks.size())
        mm.push_back("block count: pattern " + std::to_string(pb.size()) + " vs manifest " + std::to_string(s.blocks.size()));
    const size_t n = std::min(pb.size(), s.blocks.size());
    for (size_t i = 0; i < n; ++i) {
        const PatternBlock& p = pb[i];
        const Block& b = s.blocks[i];
        const std::string at = "block " + std::to_string(i) + ": ";
        if (p.mixer_sublayer != b.mixer_id)
            mm.push_back(at + "mixer id pattern " + std::to_string(p.mixer_sublayer) + " vs manifest " + std::to_string(b.mixer_id));
        if (p.mixer != b.mixer) mm.push_back(at + "mixer kind differs");
        const FfnKind pf = p.ffn == 'E' ? FfnKind::Moe : p.ffn == '-' ? FfnKind::Dense : FfnKind::None;
        if (pf != b.ffn) mm.push_back(at + "FFN kind differs (pattern '" + std::string(1, p.ffn ? p.ffn : '0') + "')");
        if (p.ffn && p.ffn_sublayer != b.ffn_sublayer)
            mm.push_back(at + "FFN sublayer pattern " + std::to_string(p.ffn_sublayer) + " vs manifest " + std::to_string(b.ffn_sublayer));
        if (b.mixer == MixerKind::Dsa && p.sharing != b.sharing)
            mm.push_back(at + "sharing mode " + p.sharing + " vs " + b.sharing);
    }
    for (size_t i = 0; i < pattern.size() && i < s.roles.size(); ++i) {
        const char want = pattern[i];
        const char got = role_char(s.roles[i]);
        if (want != got)
            mm.push_back("sublayer " + std::to_string(i) + ": pattern '" + std::string(1, want) + "' vs manifest role '" +
                         std::string(1, got) + "' (" + role_name(s.roles[i]) + ")");
    }
    return mm;
}

}  // namespace nemo
