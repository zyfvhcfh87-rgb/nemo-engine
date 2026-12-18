// Synthetic fixtures for tests/test_orchestrator.cpp. SYNTHETIC DATA ONLY: nothing here
// opens a checkpoint, manifest, params.json or tekken.json of the real model.
//
//  * write_synth_tekken(): a tekken.json in the real file's schema (config.pattern = the
//    n4-v6 pattern verbatim, 1000 special tokens, rank table starting with the 256 bytes)
//    with a tiny vocabulary, so NemoTokenizer + ChatTemplate run unmodified.
//  * write_synth_model(): dense.bin / experts.bin / manifest.json (converter/convert.py
//    layout: 64 B alignment, layer-major experts, the four tensors of one expert
//    contiguous, expert_ranges) + params.json, at small dims substituted consistently.
//    Layer structure = the real one: the fork's ML5 Nano pattern (72 sublayers, 40
//    blocks) with tensors placed as the manifest census found them: mixer + MoE tensors
//    under the mixer id, dense '-' FFNs under their own id, 'E' ids empty.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cpu_ops.hpp"
#include "core/sampler.hpp"

namespace synth {

// fork tests/models/mistral/test_mistral_large5.py:52-54 (ML5_NANO_PATTERN)
inline const char* kNanoPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += char(c);
        }
    }
    return o;
}

inline std::string base64(const std::string& in) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        uint32_t v = uint32_t(uint8_t(in[i])) << 16 | uint32_t(uint8_t(in[i + 1])) << 8 | uint8_t(in[i + 2]);
        out += T[v >> 18]; out += T[(v >> 12) & 63]; out += T[(v >> 6) & 63]; out += T[v & 63];
    }
    if (i + 1 == in.size()) {
        uint32_t v = uint32_t(uint8_t(in[i])) << 16;
        out += T[v >> 18]; out += T[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        uint32_t v = uint32_t(uint8_t(in[i])) << 16 | uint32_t(uint8_t(in[i + 1])) << 8;
        out += T[v >> 18]; out += T[(v >> 12) & 63]; out += T[(v >> 6) & 63]; out += '=';
    }
    return out;
}

// n4-v6 pre-tokenizer pattern, verbatim (src/tokenizer/nemo_tokenizer.cpp kPattern).
inline const char* kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))"
    R"(|\p{N}{1,2})"
    R"(| ?[^\s\p{L}\p{N}]+[\r\n/]*)"
    R"(|\s*[\r\n]+)"
    R"(|\s+(?!\S))"
    R"(|\s+)";

// Special-token ranks. 0..19: mistral-common Tekkenizer.DEPRECATED_SPECIAL_TOKENS (MC
// tokens/tokenizers/tekken.py:114-135). [THINK]=34/[/THINK]=35 and [MODEL_SETTINGS]=36:
// REPORT-tokenizer.md (read from the real tekken.json). [ARGS]=32, [CALL_ID]=33 and
// [/MODEL_SETTINGS]=37: assumed (MC tests/utils/special_tokens.py layout); the template
// looks every special up by name, so these ranks only matter for this fixture.
inline std::map<int, std::string> special_ranks() {
    return {{0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"}, {5, "[AVAILABLE_TOOLS]"},
            {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
            {10, "[IMG]"}, {11, "<pad>"}, {12, "[IMG_BREAK]"}, {13, "[IMG_END]"}, {14, "[PREFIX]"},
            {15, "[MIDDLE]"}, {16, "[SUFFIX]"}, {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"},
            {19, "[TOOL_CONTENT]"}, {32, "[ARGS]"}, {33, "[CALL_ID]"}, {34, "[THINK]"}, {35, "[/THINK]"},
            {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}};
}

// vocab: 1000 specials + 256 bytes + (n_ranks - 256) multi-byte tokens -> total 1000 + n_ranks.
inline void write_synth_tekken(const std::string& path, int n_ranks = 1048) {
    std::vector<std::string> vocab;
    for (int b = 0; b < 256; ++b) vocab.push_back(std::string(1, char(b)));
    std::set<std::string> seen(vocab.begin(), vocab.end());
    auto add = [&](const std::string& s) { if (int(vocab.size()) < n_ranks && seen.insert(s).second) vocab.push_back(s); };
    // A few whole words used by the chat tests, then their BPE building blocks, then fillers.
    for (const char* w : {"he", "ll", "llo", "hello", " w", "or", "orld", " world", "SY", "ST", "EM", "STEM", "SYSTEM",
                          "re", "as", "on", "ing", "\": ", "\"}", "{\"", "high", "low", "max", "ef", "fort", "_e"})
        add(w);
    for (char a = 'a'; a <= 'z'; ++a)
        for (char b = 'a'; b <= 'z'; ++b) add(std::string{a, b});
    for (char a = 'a'; a <= 'z'; ++a)
        for (char b = 'a'; b <= 'z'; ++b) add(std::string{' ', a, b});
    for (int i = 0; int(vocab.size()) < n_ranks; ++i) add("~fill" + std::to_string(i));
    std::ofstream f(path, std::ios::binary);
    f << "{\"config\": {\"pattern\": \"" << json_escape(kTekkenPattern) << "\", \"num_vocab_tokens\": " << 1000 + n_ranks
      << ", \"default_vocab_size\": " << 1000 + n_ranks << ", \"default_num_special_tokens\": 1000, \"version\": \"v15\"},\n";
    f << "\"vocab\": [";
    for (size_t r = 0; r < vocab.size(); ++r)
        f << (r ? ",\n" : "") << "{\"rank\": " << r << ", \"token_bytes\": \"" << base64(vocab[r]) << "\", \"token_str\": null}";
    f << "],\n\"special_tokens\": [";
    const auto sp = special_ranks();
    for (int r = 0; r < 1000; ++r) {
        auto it = sp.find(r);
        const std::string s = it != sp.end() ? it->second : "<SPECIAL_" + std::to_string(r) + ">";
        const bool ctl = !(s == "[THINK]" || s == "[/THINK]");
        f << (r ? ",\n" : "") << "{\"rank\": " << r << ", \"token_str\": \"" << json_escape(s) << "\", \"is_control\": " << (ctl ? "true" : "false") << "}";
    }
    f << "],\n\"image\": {\"image_patch_size\": 14, \"max_image_size\": 1540, \"spatial_merge_size\": 2}}\n";
}

// ------------------------------------------------------------------------------------
struct MiniDims {
    int D = 64, V = 2048, hidden_dim = 96, S = 3;
    int gH = 2, gDK = 16, gDV = 8, gNH = 3, gK = 4;
    int HQ = 2, HD = 128, HI = 2, DI = 32, topk = 6;
    int E = 16, topk_e = 4, latent = 32, ehidden = 64;
    float clamp = 16.f, max_forget = 0.25f, routed_scale = 3.16f;
    std::string sharing;  // dsa.sharing ("" = none)
    bool mtp = true;
    // MTP head as in the released checkpoint (params mtp: norm_strategy "megatron",
    // shortcut_moe true): + mtp_norm_e / mtp_norm_h and the MTP block's
    // shortcut_moe_pre_norm. false = the historical eagle / no-shortcut head (unchanged stream).
    bool mtp_real = false;
    // DSA attention projections wq/wk/wv/wo (quantize_attn_projections), metal-wiring:
    //   ""      BF16 (random normals)
    //   "f8"    F8_E4M3 codes + F32 qscale_weight [rows, cols/32] (pow2, OCP MXFP8 block)
    //           + a params.json quantization block
    //   "bf16q" BF16 holding exactly e4m3(code)*scale + the same qscale_weight + quantization
    //           block -> the loader quantizes back to the identical codes
    //   "bf16"  the same dequantized BF16 values, no scale tensors, no quantization block
    // All four draw the same random stream, so f8 / bf16q / bf16 describe the same weights.
    std::string fp8;
    bool gdp_lb = false;        // gdp.decay.lower_bound (false -> null)
    float gdp_lower_bound = 0.f;
    // Conditioning (metal-wiring, tests/test_metal_equiv.cpp): multiplies every residual-
    // update OUTPUT projection (GDP/DSA wo, dense/shared FFN w2, routed_expert_up_proj).
    // 1 = the historical random model, which is chaotic: 1e-6 relative noise on one matmul
    // grows to O(1) logit differences over 40 layers. < 1 makes each block a small update
    // on a persistent residual (with a small max_forget), like a trained network.
    float out_gain = 1.f;
    // Vision tower (vision round): vis_layers > 0 also writes a Pixtral-style image encoder
    // (vision_encoder.*, pre_mm_projector_norm, patch_merger, vision_language_adapter; the
    // released checkpoint's names and layouts) AFTER every text tensor and expert, from the
    // same random stream continued -- so the text model (dense.bin prefix, experts.bin) is
    // byte-identical to the vis_layers = 0 model -- plus the params.json vision_encoder block.
    int vis_layers = 0, vis_hidden = 64, vis_heads = 4, vis_inter = 128;
    int vis_patch = 14, vis_merge = 2, vis_image = 1540;
    bool vis_pre_norm = true;
};

class Writer {
public:
    explicit Writer(uint64_t seed) : rng_(seed) {}
    struct Ent { std::string f; uint64_t off, n; std::string dt; std::vector<int64_t> shape; std::string role; int layer; int expert; };

    float normal() {
        double u1 = rng_.uniform(), u2 = rng_.uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    uint64_t next() { return rng_.next(); }
    float uni() { return float(rng_.uniform()); }

    void bf16(const std::string& name, std::vector<int64_t> shape, std::function<float()> gen, int layer) {
        size_t n = 1;
        for (auto s : shape) n *= size_t(s);
        std::string b(n * 2, '\0');
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = nemo::ref::f32_to_bf16(gen());
            b[2 * i] = char(h & 0xFF);
            b[2 * i + 1] = char(h >> 8);
        }
        put("dense", name, "BF16", shape, b, layer, -1);
    }
    // A [rows, cols] projection in one of MiniDims::fp8's encodings (cols % 32 == 0).
    void proj(const std::string& name, std::vector<int64_t> shape, std::function<float()> gen, int layer,
              const std::string& mode) {
        if (mode.empty()) return bf16(name, shape, gen, layer);
        const int64_t R = shape[0], C = shape[1], NB = C / 32;
        if (C % 32) throw std::invalid_argument("synth: FP8 projection cols % 32 != 0");
        std::vector<uint8_t> codes(size_t(R * C));
        std::vector<float> sc(size_t(R * NB));
        float x[32];
        for (int64_t r = 0; r < R; ++r)
            for (int64_t b = 0; b < NB; ++b) {
                for (int j = 0; j < 32; ++j) x[j] = gen();
                sc[size_t(r * NB + b)] = nemo::ref::quantize_group(x, 32, codes.data() + r * C + b * 32);
            }
        const std::string base = name.substr(0, name.size() - 6);   // strip "weight"
        if (mode == "f8") {
            put("dense", name, "F8_E4M3", shape, std::string(codes.begin(), codes.end()), layer, -1);
        } else {
            std::string bb(size_t(R * C) * 2, '\0');
            for (int64_t i = 0; i < R * C; ++i) {
                const float v = nemo::ref::fp8_e4m3_decode(codes[size_t(i)]) * sc[size_t(i / C * NB + (i % C) / 32)];
                const uint16_t h = nemo::ref::f32_to_bf16(v);
                if (nemo::ref::bf16_to_f32(h) != v) throw std::logic_error("synth: dequantized FP8 value not bf16-exact");
                bb[size_t(2 * i)] = char(h & 0xFF);
                bb[size_t(2 * i + 1)] = char(h >> 8);
            }
            put("dense", name, "BF16", shape, bb, layer, -1);
        }
        if (mode == "f8" || mode == "bf16q") {
            std::string sb(sc.size() * 4, '\0');
            std::memcpy(&sb[0], sc.data(), sb.size());
            put("dense", base + "qscale_weight", "F32", {R, NB}, sb, layer, -1);
        }
    }
    void f32(const std::string& name, std::vector<int64_t> shape, std::function<float()> gen, int layer) {
        size_t n = 1;
        for (auto s : shape) n *= size_t(s);
        std::string b(n * 4, '\0');
        for (size_t i = 0; i < n; ++i) { float v = gen(); std::memcpy(&b[4 * i], &v, 4); }
        put("dense", name, "F32", shape, b, layer, -1);
    }
    void u8(const std::string& name, std::vector<int64_t> shape, std::function<uint8_t()> gen, int layer, int expert,
            const std::string& role) {
        size_t n = 1;
        for (auto s : shape) n *= size_t(s);
        std::string b(n, '\0');
        for (size_t i = 0; i < n; ++i) b[i] = char(gen());
        put("experts", name, "U8", shape, b, layer, expert, role);
        auto& r = ranges_[layer][expert];
        if (r.second == 0) r.first = ents_.back().off;
        r.second = cur_["experts"] - r.first;
    }
    void save(const std::string& dir) {
        std::ofstream d(dir + "/dense.bin", std::ios::binary), x(dir + "/experts.bin", std::ios::binary);
        d << buf_["dense"];
        x << buf_["experts"];
        std::ofstream m(dir + "/manifest.json");
        m << "{\"format\": \"nemo-weights-v1\", \"model\": \"SYNTHETIC-mini\", \"align\": 64, "
             "\"files\": {\"dense\": \"dense.bin\", \"experts\": \"experts.bin\"},\n\"tensors\": {";
        for (size_t i = 0; i < ents_.size(); ++i) {
            const Ent& e = ents_[i];
            m << (i ? ",\n" : "") << "\"" << names_[i] << "\": {\"f\": \"" << e.f << "\", \"off\": " << e.off << ", \"n\": " << e.n
              << ", \"dt\": \"" << e.dt << "\", \"shape\": [";
            for (size_t k = 0; k < e.shape.size(); ++k) m << (k ? ", " : "") << e.shape[k];
            m << "], \"role\": \"" << e.role << "\", \"layer\": " << e.layer << ", \"expert\": ";
            if (e.expert < 0) m << "null"; else m << e.expert;
            m << "}";
        }
        m << "},\n\"expert_ranges\": {";
        bool fl = true;
        for (const auto& [lay, ex] : ranges_) {
            m << (fl ? "" : ", ") << "\"" << lay << "\": {";
            fl = false;
            bool fe = true;
            for (const auto& [e, r] : ex) {
                m << (fe ? "" : ", ") << "\"" << e << "\": {\"off\": " << r.first << ", \"n\": " << r.second << "}";
                fe = false;
            }
            m << "}";
        }
        m << "}}\n";
    }
    size_t n_tensors() const { return ents_.size(); }
    uint64_t bytes(const std::string& f) { return cur_[f]; }

private:
    void put(const std::string& f, const std::string& name, const std::string& dt, std::vector<int64_t> shape,
             const std::string& bytes, int layer, int expert, const std::string& role = "dense") {
        uint64_t& c = cur_[f];
        std::string& b = buf_[f];
        while (c % 64) { b.push_back('\0'); ++c; }
        ents_.push_back(Ent{f, c, bytes.size(), dt, shape, role, layer, expert});
        names_.push_back(name);
        b += bytes;
        c += bytes.size();
    }
    nemo::Rng rng_;
    std::map<std::string, uint64_t> cur_;
    std::map<std::string, std::string> buf_;
    std::vector<Ent> ents_;
    std::vector<std::string> names_;
    std::map<int, std::map<int, std::pair<uint64_t, uint64_t>>> ranges_;
};

inline std::string params_json(const MiniDims& d) {
    std::ostringstream o;
    o << "{\"dim\": " << d.D << ", \"n_layers\": 72, \"vocab_size\": " << d.V << ", \"hidden_dim\": " << d.hidden_dim
      << ", \"norm_eps\": 1e-05, \"max_seq_len\": 1048576, \"tied_embeddings\": false, \"hybrid_layer_pattern\": \"" << kNanoPattern
      << "\", \"squared_relu_tanh_clamp_scale\": " << d.clamp << ", \"n_heads\": " << d.HQ << ", \"n_kv_heads\": 1, \"head_dim\": " << d.HD
      << ", \"layer_naming_convention\": \"megatron\", \"ffn_type\": \"squared_relu\", \"nope\": \"nope\""
      << ", \"gdp\": {\"n_qk_heads\": " << d.gH << ", \"n_v_heads\": " << d.gH << ", \"qk_head_dim\": " << d.gDK << ", \"v_head_dim\": " << d.gDV
      << ", \"num_householder\": " << d.gNH << ", \"conv_kernel_size\": " << d.gK
      << ", \"output_gate\": \"mamba2\", \"decay\": {\"activation\": \"softplus\", \"lower_bound\": "
      << (d.gdp_lb ? std::to_string(d.gdp_lower_bound) : std::string("null")) << "}}"
      << ", \"residual\": {\"wide_residual\": {\"num_residuals\": " << d.S << ", \"retention\": {\"max_forget\": " << d.max_forget << "}}}"
      << ", \"moe\": {\"num_experts\": " << d.E << ", \"num_experts_per_tok\": " << d.topk_e << ", \"expert_hidden_dim\": " << d.ehidden
      << ", \"expert_latent_dim\": " << d.latent << ", \"num_shared_experts\": 1, \"routed_scale\": " << d.routed_scale
      << ", \"router_bias_space\": \"score\", \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"shortcut_moe_pos1\": true, \"expert_latent_rms_norm\": true}"
      << ", \"dsa\": {\"topk\": " << d.topk << ", \"n_heads\": " << d.HI << ", \"head_dim\": " << d.DI << ", \"norm_eps\": 1e-06"
      << (d.sharing.empty() ? std::string() : ", \"sharing\": \"" + d.sharing + "\"") << "}";
    if (d.fp8 == "f8" || d.fp8 == "bf16q")
        o << ", \"quantization\": {\"qformat_weight\": \"fp8_e4m3\", \"qscheme_weight\": \"BLOCK\", \"block_size_out\": 1"
             ", \"block_size_in\": 32, \"use_ue8m0_for_qscales\": true}";
    if (d.mtp)
        o << ", \"mtp\": {\"n_layers\": 1, \"depth\": 3, \"is_moe\": true, \"shortcut_moe\": "
          << (d.mtp_real ? "true, \"norm_strategy\": \"megatron\"" : "false, \"norm_strategy\": \"eagle\"")
          << ", \"dsa\": {\"topk\": " << d.topk << ", \"n_heads\": " << d.HI << ", \"head_dim\": " << d.DI << "}}";
    if (d.vis_layers > 0)
        o << ", \"vision_encoder\": {\"hidden_size\": " << d.vis_hidden << ", \"num_channels\": 3, \"max_image_size\": " << d.vis_image
          << ", \"patch_size\": " << d.vis_patch << ", \"rope_theta\": 10000.0, \"intermediate_size\": " << d.vis_inter
          << ", \"num_hidden_layers\": " << d.vis_layers << ", \"num_attention_heads\": " << d.vis_heads
          << ", \"image_size\": " << d.vis_image << ", \"spatial_merge_size\": " << d.vis_merge
          << ", \"add_pre_mm_projector_layer_norm\": " << (d.vis_pre_norm ? "true" : "false")
          << ", \"mm_projector_id\": \"patch_merge\", \"adapter_bias\": false, \"projector_gelu_tanh_approximate\": true"
          << ", \"image_token_id\": 10, \"image_break_token_id\": 12, \"image_end_token_id\": 13}";
    o << "}\n";
    return o.str();
}

// The vision tower tensors (MiniDims::vis_*), real checkpoint names. Scales keep a random
// tower well conditioned: unit-variance projections of normed inputs, half-gain residual updates.
inline void write_vision(Writer& w, const MiniDims& d) {
    const int H = d.vis_hidden, I = d.vis_inter, P = d.vis_patch, s2 = d.vis_merge * d.vis_merge, T = d.D;
    auto rn = [&](float s) { return [&w, s] { return w.normal() * s; }; };
    auto near1 = [&] { return 1.f + 0.1f * w.normal(); };
    const float sH = 1.f / std::sqrt(float(H));
    w.bf16("patch_merger.merging_layer.weight", {H, int64_t(s2) * H}, rn(1.f / std::sqrt(float(s2 * H))), -1);
    if (d.vis_pre_norm) w.bf16("pre_mm_projector_norm.weight", {H}, near1, -1);
    w.bf16("vision_encoder.patch_conv.weight", {H, 3, P, P}, rn(1.f / std::sqrt(float(3 * P * P))), -1);
    w.bf16("vision_encoder.ln_pre.weight", {H}, near1, -1);
    for (int l = 0; l < d.vis_layers; ++l) {
        const std::string b = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        w.bf16(b + "attention.wk.weight", {H, H}, rn(sH), -1);
        w.bf16(b + "attention.wo.weight", {H, H}, rn(0.5f * sH), -1);
        w.bf16(b + "attention.wq.weight", {H, H}, rn(sH), -1);
        w.bf16(b + "attention.wv.weight", {H, H}, rn(sH), -1);
        w.bf16(b + "attention_norm.weight", {H}, near1, -1);
        w.bf16(b + "feed_forward.w1.weight", {I, H}, rn(sH), -1);
        w.bf16(b + "feed_forward.w2.weight", {H, I}, rn(0.5f / std::sqrt(float(I))), -1);
        w.bf16(b + "feed_forward.w3.weight", {I, H}, rn(sH), -1);
        w.bf16(b + "ffn_norm.weight", {H}, near1, -1);
    }
    w.bf16("vision_language_adapter.w_in.weight", {T, H}, rn(sH), -1);
    w.bf16("vision_language_adapter.w_out.weight", {T, T}, rn(1.f / std::sqrt(float(T))), -1);
}

// Returns the number of tensors written.
inline size_t write_synth_model(const std::string& dir, const MiniDims& d, uint64_t seed) {
    Writer w(seed);
    const int D = d.D, S = d.S;
    auto rn = [&](float s) { return [&w, s] { return w.normal() * s; }; };
    auto near1 = [&] { return 1.f + 0.1f * w.normal(); };
    auto conn = [&](const std::string& pre, int layer) {
        w.f32(pre + ".reader.read_logit", {S}, rn(1.f), layer);
        w.f32(pre + ".writer.write_logit", {S}, rn(1.f), layer);
        w.f32(pre + ".writer.discount.retention_logit", {S}, rn(1.f), layer);
    };
    const float sD = 1.f / std::sqrt(float(D));
    auto dsa = [&](const std::string& a, int layer) {
        w.proj(a + "wq.weight", {d.HQ * d.HD, D}, rn(sD), layer, d.fp8);
        w.proj(a + "wk.weight", {d.HD, D}, rn(sD), layer, d.fp8);
        w.proj(a + "wv.weight", {d.HD, D}, rn(sD), layer, d.fp8);
        w.proj(a + "wo.weight", {D, d.HQ * d.HD}, rn(d.out_gain / std::sqrt(float(d.HQ * d.HD))), layer, d.fp8);
        const std::string ix = a + "indexer.";
        w.bf16(ix + "q_input_norm.weight", {D}, near1, layer);
        w.bf16(ix + "q_input_norm.bias", {D}, rn(0.05f), layer);
        w.bf16(ix + "wq_b.weight", {d.HI * d.DI, D}, rn(sD), layer);
        w.bf16(ix + "wk.weight", {d.DI, D}, rn(sD), layer);
        w.bf16(ix + "weights_proj.weight", {d.HI, D}, rn(sD), layer);
        w.bf16(ix + "k_norm.weight", {d.DI}, near1, layer);
        w.bf16(ix + "k_norm.bias", {d.DI}, rn(0.05f), layer);
    };
    auto experts = [&](const std::string& l, int layer, const std::string& role) {
        for (int e = 0; e < d.E; ++e) {
            const std::string p = l + "experts." + std::to_string(e) + ".";
            auto nib = [&] { return uint8_t(w.next() & 0xFF); };
            auto scl = [&] { return uint8_t(122 + (w.next() % 4)); };  // 2^-5 .. 2^-2
            w.u8(p + "w1.weight", {d.ehidden, d.latent / 2}, nib, layer, e, role);
            w.u8(p + "w1.weight_scale", {d.ehidden, d.latent / 32}, scl, layer, e, role);
            w.u8(p + "w2.weight", {d.latent, d.ehidden / 2}, nib, layer, e, role);
            w.u8(p + "w2.weight_scale", {d.latent, d.ehidden / 32}, scl, layer, e, role);
        }
    };
    auto moe = [&](const std::string& l, int layer) {
        w.bf16(l + "gate.weight", {d.E, D}, rn(sD * 2.f), layer);
        w.f32(l + "router_biases", {d.E}, rn(0.01f), layer);
        w.bf16(l + "routed_expert_down_proj.weight", {d.latent, D}, rn(sD), layer);
        w.bf16(l + "routed_expert_norm.weight", {d.latent}, near1, layer);
        w.bf16(l + "routed_expert_up_proj.weight", {D, d.latent}, rn(d.out_gain / std::sqrt(float(d.latent))), layer);
        w.bf16(l + "shared_experts.w1.weight", {d.ehidden, D}, rn(sD), layer);
        w.bf16(l + "shared_experts.w2.weight", {D, d.ehidden}, rn(d.out_gain * 0.5f / std::sqrt(float(d.ehidden))), layer);
    };

    // Dense tensors are written top-level first, then layer-major (converter order).
    w.bf16("tok_embeddings.weight", {d.V, D}, rn(1.f), -1);
    w.bf16("norm.weight", {D}, near1, -1);
    w.bf16("output.weight", {d.V, D}, rn(2.f * sD), -1);
    w.f32("wide_residual_readout.read_logit", {S}, rn(1.f), -1);
    if (d.mtp) {
        w.bf16("mtp_linear.weight", {D, 2 * D}, rn(1.f / std::sqrt(float(2 * D))), -1);
        w.bf16("mtp_norm.weight", {D}, near1, -1);
        if (d.mtp_real) {
            w.bf16("mtp_norm_e.weight", {D}, near1, -1);
            w.bf16("mtp_norm_h.weight", {D}, near1, -1);
        }
    }
    const std::string pat = kNanoPattern;
    for (int i = 0; i < int(pat.size()); ++i) {
        const char c = pat[size_t(i)];
        const std::string L = "layers." + std::to_string(i) + ".";
        if (c == 'M' || c == '*') {
            w.bf16(L + "attention_norm.weight", {D}, near1, i);
            conn(L + "attention_connection", i);
            const std::string a = L + "attention.";
            if (c == 'M') {
                const int cq = d.gH * d.gDK, ck = d.gH * d.gNH * d.gDK, cv = d.gH * d.gNH * d.gDV;
                w.bf16(a + "wq.weight", {cq, D}, rn(sD), i);
                w.bf16(a + "wk.weight", {ck, D}, rn(sD), i);
                w.bf16(a + "wv.weight", {cv, D}, rn(sD), i);
                w.bf16(a + "w_beta.weight", {d.gH * d.gNH, D}, rn(sD), i);
                w.bf16(a + "w_decay.weight", {d.gH, D}, rn(sD), i);
                w.bf16(a + "wo_gate.weight", {d.gH * d.gDV, D}, rn(sD), i);
                w.bf16(a + "wo.weight", {D, d.gH * d.gDV}, rn(d.out_gain / std::sqrt(float(d.gH * d.gDV))), i);
                w.bf16(a + "q_conv1d.weight", {cq, 1, d.gK}, rn(0.5f), i);
                w.bf16(a + "k_conv1d.weight", {ck, 1, d.gK}, rn(0.5f), i);
                w.bf16(a + "v_conv1d.weight", {cv, 1, d.gK}, rn(0.5f), i);
                w.f32(a + "decay.A_log", {d.gH}, [&] { return std::log(1.f + 15.f * w.uni()); }, i);
                w.f32(a + "decay.dt_bias", {d.gH}, [&] { return -3.f + 0.5f * w.normal(); }, i);
                w.bf16(a + "o_norm.weight", {d.gH * d.gDV}, near1, i);
            } else {
                dsa(a, i);
            }
            const char nx = i + 1 < int(pat.size()) ? pat[size_t(i + 1)] : 0;
            if (nx == 'E') {  // MoE tensors live under the MIXER id (fork "Type #2" fused block)
                w.bf16(L + "ffn_norm.weight", {D}, near1, i);
                conn(L + "ffn_connection", i);
                w.bf16(L + "shortcut_moe_pre_norm.weight", {D}, near1, i);
                w.f32(L + "shortcut_moe_reader.read_logit", {S}, rn(1.f), i);
                moe(L, i);
            }
        } else if (c == '-') {  // standalone dense FFN under its own id
            w.bf16(L + "ffn_norm.weight", {D}, near1, i);
            conn(L + "ffn_connection", i);
            w.bf16(L + "ffn.ffn.w1.weight", {d.hidden_dim, D}, rn(sD), i);
            w.bf16(L + "ffn.ffn.w2.weight", {D, d.hidden_dim}, rn(d.out_gain * 0.5f / std::sqrt(float(d.hidden_dim))), i);
        }
        // 'E': no tensors under this id
    }
    if (d.mtp) {
        const std::string l = "mtp_layers.0.";
        w.bf16(l + "attention_norm.weight", {D}, near1, 72);
        dsa(l + "attention.", 72);
        w.bf16(l + "ffn_norm.weight", {D}, near1, 72);
        if (d.mtp_real) w.bf16(l + "shortcut_moe_pre_norm.weight", {D}, near1, 72);
        moe(l, 72);
    }
    // Routed experts (experts.bin): layer-major, expert-major, 4 tensors contiguous.
    for (int i = 0; i < int(pat.size()); ++i)
        if ((pat[size_t(i)] == 'M' || pat[size_t(i)] == '*') && i + 1 < int(pat.size()) && pat[size_t(i + 1)] == 'E')
            experts("layers." + std::to_string(i) + ".", i, "expert");
    if (d.mtp) experts("mtp_layers.0.", 72, "mtp_expert");
    if (d.vis_layers > 0) write_vision(w, d);

    w.save(dir);
    std::ofstream(dir + "/params.json") << params_json(d);
    return w.n_tensors();
}

}  // namespace synth
