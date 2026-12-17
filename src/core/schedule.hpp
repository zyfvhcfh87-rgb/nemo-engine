// Layer schedule for the hybrid GDP/DSA/MoE stack, built from MANIFEST PRESENCE and
// cross-checked against params.hybrid_layer_pattern.
//
// Why presence first (docs/design-notes.md section 1, REPORT-gdp.md section 6.7): the
// declared n_layers = 72 counts SUBLAYERS. The manifest materializes 44 layer ids:
// 32 GDP mixers (conv1d), 8 DSA mixers (attention.wk, no conv1d), and 4 others; 28 ids
// hold zero tensors. A naive "one layer per id" or "40 DSA" reading is wrong, so the
// manifest decides what exists and the pattern only has to agree with it.
//
// Pattern semantics (fork: vllm/transformers_utils/configs/mistral.py parse of
// hybrid_layer_pattern; reproduced by kernels/dsa/dsa_ref.py layer_plan): one char per
// sublayer. Mixers: 'M' = GDP, '*' = DSA. FFNs: 'E' = routed MoE, '-' = dense FFN; an
// FFN belongs to the closest preceding mixer (one FFN per block at most). A block is a
// mixer plus its optional FFN.
//
// Where a block's FFN tensors live is NOT assumed: the reconciler looks at the FFN
// sublayer's own id first, then at the mixer's id, and records which one holds them
// (Block::ffn_tensor_id). With the manifest census this resolves to: MoE tensors
// (gate.weight, router_biases, shared_experts, experts) under the MIXER id (so 'E' ids
// are empty), dense-FFN tensors under their own id (the 4 "other" ids).
//
// dsa.sharing (fork configs/mistral.py:618-634, REPORT-dsa.md section 2): comma list of
// full/shared/off, one per sublayer (or a repeating unit). A DSA block runs its own
// indexer iff its mode is "full"; otherwise it reuses the top-k indices written by the
// closest preceding indexer block in the same forward pass. Empty = every DSA block full.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

enum class MixerKind : uint8_t { None, Gdp, Dsa };
enum class FfnKind : uint8_t { None, Moe, Dense };
enum class SublayerRole : uint8_t {
    Empty,      // no tensors, no role in the pattern
    GdpMixer,
    DsaMixer,
    MoeFfn,     // 'E' sublayer (tensors may live under the mixer id)
    DenseFfn,   // '-' sublayer
    Unknown,    // tensors present but no recognized signature
};
const char* role_name(SublayerRole r);
char role_char(SublayerRole r);  // M * E - . ?

// Presence facts for one `layers.<id>.` prefix.
struct LayerCensus {
    int id = -1;
    int n_tensors = 0;
    bool conv = false;        // *conv1d*                 -> GDP mixer
    bool wk = false;          // attention.wk.*           (GDP also has wk)
    bool indexer = false;     // attention.indexer.* / *indexer*
    bool gate = false;        // gate.weight              -> MoE router
    bool router_bias = false; // router_biases
    bool experts = false;     // experts.<e>.*
    bool shared = false;      // shared_experts.*
    bool dense_ffn = false;   // ffn.ffn.* / feed_forward.*
    MixerKind mixer() const {
        if (conv) return MixerKind::Gdp;
        if (wk) return MixerKind::Dsa;
        return MixerKind::None;
    }
    bool moe() const { return gate || router_bias || experts; }
};

struct ManifestCensus {
    int n_ids = 0;                       // max(declared sublayers, max id + 1)
    std::vector<LayerCensus> layers;     // [n_ids]
    bool has_mtp = false;                // mtp_layers.* present
    int mtp_expert_layer = -1;           // expert_ranges layer id of MTP experts (72 by converter)
    // names: every tensor key of the manifest.
    static ManifestCensus from_names(const std::vector<std::string>& names, int declared_sublayers);
};

struct Block {
    int index = -1;              // execution order
    int mixer_id = -1;           // sublayer id of the mixer (holds its tensors)
    MixerKind mixer = MixerKind::None;
    FfnKind ffn = FfnKind::None;
    int ffn_sublayer = -1;       // pattern position of the FFN sublayer (-1: none / unknown)
    int ffn_tensor_id = -1;      // layer id whose tensors implement the FFN
    // state slots (ordinal among blocks of that kind)
    int gdp_slot = -1;           // GdpStateStore layer
    int dsa_slot = -1;           // KVCache layer
    int indexer_slot = -1;       // IndexerCache layer (only blocks with their own indexer)
    int moe_slot = -1;           // ordinal among MoE blocks
    std::string sharing = "";    // DSA: full / shared / off
    bool has_indexer = false;    // DSA: runs its own indexer
    int index_source = -1;       // DSA: block whose indexer feeds this block's top-k
};

struct LayerSchedule {
    int n_sublayers = 0;
    std::string pattern;                       // as reconstructed from roles (M * E - .)
    std::vector<Block> blocks;
    std::vector<SublayerRole> roles;           // [n_sublayers]
    std::vector<int> block_of;                 // [n_sublayers] -> block index or -1
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense_ffn = 0, n_indexer = 0, n_empty = 0, n_with_tensors = 0;
    std::vector<int> moe_tensor_ids;           // execution order (ArenaConfig::moe_layers)
    std::vector<std::string> notes;            // non-fatal observations
};

// Fork-semantics pattern parse (no manifest): one entry per block.
struct PatternBlock {
    int mixer_sublayer = -1;
    MixerKind mixer = MixerKind::None;
    char ffn = 0;               // 0, 'E' or '-'
    int ffn_sublayer = -1;
    std::string sharing;        // resolved mode at the mixer position
};
// Throws std::invalid_argument on an unknown char, an FFN without a preceding mixer, two
// FFNs in one block, or a sharing list that does not expand to the pattern length.
std::vector<PatternBlock> parse_hybrid_layer_pattern(const std::string& pattern, const std::string& sharing);

// Presence-only schedule: mixers from signatures, MoE from router tensors on the mixer
// id, non-mixer ids with dense-FFN tensors attached to the preceding block, empty ids
// following a MoE block recorded as that block's 'E' sublayer. Throws on Unknown ids
// (tensors with no recognized signature) unless allow_unknown.
LayerSchedule schedule_from_manifest(const ManifestCensus& c, const std::string& sharing = "",
                                     bool allow_unknown = false);

// Compares a presence schedule with the pattern. Returns human-readable mismatches
// (empty = agree): block count, mixer ids/kinds, FFN kinds and sublayer positions,
// every sublayer role vs its pattern char.
std::vector<std::string> reconcile(const LayerSchedule& s, const std::string& pattern,
                                   const std::string& sharing = "");

}  // namespace nemo
