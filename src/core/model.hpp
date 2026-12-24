// NemoModel: the decode orchestrator. Wires WeightStore + LayerSchedule + router/arena +
// KV/indexer/GDP caches + the per-op reference math into one prefill / decode / verify
// loop, plus the MTP self-speculative session.
//
// =====================================================================================
// Wiring (one forward over a chunk of n tokens at positions [p0, p0+n) of one slot)
// =====================================================================================
//   tokens -> tok_embeddings -> S residual streams (fp32 copies)          model.py:796-798
//   for each block b of the schedule (mixer id m, FFN tensor id f):
//     x_in  = attention_norm(bf16(read(attention_connection.reader)))   model.py:415-445
//     sc    = shortcut_moe_pre_norm(bf16(read(shortcut_moe_reader)))     (MoE blocks; pre-mixer)
//     mixer:  GDP  -> GdpStateStore(slot, gdp_slot)                      gdp_ref.gdp_core
//             DSA  -> KVCache/IndexerCache(slot, dsa_slot/indexer_slot), top-k shared
//                     from the block's index_source within this forward  dsa_ref.dsa_core
//     streams = write(attention_connection.writer, mixer_out)            wide_residual.py:473-484
//     FFN:    x_ffn = ffn_norm(bf16(read(ffn_connection.reader)))         model.py:549-588
//             dense: w2(act(w1 x_ffn))
//             MoE:   router(gate . sc) -> top-k (router.hpp), latent experts via the ARENA,
//                    routed_expert_up_proj(routed_expert_norm(sum c_i E_i(down_proj sc)))
//                    + shared_experts(x_ffn)                              moe.py:431-453
//     streams = write(ffn_connection.writer, u)
//   h = norm(bf16(read(wide_residual_readout))); logits = output . h      model.py:762-768
//
// =====================================================================================
// Expert pipelining (compute layer N while prefetching N+1's experts)
// =====================================================================================
//   At MoE block N, as soon as the router of N has run on the chunk's shortcut inputs:
//     1. PREDICT: apply the NEXT MoE block's router (its gate.weight + router_biases) to
//        the current shortcut input sc (MacSeek lookahead; sc is the best available
//        proxy for N+1's shortcut input, which does not exist yet).
//     2. PREFETCH: arena.prefetch(next_moe_layer, union of predicted ids). With an async
//        reader (ThreadedPreadReader) this returns immediately; the reads run on IO
//        threads while step 3 computes.
//     3. COMPUTE N: experts in ascending id order; each is fetch(pin) -> apply to every
//        chunk token that selected it -> release. Only one expert is pinned at a time,
//        so the arena never needs more than 1 slot + the prefetch set, and a prefetch can
//        never evict an expert that is being computed (pinned).
//   So for every MoE layer except the first, the arena sees prefetch(N+1) strictly
//   before fetch(N+1); predicted experts that were right become prefetch hits.
//   Accumulation order per token is fixed (ascending expert id), so a token's output
//   never depends on which other tokens share its chunk.
//
// =====================================================================================
// Chunked prefill
// =====================================================================================
//   prefill() splits the prompt with chunk_ranges(chunk = EngineConfig::prefill_chunk)
//   and runs whole-model forwards chunk by chunk (layer-major within a chunk). GDP state
//   carries across chunks (proven bit-exact by kernels/gdp tests), DSA appends the
//   chunk's K/V + indexer rows then attends causally over the cached prefix. Every
//   per-token op is position-local, so chunk size changes no bit of any logit (tested).
//
// =====================================================================================
// Cache invariant (shared with mtp.hpp)
// =====================================================================================
//   pos(slot) = number of forwarded tokens = KV/indexer length. decode_step(slot, tok)
//   forwards one token at pos(slot). verify forwards [tok, d_1..d_n]; rollback is
//   truncate(slot, len) on KV + indexer and a GDP snapshot/restore + re-forward.
//   Prefix checkpoints (EngineConfig::prefix_checkpoints) are GDP copies at earlier positions
//   of a slot, valid while the slot is not truncated below them (prefix_checkpoint_* below).
//
//   GDP store slots: [0, n) live, [n, 2n) verify scratch (snapshot_gdp), then n * N
//   prefix-checkpoint slots (slot s, record i at 2n + s*N + i), then the n prefix-snapshot
//   slots of EngineConfig::gdp_prefix_bank ((2 + N) * n + s).
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/arena.hpp"
#include "core/backend.hpp"
#include "core/cpu_ops.hpp"
#include "core/kvcache.hpp"
#include "core/mtp.hpp"
#include "core/page_arena.hpp"
#include "core/prefix_state.hpp"
#include "core/router.hpp"
#include "core/row_pool.hpp"
#include "core/sampler.hpp"
#include "core/schedule.hpp"
#include "core/spec_gate.hpp"
#include "core/vision.hpp"
#include "core/weights.hpp"

namespace nemo {

// Warm-start snapshot default path: ~/.cache/nemo-engine/arena-warmstart.bin.
std::string default_arena_warmstart_path();
// Arena budget clamp rule (docs/research/residency-set-spike.md §6): clamp request to
// avail - planned - 6 GiB reserve, with an 8 GiB floor; never raises a small request.
uint64_t clamp_arena_budget(uint64_t requested_bytes, uint64_t avail_bytes, uint64_t planned_bytes,
                            bool sampled, bool* clamped = nullptr);

// ---- extended arena policy (perf-arena-automax; docs/serve-api.md "Arena memory policy") ----
// The legacy path above (requests <= 24 GiB, `arena_mb: "auto"` and every manual value up to
// 24 GiB) is unchanged. Requests above 24 GiB and `arena_mb: "auto-max"` use the extended clamp:
//   headroom = avail - planned - staging - reserve       (no 8 GiB floor)
//   arena    = min(requested, floor_GiB(headroom))
// fail (load error) when arena < 2 GiB, loud warn below 8 GiB. The arena is one no-copy
// MTLBuffer: Metal returns nil above maxBufferLength (38.88 GiB on the M5 Max; 38 GiB works,
// 39 GiB fails), so 38 GiB (38912 MiB) is the hard cap.
constexpr uint64_t kArenaLegacyMaxBytes = 24ull << 30;   // 24576 MiB: legacy clamp up to here
constexpr uint64_t kArenaMaxBytes = 38ull << 30;         // 38912 MiB: single MTLBuffer cap
constexpr int64_t kArenaMaxMB = 38912;
constexpr uint64_t kArenaExtMinBytes = 2ull << 30;       // extended path: below this the load fails
constexpr uint64_t kArenaExtWarnBytes = 8ull << 30;      // extended path: loud warning below this
constexpr uint64_t kArenaDefaultReserveBytes = 6ull << 30;
constexpr int64_t kMaxCtxTokens = 1048576;               // params max_position_embeddings (no YaRN)

// ---- prefill scratch bound (perf2-budget-exact; REPORT-perf2-budget-exact.md §2) ----------
// Worst-case Metal scratch memory of one prefill forward of `chunk` rows at a `ctx` window:
// the shared staging buffer (backend_metal.mm stage(): reset only when the GPU is idle, i.e.
// once per forward in deferred mode; grows by doubling from 4 MiB and keeps retired buffers
// while queued work references them) plus every private reusable buffer (grow_private:
// doubling from its minimum, the replaced buffer stays alive until its queued work completes).
// The shape comes from the model (NemoModel::staging_shape()) or, for planning without the
// weights, released_staging_shape(). Every term mirrors backend_metal.mm; tests/test_metal_equiv
// measures Backend::scratch_stats() against it on synthetic models.
struct StagingShape {
    int chunk = 64;                 // rows per prefill forward
    int64_t ctx = 0;                // window capacity: keys of the longest DSA call
    int logits_rows = -1;           // rows read out to the host per forward (-1 = chunk: eval / probe worst case)
    int n_gdp = 0;                  // GDP mixer layers
    int64_t gdp_row = 0;            // GDP mixer scratch floats per row: cq + ck + cv + H*NH + H + H*DV
    int n_dsa = 0, dsa_hq = 0, dsa_hd = 0, dsa_topk = 0;
    bool indexer = false;           // DSA indexer layers present (private scores + top-k state)
    int n_moe = 0, top_k = 0, expert_hidden = 0;
    int vocab = 0;
    int mqa_split_keys = 0;         // BackendOptions::mqa_split_keys (0: no split-K partials)
    uint64_t dsa_scores_cap = uint64_t(64) << 20;   // BackendOptions::dsa_scores_bytes
    // Block prefill (EngineConfig::prefill_block; 0 rows = off, every term as without it): the most
    // rows one block holds, and its activation workspace: rows x block_row + chunk x block_part floats.
    int block_rows = 0;
    int64_t block_row = 0, block_part = 0;
};
struct StagingBound {
    uint64_t shared_demand = 0;     // D: bytes staged per forward without the readout (256-aligned)
    uint64_t readout = 0;           // the host logits readout request (logits_rows x vocab x 4)
    uint64_t shared = 0;            // 2 D + 2 C(max request): stage buffers held at the peak
    uint64_t gdp = 0, experts = 0, dsa_scores = 0, dsa_topk = 0, mqa = 0, mma = 0;   // private, growth transient incl.
    uint64_t workspace = 0;         // block prefill's activation workspace (0: off)
    uint64_t margin = 0;            // fixed safety margin
    uint64_t total = 0;
};
StagingBound prefill_staging_bound(const StagingShape& s);
inline uint64_t prefill_staging_bytes(const StagingShape& s) { return prefill_staging_bound(s).total; }
// The released NemoChonk Nano dims (32 GDP layers H 24 / DK 128 / DV 64 / NH 3, 8 DSA layers HQ 16 /
// HD 256 / top-k 2048 with indexers, 28 MoE layers top-10 x 4096, vocab 262144, Metal defaults):
// what the GUI estimator and docs use before a load.
StagingShape released_staging_shape(int chunk, int64_t ctx, int block = 0);

// Legacy `arena_mb: "auto"` (serve default; --arena-mb auto), resolved by NemoModel at load with
// the exact numbers it has then: min(24 GiB, floor_GiB(0.60 x RAM - GPU dense - planned caches -
// prefill staging)), floor 8 GiB; 24 GiB when RAM is unknown. GPU dense = what
// gpu_dense_bytes() reports after the load (int8 ~4.2 GiB on the real model, not the 12.72 GiB
// dense.bin file); planned = KV + indexer + GDP store (live + verify + checkpoints + prefix bank)
// + MTP caches when allocated. The result then goes through the legacy clamp, as before.
uint64_t auto_arena_bytes(uint64_t ram_bytes, uint64_t dense_bytes, uint64_t planned_bytes, uint64_t staging_bytes);

// auto-max request: target_gb > 0 -> min(38 GiB, floor_GiB(target - planned)) (0 when the
// target does not cover the planned caches); else 38 GiB.
uint64_t auto_max_request_bytes(double target_gb, uint64_t planned_bytes);

struct ArenaExtClamp {
    uint64_t effective = 0;     // bytes (whole GiB when clamped)
    uint64_t headroom = 0;      // avail - planned - staging - reserve (0 if negative)
    bool clamped = false;       // effective < requested
    bool fail = false;          // effective < 2 GiB: refuse to load
    bool low = false;           // 2 GiB <= effective < 8 GiB: loud warning
    std::string reason;         // "" | "headroom" | "headroom_below_min" | "target_below_planned"
};
// Pure arithmetic (no sampling; tests drive it with synthetic numbers). sampled == false:
// the request stands (no avail number to clamp against) except the 2 GiB floor check.
ArenaExtClamp clamp_arena_budget_ext(uint64_t requested_bytes, uint64_t avail_bytes, uint64_t planned_bytes,
                                     uint64_t staging_bytes, uint64_t reserve_bytes, bool sampled);

// params.json fields the engine consumes (key names as the fork reads them:
// vllm/transformers_utils/configs/mistral.py _remap_general_mistral_args :224-250 and the
// ML5 remap :505-640). NOT part of manifest.json: the converter does not copy params.json,
// so it is read from <weights_dir>/params.json (see REPORT-orchestrator.md frictions).
struct ModelParams {
    int dim = 3072;
    int n_layers = 72;                   // SUBlayers (len(hybrid_layer_pattern))
    int vocab_size = 262144;
    int hidden_dim = 0;                  // dense ('-') FFN width
    float norm_eps = 1e-5f;
    int64_t max_seq_len = 1 << 20;
    bool tied_embeddings = false;
    std::string hybrid_layer_pattern;
    float clamp_scale = 0.f;             // squared_relu_tanh_clamp_scale
    ref::GdpDims gdp;                    // gdp.{n_qk_heads, qk_head_dim, v_head_dim, num_householder, conv_kernel_size}
    float gdp_decay_lower_bound = 0.f;   // gdp.decay.lower_bound (applied: g = max(g, lb))
    bool gdp_has_lower_bound = false;
    // quantization block: qformat_weight == "fp8_e4m3" -> BF16 weights that ship a
    // qscale_weight are quantized to FP8 at load (fork prepare_ml5_weights); F8_E4M3
    // weights + scale are always used as FP8. Without it, BF16 + qscale stays BF16.
    bool quant_fp8 = false;
    int n_residuals = 1;                 // residual.wide_residual.num_residuals
    float max_forget = 0.f;              // residual.wide_residual.retention.max_forget
    int n_experts = 512, top_k = 10, expert_hidden = 4096, expert_latent = 768, n_shared = 1;
    float routed_scale = 1.f;
    router::BiasSpace bias_space = router::BiasSpace::Score;
    ref::DsaDims dsa;                    // n_heads/head_dim (top level), dsa.{topk, n_heads, head_dim}
    float dsa_norm_eps = 1e-6f;
    float kv_scale_floor = 0.f;          // dsa.fp8_kv_cache_scale_floor (amax floor = 448 * this)
    std::string dsa_sharing;             // dsa.sharing ("" = none)
    // mtp
    bool has_mtp = false;
    int mtp_depth = 0;
    bool mtp_is_moe = false, mtp_shortcut_moe = false;
    std::string mtp_norm_strategy = "eagle";
    ref::DsaDims mtp_dsa;
    // vision_encoder block (vision round); never throws here: vision.supported / vision.why
    VisionParams vision;

    static ModelParams from_json_text(const std::string& text);
    static ModelParams load(const std::string& path);
};

// Diagnostics hook (diag round): told about every forward and every layer call with its
// wall time. Pure observation -- it never sees or changes numerics, so a run with an
// observer is bitwise identical to one without. All callbacks run on the forward's
// thread. "Layer call" = one mixer or FFN of one block over one forward chunk (the same
// granularity as OpProfile); readout = final norm + output head; mtp = one mtp_step.
enum class LayerKind : uint8_t { Gdp, Dsa, Moe, Dense, Readout, Mtp };
const char* layer_kind_name(LayerKind k);   // "gdp" "dsa" "moe" "dense" "readout" "mtp"
// What one MoE layer call did on the host (ForwardObserver::moe_wave). Wall times.
struct MoeWaveInfo {
    int layer_id = -1;
    int n = 0;               // tokens
    int n_union = 0;         // distinct experts routed to by the chunk
    int n_calls = 0;         // (token, expert) pairs
    int misses = 0;          // arena reads started for this layer (wave path; 0 on the sync path)
    int waves = 0;           // experts() ops issued (wave path: arena waves; sync path: batches)
    int n_pred = 0;          // lookahead-predicted experts for this layer (0: no prediction)
    int n_pred_hit = 0;      // predicted that the chunk actually routed to
    // Prefetch vote diagnostics (perf-prefetch-mtp round; filled only with
    // EngineConfig::record_events). Candidates = every expert at least one token's prediction
    // held (the plain union, before the vote / top-B filter; == n_pred when no filter ran).
    // vote_all[b] / vote_hit[b]: candidates / routed candidates with b + 1 votes (last
    // bucket: >= kVoteBuckets votes), so any threshold's precision / recall can be replayed
    // offline (tools/prefetch_vote_replay.py). The first MoE layer's cross-chunk prefetch
    // reports here too, with the previous chunk's routing counts as votes.
    static constexpr int kVoteBuckets = 16;
    int n_cand = 0;
    int n_cand_hit = 0;
    std::array<int, kVoteBuckets> vote_all{};
    std::array<int, kVoteBuckets> vote_hit{};
    // perf2-prefetch-budget: of vote_all / vote_hit, the candidates already resident or loading
    // when the prefetch call was made (a prefetch of them reads nothing), so a read budget can be
    // replayed offline (prefetch_vote_replay.py --budget).
    std::array<int, kVoteBuckets> vote_res{};
    std::array<int, kVoteBuckets> vote_res_hit{};
    double route_wait_us = 0;  // waiting for the router logits (GPU drains the queue up to the router)
    double io_wait_us = 0;     // acquiring + pinning the experts (arena hits, reads, blocking)
};
class ForwardObserver {
public:
    virtual ~ForwardObserver() = default;
    virtual void forward_begin(int /*slot*/, int64_t /*p0*/, int /*n*/) {}
    virtual void forward_end(int /*slot*/, int64_t /*p0*/, int /*n*/, double /*us*/) {}
    // block = schedule block index (-1 for readout / mtp); layer_id = manifest layer id
    // (mixer id, or the FFN's tensor id; -1 for readout / mtp).
    virtual void layer_begin(int /*block*/, int /*layer_id*/, LayerKind /*k*/, int /*n*/) {}
    virtual void layer_end(int /*block*/, int /*layer_id*/, LayerKind /*k*/, int /*n*/, double /*us*/) {}
    // Backend ops issued between attribute_begin and attribute_end belong to (layer_id, k)
    // but are not a layer call of their own (no layer event): a MoE block issues its router
    // + down projection BEFORE its mixer so the GPU computes them while the host waits.
    virtual void attribute_begin(int /*layer_id*/, LayerKind /*k*/) {}
    virtual void attribute_end() {}
    // Once per MoE layer call, just before its layer_end: how the experts were obtained.
    virtual void moe_wave(const MoeWaveInfo& /*info*/) {}
};

enum class LmHead : uint8_t { Bf16, Int8 };
const char* lm_head_name(LmHead h);      // "bf16" | "int8"
LmHead lm_head_of(const std::string& s); // throws std::invalid_argument

// Dense projections (dense-quant round, REPORT-dense-quant.md). Off: as stored (BF16, or
// the load-time FP8 of params.quant_fp8). Int8: every BF16 matmul weight of a class not
// in EngineConfig::dense_quant_skip is quantized at load like the int8 lm head (symmetric,
// one f32 scale per (row, dense_quant_group columns)).
enum class DenseQuant : uint8_t { Off, Int8 };
const char* dense_quant_name(DenseQuant q);        // "bf16" | "int8"
DenseQuant dense_quant_of(const std::string& s);   // "bf16"/"off" | "int8"; throws std::invalid_argument
// Weight classes of the dense matmuls (quantization unit, check / report granularity).
enum class DenseClass : uint8_t {
    GdpQkv,     // GDP attention wq / wk / wv              (BF16)
    GdpGate,    // GDP w_beta / w_decay                    (BF16, tiny)
    GdpOut,     // GDP wo_gate / wo                        (BF16)
    DsaAttn,    // DSA wq / wk / wv / wo                   (FP8 at load on the real model)
    IdxQ,       // DSA indexer wq_b                        (FP8 at load on the real model)
    IdxK,       // DSA indexer wk / weights_proj           (BF16, tiny)
    Router,     // MoE gate [n_experts, dim]               (BF16)
    Latent,     // MoE routed_expert_down_proj / up_proj   (BF16)
    Shared,     // MoE shared expert w1 / w2               (FP8 at load on the real model)
    DenseFfn,   // dense FFN w1 / w2                       (FP8 at load on the real model)
    MtpLinear,  // mtp_linear                              (FP8 at load on the real model)
    kN
};
const char* dense_class_name(DenseClass c);         // "gdp_qkv", "gdp_gate", ...

struct LoadPhase;   // below (load-phase timing)

struct EngineConfig {
    int n_slots = 1;                   // sequences (each also gets a GDP snapshot slot)
    // + a third GDP bank (one more slot stride per sequence) for prefix snapshots
    // (snapshot_prefix / restore_prefix). Needed when speculative verify runs between the
    // snapshot and its restore: verify overwrites the rollback scratch bank every drafted
    // step (serve --spec auto prefix path b). Default off: no extra memory.
    bool gdp_prefix_bank = false;
    int64_t capacity = 4096;             // tokens per slot (KV / indexer reservation)
    int prefill_chunk = 64;
    // Block prefill (REPORT-prefill-block.md): prompts (or the parts of them between prefix
    // checkpoint saves) of >= prefill_block_min tokens run LAYER by layer over blocks of up to
    // prefill_block tokens instead of whole-model over one prefill_chunk at a time. Mixers and
    // dense ops still run in prefill_chunk pieces (the same kernels on the same rows), but each
    // MoE layer routes the whole block and streams every expert it needs once, with the arena
    // evicting in scan order (ExpertArena::scan_layer). Logits and caches are bitwise those of
    // the chunked prefill (Metal with mma_experts_min: as long as the prompt's last piece has at
    // least that many tokens). 0 = off. Costs ~100 KB of workspace per block token, and a stop
    // request waits for the block. Below 2 x prefill_chunk it has no effect.
    int prefill_block = 0;
    int prefill_block_min = 256;
    uint64_t arena_budget = 64ull << 20;
    // Extended arena policy (see clamp_arena_budget_ext). arena_auto_max: request
    // auto_max_request_bytes(memory_target_gb, planned) instead of arena_budget. Either flag or
    // arena_budget > 24 GiB selects the extended clamp; otherwise the legacy clamp, unchanged.
    bool arena_auto_max = false;
    // Legacy "auto" (serve default): request auto_arena_bytes(RAM, GPU dense, planned, staging)
    // instead of arena_budget; <= 24 GiB, so always the legacy clamp. auto_ram_bytes: 0 = the
    // machine's hw.memsize (tests pass a fixed RAM size).
    bool arena_auto = false;
    uint64_t auto_ram_bytes = 0;
    double memory_target_gb = 0;         // auto-max: arena + planned caches target (0 = off)
    uint64_t memory_reserve_bytes = 6ull << 30;   // extended clamp reserve (legacy: fixed 6 GiB)
    // Allocate the MTP head's KV + indexer caches (660 B/token/slot). Library default true;
    // nemo's engine host passes false when speculative decoding is off (no MTP step can run).
    bool mtp_caches = true;
    int io_threads = 0;                  // 0: synchronous PreadReader; >0: ThreadedPreadReader
    bool prefetch = true;
    int prefetch_depth = 1;              // MoE layers of router lookahead (1: N+1; 2: also N+2)
    int prefetch_width = 0;              // 0: top_k. A positive width below top_k narrows single-row lookahead only.
    bool demand_request = true;          // arena.request(): a layer's misses read in parallel, Demand priority
    bool demote_unused_prefetch = false; // mispredicted prefetches -> LRU end at end of their layer
    // Selective lookahead (perf-prefetch-mtp round, REPORT-perf-prefetch-mtp.md). The lookahead
    // counts, per expert, the chunk tokens whose predicted top-(prefetch_width) holds it
    // ("votes"). Forwards of >= prefetch_vote_min_n tokens then prefetch only experts with
    // votes >= prefetch_vote and, with prefetch_top_b > 0, at most the top_b of them by votes
    // (ties: lower expert id). prefetch_vote <= 1 with prefetch_top_b == 0 is the plain union
    // (the old behaviour, every n). Smaller forwards (decode, verify) always use the union.
    // IO scheduling only: logits are bitwise the same for any setting.
    int prefetch_vote = 0;
    int prefetch_vote_min_n = 16;
    int prefetch_top_b = 0;
    // Vote-ordered read budget (perf2-prefetch-budget round, REPORT-perf2-prefetch-budget.md).
    // > 0: forwards of >= prefetch_vote_min_n tokens pass each lookahead's selection (the
    // vote / top-B filter above, or the union) to the arena ordered by votes DESCENDING (ties:
    // lower id), and the arena starts at most prefetch_budget reads per target MoE layer per
    // forward (resident targets are only touched and cost nothing; the rest are dropped once the
    // budget is spent). Unit = issued reads per layer per forward: with prefetch_depth 2 the N+2
    // and N+1 lookaheads into one layer share its budget; the first-MoE prefetch uses its layer's.
    // 0 = off: ascending ids, no cap (the old paths, bit-for-bit the same arena calls). Smaller
    // forwards (decode, verify) are never budgeted. IO scheduling only: logits bitwise the same.
    int prefetch_budget = 0;
    // Cross-chunk prefetch of the FIRST MoE layer (which has no router lookahead): a forward of
    // >= prefetch_vote_min_n tokens remembers that layer's routed experts with their token
    // counts; the next such forward prefetches them (same vote / top-B filter) before its first
    // op. Needs prefetch. IO scheduling only (bitwise the same logits).
    bool prefetch_first_moe = false;
    // mtp_append (cache-only MTP rows): true = compute only what the rows need (mtp_linear,
    // attn_norm, wk / wv / indexer wk, the cache appends; both input norms as one strided op
    // each); false = the full DSA mixer with its output dropped (the old path). The rows are
    // bitwise the same (tests/mtp_append_check.hpp).
    bool mtp_append_kv_only = false;
    bool io_nocache = false;             // F_NOCACHE on experts.bin reads (bypass the page cache)
    // Arena replacement policy (pure IO scheduling; REPORT-perf-arena-slru.md). Lru = the
    // historical behavior; Slru = segmented LRU with a protected cap of slru_protected x slots.
    ArenaPolicy arena_policy = ArenaPolicy::Lru;
    double arena_slru_protected = 0.67;
    std::string arena_trace;             // non-empty: arena access trace file (tools/arena_policy_sim)
    // Warm-start arena (docs/research/warm-start-arena-design.md): save the arena slot map on
    // clean exit and restore it at load by re-reading the spans from experts.bin with a
    // private F_NOCACHE reader BEFORE make_resident. Library default off (tests unchanged).
    bool arena_warmstart = false;
    int arena_restore_pct = kDefaultArenaRestorePct;         // fraction of saved records to reread, in percent
    std::string arena_warmstart_file;    // empty -> default_arena_warmstart_path()
    int warm_io_threads = 8;             // private restore reader threads
    double arena_warmstart_interval_s = 0;  // chat: min seconds between per-turn saves (0 = exit only)
    bool arena_warmstart_prefetched = true; // restore flag bit0 (prefetched-only entries)
    bool arena_warmstart_save = true;       // main: save on clean exit
    // Deferred (Metal) MoE: fetch a chunk's whole expert union as arena-bounded IO waves and
    // run each wave as ONE experts() op (false: the older fixed expert_batch batches, which
    // wait between batches). No effect on synchronous (CPU) backends.
    bool expert_waves = true;
    // Prefault the dense.bin mapping on background threads from construction on (overlapping
    // the rest of init); the first forward joins it. Without it the first command buffer that
    // binds the 13.6 GB dense region pays the page-in inside the first MoE router wait
    // (live run: one 2.3-3.6 s "moe" layer). 0 threads = off.
    int warm_threads = 8;
    // After the warm-up, make every registered region device-resident at construction
    // (Backend::make_resident) so the first forward does not pay the driver's first-use
    // residency work inside a MoE router wait. Moves a one-time cost into load (reported
    // per region by NemoModel::residency()).
    bool resident_at_load = true;
    bool strict_pattern = true;          // throw if manifest schedule != hybrid_layer_pattern
    bool record_events = false;          // arena event log (tests)
    bool record_prefetch_calls = false;  // lookahead prefetch call log (tests: NemoModel::prefetch_calls)
    BackendKind backend = BackendKind::Cpu;  // compute backend, chosen at construction
    BackendOptions backend_opts;
    // Optional: builds the backend instead of make_backend(backend, backend_opts) (tests wrap
    // backends, e.g. tests/test_metal_equiv.cpp's per-op CPU-vs-Metal differ).
    std::function<std::unique_ptr<Backend>()> backend_factory;
    bool profile = false;                // per-op-class wall time (NemoModel::profile())
    ForwardObserver* observer = nullptr; // diagnostics hook (not owned; must outlive the model)
    // Optional: told about every load_phases() entry as it is appended (constructor marks, and
    // first_fwd_prep at the first forward), on the thread that appends it. Pure observation
    // (nemo serve pushes live load progress to /admin/events).
    std::function<void(const LoadPhase&)> load_phase_cb;
    // Lm-head readout (lm-head round, REPORT-lmhead.md). Bf16: the weight as stored, read
    // by the vectorized readout kernel on Metal (fp32 reassociation of the plain kernel).
    // Int8: quantized at load to int8 codes + one f32 scale per (row, lm_head_group
    // columns) -- half the bytes per token; logits move by ~1e-3 relative (documented).
    LmHead lm_head = LmHead::Bf16;
    int lm_head_group = 128;             // Int8 scale block width (must divide dim; % 16 == 0)
    // Diagnostics (Int8 only): keep the BF16 head GPU-visible and also run it after every
    // single-token readout into lm_head_ref_logits(), so a caller can measure the int8
    // head against it on real weights (nemo --lm-head-check). Costs one BF16 readout/step.
    bool lm_head_check = false;
    // Dense projections (dense-quant round). dense_quant Int8: BF16 classes -> int8 codes +
    // f32 scales [rows, cols / group] in registered memory; the BF16 originals leave the
    // GPU-visible set (only still-read dense ranges are registered). dense_quant_skip: comma
    // list of dense_class_name()s kept exact ("none": quantize every class); default "router":
    // the gates decide the discrete expert choice, and quantizing them measurably moved the
    // real-weight sampling distribution (TV 1.40e-2 -> 1.72e-2) for ~0.1 ms/step
    // (REPORT-dense-quant.md §4). dense_wide: Metal readout-class kernels for every
    // dense projection (BF16 / FP8 vectorized loads; I8 always uses them) -- fp32
    // reassociation of the plain kernels, not bitwise. Library defaults: exact model.
    DenseQuant dense_quant = DenseQuant::Off;
    int dense_quant_group = 128;
    std::string dense_quant_skip = "router";
    bool dense_wide = false;
    // Diagnostics (Int8): keep the BF16 originals GPU-visible and, after every quantized
    // matmul, also run the BF16 weight on the same input; per-class output rel-L2 on the real
    // activations + weight-space rel-L2 (NemoModel::dense_check()). Synchronizes every call.
    bool dense_check = false;
    // Prefix checkpoints (perf-prefix-ckpt round, REPORT-perf-prefix-ckpt.md): N GDP-state
    // checkpoint slots PER sequence slot in the GDP store, beside the live and verify-scratch
    // slots (N x GdpStateStore::slot_stride() bytes per sequence slot; 31.65 MB each on the real
    // model). 0 = off: the store, every forward and every snapshot are exactly as before.
    int prefix_checkpoints = 0;
};

// Where to put prefix checkpoints in a chunked prefill of positions [r0, end) (perf-prefix-ckpt).
//   * hint h in [r0, end): a forward boundary (split) + checkpoint at h. A split that would
//     leave a forward shorter than min_piece (Metal: n < mma_dense_min runs a different kernel
//     route than a full chunk) snaps down to the previous forward boundary instead; h == r0
//     is a save before the first forward (no split). Hints outside [r0, end) and 0 are ignored.
//     The last piece too: it must fall in the same class as the unsplit prefill's last chunk
//     (>= min_piece, or exactly the same short remainder), else the last split is dropped and
//     its saves move down onto the merged segment's chunk grid (repeated). So with min_piece
//     = the backend's mma_dense_min, every token keeps the kernel route it has in prefill().
//   * tail_min > 0: one more save, at the last forward boundary of the last segment (including
//     its start) that is <= end - tail_min -- no split, so it costs one GDP copy and no forward.
//     It makes a prompt whose successor diverges in its last few tokens (template tail) cheap.
// splits: sorted, unique, in (r0, end). saves: sorted, unique, in [max(r0, 1), end), each a
// forward boundary of the plan (r0, the splits, or a chunk end of a segment).
struct CkptPrefillPlan {
    std::vector<int64_t> splits, saves;
};
CkptPrefillPlan plan_checkpoint_prefill(int64_t r0, int64_t end, int chunk, int min_piece, std::vector<int64_t> hints,
                                        int64_t tail_min);

// Block prefill plan: which consecutive chunks of `fw` run as one block. A step of count 1 is a
// plain forward. Blocks hold <= `block` rows, except the last of a segment, which absorbs a rest of
// < block_min rows (so <= block + block_min - 1). A chunk ending at one of `stops` (sorted: prefix
// checkpoint saves, which need the whole model at that position) ends its block. Segments of
// < block_min rows, block <= 0 and block < 2 chunks: one step per chunk.
struct PrefillStep {
    size_t first = 0, count = 0;   // fw[first, first + count)
};
std::vector<PrefillStep> group_prefill_blocks(const std::vector<TokenRange>& fw, const std::vector<int64_t>& stops,
                                              int block, int block_min);
constexpr int kBlockWaveExperts = 64;     // block prefill: experts per IO wave / GPU batch of a MoE layer
constexpr int kBlockExpertCalls = 2048;   // ... and (token, expert) calls per experts() op (bounds its scratch)

// Result of the arena memory-budget clamp (docs/research/residency-set-spike.md §6): computed
// after dense load/warm from host_statistics64 avail = free+inactive+speculative, minus
// kv+indexer+gdp at cfg.capacity, minus the 6 GiB reserve; floor 8 GiB.
struct ArenaBudgetInfo {
    uint64_t requested_bytes = 0;
    uint64_t effective_bytes = 0;
    uint64_t avail_bytes = 0;
    // kv + indexer + GDP store (live, verify scratch, prefix checkpoints, prefix bank) + MTP
    // caches when allocated: every path (auto, legacy clamp, extended clamp) counts the same set
    uint64_t planned_bytes = 0;
    uint64_t reserve_bytes = 0;
    bool sampled = false;         // host_statistics64 succeeded
    bool clamped = false;         // effective < requested
    // extended policy (perf-arena-automax); legacy loads: policy "manual"/"auto", extended false
    bool extended = false;        // clamp_arena_budget_ext was used
    std::string policy = "manual";   // "manual" | "auto" (EngineConfig::arena_auto) | "auto-max"
    uint64_t target_bytes = 0;    // memory_target_gb in bytes (0 = off)
    uint64_t staging_bytes = 0;   // prefill_staging_bytes(staging_shape()) (Metal; 0 on CPU), every path
    uint64_t mtp_bytes = 0;       // MTP caches reserved (included in planned_bytes)
    uint64_t dense_bytes = 0;     // GPU-bound dense set at the budget point (== gpu_dense_bytes())
    uint64_t ram_bytes = 0;       // auto: the RAM size the 60 % rule used (0 = unknown -> 24 GiB)
    uint64_t headroom_bytes = 0;  // avail - planned - staging - reserve
    std::string reason;           // why effective != requested ("" = not clamped)
};

// Warm-start arena telemetry (NemoModel::warm_start_info()).
struct ArenaWarmInfo {
    bool enabled = false;
    std::string path;
    bool ok = false;              // snapshot accepted and restore submitted
    bool missing = false;         // no snapshot file (silent cold start)
    std::string error;            // rejection reason ("" when ok/missing)
    uint32_t restored = 0;        // entries restored (after capacity truncation)
    uint64_t expected_bytes = 0;  // sum of restored span sizes
    uint64_t warm_bytes = 0;      // bytes completed by restore reads
    uint64_t warm_failed = 0;     // restore read failures
    uint64_t created_unix_us = 0; // snapshot creation wall stamp
    double restore_us = 0;        // validation + submit wall time
    double wait_us = 0;           // blocking wait for restore reads (first wait_restore)
    bool waited = false;
    bool saved = false;           // last save_arena_snapshot result
    std::string save_error;
    uint64_t saved_entries = 0;
    double save_us = 0;
};

// Load/init phase timing (startup-round instrumentation): at_us is relative to the
// NemoModel constructor entry, dur_us is the phase's own wall time (0 for point marks).
struct LoadPhase {
    std::string name;
    double at_us = 0;
    double dur_us = 0;
};

// Wall-clock time per op class, accumulated over forwards when EngineConfig::profile.
// One "call" = one layer/op over one forward chunk.
struct OpProfile {
    enum Kind { GdpMixer, DsaMixer, MoeFfn, DenseFfn, Readout, MtpHead, kN };
    double us[kN] = {};
    uint64_t calls[kN] = {};
    uint64_t tokens[kN] = {};
    static const char* name(int k);
};

// Accounting dims from a schedule + params (see NemoModel::cache_dims).
CacheDims make_cache_dims(const LayerSchedule& s, const ModelParams& p, bool with_scales);

// Arena access log, in call order (tests assert prefetch-before-fetch).
struct ArenaEvent {
    enum Kind : uint8_t { Prefetch, Fetch, Request } kind;
    int layer;
    int expert;                          // -1 for a prefetch call (n = number of ids)
    int n;
};

// One lookahead / first-MoE prefetch call (EngineConfig::record_prefetch_calls; tests).
struct PrefetchCall {
    int layer = -1;               // target MoE layer
    int n = 0;                    // tokens of the forward
    uint64_t fwd = 0;             // forward() sequence number (the budget is per layer per forward)
    bool budgeted = false;        // prefetch_budget path (vote-descending order + read budget)
    std::vector<int> ids;         // as passed to the arena, in order
    std::vector<uint32_t> votes;  // votes[i] of ids[i]
    size_t budget_left = 0;       // reads the layer still had for this forward (budgeted only)
    size_t issued = 0;            // reads the arena started (budgeted only; else not tracked: 0)
    std::vector<int> kept;        // ids not dropped for budget, in order (unbudgeted: == ids)
};

// Small typed view of a manifest tensor.
struct DenseCheck;
struct TRef {
    const uint8_t* p = nullptr;
    std::string dt;                      // effective dtype ("F8_E4M3" after load-time quantization)
    std::vector<int64_t> shape;
    const float* scale = nullptr;        // FP8 / I8 block scale [s_rows, s_cols] (model-owned f32)
    int s_rows = 1, s_cols = 1;
    bool wide = false;                   // Metal readout-class kernel (ref::DenseW::wide)
    // Dense-quant round: the class this matmul weight belongs to (-1: not a dense projection),
    // its BF16 original when quantized at load, and the diagnostic sink (dense_check only).
    int8_t cls = -1;
    const uint8_t* exact = nullptr;
    DenseCheck* check = nullptr;
    explicit operator bool() const { return p != nullptr; }
    int rows() const { return shape.empty() ? 0 : int(shape[0]); }
    int cols() const;                    // product of the remaining dims
    ref::DenseW dense() const;           // view for Backend::matmul
};

// Byte layout of one routed expert span (w1, w1_scale, w2, w2_scale), relative to the
// span start. All experts share it; derived once from the manifest (the arena only
// hands out raw spans).
struct ExpertLayout {
    uint64_t w1 = 0, w1s = 0, w2 = 0, w2s = 0, span = 0;
    int hidden = 0, latent = 0;
};

// EngineConfig::dense_check accumulators, per DenseClass (quantized classes only).
struct DenseClassStats {
    int tensors = 0;                     // weights of the class quantized at load
    uint64_t params = 0;
    double w_err2 = 0, w_ref2 = 0;       // sum |W - dequant(Wq)|^2, sum |W|^2 (weight-space rel-L2)
    uint64_t calls = 0, rows = 0;        // matmul calls / token rows compared
    double sum_rel = 0, max_rel = 0;     // per-token-row output rel-L2: sum / max
    double max_abs = 0;                  // max |y_q - y_exact|
    double x_amax = 0;                   // max |x| over every input row (all classes; prefill-mma: fp16 headroom)
    uint64_t x_calls = 0;
    double w_rel_l2() const { return w_ref2 > 0 ? std::sqrt(w_err2 / w_ref2) : 0.0; }
    double mean_rel() const { return rows ? sum_rel / double(rows) : 0.0; }
};
struct DenseCheck {
    DenseClassStats cls[size_t(DenseClass::kN)];
    std::vector<float> ref, got;         // host scratch
    void observe(Backend& be, const TRef& W, const float* X, int n, const float* Y);
};
// What dense quantization did at load (NemoModel::dense_quant_info()).
struct DenseQuantInfo {
    int tensors = 0;                     // quantized to int8
    uint64_t bf16_bytes = 0;             // BF16 bytes replaced
    uint64_t i8_bytes = 0;               // codes + scales
    int wide_tensors = 0;                // dense projections marked wide
    double quant_us = 0;                 // load-time quantization wall
    int gpu_ranges = 0;                  // registered dense.bin ranges (-1: whole mapping)
    uint64_t gpu_bytes = 0;              // dense.bin bytes GPU-visible
};

class NemoModel {
public:
    NemoModel(const WeightStore& ws, const std::string& weights_dir, ModelParams p, EngineConfig cfg);
    ~NemoModel();
    NemoModel(const NemoModel&) = delete;
    NemoModel& operator=(const NemoModel&) = delete;

    const LayerSchedule& schedule() const { return sched_; }
    const ModelParams& params() const { return p_; }
    const EngineConfig& config() const { return cfg_; }
    int vocab() const { return p_.vocab_size; }
    // Effective lm-head dtype after load ("BF16", or "I8" with --lm-head int8) + its view.
    const TRef& lm_head_weight() const { return output_; }
    // EngineConfig::lm_head_check: the BF16-head logits of the last single-token readout
    // (decode step / last prefill chunk); nullptr when the check is off.
    const std::vector<float>* lm_head_ref_logits() const { return output_ref_ ? &logits_ref_ : nullptr; }
    // Dense-quant round: what load-time quantization did, and the EngineConfig::dense_check
    // accumulators (nullptr when the check is off).
    const DenseQuantInfo& dense_quant_info() const { return dq_info_; }
    const DenseCheck* dense_check() const { return dq_check_.get(); }
    // Accounting dims for kvcache's cache_budget(). with_scales=false is the design-notes
    // reading (512 B/token/DSA layer); true is the real fork row (K|V codes + fp32 group
    // scales, 528 B) plus the indexer (132 B) on indexer layers.
    CacheDims cache_dims(bool with_scales) const;

    // Forward `tokens` into `slot` at its current position, chunked. Returns the logits of
    // the last token. Batch form: one prompt per slot.
    const std::vector<float>& prefill(const std::vector<int32_t>& tokens, int slot);
    void prefill(const std::vector<std::vector<int32_t>>& prompts, const std::vector<int>& slots);
    // Vision round: prefill with embedding overrides. emb is empty (== the plain prefill) or
    // one pointer per token: non-null emb[i] ([dim] floats, e.g. a row of encode_image's
    // output) REPLACES the token embedding of tokens[i] in every residual stream (the [IMG]
    // positions; the token id still names the position, nothing else reads it). Null entries
    // embed their token as usual. The pointed-to rows must stay valid during the call.
    const std::vector<float>& prefill(const std::vector<int32_t>& tokens, int slot, const std::vector<const float*>& emb);
    // Forward one token at pos(slot); returns its logits.
    const std::vector<float>& decode_step(int slot, int32_t token);
    // One forward over n tokens (no chunk split); logits_all gets n*V floats, hidden_all
    // n*dim final post-norm hiddens (either may be null). emb: optional per-token embedding
    // overrides (see prefill above), emb[0..n).
    void forward(const int32_t* tokens, int n, int slot, std::vector<float>* logits_all,
                 std::vector<float>* hidden_all, const float* const* emb = nullptr);

    // Block prefill: the steps for the forwards `fw` (EngineConfig::prefill_block), and one step of
    // them. tokens / emb: the step's first token; hidden_all as in forward().
    std::vector<PrefillStep> prefill_steps(const std::vector<TokenRange>& fw, const std::vector<int64_t>& stops = {}) const {
        return group_prefill_blocks(fw, stops, cfg_.prefill_block, cfg_.prefill_block_min);
    }
    void forward_step(const int32_t* tokens, const std::vector<TokenRange>& fw, const PrefillStep& st, int slot,
                      std::vector<float>* hidden_all = nullptr, const float* const* emb = nullptr);
    // Workspace the block prefill mapped so far (0: no block ran); <= StagingBound::workspace.
    size_t block_workspace_bytes() const { return blk_act_ ? blk_act_->mapped_bytes() : 0; }

    // ---- vision encoder (vision round, REPORT-vision.md) ---------------------------------
    // Lazy: nothing about the tower is bound, faulted, registered or allocated until the
    // first encode_image(); text-only runs are unchanged (same startup, memory, live ranges).
    bool has_vision() const { return p_.vision.present && p_.vision.supported; }
    const VisionParams& vision_params() const { return p_.vision; }
    // patches [rows*cols, patch_dim] (image_io) -> out [(rows/s)*(cols/s), dim], s = merge.
    // First call: binds the tower (BF16 in dense.bin, in place), prefaults its pages and
    // registers them with the backend; they stay resident (and out of the dead-page drop)
    // until release_vision(). Throws if the checkpoint has no supported vision encoder.
    void encode_image(const float* patches, int rows, int cols, float* out);
    // Unregisters + releases the tower and drops its dense.bin pages again (int8 dense mode).
    void release_vision();
    struct VisionInfo {
        bool loaded = false;               // tower bound (between encode_image and release_vision)
        uint64_t weight_bytes = 0;         // tower tensor bytes in dense.bin
        uint64_t resident_bytes = 0;       // page-rounded ranges faulted + registered while loaded
        uint64_t owned_bytes = 0;          // f32 norms + permuted merging weight (anon memory)
        size_t workspace_bytes = 0;        // last encode's transient workspace (freed after it)
        double bind_ms = 0, prefault_ms = 0, attach_ms = 0, encode_ms = 0;   // last load / encode
        int images = 0;                    // encode_image calls
    };
    const VisionInfo& vision_info() const { return vinfo_; }

    int64_t pos(int slot) const;
    void reset(int slot);
    // Rollback primitives for speculative decoding.
    void truncate(int slot, int64_t len);         // KV + indexer + pos (GDP untouched; prefix checkpoints > len dropped)
    void snapshot_gdp(int slot);                  // -> scratch slot
    void restore_gdp(int slot);                   // <- scratch slot
    // Prefix snapshots (EngineConfig::gdp_prefix_bank; throw std::logic_error without it):
    // GDP state -> / <- the slot's prefix bank, which nothing else writes (unlike the scratch
    // slot above, which every speculative verify overwrites), plus last_hidden (the MTP row
    // of the first token prefilled after a restore reads it). KV / indexer / MTP rows are
    // truncatable and not copied: the caller truncates them to the snapshot position.
    bool prefix_snapshots() const { return cfg_.gdp_prefix_bank; }
    void snapshot_prefix(int slot);
    void restore_prefix(int slot);
    const std::vector<float>& last_hidden(int slot) const;  // post-norm h of the last forwarded token
    const std::vector<float>& last_logits() const { return logits_; }  // logits [V] of the last forward's last token
    // Speculative verify (MtpSession). forward_verify == forward, but every GDP layer's
    // projected inputs stay alive in the workspace. rollback_verify(slot, n_keep), valid
    // right after it (no other forward / MTP pass in between), keeps the first n_keep of its
    // tokens: restore_gdp (snapshot_gdp must precede forward_verify) + re-advance ONLY the
    // GDP recurrences over the captured projections (the gdp_mixer op on the same inputs:
    // the state equals a forward over those tokens), truncate KV/indexer, last_hidden =
    // hidden of token n_keep-1. Replaces a full-model re-forward on partial accepts.
    void forward_verify(const int32_t* tokens, int n, int slot, std::vector<float>* logits_all,
                        std::vector<float>* hidden_all);
    void rollback_verify(int slot, int n_keep);

    // ---- prefix-state persistence (prefix_state.hpp; nemo serve idle unload / reload) ------
    // Canonical descriptor of everything that decides the bytes of a slot's cached state (dims,
    // cache layouts, capacity, backend + numerics-relevant EngineConfig knobs); a persisted
    // state is restored only into a model with the identical descriptor + manifest hash.
    std::string prefix_state_config() const;
    bool manifest_hash_ok() const { return manifest_hash_ok_; }
    // Sizes of the slot-state regions for len tokens (+ mtp_len MTP rows, + the GDP rollback
    // snapshot when with_snap), in this canonical order:
    //   last_hidden [dim f32] | per DSA layer: K rows, V rows | per indexer layer: key rows,
    //   scale rows | GDP live slot (slot_stride) | GDP snapshot slot (with_snap) |
    //   MTP (mtp_len > 0): K rows, V rows, indexer key rows, indexer scale rows
    std::vector<uint64_t> slot_state_layout(int64_t len, int64_t mtp_len, bool with_snap) const;
    // Export: syncs the backend, then returns read pointers into the live caches (valid until
    // the next model call). Requires len == pos(slot) (the live GDP state is at pos) and
    // mtp_len <= mtp_len(slot). Throws std::out_of_range / std::logic_error otherwise.
    std::vector<ByteRegion> export_slot_state(int slot, int64_t len, int64_t mtp_len, bool with_snap);
    // Import: reset(slot), advance every KV / indexer cursor to len (MTP to mtp_len), pos = len,
    // and return writable pointers in the same order. The caller fills every byte, or calls
    // reset(slot) on failure. Throws when len / mtp_len exceed the capacity.
    std::vector<ByteRegion> import_slot_state(int slot, int64_t len, int64_t mtp_len, bool with_snap);

    // ---- prefix checkpoints (EngineConfig::prefix_checkpoints; serve plain decoding) ---------
    // A checkpoint is a slot's state at a position P: a copy of its GDP state (the only state
    // that cannot be truncated) + last_hidden + its MTP row count. KV / indexer / MTP rows are not
    // copied: rows [0, P) stay in the caches, so a checkpoint is valid exactly as long as the slot
    // was never truncated below P after the save. truncate(slot, len) (and with it reset,
    // rollback_verify, path-b rollbacks, restores) invalidates the slot's checkpoints with P > len;
    // mtp_truncate(slot, len) lowers their MTP row count to <= len (rows below the cut are intact).
    // restore = truncate(slot, P) + the GDP copy back + last_hidden + MTP rows cut to the saved
    // count: the slot's state is then bitwise the state right after the forward that ended at P
    // (last_logits() is NOT restored: forward >= 1 token before sampling). Bounded: N records per
    // slot in their own GDP store slots; a save that finds no free record evicts the least
    // recently used one (save / restore / touch). A save at a position that already has a valid
    // record only refreshes it (same tokens [0, P) -> same state; no copy). The verify scratch
    // (snapshot_gdp / restore_gdp) and the checkpoint slots never touch each other.
    //
    // --spec auto (perf2-ckpt-auto): AutoSession::start saves with mtp_rows = true right after a
    // forward AND its MTP rows (lockstep: mtp_len >= P - 1, the rows of tokens [0, P)). Only such
    // a record can feed AutoSession::start(reuse P) after a restore: a plain prefill forwards
    // without MTP rows, so the rows a plain save counts may belong to other tokens.
    // prefix_checkpoint_find(slot, max, resumable = true) skips every other record (when the
    // model has an MTP head). A refresh with mtp_rows = true marks an existing record resumable.
    int prefix_checkpoint_capacity() const { return cfg_.prefix_checkpoints; }   // N per slot (0 = off)
    uint64_t prefix_checkpoint_bytes() const;                     // GDP bytes reserved for them (all slots)
    int prefix_checkpoint_save(int slot, bool mtp_rows = false);  // at pos(slot) (> 0) -> record index
    // deepest valid P <= max_pos (resumable: also an auto resume point, see above), else -1
    int prefix_checkpoint_find(int slot, int64_t max_pos, bool resumable = false) const;
    int64_t prefix_checkpoint_pos(int slot, int i) const;         // its P, -1 if invalid
    int64_t prefix_checkpoint_mtp_len(int slot, int i) const;     // its MTP row count, -1 if invalid
    bool prefix_checkpoint_resumable(int slot, int i) const;      // valid and an auto resume point
    void prefix_checkpoint_restore(int slot, int i);
    void prefix_checkpoint_touch(int slot, int i);                // LRU use without a restore
    std::vector<int64_t> prefix_checkpoint_positions(int slot) const;   // valid P, ascending
    struct PrefixCkptStats {
        uint64_t saves = 0, refreshes = 0, restores = 0, evictions = 0, invalidated = 0;
        double save_us = 0, restore_us = 0;   // wall, incl. the backend copy + sync
    };
    const PrefixCkptStats& prefix_checkpoint_stats() const { return ckpt_stats_; }
    // prefill(tokens, slot[, emb]) with extra forward boundaries at the absolute positions
    // `splits` (sorted, in (pos, pos + n)): each segment between them is chunked by
    // prefill_chunk from its own start. prefix_checkpoint_save right after the forward that ends
    // at each position of `saves` (sorted, in [pos, pos + n], forward boundaries only; pos itself
    // = before the first forward). On chunk-invariant routes (CPU; Metal pieces >= split_min_piece)
    // the logits and caches are bitwise those of prefill(). Throws std::invalid_argument on a bad
    // plan before any forward.
    const std::vector<float>& prefill_split(const std::vector<int32_t>& tokens, int slot, const std::vector<int64_t>& splits,
                                            const std::vector<int64_t>& saves, const std::vector<const float*>& emb = {});
    // The forwards prefill_split runs for positions [p0, end) (each segment between the splits
    // chunked by prefill_chunk from its own start), after checking the plan: splits sorted in
    // (p0, end), saves sorted in [max(p0, 1), end] on forward boundaries (p0 = before the first
    // forward), saves only with checkpoints on. Throws std::invalid_argument / std::logic_error.
    // AutoSession::start runs the same forwards with its MTP rows in between.
    std::vector<TokenRange> split_forward_ranges(int64_t p0, int64_t end, const std::vector<int64_t>& splits,
                                                 const std::vector<int64_t>& saves) const;
    // The shortest forward a split may create without moving tokens to another kernel route than
    // a full chunk takes: the backend's larger mma_dense_min / mma_experts_min (Metal), else 1.
    int split_min_piece() const;

    // Introspection
    const KVCache& kv() const { return *kv_; }
    const IndexerCache& indexer() const { return *idx_; }
    const GdpStateStore& gdp_state() const { return *gdp_; }
    ExpertArena& arena() { return *arena_; }
    Backend& backend() { return *be_; }
    const OpProfile& profile() const { return prof_; }
    void clear_profile() { prof_ = OpProfile{}; }
    const ExpertLayout& expert_layout() const { return elay_; }
    const std::vector<ArenaEvent>& events() const { return events_; }
    void clear_events() { events_.clear(); prefetch_calls_.clear(); }
    const std::vector<PrefetchCall>& prefetch_calls() const { return prefetch_calls_; }
    // Dense prefault (EngineConfig::warm_threads): wall time of the warm-up and how long the
    // first forward waited for it (0 when it finished during init). -1 = not run.
    double dense_warm_us() const { return warm_us_.load(); }
    double dense_warm_wait_us() const { return warm_wait_us_; }
    const std::vector<Backend::Residency>& residency() const { return residency_; }
    // Manifest tensors no op reads (e.g. quantization side tensors); for the report.
    std::vector<std::string> unconsumed_tensors() const;
    // Warm-start arena: persist/restore + budget clamp telemetry.
    const ArenaBudgetInfo& arena_budget_info() const { return budget_info_; }
    // GPU-bound dense set (perf-arena-automax guards): the dense.bin bytes registered for in-place
    // GPU reads (dense_quant_info().gpu_bytes) + the load-time weight copies in registered memory
    // (FP8 codes, int8 lm head, int8 dense codes + scales). int8 dense + int8 head on the real
    // model: ~3.5 GiB, vs the 12.72 GiB dense.bin file the legacy 60 % guard counted.
    uint64_t gpu_dense_bytes() const;
    // The prefill scratch shape of this model + config (prefill_staging_bound; Metal terms).
    StagingShape staging_shape() const;
    const ArenaWarmInfo& warm_start_info() const { return warm_info_; }
    uint64_t manifest_hash() const { return manifest_hash_; }
    // Load-phase timestamps (relative to NemoModel ctor entry) for startup timing reports.
    const std::vector<LoadPhase>& load_phases() const { return load_phases_; }
    double first_forward_prep_us() const { return first_fwd_prep_us_; }
    bool save_arena_snapshot(const std::string& path = "");  // sync, wait idle, atomic save
    void wait_restore();                                     // block until restore reads complete

    // ---- MTP head (single-stream DSA + FFN block, own KV) ------------------------------
    bool has_mtp() const { return mtp_ != nullptr; }
    // MTP KV + indexer caches allocated (has_mtp() and EngineConfig::mtp_caches).
    bool has_mtp_caches() const { return mtp_kv_ != nullptr; }
    // One MTP step at MTP row `row` (= target position - 1): input (h, token) -> logits [V]
    // and h_out [dim] (post mtp_norm); h_pre (optional) gets the pre-norm hidden.
    // Appends one row to the MTP KV/indexer cache of `slot`.
    void mtp_step(int slot, const float* h, int32_t token, float* logits, float* h_out, float* h_pre = nullptr);
    // Cache-only MTP rows: appends n rows to the MTP KV/indexer cache of `slot` for inputs
    // (h[i*dim..], tokens[i]), bitwise the rows n mtp_step calls would append, but without
    // the MTP FFN/MoE, mtp_norm and readout (no logits / h_out). For rows whose outputs are
    // not consumed: the prompt catch-up (MtpSession::start) and commit_draft.
    void mtp_append(int slot, const float* h, const int32_t* tokens, int n);
    // n MTP rows in one pass (rows mtp_len .. mtp_len+n-1): h [n*dim], tokens [n]. Each row
    // equals an mtp_step over the same inputs (causal; per-row ops). logits (optional, [V]):
    // the LAST row's only -- the lm head is skipped when null (cache-building rows);
    // h_out / h_pre (optional) [n*dim].
    void mtp_forward(int slot, const float* h, const int32_t* tokens, int n, float* logits, float* h_out,
                     float* h_pre = nullptr);
    int64_t mtp_len(int slot) const;
    void mtp_truncate(int slot, int64_t len);
    const KVCache& mtp_kv() const { return *mtp_kv_; }            // has_mtp_caches() only
    const IndexerCache& mtp_indexer() const { return *mtp_idx_; }  // has_mtp_caches() only
    // A/B diagnostics ONLY (bench --mtp-probe); 0 (default) is the fork contract. Bits:
    //   kMtpDbgShortcutPostAttn  pre-fix shortcut input (residual AFTER the attention add)
    //   kMtpDbgSwapConcat        [h ; e] instead of [e ; h] into mtp_linear
    //   kMtpDbgHiddenPreNorm     trunk hidden before the final norm's weight (h / norm.weight;
    //                            exact up to eps behind norm_h, rmsnorm being scale-invariant)
    //   kMtpDbgNoInputNorms      skip mtp_norm_e / mtp_norm_h
    static constexpr unsigned kMtpDbgShortcutPostAttn = 1, kMtpDbgSwapConcat = 2, kMtpDbgHiddenPreNorm = 4,
                              kMtpDbgNoInputNorms = 8;
    void set_mtp_debug(unsigned bits) { mtp_debug_ = bits; }
    // EngineConfig::mtp_append_kv_only after construction (tests A/B both paths on one model).
    void set_mtp_append_kv_only(bool on) { cfg_.mtp_append_kv_only = on; }

private:
    struct Impl;
    struct BlockW;
    struct MtpW;
    struct MoeW;
    struct MoeBufs;
    struct Fp8Job;                         // load-time BF16 -> FP8 quantization job (wref)
    TRef tref(const std::string& name, bool required = true) const;
    // A matmul weight: tref + FP8 handling (F8_E4M3 + scale, or BF16 + qscale_weight
    // quantized at load when params.quant_fp8). Consumes the scale tensors.
    TRef wref(const std::string& name, bool required = true);
    std::vector<float> vecf(const std::string& name, bool required = true) const;
    void bind_weights();
    void prepare_lm_head();
    void prepare_dense();                // dense-quant round: classes, wide marks, int8 quantization
    void run_fp8_jobs();                 // all load-time BF16->FP8 conversions, row-parallel
    void for_each_dense(const std::function<void(TRef&, DenseClass)>& f);   // every dense projection weight
    // MoE in two halves (batching round). moe_issue: router logits (+ the next MoE layer's
    // lookahead logits) and the down projection of the shortcut input, then submit -> ticket.
    // moe_finish: wait for that ticket, route on the host, prefetch, expert batches through
    // the arena, combine, latent norm, up projection, + shared (already computed) -> out.
    uint64_t moe_issue(const MoeW& w, const MoeW* next, const MoeW* next2, int n, const float* sc, const MoeBufs& b);
    // out = up(...) + shared; out_ep (optional): its wide_write, fused into the same op (dense-wide round).
    // parts (block prefill): the block's chunks as row ranges [0, n); null = one chunk. Then
    // `out` / out_ep's streams are advanced per part, and everything has completed on return.
    void moe_finish(const MoeW& w, const MoeW* next, const MoeW* next2, int n, uint64_t ticket, MoeBufs& b, float* out,
                    const MatmulEpilogue* out_ep = nullptr, const std::vector<TokenRange>* parts = nullptr);
    // One block: chunks `parts` (row ranges from 0) of tokens [0, n), layer by layer.
    void forward_block(const int32_t* tokens, const std::vector<TokenRange>& parts, int slot,
                       std::vector<float>* hidden_all, const float* const* emb);
    void prefill_forwards(const int32_t* tokens, const std::vector<TokenRange>& fw, const std::vector<int64_t>& saves,
                          int slot, const float* const* emb);
    int block_max_rows() const;        // most rows a block can hold with this config (0: off)
    // The (skip+1)-th MoE block after block_index (nullptr if none or prefetch is off).
    const MoeW* next_moe(int block_index, int skip = 0) const;
    // Selective prefetch gates (EngineConfig::prefetch_vote / _top_b / _vote_min_n / _first_moe).
    bool prefetch_filter_on(int n) const {
        return n >= std::max(1, cfg_.prefetch_vote_min_n) && (cfg_.prefetch_vote > 1 || cfg_.prefetch_top_b > 0);
    }
    bool prefetch_budget_on(int n) const {
        return cfg_.prefetch_budget > 0 && n >= std::max(1, cfg_.prefetch_vote_min_n);
    }
    // Lookahead / first-MoE prefetch into `layer` for a forward of n tokens: the vote selection
    // router::vote_select(votes, min_votes, top_b) as the old ascending call, or (prefetch_budget_on)
    // vote-descending through the arena's read-budgeted prefetch.
    void prefetch_selected(int layer, int n, const std::vector<uint32_t>& votes, int min_votes, int top_b);
    bool first_moe_prefetch_on(int n) const {
        return cfg_.prefetch && cfg_.prefetch_first_moe && n >= std::max(1, cfg_.prefetch_vote_min_n) &&
               !sched_.moe_tensor_ids.empty();
    }
    // y = w2 act(w1 x); h: scratch [n, w1.rows]
    // y = w2 act(w1 x); y_ep (optional): the epilogue of the w2 matmul (e.g. the block's wide_write).
    void dense_ffn(const TRef& w1, const TRef& w2, const float* x, int n, float* h, float* y,
                   const MatmulEpilogue* y_ep = nullptr);
    void embed(int32_t tok, float* out) const;
    void logits_of(const float* h, float* out);
    void register_regions();
    // Batching: wait for backend ticket t, then release the expert pins whose experts were
    // issued before it. sync_all = everything issued so far. abort_pending: error paths.
    void sync_to(uint64_t t);
    void sync_all();
    void abort_pending() noexcept;
    void init_rest(const std::string& weights_dir);   // constructor body after the warm-up starts
    void start_dense_warm();
    void join_dense_warm();                        // idempotent; first forward + destructor
    void load_mark(const char* name, double dur_us = 0.0);   // appends to load_phases_
    std::vector<std::pair<uintptr_t, uintptr_t>> dense_live_ranges();
    // The dense bytes register_regions() binds for GPU reads (dq_info_.gpu_bytes) + wmem_ + qmem_:
    // gpu_dense_bytes() before the regions exist (budget point).
    uint64_t dense_gpu_plan_bytes();
    void drop_dead_dense_pages();

    const WeightStore& ws_;
    ModelParams p_;
    EngineConfig cfg_;
    OpProfile prof_;
    // Page-aligned, registered with the backend (bound in place, never staged):
    std::unique_ptr<PageArena> wmem_;              // load-time FP8 codes + block scales
    std::unique_ptr<PageArena> act_;               // activation workspace (reset per forward / MTP step)
    std::unique_ptr<PageArena> blk_act_;           // block prefill's workspace (one mapping, first block)
    RowPool route_pool_;                           // block prefill: host routing helpers
    struct PendingPins { uint64_t ticket; int layer; std::vector<int> experts; };
    std::vector<PendingPins> pins_;                // expert pins held until the GPU finished with them
    LayerSchedule sched_;
    std::vector<BlockW> blocks_w_;
    std::unique_ptr<MtpW> mtp_;
    ExpertLayout elay_;
    std::unique_ptr<KVCache> kv_;
    std::unique_ptr<IndexerCache> idx_;
    std::unique_ptr<GdpStateStore> gdp_;
    std::unique_ptr<KVCache> mtp_kv_;
    std::unique_ptr<IndexerCache> mtp_idx_;
    unsigned mtp_debug_ = 0;
    struct GdpCapture {
        struct Blk { size_t bi; GdpProj pj; };
        bool valid = false;
        int slot = -1, n = 0;
        int64_t p0 = 0;
        std::vector<Blk> blocks;
        std::vector<float> hidden;       // n * dim post-norm hiddens of the verify forward
    };
    GdpCapture cap_;
    bool gdp_capture_ = false;
    // Prefix checkpoints: record i of slot s is ckpt_[s * N + i], its GDP copy lives in GDP store
    // slot 2 * n_slots + s * N + i (ckpt_gdp_slot).
    struct PrefixCkpt {
        bool valid = false;
        int64_t pos = 0;
        int64_t mtp_len = 0;
        bool mtp_rows = false;           // saved by an auto prefill: MTP rows 0..mtp_len-1 are the prefix's (resumable)
        uint64_t used = 0;               // LRU stamp (ckpt_seq_)
        std::vector<float> last_h;
    };
    std::vector<PrefixCkpt> ckpt_;
    uint64_t ckpt_seq_ = 0;
    PrefixCkptStats ckpt_stats_;
    PrefixCkpt& ckpt_at(int slot, int i);
    const PrefixCkpt& ckpt_at(int slot, int i) const;
    int ckpt_gdp_slot(int slot, int i) const { return 2 * cfg_.n_slots + slot * cfg_.prefix_checkpoints + i; }
    void ckpt_invalidate_above(int slot, int64_t len);
    std::map<int, std::vector<int>> look_pred_;   // diag: lookahead ids predicted per layer this forward
    std::map<int, std::vector<uint32_t>> look_votes_;   // diag: per-expert votes behind look_pred_
    std::map<int, std::vector<uint8_t>> look_res_;      // diag: candidate resident / loading at prefetch time
    // prefetch_first_moe: routed-token count per expert of the first MoE layer in the last
    // forward of >= prefetch_vote_min_n tokens (empty: none yet).
    std::vector<uint32_t> first_moe_votes_;
    // prefetch_budget: reads issued per target MoE layer in the current forward (reset by forward()).
    std::map<int, size_t> pf_budget_used_;
    uint64_t pf_fwd_seq_ = 0;                    // forward() calls (PrefetchCall::fwd)
    std::vector<PrefetchCall> prefetch_calls_;   // EngineConfig::record_prefetch_calls
    std::shared_ptr<ExpertReader> reader_;
    std::shared_ptr<ThreadedPreadReader> warm_reader_;   // private F_NOCACHE restore reader
    std::unique_ptr<ExpertArena> arena_;
    std::vector<int64_t> pos_;
    std::vector<std::vector<float>> last_h_;
    std::vector<std::vector<float>> prefix_h_;     // last_hidden at snapshot_prefix, per slot
    std::vector<float> logits_;
    std::vector<ArenaEvent> events_;
    mutable std::vector<std::string> consumed_;
    TRef tok_emb_, output_;
    std::pair<const uint8_t*, size_t> lm_head_src_{nullptr, 0};   // BF16 head replaced by int8 (not GPU-registered)
    TRef output_ref_;                    // lm_head_check: the BF16 head kept beside the int8 one
    std::vector<float> logits_ref_;
    std::unique_ptr<PageArena> qmem_;    // dense-quant int8 codes + scales (one registered chunk)
    DenseQuantInfo dq_info_;
    std::unique_ptr<DenseCheck> dq_check_;
    std::vector<float> final_norm_, readout_;
    std::vector<std::thread> warm_;
    std::atomic<bool> warm_stop_{false};
    std::atomic<int> warm_left_{0};
    std::atomic<double> warm_us_{-1.0};
    double warm_wait_us_ = 0;
    std::vector<Backend::Residency> residency_;
    uint64_t manifest_hash_ = 0;
    bool manifest_hash_ok_ = false;
    ArenaBudgetInfo budget_info_;
    ArenaWarmInfo warm_info_;
    bool restore_waited_ = false;
    std::chrono::steady_clock::time_point load_t0_{};
    std::vector<LoadPhase> load_phases_;
    double first_fwd_prep_us_ = 0;
    bool first_fwd_done_ = false;
    double fp8_quant_us_ = 0;
    uint64_t fp8_quant_bytes_ = 0;
    std::vector<Fp8Job> fp8_jobs_;
    bool dead_dense_dropped_ = false;
    // Destroyed before every member above, so GPU wrappers of the caches/arena/weights/
    // workspace above are released while that memory is still mapped.
    std::unique_ptr<Backend> be_;
    // Vision tower (lazy; released explicitly in ~NemoModel while be_ is still alive -- it
    // unregisters its regions from be_ before unmapping its own buffer).
    std::unique_ptr<VisionModel> vision_;
    VisionInfo vinfo_;
};

// The target side of a speculative step, shared by every drafter (MtpSession, LookupSession).
// Protocol (seq = committed tokens, last not forwarded; pos(slot) == seq.size()-1):
//   verify(seq, d): n == 0 -> one plain forward of seq.back() (no snapshot, nothing to roll back);
//                   n >= 1 -> GDP snapshot (backend copy) + forward_verify [seq[L-1], d_1..d_n]
//                   (keeps every GDP layer's projections) -> p_1..p_{n+1} (processed, SamplerParams).
//   commit(r):      k accepted. k < n: rollback_verify(k+1) (restore the snapshot, replay only the GDP
//                   recurrences over the k+1 kept inputs, truncate KV/indexer); else truncate (no-op).
// hidden(): the verify forward's (n+1) * dim post-norm hiddens (MTP's commit_draft reads them).
class SpecTarget {
public:
    SpecTarget(NemoModel& m, int slot, SamplerParams sp) : m_(m), slot_(slot), sp_(sp) {}
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out);
    const std::vector<int>* const* verify_ids() const { return ids_ptr_; }   // candidate ids per p row (SpecSession)
    void commit(const VerifyResult& r);
    int64_t L() const { return L_; }                      // committed length at the last verify
    const std::vector<float>& hidden() const { return hidden_; }
    uint64_t rollbacks() const { return rollbacks_; }     // partial-accept GDP replays

private:
    NemoModel& m_;
    int slot_;
    SamplerParams sp_;
    int64_t L_ = 0;
    int n_drafted_ = 0;
    uint64_t rollbacks_ = 0;
    std::vector<int32_t> in_;
    std::vector<float> lg_, hidden_;
    std::vector<std::vector<float>> p_;
    std::vector<int> ids_[kMaxDraft + 1];                     // ascending candidate ids of each p_ row
    const std::vector<int>* ids_ptr_[kMaxDraft + 1] = {};
    std::vector<double> scratch_;
    std::vector<std::vector<double>> scratch_rows_;   // per-row scratch for the parallel prob rows
    // Persistent helpers for rows 1..n of the processed distributions (perf-verify-gate round:
    // was one std::thread spawn + join per extra row per verify). Lazily created.
    std::unique_ptr<RowPool> pool_;
};

// Prompt-lookup speculation over a NemoModel slot (no draft model): propose() copies the
// continuation of the most recent earlier occurrence of seq's longest suffix n-gram
// (lookup_draft), with one-hot q; target side = SpecTarget. A miss proposes 0 drafts and the
// step is one plain forward, so the mode costs nothing when the text does not repeat.
class LookupSession final : public SpecSession {
public:
    LookupSession(NemoModel& m, int slot, SamplerParams sp, int max_ngram = 3, int min_ngram = 2);
    // Resets the slot, prefills the prompt, samples the first new token with `first`.
    std::vector<int32_t> start(const std::vector<int32_t>& prompt, Sampler& first);
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override;
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override {
        t_.verify(seq, d, p_out);
    }
    const std::vector<int>* const* verify_ids() const override { return t_.verify_ids(); }
    void commit(const std::vector<int32_t>& /*seq_after*/, const VerifyResult& r) override { t_.commit(r); }
    uint64_t reforwards() const { return t_.rollbacks(); }

private:
    NemoModel& m_;
    int slot_;
    int max_ngram_, min_ngram_;
    SpecTarget t_;
    std::vector<std::vector<float>> q_;              // one-hot draft distributions
    int32_t q_hot_[kMaxDraft] = {};                  // the hot index of each q_ row (-1: all zero)
};

// Per-source telemetry for the adaptive drafter (--spec auto).
struct AutoStats {
    uint64_t steps = 0;                       // all decoded steps (lookup + mtp + plain)
    uint64_t lookup_drafted_steps = 0;        // steps with a lookup draft verified
    uint64_t mtp_drafted_steps = 0;           // steps with an MTP draft verified
    uint64_t plain_steps = 0;                 // undrafted plain steps (no match + gates closed)
    uint64_t lookup_drafted = 0, lookup_accepted = 0;
    uint64_t mtp_drafted = 0, mtp_accepted = 0;
    uint64_t lookup_cooldowns = 0, mtp_cooldowns = 0;   // times a source was put on cooldown
    uint64_t lookup_probes = 0, mtp_probes = 0;         // re-enables after a cooldown
    uint64_t lookup_weak_skips = 0;           // 2-gram matches skipped while lookup is unproven
    uint64_t mtp_lowconf_skips = 0;           // first MTP probe aborted before verify (low draft confidence)
    double prompt_repeat_frac = 0.0;          // repeated 6-gram token coverage of the prompt
    int start_lookup_depth = 1;               // initial lookup draft depth after prompt analysis
    bool mtp_deferred_start = false;          // unstructured prompt: MTP probe waits one MTP window
    int lookup_depth = 1;                     // current adaptive lookup draft depth (1..max)
    uint64_t mtp2_steps = 0;                  // MTP steps that drafted a 2nd token (q_top + acceptance gate)
    // MTP gate cost model (perf-verify-gate round, spec_gate.hpp). Costs in plain-step units as
    // the gate used them at the end of the run (static unless calibration is on).
    bool mtp_calibrated = false;              // live cost calibration enabled
    double mtp_cost_d1 = 0.0, mtp_cost_d2 = 0.0;
    double mtp_gain_close = 0.0;              // close threshold in effect (flat or generic)
    double mtp_gain_ema = 0.0;                // gain EMA at the end of the run
    double plain_step_us = 0.0;               // calibration: plain-step wall EMA (0 = no baseline)
    uint64_t calib_plain_samples = 0, calib_d1_samples = 0, calib_d2_samples = 0;
    uint64_t calib_plain_refs = 0;            // plain reference steps forced by the calibration
};

// Adaptive speculative session (--spec auto): per-step draft-source selection between prompt
// lookup (when an n-gram match exists and lookup is not on cooldown), MTP depth-1 (when the
// MTP gate is open) and a plain undrafted step. Both drafters share SpecTarget for verify /
// commit / rollback. Each source keeps an EMA of its recent success (lookup: accepted drafts
// per step; MTP: tokens per step divided by the measured step cost in plain-step units, so it
// closes on content where MTP loses -- greedy or sampled -- whatever the draft confidence); an
// underperforming source is put on a cooldown and re-probed later (MTP: half the lookup
// window, x2 after a repeated failure), so the choice adapts as the content changes
// (prose -> code -> repetitive). A structurally flat prompt (natural prose, no repeated
// 6-grams) starts with MTP on cooldown for one MTP window. Undrafted steps use the plain fast
// decode_step + Sampler path (no full-probability round trip), so a plain step is exactly
// plain decode. The MTP KV rows are kept in lockstep for every step (cache-only
// mtp_append), so MTP can be enabled at any time. Output distribution: every drafted step
// is verified by SpecTarget + speculative_verify (exact speculative sampling), plain steps
// sample the target directly; greedy output is identical to plain mode.
class AutoSession {
public:
    AutoSession(NemoModel& m, int slot, SamplerParams sp, uint64_t draft_seed, uint64_t verify_seed,
                int max_lookup_depth = 6, int max_ngram = 3, int min_ngram = 2, int cooldown_steps = 64,
                float mtp_d2_thresh = 0.f, float mtp_d2_q2_thresh = 0.f, float mtp_d2_min_acc = 0.7f,
                const SpecGateConfig& gate = SpecGateConfig{});
    // Resets the slot, prefills the prompt (chunked) and builds the prompt MTP rows, samples
    // the first new token with `first`. Returns prompt + that token.
    //
    // Prefix resume (reuse > 0; serve / chat prefix reuse, Generator::start): the slot already
    // holds prompt[0, reuse) exactly as a fresh start + decode would have left it -- pos ==
    // reuse, GDP state after those tokens, last_hidden == h_{reuse-1}, MTP rows 0..reuse-2
    // committed (mtp_len >= reuse - 1; extra rows are truncated: row reuse-1 pairs h_{reuse-1}
    // with prompt[reuse], which this call appends). No reset: only prompt[reuse..] is
    // forwarded, with the MTP rows of the tail. reuse == prompt.size() (regenerate): nothing
    // is forwarded and `logits` (required then) are the prompt's last-token logits. The gate
    // (prompt_repeat_frac, start depth) always reads the whole prompt, so a resumed session
    // is the same session object a fresh start would build; the caches are bitwise a fresh
    // prefill's wherever the backend's per-row ops are (CPU: always).
    //
    // ckpt (perf2-ckpt-auto; serve --prefix-checkpoints N under --spec auto): a
    // plan_checkpoint_prefill plan of [reuse, |prompt|). The prefill then runs
    // NemoModel::split_forward_ranges (extra forward boundaries at ckpt->splits) and calls
    // prefix_checkpoint_save(slot, mtp_rows = true) at each ckpt->saves position, right after
    // that forward's MTP rows went in (reuse itself: before the first forward), so every such
    // record is an auto resume point (MTP rows >= P - 1). The plan is checked before the slot is
    // touched. With a planner plan the caches are bitwise those of the unsplit prefill on CPU and
    // on Metal's trunk routes (NemoModel::split_min_piece); MTP rows are computed per forward.
    std::vector<int32_t> start(const std::vector<int32_t>& prompt, Sampler& first, size_t reuse = 0,
                               const float* logits = nullptr, const CkptPrefillPlan* ckpt = nullptr);
    // Moves the deferred MTP rows (plain / lookup steps queue them; the next MTP draft or 512
    // rows flush them) out of the session: h rows [n*dim] and tokens [n] are appended to the
    // vectors, the session's queue is emptied. The rows belong right after the slot's
    // committed MTP rows (mtp_len + n == forwarded tokens - 1); a later resume appends them
    // first (Generator parks them across requests without GPU work).
    void take_pending(std::vector<float>& h, std::vector<int32_t>& tokens);
    // One adaptive step: appends 1..max_lookup_depth+1 tokens to seq and returns the count.
    // Drafted steps go through SpecTarget::verify/commit; plain steps use decode_step + plain_sampler.
    int step(std::vector<int32_t>& seq, Sampler& plain_sampler);
    const MtpStats& stats() const { return stats_; }
    const AutoStats& auto_stats() const { return ast_; }
    const MtpGate& mtp_gate() const { return gate_; }
    // Tests: replace the steady clock the calibration reads (microseconds, monotonic).
    void set_clock_for_test(std::function<double()> now_us) { now_us_ = std::move(now_us); }
    uint64_t rollbacks() const { return t_.rollbacks(); }
    double phase_us(int i) const { return i >= 0 && i < 3 ? phase_us_[i] : 0.0; }  // draft | verify | commit
    // The last step's source ('l' lookup, 'm' MTP, 'p' plain) and MTP draft top probabilities
    // (q1: first draft, q2: chained second draft or 0) -- diagnostics for the token events.
    struct StepInfo {
        char src = 'p';
        float q1 = 0.f, q2 = 0.f;
    };
    const StepInfo& last_step() const { return last_; }

private:
    NemoModel& m_;
    int slot_;
    SamplerParams sp_;
    int max_lookup_depth_, max_ngram_, min_ngram_, cooldown_steps_;
    float mtp_d2_thresh_, mtp_d2_q2_thresh_;  // adaptive MTP depth 2: min q1/q2 top probability (0 = off)
    float mtp_d2_min_acc_;                    // ... and min d1 acceptance EMA (default 0.7; tests: 0)
    std::vector<float> q_mtp2_;               // second draft distribution [V]
    std::vector<float> mtp_lg_, mtp_hn_, mtp_hp_;      // draft scratch (reused across steps)
    std::vector<float> mtp_lg2_, mtp_hn2_, mtp_hp2_;   // second-draft scratch
    std::vector<double> mtp_scratch_;                  // sampler_probs scratch
    std::vector<int> q_mtp_ids_, q_mtp2_ids_;          // candidate ids of the draft distributions
    SpecTarget t_;
    Rng verify_rng_, draft_rng_;
    MtpStats stats_;
    AutoStats ast_;
    std::vector<std::vector<float>> q_;       // lookup one-hot q rows
    std::vector<int32_t> q_hot_;              // hot index per q_ row (-1: all zero)
    std::vector<float> q_mtp_;                // MTP draft distribution [V]
    std::vector<float> residual_;
    int step_count_ = 0;
    // lookup gate / length adaptation
    bool lookup_active_ = true;
    int lookup_cd_until_ = 0;
    double lookup_acc_ema_ = 0.6;
    int lookup_obs_ = 0;
    int lookup_depth_ = 1;
    bool prompt_repetitive_ = false;          // repeated 6-gram coverage >= threshold at start
    std::vector<float> pend_h_;               // deferred MTP rows (h [pend_rows_*D])
    std::vector<int32_t> pend_tok_;           // deferred MTP row tokens
    int pend_rows_ = 0;
    // MTP gate (spec_gate.hpp): cost-normalized gain EMA, cooldown / re-probe, optional live
    // cost calibration. Defaults = the pre-round constants (cost 1.58 / 2.1, close 0.88 / 0.97).
    MtpGate gate_;
    std::function<double()> now_us_;          // null: steady clock
    double now_us() const;
    StepInfo last_;
    double phase_us_[3] = {};
    void disable_lookup();
    void flush_mtp_pending();
    void queue_mtp_rows(const float* h, const int32_t* toks, int n);
    void update_lookup_gate(const VerifyResult& r, int back_match);
    void update_mtp_gate(const VerifyResult& r, double step_us);
    void sync_gate_stats();
    int plain_step(std::vector<int32_t>& seq, Sampler& plain_sampler);
};

// Which hidden the MTP head feeds to its NEXT depth step (draft-hidden-state chaining).
// CONFIRMED (REPORT-mtp.md; fork github.com/mistral/Mistral5-NemoChonk-Preview @16916ca8):
//   PostNorm (default): h'_j = mtp_norm(x_j + ffn_j), the vector the shared lm head reads.
//     - mistral_large5/nvidia/mtp.py:273-297: MistralLarge5MTPModel.forward returns
//       self.norm(x, residual) (single tensor); compute_logits (:399-400) adds no norm.
//     - v1/worker/gpu/spec_decode/mtp/speculator.py:12 MTPSpeculator ->
//       target_dependent_ar/speculator.py: _run_model (:330-337) uses the single returned
//       tensor as BOTH the logit hidden and the next step's hidden_states; _decode ->
//       update_draft_inputs (:427-439, kernel :661-676) copies it into the next step's
//       input together with the sampled draft token (:657-659).
//     - transformers_utils/configs/mistral.py:887-894: one shared module repeated depth times.
//   PreNorm: h'_j = x_j + ffn_j. A/B only (scored below PostNorm on real weights).
// The FIRST draft step uses the trunk's post-final-norm hidden of position L-2 (fork
// model.py:831 read_normed -> target last_hidden_states; speculator.py:150-184 copies the
// target hiddens; the drafter's input ids are the target's shifted by one with the newly
// sampled token last, :483-492), i.e. row P = (h_P, x_{P+1}) predicts x_{P+2}.
enum class MtpChain : uint8_t { PostNorm, PreNorm };

// MTP self-speculation over a NemoModel slot. ONE object implements the unified
// SpecSession (what MtpDecoder drives) and also both role halves, so an oracle drafter
// can be composed with this session's target side (tests).
// Protocol (seq = committed tokens, last not forwarded; pos(slot) == seq.size()-1):
//   propose: d_1 = MTP(h_{L-2}, seq[L-1]) at MTP row L-2 (valid forever: true inputs);
//            d_j = MTP(h'_{j-1}, d_{j-1}) at rows L-1.. (speculative; h' per MtpChain).
//   verify:  GDP snapshot, forward [seq[L-1], d_1..d_n] -> p_1..p_{n+1}.
//   verify:  (forward_verify keeps every GDP layer's projected inputs alive)
//   commit:  commit_target then commit_draft:
//     target: k accepted: truncate KV/indexer to L+k; if k < n rollback_verify: restore the
//             GDP snapshot and re-advance ONLY the GDP recurrences over the k+1 captured
//             projections (no model re-forward); keep h of position L-1+k.
//     draft:  MTP KV: truncate to L-1 rows, then ONE batched MTP pass (no lm head) appends the
//             rows of the newly committed positions from TRUE trunk hiddens (so every kept
//             MTP row has real inputs; vLLM's drafter "prefill" over the verified tokens).
class MtpSession final : public SpecSession, public DraftProvider, public TargetVerifier {
public:
    MtpSession(NemoModel& m, int slot, SamplerParams sp, uint64_t draft_seed, MtpChain chain = MtpChain::PostNorm);
    // Resets the slot, prefills the prompt (chunked), samples the first new token with
    // `first`, and builds the MTP rows for the prompt. Returns prompt + that token.
    std::vector<int32_t> start(const std::vector<int32_t>& prompt, Sampler& first);
    // SpecSession (+ the same-signature DraftProvider::propose / TargetVerifier::verify).
    void propose(const std::vector<int32_t>& seq, int max_n, DraftProposal& out) override;
    void verify(const std::vector<int32_t>& seq, const DraftProposal& d, const float** p_out) override;
    const std::vector<int>* const* verify_ids() const override { return t_.verify_ids(); }
    void commit(const std::vector<int32_t>& seq_after, const VerifyResult& r) override;
    // Role-half rollback hooks (commit() == commit_target(); commit_draft()).
    void commit_target(const std::vector<int32_t>& seq_after, const VerifyResult& r) override;
    void commit_draft(const std::vector<int32_t>& seq_after, const VerifyResult& r) override;
    uint64_t reforwards() const { return t_.rollbacks(); }   // partial-accept GDP re-advances
    MtpChain chain() const { return chain_; }

    // Teacher-forced draft quality over the first <= max_rows tokens of `prompt` (diagnostic:
    // bench --mtp-probe; resets the slot, leaves it reset). For each MTP row p-1 (inputs
    // h_{p-1}, x_p) and depth j = 1..3, the chained draft with TRUE tokens x_{p+1}..
    // predicts x_{p+j}; it is scored against the target distribution at position p+j-1:
    //   argmax_agree  P[argmax q == argmax p]   (= greedy acceptance at that depth)
    //   exp_accept    E[sum_x min(p(x), q(x))]  (= sampled acceptance, the session's
    //                                            SamplerParams applied to both sides)
    //   true_acc      P[argmax q == the actual next prompt token]
    // plus target_true_acc: P[argmax p == the actual next prompt token] (the ceiling).
    struct Probe {
        int rows[kMtpDepth] = {};
        double argmax_agree[kMtpDepth] = {};
        double exp_accept[kMtpDepth] = {};
        double true_acc[kMtpDepth] = {};
        double target_true_acc = 0.0;
    };
    Probe probe(const std::vector<int32_t>& prompt, int max_rows = 96);

private:
    NemoModel& m_;
    int slot_;
    SamplerParams sp_;
    Rng rng_;
    MtpChain chain_;
    SpecTarget t_;                                   // verify / commit_target
    std::vector<std::vector<float>> q_;              // draft distributions
};

}  // namespace nemo
