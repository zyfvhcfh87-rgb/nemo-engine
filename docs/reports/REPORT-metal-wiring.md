# REPORT — metal-wiring

This branch puts the verified Metal kernels into the model loop and settles the integration frictions that blocked doing so. Branch `metal-wiring`; all commits are local and unpushed:

| commit | content |
|---|---|
| `c064780` | **KV contract.** One DSA KV row layout, kvcache's two planes. DSA kernels, ref and test adapted. Duplicate definition removed. |
| `63a9803` | **MTP.** One `SpecSession` interface (F7) and explicit draft-hidden chaining (`MtpChain`). |
| `021f9de` | **Backend seam.** `Backend` interface and `CpuBackend`. Every model op is routed through it, bitwise equal to the golden. Also FP8 projections (F13), the GDP lower bound in the reference (F14) and the `mapping` accessor (F9). |
| `faa1c40` | **GDP lower bound in the kernel.** `gdp_gates` + `gdp_ref` lower bound, with tests. |
| `c76228a` | **Metal backend.** `MetalBackend`, `kernels/backend`, `tests/test_metal_equiv.cpp` + `tests/run_metal.sh` (opt + ASan/UBSan). |

**Memory constraints.** No weights or safetensors file was opened, mmapped or read, and `tekken.json` under `~/Downloads/**` was not read either. Every model in this report is synthetic (`tests/orch_synth.hpp`). The largest file is one metal-shaped mini model's `dense.bin`: 17.4 MB, mmapped. There are 7 variants under `build/metal/`, totalling about 125 MB on disk; only one or two are mapped at a time. The root Makefile is untouched.

How to run: `tests/run_metal.sh [opt|san|all]`. The suggested parent wiring is `test-metal: ; tests/run_metal.sh`.

---

## 1. Contract decisions

### 1.1 DSA KV row (F2): kvcache's planes are the single contract
The kernels used to have their own interleaved row: 528 B `[K e4m3×256 | V e4m3×256 | 4 fp32 scales]`. That definition is gone. The one contract now lives in `src/core/kvcache.hpp`, in the section "DSA main KV contract — THE single definition".

- **Layout.** There are two planes per DSA layer, K and V, each `[slot][token][row]`. A row is `[HD e4m3 codes | HD/128 fp32 pow2 scales]`: 264 B at HD = 256, so K+V is 528 B per token per layer.
- **Row size in the cache config.** `KVCache::Config::head_dim` is the plane row size in bytes, computed by `DsaDims::kv_plane_row_bytes()`.
- **Binding.** The GPU binds a plane buffer at the slot's byte offset and indexes rows from 0.
- **Why this side.** Adapting the kernels was cheaper than giving KVCache a third, scale-only plane. The store stays byte-level; only `dsa_kv_append` and the two `dsa_sparse_mqa*` kernels changed, as did `dsa_ref.py`.
- **Kernel signatures.**
  - `dsa_kv_append(k, v, kcache, vcache, params)`
  - `dsa_sparse_mqa{,_mma}(q, kcache, vcache, idx, o_part, lse_part, params)`
  - The MMA kernel loads the scale pair as `float2`. 264 is a multiple of 8, so the pair is aligned.
- **Timing.** DSA kernel timings were unchanged within about 1% (`make -C kernels/dsa test`).

### 1.2 Indexer row (F3): already compatible
The indexer uses a key plane `[N, 128]` e4m3 plus a scale plane `[N]` f32. The kernels already took these as two buffers, so only the contract note in kvcache.hpp was added.

### 1.3 Backend seam (`src/core/backend.hpp`)
`NemoModel` keeps all orchestration on the host: caches, arena, router, wide-residual bookkeeping and the norms. The numerics go through one object chosen at construction:

- **Selection.** `EngineConfig::backend` (`Cpu` | `Metal`), plus `backend_opts`. A test hook `backend_factory` lets a test build its own backend.
- **Ops.**
  - `matmul` handles BF16, F32 and FP8+scale.
  - `gdp_mixer` covers conv, gates, recurrence and out-gate, and advances the state in place.
  - `dsa_kv_append` and `dsa_indexer_k_append` write the cache rows.
  - `dsa_indexer_topk` covers scores and top-k.
  - `dsa_sparse_mqa` and `experts` (batched MXFP4 w1 → act → w2).
- **Memory.** `register_region` covers the weight mmaps, KV/indexer planes, GDP store and expert arena. Metal wraps each page-aligned region in one no-copy `MTLBuffer` and binds op arguments inside it at their byte offset. So the kernels write KV rows and recurrent state **in place**, and weights are read straight from the mmap. Any other pointer is staged through a scratch buffer.
- **CPU path.** `CpuBackend` calls the `cpu_ops` reference in exactly the old order. The orchestrator golden is still bitwise identical (12/12, same transcripts).
- **Metal requirements.** The kernels are compiled for the real head dims. `check_dims` throws unless:
  - GDP: DK = 128 and conv = 4;
  - DSA: HQ = 16, HD = 256, HI = 4, DI = 128, group = 128.

### 1.4 FP8 e4m3 projections: in-kernel decode
The weight is `W = e4m3(code) * scale[r / s_rows_block, c / s_cols_block]`.

- **Scale formats.** `qscale_weight` (or `weight_scale`) can be:
  - F32 `[rows, cols/32]`, the OCP MXFP8 (1,32) block;
  - F32 `[rows]` or a scalar;
  - U8 E8M0 exponents.
- **Decision: decode in the kernel, not expand at load time.** Codes stay 1 B per element, half the bandwidth and resident size of BF16. CPU decodes through a 256-entry LUT; Metal through `fp8_decode` in `dense_matvec_fp8`. Both multiply the decoded value by the scale exactly as the BF16 path would. FP8 codes×scale and the BF16 of the same values therefore give bitwise-identical logits on each backend (tested).
- **BF16 + `qscale_weight` with a `quantization.qformat_weight == "fp8_e4m3"` block in params.** These are quantized at load to the same codes and scales, matching the fork's `prepare_ml5_weights` and `quantize_weight_to_mxfp8`. They are kept in heap memory.
- **BF16 without a quantization block.** Served as BF16; the scale is ignored, as the fork does (`drop_trunk_quantization_without_scales`).
- **F8 without a scale** throws.
- **Not emulated:** dynamic activation quantization (`qscale_act` is consumed and ignored). The router gate stays BF16-only (F13 remainder).

### 1.5 GDP decay lower bound (F14)
The rule is `g = max(g, lb)` on the log decay (fork `gdp_log_decay.py:35`, `tl.maximum(log_decay, lower_bound)`). A null bound is a no-op.

- **Where it's applied:** `ref::gdp_log_decay`, which `gdp_core_token` uses; the `gdp_gates` kernel (`GateParams.has_lb/lb`); and `gdp_ref.gdp_gates(lower_bound=)`.
- **Parameter path:** params.json `gdp.decay.lower_bound` → `ModelParams` → `GdpParams` → both backends.

### 1.6 MTP: one interface and inferred draft chaining (F7)
- **Interface.**
  - `SpecSession { propose; verify; commit; }` is the unified interface.
  - `DraftProvider::commit_draft` and `TargetVerifier::commit_target` no longer clash.
  - `MtpSession` implements all three.
  - `MtpDecoder` takes a `SpecSession&`. A convenience constructor composes a separate drafter and verifier through `ComposedSession`, which is how the oracle tests plug in.
- **Chaining.** The default, `MtpChain::PostNorm`, feeds the head's post-`mtp_norm` output hidden into the next depth step. `PreNorm` is kept selectable.
- **Evidence** (fork @16916ca8):
  - `configs/mistral.py:887-894` describes a single shared sequential MTP module repeated `num_speculative_tokens` times.
  - `nvidia/mtp.py:273-297`: `forward` returns `self.norm(x, residual)`, and `compute_logits` (:399-400) applies no further norm. So the returned hidden is both the logit input and, under vLLM's `EagleProposer` "mtp" method, the next step's input.
- **Uncertainty.** The vLLM proposer is not in the sparse fork clone; that rule comes from memory of upstream vLLM, not from a file:line read. A DeepSeek-V3-style checkpoint would chain the pre-norm hidden, hence the switch.
- **Test.** A hand replay of `propose()` matches the q distributions bitwise for both chains, and rollback caches equal a fresh prefill for both.

---

## 2. Interface changes (complete list)

**`src/core/kvcache.hpp`**
- The DSA KV contract section was rewritten as the single definition, and an indexer note was added.
- `KVCache::Config::n_layers` and `IndexerCache::Config::n_layers` default to 8, down from 40 (F4).
- New: `IndexerCache::key_mapped_bytes()`, `scale_mapped_bytes()`.

**`kernels/dsa/dsa_kernels.metal`**
- The kernel's own 528 B row definition was removed. `PLANE_ROW = D + 4*(D/GROUP)`.
- New buffer signatures for `dsa_kv_append`, `dsa_sparse_mqa` and `dsa_sparse_mqa_mma` (§1.1).

**`kernels/dsa/dsa_ref.py`**
- New: `kv_plane_encode/decode`, `kv_planes_encode/decode`, `kv_plane_scales`.
- The `dsa_core` cache now uses the `kp`/`vp` planes.

**`kernels/gdp/gdp_kernels.metal` and `kernels/gdp/gdp_ref.py`**
- `GateParams` gains `has_lb` and `lb` (it was 4 words, now 6).
- `gdp_gates(..., lower_bound=None)`.

**`kernels/backend/backend_kernels.metal`** (new)
- `dense_matvec_{bf16,f32,fp8}(W, scale, X, Y, DenseParams{rows,cols,n,s_rows,s_cols})`
- `ffn_act(h, ActParams{n,c})`

**`src/core/backend.hpp`, `backend_cpu.cpp`, `backend_metal.mm`** (new)
- `BackendKind`, `BackendOptions{source_root, expert_batch}`, `GdpProj`, `ExpertShape`, `ExpertCall`, `class Backend`.
- `make_cpu_backend()`, `make_backend(kind, opts)`, and `make_metal_backend(opts)` (built only with `-DNEMO_METAL`).

**`src/core/cpu_ops.hpp/.cpp`**
- New: `enum class WDType{BF16,F32,F8E4M3}`, `wdtype_of`, `struct DenseW`, `matvec(const DenseW&, x, y)`.
- `GdpParams::has_lower_bound` and `lower_bound`.
- `float gdp_log_decay(const GdpParams&, int h, float a)`.

**`src/core/mtp.hpp/.cpp`**
- New `class SpecSession`.
- Renamed: `DraftProvider::commit` → `commit_draft` (now optional, default no-op) and `TargetVerifier::commit` → `commit_target`.
- New `ComposedSession`.
- `MtpDecoder(SpecSession&, vocab, seed, depth)`; the `(DraftProvider&, TargetVerifier&, …)` constructor is kept.

**`src/core/model.hpp/.cpp`**
- `ModelParams::quant_fp8`.
- `EngineConfig::backend`, `backend_opts`, `backend_factory`, `profile`.
- New `struct OpProfile` and `NemoModel::profile()` / `clear_profile()` / `backend()`.
- `TRef` gains `scale`, `s_rows`, `s_cols` and `dense()`.
- `MtpChain`. `MtpSession(NemoModel&, slot, SamplerParams, draft_seed, MtpChain = PostNorm)` is now a `SpecSession`; `draft()`/`target()` were removed.
- `mtp_step(..., float* h_out, float* h_pre = nullptr)`.
- `logits_of` and `dense_ffn` are no longer `const`. The backend is a member, destroyed first.

**`src/core/weights.hpp/.cpp`**
- `std::pair<const uint8_t*, size_t> WeightStore::mapping(const std::string& file) const` (F9).

**`src/core/arena.hpp`**
- `const uint8_t* ExpertArena::base() const`.

**`tests/orch_synth.hpp`**
- New `MiniDims` fields:
  - `fp8`: `""` / `f8` / `bf16q` / `bf16` encodings of the DSA projections;
  - `gdp_lb` and `gdp_lower_bound`;
  - `out_gain`: a conditioning knob, §4.
- New `Writer::proj`.
- With all defaults, the model is byte-identical to before.

---

## 3. Friction dispositions (REPORT-orchestrator.md F1–F16)

| # | friction | disposition |
|---|---|---|
| F1 | params-not-in-manifest | **Already fixed** on main (569620d): the converter copies params.json and tekken.json. |
| F2 | dsa-kv-row-vs-kvcache-planes | **Fixed** (c064780), §1.1. |
| F3 | indexer-row-layout | **Fixed / no change needed**: the kernels already take key and scale as two buffers (§1.2). The contract note was added. |
| F4 | stale-kv-ladder | **Fixed**. The ladder was settled in 569620d; the `Config::n_layers` defaults 40 → 8 here. |
| F5 | ladder-128k-rounding | **Already fixed** (design-notes row reads 0.54 GB). |
| F6 | cachedims-indexer-sharing | **Left.** `CacheDims` only feeds the budget arithmetic, and `NemoModel` already sizes `IndexerCache` from `schedule.n_indexer`. Not on the path of items 1–5. |
| F7 | mtp-commit-signature-clash | **Fixed** (63a9803), §1.6. |
| F8 | arena-raw-spans | **Left.** `ExpertLayout` derives the part offsets once, and `ExpertShape` carries them to both backends. Moving them into the arena or manifest is a converter-format change. |
| F9 | weightstore-no-paths | **Fixed**: `WeightStore::mapping(file)`. The Metal backend wraps the dense mapping in place. The arena reader still opens `experts.bin` itself, which is harmless. |
| F10 | tokenizer-ignores-config-sections | **Left.** Unrelated to the compute path, and the real tekken.json may not be read here. |
| F11 | gdp-ref-module-constants | **Left.** The C++ reference has explicit dims and is the oracle for both backends. The Python ref stays at kernel dims, which is what its kernel test needs. |
| F12 | converter-mtp-layer-72 | **Left.** Both sides must change together, and it doesn't block anything here. |
| F13 | router-gate-bf16-only / FP8 projections | **Fixed for projections** (§1.4): every `wref` projection (DSA, indexer, GDP, MoE down/up/shared, dense FFN, output, MTP) accepts F8 + scale or quantized BF16. **Left:** the router gate stays BF16 (`router::router_logits` contract; the fork's gate is BF16). |
| F14 | gdp-decay-lower-bound | **Fixed** (021f9de + faa1c40), §1.5. The "not applied" schedule note is removed. |
| F15 | mtp-kv-unbudgeted | **Left**, together with F6 (budget arithmetic only; the MTP KV is allocated and registered for Metal). |
| F16 | pattern-vs-manifest-authority | Already decided (manifest wins); unchanged. |

**Other frictions found and fixed while doing this:**
- `tests/test_dsa.py`'s `Plan._path` didn't create `build/io` (a FileNotFoundError on a clean tree).
- MSL rejects `[[buffer(n)]]` on unnamed parameters.
- The random synthetic model is chaotic, so it can't be compared across backends (§4). Fixed with the `out_gain` knob and a conditioned variant.

---

## 4. Tolerances, and why

The metric is the one `tests/test_gdp.py` uses: elementwise `|a−b| / max(|b|, 1e-2·max|b|)`, reported as the max. rel-L2 per vector is printed alongside.

| check | tolerance | observed | why |
|---|---|---|---|
| Codec ops on identical inputs: `dsa_kv_append` (staged and in-place region), `dsa_indexer_k_append`, top-k selections | **exact (bytes)** | 0 bytes differ across 3×80 in-model calls and the op tests | Pure fp32 elementwise math plus RNE encode; same operations on both sides. |
| FP8 codes×scale vs BF16 of the same values; F8 vs BF16+qscale vs BF16 model logits | **exact** | bitwise, CPU and Metal | The decoded weight is identical; the accumulation order is identical within a backend. |
| Metal chunk 1 vs chunk 64; Metal rollback caches vs a fresh Metal prefill | **exact** | bitwise | Per-token math does not depend on chunking. |
| Every op on identical inputs, including the logits readout (lockstep, 2705 calls per model × 3 models) | **5e-4** (user bound 1e-3) | matmul 1.2e-4, experts 1.1e-4, GDP y 3.7e-5, GDP state 8.5e-6, sparse MQA 3.7e-5 | fp32 reassociation only: `simd_sum`/fma vs the CPU's sequential sum, and GDP norms f32 vs f64. The worst case is a K = 4096 `wo` near-zero output. |
| End to end, free-running, conditioned base model: prompt 40, prefill chunks {1, 64}, 12 decode steps | **1e-3** | **1.4e-5** (rel-L2 1.7e-7); argmax 13/13; greedy transcript identical; KV bytes 99.9995% identical | The user's bf16-activation bound. |
| End to end, FP8 and lower-bound variants | flip envelope: **0.25 elementwise, 5e-3 rel-L2**, plus an identical greedy transcript | 5.0e-2 / 8.1e-4 (FP8), 6.5e-2 / 1.0e-3 (lb); transcripts identical | See below. |

**Why end to end can't be held to 1e-3 in general.** The model rounds activations at quantizers:
- bf16 on every wide-residual read (`wide_read_norm`);
- e4m3 on the KV and indexer codes;
- discrete top-k and router selections.

A 1e-5 backend difference sometimes lands on a rounding boundary and moves one element by one ulp. That's a 2⁻⁸ step for bf16, and one such flip at the readout read moves the logits by about 5e-2 elementwise (near-zero logits, under the floor) or about 1e-3 rel-L2.

This is not a Metal artifact. The test runs a control in which the CPU model is compared against itself with ±1e-6 relative noise on every matmul output:
- **Conditioned model:** 2.0e-2 elementwise, 2.6e-4 rel-L2.
- **Raw random model:** 1.4e+2. The raw model is chaotic: unit-gain residual updates plus `max_forget 0.25` plus top-8 selection near-ties amplify a 1e-6 perturbation by about 3-5× per layer, to O(1).

Bitwise CPU/Metal identity would remove the flips, but it isn't possible here: the CPU GDP reference uses f64 norms, and Apple GPUs have no fp64.

**The test therefore uses two models.**
- **Conditioned (`out_gain` 0.01, `max_forget` 0, DSA top-k 64 ≥ every context used).** Each block is a small update on a persistent residual, as in a trained network. It is used for every cross-backend end-to-end and transcript comparison. The base model is the deterministic no-flip witness, and the strict 1e-3 is asserted there.
- **Raw selective (top-8).** Used where the comparison is per op (lockstep) or entirely within Metal.

Selective top-k is still covered across backends: by the op tests and by in-model lockstep (40 top-8 calls, bitwise identical).

---

## 5. Which golden-transcript properties carry over to the Metal path

| property (CPU orchestrator suite) | on Metal |
|---|---|
| Prefill chunk invariance (bitwise) | **Carries over** within the backend: chunk 1 == chunk 64 for every logit. |
| Greedy decode == golden from reference components (bitwise) | **Does not carry over bitwise.** The reference components are the CPU ops. Replaced by: logits within 1e-3 of CPU (conditioned) and an identical free-running greedy transcript. |
| Arena: prefetch(N+1) strictly before fetch(N+1); invariants | **Carries over**: 27/27 on both test models, invariants clean, no exhaustion. Experts are pinned in batches of 64, in ascending order. |
| Greedy MTP self-speculation == target greedy | **Carries over** (raw and conditioned). On the conditioned model it also equals the **CPU** MTP transcript. |
| Oracle drafts: k-hist `[0 1 0 3]`, 1 re-forward, rollback caches == fresh prefill (bitwise) | **Carries over** exactly (both models). |
| Sampled MTP: deterministic per seed, seed-sensitive, rollback caches == fresh prefill | **Carries over**: (41,42) twice gives an identical transcript; (41,43) differs; caches equal. |
| Sampled acceptance rate 0.070 | Not compared (needs bitwise logits). |
| `dsa.sharing` golden | **Not run on Metal.** The sharing model in the orchestrator suite is not metal-shaped; open item. |
| Chat template, tokenizer, params/manifest contract errors | Backend-independent; unchanged. |

---

## 6. Backend timing (synthetic model, Apple M5 Max)

The model has dim 64; DSA 16×256 with indexer 4×128; GDP 2×128×16 NH3; 16 experts of 32×64. Each figure is µs per layer call, meaning one layer over one forward chunk, and includes the host glue inside the layer (projections, wide-residual work, routing). `forward` is µs per whole forward. All experts are resident (arena 512 slots, after warm-up). From `tests/run_metal.sh opt`, `-O2`:

| op class | prefill-64 CPU | prefill-64 Metal | decode CPU | decode Metal |
|---|---:|---:|---:|---:|
| GDP mixer (32 layers) | 1782 | 1238 | 28.2 | 1069 |
| DSA mixer (8 layers) | 19910 | 1774 | 410 | 1536 |
| MoE FFN (28 layers) | 528 | 2165 | 9.1 | 682 |
| dense FFN | 206 | 286 | 3.3 | 266 |
| readout | 37 | 138 | 30.9 | 135 |
| **forward** | **232 641** | **116 572** | **4 496** | **66 833** |

**Reading the table:**
- **Prefill.** Metal is 2× faster per forward, driven by DSA (11×) and GDP (1.4×) at real head dims.
- **Decode.** Metal is 15× slower per forward. Every op is its own command buffer, committed and waited on (≈130 µs per round trip), and a GDP layer issues 8 of them. At dim 64 the CPU's math is negligible. Real-dim decode was not measured (no real model).
- **MoE.** Metal MoE is slower in both modes: the per-token routing on the host plus one command buffer per expert batch dominate.

These numbers measure the correctness-first integration, not the kernels. The kernels' own timings are in REPORT-dsa/gdp/mxfp4 and are unchanged.

---

## 7. Tests

**`tests/run_metal.sh all`** runs:
1. **opt** (`-O2`): **9/9 tests, 78 checks, 0 failed**.
2. **san** (ASan + UBSan + float-divide-by-zero, `-fno-sanitize-recover=all`): **9/9**, same numbers.

Tests in `tests/test_metal_equiv.cpp`:
1. **ops.** Each backend op on identical inputs at real head dims:
   - matmul BF16/F32/FP8 with (1,32), per-row and per-tensor scales;
   - KV append, staged and in place in a registered region, with a scale floor;
   - indexer append, top-k including the short-prefix padding, sparse MQA;
   - GDP mixer over 9+1 tokens with state carried, with and without a lower bound;
   - experts, plus `check_dims` rejection.
2. **Lockstep** (raw top-8, FP8, lower-bound models). Every op of real forwards (prefill 40 + 4 decode steps) runs on both backends, and the CPU result is kept so no error accumulates. Per-op stats are printed.
3. **End to end** (§4), including the noise controls.
4. **Metal path, raw model:** arena order, greedy MTP, oracle rollback and sampled rollback.
5. **Metal path, conditioned model:** the same, plus MTP transcripts equal the CPU's.
6. **FP8:** the F8 / BF16+qscale / BF16 variants are bitwise equal per backend; Metal vs CPU; nothing left unconsumed.
7. **Lower bound:** the reference clamp is exact; the bound changes the logits; a −1e9 bound is bitwise equal to null on both backends; Metal vs CPU.
8. **Timing table.**

`NEMO_DIAG=1` additionally prints an op-by-op CPU-vs-Metal drift trace. That trace is how the bf16-flip amplification was located.

**Existing suites after the final commit:**

| suite | result |
|---|---|
| `make test-router` | 17/17 |
| `make test-gdp` | 38/38 (was 36) |
| `make -C kernels/dsa test` | 55/55 |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 18/18 + 18/18 |
| `tests/run_orchestrator.sh all` | 12/12 + 12/12; golden transcripts unchanged |

`make test` was **not run in full**. Its `test-core` target mmaps a real weights directory and `test-tokenizer` reads the real tekken.json from `~/Downloads/NemoChonkNano`, both forbidden here. Neither touches code changed on this branch.

---

## 8. Open items

- **Per-op synchronisation.** Each Metal op is one command buffer with a wait, and the norms, wide residual and routing run on the host between ops. The next step is one command buffer per layer (or per forward) with activations resident in GPU buffers and host work moved into kernels (rmsnorm, wide read/write, router). That should turn decode from 15× slower into a win.
- **Dense FFN activation on the host.** The standalone dense FFN runs `ffn_act` on the host between two Metal matmuls; it could be fused with the MXFP4 expert path's `ffn_act` kernel.
- **Heap-resident tensors are copied on every Metal call.** These are the BF16+qscale weights quantized at load and the f32 conversions in `own_u8_`/`own_f32_`. Fix: allocate them page-aligned and register them.
- **Dense matvec is a plain lane-strided simd reduction.** There is no tiling for prefill (a GEMM kernel) yet.
- **Real-dim timings and real-weight equivalence** are unmeasured (forbidden here).
- **Sparse MQA uses `nsplit = 1`,** so there is no split-K merge for long contexts. The `dsa_mqa_merge` kernel exists and isn't wired.
- **`dsa.sharing` on Metal is untested** (needs a metal-shaped sharing model).
- **MTP chaining** is inferred (§1.6); A/B `PostNorm` vs `PreNorm` on real weights.
- **Activation MXFP8 quantization is not emulated** (`qscale_act` is ignored).
- **F6, F8, F10, F11, F12, F15** and the router-gate part of F13 are left; see §3 for reasons.
