# REPORT-perf-dsa-indexer — long-context DSA indexer: reusable scores scratch, simdgroup-matrix scores, multi-threadgroup top-k

Branch `perf-dsa-indexer`, off main `09ed57e`. Synthetic tensors and synthetic mini-models only:

- No real weights, `tekken.json`, `params.json` or `manifest.json` were opened.
- `nemo` / `NemoEngine.app` was never run; `make -f tests/diag.mk nemo` was compile-only.
- The real-weight checks are the parent's job (§7).

Device: Apple M5 Max (40 GPU cores), runtime-compiled kernels.

## 0. Summary

- **Three changes, all bitwise identical to the pre-round kernels.** Scores, selected indices, order,
  ties and −1 padding are unchanged on every shape tested. **No numerics change**, so no PPL/MCQ eval is
  needed, and the greedy, needle and chunk hashes must reproduce exactly.
  1. **Scores scratch → one private reusable buffer.**
     - Before: each `dsa_indexer_topk` call staged its `[n, keys]` fp32 scores through the shared
       staging buffer. A deferred prefill chunk held all 8 layers' scores until its command buffer
       completed.
     - 128K, chunk 64: 8 × 33.6 = **268 MB staged → 33.6 MB private**, with a measured staging peak of
       **0.0 MB**.
     - 1M context: 2 GiB per chunk plus doubling → **64 MiB cap** (4 bitwise row passes).
  2. **Indexer scores on simdgroup matrices** (`dsa_indexer_scores_mma`) for calls of ≥ 16 rows,
     i.e. prefill chunks.
     - On M5 Max, Apple's simdgroup MMA accumulates each 8-term step as a sequential fma chain, so it
       reproduces the scalar kernel's fp32 sums bit for bit.
     - Evidence: a probe over 524K outputs, ~73% of which round, so the summation order is really
       exercised.
     - An init probe gates the route, so a device that differs keeps the scalar kernel.
     - 64-row prefill chunk: scores **1.4× (4K) → 2.0× (128K) faster**.
  3. **Multi-threadgroup exact top-k** (`dsa_topk_mt_*`, a 3-pass radix select) for calls of ≤ 16 rows
     (decode, verify) at ≥ 16,384 keys.
     - Exact by construction: the same K-th key, the same tie rule, the same ordered emission.
     - Decode top-k at 128K: **133 → 17 µs per layer (7.8×)**. Decode scores + top-k: 170 → 54 µs
       (3.2×).
- **Synthetic per-layer saving** (scores + top-k GPU time, §3):

  | context | decode, 1 row | 64-row prefill chunk |
  |---|---|---|
  | 4K | 0 | −23 µs |
  | 32K | −18 µs | −168 µs |
  | 64K | −57 µs | −359 µs |
  | 128K | −116 µs | −774 µs |

- **Expected on real weights:**
  - **Decode p50 −0.9 ms at 128K** (16.0 → ~15.1 ms), −0.45 ms at 64K, −0.15 ms at 32K. 4K / 8K
    are unchanged: decode there runs the same kernels as before.
  - **Prefill up to ~1.5% faster for a 128K prompt** (~6 s of GPU time) and < 0.5% at 32K.
  - **Short context is unchanged bit for bit.** Decode takes the same kernels. Prefill chunks use
    the MMA scores, which are bitwise the scalar kernel's.
- **Recommended defaults: both routes on** (`dsa_scores_mma = −1`, auto via the init probe;
  `dsa_topk_mt_min = 16384`). Off-switches for A/B: `NEMO_DSA_SCORES_MMA=0`,
  `NEMO_DSA_TOPK_MT_MIN=0`.

## 1. What changed

| file | change |
|---|---|
| `src/core/backend_metal.mm:713-788` | `dsa_indexer_topk` rewritten. Scores go to the private `dsa_scores_` in row passes of ≤ `dsa_scores_bytes`. Scores route: `q1` (1 row) / `q8` (2–15 rows) / `mma` (≥ 16 rows, probe-gated). Top-k route: `dsa_topk` / `dsa_topk_mt_*` (≤ 16 rows, ≥ `dsa_topk_mt_min` keys) |
| `src/core/backend_metal.mm:790-810` | `topk_mt_layout` (segment length a multiple of 2048, ~64 segments per row, ≤ 256); `grow_private` (private buffer, doubling, old buffer retained by queued work) |
| `src/core/backend_metal.mm:812-862` | `scores_mma_probe()`: init probe. Adversarial synthetic inputs, `q8` vs `mma` memcmp, ~1 ms |
| `src/core/backend_metal.mm:93-109` | `ScoreMmaParams`, `TopkMtParams`, `scores_mma_kpt` (keys per threadgroup: 512..64, ≥ ~128 threadgroups) |
| `src/core/backend_metal.mm:179-181, 192-195, 215-220` | env overrides `NEMO_DSA_SCORES_MMA`, `NEMO_DSA_TOPK_MT_MIN`, `NEMO_DSA_TOPK_MT_SEG` (tuning); load the new kernels; run the probe at init |
| `src/core/backend_metal.mm:1234-1247` | `dsa_indexer_info()`, `scratch_stats()` overrides |
| `src/core/backend_metal.mm:1513-1527, 381` | `stage()` tracks retired bytes and the staging peak (`stage + retired`), reset at `wait()` |
| `src/core/backend_metal.mm:1572-1579` | members `dsa_scores_`, `dsa_topk_`, `kTmtMaxSeg = 256`, `kTopkMtMaxRows = 16`, route flags |
| `src/core/backend.hpp:119-139` | `BackendOptions::dsa_scores_mma` (−1 auto), `dsa_topk_mt_min` (16384), `kDsaScoresMmaMinN` (16), `dsa_scores_bytes` (64 MiB) |
| `src/core/backend.hpp:318-331` | `Backend::DsaIndexerInfo` / `dsa_indexer_info()`, `Backend::ScratchStats` / `scratch_stats()` |
| `kernels/dsa/dsa_kernels.metal:206-333` | `fp8x4_to_half4_div256`, `ScoreMmaParams`, `dsa_indexer_scores_mma` |
| `kernels/dsa/dsa_kernels.metal:437-649` | `TopkMtParams`, `dsa_topk_mt_clear`, `topk_mt_scan`, `dsa_topk_mt_hist{0,1,2}`, `dsa_topk_mt_count`, `dsa_topk_mt_emit` |
| `src/diag/tracer.hpp` | the tracing backend forwards `dsa_indexer_info` / `scratch_stats` |
| `src/app/engine_host.cpp:741-747` | init event gains `"dsa_indexer":{"scores_mma":…,"scores_probe":…,"topk_mt_min":…}` |
| `tests/test_dsa.py` | `test_scores_mma`, `test_topk_mt`, layout mirrors `scores_mma_kpt` / `topk_mt_layout`, `adversarial_indexer` |
| `tests/test_longctx.cpp:801-902` | §5b `test_indexer_routes`: route equivalence, plus scratch reuse across 8 deferred layers |
| `tools/dsa_indexer_bench.py` | new: synthetic GPU-time microbench of every route, with selection-hash equality |

The pre-round `dsa_indexer_scores_q{1,8}` and `dsa_topk` kernels are untouched. They remain the scalar
fallback and the reference every test compares against.

## 2. Design

### 2.1 Reusable private scores scratch

- **Lifetime.** A call's scores are dead once its top-k has run. They therefore live in **one** private
  `MTLBuffer` (`dsa_scores_`) reused by every call and every layer, the same pattern as `mqa_part_` /
  `mma_part_`.
- **Ordering.** The serial compute encoder plus Metal's tracked hazards order layer l's top-k read
  before layer l+1's scores write, in deferred and synchronous mode alike.
  - The buffer uses the default (tracked) hazard mode.
  - Command buffers come from `[q_ commandBuffer]`, which retains references. When `grow_private`
    replaces a too-small buffer, the old one stays alive for queued work that still binds it.
- **Bound.** A pass holds at most `dsa_scores_bytes` = 64 MiB.
  - A larger call runs in row passes, rounded to whole 16-query MMA tiles. This happens only above
    256K keys for a 64-row chunk.
  - A query's scores and selection depend on its own row alone, so a pass split is bitwise.
    `test_longctx` forces 1 MiB passes to prove it.
- **Top-k state.** The multi-threadgroup top-k state (`dsa_topk_`, `rows × (5128 + 16·nseg) × 4` B,
  ≤ 16 rows) is reused the same way.
- **Reporting.** `Backend::scratch_stats()` reports every private reusable buffer: DSA scores, top-k
  state, MQA partials and MMA planes. It also reports the staging buffer, its retired copies and their
  peak.

### 2.2 Scores on simdgroup matrices (bitwise)

The scalar kernel computes, per query c, head h and key s:

- `acc = fma-chain over d = 0..127 of q8[c,h,d] · k8[s,d]`, where q8 is the per-row fp8 quantized
  query and k8 is the e4m3 key;
- then `score += relu(acc · kscale[s]) · w'[c,h]` over h = 0..3.

`dsa_indexer_scores_mma` computes the dot products as a `[16 queries × 4 heads] × 128` by
`128 × [32 keys]` product on `simdgroup_half8x8` fragments, accumulating in fp32 over the 16 dim
blocks in order. The prologue (q quantization) and the epilogue (relu · kscale · w' over heads 0..3,
causal −inf) are the scalar kernel's code, verbatim. Why the result is bitwise:

1. **Every input is exact in fp16.** Keys are decoded as `value · 2^-8` by the attention kernels' shift
   decode, so e4m3 subnormals become fp16 subnormals exactly. q8 values are e4m3 values, which are fp16
   normals.
2. **Every product is exact in fp32** (3 + 3 mantissa bits). Every nonzero partial sum is a multiple of
   2^-26, so there are no fp32 subnormals and `acc · 256` is exactly the unshifted sum.
3. **What remains is the summation order.** The kernel matches the scalar fma chain over d = 0..127 if
   and only if the hardware's 8×8×8 step accumulates each output as a sequential fma chain over its
   8 terms.
   - The probe (`build/probe/`, not committed) found this holds on M5 Max for float8x8 and half8x8
     inputs with float accumulate: **524,288 / 524,288 outputs** were bitwise equal to the sequential
     chain.
   - ~73% of those outputs differ from the correctly rounded sum, so the order is genuinely observed,
     not masked by exact arithmetic.
   - The MetalPerformancePrimitives `matmul2d` (tensor units) is **not** bitwise: 5,949,447 /
     8,388,608 outputs differ. It was rejected.
4. **The backend never assumes (3).** With `dsa_scores_mma = −1` (the default), an init probe
   (`backend_metal.mm:812-862`, ~1 ms) runs both kernels on adversarial synthetic inputs and enables
   the route only on a bitwise match. Otherwise the scalar path stays.
   - The probe inputs cover every finite e4m3 code, ±0, subnormals, q rows from 2^-12 to 2^8, mixed-sign
     w, a causal edge, and partial query and key tiles.
   - `tests/test_dsa.py` re-checks the kernel at 4 keys-per-threadgroup values. `test_longctx`
     re-checks it through the backend.

**Threshold.** MMA is used only for calls of ≥ 16 rows; one MMA tile is 16 queries. Smaller calls
(decode, verify) keep `q1` / `q8`.

**Launch shape** (`scores_mma_kpt`). A threadgroup is latency-bound: ~47 µs at 256 keys whatever the
call size. Keys per threadgroup therefore follow two rules:

- **Large calls:** target ~1024 threadgroups at 256–512 keys each. `kpt = 2048` measured slower: 1,176
  vs 960 µs at 128K × 64.
- **Small calls:** drop the floor to 128, then 64 keys, while that keeps ≥ 128 threadgroups.

This was tuned with 400-iteration runs:

| keys × rows | q8 | kpt 64 | kpt 128 | kpt 256 | rule picks |
|---|---|---|---|---|---|
| 576–2K × 16 | 21–25 | **19–22** | 28–31 | 46–48 | 64 |
| 4K × 16 | 22 | **22** | 28 | 47 | 64 |
| 16K × 16 | 69 | 59 | **50–53** | 56 | 128 |
| 4K × 64 | 69 | 60 | **47–51** | 54 | 128 |
| 8K × 64 | 116 | 101 | 85 | **79** | 256 |
| 16K × 64 | 215 | 181 | 149 | **138** | 256 |

With the 256-key floor only, 4K × 16 had been 2× slower than `q8`. With the rule, MMA is ≥ `q8`
everywhere (§3).

### 2.3 Multi-threadgroup exact top-k

`dsa_topk` runs one 1024-thread threadgroup per row. At decode that is **one GPU core** scanning 128K
scores: ~133–150 µs per layer.

`dsa_topk_mt_*` cuts each row into `nseg` segments (2048 keys at ≤ 128K, so 64 threadgroups at 128K).
It runs a 3-pass radix select (11 / 11 / 10 bits) over the same order-preserving uint key
(`score_key`: −0 == +0, NaN above +inf), with device-atomic histograms per row. The 6 dispatches:

1. **clear**: zero the row's histograms.
2. **hist0 / hist1 / hist2**: bits 31..21 / 20..10 / 9..0.
   - Each threadgroup first re-derives the previous passes' prefix and remaining rank with one
     descending scan of the previous histogram.
   - It then adds its segment's prefix-matching keys to the pass histogram: a threadgroup histogram
     first, then one device atomic per non-empty bin.
3. **count**: derive Ks (the K-th largest key) and r = K − #(> Ks). Write per-slab counts of `> Ks` and
   `== Ks`, where a slab is one simdgroup's contiguous eighth of a segment.
4. **emit**, per slab:
   - offset = Σ(> Ks) + min(r, Σ(== Ks)), both sums over earlier slabs;
   - then `dsa_topk`'s ordered emission: `> Ks` always, `== Ks` while the tie budget lasts.
   - Output is ascending positions, −1 padded. Rows with n ≤ K select 0..n−1.

**Exactness.**
- Ks and r are the unique K-th largest key and its tie budget, whatever the digit split.
- Ties at Ks go to the lowest positions because slabs are summed in position order.
- Atomics only add integers, so their order is irrelevant.
- The selection is therefore `dsa_topk`'s exactly.

**Routing.** These thresholds come from whole-plan times (scores + top-k in one command buffer,
400 iterations):

- **≤ 16 rows** (`kTopkMtMaxRows`).
  - 32-row calls lost 8 µs at 16K–32K keys, broke even at 64K, and won only at 128K.
  - 64-row calls lost at every length (+14 to +54 µs): one threadgroup per row already fills the GPU.
- **From 16,384 keys** (`dsa_topk_mt_min`). The whole-plan delta of MT vs base:

  | rows | 8K | 12K | 16K | 24K | 32K |
  |---|---|---|---|---|---|
  | 1 | +7.7 µs | +2.7 µs | −2.7 µs | −10.1 µs | −15.7 µs |
  | 4 | −1.8 µs | +1.5 µs | −3.9 µs | −12.0 µs | −17.6 µs |

  The break-even is ~14K keys.

## 3. Synthetic microbench before / after

Command:

```bash
.venv/bin/python tools/dsa_indexer_bench.py --keys 4096,8192,16384,32768,65536,131072 \
    --rows 1,4,16,64 --iters 400 --variants base,auto --json
```

- Run twice; the table gives the minimum of the 2 runs, in µs.
- Kernel GPU time on the `kernels/dsa` harness, real DSA dims (HI 4, DI 128, top-k 2048).
- Synthetic random e4m3 keys and pow2 scales; the last `rows` queries of a `keys`-long context.
- `base` = the pre-round kernels. `auto` = the backend's default routing.
- "scores + top-k" is the whole plan run back-to-back in one command buffer.
- **Every one of the 24 shapes produced the same selection hash in both variants.**

| keys | rows | route (after) | scores before → after | top-k before → after | scores + top-k before → after | speedup |
|---|---|---|---|---|---|---|
| 4,096 | 1 | q1 + topk | 5 → 5 | 7 → 7 | 12 → 12 | 1.00× |
| 4,096 | 4 | q8 + topk | 21 → 25 | 7 → 8 | 29 → 30 | 0.97× |
| 4,096 | 16 | mma + topk | 21 → 22 | 7 → 7 | 38 → 30 | 1.27× |
| 4,096 | 64 | mma + topk | 67 → 47 | 11 → 11 | 83 → 60 | 1.37× |
| 8,192 | 1 | q1 + topk | 5 → 5 | 11 → 14 | 17 → 17 | 0.97× |
| 8,192 | 4 | q8 + topk | 21 → 21 | 11 → 11 | 40 → 33 | 1.24× |
| 8,192 | 16 | mma + topk | 36 → 35 | 11 → 12 | 50 → 47 | 1.06× |
| 8,192 | 64 | mma + topk | 117 → 79 | 18 → 18 | 137 → 99 | 1.38× |
| 16,384 | 1 | q1 + mt | 7 → 7 | 18 → 16 | 26 → 24 | 1.07× |
| 16,384 | 4 | q8 + mt | 37 → 38 | 20 → 18 | 57 → 56 | 1.02× |
| 16,384 | 16 | mma + mt | 68 → 51 | 20 → 20 | 93 → 71 | 1.30× |
| 16,384 | 64 | mma + topk | 211 → 136 | 32 → 31 | 243 → 169 | 1.43× |
| 32,768 | 1 | q1 + mt | 12 → 12 | 34 → 17 | 47 → 29 | 1.62× |
| 32,768 | 4 | q8 + mt | 67 → 67 | 35 → 17 | 123 → 86 | 1.43× |
| 32,768 | 16 | mma + mt | 117 → 81 | 37 → 26 | 151 → 110 | 1.37× |
| 32,768 | 64 | mma + topk | 414 → 244 | 61 → 61 | 474 → 306 | 1.55× |
| 65,536 | 1 | q1 + mt | 20 → 20 | 74 → 16 | 94 → 37 | 2.56× |
| 65,536 | 4 | q8 + mt | 115 → 114 | 77 → 19 | 204 → 135 | 1.52× |
| 65,536 | 16 | mma + mt | 212 → 141 | 80 → 42 | 291 → 186 | 1.57× |
| 65,536 | 64 | mma + topk | 825 → 453 | 137 → 138 | 954 → 595 | 1.60× |
| 131,072 | 1 | q1 + mt | 37 → 35 | 133 → 17 | 170 → 54 | **3.16×** |
| 131,072 | 4 | q8 + mt | 211 → 210 | 149 → 27 | 356 → 241 | 1.48× |
| 131,072 | 16 | mma + mt | 414 → 251 | 162 → 72 | 566 → 328 | 1.73× |
| 131,072 | 64 | mma + topk | 1649 → 841 | 273 → 274 | 1919 → 1145 | **1.68×** |

**Reading the table.**
- Rows where the route is unchanged (4K / 8K × 1 and × 4) show the noise: ±3 µs, up to ±15% on
  ≤ 40 µs plans.
- Short-run (60-iteration) measurements are much noisier, 2–5× at ≤ 30 µs kernels, because the GPU
  does not clock up. Every tuning decision here used 400-iteration runs.
- The engine runs these kernels inside a busy decode or prefill command buffer, which is closer to the
  long runs.
- **Decode (1 row) per layer:** −116 µs at 128K, −57 µs at 64K, −18 µs at 32K, 0 below 16K. Over the
  8 DSA layers that is **−0.93 / −0.46 / −0.14 ms per decode step**.
- **Verify (4 rows):** −115 µs per layer at 128K. The remaining 210 µs of 4-row `q8` scores is the next
  lever (§8).
- **Prefill (64-row chunks) per layer:** −23 µs (4K) to −774 µs (128K).
  - A 128K prompt is 2,048 chunks × 8 layers. With the saving roughly linear in position, that is
    ≈ 8 × 2,048 × 387 µs ≈ **6.3 s of GPU time**, ~1.5% of a ~6.5 min prefill. This holds only if the
    indexer is on the prefill critical path; expert streaming may hide part of it.
  - The 64-row top-k is unchanged (§2.3).

## 4. Scratch memory math

Scores take `rows × ld × 4` B, with ld = keys rounded up to 4; there are 8 DSA layers per chunk.

| case | before (staged, shared) | after (private, reused) |
|---|---|---|
| deferred prefill chunk 64 at 128K keys | 8 × 33.6 MB = **268 MB** live until the chunk's command buffer completes. The staging buffer doubles to fit: from cold, 64 + 128 + 256 MiB = 448 MiB transient, with 256 MiB kept for the process lifetime | **33.6 MB** (one call); staging peak **0.0 MB** (measured, `test_longctx` §5b) |
| deferred prefill chunk 64 at 1M keys | 8 × 256 MiB = **2 GiB** live. Doubling from cold: 256 + 512 + 1,024 + 2,048 MiB = 3.75 GiB transient, 2 GiB kept | **64 MiB** (`dsa_scores_bytes`; 4 passes of 16 rows) |
| decode (1 row) at 128K | 0.5 MB per layer, staged | 0.5 MB private (grown once; 1 MiB minimum) |
| multi-threadgroup top-k state | — | ≤ 16 × (5128 + 16·64) × 4 B = **0.39 MB** at any context (1 MiB allocation) |

- **Measured** (`build/test_longctx`). 8 layers × 64 rows at 131,072 keys in one deferred command
  buffer reported `scores scratch 33.6 MB private (one call: 33.6 MB), staging peak 0.0 MB (pre-round:
  8 x 33.6 = 268.4 MB staged)`. The `--quick` run at 20,480 keys: 8.4 MB private (1 MiB doubling),
  staging 0.0 MB.
- **Derived.** The "before" doubling figures follow `stage()`'s growth rule
  (`backend_metal.mm:1513-1527`): start at 4 MiB, double, and retire a full buffer while queued work
  references it. They assume the chunk's other inputs are not staged, which holds for `NemoModel`
  because its activations are registered.
- **Engine-level effect.**
  - REPORT-longctx §3's "≤ 0.3 GB staging at 128K" for the indexer becomes ~0.
  - REPORT-longctx §5's indexer staging blocker for 1M-token prompts is gone.
  - Other ops' staging is unchanged and always was small.

## 5. Tests and results

All runs were on 2026-12-19 from the worktree root, after the final code change, sequentially, with
logs in `build/regr/` (gitignored). Every suite was green. No ASan or UBSan report appeared, and
`build/nemo` was compiled but never run.

| command | result |
|---|---|
| `make -C kernels/dsa test-fast PYTHON=../../.venv/bin/python` | 79/79 checks |
| `make -C kernels/dsa test PYTHON=../../.venv/bin/python` (= `tests/test_dsa.py` incl. timing) | 81/81 checks |
| `bash tests/run_metal.sh all` (`tests/test_metal_equiv`, opt + ASan/UBSan) | opt 25/25, 261 checks; san 25/25, 261 checks |
| `bash tests/run_longctx.sh all` (`tests/test_longctx.cpp`) | opt 8/8, 39 checks (38.8 s, max RSS 187 MB); san `--quick` 8/8, 38 checks |
| `NEMO_DSA_SCORES_MMA=1 NEMO_DSA_TOPK_MT_MIN=1 build/test_metal_equiv build/metal` (forced) | 25/25, 261 checks |
| same, `build/test_metal_equiv_san` (forced, ASan/UBSan) | 25/25, 261 checks |
| `NEMO_DSA_SCORES_MMA=0 NEMO_DSA_TOPK_MT_MIN=0 build/test_metal_equiv build/metal` (pre-round routes) | 25/25, 261 checks |
| `make -f tests/mqa.mk test-mqa test-mqa-san` | 5/5, 21 checks, both |
| `bash tests/run_orchestrator.sh opt` | 21/21, 324 checks |
| `make -f tests/diag.mk nemo` (compile only, `-Werror`) | builds clean |

`tests/run_diag.sh` was not run, because it executes `build/nemo`. The forced run's decode step has
1,013 dispatches against 973 with the defaults: +40 = 8 layers × 5 extra dispatches. So the
multi-threadgroup top-k really was on in every Metal mini-model forward, covering:

- MTP greedy, oracle and sampled rollback;
- lockstep;
- chunk 1 == chunk 64;
- long-prompt chunk 40 == 64.

**What the new tests prove:**

- **`tests/test_dsa.py::test_scores_mma`** (kernels alone): `dsa_indexer_scores_mma` is bitwise equal
  to `q8`, `q1` and the reference.
  - Run at the default keys per threadgroup and at 32 and 2048.
  - Cases: 557 keys × 37 queries with 9 future keys (partial tiles, causal edge); 4,096 × 64;
    777 × 1.
  - Adversarial inputs: every e4m3 key code and q from 2^-12 to 2^8. 13,118 of 19,610 and
    175,907 of 260,128 scores differ from the correctly rounded sum, so the order is exercised.
- **`tests/test_dsa.py::test_topk_mt`**: `dsa_topk_mt_*` equals `dsa_topk` and the numpy oracle,
  bit for bit, on:
  - rows straddling n = K in one call;
  - 0.25-quantized, 7-level integer and all-equal rows (ties at the K-th key across 10 segments);
  - ±0 relu zeros with Ks = 0 across 8 segments;
  - 65K-key rows in 32 segments;
  - K = 7, and K = 4000 (> one segment);
  - explicit and auto layouts;
  - a +NaN / +inf row (vs `dsa_topk`).
- **`tests/test_longctx.cpp` §5b, route equivalence**, through the real backend:
  - Three backends: the pre-round kernels (`dsa_scores_mma = 0`, `dsa_topk_mt_min = 0`), the defaults,
    and everything forced (mma without the probe, MT from 2,049 keys, a 1 MiB scores cap so long calls
    run many row passes).
  - Shapes: keys {2049, 8192, 16384, 20480, 40000, 131072} × rows {1, 3, 16, 17, 32, 33, 64}.
  - **42/42 shapes bitwise identical** (837 selecting rows); `--quick` 28/28.
- **`tests/test_longctx.cpp` §5b, scratch reuse across deferred layers**: 8 "layers" × 64 rows at
  131,072 keys, each with different queries, queued in **one** deferred command buffer with all
  inputs registered as in `NemoModel`. Results:
  - every selection equals the synchronous pre-round backend's;
  - exactly one command buffer was committed, so the layers really were queued together and shared
    one scores buffer;
  - private scores = one call's size;
  - staging peak below one call.
- **Existing coverage that now runs the new routes by default:**
  - Metal mini-model prefill chunks of ≥ 16 rows (MMA scores).
  - `test_longctx`'s timed 32K / 128K rows (18/18 exact vs the CPU) and its in-forward witness
    (5,168 / 5,168 exact).
  - Metal chunk 40 == chunk 64, bitwise.

## 6. Recommended defaults and flags

| knob | default | meaning |
|---|---|---|
| `BackendOptions::dsa_scores_mma` / `NEMO_DSA_SCORES_MMA` | **−1 (auto)** | MMA scores for calls of ≥ 16 rows if the init probe is bitwise. 0 = off (pre-round `q8`); 1 = on without the probe (A/B only) |
| `BackendOptions::dsa_topk_mt_min` / `NEMO_DSA_TOPK_MT_MIN` | **16384** | multi-threadgroup top-k for calls of ≤ 16 rows at ≥ this many keys; 0 = off |
| `NEMO_DSA_TOPK_MT_SEG` | 0 (auto) | tuning only: fixed segment length, rounded to 2048 |
| `BackendOptions::dsa_scores_bytes` | 64 MiB | per-pass scores cap (tests lower it) |

- **Both routes are on by default.** They are bitwise the pre-round path, so there is no quality
  trade-off to gate; the flags are for A/B and bisection.
- **The probe guards the one hardware assumption**, the MMA fma-chain order.
- **The init event** reports the routes in effect:
  `"dsa_indexer":{"scores_mma":true,"scores_probe":true,"topk_mt_min":16384}`.

## 7. Parent real-weight verification

Build `build/nemo` from this branch (`make -f tests/diag.mk nemo`). Every real-weight command goes
through `tools/realrun_lock.sh`; `tools/longctx_bench.sh` takes the lock itself.

**Every hash below must reproduce exactly.** No `src/` or `kernels/` change landed on main between
the last parent run (`c4d8ad7`, REPORT-mqa §7) and this branch's base, and this round is bitwise.

0. **Init event.** The first event of any run must show
   `"dsa_indexer":{"scores_mma":true,"scores_probe":true,"topk_mt_min":16384}`.
   - `scores_mma: false` means the probe rejected the device. Nothing is wrong, but prefill gains
     nothing; report it.
1. **Short context (regression).**
   ```bash
   tools/realrun_lock.sh build/nemo bench --weights-dir weights --backend metal --temp 0 --tokens 64   # twice, take the warm run
   tools/realrun_lock.sh build/nemo chat --weights-dir weights --backend metal --temp 0 --max-tokens 24 "The capital of France is"
   ```
   - Pass: greedy hash **`8883d582bf69e34c`**, p50 ≈ 13.2–13.4 ms.
   - Short decode runs the pre-round kernels. Prefill chunks of ≥ 16 rows run the MMA scores, which
     are bitwise, so the hash cannot move.
   - **If it moves**, the MMA kernel is not bitwise on real data. Stop, rerun with
     `NEMO_DSA_SCORES_MMA=0`, and report.
2. **Long-context perf (the target).**
   ```bash
   tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-check --no-needle      # 4K / 8K / 32K / 128K
   # same-session baseline with the pre-round routes (cancels thermal / session drift):
   NEMO_DSA_SCORES_MMA=0 NEMO_DSA_TOPK_MT_MIN=0 tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights \
       --no-check --no-needle --lengths "32768 131072" --out build/longctx_bench_off
   ```
   Expected decode p50:

   | context | before (REPORT-mqa §7) | expected |
   |---|---|---|
   | 4K | 14.0 ms | 14.0 ms (same kernels) |
   | 8K | 14.3 ms | 14.3 ms (same kernels) |
   | 32K | 14.4 ms | ~14.25 ms (−0.14) |
   | 128K | 16.0 ms | **~15.1 ms (−0.93)** |

   - Prefill tok/s: up to +1.5% at 128K; within noise at 4K–32K.
   - Pass: 128K p50 ≥ 0.6 ms below the same-session baseline, and no regression elsewhere. If the
     drop is < 0.3 ms, use step 5.
3. **Chunk invariance + needle.**
   ```bash
   tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-perf --no-check   # needle max tokens default 96
   ```
   - Pass: `4729` retrieved at 8K and 32K. The reply hash for chunk 64 must equal chunk 48 at both
     lengths **and** equal the previous run's: **`0533dccc585c6edf`** (8K), **`b9fbf5b367c99ce6`**
     (32K).
   - The 32K prompt decodes on the MT top-k, and both prompts prefill on MMA scores, so these hashes
     cover both new routes on real data.
   - **If a hash changes**, that is a bitwise break. Bisect with `NEMO_DSA_SCORES_MMA=0`, then
     `NEMO_DSA_TOPK_MT_MIN=0`.
4. **idx_k check** (`--no-perf --no-needle`). Unchanged by construction; optional.
5. **If the gain is small, look at the op.**
   ```bash
   tools/realrun_lock.sh build/nemo bench --weights-dir ~/nemo-engine/weights --backend metal --temp 0 \
       --prompt-file build/longctx_bench/prompt_text.txt --prompt 131072 --ctx 131264 --tokens 32 \
       --kernel-events on --log-level debug --log-file build/dsa_kev.jsonl
   tools/kev_sum.py build/dsa_kev.jsonl --phase decode     # dsa_indexer_topk mean us/call
   ```
   - Repeat the same with `NEMO_DSA_TOPK_MT_MIN=0` into a second log.
   - Expect `dsa_indexer_topk` per decode call to drop by ~110 µs (synthetic: 170 → 54 µs).
   - `--phase prefill` shows the chunk calls: synthetic 1.9 → 1.15 ms at 128K.
   - **If the op dropped but the step did not**, the indexer was hidden behind other work. Report it
     as a refuted premise.
6. **Eval PPL / MCQ: not needed.** No numerics changed: every route is bitwise the pre-round kernels,
   so the logits are identical. Steps 1 and 3 check this with exact hashes.

**Decision rule.**
- **Keep the defaults** if (1) and (3) reproduce the hashes exactly and (2) shows no regression.
- **If any hash moves**, set that route's default off and report: `dsa_scores_mma = 0` or
  `dsa_topk_mt_min = 0`, a one-line change at `backend.hpp:132-133`.

## 8. Risks, open questions, refuted premises

**Risks.**
- **The MMA summation order is a hardware property.** It holds on M5 Max; other Apple GPUs (M1–M4,
  A-series) are untested.
  - The init probe is the guard. It is adversarial but finite. A device that matches on the probe but
    differs elsewhere is conceivable, though unlikely: the order is a fixed circuit property, not
    data-dependent.
  - The test suites re-check it on whatever device runs them.
- **Probe cost:** ~1 ms at init, synchronous, with its own buffers.
- **Tuning on one machine.** The MT threshold, row cap, segment length and `kpt` rule were tuned on
  this machine. Short benches are noisy, so every decision used 400-iteration runs. The routes are
  exact, so mistuning costs speed, never correctness.
- **Unchanged paths.**
  - The 64-row prefill top-k (~0.27 ms per layer per chunk at 128K) is unchanged; MT was measured
    neutral or slower there.
  - 2–15-row calls keep `q8` scores.
- **The 64 MiB pass cap** splits only above 256K keys at chunk 64. At 1M context the scores kernel
  runs 4 passes per layer: bitwise, and the same total work.

**Open questions / next levers.**
- **Verify-shape scores** (2–15 rows): 210 µs at 128K × 4 rows with `q8`, about 6× the 1-row `q1`
  per row. An MMA tile with fewer queries, or a `q4` variant, might help speculative verify at long
  context. The summation order must stay a 128-term fma chain.
- **Decode scores** (`q1`) are now the larger half of the decode indexer at 128K (35 of 54 µs). A
  single row cannot use MMA. It is bandwidth-bound: 128K × 128 B of keys = 16.8 MB, ~30 µs at
  ~550 GB/s, so little is left to gain.
- **Prefill top-k at 64 rows:** a variant with fewer dispatches (fused hist + count) could cut
  ~0.27 ms × 8 per chunk at 128K.

**Refuted or corrected premises.**
- *"A simdgroup / MMA scores path changes the summation order, so it must be gated default-off."*
  **Not on this device.** Simdgroup-matrix MMA reproduces the sequential fma chain bit for bit
  (§2.2), so the route is default-on behind a bitwise probe rather than behind a quality flag. The
  premise does hold for the tensor-unit `matmul2d` path, which is not bitwise and was rejected.
- *"The remaining long-context decode overhead is the indexer"* (REPORT-mqa §7: ~0.7 ms at 4K,
  ~2.7 ms at 128K over short context). **Partly.**
  - At 128K the indexer was ~8 × 170 µs ≈ 1.4 ms of the 2.7 ms gap and is now ~0.43 ms.
  - At 4K the indexer is ~8 × 12 µs ≈ 0.1 ms. The 0.7 ms gap there is mostly elsewhere: sparse MQA
    over 2,048 keys vs ≤ 576 at short context.
- *REPORT-longctx §5: "indexer top-k: over a 128K prompt ~28 s, not a priority".* The 64-row prefill
  top-k is indeed not improved by multi-threadgroup selection. The prefill gain here comes from the
  scores instead, which cost ~6× the top-k at 64 rows.
- *"A private scores buffer must be sized to the maximum need"* (the task brief). It is sized to the
  largest call seen, grown by doubling, and capped at 64 MiB per pass. The cap keeps a 1M context
  bounded where the "maximum need" (256 MiB per call) would not be.

## 9. Regression runs

See §5. The pre-tuning code (`kpt` floor 256, MT row cap 32) also passed the same suites earlier the
same day, and the bench numbers above are from the final code.

A last no-op cleanup (`std::min(rows, N)` → `rows`, plus a comment) was followed by these re-runs:

- `bash tests/run_longctx.sh opt`: 8/8, 39 checks;
- `bash tests/run_metal.sh opt`: 25/25, 261 checks;
- the forced `NEMO_DSA_SCORES_MMA=1 NEMO_DSA_TOPK_MT_MIN=1` Metal run: 25/25;
- `make -f tests/diag.mk nemo`: builds clean.
