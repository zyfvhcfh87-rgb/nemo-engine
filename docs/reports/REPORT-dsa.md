# DSA sparse-attention layer — report

This report covers the DSA (DeepSeek-style sparse attention) workstream on branch `dsa-attn`. It follows the
one-report-per-workstream convention (`REPORT-gdp.md`, `REPORT-crosscheck.md`).

| File | What |
|---|---|
| `kernels/dsa/dsa_ref.py` | numpy reference: fp8 e4m3 RNE encode/decode, an independent nearest-even oracle, pow2 group scales, the 528-byte KV row codec, the indexer K/Q quantization, exact causal indexer scores, top-k (`tie` parameter), sparse and masked-dense MQA, the `layer_plan` sharing resolver, the full `dsa_core`, 10 property selftests |
| `kernels/dsa/dsa_kernels.metal` | `dsa_kv_append`, `dsa_indexer_k_append`, `dsa_indexer_scores_q{1,8}`, `dsa_topk`, `dsa_sparse_mqa` (scalar tiled), `dsa_sparse_mqa_mma` (simdgroup-matrix, default), `dsa_mqa_merge`, plus the elementwise test hooks `dsa_fp8_encode/decode/decode_h`, `dsa_pow2_scale` |
| `kernels/dsa/harness/dsa_harness.mm` | plan-driven Objective-C++ Metal harness: N dispatches over a shared buffer table in one command buffer; per-plan, per-step and back-to-back "batched" GPU timing |
| `kernels/dsa/Makefile` | `make` (harness), `make metallib`, `make ref`, `make test`, `make test-fast` (skips the T=65536 timings) |
| `tests/test_dsa.py` | Metal vs numpy, property checks, negative controls, timing |

Run with `make -C kernels/dsa test`, or `.venv/bin/python tests/test_dsa.py`. Result: **55/55 checks pass**:
10 reference selftests and 45 Metal checks, 4 of the latter being finiteness checks on the timing runs.
The root `Makefile` is **not** modified. The parent can wire in `test-dsa: $(MAKE) -C kernels/dsa test PYTHON=$(abspath $(PYTHON))`,
which is the same shape as `test-gdp`.

## Constraint compliance

- **No model data read.** No weights, safetensors, `weights/manifest.json` or `params.json` file was opened, mmapped or read.
  Every tensor is synthetic numpy. Model facts come from the task statement and from the fork's *source code*.
- **Buffer sizes.** The largest buffers are in the T=65536 timing runs:
  - main fp8 KV cache: 65536 × 528 B = 34.6 MB;
  - indexer scores scratch: 64 × 65536 × 4 B = 16.8 MB;
  - indexer K cache: 8.4 MB.

  The full test run peaked at 0.39 GB RSS (`/usr/bin/time -l`). Every correctness test uses buffers of 1 MB or less.
- **Stayed in the worktree; nothing pushed.**
  - Nothing was written outside the worktree. Scratch experiments lived in `/tmp` and were not committed.
  - The `.venv/` is worktree-local and gitignored, numpy only.
  - The fork clone lives in `build/refsrc/fork`, which is gitignored.
- **Offline Metal compile untested.** The Metal Toolchain is still not installed, so `make metallib` fails as it did in
  the MXFP4/GDP workstreams. All results use runtime compilation (`newLibraryWithSource`, `MTLMathModeSafe`).

## 1. Semantics, read from the reference fork

- **Source.** `github.com/mistral/Mistral5-NemoChonk-Preview` `main` @ `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. This is
  the same SHA as `REPORT-crosscheck.md`.
- **How it was read.** GitHub was reachable. I used a shallow, blob-filtered, sparse clone into `build/refsrc/fork/`.
- **Paths.** All `file:line` below are relative to the fork root. `ML5` means `vllm/models/mistral/mistral_large5/nvidia/`.
  The crosscheck established that ML5 (consolidated `params.json` + native key names) is our checkpoint's code path.

| # | question | reading (implemented) | citation |
|---|---|---|---|
| S1 | KV cache format | One 528-byte row per token: `[K e4m3 ×256 \| V e4m3 ×256 \| 4 fp32 scales (K g0, K g1, V g0, V g1)]`. One scale per 128 values. | `ML5/sparse_mqa_fp8_cache.py:4-7, 47-64` |
| S2 | fp8 scale | `s = fp32(max(amax, floor)/448)` rounded **up** to a power of two (`(bits + 0x7FFFFF) & 0x7F800000`). `q = e4m3(clamp(x·(1/s), ±448))`. `amax = 0` gives `s = 0` and codes 0. Floor = `448 · dsa.fp8_kv_cache_scale_floor` (config default 0). | `sparse_mqa_fp8_cache.py:53-61, 108`; `configs/mistral.py:606-609` |
| S3 | main attention | 16 q heads × 256, **one** K/V head (MQA), scale `256^-1/2`, softmax over the selected rows only. `-1` and out-of-range indices are masked and their rows never read. An empty set gives output 0. | `ML5/sparse_mqa.py:456-457, 757, 3-11`; `ML5/sparse_mqa_triton.py:7-14, 40-58` |
| S4 | position encoding | **NoPE.** No RoPE on DSA attention or the indexer. `rope_theta` is unused by DSA layers. | `ML5/sparse_mqa.py:719` ("NoPE"); `ML5/indexer.py:571` ("NoPE, no SSMax"); `configs/mistral.py:522` (ML5 *requires* `nope == "nope"`) |
| S5 | indexer K | `k = LayerNorm(wk·x)` with weight **and bias**, eps `dsa.norm_eps` = 1e-6. Cast to the activation dtype (bf16), then e4m3 with one pow2 scale per token. The cache row is 128 + 4 B. | `ML5/indexer.py:319-361` (LN 340-344, cast 345), `459-464`, `606, 624` |
| S6 | indexer Q / head weights | `q = wq_b(LayerNorm(x))` per head (4 × 128), pow2-scaled e4m3 per (token, head). `w' = (weights_proj(x)_h · qscale_h) · 128^-1/2 · 4^-1/2`. Here `x` is the block's (input-layernormed) indexer input (`ML5/sparse_mqa.py:803-810`); `wq_b` additionally goes through the indexer's own `q_input_norm`, `wk_weights_proj` does **not**. | `ML5/indexer.py:140-155, 608-625, 657-683` |
| S7 | indexer logits | `I[t,s] = Σ_h w'_{t,h} · relu(q8_{t,h} · k8_s · kscale_s)` (DeepGEMM `fp8_mqa_logits`). | `tests/kernels/attention/test_deepgemm_attention.py:79-103` (torch reference: `(score.relu() * weights).sum(heads)`) |
| S8 | causality | Key `s` is visible to query `t` iff `s <= t`. **The token itself is included.** | `test_deepgemm_attention.py:207-223` (`k_offsets <= q_offsets`) |
| S9 | selection | top-`index_topk` (2048) of the visible keys per query. Rows with `t+1 <= k` keep all visible keys and pad with `-1`. | `vllm/model_executor/layers/indexer_topk.py:37, 620-630` |
| S10 | tie-break | **Implementation-defined in the fork.** The top-k tests accept any choice among equal values (`tests/kernels/test_top_k_per_row.py:184-237`). The DCP path uses a "stable" selector (`sparse_attn_indexer.py:106, 192`). Ours: **lower index wins**, parameterized as `topk_select(tie="low"/"high")`. Order of the output is not semantic (softmax over a set); ours is ascending positions. | see cell |
| S11 | indices across layers | One model-wide `topk_indices_buffer [tokens, 2048] int32` is shared by all layers. Indexer layers write it; non-indexer DSA layers read whatever the last indexer wrote. | `ML5/model.py:711-718, 742`; `ML5/sparse_mqa.py:578, 803-811` |
| S12 | `dsa.sharing` | See §2. | `configs/mistral.py:618-634`; `common/layer_pattern.py:99-113` |
| S13 | `rope_head_dim: 0`, `match_nope: true` | **Not read on the ML5 path.** `configs/mistral.py:598-634` never looks at them; they only matter for ML4's `_remap_mistral_large_4_args` (`:724-734`). For us both just restate S4: the indexer is NoPE like the main attention. | see cell |

**Precision differences from the fork.** These are deliberate, and all of them make ours tighter:
- **Query dtype.** The fork's attention takes bf16 `q`, casts the dequantized K/V tiles to bf16 (exact, because they are fp8 × pow2) and casts `p·vscale` to bf16 before the PV matmul
  (`sparse_mqa_triton.py:189-213`). Ours keeps q, p and the accumulators in fp32. K/V are exact fp8 values in fp16 tiles.
  To match the fork bit-for-bit, round q to bf16 before upload, and round p to bf16 if wanted.
- **Indexer logits.** DeepGEMM accumulates them in fp32 in an unspecified order, and DeepSelect may rank **bf16** decode logits
  (`sparse_attn_indexer.py:668-670`). The selected set therefore differs from ours only at near-ties of the 2048th score.
  The tests quantify this: 0/320 rows differ from the exact fp64 selection.

## 2. Sharing pattern: decision

`params.json` stores `dsa.sharing` as a comma list of `full` / `shared` / `off`. The fork resolves it like this
(`configs/mistral.py:618-634`, `_expand_ml5_layer_pattern :490-497`):

1. **One mode per sublayer.** It is expanded over the hybrid pattern's **sublayers**: one char per sublayer, so `M` / `*`
   mixers and `-` / `E` FFNs all count. A shorter list repeats if its length divides the pattern length.
2. **Mixer positions only.** It is filtered to the mixer characters (`M`, `*`), which gives one mode per decoder block.
   Each mode maps to `F` (full), `S` (shared) or `D` (off).
3. **Per-block flags** (`common/layer_pattern.py:105-108`):
   - `has_indexer = mode == F`;
   - `use_sparse = mode in (F, S)`;
   - GDP blocks ignore the mode.
4. **What actually runs.** Every `*` block becomes a `MistralSparseMQAAttention` (`ML5/model.py:380-391`) that runs the
   sparse backend over the shared `topk_indices_buffer` (`ML5/sparse_mqa.py:769-811`). `use_sparse` is consulted **only**
   to decide whether that buffer is allocated (`ML5/model.py:712`).

**Decision:**
- **Indexer.** A DSA block runs its own indexer iff its sharing mode is `full`.
- **Reuse.** A DSA block with `shared`, **or `off`**, runs no indexer. It attends over the indices written by the closest
  preceding `full` block, in the same forward pass.
- **Consequence.** `off` on a `*` position therefore does *not* mean "dense attention" at runtime in the fork. It only
  stops the block from owning an indexer. This is the fork's de-facto behaviour; I implemented it, not the name.
- **GDP positions.** `off` there is a no-op.

**Expected case for this checkpoint.** The task describes the string as "off"/"full" per position. The natural reading is
`off` on every `M` and FFN sublayer and `full` on every `*`. In that case **every DSA block has its own indexer and no
indexer K is shared**. I could not confirm this without opening `params.json`, which I did not do.
`dsa_ref.layer_plan(pattern, sharing)` reproduces the resolution, and selftest 9 shows the `off`-on-`*` corner. Feed it
the real strings at integration.

The kernels do not depend on this decision. A non-indexer layer simply skips `indexer_k_append` / `indexer_scores` /
`topk` and passes the previous indexer layer's `idx` buffer to `dsa_sparse_mqa_mma`. Such a layer also needs no indexer K
cache (132 B/token saved).

## 3. Model facts that need reconciling (found while reading)

1. **"40 DSA layers of 72".** The task statement says 40, but the fork and the manifest census say otherwise:
   - `configs/mistral.py:538-543` checks `len(hybrid_layer_pattern) == n_layers`, then sets `num_hidden_layers = #mixers`.
     So `n_layers = 72` counts **sublayers**, FFN chars included, and the 40 is the number of **mixer blocks**.
   - REPORT-gdp §6.7's manifest census found 32 GDP + **8 DSA** attention sublayers. That fits 40 mixers = 32 `M` + 8 `*`.
   - I did not re-open the manifest. If the 8 holds, **the DSA cost and KV memory are 5× smaller than the 40-layer
     figure** used in `docs/design-notes.md` §1.
2. **KV bytes per token.** The real row is 528 B, not 512 B. With an indexer, each DSA layer stores 528 + 132 = **660 B/token**:
   - 8 layers: 5.3 KB/token, 5.3 GB at 1M context;
   - 40 layers: 26.4 KB/token.

   design-notes' "20 KB/token" omits the scales and the indexer cache.
3. **`rope_theta 10000`** is irrelevant to DSA layers (S4).

## 4. Numerics

**fp8 e4m3fn emulation.**
- **Encoder.** Bit-level RNE: subnormals via `rint(|x|·2^9)`, normals by rounding the fp32 mantissa from 23 to 3 bits;
  saturating. It is proven equal to an independent nearest-even search over the 254-entry code table:
  - 601k values, mismatches 0;
  - all 252 exact midpoints, ±1 ulp around them, and saturation included.
- **Decoder.** It is exact.
- **Attention's fp16 decode.** Attention decodes with a single shift: `half(bits) = value · 2^-8`, which keeps fp16
  subnormals; the 2^8 is folded into the scale. It is verified bit-exact for all codes on the GPU.
- **Scale.** `pow2_scale` is computed from amax's exponent and mantissa (`2^(E-8)` if mantissa ≤ 1.75, else `2^(E-7)`).
  This equals the fork's bit trick on a correctly rounded `amax/448`:
  - `amax/448` can only round onto a power of two if it already *is* one, since `448·2^n = 7·2^(n+6)`;
  - so it does not depend on GPU division accuracy;
  - checked against numpy on 600k amax values, including every `448·2^n` and both its fp32 neighbours.

**Error bounds vs float32.**
- **Per element.** `|x − deq(x)| ≤ max(2^-4·|x|, 2^-10·s)`, i.e. half an ulp of e4m3 normals, or the subnormal step × scale.
  Measured max err/bound 0.997; relative RMS 2.65e-2.
- **On attention.** fp8 K/V versus fp32 K/V on the same selection gives 6.3e-2 max|d|/max|ref|.
- **On selection.** The fp8 indexer's top-k recall against an fp32 indexer is 99.9%.

**Ties are real, not hypothetical.** The indexer logit is a ReLU sum. For a key whose dot product is ≤ 0 on every head,
the logit is exactly 0 (with the sign of 0 depending on the head weights). At long context, many keys can tie at the
2048th value. Our handling:
- the kernel maps −0 to +0, as `torch.topk` compares them;
- ties resolve to lower positions;
- positive-NaN keys rank first, as `torch.topk` ranks NaN (negative-NaN bit patterns rank last; corrupt-input-only edge case).

## 5. Metal kernel design (threadgroup mapping)

| kernel | grid × threads | mapping |
|---|---|---|
| `dsa_kv_append` | T × 128 | Simdgroup = (K\|V, group 0\|1); lane = 4 values; `simd_max` → pow2 scale → 4 codes per `uint` store. Writes rows `pos0..pos0+T` in place. |
| `dsa_indexer_k_append` | T × 32 | One simdgroup per token: LayerNorm (`simd_sum`) → bf16 RNE (flag) → per-token fp8. |
| `dsa_indexer_scores_q{1,8}` | ⌈N/256⌉ × ⌈C/QB⌉, 256 | **Thread = one key.** The QB queries' q is quantized in-kernel into threadgroup memory as fp8 values (16 KB for QB=8), with `qscale` folded into the head weight. Each thread streams its 128-byte k row as 8 `uint4`s and does QB·4·128 FMAs, then `relu·kscale·w'` and the causal `-inf`. QB=1 for decode, 8 for prefill. |
| `dsa_topk` | C × 1024 | **One threadgroup per query row.** n ≤ k: writes `0..n-1, -1…`. Otherwise a 4-pass 8-bit radix select on order-preserving uint keys finds the k-th key `K*` and `r` = how many `== K*` to take. Ordered emission follows: simdgroup w owns a contiguous slab; counts of `> K*` and `== K*` are scanned across simdgroups. The first `r` equal keys in position order are taken, and outputs are written ascending with `simd_prefix_exclusive_sum`. Exact; no sort. |
| `dsa_sparse_mqa_mma` (default) | nsplit × T, 128 | 4 simdgroups. Per 16-key tile: all threads gather and decode K, V into fp16 tiles `[key][dim]`. **QK:** simdgroup (scale group g, head block r) computes `S_g = Q_g·K_gᵀ` on 8×8 matrices (Q fragments in registers, fp32 accumulate). **Softmax:** 8 lanes per head, online max/sum, `P_g = p·vscale_g`. **PV:** simdgroup owns 64 output dims, `O = diag(α)·O + P_g·V`; final `diag(1/l)`. Writes the split's normalized output + log2-sum-exp. |
| `dsa_sparse_mqa` (scalar) | nsplit × T, 512 | Simdgroup = head; 16-key tiles decoded once into fp16 threadgroup memory (K transposed, bank-padded). Lane = key × half-dims; q comes in via `simd_shuffle`, then one `shuffle_xor` joins the halves. It is kept as the independent second implementation. |
| `dsa_mqa_merge` | 16 × T, 256 | Log-sum-exp combine of the splits; empty splits (`lse=-inf`) get weight 0. |

`dense=1` on either attention kernel uses implicit indices `j = 0..t` with **the same arithmetic path**. That makes
"selection = everything" bit-identical to dense causal attention. It also serves layers that run without selection.

## 6. Test output (verbatim, `make -C kernels/dsa test`)

```
== reference property selftests (numpy) ==
[PASS] ref: e4m3 table from bit definition: 254 finite codes, max 448, min subnormal 2^-9, min normal 2^-6, monotone, symmetric
[PASS] ref: e4m3 RNE encoder == nearest-even oracle: 401026 samples incl. all 252 exact midpoints (+-), midpoint+-1ulp, saturation; mismatches 0
[PASS] ref: e4m3 decode(encode(v)) == v for every finite code: exact
[PASS] ref: group fp8 quantization error bound vs float32: max err/bound 0.950; amax/scale in (224.4, 447.7] subset of (224, 448]; zero group -> 0
[PASS] ref: KV row [K|V|4 scales] = 528 B, decode == dequantize_groups: exact
[PASS] ref: top-k == stable argsort (ties -> lower index), k > n pads -1: 20 rows: random / 0.5-quantized ties / all-equal / +-0 mixes, n in 64..5000
[PASS] ref: sparse MQA == dense MQA masked to selected set (fp64): max |d| 7.8e-16
[PASS] ref: topk >= T: DSA == full causal attention: max |d| 3.1e-15; idx == [0..t] -1 padded
[PASS] ref: causality (out[<=t0] invariant) and prefill(60)+chunk(36) == one-shot: t0=50, T=96, k=24; mean selected/visible at t=T-1: 24/96
[PASS] ref: sharing plan: full=own indexer, shared/off on DSA = reuse last indexer: pattern M-*EM-M-*E -> 5 blocks; '*' with off still reads block 1's indices
offline compile (xcrun -sdk macosx metal): UNAVAILABLE -> error: error: cannot execute tool 'metal' due to missing Metal Toolchain; use: xcodebuild -downloadComponent MetalToolchain
  using runtime compile of dsa_kernels.metal (newLibraryWithSource, MathModeSafe)

== Metal vs reference ==
[PASS] fp8 decode: all 254 finite codes bit-exact vs table (incl. -0, subnormals): exact
[PASS] fp8 -> fp16 (value * 2^-8) shift decode used by attention: all 254 codes exact: fp16 subnormals preserved (e4m3 subnormal m*2^-9 -> fp16 m*2^-17)
[PASS] fp8 encode (RNE, satfinite): Metal == numpy == nearest-even oracle: 601024 values incl. all 252 exact ties, +-1 ulp, saturation; mismatches 0
[PASS] pow2 scale (exact bit form) == fork formula on fp32 amax/448: 600601 amax values incl. 448*2^n and both neighbours, 0; mismatches 0
[PASS] KV append -> 528-B fp8 rows bit-exact vs reference (scale floor 0.0): T=300 at pos 37; zero/partial-zero groups, amax=448*2^n, scales 2^2..; rows outside untouched
[PASS] KV append -> 528-B fp8 rows bit-exact vs reference (scale floor 0.5): T=300 at pos 37; zero/partial-zero groups, amax=448*2^n, scales 2^2..; rows outside untouched
[PASS] fp8 KV emulation error bound vs float32: |x - deq| <= max(2^-4|x|, 2^-10 s): max err/bound 0.997; relative RMS error of K 2.65e-02 (e4m3 RNE ~ 2^-5)
[PASS] indexer K append [fp8, per-token pow2 scale] bit-exact: T=257 at pos 11
[PASS] indexer K append [bf16 -> fp8, per-token pow2 scale] bit-exact: T=257 at pos 11
[PASS] indexer K append [LayerNorm(eps 1e-6) -> bf16 -> fp8, per-token pow2 scale] vs fp64 LayerNorm: codes identical 100.000%, all others within 1 e4m3 step; scales identical
[PASS] top-k exact vs numpy argsort: random, n across K=2048 (n<K, n==K, n>K): C=24, K=2048, n=2037..2060; rows differing 0
[PASS] top-k exact vs numpy argsort: 0.5-quantized ties (~13 distinct values): C=24, K=2048, n=2037..2060; rows differing 0
[PASS] top-k exact vs numpy argsort: all scores equal: C=24, K=2048, n=2037..2060; rows differing 0
[PASS] top-k exact vs numpy argsort: +0/-0 mixes (relu zeros) + few positives: C=24, K=2048, n=2037..2060; rows differing 0
[PASS] top-k exact vs numpy argsort: K=7, n=95..100, integer-valued ties: C=6, K=7, n=95..100; rows differing 0
[PASS] top-k exact vs numpy argsort: n = 65534..65536 (random, 0.25-ties, 7-level ties): C=3, K=2048, n=65534..65536; rows differing 0
[PASS] top-k negative control: tie -> HIGHER index reading is detected on every tie case: rows differing from tie='high' per tie case: [12, 12, 6, 2]
[PASS] indexer scores (fp8 q.k, relu, head weights, causal) QB=8 vs exact fp64: C=24 at pos 976, N=1000: max|d|/max|ref| 5.96e-08; -inf exactly on s > t
[PASS] indexer scores (fp8 q.k, relu, head weights, causal) QB=1 vs exact fp64: C=1 at pos 999, N=1000: max|d|/max|ref| 6.35e-08; -inf exactly on s > t
[PASS] [scalar] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=1: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [scalar] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=4: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [scalar] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=16: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [scalar] sparse MQA skips -1 holes and out-of-range (> t) indices: max|d|/max|ref| 6.64e-07
[PASS] [scalar] selection = all visible keys: sparse path == dense causal path bit-for-bit (nsplit=1): and vs fp64 causal reference 1.14e-06
[PASS] [scalar] selection = all visible keys: sparse path == dense causal path bit-for-bit (nsplit=16): and vs fp64 causal reference 9.59e-07
[PASS] [MMA] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=1: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [MMA] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=4: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [MMA] sparse MQA (fp8 K/V gathered + decoded) == dense attention masked to the selected set, nsplit=16: C=32, N=600, |sel| 1..160, one empty row; max|d|/max|ref| 7.40e-07
[PASS] [MMA] sparse MQA skips -1 holes and out-of-range (> t) indices: max|d|/max|ref| 6.64e-07
[PASS] [MMA] selection = all visible keys: sparse path == dense causal path bit-for-bit (nsplit=1): and vs fp64 causal reference 1.18e-06
[PASS] [MMA] selection = all visible keys: sparse path == dense causal path bit-for-bit (nsplit=16): and vs fp64 causal reference 9.30e-07
[PASS] MMA kernel vs scalar kernel (two independent implementations): max|d|/max|ref| 2.48e-07
[PASS] pipeline top-k == numpy top-k of the Metal scores (exact): T=320, K=64
[PASS] pipeline selection vs fp64-score reference: identical except near-ties: KV rows bit-exact; rows with a differing set 0/320, all swaps within 1e-5 of the k-th score
[PASS] pipeline T=320 K=64 (append -> indexer -> top-k -> sparse MQA) vs reference: max|d|/max|ref| 7.91e-07 (attention on Metal's selection)
[PASS] pipeline negative control: selection matters (sparse K=64 vs dense causal differ): rows t >= K differ by 9.42e-01; rows t < K (all keys selected) bitwise equal
[PASS] pipeline prefill(200) + 4x decode(1) + chunk(116) == one-shot (bitwise): exact
[PASS] pipeline split-K decode path (nsplit=8 + merge) vs nsplit=1: max|d|/max|ref| 3.94e-07
[PASS] pipeline causality: out[<=t0] bitwise unchanged when all inputs[>t0] change: t0=150, T=320, K=64
[PASS] topk=2048 >= T=320: DSA layer == dense causal MQA (bitwise), idx == [0..t]: and vs fp64 full causal attention 8.12e-07
[PASS] fp8 vs float32 reference (KV + indexer): attention rel err and top-k recall: attention max|d|/max|ref| 6.25e-02 (same selection, fp8 vs fp32 K/V); top-k recall of fp8 indexer vs fp32 indexer 99.9%
[PASS] timing run DSA layer decode T=4096: output finite: 1 x 16 x 256
[PASS] timing run DSA layer prefill64 T=4096: output finite: 64 x 16 x 256
[PASS] timing run DSA layer decode T=65536: output finite: 1 x 16 x 256
[PASS] timing run DSA layer prefill64 T=65536: output finite: 64 x 16 x 256

Timings (GPU time from MTLCommandBuffer GPUStart/EndTime; synthetic data, cache-warm).
  plan    = all steps in one command buffer with barriers (median / min of single runs)
  batched = the same thing repeated back-to-back in one command buffer, per repetition
  per-step rows: that kernel alone, single-run median and batched
  DSA layer decode T=4096 (C=1 at pos 4095, nsplit=32): plan median 276.3 us, min 63.7, batched 52.5 us
      dsa_kv_append            median      3.3 us   batched      2.3 us
      dsa_indexer_k_append     median      8.4 us   batched      2.5 us
      dsa_indexer_scores_q1    median      9.1 us   batched      5.2 us
      dsa_topk                 median      9.2 us   batched      7.1 us
      dsa_sparse_mqa_mma       median     31.5 us   batched     25.6 us
      dsa_mqa_merge            median     16.1 us   batched      9.3 us
  DSA layer prefill64 T=4096 (C=64 at pos 4032, nsplit=4): plan median 683.9 us, min 672.5, batched 679.4 us
      dsa_kv_append            median      3.4 us   batched      1.4 us
      dsa_indexer_k_append     median      3.8 us   batched      2.0 us
      dsa_indexer_scores_q8    median     69.8 us   batched     66.5 us
      dsa_topk                 median     12.0 us   batched     10.8 us
      dsa_sparse_mqa_mma       median    588.0 us   batched    585.5 us
      dsa_mqa_merge            median     10.5 us   batched      9.0 us
  attention only dsa_sparse_mqa C=1 T=4096 nsplit=32: plan median 42.0 us, min 41.5, batched 37.2 us
      dsa_sparse_mqa           median     32.4 us   batched     27.9 us
      dsa_mqa_merge            median     16.1 us   batched      9.4 us
  attention only dsa_sparse_mqa_mma C=1 T=4096 nsplit=32: plan median 44.1 us, min 43.6, batched 35.1 us
      dsa_sparse_mqa_mma       median     31.8 us   batched     25.7 us
      dsa_mqa_merge            median     16.1 us   batched      9.4 us
  attention only dsa_sparse_mqa C=64 T=4096 nsplit=4: plan median 1292.0 us, min 1289.9, batched 1286.5 us
      dsa_sparse_mqa           median   1282.8 us   batched   1272.4 us
      dsa_mqa_merge            median     10.4 us   batched      9.1 us
  attention only dsa_sparse_mqa_mma C=64 T=4096 nsplit=4: plan median 597.1 us, min 591.1, batched 594.1 us
      dsa_sparse_mqa_mma       median    586.6 us   batched    585.4 us
      dsa_mqa_merge            median     10.5 us   batched      9.1 us
  dense MQA decode over all T=4096 keys, nsplit=32: plan median 68.2 us, min 68.0, batched 56.7 us
      dsa_sparse_mqa_mma       median     56.0 us   batched     47.3 us
      dsa_mqa_merge            median     16.2 us   batched      9.7 us
  dense MQA decode over all T=4096 keys, nsplit=128: plan median 76.5 us, min 74.2, batched 64.2 us
      dsa_sparse_mqa_mma       median     32.2 us   batched     28.4 us
      dsa_mqa_merge            median     58.2 us   batched     35.6 us
  DSA layer decode T=65536 (C=1 at pos 65535, nsplit=32): plan median 625.3 us, min 141.2, batched 138.4 us
      dsa_kv_append            median      3.4 us   batched      1.5 us
      dsa_indexer_k_append     median      8.5 us   batched      3.3 us
      dsa_indexer_scores_q1    median     23.8 us   batched     19.5 us
      dsa_topk                 median     71.1 us   batched     69.9 us
      dsa_sparse_mqa_mma       median     31.6 us   batched     25.8 us
      dsa_mqa_merge            median     16.3 us   batched      9.7 us
  DSA layer prefill64 T=65536 (C=64 at pos 65472, nsplit=4): plan median 1541.8 us, min 1529.6, batched 1539.7 us
      dsa_kv_append            median      3.4 us   batched      1.4 us
      dsa_indexer_k_append     median      3.7 us   batched      2.0 us
      dsa_indexer_scores_q8    median    799.5 us   batched    796.9 us
      dsa_topk                 median    133.7 us   batched    134.6 us
      dsa_sparse_mqa_mma       median    595.8 us   batched    592.5 us
      dsa_mqa_merge            median     10.5 us   batched      9.1 us
  attention only dsa_sparse_mqa C=1 T=65536 nsplit=32: plan median 41.8 us, min 41.3, batched 37.2 us
      dsa_sparse_mqa           median     32.4 us   batched     27.9 us
      dsa_mqa_merge            median     16.0 us   batched      9.7 us
  attention only dsa_sparse_mqa_mma C=1 T=65536 nsplit=32: plan median 44.1 us, min 43.8, batched 35.1 us
      dsa_sparse_mqa_mma       median     31.8 us   batched     25.7 us
      dsa_mqa_merge            median     16.1 us   batched      9.7 us
  attention only dsa_sparse_mqa C=64 T=65536 nsplit=4: plan median 1309.1 us, min 1304.5, batched 1306.1 us
      dsa_sparse_mqa           median   1298.7 us   batched   1296.2 us
      dsa_mqa_merge            median     10.5 us   batched      9.1 us
  attention only dsa_sparse_mqa_mma C=64 T=65536 nsplit=4: plan median 602.6 us, min 592.6, batched 601.6 us
      dsa_sparse_mqa_mma       median    595.6 us   batched    594.6 us
      dsa_mqa_merge            median     10.5 us   batched      9.0 us
  dense MQA decode over all T=65536 keys, nsplit=32: plan median 870.7 us, min 858.2, batched 862.7 us
      dsa_sparse_mqa_mma       median    851.5 us   batched    848.2 us
      dsa_mqa_merge            median     16.1 us   batched      9.4 us
  dense MQA decode over all T=65536 keys, nsplit=128: plan median 373.9 us, min 361.6, batched 368.4 us
      dsa_sparse_mqa_mma       median    324.0 us   batched    320.5 us
      dsa_mqa_merge            median     58.2 us   batched     34.1 us
  device: Apple M5 Max, compile: runtime-source

55/55 checks passed
```

### What the checks establish

- **Bit-exact against numpy.**
  - fp8 encode, decode and fp16-decode;
  - the pow2 scale;
  - the KV rows, including the scale-floor path;
  - the indexer K without LayerNorm;
  - top-k selection, on every case: ties, all-equal rows, ±0, k > n, n = 65536;
  - the pipeline's top-k against numpy top-k of the Metal scores.
- **Tolerance-level matches.**
  - Indexer scores vs the exact fp64 reference: ≤ 6.4e-8 relative. fp8 × fp8 products are exact, and a 128-term sum
    fits in 53 bits, so the fp64 reference is exact.
  - Sparse attention vs dense attention masked to the selected set (fp64 on the dequantized cache): ≤ 7.4e-7, for both
    kernels and every split count.
  - The MMA and scalar kernels agree to 2.5e-7.
- **Bit-for-bit properties.**
  - Selection = all visible keys equals the dense causal path.
  - topk ≥ T makes the whole DSA layer equal dense causal MQA.
  - Prefill(200) + 4 × decode(1) + chunk(116) equals one-shot.
  - Causality: outputs at t ≤ t0 are unchanged when every input after t0 is replaced.
- **Negative controls.**
  - The tie→higher-index reading is detected on all 4 tie cases.
  - Dense attention differs from the sparse result by 0.94 relative on rows t ≥ k, and is bitwise equal on rows t < k
    (everything selected). That is consistent with selection being the only difference.

## 7. Timings (Apple M5 Max, runtime-compiled, synthetic, cache-warm)

**Use the "batched" column.** Single-dispatch medians of tiny decode kernels swing 2-5× with GPU clock state. For example,
the decode plan median at T=4096 was 276 µs while its min was 64 µs and its batched figure 52 µs. "Batched" runs back-to-back
at steady clocks, which is how a decode loop issues them.

Per DSA layer:

| phase | T = 4096 | T = 65536 | dominant kernel |
|---|---|---|---|
| decode, 1 token (all 6 kernels) | **52 µs** | **138 µs** | top-k 70 µs at 64K (1 threadgroup), attention 26 µs |
| prefill, chunk of 64 tokens | 679 µs (10.6 µs/token) | 1540 µs (24 µs/token) | attention 590 µs, indexer scores 66 → 797 µs (O(T)) |
| attention only, 64 queries × 2048 keys: scalar → MMA | 1273 → 585 µs | 1296 → 595 µs | MMA kernel is 2.2× faster |
| dense causal decode over all keys (no selection), for scale | 28-47 µs | 320 µs | DSA attention is independent of T: 26 µs |

Implications:

- **Decode.**
  - With 8 DSA layers (§3.1) at 64K context: ≈ 1.1 ms/token.
  - With 40: ≈ 5.5 ms/token.
  - Either is small next to the 20-67 ms/token MoE streaming budget in design-notes §2.
  - The attention part is constant in T. Top-k and indexer scores grow linearly.
- **Prefill.**
  - At 64K context: 24 µs/token/layer.
  - The indexer is O(T²) over a prompt, which is inherent to DSA. At 1M context its per-token cost would be ~16× the 64K
    figure. That makes it **the** long-prompt bottleneck (gap 1).

## 8. Gaps and follow-ups

1. **Indexer scores on matrix hardware.**
   - Prefill scoring is a [C·4 × 128] · [128 × N] GEMM followed by `relu`, a head-weighted sum and the causal mask. Today it
     is a scalar FMA loop at ~5 TFLOP/s effective.
   - An fp16 simdgroup-matrix version is the obvious next step. It is exact for fp8 × fp8 products if the accumulator stays
     fp32, using the same fp16 shift trick as the attention kernel. It is also what DeepGEMM does on the reference.
   - It matters most for long prompts (§7).
2. **Multi-threadgroup top-k for decode.** One threadgroup streams the 256 KB score row six times: 70 µs at T=65536.
   Options:
   - two-stage segment top-k (exact with the lower-index tie rule);
   - building the pass-1 histogram inside the scores kernel.

   I tried 8 sub-histograms to cut atomic contention; it measured **no gain** and was reverted, so the cost is streaming,
   not contention.
3. **Attention kernel headroom.** The MMA kernel has 5 barriers per 16-key tile with 128 threads, and converts fp16 → fp32
   fragments. Ideas:
   - double-buffered tiles;
   - fp16 operands with a hi/lo split of q;
   - 32-key tiles.

   The ablation of the scalar kernel showed QK was 75% of its time. In the MMA kernel the gather+decode is now a
   comparable share.
4. **Fusion for decode.** One layer at decode is 6 dispatches (~52 µs at T=4096, mostly launch- and clock-bound). Possible
   fusions:
   - kv_append + indexer_k_append into one dispatch;
   - merge into the attention kernel's last split, via an atomic counter.
5. **Fork-exact rounding option.** Round q to bf16 (and p to bf16) to reproduce the fork's Triton numerics bit-for-bit
   (§1 note). It is not needed for correctness.
6. **Projections are out of scope.**
   - `wq`/`wk`/`wv`/`wo` are the quantized attention projections (`quantize_attn_projections`).
   - The indexer's `q_input_norm` → `wq_b`, `wk_weights_proj` = [`wk` (128) | `weights_proj` (4)], and `k_norm` weight
     and bias also belong to the GEMM workstream.

   The kernels start from the projection outputs. Note that `wk_weights_proj` reads the block input without the indexer's `q_input_norm` (S6).
7. **To check at integration.** All three need `params.json` or the manifest, neither of which was opened here:
   - the real `dsa.sharing` string and `hybrid_layer_pattern`, fed to `dsa_ref.layer_plan`;
   - the DSA layer count (§3.1);
   - `fp8_kv_cache_scale_floor` and `fp8_indexer_{q,k}_amax_floor`, which are kernel params, default 0.
8. **Offline `.metallib` path untested** (no Metal Toolchain).
9. **The harness bench is GPU-time only.** Kernel launch and CPU encode costs of an engine decode loop are not measured.
