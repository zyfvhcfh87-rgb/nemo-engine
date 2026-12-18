# Stealable decode wins for nemo-engine, mined from llama.cpp's NemoChonk + ggml-metal

Source: `ggml-org/llama.cpp` @ `3ea58b1` (merge of #35052; #35028 landed in `80ca635`), sparse checkout
in `~/.hermes/cache/scratch/llamacpp/repo`. Numbers: `logs/20261218-025417/DIAGNOSTIC_SUMMARY.md`
(63 decode steps, p50 35.86 ms) rebased to **ms/step**, bytes cross-checked against
`weights/manifest.json` (`n` is bytes).

## Step budget (ms/step, 845 kernel dispatches/step)

| kernel | calls | ms | bytes/step | BW |
|---|---|---|---|---|
| matmul_bf16 (plain `dense_matvec_bf16`) | 351 | 17.63 | 4.32 GB | ~245 GB/s |
| matmul_fp8 (plain `dense_matvec_fp8`) | 104 | 8.63 | 1.29 GB | ~150 GB/s |
| experts (mxfp4) | 28 | 2.63 | — | — |
| wide_read_norm | 101 | 1.70 | ~48 KB/call | ~2 GB/s (latency) |
| matmul_i8 readout | 1 | 1.45 | 0.80 GB | ~575 GB/s |
| gdp (0.67) / dsa (0.53) / glue (0.7) | 200 | ~1.9 | — | — |
| non-kernel (host waits, gaps) | — | ~2.7 | — | — |

bf16 bytes: `wk` 1.81 GB, `wv` 0.91, `wq` 0.60, `wo` 0.30, `wo_gate` 0.30 (all attention projections).
fp8: shared-expert `w1/w2` 0.73 GB, dense/MoE FFN 0.30, DSA `wq/wo` 0.23.
**Two matvec kernels hold 26.3 of 35.9 ms and both run at 1/2–1/3 of the bandwidth our own int8 readout
already proves (575 GB/s).** That is the whole game; everything else is ≤1 ms.

| # | Idea | Expected saving | Effort | Confidence |
|---|---|---|---|---|
| 1 | Wide (16 B/lane) bf16 dense matvec everywhere, 2 rows/simdgroup | **8–10 ms** | S | high |
| 2 | Wide fp8 matvec: 16 codes/lane + 256-entry fp8→fp16 LUT in threadgroup | **5–6 ms** | S/M | high |
| 3 | Few-row MMA (`simdgroup_bfloat8x8`) n=4..16, `mul_mv_ext` shape n=2..8 | flips MTP to a win | M | medium |
| 4 | hc read+norm: one-pass register cache, then fold into consuming matmul | 1.2–1.7 ms | S/M | medium |
| 5 | GDnet: 4 cols/thread float4 + per-token state snapshots for rollback | 0.2–0.3 ms (+2-4 ms/commit) | S/M | medium |
| 6 | GPU-side MoE routing (fused softmax+topk+bias+renorm, 1 simdgroup/token) | 0.2–0.5 ms host | M | medium |
| 7 | Lightning indexer as fp16 `simdgroup_half8x8` GEMM + fused ReLU/weight-sum | ≤0.2 ms | M | low |
| 8 | Micro: `fp contract(off)` scope, dd reduction cost | 0.1–0.4 ms | S | low |

## 1. Wide bf16 dense matvec — the single biggest lever (est. 8–10 ms/step)

**Mechanism.** ggml's matvec is tiled for bandwidth: `kernel_mul_mv_t_t_impl<T0,T1,NR0>`
(`kernels/mul_mv.metal:932-1010`) gives each simdgroup **NR0 = 2 weight rows** and splits K so each lane
loads **NF = 8 bf16 = 16 B per k-step** (`T1 yl[NF]`, lines 978-999; `ix = tiisg/(NW/NF)` decouples
lanes-along-row from rows-per-simdgroup, so loads stay coalesced and both rows give ILP). The 4-token
variant `kernel_mul_mv_t_t_4_impl` (1054) goes to `NF=16, NF4=4`, inner loop
`sumq += dot(float4(xb4[i]), float4(yl4[i]))` → 32 B/lane/step.

**Our code.** `backend_kernels.metal:60-79` / `dense_row()` loads `ushort` (2 B/lane/iter). Only the
readout sets `W.wide`, and the readout now runs int8, so **all 351 bf16 dense matmuls per step still use
the 2 B kernel** (`backend_metal.mm:286-302` requires `W.wide`). The 8 B/lane wide bf16 kernel already
exists (`backend_kernels.metal:99-116,146`) and hit ~DRAM peak in the lm-head probe (per its comment).

**Change.** (a) invert the default: pick `dense_matvec_bf16_wide_t1` whenever `cols%4==0 && w.off%8==0
&& x.off%16==0` (all bf16 dense weights qualify; `W.wide` becomes an exactness opt-out).
(b) add a 16 B variant: `device const uint4* W`, 8 bf16/load, **2 rows per simdgroup** + two `simd_sum`
tails — ggml's NR0=2 layout; template on `TB` for verify.

**Expected.** 4.32 GB at 480–560 GB/s = 7.7–9.0 ms vs 17.63 → **save 8.5–10 ms/step**, 35.9 → ~26.5 ms
≈ 37–38 tok/s (`wk` alone = 1.81 GB, ~4 ms).

**Risk/effort: S.** Rounding: wide's summation order differs from `dense_row`, so CPU-golden bitwise
tests move (the kernel comment already says so). Keep the plain kernel behind an `--exact`/test flag and
re-baseline golden logits. No new float ops → no accuracy question beyond summation order.

## 2. Wide fp8 matvec with a LUT decode (est. 5–6 ms/step)

**Mechanism.** fp8 is 1 B/element, so our `LoadFP8` (`backend_kernels.metal:35-42`) runs `fp8_decode()`
(branch on `e==15&&m==7`, two `as_type`s, exponent fixup) **per byte**, plus a `c / bn` scale index, from
a 1-byte load per lane: 32 B per simdgroup per iteration. ggml (a) loads 4–16 codes per lane
(`dequantize_f8_e4m3_t4`, `mul_mv.metal:602-702`, chpt=4 → 16 codes/lane) and (b) **replaces decode with a
256-entry threadgroup LUT**: `kernels/mul_mm.metal:67-77`, `lut[i] = (half) f8_e4m3_to_fp32(i)` filled
once per threadgroup; `block_f8_e4m3` dequant is then one half load per code (`mul_mm_dequant`, 16-34),
scale hoisted per 32-code block.

**Our code.** `dense_matvec_fp8` / `dense_matmul_fp8_t` (`backend_kernels.metal:74-79,219-224`); no wide
fp8 kernel. DSA `wq/wo` and shared-expert `w1/w2` are load-time quantized (`model.cpp:237-251`), 1.29 GB
at 150 GB/s.

**Change.** `dense_matvec_fp8_wide_t{1,8}`: `device const uint4*` (16 codes), `float4` X, one scale per
16-code vector (block 32 ⇒ `bv=2`, same indexing as `i8_wide_row`), decode via `threadgroup half lut[256]`
(2 KB) built at kernel start, accumulate `fma(scale, dot(...))` exactly like `i8_wide_row`.

**Expected.** 1.29 GB at ~480 GB/s = 2.7 ms vs 8.63 → **save ~5.9 ms/step**. With #1: ~20.5 ms ≈ 49 tok/s.

**Risk/effort: S/M.** LUT must be bit-identical to `fp8_decode` incl. the 0x7f/0xff NaN rows — copy
ggml's `f8_e4m3_to_fp32` table semantics (`ggml/src/ggml-metal/kernels/dequantize.h`). Rest is the int8
wide pattern.

## 3. Few-row MMA for 4..16 tokens, `mul_mv_ext` shape for 2..8 (MTP verify)

**Mechanism.** ggml picks three matmul regimes by src1 row count (`ggml-metal-common.cpp:35-50,130-165`):
- n = 1 → `kernel_mul_mv` (above).
- 2 ≤ n ≤ 8 → `kernel_mul_mv_ext_q4_f32_impl` (`mul_mv.metal:602-702`): `nxpsg` threads along the row
  (16 if `ne00%256==0 && n<3`, else 8), `nypsg = 32/nxpsg` rows per simdgroup, `r1ptg` = n tokens per
  threadgroup, **chpt=4 float4 chunks unrolled, each loaded weight vector reused by all `r1ptg` token
  accumulators** (`sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg])`), reduction by explicit
  `simd_shuffle_down` steps.
- 4 ≤ n ≤ 16 for bf16 (3 for fp8, 6 for f32) → `kernel_mul_mv_mma` (`mul_mv_mma.metal:26-110`): **tokens
  are the 8 columns of `simdgroup_bfloat8x8`**, rt=1 for ≤8 rows / rt=2 for 9..16, K-step 32 (fp8) or 64,
  result tiles reduced through threadgroup memory, optional fused residual add (`FC_mul_mv_mma_add`).
  n > 8 → `kernel_mul_mm` (64×32 tiles, 128 threads, 4 simdgroup tiles: `mul_mm.metal:57-62,199-223`).
Measured crossovers (M3 Ultra): **4 rows for bf16**, 3 for fp8, 6 for f32 — below that matvec wins.

**Our code.** `dense_matmul_{bf16,f32,fp8}_t` with `DENSE_TILE=8` (`backend_kernels.metal:180-224`): one
row/simdgroup, TB=8 accumulators, still **2 B (bf16) / 1 B (fp8) loads**. Only path for verify (depth-3
MTP ⇒ 4 tokens) and chunked prefill. `docs/swarm-results`: acceptance is fine (0.561 @ depth 1) but verify
is too expensive (net 11.7 tok/s).

**Change.** Two kernels reusing #1/#2 loaders: (i) `dense_matvec_*_xN` in the `mul_mv_ext` shape
(nxpsg=8, nypsg=4 rows/simdgroup, r1ptg = n, 16 B weight loads shared across token accumulators);
(ii) `dense_matvec_bf16_mma`: `simdgroup_bfloat8x8` A = 8 weight rows × K, B = 8 token columns, rt=2 for
n>8, reduce in threadgroup memory (copy `mul_mv_mma_store`, lines 67-110). For n ≥ 9 fall back to #1's
token-tiled kernel (weight is read once per 8 tokens either way).

**Expected.** Verify cost/token ~2–3× lower, so 4-token verify goes from ~4 decode steps to ~1.6–2; with
0.561 acceptance at depth 1 (~1.15 tok/step at depth 2–3) MTP should land above plain decode instead of
11.7 tok/s. The only idea with **multiplicative** upside (target 40–50 tok/s effective once #1+#2 are in).

**Risk/effort: M.** New kernels + thresholds tuned on M5 Max (ggml's 4/3-row numbers are M3 Ultra). Needs
`simdgroup_matrix` bfloat support (check `has_simdgroup_mm` at init like ggml does).

## 4. hc read+norm: 101 launches/step at 16 µs each for 36 KB

**Mechanism.** llama.cpp has **no fused hyper-connection kernel for NemoChonk's 3 streams** — the graph
uses generic ops (`nemochonk.cpp:219-227`): `read = mul_mat(weights{3}, streams{3, n_embd*n_tokens})`
then `build_norm`; `write = mul_mat(mix 3×3, streams) + mul_mat(w{3,1}, u)`. That is 3–4 extra tiny
matmuls + a norm per site, strictly worse than our `wide_read_norm`/`wide_write`. Nothing to steal
kernel-side; the stealable pattern is their `GGML_METAL_FUSION_NORM_MUL` / `MUL_MAT_ADD`: fold a norm or
residual into the next kernel instead of launching it.

**Our code.** `glue_kernels.metal:119-137`: two full passes over the 3 streams (mix recomputed in pass 2),
a double-float `two_prod`/`dd_add` chain per element, 3 barriers in `tg_sum`, and
`#pragma METAL fp contract(off)` (line 32) over the whole file. 101 calls/step = 40 attn + 32 ffn + 28
`hc_moe` + 1 head; each is one 256-thread threadgroup on a 3072 row.

**Change (bitwise-safe).** Pass 1 caches the mixed+`bf16_round`ed row in registers (D/256 = 12 floats),
pass 2 writes it: per-element arithmetic order unchanged (`m = m + coef[s]*st[s*D+d]`), so results stay
bit-identical and the second stream read + second mix vanish; drop the trailing barrier in `tg_sum`.
Next step (M/L): fold read+norm into the consuming matmul — one threadgroup normalises the 3072-vector
into 12 KB threadgroup memory, then runs its row block, removing the launch entirely.

**Expected.** register cache 16 → ~9–10 µs: **0.6–0.8 ms/step**; folding in: another ~0.8 ms and one less
48 KB round-trip per site. The 72 `wide_write` calls are 3 µs each; merging them into the following norm
is another ~0.15 ms.

**Risk/effort: S** (register cache) / **M** (fold). Only constraint is the bitwise CPU-golden test on
`wide_read_norm` — the cache version satisfies it by construction.

## 5. GDnet recurrence: layout + per-token snapshots

**Mechanism.** `kernel_gated_delta_net_impl<NSG>` (`kernels/gated_delta_net.metal:9-208`): state stored
**transposed** (`M[i20][is] = S[is][i20]`, 44-53) so a thread's NSG columns are contiguous → `float4`
loads (`NSG=4`, line 214); grid `(S_v/nsg, H, B)` (`ggml-metal-ops.cpp:2204`). Extras we lack:
per-token state **snapshots inside the loop** (`K>1`, 184-193: slot `n_tokens-1-t`), written straight to
the recurrent cache by fusing the trailing `CPY` (`GGML_METAL_FUSION_GDN_CACHE`, ops 2110-2127) — exactly
what multi-token verify needs for O(1) rollback without replay (#35025 adds replay as an op: 81-134, plus
a `keep` flag); and a scalar-decay fast path (`G==1`, 139-147): one `exp` per head per token.

**Our code.** `gdp_kernels.metal:45-108`: `s[8][CPS]`, `CPS=2` → 8 B state loads, state row-major
`S[H,DK,DV]`, q/k L2-norm + scale per token, `NH=3` loop inside. gdp_mixer is 0.67 ms/step total, so the
ceiling is small, but it is 2016 calls/step of which the recurrence is the biggest.

**Change.** `gdp_recurrence_f32_c4` (already compiled) with `float4` loads and a transposed/padded state;
hoist `alpha` per head/token (not per column). For MTP: write the state after each of the r=3 steps and
per token into snapshot slots; drop `gdp_replay`.

**Expected.** 0.15–0.3 ms/step steady state; **2–4 ms per MTP commit** when MTP is on (replay gone).
**Risk/effort: S** (c4) / **M** (snapshots + wiring: `gdp_conv_silu` also carries 3 taps — snapshot that
too or replay only the conv).

## 6. MoE routing on GPU

**Mechanism.** ggml fuses **softmax (or sqrt-softplus) + top-k + GET_ROWS + optional renorm/scale into one
kernel**, one simdgroup per token: `kernel_topk_moe_f32` (`kernels/argsort.metal:431-594`), router bias in
score or logit space via a function constant, `n_expert ≤ 1024` in threadgroup memory. Expert ids stay a
GPU tensor; `mul_mat_id` consumes them (`kernel_mul_mm_id_map0`, `mul_mm.metal:270-413`), so routing has no
host round-trip.

**Our code.** `model.cpp:850-890`: gate matmul submitted, then `moe_finish` does `sync_to(ticket)` and
runs `router::select_experts_f32()` **on the CPU** for 512 experts × top-10, for this layer and up to 2
lookahead layers (`lookahead()`, 877). The arena prefetch genuinely needs host ids, so the sync stays, but
3×512-element selections per layer can go.

**Change.** One kernel `router_fused`: simdgroup per token, 512 logits → softmax/sigmoid+bias/renorm →
top-10 in registers → writes `ids[10]` + `weights[10]`; lookahead layers get their own small kernel on the
already-computed `pl/pl2`. Read back 3×20 words instead of 3×512 floats. Keep the CPU path as reference
for tests and the `deferred`/wave path.

**Expected.** 0.2–0.5 ms/step of the 2.7 ms non-kernel budget + fewer serial stalls. **Risk/effort: S/M.**

## 7. Lightning indexer as an fp16 simdgroup GEMM (low priority)

**Mechanism.** `kernel_lightning_indexer` (`kernels/fa_aux.metal:441-573`): threadgroup stages
`NK = NKPSG*NSG` keys (8×8) as half, then per query token a `simdgroup_half8x8` GEMM over `DK=128` (8
k-steps) with the 8 indexer heads as M (`NHPTG=8`); one lane per key applies **ReLU + head weight** and
sums over heads in the same kernel (`score += max(qk,0)*sw[ih]`, 553-558); mask added as f16.
Constants `ggml-metal-impl.h:152-156` (DK=128, NHPTG=8, NKPSG=8, NSG=8, NBPTG=8); grid
`(n_kv/NK, n_batch/8, stream)`. Plus graph shortcuts we already spotted: skip when `n_kv <= top_k`
(`nemochonk.cpp:333-335`) and fold `1/sqrt(dim*heads)` into `indexer_proj` (342).

**Our code.** `dsa_kernels.metal` score + radix-select + sparse MQA = 0.43 + 0.10 + 0.04 = 0.57 ms/step
across 8 DSA layers; scoring at `n_kv=8192` is the part that would use it. Win is fp16 MMA + ReLU/weight
sum in registers with zero extra traffic. **Expected ≤0.2 ms/step. Risk/effort: M, low priority.**

## 8. Micro items

- `#pragma METAL fp contract(off)` (`glue_kernels.metal:32`) covers `wide_write`, `vec_add`, `moe_combine`,
  `rmsnorm_rows`, `layer_norm_rows`, `wide_read_norm`. Only the dd normalisers need it; splitting the file
  restores FMA in the elementwise kernels (0.6 ms combined → 0.1–0.2 ms saved). Re-check each bitwise golden.
  Also `wide_read_norm`'s double-float `two_prod` chain is ~10 serial flops/element; if goldens tolerate
  fp32+Kahan that halves the kernel. Keep dd as default.

## Checked and NOT worth stealing (parity / no-op)

- **Top-k**: `kernel_top_k_f32_i32` (`argsort.metal:252-429`) = 4-pass 8-bit radix histogram in threadgroup
  shared + deterministic column-order compaction — same family as ours, and ours is 0.10 ms/step. Bitonic
  fallback for small rows exists (`ggml-metal-device.cpp:1746-1770`, ops `6422-6462`). Leave it.
- **MoE expert dispatch**: `mul_mat_id` builds an expert-major tile map on the GPU (`map0` → per-tile
  (expert, first entry, rows)) and takes the MMA path only when `n_tokens ≥ 32`
  (`ggml-metal-common.cpp:44-50`); for decode (n=1, top-10) it uses the token-major `mul_mv_id` grid
  `(rows/nr0, 1, n_expert_used*n_token)`. Ours (one launch for all 10 experts/layer, 2.6 ms at ~330 GB/s)
  is the same shape and better batched. Revisit only if MTP verify pushes n_tokens×top_k ≳ 32.
- **Hyper-connection fused kernels**: `kernel_dsv4_hc_pre/post/comb` (`misc.metal:699-900`) are
  DeepSeek-V4's 4-stream Sinkhorn variant, not NemoChonk's 3-stream read/mix/write; no `hc` op exists in
  the NemoChonk graph. Our fused kernels are ahead.
- **MXFP4**: `dequantize_mxfp4` + `mul_mm_id`/`mul_mv_id` instantiations match `mxfp4_kernels.metal`;
  no trick in `mul_mm` beyond the fp8 LUT.
- **`mul_mat_scale` post-pass** (`ops 2776-2824`): per-expert scales applied after the matmul; we fold
  in-kernel (better).
- **MoE gate/norm order**: router logits from the *pre-expert-normed* input (`routed`), experts on
  `latent_down(routed)`, shared expert in full `n_embd` (`nemochonk.cpp:296-318`). Our `model.cpp` matches.
- **Router bias space**: ggml throws unless `router_bias_space ∈ {score, logit}`; our `router.cpp` already
  implements both. Parity.

## Chat template parity (`models/templates/mistralai-NemoChonk.jinja` vs `src/core/chat_template.cpp`)

Line-by-line: **no definitive mismatch**, four things to pin with tests:
1. `reasoning_effort`: jinja defaults to `'high'` and always emits `[MODEL_SETTINGS]`; ours defaults
   `--reasoning-effort high` (`main.cpp:106,561`) but skips `[MODEL_SETTINGS]` when `settings_json` is
   empty (only if a caller passes an empty effort). Equal in the default path.
2. jinja wraps `[INST]…[/INST]` once per **run of same-role user messages**; ours per normalized message.
   `normalize()` merges consecutive same-role messages, so tokens should match — test 2 consecutive users.
3. jinja emits `[THINK]…[/THINK]` for `reasoning_content` ignoring `closed`; ours keys on `c.closed`.
   Matches the `thinking`-part branch, not the `reasoning_content` branch — test it.
4. Tool results: jinja emits at the last tool message, ids in `ns.calls` order then unmatched; ours
   `stable_sort`s by call index then result index. Same in the normal case; test unmatched/duplicate ids.

## Pointers

- Graph: `src/models/nemochonk.cpp` (load 84-186, trunk 214-258, MTP 260-285, MQA 287-294, MoE 296-319,
  indexer 321-352, GDP 354-405); recurrent base `src/models/delta-net-base.cpp:200-300`.
- Dense: `kernels/mul_mv.metal` (932-1010, 1054-1138, 602-702), `mul_mv_mma.metal` (26-110), `mul_mm.metal`
  (40-267, 270-413); policy `ggml-metal-common.cpp:35-50,130-165`; dispatch `ggml-metal-ops.cpp:2708-3263`.
- Indexer `kernels/fa_aux.metal:437-573` + `ggml-metal-impl.h:152-156`; GDnet `kernels/gated_delta_net.metal:1-214`
  + ops `2084-2207` + PR #35025; MoE routing `kernels/argsort.metal:241-594` + ops `6295-6380`; HC
  (DeepSeek-V4 only) `kernels/misc.metal:697-900` + ops `1577-1710`.
