# Decode speed round 6 — expert kernel BW, auto-spec polish (+prefetch defaults), startup wall; dense4 no-go (2026-12-18)

Merged: experts-kernel (6bb51a6), spec-polish (74a7894), startup (96cb5c3) — clean merges on d22b361
(1b9aec3, 20d403a), then the prefetch default flip. Left unmerged: dense4 (92dd483, quality no-go).
Suites on merged main: metal 18/18 (182) x2, orchestrator 17/17 (263), diag 12/12 (573) + 7/7 (230),
router 29/29 (553), kvsam 19/19 (18622).

## Merged 1 — MXFP4 expert kernel bandwidth (experts-kernel)

kernels/mxfp4/mxfp4_kernels.metal + backend_metal.mm (batched grid 2 rows/simdgroup) + mxfp4_probe.mm
+ new `experts wide` test. The 4-bit path was ALU/x-load bound (load-only probe with the same 4 B
stride already hits ~558 GB/s vs old kernel 389-409): 2 rows per simdgroup sharing one 16 B x load,
fp16-bit-trick nibble decode (e2m1 exponent trick, 2^14 folded into ue8m0 exp; edge scales exact),
decode-once grouped/t2/t4/t8 (weight word + scale decoded once per (row,word), reused across calls).
16 B weight loads rejected (break per-word fma/simd_sum order for only ~2% load-only gain).

| | before | after |
|---|---|---|
| probe w1/w2 GB/s | 389 / 409 | **506 / 499** (~91% of load-only ceiling) |
| probe ms/step | 2.347 | **1.863 (-0.484)** |
| kernel-events real weights (28 calls/step) | 2.426 | **2.122 (-0.304)** |
| locked A/B p50 (3 pairs, en 512x64) | 17.96 ms | **17.54 ms (-0.42)** |

Bitwise == old per-call kernel on all variants (batched, grouped t2/t4/t8, edge scales, real pool).

## Merged 2 — `--spec auto` polish (spec-polish)

- Verify-chunk prefetch policy (auto only): lookahead already unions all n chunk tokens; the churn was
  over-width prediction. prefetch_width=0 (= top_k/token) + demote_unused_prefetch for auto:
  code n=2 io 3.5->2.8 ms (miss 6->4/fwd), rep n=7 io 9.4->0.7 ms (miss 16->0/fwd); prefetch reads
  code 6243->3367 / rep 3288->1450.
- Adaptive MTP depth 2 on code (q_top >= 0.6 and q2_top >= 0.35; verify n=3; gate EMA tracks
  d1-accepted): code 2.33 tok/step (0.72 acc).
- Verify probs on worker threads (bitwise); fast draft sampling (sampler_probs_ids, no 262k rescans).

Child locked medians (3 interleaved rounds, frozen prompt-hot snapshot):

| prompt | plain | base auto | auto (new) | vs plain |
|---|---|---|---|---|
| en (195) | 55.6 | 55.3 | **66.1** | 1.19x |
| code (512) | 56.4 | 59.3 | **64.1** | 1.14x |
| rep (291) | 60.5 | 117.5 | **141.0** | 2.33x |

Greedy first-64 ids identical plain vs auto on all three. Rejected (measured): verify route memo,
combined lookup+MTP, adaptive depth 3, prefetch widths 24-48 / depth 2 / io-threads 8, lookup d8.

**Default flip (parent):** plain decode gets the same prefetch policy — `--prefetch-width` default
16 -> 0 and `--demote-unused-prefetch` default on (main.cpp Options only; EngineConfig defaults
unchanged for tests). Parent single-run checks on merged main (worktree-local snapshot, --prompt
512 --tokens 64): en plain 58.1 tok/s p50 16.89 (r5: 54.3 / 17.9), code plain 57.1, code auto 67.1
(2.33 tok/step), rep auto 124.0, 64/64 warm 63.7 tok/s p50 14.95 ms; greedy chat hash identical.
(Higher child medians 66.1/141.0 came from a frozen prompt-hot snapshot.)

## Merged 3 — startup/load wall (startup)

fp8 weight quant (BF16->FP8, 112 tensors 2.61 GB) was single-threaded scalar: 1982 -> 143 ms
(256-row blocks across cores, bitwise; logits sha256 identical cold/warm/cold==warm); resident_frac
mincore parallel (load 234->143 ms, exit 998->534 ms); second dead-page drop skipped (70 ms);
load_phase debug events + timed teardown. Locked interleaved medians (3 pairs): wall 12751.9 ->
**9732.1 ms (-3019.8, -23.7%)**, real_s 12.91 -> 9.95; p50 unchanged 14.76/14.75. Not reducible:
restore_wait 1.55-3.5 s (8 F_NOCACHE threads, clamp ordering), make_resident ~0.4 s, teardown
~0.25 s. Remaining: tokenizer 128 ms, manifest 144 ms, Metal compile 55-75 ms.

## No-go — dense int4 (dense4, unmerged)

Symmetric int4 g128 (amax/7), wide i4 kernels; bytes 2.179 -> 1.122 GB (-48.5%); -2.7 ms/step
(uniform window). Quality vs current int8 default: output rel-L2 per class: gdp_qkv 0.037,
gdp_gate 0.042, idx_k 0.042, gdp_out 0.080, latent 0.100; teacher-forced logits (all classes):
argmax 59/64, rel-L2 median 0.148 vs int8-vs-int8 0.016, TV 0.073; greedy reply diverges after 120
chars (same prefix), sampled reply coherent. gdp_qkv-only: argmax 62/64, rel-L2 0.060, TV 0.039 —
still 3.8x above the int8 noise floor; not promoted. Default stays int8; branch kept (--dense4 off).

## State after round 6

Decode warm (64/64 bench, default plain): ~63.7 tok/s, p50 ~14.95 ms, bench wall ~6.1 s (was 8.4-9.4).
--spec auto: code ~64-67, rep ~124-141, prose = plain. Remaining ideas: prefill MMA, MTP depth-2
threshold tuning, dense int8 wide micro-opts.
