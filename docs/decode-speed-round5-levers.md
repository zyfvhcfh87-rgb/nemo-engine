# Decode speed round 5 — adaptive spec + wnorm win; gpu-routing + fp8-LUT no-go (2026-12-18)

Merged into main: `adaptive-spec` (a137c3b) and `wnorm-fusion` (d50dfa3) — both clean merges on top
of ecad0d8, then merged as 830d1bd. Left unmerged (documented no-go, branches + reports kept):
`gpu-routing` (e621517), `fp8-lut` (2e4e04f).

Suites on merged main: metal 17/17 (176) x2, orchestrator 17/17 (261, incl. new test_auto),
diag 12/12 (573) + 7/7 (230), router 29/29 (553), kvsam 19/19 (18622).

## Merged 1 — wide_read_norm (wnorm-fusion)

kernels/backend/glue_kernels.metal only (+100/-20): one-pass threadgroup-memory cache of the mixed
bf16-rounded row (fast path S=3, D=3072, 12 elems/thread, chunked prefetch) + norm-weight prefetch
into tmem; tg_sum trailing-barrier drop (kReuse=false); fp-contract pragma split (elementwise kernels
back on FMA where goldens allow — wide_write/moe_combine stay contract(off) because their bitwise
goldens pin them).

| | old | new |
|---|---|---|
| wide_read_norm per call | 16.0 us (p50 15) | **6.8 us (p50 7)** |
| wide_read_norm per step (101 calls) | 1.62 ms | **0.69 ms (-0.93)** |
| locked A/B p50 step (4 pairs, median) | 15.76 ms | **14.82 ms (-0.925)** |
| decode tok/s | 63.3 | **67.4 (+6.4%)** |

Bitwise goldens: 0/284416 elements differ (lockstep), all other goldens unchanged. Norm-into-matmul
folding DEFERRED (would re-read the norm in every threadgroup: readout 32768 TGs -> +1.6 GB reads;
only breaks even at >=128 rows/TG).

## Merged 2 — `--spec auto` (adaptive-spec)

New --spec value: per-step draft-source choice between prompt-lookup (depth up to 6), MTP depth 1,
and plain steps, using rolling economics gates (EMA accepted-drafts/step with cooldown + re-probe),
prompt structure score (repeated 6-gram coverage: rep ~0.59 vs prose 0.00), lookup weak-match skip,
MTP confidence guard, and zero-cost MTP cache lockstep (queued host-side rows flushed with one
mtp_append before the next MTP propose). Defaults unchanged (--spec off).

Parent re-verify on merged main (locked, --prompt 512, 64 tokens):

| prompt | plain | auto | == |
|---|---|---|---|
| en (prose) | 54.3 tok/s | 54.3 tok/s (tok/step 1.00, acc 0) | plain |
| code | 54.3 | **58.6 tok/s** (1.75 tok/step, acc 0.75) | mtp d1 |
| rep | 60.0 | **116.6 tok/s** (6.0 tok/step, acc 0.833) | lookup d6 (115.3) |

Greedy chat output byte-identical plain vs auto (same sha256). Child's median-of-3: en 0.998x,
code 1.09x, rep ~0.965x of lookup d6 (noise band).

## No-go 1 — GPU-side MoE routing (gpu-routing, unmerged)

router_fused kernel built + wired into sync/wave/verify paths (exact parity: 0 id mismatches on
6985 real rows, max |dw| 5.96e-8, greedy identical; Kahan denominator needed to avoid a readout tie
flip). But the host router work is only 184 us/step and already hidden: step is GPU-bound (host
residue p50 0.27 ms); the GPU router costs 0.73 ms/step GPU time -> +0.67 ms/step slower. Default OFF
(--gpu-router on|off, --gpu-router-check for A/B). Branch kept for reference; do not merge.

## No-go 2 — fp8 LUT decode (fp8-lut, unmerged)

Current wide fp8 kernels already run at 456 GB/s aggregate / 492-596 GB/s on large shapes = 93-96%
of a load-only kernel ceiling (565-601). 256-entry fp8->fp16 LUT variant is bitwise identical
(254/254 finite + 2/2 NaN codes) but -0.02 ms/step -> below the 0.2 ms threshold; default stays
existing kernels. Branch kept (--fp8-lut off default), do not merge.

## Takeaway

The step is now GPU-bound with ~0.27 ms host residue; remaining large items in research doc are
mostly the deferred fold (accepted as not worth it) and multi-token/verify IO. Decode: ~67 tok/s
warm on prose/plain p50 ~14.8 ms (quiet box), 116-117 tok/s on repetitive via --spec auto.
