# Experts kernel round — wide MXFP4 matvec bandwidth

Branch `experts-kernel` (base `d22b361`). Files: `kernels/mxfp4/mxfp4_kernels.metal`,
`src/core/backend_metal.mm` (batched grid: 2 rows/simdgroup), new `tools/mxfp4_probe.mm`
(standalone bandwidth probe + load-only ceilings + real-layer sim), new test in
`tests/test_metal_equiv.cpp` (`experts wide`).

## What changed

The 4-bit path was ALU/x-load bound, not weight-load-width bound: a load-only kernel with
the same 4 B lane-strided access pattern already reaches ~558 GB/s vs the old kernel's
389–409 GB/s. The new kernels keep the exact per-lane word assignment and per-word fma
order (bitwise the old output), and cut the instruction path:

* **Batched (decode)** (`mxfp4_matvec_f32_batched`, grid `ceil(N/(NSG*2))`):
  2 output rows per simdgroup share one 16 B x load (2×float4), giving ILP + 2× fewer x
  loads; w1 shape (K=768, 3 words/lane) compile-time unrolled 3, general loop unrolled 4;
  scale conversion branchless; explicit fma (bitwise == old fused mul+add).
* **Decode both nibbles per byte** with an fp16 bit trick: the 3 magnitude bits become the
  fp16 exponent (`e2m1 * 2^-14`, code 1 = the fp16 subnormal, all exact), converted as
  `float2`; 2^14 folded into the ue8m0 exponent `2^(s-113)` for s in [0,240]; s >= 241
  (incl. 0xFF NaN) uses the unscaled `dot*16384` + old e8m0 path (exact edge scales).
* **Grouped / t2 / t4 / t8**: weight word + block scale are loaded and decoded **once per
  (row, word)** and reused for all calls of the tile (old kernel called `dot_word` per call:
  up to 8× redundant decode); full-tile path hoists the scale branch/factor out of the call
  loop; x loads are aligned float4 pairs; bitwise identical per-call order.
* **16 B weight loads were not adopted**: one lane cannot hold a 32-code block while
  preserving the old lane→word→simd_sum tree exactly (fma order + tree); the load-only
  probe shows 16 B vs 4 B gains only 2% on these shapes (567 vs 558 GB/s w1, 553 vs 554 w2).

## Profile first (locked probe, synthetic 280-expert pool = 936 MB > SLC)

`tools/mxfp4_probe.mm`: 28 layers × 10 experts per pass (935.7 MB/step over w1+w2 shapes),
medians of 21 passes in one command buffer per shape/pass; bitwise dumps compared to the
base kernel on the same data. GPU: M5 Max 40 cores, `MTLMathModeSafe`.

| w1 [4096,768] / w2 [768,4096] | before | after | ideal load-only (4B / 16B) |
|---|---|---|---|
| batched pass w1 (467.9 MB) | 1.204 ms, 389 GB/s | **0.925 ms, 506 GB/s** | 0.839 ms, 558 / 571 GB/s |
| batched pass w2 (467.9 MB) | 1.143 ms, 409 GB/s | **0.938 ms, 499 GB/s** | 0.845 ms, 554 / 556 GB/s |
| **decode step (w1+w2)** | **2.347 ms** | **1.863 ms (-0.484 ms, -20.6%)** | 1.684 ms |
| real-layer sim (w1+ffn_act+w2/layer) | 2.386 ms (85.2 us/layer) | **1.880 ms (67.1 us/layer)** | — |
| grouped t2 w1 / w2 | 2.00 / 1.95 ms | **1.41 / 1.17 ms** | — |
| grouped t4 w1 / w2 | 3.65 / 3.69 ms | **2.05 / 1.87 ms** | — |
| grouped t8 w1 / w2 | 7.13 / 7.15 ms | **3.86 / 5.09 ms** | — |

Kernel-events profile (real weights, locked, warm `build/ab_snap.bin`, prompt en 512 /
64 tok, debug kernel events, 63 decode steps): experts op per call median **86.0 → 76.0 us**
(mean 86.65 → 75.77 us); 28 calls/step: **2.426 → 2.122 ms/step (down 0.304 ms, -12.5%)**.
The probe predicts -0.484 ms; the engine run shows -0.304 ms: there is a ~6 us/layer
context gap not present in the standalone probe (even a synthetic Backend::experts op
measures 72.2 us/op vs 67.1 in the probe; base matches probe within 1.5 us). Investigated
and ruled out: shared x pointer, x/y host-mapped vs device buffers, real weights + real
scale/nibble distribution, 24 GB VA spread, ffn_act interleave, separate encoder per op,
alignment (x/H/Y all 16 B/256 B aligned, grid confirmed 512×10 and 96×10), GPU clock ramp.
Remaining suspect: engine-context timestamp/encoder or arena page-table interaction with
the faster kernel; documented as an open gap.

## Locked A/B p50 (bench --prompt-file tools/mtp_prompt_en.txt --prompt 512 --tokens 64)

Both binaries built from this worktree; `--arena-warm-file build/ab_snap.bin` (worktree
local, warm True on all runs), warn level, kernel events off, 3 ping-pong pairs:

| pair | base p50 ms | new p50 ms | delta |
|---|---|---|---|
| 1 | 17.639 | 17.510 | 0.128 |
| 2 | 18.164 | 17.542 | 0.622 |
| 3 | 17.957 | 17.614 | 0.343 |
| median | **17.957** | **17.542** | **0.415 (-2.3%)** |

Decode tok/s median 55.4 → 56.15 (+1.3%). Box was shared/busy (step p50 17.5 vs 14.8 quiet
in docs); pair median delta 0.343, median-of-medians delta 0.415. Earlier quiet pair set
gave base 17.5/15.69/15.64, new 15.40/15.38/15.45 (medians 15.69 → 15.40, -0.285).

## Correctness (bitwise)

All variants stay bitwise the original per-call kernel (`mxfp4_matvec_f32`, unchanged):

* New `test_experts_wide` (`tests/test_metal_equiv.cpp`): real shape H=4096 L=768, 8 calls,
  edge ue8m0 scales (0, 1, 240, 241, 254, 255 NaN), 16 B-unaligned x pointers (scalar
  fallback): batched vs per-call **BITWISE yes** (3 / 24 dispatches); grouped tile
  2/4/8 + mixed {1,3,8,17,2} vs batched **4/4 BITWISE**.
* `tools/mxfp4_probe.mm` dumps: base vs new for batched, grouped t2/t4/t8 on both shapes,
  synthetic and `--realpool` (real experts.bin bytes): **BITWISE**; grouped vs batched all
  **yes**.
* Existing suites green: `tests/run_metal.sh all` (opt 18/18 182 checks, san 18/18 182
  checks); `tests/run_orchestrator.sh` 17/17 261 checks; `tests/run_diag.sh all` 12/12 +
  7/7; `make test-router` 29/29 553 checks; `make -f tests/kvsam.mk test-kvsam` 19/19
  18622 checks; `kernels/mxfp4/test_mxfp4.py` 14/14 (incl. split-half and NaN hand case).

## Gaps / next steps

* Engine-context ~6 us/layer penalty (2.122 ms/step vs probe-implied 1.93–1.95) — find why
  `Backend::experts` real/synthetic measures 72–76 us while the identical kernel dispatch in
  the probe is 67 us; closing it would reach the <=2.1 / 1.9 target.
* Probe kernel is at 91% of the load-only XOR ceiling (499–506 vs 554–558 GB/s); the
  remaining 9% is the mandatory 2 fma/byte + decode. Bitwise order forbids block-per-lane
  16 B weight loads; a non-bitwise block-per-lane variant could be tried only with a
  re-baselined golden path.
* w2 grouped t8 is 5.09 ms/pass (w1 3.86): TILE=8 re-decodes row weights once but streams
  8 calls' x per word; a 2-row/tile variant or threadgroup x cache could trim prefill.
* w1 [4096,768] still 12% over load-only; 3-word unroll helped 2%; more rows/simdgroup
  (R=4/8) and NSG sweeps were slower (register/occupancy), kept R=2 NSG=4.
