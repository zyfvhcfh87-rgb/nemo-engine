# Experts engine-vs-probe gap (experts-gap round)

Branch `experts-gap` (base `b002680`). Question: why does the decode experts op cost 75-76 us/layer
(2.12 ms/step) in the engine while `tools/mxfp4_probe.mm` implies 67 us (1.88 ms/step)?

## Verdict

**The premise is wrong.** The 0.25 ms/step is not a measurement artifact, a dispatch difference or
a cb cost; it is what the same kernel costs in the engine's memory context. The probe's 67 us holds
only with the 28 expert layers back to back. In decode ~100 MB of other weights stream between two
experts ops; a probe that adds that traffic measures **74.9-75.8 us, the engine's 75.3 us**.
Placement, cb merging and four bitwise load-scheduling kernel variants were measured; none helps.

**The real loss found and fixed is host-side.** The GPU idled **~550 us every step** between the
readout and the next forward, ~350 us of it the sampler scanning 262144 logits. NEON argmax plus a
min_p pre-cut (bitwise) take the sampler from **354 to 23 us**. Locked A/B p50 goes
**14.824 -> 14.574 ms (-0.250 ms/step, -1.7%)**, 67.4 -> 68.6 tok/s, with identical output.

## 1. Measurement is right (H1 rejected)

`NEMO_CB_TRACE=<csv>` (new, backend_metal.mm, env-gated) logs every cb's GPU start/end and host
commit/completion with kernel events off; `tools/cb_trace.py` summarizes it. Warm en 512/64, base:
the experts-only cb takes **75.37 / 75.25 us** GPU time (median, 2 runs x 1764 cbs, p10 74.5, p90
76.3), flat over layers 0..27 (74.6-75.7), with 0.42 / 0.50 us GPU gaps before / after. Kernel
events give the same 75 us (2.115 ms/step), so they do not over-count. The experts cb is committed
~152 us (median) before the GPU needs it; it is late only on IO misses (13-19 of 1764).

## 2. Dispatch is identical (H2 rejected)

Decode (expert waves, model.cpp `moe_finish`) issues one `Backend::experts` op per layer, alone in its
cb: 10 calls of batched w1 (512x10) -> ffn_act -> w2 (96x10), NSG 4, 2 rows/sg. That is the probe's
kernel, grids and argument layout.

## 3. Context probe (`tools/expgap_probe.mm`, locked, 7 reps interleaved, us/layer)

Same 280-span pool, kernels, grids, call tables; fillers bind the hazard buffer so cbs serialize
as in the engine. The load-only twin reads the same bytes with the same grid, no decode.

| context of each layer's experts op | MXFP4 kernel | load-only twin |
|---|---|---|
| ref: one cb, 28 layers in one encoder (= mxfp4_probe) | 67.2-67.5 | 66.9-68.6 |
| one cb, dependent combine kernel between layers | 68.4-68.5 | 67.9 |
| 1 layer per cb, nothing between / after an ALU-only kernel | 70.8-71.3 / 70.8-71.0 | 68.0 / 67.8 |
| after streaming 8 / 32 / 64 MB of other memory | 71.7-72.1 / 72.1-74.3 / 73.8-74.4 | 68.1 / 68.1 / 68.8 |
| **after streaming 128 MB** (engine ~2.76 GB dense / 28 ~= 100 MB) | **74.9-75.8** | 70.1 |
| after streaming 256 MB | 87.3-91.0 | 71.9 |
| 256 MB SLC-resident traffic (4 MB x 64) / page-touch (TLB) / line-touch | 71.3-72.3 / 71.2-71.8 / 74.0-74.6 | 68.5 / 68.1 / 68.3 |
| 128 / 256 MB stream, then pre-touch the layer's 10 spans | 74.5-75.1 / 87.3-89.6 | 70.0 / 71.1 |

The penalty tracks how much *new* data recently went through the SLC; not TLB reach, clocks,
pre-touching or allocation (no-copy mmap pool, 3 rotating pools: unchanged). At 128 MB w1 goes 33.8
-> 36.1 us and act+w2 38.9 -> 41.2 us: spread efficiency loss, not a start-up stall. The decode
kernel is ~2x more latency-sensitive than a pure load stream (+4 vs +2 us at 128 MB). H3 holds as
cache *state*; placement can't move it.

## 4. Measured no-gos (all reverted)

* **Experts cb merged into the next cb** (`submit_lazy` on the last wave): cbs/step 85 -> 57.3,
  experts still 75 us, GPU busy 14.30 -> 14.38 ms/step, p50 14.89 -> 14.92 (noise).
* **Kernel load scheduling**: four `batched_rows` variants, all bitwise equal to the repo kernel
  (w1 h + w2 y, 28 layers), us/layer ref / alone / 128 MB / 256 MB: repo 69.2 / 71.3 / 75.0 / 90.7;
  w1 loads hoisted 69.6 / 72.0 / 76.6 / 89.5; + 1-iter prefetch 69.9 / 71.8 / 77.1 / 93.1; groups
  of 4 loads-first 68.5 / 70.8 / 76.1 / 88.0; double-buffered groups 71.8 / 72.6 / 77.3 / 90.9.
  Nothing beats the repo kernel in context; R=4/8 and NSG sweeps were slower (REPORT-expkern).
* **Inter-step GPU latency** (locked, 3 interleaved rounds, after the sampler fix): spinning on cb
  status in `wait()` p50 14.532 vs 14.562 ms (noise, burns a core); a "kick" cb on drain 14.603 (worse).

## 5. Real issue fixed: inter-step GPU idle (host sampler)

Per step, the trace shows one ~550 us GPU gap between the readout cb and the next forward: the host
sees completion 76 us after GPU end, does 378-393 us of work, then commit -> GPU start takes 93 us.
`Sampler::sample` alone took **354 us** at V = 262144 (defaults T 1, min_p 0.005); its NaN/max
scan was a dependent scalar compare chain. `src/core/sampler.cpp` (NEON on arm64, scalar elsewhere):
* `argmax_checked`: NaN-propagating 16-lane FMAX, then the first index equal to the max: same arg
  and `mx` (lowest id wins, -0/+0 tie), same throws (NaN/+inf, all -inf).
* min_p skips 16-blocks with no logit >= a float pre-cut (exact cut minus 1e-6 rel + 1e-30 abs slack,
  rounded down); other blocks run the unchanged exact double test in id order (same `kept` sum).

Microbench **354.3 -> 23.4 us**. kvsam `test_sampler_fastpath`: 7500/7500 bit-identical to the old
code (probs, n_kept, draws); new edge cases: tail max at V = 262147, -0/+0 tie, packed cut, NaN/inf.

| locked A/B, en 512/64, warm snapshot | base p50 ms (b002680) | new p50 ms | delta |
|---|---|---|---|
| pair 1 / 2 / 3 | 14.824 / 14.799 / 14.827 | 14.595 / 14.574 / 14.573 | -0.229 / -0.225 / -0.254 |
| **median** | **14.824** | **14.574** | **-0.250 (-1.7%)** |

Traces of the new build (2 runs): inter-step gap 549-572 -> **244-307 us**, host part 378-393 ->
97-109 us. Experts unchanged at 75.3-75.5 us. Final-tree sanity bench: p50 14.525 ms.

## Correctness / suites (final tree)

`run_metal.sh all` 18/18 + 18/18 san (incl. `experts wide` bitwise), `run_diag.sh all` 12/12 +
7/7 san, `run_orchestrator.sh` 17/17, `make test-router` 29/29, kvsam 19/19 (18628 checks): all
green. 48-token chat (seed 7) output hashes are identical to base at temp 0 and temp 1.

## Gaps / next steps

* In context the experts kernel loses ~4.8 us/layer to the load-only twin (0.13 ms/step). More loads
  in flight per thread without R=4's register cost is the only lever left.
* The rest of the inter-step gap (~150-170 us: wake + empty-queue commit -> start) is driver latency.
