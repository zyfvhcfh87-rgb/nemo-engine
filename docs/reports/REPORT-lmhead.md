# REPORT: lm-head readout (lever 3)

Branch `lmhead-fast`, on top of `8827cc3`. Real-weight runs all went through `tools/realrun_lock.sh` at the spec settings (`bench --backend metal --mtp off --prompt 64 --tokens 64 --log-level warn --kernel-events off`, arena 24576 default). The weights dir was only read.

## Result

Shipped: an int8 lm head, quantized at load, as the CLI default (`--lm-head int8`); a vectorized BF16 readout kernel for `--lm-head bf16`; and a bit-identical fast path in the host sampler.

Medians of 3 locked real-weight runs per variant, interleaved base / bf16 / int8 in each round, spec settings:

| | decode tok/s | p50 ms/step | readout layer p50 (debug run) | lm-head kernel GPU p50 |
|---|---:|---:|---:|---:|
| HEAD `8827cc3` (base) | 20.95 | 48.8 | 6.15 ms | 3.51 ms |
| `--lm-head bf16` (wide kernel) | 23.36 | 39.8 | 5.49 ms | 2.83 ms |
| **`--lm-head int8` (new default)** | **26.79** | **36.1** | **4.06 ms** | **1.42 ms** |
| same, greedy (`--temp 0`), identical expert routing in all 9 runs: base / bf16 / int8 | 21.69 / 24.07 / **26.95** | 40.8 / 38.1 / **35.8** | | |

**Acceptance:**
- **Readout p50 ≤ ~4.5 ms:** met. 4.06 ms readout layer wall (6.15 ms on HEAD in the same window), 1.42 ms kernel.
- **Decode ≥ +10%, 26+ tok/s:** met. int8 ran at 25.74–27.20 tok/s across six runs, five of them ≥ 26. That is +15% over the brief's 23.3 baseline and +24–28% over HEAD measured in the same window. HEAD measured slower here than in the brief (20.95 vs 23.3), presumably because the parallel worktrees were contending for the machine.
- **Robust to the routing confound:** with the expert routing held fixed (greedy), the p50 step drops 40.8 → 35.8 ms (−5.0 ms). Against the earlier-session sampled base (41.3–41.6 ms) the drop is ≈ 5 ms as well. The same-window sampled base (48.8 ms) was slowed by contention, and its 12.7 ms gap overstates the gain (§6.1, §6.2).

Every suite passes except two `run_diag.sh` checks (§7). Those two were already failing: unmodified HEAD fails them identically.

**Coherence on real weights:**
- The default-int8 chat reply is **identical** to the BF16 reply. The 48-token sampled reply has the same seed and the same text.
- The 96-token greedy transcripts of int8 and BF16 are identical.
- A real-weight `--lm-head-check` over 128 tokens: logits rel-L2 mean 8.7e-3, argmax agrees on 126/128 positions (both flips were BF16 near-ties, top-2 margin ≥ 0.0035), sampling TV distance mean 8.6e-3 (§5.2).

## 1. Where the 8.3 ms came from

The lm head is `output.weight`, 262144 × 3072 BF16 = 1.61 GB, read once per decoded token by `matmul_bf16`. Three findings set the plan.

**The `readout` layer time is not the lm-head kernel.** In batched mode (`REPORT-batching.md`) the readout layer is where the step's deferred command buffer is flushed and waited on, because the host needs the logits. Its wall time therefore holds:
- the lm-head matmul;
- the GPU tail of the last MoE layer;
- the 1 MB logits readback;
- the final norm.

A debug run with kernel events on HEAD (`dbg-base`, 63 decode steps) shows the split:

| HEAD, mtp off | p50 | p95 | max |
|---|---:|---:|---:|
| readout `matmul_bf16` GPU time | 3.50 ms | 3.99 ms | 4.32 ms |
| readout layer wall | 6.09 ms | 6.71 ms | |

**The 8.3 ms / 15 ms figure in the brief comes from an MTP-on run.** MTP's verify forward reads out 4 positions. The old kernel (one token per pass) streams the 1.6 GB matrix once per position. With MTP off on HEAD the readout layer p50 is 6.1–6.9 ms, and the kernel itself runs at 3.5 ms (≈ 460 GB/s).

**The kernel was below the bandwidth roof but not by much.** 1.61 GB / 3.5 ms ≈ 460 GB/s, against ~550–580 GB/s this machine reaches on a pure stream (§2). Kernel tuning alone is worth ≈ 0.7 ms. A ≥ 2× cut needs fewer bytes. That means option 1, quantization.

## 2. Probe: kernel shapes (`build/probe`, scratch, not committed)

The probe is a standalone Objective-C++ harness over a 1.61 GB synthetic BF16 matrix with the real shape. Each candidate kernel ran with nsg ∈ {2, 4, 8} simdgroups per threadgroup; the figure is median GPU time per matvec. Two batches, verbatim (numbers vary ±15 % between batches on the shared machine):

```
base_bf16    nsg 2:  4.405 ms   365.6 GB/s  maxrel 1.04e-04      <- HEAD's dense_matvec_bf16 shape
base_bf16    nsg 4:  4.068 ms   396.0 GB/s  maxrel 1.04e-04
base_bf16    nsg 8:  4.421 ms   364.3 GB/s  maxrel 1.04e-04
bf16_v4_r1   nsg 2:  3.099 ms   519.7 GB/s  maxrel 5.05e-05      <- uint2 loads (4 bf16), 1 row/simdgroup
bf16_v4_r1   nsg 4:  3.061 ms   526.3 GB/s  maxrel 5.05e-05
bf16_v4_r1   nsg 8:  2.993 ms   538.1 GB/s  maxrel 5.05e-05      <- chosen BF16 kernel
bf16_v4_r2   nsg 8:  3.403 ms   473.2 GB/s  maxrel 5.05e-05      (2 rows/simdgroup: worse)
bf16_v8_r1   nsg 8:  3.489 ms   461.7 GB/s  maxrel 2.94e-05      (uint4 loads, 8 bf16: worse)
bf16_v8_r8   nsg 8:  3.349 ms   480.9 GB/s  maxrel 2.94e-05
i8_v16_r1    nsg 2:  1.442 ms   558.4 GB/s  maxrel 1.52e-05      <- int8 codes, uint4 loads (16 codes)
i8_v16_r1    nsg 4:  1.438 ms   560.1 GB/s  maxrel 1.52e-05
i8_v16_r1    nsg 8:  1.467 ms   548.9 GB/s  maxrel 1.52e-05      <- chosen int8 kernel
i8_v16_r2    nsg 8:  1.510 ms   533.2 GB/s  maxrel 1.52e-05
i8_v16_r4    nsg 8:  1.638 ms   491.7 GB/s  maxrel 1.52e-05
```
(`maxrel` is the error against an f64 reference over the same weights. For the int8 rows it is measured against the dequantized int8 weights. Some rows of the first batch are omitted. The second batch, comparing the buffer kinds `newBufferWithLength` / anonymous mmap / file mmap, changed the absolute numbers by up to 1.7× between runs but never the ranking.)

What the probe shows:
- **BF16:** vectorized `uint2` loads with one row per simdgroup reach ~540 GB/s, about 25 % faster than HEAD's kernel. Wider loads and more rows per simdgroup lose.
- **int8 with per-group scales:** moves half the bytes at the same ~550 GB/s, so it runs **2.1× faster** than the best BF16 kernel and ~2.8× faster than HEAD's.
- **nsg:** 8 is best or tied for both kernels, and grids of 32768 threadgroups saturate the GPU. This is noted at `src/core/backend_metal.mm`.

**Option 2 (a fused GPU argmax/sampler) is out.** It would save the 1 MB readback (~0.1 ms at the measured unified-memory rates) plus host sampling. Host sampling was 0.67–0.94 ms per token on the default settings and is now ~0.3 ms after §4. That is less than the int8 head buys, and it would put a second copy of the temp / top-p / min-p semantics on the GPU. Not taken; see Gaps.

## 3. Design

### 3.1 Kernels (`kernels/backend/backend_kernels.metal`, "readout-class matvecs")

Each kernel has one simdgroup per output row and 8 simdgroups per threadgroup. A template parameter TB sets the tokens per pass.

| kernel | loads per lane | buffers |
|---|---|---|
| `dense_matvec_bf16_wide_t{1,8}` | one `uint2` (4 BF16) | W, X as `float4`, Y |
| `dense_matvec_i8_wide_t{1,8}` | one `uint4` (16 int8 codes) | W, per-(row, column-group) f32 scale, X, Y |

- **Accumulation:** f32 throughout. The i8 kernel multiplies by the group scale once per 16-code chunk, as `fma(s, dot(...), acc)`.
- **TB = 8 (any n > 1):** each weight row is streamed once for up to 8 tokens. That covers MTP verify (n = 4) and the prefill readout of the last chunk.
- **TB = 1 (decode):** each row is streamed once for its single token.

`MetalBackend::matmul` routes to them as follows:
- `DenseW::dt == I8` always takes the wide kernel. Rejected with a clear error unless `cols % 16 == 0` and `(cols / s_cols) % 16 == 0`, so a 16-code chunk never straddles two scale groups.
- `DenseW::wide` on a BF16 weight takes the wide kernel when the alignment preconditions hold (`cols % 4`, 8-byte W offset, 16-byte X offset). Otherwise it falls back to the old kernel.
- Only the lm head sets `wide`. Every other matmul is untouched.

### 3.2 The int8 head (`NemoModel::prepare_lm_head`, `ref::quantize_i8_rows`)

At load, when `EngineConfig::lm_head == LmHead::Int8` and `output.weight` is BF16:
- **Quantizer:** symmetric per (row, 128-column group). The scale is `amax / 127`. The code is `nearbyint(w / s)` (round half to even) clamped to ±127. An all-zero group gets scale 0.
- **Size:** 262144 × 3072 int8 codes (805 MB) plus 262144 × 24 f32 scales (25 MB). Total 830 MB, against 1.61 GB BF16.
- **Placement:** the codes and scales live in the model's registered `PageArena`, so the GPU binds them in place.
- **Load cost:** quantizing on all performance cores takes ≈ 0.5–0.8 s (init 5.2–5.8 s bf16 → 6.0–6.3 s int8, real weights).
- **Synthetic group size:** the group is `gcd(128, dim)`, which must be a multiple of 16. The synthetic models have dim 64, so they get group 64.

On the CPU backend, the reference `ref::matvec` gained an I8 case (`code * scale * x`, f32). Metal and CPU therefore compute the same function, and the cross-backend tests compare them directly.

The CLI default is `--lm-head int8`; `--lm-head bf16` gives the exact head. The library default (`EngineConfig::lm_head`) stays `Bf16`: tests and embedders get the exact model unless they opt in.

`--lm-head-check` keeps the BF16 head alongside. Every single-token readout then also runs the BF16 head and reports per step:
- logits rel-L2 and max |Δ|;
- argmax agreement and the BF16 top-2 margin at any flip;
- total-variation distance between the two sampling distributions under the active sampler settings.

The results go to a debug event, the summary JSON (`lm_head_check`) and a `[stats]` line.

### 3.3 The stall, and the region hole

The first int8 build ran at 12.3–13.0 tok/s with a **better** p50 step: 36.5 ms against 41 ms. Every run carried 5–6 steps of 350–450 ms. On later runs it got worse, to 2.6–3.9 tok/s with a p50 of 470 ms:

```
int8-1   12.37 tok/s  p50  36.5 p95  380.1 max  383.9      (v1: codes in arena, bf16 head still inside the dense GPU region)
int8-2   13.01 tok/s  p50  36.3 p95  349.1 max  357.0
exp-int8  2.60 tok/s  p50 477.5 p95  517.1 max  553.5
```

The debug layer events put the stall in a MoE layer (layer 7, ~360 ms), not in the readout. Two experiments isolated it:

| experiment | decode tok/s | p50 step |
|---|---:|---:|
| `mlock` the int8 codes | 3.88, 2.78 | 70.4, 466.7 ms |
| quantize, but keep reading out with BF16 | 20.84, 17.69 | 44.2, 42.3 ms (no stall) |

The difference between the stalling and non-stalling configurations: the 1.6 GB of BF16 head pages had been faulted in by the CPU during quantization and were then **never touched by a GPU dispatch again**. They still sat inside the single no-copy MTLBuffer that wraps the whole dense mapping. The GPU's residency handling of that buffer apparently stalls (`recommendedMaxWorkingSetSize` is 55.7 GB, so this is not a plain budget overflow).

**Fix (`NemoModel::register_regions`):** when the BF16 head is dropped, the dense mapping is registered as two regions around a page-rounded hole that covers `output.weight`. The GPU then never maps those pages, and the OS can drop them, since they are file-backed and clean. With the hole:

```
v2-int8-1  24.80 tok/s  p50 38.2 p95 49.0 max 92.4
v2-int8-2  25.98 tok/s  p50 37.0 p95 48.4 max 52.1
v2-int8-3  26.47 tok/s  p50 36.3 p95 46.5 max 53.2
```

These steps have no stall. **The mechanism is inferred, not proven:** the fix removes the symptom in every run since, but no Metal-side counter confirms the cause. See Gaps.

With `--lm-head-check` the BF16 head is read every step. It stays in the region, and no hole is cut.

## 4. Host sampler fast path (`src/core/sampler.cpp`)

The readout's host side is the 262144-way sampler. On the default settings (T 1, top_p 1, min_p 0.005) it cost 0.67–0.94 ms per token: an exp and a store for all 262144 entries. With top_p < 1 it cost 15–30 ms, because the plain path fully sorts all 262144 probabilities.

`sampler_probs` and `Sampler::sample` now cut the work down before doing it:
- **min_p pre-cut:** a single max pass, then a pre-cut at `log(min_p) − 1e-9` in logit space, so only candidates within reach of min_p are kept.
- **top_p:** a `partial_sort` of only those candidates, when top_p < 1.
- **Draw:** taken over the candidate ids (`draw_ids`).

The result is **bit-identical** to the plain implementation. `tests/test_kvsam.cpp` carries a verbatim copy of the old functions (as of `8827cc3`) and checks probs bits, `n_kept` and 8 draws per case. The grid is 7320 cases: V = 262144 with gaussian logits + spikes + ties + bans, all-equal logits, and 60 small-V cases, each over temps × top_ps × min_ps.

Measured cost per `sample()`, V = 262144, opt build:

| settings | before | after |
|---|---:|---:|
| defaults (T 1, min_p 0.005) | 0.67 ms | 0.33 ms |
| T 0.7, top_p 0.95 | 15.75 ms | 1.44 ms |

Greedy decoding (temp 0) never used this path and is unchanged.

## 5. Equivalence

### 5.1 Stated tolerances and where they are tested

| what | tolerance | measured | test |
|---|---|---|---|
| int8 quantizer | codes in [−127, 127]; \|dequant − w\| ≤ scale/2 (+1e-5 rel); zero group → scale 0; outlier → code ±127; result independent of thread count | max 0.500 steps; all yes | `test_metal_equiv` "lm head ops" |
| wide BF16 kernel vs CPU `ref::matvec`, [4099 × 3072], n ∈ {1, 3, 8, 11} | rel 5e-4 | 7.2e-5 (vs old Metal kernel 1.8e-5) | same |
| int8 kernel vs CPU int8 reference, same shapes | rel 5e-4 | 6.0e-5 | same |
| TB8 pass vs per-token TB1 | bitwise | bitwise | same |
| int8 vs BF16 weights, random gaussian matrix | rel-L2 < 1e-2 | 6.48e-3 | same |
| synthetic model, int8 head, Metal vs CPU, teacher-forced logits | rel 1e-3 (the e2e witness) | 1.28e-5 (BF16 control 2.02e-5) | `test_metal_equiv` "lm head model" |
| synthetic model, int8 head, greedy transcript Metal vs CPU | identical | identical | same |
| synthetic model, int8 vs BF16 head, teacher-forced | rel-L2 < 2e-2; any argmax flip only where the BF16 top-2 margin ≤ 2 × the max \|Δ\| | 6.22e-3, max \|Δ\| 6.06e-2, 17/17 argmax agree | same |
| synthetic model, int8 vs BF16 head, free-running greedy 16 tokens | identical (documented) | identical | same |
| synthetic model, BF16 head on the wide kernel, Metal greedy vs CPU | identical | identical | same |
| sampler fast path vs plain | bitwise (probs, n_kept, draws) | 7320/7320 | `test_kvsam` "sampler fast path" |

The **greedy transcript requirement** holds on the synthetic model:
- **Exact path:** `--lm-head bf16` with the wide kernel gives a greedy transcript identical to CPU.
- **Default path:** `--lm-head int8` gives a greedy transcript identical across backends, and identical to the BF16 head over the 16-token test transcript.

int8 is a different function from BF16, so the two heads are not guaranteed to agree forever. The synthetic model's random lm head has many near-ties, and the `diag_synth` smoke run at 24 tokens diverged at token 15 on such a tie (BF16 top-2 margin smaller than the int8 error). That divergence is what the "flip only where margin ≤ 2 × max |Δ|" check pins down. On real weights it did not happen in any transcript (§5.2).

### 5.2 Real weights

`--lm-head-check` keeps the BF16 head and evaluates both heads at every single-token readout. The tokens decoded are the int8 head's, sampled. Run: `bench --lm-head int8 --lm-head-check --tokens 128`, spec settings otherwise. Verbatim:

```
[stats] lm-head check (int8 vs bf16, 128 readouts): argmax agree 126/128 | logits rel-L2 mean 8.71e-03 max 1.33e-02, max |d| 0.145 | sampling TV mean 8.62e-03 max 2.50e-02
"lm_head_check":{"readouts":128,"argmax_agree":126,"rel_l2_mean":0.00870989,"rel_l2_max":0.0132957,"max_abs":0.145109,"tv_mean":0.00862189,"tv_max":0.024968,"min_flip_margin":0.00352669}
```

What this means for users of the default:
- **Logits:** int8 moves the real logits by < 1.4 % rel-L2 per step, the same order as the synthetic 6e-3.
- **Sampling:** at the default sampler settings (T 1, min_p 0.005) the per-token sampling distribution moves by TV ≈ 0.009 on average (≤ 0.025). Over a long sampled reply the int8 and BF16 transcripts can therefore diverge. They did not in the 48-token chat test, which gave the same text with the same seed. **This is the documented sampling difference of the quantized variant.**
- **Greedy:** argmax flips happen only at near-ties. The 2 flips in 128 positions had a BF16 top-2 margin of 0.0035 logits or more, against a per-logit max |Δ| of 0.145. A greedy transcript on real weights can diverge from BF16 at such a tie. The 96-token greedy chat test did not. In the 9 greedy bench runs the expert miss counts are identical across heads (§6.2), which is consistent with identical transcripts. **Anyone who needs the exact BF16 function uses `--lm-head bf16`.**

**Coherence.** Locked `chat --mtp off --max-tokens 48`, prompt "In two sentences, why is the sky blue?", default int8 (`build/runs/chat-final.txt`):

```
[THINK]I need respond to user: "In two sentences, why is the sky blue?" Should have exactly two sentences, concise. Should explain Rayleigh scattering: sunlight contains all colors, atmosphere molecules scatter shorter wavelengths more strongly, blue scattered across
```

This is byte-identical to the `--lm-head bf16` reply with the same seed. Greedy, `--temp 0 --max-tokens 96`, int8 and BF16 are byte-identical:

```
[THINK]I need respond to user: "In two sentences, why is the sky blue?" Should have exactly two sentences likely concise. Should explain Rayleigh scattering: sunlight contains all colors, air molecules scatter shorter wavelengths more strongly, blue scattered across sky. Violet nuance perhaps not needed. Should have two sentences. Ensure scientifically accurate: molecules much smaller than wavelength scatter shorter wavelengths more strongly (proportional 1/lambda^4), blue scattered more than red. Why not violet?
```

## 6. Measurements (real weights, locked, spec settings)

Binaries for the A/B:
- base: HEAD `8827cc3` built into `build/nemo_base`, with HEAD's kernels.
- final: this tree in `build/nemo_final`.

Each round ran base, bf16 and int8 back to back under the lock. Other worktrees were taking real-weight runs between my runs throughout, and the machine was shared with their builds and tests. That is why base varies 17–23 tok/s run to run. Read the within-round comparisons, not the absolute numbers.

### 6.1 Spec settings (sampled, T 1, min_p 0.005, seed 1234)

| round | base tok/s (p50 ms) | bf16 tok/s (p50 ms) | int8 tok/s (p50 ms) |
|---|---|---|---|
| 1 | 21.15 (48.8) | 24.11 (39.8) | 26.79 (36.1) |
| 2 | 18.47 (50.9) | 20.26 (42.9) | 26.70 (36.4) |
| 3 | 20.95 (48.7) | 23.36 (39.8) | 27.17 (35.6) |
| **median** | **20.95 (48.8)** | **23.36 (39.8)** | **26.79 (36.1)** |

Earlier rounds in the same session:

| run set | build | decode tok/s | p50 ms/step |
|---|---|---|---|
| base | HEAD | 22.99 / 19.48 / 22.29 | 41.6 / 44.7 / 41.3 |
| bf16 | first wide-kernel build | 21.31 / 24.12 / 23.92 | 40.9 / 39.9 / 40.3 |
| int8 | with the region hole (v2) | 24.80 / 25.98 / 26.47 | 38.2 / 37.0 / 36.3 |

Verbatim, round 1. Base:
```
bench: backend metal | prompt 64 tok, prefill 13531.6 ms (4.7 tok/s) | generated 64 tok in 63 steps, decode 2978.3 ms (21.15 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 4.7 tok/s | decode 21.15 tok/s
[stats] ms/step p50 48.81 p99 63.03 max 63.03
[stats] ms/token p50 48.81 p95 60.75 p99 63.03 | slow steps 0 | arena hit 92.0% (20149/21907), evictions 0, read 24121.6 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 25612.2 MB (peak 25612.2 MB)
[stats] layer time: gdp 0.1% (9 us/call) dsa 0.1% (18 us/call) moe 96.6% (8869 us/call) dense 0.0% (2 us/call) readout 3.2% (8183 us/call)
```
`--lm-head bf16`:
```
bench: backend metal | prompt 64 tok, prefill 13703.0 ms (4.7 tok/s) | generated 64 tok in 63 steps, decode 2612.5 ms (24.12 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 4.7 tok/s | decode 24.12 tok/s
[stats] ms/step p50 39.79 p99 71.36 max 71.36
[stats] ms/token p50 39.79 p95 50.07 p99 71.36 | slow steps 0 | arena hit 92.0% (20149/21907), evictions 0, read 24121.6 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 25263.9 MB (peak 25263.8 MB)
[stats] layer time: gdp 0.1% (9 us/call) dsa 0.1% (17 us/call) moe 97.1% (8828 us/call) dense 0.0% (2 us/call) readout 2.7% (6925 us/call)
```
Default (int8):
```
bench: backend metal | prompt 64 tok, prefill 12913.1 ms (5.0 tok/s) | generated 64 tok in 63 steps, decode 2351.8 ms (26.79 tok/s)
[stats] prompt 64 tok (reused 0) | generated 64 tok in 63 steps | prefill 5.0 tok/s | decode 26.79 tok/s
[stats] ms/step p50 36.07 p99 62.14 max 62.14
[stats] ms/token p50 36.07 p95 43.52 p99 62.14 | slow steps 0 | arena hit 93.0% (20367/21907), evictions 0, read 21558.1 MB
[stats] MTP off: acceptance 0.000, 0.00 tok/step | KV 0.67 MB | RSS 23348.0 MB (peak 23347.9 MB)
[stats] layer time: gdp 0.1% (8 us/call) dsa 0.1% (15 us/call) moe 96.9% (8239 us/call) dense 0.0% (2 us/call) readout 2.9% (6999 us/call)
```

The `readout ... us/call` field of the `[stats] layer time` line is a **mean over all readout calls including the prefill one**. The prefill call waits for the whole last prefill chunk, so the field is not the per-token readout. The per-token figures (p50 of the decode-phase readout layer events and kernel events) come from the debug runs in §6.3.

### 6.2 Confound: sampled transcripts route differently; greedy control

The arena counters in §6.1 are deterministic per head:
- base and bf16 sample the same tokens: 1758 misses, 24.1 GB read in every run;
- int8 samples slightly different tokens from its slightly different logits: 1540 misses, 21.6 GB read.

That routing difference alone could account for part of the step-time gain. Control: the same A/B at `--temp 0`. All three heads then decoded the same greedy transcript, with **1562 misses and 21.5 GB read in all 9 runs**:

| round | base tok/s (p50 ms) | bf16 tok/s (p50 ms) | int8 tok/s (p50 ms) |
|---|---|---|---|
| 1 | 21.69 (47.0) | 24.07 (38.1) | 26.95 (35.4) |
| 2 | 23.24 (40.8) | 21.26 (46.2) | 25.74 (37.2) |
| 3 | 17.35 (40.8) | 24.93 (37.2) | 27.20 (35.8) |
| **median** | **21.69 (40.8)** | **24.07 (38.1)** | **26.95 (35.8)** |

Base round 3 had one 402 ms stall step, a contention spike (base contains none of this code). Its p50 is unaffected.

Verbatim, round 2 base and round 1 int8:
```
bench: backend metal | prompt 64 tok, prefill 11424.2 ms (5.6 tok/s) | generated 64 tok in 63 steps, decode 2710.9 ms (23.24 tok/s)
[stats] ms/token p50 40.80 p95 56.85 p99 62.76 | slow steps 0 | arena hit 92.9% (20345/21907), evictions 0, read 21481.2 MB
bench: backend metal | prompt 64 tok, prefill 11574.9 ms (5.5 tok/s) | generated 64 tok in 63 steps, decode 2337.9 ms (26.95 tok/s)
[stats] ms/token p50 35.36 p95 44.40 p99 69.18 | slow steps 0 | arena hit 92.9% (20345/21907), evictions 0, read 21481.2 MB
```

With routing fixed, int8 still cuts the p50 step by ≈ 5 ms against base (40.8 → 35.8) and the p95 from 54–70 ms to 43–48 ms. The readout layer itself accounts for ≈ 2.1 ms (§6.3) and the sampler for ≈ 0.3 ms at the sampled settings; greedy decoding doesn't use the sampler.

**The remaining ≈ 2–3 ms is not attributed.** In the debug runs it shows up as less MoE layer wall per step (34.0 → 31.8 ms) at unchanged non-readout `matmul_bf16` GPU time (17.48 vs 17.42 ms/step). The plausible cause is that streaming 1.6 GB less per token leaves the caches and the memory system to the expert traffic. This is not proven.

### 6.3 Per-token readout timing (debug runs, `--log-level debug --kernel-events on`, otherwise spec settings)

| | readout kernel GPU p50 / p95 / max | readout layer wall p50 / p95 | decode tok/s (p50 step) |
|---|---|---|---|
| base | 3.51 / 4.04 / 4.15 ms (`matmul_bf16`) | 6.15 / 6.72 ms | 23.44 (41.3 ms) |
| bf16 wide | 2.83 / 3.62 / 3.66 ms (`matmul_bf16`) | 5.49 / 6.21 ms | 23.87 (40.5 ms) |
| int8 | 1.42 / 1.57 / 2.08 ms (`matmul_i8`) | **4.06 / 4.62 ms** | 26.50 (36.6 ms) |

Per-step GPU totals in these runs: `matmul_bf16` 20.98 ms (base) → 20.65 (bf16) → 17.42 + `matmul_i8` 1.45 (int8).

### 6.4 MTP on (`--mtp on --tokens 32`, debug): the origin of the 8.3 ms

| | verify readout kernel (n = 4) p50 | commit readout kernel (n = 1) p50 | readout layer wall p50 / p95 |
|---|---:|---:|---|
| base | 7.46 ms | 3.62 ms | **8.01 / 14.71 ms** |
| bf16 wide (TB8 pass) | 2.88 ms | 2.80 ms | 7.29 / 9.98 ms |
| int8 (TB8 pass) | 1.61 ms | 1.42 ms | 4.62 / 8.81 ms |

The base row reproduces the brief's "readout p50 8.3 / p95 15 ms": the old kernel streams the matrix once per verified position. The multi-token pass makes the 4-position verify readout cost the same as a single one. MTP decode itself stays at 7.3–7.8 tok/s here, since its acceptance is lever 1's problem.

### 6.5 Memory and load

| | int8 default | BF16 |
|---|---|---|
| peak RSS | 21.7–23.9 GB | 23.5–25.6 GB |
| `footprint` | 22.6 GB | 24.2 GB |
| init (load) | 5.95–6.32 s | 5.16–5.75 s |

- **Memory:** with int8, the BF16 head's file-backed pages are outside every GPU region and are not read after quantization.
- **Load:** int8 adds ≈ 0.6 s for the multithreaded quantization.

The `--lm-head-check` diagnostic holds both heads. In the 128-token check run it showed the stall pattern of §3.3: 9.82 tok/s, p95 389 ms. Its timings are not meaningful, but its equivalence numbers are.

## 7. Tests

Final tree, all on this branch:

| suite | result |
|---|---|
| `tests/run_metal.sh all` | opt 13/13 tests, 144 checks; ASan/UBSan 13/13, 144 checks. Two new tests: "lm head ops: wide bf16 / int8 readout kernels, quantizer" and "lm head model: int8 head across backends, int8 vs bf16 head" |
| `tests/run_orchestrator.sh all` | 12/12, 193 checks, opt and san. Golden transcripts unchanged: the CPU path and `EngineConfig` defaults are untouched |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 19/19, 18622 checks, both. New: "sampler fast path == plain implementation, bit for bit" (7320 cases) |
| `tests/run_diag.sh all` | opt 9/11, 516 checks. The failing checks are "chat mtp: MTP on by default, drafts made" and "layer kinds complete ({'readout', 'dsa', 'gdp', 'dense', 'moe'})". **Both were already present:** unmodified HEAD `8827cc3` fails exactly these two. Neither involves this change. The first appears to assume the MTP default from before `ed8a277`. The suite stops before its san half. The "kill -9" harness test leaves a synthetic CPU bench orphaned; I killed the orphans from this worktree after each run |

Verbatim (opt run of `run_metal.sh`):
```
    quantize_i8_rows [37 x 3072] group 128: codes in [-127,127] yes, |dequant - w| <= scale/2 yes (max 0.500 steps), zero group -> scale 0 yes, outlier -> code 127 yes, threads-invariant yes
    readout kernels [4099 x 3072], n in {1,3,8,11}: bf16 wide vs cpu 7.2e-05, wide vs plain metal 1.8e-05, int8 metal vs cpu int8 6.0e-05 (tol 5e-04); TB8 pass == per-token TB1 bitwise yes
    int8 (group 128) vs bf16 weights, cpu: rel-L2 6.48e-03, max abs 2.84e-02 of |y| <= 4.53
    staged bf16 head (heap) vs cpu 1.8e-05; I8 with an 8-column scale block rejected yes
[PASS] lm head ops: wide bf16 / int8 readout kernels, quantizer             538.8 ms
    int8 head, metal vs cpu (teacher-forced): rel err 1.28e-05 rel-L2 1.78e-07 (tol 1e-03); bf16-head control 2.02e-05 / 1.74e-07; free-running greedy transcript identical
    int8 vs bf16 head (metal, teacher-forced, 17 positions): logits rel-L2 6.22e-03, max abs 6.06e-02 of |logit| <= 9.18; argmax agrees 17/17
    free-running greedy, int8 vs bf16 head: identical (16 tokens)
    bf16 head (wide kernel): metal greedy transcript == cpu (16 tokens)
[PASS] lm head model: int8 head across backends, int8 vs bf16 head         1457.7 ms
13/13 tests passed, 144 checks, 0 failed
```
and `test_kvsam`:
```
    fast path == plain implementation (probs bits, n_kept, 8 draws each): 7320/7320 parameter x logit cases
    V=262144 sample(): defaults (T 1, min_p 0.005) 0.67 -> 0.33 ms; T 0.7 top_p 0.95 15.75 -> 1.44 ms
[PASS] sampler fast path == plain implementation, bit for bit           5993.58 ms
19/19 tests passed, 18622 checks, 0 failed
```

The "lm head model" test uses prompt seed 77, as the existing end-to-end test does. The first seed tried, 91, flips an argmax in the **trunk** at the 1e-3 witness. The BF16-head control flips the same way at 5.99e-2, so the flip is the known bf16-rounding amplification of the synthetic model and has nothing to do with the head. The test prints the BF16-head control next to the int8 figure so that this stays visible.

## 8. Gaps

- **The stall mechanism is not explained (§3.3).** The region hole fixes the default path in every run since: 11 int8 runs (spec settings, sampled and greedy, plus two debug runs) with no stall step (max step ≤ 99 ms). The stall appeared whenever the int8 codes were in use while the BF16 head pages stayed inside the GPU-registered dense region: the first int8 build, and `--lm-head-check`. Both regions fit well inside `recommendedMaxWorkingSetSize`. If the cause is a residency or wired-memory budget, a larger arena (lever 4 measures 28–32 GB) could bring it back. **Re-run the int8 bench after any arena-default change.** `--lm-head bf16` is the fallback, and it doesn't stall.
- **int8 is not the BF16 function** (§5.2): logits move ≤ 1.4 % rel-L2, and argmax flips at near-ties (2/128 on real weights). Sampled and greedy transcripts can diverge from BF16 at such ties. None did in the tests run here.
- **Partly unattributed gain** (§6.2): ≈ 2–3 ms of the ≈ 5 ms p50-step gain is outside the readout layer.
- **The wide kernel only serves the lm head.** The other `matmul_bf16` calls (17.4 ms GPU per decode step: attention and shared-expert projections, router) still use the old one-load-per-lane kernel. The probe suggests ~20–25 % off those as well, but each needs its own alignment check and equivalence pass. This is the next lever on the same idea.
- **No fused GPU sampler.** The 1 MB logits readback and the host sampler remain. Readback is ≈ 0.1 ms; the sampler is now ≈ 0.3 ms at the defaults (§4). A GPU argmax for greedy decoding would save a little more, but it is not worth a second implementation of the sampler semantics at this size.
- **Measurement noise.** Every real run shared the machine with four other worktrees. The interleaved rounds, the greedy control and the debug kernel timings agree on direction and size, but single-run tok/s varies ±15 %.
- **The `[stats] layer time` readout figure is a mean that includes the prefill call** (§6.1). It is not the per-token readout. Unchanged from HEAD.
- **Synthetic near-tie divergence.** On the synthetic model the int8 head's 24-token `diag_synth` transcript diverges from BF16 at token 15, a BF16 top-2 near-tie. The test suite asserts the 16-token transcripts and documents rather than asserts longer free-running agreement.

## Files

| file | change |
|---|---|
| `kernels/backend/backend_kernels.metal` | `dense_matvec_{bf16,i8}_wide_t{1,8}` |
| `src/core/backend_metal.mm` | routing to the wide kernels, I8 validation, kernel list |
| `src/core/backend.hpp` | contract comment: I8, `DenseW::wide` |
| `src/core/cpu_ops.{hpp,cpp}` | `WDType::I8`, `DenseW::wide`, CPU I8 matvec, `quantize_i8_rows` |
| `src/core/model.{hpp,cpp}` | `LmHead`, `EngineConfig::lm_head{,_group,_check}`, `prepare_lm_head`, region hole, BF16 reference readout for the check |
| `src/core/sampler.{hpp,cpp}` | bit-identical fast path, `draw_ids` |
| `src/main.cpp` | `--lm-head int8\|bf16` (default int8), `--lm-head-check`, init/summary fields, `[stats] lm-head check` line |
| `src/diag/tracer.cpp`, `tests/test_diag.py` | kernel name `matmul_i8` |
| `tests/test_metal_equiv.cpp` | "lm head ops", "lm head model" |
| `tests/test_kvsam.cpp` | "sampler fast path == plain implementation, bit for bit" |
