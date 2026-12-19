# Speed lever A — int8 dense weights (REPORT)

Branch `dense-quant` (base 9670a48). At load time, every BF16 dense matmul weight except the MoE
router gates is quantized to int8 with per-(row, 128-column) scales. This is the same scheme as
`LmHead::Int8`. All dense matmuls (int8, fp8 and the BF16 that is left) now go through
readout-class "wide" kernels: TB=1 for decode and TB=8 for n>1, so there is one weight read per
8 tokens.

## Result

| real weights, locked, interleaved A/B | base 9670a48 | dense-quant |
|---|---|---|
| bench 64/64 decode tok/s (3 runs) | 27.24 / 27.44 / 27.87 | **56.57 / 57.00 / 56.99** |
| bench 64/64 ms/step p50 | 35.56 / 35.38 / 34.81 | **16.39 / 16.40 / 16.43** (target ≤ 27) |
| bench 512/64 prefill (2 runs) | 6692.8 / 6582.7 ms | **4366.0 / 4451.4 ms** |
| bench 512/64 decode tok/s, p50 | 28.40 / 28.34, 35.05 / 35.17 ms | 55.36 / 55.60, 17.99 / 17.94 ms |
| bench 64 prefill (64 tok) | 2851.9 / 3084.7 / 2964.5 ms | 2109.6 / 2124.3 / 2176.3 ms |
| MTP depth 1 (sanity) | 23.10 tok/s, verify 60.8 ms | 46.25 tok/s, verify 29.2 ms |
| init dense quantization | — | 186 ms (300 tensors, 4.23 GB → 2.18 GB) |
| phys footprint bench64 / bench512 | 26.86 / 28.98 GB | 26.15 / 31.15 GB |

Decode is 2.07× faster (p50 35.4 → 16.4 ms) and 512-token prefill is 1.5× faster. Quality:
- teacher-forced argmax agreement with the previous default is 124/128 (English) and 251/256
  (synthetic);
- logits rel-L2 has a median of 1.6e-2 and sampling TV has a mean of 1.4e-2;
- the wide kernels alone, with exact weights, already flip 1/128 and 4/256 at near-ties
  (noise floor below);
- the greedy chat reply is identical to the base reply for its first 478 characters (~85 tokens)
  and stays coherent after that.

## 1. Inventory

**BF16 dense matmuls (real model, `for_each_dense`): 329 tensors, 4.32 GB**

| class | tensors | params | what |
|---|---|---|---|
| gdp_qkv | 96 | 1660.9 M | GDP in-projections (qkv / z / b-a) |
| gdp_gate | 64 | 9.4 M | GDP small gate projections |
| gdp_out | 64 | 302.0 M | GDP out-projections |
| idx_k | 18 | 3.6 M | DSA indexer wk |
| router | 29 | 45.6 M | MoE router gates (28 + MTP) |
| latent | 58 | 136.8 M | MoE latent down/up projections |

- BF16 dense was **18.0 ms** of the 28.1 ms matmul time per decode step (base live_diag).
- DSA attention, shared experts and dense FFN were already FP8.

**FP8 calls per decode step: 104**

| calls | tensors |
|---|---|
| 32 | DSA wq / wk / wv / wo (8 layers × 4) |
| 8 | indexer wq_b |
| 56 | shared expert w1 / w2 (28 × 2) |
| 8 | dense FFN w1 / w2 (4 × 2) |

- That is ≈1.23 GB of e4m3 codes plus 0.15 GB of scales. They are load-time e4m3 encodings of BF16
  with `qscale_weight` per row and 32-column block; there are no F8 dtypes on disk.
- They ran on the old per-element/tiled fp8 kernels at **8.64 ms/step**. They now run on the new
  `dense_matvec_fp8_wide_t{1,8}` kernels at **3.0 ms/step**.

**Kernel time per decode step** (live_diag, 63 steps, `build/diag_runs/{base,new2}`)

| | base | dense-quant |
|---|---|---|
| matmul_bf16 | 18.0 ms | 0.61 ms (routers only) |
| matmul_fp8 | 8.64 ms | 3.00 ms |
| matmul_i8 (incl. lm head) | 1.47 ms | 6.55 ms |
| **sum** | **28.1 ms** | **10.2 ms** |

- Prefill forward (64 tok): matmul_bf16 went from 330 ms to i8 140 ms, and fp8 from 158.5 to
  60.0 ms.

## 2. Design

**Quantizer** (`Model::prepare_dense`, model.cpp)
- It runs at the end of `bind_weights`.
- Each BF16 TRef of a non-skipped class is quantized with `ref::quantize_i8_rows`: per (row,
  128-column group), scale = amax/127, round-to-nearest-even, codes clamped to ±127. This is
  bit-for-bit the lm-head scheme.
- Output goes into one `qmem_` PageArena chunk, in jobs of ≤256 rows on min(16, hw) threads.
  Tensors are deduped by source pointer (tied MTP weights).
- The TRef is rewritten to `dt="I8"`, `s_rows=R`, `s_cols=C/128`, and keeps `exact` = the
  original BF16 pointer for check mode.
- Cost is 186 ms on the real model.

**Kernels** (`backend_kernels.metal`)
- int8 uses the existing readout wide kernels: one simdgroup per row, NSG=8, 16-byte vector loads,
  fp32 accumulate.
  - TB=8 is bitwise equal to TB=1, so chunked prefill is bitwise equal to token-by-token.
  - New fallbacks `dense_matvec_i8` and `dense_matmul_i8_t` handle activations/weights that are
    not 16-byte aligned. The old path failed with an error.
- New fp8 wide kernel `fp8_wide_row<TB>`:
  - It decodes 4 e4m3 codes per uint with integer ops into fp16 bits:
    `((q&0x80)<<8)|((q&0x7f)<<7)`. The result is exact for all 254 finite codes; the test
    covers all 256.
  - The ×2⁸ exponent rebias is folded into the per-block scale.
  - uint4 loads (16 codes), fma into fp32.
- `matmul` routing (backend_metal.mm), in priority order:
  1. aligned I8 → wide;
  2. FP8 marked wide with cols%16 == 0 and block%16 == 0 → wide;
  3. BF16 marked wide → existing bf16 wide;
  4. otherwise the old tiled/plain kernels.

**Live ranges**
- After quantization, only the still-BF16 tensors (router gates, output/head refs) are registered
  as GPU buffers: 29 page-rounded merged ranges, 0.09 GB instead of the whole 13.66 GB mapping.
- The rest of dense.bin is `MADV_DONTNEED`'d once the warm-up join finishes, so the int8 copy does
  not double resident memory.
- Without madvise, bench64 peaked at 36.6 GB RSS.

**Config / CLI**

| `EngineConfig` | CLI | default |
|---|---|---|
| `dense_quant` | `--dense int8\|bf16` | int8 |
| `dense_quant_skip` | `--dense-skip <classes\|none>` | router |
| `dense_wide` | `--dense-wide on\|off` | on |
| `dense_check` | `--dense-check` | off |
| — | `--logits-dump F` / `--logits-ref F` | — (bench only, MTP off) |

- Unknown class names are rejected.
- `--logits-dump` / `--logits-ref` record or teacher-force the logits stream. Record format:
  `NEMOLG1\0` + V, then per readout V×f32 logits + int32 token.
- `tools/logits_cmp.py` compares two dumps.
- The summary JSON gains `dense`, `dense_quant{...}` and `logits_ref_check`.
- `--dense bf16 --dense-wide off` reproduces the base engine **byte-for-byte**. This was checked
  on both the greedy and the sampled chat reply.

## 3. Per-class decisions

**`--dense-check`, 32 steps of real activations.** Each quantized matmul is re-run with the exact
BF16 weights through the same wide kernel, and per-row rel-L2 is accumulated:

```
[dense-check] gdp_qkv     96 tensors 1660.9 M params | weight rel-L2 6.57e-03 | output rel-L2 mean 2.01e-03 max 4.96e-03 max |d| 0.137 (3072 calls, 9120 rows)
[dense-check] gdp_gate    64 tensors    9.4 M params | weight rel-L2 6.67e-03 | output rel-L2 mean 2.31e-03 max 9.89e-03 max |d| 0.0497 (2048 calls, 6080 rows)
[dense-check] gdp_out     64 tensors  302.0 M params | weight rel-L2 6.82e-03 | output rel-L2 mean 4.41e-03 max 1.07e-02 max |d| 0.858 (2048 calls, 6080 rows)
[dense-check] idx_k       18 tensors    3.6 M params | weight rel-L2 6.99e-03 | output rel-L2 mean 2.23e-03 max 6.04e-03 max |d| 0.0124 (512 calls, 1520 rows)
[dense-check] router      29 tensors   45.6 M params | weight rel-L2 6.73e-03 | output rel-L2 mean 1.38e-03 max 3.72e-03 max |d| 0.0452 (1760 calls, 5225 rows)
[dense-check] latent      58 tensors  136.8 M params | weight rel-L2 6.59e-03 | output rel-L2 mean 5.52e-03 max 1.80e-02 max |d| 0.284 (1792 calls, 5320 rows)
```

**Ablation: only class X quantized.** English prompt, 128 teacher-forced readouts at T=1,
compared with the previous default:

| quantized class | argmax agree | sampling TV mean |
|---|---|---|
| none (wide kernels only = noise floor) | 127/128 | 7.99e-3 |
| gdp_qkv | 127 | 1.01e-2 |
| gdp_gate | 128 | 1.02e-2 |
| gdp_out | 125 | 1.34e-2 |
| router | 126 | 1.13e-2 |
| latent | 127 | 1.09e-2 |
| idx_k | identical to noise floor | |
| all (v1) | 124 | 1.72e-2 |
| all but router (**final**) | 124 | 1.40e-2 |

| class | decision | reason |
|---|---|---|
| gdp_qkv, gdp_out, latent | **int8** | ~2 GB of the 4.3 GB read per step. Output error is 2e-3–6e-3, roughly the bf16 rounding scale. gdp_out has the largest ablation effect but no outlier behaviour, and the effect is still within 2× the noise floor. |
| gdp_gate | **int8** | Negligible (9.4 M params); no measured effect. |
| idx_k | **int8** | Output rel-L2 2.2e-3. Below a 2048-token context the indexer selects every key, so it cannot change results there. Longer contexts are not measured (gap). |
| router | **kept BF16 (exact)** | Its output error is the smallest (1.4e-3), but routing is a discrete top-k, so near-ties flip experts. Quantizing it raised TV mean 1.40e-2 → 1.72e-2 and lowered synthetic argmax 251 → 249/256. It is only 45.6 M params (0.09 GB/step): ≈0.3 ms. |
| fp8 classes | **unchanged codes, new kernel** | The fp8 values were already decided at load. The wide kernel is exact to fp32 reassociation (5e-4 vs CPU in the test). |
| lm head | unchanged (int8 from lever 3) | |

## 4. Quality

**Teacher-forced, final binary**

- English prompt (`tools/mtp_prompt_en.txt`, 64 tokens): reference = greedy run of the previous
  default (int8 head, BF16 dense, plain kernels); 128 readouts at T=1.
- Synthetic run: 256 readouts. The reference is that same previous default
  (`build/runs/syn-ref-prev.lg`).

```
fin-q-en-vs-prev:  [stats] logits vs ref (128 readouts, teacher-forced): argmax agree 124/128 | logits rel-L2 mean 2.44e-02 median 1.58e-02 max 2.46e-01, max |d| 3.41 | sampling TV mean 1.40e-02 max 1.34e-01 | min flip margin 0.0165
fin-q-en-vs-exact: [stats] logits vs ref (128 readouts, teacher-forced): argmax agree 124/128 | logits rel-L2 mean 2.50e-02 median 1.62e-02 max 2.46e-01, max |d| 3.4 | sampling TV mean 1.42e-02 max 1.36e-01 | min flip margin 0.0329
fin-q-syn-vs-prev: [stats] logits vs ref (256 readouts, teacher-forced): argmax agree 251/256 | logits rel-L2 mean 2.92e-02 median 2.52e-02 max 1.12e-01, max |d| 1.46 | sampling TV mean 1.11e-02 max 1.06e-01 | min flip margin 1.91e-05
```

Context for these numbers (same harness):

| comparison | argmax agree | logits rel-L2 mean | sampling TV mean |
|---|---|---|---|
| previous default vs exact (int8 head + bf16 dense) | 128/128 | 4.51e-3 | 3.0e-3 |
| wide kernels with exact weights (pure fp32 reassociation), English | 127/128 | 1.62e-2 | 7.99e-3 |
| wide kernels with exact weights, synthetic | 252/256 | 1.82e-2 | 7.24e-3 |

- The noise floor is large because a tiny sum-order change flips MoE top-k routing at near-ties,
  and that propagates.
- int8 adds about 0.6e-2 TV on top of that floor.
- Every argmax flip occurred where the reference top-2 margin was small (min 1.9e-5 synthetic,
  0.0165 English).

**Greedy transcript identity: not achievable, including with exact weights.**
- Free-running greedy on the English prompt, final binary vs previous default: identical for 29
  readouts, then diverges at readout 29 (reference top-2 margin 0.0165: token 42548 vs 201944).
- `greedy-wideonly` (exact BF16 weights, wide kernels) diverges at **the same readout**.
- So the divergence comes from fp32 reassociation crossing a near-tie, not from quantization.
- Over the 30 shared-input readouts: rel-L2 mean 1.57e-2 (wide-only 1.22e-2), argmax 29/30 for
  both.
- `--dense bf16 --dense-wide off` keeps byte-identical transcripts with base.

**Real-weight chat**: `chat --temp 0 --max-tokens 96`, question "In two sentences, why is the sky
blue?".
- base:
  ```
  [THINK]I need respond to user: "In two sentences, why is the sky blue?" Should have exactly two sentences likely concise. Should explain Rayleigh scattering: sunlight contains all colors, air molecules scatter shorter wavelengths more strongly, blue scattered across sky. Violet nuance perhaps not needed. Should have two sentences. Ensure scientifically accurate: molecules much smaller than wavelength scatter shorter wavelengths more strongly (proportional 1/lambda^4), blue scattered more than red. Why not violet?
  ```
- dense-quant (identical through char 478, "…1/lambda^4), blue "):
  ```
  [THINK]I need respond to user: "In two sentences, why is the sky blue?" Should have exactly two sentences likely concise. Should explain Rayleigh scattering: sunlight contains all colors, air molecules scatter shorter wavelengths more strongly, blue scattered across sky. Violet nuance perhaps not needed. Should have two sentences. Ensure scientifically accurate: molecules much smaller than wavelength scatter shorter wavelengths more strongly (proportional 1/lambda^4), blue light scattered throughout atmosphere, reaches eyes from all
  ```
- Sampled, 48 tokens, default seed. Different, because the sampled path diverges at the first
  near-tie, but coherent:
  - base: `[THINK]I need respond to user: "In two sentences, why is the sky blue?" Should have exactly two sentences, concise. Should explain Rayleigh scattering: sunlight contains all colors, atmosphere molecules scatter shorter wavelengths more strongly, blue scattered across`
  - new: `[THINK]I need respond in exactly two sentences why sky blue. Should have concise scientifically accurate Rayleigh scattering: sunlight scattered by air molecules, shorter wavelengths (blue/violet) scatter more strongly than longer wavelengths. Sky appears blue rather than violet because`
- Chat decode (one run each, not interleaved):

  | run | base | new |
  |---|---|---|
  | chat96 greedy | 26.1 tok/s | 39.9 tok/s |
  | chat48 | 24.8 tok/s | 33.5 tok/s |

  This is lower than bench because of short-context MoE arena misses at chat start.

## 5. Tests

New tests in `tests/test_metal_equiv.cpp`:

**`test_dense_ops`**
- All 256 e4m3 codes decode exactly through `fp8x4`.
- The wide fp8 kernel [4099×3072] with (1,32)-block and per-row scales matches CPU and the plain
  kernel within 5e-4. TB8 == TB1 bitwise.
- int8 with unaligned X takes the fallback, matches CPU, and tiled == per-token bitwise.

**`test_dense_model`** (synthetic model)
- Quant info is reported, and the router stays BF16 by default (`none` quantizes it as well).
- int8 Metal vs CPU stays within the routing-flip envelope, with an exact-weights + wide control
  printed. Greedy tokens are identical.
- **Chunk 1 == chunk 64 bitwise**: the token-tiled n>1 semantics are kept.
- int8 vs exact rel-L2 < 5e-2, with flips only at near-ties.
- Wide-only greedy == CPU.
- `--dense-check` per-class stats (mean < 2e-2) with skip `router, latent`; unknown class names are
  rejected.

`tests/test_diag.py`: the kernel-set checks accept `matmul_i8` where `matmul_bf16` used to be the
only dense kernel.

All suites pass on the final code (each rc=0, log in `build/runs/suites-final.log`):

| suite | result |
|---|---|
| `tests/run_metal.sh all` (opt + san) | 16/16 tests, 167 checks ×2 |
| `tests/run_orchestrator.sh all` | 13/13 tests, 205 checks ×2 |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 19/19 tests, 18622 checks ×2 |
| `make test-router` | 25/25 tests, 269 checks |
| `tests/run_diag.sh all` | 11/11 tests, 518 checks; 6/6 tests, 175 checks |

## 6. Gaps / caveats

- **Greedy identity** with the previous default is not achievable on this model while the wide
  kernels are used: the order of fp32 sums alone flips MoE routing at near-ties (shown above).
  Exact identity needs `--dense bf16 --dense-wide off`, which is byte-identical to base.
- **Memory**
  - Physical footprint at bench64 drops (26.86 → 26.15 GB).
  - bench512 rises 28.98 → 31.15 GB: the int8 copy (2.18 GB) is anonymous memory, and the
    prefill working set touches more experts.
  - Process RSS reads higher (25.1 → 29.6 GB at bench64) because clean file-backed dense.bin pages
    touched during quantization stay counted until the kernel reclaims them. `MADV_DONTNEED` on a
    read-only file mapping is advisory on macOS.
  - A future step could write the int8 copy to a cache file and map it, skipping both the BF16
    read and the anonymous copy.
- **Long-context indexer**: idx_k quantization was validated only below the 2048-key DSA selection
  threshold (it is a no-op there). Past 2048 tokens, top-k key selection could flip. Use
  `--dense-skip router,idx_k` if that matters (≈0 cost: 3.6 M params).
- **MTP** was only sanity-checked (depth 1: 46.25 tok/s, acceptance 0.658 vs base 0.561 on a
  different trajectory). The MTP linear (`mtp_linear` class) gets quantized but had 0 calls in the
  synthetic check run.
- **Prefill** still uses TB=8 wide matvecs, not a real GEMM. At 512 tokens, MoE experts (not dense)
  dominate.
- **Synthetic CPU vs Metal**: with random synthetic weights, bf16 rounding of activations amplifies
  differences (exact weights + wide kernels already show 2e-2 elementwise). The test therefore
  checks the flip envelope and greedy tokens rather than a tight elementwise bound.
- **Measurement noise**: another worktree (lever B) shared the machine and the run lock. Runs were
  taken through `tools/dq_lock.sh`, which uses the same lock directory/protocol as
  `tools/realrun_lock.sh` with a faster poll, base/new interleaved. The diag pre-flight flagged
  2 contaminating processes. Base numbers in this session (27.2–27.9 tok/s, 512 prefill
  6.58–6.69 s) are slightly worse than the published 27.6 / 6.34 s. The speedup ratios come from
  the interleaved pairs.

## Reproduce

```
make -f tests/diag.mk nemo
tools/realrun_lock.sh ./build/nemo bench --weights-dir <weights> --backend metal --prompt 64 --tokens 64 --log-level warn --kernel-events off
tools/realrun_lock.sh ./build/nemo bench --weights-dir <weights> --backend metal --prompt 512 --tokens 64 --log-level warn --kernel-events off
# quality
./build/nemo bench ... --dense bf16 --dense-wide off --temp 0 --logits-dump ref.lg   # previous default
./build/nemo bench ... --logits-ref ref.lg                                            # teacher-forced compare
./build/nemo bench ... --dense-check --tokens 32                                      # per-class error
tools/logits_cmp.py a.lg b.lg
```
`tools/dq_run.sh base|new <tag> bench64|bench512|chat48|chat96g|raw` is the A/B helper used
here.
