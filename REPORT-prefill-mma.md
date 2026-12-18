# REPORT: prefill dense projections on the GPU tensor units (prefill-mma)

Branch `prefill-mma`, on top of `b002680`. All real-weight runs went through `tools/realrun_lock.sh`. They used worktree-local snapshots (`build/ab_snap.orig.bin` = the restored warm-ish map, plus prompt-hot copies made from it) and never touched the shared one. Baseline = `git archive b002680` built in `build/base_src/`. Every measurement is scripted in `tools/prefill_mma_bench.sh`.

## Result

Dense prefill projections with n ≥ 16 tokens now run on the M5 tensor units. That covers int8, wide FP8 and the bf16 router gates. They use MetalPerformancePrimitives `matmul2d` in `kernels/backend/mma_kernels.metal`: 64-token × 64-row tiles, with fp16 x and f32 accumulation. Each weight is read once per 64 tokens instead of once per 8. n < 16 (decode, verify, short tails) and the legacy `--dense bf16 --dense-wide off` path are unchanged, and both are bitwise identical to base on real weights.

| code-512, restored snapshot | base `b002680` | prefill-mma | |
|---|---:|---:|---:|
| dense projection GPU time (kernel events) | 1454 ms | **228 ms** | −84% |
| prefill_ms (median of 3, interleaved) | 2268 | **1504** | −34% |
| en prompt-hot prefill_ms (195 tokens) | 893 | **579** | −35% |
| decode p50 ms/token (en hot / code) | 15.91 / 16.40 | 15.81 / 16.34 | unchanged |

**The premise was wrong in three places:**
- Dense prefill cost 1.45 s of GPU time on code-512 (kernel events), not 0.45 s.
- Prefill is chunked at 64 tokens (`EngineConfig::prefill_chunk`), so every projection call already had n = 64. A 512-token prompt is 8 calls per weight, not one big GEMM.
- Activations are f32, not bf16.

**Targets:**
- **Dense ≤ 0.08 s: not met.** We reached 0.23 s. A 512-token prefill does 3.5 TFLOP of dense work: 3.43 G params × 2 × 512. The kernel alone runs at 25–35 TF effective, which would take 0.10–0.14 s. In the model it runs at 16 TF (217 ms).
- **Prompt-hot 0.52 → ≤ 0.2 s: not met.** It went 0.89 → 0.58 s on this box; base measured 0.89 here, not 0.52. The remainder is the routed experts (§3).
- **code-512 2.5 → ~2.1 s: beaten.** 2.27 → 1.50 s.

**Transcripts:** identical on en and rep (64/64). Code differs at 2 of 64 teacher-forced positions. Both are near-ties (base top-2 margin 0.0101). §4 shows this is the model's own sensitivity to *any* non-bitwise change: a run in which every projection is f32-class, with only the summation order different, flips an en token too.

## 1. Kernel design (`kernels/backend/mma_kernels.metal`, dispatch in `src/core/backend_metal.mm`)

- **Tiling.** One threadgroup (128 threads, 4 simdgroups) computes a 64 tok × 64 row tile with one cooperative `matmul2d<64, 64, 32>` (multiply-accumulate, f32 destination).
- **Loads.** The K loop steps 32 columns at a time. Each thread loads its share of the next X tile (f32) and W tile (int8, e4m3 or bf16) into registers while the tensor op of the current step runs. The tile is then converted into the other threadgroup buffer (double buffering, one barrier per step).
- **Conversions.** x: f32 → half. int8: half(code·scale), rel. rounding ≤ 2⁻¹¹, far below the int8 step. FP8: bfloat(e4m3·pow2 scale), exact. bf16: copied bit for bit.
- **Router.** The bf16 router gates (wide) use `dense_mma_bf16_xs`. It carries x as fp16 hi + fp16 lo (two tensor ops per step, ~22-bit x), so expert selection sees f32-class logits (rel-L2 3e-7 vs the TB kernel).
- **`--mma-xs on`.** Switches int8/FP8 to the same hi + lo kernels, as an ablation.
- **Tails.** Tokens ≥ n and rows ≥ rows are zero-filled on load and never stored: the tensor store is bounded by its extents. Any n and any row count work; cols must be a multiple of 32.
- **Split K.** Used when the row tiles alone leave the GPU underfilled (< 128 threadgroups, e.g. 3072 rows = 48 tiles). Up to 8 K slices write partial planes into one persistent private buffer, and `dense_mma_reduce4` sums them in plane order. The split depends on the weight shape only, never on n, so a token's output does not depend on the rest of its chunk: chunks of 16, 32 and 96 give bitwise-equal logits (test).
- **Routing.** `n ≥ --mma-dense` (default 16; `off` disables the route), int8 / wide FP8 / wide BF16, W and X 16-byte aligned. The kernels are compiled at startup with the Metal 4 language. On a device or OS without it the route silently stays off. `backend_kernels.metal` is not touched, so its decode and verify kernels are bit-for-bit what they were.
- **Probes.** `tools/mma_probe*.mm` covered simdgroup_matrix (0.9 TF f32, ~10 TF half: too slow), MPP tile shapes, split K and double buffering. A third int8 variant fed raw int8 codes to the tensor op (exact) and scaled each block's partial sums. It cost 2.2× the fp16 kernel and bought nothing at model level (§4), so it was dropped.

Kernel-only probe, n = 64, the real shapes in a 512 MB pool so the weights stream from DRAM (`tools/mma_probe3.mm`, `build/mma_probe3_n64.txt`):

| shape | TB8 (base) | MMA fp16 x | MMA hi+lo x | rel-L2 vs TB8 (fp16 / hi+lo) |
|---|---:|---:|---:|---|
| i8 9216×3072 | 1221 µs | 104 µs (35 TF) | 172 µs | 2.9e-4 / 2.1e-4 |
| i8 3072×3072 | 354 | 47 | 72 | 2.9e-4 / 2.1e-4 |
| fp8 12288×3072 | 1864 | 189 | 282 | 2.1e-4 / 7e-7 |
| fp8 3072×12288 | 2763 | 201 | 291 | 2.1e-4 / 7e-7 |
| all 11 dense shapes, summed | 8534 | 911 | 1352 | |

## 2. Kernel events, code-512 prefill, restored snapshot (`tools/kev_sum.py`)

| GPU ms (prefill, 8 chunks) | base | prefill-mma |
|---|---:|---:|
| matmul_i8 (2376 calls) | 952.0 | 153.6 |
| matmul_fp8 (832) | 470.5 | 64.9 |
| matmul_bf16 (440: router) | 31.7 | 10.0 |
| **dense total** (incl. the n = 1 lm head, 11 ms) | **1454.1** | **228.5** |
| experts (224) | 1099.6 | 1028.8 |
| everything | 2641.1 | 1336.5 |

Per call in the model: i8 9216×3072 1653 → 174 µs, 3072² 823 → 161 µs, 4608×3072 550 → 65 µs, fp8 3072×12288 2779 → 258 µs. wq (3072²) and wk (9216) run 2–3.5× slower in the model than in the probe, while wv (4608) matches the probe. Base TB shows the same pattern (3072² 823 µs, vs 354 in the probe), so it is not the kernel. It persists with the experts hot (§3), so expert streaming is not the cause either.

The probe reproduces it with GPU idle time. With one call per command buffer, a 200 µs or 1 ms host idle before each call makes the same kernels 2–5× slower: MMA 9216×3072 117 → 474–499 µs, TB8 1.25 → 3.3–5.9 ms. A 1 µs gap costs nothing, so it is the GPU clock/power state, not command-buffer boundaries (`build/mma_probe3 . 64 <idle_us>`). The in-model wq/wk behave like the first kernels after such a gap.

## 3. prefill_ms (median of 3, base/new interleaved, `--prompt 512`)

| | base runs | new runs | base → new |
|---|---|---|---:|
| (a) code-512 (512 tok), restored warm-ish snapshot, misses 1107 / 1134 | 2273 / 2268 / 2268 | 1826 / 1488 / 1504 | **2268 → 1504 (−34%)** |
| (b) en prompt-hot (195 tok: the file is 195 tokens), misses 253 / 248 incl. decode | 893 / 894 / 890 | 586 / 569 / 579 | **893 → 579 (−35%)** |
| code "prompt-hot" (its expert set does not fit the arena: still ~1300 misses) | 2274 / 2273 / 2268 | 1528 / 1499 / 1558 | 2273 → 1528 (−33%) |

Prompt-hot en, kernel events (0 prefill misses): prefill GPU 1208 → 544 ms (prefill_ms 907 → 576). Dense 609 → 103 ms; experts 550 → 408 ms, now 75% of the GPU time. The remaining dense time is mostly the wq/wk idle-gap effect (§2) and ~15 µs floors of the many small gate projections.

Decode p50 (ms/token, same runs): (a) 16.13 → 16.10, (b) en 15.91 → 15.81, code 16.40 → 16.34. Unchanged, as expected: n = 1 never takes the route, and `--mma-dense off` is bitwise base (§4).

## 4. Numerics (`--prompt 512 --tokens 64 --temp 0`; base `--logits-dump`, new `--logits-ref`, teacher-forced)

| new vs base: argmax agree / logits rel-L2 mean (max) | en (195 tok) | code (512) | rep (290) |
|---|---|---|---|
| **prefill-mma default** | 64/64, 1.53e-2 (0.26) | **62/64**, 2.83e-2 (0.13), flip margin 0.0101 | 64/64, 6.96e-2 (0.24) |
| `--mma-xs on` (x as hi + lo: int8 rounding only) | 64/64, 1.55e-2 | 62/64, 2.81e-2 | 64/64, 8.43e-2 |
| noise floor: `--dense bf16 --dense-wide on`, base TB vs new MMA + `--mma-xs` (every projection f32-class, only the summation order differs) | **63/64**, 1.71e-2, flip margin 0.0042 | 64/64, 1.73e-2 | 64/64, 5.75e-2 |
| `--mma-dense off` | bitwise (0) | bitwise | bitwise |
| legacy `--dense bf16 --dense-wide off` | bitwise | | |

**Reading:**
- The per-projection difference is 2–3e-4 rel-L2 (tests and probe). That is 20× below the int8 quantization error the baseline already carries (6e-3, `--dense-check`).
- At the logits it is amplified to ~1.5e-2. That amplification is a property of the model, not of fp16. Carrying x at 22 bits changes nothing, and pure f32 reordering gives the same 1.7e-2 and also flips a near-tie.
- REPORT-dense-quant measured int8-vs-exact at 2.5e-2 on en for comparison.
- The ~1e-3 the brief expected is not reachable by any non-bitwise kernel on this model. Greedy transcript identity is therefore a near-tie lottery: en and rep are identical, code is not.

fp16 headroom: every dense input class stays far below 65504. Input max |x| (code / en, `--dense-check`): gdp_qkv 131, gdp_out 316, latent 74, shared 245, dense_ffn 256 (relu² clamped at 256), dsa 18, idx 17, router 31.

## 5. Tests and suites

- **`test_metal_equiv` "prefill mma"** covers 105 cases: shapes 4…8320 rows × 96…3072 cols (row tails, split 1–8), int8 + FP8 (block / per-row / per-tensor scales) + bf16, n ∈ {16, 37, 64, 129}.
  - fp16 x vs an f64 reference with the same input rounding: max rel 1.7e-5, rel-L2 2.0e-7. So only f32 accumulation separates them.
  - vs the TB kernels: rel-L2 2.9e-4.
  - hi + lo with exact W (FP8, bf16) vs TB: rel-L2 3.0e-7.
  - Repeat runs are bitwise; a token is independent of the rest of its call (105/105).
- **Routing check:** n = 15, unaligned X and non-wide FP8/bf16 stay bitwise on TB.
- **Model check:** int8 + wide synthetic model; MMA chunk 16 = 32 = 96 bitwise; vs TB within the flip envelope (rel-L2 1.8e-3, argmax 9/9).
- The int8 dense-model chunk-1 vs chunk-64 bitwise check now pins the TB route, since chunk 1 can't take the MMA route.

| suite | result |
|---|---|
| `bash tests/run_metal.sh all` | opt 19/19 (187 checks), san 19/19 |
| `bash tests/run_orchestrator.sh` | 17/17 (263 checks) |
| `bash tests/run_diag.sh all` | 12/12 (573 checks) + 7/7 (230 checks) |
| `make test-router` | 29/29 |
| `make -f tests/kvsam.mk test-kvsam` | 19/19 (18622 checks) |

## 6. Gaps / next

- **Routed experts are now ~77% of prefill GPU time** (1029 of 1337 ms on code-512) and still run per-expert TB kernels. That is the next lever. With 64-token chunks an expert sees ~3 tokens, so MMA does not apply there directly. Bigger chunks for the expert phase would: `--chunk 128/256` probes were too noisy under box contention to conclude (1366–1869 ms), but chunk 256 cut arena misses 1134 → 913.
- **GPU idle gaps** (§2). The first projections of a GDP layer run 2–3.5× slower than in isolation, costing ~45 ms per 512-token prefill on MMA and far more on base TB. The probe ties this to the GPU clocking down during host idle ≥ 200 µs, but kernel events carry no GPU start times, so the in-model gaps are not proven. Next step: record GPU start/end per command buffer, then keep the queue fed across the router wait (encode ahead).
- **The 0.08 s dense target** needs more than fp16 tensor throughput at n = 64. Options are int8×int8 tensor ops with quantized activations (numerics change) or fewer, larger dense calls. (The route is Metal-only; the CPU backend is unchanged.)
