# REPORT: routed MXFP4 experts on the GPU tensor units (perf-expert-mma, item 7b)

Branch `perf-expert-mma` on top of `09ed57e`. Everything here was measured on **synthetic** tensors only: a probe with a ~1 GB pool of MXFP4 expert spans in the real layout, plus the synthetic test suites. Nothing in this round opened real weights or ran `nemo`. The real-weight A/B is scripted for the parent in `tools/expert_mma_ab.sh` (§7). Machine: Apple M5 Max, other worktrees active (box ~83% free). Expect ±5–10% run-to-run variance on probe timings.

**Update 2026-12-21: on by default** (`--mma-experts 16`; `model.advanced.mma_experts`, 0 = off) in the CLI, server and
GUI, by the user's choice after the real-weight runs in REPORT-prefill-block.md §6. The §7 gates passed; one extra
8K-token run diverged at a top-2 margin of 0.067, above the 0.05 the rule allows, and the user accepted that. The
library's `BackendOptions` stays 0. The text below describes the original round.

## Result

The new path is behind `--mma-experts N` and is **off by default**. When on, a forward of ≥ N tokens runs every routed-expert call on the tensor units:
- Weights: MXFP4 dequantized **exactly** to bf16.
- Inputs: x in fp16, or fp16 hi + lo with `--mma-experts-xs on`.
- Accumulation: f32, with `ffn_act` fused into the w1 store.
- Dispatches: 2 per op instead of 3.

Decode and verify forwards (n < N), unaligned inputs, unclamped activations and kernels missing on the device all keep the existing grouped/batched SIMD kernels, **bit for bit**.

| synthetic, one 64-token prefill chunk = 28 MoE layers (17 920 calls, live-like routing union 157/layer) | base grouped SIMD | `--mma-experts 16` | `--mma-experts 16 --mma-experts-xs on` |
|---|---:|---:|---:|
| expert GPU time per chunk (probe, median of 11) | 141.5 ms | **47.2 ms (×3.00)** | 51.1 ms (×2.77) |
| useful TF/s / GB/s (union bytes) | 1.59 / 104 | 4.78 / 312 | 4.41 / 288 |
| per-expert output vs exact double (rel-L2) | 2.1e-7 | 3.1e-4 | 8.3e-7 |

Across routing models at n = 64, the speedup was **×2.98–3.58**, and **×1.26–2.40 at n = 16** (§3.4–3.5).

Real-weight context, not measured here: on code-512 the routed experts are 1029 of 1337 ms of prefill GPU time (REPORT-prefill-mma §2). The probe's base reproduces that per-chunk cost: 129 ms per chunk in the model vs 130–168 ms in the probe. If the model shows the same op-level ratio, experts would drop to ~0.31–0.40 s on code-512. **That projection is the parent's to verify (§7).** Model-level effects such as arena misses, IO and GPU idle gaps can eat part of it.

## 1. Changes

| file | what |
|---|---|
| `kernels/mxfp4/mxfp4_mma_kernels.metal` (new, 267 lines) | Metal-4 MPP `matmul2d` kernels `mxfp4_mma_t16` / `mxfp4_mma_t16_xs` (`:250-251`). Helpers: `emma_act` `:59` (== `ffn_act_f`), `emma_lane_bits` `:66`, `emma_dec8` `:72` (exact bf16 decode), `emma_tile` `:105` (load/stage/decode/MMA/epilogue), K loop `op.run` `:204-208`, store `:217`. Probe-only variants are under `#ifdef EMMA_PROBE_VARIANTS` `:253`. Design notes are in the header `:1-46`. |
| `src/core/backend_metal.mm` | `ExpMmaParams` + tile constants `:112-113`. The kernel file is compiled only when `mma_experts_min > 0` `:196-197`, through `load_metal4` `:1256`, which `load_mma` became; the dense call passes its own names, threads 256, unchanged. Route in `experts()` `:802-848`: the conditions `:811-812`, then alignment checks, ≤16-call same-expert tiles `:828`, 2 dispatches `:841-843`. `mma_experts_min()` override `:1127`, member `mma_exp_ok_` `:1452`. The SIMD grouped/batched/per-call paths below the route are untouched. |
| `src/core/backend.hpp` | `BackendOptions::mma_experts_min` / `mma_experts_xs` `:103-115` (default 0/off), `ExpertShape::tokens` `:144`, `Backend::mma_experts_min()` `:315-317`. |
| `src/core/model.cpp:1512` | `moe_finish` passes the forward's token count `n` in `ExpertShape`. |
| `src/app/engine_host.{hpp,cpp}` | `Opts::mma_experts{,_xs}` (`hpp:93-95`). `--mma-experts N\|off`, `--mma-experts-xs on\|off` in `parse_common_option` (`cpp:87-91`), so they work for bench/chat/eval/serve argv. Validation `cpp:161`, backend options `cpp:604-605`. Eval config JSON `cpp:451`. Init event `mma_experts`, `mma_experts_xs` and **`mma_experts_active`** `cpp:718-719`: the threshold in effect, which is 0 when the kernels did not compile. |
| `src/main.cpp:120-123` | help text |
| `src/diag/tracer.hpp:145`, `tests/test_longctx.cpp:1041` | wrapper backends forward `mma_experts_min()` |
| `gui/Sources/NemoKit/EngineArgs.swift` | `commonFlags` += `--mma-experts`, `--mma-experts-xs` (keeps the GUI's flag-drift contract test green) |
| `tests/test_metal_equiv.cpp` | `test_experts_mma` `:2726` (registered `:3316`). Optional `argv[2]` test-name filter in `main` (default run unchanged). |
| `tools/expert_mma_probe.mm` (new) | synthetic timing/numerics probe (§3) |
| `tools/expert_mma_ab.sh` (new) | parent real-weight A/B script (§7) |

Not changed:
- `server/config.cpp` `model.advanced.*`, the GUI settings and the design doc table. The knob is CLI-only until the parent picks a default. `nemo serve --mma-experts 16` works through argv.
- `mxfp4_kernels.metal` and the SIMD paths.

## 2. Kernel design / tile mapping

- **Work unit.** One threadgroup (128 threads = 4 simdgroups) computes **TN = 128 output rows × TM = 16 calls** of one expert. It runs one cooperative `matmul2d<16, 128, 32>` per K step (`matmul2d_descriptor(16,128,32,false,true,false,multiply_accumulate)`, half x × bfloat W → f32, `execution_simdgroups<4>`).
  - Grid: `(ceil(N/128), n_tiles)`.
  - Tiles: ≤ 16 consecutive calls of one expert. They come from the same expert-major call order and the same `GroupTile`/`CallXY` tables as the grouped SIMD kernel.
  - w1: N = H = 4096, K = L = 768. w2: N = 768, K = 4096.
- **Per K step (KC = 32 = one MXFP4 block per row).** Register double buffering: step k+1's global loads are in flight while step k's tensor op runs.
  - X: each call's 32 floats, float4 loads (calls ≥ n are zero), converted to half. XS also stores lo = half(x − hi) and runs a second `op.run` on it.
  - W: each row's 16 bytes and 1 scale byte, decoded to bf16 into threadgroup memory.
- **Exact dequant.** An e2m1 value has ≤ 2 significant bits, and bf16 has f32's exponent range, so `e2m1·2^(s−127)` is exact for every scale byte 2…252.
  - The fp16 bit trick of `mxfp4_kernels.metal` gives `e2m1·2^-14` exactly. The kernel multiplies by `fold = 2^(s−113)` for s ≤ 240. For s > 240 it multiplies by 2^14 and then 2^(s−127), as a branch: a select cost ~15%.
  - **Word-lane decode (DEC 1).** Two codes per 32-bit op via the 0x000F000F lane masks. Within each 8 columns the tile holds K in the order 0 4 1 5 2 6 3 7, and X is staged in the same permutation, so the dot product is the same set of pairs. This is the step that took the kernel from 50.5 to 47 ms (§3.2).
- **Epilogue.** The f32 accumulator tile is stored through threadgroup memory, aliasing the W buffers, so the total is ~19 KB per threadgroup. Each thread then writes float4 to `Y + xy[c].y + row`, with a scalar fallback for unaligned rows or row tails. The w1 pass applies `ffn_act` there, which removes the separate `ffn_act` dispatch; it was measured bitwise equal to the separate kernel.
- **Determinism and chunk invariance.**
  - A call's result depends only on its own x and expert, not on its tile-mates or position. This is tested: each call alone, reversed order and repeat are all bitwise equal.
  - Every call of a forward with n ≥ N takes the route, so a forward's results do not depend on how the prompt was chunked. The mini-model check confirms chunk 16 == 32 == 96, bitwise.
  - No atomics and no split-K, so the output is deterministic.
- **Host guards (`backend_metal.mm:811-818`).** All of these must hold, otherwise the unchanged SIMD path runs:
  - `one` buffer for spans/x/y
  - kernels compiled
  - `s.tokens ≥ mma_experts_min`
  - L, H % 32 == 0
  - 0 < clamp ≤ 128, so the w2 input `relu²(clamp·tanh) ≤ clamp²` stays far inside fp16
  - x rows 16-byte aligned, packed weight rows 8-byte aligned
- **Scratch.** Same lifetime and staging as the grouped path (`c.scratch(NC·H·4)`, 256-byte aligned stage buffer, tables via `c.in`), so deferred waves and staging behave as before.

## 3. Synthetic timings (`tools/expert_mma_probe.mm`)

```
clang++ -std=c++17 -O2 -fobjc-arc tools/expert_mma_probe.mm -framework Foundation -framework Metal -o build/expert_mma_probe
build/expert_mma_probe . --check --variants --sweep           # §3.1-3.3, §4
build/expert_mma_probe . --union 127 | --flat [--union 127] | --n 128 --union 220            # §3.4
build/expert_mma_probe . --n N --alpha 1.324 | --n N --hot 167                                # §3.5
```

Probe setup:
- Pool: 300 spans with the real nibble distribution and scales 116…124. Activations are Gaussian.
- Routing: per layer, every token picks 10 distinct of 512 experts by Gumbel-top-k over a Zipf popularity fitted to the target union (live 163, bench 127). Calls are expert-major/token-ascending, exactly as `moe_finish` issues them.
- Measurement: one pass = 28 `experts()` ops in one command buffer, median of 11.
- Base: the production grouped SIMD dispatch (`mxfp4_matvec_f32_grouped{,_t2,_t4}` + `ffn_act`), replicated from `experts()`.

### 3.1 Main result (n = 64, Zipf α 1.324 → union 157.2/layer, 4.1 calls/expert, max group 64)

Share of calls by expert group size:

| group size | ≤1 | ≤2 | ≤4 | ≤8 | ≤16 | ≤32 | ≤64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| share of calls | 13.7% | 8.4% | 9.1% | 10.7% | 11.5% | 15.4% | 31.2% |

| kernel | ms/pass | µs/layer | TF/s useful | GB/s union / tile bytes | vs base |
|---|---:|---:|---:|---|---:|
| base grouped SIMD | 141.46 | 5052 | 1.59 | 104 / 130 | — |
| **`mxfp4_mma_t16`** (fused act) | **47.22** | 1686 | 4.78 | 312 / 340 | **×3.00** |
| `mxfp4_mma_t16` + separate `ffn_act` | 47.45 | 1695 | 4.75 | 310 / 339 | ×2.98 |
| `mxfp4_mma_t16_xs` | 51.12 | 1826 | 4.41 | 288 / 314 | ×2.77 |

### 3.2 Tile-shape / decode sweep and ablations (same routing; probe-only kernels)

| variant | ms | vs base |
|---|---:|---:|
| t16 × n128 × k32, byte-wise decode (DEC 0) | 49.73 | ×2.84 |
| t8 × n128 × k32 (TM 8: the hardware pads M to 16, so it saves nothing) | 54.26 | ×2.61 |
| t16 × n64 × k32 / k64 | 60.49 / 60.09 | ×2.34 / ×2.35 |
| t16 × n32 × k32 | 71.20 | ×1.99 |
| t32 × n64 / t32 × n128 / t64 × n64 | 74.28 / 69.61 / 108.28 | ×1.90 / ×2.03 / ×1.31 |
| half W (`_hh`; exact only for real-range scales) | 49.22 | ×2.87 |
| bf16 x (`_bb`; 8-bit x) | 49.85 | ×2.84 |
| ablation: no tensor op | 38.92 | — |
| ablation: no W decode | 38.78 | — |
| ablation: no X loads | 47.87 | — |

Earlier, the first kernel (16 × 64 × 64, byte decode) ran at 65–68 ms, and 16 × 128 × 32 with byte decode at 50.5 ms. The shapes n64 × k128, n128 × k64 and n256 × k32 do not fit the 32 KB threadgroup limit (45 / 36.9 / 34.8 KB).

Reading:
- The kernel streams at ~310–340 GB/s.
- What remains splits roughly evenly between the W decode ALU and the tensor op: removing either one alone gives ~39 ms.
- Larger TM loses because most tiles are short. Tensor work scales with TM while many experts have only 1–8 calls.

### 3.3 Per-expert cost, uniform tiles (µs per expert-layer; G experts × t tokens per layer)

| t | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base SIMD | 8.69 | 11.27 | 22.12 | 39.66 | 76.70 | 154.53 | 308.42 |
| MMA | 11.69 | 10.69 | 10.93 | 12.10 | 12.47 | 22.62 | 39.95 |
| ratio | ×0.74 | ×1.05 | ×2.02 | ×3.28 | ×6.15 | ×6.83 | ×7.72 |
| MMA TF/s | 1.08 | 2.35 | 4.60 | 8.32 | 16.15 | 17.80 | 20.16 |

An earlier run measured t=1 at ×0.83 and t=2 at ×0.98.

Reading:
- The SIMD grouped kernel is **ALU-bound at ~2.6 TF from t ≥ 4**. Its cost grows linearly with t.
- MMA costs about the same per expert for any t ≤ 16, since the W read and decode dominate.
- Break-even is t ≈ 2. Singleton experts are ~15–25% slower on MMA.

### 3.4 Routing sensitivity (n = 64 unless noted)

"Flat" routing means uniform over a hot set fitted to the union: few singletons, groups of 3–8.

| routing | union/layer | calls/expert | base ms | MMA ms | xs ms |
|---|---:|---:|---:|---|---|
| Zipf, live-like (α 1.324) | 157.2 | 4.1 | 141.5 | 47.2 (×3.00) | 51.1 (×2.77) |
| Zipf, bench-like (α 1.551) | 122.1 | 5.2 | 130.3 | 40.7 (×3.20) | 50.2 (×2.59) |
| flat, 167 hot | 163.9 | 3.9 | 168.5 | 50.8 (×3.32) | 56.0 (×3.01) |
| flat, 129 hot | 128.1 | 5.0 | 139.6 | 39.0 (×3.58) | 46.9 (×2.97) |
| Zipf, n = 128 chunk (α 1.362) | 217.6 | 5.9 | 268.3 | 87.2 (×3.08) | 96.6 (×2.78) |

Flat routing is **not** the worst case: SIMD suffers most on groups of 3–8.

The adversarial case for a fixed union is many singletons plus a few very hot experts. Using §3.3: union 163 = 150 singletons + 13 experts sharing 490 calls gives SIMD ≈ 150 × 8.7 + 13 × ~250 µs ≈ 4.6 ms/layer against MMA ≈ 150 × 11.7 + 13 × ~33 ≈ 2.2 ms/layer. That is still about ×2.1, an estimate from measured per-expert costs.

### 3.5 Threshold sweep: forward size n at fixed routing skew (ms per 28-layer pass, base → MMA)

| n | Zipf α 1.324: union, MMA ratio (xs) | flat, 167 hot: union, MMA ratio (xs) |
|---:|---|---|
| 4 | 27.5, 8.18 → 8.82 **×0.93** (×0.81) | 36.5, 8.31 → 10.92 **×0.76** (×0.68) |
| 8 | 43.8, 29.16 → 13.20 ×2.21 (×2.09) | 65.3, 17.31 → 18.03 **×0.96** (×0.83) |
| 12 | 57.0, 39.37 → 17.13 ×2.30 | — |
| 16 | 67.4, 47.25 → 19.69 **×2.40** (×2.20) | 105.2, 37.64 → 29.81 **×1.26** (×1.10) |
| 24 | 88.6, 65.59 → 26.39 ×2.49 | — |
| 32 | 104.8, 80.42 → 30.98 ×2.60 (×2.36) | 143.9, 109.66 → 40.68 ×2.70 (×2.35) |
| 48 | 134.8, 110.96 → 40.04 ×2.77 | — |
| 64 | 157.2, 150.19 → 49.54 ×3.03 (×2.20) | 163.9, 161.97 → 48.25 ×3.36 (×2.86) |

**N = 16 is the threshold.** It wins under both routing models (×1.26–2.40). N = 8 is break-even under flat routing. Decode (n = 1) and MTP/verify forwards (n ≤ ~7) never take the route at 16.

## 4. Numerics / tolerance

All synthetic. "Exact" means double math on the same MXFP4 weights and the same f32 inputs.

| check | rel-L2 | max\|d\|/max\|ref\| |
|---|---|---|
| probe, layer 0, 640 calls, scales 116–124: base SIMD vs exact | 2.13e-7 | 2.22e-7 |
| probe: MMA fp16 x (fused act) vs exact | 3.09e-4 | 2.49e-4 |
| probe: MMA hi + lo x vs exact | 8.32e-7 | 1.19e-6 |
| probe: MMA fp16 x vs base, all 640 calls | 3.15e-4 | 3.30e-4 |
| test, H4096 × L768, 79 calls, groups {1,3,16,17,40,2}, 17 w2 scale-byte buckets 2…241 + realistic: MMA worst bucket vs exact | 5.07e-4 | < 5e-3 (gate) |
| test: xs worst bucket vs exact | 1.26e-6 | < 2e-5 (gate) |
| test: SIMD worst bucket vs exact (scale ≥ 16) | 2.78e-7 | |
| test: SIMD, scale byte 2 bucket (its f32 intermediates are subnormal and flush; MMA products stay normal) | 1.82e-4 | |
| mini model (synthetic, 96-token prompt + 8 decode, teacher-forced) MMA vs SIMD | logits 2.18e-3, max rel 1.57e-1, argmax 9/9 | envelope 5e-3 / 0.25 |
| mini model, xs vs SIMD | 1.15e-3, max rel 8.33e-2, argmax 9/9 | (selection flips in the random mini model; the dense-mma test sees 1.8e-3) |

Per bucket, MMA / xs vs exact, by scale byte:

| scale byte | MMA (fp16 x) | xs |
|---|---|---|
| realistic | 3.9e-4 | 1.0e-6 |
| 2 | 4.0e-4 | 1.0e-6 |
| 30 | 4.1e-4 | 9.3e-7 |
| 60 | 3.9e-4 | 1.1e-6 |
| 90 | 3.6e-4 | 9.3e-7 |
| 100 | 4.0e-4 | 1.1e-6 |
| 113 | 4.3e-4 | 9.4e-7 |
| 116 | 3.7e-4 | 1.3e-6 |
| 120 | 4.6e-4 | 9.5e-7 |
| 124 | 4.0e-4 | 1.1e-6 |
| 127 | 3.6e-4 | 9.7e-7 |
| 140 | 4.0e-4 | 9.1e-7 |
| 150 | 5.1e-4 | 8.9e-7 |
| 200 | 4.3e-4 | 1.0e-6 |
| 230 | 4.6e-4 | 9.2e-7 |
| 240 | 3.9e-4 | 1.1e-6 |
| 241 | 4.0e-4 | 1.0e-6 |

So the W dequant is exact over the whole tested range, including the s > 240 slow path. The only rounding is fp16 x, which xs removes, plus summation order.

Bitwise properties:
- Each call alone, reversed call order within experts, and repeat are all bitwise equal.
- Fused act == separate `ffn_act`.
- Off-route forwards (tokens 15 / 0, unaligned x, decode-shaped, clamp 0 / 200, the default backend) are bitwise equal to the SIMD kernels.

Expected on real weights, not measured: REPORT-prefill-mma §4 showed that a per-projection 2–3e-4 difference grows to ~1.5–3e-2 logits rel-L2 on this model, a property of the model, and that pure f32 reordering flips near-ties too. Expect the same class here, with greedy identity a near-tie lottery. `--mma-experts-xs` is the f32-input control that separates fp16 rounding from summation order.

## 5. Tests run (all synthetic; final tree)

| suite | result |
|---|---|
| `bash tests/run_metal.sh all` | opt **26/26 (268 checks)**, ASan + UBSan 26/26 (268), incl. the new "experts mma" test (27 checks with the experts filter) |
| `build/test_metal_equiv build/metal "experts"` (new name filter) | 4/4 |
| `bash tests/run_longctx.sh all` (`test_longctx.cpp` wrapper changed) | opt 7/7 (34 checks), san 7/7 quick (33) |
| `bash tests/run_orchestrator.sh opt` (`model.cpp` changed) | 21/21 (324 checks) |
| `make -f tests/serve.mk test-serve-bin` + `build/test_serve build/serve/unit-emma` (unit binary only) | 26 tests, 1291 checks, 0 failed |
| `make -f tests/diag.mk nemo` | compiles (**not executed**) |
| `cd kernels/mxfp4 && make test` (numpy via `uv run --with numpy`; no offline Metal toolchain → runtime compile) | 14/14 |
| `cd gui && swift test --filter EngineArgsTests` (flag-contract tests; reads sources only) | 7/7 |
| Metal runtime shader compile | `mxfp4_mma_kernels.metal` compiles at runtime (Metal 4) in the backend (route taken in the tests) and in the probe with all probe variants |
| `tools/expert_mma_ab.sh --dry-run all prep-base` | prints the full command plan. Refuses (exit 2) with missing weights. `prep-base` was run for real: it builds `build/base_src/build/nemo` from `git archive 09ed57e`. |

Not run:
- `tests/run_diag.sh` and `tests/run_serve.sh` (`test_serve.py`): both execute `build/nemo`, which this round's gates forbid even on synthetic models.
- End-to-end synthetic `--backend cpu` verification of the parent script: same reason.

## 6. Recommended flag / threshold

- **Default stays off** in this branch: `Opts::mma_experts = 0`, `BackendOptions::mma_experts_min = 0`.
- First A/B: **`--mma-experts 16`**, the threshold from §3.5 and the same one `--mma-dense` uses. Also run `--mma-experts 16 --mma-experts-xs on` (×2.6–3.0) as the f32-input control.
- If the parent gates pass (§7) for `on`: flip the default to 16 (`engine_host.hpp` `Opts::mma_experts`), then expose `model.advanced.mma_experts{,_xs}` in `server/config.cpp` together with the GUI (`EngineArgs.advancedConfigKeys`, Config.swift, design §4).
- If only `xs` passes, default to 16 with xs on.
- Otherwise keep it off.

## 7. Parent real-weight A/B (`tools/expert_mma_ab.sh`; every run through `tools/realrun_lock.sh`)

```
make -f tests/diag.mk nemo
tools/expert_mma_ab.sh prep-base                         # build/base_src/build/nemo = git archive 09ed57e (no weights)
tools/expert_mma_ab.sh --dry-run all                     # review the exact commands
tools/expert_mma_ab.sh snap calib numerics greedy kev timing   # ~45 runs of 512-token prompts
tools/expert_mma_ab.sh long quality                      # real-text 32K + PPL/MCQ (eval_quality.sh variants)
# results: build/emma_ab/log.txt (+ per-run .out/.err/.jsonl, kev_*.txt, quality/)
```

Variants (one binary): `off` = `--mma-experts off`, `on` = `--mma-experts 16`, `xs` = `--mma-experts 16 --mma-experts-xs on`.

Settings: worktree-local snapshot `build/emma_snap.bin`, saved by `snap` from code-512 (off) and used read-only afterwards; `--mtp off`.

Prompts:
- en = `tools/mtp_prompt_en.txt`
- code = `tools/spec_prompt_code.txt` (512)
- rep = `tools/spec_prompt_repeat.txt`
- r32k = README + `docs/reports/REPORT-*.md` + `src/core/model.cpp`, cut to `--prompt 32768` (the synth-prefill §5 recipe)

Gates and decision rule:

| mode | what | gate |
|---|---|---|
| `calib` | 09ed57e base dumps logits; new `off` teacher-forces (en/code/rep, 512 + 64, temp 0) | **bitwise**: argmax 64/64, rel-L2 max 0 on all three. Otherwise stop: the default path changed. |
| init event | `mma_experts_active` | must be 16 in every `on`/`xs` run (0 = kernels unavailable → the A/B is void) |
| `numerics` | off dumps; on/xs `--logits-ref` → `[stats] logits vs ref` | per prompt: argmax ≥ 62/64 and every disagreement at a near-tie (min flip margin < 0.05). `on`'s rel-L2 mean and TV mean ≤ 1.5× `xs`'s (xs = the model's summation-order floor). Reference: dense prefill-mma default measured en 1.53e-2 / code 2.83e-2 / rep 6.96e-2. |
| `greedy` | free-running 128 tokens, token-stream hash + `tools/logits_cmp.py` | hashes equal on en/rep expected. Any divergence must start at a near-tie (reference top-2 margin < 0.05). |
| `kev` | `--kernel-events on`, code-512 and en, `tools/kev_sum.py` | prefill `experts` op GPU ms: on ≤ 0.5 × off (synthetic predicts 0.30–0.42×). Other ops within ±5%. |
| `timing` | interleaved off/on/xs × 3, code-512 and en, `--tokens 8` | prefill_ms median: on ≥ 10% faster than off on both. Decode p50 within ±2% (n = 1 never routes). |
| `long` | r32k: off dumps 32 tokens, on teacher-forces; prefill_ms × 2 interleaved; kernel events on the first 4096 tokens | argmax ≥ 31/32 (near-ties only); prefill_ms on < off; `experts` op ≤ 0.5× |
| `quality` | `tools/eval_quality.sh --mcq --variant on=… --variant xs=…` (PPL corpus_en ctx 2048 + 12-item MCQ) | mean-NLL relative delta ≤ +0.2% for `on`; MCQ accuracy equal (±1 item only at a documented near-tie) |

## 8. Risks

- **Numerics.** Not bitwise: fp16 x has an 11-bit significand, plus summation order. Expect near-tie greedy flips, as with `--mma-dense`. `--mma-experts-xs` brings f32-class inputs for ~8% of the gain.
  - fp16 range: the latent expert input max |x| is 74 on real weights (REPORT-prefill-mma §4, `--dense-check` latent). The w2 input is ≤ clamp², and the host guard requires 0 < clamp ≤ 128.
  - A latent |x| > 65504 would overflow. That has never been observed, and there is no per-element guard.
- **Shader compile / OS.** The kernel needs the Metal 4 language and MetalPerformancePrimitives (macOS 26+, `MTLGPUFamilyMetal4`). Any compile or pipeline failure leaves the route off (`load_metal4`), visible as `mma_experts_active: 0`.
  - The speed claims are M5 Max only. On GPUs without tensor units, MPP may lower `matmul2d` to slower code. Benchmark before enabling elsewhere.
- **Fallbacks are partial per op, by design.** The route is all-or-nothing per `experts()` op. If any x row is unaligned or spans live in different buffers, the whole op takes the SIMD path, which is still correct. The arena/workspace layout makes these always aligned today; the test covers the unaligned case.
- **Model-level effects the probe lacks.**
  - Arena demand misses and IO: code-512 has ~1100 misses on the restored snapshot.
  - The GPU idle-gap clock effect seen in prefill-mma §2.
  - Deferred expert waves: more, smaller `experts()` ops.
  - Any of these can shrink the end-to-end win. `kev` vs `timing` separates them.
- **Memory.** No new persistent buffers. Scratch and tables are the same as the grouped path's. ~19 KB threadgroup memory.

## 9. Open questions

- What the real routing skew is (§3.4 spans ×2.98–3.58 at n = 64). The parent's `kev` answers it.
- Whether `--chunk 128` now pays off end to end: the probe gives ×3.08 at n = 128, with fewer router syncs and a smaller sub-16 tail fraction.
- Further kernel headroom, not implemented:
  - **Multi-subtile per threadgroup**: decode W once for up to 64 calls of one expert. Estimated ~−3 ms/chunk (~6%) on hot-expert routing.
  - **Singleton experts on SIMD**: estimated ~−4 ms/chunk, but it **breaks chunk invariance**, because a call's kernel would depend on its expert's call count in this op. Not recommended.
  - Overlapping the W decode with the tensor op further, since the ablations show the two are about equal.
- MTP head experts: verify forwards stay below 16, so they never route. A long MTP-append prefill might.

## 10. Refuted premises

- *"With 64-token chunks an expert sees ~3 tokens, so MMA does not apply"* (REPORT-prefill-mma §6). Refuted. Per-expert MMA cost is flat for t ≤ 16 and breaks even with SIMD at t ≈ 2. At the real unions (127–163/layer, 4–5 calls/expert) the op is ×3.0–3.6 faster synthetically. Even 16-token forwards gain ×1.26–2.40.
- *"Higher occupancy" as the lever.* The SIMD grouped kernel at t ≥ 4 is ALU-bound at a flat ~2.6 TF (§3.3), not occupancy-bound. Moving the multiply to the tensor units is the lever, at 16–20 TF on large tiles.
- *"Dequant MXFP4→fp16/bf16 changes the logits."* The bf16 dequant is exact for every scale byte 2…252 (§4 buckets: xs at 1e-6 vs exact for 2…241). The only rounding is the fp16 x, and xs removes it.
- *Smaller M tiles for few-token experts.* TM 8 is slower (54 vs 47 ms): the hardware pads M to 16.

## 11. Pre-existing finding (not changed): Metal `tanh` NaN in `ffn_act`

On this GPU, Metal `tanh(x)` returns **NaN for x ≳ 44**, in both `MTLMathModeSafe` and fast mode: exp overflows. `max(NaN, 0) = 0`. So `ffn_act` (`kernels/backend/backend_kernels.metal:311`) outputs **0 instead of clamp²** whenever a pre-activation exceeds ~44·clamp (≈ 710 at clamp 16). The CPU backend's `std::tanh` saturates correctly.

Found with a synthetic probe and the edge-scale test. Both GPU expert paths share the behaviour, since the fused act reuses the expression bitwise, and it only triggers far beyond normal activations.

Suggested follow-up for the parent: `tanh(clamp(x/c, -15, 15))`. tanh(15) rounds to 1.0f, so this is bitwise identical for every input that does not hit the NaN, and it fixes the overflow. It touches the default path, so it was left for a separate change.
