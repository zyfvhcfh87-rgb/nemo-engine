# ANE / AMX / SME offload for a Metal decode engine — reality check
Subject: M5 Max (40-core GPU, 614 GB/s LPDDR5X spec, 16-core ANE), macOS 27.2.1, 35.9 ms/step decode.
Date: 2026-12-18. Research only; no engine code touched.

## Bottom line
- **ANE**: not useful for decode offload. It is fp16-only, streams ~57 GB/s effective (vs our GPU ~245 GB/s / 204 GB/s on readout), has an 0.11 ms dispatch floor, needs Core ML re-export + compile (no mmap of our weights), and decode has no independent parallel work to hide it behind. The two candidate ops (lm_head, router) are serial dependencies and would be 3–9x slower on ANE.
- **AMX**: not an API on Apple Silicon. The matrix unit is reached as Arm SME (FEAT_SME/FEAT_SME2 both = 1 on this machine); Accelerate cblas already runs on it. Nothing to enable.
- **SME**: real and usable from C++ (Apple clang 21 ships `<arm_sme.h>`, verified compile+run with `-mcpu=apple-m5`), but decode is bandwidth-bound and shared-DRAM, so it adds nothing. Only evidence-backed win is **prefill CPU+GPU row-split** (1.15–1.38x prefill, 1.18–1.25x TTFT, decode neutral).
- Narrow thing worth trying: prefill-only SME/Accelerate row-split (or CPU as extra prefill matmul worker), expected 6.34 s → ~5.0–5.5 s for 512-token prefill, decode unchanged. Effort: 1–2 days. Not a decode lever.

## ANE — access and constraints (evidence)
- Public path: Core ML `MLModel` (`MLProgram` / `.mlpackage` → `coremlc`/`MLModel.compileModel(at:)`). `config.computeUnits = .cpuAndNeuralEngine` excludes GPU; `.all` may use GPU. There is no ANE-only setting and the placement planner is a hint, not a guarantee: it silently falls back to CPU/GPU on unsupported ops; check per-op placement with `MLComputePlan` (macOS 14.4+). `MLComputeUnitsCPUAndNeuralEngine` is the setting to keep ANE+CPU and keep our Metal work uncontended.
- `BNNSGraph` (macOS 15+) compiles an `.mlmodelc` to a CPU graph ("build CPU based neural networks from the mlmodelc" — Apple docs). Not an ANE path; no ANE target option in the SDK header. Ignore for this purpose.
- Private direct route (Espresso / `AppleH11ANEInterface`, ANEForge/libane, tinygrad) is real and measured but undocumented, OS-version-fragile, not shippable — do not recommend.
- Datapath: fp16 end to end, fp32-class wide accumulator, fp16 in/out. fp32/bf16 type annotations accepted by frontend but not implemented by backend. int8 doubles lanes; weight compression int4 LUT (2.37x faster than fp16 on unentitled path) or 1:2 structured sparsity; W8A8 supported A17 Pro/M4+. **No fp8, no bf16.** Our int8 lm-head (custom per-row scales/layout) and bf16 router would need re-export to Core ML quant format; fp16 conversion changes numerics (router top-k flips are likely).
- Weights: Core ML compiles/lays out weights into its own program (content-addressed disk cache; first run pays full compile then a second load-to-hardware cost). Our mmap'd `dense.bin`/`experts.bin` cannot be fed in place. Per-mlpackage ANE compile budget: roughly **1–2 GB on macOS** (~1.4 GB on iPhone 17 Pro; larger models must be chunked or silently fall to GPU). Compile tmp space is brutal: a 1.7B fp16 model preallocates 33–42 GB temp and fails on many machines; 0.6B used 17 GB peak. A 0.83 GB lm-head package would fit but cost minutes of one-time compile and ~0.8–1.6 GB extra wired memory (our arena is already capped at 24 GB on 64 GB).
- Throughput (measured, arXiv 2606.22283 + ANEtransformers): M5 16-core ANE weight streaming **~57 GB/s effective** ("streams same bandwidth-bound model at 57 GB/s"); ~85 GB/s DRAM ceiling at controller; M5 fp16 peak ~9.5–19 TFLOP/s; **dispatch floor 0.11 ms** per program (0.23 ms M1). GPU reaches ~230 GB/s on the same stream.
- Core AI (macOS 27, `.aimodel`, ANELargeModelCompilerService) is Apple's successor path: anemll-forge reports a 3 GB entry fully on ANE at **158 GB/s**, 0.22 ms/call overhead vs Core ML 0.13 ms; 4 GB fails to load. Still fp16-class; still CoreML-style package compile (~60 s/chunk first load, cached 1–3 s). Worth monitoring, not a decode savior.
- Concurrency: ANE is a separate command stream (its own daemon/driver), so a Core ML prediction can overlap Metal command buffers; zero-copy handoff via IOSurface-backed `outputBackings` is 0.07 ms vs 1.82 ms via `MLMultiArray` copies (mlx-het-turbo, M3 Max/M4/M5, public APIs). ANE is **single-in-flight per die**; DRAM is shared with CPU/GPU. FusionML (arXiv 2607.22785) measures that **decode cannot benefit: shared-bandwidth co-execution does not add**, and CPU+GPU co-execution only wins for prefill (1.15–1.38x); ANE dispatch overhead excludes it at layer granularity; a 3rd CPU/AMX path hit the SoC power envelope for 1.01x on top of GPU+ANE.

## Would the specific offloads pay?
- **lm_head (830 MB int8; GPU 4.06 ms = 204 GB/s effective)**: ANE alone = 14.6 ms @57 GB/s (9.8 ms @85, 5.3 ms even at Core AI's 158 GB/s). It is also a **hard serial dependency**: token t+1 cannot start until logits are sampled, so it cannot be overlapped with the next token's layers. Offload would add ~+1 to +10.5 ms/step (35.9 → 37–46 ms). Verdict: **negative**, skip.
- **Router gates (512x3072 bf16 = 3.15 MB x28 = 88 MB/token; GPU ~12.8 µs/layer, ~0.36 ms/token)**: 28 ANE dispatches × 0.11 ms floor = ≥3.1 ms, or one batched 28-layer program = 1.55 ms @57 GB/s + host round-trip; also fp16-only breaks bf16 routing. Router is on the critical path (experts depend on top-k), and our engine already issues it early to overlap. Verdict: **not worth it** (5–10x slower).
- Whole-layer GPU/ANE split (mlx-het-turbo): works for **prefill** (1.77–4.01x on an FFN chunk) because compute-bound; decode layers are sequential (t+1 depends on t) and bandwidth-bound, so there is nothing to split concurrently. A small ANE draft model for spec decode is the only theoretically non-serial decode use, but MTP was already disabled for poor acceptance; not a first move.

## AMX
- Intel Macs: Accelerate BLAS dispatched to AMX. On M-series Apple never exposed the AMX ISA; there is no AMX intrinsic/API for third-party code.
- M4/M5: the same matrix hardware is exposed as **Arm SME/SME2**. `sysctl hw.optional.arm.FEAT_SME` = 1 and `FEAT_SME2` = 1 here (512-bit streaming vectors, no non-streaming SVE). Apple's Accelerate BLAS runs SGEMM on the SME unit: ~1.6–1.7 TFLOPS single-thread FP32 on M4/M5 vs ~120–144 GFLOPS NEON (~12x), ~2.3 TFLOPS peak, int8 ~3.6 TOPS; Eigen's SME kernels match/beat Accelerate. So "AMX offload" is just "SME via Accelerate or intrinsics" — nothing hidden to unlock.

## SME
- Toolchain: Apple clang 21.0.0 has `arm_sme.h` in the **toolchain** include dir (`/Applications/Xcode.app/.../lib/clang/21.0.0/include/arm_sme.h`), not SDK `usr/include`. Verified: `__arm_new("za") void k(float*) __arm_streaming { svmopa_za32_f32_m(...); }` compiles and runs with `-mcpu=apple-m5` (C++ requires the attribute after the parameter list; prefix placement errors).
- Decode: a 512x3072 matvec is 3.15 MB; single P-core GEMV from DRAM ~80 µs (at ~40 GB/s), ×28 = ~2.2 ms on the critical path vs 0.36 ms on GPU, plus bf16→fp32 conversion. SME doesn't create bandwidth. Verdict: **no decode win**; CPU BLAS/SME only helps where compute-bound.
- Where it is worth a try: **prefill**. FusionML's CPU+GPU row-split of prefill matmuls (CPU side via Accelerate) gave 1.15–1.38x on decoder-block prefill and 1.18–1.25x TTFT on Qwen2.5-7B, token-identical, decode unchanged; contention-aware ρ≈0.25–0.40, with eager materialization boundaries (lazy graphs serialize the two streams). Our GPU prefill is 6.34 s / 512 tok (80.7 tok/s); a 1.2x prefill win saves ~1 s. Effort: moderate-high — our CPU backend is a scalar reference, so this needs an Accelerate cblas_sgemm path for a row slice of prefill GEMMs + per-layer sync, and it must be gated (default-off) since it can slow decode if left on.
- Skip SME intrinsics hand-kernel work for now: Accelerate already uses the unit; hand kernels only beat it for special shapes and are a multi-day rabbit hole.

## Verdict table
| Unit | Available to our C++ engine? | Decode payoff | Prefill payoff | Effort | Call |
|---|---|---|---|---|---|
| ANE (Core ML/Core AI) | yes, Core ML public API | negative (serial, 57 GB/s, dispatch floor) | possible layer-split (unproven on our engine) | high (conversion, compile, bridge, memory) | do not pursue for decode |
| AMX | no API on M-series; exposed only as SME | — | — | — | ignore |
| SME (Accelerate/SME2) | yes (Accelerate BLAS, clang intrinsics) | none (bandwidth-bound) | ~1.15–1.38x via CPU+GPU row-split | medium | only prefill experiment worth trying |

## What to monitor
- Core AI / ANELargeModelCompilerService in macOS 27.x: chunk cap, compile temp disk, and that 158 GB/s streaming number on M5 Max (it would still be serial for lm_head at 5.3 ms > 4.06 ms, so it doesn't flip the verdict alone).
- mlx-het-turbo / FusionML follow-ups reporting **decode** GPU+ANE overlap, not just prefill; any Apple API for direct MTLBuffer↔MLTensor sync without IOSurface (FB25914800).
- Whether our GPU effective bandwidth rises toward 614 GB/s; if it nears saturation, co-execution headroom only shrinks, reinforcing "no ANE in decode".

## Sources
- arXiv 2606.22283, "Apple Neural Engine: Architecture, Programming, and Performance" (fp16 datapath, 57 GB/s M5 streaming, 0.11 ms dispatch floor, Core ML planner, single-in-flight, private route).
- arXiv 2607.22785, "FusionML: Prefill, Not Decode" (decode co-execution adds nothing; prefill 1.15–1.38x; ANE dispatch excludes layer granularity; CPU+GPU lazy-graph serialization).
- Apple Developer Forums thread 862888 (mlx-het-turbo: GPU+ANE zero-copy 0.07 ms, prefill 1.77–4.01x, 3-way with CPU AMX only 1.01x, serialized model loads).
- anemll-forge COREAI_PORT_NOTES.md (Core AI 3 GB/158 GB/s, 4 GB fail, 0.22 vs 0.13 ms/call, compile ~60 s/chunk then cache); CoreML-LLM QWEN35_LESSONS (~1.4 GB iPhone cap, chunking); Apple forum threads (1.7B → 33–42 GB temp, silent CPU fallback).
- "Hello SME!" (arXiv 2409.18779), Eigen M4 BLAS benchmark (Dec 2026), hpc-math-core SME2 notes, ulmBLAS M5 notes (Accelerate ~1.6–1.7 TFLOPS FP32, SME on matrix unit).
- Apple M5 Max tech specs (16-core ANE, 614 GB/s for 40-core GPU); local `sysctl` FEAT_SME/SME2 and clang 21 `<arm_sme.h>` compile test.
