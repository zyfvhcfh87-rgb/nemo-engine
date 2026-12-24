# Engineering reports

One report per engine branch: what was built, how it was verified, the measured numbers and what was left open.
Code comments cite these by file name (`REPORT-arena.md`, `REPORT-mqa.md` §3, …).

The round-by-round speed story is in [`../decode-speed-round*.md`](..); the design documents are one level up in
[`docs/`](..).

## Kernels and weight formats

| Report | Subject |
|---|---|
| [REPORT.md](REPORT.md) | MXFP4 dequant matvec (block 32, ue8m0 scales) |
| [REPORT-expkern.md](REPORT-expkern.md) | Experts kernel round: wide MXFP4 matvec bandwidth |
| [REPORT-expgap.md](REPORT-expgap.md) | Experts engine-vs-probe gap |
| [REPORT-dense-quant.md](REPORT-dense-quant.md) | int8 dense weights (speed lever A) |
| [REPORT-densewide.md](REPORT-densewide.md) | Dense int8 / fp8 wide-kernel decode bandwidth |
| [REPORT-wnorm.md](REPORT-wnorm.md) | `wide_read_norm` one-pass cache and fp-contract scope |
| [REPORT-lmhead.md](REPORT-lmhead.md) | lm-head readout (lever 3) |

## Attention and long context

| Report | Subject |
|---|---|
| [REPORT-dsa.md](REPORT-dsa.md) | DSA sparse-attention layer |
| [REPORT-gdp.md](REPORT-gdp.md) | GDP linear-attention layer |
| [REPORT-crosscheck.md](REPORT-crosscheck.md) | GDP and router open questions checked against the public reference |
| [REPORT-mqa.md](REPORT-mqa.md) | Split-K sparse MQA, the long-context decode lever |
| [REPORT-perf-dsa-indexer.md](REPORT-perf-dsa-indexer.md) | DSA indexer at long context: private scores scratch, simdgroup-matrix scores, multi-threadgroup top-k (all bitwise) |
| [REPORT-longctx.md](REPORT-longctx.md) | Long-context validation and benchmarks (issue #2) |

## MoE routing, expert streaming and startup

| Report | Subject |
|---|---|
| [REPORT-router.md](REPORT-router.md) | MoE router (top-10) and the expert arena / prefetch |
| [REPORT-arena.md](REPORT-arena.md) | Arena size and prefetch / eviction tuning (lever 4) |
| [REPORT-warm-start.md](REPORT-warm-start.md) | Warm-start arena snapshot |
| [REPORT-partial-restore-sweep.md](REPORT-partial-restore-sweep.md) | Nano launch time, expert traffic and background refill at different restore percentages |
| [REPORT-perf-arena-slru.md](REPORT-perf-arena-slru.md) | Arena replacement policy (`--arena-policy slru`), access trace + offline policy simulator |
| [REPORT-startup.md](REPORT-startup.md) | Load wall: instrumentation, parallel FP8 quant, scan trimming |
| [REPORT-perf-prefetch-mtp.md](REPORT-perf-prefetch-mtp.md) | Selective prefill prefetch (votes / top-B), first-MoE cross-chunk prefetch, cache-only `mtp_append` |

## Decode loop and speculative decoding

| Report | Subject |
|---|---|
| [REPORT-kvsam.md](REPORT-kvsam.md) | KV cache manager, sampler, MTP speculative-verify loop |
| [REPORT-orchestrator.md](REPORT-orchestrator.md) | Decode orchestrator |
| [REPORT-mtp.md](REPORT-mtp.md) | MTP draft chaining on real weights (lever 1) |
| [REPORT-mtp-skip.md](REPORT-mtp-skip.md) | Skipping the MTP head during prefill (lever 2) |
| [REPORT-spec-verify.md](REPORT-spec-verify.md) | Candidate-ID verification and opt-in Metal thresholds on Nano, with sampled output drift and reload measurements |
| [REPORT-spec-decode.md](REPORT-spec-decode.md) | Speculative decoding that wins (speed lever B) |
| [REPORT-adaptive-spec.md](REPORT-adaptive-spec.md) | Adaptive speculative decoding (`--spec auto`) |
| [REPORT-spec-chat.md](REPORT-spec-chat.md) | `--spec auto` under sampled chat, MTP depth-2 thresholds |
| [REPORT-spec-polish.md](REPORT-spec-polish.md) | `--spec auto` polish: verify IO, adaptive MTP depth 2 |
| [REPORT-perf-verify-gate.md](REPORT-perf-verify-gate.md) | `--spec auto` gate cost calibration, verify-row pool, small-n verify kernels, prefetch-width A/B tool |

## Metal backend and prefill

| Report | Subject |
|---|---|
| [REPORT-metal-wiring.md](REPORT-metal-wiring.md) | Wiring the kernels into the Metal backend |
| [REPORT-batching.md](REPORT-batching.md) | Metal command-buffer batching for decode |
| [REPORT-prefill-batch.md](REPORT-prefill-batch.md) | Prefill expert-union batching (lever 5) |
| [REPORT-prefill-mma.md](REPORT-prefill-mma.md) | Prefill dense projections on the GPU tensor units |
| [REPORT-perf-expert-mma.md](REPORT-perf-expert-mma.md) | Prefill routed MXFP4 experts on the GPU tensor units (`--mma-experts`, default off) |

## Tokenizer, vision, evaluation and diagnostics

| Report | Subject |
|---|---|
| [REPORT-tokenizer.md](REPORT-tokenizer.md) | n4-v6 tokenizer port |
| [REPORT-vision.md](REPORT-vision.md) | Vision encoder (issue #5) |
| [REPORT-eval.md](REPORT-eval.md) | Quality evaluation harness, `nemo eval` (issue #1) |
| [REPORT-diag.md](REPORT-diag.md) | CLI entry point, JSONL log schema, live diagnostics harness |

## Server and app

| Report | Subject |
|---|---|
| [REPORT-serve.md](REPORT-serve.md) | `nemo serve` P0 + P1: engine host, OpenAI-compatible API, admin API |
| [REPORT-p2.md](REPORT-p2.md) | `nemo serve` P2: Anthropic Messages API and tool calling on both APIs |
| [REPORT-p4.md](REPORT-p4.md) | `nemo serve` P4: auto-idle, `server.lock`, dev lock, advanced config, 2 KV slots, fuzz |
| [REPORT-perf-cancel-metrics.md](REPORT-perf-cancel-metrics.md) | `nemo serve`: cancelled-prefill metrics, partial prefix kept under spec auto, cancel reason telemetry |
| [REPORT-perf-prefix-persist.md](REPORT-perf-prefix-persist.md) | Prefix cache (KV + GDP + MTP + ids) persisted across idle unload / reload (opt-in) |
| [REPORT-perf-prefix-ckpt.md](REPORT-perf-prefix-ckpt.md) | Common-prefix rollback to message-boundary GDP checkpoints (`--prefix-checkpoints`, path `k`) |
| [REPORT-perf2-ckpt-auto.md](REPORT-perf2-ckpt-auto.md) | Prefix checkpoints (path `k`) under `--spec auto`: checkpoints saved after each forward's MTP rows, resumed speculative session |
| [REPORT-gui.md](REPORT-gui.md) | `NemoEngine.app` P3: SwiftUI menu-bar app and window |
| [REPORT-p4-gui.md](REPORT-p4-gui.md) | `NemoEngine.app` P4: orphan adoption, memory-pressure unload, idle countdown, slots |
| [REPORT-p5.md](REPORT-p5.md) | `NemoEngine.app` P5: update check and source-checkout Update & Restart (issue #11) |
