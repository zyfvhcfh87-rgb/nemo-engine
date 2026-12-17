# nemo-engine design notes — memory budget, streaming policy, integration order

Status: working document. Numbers derived from the released `params.json`, the
converted manifest (`weights/manifest.json`), and measured kernel timings.
Hard constraint from the user: this Mac (64 GB) must never load full weights for
testing; live smoke tests only after memory is freed.

## 1. Memory budget (64 GB unified)

| Bucket | Size | Notes |
|---|---|---|
| OS + Hermes + desktop | ~5 GB | measured idle pressure on this box |
| `dense.bin` resident | 13.66 GB | attention, GDP, norms, router, shared experts, embeddings, vision |
| KV cache (DSA layers only) | see ladder | **8 DSA layers** (5,12,21,30,39,48,57,64) × 512 B/token fp8 = 4,096 B/token; the 32 GDP layers carry O(1) state (~30 MB/sequence); declared `n_layers: 72` counts sublayers — the manifest materializes 44 layer ids (32 GDP + 8 DSA + 4 other), 28 ids hold zero tensors |
| Indexer K cache (DSA) | ~+26% of KV | indexer lives on the same 8 DSA layers (`full` slots of `dsa.sharing`); 4 key heads × 128 fp8 + fp32 scale per head is the DeepSeek-V3.2 reading, pending fork confirmation |
| Expert arena | configurable | default target ~20 GB; expert span = 3.34 MB (w1+w1s+w2+w2s) |
| Headroom | ~5 GB | fragmentation + Metal command buffers |

Context ladder (KV fp8, DSA layers only):

| Context | KV | dense + KV + OS | Arena left |
|---|---|---|---|
| 32K | 0.13 GB | ~19 GB | ~40 GB |
| 128K | 0.54 GB | ~19 GB | ~40 GB |
| 512K | 2.15 GB | ~21 GB | ~38 GB |
| 1M | 4.30 GB | ~23 GB | ~35 GB |

So full 1M context fits 64 GB with room to spare once the indexer cache (+~26% of KV)
is counted; the arena can grow past the default 20 GB at long contexts.

## 2. Streaming / decode cost model

Per token, per MoE layer: top-10 of 512 experts = 10 × 3.34 MB = 33.4 MB touched
if every expert misses the arena. 28 MoE layers → ~935 MB/token worst case.
NVMe read path ~14 GB/s → ~67 ms/token → ~15 tok/s ceiling with a 0% arena hit rate.
Every arena hit removes 3.34 MB from that path; at 70% hits the read path drops to
~280 MB/token (~20 ms → ~50 tok/s). The hit rate is the whole game; prefetch (router
of layer N predicts layer N+1's experts) plus an LRU arena sized ~20 GB is the
mitigation, MacSeek-style.
MTP depth-3 self-speculation amortizes the weight reads across up to 4 tokens/step.

Measured cache-warm matvec: ~5 µs per expert (300–365 GB/s) — compute is never the
bottleneck; reads are.

GDP linear-attention layers (measured, M5 Max): 1.3–1.7 µs/token/layer prefill,
4–28 µs/token/layer decode. 32 GDP layers → ~50 µs/token of GDP compute in prefill,
i.e. a 1M-token prompt spends ~50 s there alone before DSA layers and MoE — long
prompts need a chunked/parallel prefill kernel for the recurrence (state-advancing
over chunks is proven bit-exact by the GDP tests, so chunking is safe).

## 3. Integration order

1. router + arena (child: `router-arena`) — selection math + cache/prefetch
2. KV cache manager (this doc's ladder; fp8 K/V, per-layer alloc, DSA indexer buffers)
3. sampling + decode loop (temp 1.0, top_p 1.0, min_p 0.005; MTP speculative verify)
4. DSA sparse-attention layer (indexer fp8 → top-2048 → sparse MQA) — next delegation round
5. GDP linear attention merge (child: `gdp-attn`) into the hybrid layer schedule
6. chat template + vision encoder last

## 4. Open questions to pin before a live run

- MXFP4 nibble order (interleaved vs split-half) — needs one real expert vs the CUDA
  reference or merged llama.cpp (#35028). Forbidden on this box until memory frees.
- Offline `xcrun metal` compile: Metal Toolchain not installed (`xcodebuild
  -downloadComponent MetalToolchain`, large download, user's call).
- ~~GDP recurrence variant + householder role~~ RESOLVED by `REPORT-crosscheck.md`
  against fork SHA 16916ca8: our checkpoint matches the fork's ML5 native schema;
  G1 (k/v/beta channel order) DIFFERED — reference is head-major (h n d) — patched +
  tested (36/36); G2 decay-before-steps, G3 per-head norm (64 ch), G4 norm-before-gate,
  and router R1-R4 (bias in score space for selection only, unbiased renormalized
  mixing weights, shared expert ungated weight 1, routed_scale equivalent placement)
  all AGREE with file:line citations.
- Mistral-common tokenizer config parity (child verified against tiktoken directly).
- Indexer cache layout: 8 shared instances (the `full` slots of `dsa.sharing`) — confirm
  against the fork whether groups share one K cache or each group layer stores its own;
  kvsam's `cache_budget()` currently assumes per-layer (conservative, +26%); per-group
  is ~+6.5%. DSA kernel child may assume either — reconcile at integration.
- The 4 materialized layer ids with tensors but neither conv1d nor wk (44 ids = 32 GDP +
  8 DSA + 4 other): identify their role (dense FFN? connection blocks?) before wiring
  the layer schedule in the orchestrator.