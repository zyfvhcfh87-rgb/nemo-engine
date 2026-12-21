# REPORT: block prefill (`--prefill-block`)

2026-12-21. Default **1024** in the CLI, server and GUI. On real weights an 8K-token prompt went from 261 to
479 tok/s with the same tokens, and to 750-840 with `--mma-experts 16`, also a default now (§6). The figures in §2 are the projections made before that run; they were too low.

## 1. Why prefill was slow

Prefill ran the whole model over 64 tokens, then the next 64. Every chunk walks all 28 MoE layers and
touches most of what the previous chunk touched, but the arena (24 GiB = 7,710 of 14,336 experts) is
smaller than one such walk plus what comes next: under LRU each layer's experts are evicted shortly
before that layer comes round again. Earlier real runs fit `ms/token = 2.7 + 0.0455 x MB read per token`,
so roughly half of the ~5 ms per token is waiting for the SSD.

## 2. What changed

A long prompt is cut into blocks of up to N tokens. A block runs **layer by layer**: all its tokens go
through layer 1, then all through layer 2, and so on. Each MoE layer reads each expert it needs once per block.

While a block runs, eviction follows the scan instead of recency (`ExpertArena::scan_layer`): the layers
that just finished are needed last, so they go first; the next layer goes last; inside a layer the
least-used expert goes first.

Simulated expert reads, MB per token (offline replay, one calibration text, 7,710 slots, demand reads only):

| Tokens per pass | LRU | scan order |
|---|---|---|
| 64 (today) | 49.3 | 38.5 |
| 256 | 88.4 | 32.0 |
| 512 | 66.2 | 26.5 |
| 1024 | 38.6 | 18.3 |
| 2048 | 21.0 | 12.0 |
| 4096 | 11.1 | 8.1 |

With the fit above, 2048 projects to ~300 tok/s (from ~200) on today's kernels. With no reads at all the
fit tops out at ~350-370 tok/s: past that the GPU is the limit, not the SSD.

**Pair it with `--mma-experts 16`.** Once the reads shrink, the expert math is the next limit. Measured with
`tools/expert_mma_probe` (real expert size, synthetic weights, one layer op):

| Calls per op | default route | tensor-unit route |
|---|---|---|
| 640 (one 64-token chunk) | 3.24 ms | 0.77 ms (4.2 x) |
| 2,040 (about the block limit) | 9.72 ms | 1.39 ms (7.0 x) |

At 280 expert calls per token (28 layers x 10) that is about 1.3 ms per token against 0.2-0.3 ms. The projection for
2048-token blocks with both on is ~500 tok/s. Outputs are not bit-identical to the default route's, which is why
`--mma-experts` was off by default then; now 16 (§6).

## 3. Same outputs

Mixers, dense ops, router and up projections still run in 64-token pieces, in order, on the same
kernels. Each layer only reads its own state and its input rows, so each piece sees what it saw before.
Expert outputs do not depend on how calls are batched, and each piece sums them in the same order.

- CPU and Metal: logits, KV and GDP state, and the decode steps that follow are **bitwise** equal to chunked
  prefill. Tested with blocks of 32-2048, arenas from 6 slots (smaller than one layer's needs) to all resident,
  sync and async reads. On Metal also int8 + tensor-unit dense and `--mma-experts`.
- CPU only: shared DSA indexers, prefix checkpoints and restores, embedding overrides (images), MTP and
  `--spec auto` sessions, and a stop inside a prompt followed by a resume.
- Exception: with `--mma-experts N`, if the prompt's last piece has fewer than N tokens, that piece's experts
  take the tensor-unit route inside a block and the plain one in a chunk. Tiny rounding differences are
  then possible.

## 4. Rules

- `--prefill-block N` / `model.advanced.prefill_block`, 0..8192, 0 = off. Below 2 x `--chunk` it does nothing.
- Prompts, or the parts between prefix checkpoint saves, under 256 tokens stay on chunks
  (`EngineConfig::prefill_block_min`). A rest of under 256 tokens joins the last block.
- In a block, misses are requested up front (up to half the arena in flight), then computed in batches
  of 64 experts and at most 2,048 calls per GPU op, resident experts first. The host waits for the GPU after each MoE layer.

## 5. Costs

- **Progress and cancel wait for the block.** At 1024 tokens that is about 2 s.
- Memory: the staging bound grows from 0.353 to 0.601 GiB at 2048 (0.461 at 512, 0.788 at 4096), chunk 64,
  256K+ context. The GUI estimator mirrors it, and `test_metal_equiv` checks the measured use against it.
- Decode right after a prefill starts from a different arena content than before. The A/B measures it.
- The first MoE layer of each block has no lookahead prefetch, as before with chunks.

## 6. Real-weight results (2026-12-21, M5 Max 64 GB)

`tools/prefill_block_ab.sh --variants b1024,b2048,b2048mma`: 8,192 tokens of real text, 24 GiB arena, cold
arena each run, 2 interleaved repeats, 64 generated tokens, no swapping.

| Variant | Prefill tok/s | x reference | Expert reads | Decode, first 64 tokens | Verdict |
|---|---|---|---|---|---|
| 64-token chunks | 260.8 / 261.9 | 1 | 424.7 GB | 63.0 / 63.4 | reference |
| block 1024 | 479.0 / 479.4 | 1.84 | 137.8 GB | 62.7 / 62.4 (1.00 / 0.98) | **KEEP** |
| block 2048 | 528.6 / 530.1 | 2.03 | 91.4 GB | 58.7 / 58.3 (0.93 / 0.92) | drop |
| chunks + `--mma-experts 16` | 344.0 / 343.3 | 1.32 | 424.2 GB | 63.2 / 63.5 | reference |
| block 2048 + `--mma-experts 16` | 901.9 / 889.6 | 2.6 | 91.6 GB | 57.0 / 57.0 (0.90) | drop |

Follow-up runs with 600 generated tokens (one each): 2048 885 tok/s and **1024 841 tok/s**, both with
`--mma-experts 16`; 1024's decode over all 600 tokens was 61.3 tok/s against 62.1 for its reference.

- Tokens were identical with and without blocks in every run, also over the 599 decoded tokens of the long runs
  (2048 against chunks; 1024 and 2048 against chunks with `--mma-experts`).
- The decode loss is a warm-up: the block's eviction drops experts decode wants, and they come back within
  about 50 tokens. It costs about 0.1 s once at 2048 and 0.02 s or less at 1024.

**Decision:** default `prefill_block = 1024` (CLI, server, GUI; the library's `EngineConfig` stays 0). It passes the
rule set before the run; 2048 fails its decode part. 1024 also halves the cancel wait (~2 s).

**`--mma-experts 16` is on by default too**, by the user's choice (off: `--mma-experts off` / `mma_experts` 0). `tools/expert_mma_ab.sh snap numerics greedy quality`:
argmax 64/64 on all three prompts, greedy 128/128 identical on all three, mean NLL -0.9 % (that text is very easy:
perplexity 1.05), MCQ 12/12. But in an extra 8K-token run its output left the default's at token 104, at a top-2 margin of 0.067;
the rule in REPORT-perf-expert-mma.md §7 allows 0.05. The user saw this result and chose the speed. Saved prefix
states now record the setting, so a file written with the other kernels is not reused.
Check of the final defaults (8K prompt, plain command line, two runs): 750 / 796 tok/s, against 468 with
`--mma-experts off` in the same session. Both runs gave the same 63 decoded tokens as the exact kernels.

## 7. Also fixed

- `wave_begin` counted an expert that `request()` had just started reading as a hit; it is a miss now.
- The synchronous (CPU) path failed with "arena fetch failed" when a lookahead prefetch had filled a
  tiny arena with reads in flight. It now waits for them and retries once, as the Metal path did.
- Arena traces record the scan calls (ops 13 / 14), and `tools/arena_policy_sim` replays them.
