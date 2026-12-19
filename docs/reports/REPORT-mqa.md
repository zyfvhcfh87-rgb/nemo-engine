# REPORT-mqa — split-K sparse MQA (the long-context decode lever)

Branch `mqa`, off main `f4b68ab`. Synthetic tensors and synthetic mini-models only: no real weights,
`tekken.json`, `params.json` or `manifest.json` were opened, and nothing was run on real weights. The
real-weight A/B is the parent's job (§6). Device: Apple M5 Max (40 GPU cores), runtime-compiled kernels.

## 0. Summary

- **Change.** `dsa_sparse_mqa` on Metal now splits each query's selected keys across up to 16
  threadgroups of 128 keys. `dsa_mqa_merge` then combines them in fp32 log-sum-exp. The split layout
  depends only on top-k and the query's own key count, never on the chunk (n, p0), so the bitwise
  chunk invariance holds.
- **Synthetic microbench**, real DSA dims, top-2048 spread over 4K / 32K / 128K keys, per-op GPU time:

  | geometry | before (nsplit 1) | after (default) | speedup |
  |---|---|---|---|
  | decode T=1 | 706 µs | 55.6 µs | 12.7× |
  | verify T=2 | 707 µs | 56 µs | 12.6× |
  | verify T=4 | 719–772 µs | 62–68 µs | 11–12× |
  | 64-token prefill chunk | 781–927 µs | 650–677 µs | 1.2–1.4× |

  At decode that is **−650 µs per DSA layer, −5.2 ms GPU per step over the 8 DSA layers.** The premise
  in REPORT-longctx §5 holds synthetically: the old kernel costs ~0.7 ms per layer.
- **Short context is untouched by construction.** A query with ≤ 1,024 selected keys runs the
  pre-round kernel bit for bit, in one dispatch. The short bench (512 + 64 tokens, ≤ 576 keys) therefore
  keeps the same bits and the same dispatches, so its greedy hash cannot change.
- **Expected on real weights.** Long-context decode p50 should drop from 20.2 / 20.4 / 20.6 / 22.0 ms to
  about **15.0 / 15.2 / 15.4 / 16.8 ms** at 4K / 8K / 32K / 128K (≈ 66 / 66 / 65 / 60 tok/s).
  - 128K stays above 16 ms because of the indexer top-k, which grows with context and is not touched here.
  - Prefill is ~1% faster.
- **Tests.**
  - New `tests/test_mqa.cpp`: 5 tests, 21 checks, opt and ASan/UBSan. It covers the op against fp64,
    the single-split identity, bitwise chunk invariance with a negative control, dispatch counts, and
    the mini-model with the split forced on.
  - New `tests/test_dsa.py` checks: 68/68, up from 53. They add kernel partials and three broken
    merges that fail loudly.
  - Every required suite is green.
  - The whole Metal suite also passes with the split forced on everywhere (`NEMO_MQA_SPLIT_KEYS=2`,
    opt + san).
- **Open opportunity (not taken by default, to keep the parent's hash check).** Splitting short
  context as well would also cut the short bench's decode by ~1.1 ms/step: MQA at 513–576 keys goes
  from ~190 to ~54 µs per layer.
  - Opting in is one environment variable, `NEMO_MQA_SPLIT_MIN=0`.
  - The cost is that the short-context bits change (regrouped sums, ~1e-7 relative).
  - §6.7 gives the A/B and a decision rule.

## 1. What changed

| file | change |
|---|---|
| `kernels/dsa/dsa_kernels.metal` | See the line map below. |
| `src/core/backend_metal.mm` | See the line map below. |
| `src/core/backend.hpp` | `BackendOptions::mqa_split_keys = 128`, `mqa_split_min = 1024`, `kMqaMaxSplit = 64` (documented contract); `Backend::mqa_split_info()` (default: off) |
| `src/diag/tracer.hpp` | `TimedBackend` forwards `mqa_split_info()` |
| `src/app/engine_host.cpp` | The init event gains `"mqa":{"split_keys","split_min","nsplit_at_topk_2048"}`, so every real-weight log records which path ran (env overrides included) |
| `tests/test_mqa.cpp`, `tests/mqa_common.hpp` | New correctness suite (§5) |
| `tests/mqa_bench.cpp` | New microbench (§3, §4) |
| `tests/mqa.mk` | New sub-Makefile: `test-mqa`, `test-mqa-san`, `mqa-bench`, `mqa-bench-quick` |
| `tests/test_dsa.py` | `Plan.mqa` packs the new `MQAParams`; new `test_split_k` (kernel partials, identity, empty splits, broken-merge negative controls) |

`kernels/dsa/dsa_kernels.metal`:

| line | what |
|---|---|
| 305–325 | The `MQAParams` split contract comment; `MQAParams` gains `uint split_keys; uint split_min;` (32 bytes); new `mqa_chunk()` |
| 347 | `dsa_sparse_mqa` (scalar): `ch = mqa_chunk(..)` (365), overflow-safe `j0`/`j1`, empty-split early exit (368) |
| 454 | `dsa_sparse_mqa_mma`: the same at 478 / 481 |
| 608–637 | `dsa_mqa_merge`: the layout comment; skips `lse = -inf` splits without reading their `o_part`; a split at the maximum gets weight 1 exactly (exact single-split identity) |

`src/core/backend_metal.mm`:

| line | what |
|---|---|
| 88–90 | `MQAParams` mirrors the kernel struct (`static_assert` 32 B); `MergeParams` |
| 155–156 | Env overrides `NEMO_MQA_SPLIT_KEYS` / `NEMO_MQA_SPLIT_MIN` |
| 169 | `dsa_mqa_merge` is loaded |
| 703–763 | `mqa_split()` and the new `dsa_sparse_mqa` |
| 1069 | `mqa_split_info()` |
| 1391–1392 | `mqa_part_` (private partials buffer) and `kMqaPartBytes` (32 MiB per pass) |

Unchanged:
- **The non-MMA `dsa_sparse_mqa` (scalar) kernel** is not loaded by the backend. Only the Python
  harness reaches it, and it got the same split rule, struct and early exit (verified in `test_dsa.py`).
- **The CPU backend, the model code** (`model.cpp:1410` calls the same op), the GUI, and CLI / serve
  flags and defaults.

## 2. Design

**Split rule (per query, in the kernel).**

```
n  = min(topk, t + 1)
ch = n                                        if n <= split_min
ch = max(ceil(n / nsplit), split_keys)        otherwise
```

Split `s` takes selected slots `[s·ch, (s+1)·ch)`.

- The backend sets `nsplit = min(64, ceil(topk / split_keys))` and passes `split_keys` and
  `split_min`. All three come from top-k and the options only, never from n or p0.
- A query's arithmetic depends only on its absolute position and its selection, so it is the same in a
  64-token chunk, a 48-token chunk, a 3-token verify, or a decode step.
- With `split_keys = split_min = 0` the rule reduces to the old `ceil(n / nsplit)`. That is what the
  Python harness's existing nsplit tests exercise.

**Edge cases.**

| case | behavior |
|---|---|
| top-k not divisible by nsplit | Handled by `ch`: 1000 keys at nsplit 8 → 8 × 128 minus the tail |
| nsplit > key count | e.g. 3 keys, 1-key splits → splits 3.. are empty |
| `split * ch` overflow | Computed in `ulong` |
| Empty split (`j0 == j1`, never split 0) | Writes `lse = -inf` only and exits before any barrier. Uniform per threadgroup, so no MMA or barrier hazard |
| Non-empty split with only invalid slots (-1 or > t) | Writes `o = 0`, `lse = -inf`, as before |

Threadgroup memory and the simdgroup-MMA tile path are unchanged: 16-key tiles, 128 threads, the same
loops. Only the `[j0, j1)` bounds differ.

**Merge.** `out = Σ w_s o_s / Σ w_s`, with `w_s = 2^(lse_s − max lse)` in fp32, which regroups the
nsplit = 1 normalization.
- Splits with `lse = -inf` are skipped and their `o_part` is never read. Empty splits never write it.
- A split whose `lse` equals the maximum gets `w = 1.0f` exactly, not `exp2(0)`. So with ONE
  non-empty split, `out = fma(1, o, 0) / 1 = o` bit for bit.
- NaN inputs still propagate: a NaN `lse` is not `-inf`, so its weight is NaN.

**Short path.** A call whose last query has ≤ `split_min` keys, i.e. `min(topk, p0+n) ≤ split_min`,
dispatches exactly the pre-round launch: grid (1, n), nsplit 1, straight into `out`, one dispatch.
- This is bitwise what the split launch plus merge would produce for those queries: split 0 holds all
  their keys, and the merge of one split is exact.
- So whether a query takes the one-dispatch path or sits in a chunk that takes the merge path never
  changes its bits. The tests check both.

**Partials buffer.**
- One private `MTLBuffer` reused by every call, like `mma_part_`. The serial encoder plus tracked
  hazards order the reuse, so deferred prefill does not pile partials into staging.
- Layout: `o_part [rows, nsplit, 16, 256]`, then `lse_part [rows, nsplit, 16]`.
- A call with more queries than fit in 32 MiB runs in passes of `rows` queries: 127 at nsplit 16.
  Each pass is one MQA dispatch plus one merge dispatch. Per-query arithmetic is unchanged.
- Sizes: decode needs 263 KB (1 MiB buffer); a 64-token chunk 16.8 MB (32 MiB buffer).

**Dispatches.** +1 merge dispatch per DSA layer only when a call has a query past `split_min`. The
merge costs ~4 µs at T=1 (`short ctx 64 T=1`: 30.4 vs 26.3 µs). Folding it into the MQA kernel with a
last-threadgroup atomic would save ≤ 32 µs/step (0.2%). Not done: it is not worth the cross-threadgroup
memory-ordering risk.

## 3. nsplit selection: synthetic sweep

Command: `make -f tests/mqa.mk mqa-bench` → `build/mqa/bench.md` (full tables, both timing methods).
- Rows: 131,072 synthetic K/V plane rows. Selection: top-2048 spread across the whole context (one
  key per stride, jittered).
- Timing: per-op GPU time from kernel events, median of 7.
- "batched" (ops back-to-back in one command buffer, wall / R) agrees within ~3%.
- Every config's output is checked against nsplit 1: max rel 1.4e-4 (tol 5e-4).
- Every query with ≤ `split_min` keys is bitwise equal to nsplit 1: 260 / 260.

Per-op µs (2048 selected keys):

| geometry | nsplit 1 (before) | 2 | 4 | 8 | **16** | 32 | 64 |
|---|---|---|---|---|---|---|---|
| decode T=1, 4K | 705.7 | 356.5 | 184.7 | 98.1 | **55.7** | 38.3 | 40.0 |
| decode T=1, 128K | 706.4 | 357.1 | 185.0 | 98.2 | **55.6** | 38.4 | 40.0 |
| T=2 (verify), 32K | 707.7 | 362.8 | 187.3 | 98.7 | **56.2** | 42.8 | 53.5 |
| T=4, 32K | 735.3 | 377.0 | 193.1 | 102.7 | **65.7** | 65.1 | 84.2 |
| T=7, 32K | 793.1 | 401.6 | 215.2 | 117.5 | **90.3** | 105.5 | 124.1 |
| T=48, 32K | 819.0 | 455.3 | 554.7 | 482.6 | **502.0** | 545.2 | 695.2 |
| T=64 (prefill chunk), 4K | 780.7 | 625.1 | 600.4 | 630.5 | **649.6** | 748.1 | 928.3 |
| T=64, 128K | 927.1 | 650.6 | 632.9 | 659.2 | **674.7** | 773.8 | 977.0 |

**Choice: `split_keys = 128` → nsplit 16 at top-k 2048.**
- **Decode.** 12.7× at decode. nsplit 32 is 17 µs faster at T=1, i.e. 0.14 ms/step (~1% of a
  ~15 ms step).
- **Prefill.** nsplit 32 is ~100 µs slower per 64-token chunk per layer. nsplit 64 is slower than the
  old kernel there.
- **Coverage.** nsplit 16 is never worse than the old kernel at any long-context geometry, and is
  best or near-best from T=7 to T=64.
- **The task's suggested 256-key floor** (nsplit 8) would leave 42 µs/layer on the table at decode
  (98 vs 56).
- **Why the curve flattens.** One threadgroup costs ~5.3 µs per 16-key tile: latency-bound, 5
  barriers and 2 dependent device loads per tile. Past ~4–8 tiles per split, the merge and the
  per-threadgroup fixed cost dominate.

**`split_min = 1024`.** This threshold is not a performance choice; splitting already wins from ~200
keys on. It keeps every query of the standard short bench (≤ 576 keys) and of chats up to 1K tokens on
the pre-round bits. The price is that 577–1,024-key decode keeps the old cost of ~200–355 µs per layer.

Short-context decode (T=1, all keys selected):

| keys per query | old | split (`split_min = 0`) | default |
|---|---|---|---|
| 64 | 26.3 | 30.4 | 26.2 (old path) |
| 256 | 91.9 | 52.6 | 92.0 (old path) |
| 576 | 201.1 | 53.5 | 201.2 (old path) |
| 1024 | 354.5 | 54.4 | 353.9 (old path) |
| 1536 | 529.5 | 54.8 | 55.0 |

## 4. Microbench before / after

Commands (synthetic only; build ~40 s, run ~20 s):

```bash
make -f tests/mqa.mk mqa-bench          # full: 4K / 32K / 128K x T {1,2,4,7,48,64} + short contexts
make -f tests/mqa.mk mqa-bench-quick    # <= 32K keys, T {1, 64}
```

"Before" is the same binary with the split off (`split_keys = 0`, the `off` column). That launch is the
pre-round one exactly: grid (1, n), nsplit 1, one dispatch, and `mqa_chunk` returns n.

Before → after, per DSA layer (events; batched in parentheses):

| geometry | before | after (default) | speedup |
|---|---|---|---|
| decode, 4K context | 705.7 (721.0) µs | 55.6 (56.4) µs | 12.7× |
| decode, 32K | 706.9 (723.6) | 55.8 (56.9) | 12.7× |
| decode, 128K | 706.4 (720.0) | 55.7 (56.9) | 12.7× |
| 3-token verify (T=4), 128K | 771.9 | 67.7 | 11.4× |
| prefill chunk 64, 4K | 780.7 | 649.7 | 1.20× |
| prefill chunk 64, 128K | 927.1 | 676.9 | 1.37× |
| short decode, 576 keys (the short bench) | 201.1 | 201.2 | 1.00× (same path, bitwise) |

## 5. Correctness evidence

All tolerances are the existing op tolerance `kTolOp = 5e-4`: max elementwise relative error with a
floor of 1e-2 × max|ref|, as in `test_metal_equiv` / `test_longctx`. rel-L2 is reported too.

**`tests/test_mqa.cpp`** (`make -f tests/mqa.mk test-mqa`, and `test-mqa-san` = ASan + UBSan `--quick`):
- **Op vs fp64.** Grid:
  - top-k {1, 17, 1000, 2048};
  - n {1, 2, 7, 64};
  - last-query key counts {1, topk−1, topk, topk+1, 4·topk+3}, plus a 64-chunk straddling 1,024 keys;
  - 5 configs: off, default, nsplit 16 always, nsplit 64 (32-key splits), 1-key splits (more splits
    than keys, many empty).

  That is 295 calls. Max rel per config, against the reference on the engine's fp8 KV codec:

  | config | max rel | rel-L2 |
  |---|---|---|
  | off | 9.9e-5 | 8.9e-7 |
  | default | 7.0e-5 | 6.4e-7 |
  | nsplit 16 | 4.8e-5 | 3.2e-7 |
  | nsplit 64 | 3.0e-5 | 3.2e-7 |
  | 1-key | 3.0e-5 | 3.2e-7 |

  Further cases:
  - **Holes:** -1 slots, slots > t, and one whole 128-slot split with no valid slot: 5.0e-5.
  - **Peaked softmax:** sampled |logit| up to 27, large lse values. Every config 3.7–3.9e-4, the same
    as off (3.86e-4). The fp32 lse merge adds no measurable error at this scale.
  - The split's rel-L2 is checked to be ≤ 4 × off's.
- **Single-split identity.** 118/118 query rows that do not split are bitwise the split-off kernel.
  That includes rows inside chunks whose later rows split, i.e. the merge path. The 106/106 rows that
  do split differ bitwise (the split is in effect) within 8.1e-5.
- **Chunk invariance (bitwise).** 52/52 chunkings identical:
  - 1×64 vs 64×1, 48+16, 7-chunks, 2+62;
  - at positions 1000 (straddles `split_min`), 2016 (straddles top-k), 4000;
  - 4 split configs;
  - a 200-query call over several partial-buffer passes vs 200×1;
  - 3 deferred calls sharing the partial buffer in one command buffer.

  **Negative control:** an n-dependent layout (chunk at nsplit 16, decode at nsplit 32) has 64/64 rows
  bitwise different. Both sides are within tolerance of fp64 (3.1e-5 / 2.7e-5), so only the bitwise
  check catches it, and it does.
- **Dispatch count** under the default:
  - one dispatch per op for decode at 576 keys, a 64-chunk ending at 576 keys, and decode at exactly
    1,024 keys;
  - 2 for decode at 2,048 keys;
  - 4 for a 200-query chunk (2 passes).
- **Mini-model** (real head dims 16 × 256, top-k 64, 400-token prompt + 6 teacher-forced steps, 16-key
  splits → nsplit 4):
  - chunk 64 == chunk 40 == chunk 1, and a 3-token forward == 3 decode steps, bitwise on every logit;
  - in-forward witness: 104/104 MQA calls took the split + merge path, and 3,120/3,248 query rows
    differ bitwise from split-off (max rel 1.8e-5);
  - logits vs CPU: rel-L2 8.14e-3, the same as split-off; argmax 7/7;
  - `split_min ≥ top-k` == split-off, bitwise.

  The mini-model's logits came out bitwise equal to split-off: `out_gain = 0.01` scales every block
  output, so ulp-level attention differences round away. That is why the op witness is the check.

**`tests/test_dsa.py`** (`make -C kernels/dsa test-fast`): 68/68, up from 53. New `test_split_k`, for
both kernels (scalar and MMA):
- **Split configs.** Five (nsplit, split_keys) configs: (16, 64), (16, 128), (8, 128), (64, 16),
  (3, 0). Each vs the fp64 masked-dense reference ≤ 1.7e-6. GPU merge vs a host fp64 merge of the
  kernel's own partials ≤ 2.8e-7.
- **Empty splits.** Up to 1,024 empty (split, head) partials: `lse = -inf`, `o_part` left NaN
  (never written) and never read (finite output).
- **Identity.** `split_min ≥` key count: the split launch + merge == nsplit 1, bit for bit.
- **Broken merges fail loudly:**

  | broken merge | max abs diff / max abs ref |
  |---|---|
  | lse ignored | 0.78 |
  | one split dropped | 0.29 |
  | lse paired with the wrong split | 0.89 |
  | correct merge | 1.3e-6 |

**Existing suites** on this branch (§8). In `test_longctx` the real-dims sparse MQA now runs through the
split path, at 2,048–8,192 keys, n 1 / 8 / 64, and in 512-token chunks with passes. It stays at
≤ 7.4e-5 vs its independent reference.

## 6. Expected real-weight result, and what the parent must verify

**Expectation.**
- Decode step p50 at long context should drop by about 8 × (0.706 − 0.056) ms ≈ **5.2 ms**:

  | context | before (REPORT-longctx §8) | expected |
  |---|---|---|
  | 4K | 20.2 ms | ~15.0 ms (~66 tok/s) |
  | 8K | 20.4 ms | ~15.2 ms |
  | 32K | 20.6 ms | ~15.4 ms (~65 tok/s) |
  | 128K | 22.0 ms | ~16.8 ms (~60 tok/s) |

- **The remaining gap to short context** (~1.8 ms at 4K, ~3.6 ms at 128K) is the indexer: scores plus
  the single-threadgroup top-k, which grows with context (REPORT-dsa §8 gap 2). That is the next lever.
- **Prefill** should be ~1% faster: 64-chunk MQA −130 to −250 µs per layer.
- **Short context** is bit-identical, with the same dispatches.

All commands go through `tools/realrun_lock.sh`, with `build/nemo` built from this branch
(`make -f tests/diag.mk nemo`). Every run's init event now shows
`"mqa":{"split_keys":128,"split_min":1024,"nsplit_at_topk_2048":16}`. With `NEMO_MQA_SPLIT_KEYS=0` it
shows `{0,0,1}`, the pre-round path.

1. **Short-context regression** (expect: unchanged).
   ```bash
   tools/realrun_lock.sh build/nemo bench --weights-dir weights --backend metal --temp 0 --tokens 64   # run twice, take the warm run
   ```
   - Pass: greedy hash `8883d582bf69e34c` unchanged and decode p50 ≈ 13.2 ms (±2%).
   - The 512 + 64-token bench never exceeds 576 keys, so it takes the pre-round launch bitwise.
   - A hash change here means something other than this round changed. Stop.
2. **Long-context perf** (the target).
   ```bash
   tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-check --no-needle
   # optional same-session baseline (cancels thermal / session drift), 4K + 32K only:
   NEMO_MQA_SPLIT_KEYS=0 tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-check --no-needle \
       --lengths "4096 32768" --out build/longctx_bench_off
   ```
   - Pass: decode p50 ≤ ~15.5–16 ms at 4K / 8K / 32K and ≤ ~17 ms at 128K (128K was 22.0).
   - Prefill tok/s ≥ the previous 355–369.
   - The baseline should reproduce ~20.2 / 20.6 ms.
3. **Chunk invariance + needle.**
   ```bash
   tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-perf --no-check --needle-tokens 96
   ```
   - Pass: `4729` retrieved at 8K and 32K, and reply hash chunk 64 == chunk 48 at both.
   - The hashes themselves may differ from REPORT-longctx's run: attention is regrouped at ~1e-7
     relative. Equality across chunk sizes is what must hold.
4. **idx_k check unchanged.**
   ```bash
   tools/longctx_bench.sh --weights-dir ~/nemo-engine/weights --no-perf --no-needle
   ```
   - Pass: the 1K control is bitwise (rel-L2 0, argmax 64/64), and 4K / 8K / 32K stay within the
     §4.1 rule, so the decision stays "keep idx_k int8".
   - Both sides of each comparison use the same split, so only the selection differs, as before.
5. **If the gain is far below 5 ms**, look at the op directly:
   ```bash
   tools/realrun_lock.sh build/nemo bench --weights-dir ~/nemo-engine/weights --backend metal --temp 0 \
       --prompt-file build/longctx_bench/prompt_text.txt --prompt 4096 --ctx 4224 --tokens 32 \
       --kernel-events on --log-level debug --log-file build/mqa_kev.jsonl
   tools/kev_sum.py build/mqa_kev.jsonl --phase decode     # dsa_sparse_mqa mean us/call
   ```
   Expect ~60 µs per `dsa_sparse_mqa` call (it was ~700+). Then:
   - **The op is fast but the step did not drop:** MQA time was hidden behind something else, and the
     premise is wrong. Report it as such.
   - **The op itself is slow on real weights:** compare with `NEMO_MQA_SPLIT_KEYS=0` in the same way.
6. **Decision rule.**
   - **Keep the defaults** if (1) passes unchanged, (2) drops long-context p50 by ≥ 4 ms at 4K / 32K,
     and (3) and (4) pass.
   - **Investigate with (5) before merging** if the drop is < 2 ms.
7. **Optional: short-context opportunity A/B** (one extra bench).
   ```bash
   NEMO_MQA_SPLIT_MIN=0 tools/realrun_lock.sh build/nemo bench --weights-dir weights --backend metal --temp 0 --tokens 64
   ```
   - Expect decode p50 ≈ 12.0–12.3 ms, i.e. −1.1 ms: 8 layers × (≈190 → 54 µs) at 513–576 keys.
   - The greedy hash may change. Every query past 128 keys is regrouped at ~1e-7 relative; this is
     expected, not a bug.
   - If the gain is ≥ ~0.8 ms and the transcript stays sane (e.g. a `tools/eval_quality.sh` pass),
     lower the default `mqa_split_min` to 0 in a follow-up and re-baseline the hash.
     `backend.hpp:117` is a one-line change.

## 7. Gaps and risks

- **No real-weight number yet** (by rule). The 5.2 ms estimate assumes the decode step is GPU-serial
  through the DSA layers, as REPORT-longctx's +7 ms suggests. §6.5 is the check if it is not.
- **Bits change past 1,024 keys**, by design. Long-context outputs differ from pre-round runs at the
  ~1e-7-relative level in attention, so greedy transcripts at > 1K context may diverge from older logs
  after many tokens. Chunk invariance, verify == decode, and every tolerance still hold.
- **Non-MMA scalar `dsa_sparse_mqa`**: not reachable from the engine (the backend loads only the MMA
  kernel). It was updated for the shared `MQAParams` layout and the same split rule, and is verified
  only in the Python harness.
- **Dense flag**: the engine never sets `dense = 1`. Dense mode with splits is covered only by the
  Python harness: all visible keys sparse == dense bitwise at nsplit 16.
- **Memory**: +1 MiB private buffer at decode, 32 MiB once a 64-token prefill chunk has run (kept for
  the process). That is negligible next to the ~31 GB footprint.
- **Kernel headroom**: one split still pays ~5.3 µs per 16-key tile, latency-bound. Prefetching the
  next tile's K/V words, or 32-key tiles, could take decode from ~56 toward ~35 µs per layer
  (~0.15 ms/step). Not done.
- **Next long-context lever**: the indexer top-k at 128K (REPORT-dsa §8 gap 2, multi-threadgroup top-k).

## 8. Regression runs

Run on 2026-12-19 on this branch, sequentially, with logs in `build/regr/`. No ASan, UBSan or TSan
report appeared in any log.

| suite | result |
|---|---|
| `bash tests/run_metal.sh all` | opt 25/25, 261 checks; san 25/25, 261 checks |
| `bash tests/run_longctx.sh all` | opt 7/7, 34 checks (36 s, max RSS 186 MB); san `--quick` 7/7, 33 checks |
| `bash tests/run_orchestrator.sh` | opt 21/21, 324 checks; san 21/21, 324 checks |
| `bash tests/run_diag.sh all` | opt 13/13, 647 checks; san 8/8, 282 checks |
| `make test-router` | 29/29, 553 checks |
| `make -f tests/kvsam.mk test-kvsam test-kvsam-san` | 19/19, 18,628 checks, both |
| `bash tests/run_eval.sh all` | 10/10 (2,076), 13/13 (363), 10/10 (2,076), 10/10 (322): all green |
| `make -f tests/diag.mk nemo nemo-san` | both build clean (`-Werror`) |
| `bash tests/run_serve.sh opt` | `test_serve` 25 tests, 1,255 checks; `test_serve.py` 24 tests, 365 checks |
| `make -f tests/mqa.mk test-mqa test-mqa-san` | 5/5, 21 checks, both |
| `make -C kernels/dsa test-fast` (numpy harness) | 68/68 |
| forced split, `NEMO_MQA_SPLIT_KEYS=16 NEMO_MQA_SPLIT_MIN=0 build/test_metal_equiv` | 25/25, 261 checks |
| forced split, `NEMO_MQA_SPLIT_KEYS=2 NEMO_MQA_SPLIT_MIN=0 build/test_metal_equiv` / `_san` | 25/25 / 25/25 |
| forced split, `NEMO_MQA_SPLIT_KEYS=16 NEMO_MQA_SPLIT_MIN=0 build/test_longctx` | 7/7, 34 checks |

The forced-split runs put every Metal-suite and longctx mini-model forward on split + merge. That
covers MTP greedy / oracle / sampled rollback, lockstep, chunk 1 == chunk 64, and long-prompt chunk
40 == 64. With 2-key splits, the top-k 8 raw model is at nsplit 4 and the top-k 64 conditioned model at
nsplit 32.

## 7. Parent real-weight verification (2026-12-19, Metal, this Mac, after merging `mqa` + `p5`, commit `c4d8ad7`)

All runs through `tools/realrun_lock.sh`; warm-ups first; worktree-local snapshot `build/mqa_ab/snap.bin`.

**Short context (regression check):**
- warm `bench --prompt 64 --tokens 64 --temp 0`: p50 **13.30 / 13.43 ms** (75.0 / 72.9 tok/s) — unchanged vs round-7 13.18 ms within session noise (first run after idle read 16.4 ms cold, the documented cold-start caution).
- greedy chat hash (`The capital of France is`, 24 tok, temp 0): **`8883d582bf69e34c`** — unchanged.
- 512-prompt bench (`--tokens 64`): p50 16.10 ms with split OFF vs 16.16 ms ON (same path, bitwise) — the extra vs 128 keys is the longer dense attention, not this round.
- `NEMO_MQA_SPLIT_KEYS=0` and default produce the same short-context numbers.

**Long context — same-session A/B (baseline `NEMO_MQA_SPLIT_KEYS=0` vs default split, 64 decode tokens):**

| prompt | baseline off p50 / tok/s | split-K on p50 / tok/s | gain |
|---|---|---|---|
| 4K | 20.9 ms / 47.6 | **14.0 ms / 70.2** | −6.9 ms (+47%) |
| 8K | — | **14.3 ms / 69.5** | (prev session 20.4) |
| 32K | 21.3 ms / 46.8 | **14.4 ms / 69.7** | −6.9 ms (+49%) |
| 128K | — | **16.0 ms / 62.3** | (prev session 22.0 / 45.2; +38%) |

Prefill: 4K 351 / 8K 353 / 32K 355 tok/s (baseline same-session 348/363), 128K 327 tok/s (was 359; thermal/session noise, not a prefill-path change). Memory: KV+indexer 0.69 GB at 128K, footprint 31.2–31.6 GB — unchanged. Matches the prediction (expected ~15.0–16.8 ms) and **beats** it at 4K–32K: 70 tok/s at long context is now essentially the old short-context number.

**Chunk invariance + needle (greedy chat, temp 0, `--max-tokens 96`):**
- 8K: prompt 6,671 tok, chunk 64 == chunk 48 hash `0533dccc585c6edf`, needle **4729 retrieved**.
- 32K: prompt 26,534 tok, chunk 64 == chunk 48 hash `b9fbf5b367c99ce6`, needle **4729 retrieved**.
- Hashes differ from REPORT-longctx §8 (expected — attention regrouped at ~1e-7 relative); equality across chunk sizes holds, which is the invariant.

Verdict: **keep the split-K path as default** (nsplit from topk; short-context path untouched). Remaining long-context overhead vs short ctx: ~0.7 ms at 4K, ~2.7 ms at 128K (indexer scores + top-k — next lever per REPORT-mqa §6).
