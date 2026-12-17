# MoE router (top-10) + expert arena / prefetch — report

Branch `router-arena`. This is a per-workstream report, like `REPORT-tokenizer.md`.
`REPORT.md` remains the mxfp4 report.

| File | What |
|---|---|
| `src/core/router.hpp/.cpp` | `select_experts` (raw BF16 logit row + raw F32 biases), `select_experts_f32`, `router_logits` (BF16 `gate.weight` × f32 hidden), `route`, bf16 helpers |
| `src/core/arena.hpp/.cpp` | `ExpertArena` (fixed-budget LRU slot cache, pins, `fetch`/`try_fetch`/`prefetch_next_layer`), `ExpertReader` interface, `PreadReader` (sync), `ThreadedPreadReader` (async worker pool) |
| `tests/router_oracle.py` | std-only Python oracle (float64). It writes golden vectors that the C++ test replays. |
| `tests/test_router_arena.cpp` | 17 tests / 188 checks: router and arena |
| `Makefile` | `make test-router` (also part of `make test`), `make test-router-san` (TSan + ASan/UBSan) |

**Constraints.** All data is synthetic:
- Router: oracle-generated rows. The largest is one real-shape `gate.weight` [512, 3072] BF16 at 3 MB.
- Arena: a 303 KB fake `experts.bin` at `build/arena_synth_experts.bin`.

I did not open, mmap or read anything under `weights/` or `~/Downloads/NemoChonkNano/`, including
`params.json`. The router parameters come from the task brief, not from the file. I did not run
`make test-core` or `make test-tokenizer`, because they read `weights/` and `tekken.json`. I checked
that their recipes are unchanged (`make -n`) and that `build/test_weights` and `build/tok_cli` still build.

## 1. Routing math — my reading and choices

```
logit_i = gate.weight[i,:] · h                 gate.weight BF16 [512, 3072], f32 accumulate
s_i     = sigmoid(logit_i)                     unbiased affinity in (0,1)
sel_i   = s_i + router_biases[i]               load-balancing bias in SCORE space
topk    = 10 largest sel_i                     ties -> lower expert id
w_i     = s_i / Σ_{j∈topk} s_j                 renormalized over the selected 10, from UNBIASED s
y       = shared(h) + routed_scale · Σ_{i∈topk} w_i · E_i(h)      routed_scale = 3.16
```

Choices, each one flagged for checking against the CUDA reference / llama.cpp oracle:

1. **"Bias in score space" means after the sigmoid.** `router_bias_space: "score"`
   distinguishes `sigmoid(z) + b` from `sigmoid(z + b)`, which would be logit space. The brief says
   "add bias in score space, sigmoid, take top-10". I read it as score space, so the bias is added to the
   sigmoid output. `BiasSpace::Logit` is implemented as a switch for A/B testing. A test pins down that the
   two readings pick different experts on a crafted input.
2. **The bias steers selection only. Mixing weights use the unbiased `s_i`.** This is the
   DeepSeek-V3 aux-loss-free convention that `router_biases` + sigmoid + score space points to. The bias is a
   balancing controller, not a learned affinity, so it should not change the output magnitudes. The
   alternative (weights from `s_i + b_i`) can produce negative weights when `b_i < -s_i`, which supports
   this reading. Test `bias_forces_low_experts` covers it: +2.0 biases pull experts 500–509 into the top 10,
   and their weights still come from their tiny unbiased `s`.
3. **NORMALIZED_SIGMOID = sigmoid, then renormalize over the selected top-k, so the weights sum to 1.**
   This is not a softmax and not a normalization over all 512 experts. `select_experts` returns weights that
   sum to 1, as the brief asks.
4. **`routed_scale` (3.16) multiplies the routed sum at combine time.** It is not folded into the weights.
   `route()` returns it in `RouteResult::routed_scale`. The two forms are mathematically identical, and
   keeping them apart lets the tests assert sum = 1.
5. **Shared expert: always on, weight 1, ungated.** `RouteResult::shared_weight = 1`. NORMALIZED_SIGMOID
   only describes the routed weights. I found nothing in the brief that gates or scales the shared expert.
   **This is the least certain choice. See gaps.**
6. **"Shortcut MoE" does not affect the router math.** I read it as a residual/parallel wiring of the MoE
   branch in the block. That belongs to the layer graph, not to the router.
7. **What `gate_row` means.** The brief's `select_experts(gate_row, biases, k)` operates on "raw byte rows
   (BF16 gate row)". I read `gate_row` as one token's row of router logits as BF16 (512 × 2 bytes),
   i.e. the GPU gate matvec output. The full path from `gate.weight` [512, 3072] plus the hidden state is
   `router_logits()` / `route()`, a CPU reference that the GPU will replace.
8. **Numerics.** Sigmoid is computed in f32 with a sign-split form, so `exp` never overflows. Top-k uses
   `std::partial_sort` with a total order: biased score descending, then expert id ascending. NaN scores
   sort last. If every selected `s_i` underflows to 0, the weights fall back to uniform 1/k. BF16 → F32 is
   exact (a bit shift). Byte rows are read with little-endian byte loads, so any alignment is safe.

## 2. Arena — policy decisions

- **Fixed slots, one page-aligned allocation.**
  - `slot_bytes` = largest span rounded up to 16 KiB, the Apple Silicon page size.
  - Slot count = `budget / slot_bytes`. The budget is a hard cap, and leftover bytes below one slot are
    not allocated.
  - All routed experts share one shape: w1 1,572,864 + w1_scale 98,304 + w2 1,572,864 + w2_scale 98,304
    = **3,342,336 B = exactly 204 pages**. So a fixed slot wastes 0 bytes and never fragments.
  - Cross-check: 3,342,336 × 14,848 experts (28×512 routed + 512 MTP) = 49.63 GB, which matches the
    README's 49.6 GB `experts.bin`.
  - Page-aligned slots are what `newBufferWithBytesNoCopy` and F_NOCACHE reads need.
  - `posix_memalign` only reserves address space, so pages are committed on first pread.
- **Sizing (computed, not measured):**

  | Arena | Slots | Share of 28×512 routed experts |
  |---|---|---|
  | 8 GiB | 2,570 | 18% |
  | 16 GiB | 5,140 | 36% |
  | 20 GiB | 6,425 | 45% |

  A fully cold token reads 28 × 10 × 3.34 MB = 936 MB.
- **LRU with move-to-front.**
  - Touch on every hit.
  - New loads, including prefetches, go in at MRU because they are about to be used.
  - Eviction walks from the LRU end and skips slots that are Loading, pinned, or have a blocked `fetch()`
    waiter.
- **Pins.** `fetch(l, e, /*pin=*/true)` … `release()` / `release_all()`. The intended pattern: pin
  the current layer's 10 experts while its kernels run, so a concurrent next-layer prefetch cannot recycle
  their memory. An unpinned pointer stays valid only until that slot is evicted.
- **Prefetch (`prefetch_next_layer(layer, ids)`).**
  - It warms `next_moe_layer(layer)`, the entry after `layer` in `ArenaConfig::moe_layers`. Real MoE
    layer ids are not contiguous; the list will come from the manifest's `expert_ranges` keys, with 72 last
    for MTP.
  - It never blocks with an async reader.
  - It never evicts pinned, Loading, or waited-on slots.
  - It never evicts a slot that the same call just loaded or touched (generation stamp). When the arena is
    smaller than the prefetch set, it issues what fits and counts the rest as `prefetch_skipped`, rather
    than thrashing.
  - Targets that are already resident are touched to MRU, not re-read.
  - The ids come from the caller: "which experts will layer L+1 want" is the predictor's job, e.g. applying
    the next router to the current hidden state, MacSeek-style. The arena only provides the hook.
- **IO interface.** `ExpertReader::read()` (blocking) and `read_async(off, n, dst, done)`.
  - `done(ok)` may run on any thread, possibly inline.
  - The arena never holds its lock while calling the reader.
  - `PreadReader` is the synchronous file-backed mode the tests use. It loops over short reads and EINTR,
    and has an optional `F_NOCACHE`.
  - `ThreadedPreadReader` is an N-thread pread pool that gives real compute/IO overlap.
  - A future NVMe / `dispatch_io` / Metal-IO backend only has to implement `read_async`.
- **Miss behaviour.**
  - `fetch()` blocks until the bytes land, which covers a miss and a hit on an in-flight prefetch.
  - `try_fetch()` is non-blocking: it starts the read and returns nullptr until the slot is Ready.
  - Failures return nullptr and free the slot. Failures are: an IO error (e.g. a span past EOF), an
    unknown expert, an oversize span, or every slot pinned/loading. Stats count each case.
- **`WeightStore` hookup.** `span_resolver(store)` adapts `WeightStore::expert_range`. It is a template, so
  `arena.o` does not link `weights.o` and the tests never mmap anything.

**Bug found and fixed during testing (commit `418bdb9`).**
- The cause: the first version used one counter for caller pins and for the internal hold of a `fetch()`
  blocked on a Loading slot.
- The trigger: `release_all()` landing between the read completing and the waiter waking.
- The symptoms: the count went negative (unpinned fetch), or the caller's new pin was silently dropped,
  leaving an in-use slot evictable.
- The fix: separate `waiters` and `pins` counters, plus `check_invariants()`.
- The regression test uses a gated reader so the test controls when the read completes. It fails 400/400
  iterations on the pre-fix code and 0 on the fix.
- I first wrote a pinned variant of that test. It was unsound: if `fetch()` returns first, `release_all()`
  may legally drop the pin. ASan timing hit this once in 93 runs, so I removed it (commit `45b7574`).

## 3. Test output (verbatim, `make -B test-router`)

```
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Isrc -pthread src/core/router.cpp src/core/arena.cpp tests/test_router_arena.cpp -o build/test_router_arena
python3 tests/router_oracle.py --out build/router_golden.txt
router_oracle: wrote 9 cases to build/router_golden.txt
./build/test_router_arena build/router_golden.txt build/arena_synth_experts.bin
synthetic experts file: build/arena_synth_experts.bin (303232 bytes, 72 experts)
-- router --
[PASS] bf16 helpers (exact decode, RNE encode, unaligned loads)       0.05 ms
       random_bias                k=10  ids ==  max|dw|=7.71e-09 (tol 2e-06)  margin=7.97e-04
       zero_bias                  k=10  ids ==  max|dw|=6.18e-09 (tol 2e-06)  margin=1.98e-04
       bias_forces_low_experts    k=10  ids ==  max|dw|=7.68e-09 (tol 2e-06)  margin=1.29e-04
       exact_ties                 k=10  ids ==  max|dw|=1.49e-09 (tol 2e-06)  margin=inf
       saturated                  k=10  ids ==  max|dw|=6.16e-09 (tol 2e-06)  margin=8.38e-04
       k1                         k=1   ids ==  max|dw|=0.00e+00 (tol 2e-06)  margin=1.94e-02
       k_all                      k=64  ids ==  max|dw|=2.94e-09 (tol 2e-06)  margin=4.71e-04
       gate_dim64                 k=10  ids ==  max|dw|=8.79e-09 (tol 2e-05)  margin=6.60e-04
       gate_dim3072_real_shape    k=10  ids ==  max|dw|=2.44e-08 (tol 2e-05)  margin=4.05e-04
[PASS] golden replay vs Python oracle                                52.31 ms
       300 random rows (n=64/512, k=1..16): set/order/sum violations 0/0/0
[PASS] top-k vs brute force (random rows)                             5.40 ms
[PASS] bias added in score space (vs logit space)                     0.01 ms
[PASS] determinism, tie-break, edge cases                             0.04 ms
       93/200 rows with boundary gap>=1e-3 (107 ambiguous skipped): id-set mismatches 0, max rel weight change 2.72e-04 (< 2^-8)
[PASS] bf16 rounding tolerated                                        6.40 ms
-- arena --
       budget 81919 B -> 4 slots x 16384 B; max used 4; evictions 20
[PASS] budget respected, page-aligned slots                           0.16 ms
[PASS] miss -> exact file bytes; hit -> same pointer                  0.02 ms
[PASS] LRU evicts oldest                                              0.01 ms
[PASS] pins block eviction; exhaustion                                0.02 ms
[PASS] prefetch_next_layer warms next layer (sync)                    0.02 ms
[PASS] prefetch respects pins, no self-eviction                       0.01 ms
[PASS] async reader: prefetch + fetch/try_fetch                       0.10 ms
[PASS] IO errors / unknown / oversize experts                         0.09 ms
       4 threads x 60 tok x 3 layers: hits 1716 misses 444 prefetch issued 820 / hit 820, evictions 1232, 5165.9 KB read
[PASS] decode sim: router+arena, 4 threads, async IO                  6.46 ms
       400 gated completions raced with release_all: invariant breaks 0, bad bytes 0
[PASS] release_all vs blocked fetch(): gated completion              11.99 ms
       3 fetch threads x 3000 ops vs release_all spinner: 870 exhausted fetches, invariants ok
[PASS] release_all spinner vs 3 fetch threads; invariants            34.58 ms
17/17 tests passed, 188 checks, 0 failed checks
```

`make -B test-router-san` (per-test lines omitted; same 17 tests):

```
TSAN_OPTIONS=halt_on_error=1 ./build/test_router_arena_tsan build/router_golden.txt build/arena_synth_experts.bin
17/17 tests passed, 188 checks, 0 failed checks
./build/test_router_arena_asan build/router_golden.txt build/arena_synth_experts.bin
17/17 tests passed, 188 checks, 0 failed checks
```

Repeat runs on the final code: release ×300, ASan+UBSan ×300 and TSan ×50, with 0 failures.

How to read the test output:
- **Oracle tolerance.** The Python oracle is float64; the C++ code is f32. The oracle rerolls any case
  whose top-k order has a nonzero gap small enough for f32 rounding to flip it. Exact ties are kept,
  because both sides break them by lower id.
- **Weight agreement.** The weights agree to ≤ 2.4e-8, against tolerances of 2e-6 (logit rows) and
  2e-5 (gate path).
- **The `bf16 rounding` test.** It skips rows whose 10th/11th gap is under 1e-3. That bound is derived:
  bf16 moves a score by at most 0.224·2⁻⁹ ≈ 4.4e-4 per expert.
- **"870 exhausted fetches"** in the spinner test is expected. Its threads pin randomly and only the
  spinner unpins, so all 8 slots are often pinned. The test checks consistency, not throughput.
- **The decode sim** runs 4 client threads × 60 tokens × 3 MoE layers through a 3-thread async reader.
  It has 32 slots for 72 experts. Results: 820/820 prefetches later hit, 0 bad bytes, 0 exhaustion.

## 4. Gaps / open questions

1. **Shared-expert weight.** I assumed 1.0, always on and ungated. If the reference gates the shared
   expert (e.g. a sigmoid shared gate) or scales it, `RouteResult::shared_weight` is where that goes. I
   found no shared-gate tensor named in the brief.
2. **Score vs logit bias space, and weights from unbiased s.** These are readings, not verified against
   the CUDA reference or llama.cpp (I could not read `params.json` or the weights). One real token through
   the reference router settles both; `BiasSpace::Logit` is ready for the A/B.
3. **Router precision.** Logits are f32 here. If the reference rounds the gate output to BF16 before the
   sigmoid, use `select_experts` on the BF16 row; the test shows this only matters at near-ties. The GPU
   gate matvec is not written; `router_logits` is a CPU reference.
4. **Async IO is only a thread pool.** The NVMe-native path is not wired: no `dispatch_io`, `aio`, or
   Metal IO command queues. Also not measured: real throughput, queue depth, F_NOCACHE effect.
   `ThreadedPreadReader` proves the interface and the overlap semantics only.
5. **No predictor.** `prefetch_next_layer` takes the predicted ids from the caller. The MacSeek-style
   lookahead (next layer's router on the current hidden state) and its hit rate are not implemented or
   measured.
6. **No GPU residency yet.** The arena is host memory. Wrapping it with `newBufferWithBytesNoCopy`
   (the alignment is already right) and the slot-to-MTLBuffer-offset mapping are next.
7. **Eviction policy.** Plain LRU. There is no frequency or "hot expert" pinning, and no per-layer
   quotas. Real routing statistics should drive any change.
8. **Integration not tested against real metadata.** The real `expert_range` sizes and `moe_layers` from
   the manifest were not exercised: no weights or manifest reads were allowed. The span-size arithmetic
   above comes from the documented shapes.
