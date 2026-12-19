# REPORT-kvsam: KV cache manager, sampler, MTP speculative-verify loop

Branch `kv-sampler`. Everything here was built and tested on synthetic data only. No weights,
safetensors or manifest file was opened. The largest test buffer is a 2-layer × 2-slot ×
8192-token KV cache, about 17 MB virtual. The root `Makefile` is unchanged.

| File | Role |
|---|---|
| `src/core/kvcache.{hpp,cpp}` | DSA fp8 KV store, DSA indexer-K store, GDP state slots, capacity accounting + ladder table |
| `src/core/sampler.{hpp,cpp}` | xoshiro256** `Rng`; temperature → min_p → top_p; dense processed distribution; seeded draw |
| `src/core/mtp.{hpp,cpp}` | `speculative_verify` (core decision), `MtpDecoder` loop, `DraftProvider` / `TargetVerifier` interfaces, `MtpStats` |
| `tests/test_kvsam.cpp` | 17 tests, 18,585 checks |
| `tests/kvsam.mk` | sub-Makefile with `test-kvsam` (-O2) and `test-kvsam-san` (ASan + UBSan + float-divide-by-zero) |

```bash
make -f tests/kvsam.mk test-kvsam
make -f tests/kvsam.mk test-kvsam-san
# suggested root wiring at merge:
#   test-kvsam test-kvsam-san: ; $(MAKE) -f tests/kvsam.mk $@
```

## 1. Findings that change the plan (read first)

1. **The indexer cache is missing from the ladder, and it is not small.** At 1 × 128 fp8 plus an
   fp32 scale per token per DSA layer, it adds 5,280 B/token, which is +26% on top of KV. At 1M
   context it is 5.5 GB. KV + indexer at 1M is 27.0 GB, not 21. On the design-notes budget
   (64 − 5 OS − 13.66 dense − 5 headroom), **the arena left at 1M is about 13.3 GB, not about 20.**
   The other rungs: 32K 39.5, 128K 36.9, 512K 26.8 GB. These are in the table printed by the test.
2. **The ladder's KV column is `ctx × 20,000 B`.** That reads "20 KB" as decimal; the exact size is
   20,480 B/token. The ladder understates KV by 2.3–3.2% after its rounding. The test pins this:
   the ladder reproduces within 1% under the 20,000 B reading, and exact KV is above it by between
   0 and 3.5%. The "Arena left" column follows from the KV column to within 0.7 GB.
3. **DSA layer count, 40 vs 8.** `REPORT-gdp.md` §7 counted the manifest and found 32 GDP + **8
   DSA** attention sublayers, not 40 DSA. If 8 is right, KV + indexer shrink 5× (1M: 4.3 GB KV +
   1.1 GB indexer), and the 1M rung frees about 20 GB for the arena. Nothing here hardcodes 40.
   `CacheDims::dsa_layers` and `KVCache::Config::n_layers` are config values. The ladder test
   uses 40 because the design notes do, and it also prints the 8-layer reading. **This must be
   settled before the layer scheduler is written.**
4. **The MTP head's own attention KV is not budgeted** anywhere: not in the ladder, not in
   `CacheDims`. It is one more layer's worth of KV. The rollback contract below already covers it
   through `DraftProvider::commit`.
5. **The GDP rollback costs one 31.6 MB slot copy per speculative step.** The snapshot is taken
   before every verify. That is small next to the 280–935 MB/token of expert reads, but it can be
   removed: have the recurrence kernel write the state after each of the ≤4 verify tokens, then
   commit picks one (see gaps).

## 2. Interface contracts (for the DSA child, the GDP merge and the orchestrator)

All of this is stated authoritatively in the header comments. What follows is a summary.

### 2.1 Common storage model (`KVCache`, `IndexerCache`)

- **One buffer per (plane, layer).** KV has planes K and V. The indexer has planes key and scale.
- **Layout `[slot][token][row_bytes]`.** Each slot's token axis is contiguous.
  `offset(slot, pos) = (slot·capacity + pos)·row_bytes`.
- **Buffers are anonymous `mmap`s.** They are page-aligned (16 KiB) with page-multiple length,
  so they can be wrapped directly by `newBufferWithBytesNoCopy`. Use `k_base(layer)` /
  `key_base(layer)` plus `offset()`. Capacity is a virtual reservation. Pages are committed on
  first write, so resident memory grows with the tokens actually written.
- **One cursor per (layer, slot)**, shared by the planes of a store.
  - `append()` copies rows in. `reserve(n)` advances the cursor and returns writable pointers
    for in-place kernel writes.
  - `view(layer, slot, [b,e))` returns pointers to rows that have already been written.
  - `seq_len(slot)` is the minimum over layers. Layers advance independently within a forward pass.
- **Chunked prefill.** `chunk_ranges(begin, n, chunk)` produces the chunk plan, and `append`
  accepts any n. Chunked appends produce bytes identical to a single append; this is tested at
  T = 1, 1024 and 8192, with chunk sizes 1 to 10,000, mixing `append` and `reserve`.
- **`truncate(slot, len)`** clamps every layer's cursor to `≤ len`. It is the only operation
  that is not an append, and it is used for MTP rollback. `reset(slot)` is `truncate(slot, 0)`.
- **Errors.** Misuse throws: `out_of_range` for bad indices or ranges, `length_error` when
  capacity would be exceeded (the cursor is left unchanged), `invalid_argument` for bad config.
  The stores are not thread-safe: one orchestrator thread owns them.

### 2.2 DSA main KV

- **Row format.** Per DSA layer, per token, K is `kv_heads × head_dim` = 1 × 256 fp8_e4m3 bytes,
  and V is the same. That totals 512 B/token/layer. No scales are stored.
- **Attention over a chunk at positions `[p0, p0+n)`:**
  1. Append that chunk's K/V and indexer rows for the layer.
  2. Call `view(layer, slot, {0, p0+n})` and attend causally, so query p sees keys ≤ p.

### 2.3 DSA indexer-K cache (consumed by the DSA selection kernel)

| Plane | Per token, per DSA layer | Layout |
|---|---|---|
| key | `k_heads × head_dim` fp8_e4m3 bytes (default 1 × 128) | head-major `[k_heads][head_dim]` |
| scale | `k_heads` fp32 | one dequant scale per key head (one per 128 block) |

- **Dequant:** `key_f32[h][d] = fp8_to_f32(key[h·head_dim + d]) · scale[h]`.
- **Why k_heads defaults to 1.** In the DeepSeek-V3.2 reading of DSA, the README's "4 indexer
  heads × 128" are *query* heads sharing one key. If the checkpoint's indexer `wk` emits 4 key
  heads, set `k_heads = 4`. That has been tested. Nothing else changes.
- **Selection.** A query at position p scores `view(layer, slot, {0, len})` rows `[0, p]` and
  takes the top 2048. Those positions index the `KVCache` rows of the same (layer, slot).
- **Cursors.** The indexer cursor is independent of the KV cursor. The orchestrator appends and
  truncates both together.

### 2.4 GDP recurrent state (`GdpStateStore`)

Shapes are those in `kernels/gdp`: H=24, DK=128, DV=64, NH=3, KCONV=4. Only the location of the
state is fixed here; the math is not duplicated. All values are fp32. One (slot, layer) block:

| Region | Shape | Byte offset | Bytes |
|---|---|---|---|
| S | `[H, DK, DV]` | 0 | 786,432 |
| conv_q | `[KCONV-1, H·DK]` = 3 × 3072 | 786,432 | 36,864 |
| conv_k | `[KCONV-1, NH·H·DK]` = 3 × 9216 | 823,296 | 110,592 |
| conv_v | `[KCONV-1, NH·H·DV]` = 3 × 4608 | 933,888 | 55,296 |
| **block** | | | **989,184** (already a multiple of 256) |

- The conv rows are the previous KCONV−1 *inputs*, oldest first. This is the `cs` of
  `gdp_conv_silu` and the `conv_state` of `gdp_ref.causal_conv1d_silu`. conv_k and conv_v use
  the native head-major `(h n d)` channel order.
- `layer_stride` is the block size rounded to 256 B. `slot_stride` is rounded to 16 KiB. For 32
  layers that is **31,653,888 B (30.2 MiB) per sequence**, and every slot is page-aligned.
- `reset(slot)` zeroes the slot, which is the sequence-start state.
  `copy(src, dst)` is a whole-slot snapshot or restore. Allocate the scratch slots in `n_slots`,
  for example 2 × batch.

### 2.5 Capacity accounting

`cache_budget(CacheDims, ctx, batch)` returns `{kv, indexer, gdp, total()}` in bytes. It is exact
arithmetic and excludes page rounding, which is under 16 KiB per (plane, layer).
`kContextLadder[]` holds the design-notes table verbatim. The test checks that
`cache_budget` matches what the stores actually reserve.

### 2.6 Sampler

- **Pipeline.** Parameters are `SamplerParams{temperature=1.0, top_p=1.0, min_p=0.005}`. The order
  is vLLM v1's: temperature, then min_p (`e_i ≥ min_p·e_max`, inclusive), then top_p (the shortest
  prefix in probability-descending, id-ascending order reaching `top_p·mass`), then renormalise.
- **Greedy.** `T = 0` is greedy; ties go to the lowest id.
- **Invalid input.** NaN or +inf logits throw. A -inf logit means the token is banned.
- **Output.** `sampler_probs()` writes the dense processed distribution. MTP consumes it as p and q.
- **Draw.** `sample_from_probs(probs, u)` is an inverse CDF in token-id order.
  `Sampler::sample` uses exactly one `Rng::uniform()`. The `Rng` is xoshiro256** seeded through
  splitmix64, pinned by known-answer values from an independent Python implementation. It uses no
  `std::` distributions, so draws are identical across standard libraries.
- **Float underflow.** Probabilities below the smallest float denormal (~1.4e-45) round to 0 and
  are never sampled. This is documented and was found by the reference test at T ≈ 0.013.

### 2.7 MTP speculative verify

- **Step.**
  1. The provider drafts `n ≤ 3` tokens d_i, each sampled from its processed q_i.
  2. One target forward over `[seq.back(), d_1..d_n]` gives p_1..p_{n+1}.
  3. Accept d_i iff `u_i < min(1, p_i(d_i)/q_i(d_i))`.
  4. On the first reject, draw from `norm(max(0, p_i − q_i))`, falling back to p_i if that
     residual is zero. If every draft is accepted, draw a bonus token from p_{n+1}.
  5. The step emits k+1 tokens.
- **Greedy** reduces to argmax matching without any special case.
- **Randomness contract.** One uniform per examined draft, plus exactly one for the correction or
  bonus draw. This makes decisions reproducible exactly, and the brute-force reference relies on it.
- **Interfaces.** `DraftProvider::propose/commit`, `TargetVerifier::verify/commit`, and
  `MtpDecoder::step(seq)`, which returns the number of tokens appended.
- **Stats.** `MtpStats` records steps, drafted, accepted, emitted, all-accept steps and
  zero-accept steps. It also has per-depth examined and accepted counts and a histogram of k.
  From those it derives `acceptance_rate()`, `tokens_per_step()` and `acceptance_at(i)`.
- **Cache rollback contract.** This is what the orchestrator must do; the integration test is
  the executable spec.
  - **Invariant:** with committed length L, the caches hold L−1 rows. The last token has not
    been forwarded.
  - **Verify** appends n+1 rows at positions L−1..L−1+n.
  - **With k drafts accepted:** call `kv.truncate(slot, L+k)` and `indexer.truncate(slot, L+k)`.
  - **GDP:** `copy(slot, scratch)` before verify. If k < n, call `copy(scratch, slot)` and
    re-advance over `seq[L−1], d_1..d_k`. If k = n, keep the state.
  - **The MTP head's own KV** follows the same rule via `DraftProvider::commit`.

## 3. Test results (verbatim)

`make -f tests/kvsam.mk test-kvsam` (clean build, absolute paths shortened to `.`):

```
c++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -I./src -O2 ./src/core/kvcache.cpp ./src/core/sampler.cpp ./src/core/mtp.cpp ./tests/test_kvsam.cpp -o ./build/test_kvsam
./build/test_kvsam
== kvcache ==
[PASS] KV append/view roundtrip T=1                                        0.04 ms
[PASS] KV append/view roundtrip T=1024                                     1.30 ms
[PASS] KV append/view roundtrip T=8192                                     9.94 ms
[PASS] KV chunked prefill == single append (T=1,1024,8192)                 6.84 ms
[PASS] KV slot isolation (interleave, overflow, truncate, reset)           0.51 ms
[PASS] KV cursor semantics, bounds errors, page alignment                  0.19 ms
[PASS] indexer cache roundtrip/chunked/isolation (k_heads 1,4)             2.21 ms
[PASS] GDP state layout contract + snapshot/restore/reset                  0.08 ms
    ctx       KV GB   notes GB   delta indexer GB    GDP MB   total GB arena(notes) arena(exact)
    32K       0.671       0.65    3.2%      0.173      31.7      0.876         40.0         39.5
    128K      2.684       2.60    3.2%      0.692      31.7      3.408         38.0         36.9
    512K     10.737      10.50    2.3%      2.768      31.7     13.537         30.0         26.8
    1M       21.475      21.00    2.3%      5.536      31.7     27.043         20.0         13.3
    (8-DSA census reading @1M: KV 4.295 GB, indexer 1.107 GB)
[PASS] capacity accounting vs design-notes ladder                          0.01 ms
== sampler ==
[PASS] Rng xoshiro256** known-answer (python reference)                    0.21 ms
[PASS] sampler determinism (V=262144 + small V, reseed)                   76.77 ms
    uniform-random logits (defaults)   N=200000  max |z| = 1.66
    peaked, min_p=0                    N=200000  max |z| = 2.63
    tied maxima (defaults)             N=200000  max |z| = 1.22
    all-equal                          N=200000  max |z| = 0.81
    processed distribution == reference: 200/200 random (T, top_p, min_p) cases
    temperature 2.0                    N=200000  max |z| = 1.40
    top_p 0.8 + T 0.7                  N=200000  max |z| = 0.49
[PASS] sampler distributions (uniform/peaked/tied/equal/single)           58.78 ms
== mtp ==
    200/200 match  (all-accept 68, all-reject 108, partial 14, no-draft 10)
[PASS] speculative_verify == brute force (200 synthetic steps)             0.30 ms
    200/200 sequences identical to brute force (tokens + all stats counters)
    mean acceptance noise 0.3  0.850
    mean acceptance noise 1.5  0.504
    mean acceptance noise 5.0  0.189
    mean acceptance identical  1.000
    mean acceptance disjoint   0.000
    aggregate: 5051 steps, 15153 drafted, 4662 accepted, 1.923 tok/step
[PASS] MtpDecoder == brute-force loop (200 sequences) + stats             17.30 ms
[PASS] MtpStats counters (hand-computed)                                   0.00 ms
    first token vs p_1: max |z| = 1.47;  depth-1 acceptance 0.4974 vs sum min(p,q) = 0.5000
[PASS] speculative output distribution == target (statistical)            12.39 ms
    20/20 decodes: KV + indexer rows and GDP state == sequential prefill of the accepted sequence (3759 rejected draft rows rolled back)
[PASS] decode loop + KV/indexer truncate + GDP snapshot rollback          15.27 ms
17/17 tests passed, 18585 checks, 0 failed
```

`make -f tests/kvsam.mk test-kvsam-san` (ASan + UBSan + float-divide-by-zero, `-fno-sanitize-recover=all`).
The indented detail lines are identical to the run above and are omitted here:

```
c++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror -I./src -O1 -g -fno-omit-frame-pointer \
	  -fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all \
	  ./src/core/kvcache.cpp ./src/core/sampler.cpp ./src/core/mtp.cpp ./tests/test_kvsam.cpp -o ./build/test_kvsam_san
ASAN_OPTIONS=abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ./build/test_kvsam_san
== kvcache ==
[PASS] KV append/view roundtrip T=1                                        0.24 ms
[PASS] KV append/view roundtrip T=1024                                     9.05 ms
[PASS] KV append/view roundtrip T=8192                                    49.65 ms
[PASS] KV chunked prefill == single append (T=1,1024,8192)                16.95 ms
[PASS] KV slot isolation (interleave, overflow, truncate, reset)           1.96 ms
[PASS] KV cursor semantics, bounds errors, page alignment                  0.29 ms
[PASS] indexer cache roundtrip/chunked/isolation (k_heads 1,4)            10.82 ms
[PASS] GDP state layout contract + snapshot/restore/reset                  0.13 ms
[PASS] capacity accounting vs design-notes ladder                          0.04 ms
== sampler ==
[PASS] Rng xoshiro256** known-answer (python reference)                    0.26 ms
[PASS] sampler determinism (V=262144 + small V, reseed)                  243.54 ms
[PASS] sampler distributions (uniform/peaked/tied/equal/single)          120.75 ms
== mtp ==
[PASS] speculative_verify == brute force (200 synthetic steps)             0.96 ms
[PASS] MtpDecoder == brute-force loop (200 sequences) + stats             58.48 ms
[PASS] MtpStats counters (hand-computed)                                   0.00 ms
[PASS] speculative output distribution == target (statistical)            20.80 ms
[PASS] decode loop + KV/indexer truncate + GDP snapshot rollback          57.12 ms
17/17 tests passed, 18585 checks, 0 failed
```

### Mutation check (run by hand on /tmp copies, not committed)

| Mutant | Caught by |
|---|---|
| residual := p (no `max(0, p−q)`) | verify vs brute force, decoder vs brute force, statistical |
| stats "examined" off by one | decoder stats, hand-computed stats |
| `truncate` is a no-op | KV slot/cursor, indexer, cache-rollback integration |
| GDP `copy` is a no-op | GDP state test, cache-rollback integration |
| top_p tie-break reversed | sampler distributions (tied top_p case) |
| bonus drawn from p_n instead of p_{n+1} | verify vs brute force, decoder vs brute force |
| min_p disabled | sampler determinism (reference match), sampler distributions |

## 4. How the brute-force MTP check is "exact"

- **The reference is independent in structure.** `bf_verify` / `bf_decode` in the test use
  std::vector distributions and an explicit residual vector. Their inverse CDF is a linear scan
  that sums only positive entries. Their stats are counted directly in the loop.
- **It shares the numeric definitions the contract fixes:** the ratio form `u < min(1, p/q)`, the
  float residual `p − q`, double accumulation and the uniform order. That is why the decisions,
  the emitted tokens, every `MtpStats` counter and even the final RNG state are compared
  bit-for-bit. The 200 single-step cases cover:
  - all-accept (q = p): 68
  - all-reject (p(d) = 0): 108
  - partial: 14
  - n = 0: 10
  - greedy one-hot cases
- **The 200 decode sequences** span five regimes: three noise levels, identical (acceptance 1.0)
  and disjoint (acceptance 0.0). They also cover greedy and top_p 0.9 variants.
- **Correctness beyond agreement with the reference** is covered by the statistical test. The
  first emitted token is distributed as p_1, and the depth-1 acceptance equals Σ min(p, q).

## 5. Gaps and assumptions

- **Indexer format.** The format (1 key head, fp32 scale per 128 block) is the DeepSeek-V3.2
  reading. It has not been checked against this checkpoint, because the manifest and weights are
  off-limits on this box. If the scale is ue8m0 (1 B) or the key has 4 heads, change `k_heads` or
  the scale plane width. The budget moves accordingly.
- **No per-token KV scales.** The design notes budget 512 B/token/layer with no scales. If the
  checkpoint's fp8 KV needs scales, add a plane. `detail::PlaneStore` takes N planes.
- **DSA layer count, 40 vs 8:** see §1.3. This is a configuration question, but it blocks the
  scheduler.
- **The sampler runs on the CPU in double.** It takes at most about 1 ms per sample at V = 262,144
  (the whole determinism test, 72 full-vocab samples plus a reference pass, runs in 77 ms). That is fine next to 20–67 ms/token decode. A GPU top-k/min_p
  pre-filter would make it close to free later. The top_p sort runs only when top_p < 1, which
  is not the model-card default.
- **GDP rollback copies 31.6 MB per step.** Removing it needs a kernel change: write intermediate
  states at the ≤4 verify positions, then commit picks one.
- **`truncate` does not release pages,** for example with `madvise(MADV_FREE)`. Rolled-back rows
  are just overwritten. A finished long sequence keeps its pages committed until it is
  `reset` and reused, or the store is destroyed.
- **No slot allocator.** Slots are indices that the orchestrator owns. Prefix sharing and forking
  between slots are not implemented; GDP `copy` would serve as fork for the state, and KV would
  need a row copy.
- **The MTP head is not modeled beyond its interface:** its KV budget is in §1.4.
  `DraftProvider::propose` assumes the head drafts autoregressively from its own previous draft.
  That needs checking against the reference implementation's MTP chaining, which may use the
  hidden state of the previous depth.
- **LeakSanitizer is unavailable** with Apple clang on arm64 macOS, so `detect_leaks` is not set.
  ASan and UBSan run fully. The stores own their mmaps with RAII.
