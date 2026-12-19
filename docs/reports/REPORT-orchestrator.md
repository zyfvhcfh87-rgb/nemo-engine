# REPORT: decode orchestrator (branch `orchestrator`)

This branch connects the components that already exist into one prefill, decode and verify loop:
- WeightStore
- the layer schedule
- router and arena
- KV, indexer and GDP caches
- sampler and MTP
- chat template and tokenizer

The forward pass calls the CPU reference ops and contains no new math. The Metal kernels are **not** called yet (see Gaps).

**Memory constraint.** Nothing here opens, maps or reads any real weights, manifest, params.json or tekken.json. Every test runs on a **synthetic mini-model** written by `tests/orch_synth.hpp`. That model uses the real native layout:
- `dense.bin` (3.4 MB), `experts.bin` (1.0 MB), `manifest.json` and `params.json`;
- the real 72-character `hybrid_layer_pattern`;
- the same 44 materialized layer ids;
- MXFP4 experts.

All of it is written under `build/orch/`.

```
tests/run_orchestrator.sh            # -O2 build+run, then ASan+UBSan build+run (exit 0 = all pass)
tests/run_orchestrator.sh opt|san    # one variant
```
The root Makefile is untouched. To wire it up at merge, add `test-orchestrator: ; tests/run_orchestrator.sh`.

## 1. Deliverables

| file | what |
|---|---|
| `src/core/schedule.{hpp,cpp}` | The fork's `hybrid_layer_pattern` parser (72 sublayers → 40 blocks). It builds the schedule **from manifest presence** and reconciles it against the pattern. It also expands `dsa.sharing` into indexer ownership or reuse. |
| `src/core/model.{hpp,cpp}` | `ModelParams` (fork key names), `EngineConfig`, `NemoModel` (`prefill` / `decode_step` / `truncate` / GDP snapshot / `mtp_step`) and `MtpSession`, which implements both `mtp.hpp` roles. |
| `src/core/cpu_ops.{hpp,cpp}` | C++ ports of the Python reference ops at arbitrary dims: GDP token step, DSA KV/indexer encode, scores, top-k, sparse MQA, MXFP4 expert, clamped-ReLU² FFN, wide-residual read/write, norms. |
| `src/core/chat_template.{hpp,cpp}` | Mistral v5 chat template (mistral-common V15 encoder, the one the vLLM fork delegates to). File:line citations are in the header. |
| `tests/orch_synth.hpp` | Synthetic model writer (native layout + manifest + params) and a synthetic tekken.json with V = 2048. |
| `tests/test_orchestrator.cpp`, `tests/run_orchestrator.sh` | 12 tests and 186 checks, run in both the -O2 and the ASan+UBSan build. |

## 2. Wiring diagram

```
            chat::ChatTemplate (MC V15)        NemoTokenizer (tekken)
 Request ──► encode() ──► ids (+ image placeholders) ◄── special ids <s>=1 </s>=2 [INST]=3 ...
                              │
                              ▼
 ┌────────────────────────── NemoModel ──────────────────────────────────────────────────┐
 │ load: WeightStore ─► ManifestCensus ─► schedule_from_manifest ─► reconcile(pattern)   │
 │       params.json ─► ModelParams        (throws if strict and manifest ≠ pattern)     │
 │       bind_weights (every dense tensor must have a consumer: unconsumed_tensors()==∅) │
 │       KVCache[8 DSA × slots] IndexerCache[n_indexer × slots] GdpStateStore[32 × 2·slots]│
 │       ExpertArena(budget, PreadReader | ThreadedPreadReader on experts.bin)          │
 │                                                                                       │
 │ prefill(tokens, slot): chunk_ranges(prefill_chunk) ─► forward(chunk) per chunk        │
 │ decode_step(slot, tok): forward(1 token)                                              │
 │ forward(chunk @ pos p0):                                                              │
 │   embed ─► S fp32 streams                                                             │
 │   for block in schedule (40):                                                         │
 │     x_in = attention_norm(read_ac)        sc = shortcut_pre_norm(read_sc)  [MoE only] │
 │     GDP: proj ─► gdp_core_token ×n ─► GdpStateStore(slot, gdp_slot)                   │
 │     DSA: wq/wk/wv ─► KVCache.reserve+encode [codes|scales]                            │
 │          indexer (own, or reuse index_source's top-k) ─► IndexerCache ─► top-k       │
 │          sparse_mqa over KVCache.view(0..p0+n) ─► wo                                  │
 │     write_ac                                                                          │
 │     FFN dense: w2·act(w1·x_ffn)                                                       │
 │     FFN MoE:   router(gate·sc) ─► top-k ─► down_proj(sc)                              │
 │                ├─► predict next MoE layer's ids ─► arena.prefetch(N+1)  ┐ async IO    │
 │                └─► for e ascending: arena.fetch(N,e,pin) ─► expert ─► release   ◄─┘   │
 │                ─► up_proj(norm(Σ w·routed_scale·E)) + shared(x_ffn)                  │
 │     write_fc                                                                          │
 │   logits = output · norm(read_readout)                                                │
 │                                                                                       │
 │ mtp_step(slot, h, tok): mtp_linear[embed;h] ─► DSA block (own 1-layer KV + indexer)   │
 │                         ─► FFN/MoE (arena layer 72) ─► mtp_norm ─► shared output head │
 └───────────────────────────────────────────────────────────────────────────────────────┘
                              │ logits
                              ▼
   Sampler (temperature/top_p/min_p, xoshiro Rng)        or
   MtpDecoder(draft = MtpSession::Draft, target = MtpSession::Target)
     propose: MTP chain (depth 3)   verify: forward [last, d1..dn] with GDP snapshot
     commit:  all accepted ─► KV/indexer truncate to L+k
              partial      ─► truncate, restore GDP, re-forward k+1 tokens
              Draft.commit ─► MTP KV truncate + append rows from the true trunk hiddens
```

### Layer reality, as the code sees it

The 72 declared layers are sublayers. 44 ids have tensors and form 40 blocks:
- 32 GDP mixers;
- 8 DSA mixers at 5, 12, 21, 30, 39, 48, 57, 64;
- 28 MoE FFNs, whose tensors sit under the **mixer** id, so the 28 `E` ids are empty;
- 4 dense FFNs at their own ids 1, 3, 69, 71 (`ffn.ffn.w1/w2`);
- 8 GDP blocks with no FFN (4, 11, 20, 29, 38, 47, 56, 63).

The schedule's roles string, rebuilt only from which manifest tensors are present, equals the pattern character for character.

The KV cache gets **8** DSA layers from config, through `make_cache_dims(schedule, params)`. That is 8 × 512 B = **4,096 B/token**.

## 3. Pipelining decisions

1. **Next-layer prefetch, issued as early as possible.** As soon as MoE layer N's router has run, the orchestrator applies layer **N+1's** gate and bias to N's shortcut input (`sc`) and calls `arena.prefetch(N+1, union of predicted ids)`. Only then does it compute N's experts. With `io_threads > 0` the reads overlap N's compute.
   - `sc` is the closest available proxy, since N+1's real input does not exist yet.
   - On the synthetic model, 41% of issued prefetches later hit. Random weights make this a floor, not an estimate.
   - The test checks that **prefetch(N+1) comes strictly before fetch(N+1) for all 27 successor MoE layers in every forward**. The first MoE layer has no predecessor, so it gets only a fetch.
2. **Expert-major compute with one pin.** Within a chunk, each used expert is fetched once, pinned, applied to every token that selected it, and released.
   - At most one slot is ever pinned, so a prefetch can never evict an expert in use.
   - The arena can run with a tiny budget. The tests use 40 slots for 464 experts and force thousands of evictions.
3. **Fixed accumulation order.** Expert outputs are summed per token in ascending expert id. So chunk size and batch makeup change no bit of the output; the golden test proves this across chunk sizes 1/5/8/64.
4. **Prefetch is IO scheduling only.** With prefetch off, the logits are bitwise identical (tested). With 3 IO threads (`ThreadedPreadReader`) they are bitwise identical to the synchronous reader (tested).
5. **Chunked prefill** uses `chunk_ranges(EngineConfig::prefill_chunk)`.
   - The model runs layer-major within a chunk.
   - GDP state carries across chunks.
   - DSA appends the chunk's KV and indexer rows, then attends causally over the cached prefix.
6. **MTP rollback.** GDP state can't be truncated, so verify takes a snapshot first (snapshot slot = `slot + n_slots`, which is why the store has 2× slots). On a partial accept it restores the snapshot and re-forwards the k+1 valid tokens. KV and indexer are simply truncated.
   - The test checks that after speculative decode, the KV, indexer and GDP bytes equal a fresh prefill of the committed sequence. It does this both with oracle drafts (all-accept and partial paths) and under sampling.
7. **MTP rows always use true inputs.** After a commit, the MTP KV is cut back to L-1 rows and re-extended from the **verified** trunk hiddens. So every kept MTP row was computed from real (h, token) pairs, never from a speculative chain.

## 4. Interface frictions (named; the parent merges the fixes)

I edited no component. Where a contract blocked me, I wrote the smallest adapter inside the new files; each is marked **[adapter]**.

| # | name | friction | suggested fix |
|---|---|---|---|
| F1 | `params-not-in-manifest` | `manifest.json` has no model config, and `converter/convert.py` does not copy `params.json`. | **[adapter]** The model reads `<weights_dir>/params.json`. Have the converter copy it, or embed it in the manifest. |
| F2 | `dsa-kv-row-vs-kvcache-planes` | The DSA kernels and ref use one **528 B** row per token per layer, `[K e4m3×256 \| V e4m3×256 \| 4 fp32 scales]`. `KVCache` has 2 planes (K, V) of `head_dim` bytes and **no room for scales**. | **[adapter]** Each plane row is `[codes \| scales]`: 256+8 = 264 B (132 B in the mini model). The Metal `dsa_kv_append` / `dsa_sparse_mqa` still assume the interleaved 528 B row. Pick one layout: either give KVCache a `row_bytes` / scale-plane option, or change the kernels to the split layout. |
| F3 | `indexer-row-layout` | Same issue for the indexer: the kernel row is 132 B `[k fp8×128 \| scale]`, while `IndexerCache` uses separate key and scale planes. | **[adapter]** Use the planes as they are (key plane + fp32 scale plane), with the ref reading the two pointers. The kernel needs a 2-pointer variant. |
| F4 | `stale-kv-ladder` | `kvcache.hpp` `kContextLadder` and the `CacheDims` default (`dsa_layers = 40`) still give the superseded 40-layer table (1M KV = 21.0 GB). | Replace both with 8 layers. `make_cache_dims()` here already derives 8 from the schedule. |
| F5 | `ladder-128k-rounding` | design-notes gives 128K = 0.52 GB. Exact 8×512×131072 = 0.537 GB; 0.52 only comes out at 4,000 B/token. The 1M row (4.3) uses 4,096. | Fix the doc row to 0.54. The test allows ±3.5% and prints the delta. |
| F6 | `cachedims-indexer-sharing` | `CacheDims` charges an indexer on every DSA layer and has no field for MTP KV. With `dsa.sharing`, only `full` blocks own an indexer. | Add `indexer_layers` and `mtp_layers` to `CacheDims`. **[adapter]** `NemoModel` sizes `IndexerCache` from `schedule.n_indexer`. |
| F7 | `mtp-commit-signature-clash` | `DraftProvider::commit` and `TargetVerifier::commit` have the same signature, so one class can't implement both roles. | **[adapter]** `MtpSession::draft()` and `target()` are separate inner objects. Rename one, e.g. `on_commit_draft`. |
| F8 | `arena-raw-spans` | `ExpertArena::fetch` returns one raw span. The split into w1 / w1_scale / w2 / w2_scale is not part of its contract. | **[adapter]** `ExpertLayout` derives the offsets once from the manifest entries of expert 0. The arena (or the manifest's `expert_ranges`) should carry the part offsets. |
| F9 | `weightstore-no-paths` | `WeightStore` exposes neither its file paths nor its fds, so the arena reader can't share them. | **[adapter]** The reader opens `weights_dir/experts.bin` itself. |
| F10 | `tokenizer-ignores-config-sections` | `NemoTokenizer` ignores tekken.json's `image` and `model_settings_builder` sections, so the reasoning-effort default, the allowed efforts and the image patch/merge settings are not available. | **[adapter]** `chat::TemplateConfig` takes them from the caller. Expose these sections in the tokenizer. |
| F11 | `gdp-ref-module-constants` | `kernels/gdp/gdp_ref.py` uses module-level dims and can't run at mini dims. | Ported to `cpu_ops` with explicit `GdpDims`. Parameterize the Python ref. |
| F12 | `converter-mtp-layer-72` | The converter hard-codes `"72"` as the MTP `expert_ranges` key. | The census mirrors it (`mtp_expert_layer = 72`, `schedule.cpp:94`), so both sides must change together. Derive it from `n_layers` in both places. |
| F13 | `router-gate-bf16-only` | `router::router_logits` accepts only BF16 gates. The real DSA projections are FP8 with `qscale_weight`, and the reference `matvec` doesn't handle them. | Gap: the FP8 projections are not supported yet (only BF16/F32 matvec). |
| F14 | `gdp-decay-lower-bound` | `gdp.decay.lower_bound` is parsed but no reference op applies it. | The model adds a schedule note when it is set. Specify it in gdp_ref and the kernels. |
| F15 | `mtp-kv-unbudgeted` | The MTP head has its own DSA KV and indexer (1 layer), which no budget accounts for. | Add it to `CacheDims` (see F6): +528+132 B/token. |
| F16 | `pattern-vs-manifest-authority` | When the pattern and the manifest disagree, nothing said which one wins. | Decided: **manifest presence wins**. `strict_pattern` (on by default) throws; when lenient, the mismatch is recorded in `schedule.notes`. |

## 5. Tests (`tests/test_orchestrator.cpp`)

1. **Pattern parse.** The fork's rules (`layer_pattern.py`) give 40 blocks: 32 GDP + 8 DSA at the listed ids, dense FFN at 1/3/69/71, no FFN at 4/11/…/63. Malformed patterns and sharing lists throw.
2. **Manifest census and schedule.**
   - The census matches design-notes §1: 44 ids with tensors, 28 empty, 32 conv, 28 gates.
   - The roles string equals `hybrid_layer_pattern`, and `reconcile` returns nothing.
   - Negative controls are detected: a mutated pattern, swapped characters, an extra FFN, and an unknown tensor (throws, or is noted when lenient).
3. **dsa.sharing.** Four `full` blocks own an indexer; the `shared` and `off` blocks reuse the preceding indexer's top-k. A shared first DSA block throws.
4. **KV accounting.** 4,096 B/token, checked against the design-notes ladder at 32K/128K/512K/1M and the declared `max_seq_len`. The mini model's caches reserve exactly the accounted bytes, up to page rounding.
5. **End to end.** A 21-token chunked prefill plus 10 greedy decode steps.
   - All logits are finite.
   - Positions and KV/indexer lengths are consistent.
   - Slots are isolated.
   - Every dense tensor has a consumer.
6. **Golden.** A reference orchestration written in the test calls the per-op components directly over the whole sequence, with no caches, arena, chunking or slots and with names re-derived. Its greedy transcript is reproduced **bitwise, logits included, at every step** for prefill chunks 1/5/8/64. This is self-consistency, not a cross-implementation check.
7. The same golden check with `dsa.sharing` reuse.
8. **Arena.**
   - Prefetch(N+1) comes before fetch(N+1) in every forward.
   - Prefetch hits happen, evictions happen, nothing is exhausted, and `check_invariants` is clean.
   - The async reader and prefetch-off runs give bitwise-identical logits.
9. **Sampler + MTP.**
   - Greedy MTP self-speculation equals the golden transcript.
   - Oracle drafts cover both the all-accept and the partial-accept paths, and the caches afterwards equal a fresh prefill.
   - Sampled MTP with the same seeds gives an identical sequence and stats; a different seed gives a different sequence.
   - Under sampling, the caches also equal a fresh prefill.
10. **Chat template.** Expected strings ported from mistral-common's `test_v15`:
    - system / multi-turn / prefix rstrip;
    - 4×4 image grid at patch 2;
    - real-config grids 1024×768 → 37×28, 3000×1000 → 55×19, and 3080×57 → height 1 (round half to even);
    - tools with tool results re-sorted;
    - `json_schema` key order;
    - think kept in history, and an unclosed think;
    - user-message merging with `\n\n`;
    - no settings block when there is no default;
    - a literal `[INST]` in text stays plain text.
11. **Chat to decode.** Template → ids → prefill → sampled decode → detokenize, with the synthetic tokenizer.
12. **Contract errors.** Pattern mismatch (strict and lenient), `n_layers` ≠ pattern length, MoE dims ≠ manifest, `n_kv_heads` ≠ 1, capacity overflow, an out-of-range token, a bad slot.

### Mutation check: are the tests sensitive?

I applied each mutation to `model.cpp` by hand, ran the tests, and restored the file.

| mutation | caught by |
|---|---|
| M1: no GDP restore on partial accept | sampler + MTP (6 checks) |
| M2: prefetch the current layer instead of N+1 | arena ordering (2 checks) |
| M3: `routed_scale` dropped | golden ×2, MTP (27 checks) |
| M4: indexer top-k excludes self (causal bound off by one) | golden ×2, MTP (27 checks) |
| M5: sparse MQA uses the chunk start as the query position | golden at chunks 5/8/64 (chunk 1 correctly unaffected), MTP |

## 6. Verbatim test output

Apple M5 Max, Apple clang 21.0.0, `tests/run_orchestrator.sh all`, exit 0:

```
== build test_orchestrator
== run test_orchestrator
synthetic mini-model: 2934 tensors, dense.bin 3380800 B, experts.bin 1009664 B (dim 64, vocab 2048, 72 sublayers)
    pattern: 72 sublayers -> 40 blocks (32 GDP + 8 DSA); FFN: 28 MoE, 4 dense, 8 none
[PASS] schedule: fork pattern parse (72 sublayers -> 40 blocks)         0.2 ms
    manifest: 44/72 ids with tensors (32 GDP, 8 DSA @5,12,..,64, 4 dense-FFN @1,3,69,71), 28 empty 'E' ids
    schedule roles: M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
    mutated pattern (69 '-' -> 'E') detected: block 38: FFN kind differs (pattern 'E')
[PASS] schedule: manifest presence == hybrid_layer_pattern              3.8 ms
    sharing: 4 indexer blocks (@5,21,39,57), 4 reuse blocks read the preceding indexer's top-k
[PASS] schedule: dsa.sharing indexer reuse                              3.0 ms
    ctx        KV GB  notes GB   delta | KV+scales GB  indexer GB    GDP MB  total GB
    32K        0.134      0.13   +3.2% |        0.138       0.035      31.7     0.205
    128K       0.537      0.52   +3.2% |        0.554       0.138      31.7     0.724
    512K       2.147      2.10   +2.3% |        2.215       0.554      31.7     2.800
    1M         4.295      4.30   -0.1% |        4.429       1.107      31.7     5.568
    declared max_seq_len 1048576: KV 4.295 GB (8 DSA layers); 40-layer reading would be 21.47 GB
    note: kvcache.hpp kContextLadder still holds the superseded 40-layer table (1M KV 21.0 GB)
    mini caches: KV 1310720 B reserved vs 1081344 exact; indexer 262144 vs 147456; GDP 458752 (2 x 2 slots)
[PASS] KV accounting: 8 DSA layers vs design-notes ladder               3.3 ms
    prompt 21 tok (chunks of 8) + 10 greedy decode steps; generated: 238 971 1095 1838 44 650 75 1300 1611 781
    arena: 40 slots, hits 1247 misses 948, prefetch issued 2124 / hit 1247, evictions 3032
[PASS] end-to-end prefill + decode (synthetic mini-model)              22.5 ms
    [all-indexer] prefill chunk  1: 12/12 steps bitwise == reference, transcript identical
    [all-indexer] prefill chunk  5: 12/12 steps bitwise == reference, transcript identical
    [all-indexer] prefill chunk  8: 12/12 steps bitwise == reference, transcript identical
    [all-indexer] prefill chunk 64: 12/12 steps bitwise == reference, transcript identical
    [all-indexer] golden: 1147 1312 1886 1047 650 472 766 241 63 1557 1779 1627
[PASS] greedy decode == golden from reference components              253.2 ms
    [dsa.sharing] prefill chunk  1: 12/12 steps bitwise == reference, transcript identical
    [dsa.sharing] prefill chunk  5: 12/12 steps bitwise == reference, transcript identical
    [dsa.sharing] prefill chunk  8: 12/12 steps bitwise == reference, transcript identical
    [dsa.sharing] prefill chunk 64: 12/12 steps bitwise == reference, transcript identical
    [dsa.sharing] golden: 146 203 828 2027 1188 1611 1708 1444 477 1748 905 1295
[PASS] golden with dsa.sharing reuse                                  247.1 ms
    sync reader, 40 slots: 9/9 forwards had prefetch(N+1) before fetch(N+1) for all 27 successor MoE layers
      hits 528 misses 797 | prefetch issued 1281, later hit 528 (41% of issued), resident 0, skipped 0 | evictions 2038
    async reader (3 IO threads): logits bitwise == sync over 9 forwards; prefetch issued 1281, hit 528
    prefetch off: logits identical (prefetch is pure IO scheduling); misses 1325 vs 797 with prefetch
[PASS] arena: prefetch(N+1) before fetch(N+1), async IO                54.9 ms
    greedy MTP: transcript == golden; 13 steps, acceptance 0.000, 1.00 tok/step, 13 GDP re-forwards
    oracle drafts: 4 steps, k-hist [0 1 0 3], 1 re-forwards; caches == fresh prefill of 29 tokens: yes
    sampled MTP (T=1, min_p=0.005): seed (41,42) twice -> identical 39 tokens; seed (41,43) differs; acceptance 0.070
[PASS] sampler + MTP: determinism, greedy == golden, rollback         583.5 ms
    8 template groups: MC v15 golden strings (system/multiturn/prefix, image grid, tools+results reorder,
    settings key order, think history, merging, no-settings, plain-text specials)
[PASS] chat template (Mistral v5 / tekken v15)                          0.7 ms
    prompt "<s>[SYSTEM_PROMPT]SYSTEM[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hello world[/INST]" (26 ids) -> sampled 8 ids -> 27 bytes of (synthetic-model) text
[PASS] chat -> tokens -> prefill -> sampled decode                     24.6 ms
    strict pattern mismatch throws; lenient keeps the manifest schedule + note:
      schedule: manifest disagrees with hybrid_layer_pattern:
  block 2: mixer kind differs
  sublayer 4: pattern '*' vs manifest role 'M' (gdp)
[PASS] params/manifest contract errors                                171.2 ms
12/12 tests passed, 186 checks, 0 failed
== build test_orchestrator_san
== run test_orchestrator_san
[... same detail lines as above, identical values ...]
[PASS] schedule: fork pattern parse (72 sublayers -> 40 blocks)         0.4 ms
[PASS] schedule: manifest presence == hybrid_layer_pattern             17.4 ms
[PASS] schedule: dsa.sharing indexer reuse                             15.3 ms
[PASS] KV accounting: 8 DSA layers vs design-notes ladder              17.4 ms
[PASS] end-to-end prefill + decode (synthetic mini-model)             114.4 ms
[PASS] greedy decode == golden from reference components             1340.0 ms
[PASS] golden with dsa.sharing reuse                                 1321.1 ms
[PASS] arena: prefetch(N+1) before fetch(N+1), async IO               257.4 ms
[PASS] sampler + MTP: determinism, greedy == golden, rollback        3043.1 ms
[PASS] chat template (Mistral v5 / tekken v15)                          3.0 ms
[PASS] chat -> tokens -> prefill -> sampled decode                    125.2 ms
[PASS] params/manifest contract errors                                824.1 ms
12/12 tests passed, 186 checks, 0 failed
```

The sanitizer run is built with `-fsanitize=address,undefined,float-divide-by-zero -fno-sanitize-recover=all`. Its golden transcripts, arena statistics and MTP numbers are identical to the -O2 run. Both builds use `-ffp-contract=off`.

## 7. Gaps and things not verified

- **Metal backend not wired.** The orchestrator runs on the CPU reference ops in `cpu_ops`, at the mini model's dims. Next step: a `Backend` seam per op, dispatching the existing kernels (`dsa_*`, `gdp_*`, `mxfp4_*`). It also needs F2/F3 settled first, because the kernels' KV row layout differs from KVCache's.
- **No real-model run.** Forbidden by the memory constraint. Real dims are used only in the accounting test. Real-size throughput, latency and memory are unmeasured.
- **FP8 projections (F13)** with `qscale_weight` are not supported by the reference matvec. The synthetic model uses BF16 throughout, except the MXFP4 experts.
- **MTP chaining is inferred.** Feeding the MTP head's own output hidden into the next depth step is an inference from `nvidia/mtp.py`; I found no fork code for depth > 1 decode. The synthetic MTP head's greedy acceptance is 0 (random weights), so the acceptance-heavy paths are covered by the oracle drafter (`k-hist [0 1 0 3]`). The real MTP `Draft::commit` with k > 0 runs only in the sampled test, guarded by the `mtp_len == L-2` invariant check in `propose`.
- **Chat template defaults unknown.** The real tekken.json was not read, so these are unknown:
  - the reasoning-effort default and allowed values;
  - the image patch/merge/max sizes;
  - special-token ranks 20–40, except `[THINK]`=34 and `[/THINK]`=35.

  The synthetic tokenizer assigns 32–37 to `[ARGS]`, `[CALL_ID]`, `[THINK]`, `[/THINK]`, `[MODEL_SETTINGS]` and `[/MODEL_SETTINGS]`. mistral-common was not installed locally, so the expected strings come from reading its source and its own `test_v15` expectations, not from running it.
- **GDP decay lower_bound (F14)** is not applied.
- **Prefetch predictor quality** on real weights is unknown; it depends on how well `sc` at layer N predicts layer N+1's routing.
- **No cross-slot batching.** Each forward covers one slot. The overload `prefill(prompts, slots)` runs the slots one after another, and no test calls it.
