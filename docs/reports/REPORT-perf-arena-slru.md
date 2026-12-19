# Scan-resistant expert-arena policy (SLRU) + offline trace simulator

Branch `perf-arena-slru` (base `main` 09ed57e), item 7a of the live-serve perf audit (P2-2: "SLRU arena + offline
trace simulator; ship only if the simulated miss reduction is ≥ 15 %"). Everything here is synthetic or offline.
No real weights were opened and no `nemo` binary was run.

**Bottom line.**
- `--arena-policy slru` works and is safe: outputs are bitwise identical, all invariants hold, and the default stays
  `lru`.
- On synthetic workloads fitted to the real 22–32 GiB bench curve, SLRU with protected share 0.67 cuts misses
  **2–12 %** (expert reads 2–13 %) in all 42 cells. That is **below the 15 % bar**. At 0.8 it sometimes clears 15 %
  (−15.6 %, 26 GiB) but regresses up to +20 % reads at 22 GiB.
- A broader, uncalibrated workload exposes a capacity cliff where SLRU is up to +67 % reads *worse*.
- **Recommendation: keep `lru` as the default.** The parent captures one real trace with the new `--arena-trace`
  (default LRU, so nothing changes) and replays it offline. Only if a policy clears ≥ 15 % on that real trace is it
  worth a live A/B (§7).

## 1. What was built

| Piece | Where |
|---|---|
| Policy abstraction: `ArenaPolicy {Lru, Slru}`, `ArenaConfig::policy`, `slru_protected` (0, 1) | `src/core/arena.hpp/.cpp` |
| Two lists under the existing `mu_`: `lru_` (the LRU list / SLRU probation) and `prot_` (SLRU protected). Per slot: `seg`, `used` | `arena.hpp` `Slot` |
| Counters `seg_promotions`, `seg_demotions` (0 under LRU); every existing counter keeps its meaning | `ArenaStats` |
| Introspection: `policy()`, `segment(l,e)`, `protected_slots()`, `protected_cap()`; `lru_order()` = eviction order | `arena.hpp` |
| Access trace: `ArenaConfig::trace_path` records every public arena call (8 B records, 32 B header) | `arena.hpp` `namespace arena_trace` |
| Trace IO + replay (shared by the simulator and the unit tests) | `tools/arena_trace_replay.hpp` |
| Offline simulator: replays a captured or synthetic trace through the **real** `ExpertArena` per policy × capacity, plus a Belady-MIN bound | `tools/arena_policy_sim.cpp` |
| Calibration of the synthetic routing to the real LRU bench curve | `tools/arena_sim_calibrate.py` |
| Build / check / report targets | `tests/arena_policy.mk` |
| Engine plumbing: `EngineConfig::arena_policy`, `arena_slru_protected` (0.67), `arena_trace` (3 lines in `model.cpp`) | `src/core/model.hpp/.cpp` |
| CLI: `--arena-policy lru\|slru`, `--arena-slru-protected F` (0.05–0.95), `--arena-trace FILE`; summary JSON `arena.policy/slru_protected/protected_cap/trace`, stats `seg_promotions/seg_demotions` | `src/app/engine_host.*`, `src/main.cpp` |
| Server config `model.advanced.arena_policy` (`lru\|slru`), `model.advanced.arena_slru_protected` (0.05–0.95): validation + emitter | `src/server/config.cpp`, `tests/test_serve.cpp` |
| GUI: `NemoConfig.Advanced.arenaPolicy/arenaSlruProtected`, JSON round trip, validation, argv flags for pre-P4 servers, Advanced tab picker + field, design table | `gui/Sources/NemoKit/*`, `Views/Advanced.swift`, `docs/design-gui-app.md` |

`model.cpp` only gains the three `ac.* = cfg_.*` lines. The policy needs no model hints: a "use" is a
`fetch`/`try_fetch`/wave hit, which the arena already sees.

## 2. Policy design

**LRU** (default) is byte-for-byte the old behavior. Everything lives in `lru_`, `prot_` stays empty, and a use is a
touch. All 29 pre-existing arena tests pass unchanged, and an LRU snapshot is byte-identical to v1 (record byte 13
stays 0).

**SLRU:**

| Event | LRU | SLRU |
|---|---|---|
| Demand miss (`fetch`, `try_fetch`, wave miss) | insert MRU | insert at **probation** MRU, `used=1` |
| `prefetch` / `request` / restore insert | insert MRU | probation MRU, `used=0` (not a use) |
| Demand hit (`fetch`, `try_fetch`, wave hit) | touch MRU | probation & `used=0` → `used=1`, probation MRU; probation & `used=1` → **promote** to protected MRU; protected → protected MRU |
| Prefetch / request of a resident key | touch MRU (+ gen guard) | MRU **within its segment** (+ gen guard); never promotes |
| Protected over cap (`floor(f·slots)`, ≤ slots−1) | — | protected LRU tail → probation MRU (`used` kept: one more use re-promotes) |
| Victim | LRU tail, skipping non-evictable | probation tail first, then protected tail; same skip rule |
| `end_layer` demote (unused prefetch) | → LRU end | → probation end (out of protected if ever there) |

- Non-evictable means not `Ready`, pinned, held (`waiters`), or loaded by this prefetch call (gen guard). These rules
  are unchanged and apply to both segments.
- Every operation is O(1) `std::list::splice` between lists, or the same tail scan as before.
- No new hot-path allocation: claims still allocate one list node, exactly as the LRU list did.

**Why "second use"?** Under the 29-layer cycle, an expert's next use is always at least one full cycle away (the
next token or chunk). A promotion therefore means "used in two different tokens/chunks". A correct prefetch
followed by its fetch is only one use. The constraint this creates is the whole story of §4: **probation must
hold one cycle's insertions** (misses + prefetch reads, about 1,300 slots per 64-token chunk at 22 GiB). Otherwise
new experts die before their second use.

**Snapshot compatibility (v1 format, no version bump).**
- Byte 13 of each 16 B record was reserved and is ignored by older readers.
- Under SLRU it is written as `0x80 | protected(0x01) | used(0x02)`.
- The body order is the eviction order: probation LRU→MRU, then protected LRU→MRU.
- Restore cases:
  - SLRU → SLRU: same segments and promotion state; a smaller arena truncates MRU-first, then rebalances.
  - SLRU → LRU: one list in eviction order.
  - LRU/legacy → SLRU: everything goes to probation, `used=1` unless prefetched-only.
  - The file is still all-or-nothing validated; older binaries read new snapshots unchanged.

**Trace.**
- With `--arena-trace FILE` every call is appended under `mu_` to a 1 MiB buffer, flushed on fill and at
  destruction.
- Cost when off: one branch per call. Size: about 12–15 MB per 8K-token cold prefill.
- A file cut short by a crash replays up to its last complete call.

## 3. Verification (synthetic only)

| Suite | Result |
|---|---|
| `make test-router` (router oracle golden + arena) | **37/37 tests, 1038 checks, 0 failed** (29 existing unchanged + 8 new) |
| `make test-router-san` (TSan, ASan+UBSan) | **37/37 each**, no reports |
| `tests/run_orchestrator.sh all` (opt + ASan/UBSan) | **21/21 each, 330 checks**. SLRU 0.25/0.67 at 40 slots and 0.5 at 240 slots: logits **bitwise == LRU** (sync; async + depth 2 + width 16 + demote). 240 slots: LRU 269 misses vs SLRU 232 (177 promotions, 57 demotions) |
| `tests/run_metal.sh all` (opt + san) | **25/25 each**. Metal waves path, SLRU 0.5 at 48/240 slots: greedy transcript **== LRU**, 307/351 promotions at 240 slots, invariants clean, no pins left |
| `make -f tests/serve.mk test-serve-bin` → `build/test_serve` (unit only; the HTTP part of `run_serve.sh` launches `nemo serve` and was not run) | **26 tests, 1296 checks, 0 failed**: new keys round-trip, `lru` default, bad values rejected |
| `make -f tests/diag.mk nemo` | compiles (`-Werror`); not run |
| `swift test` (gui, NemoKit) | **127 tests, 0 failures** (flag/key parity with the C++ sources); app target builds |
| `make -f tests/arena_policy.mk arena-sim-check` | trace file replay == in-memory replay; invariants clean in every replay |

New arena tests (`tests/test_router_arena.cpp`):
- Config validation and default `lru`.
- Promotion and eviction order, including protected overflow/demotion and re-promotion.
- Scan resistance: a hot set used twice, then 40 cold experts through 8 slots. Hot re-misses: LRU 4, SLRU 0.
- Pins, wave holds and Loading slots are never victims in either segment; all pinned → `exhausted`.
- Prefetch and `request()` are not uses; the `end_layer` demote → probation tail interaction.
- Snapshot segments: byte 13; SLRU→SLRU, SLRU→LRU, LRU→SLRU; restore into a smaller arena with rebalancing.
- A 3,000-op random fuzz × 6 configs (+ async reader, + LRU): exact bytes on every pointer, invariants after every
  op, same seed → identical counters and order.
- **Trace record → replay reproduces every counter and the final eviction order** (LRU and SLRU, synchronous
  reader).

## 4. Simulation results

### 4.1 Method

`arena_policy_sim` replays traces through the production `ExpertArena`. Slots are 64 B and a null reader completes
every read inline, so only the policy decides the counters.

The synthetic generator drives the arena the way `model.cpp`'s Metal waves path does:
- per MoE layer: retire the previous layer's pins → `wave_begin(union)` → `prefetch(next layer, predicted union)`
  → `wave_finish` → `end_layer`;
- 29 layers × 512 experts, top-10;
- 64-token prefill chunks, then 1-token decode;
- no cross-chunk prefetch for the first layer (as in the engine); demote on (the CLI default).

Routing is a per-layer active pool of experts with a global Zipf plus topic Zipfs (content types that switch and
get revisited), plus a lookahead predictor with recall r.

**Calibration.** `tools/arena_sim_calibrate.py` random-searched the knobs to match the parent's real-weight LRU bench
(SYNTHESIS §2: 8K real-text prompt, cold arena; misses and prefetch reads at 22/26/32 GiB):

| slots (GiB) | real misses / pf reads | `cal-a` misses / pf | `cal-b` misses / pf |
|---|---|---|---|
| 7067 (22) | 47,410 / 128,627 | 40,627 / 124,739 | 41,690 / 133,494 |
| 8352 (26) | 28,538 / 75,501 | 26,135 / 78,762 | 31,072 / 97,285 |
| 10280 (32) | 11,126 / 30,220 | 13,729 / 40,800 | 15,416 / 46,869 |

The fit is within −14…+23 % on misses. The real curve is steep: misses fall 4.3× for +45 % capacity, a knee near
10–11K slots. Only a bounded per-layer active pool (≈ 330–410 of 512 experts) reproduces that; a plain Zipf cannot.
`zipf` (the uncalibrated defaults: a broad working set, mean union 257 vs the real 163) is kept as a stress case.

Workloads:
- `prefill`: one cold 8K prefill (the bench shape).
- `decode`: 4K prefill + 1,024 decode tokens.
- `agentic`: 8 turns of 512–6,144 new tokens + 192 decode, topics revisited.

### 4.2 LRU vs SLRU (Δ vs LRU, misses / expert reads = misses + prefetch reads; full tables via `make -f tests/arena_policy.mk arena-sim-report`)

| workload / preset | slots | LRU misses (hit %) | slru:0.5 | **slru:0.67** | slru:0.8 |
|---|---|---|---|---|---|
| prefill / cal-a | 7067 | 40,627 (92.24) | −10.1 / −10.7 % | **−10.2 / −11.9 %** | −4.4 / **+8.6 %** |
| | 10000 | 15,581 (97.02) | −3.4 / −3.4 % | **−5.1 / −5.3 %** | −7.1 / −7.3 % |
| | 12000 | 6,077 (98.84) | −2.4 / −2.0 % | **−4.5 / −4.1 %** | −7.8 / −7.4 % |
| decode / cal-a | 7067 | 27,682 (95.04) | −9.1 / −10.1 % | **−10.1 / −11.6 %** | −9.8 / −6.2 % |
| | 10000 | 10,969 (98.04) | −2.0 / −2.5 % | **−3.9 / −4.5 %** | −5.6 / −6.2 % |
| | 12000 | 4,863 (99.13) | −1.9 / −1.7 % | **−3.4 / −3.2 %** | −6.1 / −5.3 % |
| agentic / cal-a | 7067 | 110,153 (93.67) | −9.8 / −10.6 % | **−10.4 / −11.9 %** | +2.6 / **+20.0 %** |
| | 10000 | 40,317 (97.68) | −3.8 / −3.7 % | **−5.8 / −5.7 %** | −8.0 / −7.9 % |
| | 12000 | 12,631 (99.27) | −3.3 / −3.4 % | **−6.9 / −6.7 %** | −11.2 / −11.2 % |
| prefill / cal-b | 7067 | 41,690 (92.59) | −6.9 / −8.3 % | **−6.5 / −7.7 %** | −3.8 / +2.0 % |
| | 8352 (26 GiB) | 31,072 (94.48) | −11.3 / −11.7 % | **−12.0 / −13.1 %** | −15.1 / −16.8 % |
| | 10000 | 16,875 (97.00) | −2.4 / −3.0 % | **−6.1 / −7.1 %** | −11.2 / −12.7 % |
| | 12000 | 8,262 (98.53) | −1.3 / −1.2 % | **−2.7 / −2.7 %** | −4.8 / −4.7 % |
| agentic / cal-b | 8352 | 83,384 (95.46) | −10.4 / −11.3 % | **−11.9 / −13.2 %** | **−15.6 / −17.5 %** |
| | 10280 (32 GiB) | 39,822 (97.83) | −3.7 / −4.2 % | **−7.7 / −8.4 %** | −14.0 / −15.1 % |
| prefill / zipf (stress) | 8352 | 63,288 (93.33) | **+47.4 / +67.4 %** | **+32.6 / +52.0 %** | +32.6 / +52.0 % |
| | 10280 | 62,980 (93.36) | −26.1 / −27.9 % | +3.1 / +14.0 % | −4.5 / +7.0 % |
| agentic / zipf (stress) | 7067 | 370,315 (86.76) | −15.5 / −18.2 % | −20.2 / −23.9 % | −23.7 / −28.1 % |
| | 8995 | 186,235 (93.34) | +30.7 / +46.0 % | +18.2 / +32.2 % | +9.5 / +20.2 % |

- 24 GiB (7710) and 28 GiB (8995) rows are in the full report. `slru:0.67` is between −2.1 % and −12.0 % misses
  (−2.2 … −13.2 % reads) at every calibrated cell (2 presets × 3 workloads × 7 sizes = 42), and never positive.
- Seed spread for prefill / cal-a at 7067, seeds 1–4:
  - slru:0.67: −10.2 / −10.8 / −10.5 / −11.8 % misses, consistent;
  - slru:0.8: −4.4 / −3.9 / −4.2 / **−16.2 %**, the same workload flipping across the cliff.

### 4.3 How much is there to win at all (demand-only replay, prefetch ignored)

| slots | LRU | slru:0.67 | slru:0.8 | Belady MIN |
|---|---|---|---|---|
| 7067 | 126,992 | +0.5 % | +30.0 % | **56,750 (−55 %)** |
| 10000 | 57,290 | −5.3 % | −9.6 % | 24,766 (−57 %) |
| 12000 | 23,146 | −4.7 % | −7.5 % | 15,436 (−33 %) |

Optimal replacement would halve the demand misses, so the headroom is real. SLRU captures only about a tenth of it,
and in the demand-only replay none at 22 GiB. The SLRU gains in §4.2 come largely from how it interacts with
prefetch: prefetch hits make the first use cheap, and mispredictions never get protected.

### 4.4 Reading of the results (refuted / confirmed premises)

**Partly refuted: "LRU cyclic-scan thrashing evicts the layers about to be reused next."**
- At 22 GiB one prefill cycle touches about 4,100 union slots (141 × 29 in `cal-a`; 163 × 29 ≈ 4,700 live) and
  inserts about 1,300 (misses + prefetch reads) < 7,067. LRU therefore keeps about 1.5 cycles and is *not* in the
  pathological regime (capacity < cycle) for the experts used every chunk.
- The misses come from experts with reuse distances of 2+ cycles. LRU cannot keep those, and SLRU keeps them only if
  they were used twice inside probation's lifetime.
- The steep real curve (misses −77 % for +45 % slots) is that knee, not a scan.

**Confirmed: SLRU is scan resistant** (unit test), but here that resistance is a liability whenever probation
holds less than one cycle's insertions. Then nothing new gets promoted and protected goes stale. That is the
+20…+67 % cells: slru:0.8 at 22 GiB, and the broad `zipf` working set at 26–28 GiB. The cliff moves with workload
breadth, so **a fixed fraction cannot be safe across content types**.

**Not reached: the ≥ 15 % simulated gate.** The safe setting (0.67) gives about 6–12 % at 22–26 GiB and 2–8 % at
28–36 GiB. Only 0.8 reaches 15–17.5 %: misses at 26 GiB and reads at 26–32 GiB, in `cal-b` only. That is the setting
that also regresses.

## 5. Expected real-weight effect

- From the parent's elasticity: 22→24 GiB cut expert reads −22 % (588→458 GB) and gave +10–14 % prefill
  (177/167 → 196 tok/s) and −1.0…−1.5 ms decode p50. Reads are the cost (SSD-bound).
- slru:0.67's simulated −8…−12 % reads at 22 GiB therefore maps to roughly **+4–7 % prefill tok/s and
  −0.4…−0.8 ms decode p50**, if real traffic behaves like the calibrated synthetic.
- At 28–32 GiB: −3…−8 % reads → ≤ +2 % prefill. That is inside run-to-run noise (run1/run2 at 22 GiB differ by 6 %).
- The threshold to justify flipping the default: **≥ 15 % fewer reads on a real captured trace at 22–24 GiB with
  no capacity cliff** (every captured size ≤ +1 %), confirmed live with ≥ 5 % prefill or decode gain.

## 6. Risks

- **Capacity cliff / workload sensitivity** (§4.4): the main risk, and why the default is `lru`. An ARC-like
  adaptive cap could remove the cliff; see open questions.
- **Complexity:** two lists, a promotion state and a cap. It is contained in `use_locked` / `balance_locked` /
  `victim_locked`, checked by `check_invariants` (segment ↔ list membership, cap, `free + lru + protected = slots`),
  fuzzed under TSan/ASan, and the LRU path is unchanged.
- **Warm snapshot:**
  - Byte 13 is new metadata in a v1-reserved byte. Old binaries ignore it; new binaries read old files as legacy.
  - The body order under SLRU is the eviction order, not pure recency. An SLRU snapshot restored by an LRU arena
    evicts the probation part first, which is intended.
- **Demote interaction:**
  - Unused prefetches are never promoted (no use), so `end_layer` sends them to the probation tail, the same "next
    victim" as before.
  - A correct prefetch still needs a second use to be protected, so a decode-only expert takes two tokens to become
    protected.
  - The crosscheck's "any decode touch promotes" variant would need a model hint (decode vs prefill) and was
    deliberately not added (model.cpp untouched). It is easy to evaluate offline first by tagging trace phases.
- **Trace fidelity:**
  - The replay is exact with a synchronous reader (tested).
  - A live run with the threaded reader has short Loading windows (unevictable) and promote timing that the inline
    replay does not reproduce. Expect small deviations at the recorded capacity; check them (§7 step 2).
  - At other capacities, deferred waves of the recording are replayed as recorded. A safety net drops replay-only
    pins at the next layer's wave (`extra_pins_dropped`). Deferral needs union > free slots, which essentially
    never happens at ≥ 7K slots.
- **`--arena-trace` cost:** about 12–15 MB per 8K prefill, and a buffered write under the arena mutex per call. It is
  meant for one measurement run, not for serving.

## 7. Parent verification (real weights, one run at a time, through `tools/realrun_lock.sh`)

Prompt: the same real-text 8K prompt file as SYNTHESIS §2 (`<real_prompt.txt>`).

**Step 1: capture real traces with the default policy** (no behavior change). Routing, and so the trace, does not
depend on the arena, so the 22 GiB capture is the one replayed at every size. The 24 GiB capture is a fidelity
cross-check.

```bash
for MB in 22528 24576; do
  tools/realrun_lock.sh build/nemo bench --weights-dir weights --backend metal --prompt-file <real_prompt.txt> \
    --prompt 8192 --tokens 64 --temp 0 --mtp off --ctx 32768 --no-arena-warm --arena-mb $MB \
    --arena-trace /tmp/arena-$MB.trace --log-level info --summary-file /tmp/trace-$MB.json
done
```

**Step 2: replay offline** (no weights; seconds). First sanity-check fidelity: the `lru` row at the recorded size
should match the run's summary `arena.misses` / `prefetch_issued` within a few %.

```bash
make -f tests/arena_policy.mk arena-sim-replay TRACE=/tmp/arena-22528.trace \
  SLOTS=7067,7710,8352,8995,10280 POLICIES=lru,slru:0.5,slru:0.67,slru:0.8
```

Decision: proceed to step 3 only if a single `slru:F` gives **≥ 15 % fewer reads (misses + pf issued) at 7067 and
7710** and is **never worse than +1 %** at any listed size. Otherwise stop: keep `lru`, close 7a as measured
negative, and record the table.

**Step 3: live A/B** (only if step 2 passes; F = the winning fraction). Run each config twice, alternating:

```bash
for MB in 22528 24576 28672 32768; do for P in lru slru; do
  tools/realrun_lock.sh build/nemo bench --weights-dir weights --backend metal --prompt-file <real_prompt.txt> \
    --prompt 8192 --tokens 64 --temp 0 --mtp off --ctx 32768 --no-arena-warm --arena-mb $MB \
    --arena-policy $P --arena-slru-protected F --log-level warn --summary-file /tmp/ab-$MB-$P.json
done; done
```

Read from each summary:
- prefill tok/s;
- decode p50 ms;
- `arena.hit_rate`, `misses`, `prefetch_issued`, `prefetch_wasted`, `bytes_read`, `seg_promotions`;
- misses per decode token (token events, or `(misses_total − misses after prefill) / tokens`).

Accept a default flip only if **misses or reads drop ≥ 15 %**, or **prefill / decode improve ≥ 5 %**, at 22 and
24 GiB with no regression > noise at 28/32 GiB. Greedy transcripts must be identical across policies: compare the
generated ids, which the policy cannot change.

## 8. Open questions

- **Real-trace shape.** Calibration fits three aggregate numbers. Real routing may be more or less cyclic/broad
  than `cal-a`/`cal-b`, which is why step 2 exists.
- **Adaptive variant.** ARC-style ghost hits could move the protected cap between about 0.5 and 0.8 online, to
  dodge the cliff. Two bloom-style "recently evicted from probation / from protected" filters would keep this
  allocation-free. It is worth building only if the real trace shows 0.8 > 0.67 at some sizes and < at others.
  The simulator can evaluate it offline before any engine change.
- **Beyond SLRU.** Belady says −55 % demand misses at 22 GiB are theoretically available. Frequency-aware admission
  (TinyLFU-like: keep a fetched-but-cold expert at the probation tail) or layer-aware lookahead protection
  (pin the next layer's predicted union until its wave) are the candidates. Both can be prototyped in
  `arena_policy_sim` against the captured trace first.
- **Decode-touch promotion.** "Any decode use promotes" (crosscheck idea) needs a one-bit hint per wave. Measure it
  offline by marking decode phases in the trace before adding a model API.
