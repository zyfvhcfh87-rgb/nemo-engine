# Warm-start arena — design (persist + restore slot map, hot-expert prefill)

Status: design only; nothing in `~/nemo-engine` was modified. Numbers measured from `logs/20261218-025417/events.jsonl` (build 46af0f3, 24 GiB arena, prefetch width 16, 4 IO threads, mtp off, prompt 64 + 64 generated, 63 decode steps) unless labelled REPORT-arena.md. Re-derive with `miss-analysis.py` in this directory.

**Corrections to the brief (measured):**
- 24 GiB = **7710 slots** of 3,342,336 B (capacity 25,769,410,560 B). **5140 slots is 16 GiB.**
- 1011 misses is the **whole run**: **733 in the 64-token prefill chunk + 278 in 63 decode steps (4.41/step, median 4)**. Decode hit 98.42%, prefill hit 82.82%, aggregate 95.38%.
- Three log dirs exist; `003809`/`003842` are build `35bd908`, 16 GiB, MTP on, and no log records expert ids (bench leaves `record_events` off) → cross-run id overlap is not computable from existing logs; the snapshot itself (below) is the cross-run hot set.

## 1. Measured miss behaviour

| quantity | prefill (64 tok) | decode (63 steps) | whole run |
|---|---|---|---|
| hits / misses | 3534 / **733** | 17362 / **278** | 20896 / **1011** |
| hit rate | 82.8% | 98.4% | 95.4% |
| prefetch issued / hits | 5168 / 3534 (68% used) | 1046 / 959 (92% used) | 6214 / 4493 |
| bytes read (slots) | 19.72 GB (5901) | 4.43 GB (1324) | **24.15 GB (7225)** |
| MoE `io_us` (arena wait in `wave_begin/wave_finish`) | **1740.1 ms** of 2771 ms | **244.5 ms** of 2339 ms | 1984.6 ms |
| MoE layer `us` | 2628.9 ms | 1961.4 ms | — |

- **Every miss is first-touch**: 0 evictions, 485 free slots at end. Distinct keys *fetched* = misses + prefetch hits = **5504 (18.40 GB)**; 1721 more prefetch-only slots are resident but never fetched (5.75 GB); used 7225 = 24.15 GB. Lookahead covered 81.6% of first touches (4493/5504); the 1011 misses are the uncovered remainder.
- **Cost per miss**: cold 3.34 MB pread p50 478 µs at 7.0 GB/s single-span, 12.3 GB/s at 8 concurrent spans (REPORT-arena §2). Per-step regression: MoE `io_us` ≈ 0.24 + **0.82 ms × misses** (r=0.94); step `us` ≈ 33.4 + **0.84 ms × misses** (0.49 excl. the 77 ms step-1 outlier). This run: 244.5 ms / 278 = 0.88 ms per decode miss (read + FIFO queueing behind prefetch reads). Prefill amortises worse: 1740 / 733 = 2.37 ms/miss because each layer's wave waits on its whole union, and layer 5 (first MoE layer) has no lookahead: 303 union = 303 misses = 95 ms `io_us`. Prefill is 63% IO-blocked, decode 10.5%.
- **Per layer** — decode misses concentrated: layer 5: 81 (29%), 7: 23, 9: 23, 25: 18, 12/16/27: 13 each, 23: 12; 14 layers ≤ 8. Prefill: layer 5: 303 (41%), 9: 59, 7: 53, 12: 41, 16: 29, 27: 25; most others ≤ 11. Layer 5 is 384/1011 = 38% of all misses.
- **Fill curve** (used slots): 5967 after prefill+step 1 (19.94 GB, 77%), 6305 @ 10, 6534 @ 20, 6924 @ 40, 7225 @ 63; +13.3 slots/step over steps 31–63 (new fetched keys/step 36.7 → 21.2 → 13.5). **Full around decode token ~110–150** (extrapolated). A 512-token prefill fills it near the end: REPORT-arena width-16 512/256 has 4618 evictions, 1079 during prefill (~token 450 est.) → full/stable from token ~450; steady state misses 2033 all / 689 decode (2.7/step), hit 98.0% all / 99.0% of decode accesses, evictions 3539 decode, read 41.2 GB, p50 ~40 ms. **After 1–2K tokens the arena holds 7710/14848 = 52% of expert ids but ~98% of accesses**; the session working set (~12–14k distinct, estimate) is ~55% resident by construction — capacity, not warm-up, governs steady state.
- **Why warm start is capped**: for identical traffic the cold run already reads exactly the 24.15 GB the restore reads (19.72 prefill + 4.43 decode); warm start moves bytes from the critical path into load, it cannot reduce volume.

## 2. Snapshot format (`arena-warmstart.bin`, v1, little-endian)

Default path `~/.cache/nemo-engine/arena-warmstart.bin` (`--arena-warmstart FILE` overrides; the manifest hash makes a shared path safe). **Header 96 B + `n_entries` × 16 B = 123,456 B at 7710 slots (~121 KiB)**; atomic, ~2–5 ms.

| off/size | field | meaning |
|---|---|---|
| 0/8, 8/4, 12/4 | magic, version, header_bytes | ASCII `NEMOAW01`; version 1; 96 |
| 16/8, 24/8 | manifest_hash, experts_bytes | FNV-1a 64 over `<weights>/manifest.json` bytes; `WeightStore::experts_bytes()` (weights.hpp:84) |
| 32/8, 40/8, 48/4, 52/4 | slot_bytes, capacity_bytes, n_slots, n_entries | must equal current `slot_bytes_`; capacity = slot_bytes·n_slots; n_entries ≤ n_slots |
| 56/8, 64/8, 72/8 | created_unix_us, body_fnv64, use_seq | wall clock; FNV-1a 64 over body; last touch stamp at save |
| 80/16 | reserved | zero |

Record (16 B): `u32 slot`, `u16 layer`, `u16 expert`, `u32 use_stamp` (monotonic touch counter, 0 = unknown), `u8 flags` (bit0 = prefetched-only never fetched, bit1 = requested, bit2 = was pinned at save, bits 3–7 zero), `u8 rsvd`, `u16 rsvd`. **Body order = LRU → MRU** (walk `lru_` rbegin→rend, arena.hpp:288). Pins are **not** restored (the GPU buffers that held them are gone; bit2 advisory). `prefetched` restores from bit0 so `prefetch_wasted` stays truthful; prefetch-only records sit at the LRU end (oldest) and drop first on shrink.

**Save** (`ExpertArena::save_snapshot(path, manifest_hash, experts_bytes)`): `wait_idle()` (skip Loading; clean exit is idle), copy header+records under `mu_`, release lock, write `<path>.tmp.<pid>` (O_CREAT|O_TRUNC, 0600), `fsync`, `close`, `rename`, `fsync` dir; on error `unlink` tmp and return false (never throw). Called only on `status=="ok"`/exit 0, plus after each completed chat turn if the interval elapsed.

**Restore** (`ExpertArena::restore_snapshot(path, hash, experts_bytes, warm_reader, load_prefetched)`): all-or-nothing; any failure falls back cold with a `warn` event:
1. Header: magic/version/header_bytes exact; `manifest_hash`, `experts_bytes`, `slot_bytes` equal current; size == 96+16·n_entries; `n_entries ≤ n_slots`; `capacity_bytes == slot_bytes·n_slots`; `body_fnv64` matches — else reject.
2. Every record: slot < n_slots (unique), `resolve_(layer,expert)` ok with n ≤ `slot_bytes_`, key unique — any bad record rejects the whole file.
3. Capacity: `m = min(n_entries, slots_.size())`, keep the **MRU m** records (body tail). Same budget → all; smaller `--arena-mb` → LRU-truncated warm set; larger → rest free; `slot_bytes` mismatch → reject.
4. Under `mu_`, LRU→MRU: place slot at record `slot` (or next free if occupied), set `key`, `st=Loading`, `restoring=true`, `nbytes`, `pins=waiters=0`, `prefetched=flags&1`, `requested=0`, `gen=0`, `use=stamp`, `lru_.push_front`, `map_[key]=s`, remove from `free_`, `++inflight_`, `++restore_pending_`. Unlock, submit `warm_reader->read_async_prio(r.off, r.n, slot_ptr(s), cb, IoPrio::Prefetch)` **MRU-first**.
5. `complete()` (arena.cpp:192): if `sl.restoring`: ok → `st_.warm_bytes += nbytes` (not `bytes_read`), `st=Ready`; fail → erase/free slot, `st_.warm_failed++` (key re-reads as a normal miss); `--restore_pending_`, `notify_all`. `wait_restore()` waits `restore_pending_==0` (`wait_idle()` also covers it via `inflight_`); `check_invariants()` (arena.cpp:574) still holds (Loading == inflight).
6. `warm_reader` = private `ThreadedPreadReader(path, warm_io_threads=8, /*no_cache=*/true)` (arena.hpp:92–109). F_NOCACHE because the arena *is* the cache: a 24 GB warm read through the unified buffer cache would evict `dense.bin`'s 13.6 GB from GPU residency and repeat the page-thrash cliff; single-span latency is the same (469 vs 478 µs, probe C). Session reader (4 threads, page cache on) untouched.

## 3. Hot set beyond one session (item 2c)

`events.jsonl` cannot seed a hot set: it has no expert ids (`ArenaEvent::Prefetch` stores only `n`, model.cpp:884; bench never records Fetch events). Persist history inside the arena instead: a 14,848-entry `u16` saturating **frequency array** indexed by `moe_layer_index*512 + expert` (28+1 MoE layers × 512 = 14,848; **29,696 B**, optional section/file saved on the same schedule). Increment on first fetch of a key (+8) and prefetch issue (+1, only if not resident this session). Uses: (a) no snapshot → top-`n_slots` by count (layer-5 tiebreak); (b) shrink → drop prefetch-only first, then lowest count; (c) merge counts across snapshot generations. Recency (LRU body) stays authoritative for same-budget restore (exact last-session end state); counts only rank when capacity cannot hold everything. For this run the snapshot body **is** the 7225-key hot set; layer 5 alone is 38% of misses.

## 4. Integration points (file:line at HEAD 46af0f3)

| file:line | function | change |
|---|---|---|
| `arena.hpp:140–158` | `ArenaStats` | add `warm_restored`, `warm_bytes`, `warm_failed`, `warm_us` (separate from `bytes_read`) |
| `arena.hpp:172–246` | `ExpertArena` public | declare `restore_snapshot(...)`, `save_snapshot(...)`, `wait_restore()`, `restore_info()` |
| `arena.hpp:250–260, 284–294` | `Slot`, members | add `uint64_t use; bool restoring;`, `use_seq_`, `restore_pending_`, `restore_info_` |
| `arena.hpp:92–109` | `ThreadedPreadReader` | reuse as-is (ctor already takes `n_threads, no_cache`) |
| `arena.cpp:139–141, 153–181` | `touch_locked`, `claim_locked` | stamp `use = ++use_seq_` (also on restore) |
| `arena.cpp:192–212` | `complete` | branch on `sl.restoring` (warm counters, no `bytes_read`); decrement `restore_pending_` |
| `arena.cpp:574–598` | `check_invariants` | verify `restoring` Loading slots (inflight unchanged) |
| `arena.cpp` new | `restore_snapshot`, `save_snapshot`, `wait_restore` | §2; reuse `submit`/`slot_ptr` layout |
| `model.hpp:162–207` | `EngineConfig` | add `bool arena_warmstart=false; std::string arena_warmstart_file; int warm_io_threads=8; double arena_warmstart_interval_s=0; bool arena_warmstart_prefetched=true; bool arena_warmstart_save=true;` |
| `model.hpp:307, 385–386, 418` | `arena()`, warm accessors, `arena_` | declare `save_arena_snapshot()`, `warm_start_info()`, `manifest_hash()`; add `warm_reader_`, `warm_info_`, `manifest_hash_` |
| `model.cpp:495–516` | `init_rest` (start) | compute FNV-1a 64 of `<weights_dir>/manifest.json` (10.8 MB, ~10–20 ms) once → `manifest_hash_` |
| `model.cpp:537–564` | `init_rest` (arena) | after `arena_` creation (563): if warmstart, create `warm_reader_` on `weights_dir+"/experts.bin"` with `(warm_io_threads, no_cache=true)`; call `arena_->restore_snapshot(file, manifest_hash_, ws_.experts_bytes(), warm_reader_, prefetched)` — async |
| `model.cpp:648–654` | `register_regions` (`resident_at_load`) | `join_dense_warm(); arena_->wait_restore();` before `be_->make_resident()` so the GPU residency pass (arena region 395 ms) never reads pages a pread is writing; then `residency_ = ...` |
| `model.cpp:1070–1087` | `forward` | after `join_dense_warm()` (1087): `if (arena_) arena_->wait_restore();` (idempotent; covers `resident_at_load=false` and library callers) |
| `model.cpp` new | `NemoModel::save_arena_snapshot` | `sync_all()`; `arena_->wait_idle()`; `arena_->save_snapshot(path, manifest_hash_, ws_.experts_bytes())`; record result |
| `model.cpp:658–663` | `~NemoModel` | `arena_->wait_restore()` before teardown; no implicit save (main saves explicitly) |
| `main.cpp:66–108, 110–153, 181–219` | `Opts`, `kUsage`, `parse_args` | `--arena-warmstart FILE` / `--no-arena-warmstart`, `--arena-warmstart-save on\|off`, `--arena-warmstart-interval S` (chat default 60 s), `--arena-warmstart-prefetched on\|off`; CLI default warmstart **on**, EngineConfig default off so tests are unchanged (same pattern as `prefetch_width`) |
| `main.cpp:516–535` | `load` cfg block | copy new opts into `cfg` |
| `main.cpp:431–442, 576–586` | `arena_json`, init event | add warm fields (restored entries/bytes/failed/ms, snapshot created_us, warm_io_threads, warm_reader_nocache); keep old keys |
| `main.cpp:1211–1216` | `main` after `run_bench`/`run_chat` | on `status=="ok"` and save enabled: `E.m->save_arena_snapshot()` before `write_summary`; never on error/interrupt |
| `main.cpp:1141–1146` | `run_chat` turn end | if interval elapsed: `save_arena_snapshot()` (quiescent between turns) |
| `backend_metal.mm:159–171, 419–435` | `register_region`, `experts` | **no change**: restored bytes live at `base_ + slot*slot_bytes_`, the same offsets `experts()` resolves via `resolve_in`; `register_region` wraps the arena base once |
| `backend_metal.mm:189–213` | `make_resident` | unchanged; ordering handled by `wait_restore()` at model.cpp:653 |

## 5. IO cost and expected gain

Warm load = 24.15 GB / 12.3 GB/s = **1.96 s** (10 GB/s → 2.41 s). The arena region is GPU-residency-warmed for 395 ms inside a 2.27 s residency pass; dense warm reads 13.66 GB in 1.70 s (8 GB/s, leaving ~4 GB/s of the 12.3 GB/s aggregate idle). Best case the warm read overlaps that idle bandwidth + residency (~7 GB free during dense warm, remaining 17 GB at 12.3 GB/s) → **+1.4 s load**; serial worst case **+2.0 s**. Init is 5.05 s today.

| run | cold (measured) | restored rerun (est.) | delta |
|---|---|---|---|
| 64/64 prefill | 2771 ms (1740 ms io) | ~1030–1100 ms | **−1.65 to −1.74 s** |
| 64/64 decode | 2339 ms; p50 35.86 ms; 26.93 tok/s | ~2095 ms; p50 ~32.5 ms; ~30.1 tok/s | **−244 ms; −3.3 ms/step (+10% tok/s)** |
| 64/64 misses / reads in run | 1011 / 24.15 GB | 0 / 0 (7225 warm reads at load) | — |
| 64/64 wall | 12.22 s | 11.6–12.2 s | **−0.6 to +0.1 s** |
| TTFT from process start | 5.05 + 2.77 = 7.82 s | 6.45–7.05 + ~1.05 = 7.5–8.1 s | −0.3 to +0.2 s |
| 256-token decode (64 prompt, same snapshot) | est. ~1460 misses (733 + 278 first-63 + ~450 later) | ~450 remain after token ~64; arena fills ~token 110–150 | ~−1.0 s stall total (1.74 prefill + 0.24 decode); p50 ~40→~39 (−1 ms, early steps only); steady-state hit/eviction unchanged |
| 512/256 steady state | 2033 misses, 98.0% hit, p50 ~40 ms, 41.2 GB read | 7710 warm keys evicted during the 512-token prompt; ~1–2k misses avoided | ~−1.5 s stall vs +1.4–2.0 s load → **wall neutral to slightly worse**; p50 and steady-state hit rate unchanged |

**Honest verdict: the win is latency in the first 30–60 s, not total wall time.** On an identical 64/64 rerun all 1011 misses and 6214 prefetch reads vanish from the run → p50 −3.3 ms/step, decode +10% tok/s, prefill −1.6 s, but the same 24.15 GB is read at load; total wall moves −0.6 to +0.1 s. For 256-token and 512/256 runs a short-run snapshot only covers the early cold phase; steady-state hit rate, prefetch coverage and eviction rate are set by capacity (7710 slots vs 14848 experts) and do not change. Pays off most when (a) the same prompt/topic repeats across process restarts (same conversation, fixed system prompt, benchmark loops), (b) the load-time read overlaps the dense warm/residency pass, (c) the warm set is truncated to highest-value entries (layer 5 + MRU) when the budget cannot hold all 7225. Default-on for repeated interactive use, `--no-arena-warmstart` for cold A/B.

## 6. Risks and mitigations

- **Memory cliff**: restore faults all arena pages at load (RSS 24–25 GB from the start vs reaching it at token 63). 24 GiB is already near the measured collapse threshold (REPORT-arena §1: 26 GiB → 0.3 tok/s); same peak as cold, just earlier. Mitigate: existing 60%-of-RAM warning (main.cpp:642–646), F_NOCACHE warm reader, skip restore when planned set exceeds the warning threshold or snapshot arena size differs.
- **Page-cache pollution**: private no-cache warm fd; session reader stays cached.
- **Stale weights**: manifest FNV + experts_bytes + slot_bytes + body FNV reject on any change (`params.json` changes that alter `slot_bytes` reject too); unknown/duplicate/truncated → cold fallback, never throw.
- **Partial/corrupt writes**: tmp + fsync + rename leaves the previous snapshot intact; a corrupt file is rejected and overwritten at the next clean exit. Warm read failure frees the slot; the key re-reads on demand → identical output.
- **Numerics**: only cache contents change; restored bytes are exact file spans, LRU order identical → deterministic outputs bit-identical (tested). Pins are never restored; only bit0 (prefetched) is trusted, and an unexplained flag bit rejects the file.
- **Concurrency / load time**: two processes sharing a path get one consistent file via atomic rename (last writer wins; project already serialises real runs with `tools/realrun_lock.sh`). +1.4–2.0 s init — keep off if startup latency matters more than early decode; wasted warm bytes on unrelated traffic are bounded ≤ 24.15 GB ≈ 2 s per launch.

## 7. Test plan

Unit (`tests/test_router_arena.cpp`, style of `test_arena_*` 420–1065, main 1067; `make test-router` + `test-router-san` TSan/ASan+UBSan):
1. **Round-trip / FNV**: fake reader + 32-slot arena; fetch/prefetch keys, `wait_idle`, `save_snapshot(tmp)`; assert size 96+16·n_entries, header fields, recomputed `body_fnv64` == stored, records == `lru_order()`; fresh arena + counting reader `restore_snapshot`: `ok`, entries == used, warm bytes == entries·slot_bytes, `lru_order()` equal, `check_invariants()==""`; re-fetch every key → hits, no reads, `bytes_read==0`; second save byte-identical except timestamp.
2. **Restore → decode identical**: reuse `test_arena_decode_sim` (584) and orchestrator 9-forward harness (`tests/run_orchestrator.sh`): cold pass saves, restored pass runs same forwards; logits bitwise equal; restored misses 0 / prefetch_issued 0; `--record_events` prefetch-before-fetch order holds.
3. **Corrupt/mismatch → cold**: bad magic, version 2, truncated, trailing byte, flipped body byte, wrong manifest_hash/experts_bytes/slot_bytes, n_entries > n_slots, duplicate key/slot, unknown layer/expert, unknown flag bit — each → `ok=false`, arena empty, first fetch is a normal miss; missing file → silent cold.
4. **Budget change**: save 32 entries, restore into 16 slots → keeps MRU 16 (body tail), order matches tail, dropped key misses; into 64 slots → 32 restored + 32 free. Eviction with restore: 16 restored + 17 new fetches → victim is LRU end (prefetch-only/oldest first), no `exhausted`, pins 0.
5. **Atomicity**: pre-existing snapshot + failing write (read-only dir / short write) → old file intact, no `.tmp` left; clean save replaces it.
6. **CLI A/B** (`tests/run_diag.sh` pattern, scratch logs): `nemo bench --prompt 64 --tokens 64 --arena-warmstart FILE` twice; run 2: misses 0, run bytes_read 0, warm_restored 7225, same ids; `--no-arena-warmstart` matches cold baseline; corrupt file → run succeeds with warning + cold stats. Chat: `/quit` writes, per-turn interval save at most once per interval, SIGINT does not overwrite the snapshot.
