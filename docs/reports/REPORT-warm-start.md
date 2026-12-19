# Warm-start arena — implementation and real-weight results

Branch `warm-start` (base 0c6f47d, includes dense-int8 `0a26c24`), commits: implementation
`f650068` + report. Everything below is in this worktree; root Makefile and weights untouched.

## What changed (file:line)

- `src/core/arena.hpp:160–177` — `ArenaStats` warm counters (`warm_restored`, `warm_bytes`,
  `warm_failed`, `warm_us`); `ArenaRestoreResult`.
- `src/core/arena.hpp:250–258, 287–289, 323–324` — `save_snapshot` / `restore_snapshot` /
  `wait_restore`, `Slot::restoring/use`, `restore_pending_`, `use_seq_`.
- `src/core/arena.cpp:110` atomic tmp+fsync+rename (+ parent mkdir); `:269` `wait_restore`;
  `:274` touch stamps `use`; `:289` claim stamps `use`, clears `restoring`; `:330` `complete()`
  branches on `restoring` (warm counters, no `bytes_read`, frees failed slot, `--restore_pending_`);
  `:696` `save_snapshot`; `:760` `restore_snapshot`; `:992` invariants extended.
- `src/core/model.hpp:84–88` default path + `clamp_arena_budget`; `:210–214` `EngineConfig`
  warm fields (library default `arena_warmstart=false`); `:271–301` `ArenaBudgetInfo` /
  `ArenaWarmInfo`; `:452–456` `save_arena_snapshot` / `wait_restore` / telemetry accessors;
  `:558, 579–583` `warm_reader_`, `manifest_hash_`, `budget_info_`, `warm_info_`.
- `src/core/model.cpp:30` default path `~/.cache/nemo-engine/arena-warmstart.bin`; `:36` clamp
  rule; `:67` `host_statistics64` avail sampler; `:746` manifest.json FNV-1a 64; `:817–833`
  budget clamp after `join_dense_warm()` + dropping dead dense.bin pages; `:871–883` private
  `ThreadedPreadReader(path, 8, no_cache=true)` + async restore; `:904, :929` live ranges /
  drop helper; `:947` `wait_restore`; `:960` `save_arena_snapshot`; `:1081` wait before
  `make_resident`; `:1091` destructor wait; `:1523` wait in `forward`.
- `src/main.cpp:90–95, 145–151, 243–250, 305–306` CLI: `--arena-warm on|off` (default on),
  `--arena-warm-file PATH`, `--arena-warm-save on|off`, `--arena-warm-interval S` (chat default
  60), `--arena-warm-prefetched on|off`, `--no-arena-warm`; `:633–638` cfg; `:709–724, 580–595`
  init/summary telemetry; `:796–809` clamp/reject warnings; `:1367–1379` chat per-turn save;
  `:1464–1472` clean-exit save (only `status=="ok"`, never error/interrupt).
- `src/diag/log.hpp:44` documents `arena_warm_save` event; `tests/*` add the 6-case test plan
  (unit snapshot round-trip/corrupt/budget/atomic; orchestrator warm bitwise + fallback + clamp;
  CLI A/B/corrupt/missing/chat/SIGINT).

Hot-set frequency array (design §3 / item 2c) was **not** added: v1's same-budget restore is
driven entirely by the persisted LRU→MRU body (recency), and the design scopes the array as
optional follow-on for no-snapshot seeding; avoided gold-plating.

## Snapshot format as built (`arena-warmstart.bin`, v1, little-endian)

96 B header + `n_entries` × 16 B; total 123,456 B at 7,710 slots. Fields exactly per design:
offset 0 magic `NEMOAW01`, 8 version 1, 12 header_bytes 96, 16 manifest FNV-1a 64 of
`<weights>/manifest.json`, 24 `experts_bytes`, 32 `slot_bytes`, 40 `capacity_bytes`, 48 `n_slots`,
52 `n_entries`, 56 `created_unix_us`, 64 body FNV-1a 64, 72 `use_seq`, 80–95 zero reserved.
Record: `u32 slot`, `u16 layer`, `u16 expert`, `u32 use_stamp`, `u8 flags` (bit0 prefetched-only,
bit1 requested, bit2 pinned at save; bits 3–7 must be zero), 3 reserved zero bytes. Body order =
LRU→MRU (`lru_` rbegin→rend). Pins never restored; `requested=0`; `prefetched=bit0 &
load_prefetched`; prefetched-only entries sit at the LRU end. Save: `wait_idle`, copy under lock,
write `<path>.tmp.<pid>` (0600), fsync, close, rename, fsync dir; failure unlinks tmp and returns
false. Restore is all-or-nothing: header field/size/capacity/body-FNV checks, every record
slot-range/unique-slot/unique-key/resolve/no-unknown-flag, then capacity keep-MRU-tail, rebuild
slots as `Loading+restoring`, submit reads **MRU-first** through the private reader; any failure
returns cold with the arena untouched. `complete()` success adds `warm_bytes` (not `bytes_read`);
failure frees the slot and `++warm_failed` (key later re-reads as a normal miss).

## Memory-budget clamp

After dense load/warm and dead dense.bin page drop, before arena allocation:
`avail = (free+inactive+speculative)*page_size` from `host_statistics64`;
`headroom = avail - (kv+indexer+gdp reserved) - 6 GiB`; `effective = min(requested,
max(headroom, 8 GiB))` (never raises a small request); warn line
`arena clamped from X GiB to Y GiB (avail A, planned P, reserve R)` when clamped.
Real runs on a quiet box: requested 24 GiB (25,769,803,776 B), avail 52.09 / 50.92 GiB,
planned 106,561,536 B, reserve 6 GiB, **clamped=false**, effective 24 GiB = 7710 slots.
Unit test covers clamp/floor/never-raise/unsampled; no >36 GB allocations made.

## Real-weight measurements (locked, `--backend metal`, `--prompt 64 --tokens 64 --temp 0 --mtp off`, defaults int8 dense/lm-head, arena 24 GiB)

Two back-to-back cold→warm pairs (`pair1`, `pair2`), `--log-level warn --kernel-events off`,
lock held per pair via `tools/realrun_lock.sh`; cold = snapshot removed, warm = immediately after
the cold run saved it. Medians of the two pairs:

| metric | cold (pair1 / pair2) | warm (pair1 / pair2) | median cold → warm |
|---|---|---|---|
| misses | 966 / 966 | **0 / 0** | 966 → 0 |
| hits / total accesses | 20902 / 21868 | 21868 / 21868 | same accesses, all hits |
| bytes read in run | 23,683,792,896 B | **0 B** | moved to load (warm_bytes 23,683,792,896) |
| prefill ms | 2034.5 / 2165.9 | **553.6 / 557.4** | 2100.2 → 555.5 (**−73.6%**) |
| decode p50 ms/step | 18.75 / 18.46 | **16.56 / 16.46** | 18.61 → 16.51 (**−11.3%**) |
| decode tok/s | 48.41 / 48.44 | **60.52 / 61.17** | 48.43 → 60.85 (**+25.6%**) |
| wall ms | 10216 / 8580 | 8337 / 8458 | 9398 → 8398 |
| evictions / io_errors | 0 / 0 | 0 / 0 | — |

Warm restore detail: 7,086 entries (7086 slots, full 23.68 GB), `warm_failed=0`,
validation+submit 1.57–1.68 ms, blocking wait for 8-thread F_NOCACHE reads **856 / 846 ms**
(~27.8 GB/s), snapshot save ~0.7–1.7 ms. Cold run missed 966 (not the design's 1011, measured on
the pre-dense-int8 build; routing changed with int8 dense → 966 misses, 7086 resident entries).
Do not over-read absolute tok/s: the box was shared with another agent's locked benches; the
A/B pairs are consistent and interleaved/back-to-back. Memory: warm peaks higher RSS at load
(41.6 GB vs 29.9 GB) because all arena pages fault at load; footprint peak similar (29.1 vs
28.6 GB).

Greedy transcript (64 token ids from `--log-level info` log: prefill first_token + token ids):
cold, warm and corrupt-fallback all identical — sha256(ids) `dcd409937a34f71e…`, ids
`[1759, 1266, 1035, 1692, 26996, 1692, 161557, 199725, …]`.

## Fallback tests

- Real weights: corrupt snapshot byte 0 (magic) → run succeeds, `arena_warm.ok=false`,
  `error="bad magic"`, milliseconds-level reject, warn event `arena warm-start snapshot rejected;
  cold start {path,error}`, misses 966 / bytes_read 23,683,792,896 identical to cold, greedy ids
  identical, clean exit rewrote a valid snapshot (`NEMOAW01`).
- Missing file: silent cold start (`missing=true`, no warning), identical output; snapshot
  written on clean exit.
- Unit (`test_router_arena`): round-trip header/FNV/LRU/prefetched flag/re-save identical except
  timestamp; corrupt/mismatch matrix (bad magic, version, header_bytes, truncated header/body,
  trailing byte, flipped body byte, wrong manifest/experts/slot/capacity, n_entries>n_slots,
  duplicate slot/key, unknown flag, out-of-range slot, unresolved key) all reject with empty
  arena then normal miss; missing file cold; 32→16 slots keeps MRU 16, 32→64 restores 32+32 free,
  eviction victim LRU end/no exhaustion; read-only-dir failing write leaves old snapshot intact/no
  `.tmp`. Orchestrator synthetic: warm logits bitwise == cold, misses 0/prefetch 0/bytes_read 0,
  corrupt+missing bitwise == cold, prefetch-before-fetch order holds.
- CLI (`tests/test_diag.py`): cold/warm/no-warm/corrupt/missing A/B, chat `/quit` writes,
  interval save suppression, SIGINT leaves snapshot unchanged.

## Tests (final code)

`make test-router` 29/29 tests, 553 checks · `bash tests/run_metal.sh all` 16/16 tests, 167 checks
×2 · `bash tests/run_orchestrator.sh` 15/15 tests, 234 checks ×2 · `bash tests/run_diag.sh all`
opt 12/12 tests, 573 checks + san 7/7 tests, 230 checks · `make -f tests/kvsam.mk test-kvsam`
19/19 tests, 18,622 checks.

## Chat sanity (locked)

Two greedy `chat --temp 0 --max-tokens 48 --mtp off` turns, question “In two sentences, why is the
sky blue?”: cold and warm replies identical text starting `[THINK]I need respond to user: ...`
(generated 48 tokens, rc 0); warm restored 6,916 entries / 23.12 GB from the chat snapshot,
misses 0, p50 16.31 ms/step vs cold 28.68 ms, prefill 1.67 s → 0.38 s.

## Gaps / risks

- No hot-set frequency array (design §3 optional follow-on); restore uses recency only. On a
  smaller `--arena-mb` the MRU tail is kept by LRU order, not frequency.
- Warm restore moves ~24 GB of reads into init (measured ~0.85 s internal wait here) and raises
  load-time RSS to the arena's full size; probe-load peak RSS 41.6 GB. Boxes under pressure
  should keep the budget clamp/--arena-mb lower.
- Cold/warm absolute timings vary with other agents' benches; medians from two locked pairs.
- `--arena-warmstart*` design spellings are not aliases; implemented flags are
  `--arena-warm [on|off]`, `--arena-warm-file`, `--arena-warm-save`, `--arena-warm-interval`,
  `--arena-warm-prefetched`, `--no-arena-warm`.
- Restore rejects a snapshot written with a different `slot_bytes` (as designed); params changes
  that alter expert layout require a cold run.
