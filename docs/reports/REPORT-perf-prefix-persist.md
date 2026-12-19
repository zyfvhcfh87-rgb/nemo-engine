# Prefix-state persistence across idle unload / reload (perf item 7c)

Branch `perf-prefix-persist` (base `main` 09ed57e). **Opt-in, default off**:
`model.advanced.prefix_persist` (bool) + `model.advanced.prefix_persist_file` (path). With both keys absent, the
behaviour is unchanged. Every existing synthetic suite passes (below). No real weights were opened. No `nemo`
binary was executed: it was only compiled. Real-weight validation is parent-run with
`tools/prefix_persist_cycle.sh` (§7).

## 1. Problem and what changes

An idle unload (15 min default) or an `/admin/unload` drops every KV slot's prefix cache: `E.cached`, `E.snap`, the KV
and indexer rows, the GDP state and the splice records. The next request autoloads (3.48–5.64 s) and then
re-prefills its whole prompt. From the live log: 37K tokens took ~185 s, and 100K tokens take ~9 min at 178 tok/s.
The warm-start snapshot (113 KB) only restores the arena's slot map. It holds no KV.

With the feature on:

- **Save.** Every unload (`idle` and `manual`) and a clean shutdown (`exit`) writes each slot's prefix state to
  `<file>.slot<k>`. The state is the cached ids, the KV / indexer rows in use, the GDP live state, the GDP rollback
  snapshot with its logits, any MTP rows, the last hidden state and the slot's splice record.
- **Restore.** The next load restores the files into the fresh model and the Session slots before the first request
  runs. `Generator::start` then sees `E.cached` / `E.snap` exactly as before the unload, and paths a and b work
  unchanged. The result is bitwise identical to a server that never unloaded (§5).

## 2. File format v1 (`src/core/prefix_state.hpp`)

There is one file per KV slot. The default path is `~/.cache/nemo-engine/prefix-state.bin.slot<k>`. Layout is
little-endian, following the warm-start conventions (`NEMOAW01`).

| off | field | notes |
|---:|---|---|
| 0 | magic `NEMOPX01` | |
| 8 | u32 version = 1 | anything else: `unsupported version` |
| 12 | u32 header_bytes = 128 | |
| 16 | u64 manifest FNV-1a 64 | same hash as warm start (`manifest.json` bytes) |
| 24 | u64 created_unix_us | restore event `age_s`; LRU order of the restored slots |
| 32 | u32 slot | must equal the slot being restored |
| 36 | u32 flags | bit0 = GDP rollback snapshot present; other bits must be 0 |
| 40 / 48 / 56 / 64 | i64 capacity, n_tokens, snap_len, mtp_len | bounded before any allocation |
| 72 / 76 | u32 vocab, dim | |
| 80 / 84 / 88 | u32 config_bytes, u32 n_regions, u64 aux_bytes | ≤ 64 KiB / 4096 / 64 MiB |
| 96 | u64 meta_hash | FNV-1a 64 of the meta block |
| 104 | u64 state_hash | `prefix_hash` (below) of the state block |
| 112 | u64 total_bytes | must equal the computed size and the file size |
| 120 | u64 header_hash | FNV-1a 64 of bytes [0,120) |

- **Meta block.** Each part is zero-padded to 8 bytes: the config descriptor (text) | region sizes (u64 ×
  n_regions) | ids (i32 × n_tokens) | snap logits (f32 × vocab, only when flag bit0 is set) | aux (serve: the
  slot's `TurnRecord` as JSON).
- **State block.** The raw regions back to back, in `NemoModel::slot_state_layout` order: last_hidden [dim f32] |
  per DSA layer K rows, V rows | per indexer layer key rows, scale rows | GDP live slot (slot_stride) | GDP
  snapshot slot (when snapshot) | MTP K, V, indexer key, indexer scale (when mtp_len > 0).
- **Checksum.** `prefix_hash` runs 4 interleaved FNV-1a-64 lanes over LE u64 words. The tail bytes go into lane 0,
  then an FNV-1a over the lanes plus the length. It is streaming and split-invariant, and runs at ~30 GB/s
  (18–20 ms per 0.6 GB). It detects torn writes, bit rot and truncation; it is not tamper-proof.
- **Descriptor (manifest binding).** `NemoModel::prefix_state_config()` lists the format, backend, n_layers, dim,
  vocab, the n_dsa / n_indexer / n_gdp counts, dsa_sharing, the KV / indexer / GDP / MTP row and slot sizes,
  **capacity (= `model.ctx`)**, prefill_chunk, dense_quant (+group, skip), dense_wide, lm_head (+group),
  group_experts, tile_dense, sw_dense_min, mma_dense_min, mma_dense_xs and expert_waves.
  `app::prefix_state_config()` adds `params_fnv` (FNV-1a of `params.json`), `build` (`NEMO_BUILD_ID`, the git short
  hash) and `spec`. Restore needs an exact descriptor match, the same manifest hash, the same slot / vocab / dim,
  `n_tokens + kMaxDraft + 1 < capacity`, every id inside the vocabulary, and region sizes equal to the model's
  layout. A rejection names the first differing line, e.g. `config mismatch: file 'capacity=256' vs model
  'capacity=512'`.
- **Read path.** Reading is two-phase and fails closed. `open()` checks the header hash, the counts and
  `total == file size` before it allocates anything; allocation is bounded by the real file size. It then reads
  and hashes the meta block. After validation, `read_state()` streams the state block **directly into the model's
  KV / GDP buffers** (pread, F_NOCACHE, 8 MiB chunks) and verifies the state hash at the end. On a mismatch the
  slot is reset, so it starts cold.
- **Write path.** The write is atomic: `<path>.tmp.<pid>` is created 0600 (parent dirs 0700), then fsync, rename
  and a directory fsync. A failure unlinks the temp file and leaves the previous file untouched. Leftover temp files
  from a writer killed between write and rename are removed on the next restore or reset.
- **Retention (consume-once).** A restore deletes the file whether it was restored or rejected. A save removes the
  files of slots it does not write (k < 2). Files for slots the load does not have (`model.slots` 2 → 1) are removed
  with a `reject` event. Prompt ids are on disk only while the model is unloaded, or after a clean exit.

## 3. Changes (file:line)

- `src/core/prefix_state.hpp` (new): format spec, `ByteRegion`, `PrefixStateMeta`, `PrefixHasher`,
  `write_prefix_state`, `PrefixStateReader`, `remove_prefix_state`, `remove_prefix_temps`.
- `src/core/prefix_state.cpp` (new): `:137` hasher, `:176` atomic writer, `:300` validated open, `:383`
  `read_state`, `:420` temp-file cleanup.
- `src/core/model.hpp:486–505`: `prefix_state_config`, `manifest_hash_ok`, `slot_state_layout`,
  `export_slot_state` (needs len == pos: the GDP state is at pos), `import_slot_state` (reset, advance cursors,
  pos = len, writable regions).
- `src/core/model.cpp:2022–2156`: implementations. `export_slot_state` calls `sync_all()` before it exposes
  pointers. `import_slot_state` calls `reset(slot)` first, then `KVCache` / `IndexerCache::reserve`.
- `src/app/engine_host.hpp:87–92`: `Opts::prefix_persist`, `prefix_persist_file`. `:303–333`: `PrefixSlot`,
  `PrefixPersistResult`, path / descriptor / save / load API.
- `src/app/engine_host.cpp:1301–1451`:
  - `default_prefix_state_path`, `prefix_state_path` (`<file>.slot<k>`) and `prefix_state_config` (+ params
    hash, build, spec).
  - `save_prefix_state`: spec off, ids == pos, and the snapshot kept only if it is a text prefix of the ids.
  - `load_prefix_state`: all checks before the model is touched; reset on any later failure; never throws.
- `src/server/session.hpp:168–189`, `src/server/session.cpp`:
  - `:537`, `:574` `record_to_aux` / `record_from_aux`: JSON of the splice record, strictly validated, UTF-8 only.
  - `:623` `save_prefix`: per slot. Skips empty slots, spec ≠ off and embedding overrides. Logs one
    `prefix_persist` event per slot.
  - `:672` `restore_prefix`: per slot. Installs ids, snapshot and record; sets LRU order and MRU from the file
    timestamps.
  - `:736` `remove_prefix_files`.
- `src/server/core.cpp`:
  - `:538` restore in `do_load` after `reset_slots`, plus a `prefix_restore` event.
  - `:594` save in `do_unload` (idle + manual) before `app::unload`; `idle_unload` gains `prefix`.
  - `:776` `/admin/reset-cache` (loaded) also removes files.
  - `:365` reset-cache while unloaded deletes the files (feature on only; off: unchanged 409 "model not loaded").
  - `:830` clean-shutdown save (`exit`).
- `src/server/config.cpp:328–338, 482–483`: the two `model.advanced` keys (reload tier), written back by
  `config_json`. No new CLI flags, so the GUI's flag tables (EngineArgsTests) do not change.
- `src/diag/log.hpp:53–58`: the `prefix_persist` / `prefix_restore` events and the `idle_unload.prefix` field.
- Docs: `docs/serve-api.md` §9 (prefix persistence) and §11 (config keys); `docs/design-gui-app.md` §3 "What is
  lost".
- Build: `tests/diag.mk` DIAG_CORE (+ `prefix_state.cpp`; used by `nemo`, serve and eval builds) and
  `tests/run_metal.sh`. Other builds that compile `model.cpp` (orchestrator, longctx, mqa) need no change:
  `model.cpp` uses only the `ByteRegion` struct. The root Makefile is untouched.
- Tools: `tools/prefix_state_bench.cpp` (synthetic real-scale IO timing) and `tools/prefix_persist_cycle.sh`
  (parent real-weight acceptance).

## 4. Disk, time, memory

Measured bytes per cached token (real geometry): KV 8 × 2 × 264 = 4,224, indexer 8 × 132 = 1,056, plus ids 4.
That is **5,284 B/token**. MTP rows (660 B/token) are written only when the slot has them; plain decoding
(spec off) has none. Fixed costs per slot: GDP live + snapshot = 2 × 31,653,888 B = 63.3 MB, snap logits 512 KiB,
and the splice record (~7 B per id + the message text, ~1–2 MB at 100K).

| cached tokens | file | write + fsync (measured) | read + verify (measured) |
|---:|---:|---:|---:|
| 10,000 | 116.7 MB | 16–20 ms | 58–70 ms |
| 37,000 (live log req) | ~259 MB | ~60–100 ms (interp.) | ~50–100 ms (interp.) |
| 100,000 | 592.2 MB | 118–223 ms (2.7–5.6 GB/s) | 96–216 ms (3.0–6.2 GB/s) |
| 100,000 + MTP rows | 658.2 MB | 118–126 ms | 113–216 ms |
| 262,144 (2-slot max) | 1,449 MB | 287–523 ms | 257–313 ms |
| 1,048,576 (estimate) | ~5.6 GB | ~1.1–2 s | ~1–1.5 s |

Source: `tools/prefix_state_bench.cpp`, real cache geometry, random bytes, scratch dir on the internal SSD,
F_NOCACHE, this box, 2–3 reps. Hashing was 18–20 ms per 0.6 GB in every rep.

- **Memory.** No extra copy of the state. The write streams from the live cache buffers and the read lands in them.
  Transient RAM is only the meta block (ids 4 B/token, 512 KiB logits, record JSON): ~1.5 MB at 100K.
- **Engine thread time.** Save adds ~0.1–0.5 s to an unload. The unload is user-visible only when a request arrives
  during it. Restore adds ~0.1–0.3 s to a load (`prefix_restore.ms`), and only when a file exists.
- **Shutdown.** The exit save is ≤ 0.5 s at ≤ 262K. At 1M it is ~1–2 s, which still fits the GUI's 10 s SIGTERM
  grace. The source updater kills after 3 s; a killed save leaves only a `.tmp.<pid>` file, which the next restore
  removes (§8).

## 5. Tests (synthetic only) — exact counts

| suite | result |
|---|---|
| `build/test_serve` (-O2, `make -f tests/serve.mk test-serve-bin`) | **30 tests, 1498 checks, 0 failed** (was 26 / 1291; +4 tests, +207 checks) |
| `build/test_serve_san` (ASan + UBSan) | **30 tests, 1498 checks, 0 failed** |
| `tests/run_metal.sh opt` / `san` | **26/26 tests, 273 checks, 0 failed** each (incl. the new Metal test) |
| `tests/run_orchestrator.sh all` (opt + san) | **21/21, 324 checks, 0 failed** each |
| `build/test_eval_unit` | 10/10, 2076 checks |
| compile only: `make -f tests/diag.mk nemo nemo-san`, longctx + mqa test binaries | built, not run |

New tests:

- **`prefix_format`** (`tests/test_serve.cpp:3584`):
  - Hash: split-invariant; one bit flip and the length both change it.
  - Round trip of 4 regions (including an empty one) with every meta field; mode 0600 in a 0700 dir; no temp file
    left.
  - Writer validation errors.
  - Rejections:
    - state bit flip → `state hash mismatch` (only after open succeeded);
    - meta / header bit flips, bad magic, version 2;
    - truncation by 1 byte, truncation to 50 B, a trailing byte, an empty file;
    - crafted headers with a valid header hash: 2^40 tokens, 2^62 aux, a lying total, unknown flags, snap flag
      without length, region sizes that do not add up (with a valid meta hash);
    - a missing file reports `missing`; a directory is rejected.
  - Atomic replace: a read-only dir leaves the old file intact and no temp; rename onto a dir removes the temp; a
    parent that is a file fails. Temp cleanup removes only `<path>.tmp.*`.
- **`prefix_model`** (`:3778`, CPU NemoModel):
  - Export → file → import into a **fresh** model; the prefill tail and 4 decode steps are **bitwise** equal to the
    uninterrupted model.
  - Path b on the restored snapshot is bitwise equal to a **fresh full prefill** of P1+ext2, plus decode.
  - A prefill-only prefix plus a tail is bitwise equal to a fresh full prefill.
  - MTP rows (37-token prompt): row bytes, last hidden and the next `mtp_step` logits / hidden are bitwise.
  - A corrupt state leaves the slot reset and usable (bitwise equal to fresh).
  - Capacity 512 rejects a capacity-256 file. `export` with len ≠ pos throws; `import` beyond capacity throws.
- **`prefix_session`** (`:3950`, Engine + Session with a real `app::unload` + `app::load`):
  - Each case runs against a reference engine that never unloads, and greedy transcripts are identical:
    - path a after reload: `cached_tokens == P1 + 5`;
    - path b after reload;
    - regenerate after reload, from the persisted snapshot logits;
    - the cold engine also matches.
  - The splice record (msgs with non-ASCII text, tools, effort, prompt / gen / content) round-trips, and
    `match_last_turn` agrees. Non-UTF-8 → no record.
  - Rejections each remove the file, log a `prefix_persist` `reject` with the reason, and fall back cold (path c,
    output equal to a cold engine):
    - state flip, truncation, meta flip, header flip;
    - manifest hash changed (valid header hash);
    - ctx 256 → 512 (`config mismatch: file 'capacity=256' vs model 'capacity=512'`);
    - garbage.
  - A stale `.slot1` (slots 2 → 1) and a stale `.tmp.<pid>` are removed.
  - Skips: embedding overrides, `spec lookup`, an empty slot, ids ≠ position. A load in `spec auto` is rejected.
  - **2 slots**: both saved and restored. Routing is unchanged; slot 0 resumes on path a and slot 1 on path b, both
    greedy-identical to a 2-slot reference.
- **`prefix_core`** (`:4170`, the Core on the synthetic model, idle 0.3 s):
  - Request → idle unload (`idle_unload.prefix = "saved"`, a `prefix_persist` save with trigger `idle`) → the
    file exists.
  - The continuation request **autoloads** and gets path `a` with `cached_tokens = 44` (41-token prompt + 3 forwarded reply tokens) (file consumed,
    `prefix_restore restored=1`). A reference Core without the feature gets path `c`, cached 0, and the **same
    greedy ids**.
  - Second idle unload → reset-cache while unloaded deletes the file ("1 files").
  - SIGTERM-style `stop()` with a loaded cache writes an `exit` save.
  - Feature off: `prefix:"off"`, no files, reset-cache while unloaded is still "model not loaded".
  - Config keys: default off, round-trip, `~` expansion, type errors, reload tier.
- **Metal** (`tests/test_metal_equiv.cpp:3027`):
  - A Metal model's slot 0 is exported, then imported into **slot 1 of a fresh Metal model**. The path-a prefill
    and decode are bitwise equal to the uninterrupted model.
  - Path b on the restored snapshot is bitwise equal to a fresh full Metal prefill, plus decode.
  - The CPU descriptor ≠ the Metal descriptor.
  - Host writes into the no-copy KV / GDP buffers are seen by the kernels.

**Not run (hard gate):** `tests/test_serve.py`, `tests/fuzz_serve.py` (HTTP black-box) and the `leaks` step of
`tests/run_serve.sh` / `run_fuzz.sh`. They spawn `nemo serve` (on a synthetic dir) and this task forbids running
the binary. The serve change there is limited to two new config keys (only changed keys reach `needs_reload`) and an
extra `idle_unload` field, so no breakage is expected, but it was not verified. The parent should run
`tests/run_serve.sh all`.

## 6. Expected real-weight savings (not measured here)

Resuming a conversation after an idle unload (> 15 min):

| case | today (cold) | with prefix_persist |
|---|---|---|
| 37K-token agent prompt + small tail | load 3.5–5.6 s + ~185 s prefill | load 3.5–5.6 s + restore ~0.1 s + tail only |
| 100K-token prompt + 2K tail | load 3.5–5.6 s + ~560 s (9.4 min at 178 tok/s) | load + ~0.2 s restore + ~11 s tail |
| short chat (2K) | load + ~10 s | load + ~0.02 s + tail |

This stacks with warm start: the arena restore runs inside the model constructor (before `make_resident`), and the
prefix restore follows. Both are IO-bound, and they run sequentially, so they do not contend.

## 7. Parent verification (exact)

1. Synthetic (no real weights): `make -f tests/serve.mk test-serve` (= `tests/run_serve.sh all`, including the
   Python / HTTP and fuzz parts not run here), `tests/run_metal.sh all`, `tests/run_orchestrator.sh all`.
   Expect `test_serve: 30 tests, 1498 checks, 0 failed`.
2. Real weights, one process, under the lock:
   `tools/prefix_persist_cycle.sh [--weights-dir W]` (`--dry-run` first). Then repeat with
   `-- --slots 2 --ctx 262144`. The script runs:
   - **A.** Reference T1 → T2 with no unload: T2 path, cached tokens, reply hash HA.
   - **B.** `/admin/unload` → `/admin/load` → T2:
     - same path and cached tokens as A, **hash == HA**;
     - save ok with the file at mode 600;
     - restored 1, file consumed;
     - warm start still restores the arena.
   - **C.** Cold control: path c and its TTFT.
   - **D.** Idle unload with `prefix: saved` → autoloaded T2: same path, **hash == HA**.
   - **F.** Byte-flipped file: rejected with `state hash mismatch`, removed, T2 cold, server healthy.
   - **G.** SIGTERM: exit 0 and an `exit` save.
   - The state files are deleted at the end.
   - Expected signals: `prefix_persist.ms` ~0.1–0.6 s and `prefix_restore.ms` ~0.1–0.3 s at 15K–100K tokens;
     resume TTFT ≪ cold TTFT.
3. Also re-run the P4 acceptance with the key on: `tools/idle_cycles.sh` 12 cycles. Footprint after unload must stay
   < 500 MB; the files live on disk, not in RSS.

**Decision rule.** Set the serve default `prefix_persist: true` when B, D and F pass, HA matches in B and D, and
(restore ms + load ms) < 10 % of the cold T2 prefill. Otherwise keep it off and report which check failed. Recommended
default until then: **off**.

## 8. Risks

- **Corruption.** Header, meta and state hashes plus exact size accounting make every rejection fail closed (cold
  slot, file removed). A state-hash failure is detected after the bytes are in the KV, and the slot is then reset.
  This is tested.
- **Stale or foreign state.**
  - Consume-once deletion keeps at most one generation of files.
  - The descriptor binds weights (manifest + params hashes), ctx, numerics knobs, backend, build id and spec.
  - A restored state is reused only when the next prompt matches its ids, so an old file is harmless. It is either
    used correctly or reset away.
  - Residual risk: a dirty-tree rebuild keeps the same `NEMO_BUILD_ID`, so a local kernel change without a commit
    could restore state computed by the older code. This affects development only.
- **Disk.** ~5.3 KB/token per slot: 0.6 GB at 100K, ~1.45 GB per slot at 262K, ~5.6 GB at 1M. A full disk makes the
  save fail (`prefix_persist` warn, no file, unload proceeds). There is no explicit free-space check.
- **Memory.** None beyond ~1.5 MB of meta. The restore writes into the KV reservation that the load already made.
- **Privacy.**
  - The files hold the conversation's token ids (the prompt text is recoverable with the tokenizer) and the splice
    record (messages, reasoning, tool calls). They are written in plaintext under `~/.cache/nemo-engine/`.
  - Protections: mode 0600 in 0700 directories; present only while unloaded or after exit; `/admin/reset-cache`
    (loaded or unloaded) deletes them; FileVault covers data at rest.
  - The default path sits beside the warm-start file. A user who turns the feature off keeps any files left over
    from the last unload until they reset or delete them; the feature-off code never touches them.
- **Concurrency.** One writer per path: there is one server per `server.lock`, and the temp name carries the pid.
  Two servers configured with different lock files but the same `prefix_persist_file` would consume each other's
  files. That is still correct (ids must match), just useless.

## 9. Open questions / premises checked

- **Refuted: "GDP ~63 MB/slot".** The GDP live slot is **31.65 MB**. 63 MB is the live slot plus the rollback
  snapshot, and both are persisted.
- **Refuted: "warm restore re-reads experts, so prefix restore should be bundled with it".** They are independent.
  The prefix file is ~0.6 GB versus the 23.6 GB expert re-read, and they run sequentially in the load.
- **Confirmed: MTP rows under `spec off` are 0**, so plain serve never writes them. The format and model API support
  them, and they are tested bitwise for a future AutoSession prefix reuse (P1-3).
- **Interval saves (crash safety) are not implemented.** Today the state is saved only at unload / exit, so a crash
  loses it. Writing 0.6 GB every few minutes during active use is a separate trade-off for the parent.
- **The ctx binding is strict.** Restoring into a larger ctx is technically safe because rows do not depend on the
  capacity, but it is rejected to keep the descriptor simple. This could be relaxed after the real-weight check.
- **Message-boundary checkpoints (P1-1) and AutoSession reuse (P1-3)** live on other branches. The format is
  versioned, and the meta block has room (aux, flags) for several checkpoints per slot in a v2.
