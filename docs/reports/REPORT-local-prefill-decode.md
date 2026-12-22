# Local Nano prefill and expert read experiments

22 December 2026 · M5 Max, 64 GiB · base `155228213d96d36adbd482ee805d36c513a9fec9` · branch `codex/prefill-decode-local`

**Decision.** Retain the indexed Metal combine for regular batches. Keep the packaged defaults of 1024 rows, MMA 16 and automatic prediction width (top 10). Use `--prefill-block 2048 --prefetch-width 8` only as an explicit throughput / read-traffic experiment. Prefill in the 8K document test improved in all six pairs, but only four reached the required 1.15× prefill gain. All six stayed above 0.97× aggregate decode. The late decode median was slightly worse after a warm start. There is no general decode speedup claim.

## Paired measurements

Original app helper and resources vs the isolated app helper and resources with 2048 / 8. Each row reports a median over three pairs. The order alternated by pair and cache condition. Timing in seconds except P95. Rates in tokens per second.

| Metric | Cold original | Cold 2048 / 8 | Warm original | Warm 2048 / 8 |
|---|---:|---:|---:|---:|
| Prefill | 776.55 | 864.46 | 961.85 | 1155.83 |
| First token after initialization | 10.549 | 9.476 | 8.517 | 7.088 |
| First 8 decode steps | 55.93 | 58.76 | 51.99 | 58.87 |
| First 63 decode steps | 62.31 | 61.31 | 59.73 | 62.13 |
| Remaining 192 decode steps | 58.61 | 58.65 | 58.54 | 57.91 |
| All 255 decode steps | 59.58 | 59.26 | 58.83 | 58.94 |
| P95 ms per step | 21.23 | 21.08 | 21.28 | 21.97 |
| Prefill + decode | 14.829 | 13.790 | 12.851 | 11.413 |
| Process wall time including load | 18.157 | 17.165 | 19.987 | 18.603 |
| Prefill expert GB | 138.23 | 102.58 | 122.99 | 85.87 |
| Decode expert MB per step | 88.83 | 74.68 | 88.34 | 72.26 |
| Total expert GB including restore | 160.88 | 121.60 | 171.30 | 130.06 |
| Decode misses | 1972 | 2206 | 1958 | 2179 |
| Wasted decode prefetches | 3045 | 2001 | 3063 | 1836 |
| Peak footprint MiB | 29403 | 29446 | 29404 | 29447 |

Prefill pairs in execution groups A, B, C were 697.06 → 863.49, 802.29 → 868.46 and 776.55 → 864.46 cold. Warm pairs were 989.11 → 1155.83, 889.34 → 1154.30 and 961.85 → 1160.63. The second cold pair gained only 8.2%. B ran in reverse order from A and C. The 15% rule applies to **every** repetition, even when the median looks good.

Read counts are logical bytes completed by the expert arena, in decimal units. Physical SSD bytes and energy were not measured. Cold means an empty arena with OS file caching left intact. Warm restores the same 7710-slot snapshot without saving, costing another 25.77 GB of expert reads before the timed prompt. Starting a new process just to restore that snapshot was slower overall than a cold launch. Planned Metal staging grew by 100,343,808 bytes (449,952,768 → 550,296,576), while median process footprint grew by about 43 MiB. All paired runs used the requested budget without clamping.

## Same settings and second workload

With both helpers at 1024 / 0, one matched 8192 + 256 pair measured 804.40 → 814.70 prefill and 59.13 → 59.80 decode cold. Warm it measured 989.10 → 1008.10 and 58.79 → 59.17. The size of that end-to-end difference is small enough for run-to-run noise. A separate GPU profile using the actual app bundles reproduced the kernel result (224 calls, median 101.5 → 9 µs, total 20.527 → 2.081 ms). That profile took 2342 → 2340 ms for the entire 512-token prefill. The strongest evidence for the default change is reduced GPU work at identical outputs.

The second 8192 + 256 prompt concatenated engine source files (SHA-256 `16856343fcd3a572117748fb5fa65b1bcc7273a6bd8cc08e5a296d6b45d33c3d`). The following are individual pairs using the same configuration as the main table.

| Source code | Prefill | TTFT s | First 8 | Last 192 | Decode | Prefill GB | Decode MB/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold original | 914.31 | 8.960 | 59.53 | 65.85 | 65.81 | 112.06 | 62.59 |
| Cold 2048 / 8 | 1035.63 | 7.910 | 64.33 | 66.54 | 66.66 | 86.83 | 43.50 |
| Warm original | 1088.44 | 7.526 | 59.14 | 66.84 | 66.75 | 99.13 | 50.67 |
| Warm 2048 / 8 | 1260.58 | 6.499 | 64.31 | 67.32 | 67.44 | 71.83 | 38.63 |

A separate warm 8192 + 768 document test matched every generated ID. Aggregate decode was 61.29 → 61.17 tok/s, with 72.54 → 59.46 MB per step. Across the final 512 steps decode was 62.68 → 62.19 tok/s and reads were 65.15 → 53.06 MB per step. The start of decode got faster (51.02 → 60.44 over the first eight steps), and prompt plus decode fell from 20.699 to 19.693 s. A future policy could narrow the lookahead only when storage is saturated and recover full coverage when demand stalls rise. Validate that separately with the same prompt suite and with sampled, longer answers.

## What changed

- `src/core/backend_metal.mm` and `kernels/backend/glue_kernels.metal` invert the routed token array for regular batches of at least eight rows. Each lane reads the contributing calls in the original order with floating-point contraction off. The inverse map replaces the token array in the staging allocation. Irregular batches and single-row decode retain the scan.
- `src/core/model.cpp` uses a shorter tail for an explicitly selected 2048-row cap on a long prompt. The 8192-row plan becomes 2048 + 2048 + 2048 + 1024 + 1024. Checkpoint boundaries and chunk splits are preserved. A recent-use score favors experts selected at least three times in the final 64 rows of a block of at least 1024 rows under that cap. `src/core/arena.cpp` ranks them after ordinary victims, with the existing half-decay across scans. The bonus never pins a slot.
- `--prefetch-width 1..9` now limits lookahead on single-row forwards. Previously such values were silently raised to ten. Demand still routes to all ten experts, and larger forwards keep the full prediction union. The tested width of eight increased demand misses while reducing wasted reads. The server equivalents are `model.advanced.prefill_block` and `model.advanced.prefetch_width`.
- `tools/prefill_block_ab.sh` compares MMA block variants to `b1024mma` and retains the unblocked MMA control. It checks `phase.prefill.first_token` and subsequent token IDs, stable repetitions, activation, block size, errors, and clamping. Invalid runs exit nonzero. A performance miss remains a reported drop.

## Attribution and rejected choices

Isolated exploratory runs varied in ambient performance, so the following comparisons guide interpretation only.

- A fixed 2048 with stock eviction saved reads (91.54 GB prefill) but left the first eight steps at 46.66 tok/s. A shorter tail alone gave 50.55. Recent-use priority alone at 2048 gave 57.83 but only 59.47 over the first 63 steps. The combined option spends roughly 11 GB more prefill reads than the fixed 2048 to improve the handoff.
- Width eight alone at 1024 cut decode reads from 89.36 to 74.89 MB per step, with 1963 → 2232 demand misses and 59.12 → 59.02 tok/s. On the short 512-token code prompt, narrowing plus indexed combine cut reads from 67.53 to 55.52 MB per step while decode slipped from 58.21 to 57.69. Avoid an unconditional prediction change.
- Deferring the router submissions to the end of each layer showed no clear independent benefit. That code and all lab environment toggles were removed.
- On the 512-token code prompt the isolated combine change reduced 224 measured GPU calls from 20.546 to 2.061 ms total (median 102 → 9 µs). The complete profiled prefill moved only from 2346 to 2337 ms. GPU event profiling was kept separate from throughput runs.

## API and numerical checks

Three sequential loopback-only `serve --config` processes used the respective app's helper and bundled kernels with isolated lock files, private configs, and the normal shared dev lock. Arena snapshots, persistent prefix files and spill were disabled. The app's server path keeps `router,idx_k` exact. One cold `POST /v1/chat/completions` sent 6865 prompt tokens. The next request reused 6848 of 6864 tokens via a checkpoint. All 128 generated IDs and both prompt hashes matched across all three processes. The outputs were capped at 64 reasoning tokens per request. A preliminary raw completion returned EOS immediately and was excluded.

| Server | Cold TTFT s | Prefill | Decode | Follow-up TTFT ms |
|---|---:|---:|---:|---:|
| Original | 11.815 | 581.05 | 54.96 | 66.68 |
| Rebuilt defaults | 11.090 | 619.02 | 55.31 | 63.56 |
| Rebuilt 2048 / 8 | 8.839 | 776.74 | 57.88 | 63.69 |

Each API row is a single smoke test. The full 8192-token prompt also passed independent teacher-forced comparisons of the rebuilt defaults and 2048 / 8 to the packaged helper. All 64 readouts in each had exact argmax agreement, maximum absolute difference zero and zero maximum relative L2 error. The 512-token code prompt matched 32/32 readouts for the isolated combine change. Timing with logits capture or comparison is excluded from the main table. A local verification script directly compared token arrays including the first token against the longest matching prompt run across all 53 bench runs, including shorter profiles and teacher-forced runs. Independent free greedy generation agreed through 768 tokens on the document prompt.

`make -s test-router` passed 40/40, `tests/run_orchestrator.sh opt` passed 30/30, `tests/run_metal.sh opt` passed 35/35. `scripts/build_gui.sh --check` built and signed an isolated app, passed all 110 headless synthetic smoke checks and reported 133 Swift tests, zero failures, one skipped (Keychain). `bash -n`, a dry run and negative fixtures verified the comparison script rejects changed first tokens, wrong block size and incorrect MMA activation. No installed app or user settings were changed.

## Reproduction

Run one model at a time on a quiet Mac with normal memory pressure. Each benchmark uses the project's shared real-run lock. Both helpers used the same NemoChonk Nano weights (3072 hidden dimension, 512 experts, top 10), Metal, int8 dense and head, chunk 64, MMA 16 active, four I/O threads, lookahead depth one, context 16384 and a 24576 MiB arena. Bench keeps `router` exact. The comparisons use a fresh measurement of the original package from `1552282` under each test condition. The candidate package was built from this branch with `scripts/build_gui.sh --check`.

The document prompt was frozen before the two changes to the packaged defaults. From the repository root, reconstruct both prompts using the historical file order and separators. The printed hashes should begin with `37809ddb6941f89b` and `16856343fcd3a572`, respectively.

```python
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

def git(*args):
    return check_output(["git", *args])

rev = "b6d8be6d3fdcaf9fee5d6c2a5ba100f9d0225b54"
files = git("ls-tree", "-r", "--name-only", rev, "docs/reports").decode().splitlines()
doc = git("show", rev + ":README.md")
for path in files:
    if path.endswith(".md"):
        doc += b"\n\n---\n\n" + git("show", rev + ":" + path)
parts = ["backend_cpu", "cpu_ops", "kvcache", "router", "weights"]
code = b"\n".join(git("show", "1552282:src/core/" + part + ".cpp") for part in parts)
out = Path("build/prefill-inputs")
out.mkdir(parents=True, exist_ok=True)
for name, data in [("docs.txt", doc), ("code.txt", code)]:
    (out / name).write_bytes(data)
    print(name, sha256(data).hexdigest())
```

Set `WEIGHTS` to the local model directory and use each app's own helper and resources. The candidate cold run uses the following command.

```sh
app=build/NemoEngine.app/Contents
tools/realrun_lock.sh "$app/Helpers/nemo" bench --kernels-dir "$app/Resources" \
  --weights-dir "$WEIGHTS" --backend metal --ctx 16384 --arena-mb 24576 \
  --prompt-file build/prefill-inputs/docs.txt --prompt 8192 --tokens 256 --temp 0 --mtp off \
  --no-arena-warm --prefill-block 2048 --prefetch-width 8
```

Use the original app and omit the last two tuning flags for the baseline. To seed a private snapshot, run the baseline once with 64 generated tokens, replacing `--no-arena-warm` with `--arena-warm-file build/prefill-inputs/frozen.bin --arena-warm-save on` and a fresh snapshot path. Reuse that path with `--arena-warm-save off` for each 256-token warm run. Keep the snapshot fixed for both prompts. Record each run separately with `--log-file` and `--summary-file`. Include the prefill event's first token when checking IDs. Rates for a decode window use its number of steps divided by their summed elapsed time.

Large-context automatic arena sizing, other machines, sustained energy, sampling quality and speculative decoding remain untested.
