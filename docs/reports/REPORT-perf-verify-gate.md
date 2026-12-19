# REPORT-perf-verify-gate — `--spec auto` gate cost calibration, cheaper verify host path, small-n verify kernels, prefetch-width A/B tool

Branch `perf-verify-gate` (base `main` 09ed57e). Item 6a of the 2026-12-19 live-serve audit (decode
REPORT §2.2 / §3.2 levers 4 + 7, cc-crosscheck P1-4). **Synthetic tensors and mini-models only; no
real-weight run was made.** Every default is unchanged: the parent decides after the real-weight
A/B below.

## 1. What changed

| # | change | where |
|---|---|---|
| 1 | **MTP gate extracted into `MtpGate`** (pure scheduling state, no model access) with an opt-in **live cost calibration**: EMA of plain-step wall time (pure plain steps only) and EMA of drafted-step wall / plain-step wall per depth (d1, d2), initialized to the old constants 1.58 / 2.1, per-sample clamped (plain: [0.5, 2]× EMA; ratio: [1.2, min(4, 2× EMA)]), used once 3 plain samples exist; d2 without 4 samples of its own = max(ratio₂, ratio₁·2.1/1.58). While MTP stays open the gate asks for one plain reference step every 64 steps (every 16 until the baseline exists). Configurable static costs, close thresholds and an exponential re-probe backoff cap. Defaults = the pre-round arithmetic, bitwise. | `src/core/spec_gate.hpp` (new) |
| 1b | AutoSession uses `MtpGate`: probe at step start, flat-prompt deferral, low-confidence disable, `update` after a drafted step with the measured step wall time minus the deferred-MTP-row flush (that cost belongs to the earlier plain steps); pure plain steps feed the baseline; `set_clock_for_test`; gate state mirrored into `AutoStats` | `src/core/model.cpp:2248` (ctor), `:2266` `now_us`, `:2271` `sync_gate_stats`, `:2324` flat prompt, `:2391` `update_mtp_gate`, `:2443` probe, `:2501` plain reference, `:2574` plain sample, `:2614` drafted sample; `src/core/model.hpp` (AutoStats fields, ctor `SpecGateConfig` param) |
| 1c | CLI: `--spec-cost-d1 C`, `--spec-cost-d2 C` (1..8), `--spec-gate-close G`, `--spec-gate-close-flat G` ((0, 2]), `--spec-cost-calib on\|off`, `--spec-gate-backoff N` (1..64). Summary `mtp.auto` gains `mtp_calibrated, mtp_cost_d1, mtp_cost_d2, mtp_gain_close, mtp_gain_ema, plain_step_us, calib_plain_samples, calib_d1_samples, calib_d2_samples, calib_plain_refs` | `src/app/engine_host.cpp:105-110,154` (`spec_gate_config`), `:179-182` validation, `:430` summary, `:992`; `src/app/engine_host.hpp`; `src/main.cpp` help |
| 2 | **No per-verify thread spawn**: `SpecTarget::verify` computes rows 1..n of the processed distributions on a persistent `RowPool` (lazy; never more workers than the largest n − 1; row 0 on the caller; each index exactly once on one thread → bitwise the serial result; lowest failing row's exception rethrown after all rows finish — deterministic, the old code rethrew first-to-arrive) | `src/core/row_pool.hpp` (new); `src/core/model.cpp:2189-2197`; `src/core/model.hpp` (SpecTarget `pool_`) |
| 3 | **Small-n wide dense kernels** `dense_matvec_{i8,fp8,bf16}_wide_t{2,4}`, `dense_group_wide_t{2,4}`, `dense_matvec_*_wide_ep_t{2,4}` (same templates, `TB` = 2 / 4) selected for n = 2 / n = 3..4 by `BackendOptions::wide_small_tb` (CLI `--wide-small-tb on\|off`, **default off**). Per token the identical fma order + `simd_sum` → bitwise the TB 8 / TB 1 passes. n = 1 and n ≥ 5 untouched | `kernels/backend/backend_kernels.metal:256,311,590`; `src/core/backend_metal.mm:452` `wide_tb`, matmul / matmul_group / matmul_ep dispatch; `src/core/backend.hpp:120` |
| 4 | **`--spec auto` honours an explicit `--prefetch-width`** (it forced 0 regardless). No flag → 0 as before; the serve config key does not count as explicit (GUI writes `prefetch_width: 0` always), so serve behaviour is unchanged. Load log reports the effective width | `src/app/engine_host.cpp:150` `effective_prefetch_width`, `:606`, `:741` |
| 4b | **`tools/prefetch_width_ab.sh`**: parent-run real-traffic A/B of decode prefetch width × spec mode × temperature, interleaved rounds, worktree-local frozen snapshot, through `tools/realrun_lock.sh`; `--dry-run`; refuses when the weights dir lacks `params.json`/`manifest.json` (existence check only); `--no-lock` only for a weights dir under `build/`; parses per-run decode-only misses / wasted / prefetch / wait per token, tok/s, p50 / p95, prints a table + decision | `tools/prefetch_width_ab.sh` (new) |
| 5 | Tests + simulator | `tests/test_orchestrator.cpp:920` `test_spec_gate`, `:1082` `test_row_pool`, `test_auto` (+ calibration block); `tests/test_metal_equiv.cpp:2061` `test_wide_small_tb`; `tests/spec_gate_sim.cpp` (new) |

Not done: config.json / GUI keys for the new knobs (the GUI test `testFlagOnlyKeysMatchTheServer`
requires every server-read advanced key to be written by the GUI; adding keys means a Swift change —
deferred until the parent picks defaults). Per-token GDP snapshots (removing the partial-accept GDP
replay), lookup-d6 disabling on low acceptance, and verify-workspace reuse were out of scope.

## 2. Correctness

- **Greedy identity**: gate changes only choose which steps draft; every drafted step is
  `speculative_verify` (exact). Greedy transcripts == golden on every AutoSession test, including
  calibration on (fake clock) and `--wide-small-tb on` on Metal.
- **Default path unchanged**: `MtpGate` with the default config replays the pre-round gate
  bit for bit — 20,735 MTP updates over 80 random outcome / low-confidence / probe sequences
  (generic + flat prompts, 459 closes), 0 mismatches in active/obs/probes/cooldowns and the
  gain / acceptance EMAs compared with `!=` on doubles. The existing `test_auto` lines are
  byte-identical to a `git archive HEAD` build of the same suite (mtp steps 20, plain 27, probes
  5, cooldowns 5, …).
- **Sampled determinism**: default (calibration off) — unchanged (same RNG draws, same schedule).
  Calibration on — the schedule depends on wall time, so a fixed seed can give a different (still
  exactly target-distributed) transcript run to run; with a deterministic clock it is
  deterministic (test). Documented in `--help`.
- **RowPool**: each index once for n = 1..9 × 300 runs; 8 persistent workers, no growth; exception
  of the lowest failing row after all rows ran; pool reusable after an exception; `sampler_probs`
  rows through the pool bitwise == serial; ThreadSanitizer clean (20,000 runs, n 1..9, injected
  exceptions; temporary driver, not committed).
- **Small TB**: 63/63 kernel cases bitwise (matmul int8 [4099 × 3072], fp8 (1, 32) [1152 × 3072],
  wide bf16 [96 × 3072]; matmul_group grouped kernel; matmul_ep act + add; n = 1..9); model level
  (int8 dense, wide, MMA off): chunk-3 prefill + decode logits on == off == on/chunk 1 bitwise;
  AutoSession greedy and sampled transcripts identical on vs off (10 drafted steps).

## 3. Tests (exact counts)

| suite | result |
|---|---|
| `tests/run_orchestrator.sh opt` | **23/23 tests, 356 checks, 0 failed** (was 21/21, 324) |
| `tests/run_orchestrator.sh san` (ASan + UBSan) | **23/23, 356 checks, 0 failed** |
| `tests/run_metal.sh opt` | **26/26 tests, 264 checks, 0 failed** (was 25/25) |
| `tests/run_metal.sh san` | **26/26, 264 checks, 0 failed** |
| `make -f tests/diag.mk nemo` | builds clean (`-Werror`); **not executed on weights** |
| `make -f tests/serve.mk test-serve-bin` | compiles (not run: `run_serve.sh` / `run_diag.sh` not in this task's list) |
| `tools/prefetch_width_ab.sh` | `--dry-run` prints the locked matrix; end to end on `build/diag_synth cpu` (`--backend cpu --no-lock`, 2 rounds × 2 specs × 2 temps × 3 widths): all runs, TSV, table, decision; auto runs log effective `prefetch_width` 16 / 12 / 0 as requested; `--no-lock` outside `build/` and missing weights both refused |
| `tests/spec_gate_sim.cpp` | builds `-Wall -Wextra -Werror`, output §4.1 |

## 4. Synthetic evidence

### 4.1 Gate economics (`build/spec_gate_sim`, real `MtpGate`, synthetic outcomes)

MTP depth 1, d1 accepted iid with probability p, true drafted-step cost c (plain = 1), ±5% uniform jitter
and a 0.2% 3× stall tail; tokens per plain-step time, 1.00 = plain decode; mean of 3 seeds ×
20,000 steps. `cal X` = calibration on, close X; `bo8` = `backoff_max 8`.

| c | p | ideal | static (default) | static bo8 | cal 0.88 | cal 0.95 | cal 1.00 | cal 0.95 bo8 |
|---|---|---|---|---|---|---|---|---|
| 1.6 | 0.30 | 1.000 | 0.958 | 0.984 | 0.960 | 0.970 | 0.975 | 0.989 |
| 1.6 | 0.56 | 1.000 | 0.981 | 0.983 | 0.983 | 0.989 | 0.990 | 0.993 |
| 1.6 | 0.70 | 1.062 | 1.052 | 1.052 | 1.051 | 1.034 | 1.020 | 1.031 |
| 1.6 | 0.85 | 1.156 | 1.152 | 1.152 | 1.150 | 1.146 | 1.134 | 1.146 |
| 2.0 | 0.45 | 1.000 | 0.889 | 0.936 | 0.946 | 0.959 | 0.963 | 0.985 |
| 2.0 | 0.56 | 1.000 | 0.861 | 0.883 | 0.949 | 0.961 | 0.966 | 0.986 |
| 2.0 | 0.70 | 1.000 | 0.860 | 0.860 | 0.952 | 0.966 | 0.971 | 0.986 |
| 2.5 | 0.56 | 1.000 | 0.746 | 0.784 | 0.931 | 0.942 | 0.945 | 0.980 |
| 2.5 | 0.70 | 1.000 | 0.700 | 0.701 | 0.932 | 0.948 | 0.952 | 0.981 |

(full table: `build/spec_gate_sim`, 15 rows.) Reading: at the quiet-box cost (1.6×) calibration is
neutral; when verify really costs 2.0–2.5× plain (live long-context / memory-pressure regime) the
static gate stays open on content it loses on (0.70–0.92× plain) while the calibrated gate closes
(0.93–0.97×, +3 … +33%). The residual 3–7% floor under calibration is the re-probe cost (every 32 /
64 steps); a larger backoff cap removes most of it (0.98–0.99×) — in this stationary model. Raising
close to 0.95 / 1.0 trades ~1.5–3% of the gain on winning content (c 1.6, p 0.7) for ~1–2% on
losing content.

### 4.2 Verify rows (CPU, `test_row_pool`, V = 262,144, engine sampling defaults)

| rows | spawn per row (pre-round) | pool | serial |
|---|---|---|---|
| 2 | 1065 µs | 1030 µs | 2076 µs |
| 3 | 1130 µs | 1118 µs | 3289 µs |
| 4 | 1208 µs | 1149 µs | 4375 µs |

Fan-out overhead alone (3 rows, empty work): spawn + join 17.6 µs, pool 6.5 µs. **Saves ~10–60 µs per
verify step** (0.05–0.3% of a 22–28 ms verify step). Finding: the rows themselves cost **~1.0–1.2 ms
of CPU per verify step on the critical path** (one `sampler_probs` over 262,144 logits ≈ 1 ms), vs
~23 µs for a plain step's sampler — part of the measured 1.6× (§6).

### 4.3 Small-n wide kernels (Metal, synthetic weights, 64 calls per command buffer, best of 5; two replicates)

| shape | n=1 (same kernel: noise) | n=2 | n=3 | n=4 |
|---|---|---|---|---|
| int8 4099 × 3072 | −9% / −4% | **−12% / −7%** | −4% / −7% | −2% / −4% |
| fp8 1152 × 3072 | +6% / +7% | **−15% / −10%** | −9% / −9% | −8% / −6% |
| int8 32768 × 3072 (lm-head stripe) | +1% / 0% | +2% / +5% | −1% / 0% | −3% / −3% |

n = 1 dispatches the identical kernel either way, so ±9% is the noise floor of this probe: the n = 2–3
gain on ≤ 4K-row projections (~1–3 µs per projection) is real but small; bandwidth-bound big
matrices are neutral. Upper-bound estimate: a few hundred dense dispatches per verify forward ×
1–2 µs ≈ **0.2–0.6 ms per n = 2 verify forward (≈1–3%)**, not the 15–25% the lever list hoped for.

## 5. Expected real-weight effect

| change | current live workload (37–104K ctx, spec auto ≈ plain) | weak-acceptance content (prose / tool chatter) | verify step |
|---|---|---|---|
| calibrated gate (+ close 0.95, backoff 4–8) | 0 – +2% | protects **5–15%** where verify ≥ 2× plain (sim: +3 … +33% at c 2.0–2.5) | — |
| RowPool | ~0 | ~0 | −0.01 … −0.06 ms |
| `--wide-small-tb on` | ~0 – +1% under auto | ~0 | −0.2 … −0.6 ms fwd (est.) |
| prefetch width under auto / off | unknown: −0.6 … −1.5 ms/token if REPORT-arena §4.2 holds on real traffic, or a loss if round-6 churn repeats | | |

The task's "verify step −15–25%" is **not** supported by this branch: the measured n = 2 verify forward
(22.1 ms vs 17.1 plain, REPORT-spec-polish) is dominated by MoE route/union IO (route 15.4 ms, io
2.8 ms); the dense TB overhead and thread spawns are small. The remaining host-side verify costs are
the ~1 ms `sampler_probs` rows and the GDP rollback replay on partial accept (§6).

## 6. Parent A/B (real weights; run nothing in parallel; build `make -f tests/diag.mk nemo` first)

All through `tools/realrun_lock.sh`; worktree-local snapshots; warm-up first; interleave arms.

**A. Gate calibration** (`tools/specchat_ab.sh` = one locked run → one TSV line; extra flags pass
through). Arms: `plain` = `--spec off`; `auto` = `--spec auto`; `cal` = `--spec auto --spec-cost-calib
on`; `cal95` = + `--spec-gate-close 0.95`; `cal95b4` = + `--spec-gate-backoff 4`.

```bash
cd ~/nemo-engine-perf-verify-gate
for cls in prose en mixed code code2 rep; do                         # writes build/ab_snap.<class>.bin
  WARM=1 tools/specchat_ab.sh build/nemo warm $cls 1.0 1 --spec off; done
for seed in 1 2 3; do for cls in prose en mixed code code2 rep; do for t in 1.0 0.7; do
  for arm in plain auto cal cal95 cal95b4; do
    case $arm in plain) F="--spec off";; auto) F="--spec auto";; cal) F="--spec auto --spec-cost-calib on";;
      cal95) F="--spec auto --spec-cost-calib on --spec-gate-close 0.95";;
      cal95b4) F="--spec auto --spec-cost-calib on --spec-gate-close 0.95 --spec-gate-backoff 4";; esac
    TOKENS=256 tools/specchat_ab.sh build/nemo $arm $cls $t $seed $F
  done; done; done; done | tee build/gate_ab.tsv
# one inspection run: what the calibration measured
tools/realrun_lock.sh build/nemo bench --weights-dir ~/nemo-engine/weights --backend metal --prompt-file tools/spec_prompt_code.txt \
  --prompt 512 --tokens 256 --spec auto --spec-cost-calib on --arena-warm-file build/ab_snap.code.bin --arena-warm-save off \
  --log-level warn --kernel-events off | tail -1 | jq .mtp.auto
# greedy identity (must be identical ids across all arms and to --spec off):
for arm in off auto cal95; do
  case $arm in off) F="--spec off";; auto) F="--spec auto";; cal95) F="--spec auto --spec-cost-calib on --spec-gate-close 0.95";; esac
  tools/realrun_lock.sh build/nemo bench --weights-dir ~/nemo-engine/weights --backend metal --prompt-file tools/spec_prompt_code.txt \
    --prompt 512 --tokens 128 --temp 0 $F --log-level info --kernel-events off --log-file build/greedy_$arm.jsonl | tail -1 >/dev/null
done
tools/specchat_ids.py 128 build/greedy_off.jsonl build/greedy_auto.jsonl    # must report identical ids
tools/specchat_ids.py 128 build/greedy_off.jsonl build/greedy_cal95.jsonl
```

Decision: make calibration the default only if (i) no class × temp median regresses > 1% vs `auto`,
(ii) prose / en / mixed `cal*` ≥ `auto` + 2% or ≥ `plain` − 1%, (iii) code / code2 / rep keep ≥ 97% of
`auto`'s gain over `plain`, (iv) greedy ids identical. Pick the close threshold / backoff arm that
satisfies all four with the best prose/en; if `mtp_cost_d1` reported by the inspection run is
< 1.7 the expected effect is ~0 (sim row c 1.6) — then keep defaults and re-test on a 32K
agent/tool prompt (`--prompt-file <long transcript> --prompt 32768`), where verify cost should be
higher.

**B. Small-n verify kernels** (verify forward size n = 2 / 3; debug profile):

```bash
for r in 1 2; do for tb in off on; do for d in 1 2; do
  tools/realrun_lock.sh build/nemo bench --weights-dir ~/nemo-engine/weights --backend metal --prompt-file tools/spec_prompt_code.txt \
    --prompt 512 --tokens 128 --temp 0 --spec mtp --mtp-depth $d --wide-small-tb $tb --arena-warm-file build/ab_snap.code.bin \
    --arena-warm-save off --log-level debug --kernel-events off --log-file build/tb_${tb}_d${d}_r$r.jsonl | tail -1 > build/tb_${tb}_d${d}_r$r.json
done; done; done
tools/spec_profile.py build/tb_*_d1_r*.jsonl build/tb_*_d2_r*.jsonl
```

Decision: `--wide-small-tb on` as default if the verify `fwd p50` at n = 2 and n = 3 drops ≥ 0.2 ms
(or ≥ 1%) in both rounds, greedy ids identical on vs off (bitwise kernels: any difference is a bug),
and a plain `--spec off` 64/64 bench p50 is unchanged within ±0.1 ms.

**C. Prefetch width** (real traffic; use a long agent/code transcript if available):

```bash
tools/prefetch_width_ab.sh --dry-run                                  # review the matrix first
tools/prefetch_width_ab.sh --prompt-file <agent_transcript.txt> --prompt 8192 --tokens 1024 \
  --widths "0 12 16" --specs "off auto" --temps "1.0 0.7" --rounds 2 -- --ctx 65536
tools/prefetch_width_ab.sh --prompt-file tools/spec_prompt_code.txt --prompt 2048 --tokens 512 --out build/pw_ab_code
```

Recommended matrix: widths 0 / 12 / 16 × spec off / auto × temp 1.0 / 0.7 × 2 interleaved rounds ×
{long agent prompt 8–32K tokens, 1024 tokens; code prompt 512–2048, 512 tokens} — 24 runs per
prompt, ~1–2 min each at 1024 tokens. The script prints the decision per spec mode: adopt W over 0
only if at both temperatures median tok/s ≥ +2% (or p50 −0.3 ms), every round agrees, decode
misses/token falls and p95 does not rise > 10%. Expected signal if it helps: misses/token −24…−38%,
p50 −0.6 … −1.5 ms; failure signature (round 6): wasted/token up, evictions up, tok/s down. A
winning auto width needs `cfg.prefetch_width` under auto changed (engine_host.cpp:606-614) or the
flag passed by the server; a winning plain width = the `prefetch_width` default. Neither default is
changed here.

## 7. Recommended defaults (pending A/B)

Keep all current defaults. Candidates, in order of expected value: (1) `--spec-cost-calib on
--spec-gate-close 0.95 --spec-gate-backoff 4` for `--spec auto` if A passes; (2) `--wide-small-tb on`
if B passes (bitwise, small); (3) prefetch width per C's printed decision. Chunk (64) and plain
prefetch width (0) untouched.

## 8. Risks

- **Gate oscillation**: a noisy cost estimate near break-even can open/close repeatedly. Mitigated by
  per-sample clamps, alpha 0.1, the unchanged min-4-observation rule and cooldowns; the sim shows no
  collapse with 10% jitter + stalls. Non-stationary content (prose → code) with a large backoff cap
  waits up to cap × 32 steps before re-probing: prefer backoff 4 over 8 until measured.
- **Sampled outputs shift** with calibration on (timing-dependent schedule) — distribution exact,
  run-to-run transcripts not reproducible for a fixed seed. Greedy unaffected. Reproducible A/Bs
  should use static `--spec-cost-d1/-d2` overrides instead of calibration.
- **Plain reference steps** cost ≤ 1 step in 64 while MTP is winning (≤ ~0.5% at gain 1.3).
- **Baseline bias**: plain samples come mostly from gate-closed periods; if context grows a lot
  between them the ratio is biased low (EMA + 64-step refresh limits this).
- **Kernel numerics**: TB 2 / 4 are the same template; bitwise checks cover all three dtypes,
  grouped and epilogue variants, n = 1..9, and model transcripts. Register pressure differs, so
  re-check `--wide-small-tb on` timing on real shapes (B).
- **RowPool**: 1–7 parked threads per live SpecTarget (one per session). Not reentrant (one verify
  at a time per SpecTarget — the existing contract).
- `--spec auto` + explicit `--prefetch-width` now takes effect (was silently ignored).

## 9. Open questions / refuted premises

- **Refuted (partly)**: "small-n kernels give verify −15–25%". Dense TB overhead is ~1–3% of a verify
  forward; the n = 2 fwd delta (+5 ms) is MoE route/union IO.
- **Refuted**: "thread spawn costs 0.5–1.3 ms per verify". Spawn overhead is ~10–60 µs; the ~1 ms is
  the `sampler_probs` work itself (262,144-wide exp + normalize per row). Next lever: sparse verify
  rows — compute p only over the min_p candidate set (`sampler_probs_ids` already finds it) and have
  `speculative_verify` read p sparsely; or skip full rows at temp 0 (argmax only). Must stay bitwise
  the dense probabilities at the accepted / residual tokens.
- **Open**: true live verify / plain cost ratio at 37–104K context under pressure — the calibrated
  summary (`mtp_cost_d1`, `plain_step_us`) now reports it; the sim says calibration only pays when it
  is ≥ ~1.8.
- **Open**: per-token GDP snapshots to drop the partial-accept GDP replay (2–4 ms per rejected verify
  in REPORT decode §3.2) — not attempted.
- **Open**: config.json / GUI exposure of the gate knobs (needs a GUI Swift change; after defaults are
  decided).
