# REPORT — `--spec auto` under sampled chat + MTP depth-2 thresholds

Branch `spec-chat` on `b002680` (commits 7346d96, 88204cd, 3cdf682). Runs: `tools/realrun_lock.sh`, Metal,
per-class worktree-local frozen snapshot `build/ab_snap.<class>.bin`, 128 tokens, configs interleaved
(`tools/specchat_ab.sh` / `specchat_rounds.sh` / `specchat_table.py`). Classes: **prose** / **mixed** = `chat
--prompt-file tools/chat_prompt_{prose,mixed}.txt` (history question / ~300 tokens of pasted python + a question).
**code / code2 / rep / en** = bench completion of `spec_prompt_{code,code2,repeat}.txt` / `mtp_prompt_en.txt`
(`--prompt 512`). `plain` and `auto0` (= b002680 `--spec auto`) are one b002680 build; `final` = this branch.

**Finding 0.** `bench`/`chat` default to temp 1.0 / top_p 1.0 / min_p 0.005 (`main.cpp:116`). The
earlier "greedy" tables (REPORT-spec-polish, the task's 55.6/66.1… numbers) were therefore sampled at
temp 1.0. True greedy needs `--temp 0`. There q_top ≡ 1, so `--mtp2-thresh/--mtp2-q2-thresh` are inert.

## 1. b002680 `--spec auto` under sampling: it lost on prose

Temp 0.7, seeds 1–3 × 3 rounds: prose chat **0.928×** plain (tok/step 1.23, acc 0.39), en **0.963×**,
mixed 1.072×, code 1.220× (2.55, 0.75), code2 0.990×, rep 1.899× (5.33, 0.83). Pooled over all seeds,
prose/en lose 1–4% at temp 0.7 and 1.0, and 2–4% at temp 0 (table in section 3).

**Diagnosis.**
- (a) The MTP gate closed only on `acc_ema < 0.55 && q_ema < 0.42`. The MTP head is confident (high q_top) on prose it predicts poorly, so under sampling the gate never closed.
- (b) Step costs in plain-step units (`tools/specchat_steps.py`, 5 classes, 60–700 context): d1 step 1.58, d1+d2 2.08–2.1, probe start +3 ms. So d1 pays above ~0.58 acceptance, and d2 needs P(d1)·P(d2|d1) > ~0.5.
- (c) At temp 0.7, q1 ≥ 0.97 → d1 lands 0.80–0.96 in every class; q1 < 0.9 → 0.3–0.6. q_top cannot tell prose from code.

## 2. Changes (AutoSession only; plain / `--spec mtp|lookup` untouched; defaults unchanged)

- **Cost-normalized MTP gate** (`model.cpp:2253`, constants `model.hpp:761-767`). EMA (α 0.15, prior 1.15) of tokens/step ÷ step cost (1.58 d1, 2.1 d2). Closes below 0.88 after 4 observations, regardless of draft confidence. The q_ema guard is removed. Re-probes reset the prior (`model.cpp:2311`).
- **Flat-prompt close at break-even.** After a flat prompt (no repeated 6-grams) the gate closes at **0.97** (`model.cpp:2178`, `model.hpp:765`). Prose d1 gain is ~0.92–0.98, above 0.88. Sampled en went 0.971×→1.004× (temp 1.0) and 0.966×→0.990× (temp 0.7). Non-flat prompts are unaffected.
- **MTP cooldown** is half the lookup window (32 steps, `model.cpp:2132`), ×2 after a repeated failed probe (`model.cpp:2207`). The **flat-prompt deferral** is halved (64 → 32 steps, `model.cpp:2166`). Task setup (en, 64 tokens), starting MTP at once vs deferring: 0.93×/0.95× vs 0.99×/1.05× plain (temp 1/0).
- **d2 also needs d1 acceptance:** `mtp_acc_ema_ >= mtp_d2_min_acc_` (0.7), on top of q_top/q2_top (`model.cpp:2403`). New ctor param `mtp_d2_min_acc` (`model.hpp:709`).
- `main.cpp:1481`: `chat --prompt-file F` (whole multi-line file = first user message). Auto token events carry `src`/`q1`/`q2` (`main.cpp:1222`). `tests/test_orchestrator.cpp:1170`: the d2 rollback case forces d2 (min_acc 0); a new case checks that the default gate closes a never-accepting MTP (golden ids).

## 3. Sampled (and greedy) A/B: plain vs auto, tok/s, tok/step, acceptance

Each cell is the mean over independent (seed, batch) cells of the per-seed ratio to the interleaved
plain run. It pools every run of the final behavior: seeds 41–44, 51–54, 61–64, 71–78 and the committed
binary on fresh seeds 81–84. n = final cells (auto0: 2–11). tok/s = plain × ratio. Temp 0: n = batches
of 2 rounds (deterministic trajectory).

| temp 0.7 | plain | auto0 (b002680) | **final** | auto0 tok/step / acc | final tok/step / acc | n |
|---|---|---|---|---|---|---|
| prose chat | 66.4 | 64.5 (0.972×) | **67.2 (1.012×)** | 1.21 / 0.35 | 1.19 / 0.54 | 12 |
| en raw prose | 64.1 | 61.4 (0.958×) | **63.6 (0.993×)** | 1.25 / 0.39 | 1.10 / 0.46 | 12 |
| mixed chat | 55.4 | 57.7 (1.042×) | **57.2 (1.034×)** | 2.09 / 0.61 | 1.75 / 0.62 | 12 |
| code | 55.3 | 63.1 (1.140×) | **68.0 (1.228×)** | 2.35 / 0.70 | 2.40 / 0.75 | 12 |
| code2 | 56.1 | 56.7 (1.011×) | **65.3 (1.164×)** | 1.50 / 0.67 | 2.30 / 0.77 | 12 |
| rep | 60.9 | 110.7 (1.816×) | **110.4 (1.811×)** | 5.28 / 0.82 | 5.43 / 0.83 | 4 |
| **temp 1.0** (CLI default) | | | | | | |
| prose chat | 66.3 | 65.5 (0.989×) | **66.2 (0.999×)** | 1.10 / 0.33 | 1.10 / 0.47 | 12 |
| en raw prose | 63.8 | 62.2 (0.975×) | **63.9 (1.001×)** | 1.23 / 0.51 | 1.12 / 0.44 | 12 |
| mixed chat | 55.7 | 58.8 (1.057×) | **57.4 (1.030×)** | 2.05 / 0.65 | 1.79 / 0.65 | 12 |
| code | 55.5 | 61.8 (1.112×) | **65.1 (1.173×)** | 2.14 / 0.69 | 2.21 / 0.75 | 20 |
| code2 | 56.6 | 58.4 (1.032×) | **58.0 (1.025×)** | 1.33 / 0.61 | 1.48 / 0.71 | 12 |
| rep | 59.3 | 111.0 (1.872×) | **113.2 (1.910×)** | 5.31 / 0.84 | 5.42 / 0.84 | 2 |
| **temp 0 (greedy)** | | | | | | |
| prose chat | 66.3 | 63.7 (0.960×) | **67.4 (1.016×)** | 1.01 / 0.12 | 1.21 / 0.59 | 3 |
| en raw prose | 65.0 | 63.5 (0.977×) | **64.8 (0.997×)** | 1.06 / 0.44 | 1.09 / 0.50 | 3 |
| mixed chat | 57.2 | 60.3 (1.054×) | **58.9 (1.030×)** | 1.43 / 0.73 | 1.65 / 0.67 | 3 |
| code | 55.7 | 89.4 (1.604×) | **86.5 (1.552×)** | 3.94 / 0.96 | 3.71 / 0.94 | 3 |
| code2 | 57.7 | 62.0 (1.076×) | **66.9 (1.160×)** | 1.46 / 0.80 | 2.43 / 0.78 | 3 |
| rep | 62.4 | 111.3 (1.785×) | **112.3 (1.800×)** | 5.57 / 0.83 | 5.52 / 0.83 | 3 |

Every final cell is ≥ plain −1%. A single 4-seed batch swings ±3–5%: sampled trajectories diverge,
and one seed's content can hit colder experts. E.g. code2 at temp 1.0, seed 81: plain-step p50 was 20.1 ms
vs 17.1 ms in the plain run, giving 0.84× in that cell. Task "known" setup (64 tokens, seed 1234, temp 1.0,
3 rounds): code 1.28× (auto0 1.15×), rep 1.84× (1.85×), en 0.99× (1.00×). The en number was measured
before the flat close, which only closes earlier.

## 4. MTP depth-2 threshold sweep (final gate, temp 0.7, seeds 21–24)

| `--mtp2-thresh / --mtp2-q2-thresh` | 0.5/0.3 | **0.6/0.35** | 0.7/0.35 | 0.8/0.5 | 0.9/0.6 |
|---|---|---|---|---|---|
| code vs plain (56.2) | 1.193× | **1.190×** | 1.172× | 1.125× | 1.140× |
| code2 vs plain (56.2) | 1.139× | **1.133×** | 1.174× | 1.155× | 1.169× |

Every point is within seed noise, and none wins on both prompts. Greedy makes them inert (q ≡ 1). Prose is
unaffected, since the gate closes MTP there before d2 matters. The offline simulator (`tools/specchat_sim.py`)
preferred 0.9/0.6, but the live runs contradict it. Not run: 0.55/0.3, 0.6/0.3, 0.65/0.4, which lie inside
the flat 0.5–0.7 span. The d2 gate that mattered was d1 acceptance. `mtp_d2_min_acc` 0.6 vs 0.7, measured:
greedy code +2.5% (recovers b002680's 1.60×), mixed −1..+3%, but code at temp 1.0 **−4%** over 12 seeds
(marginal d2 misses drag the gain EMA under 0.88 and close MTP). Prose/en: equal.
**Decision: keep 0.6 / 0.35 (defaults unchanged) and min_acc 0.7.**

## 5. Acceptance status

- **Greedy identity:** plain vs final auto (temp 0, 64 tokens) has identical ids on en / code / rep (sha 8346595cf7db3d24 / 83c15a82a5643c4b / efcccd966287daad, `tools/specchat_ids.py`).
- **Suites (final tree), all green:** `run_metal.sh all` 18/18 + 18/18; `run_diag.sh all` 12/12 (573 checks) + 7/7; `run_orchestrator.sh` 17/17 + 17/17 (269); `make test-router` 29/29; kvsam 19/19 (18622).
- **Defaults:** `--spec` default off, thresholds unchanged. The root Makefile and the shared ~/.cache snapshot were not touched.

## 6. Gaps

- **Mixed chat:** auto gains +3% vs b002680's +4–6%. The cost gate closes MTP during the answer's prose part (plain steps 6–31/run), and d2 runs less often. This is the price of the prose protection; min_acc 0.6 recovers part of it but costs code at temp 1.0.
- **Greedy code** 1.55× vs 1.60× for b002680 (one d1 miss blocks the next d2). **code2 at temp 1.0:** +2.5%, the same as b002680; its sampled continuations often wander into docstring prose.
- **Verdict:** sampled chat benefits from `--spec auto` only when the reply has structure (code, repeats, quoted context). On plain prose it is now neutral (±1%), no longer a 1–7% loss. It is still not recommended as a default.
- **Thin or unmeasured:** `tools/specchat_sim.py` is 2–5% optimistic on prose-like classes and mis-ranks strict d2 thresholds (screening only). Rep at temp 1.0 has n = 2. Multi-turn chat (a second turn's start() after a long history) was not measured.
