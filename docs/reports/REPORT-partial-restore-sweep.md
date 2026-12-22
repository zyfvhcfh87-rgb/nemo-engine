# Restoring a fraction of the Nano expert arena

22 December 2026 · M5 Max, 64 GiB · `codex/partial-restore-sweep` based on `c2d4bc1f75cc41e2ef20918c5e71419dcef736fa`

**The shipping default is now 50% of saved expert entries.** Set `--arena-restore-pct 100` or `model.advanced.arena_restore_pct = 100` for the previous full restore. Zero validates the snapshot and skips restore reads. The arena can still fill to its original capacity.

**Why half?** In the 8,192 + 256 test, the 50% configuration completed launch through exit in 17.030 s median, a saving of 0.936 s (5.2%) vs empty and 2.631 s (13.4%) vs full. All three half runs beat both controls, including the fastest empty run. Half kept 82.7% of the prefill time saving and 88.4% of the combined prefill + decode saving, computed from respective medians. Launch to first token improved by 0.914 s vs empty and 2.633 s vs full.

**25% was the first tested fraction with a median below both controls.** It kept only 31.7% of the long prefill benefit and its wall range overlapped empty. There are no measurements between 0 and 25%. At 512 + 64, half beat empty by just 0.091 s median. The ranges overlapped and half read more bytes. Full had the fastest after-init prefill on both workloads. There is no general decode gain or universal optimum established here.

## Scope and method

- Local NemoChonk Nano MXFP4 weights. One freshly launched packaged `bench` helper per trial, bundled kernels, Metal, int8 dense and LM head, exact router, chunk 64, prefill block 1024, MMA experts 16 active, LRU, 4 normal cached I/O threads, depth 1, automatic width (0), 8 private `F_NOCACHE` restore threads, resident at load, context 16384, temperature 0 and MTP off. No benchmark reused KV. The operative variable within each sweep was `--arena-restore-pct`.
- Every run requested 24 GiB (24,576 MiB), received 7,710 slots of 3,342,336 bytes, or 25,769,410,560 bytes usable, with no clamp. The setting limits initial content only. Percentages select 0, 1,927, 3,855, 5,782 or 7,710 entries using integer floor. All metadata is validated even at zero, including unselected records. The file stores the coldest first, with SLRU probation before protected entries. The existing capacity cutoff takes the hottest tail and submits it MRU first. No new snapshot format, saved order, prediction or eviction policy.
- One read-only copy of the historical snapshot from [the prior experiment](REPORT-local-prefill-decode.md), seeded with the 8K document and 64 generated tokens. This favors the document task. SHA-256 `54a9ca83416936f2855528d60bcbc7ec0b35e9f3e7b698f8e569d45a0652aae1`, checked around runs. Writeback off. The 0% control exercises the same snapshot validation with zero expert restore reads. The 512-token test uses `tools/spec_prompt_code.txt`, a different prompt and output length, so it tests transfer without isolating prompt length alone.
- Each workload ran in three rounds, in order `0 75 25 100 50`, `50 100 0 25 75`, `25 50 75 0 100`. Each real process held the project-wide dev lock. Memory pressure and competing jobs were checked around each run. No reboot or cache purge. The OS file cache was left warm between trials and evolved normally. The first empty document launch saw expert mapping residency of 0.10% at init and swap usage grew from 2,960 to 3,601 MiB. This 21.453 s trial is included. Mapping residency is a per-run proxy after init, not a pre-launch file cache census. No physical SSD or energy measurement.
- Every run matched the prior packaged greedy reference token for token, including the first ID from the prefill event, with zero I/O or restore failures. There were 4,800 generated token comparisons across the two primary sweeps. This checks those sequences only, without a logits or sampling equivalence claim.

## Timing and accounting

Tables show **median [minimum–maximum]** across trials, with a single value when equal at displayed precision. All GB are decimal. Each metric is aggregated independently.

Launch through exit uses a monotonic clock around the shared lock wrapper, helper and teardown. Ready and first-token times align the launch epoch with the log epoch and use the `init` and `phase/prefill` timestamps. There was no lock contention. After-init TTFT equals the timed prefill here. Differences use the original unrounded values. Decode uses 255 or 63 subsequent steps. The historical engine `wall_ms` ends before teardown (`src/app/engine_host.cpp`, `E.wall_us_frozen`). The old 3.81 s derived overhead was an estimate from separate medians. Here the measured median launch-to-ready difference for full vs empty was 3.695 s on the long test.

Dense warm-up, metadata validation and submission, the remaining wait for asynchronous restore, and Metal residency are separate observed intervals. Their clocks can overlap and omit other startup work. The wait is only the blocked portion. For the long workload, going from half to full raised the wait from 0.659 to 2.324 s and residency from 0.512 to 1.968 s. Startup cost was nonlinear. A constant GB/s model misses that transition.

Hit rate is hits divided by hits plus misses, taken as phase deltas. Demand reads use misses because the wave path can bypass the `demand_issued` counter. Prefetch counts are `prefetch_issued`. Counts multiplied by the fixed span give issued GB. Completions use `bytes_read`. Five short runs carried 1–49 requests across the prefill boundary. All issued and completed reads reconcile over each run. Restore bytes are counted separately and included once in total.

## 8,192 document tokens + 256 generated

| Metric | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Launch through exit, s | 17.965 [17.642–21.453] | 17.668 [17.259–17.797] | 17.030 [16.733–17.333] | 18.572 [18.367–18.618] | 19.661 [19.520–21.081] |
| Engine wall, s | 17.719 [17.413–20.685] | 17.404 [16.901–17.432] | 16.612 [16.341–16.952] | 18.302 [18.136–18.337] | 19.348 [19.242–20.783] |
| Launch to ready, s | 2.873 [2.806–3.898] | 3.092 [3.074–3.128] | 3.383 [3.378–3.556] | 5.228 [5.176–5.283] | 6.567 [6.539–6.877] |
| Launch to first token, s | 12.752 [12.639–16.097] | 12.401 [12.107–12.458] | 11.839 [11.596–11.923] | 13.299 [13.293–13.385] | 14.472 [14.416–15.769] |
| Prefill / after-init TTFT, s | 9.916 [9.735–12.171] | 9.278 [9.002–9.300] | 8.250 [8.181–8.512] | 8.071 [8.040–8.086] | 7.903 [7.817–8.861] |
| Decode, s | 4.289 [4.258–4.451] | 4.428 [4.276–4.514] | 4.257 [4.235–4.517] | 4.486 [4.236–4.525] | 4.359 [4.313–4.496] |
| Prefill + decode, s | 14.367 [13.993–16.460] | 13.727 [13.277–13.793] | 12.506 [12.415–13.029] | 12.565 [12.308–12.572] | 12.262 [12.130–13.358] |
| Prefill, tok/s | 826.1 [673.1–841.5] | 882.9 [880.9–910.0] | 993.0 [962.4–1001.4] | 1015.0 [1013.1–1018.9] | 1036.6 [924.5–1047.9] |
| Decode, tok/s | 59.45 [57.29–59.89] | 57.59 [56.49–59.64] | 59.91 [56.46–60.22] | 56.85 [56.36–60.19] | 58.50 [56.71–59.13] |
| First 8 steps, tok/s | 56.73 [54.02–57.07] | 51.33 [50.65–54.67] | 60.97 [51.87–61.33] | 57.06 [55.66–61.14] | 51.61 [50.31–52.80] |
| Remaining steps, tok/s | 59.55 [57.41–59.99] | 57.82 [56.70–59.82] | 59.86 [56.62–60.20] | 56.89 [56.33–60.16] | 58.75 [56.95–59.36] |
| Decode p95, ms | 21.36 [21.01–21.57] | 21.35 [21.04–21.63] | 20.79 [20.63–21.44] | 21.82 [21.08–22.25] | 21.70 [21.24–21.77] |
| Peak footprint, GB | 30.83 | 30.83 | 30.83 | 30.83 | 30.83 |

| Startup | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Restored slots | 0 | 1927 | 3855 | 5782 | 7710 |
| Restored GB | 0.000 | 6.441 | 12.885 | 19.325 | 25.769 |
| Dense warm-up, s | 1.152 [1.050–1.172] | 1.156 [1.156–1.168] | 1.168 [1.152–1.182] | 1.153 [1.149–1.169] | 1.164 [1.154–1.186] |
| Validation + submit, ms | 1.003 [0.987–1.023] | 1.361 [1.243–1.396] | 1.487 [1.430–1.495] | 1.404 [1.394–1.546] | 1.511 [1.454–1.625] |
| Blocked on restore, s | 0.000 | 0.303 [0.301–0.309] | 0.659 [0.579–0.663] | 1.314 [1.311–1.395] | 2.324 [2.296–2.440] |
| Metal residency, s | 0.631 [0.625–1.486] | 0.564 [0.555–0.568] | 0.512 [0.503–0.558] | 1.687 [1.567–1.773] | 1.968 [1.962–2.218] |
| Dense pages resident at init, % | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Expert pages resident at init, % | 7.43 [0.10–7.57] | 7.70 [7.08–7.80] | 7.31 [7.08–7.65] | 7.97 [6.29–8.00] | 8.14 [8.13–8.42] |

| Expert traffic | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill hit % | 94.48 [94.47–94.48] | 94.36 [94.35–94.37] | 93.70 [93.70–93.71] | 93.06 | 93.01 [92.99–93.02] |
| Prefill demand reads | 4697 [4697–4708] | 4800 [4795–4804] | 5359 [5350–5362] | 5904 [5903–5906] | 5950 [5937–5963] |
| Prefill demand GB | 15.699 [15.699–15.736] | 16.043 [16.027–16.057] | 17.912 [17.881–17.922] | 19.733 [19.730–19.740] | 19.887 [19.843–19.930] |
| Prefill prefetch reads | 36701 [36685–36719] | 34336 [34320–34340] | 32141 [32130–32180] | 32185 [32183–32208] | 30838 [30823–30859] |
| Prefill prefetch GB | 122.667 [122.614–122.727] | 114.762 [114.709–114.776] | 107.426 [107.389–107.556] | 107.573 [107.566–107.650] | 103.071 [103.021–103.141] |
| Prefill issued GB | 138.366 [138.313–138.463] | 130.802 [130.752–130.819] | 125.308 [125.301–125.478] | 127.313 [127.300–127.380] | 122.951 [122.914–123.028] |
| Prefill completed GB | 138.366 [138.313–138.463] | 130.802 [130.752–130.819] | 125.308 [125.301–125.478] | 127.313 [127.300–127.380] | 122.951 [122.914–123.028] |
| Prefill outstanding at end | 0 | 0 | 0 | 0 | 0 |
| Decode hit % | 97.23 [97.23–97.25] | 97.32 [97.32–97.33] | 97.50 [97.48–97.50] | 97.40 [97.38–97.40] | 97.25 [97.25–97.27] |
| Decode demand reads | 1977 [1967–1978] | 1911 [1909–1913] | 1784 [1783–1796] | 1855 [1855–1869] | 1961 [1950–1967] |
| Decode demand GB | 6.608 [6.574–6.611] | 6.387 [6.381–6.394] | 5.963 [5.959–6.003] | 6.200 [6.200–6.247] | 6.554 [6.518–6.574] |
| Decode prefetch reads | 4853 [4853–4863] | 4662 [4657–4678] | 4480 [4448–4499] | 4607 [4568–4607] | 4765 [4760–4817] |
| Decode prefetch GB | 16.220 [16.220–16.254] | 15.582 [15.565–15.635] | 14.974 [14.867–15.037] | 15.398 [15.268–15.398] | 15.926 [15.910–16.100] |
| Decode issued GB | 22.831 [22.795–22.862] | 21.962 [21.959–22.023] | 20.936 [20.826–21.040] | 21.598 [21.515–21.598] | 22.464 [22.444–22.674] |
| Decode completed GB | 22.831 [22.795–22.862] | 21.962 [21.959–22.023] | 20.936 [20.826–21.040] | 21.598 [21.515–21.598] | 22.464 [22.444–22.674] |
| Decode outstanding at end | 0 | 0 | 0 | 0 | 0 |
| All GB incl. restore | 161.198 [161.174–161.258] | 159.216 [159.205–159.219] | 159.232 [159.012–159.299] | 168.223 [168.220–168.236] | 171.261 [171.128–171.395] |

Half cut prefill reads by 13.06 GB at a cost of 12.88 GB up front. Total traffic fell about 1.97 GB vs empty and 12.03 GB vs full. Full saved 15.41 GB of prefill traffic for 25.77 GB read at load. A declining prefill hit percentage alongside a lower read count reflects changes in demand and speculative work. Half had more demand misses and fewer prefetches. Hit percentage alone cannot tell us whether a frequency ranking would do better.

## 512 code tokens + 64 generated

| Metric | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Launch through exit, s | 6.889 [6.720–6.890] | 6.917 [6.774–6.919] | 6.798 [6.759–6.954] | 7.913 [7.893–8.448] | 9.440 [9.297–9.706] |
| Engine wall, s | 6.581 [6.426–6.637] | 6.604 [6.468–6.607] | 6.491 [6.445–6.632] | 7.690 [7.673–8.250] | 9.181 [9.063–9.460] |
| Launch to ready, s | 2.730 [2.594–2.787] | 3.068 [2.932–3.074] | 3.320 [3.256–3.464] | 4.787 [4.763–5.298] | 6.491 [6.380–6.772] |
| Launch to first token, s | 5.061 [4.898–5.113] | 5.052 [4.915–5.055] | 4.953 [4.903–5.098] | 6.137 [6.115–6.695] | 7.579 [7.466–7.861] |
| Prefill / after-init TTFT, s | 2.325 [2.304–2.329] | 1.983 [1.976–1.985] | 1.633 [1.632–1.646] | 1.351 [1.350–1.397] | 1.087 [1.084–1.088] |
| Decode, s | 1.011 [1.011–1.013] | 1.045 [1.044–1.050] | 1.025 [1.025–1.032] | 1.048 [1.047–1.049] | 1.089 [1.088–1.091] |
| Prefill + decode, s | 3.337 [3.317–3.340] | 3.028 [3.026–3.029] | 2.658 [2.657–2.677] | 2.399 [2.397–2.446] | 2.177 [2.172–2.178] |
| Prefill, tok/s | 220.2 [219.8–222.2] | 258.1 [257.9–259.1] | 313.6 [311.1–313.7] | 378.9 [366.5–379.3] | 470.9 [470.8–472.4] |
| Decode, tok/s | 62.31 [62.21–62.32] | 60.29 [60.02–60.34] | 61.44 [61.06–61.47] | 60.13 [60.05–60.15] | 57.83 [57.77–57.90] |
| First 8 steps, tok/s | 59.16 [58.97–59.24] | 56.61 [54.21–56.71] | 58.33 [58.00–58.44] | 57.77 [57.46–57.78] | 55.24 [55.07–56.23] |
| Remaining steps, tok/s | 62.79 [62.72–62.80] | 60.91 [60.87–60.97] | 61.92 [61.46–62.02] | 60.52 [60.39–60.54] | 58.16 [58.07–58.34] |
| Decode p95, ms | 17.79 [17.73–18.00] | 19.53 [19.11–19.58] | 19.34 [18.91–19.43] | 19.43 [19.16–19.71] | 20.00 [19.68–20.35] |
| Peak footprint, GB | 30.76 | 30.76 | 30.76 | 30.76 | 30.76 [30.76–30.77] |

| Startup | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Restored slots | 0 | 1927 | 3855 | 5782 | 7710 |
| Restored GB | 0.000 | 6.441 | 12.885 | 19.325 | 25.769 |
| Dense warm-up, s | 1.067 [0.973–1.152] | 1.073 [1.068–1.082] | 1.070 [0.996–1.080] | 1.071 [1.070–1.071] | 1.071 [1.068–1.072] |
| Validation + submit, ms | 0.980 [0.958–0.999] | 1.204 [1.182–1.266] | 1.325 [1.226–1.501] | 1.481 [1.295–1.521] | 1.427 [1.343–1.486] |
| Blocked on restore, s | 0.000 | 0.364 [0.204–0.368] | 0.805 [0.594–0.810] | 1.204 [1.187–1.651] | 2.255 [2.132–2.504] |
| Metal residency, s | 0.552 [0.546–0.631] | 0.495 [0.495–0.505] | 0.445 [0.437–0.451] | 1.376 [1.373–1.435] | 2.032 [2.030–2.074] |
| Dense pages resident at init, % | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Expert pages resident at init, % | 7.87 [6.76–7.90] | 7.53 [7.12–7.70] | 7.35 [7.19–7.51] | 7.71 [4.70–7.86] | 8.15 [7.70–8.22] |

| Expert traffic | 0% | 25% | 50% | 75% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill hit % | 80.70 | 83.08 | 85.81 | 88.61 | 89.91 |
| Prefill demand reads | 1569 | 1375 | 1153 | 926 | 820 |
| Prefill demand GB | 5.244 | 4.596 | 3.854 | 3.095 | 2.741 |
| Prefill prefetch reads | 7527 | 6346 | 5159 | 4142 | 3255 |
| Prefill prefetch GB | 25.158 | 21.210 | 17.243 | 13.844 | 10.879 |
| Prefill issued GB | 30.402 | 25.806 | 21.097 | 16.939 | 13.620 |
| Prefill completed GB | 30.402 [30.325–30.402] | 25.789 [25.642–25.803] | 21.097 [21.093–21.097] | 16.939 | 13.620 |
| Prefill outstanding at end | 0 [0–23] | 5 [1–49] | 0 [0–1] | 0 | 0 |
| Decode hit % | 98.38 [98.36–98.39] | 97.93 | 98.46 [98.46–98.47] | 98.10 [98.09–98.10] | 97.83 [97.77–97.85] |
| Decode demand reads | 285 [284–289] | 366 | 272 [270–272] | 336 [335–337] | 382 [379–393] |
| Decode demand GB | 0.953 [0.949–0.966] | 1.223 | 0.909 [0.902–0.909] | 1.123 [1.120–1.126] | 1.277 [1.267–1.314] |
| Decode prefetch reads | 1098 [1079–1099] | 1146 | 852 [845–852] | 1000 [987–1003] | 1060 [1050–1089] |
| Decode prefetch GB | 3.670 [3.606–3.673] | 3.830 | 2.848 [2.824–2.848] | 3.342 [3.299–3.352] | 3.543 [3.509–3.640] |
| Decode issued GB | 4.619 [4.572–4.626] | 5.054 | 3.757 [3.727–3.757] | 4.465 [4.419–4.479] | 4.820 [4.776–4.953] |
| Decode completed GB | 4.626 [4.619–4.649] | 5.070 [5.057–5.217] | 3.757 [3.727–3.760] | 4.465 [4.419–4.479] | 4.820 [4.776–4.953] |
| Decode outstanding at end | 0 | 0 | 0 | 0 | 0 |
| All GB incl. restore | 35.021 [34.974–35.028] | 37.300 | 37.738 [37.708–37.738] | 40.730 [40.683–40.743] | 44.209 [44.166–44.343] |

Half kept about 56% of the short prefill time benefit but raised total logical reads by 2.72 GB vs empty. Empty had the highest median short decode rate. Treat the small change in wall time as inconclusive.

## Packaged server and same-prefix requests

Each row is a single private `serve --config` launch with the new app helper and its Resources on a dynamic loopback port. `GET /admin/config` and `GET /admin/status` verified the effective setting, slots, successful bytes, no restore failures, the dev lock and full arena capacity. These measurements predate the default change. The omitted key selected 100% in this build. The explicit 50% row used the setting that now ships. Times below separate model load from the first request. They exclude GUI startup.

| Setting | Restored | Load, s | First TTFT, s | Prefill, tok/s | Decode, tok/s | Follow-up TTFT, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 2.445 | 10.190 | 673.7 | 55.9 | 63.9 |
| 50% | 3855 | 3.094 | 7.717 | 889.7 | 57.0 | 63.2 |
| omitted (then 100%) | 7710 | 6.567 | 7.269 | 944.5 | 57.4 | 61.8 |

The first request used 6,865 uncached prompt tokens. A second request changed the question over the same document, reusing 6,848 of 6,864 tokens from an in-memory KV checkpoint. Persistent prefixes and spill were disabled. The 62–64 ms follow-up TTFT primarily reflects KV reuse. All six prompt token hashes, response token arrays and usage records matched the prior API references. Each response was capped at 64 reasoning tokens. This was a real helper and API test with a private config. The installed app and live GUI were left alone.

## Background refill experiment

A separate instrumented binary used the 8,192 + 256 workload, the same resources, the same validation, snapshot and arena, and matched synchronous controls. The first two rounds ran in mirrored order, then a third rotation. There were three runs per mode. In the mode labels, the first number is the synchronous percentage and the second is the number of refill workers.

- **0 workers** is the synchronous control in this binary. Compare against these first because the experiment adds instrumentation and ran later.
- **4 workers** read the remaining saved records MRU first into private buffers after the existing restore wait and Metal residency pass. Reads use a separate no-cache file handle. This overlaps early prefill. It does not overlap the dense loading step.
- **1 worker** adds admission throttling. When live arena I/O is outstanding the worker waits and rechecks. Already-submitted reads cannot be preempted. This is application-level admission control, without an OS scheduling guarantee.
- Each worker rechecks for an absent key and free slot under the arena mutex before copying a completed span to the cold end. Ordinary requests never wait on a background key. Duplicate reads or late arrivals are discarded. The experiment stops on saturation, cancels at unload and joins workers before destruction. It never evicts active work to recreate the old snapshot. Only LRU, resident-at-load and writeback-off were tested.
- Coverage counts original snapshot keys ready when refill stops, including keys loaded by normal work. No trial reached 7,710 original keys at that point. Time to complete restoration of the original set was therefore unobserved. Demand latency is the mean time from demand submission to callback over the whole prefill, including queueing. Changed miss mixes and work outside the overlap window prevent isolating device contention from this number.

### Refill and interference

| Mode | Refill elapsed, s | GB read | Published | Discarded | Already present | Waits | Coverage % | Demand ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-0 | — | — | — | — | — | — | — | 37.38 [35.75–37.60] |
| 25-0 | — | — | — | — | — | — | — | 27.57 [26.38–29.07] |
| 50-0 | — | — | — | — | — | — | — | 20.32 [17.94–21.02] |
| 100-0 | — | — | — | — | — | — | — | 18.72 [17.85–19.88] |
| 0-4 | 1.982 [1.974–1.994] | 16.71 [16.58–16.71] | 4995 [4956–4996] | 4 [3–4] | 239 [239–246] | 0 | 73.5 [73.2–74.3] | 23.01 [21.83–25.10] |
| 25-4 | 1.394 [1.392–1.398] | 13.37 | 3998 | 3 | 0 | 0 | 81.8 [81.7–81.8] | 23.18 [22.25–24.46] |
| 0-1 | 2.410 [2.405–2.617] | 2.05 [2.01–2.27] | 612 [601–680] | 0 | 0 | 5601 [5561–6137] | 43.1 [42.5–43.2] | 37.93 [33.59–50.02] |
| 25-1 | 1.901 [1.894–1.903] | 2.05 [1.96–2.10] | 613 [587–628] | 0 | 0 | 3898 [3859–3906] | 49.5 [49.3–49.5] | 24.75 [24.07–25.80] |

| Mode | Ready, s | Launch to first, s | Wall, s | Prefill, tok/s | Decode, tok/s | Decode hit % | Total GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0-0 | 2.806 [2.786–3.136] | 12.991 [12.920–13.240] | 18.371 [17.965–18.856] | 806.6 [785.9–839.8] | 55.26 [54.25–59.86] | 97.23 [97.23–97.24] | 161.18 [160.99–161.23] |
| 25-0 | 3.087 [3.086–3.125] | 12.918 [12.533–13.319] | 18.326 [17.830–18.931] | 836.0 [803.0–873.6] | 54.60 [52.55–56.19] | 97.32 [97.31–97.32] | 159.26 [159.22–159.37] |
| 50-0 | 3.421 [3.365–4.133] | 13.000 [12.458–13.165] | 18.333 [17.928–18.608] | 904.0 [858.0–910.0] | 54.97 [54.57–55.44] | 97.49 [97.48–97.49] | 159.44 [159.40–159.45] |
| 100-0 | 6.858 [6.756–6.892] | 15.837 [15.004–16.314] | 21.736 [20.513–21.765] | 919.0 [859.7–1009.5] | 53.71 [50.77–54.74] | 97.25 [97.25–97.26] | 171.25 [171.03–171.48] |
| 0-4 | 2.862 [2.852–2.912] | 12.600 [12.466–13.117] | 18.000 [17.880–18.925] | 848.7 [800.8–856.2] | 54.72 [51.75–54.84] | 97.43 [97.41–97.43] | 164.37 [164.33–164.55] |
| 25-4 | 3.169 [3.141–3.253] | 12.239 [11.754–12.491] | 17.733 [16.915–17.937] | 906.9 [879.5–968.2] | 55.58 [54.41–59.85] | 97.36 [97.35–97.37] | 169.38 [169.16–169.38] |
| 0-1 | 2.797 [2.793–2.831] | 13.452 [13.260–15.010] | 19.095 [18.629–20.433] | 773.6 [672.5–785.1] | 54.54 [52.27–55.48] | 97.28 | 160.55 [160.53–161.15] |
| 25-1 | 3.078 [3.074–3.080] | 12.829 [12.481–12.966] | 18.410 [18.217–18.618] | 843.1 [830.7–874.1] | 53.57 [52.49–54.25] | 97.37 [97.36–97.37] | 159.05 [158.90–159.11] |

**Keep background refill experimental.** The quickest background variant, 25-4, took 12.239 s to first token and 17.733 s to exit. Its instrumented 50-0 control took 13.000 and 18.333 s respectively. The ranges overlapped. Even against the fastest instrumented synchronous median (25-0), 25-4 cut wall time by 0.593 s, but read another 10.11 GB. In round two 25-4 lost both metrics to 50-0 by a small margin. Against the primary packaged 50% result it missed both targets (11.839 s and 17.030 s). The later instrumented controls themselves ran slower, so avoid assigning all of this difference to the algorithm. Against 50-0, total reads rose from 159.44 to 169.38 GB. Decode hit rate was comparable with full restore (97.36% vs 97.25%).

Four workers after 25% read 4,001 more spans and published 3,998 in each run. At the stop point, 81.8% of snapshot keys were ready. The one-worker gate admitted only around 600 reads per run. Whole-prefill demand latency with four workers fell from 27.57 to 23.18 ms versus synchronous 25%, while throttling at 0% moved from 37.38 to 37.93 ms. These means cannot rule out short stalls. No mode demonstrated a consistent advantage sufficient to justify shipping a concurrent reader. The project implementation includes only the synchronous fraction setting.

<details>
<summary>Detailed background results</summary>

The same column definitions and units apply. Restored GB in the startup table counts only the synchronous fraction. Total GB includes completed background reads, even discarded ones.

| Metric | 0-0 | 25-0 | 50-0 | 100-0 | 0-4 | 25-4 | 0-1 | 25-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch through exit, s | 18.371 [17.965–18.856] | 18.326 [17.830–18.931] | 18.333 [17.928–18.608] | 21.736 [20.513–21.765] | 18.000 [17.880–18.925] | 17.733 [16.915–17.937] | 19.095 [18.629–20.433] | 18.410 [18.217–18.618] |
| Engine wall, s | 18.123 [17.446–18.473] | 18.106 [17.581–18.691] | 18.116 [17.617–18.363] | 21.459 [20.269–21.494] | 17.779 [17.634–18.567] | 17.342 [16.532–17.697] | 18.854 [18.374–20.206] | 18.051 [17.887–18.243] |
| Launch to ready, s | 2.806 [2.786–3.136] | 3.087 [3.086–3.125] | 3.421 [3.365–4.133] | 6.858 [6.756–6.892] | 2.862 [2.852–2.912] | 3.169 [3.141–3.253] | 2.797 [2.793–2.831] | 3.078 [3.074–3.080] |
| Launch to first token, s | 12.991 [12.920–13.240] | 12.918 [12.533–13.319] | 13.000 [12.458–13.165] | 15.837 [15.004–16.314] | 12.600 [12.466–13.117] | 12.239 [11.754–12.491] | 13.452 [13.260–15.010] | 12.829 [12.481–12.966] |
| Prefill / after-init TTFT, s | 10.156 [9.755–10.424] | 9.799 [9.378–10.202] | 9.062 [9.002–9.548] | 8.914 [8.115–9.529] | 9.652 [9.568–10.230] | 9.033 [8.461–9.314] | 10.589 [10.435–12.181] | 9.717 [9.371–9.861] |
| Decode, s | 4.614 [4.260–4.700] | 4.671 [4.538–4.852] | 4.639 [4.599–4.673] | 4.748 [4.658–5.022] | 4.660 [4.650–4.927] | 4.588 [4.261–4.686] | 4.676 [4.596–4.879] | 4.760 [4.700–4.858] |
| Prefill + decode, s | 14.771 [14.015–15.124] | 14.470 [13.916–15.054] | 13.701 [13.674–14.147] | 13.936 [12.863–14.187] | 14.312 [14.218–15.157] | 13.622 [12.722–14.000] | 15.468 [15.031–16.857] | 14.418 [14.230–14.621] |
| Prefill, tok/s | 806.6 [785.9–839.8] | 836.0 [803.0–873.6] | 904.0 [858.0–910.0] | 919.0 [859.7–1009.5] | 848.7 [800.8–856.2] | 906.9 [879.5–968.2] | 773.6 [672.5–785.1] | 843.1 [830.7–874.1] |
| Decode, tok/s | 55.26 [54.25–59.86] | 54.60 [52.55–56.19] | 54.97 [54.57–55.44] | 53.71 [50.77–54.74] | 54.72 [51.75–54.84] | 55.58 [54.41–59.85] | 54.54 [52.27–55.48] | 53.57 [52.49–54.25] |
| First 8 steps, tok/s | 51.11 [49.46–56.56] | 49.21 [47.32–49.60] | 50.62 [50.29–51.17] | 44.95 [44.27–46.89] | 49.04 [47.11–49.43] | 52.23 [49.01–58.09] | 49.98 [48.40–54.22] | 50.40 [49.27–50.71] |
| Remaining steps, tok/s | 55.41 [54.43–59.98] | 54.79 [52.74–56.43] | 55.13 [54.73–55.59] | 54.05 [51.02–55.04] | 54.92 [51.92–55.03] | 55.69 [54.61–59.91] | 54.55 [52.40–55.68] | 53.72 [52.55–54.39] |
| Decode p95, ms | 22.06 [20.83–22.14] | 22.28 [21.72–22.41] | 21.83 [21.63–22.52] | 23.30 [21.95–23.59] | 22.89 [22.47–23.44] | 22.33 [21.23–22.43] | 22.25 [22.19–23.24] | 22.63 [22.29–25.64] |
| Peak footprint, GB | 30.83 | 30.83 | 30.83 | 30.83 | 30.85 | 30.85 | 30.83 | 30.83 |

| Startup | 0-0 | 25-0 | 50-0 | 100-0 | 0-4 | 25-4 | 0-1 | 25-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Restored slots | 0 | 1927 | 3855 | 7710 | 0 | 1927 | 0 | 1927 |
| Restored GB | 0.000 | 6.441 | 12.885 | 25.769 | 0.000 | 6.441 | 0.000 | 6.441 |
| Dense warm-up, s | 1.149 [1.145–1.153] | 1.159 [1.153–1.189] | 1.168 [1.147–1.496] | 1.153 [1.150–1.153] | 1.155 [1.151–1.160] | 1.157 [1.157–1.175] | 1.163 [1.149–1.183] | 1.156 [1.151–1.156] |
| Validation + submit, ms | 1.042 [1.020–1.089] | 1.279 [1.226–1.320] | 1.424 [1.402–1.452] | 1.453 [1.435–1.466] | 1.002 [0.974–1.017] | 1.174 [1.156–1.397] | 0.995 [0.994–1.014] | 1.190 [1.157–1.250] |
| Blocked on restore, s | 0.000 | 0.313 [0.298–0.315] | 0.650 [0.632–1.094] | 2.454 [2.429–2.456] | 0.000 | 0.292 [0.290–0.307] | 0.000 | 0.306 [0.301–0.306] |
| Metal residency, s | 0.621 [0.603–0.627] | 0.564 [0.559–0.590] | 0.510 [0.505–0.533] | 2.192 [2.121–2.211] | 0.622 [0.616–0.699] | 0.581 [0.559–0.581] | 0.620 [0.618–0.626] | 0.560 [0.558–0.574] |
| Dense pages resident at init, % | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Expert pages resident at init, % | 7.71 [7.35–7.78] | 7.61 [7.12–7.70] | 7.77 [6.31–7.81] | 8.17 [7.88–8.21] | 7.53 [3.43–7.90] | 7.52 [7.33–7.78] | 6.46 [6.05–7.81] | 7.50 [7.39–7.68] |

| Expert traffic | 0-0 | 25-0 | 50-0 | 100-0 | 0-4 | 25-4 | 0-1 | 25-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill hit % | 94.48 | 94.36 [94.36–94.37] | 93.72 [93.72–93.80] | 93.01 [93.00–93.02] | 93.28 [93.28–93.32] | 93.16 [93.15–93.16] | 94.42 [94.42–94.43] | 94.26 [94.25–94.28] |
| Prefill demand reads | 4697 [4695–4698] | 4797 [4791–4800] | 5341 [5273–5345] | 5952 [5940–5957] | 5718 [5685–5719] | 5824 [5822–5826] | 4748 [4736–4750] | 4883 [4869–4890] |
| Prefill demand GB | 15.699 [15.692–15.702] | 16.033 [16.013–16.043] | 17.851 [17.624–17.865] | 19.894 [19.853–19.910] | 19.111 [19.001–19.115] | 19.466 [19.459–19.472] | 15.869 [15.829–15.876] | 16.321 [16.274–16.344] |
| Prefill prefetch reads | 36684 [36659–36691] | 34323 [34297–34328] | 32174 [32171–32220] | 30853 [30817–30874] | 32174 [32167–32185] | 32318 [32282–32330] | 35894 [35861–36081] | 33670 [33658–33688] |
| Prefill prefetch GB | 122.610 [122.527–122.634] | 114.719 [114.632–114.736] | 107.536 [107.526–107.690] | 103.121 [103.001–103.191] | 107.536 [107.513–107.573] | 108.018 [107.897–108.058] | 119.970 [119.860–120.595] | 112.536 [112.496–112.597] |
| Prefill issued GB | 138.313 [138.219–138.333] | 130.752 [130.645–130.779] | 125.378 [125.314–125.401] | 123.031 [122.854–123.085] | 126.624 [126.537–126.688] | 127.483 [127.370–127.517] | 135.839 [135.736–136.424] | 128.857 [128.770–128.941] |
| Prefill completed GB | 138.313 [138.219–138.333] | 130.752 [130.645–130.779] | 125.378 [125.314–125.401] | 123.031 [122.854–123.085] | 126.624 [126.537–126.688] | 127.483 [127.370–127.517] | 135.839 [135.736–136.424] | 128.857 [128.770–128.941] |
| Prefill outstanding at end | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Decode hit % | 97.23 [97.23–97.24] | 97.32 [97.31–97.32] | 97.49 [97.48–97.49] | 97.25 [97.25–97.26] | 97.43 [97.41–97.43] | 97.36 [97.35–97.37] | 97.28 | 97.37 [97.36–97.37] |
| Decode demand reads | 1979 [1972–1981] | 1916 [1913–1919] | 1793 [1789–1800] | 1966 [1956–1967] | 1833 [1832–1851] | 1882 [1878–1894] | 1941 [1941–1943] | 1881 [1880–1886] |
| Decode demand GB | 6.614 [6.591–6.621] | 6.404 [6.394–6.414] | 5.993 [5.979–6.016] | 6.571 [6.538–6.574] | 6.127 [6.123–6.187] | 6.290 [6.277–6.330] | 6.487 [6.487–6.494] | 6.287 [6.284–6.304] |
| Decode prefetch reads | 4861 [4842–4871] | 4717 [4669–4719] | 4536 [4529–4566] | 4749 [4747–4802] | 4488 [4451–4514] | 4712 [4694–4719] | 4841 [4795–4856] | 4607 [4588–4622] |
| Decode prefetch GB | 16.247 [16.184–16.281] | 15.766 [15.605–15.772] | 15.161 [15.137–15.261] | 15.873 [15.866–16.050] | 15.000 [14.877–15.087] | 15.749 [15.689–15.772] | 16.180 [16.027–16.230] | 15.398 [15.335–15.448] |
| Decode issued GB | 22.868 [22.775–22.895] | 22.176 [21.999–22.180] | 21.154 [21.140–21.254] | 22.447 [22.404–22.621] | 21.124 [21.063–21.214] | 22.049 [21.979–22.079] | 22.668 [22.521–22.718] | 21.682 [21.638–21.735] |
| Decode completed GB | 22.868 [22.775–22.895] | 22.176 [21.999–22.180] | 21.154 [21.140–21.254] | 22.447 [22.404–22.621] | 21.124 [21.063–21.214] | 22.049 [21.979–22.079] | 22.668 [22.521–22.718] | 21.682 [21.638–21.735] |
| Decode outstanding at end | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| All GB incl. restore | 161.181 [160.994–161.228] | 159.262 [159.219–159.373] | 159.439 [159.403–159.453] | 171.248 [171.027–171.475] | 164.369 [164.329–164.547] | 169.376 [169.162–169.380] | 160.552 [160.529–161.151] | 159.045 [158.898–159.112] |

</details>

## Implementation and verification

- `src/core/arena.cpp` and `arena.hpp` apply the cap in `ExpertArena::restore_snapshot` after full validation. `src/core/model.cpp` and `model.hpp` pass it through the existing startup path, preserving both waits and the empty fallback on missing, invalid or disabled snapshots. A failed read frees the slot for demand retry. Snapshot writeback remains independent.
- `src/app/engine_host.cpp`, `src/main.cpp`, `src/server/config.cpp` and `src/server/core.cpp` wire `--arena-restore-pct 0..100`, `model.advanced.arena_restore_pct`, startup logs, the summary and `model.warm` status. `restored` counts submitted reads. Successful bytes and failed reads are reported separately. All measured runs used startup residency, so restore completed before ready.
- Swift configuration, validation, the Advanced view and the helper argument contract expose **Restore hottest entries (%)**. Missing settings, including those in older documents, now default to 50%. Explicit values from 0 to 100 are preserved. The setting takes effect on model load. GUI configuration tests and packaged headless smoke checks passed. No live GUI click-through, production reload, or user configuration edit.
- Synthetic tests cover zero, partial, full, non-divisible rounding, smaller and larger arenas, corrupt discarded records, SLRU ordering, failed reads, accounting and demand retry. The model test compares all logits against an empty start for half and full restores. CLI tests check greedy IDs, invalid percentages and both override endpoints. Server tests check the default and an explicit 100% across a reload. The headless GUI compares Swift, server config and running model status.
- The isolated background version passed 40 cases with 13,521 checks in optimized, ThreadSanitizer and AddressSanitizer + UndefinedBehaviorSanitizer runs. It added a held background read competing with pinned demand and repeated immediate destruction. All 24 instrumented runs had exact IDs, no restore or background I/O failures and accounted reads. The prototype is excluded from the shipping code.
- All 10,944 generated IDs in the 54 bench runs matched their respective references. Six API responses matched another 384 IDs.

## Reproduce the synchronous comparison

Run from the repository root on a quiet Mac. The first commands exercise only synthetic models. Use a private home for diagnostic tests so they cannot access a live snapshot.

```sh
set -e
make test-router
tests/run_orchestrator.sh opt
mkdir -p build/diag-home
HOME="$PWD/build/diag-home" tests/run_diag.sh opt
tests/run_serve.sh opt
scripts/build_gui.sh --check
```

For the real runs, use the historical document reconstruction in [the preceding report](REPORT-local-prefill-decode.md) to create `build/prefill-inputs/docs.txt` (SHA-256 prefix `37809ddb6941f89b`). The short prompt in this repository begins with SHA-256 `21b7b7bb9db6da8f`. Set `WEIGHTS` to the local Nano directory. Run one model at a time under the shared development lock. The original snapshot and original packaged reference logs are private. To repeat the comparison with a new snapshot, create it once from the long prompt and use the same input for every fraction. A recreated snapshot may differ in ordering, so compare against controls from the same sweep.

```sh
set -e
: "${WEIGHTS:?set WEIGHTS to the local NemoChonk Nano directory}"
app=build/NemoEngine.app/Contents
d=$(mktemp -d build/restore-sweep.XXXXXX)
doc=build/prefill-inputs/docs.txt
code=tools/spec_prompt_code.txt
run_nano_bench() {
  tools/realrun_lock.sh "$app/Helpers/nemo" bench --kernels-dir "$app/Resources" \
    --weights-dir "$WEIGHTS" --backend metal --arena-mb 24576 --ctx 16384 \
    --temp 0 --mtp off --log-level info "$@"
}
run_nano_bench --prompt-file "$doc" --prompt 8192 --tokens 64 \
  --arena-warm-file "$d/frozen.bin" --arena-warm-save on --log-file "$d/seed.jsonl"
chmod 400 "$d/frozen.bin"
run_nano_bench --prompt-file "$doc" --prompt 8192 --tokens 256 \
  --no-arena-warm --log-file "$d/long-ref.jsonl"
run_nano_bench --prompt-file "$code" --prompt 512 --tokens 64 \
  --no-arena-warm --log-file "$d/short-ref.jsonl"
python3 -IB tools/restore_sweep.py --weights "$WEIGHTS" \
  --snapshot "$d/frozen.bin" --prompt-file "$doc" --reference "$d/long-ref.jsonl" --out "$d/long"
python3 -IB tools/restore_sweep.py --weights "$WEIGHTS" \
  --snapshot "$d/frozen.bin" --prompt-file "$code" --reference "$d/short-ref.jsonl" \
  --out "$d/short" --prompt 512 --tokens 64
python3 -IB tools/restore_metrics.py "$d/long" "$d/short"
```

Each output directory contains per-run JSONL, summaries, metadata, `trials.csv` and `ranges.csv`. The runner verifies the snapshot hash, capacity, greedy IDs and restore counts and checks for competing jobs or abnormal memory pressure. Use a fresh output directory after changing the helper or inputs.

## Limits

The 50% decision prioritizes the long, on-demand document workload tested here. The shorter workload had overlapping ranges. A preloaded server can still benefit from full restore when startup is outside the latency budget. Future comparisons should vary snapshots, unrelated documents and auto-sized arena capacity. Post-reboot behavior, frequency ranking, physical reads, other hardware, energy and long-lived multi-client service remain open.
