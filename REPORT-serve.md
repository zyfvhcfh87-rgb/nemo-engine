# REPORT-serve — `nemo serve` P0 + P1 (engine host, OpenAI-compatible API, admin API)

Branch `serve`. P0 is commit `37a6c73` (engine host extraction). P1 is `dea6b1c`. `main` (with the vision encoder,
`bea71af`) was then merged into `serve`; §9 covers that merge. Line refs in §1 are for the merged tree. The authoritative design is
`docs/design-gui-app.md`, including §10 (Razvan's answers). Scope is §9 P0 + P1 only. Not built here: the GUI, the
Anthropic API, tools, auto-idle, two slots, launch at login, the dev lock, and auth on by default.

Every test in this round runs on **synthetic** models (`build/diag_synth`, `tests/orch_synth.hpp`). Nothing opened
`weights/**`, `~/Downloads/**`, or the real `tekken.json` / `params.json` / `manifest.json`. The real-weight checks the
parent should run after the merge are listed in §7.

## 1. File map

### P0: engine host (`37a6c73`)

| File | What |
|---|---|
| `src/app/engine_host.hpp` / `.cpp` | Code moved out of `main.cpp`, unchanged in behaviour: `Opts`, `parse_common_option` (`engine_host.cpp:48`), `validate_opts` (`:109`), signals and the crash protocol (`install_signals` `:189`, `g_stop`, `g_phase`), `Engine`, `load` (`:475`), the `Generator` (`start` `:872`), the summary, and `finish` (`:1332`, the exit tail). Serve additions to `Engine`: `on_load_phase` (thread-safe live load marks), `stop_pred` / `on_forward_end` (tracer hooks), `token_level`, `prefix_rollback` + `snap` (reuse path B: rollback at `:924`, snapshot at `:958`), and `reset_cache()`. New functions `unload` (`:1226`) and `save_snapshot`. `Generator::set_sampling` sets up a per-request Sampler; `last_path` / `last_reuse` / `last_prefill_us` report each request. Since the vision merge it also holds the image helpers and the embedding overrides (§9). |
| `src/main.cpp` | Now only chat / bench / vision / help. `nemo serve` dispatches to `server::serve_main` (`main.cpp:491`). |
| `src/core/model.{hpp,cpp}` | `EngineConfig::load_phase_cb` is called from `load_mark` (`model.cpp:772`). |
| `src/diag/tracer.{hpp,cpp}` | `set_progress` is called at `forward_end` before the stop check (`tracer.cpp:29`). |
| `src/diag/log.{hpp,cpp}` | `set_sink` (`log.cpp:150`) gives the line sink that feeds `/admin/logs` and `/admin/events`. The event table now documents `listening`, `request`, `unload`, `shutdown` and the serve `prefix` actions. |

### P1: server (`src/server/`)

| File | Lines | What |
|---|---|---|
| `serve.cpp` | 974 | `serve_main` (`:849`): args, log, tokenizer, bind (exit 3) at `:923`, the listening line, the main stop loop, and graceful shutdown (`:957`). Also: `acceptor` (`:802`), `serve_connection` (`:767`), `route` (`:704`, which applies Host / Origin / API-key / admin-token checks), `handle_chat` (`:411`), `handle_completion` (`:490`), `handle_models` (`:558`), `handle_admin` (`:618`), `admin_events` (`:570`), `stream_job` (`:260`, SSE plus keep-alives), `wait_job` (`:210`, non-streaming wait plus disconnect cancel), and the security helpers (`:174`–`:195`). |
| `core.{hpp,cpp}` | 165 + 650 | The engine thread `Core::engine_main` (`core.cpp:431`). Admission `submit` (`:194`, FIFO, `--queue`, 429). Lifecycle: `request_load` / `request_unload` / `reset_cache` (`:222`, `:242`, `:267`), `do_load` / `do_unload` (`:342`, `:389`). Also the `request` log event (`on_job_end` `:401`), `status_json` (`:570`), `tick` (`:550`, `request_progress`), `EventBus` (`:47`), `LogRing`, and the lifecycle stdout lines (`set_state` `:135`). |
| `session.{hpp,cpp}` | 137 + 313 | Engine mapping. `build_chat_prompt` (`session.cpp:42`) applies the splice. `Job` holds the cancel flag, progress atomics, and a bounded 1 MB delta channel (`Job::push` `:72`). `Session::run` (`:118`) is the decode loop: a fresh Sampler, every token inspected, usage, the turn record, prefill-cancel handling (`:168`). `stop_predicate` is at `:14`. |
| `textstream.{hpp,cpp}` | 149 + 208 | `Utf8Assembler` (`:23`), `StopMatcher` (`:46`), `OutputStream` (`feed` `:113`: the `[THINK]` channel, hidden control ids, stops), and the splice (`match_last_turn` `:174`, `splice_ids` `:193`). |
| `api_openai.{hpp,cpp}` | 120 + 521 | `parse_chat_request` (`:212`), `parse_completion_request` (`:331`), the ignored-parameter list (`:55`), the response / chunk / usage / models builders (`:417`, `:492`), and the error shape. |
| `config.{hpp,cpp}` | 83 + 544 | Serve defaults, `kServeUsage` (`:18`), `parse_serve_args` (`:407`, precedence flags > `--config` > defaults), `apply_config_doc` (`:180`), `put_config` + `tier_of` (`:374`, `:365`), `config_json`, and `auto_arena_mb` (`:78`). |
| `http.{hpp,cpp}` | 133 + 526 | `RequestParser::feed` (`:213`), `Conn::read_request` (`:425`, including 100-continue and timeouts), `peer_closed` (`:410`), `linger_close` (`:378`), `Listener::bind_listen` (`:475`), and response heads / chunks. |
| `json.{hpp,cpp}` | 106 + 586 | The full JSON value, `parse` (`:569`, strict, UTF-8, depth 64), `dump` (`number` `:255` uses the shortest round-trip, JS layout), and `dump_python` (`:351`, `json.dumps` form for the template). |
| `sse.{hpp,cpp}` | 17 + 45 | `sse_data` / `sse_event` / `sse_comment` / `kSseDone`. |

### Tests and build

| File | What |
|---|---|
| `tests/test_serve.cpp` | Unit tests, 490 checks. Covers json, sse, textstream, splice (`:351`), openai, config, http (`:767`), `reuse_b_bitwise` (`:924`), session (`:1004`), `prefill_cancel` (`:1151`) and, added at the vision merge, `generator_overrides` (`:1189`). |
| `tests/test_serve.py` | HTTP integration test, 178 checks, stdlib only. Includes parity at `:281`, reuse at `:362` and lifecycle at `:571`. |
| `tests/serve.mk` | Builds `build/test_serve` (-O2) and `build/test_serve_san` (ASan + UBSan) with the `diag.mk` flags. It includes `diag.mk`, and links `image_io.mm` since the vision merge. |
| `tests/run_serve.sh` | `opt` / `san` / `all`. For each mode: unit binary, then `nemo` / `nemo_san` plus `test_serve.py`. |
| `tests/serve_perf.py` | The §6 measurements (synthetic only; not a pass/fail test). |
| `tests/diag.mk` | `SERVE_CORE` lists every server `.cpp`. `make -f tests/diag.mk nemo` builds the CLI with serve. |

## 2. How to run

```sh
make -f tests/diag.mk nemo                      # build/nemo (chat, bench, serve)
NEMO_ADMIN_TOKEN=$(uuidgen) build/nemo serve --weights-dir ~/nemo-engine/weights
# stdout: {"ev":"listening","host":"127.0.0.1","port":6366,"pid":4242}
#         {"ev":"state","state":"loading"}  {"ev":"state","state":"ready"}  ...  <summary JSON, last line>
build/nemo serve --help
```

The serve defaults follow design §4 / §10.1:

- backend `metal`
- `--ctx 1048576`
- `--arena-mb auto`: min(24 GiB, 60 % RAM − dense − planned KV), floor 8 GiB
- temperature 1.0, top_p 1.0, min_p 0.005
- seed random per request
- `max_tokens` 4096
- effort `high`
- history `splice`
- port 6366 on 127.0.0.1
- queue 4

All the common engine flags keep their chat names and meanings. Serve-only flags:

- `--host`, `--port` (0 = any free port, reported in the listening line), `--queue`, `--config`, `--max-body-mb`
- `--api-key`, or env `NEMO_API_KEY` (keeps the key out of argv)
- `--reasoning-effort`, `--reasoning-history splice|verbatim`, `--reasoning-expose separate|inline|hidden`
- `--sampling-policy client|force`, `--accept-any-model on|off`, `--alias`, `--cors-origin`
- `--load-on-start eager|lazy`
- `--idle-min`, `--autoload`: **accepted and ignored** in P1 (`/admin/status.idle.timer = "not_implemented"`; the timer is P4)

`--config ~/Library/Application\ Support/NemoEngine/config.json` reads the design's document shape (`network.*`,
`model.*`, `gen.*`, `reasoning.*`, `idle.*`, `app.log_level`). `tools.*` and unknown keys are ignored but kept, and
`GET /admin/config` returns them.

```sh
P=http://127.0.0.1:6366; A="x-nemo-admin: $NEMO_ADMIN_TOKEN"
curl -s $P/health                                   # {"status":"ok","state":"ready"}
curl -s $P/v1/models
curl -s $P/v1/chat/completions -d '{"model":"nemo","messages":[{"role":"user","content":"Hi"}],"max_tokens":64}'
curl -sN $P/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true,
          "stream_options":{"include_usage":true},"reasoning_effort":"low"}'
curl -s $P/v1/completions -d '{"prompt":"Once upon a time","max_tokens":32,"temperature":0}'
curl -s -H "$A" $P/admin/status
curl -sN -H "$A" $P/admin/events                    # SSE: state, load_phase, request_*, warn, log
curl -s -H "$A" -X PUT $P/admin/config -d '{"gen":{"temperature":0.7},"model":{"ctx":131072}}'
curl -s -H "$A" -X POST $P/admin/unload -d '{"force":true}'     # also: load, shutdown, cancel, reset-cache
curl -s -H "$A" "$P/admin/logs?tail=50"
```

Exit codes: 0 for a graceful stop (SIGTERM / SIGINT / `POST /admin/shutdown`; the snapshot is saved), 1 error, 2 usage,
**3 port in use**, 130 for a second signal during the stop, 128+N crash. The summary JSON is always the last stdout line.

## 3. Conformance

✓ = as designed. **Δ** = differs or extends (with the reason). **P2 / P4** = deferred by the plan (a seam is kept).

### §2 Architecture

| Item | Status |
|---|---|
| Acceptor + per-connection threads; one engine thread owns model / KV / sampler; connection threads never touch the model | ✓ Connection threads do tokenizer / template work only. Those objects are const and thread-safe, so 400s are sent before any headers. |
| Engine output must not stall on a slow client | ✓ via a different mechanism: the engine pushes deltas into a per-job channel capped at 1 MB (overflow cancels the job). The connection thread writes with a 10 s send timeout and cancels on failure. The engine never blocks on a socket. |
| FIFO, single in-flight generation; queue full → 429 `rate_limit_exceeded` + `retry-after: 5`; queued streams get headers and keep-alives at once | ✓ `--queue N` = requests that may wait behind the active one (0 = only an idle engine accepts). |
| Lifecycle stdout lines; exit protocol; exit 3 on `EADDRINUSE` | ✓ Prints `{"ev":"listening",…}` (exact key order), then `{"ev":"state","state":…}` on each lifecycle change. Per-request busy↔ready toggles are not printed. |
| Shutdown: stop accepting, cancel the in-flight generation at a step boundary (terminal SSE frame), save the snapshot, exit 0 | ✓ For `POST /admin/shutdown`, SIGTERM and SIGINT. A second signal exits at once (existing handler). |
| Logging: `token` events at debug in serve; new info `request` event; prompt text never logged | ✓ The `request` event carries id, api, model, stream, prompt / cached / generated / reasoning tokens, path, queue / TTFT / prefill / decode timings, host_us, spliced / substituted, finish and error. |
| Snapshot refresh while serving | ✓ (Δ) Like chat between turns, the warm-start snapshot is re-saved when idle after a request every `--arena-warm-interval` s (default 60). |
| Single-instance `flock`, real-run lock | deferred (dev-lock) |

### §5.1 OpenAI

| Item | Status |
|---|---|
| `GET /v1/models` superset shape (`object list`, `has_more`, `first_id`, `last_id`; data: `id object type created created_at owned_by display_name context_window`) | ✓ `context_window` = loaded ctx. **Δ** `created` = server start time. Also adds `GET /v1/models/{id}`. |
| Model names: canonical + aliases; any name accepted and echoed (`accept_any_model_name`); off → 404 `model_not_found` | ✓ |
| `messages`: system, developer (= system), user, assistant (`content`, `reasoning_content` → think chunk; also `reasoning`); text parts; trailing assistant = prefix; empty assistant dropped; mid-conversation system kept | ✓ |
| `tool` role, `tool_calls`, non-empty `tools` / `functions` | P2: 400 `tools_not_supported`. `tools: []` is accepted; `tool_choice` is ignored and listed in `x-nemo-ignored`. |
| `image_url` / audio / file parts | 400 `unsupported_content` |
| `temperature` (0 = greedy), `top_p`, `min_p` (extension), `seed` | ✓ A fresh Sampler per request. Seed = request, else `gen.seed`, else random. |
| `max_tokens` / `max_completion_tokens` | ✓ Default `gen.max_tokens_default`, clamped to `ctx − prompt − 9`. `prompt + 9 ≥ ctx` → 400 `context_length_exceeded` (`param: messages` / `prompt`). |
| `stop` (string or ≤ 8) | ✓ Host-side, never emitted. Applies to visible content, not to the reasoning channel. |
| `reasoning_effort` mapping (none/minimal/low → low, medium/high → high, xhigh/max → max) | ✓ `reasoning.effort` also accepted. Unknown value → 400. `reasoning.policy force` honoured. |
| `response_format` json_schema / json_object → template `json_schema` (Python `json.dumps` form) | ✓ Prompt-level only, not enforced (as designed). |
| `n > 1` | 400 `n_not_supported` |
| Ignored parameters → `x-nemo-ignored` | ✓ top_k, frequency_penalty, presence_penalty, repetition_penalty, logit_bias, logprobs, top_logprobs, user, metadata, store, cache_control, service_tier, context_management, parallel_tool_calls, tool_choice. With `sampling_policy force`, the client's sampling fields are also listed. |
| `x-request-id` on every response | ✓ Except the bare 503 the acceptor sends past 64 connections. |
| Non-streaming response shape incl. `reasoning_content`, `usage` details, `x_nemo` | ✓ **Δ** `x_nemo` adds `queue_ms` and `prefix_path`; `choices[].logprobs: null`. |
| Streaming: role chunk, `reasoning_content` / `content` deltas (one frame per decode step), finish chunk, usage chunk with `stream_options.include_usage`, `data: [DONE]` | ✓ |
| Keep-alives every 5 s while queued / loading / in prefill | ✓ `: queued N`, `: loading`, `: prefill a/b`. |
| Errors: OpenAI shape; mid-stream: `data: {"error":…}` then close | ✓ Codes used: `invalid_json`, `context_length_exceeded`, `tools_not_supported`, `n_not_supported`, `unsupported_content`, `invalid_api_key`, `model_not_found`, `request_too_large`, `rate_limit_exceeded`, `server_error`, `model_not_loaded`, `cancelled`, `forbidden_host`, `forbidden_origin`. |
| `finish_reason`: EOS / stop → `stop`; `max_tokens` / context full → `length`; tool call → `tool_calls` | ✓ / P2 |
| `POST /v1/completions` (BOS + `encode(prompt)`, no template; prompt as string / [string] / [ids] / [[ids]]; same sampling / stop / stream fields; `text_completion` shapes; echo, suffix, best_of > 1 → 400) | ✓ |
| Embeddings, audio, `/v1/responses` → 404 | ✓ |
| **Δ** Extensions | `return_token_ids` (vLLM style: `prompt_token_ids` + `choices[0].token_ids`). `reasoning.expose`: separate / inline (`<think>…</think>`) / hidden. |
| Anthropic `/v1/messages`, `count_tokens` (§5.2) | deferred. The seam is `JobSpec.api`: the same `Job` / `Session`, with a different request mapper and SSE framer. |

### §5.3 Admin

| Item | Status |
|---|---|
| Token gate `x-nemo-admin` from env `NEMO_ADMIN_TOKEN` (constant-time compare); env unset → admin disabled (403 `admin_disabled`) | ✓ |
| Reject `Host` ≠ 127.0.0.1 / localhost / [::1], and any `Origin` not in `cors_origins` | ✓ **Δ** Also applied to the public API (see §8 row). |
| `GET /admin/status` | ✓ The design's fields with real values. **Δ** `model.error` (last load failure). `idle.timer: "not_implemented"`; `unload_at: null`. `config_pending` also lists `needs_restart`. `request.api` = `openai.chat` / `openai.completions`. `request.prefill_pos` is extra. Memory fields come from the engine snapshot after each transition and request, except `footprint` / `rss`, which are live. |
| `GET /admin/events` (SSE) | ✓ `state` (+ reason, sent first on connect), `load_phase` {phase, at_ms, ms}, `request_start`, `request_progress` (1 Hz while active), `request_end`, `warn`, `log` (every info+ diag line). A 15 s `: ping`. A subscriber backlog over 4096 frames is dropped (the stream closes). |
| `GET` / `PUT /admin/config` | ✓ PUT validates the whole document and returns `{"applied","needs_reload","needs_restart","errors":[{"key","message"}]}`, with 400 if there are any errors and nothing applied. Live now: `gen.*`, `reasoning.*` (incl. `sampling_policy`), `network.{cors_origins,max_body_mb,queue_depth}`, `idle.*`. Reported only: `model.*` (needs reload; the next `/admin/load` uses it) and `network.{host,port,api_key_enabled}` / `app.*` (needs restart). |
| `POST /admin/load` / `unload` | ✓ Asynchronous: 202, or 200 when already in that state, 409 when stopping. `unload` while a request is active or queued → 409 unless `{"force":true}`, which cancels it. Unload really **destroys** the model and weight store: snapshot save, `NemoModel` + `WeightStore` teardown (`app::unload`). The tokenizer and template stay, so `/v1/models` works while unloaded. Load recreates them. Requests while unloaded → 503 `model_not_loaded` + `retry-after: 5`. A failed load → state `error` (`model.error`); `/admin/load` retries. |
| `POST /admin/shutdown` / `cancel` / `reset-cache` | ✓ `cancel` returns the id it cancelled (or null); the client gets the `cancelled` error. `reset-cache` is synchronous on the engine thread and also forgets the splice record. |
| `GET /admin/logs?tail=N` | ✓ The last N (≤ 2000) ring lines as `{"lines":[<JSONL objects>]}`. Info and above; `token` events are debug in serve. |
| `GET /health` (no auth), `HEAD /api/hello` (200) | ✓ |

### §5.4 Engine mapping

| # | Status |
|---|---|
| 1 Request → prompt | ✓ `chat::Request{messages, reasoning_effort, json_schema}` → `ChatTemplate::encode(rq, true)`; nothing is appended after `[/INST]`. `std::invalid_argument` → 400 `invalid_messages`. `tools_json` is P2. |
| 2 Capacity | ✓ Checked at admission (connection thread) and again on the engine thread against the loaded ctx. |
| 3 Prefix reuse | ✓ **A**: strict extension of `cached` → prefill only the tail. **B**: otherwise, if the prompt starts with the previous prompt (the snapshot), `truncate(0, L)` + `restore_gdp(0)` from the `snapshot_gdp(0)` taken right after that prefill, then prefill the rest. When the rest is empty (regenerate), sample from the kept logits. **C**: otherwise `reset`. Plain decode only: with `--spec mtp\|lookup\|auto`, `prefix_rollback` is off and the spec sessions reset the slot in `start()`, so **no reuse** (documented in `--help` and here). Bitwise test in §5. |
| 3 Reasoning splice (§10.3, default `splice`) | ✓ (**Δ** in mechanism, same intent). The session remembers its last turn: the client's messages, effort, schema, the ids it prefilled, the ids it sampled, and the visible text. A request that is exactly that conversation, plus the returned text without reasoning (no think chunk, no tool calls, not a prefix, same effort / schema), plus new messages, is built as **remembered prompt + sampled ids + the template's rendering of the rest** (`</s>[INST]…`). The prompt is then a strict extension of the cache (path A), **turn after turn**. The previous prompt may itself be spliced, so turn-1 reasoning stays in the turn-3 prompt. This is token-exact: BPE re-encoding of generated text is not always the same ids, and control ids are hidden from the client. Client-supplied reasoning is always honoured. Any mismatch falls back to the plain encoding (path B / C). The full prior conversation + response text must match, so stored reasoning cannot leak into another conversation. Turns cut by a stop string are not recorded, because their ids carry text the client never got. `verbatim` disables this. |
| 4 Sampling | ✓ |
| 5 Decode loop / output state machine | ✓ Each sampled token is inspected before it is forwarded, so EOS / stop / `max_tokens` / cancel leave the slot reusable. Specials are looked up by name (`[THINK]`, `[/THINK]`, EOS). `[THINK]…[/THINK]` → reasoning; other control ids dropped. `[TOOL_CALLS]` is P2. |
| 6 Text | ✓ The incremental UTF-8 assembler holds a split character until it completes. Output is always valid UTF-8 (one U+FFFD per maximal ill-formed subpart). Stop hold-back keeps only the tail that is a proper prefix of a stop string (≤ `max(len) − 1` bytes, at a character boundary), so text that cannot start a stop is not delayed. |
| 7 Usage | ✓ `prompt_tokens` = encoded ids; `cached_tokens` = reused prefix; `completion_tokens` = sampled tokens incl. reasoning (EOS excluded); `reasoning_tokens` = `[THINK]`…`[/THINK]` inclusive. |
| 8 Cancel | ✓ Covers client disconnect (`peer_closed` polled every 50 ms by the writer, or a failed write), `/admin/cancel`, unload force, shutdown and channel overflow. Checked per decode step. During prefill it goes through the tracer stop hook (`Engine::stop_pred` = active job cancelled or `g_stop`, at forward boundaries). `cached` is cut to the forwarded prefix, so the next request reuses it (tested). |
| 9 Side requests / 2 slots | P4 |

### §8 Security (P1 items)

| Item | Status |
|---|---|
| Bind 127.0.0.1 by default; a non-loopback bind needs an API key | ✓ Exit 2 otherwise. |
| API key (`Authorization: Bearer` or `x-api-key`), off by default | ✓ Constant-time compare. Never in status, config, or the log (tested). |
| Admin token, `Host`, `Origin` | ✓ **Δ** The `Origin` check (only listed origins) and, on a loopback bind, the `Host` check also cover `/v1/*`. Otherwise any web page could POST generations to 127.0.0.1 (CSRF / DNS rebinding). Requests without `Origin` (every CLI / agent client) are unaffected. |
| No CORS headers unless origins are listed | ✓ Preflight `OPTIONS` → 204 for listed origins, 403 otherwise. |
| Limits: header 64 KB (431), body `max_body_mb` (413, then a bounded lingering close so the client reads the 413), ≤ 64 connections (503), queue (429), JSON depth 64, 30 s read timeout for an incomplete request (408); no timeout on an active SSE stream; 5 min idle keep-alive timeout | ✓ |
| HTTP | ✓ HTTP/1.1 keep-alive and pipelining (in order). Bodies by Content-Length or chunked (extensions / trailers). `Expect: 100-continue` (417 for other expectations). Rejected: obs-fold, CL + TE together, conflicting CL (400), non-chunked TE (501), versions other than 1.0 / 1.1 (505). `TCP_NODELAY`, `SO_NOSIGPIPE`. No TLS, no HTTP/2. |
| Secrets / logs | ✓ Headers are never logged; prompt text is never logged. |

## 4. Deferred (seams kept)

- **Anthropic `/v1/messages` and `count_tokens`.** `JobSpec.api` plus a request mapper and SSE framer. `Session` / `OutputStream` are API-neutral.
- **Tools.** `[TOOL_CALLS]` in `OutputStream`, `tools_json` in `build_chat_prompt`. The parser already rejects them in one place.
- **Auto-idle timer, reload-on-request, memory-pressure unload.** `Core::request_unload` / `request_load` exist; `/admin/status.idle` is reserved.
- **Not built:** in-process reload `execv` fallback, two slots, launch at login, GUI, dev lock (server `flock` + real-run lock), auth on by default.

## 5. Test evidence

All of these ran green on the P1 tree (`dea6b1c`). The merged tree's results are in §9.4.

| Suite | Result |
|---|---|
| `bash tests/run_serve.sh all` (new) | **opt** unit 10/10 tests, 453 checks, 0 failed; integration 15/15 tests, 178 checks, 0 failed. **ASan + UBSan** same counts, 0 failed. |
| `bash tests/run_diag.sh all` | opt 12/12 (561 checks) + san 7/7 (230 checks) |
| `bash tests/run_metal.sh all` | 20/20 (220 checks) ×2 |
| `bash tests/run_orchestrator.sh` | 17/17 (269 checks) ×2 |
| `make test-router` | 29/29 (553 checks) |
| `make -f tests/kvsam.mk test-kvsam` | 19/19 (18628 checks) |

Chat / bench are unchanged. After P0, chat and bench A/B against the pre-P0 binary were identical (tokens, summary keys,
counts). `test_diag.py` (chat REPL, bench, JSONL schema, signals, warm start) is green on the final tree.

Key evidence in the unit tests (`tests/test_serve.cpp`):

- **Reuse B is bitwise** (`test_reuse_b_bitwise`). Prefill P1 → `snapshot_gdp` → decode a 7-token reply → `truncate(|P1|)` + `restore_gdp` → prefill 12 more. The logits equal a fresh `prefill(P1 + ext)` to the bit (`memcmp`), and so do the next 3 decode steps. The kept logits equal a fresh prefill of P1. The negative control (no `restore_gdp`) differs, so the test can see a broken rollback.
- **Generator paths through `Session`** (`test_session`). It walks c → a → b → b(regenerate), and checks for each request which path ran and how many tokens were cached. The regenerated ids equal the first run, and both equal a cold engine's greedy ids on the same prompt.
- **Session behaviour** (`test_session`):
  - stop-string cut (finish `stop`, text before the match)
  - streamed deltas reassemble to the final text
  - cancel before run
  - cancel mid-decode, after which `cached == pos` and the next request takes path A
  - `max_tokens` re-clamped to `ctx − prompt − 9`
  - overflow → 400
  - the turn record
  - the 1 MB channel cap → overflow cancel
- **Prefill cancel** (`test_prefill_cancel`). The tracer hook interrupts at pos ≥ 32 of 121. `cached` equals the forwarded prefix and equals `pos`. The re-run takes path A with that prefix and generates the same ids as a cold engine.
- **Splice** (`test_splice`), on the synthetic tekken + template:
  - turn 2 = turn-1 prompt + sampled ids + `</s>` + the template's tail
  - turn 3 chains, and still contains the turn-1 reasoning
  - negatives fall back to the plain encoding: verbatim, other effort, edited reply, other conversation with the same reply text, client reasoning, prefix continuation, changed history, empty record
  - template violations still throw
- **HTTP / JSON / SSE / OpenAI / config units** cover the edge cases listed in §3, including byte-by-byte and chunked parsing, 100-continue over a socketpair, 408, and pipelining.

The integration tests (`tests/test_serve.py`, against `nemo serve` on the synthetic CPU model) check:

- `/health`, `/v1/models`, `HEAD /api/hello`, 404 / 405
- non-stream and stream chat; stream content == non-stream content at temp 0; `include_usage` (exactly one usage chunk, last)
- **temp-0 transcript hash == `nemo chat --temp 0`**: same prompt length and same sampled ids for two prompts (sha256 `a4ed8c276a70595e`, `52b4edbacf4405d9`)
- errors: context overflow 400, tools 400, n > 1 400, bad JSON, image 400, `max_tokens` clamp, 413 via a live `max_body_mb`
- stop strings, streamed and not; completions with ids and `return_token_ids`
- the 3-turn splice chain (path A, prompt = previous prompt + sampled ids); verbatim gives the plain encoding
- API key; admin token / Host / Origin / CORS / preflight / admin disabled
- admin status / config GET + PUT (tiers, validation) / reset-cache / logs / cancel
- lifecycle on ctx 8192:
  - busy status with live progress; `request_progress` events
  - 429 with a live `queue_depth` 0
  - a queued stream gets headers and a `: queued 1` keep-alive at once
  - unload while busy → 409; admin cancel → terminal `cancelled` frame; the queued request then runs
  - client disconnect → cancel → ready
  - force unload → 503 `model_not_loaded` → load → served
  - `/admin/events` carries `state` / `request_start` / `request_progress` / `request_end` / `load_phase` / `log`
  - stdout state lines in order
- raw HTTP: keep-alive + pipelining, chunked request body, 100-continue, malformed 400, 431, CL + TE 400, HTTP/1.0 close, HEAD
- lazy start → 503 → load → served
- `POST /admin/shutdown` → exit 0 + summary
- usage errors (exit 2), `--help`, LAN bind without a key (exit 2), missing weights dir (exit 1)
- **port in use → exit 3** (summary `exit_code` 3)
- **SIGTERM → exit 0**, summary last, snapshot saved (`arena_warm_save` trigger `exit`), interval saves between requests

## 6. Performance (synthetic models; `tests/serve_perf.py`, 200 tokens, 3 reps, M-series Mac)

| | CPU synthetic | Metal synthetic |
|---|---|---|
| `nemo chat --temp 0`: decode tok/s (step p50 / p99) | 642 (1555 / 1662 µs) | 203 (4928 / 5186 µs) |
| `nemo serve`: decode tok/s (non-stream / stream) | 644 / 646 | 204 / 204 |
| serve host-side text work per token (`OutputStream` + delta channel, on the engine thread; `request.host_us`) | 0.32 µs | 0.37 µs |
| SSE delivery: client receives the finish chunk vs the engine's request end | +0.11 ms | +0.09 ms |
| SSE inter-frame gap p50 / p90 / p99 (≈ 90 visible-text frames per 200 tokens) | 2.96 / 6.46 / 10.6 ms | 9.87 / 15.2 / 20.3 ms |
| 1-token request round trip (HTTP + JSON + template + admission + 1 token; regenerate path b) | p50 0.25 ms | p50 0.32 ms |

**Serve overhead vs chat:** none measurable in decode throughput (within ±1 %). The per-token host work is about 0.3 µs
against a 1.5–5 ms step. Delivery adds about 0.1 ms at the end of a stream.

**Inter-frame gaps:** on the synthetic model about half the sampled ids are hidden control specials, and some split
UTF-8. Those emit no frame, so the gaps are whole multiples of the step time (p50 ≈ 2 steps), not added latency. With
real text, frames are one per step.

**Load / unload cycles:** 10 cycles on the Metal synthetic model (`/admin/unload` → `/admin/load`; `tests/serve_perf.py --cycles 10`). Footprint after
unload was 36 → 56 MB over the first 5 cycles, then flat at 56.2–56.3 MB. Loaded footprint went 230 → 250 MB, then flat.
Unload took 20–170 ms; load took 50–170 ms.

## 7. Gaps / risks

1. **No real-weight runs (HARD GATE).** The parent should run, after the merge:
   - (a) `nemo serve` vs `nemo chat --temp 0` transcript parity on the real weights. The same `return_token_ids` comparison works with `tests/test_serve.py`'s `chat_ids_from_cli` logic.
   - (b) The design §3 acceptance: `phys_footprint` < 500 MB after `/admin/unload`, stable over 10 load / unload cycles (`tests/serve_perf.py --cycles 10 --backend metal --arena-mb auto`; §6 numbers are synthetic).
   - (c) Load time and `load_phase` events.
   - (d) A long real prompt to see `: prefill a/b` keep-alives and prefill cancel latency (forward boundaries, about one 64-token chunk).
   - (e) Decode tok/s serve vs chat on Metal with the real arena.
2. **The splice relies on the template being prefix-stable** for the message shapes in P1: settings sit in the first user message, and nothing follows the last `[/INST]`. `splice_ids` checks `encode(full)` starts with `encode(head)` and falls back otherwise. When tools land (P2), check that `[AVAILABLE_TOOLS]` placement keeps this (or extend the check).
3. **One slot.** A side request between two turns of a conversation (titles, summaries) evicts both the KV prefix and the splice record. The next turn is then path B (if it extends the side request; unlikely) or C. This is the §5.4 item 9 P4 problem.
4. **`--spec` modes have no prefix reuse** (they reset in `start()`), as the design states. Serve defaults to `spec off`.
5. **Host check on the public API** (loopback bind only). A client that reaches the loopback port with an unusual `Host` header (e.g. a container using `host.docker.internal`) gets 403. Such setups should bind non-loopback with an API key; then only admin keeps the Host check.
6. **Admin cancel / shutdown during a non-streaming request** answers an error (`cancelled`, HTTP 500 / 503) rather than a partial completion.
7. **Status memory fields** (`arena_used`, `kv_used`, `slot0_tokens`) are refreshed after each request and transition, not mid-request. `request.*` progress is live.
8. **Unload residue.** About 20 MB grows over the first 4–5 synthetic cycles, then is flat (allocator / Metal caches). The real-weight acceptance in (1b) decides whether the `execv` fallback is needed.
9. **The `x-request-id` is not echoed from the client.** The server always mints one (`req_<24 alnum>`).
10. **Connection threads are one per connection** (≤ 64). That is fine for local agents; it is not meant for a LAN fan-out.

## 8. Parent wiring (root `Makefile`, at merge)

```make
.PHONY: nemo nemo-san test-diag test-serve
nemo nemo-san test-diag: ; $(MAKE) -f tests/diag.mk $@
test-serve: ; tests/run_serve.sh
# optional: add test-serve to `test:` (opt + ASan, ~1 min build + ~20 s run)
```

`make -f tests/diag.mk nemo` builds `build/nemo` with serve (all server sources are in `SERVE_CORE`). `tests/serve.mk`
builds the unit binaries. Nothing else in the root `Makefile` compiles `src/main.cpp`, so no other source list needs
the new files.

## 9. Merge with vision (`bea71af`)

`main` (`396a93b` plus the vision encoder `bea71af`; see `REPORT-vision.md`) was merged into `serve`. Everything
merged automatically except two files.

### 9.1 Conflicts and resolution

| File | Conflict | Resolution |
|---|---|---|
| `tests/diag.mk` | Both sides edited the source lists. | Union of both. `DIAG_CORE` has vision's `src/core/vision.cpp src/core/image_io.cpp` and serve's `src/app/engine_host.cpp $(SERVE_CORE) src/main.cpp`. `DIAG_SRC` adds `backend_metal.mm` and `image_io.mm`. `DIAG_HDR` adds `src/app/*.hpp` and `src/server/*.hpp`. The ImageIO / CoreGraphics frameworks came from `main`. `tests/serve.mk` was not in conflict, but now also links `image_io.mm`, because its unit binary is built from `DIAG_CORE`. |
| `src/main.cpp` | P0 had moved the engine into `engine_host`. Vision added `nemo vision` and `chat --image` to the old single-file `main.cpp`. | Kept the P0 layout and moved vision's code onto it, verbatim where possible (§9.2). |

Checked after the automatic merge:

- `model.{hpp,cpp}` has both P0's `EngineConfig::load_phase_cb` (`model.cpp:773`) and vision's embedding-override API: `forward(.., emb)`, `prefill(tokens, slot, emb)`, `encode_image`, `release_vision` and `vision_info`.
- `forward`'s new parameter defaults to null. The engine host calls the 2-argument `prefill` for text and the 3-argument one only when it has overrides.
- `tracer.{hpp,cpp}` has both `set_progress` (serve) and the vision op forwards.
- Backends, kernels and the vision tests came over unchanged.

### 9.2 Where image support lives now

| Piece | Place |
|---|---|
| `Opts::image` / `out` / `json` | `engine_host.hpp` (`Opts`) |
| `Engine::Vis vis` (grid, timings, the `[tokens, dim]` rows) | `engine_host.hpp:245` |
| Vision option checks: `vision` needs `--image` and `--out`. `--image` is a usage error with `bench` and with any `--spec` / `--mtp` mode. | `validate_opts` (`engine_host.cpp:137`–`:143`) |
| `vision_json`, the `vision` summary branch, and the `vision` block of chat summaries | `engine_host.cpp:366`, `:383` |
| The template's image grid from the vision params (`tc.image`) | `load` (`engine_host.cpp:604`) |
| `image_config_of`, `prepare_image`, `emit_vision_event`, `encode_chat_image`, `image_rows` | `engine_host.cpp:1246`–`:1330` |
| Embedding overrides in the reuse paths | `Generator::start` (`engine_host.cpp:872`) |
| `nemo vision` (WeightStore + backend + VisionModel; no NemoModel) | `run_vision` (`main.cpp:306`) |
| `chat --image`: encode before the first turn and release the tower (`:375`), attach `Chunk::image` to the first user message, `image_rows` on each turn (`:436`); `/reset` drops the image (`:413`) | `run_chat` (`main.cpp:368`) |
| Usage text, `--image` / `--out` / `--json` parsing, dispatch | `main.cpp` |

`nemo serve` is unchanged. Image content parts still get 400 `unsupported_content` (P1 scope). Only the message
changed: it said "not supported by this model" and now says "not supported by nemo serve (text only; images: nemo chat
--image)".

### 9.3 API adjustments

- **`Generator::start(prompt, emb = {})`.** With overrides, the forwarded tail gets `emb[reuse..]`:
  - path a: the new tail
  - path b: from the snapshot length L
  - path c: everything from 0

  Overrides together with a speculative mode, or with a size mismatch, throw `std::logic_error`. The CLI rejects those combinations earlier.
- **Override identity in prefix reuse.** Vision's `main.cpp` decided reuse by token ids alone. That is sound for its chat: one image per conversation, and `/reset` drops it. It is not enough in the engine host, because path b (serve) and any future image-capable server can see the same `[IMG]` ids with a different image.
  - `Engine` now records the override pointer of every cached position (`Engine::cached_emb`, `engine_host.hpp:217`) and of the snapshot (`Snapshot::emb`).
  - Reuse now requires the ids and the pointers to match (`engine_host.cpp:911`, `:921`).
  - Text-only prompts compare null with null, so their reuse is unchanged.
  - `chat --image` keeps one buffer (`E.vis.emb`) per conversation, so its reuse is the same as under vision's ids-only rule.
  - Contract: an override buffer must stay at one address as long as its prefix is cached. `reset_cache()`, `/reset` and `unload()` clear the record. Decoded tokens extend it with nulls (`:1010`).

### 9.4 Evidence on the merged tree

| Suite | Result |
|---|---|
| `make -f tests/diag.mk nemo` / `nemo-san` | build, `-Werror` |
| `bash tests/run_serve.sh all` | opt: unit 11/11 tests, 490 checks; integration 15/15, 178 checks. ASan + UBSan: same counts. 0 failed. |
| `bash tests/run_diag.sh all` | opt 13/13 (647 checks) + san 8/8 (282 checks); one test more in each than before the merge. Both include `vision: nemo vision JSON + f32 file, errors, chat --image`. |
| `bash tests/run_metal.sh all` | 25/25 (261 checks) ×2, vision ops / regions / tower / decode included |
| `bash tests/run_orchestrator.sh` | 21/21 (324 checks) ×2, vision preprocessing / tower / prefill overrides included |
| `make test-router` | 29/29 (553 checks) |
| `make -f tests/kvsam.mk test-kvsam` | 19/19 (18628 checks) |

**Text-only output is bit-identical.** The pre-merge `nemo` (`dea6b1c`, built from `git archive`) and the merged `nemo` were run on synthetic CPU, Metal and vision checkpoints:

- chat greedy, chat sampled (seeded), and chat `--spec lookup`, each 4 turns with a `/reset`
- `bench` with 100 prompt + 48 generated tokens
- chat on the vision checkpoint without `--image`

All 10 runs gave identical stdout transcripts and identical summary counts.

**New unit test `generator_overrides`** (37 checks; `test_serve.cpp:1189`):

- Overrides change the logits.
- Paths a and b, with the image rows before and inside the re-prefilled tail: logits are bitwise equal to a cold prefill with the same overrides.
- Same ids with a different image: the result is cold. There is no reuse past the text head and the rollback is refused, so it is bitwise the cold reference.
- `cached_emb` stays aligned with the cached ids across decode steps.
- Misuse throws.
- A text-only prompt after an image prompt gives the text-only cold result.

Mutation check:

- ids-only reuse (the pre-merge rule): 6 checks fail
- slicing the overrides from 0 instead of from `reuse`: 2 checks fail

### 9.5 Gaps for the parent's real-weight run

- **Vision parity.** Run `nemo vision --json` and `nemo chat --image` on the real checkpoint (the checks in `REPORT-vision.md`). The code now runs through `engine_host`. Run each on `--backend metal` too.
- **Text-only on the vision checkpoint.** `nemo chat` and `nemo serve`: the template gets `tc.image` from params.json's vision block (vision's change to `load`). Text requests never read it. Compare transcripts with a pre-merge binary once.
- **Images in serve (not built).** `nemo serve` builds its template at startup, before any model is loaded, so the template has no `tc.image`. When serve takes images:
  - set `tc.image` from `VisionParams::load(params.json)` at startup
  - put `image_rows` overrides in `JobSpec` and pass them to `Generator::start`

  The override identity in §9.3 already makes paths a and b safe for that.
- **Tower memory in serve.** `encode_image` binds the tower (BF16, ~3.3 GB of pages) next to the resident arena until `release_vision`. If serve takes images, measure the footprint against the §7 (1b) budget.
