# Client wiring — pointing agents and tools at `nemo serve`

How to start the local server and connect Hermes Agent, OpenCode, pi, omp, Claude Code and `curl` to it.
Field-level API reference: [serve-api.md](serve-api.md). Design: [design-gui-app.md](design-gui-app.md) (§5, §7).

## What works today

| Piece | Phase | Without that phase |
|---|---|---|
| `nemo serve`: OpenAI `/v1/models`, `/v1/chat/completions` (text, streaming, reasoning), `/v1/completions`, `/health`, `/admin/*` | P1 | — |
| Tool calling on both APIs (OpenAI `tools` / `tool_calls`, Anthropic `tool_use` / `tool_result`) | P2 | a non-empty `tools` array gets `400 tools_not_supported` |
| Anthropic `/v1/messages` and `/v1/messages/count_tokens` | P2 | both answer `404` |
| GUI app (`NemoEngine.app`), which starts the server and writes `config.json` for you: `scripts/build_gui.sh`, then `open build/NemoEngine.app` (see the [README](../README.md#gui)) | P3 | — |
| Auto-idle unload (`--idle-min`, `idle.minutes`) and load-on-request (`--autoload`, `idle.autoload`) | P4 (server) | the model stays loaded until you unload it or stop the server; requests while unloaded get `503 model_not_loaded` |
| In the app: idle countdown, unload under memory pressure, 2 conversation slots, adopting an orphaned server (`server.lock`) | P4 (app + server) | no countdown; a P1–P3 server rejects 2 slots and writes no `server.lock` |
| Updating from the source checkout inside the app | P5 (issue #11) | `git pull --ff-only`, `scripts/build_gui.sh`, relaunch |

`GET /admin/status` tells a P4 server apart: its `idle.timer` is not `"not_implemented"`.

The consequence for agents: Hermes, OpenCode, pi, omp and Claude Code all send `tools` on every request, so they
need a build with P2; without it they get the 400 above. `curl`, scripts and chat UIs that send no tools work with
P1. The agent snippets below follow the design (§7); their check against the real model is a manual run.

## Placeholders

| Placeholder | Meaning | Default |
|---|---|---|
| `<port>` | the server's TCP port | `6366` |
| `<token>` | the API key. While the key is off (the default), any non-empty string works; most clients insist on sending one | — |
| `<ctx>` | the server's context window in tokens (`--ctx`) | `1048576` |
| `<admin-token>` | the value of `NEMO_ADMIN_TOKEN` you started the server with | — |

The served model id is `nemochonk-nano`. Aliases `mistral-5-nano` and `nemo` also work, and by default any other
model name is accepted and echoed back.

## 1. Start the server by hand

```sh
make -f tests/diag.mk nemo                                   # builds build/nemo (chat, bench, vision, serve)
NEMO_ADMIN_TOKEN=$(uuidgen) build/nemo serve --weights-dir ~/nemo-engine/weights
curl -s http://127.0.0.1:6366/health                         # {"status":"ok","state":"ready"}
```

Defaults: Metal backend, context 1 048 576 tokens (1M), port 6366, bind `127.0.0.1`, arena `auto`, API key off,
model loaded at startup. `build/nemo serve --help` lists every flag; the common engine flags of `build/nemo help`
keep their names.

**stdout** carries one JSON line per lifecycle event, and the exit summary is always the last line:

```
{"ev":"listening","host":"127.0.0.1","port":6366,"pid":4242}
{"ev":"state","state":"loading"}
{"ev":"state","state":"ready"}
```

`/health` needs no key and reports `state`: `unloaded`, `loading`, `ready`, `busy`, `unloading`, `stopping` or `error`.

**Flags you are likely to need**

| Flag | Effect |
|---|---|
| `--port P` | listen on another port (`0` = any free port; read it from the `listening` line) |
| `--ctx N` | context window. Every client's context setting must not exceed this |
| `--load-on-start lazy` | start listening without loading; load later with `POST /admin/load` |
| `--reasoning-effort low\|high\|max` | default effort when the client sends none (default `high`) |
| `--reasoning-expose inline` | put reasoning inside `content` as `<think>…</think>`, for clients that drop `reasoning_content` |
| `--cors-origin O` | allow one browser origin (repeatable). Needed for any browser-based UI |
| `--config PATH` | read a `config.json`; flags override it |

**API key.** Off by default. Turn it on with the environment, which keeps the key out of `ps`:

```sh
NEMO_API_KEY='<token>' NEMO_ADMIN_TOKEN=$(uuidgen) build/nemo serve --weights-dir ~/nemo-engine/weights
```

Clients then send `Authorization: Bearer <token>` or `x-api-key: <token>`. `--api-key KEY` does the same but
shows up in the process list. Binding to anything other than loopback (`--host 0.0.0.0`) without a key is refused
(exit 2).

**Admin token.** `/admin/*` is enabled only when `NEMO_ADMIN_TOKEN` is set, and every admin request must carry
`x-nemo-admin: <admin-token>`. Without the variable, admin answers `403 admin_disabled`.

**Config file.** The GUI keeps its settings in `~/Library/Application Support/NemoEngine/config.json` and starts
the server with `--config` pointing at it. A server you start by hand reads a config file only when you pass it:

```sh
build/nemo serve --config ~/Library/Application\ Support/NemoEngine/config.json
```

Precedence is flags > config file > defaults. The key never lives in this file. Keys and defaults are in
[serve-api.md](serve-api.md#11-configjson).

**Stopping.** Ctrl-C, `SIGTERM` or `POST /admin/shutdown` stop gracefully: the running generation is cancelled, the
warm-start snapshot is saved, exit code 0.

| Exit code | Meaning |
|---|---|
| 0 | graceful stop |
| 1 | startup error (weights dir or tokenizer unreadable, bind error other than port in use). A failed model load does not exit: the server keeps listening in state `error` |
| 2 | usage error (bad flag, bad `--config`, non-loopback bind without a key) |
| 3 | **port in use** |
| 130 | second signal during the stop |
| 128+N | crash on signal N |

## 2. Clients

| Client | API it uses | Needs tools | Notes |
|---|---|---|---|
| Hermes Agent | OpenAI chat | yes | rejects a context below 64 000 at startup; honours `Retry-After` |
| OpenCode | OpenAI chat | yes | set `chunkTimeout` high and `timeout: false` for long prefills |
| pi / omp | OpenAI chat (`openai-completions`) | yes | pi needs a dummy `apiKey`; omp accepts `auth: none` |
| Claude Code | Anthropic messages | yes | best-effort; needs P2 (`/v1/messages` + tools) |
| `curl`, scripts, chat UIs | either | no | the OpenAI side works with P1; Anthropic needs P2 |

All base URLs must use `127.0.0.1` or `localhost`: on a loopback bind the server rejects any other `Host` header
with `403 forbidden_host`.

### Hermes Agent — `~/.hermes/config.yaml`

```yaml
model:
  default: nemochonk-nano
  provider: nemo
  base_url: http://127.0.0.1:<port>/v1
  api_mode: chat_completions
  api_key: <token>
providers:
  nemo:
    api: http://127.0.0.1:<port>/v1
    name: NemoEngine (local)
    transport: chat_completions
    default_model: nemochonk-nano
    context_length: <ctx>
    api_key: <token>
    discover_models: false
    models:
      nemochonk-nano: { context_length: <ctx>, supports_vision: false, supports_reasoning: true }
```

Merge the `model:` keys into the existing `model:` block; do not add a second one.

### OpenCode — `~/.config/opencode/opencode.json`

```json
{ "$schema": "https://opencode.ai/config.json",
  "model": "nemo/nemochonk-nano",
  "provider": { "nemo": {
    "name": "NemoEngine (local)", "npm": "@ai-sdk/openai-compatible",
    "options": { "baseURL": "http://127.0.0.1:<port>/v1", "apiKey": "<token>", "chunkTimeout": 900000, "timeout": false },
    "models": { "nemochonk-nano": { "name": "NemoChonk Nano", "limit": { "context": <ctx>, "output": 8192 },
      "modalities": { "input": ["text"], "output": ["text"] }, "reasoning": true, "temperature": true, "tool_call": true } } } } }
```

This is the `provider` / `npm` / `options` shape in use on this Mac. Newer OpenCode docs rename these to
`providers` / `package` / `settings`; follow whichever the installed version accepts. Add the `nemo` entry next to
the existing providers.

### pi — `~/.pi/agent/models.json`

```json
{ "providers": { "nemo": {
    "baseUrl": "http://127.0.0.1:<port>/v1", "api": "openai-completions", "apiKey": "<token>",
    "models": [ { "id": "nemochonk-nano", "name": "NemoChonk Nano (local)", "reasoning": true,
      "thinkingLevelMap": { "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max" },
      "input": ["text"], "contextWindow": <ctx>, "maxTokens": 8192 } ] } } }
```

The model cannot switch thinking off, so `off` maps to `low`.

### omp — `~/.omp/agent/models.yml`

```yaml
providers:
  nemo:
    baseUrl: http://127.0.0.1:<port>/v1
    api: openai-completions
    auth: none                 # with the API key on: remove this line and add `apiKey: <token>`
    compat:
      supportsMidConversationSystem: true
    models:
      - id: nemochonk-nano
        name: NemoChonk Nano (local)
        reasoning: true
        input: [text]
        contextWindow: <ctx>
        maxTokens: 8192
```

Then select it in `~/.omp/agent/config.yml`:

```yaml
modelRoles:
  default: nemo/nemochonk-nano
```

### Claude Code — shell function (needs P2, best-effort)

Claude Code speaks the Anthropic Messages API and depends on tool calling, both of which come with P2. Anthropic
documents routing Claude Code to non-Claude models through a gateway as unsupported, so treat this as "works when
the model cooperates".

A shell function keeps the override out of normal sessions. The same keys work in the `env` block of a settings
file, but in `~/.claude/settings.json` they would redirect every session. The base URL has **no** `/v1`:

```bash
nemo-claude() {
  ANTHROPIC_BASE_URL="http://127.0.0.1:<port>" ANTHROPIC_AUTH_TOKEN="<token>" \
  ANTHROPIC_MODEL="nemochonk-nano" ANTHROPIC_DEFAULT_OPUS_MODEL="nemochonk-nano" \
  ANTHROPIC_DEFAULT_SONNET_MODEL="nemochonk-nano" ANTHROPIC_DEFAULT_HAIKU_MODEL="nemochonk-nano" \
  CLAUDE_CODE_SUBAGENT_MODEL="nemochonk-nano" \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=<ctx> CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
  claude "$@"
}
```

| Variable | Why |
|---|---|
| `ANTHROPIC_BASE_URL` | sends API requests to the local server |
| `ANTHROPIC_AUTH_TOKEN` | sent as `Authorization: Bearer <token>`. `ANTHROPIC_API_KEY` would be sent as `x-api-key`; the server accepts either |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL`, `CLAUDE_CODE_SUBAGENT_MODEL` | pin every alias and the subagent model. Background calls (titles, summaries) otherwise go wherever the alias points |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | the context window Claude Code assumes; must not exceed the server's `--ctx`. For a model id it does not recognise Claude Code assumes 1M and this variable applies on its own. For a recognised `claude-…` id it only applies together with `DISABLE_COMPACT`, so do not use a `claude-…` alias as the model name here |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | cap on `max_tokens` per request (for an unrecognised id the default is 32 000) |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | no auto-update, telemetry or error-report traffic from this session. Any non-empty value turns it on, including `0` |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | strips pre-release `anthropic-beta` headers, the body fields that pair with them and beta tool-schema fields |
| `CLAUDE_CODE_ATTRIBUTION_HEADER=0` | omits the attribution block at the start of the system prompt. It changes per request, which would defeat the server's prefix cache and force a full prefill every turn |

What Claude Code calls (per the design and its gateway docs, code.claude.com/docs/en/llm-gateway-protocol and
/env-vars, re-checked 2026-12-18):

- `POST /v1/messages?beta=true`, streaming. A non-streaming fallback exists.
- `POST /v1/messages/count_tokens`, optional; it falls back to a character estimate.
- `HEAD /api/hello`, a warm-up probe. The server already answers 200 on `main`.
- `GET /v1/models` only with `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1`. It then keeps only ids containing
  `claude` or `anthropic`, so discovery is not useful here; leave it off.

Retries: 10 by default. `retry-after` is read as integer seconds, and a value above 60 stops the retries;
`x-should-retry` is read too. The server's 5 s `retry-after` stays well inside that.

## 3. `curl` cookbook

`-N` turns off curl's buffering so SSE frames appear as they arrive. The `authorization` header can be dropped
while the API key is off.

### OpenAI chat — on `main`

```bash
# non-streaming
curl -s http://127.0.0.1:<port>/v1/chat/completions \
  -H 'content-type: application/json' -H 'authorization: Bearer <token>' \
  -d '{"model":"nemochonk-nano","max_tokens":512,
       "messages":[{"role":"user","content":"Why is the sky blue?"}]}'

# streaming, with the usage chunk and low reasoning effort
curl -N http://127.0.0.1:<port>/v1/chat/completions \
  -H 'content-type: application/json' -H 'authorization: Bearer <token>' \
  -d '{"model":"nemochonk-nano","stream":true,"stream_options":{"include_usage":true},
       "reasoning_effort":"low",
       "messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

Reasoning arrives as `reasoning_content` (message field, or `delta.reasoning_content` when streaming), the answer
as `content`.

### OpenAI completions (raw prompt, no chat template) — on `main`

```bash
curl -s http://127.0.0.1:<port>/v1/completions \
  -H 'content-type: application/json' -H 'authorization: Bearer <token>' \
  -d '{"model":"nemochonk-nano","prompt":"Once upon a time","max_tokens":64,"temperature":0}'
```

### Models and health — on `main`

```bash
curl -s http://127.0.0.1:<port>/v1/models -H 'authorization: Bearer <token>'
curl -s http://127.0.0.1:<port>/health
```

### Anthropic messages (P2)

```bash
# non-streaming
curl -s http://127.0.0.1:<port>/v1/messages \
  -H 'content-type: application/json' -H 'x-api-key: <token>' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"nemochonk-nano","max_tokens":512,
       "messages":[{"role":"user","content":"Why is the sky blue?"}]}'

# streaming
curl -N http://127.0.0.1:<port>/v1/messages \
  -H 'content-type: application/json' -H 'x-api-key: <token>' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"nemochonk-nano","max_tokens":512,"stream":true,
       "messages":[{"role":"user","content":"Why is the sky blue?"}]}'

# count tokens (needs only the tokenizer; works while the model is unloaded)
curl -s http://127.0.0.1:<port>/v1/messages/count_tokens \
  -H 'content-type: application/json' -H 'x-api-key: <token>' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

`max_tokens` is required on `/v1/messages`.

### Admin — on `main`

```bash
P=http://127.0.0.1:<port>; A='x-nemo-admin: <admin-token>'
curl -s  -H "$A" $P/admin/status                      # state, model, memory, queue, active request, totals
curl -sN -H "$A" $P/admin/events                      # SSE: state, load_phase, request_*, warn, log
curl -s  -H "$A" $P/admin/config                      # effective configuration
curl -s  -H "$A" -X PUT $P/admin/config -d '{"gen":{"temperature":0.7},"model":{"ctx":131072}}'
curl -s  -H "$A" -X POST $P/admin/unload              # busy: 202 "draining", unloads after the work in flight
curl -s  -H "$A" -X POST "$P/admin/unload?force=1"    # cancels the work in flight and unloads now
curl -s  -H "$A" -X POST $P/admin/reload              # unload + load with the pending model.* config (drains too)
curl -s  -H "$A" -X POST $P/admin/load
curl -s  -H "$A" -X POST $P/admin/cancel              # abort the active generation
curl -s  -H "$A" -X POST $P/admin/reset-cache         # drop the KV / prefix cache
curl -s  -H "$A" "$P/admin/logs?tail=50"
curl -s  -H "$A" -X POST $P/admin/shutdown            # graceful stop, exit 0
```

`PUT /admin/config` answers which keys applied live, which need a model reload (`POST /admin/reload`, or
`/admin/unload` then `/admin/load`) and which need a server restart. Reload and unload never cancel a running
request unless asked to (`?force=1` / `{"force":true}`): see `docs/serve-api.md` §9 "Graceful drain".

## 4. Context, timeouts and streaming

**Context must fit the server.** A prompt that does not leave 9 tokens of room in the server's window gets
`400 context_length_exceeded`; nothing is truncated silently. So the context number in each client config
(`context_length`, `limit.context`, `contextWindow`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS`) must not be larger than
`--ctx`. It may be smaller: the client then compacts earlier, which keeps prompts and prefill times short. Read
the live value from `context_window` in `GET /v1/models`.

**Prefill is the slow part.** A cold prompt costs about 3 ms per token before the first output token:

| Prompt | Cold prefill (lower bound, extrapolated from 512-token runs) |
|---|---|
| 8K tokens | ~25 s |
| 32K | ~1.7 min |
| 128K | ~7 min |
| 1M | ~55 min |

Only the first request pays this in full. Later turns of the same conversation reuse the cached prefix and prefill
only the new tail (`usage.prompt_tokens_details.cached_tokens` shows how much was reused). Three things lose the
cache: a side request in between (there is one cache slot, so a title or summary call evicts the conversation),
`--spec` modes other than `off`, and an unload.

**Keep-alives every 5 s.** A streaming response sends its headers at once and then an SSE comment whenever 5 s
pass without output: `: queued N`, `: loading`, `: prefill 12800/20480`. That keeps the connection alive through
any prefill length. Anthropic streams (P2) send `event: ping` instead.

**Non-streaming requests cannot be kept alive.** Nothing is sent until the whole answer exists, so the client's
total request timeout has to cover prefill plus generation. Use streaming for agents.

| Client | Timeout that matters | Setting |
|---|---|---|
| OpenCode | gap between chunks, and the total request time | `"chunkTimeout": 900000` and `"timeout": false` in the provider `options` |
| Claude Code | stream-idle timeout, 5 min without bytes (`API_FORCE_IDLE_TIMEOUT`, `CLAUDE_STREAM_IDLE_TIMEOUT_MS`) | covered by the 5 s pings; nothing to set. `API_TIMEOUT_MS` (default 600 s) only bounds the wait for response headers, which arrive at once. The design gives its non-streaming fallback 300 s per attempt, roughly a 90K-token cold prompt (not confirmed in the docs) |
| Hermes, pi, omp | client-side request / idle timeout | raise it if the client gives up during a long prefill; all three stream |

**Queue.** One generation runs at a time; up to 4 more wait in FIFO order (`--queue`). A queued streaming request
gets its headers and `: queued N` keep-alives immediately. Past that the server answers `429` with
`retry-after: 5`.

## 5. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `curl: (7) Failed to connect` / connection refused | server not running, or another port | start it; check the `listening` line for the port |
| Server exits at once with code **3** | port in use | `lsof -nP -iTCP:<port> -sTCP:LISTEN` shows the owner; stop it or pass `--port` and update every client snippet |
| `403 forbidden_host` | `Host` header is not `127.0.0.1` / `localhost` (for example `host.docker.internal`, a LAN name, a proxy) | use `http://127.0.0.1:<port>`. For containers or LAN use, bind non-loopback with an API key |
| `403 forbidden_origin` | request came from a browser page whose origin is not allowed | restart with `--cors-origin <origin>` |
| `401 invalid_api_key` | API key is on and the client sent none or the wrong one | send `Authorization: Bearer <token>` or `x-api-key: <token>` |
| `401 invalid_admin_token` / `403 admin_disabled` | wrong `x-nemo-admin`, or the server was started without `NEMO_ADMIN_TOKEN` | restart with the variable set and send the same value |
| `400 context_length_exceeded` | prompt is larger than the server's window | lower the client's context setting to at most `--ctx`, or restart with a larger `--ctx` |
| `400 tools_not_supported` | the client sent `tools` to a build without P2, or legacy `functions` / `function_call` | use a build that includes P2; send `tools` instead of `functions` |
| `400 tool_choice_not_supported` | `tool_choice` `required` / a named function (OpenAI) or `any` / `tool` (Anthropic); there is no constrained decoding | use `auto` |
| `400 unsupported_content` | image, audio or file content part | text only over HTTP; images work in `nemo chat --image` |
| `404` on `/v1/messages` | a build without P2 | use a build that includes P2 |
| `404 model_not_found` | server runs with `--accept-any-model off` and the name is not known | use `nemochonk-nano` |
| `503 model_not_loaded` | model is unloaded (lazy start, `/admin/unload`, idle unload, or a failed load) and load-on-request is off or unavailable (P4 `idle.autoload`) | `POST /admin/load` (or the app's **Load**); if `/health` says `error`, read `model.error` in `/admin/status` |
| The app says *"A NemoEngine server is already running (pid N, port P)"* | an earlier app instance died and left its server running (P4 `server.lock`) | **Adopt** it, or **Stop it**. *Cannot adopt* means the lock's admin token was refused or the pid does not match: stop it, or `kill <pid>` |
| The app refuses to start the server: another process listens on the port | a server you started by hand, or another program | stop it (`lsof -nP -iTCP:<port> -sTCP:LISTEN` shows the owner), or change the port in the app |
| `429 rate_limit_exceeded` (Anthropic API, P2: `529 overloaded_error`) | queue full | retry after `retry-after` seconds; fewer parallel agents, or a larger `--queue` |
| Stream stalls, then the client times out | client idle timeout shorter than the keep-alive interval, or a proxy buffering SSE | connect directly; raise the client's chunk / idle timeout |
| Every turn is slow to start | prefix cache is being lost | check `cached_tokens`; look for side requests, `--spec` not `off`, or a per-request system prompt change (Claude Code: `CLAUDE_CODE_ATTRIBUTION_HEADER=0`) |

`/admin/logs?tail=N` and the `request` events on `/admin/events` show, per request, the prompt, cached and
generated token counts, the prefix-reuse path, TTFT and tok/s.

## 6. Images: `nemo vision` and `nemo chat --image`

The HTTP server is text-only. Images work from the CLI:

```sh
# chat with one image attached to the first user message
build/nemo chat --weights-dir ~/nemo-engine/weights --backend metal --image photo.png

# the vision encoder alone: embeddings to a file, shape in the JSON line
build/nemo vision --weights-dir ~/nemo-engine/weights --backend metal \
  --image photo.png --out /tmp/emb.f32 --json
```

`nemo vision` loads only the image tower (no text model, arena or KV). It writes the `[IMG]` embeddings to `--out`
as raw little-endian `f32`, shape `[tokens, dim]`, and ends stdout with one JSON summary line:

```json
{"status":"ok","cmd":"vision","exit_code":0,"width_tokens":3,"height_tokens":2,"tokens":6,"dim":3072,
 "resized_width":84,"resized_height":56,"out":"/tmp/emb.f32","backend":"metal", "vision":{ "…": "timings, bytes" }}
```

With `--json` that line is the only stdout line; without it a human-readable line comes first. Load the file with
`np.fromfile("/tmp/emb.f32", "<f4").reshape(tokens, dim)`.

Limits of `chat --image`: one image per conversation, attached to the first user message; `/reset` drops it; it
needs `--spec off` (the default) and is a usage error with `bench`. Any format ImageIO decodes works; PNG is
decoded exactly, JPEG can differ by a few levels from a Pillow decode. Details: [REPORT-vision.md](reports/REPORT-vision.md).
