# `nemo serve` — HTTP API reference

Reference for the local API server. How to start it and wire clients: [client-wiring.md](client-wiring.md).
Design: [design-gui-app.md](design-gui-app.md) §5. What P1 built and tested: [REPORT-serve.md](reports/REPORT-serve.md).

**Status marks.** Unmarked sections describe P1 and were checked against the code in `src/server/` and a running
server on the synthetic test model. **P2** marks the Anthropic API and tool calling, implemented on branch `p2`
(its `REPORT-p2.md` lists the conformance checks and is authoritative for exact codes and shapes); a build without
P2 answers those routes `404` and a non-empty `tools` array with `400 tools_not_supported`. **P4** marks behaviour
added on branch `p4a` (auto-idle, load-on-request, `server.lock`, the dev lock, 2 slots, every `model.advanced.*`
key; `REPORT-p4.md` is authoritative); a P1–P3 server accepts those settings but ignores them.

| Endpoint | Purpose | State |
|---|---|---|
| `GET /health` | liveness + state, no auth | main |
| `HEAD /api/hello` | Claude Code warm-up probe, 200 | main |
| `GET /v1/models`, `GET /v1/models/{id}` | model list | main |
| `POST /v1/chat/completions` | OpenAI chat | main (tools: P2) |
| `POST /v1/completions` | OpenAI raw-prompt completion | main |
| `POST /v1/messages` | Anthropic messages | **P2** (404 without it) |
| `POST /v1/messages/count_tokens` | Anthropic token count | **P2** (404 without it) |
| `/admin/*` | status, events, config, lifecycle, logs | main |

Embeddings, audio and `/v1/responses` are not served (404).

## 1. Basics

**Base URL.** `http://127.0.0.1:6366` (default port 6366, loopback only). OpenAI clients use
`http://127.0.0.1:6366/v1`; Anthropic clients use the root without `/v1`. HTTP/1.1 only: no TLS, no HTTP/2.
Keep-alive and pipelining are supported; request bodies may use `Content-Length` or chunked encoding;
`Expect: 100-continue` is answered.

**Bodies.** JSON, UTF-8. Unknown fields are ignored. Every response carries `x-request-id: req_<24 alnum>`, minted
by the server (a client-sent id is not echoed).

**Auth.**

| Surface | Header | When |
|---|---|---|
| `/v1/*` | `Authorization: Bearer <key>` **or** `x-api-key: <key>` | only when a key is set (`NEMO_API_KEY` or `--api-key`). Off by default: any or no key is accepted |
| `/admin/*` | `x-nemo-admin: <token>` | always. The token is the server's `NEMO_ADMIN_TOKEN`; if that is unset, admin is disabled (403 `admin_disabled`) |
| `/health`, `/api/hello` | none | never gated |

**Browser guard.** A request with an `Origin` header is rejected (403 `forbidden_origin`) unless the origin is
listed in `network.cors_origins`; listed origins get `access-control-allow-origin` and a 204 preflight. On a
loopback bind, a `Host` header that is not `127.0.0.1`, `localhost` or `[::1]` is rejected (403 `forbidden_host`).
Admin always requires a loopback `Host`. `/health` is exempt from both checks. CLI and agent clients send no
`Origin` and are unaffected.

**Model names.** The canonical id is `nemochonk-nano`. Default aliases are `mistral-5-nano` and `nemo`
(`model.aliases` / `--alias` replace that list). With `model.accept_any_model_name` on (the default), any string
(`gpt-4o`, `claude-sonnet-4-5`, …) maps to the one model and is echoed back unchanged in the response. With it
off, an unknown name gets 404 `model_not_found`. A missing `model` field means `nemochonk-nano`.

**Ignored parameters.** These are accepted and have no effect; the response lists the ones a request used in an
`x-nemo-ignored` header (comma-separated): `top_k`, `frequency_penalty`, `presence_penalty`,
`repetition_penalty`, `logit_bias`, `logprobs`, `top_logprobs`, `user`, `metadata`, `store`, `cache_control`,
`service_tier`, `context_management`, `parallel_tool_calls`, `tool_choice`. With `gen.sampling_policy = force`
the client's `temperature`, `top_p`, `min_p` and `seed` join the list; with `reasoning.policy = force` so does
`reasoning_effort`.

**Concurrency.** One generation at a time. Up to `network.queue_depth` (4) more requests wait in FIFO order; past
that the answer is 429. Requests that arrive while the model is loading are queued.

## 2. `GET /health`

```json
{"status":"ok","state":"ready"}
```

`state` is one of `unloaded`, `loading`, `ready`, `busy`, `unloading`, `stopping`, `error`.

## 3. `GET /v1/models`

One shape that satisfies both OpenAI and Anthropic clients. One entry per id (canonical first, then aliases):

```json
{"object":"list","has_more":false,"first_id":"nemochonk-nano","last_id":"nemo","data":[
 {"id":"nemochonk-nano","object":"model","type":"model","created":1797630022,"created_at":"2026-12-18T21:40:22Z",
  "owned_by":"nemo-engine","display_name":"NemoChonk Nano 95B-A7B","context_window":1048576}, …]}
```

`context_window` is the loaded context (or the configured one while unloaded). `created` is the server start
time. `GET /v1/models/{id}` returns one entry with the requested id. Both work while the model is unloaded.

## 4. `POST /v1/chat/completions`

### Request

| Field | Handling |
|---|---|
| `model` | see Model names |
| `messages[]` | required, non-empty. Roles: `system`, `developer` (= system), `user`, `assistant`. `content` is a string or an array of `{type:"text"}` parts (`input_text` / `output_text` also accepted). System messages in the middle of a conversation stay in place. An empty assistant message is dropped. A trailing assistant message is a prefix the model continues |
| `messages[].reasoning_content` (or `reasoning`) | on assistant messages: the turn's reasoning, rendered as the template's think chunk |
| `temperature` | 0–2, default `gen.temperature` (1.0). `0` = greedy |
| `top_p` | (0, 1], default 1.0 |
| `min_p` | [0, 1), default 0.005. Extension |
| `seed` | integer. Else `gen.seed`, else random per request |
| `max_tokens` / `max_completion_tokens` | either; integer ≥ 1; default `gen.max_tokens_default` (4096). Clamped to `ctx − prompt − 9` |
| `stop` | string or up to 8 strings. Matched on the visible text by the server and never emitted. Does not apply to reasoning |
| `reasoning_effort` (or `reasoning.effort`) | `none` / `minimal` / `low` → low; `medium` / `high` → high; `xhigh` / `max` → max. Default `reasoning.default` (high). Other values → 400. The model cannot turn thinking off |
| `response_format` | `json_schema` → the schema goes into the prompt; `json_object` → schema `{"type": "object"}`; `text`. **Prompt-level only, not enforced**: there is no grammar-constrained sampling |
| `stream` | boolean; SSE below |
| `stream_options.include_usage` | adds a final usage chunk |
| `return_token_ids` | extension (vLLM style): adds `prompt_token_ids` and `choices[0].token_ids` |
| `n` | `> 1` → 400 `n_not_supported` |
| `tools`, assistant `tool_calls`, role `tool` | **P2** (below). Without P2: non-empty → 400 `tools_not_supported`. `tools: []` is always accepted |
| legacy `functions`, `function_call`, role `function` | 400 `tools_not_supported` (also with P2) |
| content parts `image_url`, `input_image`, `image`, `input_audio`, `audio`, `file`, `input_file` | 400 `unsupported_content` |

A prompt with `prompt_tokens + 9 ≥ ctx` is rejected with 400 `context_length_exceeded` (`param: "messages"`).
Nothing is truncated.

**P2 additions (design §5.1):** `tools` in OpenAI function format (`strict` accepted, not enforced; another tool
`type` → 400 `unsupported_tool_type`); `tool_choice` `auto` honoured, `none` drops the tools, `required` / a named
function → 400 `tool_choice_not_supported` (no constrained decoding); assistant `tool_calls` and `tool` messages in
the history (a `tool` message must follow a tool call, else 400 `invalid_tool_message`); `finish_reason:
"tool_calls"`; streamed `delta.tool_calls` with server-made ids `call_<9 alnum>`; `parallel_tool_calls` ignored.

### Response (non-streaming)

```json
{"id":"chatcmpl-<24 alnum>","object":"chat.completion","created":1797630035,"model":"<as requested>",
 "choices":[{"index":0,"message":{"role":"assistant","content":"…","reasoning_content":"…"},
             "logprobs":null,"finish_reason":"stop"}],
 "usage":{"prompt_tokens":34,"completion_tokens":12,"total_tokens":46,
          "prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}},
 "x_nemo":{"ttft_ms":37.4,"prefill_tok_s":908.8,"decode_tok_s":682.4,"queue_ms":0.03,"prefix_path":"c"}}
```

| Field | Meaning |
|---|---|
| `message.reasoning_content` | the model's `[THINK]…[/THINK]` text. Present only when non-empty. `reasoning.expose = inline` moves it into `content` as `<think>…</think>`; `hidden` drops it |
| `finish_reason` | `stop` (end of sequence or a stop string), `length` (`max_tokens` or context full), `tool_calls` (P2: the turn ended after one or more tool calls) |
| `usage.prompt_tokens` | encoded prompt length |
| `usage.prompt_tokens_details.cached_tokens` | prefix reused from the KV cache |
| `usage.completion_tokens` | sampled tokens including reasoning; the end-of-sequence token is not counted |
| `usage.completion_tokens_details.reasoning_tokens` | the reasoning span, markers included |
| `x_nemo.prefix_path` | `a` = prompt extended the cache, only the tail was prefilled; `b` = rolled back to the previous prompt, then prefilled the rest; `k` = rolled back to a prefix checkpoint inside the common prefix (`model.advanced.prefix_checkpoints` > 0; `spec off` and `spec auto`), then prefilled the rest; `c` = cold, full prefill (`spec off` and `spec auto`); `s` = `spec mtp` / `lookup` session, always cold |

### Streaming (SSE)

`Content-Type: text/event-stream`, chunked. Each frame is `data: <json>` followed by a blank line. Order:

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","created":…,"model":"…","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}

data: {…,"choices":[{"index":0,"delta":{"reasoning_content":"The user asks"},"logprobs":null,"finish_reason":null}]}

data: {…,"choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}]}

data: {…,"choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}

data: {…,"choices":[],"usage":{…}}

data: [DONE]
```

- The role chunk goes out with the response headers, before any queueing, loading or prefill.
- One frame per decode step that produced visible text. Output is always valid UTF-8: a character split across
  tokens is held until complete.
- The usage chunk appears only with `stream_options.include_usage`, after the finish chunk.
- **Keep-alives.** Whenever 5 s pass without a frame the server sends an SSE comment: `: queued N`, `: loading`,
  `: prefill <done>/<total>` or `: generating <n>`. Clients must ignore comment lines (standard SSE).
- **Mid-stream error.** `data: {"error":{…}}`, then the stream ends without `[DONE]`.
- A client disconnect cancels the generation at the next step.

## 5. `POST /v1/completions`

Raw prompt, no chat template: the model sees BOS + the tokenized prompt.

| Field | Handling |
|---|---|
| `prompt` | required. A string, an array with one string, an array of token ids, or an array with one array of ids. More than one prompt → 400 `n_not_supported`. Ids outside the vocabulary → 400 `invalid_prompt` |
| `temperature`, `top_p`, `min_p`, `seed`, `max_tokens`, `stop`, `n`, `stream`, `stream_options`, `return_token_ids` | as chat |
| `echo: true`, non-empty `suffix`, `best_of > 1` | 400 |

Response: `{"id":"cmpl-…","object":"text_completion","created":…,"model":"…","choices":[{"index":0,"text":"…",
"logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":…,"completion_tokens":…,"total_tokens":…,
"prompt_tokens_details":{"cached_tokens":…}},"x_nemo":{…}}`. `text` is everything the model wrote, reasoning
included. Streaming uses the same `text_completion` object per frame with `choices[0].text` deltas, then a frame
with `finish_reason`, the optional usage frame and `data: [DONE]`.

## 6. Anthropic-compatible API — P2

Implemented by P2 (branch `p2`); a build without P2 answers `404`. This section follows design §5.2, with the
field names and codes checked against `REPORT-p2.md` §3 on that branch, which stays authoritative.

### `POST /v1/messages`

Query strings (`?beta=true`) and the `anthropic-version` / `anthropic-beta` headers are accepted and ignored.

| Field | Handling |
|---|---|
| `model` | see Model names |
| `max_tokens` | **required** (400 `max_tokens: Field required`); clamped to the remaining context |
| `system` | string or text blocks → one system message (blocks joined with a blank line) |
| `messages[]` | `user` / `assistant`, plus `system` entries in place. Content is a string or blocks: `text`; `thinking` (→ think chunk; `redacted_thinking` dropped); `tool_use`; `tool_result` (text parts joined; `is_error` prefixes `Error: `); `image` / `document` → 400. A trailing assistant message is a prefill |
| `temperature`, `top_p`, `stop_sequences` | as the OpenAI side; `top_k` ignored |
| `output_config.effort` | `low` → low; `medium` / `high` → high; `xhigh` / `max` → max |
| `thinking` | without `effort`: `budget_tokens` < 4 096 → low, < 32 000 → high, else max. Absent or `disabled`: effort low and the thinking text is not returned (its tokens still count as output). `adaptive` without effort → `reasoning.default` |
| `tools`, `tool_choice` | `{name, description, input_schema}`; `auto` honoured, `none` drops the tools, `any` / `tool` → 400 `tool_choice_not_supported`. Server-side tools (`web_search_*`, `bash_*`, `text_editor_*` …) are dropped and listed in `x-nemo-ignored` |
| `stream` | SSE below |
| `cache_control`, `context_management`, `metadata`, beta fields | accepted and ignored |

Non-streaming response:

```json
{"id":"msg_…","type":"message","role":"assistant","model":"<as requested>",
 "content":[{"type":"thinking","thinking":"…","signature":"nemo:1:<id>"},
            {"type":"text","text":"…"},
            {"type":"tool_use","id":"toolu_…","name":"…","input":{}}],
 "stop_reason":"end_turn","stop_sequence":null,
 "usage":{"input_tokens":25,"output_tokens":15,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}
```

`input_tokens` excludes the cached part, which is reported as `cache_read_input_tokens`. `stop_reason`:
`end_turn`, `max_tokens` (also when the context is full), `stop_sequence` (with the matched string in
`stop_sequence`), `tool_use`. There is no `x_nemo` field; the timings are in the `request` events of
`/admin/logs`. Whitespace-only text blocks are not emitted.

Streaming: each frame is `event: <type>` / `data: <json>` / blank line, in this order:

```
message_start        {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"…","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":1}}}
ping                 {"type":"ping"}                    also every 5 s during load / queue / prefill
content_block_start  {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}
content_block_delta  {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"…"}}
content_block_delta  {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"nemo:1:<id>"}}
content_block_stop   {"type":"content_block_stop","index":0}
content_block_start  {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}
content_block_delta  {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}
content_block_stop   {"type":"content_block_stop","index":1}
content_block_start  {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_ab12","name":"read_file","input":{}}}
content_block_delta  {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"a.txt\"}"}}
content_block_stop   {"type":"content_block_stop","index":2}
message_delta        {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":5,"cache_read_input_tokens":20,"output_tokens":15}}
message_stop         {"type":"message_stop"}
```

`message_start` reports the whole prompt as `input_tokens` with cache 0, because the cached / uncached split is known
only after the prefill; `message_delta.usage` carries the final split.

Errors use the Anthropic shape, and mid-stream errors arrive as `event: error`:

```json
{"type":"error","error":{"type":"invalid_request_error","message":"…"},"request_id":"req_…"}
```

| Status | `error.type` |
|---|---|
| 400 | `invalid_request_error` (context overflow: message `prompt is too long: N tokens > M maximum`) |
| 401 | `authentication_error` |
| 403 | `permission_error` |
| 404 | `not_found_error` |
| 413 | `request_too_large` |
| 429 | `rate_limit_error` |
| 500, 503 and other 5xx | `api_error` (503: model not loaded or the server is stopping) |
| 529 | `overloaded_error` (queue full; the OpenAI side answers 429) |

Retryable errors carry `retry-after: <integer ≤ 60>` and `x-should-retry: true`.

### `POST /v1/messages/count_tokens`

Same body as `/v1/messages` without `max_tokens`. Answers `{"input_tokens": N}` by rendering the chat template and
counting. It needs only the tokenizer, so it works while the model is unloaded and never triggers a load.

## 7. Errors (OpenAI shape, `main`)

```json
{"error":{"message":"…","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}
```

`param` and `code` are `null` when not applicable. Every 429 and 503 carries `retry-after: 5`.

| Status | `type` | `code` | When |
|---|---|---|---|
| 400 | `invalid_request_error` | `invalid_json` | body is not a JSON object |
| 400 | | `null` (see `param`) | a field has the wrong type or range |
| 400 | | `invalid_messages` | the chat template rejected the message sequence |
| 400 | | `context_length_exceeded` | prompt + 9 ≥ context |
| 400 | | `tools_not_supported` | legacy `functions` / `function_call` / role `function`; without P2 also `tools` / tool calls / tool results |
| 400 | | `tool_choice_not_supported` | P2: `tool_choice` `required` or a named function |
| 400 | | `unsupported_tool_type` | P2: a tool whose `type` is not `function` |
| 400 | | `invalid_tool_message` | P2: a `tool` message that does not follow a tool call |
| 400 | | `unsupported_content` | image, audio or file part |
| 400 | | `n_not_supported` | `n > 1` or several prompts |
| 400 | | `invalid_prompt` | completion token id out of range |
| 400 | | `bad_request` | malformed HTTP. Also sent with 417, 501 and 505 for an unsupported `Expect`, transfer coding or HTTP version |
| 401 | `authentication_error` | `invalid_api_key` | key set and missing / wrong |
| 401 | `authentication_error` | `invalid_admin_token` | admin token missing / wrong |
| 403 | `permission_error` | `forbidden_host` | `Host` is not loopback |
| 403 | `permission_error` | `forbidden_origin` | `Origin` not in `cors_origins` |
| 403 | `permission_error` | `admin_disabled` | `NEMO_ADMIN_TOKEN` not set |
| 404 | `invalid_request_error` | `model_not_found` | unknown model with `accept_any_model_name` off |
| 404 | `invalid_request_error` | `not_found` | unknown route |
| 405 | `invalid_request_error` | `method_not_allowed` | wrong method |
| 408 | `invalid_request_error` | `request_timeout` | request not complete after 30 s |
| 413 | `invalid_request_error` | `request_too_large` | body over `max_body_mb` |
| 431 | `invalid_request_error` | `headers_too_large` | request head over 64 KB |
| 429 | `rate_limit_error` | `rate_limit_exceeded` | queue full |
| 500 | `server_error` | `server_error` | generation failed / internal error |
| 500 | `server_error` | `cancelled` | cancelled by `POST /admin/cancel` |
| 503 | `server_error` | `model_not_loaded` | model unloaded, or load failed |
| 503 | `server_error` | `cancelled` | cancelled by a forced unload, a forced reload (`model reloading: generation cancelled`) or shutdown |
| 503 | `server_error` | `server_shutting_down` | server is stopping |
| 503 | `server_error` | `too_many_connections` | more than 64 open connections (`retry-after: 1`, no `x-request-id`) |

A request cancelled while streaming gets the error as its last `data:` frame. A non-streaming request cancelled
by an admin action gets the error status instead of a partial completion.

The error text does not say who cancelled; the log does. The `request` log event of a cancelled request has
`cancel_reason` (`client` = disconnect or a client that stopped reading, `admin` = `POST /admin/cancel`,
`unload` = forced unload, `reload` = forced reload, `shutdown`, `overflow` = 1 MB output buffer full) and `cancel_phase` (`queued`,
`prefill`, `decode`). A request cancelled during prefill still reports the work done: `prompt_tokens`,
`cached_tokens`, `path`, `prefill_ms`, `prefill_tok_s` and `prefilled_tokens` (tokens forwarded before the cancel;
`ttft_ms` stays 0, no token was produced). A `prefix` event with `action:"cancelled_prefill"` adds `cached` (tokens
kept in the KV cache), `reused`, `common`, `tokens`, `us`, `path`, `reason` and `spec`. The prefix forwarded before
the cancel stays in the KV cache with `model.spec` `off` (a retry of the same prompt continues from it, path `a`)
and `auto` (kept, but the next `auto` request still starts from an empty slot until `auto` reuses prefixes). The
exit summary keeps `prefilled_tokens` / `prefill_ms` for completed prefills and adds `cancelled_prefills`,
`cancelled_prefilled_tokens` and `cancelled_prefill_ms`; actual prefill time is `prefill_ms + cancelled_prefill_ms`.

## 8. Limits

| Limit | Value | Over the limit |
|---|---|---|
| Request head (request line + headers) | 64 KB | 431 |
| Request body | `network.max_body_mb`, default 64 MiB | 413 |
| Open connections | 64 | 503 `too_many_connections` |
| Queued requests behind the active one | `network.queue_depth`, default 4 (0 = accept only when idle) | 429 |
| JSON nesting depth | 64 | 400 `invalid_json` |
| Incomplete request | 30 s read timeout | 408 |
| Idle keep-alive connection | 5 min | closed |
| Active SSE stream | no timeout | — |
| Per-request output buffer | 1 MB of unsent deltas; socket send timeout 10 s | the generation is cancelled |
| `stop` strings | 8 | 400 |
| Context | `prompt + 9 < ctx` | 400 `context_length_exceeded` |

## 9. Admin API

All under `/admin/*` on the same port, with `x-nemo-admin: <token>` and a loopback `Host`. Meant for the GUI;
usable from `curl`.

| Endpoint | Answer |
|---|---|
| `GET /admin/status` | the status document below |
| `GET /admin/events` | SSE stream (below) |
| `GET /admin/config` | the effective configuration in the `config.json` shape, without secrets |
| `PUT /admin/config` | validates the document. 200 `{"applied":[…],"needs_reload":[…],"needs_restart":[…],"errors":[]}`; 400 with `errors:[{"key","message"}]` and nothing applied if any key is invalid |
| `POST /admin/load` | 202 `{"status":"loading",…}`; 200 if already loaded; 409 while stopping. With an unload pending ([graceful drain](#graceful-drain)) the unload becomes a reload: 202 `{"status":"draining","action":"reload",…}` |
| `POST /admin/unload` | idle: 202 `{"status":"unloading",…}`; 200 if not loaded; busy (a request active or queued): 202 `{"status":"draining",…}`, unloads once that work has finished ([graceful drain](#graceful-drain)). `?force=1` or the body `{"force":true}` cancels the work and unloads at once (reason `unload`); 409 while stopping |
| `POST /admin/reload` | unload + load with the pending `model.*` config (`config_pending.needs_reload`). Idle: 202 `{"status":"reloading",…}`; not loaded: 202 `{"status":"loading",…}` (a load); busy: 202 `{"status":"draining",…}` like unload. `?force=1` / `{"force":true}` cancels the work (reason `reload`) and reloads at once; 409 while stopping |
| `POST /admin/cancel` | 200 `{"cancelled":"req_…"}` or `{"cancelled":null}` |
| `POST /admin/reset-cache` | 200 `{"status":"ok","message":"cache reset"}`; 409 when not loaded (200 while unloaded with `prefix_persist` or `prefix_spill` on: their files are deleted). Drops the KV / prefix cache, and the prefix spill bank |
| `POST /admin/shutdown` | 202, then a graceful stop (exit 0) |
| `GET /admin/logs?tail=N` | `{"lines":[…]}`: the last N (default 200, max 2000) log events as JSON objects, level info and above |

**`PUT /admin/config`.** Send the keys to change; known keys that are absent keep their values. Changes are
sorted by tier: `gen.*`, `reasoning.*`, `idle.*` and `network.{cors_origins,max_body_mb,queue_depth}` apply to
the next request; `model.*` is reported in `needs_reload` and used by the next `/admin/load` after an unload;
`network.{host,port,api_key_enabled}` and `app.*` are reported in `needs_restart`. The server does not write the
file; persisting it is the GUI's job (P3).

### Graceful drain

(perf2-reload-drain.) `POST /admin/unload` and `POST /admin/reload` never cancel work unless asked to:

- **Idle** (nothing active or queued): they act at once, as before. 202 `{"status":"unloading"|"reloading",
  "message","action","draining":false,"forced":false}`.
- **Busy** (a request in prefill or generating, or queued): nothing is cancelled. The action becomes the
  *pending admin action* and the answer comes at once (the handler never waits for the engine):

  ```json
  {"status":"draining","action":"reload","draining":true,"forced":false,
   "message":"reload pending: waiting for 1 request in flight to finish (nothing is cancelled; …)",
   "waiting":{"active":"req_…","ahead":1,"queued_behind":0},"replaced":null}
  ```

  The request active at that moment and the requests already queued (`ahead`) run to completion with their
  normal usage, prefix and metrics. Then the engine thread unloads (reload: unloads and loads with the pending
  `model.*` config). With `model.advanced.prefix_persist` on, the unload saves the prefix caches as usual. A queued
  request whose client goes away no longer counts.
- **Requests that arrive while draining** queue behind the action; they never jump ahead of it:
  - pending **reload**: admitted (queue limits as usual) and run on the reloaded model; a stream gets its headers
    and keep-alives while it waits.
  - pending **unload**, `idle.autoload` on: admitted; the model unloads, then loads again for them (as for any
    request that arrives during an unload).
  - pending **unload**, `idle.autoload` off: 503 `model_not_loaded` with `retry-after: 5` ("model unload pending: …").
  - `count_tokens`, `/health`, `/v1/models` and `/admin/*` keep answering.
- **One pending action, the last request wins.** A second unload / reload while one is pending replaces its action
  (`"replaced":"unload"|"reload"`) but keeps its barrier (it still runs when the work in flight at the *first*
  request is done). `POST /admin/load` while an unload is pending turns it into a reload (so unload-then-load, the
  GUI's "Reload to apply", still applies the new config without a cancel). Requests admitted behind a pending
  reload that an unload then replaced: with `idle.autoload` on they load the model again after the unload; with
  it off they get 503 `model_not_loaded` when the unload runs.
- **Force** (`?force=1`, `?force=true`, or the JSON body `{"force":true}`; either form is enough; another `force`
  query value is a 400 `invalid_parameter`): today's immediate path. The active and queued requests are cancelled
  (`cancel_reason` `unload` or `reload`, 503 `cancelled`, full cancel metrics as in §7), a pending drain is dropped,
  and the action runs at once. 202 adds `"forced":true,"cancelled":"req_…"|null,"cancelled_queued":N`.
- **`POST /admin/cancel`** still cancels the active request (reason `admin`); a pending drain then proceeds with
  the next request ahead of it, or acts at once.
- **No idle unload** while an action is pending (`idle.unload_at` is `null`); the timer restarts after it.
- **Shutdown** (`SIGTERM`, `/admin/shutdown`) never waits for a drain: the active request is cancelled (reason
  `shutdown`) as before and the pending action is dropped (log `admin_drain` `phase:"dropped"`).
- **Status and logs.** `/admin/status` has `drain` (below) and `totals.drains`. Log events: `admin_drain` with
  `phase` `pending` | `repeat` | `replaced` (fields `action`, `active`, `ahead`, `queued_behind`), `complete`
  (`waited_ms`, `waited_for`, `ran` = requests that ended while it waited, `requests` = drain requests folded in,
  `queued_behind`), `forced` / `replaced` (a forced or immediate action dropped it) and `dropped` (shutdown);
  `admin_action` (`action`, `mode` `immediate` | `forced`, `cancelled`, `cancelled_queued`) for the immediate
  paths. `/admin/events` sends a `drain` event at `pending` / `repeat` / `replaced` / `complete` / `forced` / `dropped`.
  During a reload the server passes through `unloading` → `unloaded` (reason `reload`) → `loading` → `ready`.

**Unload** saves the warm-start snapshot (unless the interval save already holds this arena) and really frees the
model and weight mappings. The process keeps listening, and the tokenizer stays loaded.

**P4: idle timer and load on request.**
- **Idle timer.** After `idle.minutes` with no generation request (and nothing queued or running), the server
  unloads by itself: state `unloaded`, reason `idle`, log event `idle_unload`. Only generation requests reset the
  timer; `/health`, `/admin/*`, `/v1/models` and `count_tokens` do not. `0` turns it off.
- **Autoload** (`idle.autoload`, default on). A generation request while `unloaded` is queued and starts the load.
  A stream gets its headers at once, then `: loading` comments (OpenAI) or `ping` events (Anthropic) at least
  every 2 s until the first token. A non-streaming request waits.
- **Load failure.** Every waiting request gets 503, and the state becomes `error`. In `error`, a request retries
  the load at most once per 5 s; within that window it gets 503 with the error at once.
- **Autoload off.** 503 `model_not_loaded` with `retry-after: 5` until `/admin/load`.
- **Memory pressure** (`idle.on_memory_pressure`, default on; perf2-pressure-guard). An arena that no longer fits in
  RAM (other apps grew after the load) collapses decode to ~0.3 tok/s, so the server unloads an idle model under
  sustained critical pressure instead of keeping it:
  - *Sampling.* Only while the state is `ready` and nothing is active, queued or pending (load, unload,
    reset-cache): the engine thread reads `sysctl kern.memorystatus_vm_pressure_level` (1 normal, 2 warning,
    4 critical) every **2 s**, starting at once when the engine becomes idle, plus the available memory
    (`(free + inactive + speculative) × page size`, `host_statistics64`, for the log). Nothing is sampled while
    unloaded, loading, busy, or with the key off. A request that starts also samples once.
  - *Unload.* **3 consecutive `critical` samples** (≥ 4 s) unload the model through the idle-unload path, decided
    under the same lock as the idle timer: warm-start snapshot as for an idle unload, prefix caches saved when
    `model.advanced.prefix_persist` is on (`prefix_persist` trigger `pressure`), dev lock released, state
    `unloaded`, reason `pressure`, log event `pressure_unload` (warn) with `level`, `samples`, `critical_s`,
    `interval_ms`, `idle_s`, `avail_bytes`, `unload_ms`, `snapshot`, `prefix`. Autoload reloads on the next
    generation request (an `auto-max` arena re-measures its headroom at that load).
  - *Never.* A single critical sample, any `warning` level, or a sample that is not `critical` resets the streak.
    A running or queued request is never cancelled: a request that starts under critical pressure runs (log event
    `memory_pressure` `action: deferred`, at most once a minute) and the streak restarts when the engine is idle
    again. Load, unload, reset-cache and every request restart the streak.
  - *Log.* `memory_pressure` events on level changes (`level`, `previous`, `action` `watch`|`deferred`|`unload`,
    `critical_samples`, `unload_after`, `avail_bytes`, `id` at a request start); warn level when critical.
  - The GUI keeps its own immediate unload on the kernel's critical event (`POST /admin/unload`, reason `manual`);
    the two agree because both only unload an idle model. `idle.on_memory_pressure: false` (live) turns both off.
  - Tests only: env `NEMO_TEST_MEM_PRESSURE` replaces the sysctl level (`normal`|`warning`|`critical`, or a file
    path whose first word is one, re-read on every sample) and `NEMO_TEST_MEM_PRESSURE_MS` the period (10–60000 ms).

**Prefix persistence (default on for serve, `model.advanced.prefix_persist`).** Normally an unload drops every KV
slot's prefix cache, so the first request after a reload re-prefills its whole prompt. With the key on:
- **Save.** Every unload (idle and `/admin/unload`) and a clean shutdown writes each slot's cache to
  `<prefix_persist_file>.slot<k>`: the cached ids, their KV / indexer / GDP / MTP rows, the path-B rollback
  snapshot and the slot's reasoning-splice record (log event `prefix_persist` `action: save`; `idle_unload` gains
  `prefix: saved|none|failed|off`). Only plain decoding (`model.spec: off`) has a prefix cache; a slot with image
  embeddings is skipped. Size: ~5.3 KB per cached token + 63 MB (≈ 0.6 GB at 100K tokens); written in ~0.3–0.6 s.
- **Restore.** The next load (autoload included) reads the files back before the first request runs (event
  `prefix_restore`), so a request that continues the conversation reuses the prefix (`cached_tokens`, path `a`/`b`).
  A file is restored only into the same weights (manifest hash, `params.json` hash), the same `model.ctx`, dense /
  lm-head mode, chunk, backend, build and `spec: off`; anything else, or a corrupt / truncated file, is rejected
  (`prefix_persist` `action: reject` with the reason) and the slot starts cold. Every file is deleted once read,
  restored or not: the prompt ids live on disk only while the model is unloaded.
- **Privacy.** The files hold the conversation's token ids (the prompt text, recoverable with the tokenizer) and
  the splice record (messages + reasoning text), mode `0600` in a `0700` directory. `POST /admin/reset-cache`
  while unloaded deletes them (`200`, "persisted prefix cache removed").

**Prefix spill (default on for serve, `model.advanced.prefix_spill`; perf2-prefix-spill).** With one KV slot
(`model.slots: 1`, the default) every request that does not continue the cached prompt resets the slot: a short
side request (a client's title / summary call) wipes a long conversation's cache, and the conversation's next turn
re-prefills everything (live: a 347-token title request cost the next turn a 93 564-token re-prefill, 526.6 s).
With the key on, the long cache goes to disk first and comes back when its conversation returns:
- **Save.** Right before a request drops at least `prefix_spill_min_tokens` (default 1024) cached tokens — a
  reset (`prefix_path` `c`) or a rollback to a prefix checkpoint below them (`k`) — the slot's state (the same
  file format as prefix persistence: ids, KV / indexer / GDP rows, rollback snapshot, splice record) is written to
  a two-entry bank `<prefix_spill_file>.0` / `.1` (default `~/.cache/nemo-engine/prefix-spill.bin.{0,1}`). Target
  entry: the one holding an older state of the same conversation (its ids a prefix of the new ones; identical:
  nothing written), else an empty one, else the one a restore is just reading, else the one with the fewest tokens
  — unless that holds more than twice as many tokens as the cache being dropped: then nothing is written, so a long
  side prompt cannot push out a much longer main conversation. Path `b` (rollback to the previous prompt) keeps
  the conversation in the slot and spills nothing. A failed write logs `save_failed` and the request goes on.
  Write time is ~0.1–0.6 s at 100K tokens (the persist measurements); like a restore's read, it counts in the
  request's `ttft_ms`, not in `prefill_ms`.
- **Restore.** Before a request runs, if a bank entry serves its prompt better than the routed slot's own cache
  (the entry's ids are a proper prefix of the prompt: path `a`; or its rollback snapshot is: path `b`; compared with
  what the slot would reuse via `a` / `b` / `k`), the entry is validated (header / meta / state hashes, weights
  manifest, `params.json`, ctx, dense / lm-head mode, chunk, backend, build, `spec: off`, layout — fail closed:
  `reject`, file deleted, the request runs on the slot's own cache), the slot's current cache is spilled when it
  qualifies, and the entry is imported into the slot with its ids, snapshot and splice record. Then the normal
  `a` / `b` paths run: `cached_tokens` counts the restored prefix and the output is bitwise what the
  uninterrupted conversation produces. Entries stay in the bank after a restore (a conversation may come back
  more than once). A spilled conversation's splice record keeps serving prompt building, so its next turn is still
  spliced even after a side request recorded its own.
- **Lifetime.** `POST /admin/reset-cache` deletes the bank. Unload and clean shutdown delete it too, unless
  `prefix_persist` is on (and the next load's config still reads the same bank): then it stays and the next load
  re-validates both entries. A load with `prefix_persist` off deletes leftovers (a crash). `model.spec` other than
  `off`: disabled with a warning (`prefix_spill` `action: load`, `enabled: false`) and stale files deleted.
- **Disk.** At most two entries of ~5.3 KB per cached token + 63 MB each (≈ 0.6 GB per entry at 100K tokens, so
  ≤ 1.2 GB), in the bank directory.
- **Privacy.** Like prefix persistence, the files hold conversation token ids (the prompt text, recoverable with the
  tokenizer) and the splice record (messages + reasoning text) — here *while the model is loaded*, not only while
  unloaded. Mode `0600` in a `0700` directory; `POST /admin/reset-cache` deletes them.
- **Log events** `prefix_spill`: `load`, `save`, `skip` (`unchanged`, `keep_larger`, `covered`), `save_failed`,
  `restore` (`reuse` vs the slot's own `prev_reuse`, `kept`: whether the entry survived the swap), `reject`,
  `remove`, `keep` (src/diag/log.hpp).

### Status document

```json
{"state":"busy","reason":null,"pid":4242,"uptime_s":5121,"build":"d7028a0",
 "listen":{"host":"127.0.0.1","port":6366},
 "model":{"loaded":true,"id":"nemochonk-nano","ctx":1048576,"backend":"metal","spec":"off","load_ms":5830,
          "warm":{"ok":true,"restore_pct":50,"restored":3000,"bytes":10027008000,"failed":0},"error":null},
 "memory":{"footprint":31200000000,"rss":41600000000,"dense":13660000000,"arena_capacity":20401094656,
           "arena_used":20401094656,"arena_clamped":false,"kv_used":84300000,"kv_reserved":6228541440,
           "hw_memsize":68719476736},
 "cache":{"slot0_tokens":20480,"slots":[{"slot":0,"tokens":20480,"requests":37,"last_used_at":1797635400}]},
 "idle":{"minutes":15,"seconds":900,"autoload":true,"load_on_start":"eager","unload_at":null,"timer":"active",
         "memory_pressure":{"enabled":true,"watching":false,"source":"sysctl","level":"normal",
                            "available_bytes":9126805504,"checked_at":1797635399,"critical_samples":0,"unload_after":3,
                            "interval_s":2,"samples":412,"deferred":0,"unloads":0,"last_unload_at":null}},
 "dev_lock":{"respect":true,"held":true,"owner":"14:02:11 pid=4242 nemo serve (port 6366)",
             "path":"/Users/me/nemo-engine/.realrun.lockdir"},
 "queue":{"depth":0,"max":4},
 "request":{"id":"req_…","api":"openai.chat","phase":"generating","prompt_tokens":20480,"prefill_pos":20480,
            "cached_tokens":20112,"generated":412,"tok_s":74.1},
 "totals":{"requests":37,"generated_tokens":51234,"errors":0,"cancelled":2,"cancelled_prefill_ms":2410.5,"drains":1},
 "drain":null,
 "config_pending":{"needs_reload":["model.ctx"],"needs_restart":[]}}
```

The numbers above are illustrative.

| Field | Meaning |
|---|---|
| `state` | `unloaded`, `loading`, `ready`, `busy`, `unloading`, `stopping`, `error` |
| `reason` | for `unloaded`: `startup` (lazy start), `manual`, `idle` (P4), `reload` (between the unload and the load of `/admin/reload`) or `pressure` (sustained critical memory pressure, perf2-pressure-guard); for `error`: `load_failed` or `dev_lock` (P4); else `null` |
| `build` | git commit the binary was built from |
| `model.ctx`, `backend`, `spec` | loaded values, or the configured ones while unloaded |
| `model.load_ms` | last load time; `null` while unloaded |
| `model.warm` | snapshot acceptance (`ok`), configured percentage (`restore_pct`), restore reads submitted (`restored`), successful bytes (`bytes`) and failed reads (`failed`). At 0% a valid snapshot has `ok: true` with no reads |
| `model.error` | last load failure message, else `null` |
| `memory.footprint`, `rss` | live process numbers, bytes |
| `memory.dense`, `arena_*`, `kv_*` | engine snapshot taken after each state change and request, not during one |
| `memory.arena_clamped` | the engine's memory guard reduced the arena below the request |
| `memory.arena_policy` | `auto` \| `auto-max` \| `manual` (the configured policy) |
| `memory.arena_requested`, `arena_clamp_reason`, `avail_at_load`, `headroom_at_load`, `staging_planned` | the last load's arena budget ([Arena memory policy](#arena-memory-policy)); `0` / `""` before a load |
| `memory.gpu_dense`, `gpu_bound` | dense bytes the GPU reads, and dense + arena + every cache reservation |
| `memory.recommended_working_set`, `max_buffer_length`, `wired_limit_mb` | Metal's limits and `sysctl iogpu.wired_limit_mb` (`0` = OS default, `-1` = absent) |
| `cache.slot0_tokens` | tokens held in the KV cache |
| `cache.slots` | P4: one entry per KV slot: `tokens`, `requests`, `last_used_at` (unix seconds or `null`) |
| `idle` | P4: `minutes` (rounded up), `seconds` (exact), `autoload`, `load_on_start`, `unload_at` (unix seconds while loaded and idle, else `null`), `timer` (`"active"`, or `"off"` when `minutes` is 0). A P1–P3 server reports `timer: "not_implemented"` |
| `idle.memory_pressure` | perf2-pressure-guard (absent on older servers): `enabled` (`idle.on_memory_pressure`), `watching` (sampling right now: ready, idle, nothing pending), `source` (`sysctl`; `env`/`test` in tests), `level` (`normal`\|`warning`\|`critical`\|`unknown` of the last sample, `null` before the first), `available_bytes` (`null` if not sampled), `checked_at` (unix seconds of the last sample), `critical_samples` (current streak), `unload_after` (3), `interval_s` (2), `samples`, `deferred` (requests started under critical pressure), `unloads`, `last_unload_at` (unix seconds or `null`). The last sample stays while nothing is sampled (unloaded / busy) |
| `dev_lock` | P4: `respect` (`model.respect_dev_lock`), `held` (this server holds the lockdir), `owner` (our owner line while held, else the holder that refused the last load, or `null`), `path` |
| `queue` | waiting requests and the limit |
| `request` | the active request, live; `null` when idle. `phase`: `queued`, `prefill`, `generating`. `api`: `openai.chat`, `openai.completions` |
| `totals` | since server start. `cancelled`: cancelled requests; `cancelled_prefill_ms`: prefill time spent on requests cancelled during prefill; `drains`: drained unloads / reloads completed |
| `drain` | the pending admin action ([graceful drain](#graceful-drain)), else `null`: `{"action":"unload"\|"reload","since":<unix s>,"waited_ms","waiting_for":"req_…"\|null,"ahead","queued_behind","requests"}`. `ahead`: requests still to finish before it; `queued_behind`: requests admitted after it |
| `config_pending` | keys changed by `PUT /admin/config` that still need a reload or restart |

### `GET /admin/events`

SSE with named events (`event: <name>` / `data: <json>`). The current `state` is sent first on connect; a
`: ping` comment follows every 15 s of silence. A subscriber that falls more than 4096 frames behind is dropped.

| Event | Data |
|---|---|
| `state` | `{"state","reason"}` |
| `load_phase` | `{"phase","at_ms","ms"}`: one per load step |
| `request_start` | `{"id","api","model","stream","prompt_tokens"}` |
| `request_progress` | once a second while a request is active: `{"id","phase","prompt_tokens","prefill_pos","cached_tokens","generated","tok_s"}` |
| `request_end` | `{"id","finish","prompt_tokens","cached_tokens","generated","ttft_ms","decode_tok_s","total_ms"}` plus `error` on failure. `finish`: `stop`, `length`, `cancelled`, `error`. A cancelled request adds `cancel_reason`, `cancel_phase` and `prefill_ms` (§7) |
| `drain` | the pending admin action changed: `{"action","phase"}` plus `ahead` / `replaced` (`pending`, `repeat`, `replaced`) or `waited_ms` / `ran` (`complete`); `forced` / `replaced` / `dropped` when it is dropped |
| `warn` | a warn / error log line as JSON |
| `log` | an info log line as JSON |

Prompt text, headers and keys are never logged.

## 10. Process lifecycle

`nemo serve` prints one JSON line per lifecycle event on **stdout** and always ends with the exit summary line:

```
{"ev":"listening","host":"127.0.0.1","port":6366,"pid":4242}
{"ev":"state","state":"loading"}
{"ev":"state","state":"ready"}
{"ev":"state","state":"stopping"}
{"status":"ok","cmd":"serve","exit_code":0, …}
```

`state` lines are printed for `unloaded`, `loading`, `ready`, `unloading`, `stopping` and `error`. The
per-request `ready` ↔ `busy` changes are not printed (follow `/admin/events` for those). With `--port 0` the
chosen port is in the `listening` line. Warnings and errors go to stderr; `--log-file F` writes the full JSONL
event log (`nemo-diag-v1`).

| Exit code | Meaning |
|---|---|
| 0 | graceful stop: `SIGTERM`, `SIGINT` or `POST /admin/shutdown`. The active generation is cancelled with a terminal frame and the warm-start snapshot is saved |
| 1 | error: weights dir or tokenizer unreadable, log file, bind failure other than port in use |
| 2 | usage: unknown or bad flag, unreadable or invalid `--config`, non-loopback `--host` without an API key |
| 3 | port in use (`EADDRINUSE`) |
| 4 | P4: another `nemo serve` holds `server.lock`: `another nemo serve is running (pid N, port P; lock PATH)` on stderr |
| 130 | a second signal during the stop |
| 128+N | crash on signal N; the last line is `{"status":"crash","signal":N}` |

A load failure does not exit: the server keeps listening in state `error` and `POST /admin/load` retries.

Environment: `NEMO_API_KEY` (API key), `NEMO_ADMIN_TOKEN` (enables admin), `NEMO_LOCK_FILE` and
`NEMO_DEV_LOCK_DIR` (P4: lock paths for tests; the flags `--lock-file` / `--dev-lock-dir` win).

**P4: `server.lock`.** At startup the server takes an exclusive `flock` on
`~/Library/Application Support/NemoEngine/server.lock` (under `$HOME`) and holds it for its lifetime. The file
(mode 0600, written atomically) is `{"pid","host","port","started_at","version","admin_token","build"}`, with the
bound port. A lock nobody holds (crash, `SIGKILL`) is taken over. A clean exit removes the file if it is still ours.

**P4: dev lock.** With `model.respect_dev_lock` on (default), the server holds `~/nemo-engine/.realrun.lockdir`
(the `tools/realrun_lock.sh` protocol, owner `HH:MM:SS pid=N nemo serve (port P)`) while a model is loaded, and
releases it at unload and shutdown. If another run holds it, the load fails at once: state `error`, reason
`dev_lock`, the holder in `model.error`. A lockdir whose owner pid is dead is taken over.

## 11. `config.json`

Read only with `--config PATH`; the GUI's file is `~/Library/Application Support/NemoEngine/config.json`.
Precedence: flags > config file > defaults. Unknown keys and `tools.*` are ignored and preserved (returned by
`GET /admin/config`). An invalid value is a usage error at startup (exit 2) and a 400 on `PUT /admin/config`.

Tier: **live** = next request; **reload** = next model load; **restart** = server restart.

| Key | Values | Default | Flag | Tier |
|---|---|---|---|---|
| `network.host` | string | `127.0.0.1` | `--host` | restart |
| `network.port` | 1024–65535 | `6366` | `--port` (also `0` = any free port) | restart |
| `network.api_key_enabled` | bool, informational: the key itself comes only from `NEMO_API_KEY` / `--api-key` | `false` | — | restart |
| `network.cors_origins` | up to 64 strings | `[]` | `--cors-origin` (repeatable) | live |
| `network.max_body_mb` | 1–512 | `64` | `--max-body-mb` | live |
| `network.queue_depth` | 0–16 | `4` | `--queue` | live |
| `model.weights_dir` | directory with `dense.bin`, `experts.bin`, `manifest.json`, `params.json`, `tekken.json`; `~` expands | required | `--weights-dir` | reload |
| `model.backend` | `metal` \| `cpu` | `metal` | `--backend` | reload |
| `model.ctx` | 2048–1048576 | `1048576` | `--ctx` | reload |
| `model.arena_mb` | `"auto"` \| `"auto-max"` \| 8192–38912 (38 GiB: one MTLBuffer, see [Arena memory policy](#arena-memory-policy)) | `"auto-max"` (headroom-clamped by `memory_reserve_gb`); `"auto"` = min(24 GiB, 60 % RAM − dense − slots × planned KV), floor 8 GiB | `--arena-mb` (`auto`, `auto-max` or MiB) | reload |
| `model.memory_target_gb` | 0 (off) \| 8–1024 GiB: `auto-max` asks for min(38 GiB, target − planned caches) | `0` | `--memory-target-gb` | reload |
| `model.memory_reserve_gb` | 4–16 GiB kept free by the extended clamp (`auto-max`, manual > 24576) | `6` | `--memory-reserve-gb` | reload |
| `model.dense`, `model.lm_head` | `int8` \| `bf16` | `int8` | `--dense`, `--lm-head` | reload |
| `model.spec` | `off` \| `auto` \| `mtp` \| `lookup`. `off` and `auto` keep the prefix cache (paths a / b / c; `auto` adds one 30.2 MiB GDP rollback copy per slot, disables disk persistence and spill, and starts with an empty prefix cache after reload); `mtp` and `lookup` disable it (every request re-prefills the whole prompt) | `off` | `--spec` | reload |
| `model.chunk` | 16–256 | `64` | `--chunk` | reload |
| `model.warm_start` | bool | `true` | `--arena-warm on\|off` | reload |
| `model.slots` | `1` \| `2` (P4; 2 needs `ctx` ≤ 262144 and reserves a KV window per slot: a side request no longer evicts the main conversation's cache) | `1` | `--slots` | reload |
| `model.respect_dev_lock` | bool (P4, above) | `true` | `--respect-dev-lock on\|off` | reload |
| `model.aliases` | up to 32 strings | `["mistral-5-nano","nemo"]` | `--alias` (repeatable; replaces the list) | reload |
| `model.accept_any_model_name` | bool | `true` | `--accept-any-model on\|off` | reload |
| `model.advanced.io_threads` | 0–64 | `4` | `--io-threads` | reload |
| `model.advanced.prefetch` | bool | `true` | `--no-prefetch` | reload |
| `model.advanced.prefetch_depth` | 1–2 | `1` | `--prefetch-depth` | reload |
| `model.advanced.prefetch_width` | 0–512. Zero predicts top_k. Smaller positive widths narrow single-row lookahead only. | `0` | `--prefetch-width` | reload |
| `model.advanced.dense_skip` | class list | `router,idx_k` (serve/GUI default; chat CLI default `router`) | `--dense-skip` | reload |
| `model.advanced.dense_warm_threads` | 0–64 (P4) | `8` | `--dense-warm-threads` | reload |
| `model.advanced.resident_at_load` | bool (P4) | `true` | `--resident-at-load` | reload |
| `model.advanced.sw_dense` | `off` \| `multi` \| `all` (P4) | `multi` | `--sw-dense` | reload |
| `model.advanced.mma_dense` | 0–65536, 0 = off (P4) | `16` | `--mma-dense` | reload |
| `model.advanced.mma_xs` | bool (P4) | `false` | `--mma-xs` | reload |
| `model.advanced.spec_depth` | 0 (auto) – max drafts; `spec: mtp` needs ≤ 3 (P4) | `0` | `--spec-depth` | reload |
| `model.advanced.lookup_ngram`, `lookup_min_ngram` | 1–64, `lookup_ngram` ≥ `lookup_min_ngram` (P4) | `3`, `2` | `--lookup-ngram`, `--lookup-min-ngram` | reload |
| `model.advanced.mtp2_thresh`, `mtp2_q2_thresh` | 0–1 (P4) | `0.6`, `0.35` | `--mtp2-thresh`, `--mtp2-q2-thresh` | reload |
| `model.advanced.arena_warm_file` | path; `""` = the startup value (P4) | `""` | `--arena-warm-file` | reload |
| `model.advanced.arena_restore_pct` | Integer 0–100. Validate the whole snapshot, then restore the hottest saved entries, rounded down and capped at available slots. Zero skips expert reads. Arena size and writeback are independent. | `50` | `--arena-restore-pct` | reload |
| `model.advanced.arena_warm_interval` | 0–86400 s (P4) | `60` | `--arena-warm-interval` | reload |
| `model.advanced.kernels_dir` | path; `""` = the startup value (P4) | `""` | `--kernels-dir` | reload |
| `model.advanced.tekken` | path; `""` = the startup value (P4) | `""` | `--tekken` | restart |
| `model.advanced.stall_factor` | 1–1000 (P4) | `3` | `--stall-factor` | reload |
| `model.advanced.prefix_persist` | bool: keep each slot's prefix cache across unload / reload (below; `spec: off` only) | `true` | — | reload |
| `model.advanced.prefix_persist_file` | path; `""` = `~/.cache/nemo-engine/prefix-state.bin`; slot k uses `<path>.slot<k>` | `""` | — | reload |
| `model.advanced.prefix_checkpoints` | 0–64, 0 = off. GDP prefix checkpoints per slot (below); `model.spec: off` or `auto` (ignored with a warning otherwise). Each costs one GDP state copy: 31.65 MB on the real model (32 GDP layers × 0.99 MB), so N = 4 adds 127 MB per slot, reserved at load | `4` | `--prefix-checkpoints` | reload |
| `model.advanced.prefix_spill` | bool: spill a long prefix cache to disk before a request drops it, restore it when its prompt returns (§9 "Prefix spill"; `spec: off` only) | `true` | `--prefix-spill on\|off` | reload |
| `model.advanced.prefix_spill_file` | path; `""` = `~/.cache/nemo-engine/prefix-spill.bin`; bank entry k uses `<path>.<k>` (k = 0, 1) | `""` | `--prefix-spill-file` | reload |
| `model.advanced.prefix_spill_min_tokens` | 1–1048576: only a drop of at least this many cached tokens is spilled | `1024` | `--prefix-spill-min-tokens` | reload |
| `model.advanced.prefetch_vote` | 0–512; prefill lookahead keeps experts predicted by ≥ N chunk tokens (0/1 = every predicted expert). IO only, logits bitwise equal (REPORT-perf-prefetch-mtp.md) | `0` | `--prefetch-vote` | reload |
| `model.advanced.prefetch_vote_min_n` | 1–65536; the vote / top-B / budget filter applies only to forwards of ≥ M tokens (decode / verify keep the union) | `16` | `--prefetch-vote-min-n` | reload |
| `model.advanced.prefetch_top_b` | 0–512, 0 = no cap; at most B lookahead targets per layer, most votes first | `0` | `--prefetch-top-b` | reload |
| `model.advanced.prefetch_budget` | 0–512, 0 = off; the selection goes to the arena most votes first and at most B reads start per MoE layer per prefill forward (resident experts are only touched). IO only (REPORT-perf2-prefetch-budget.md) | `0` | `--prefetch-budget` | reload |
| `model.advanced.prefetch_first_moe` | bool; prefetch the first MoE layer from the previous prefill chunk's routing | `false` | `--prefetch-first-moe on\|off` | reload |
| `model.advanced.demote_unused_prefetch` | bool; mispredicted prefetches become the next eviction victims at the end of their layer. Honoured in every `spec` mode (an explicit `false` also applies under `auto`) | `true` | `--demote-unused-prefetch on\|off` | reload |
| `model.advanced.mtp_append_kv_only` | bool; cache-only MTP rows (`spec: auto` / `mtp`), bitwise the same rows | `false` | `--mtp-append full\|kv` | reload |
| `model.advanced.prefill_block` | 0–8192, 0 = off; prompts (or their parts between prefix checkpoints) of ≥ 256 tokens run layer by layer over blocks of up to N tokens, so each MoE layer's experts are read once per block. At [2048](reports/REPORT-local-prefill-decode.md), long scans can finish with two shorter passes and retain experts popular near the end of a block. Logits and caches bitwise those of the chunked prefill (with `mma_experts` N: unless the prompt's last piece has fewer than N tokens); progress events and a cancel wait for the end of a block; + 0.16 GiB staging at 1024. Below 2 × `chunk` it has no effect (REPORT-prefill-block.md) | `1024` | `--prefill-block` | reload |
| `model.advanced.mma_experts` | 0–65536, 0 = off; Metal: the MoE experts of forwards of ≥ N tokens (prefill) run on the GPU tensor units. About 1.6x faster 8K prefill with blocks; it rounds differently from the exact kernels, so a near-tied token can change (REPORT-prefill-block.md §6) | `16` | `--mma-experts` | reload |
| `model.advanced.mma_experts_xs` | bool; the inputs of those experts as fp16 hi + lo | `false` | `--mma-experts-xs` | reload |
| `model.advanced.mma_dense_small` | 0 disables it. At 1–16, eligible Metal projections use 16 × 128 tiles from N through 16 tokens unless regular dense MMA takes precedence. The [tested pair](reports/REPORT-spec-verify.md) uses this at 6 with `mma_experts` at 5. Both can change logits and sampled output on draft checks and short prompt tails. | `0` | `--mma-dense-small` | reload |
| `gen.temperature` | 0–2 | `1.0` | `--temp` | live |
| `gen.top_p` | (0, 1] | `1.0` | `--top-p` | live |
| `gen.min_p` | [0, 1) | `0.005` | `--min-p` | live |
| `gen.seed` | `null` (random per request) \| integer ≥ 0 | `null` | `--seed` | live |
| `gen.max_tokens_default` | 1–1048576 | `4096` | `--max-tokens` | live |
| `gen.stop` | up to 8 strings, used when the request sends no `stop` | `[]` | — | live |
| `gen.sampling_policy` | `client` (request values win) \| `force` (server values win) | `client` | `--sampling-policy` | live |
| `reasoning.default` | `low` \| `high` \| `max` | `high` | `--reasoning-effort` | live |
| `reasoning.policy` | `client` \| `force` | `client` | — | live |
| `reasoning.expose` | `separate` (`reasoning_content`) \| `inline` (`<think>…</think>` in `content`) \| `hidden` | `separate` | `--reasoning-expose` | live |
| `reasoning.history` | `splice` \| `verbatim` (below) | `splice` | `--reasoning-history` | live |
| `idle.load_on_start` | `eager` (load at startup) \| `lazy` (listen at once; load on `/admin/load` or, with autoload, the first generation request) | `eager` | `--load-on-start` | live |
| `idle.minutes` | 0–720, 0 = off (P4: the idle timer above; `--idle-min` also takes a fraction ≥ 0.016 for tests) | `15` | `--idle-min` | live |
| `idle.autoload` | bool (P4: load on request, above) | `true` | `--autoload on\|off` | live |
| `idle.on_memory_pressure` | bool. Sustained critical memory pressure unloads an idle model (§9 Memory pressure; the GUI also acts on it with `POST /admin/unload`) | `true` | — | live |
| `app.log_level` | `warn` \| `info` \| `debug` | `info` | `--log-level` | restart |
| `app.updates.check` | `off` \| `launch` \| `daily` (P5: the GUI's update check; the server validates and keeps it) | `launch` | — | restart |
| `app.updates.channel` | `releases` \| `main` (P5; v1 builds update from their source checkout, so `main`) | `main` | — | restart |
| `app.updates.auto_download` | bool (P5; ignored in v1) | `false` | — | restart |
| `app.updates.skipped_version` | `null` \| a commit sha or release tag (1–128 printable characters, no spaces) (P5) | `null` | — | restart |

The `app.updates.*` keys (design §11) are validated, kept and written back by `GET /admin/config`, but the
server never acts on them. Other `app.*` keys belong to the GUI and are ignored by the server. Flags accept wider ranges than the file in a
few places (`--queue` 0–64, `--max-body-mb` 1–4096, `--ctx` 1–1048576, `--arena-mb` 1–38912 MiB for synthetic test models).

### Arena memory policy

The expert arena is the engine's cache of MoE expert spans (3.2 MiB each, 14 848 in the real checkpoint). A larger
arena means fewer SSD reads per token: on real 8K text the parent's A/B measured arena 22 → 32 GiB raising prefill
167–177 → 262 tok/s and the arena hit rate 92 → 98 %, decode p50 16.2 → 14.4 ms, with a 39.8 GB footprint on a quiet
64 GB Mac. Short synthetic benchmarks barely change (24 GiB already holds ~98 % of their accesses). The arena only
helps while it stays in RAM: with other apps resident, 26–32 GiB arenas collapsed decode to ~0.3 tok/s (the VM pages
arena and dense pages out and every GPU submission faults them back). Three policies:

| `arena_mb` | Size | Load-time clamp |
|---|---|---|
| `"auto"` (default) | resolved by the engine at load: min(24 GiB, floor_GiB(0.60 × RAM − GPU dense − planned − staging)), floor 8 GiB (24 GiB if RAM is unknown) | legacy: avail − planned − staging − 6 GiB, never below 8 GiB |
| manual ≤ 24576 | as given | legacy |
| `"auto-max"` (opt-in) | 38 GiB, or min(38 GiB, `memory_target_gb` − planned caches) | **extended**, below |
| manual 24577–38912 | as given | **extended**, below |

**Planned caches** (one set, used by `auto`, the legacy clamp and the extended clamp; perf2-budget-exact):
`planned = slots × ctx × (KV 4 224 + indexer 1 056 B) + MTP rows (slots × ctx × 660 B, only when the MTP caches are
allocated, i.e. spec ≠ off) + the whole GDP store` — one 31 653 888 B recurrent state per slot, plus the prefix-bank
slot when spec is on (`auto`), plus `prefix_checkpoints` states per slot (spec off). At 1M with 1 slot that is
5.16 GiB (spec off) / 5.80 GiB (spec auto), the same bytes the engine allocates (`init.arena.planned_bytes`).

**`auto`** is resolved in the engine at load (`EngineConfig::arena_auto`, `auto_arena_bytes` in `model.cpp`):
`arena = clamp(floor_GiB(0.60 × hw.memsize − GPU dense − planned − staging), 8, 24) GiB`, where GPU dense is the
dense set the GPU really reads for the configured `--dense` / `--lm-head` (int8 ≈ 4.5–4.8 GB; bf16 maps dense.bin) —
not the 12.7 GiB dense.bin the server used before. It always goes through the legacy clamp afterwards and never
switches to the extended clamp. 64 GB Mac, int8 dense, chunk 64:

| slots | spec | 256K | 512K | 1M |
|---|---|---|---|---|
| 1 | off | 24 | 24 | 24 |
| 1 | auto | 24 | 24 | 24 |
| 2 | off | 24 | 24 | 23 |
| 2 | auto | 24 | 24 | 21 |

(Before: 1 slot 24 / 22 / 19, 2 slots 22 / 19 / 13 GiB. 2 slots + spec off + 8 checkpoints per slot at 1M: 22 GiB.)

**Prefill staging** (`prefill_staging_bound(StagingShape)` in `model.cpp`, Metal only; derivation and measurements in
`docs/reports/REPORT-perf2-budget-exact.md`). Deferred prefill encodes a whole chunk before it waits; the shared
staging buffer is reset only at that wait, so everything staged per forward accumulates. The GDP-mixer scratch and the
MoE expert hidden (formerly staged: ≈ 445 MB per chunk of 64, ≈ 1.8 GB at chunk 256) now live in private reusable
buffers, like the DSA scores. The bound is
`2·D + 2·pow2(max(D, readout))` for the shared buffer (D = per-forward staged demand; readout = logits rows × vocab ×
4 B, rows = chunk for eval/probe), plus each private scratch's capacity + ½ growth transient (GDP planes, expert hidden,
DSA scores ≤ 64 MiB cap, top-k state, split-K MQA partials, MMA partials), plus a 32 MiB margin. It no longer grows
with ctx once the 64 MiB scores cap is reached: chunk 64 = 0.353 GiB (378 724 352 B) at 256K–1M (was 0.5 / 1 / 2 GiB),
chunk 128 = 0.516 GiB (was up to 4), chunk 256 = 0.844 GiB (was up to 8); at 32K it is 0.271 GiB, where the old
`8 × chunk × ctx × 4 B` (0.0625 GiB) under-counted. `prefill_block` adds its activation workspace and larger expert
tables: 0.461 / 0.601 / 0.788 GiB in total at 512 / 2048 / 4096 (chunk 64, 256K–1M). `test_metal_equiv` checks every measured term against it.

**Extended clamp** (sampled after the dense weights are loaded and their dead pages dropped, before the arena exists):
`avail = (free + inactive + speculative) × page_size`;
`headroom = avail − planned − staging − memory_reserve_gb`; `arena = min(request, floor_GiB(headroom))`. There is no
8 GiB floor: below 2 GiB the load **fails** with the numbers (`arena budget: … < 2 GiB minimum`), below 8 GiB it warns.
Closing apps and reloading re-samples the headroom, so the next load gets a larger arena.

**38 GiB cap.** The arena is one no-copy `MTLBuffer`. Metal reports `maxBufferLength` 38.88 GiB on the M5 Max and
`newBufferWithBytesNoCopy` returns nil at 39 GiB (38 GiB works), so 38912 MiB is the largest arena; config and
flags reject more. If a region still cannot be bound (another device, a driver refusal) the load fails with
`arena … could not be bound as one GPU buffer (maxBufferLength …)` instead of silently staging every expert per call.

**Wired limit facts.** `sysctl iogpu.wired_limit_mb` is `0` by default, meaning "the OS picks", and on the 64 GB M5 Max
Metal then already reports `recommendedMaxWorkingSetSize` = 51.84 GiB (0.81 × RAM). Every safe budget here
(≤ 38 GiB arena + ≤ 5.9 GiB caches + ~3.5 GiB int8 dense + staging ≤ 49.4 GiB) fits under it, so **no sysctl change
is needed**. Setting `iogpu.wired_limit_mb=49152` is a session-only ceiling in MiB (resets on reboot), adds no RAM,
cannot stop the VM reclaiming arena pages and may even lower the advertised ceiling to 48 GiB. The engine logs
`gpu_memory.{recommended_working_set, max_buffer_length, wired_limit_mb}` and warns only when GPU-bound + staging
exceeds the recommended working set, or when a non-zero wired limit is below it.

**Risk that remains.** The clamp sees load-time headroom only. Apps opened afterwards (browsers, IDEs, other models)
can still push the arena out of RAM and collapse decode; nothing resizes a live arena. Watch `vm_stat` swapouts and
the compressor; unload (`POST /admin/unload`) or reload with a smaller arena when memory gets tight.
`idle.on_memory_pressure` (default on) unloads an **idle** model after ≥ 4 s of critical pressure (§9), and the
autoloaded reload re-measures the headroom; a generation already running under pressure is not interrupted and can
still be slow until it ends.

**Diagnostics.** The `init` event's `arena` object adds `budget_policy`, `budget_extended`, `target_bytes`,
`staging_bytes`, `mtp_bytes`, `headroom_bytes`, `clamp_reason` (`""`, `headroom`, `max_buffer`, `headroom_below_min`,
`request_below_min`, `target_below_planned`), `budget_dense_bytes` (the GPU dense set `auto` subtracted),
`auto_ram_bytes` (`auto` only) and `staging_bound` (every term of the staging bound: `shared_demand`, `readout`,
`shared`, `gdp`, `experts`, `dsa_scores`, `dsa_topk`, `mqa`, `mma`, `workspace` (block prefill), `margin`, `total`; `budget_policy` is `auto` for
auto loads); `init` and the exit summary carry `gpu_memory` (`gpu_dense_bytes` — what
the GPU reads: int8 dense + int8 head ≈ 3.5 GiB, not dense.bin's 12.72 GiB —, `gpu_bound_bytes`, `planned_staging_bytes`,
`staging_peak_bytes`, `scratch_private_bytes`, `stage_demand_peak_bytes`, Metal limits, `wired_limit_mb`,
`unbound_regions`); the summary's `arena_budget` gets the same
policy fields. The 60 % "GPU-bound set" warning now counts the GPU-read dense bytes, applies to legacy loads only
(extended loads log an `arena_budget` info line instead) and the 85 % guard is unchanged.

**`reasoning.history = splice`.** Most clients send the assistant's previous answer back without its reasoning.
Re-encoding that history would differ from what the model actually produced, so the prefix cache would miss and
the whole conversation would be prefilled again. With `splice`, when a request is exactly the previous
conversation plus the previous visible answer plus new messages, the server rebuilds the prompt from its own
record of that turn (reasoning included), so the cache hits and only the new tail is prefilled. Reasoning the
client does send is always honoured, and any mismatch falls back to the plain encoding. `verbatim` turns this off.

**`model.advanced.prefix_checkpoints` (perf-prefix-ckpt; serve default 4; 0 = off).** The KV cache can be cut at any
position, but the model's recurrent (GDP) state cannot, so a prompt that shares only part of the cached one
(an agent re-rendering its last message, a new conversation behind the same system prompt and tools) used to be
prefilled from token 0 unless it extended the previous prompt (`prefix_path` `b`). With N > 0 the server keeps up
to N copies of the slot's GDP state at earlier positions and rolls back to the deepest one inside the common
prefix (`prefix_path` `k`, `cached_tokens` = that position). They are taken during prefill, exactly at forward
boundaries: at the end of the system/tools head (the first `[INST]`), at the starts of the last two messages,
and near the end of the prompt (the last chunk boundary ≥ 8 tokens before it). Least recently used ones are
evicted; the head is refreshed by every request that reuses it. The result is bitwise what a full prefill
computes on the CPU backend; on Metal with the tensor units a split shorter than `mma_dense` / `mma_experts`
tokens moves to the chunk grid so every piece keeps the kernel route a full chunk takes (the same chunking
caveat as paths `a`/`b`). Memory: one GDP state copy per checkpoint (31.65 MB on the real model), N × slots
copies reserved at load; the load-time arena clamp counts them, the `arena_mb: "auto"` estimate does not. Log events: `prefix` with
`action: "rollback_checkpoint"`, and `prefix_ckpt` per prefill (`from`, `to`, `at`, `copies`, `evicted`,
`valid`); the `summary` gains a `prefix_checkpoints` object.

**Prefix checkpoints under `model.spec: auto` (perf2-ckpt-auto).** The same key works with `spec: auto`: the
auto prefill takes the checkpoints at the same positions, each right after that forward's MTP-head rows, and
path `k` resumes the speculative session there (KV, GDP state, last hidden state and the MTP rows of the
prefix), so a prompt that diverges inside the cached one re-prefills only from the checkpoint instead of from
token 0. Paths `a` (extension) and `b` (the previous prompt + more, or the same prompt again) keep priority when
they reuse at least as much. On the CPU backend the result is bitwise a full prefill (greedy and sampled
replies); on Metal the target state follows the planner rule above, and the MTP rows of the re-prefilled tail
can round differently only where a batch crosses `mma_dense` / `mma_experts` rows. That can change drafts (and so the later
verify batch shapes), but not the prefilled target state or the first token's logits (the same caveat as auto
paths `a`/`b`). Memory under `auto`: N checkpoint copies + the auto
prefix snapshot (one more copy) per slot. Neither checkpoints nor auto prefixes are written by
`prefix_persist` (which keeps `spec: off` slots only); a reload starts without checkpoints.
