# REPORT-p2 — `nemo serve` P2: Anthropic Messages API + tool calling (both APIs)

Branch `p2` off main `d7028a0`. Design: `docs/design-gui-app.md` §5.1 (tool rows), §5.2, §5.4, §8, §9 P2, §10.2–10.3.
Builds on P1 (`REPORT-serve.md`). Everything here is tested on SYNTHETIC models only (`tests/orch_synth.hpp`,
`build/diag_synth`); no test opens `weights/**`, a real `tekken.json` / `params.json` / `manifest.json` or
`~/Downloads/**`. `mistral-common` is used only as a pure string/JSON oracle on a toy tokenizer (no weights).

## 1. File map

New

| File | What |
|---|---|
| `src/server/pyjson.{hpp,cpp}` | Python `json.dumps` canonicalizer (design §5.4.1): the `[AVAILABLE_TOOLS]` payload (`py_tools_json`) and tool-call arguments (`py_arguments`, string or JSON value) exactly as mistral-common 2.0.0rc1 renders them. |
| `src/server/api_anthropic.{hpp,cpp}` | `/v1/messages` + `count_tokens` request mapping (`parse_messages_request`), error shape / type mapping, `prompt is too long` wording, stop reasons, usage, the non-streaming response (`messages_response_json`) and the SSE framer (`MessagesSse`). Pure mapping, no engine access. |
| `tests/tool_oracle.py` | The oracle: renders 12 OpenAI-shaped tool conversations with mistral-common 2.0.0rc1 on a toy v15 tekken (256 byte tokens + the special ranks of `orch_synth.hpp`) and prints `tests/tool_goldens.hpp`. |
| `tests/tool_goldens.hpp` | GENERATED: `{name, OpenAI request body, render}` × 12 + the 3-tool `json.dumps` list. |

Changed

| File | Change |
|---|---|
| `src/server/json.{hpp,cpp}` | `parse_python` (Python `json.loads`: `NaN` / `Infinity` / `-Infinity`, float overflow → ±inf, int literals > 4300 digits rejected like CPython); integers outside int64 keep their literal (`Value::big_int`, both parsers) so `dump_python` prints every digit; `dump_python` collapses duplicate keys like a dict (first position, last value). Strict `parse` behaviour unchanged otherwise. |
| `src/server/textstream.{hpp,cpp}` | The tool-call parser (the design's `toolparse` lives in `OutputStream`): `[TOOL_CALLS] name [ARGS] json` (repeated), ordered event sequence (`Delta.seq`: reasoning / content / tool start / args / end) and finished `blocks()`; `JsonEnd` (incremental end-of-value finder). `TurnRecord` gains `tools_json` + `tool_calls`; `match_last_turn` compares tools, calls (name + canonical args) and echoed reasoning (one or several thinking blocks, concatenated). |
| `src/server/session.{hpp,cpp}` | `Api::Messages`; `build_chat_prompt(..., tools_json)`; `JobSpec.tools_json / tools`; `JobResult.blocks / tool_calls / stop_sequence`; finish `tool_calls` (EOS after ≥ 1 call, not a stop-string cut); the turn record keeps tools + calls; `special_ids` looks up `[TOOL_CALLS]` / `[ARGS]`; tool parsing only when the request has tools. |
| `src/server/api_openai.{hpp,cpp}` | `tools` / `tool_choice` / assistant `tool_calls` / `tool` role (P1's `tools_not_supported` removed for these); `ToolCallOut`, `new_tool_id`, `openai_tool_calls`; `chat_completion_json(..., calls)`; `chat_delta_sse` (moved here from `serve.cpp`) with tool-call deltas. |
| `src/server/serve.cpp` | Routes `POST /v1/messages`, `POST /v1/messages/count_tokens`; Anthropic error shape on `/v1/messages*` (+ `retry-after: 5`, `x-should-retry: true` on 429/529/5xx); queue full → 529 there (429 stays on OpenAI); `stream_messages`; tools wired into `handle_chat`. |
| `src/server/core.cpp` | `api_name()` in logs / status / events (`anthropic.messages`); the `request` log event gains `tool_calls`. |
| `src/server/config.cpp` | `--help` text (Anthropic API, count_tokens, tools / tool_choice, 529, thinking exposure). |
| `tests/test_serve.cpp` | +9 unit suites (§5); P1 rows that asserted `tools_not_supported` for `tools` / `tool_calls` + `tool` now expect success (an orphan tool message → `invalid_tool_message`); optional test-name filter `test_serve <dir> [name ...]`. |
| `tests/test_serve.py` | +`t_messages`, `t_tools`; Anthropic checks added to `t_errors` (tools now 200), `t_auth`, `t_lifecycle` (529, unloaded 503), `t_lazy_and_cli` (count_tokens while unloaded, `--help`). |
| `tests/diag.mk`, `tests/serve.mk` | `SERVE_CORE` += `pyjson.cpp`, `api_anthropic.cpp`; the goldens header as a test dependency. Root `Makefile` untouched. |

## 2. How to use

```bash
nemo serve --weights-dir weights --port 6366
# Anthropic
curl -sN localhost:6366/v1/messages?beta=true -H 'x-api-key: x' -H 'anthropic-version: 2023-06-01' -d '{
  "model":"nemochonk-nano","max_tokens":1024,"stream":true,"thinking":{"type":"adaptive"},
  "tools":[{"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],
  "messages":[{"role":"user","content":"What is in a.txt?"}]}'
curl -s localhost:6366/v1/messages/count_tokens -d '{"messages":[{"role":"user","content":"hi"}]}'   # {"input_tokens":N}
# OpenAI
curl -s localhost:6366/v1/chat/completions -d '{"messages":[{"role":"user","content":"read a.txt"}],
  "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}'
```

Claude Code: the `nemo-claude` shell function of design §7 (`ANTHROPIC_BASE_URL=http://127.0.0.1:6366`,
`CLAUDE_CODE_ATTRIBUTION_HEADER=0`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS` = `model.ctx`).

## 3. Conformance

### §5.2 `/v1/messages`

| Item | Status |
|---|---|
| `?beta=true`, `anthropic-version`, `anthropic-beta` | accepted and ignored (route matches on the path) — `t_messages` |
| `max_tokens` required, clamped | 400 `max_tokens: Field required` (Anthropic wording); clamped to `ctx − P − 9` |
| `system` string / text blocks | one system message, blocks joined `"\n\n"`; empty → none; `cache_control` on blocks ignored |
| `messages[]` user / assistant / `system` in place | mid-conversation system entries kept where they are (template supports them) |
| `text`, `thinking` (→ think chunk), `redacted_thinking` (dropped) | yes |
| `tool_use` → ToolCall | `input` → `py_arguments` (json.dumps form); missing `input` → `{}` |
| `tool_result` → tool message | string or text blocks (template joins parts with `""` like mistral-common); `is_error: true` prefixes `Error: ` (also with no content); results are placed before the message's own text; must follow an assistant `tool_use` message (or another result), else 400 `invalid_tool_message` (mistral-common's order rule) |
| `image` / `document` (also inside `tool_result`, `search_result`, `container_upload`) | 400 `unsupported_content` (invalid_request_error) |
| Server-tool history blocks (`server_tool_use`, `*_tool_result`, `mcp_tool_use`) | dropped |
| Trailing assistant message | prefix (continue; mistral-common strips its trailing whitespace) |
| `temperature` (0–2), `top_p` (0,1], `stop_sequences` (≤ 64) | yes; `top_k` ignored (listed); `gen.sampling_policy = force` ignores and lists them |
| Effort mapping | `output_config.effort` (low → low, medium/high → high, xhigh/max → max) > `thinking.budget_tokens` (< 4096 low, < 32000 high, else max) > `enabled` without budget / `adaptive` → `reasoning.default` > absent / `disabled` → low; `reasoning.policy = force` ignores the client's level (listed) |
| Thinking returned | only for `thinking` enabled / adaptive, and never with `reasoning.expose = hidden`; reasoning tokens always count as output |
| `output_config.format` json_schema | → template `json_schema` (prompt-level, not enforced; as OpenAI `response_format`) |
| `tools` | `{name, description, input_schema}` → Mistral function tool (golden-equal to the OpenAI form); tools with another `type` (`web_search_*`, `bash_*`, `text_editor_*`, …) dropped, listed as `tools:<type>` in `x-nemo-ignored` |
| `tool_choice` | `auto` honoured, `none` drops the tools, `any` / `tool` → 400 `tool_choice_not_supported`; without tools ignored (listed); `disable_parallel_tool_use` ignored (listed) |
| Ignored + listed | `top_k`, `metadata`, `cache_control`, `context_management`, `service_tier`, `container`, `mcp_servers`, `inference_geo` |
| Non-streaming shape | exactly `{id: msg_<24>, type, role, model (as requested), content, stop_reason, stop_sequence, usage}` (no `x_nemo`); content = thinking (signature `nemo:1:<id>`) / text / tool_use (`toolu_<24>`, `input` object) in output order; whitespace-only text blocks dropped; hidden reasoning does not split a text block |
| `stop_reason` | EOS → `end_turn`; length → `max_tokens`; stop string → `stop_sequence` + the string; EOS after tool calls → `tool_use` |
| `usage` | `input_tokens = P − R`, `cache_read_input_tokens = R`, `cache_creation_input_tokens = 0`, `output_tokens = C` |
| Streaming | `message_start` (usage: `input_tokens = P`, cache 0 — the split is known after prefill), `ping`, then per block `content_block_start` / `_delta` (`thinking_delta` + `signature_delta`, `text_delta`, `input_json_delta`) / `_stop`, `message_delta` (stop_reason, stop_sequence, full usage incl. the split), `message_stop`; pings every keep-alive interval while queued / loading / prefilling; mid-stream errors as `event: error` then close |
| Tool arguments | streamed raw as `input_json_delta`; non-streaming needs an object: not a JSON object → 500 `api_error` (`invalid_tool_arguments`) so the client retries |
| Errors | `{"type":"error","error":{"type","message"},"request_id"}` (= `x-request-id`); 400 invalid_request_error, 401 authentication_error, 403 permission_error, 404 not_found_error, 413 request_too_large, 429 rate_limit_error, 529 overloaded_error, other 5xx api_error (503 model not loaded → api_error) |
| Retry headers | 429 / 529 / 5xx: `retry-after: 5` (≤ 60) + `x-should-retry: true` |
| Queue full | 529 `overloaded_error` on `/v1/messages` (OpenAI keeps 429) |
| Context overflow | 400 `prompt is too long: N tokens > M maximum`, M = ctx − 10 (largest prompt that fits with the 9 reserved); N = what `count_tokens` returns |
| Auth | `x-api-key` or `Authorization: Bearer` (P1 `api_key_ok`) — 401 in the Anthropic shape |
| `count_tokens` | `{"input_tokens": N}` = template + tokenizer (the plain, non-spliced encoding, incl. tools and effort settings); no `max_tokens` needed; never queued, works while unloaded and never triggers a load |
| Claude Code minimum (§5.2 list) | `?beta=true`, streaming, tools + `tool_use`/`tool_result` round trips, system blocks, adaptive thinking + `output_config.effort`, silent tolerance of `cache_control` / `context_management` / `metadata` / beta headers, `stream:false` fallback, bearer or x-api-key, `HEAD /api/hello`, count_tokens — all served; a Claude-Code-shaped request is in `t_messages` |

### §5.1 tool rows (OpenAI)

| Item | Status |
|---|---|
| `tools: [{type: function, function: {name, description, parameters, strict}}]` | → Mistral tool list; `strict` not enforced (listed as ignored); other `type` → 400 `unsupported_tool_type` |
| `tool_choice` | `auto`; `none` drops the tools; `required`, a named function, `allowed_tools` → **400 `tool_choice_not_supported`** (param `tool_choice`; chosen code, documented in the header); without tools ignored (listed, P1-compatible) |
| History `tool_calls` | `{id, type?, function: {name, arguments}}`; `arguments` as a string (json.loads → json.dumps, unparseable text kept as a JSON string like mistral-common), an object, or null (`{}`) |
| `tool` role | needs `tool_call_id`; text content (string / text parts); must follow an assistant message with `tool_calls` or another tool message, else 400 `invalid_tool_message` |
| Legacy `functions` / `function_call` / role `function` | 400 `tools_not_supported` |
| Output | non-streaming `message.tool_calls` (`call_<9 alnum>`, `type: function`, raw arguments string), `content: null` when the turn had no text, `finish_reason: "tool_calls"`; streaming: the first chunk of call *i* carries `{index, id, type, function: {name, arguments: ""}}`, later chunks `{index, function: {arguments: fragment}}`; final chunk `finish_reason: "tool_calls"` |
| `parallel_tool_calls` | accepted and ignored (several calls in one turn are parsed anyway) |

### §5.4 engine mapping

| Item | Status |
|---|---|
| 5.4.1 `tools_json` + arguments in Python `json.dumps` form, layout from the oracle | `pyjson` + 12 golden renders from mistral-common 2.0.0rc1, byte-identical through both request mappers |
| 5.4.5 `[TOOL_CALLS] name [ARGS] json` (repeated) | `OutputStream`: `[TOOL_CALLS]` closes the reasoning / content run; the name is held until `[ARGS]`; argument bytes stream as fragments; a call ends at the next `[TOOL_CALLS]` / `[THINK]` / EOS or where a balanced object / array / string closes (whitespace after it dropped, other text is content again: text between calls is kept); no argument text → `{}`; stop strings never apply inside arguments; ids are server-made and unique per response (`call_<9>` / `toolu_<24>`) |
| 5.4.7 usage | tool-call tokens count as completion tokens |
| §10.2 tools on both APIs | yes |
| §10.3 splice with tools | the turn record carries the tool list and the turn's calls (name + canonical arguments); the next request matches when the history is identical, the tool list is the same, the assistant message carries the same calls (ids are not encoded, so the client's ids do not matter; arguments compared in canonical form) and the same text, and echoed thinking (Anthropic) is the server's own. Then the prompt = previous prompt + the server's sampled ids (its own `[TOOL_CALLS]…[ARGS]…` bytes, whatever JSON spacing the model used) + `</s>` + the template's rendering of the tool results / new messages → reuse path A |

## 4. Oracle + goldens

- **Oracle:** `mistral-common 2.0.0rc1` (pinned; 1.8.5 has no `InstructTokenizerV15`), in a scratch venv
  (`python3 -m venv /tmp/mc && /tmp/mc/bin/pip install mistral-common==2.0.0rc1`). Requests are OpenAI-shaped and
  converted with `ChatCompletionRequest.from_openai(...)` (vLLM's Mistral path), encoded with
  `encode_chat_completion`, decoded with special tokens kept.
- **Regenerate:** `/tmp/mc/bin/python -I tests/tool_oracle.py > tests/tool_goldens.hpp`.
- **Goldens (12 renders + 1 list):** `tools_simple`, `tools_two` (client key order inside `parameters`, model
  order for `function` keys, `strict` dropped, non-ASCII + `\n` in a description, `1.0` / `1e+16` floats),
  `tools_system`, `tool_call`, `tool_result_text_parts` (parts joined `""`), `multi_turn`, `parallel_calls`
  (results re-sorted to call order; `2.50` → `2.5`, `\u00e9` → raw), `args_not_json` (`"not json"` → `"\"not json\""`,
  `""` → `{}`), `think_then_call` (effort low), `tools_two_users` (tools stay in the FIRST user message, V13+),
  `args_edge` (duplicate keys, `1E2` → `100.0`, `-0.0`, `-0` → `0`, `1e-7` → `1e-07`, a 24-digit int kept exact,
  `NaN`, `-Infinity`, `1.5e+300`, `\t` / `\u0001` / raw U+2028 escapes; a JSON tool result NOT re-serialized;
  mid-conversation system), `think_text_calls_prefix` (thinking + text + two calls + results + prefix turn,
  trailing space stripped), and `tools_json_three` (the `[AVAILABLE_TOOLS]` list alone).
- **Checked:** each golden request → `parse_chat_request` → template render == golden; the same through
  `build_chat_prompt`; 10 of them re-expressed as Anthropic requests (`tool_use` / `tool_result` / thinking blocks,
  effort via budget / adaptive / `output_config`) → `parse_messages_request` (normal and count mode) → render == the
  same golden. `tools_json_three` == `py_tools_json` == both mappers' `tools_json`.
- mistral-common's validator is not ported wholesale: only the tool-order rule (a tool result must follow a tool
  call) is enforced; e.g. "system after tool" (MC rejects) renders.

## 5. Test evidence

All on synthetic models, run on the `p2` tree after the last change (logs: `build/p2logs/`).

| Suite | Result |
|---|---|
| `bash tests/run_serve.sh all` — opt | unit `test_serve`: **20 suites, 1007 checks, 0 failed** (P1 baseline: 11 / 490); integration `test_serve.py`: **17 tests, 249 checks, 0 failed** (P1 baseline: 15 / 178) |
| `bash tests/run_serve.sh all` — san (ASan + UBSan, `nemo_san`) | the same: 20 / 1007 / 0 and 17 / 249 / 0 |
| `bash tests/run_metal.sh all` | 25/25 tests, 261 checks, 0 failed |
| `bash tests/run_orchestrator.sh` | 21/21 tests, 324 checks, 0 failed |
| `bash tests/run_diag.sh all` | 13/13 tests, 647 checks + 8/8 tests, 282 checks, 0 failed |
| `make test-router` | 29/29 tests, 553 checks, 0 failed |
| `make -f tests/kvsam.mk test-kvsam` | 19/19 tests, 18628 checks, 0 failed |
| `make -f tests/diag.mk nemo` / `nemo-san` | build clean (`-Werror`) |

P1 behaviour is unchanged: the only P1 assertions edited are the ones that expected `tools_not_supported` (tools /
tool_calls + tool now succeed; an orphan tool message is `invalid_tool_message`; legacy `functions` keeps
`tools_not_supported`). The temp-0 serve-vs-`nemo chat` parity hashes are identical to the pre-P2 baseline
(`a4ed8c276a70595e`, `52b4edbacf4405d9`).

New unit suites (`tests/test_serve.cpp`):

| Suite | Covers |
|---|---|
| `pyjson` | big ints (both parsers), Python float repr (`1E2`, `-0.0`, `-0`, `1e-7`, `2.50`, `1e16`), NaN / ±Infinity / overflow, the 4300-digit limit, duplicate keys, escapes; `py_arguments` rules (empty, non-JSON, trailing garbage, objects, null); `py_tools_json` == oracle list, also through both mappers (incl. a dropped server tool + `cache_control`) |
| `tool_goldens` | 12 oracle renders: OpenAI request → mapper → template == mistral-common (and via `build_chat_prompt`); 10 Anthropic re-expressions (normal + count mode) == the same renders |
| `anthropic` | mapping (system blocks, thinking / redacted, mid-conversation system, prefix, sampling, ignored list), the 15-row effort table, `reasoning.policy` / `sampling_policy` force, tools / tool_use / tool_result / is_error / server-tool blocks, tool_choice auto / none / without tools, 24 error rows (max_tokens wording, unsupported_content, invalid_tool_message, tool_choice_not_supported, …), error type table + shapes, `prompt is too long`, stop reasons, signature |
| `anthropic_response` | §5.2 non-streaming golden, usage, block order, whitespace-only drop, hidden-reasoning merge, ids, stop_sequence / max_tokens / empty, invalid arguments → 500 `api_error` (5 shapes) |
| `tool_stream` | the `[TOOL_CALLS]` state machine on scripted token sequences: one / two calls, no `[ARGS]`, empty args, back-to-back calls, braces inside strings, text after a call, scalars, malformed / truncated JSON, thinking before / around calls, UTF-8 split in name and args, stop strings vs arguments, tools off (P1), `JsonEnd` |
| `messages_sse` | event sequences (exact frames for message_start / first deltas / message_delta / ping / error), thinking + signature, thinking hidden, text + tool, whitespace before a call, two calls (distinct ids), text between calls, malformed args passthrough, stop_sequence, empty output |
| `openai_tools` | request mapping (string / object / null arguments, tool messages, text parts), tool_choice / tool type / legacy / orphan / missing-id errors, id uniqueness, `chat_completion_json` with calls (golden), streamed tool-call deltas (first frame golden, fragments reassembled, ids) |
| `splice_tools` | turn record with tool-call ids → the next request (OpenAI echo; Anthropic echo with thinking, also split into two blocks) is a strict extension of prompt + sampled ids (path A) although the model's JSON spacing differs from the client's echo; 3-turn chaining; negatives (other args / name / text / tool list / call count, edited thinking) → plain encoding |
| `session_tools` | engine level (synthetic CPU model): OpenAI and Anthropic two-turn conversations with tools through `Session`, each reply echoed the way a client does (built with the real response builders) → turn 2 on reuse path **a** (OpenAI: `cached = prompt + gen − 1`); requests without tools never parse calls |

New integration checks (`tests/test_serve.py`, real `nemo serve` on the synthetic model): `t_messages` (§5.2 key set,
usage keys, count_tokens == the request's prompt, stream event order / nesting / data.type, streamed == non-streamed
text and usage, thinking blocks + `nemo:1:<id>` signatures, a Claude-Code-shaped request with system blocks /
cache_control / server tool / metadata / adaptive thinking / effort / context_management, count_tokens counts tools
and equals the OpenAI prompt length, Anthropic error shapes with `request_id == x-request-id` for missing max_tokens /
image / document / bad JSON / 405 / 404, overflow wording with N == count_tokens, stop_sequences); `t_tools`
(`[AVAILABLE_TOOLS]` in the prompt ids, tool_choice none / required / named / any / tool, unsupported tool type,
orphan tool message, Anthropic tools, **3-turn tool conversations on both APIs stay on path a** — prompt ids =
previous prompt + sampled ids, `request` log event `path: a`, `cache_read_input_tokens`); `t_auth` (x-api-key and
Bearer on `/v1/messages`, 401 Anthropic shape); `t_lifecycle` (queue full → **529** `overloaded_error` with
`retry-after` + `x-should-retry`, count_tokens answered while busy, unloaded → 503 Anthropic shape); `t_lazy_and_cli`
(count_tokens while unloaded, state stays unloaded; `--help`).

The synthetic model samples random ids, so it rarely emits `[TOOL_CALLS]` by itself (the engine-level turn-1 output
had none): generated tool calls are covered by the scripted-token unit suites, and splicing of the server's own
tool-call ids by `splice_tools`; the end-to-end runs carry tool calls in the history.

## 6. Decisions (where the design left a choice)

- `tool_choice` `required` / named (OpenAI) and `any` / `tool` (Anthropic) → 400 **`tool_choice_not_supported`**
  (param `tool_choice`): without constrained decoding the server cannot guarantee a call; failing loudly is better
  than silently answering in text.
- Tool-call parsing runs only for requests that carry tools (after `tool_choice: none`); otherwise `[TOOL_CALLS]` /
  `[ARGS]` stay hidden control tokens exactly as in P1 (P1 output is unchanged: the parity hashes are identical).
- Argument end detection (`JsonEnd`): a balanced value ends the call; text after it is content again (leading
  whitespace dropped). A bare scalar runs to the next special / EOS. Empty arguments → `{}`.
- Anthropic `message_start.usage.input_tokens` = the full prompt with cache 0 (the reuse split is only known after
  the prefill); `message_delta.usage` carries the real split (`input_tokens`, `cache_read_input_tokens`, `output_tokens`).
- No `x_nemo` field in Anthropic responses (exact §5.2 shape; the timings are in `/admin/logs` `request` events).
- Whitespace-only text blocks are not emitted (non-streaming dropped, streaming held until real text and dropped
  before a thinking / tool block); the splice compares text with surrounding whitespace trimmed so this costs no
  cache hit.
- Echoed thinking that equals the server's own reasoning (one or several blocks, concatenated) still splices;
  edited or foreign thinking is honoured (plain encoding, path B).
- `count_tokens` counts the plain (client-view) encoding, i.e. what the prompt would be without the splice.
- `reasoning.expose = inline` has no Anthropic meaning: thinking blocks are returned for thinking enabled / adaptive
  unless `expose = hidden`.
- 503 (model not loaded / shutting down) on `/v1/messages` → type `api_error` with retry headers (Claude Code retries
  5xx).

## 7. Gaps / risks

- **No constrained decoding:** tool-call JSON validity depends on the model; non-streaming Anthropic answers 500 for
  invalid arguments (the client retries), streaming passes them through, OpenAI returns the raw string.
- **Tool-use quality is untested:** the synthetic model emits random tokens; whether NemoChonk calls tools well (and
  whether the JSON-end heuristic suits its output) is only knowable on real weights. The parser is exercised with
  scripted token sequences (unit) and end to end with tool *history* (integration).
- **Claude Code / OpenCode smoke tests are parent/user-run** (real weights; design §9 P2 acceptance). Things to watch:
  that `prompt is too long: N tokens > M maximum` triggers its compaction, the count_tokens / ctx settings, and the
  attribution header (server-side strip not implemented; use `CLAUDE_CODE_ATTRIBUTION_HEADER=0`).
- **Image content parts are still 400** on both APIs (`unsupported_content`), including images inside `tool_result`.
- `tools.enabled` (config) is not implemented; tools are always available.
- mistral-common's validator is only partly ported (see §4); unusual role orders render instead of 400.
- An assistant tool call echoed with arguments the client re-serialized in a different key order does not splice
  (canonical text differs) → path B, not an error.
- Stop strings do not apply inside tool arguments (by design); a stop string can cut text after a tool call.
- OpenAI streaming within one delta emits content frames before that delta's tool frames (separate channels for
  clients; ordering across deltas is exact).

## 8. Parent wiring (root `Makefile`, at merge)

Unchanged from P1 (`REPORT-serve.md` §8): `nemo nemo-san test-diag: ; $(MAKE) -f tests/diag.mk $@` and
`test-serve: ; tests/run_serve.sh`. The two new sources are already in `tests/diag.mk` `SERVE_CORE` (the only list
that builds `src/main.cpp` with the server), and `tests/serve.mk` picks them up through it, so no other source list
needs them. The new unit / integration suites run inside `tests/run_serve.sh`. The oracle (`tests/tool_oracle.py`)
is a developer tool that needs a mistral-common venv; it is not part of `make test` — the goldens are checked in.
