# nemo-engine

From-scratch Metal inference engine for **Mistral 5 Nano / NemoChonk-Nano-95B-A7B**
(95.2B total / 6.7B active MoE, MXFP4, 1M context), in the spirit of MacSeek's
one-model Metal engine: dense weights + KV + hot-expert arena resident in unified
memory, cold routed experts streamed from NVMe with prefetch.

Target hardware: Apple M5 Max, 64 GB unified memory, internal NVMe (~13-15 GB/s).

## What's here

- **The engine** (`src/core/`, `kernels/`): Metal and CPU backends, MXFP4 expert streaming with a 24 GiB hot-expert
  arena, DSA + GDP attention, MTP / lookup speculative decode, the n4-v6 tokenizer and chat template, and the vision
  encoder.
- **The `nemo` CLI** (`make -f tests/diag.mk nemo` → `build/nemo`):

  | Command | What it does |
  |---|---|
  | `nemo chat` | REPL: each stdin line is a user turn; `--image PATH` attaches one image |
  | `nemo bench` | synthetic or file prompt, then N generated tokens; prints throughput |
  | `nemo vision` | the image encoder alone: writes `[IMG]` embeddings as raw f32 plus a JSON summary line |
  | `nemo serve` | local HTTP server: OpenAI-compatible API + admin API on one port |
  | `nemo help`, `nemo serve --help` | every flag |

  Every command ends stdout with one JSON summary line. Exit codes: 0 ok, 1 error, 2 usage, 130 interrupted,
  128+N crash; `serve` adds 3 = port in use.
- **Converter** (`converter/convert.py`): source safetensors shards → the native weight layout below.
- **Tests**: the `tests/run_*.sh` suites (serve, diag, metal, orchestrator) build their own synthetic mini-models
  and do not need the real weights.

## Run the server

```sh
make -f tests/diag.mk nemo
NEMO_ADMIN_TOKEN=$(uuidgen) build/nemo serve --weights-dir ~/nemo-engine/weights
curl -s http://127.0.0.1:6366/v1/chat/completions -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}]}'
```

Defaults: Metal, 1M-token context, `127.0.0.1:6366`, API key off (`NEMO_API_KEY` turns it on). OpenAI base URL
`http://127.0.0.1:6366/v1`, model id `nemochonk-nano`.

- [docs/client-wiring.md](docs/client-wiring.md): starting the server, config snippets for Hermes Agent, OpenCode,
  pi, omp and Claude Code, `curl` examples, timeouts, troubleshooting.
- [docs/serve-api.md](docs/serve-api.md): endpoint, field, error and config reference.

Served since P1: `/v1/models`, `/v1/chat/completions` (text, streaming, reasoning), `/v1/completions`, `/health`,
`/admin/*`. P2 adds tool calling on both APIs and the Anthropic `/v1/messages` API; P4 adds auto-idle unload,
load-on-request, the single-instance `server.lock`, the dev real-run lock and 2 KV slots ([REPORT-p4.md](REPORT-p4.md)). [docs/client-wiring.md](docs/client-wiring.md#what-works-today) says what a build without them does.

## Vision

```sh
build/nemo chat --weights-dir weights --backend metal --image photo.png
build/nemo vision --weights-dir weights --backend metal --image photo.png --out /tmp/emb.f32 --json
```

`chat --image` attaches the image to the first user message. `nemo vision` runs only the image tower and writes
raw little-endian f32 `[tokens, dim]` to `--out`; its last stdout line gives `width_tokens`, `height_tokens`,
`tokens` and `dim`. Limits: one image per session (`/reset` drops it), `--spec off` only, and `nemo serve` is
text-only (image content parts get 400). See [REPORT-vision.md](REPORT-vision.md).

## GUI

`NemoEngine.app` is a menu-bar app that starts, stops and supervises `nemo serve`, edits its settings and shows
per-client wiring snippets (P3). P4 adds the idle-unload countdown, unloading under memory pressure, 1 or 2
conversation slots and adoption of an orphaned server. macOS 15, Swift 6 toolchain (Xcode or the command line tools).

```sh
scripts/build_gui.sh            # builds build/nemo + the SwiftPM app in gui/, assembles and ad-hoc signs build/NemoEngine.app
open build/NemoEngine.app       # menu-bar glyph, no Dock icon; "Open Window" opens the main window
scripts/build_gui.sh --check    # the build, then `swift test` and the headless smoke (synthetic models only)
```

With the default settings the app starts the server and loads the model from `model.weights_dir` at launch
(Model ▸ Idle ▸ **On start** = lazy waits for the first request, or for **Load**).

- **Settings** live in `~/Library/Application Support/NemoEngine/config.json`, the same file the app passes to
  `nemo serve --config`. The API key lives in the Keychain, never in that file.
- **server.lock.** A P4 server writes `~/Library/Application Support/NemoEngine/server.lock` (pid, port, admin
  token; mode 0600) and holds it while it runs. If the app dies and leaves its server running, the next launch (or
  **Server ▸ Scan for Orphaned Server**) shows *"A NemoEngine server is already running (pid N, port P)"* with
  **Adopt** (the app then manages it as its own, and Quit stops it) and **Stop it**. A lock whose process is gone
  is removed. The app does not start a second server while one is running.
- **Updates**: see below (P5).

### Updates

The app can check GitHub for a newer version and update itself **from the source checkout it was built from**
(v1 has no prebuilt releases; the release-bundle install path is designed in §11 but not implemented).

- **How it is found.** `scripts/build_gui.sh` writes the version (`VERSION`), the commit (`git rev-parse --short
  HEAD`, plus `-dirty` if the tree had changes) and the checkout's absolute path (`NemoSourceRoot`) into the app's
  `Info.plist`. The Dashboard's **Updates** rows and the menu show them; a *dev build* badge marks builds that
  follow `main`, were built from a modified tree, or carry no release version.
- **Check.** **NemoEngine ▸ Check for Updates…** (⌘U, when the window is open), the menu-bar popover, or the
  Dashboard button. Channel `main` (the v1 default) asks `api.github.com` for the newest commit on `main` and
  compares it with the embedded commit (plus GitHub's compare API for "N commits behind" and the commit titles).
  Channel `releases` asks for the latest release and compares versions; until releases exist it says so.
  Automatic checks (**Settings ▸ Updates**: off / on launch (default) / daily) run in the background after
  startup, are one cheap GET, send no telemetry, and fail silently: offline, DNS or HTTP errors show nothing.
  A new update shows a badge and one system notification. **Skip this version** hides the badge until a newer
  commit appears; **Clear** (Settings) or **Clear skip** (sheet) undoes it.
- **Update & Restart** (in the sheet, after a confirmation): checks the checkout is clean, on `main`, with
  `origin` = `https://github.com/zyfvhcfh87-rgb/nemo-engine` (https or ssh) and only behind `origin/main`;
  stops the server gracefully (the warm-start snapshot is saved); `git pull --ff-only origin main`;
  runs `scripts/build_gui.sh` with the log streamed into the sheet (**Cancel** stops the build); then opens
  the rebuilt `build/NemoEngine.app` and quits. The new instance loads the model again if it was loaded, starts the
  server unloaded if it was idle-unloaded, and leaves it stopped if it was stopped. If the build fails, the old
  app keeps running, shows the error and the tail of the log, and restarts the server as it was; the checkout
  is then pulled but not built, and **Rebuild & Restart** finishes the job once the error is fixed.
- **Security.** Only `https://api.github.com`, `https://github.com/zyfvhcfh87-rgb/nemo-engine` and
  `https://objects.githubusercontent.com` are contacted; a redirect anywhere else is refused. No script from the
  network is ever run: the build script is the one in your checkout after a fast-forward of the canonical
  repository's `main`. Timeouts are 10 s at most; a failed check never blocks startup.
- **Troubleshooting.**
  - *"uncommitted changes in … ; commit or stash first"* — `git status` in the checkout; commit, stash or
    discard, then **Check Again**. Build output (`build/`, `gui/.build/`) is ignored and does not count.
  - *"on branch 'x', not main"* — `git switch main`. *"diverged"* / *"ahead of origin/main"* — your local
    `main` has commits GitHub does not; updates never force, so reconcile by hand (e.g. move them to a branch).
  - *"origin is …, not the canonical repository"* — the app only updates from the canonical repository.
  - *"This build cannot update itself"* — the app was not built from a git checkout (or with
    `NEMO_NO_SOURCE_ROOT=1`); clone the repository and build it with `scripts/build_gui.sh`.
  - The relaunch opens `<checkout>/build/NemoEngine.app`; a copy elsewhere (e.g. `/Applications`) is not replaced.

Design: [docs/design-gui-app.md](docs/design-gui-app.md) §1, §6, §11. Reports: [REPORT-gui.md](REPORT-gui.md) (P3),
[REPORT-p4-gui.md](REPORT-p4-gui.md) (P4, GUI side), [REPORT-p5.md](REPORT-p5.md) (P5, updates).

## Design & reports

| Document | What |
|---|---|
| [docs/design-gui-app.md](docs/design-gui-app.md) | GUI app + local API server design: process model, settings, HTTP API, client wiring, milestones P0–P5 |
| [docs/client-wiring.md](docs/client-wiring.md) | how to start the server and connect each client |
| [docs/serve-api.md](docs/serve-api.md) | HTTP API reference |
| [docs/design-notes.md](docs/design-notes.md) | memory budget, streaming policy, integration order |
| [REPORT-serve.md](REPORT-serve.md) | `nemo serve` P0 + P1: file map, conformance to the design, test evidence, gaps |
| [REPORT-p4.md](REPORT-p4.md) | `nemo serve` P4 (server side): auto-idle + load on request, `server.lock`, dev lock, `model.advanced.*`, 2 KV slots, HTTP fuzz, the parent's real-weight checklist |
| [REPORT-gui.md](REPORT-gui.md), [REPORT-p4-gui.md](REPORT-p4-gui.md) | `NemoEngine.app` P3 and P4 (GUI side): file map, contracts, test evidence, the parent's manual pass |
| [REPORT-p5.md](REPORT-p5.md) | `NemoEngine.app` P5: update check + source-checkout Update & Restart (issue #11): file map, §11 conformance, tests, the parent's manual checklist |
| [REPORT-vision.md](REPORT-vision.md) | vision encoder: pipeline, preprocessing fidelity, timings, gaps |
| [REPORT-diag.md](REPORT-diag.md), [REPORT-startup.md](REPORT-startup.md), [REPORT-warm-start.md](REPORT-warm-start.md) | CLI + JSONL log schema; load time; warm-start arena snapshot |
| [REPORT-densewide.md](REPORT-densewide.md) and the other `REPORT-*.md` | one report per engine branch: kernels (`REPORT.md` = MXFP4), attention (`-dsa`, `-gdp`), router / arena, MTP and speculative decode, prefill, tokenizer, orchestrator |
| `docs/decode-speed-round*.md` | decode-speed rounds [2](docs/decode-speed-round2-dense-int8.md), [3](docs/decode-speed-round3-spec-decode.md), [4](docs/decode-speed-round4-warmstart.md), [5](docs/decode-speed-round5-levers.md), [6](docs/decode-speed-round6-levers.md), [7](docs/decode-speed-round7-levers.md): what was merged and the measured gain each round |
| [docs/live-run-2026-12-18.md](docs/live-run-2026-12-18.md), [docs/swarm-results-2026-12-18.md](docs/swarm-results-2026-12-18.md) | first real-weight run; first optimization round |
| `docs/research/` | research notes behind individual levers |

## Model facts (from the released `params.json`)

| Property | Value |
|---|---|
| Layers | 72 = 40 DSA sparse-attention + 32 GDP linear-attention (hybrid pattern) |
| MoE | 28 routed-MoE layers + MTP head; 512 experts top-10 + 1 shared/layer |
| Expert shape | latent 768 → hidden 4096 (low-rank): w1 `[4096, 768]` fp4, w2 `[768, 4096]` fp4 |
| Weight format | MXFP4, block 32, ue8m0 scales (`PackMxfp4RoutedExperts`); dense BF16/F32 |
| Attention | DSA: top-k 2048, 4 indexer heads × 128, fp8 indexer + fp8 KV; main KV 1 head × 256 |
| GDP | 24 qk heads × 128, 24 v heads × 64, conv kernel 4, mamba2 gate, softplus decay |
| Speculation | native MTP head, depth 3 (self-speculative decode, no draft model) |
| Vocab | 262,144 (n4-v6 tokenizer) — port required |
| Activations | fp8_e4m3 dynamic; attention projections quantized |
| Weights on disk | 63.3 GB (4 safetensors shards) at `~/Downloads/NemoChonkNano/`; converted: 13.7 GB dense + 49.6 GB experts |

## Native weight layout (produced by `converter/convert.py`)

```
weights/
  dense.bin      all non-routed-expert tensors; top-level first, then layer-major
  experts.bin    routed + MTP experts; layer-major, expert-major, the 4 tensors of
                 one expert contiguous → one pread per cold expert
  manifest.json  key → {file, offset, nbytes, dtype, shape, role, layer, expert}
                 + expert_ranges[layer][expert] = {off, n} (contiguous expert span)
```

All offsets 64 B-aligned. Encoding is preserved byte-for-byte (fp4 stays packed);
the converter only re-lays-out and indexes. Rationale: dense.bin stays fully
resident (mmap), experts.bin is the streaming surface (arena + prefetch read
whole-expert spans).

## Converting weights

```bash
# census of the source shards
python3 converter/convert.py --src ~/Downloads/NemoChonkNano/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL --out weights --inspect

# full conversion (~57 GB read + write)
python3 converter/convert.py --src <shard dir> --out weights

# spot-check sampled tensors byte-identical against source
python3 converter/convert.py --src <shard dir> --out weights --verify 8
```

## Kernel worklist (critical path first)

1. MXFP4 dequant matvec (block 32, ue8m0) — resident bf16/fp8 expand + streamed raw fp4
2. Router top-10 sigmoid + expert prefetch (predict next layer's experts, MacSeek-style)
3. DSA: fp8 indexer scores → top-2048 selection → sparse MQA attention over fp8/int4 KV
4. GDP linear attention: delta-rule state + conv-k4 + softplus decay (O(1) state/layer)
5. MTP self-speculation loop (3-token draft from the native head)
6. n4-v6 tokenizer (262k vocab)
7. Vision encoder (30 layers) — last, text path first

## References

- Model card: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- Reference impl (CUDA): https://github.com/mistral/Mistral5-NemoChonk-Preview
- llama.cpp support (golden-reference oracle once merged): ggml-org/llama.cpp#35027, PRs #35028, #35025
- Engine precedent: https://github.com/arnavprabhu/MacSeek (DeepSeek-V4.1-Flash on 64 GB)