# nemo-engine

**A from-scratch Metal inference engine that runs a 95-billion-parameter model on a 64 GB Mac.**

![macOS 15+](https://img.shields.io/badge/macOS-15%2B-black?logo=apple)
![Apple silicon](https://img.shields.io/badge/Apple%20silicon-Metal-blue)
![C++17 · Swift 6](https://img.shields.io/badge/C%2B%2B17%20%C2%B7%20Swift%206-555)
![version 0.1.0](https://img.shields.io/badge/version-0.1.0-informational)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

nemo-engine runs one model, **Mistral 5 Nano / NemoChonk-Nano-95B-A7B** (95.2B total / 6.7B active
mixture-of-experts, MXFP4 weights, 1M-token context), and is built around that model's shape. The 63 GB of
weights do not fit in memory next to a working desktop, so the engine keeps the dense weights resident and streams
the routed experts from NVMe as the router asks for them. It is in the spirit of
[MacSeek](https://github.com/arnavprabhu/MacSeek)'s one-model Metal engine.

- **About 76 tokens/s decode**, and still about 70 tokens/s with 32K tokens of context, in about 31 GB of memory.
- **OpenAI- and Anthropic-compatible local server** with streaming, reasoning and tool calling, so existing
  agents and chat clients connect without changes.
- **A menu-bar app** that starts, stops and supervises the server, unloads the model when idle and updates itself
  from the checkout.
- **No dependencies** beyond the macOS toolchain: C++17, Objective-C++ and Metal for the engine, SwiftPM for the
  app, standard-library Python for the converter.

<p align="center">
  <img src="docs/images/nemoengine-dashboard.png" width="760"
       alt="NemoEngine.app dashboard: the server generating, its OpenAI and Anthropic endpoints, and the memory split between dense weights, expert arena and KV cache">
</p>

## Performance

Measured on an Apple M5 Max with 64 GB, Metal backend, plain decode (no speculation), engine warmed.

| Context | Decode | Prefill |
|---|---|---|
| 64 tokens | **75.9 tok/s** (13.2 ms/step) | |
| 4K | 70.2 tok/s | 351 tok/s |
| 32K | 69.7 tok/s | 355 tok/s |
| 128K | 62.3 tok/s | 327 tok/s |

- **Memory:** 31.2–31.6 GB footprint across those runs, including 0.69 GB of KV and indexer cache at 128K.
- **Reload:** 4–5 s to load the model again from a warm start; under 200 MB while unloaded.
- **Long context:** benchmarked to 128K tokens. A 1M-token window allocates and runs, but has not been benchmarked.
- **History:** the first real-weight run decoded at 23.7 tok/s. The seven optimization rounds since are written up
  in [`docs/decode-speed-round*.md`](docs).

Sources: [round 7](docs/decode-speed-round7-levers.md) (short context),
[REPORT-mqa](docs/reports/REPORT-mqa.md) (long context), [REPORT-p4](docs/reports/REPORT-p4.md) (reload).

## How it works

```mermaid
flowchart LR
    R{{"<b>Router</b><br/>picks 10 of 512 experts<br/>per MoE layer"}}
    subgraph SSD["Internal NVMe"]
        E["<b>experts.bin</b><br/>49.6 GB of routed experts<br/>one 3.3 MB span each"]
    end
    subgraph RAM["Unified memory"]
        direction TB
        A["<b>Hot-expert arena</b><br/>up to 24 GiB, LRU"]
        D["<b>Dense weights</b><br/>13.7 GB, always resident"]
        K["<b>KV + indexer cache</b><br/>fp8, 0.7 GB at 128K"]
    end
    R -- "hit" --> A
    R -- "miss: one read" --> E
    R -. "prefetch for the next layer" .-> E
    E -- "load, evict the coldest" --> A
```

Each token touches 10 of 512 experts in each of 28 MoE layers. Reading them all from disk would cap decode near
15 tok/s, so the arena hit rate decides the speed:

- **Resident dense path.** Attention, routers, shared experts and embeddings stay mapped (13.7 GB); most
  projections are quantized to int8 at load.
- **Expert arena.** A 24 GiB LRU of hot experts. Each expert is one contiguous 3.3 MB span on disk, so a miss is a
  single read, and each layer's router predicts and prefetches the next layer's experts. A warm-start snapshot
  restores the hottest 50% of saved experts by default. Set `--arena-restore-pct` or
  `model.advanced.arena_restore_pct` to an integer from 0 to 100. Zero skips restore reads and 100 restores
  the full set up to available slots. The [Nano measurements](docs/reports/REPORT-partial-restore-sweep.md)
  cover launch time, prefill and decode.
- **Hybrid attention.** Sparse-attention (DSA) layers select the top 2048 keys through an fp8 indexer;
  linear-attention (GDP) layers carry constant-size state. Only 8 layers hold a KV cache, so a 1M-token window
  needs only a few GB of it.
- **MXFP4 kernels.** Expert weights stay packed as 4-bit floats and are dequantized inside the Metal matvec.
- **Optional speculative decode.** The model's own MTP head or prompt-lookup drafts (`--spec`), off by default.
  [Small-batch Metal settings and measurements](docs/reports/REPORT-spec-verify.md) cover faster repeated-text
  verification, possible changes in sampled output and the loss of disk prefix caching with `--spec auto`.

More in [docs/design-notes.md](docs/design-notes.md) (memory budget, streaming cost model).

## Quick start

You need macOS 15 on Apple silicon with Xcode or the command line tools, about 64 GB of free disk for the
converted weights, and the model's safetensors shards from the
[model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). The engine was developed and
measured on one machine (M5 Max, 64 GB).

**1. Build**

```sh
git clone https://github.com/zyfvhcfh87-rgb/nemo-engine
cd nemo-engine
make -f tests/diag.mk nemo          # builds build/nemo
```

**2. Convert the weights** (about 57 GB read and written, byte-for-byte re-layout)

```sh
python3 converter/convert.py --src <shard dir> --out weights
python3 converter/convert.py --src <shard dir> --out weights --verify 8   # spot check
```

**3. Serve**

```sh
NEMO_ADMIN_TOKEN=$(uuidgen) build/nemo serve --weights-dir weights
```

```sh
curl -s http://127.0.0.1:6366/v1/chat/completions \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}]}'
```

Defaults: Metal, 1M-token context, `127.0.0.1:6366`, API key off (`NEMO_API_KEY` turns it on). Point any
OpenAI client at `http://127.0.0.1:6366/v1` with model `nemochonk-nano`, or any Anthropic client at
`http://127.0.0.1:6366`.

**Or use the app:** `scripts/build_gui.sh && open build/NemoEngine.app` (see [GUI](#gui)).

## Server

`nemo serve` puts three APIs on one local port:

| API | Endpoints |
|---|---|
| OpenAI | `/v1/models`, `/v1/chat/completions` (streaming, reasoning, tools), `/v1/completions` |
| Anthropic | `/v1/messages` (thinking, tools), `/v1/messages/count_tokens` |
| Admin | `/health`, `/admin/*`: status, events, load / unload, config, shutdown |

It unloads the model after 15 idle minutes and loads it again on the next request, keeps one or two conversation
slots with prefix caching, and holds a single-instance lock so two servers never load the weights at once.

- [docs/client-wiring.md](docs/client-wiring.md): config snippets for Hermes Agent, OpenCode, pi, omp and
  Claude Code, `curl` examples, timeouts, troubleshooting.
- [docs/serve-api.md](docs/serve-api.md): endpoint, field, error and config reference.

## GUI

`NemoEngine.app` is a menu-bar app that runs `nemo serve` for you: start, stop, load and unload, an idle-unload
countdown, unloading under memory pressure, settings, and ready-made wiring snippets for each client.

```sh
scripts/build_gui.sh            # builds the engine and the SwiftPM app, assembles and ad-hoc signs build/NemoEngine.app
open build/NemoEngine.app       # menu-bar glyph, no Dock icon; "Open Window" opens the main window
scripts/build_gui.sh --check    # the build, then `swift test` and the headless smoke (synthetic models only)
```

- **Start-up.** With the default settings the app starts the server and loads the model from `model.weights_dir`
  at launch. Model ▸ Idle ▸ **On start** = lazy waits for the first request or for **Load**.
- **Settings** live in `~/Library/Application Support/NemoEngine/config.json`, the same file the app passes to
  `nemo serve --config`. The API key lives in the Keychain, never in that file.
- **Orphaned servers.** If the app dies and leaves its server running, the next launch finds it through
  `server.lock` and offers **Adopt** or **Stop it**. The app never starts a second server next to a running one.
- **Updates.** The app checks GitHub for newer commits and can pull, rebuild and relaunch itself from the checkout
  it was built from. There are no prebuilt releases yet. Details and troubleshooting:
  [docs/updates.md](docs/updates.md).

Design: [docs/design-gui-app.md](docs/design-gui-app.md).

## CLI

| Command | What it does |
|---|---|
| `nemo serve` | local HTTP server: OpenAI, Anthropic and admin APIs on one port |
| `nemo chat` | REPL: each stdin line is a user turn; `--image PATH` attaches one image |
| `nemo bench` | synthetic or file prompt, then N generated tokens; prints throughput |
| `nemo eval` | perplexity on a corpus, or multiple-choice accuracy from a JSONL file |
| `nemo vision` | the image encoder alone: writes `[IMG]` embeddings as raw f32 plus a JSON summary line |
| `nemo help`, `nemo serve --help` | every flag |

Every command ends stdout with one JSON summary line. Exit codes: 0 ok, 1 error, 2 usage, 130 interrupted,
128+N crash; `serve` adds 3 = port in use and 4 = another server holds the lock.

### Vision

```sh
build/nemo chat --weights-dir weights --backend metal --image photo.png
build/nemo vision --weights-dir weights --backend metal --image photo.png --out /tmp/emb.f32 --json
```

`chat --image` attaches the image to the first user message. `nemo vision` runs only the image tower and writes
raw little-endian f32 `[tokens, dim]` to `--out`. Limits: one image per session (`/reset` drops it), `--spec off`
only, and `nemo serve` is text-only (image content parts get 400). See
[REPORT-vision](docs/reports/REPORT-vision.md).

## Tests

The suites build their own synthetic mini-models and never need the real weights:

```sh
tests/run_serve.sh          # HTTP server and both APIs
tests/run_diag.sh           # CLI, logging, diagnostics
tests/run_metal.sh          # Metal kernels against the CPU reference
tests/run_orchestrator.sh   # decode loop
scripts/build_gui.sh --check
```

## Repository layout

| Path | Contents |
|---|---|
| `src/core/` | weights, router, expert arena, KV cache, sampler, CPU and Metal backends, vision |
| `src/server/`, `src/app/` | HTTP server, OpenAI / Anthropic / admin APIs, engine host, eval |
| `src/tokenizer/` | the n4-v6 tokenizer (262,144-entry vocabulary) and chat template |
| `kernels/` | Metal kernel sources: `mxfp4`, `dsa`, `gdp`, `vision`, `backend` |
| `gui/` | the SwiftPM package behind `NemoEngine.app` |
| `converter/` | safetensors shards → native weight layout |
| `tools/`, `tests/` | benchmark and diagnostic scripts; test suites |
| `docs/` | design documents, API reference, and [engineering reports](docs/reports) |

## Model and weight format

<details>
<summary><b>Model facts</b> (from the released <code>params.json</code>)</summary>

| Property | Value |
|---|---|
| Layers | 72 = 40 DSA sparse-attention + 32 GDP linear-attention (hybrid pattern) |
| MoE | 28 routed-MoE layers + MTP head; 512 experts top-10 + 1 shared/layer |
| Expert shape | latent 768 → hidden 4096 (low-rank): w1 `[4096, 768]` fp4, w2 `[768, 4096]` fp4 |
| Weight format | MXFP4, block 32, ue8m0 scales (`PackMxfp4RoutedExperts`); dense BF16/F32 |
| Attention | DSA: top-k 2048, 4 indexer heads × 128, fp8 indexer + fp8 KV; main KV 1 head × 256 |
| GDP | 24 qk heads × 128, 24 v heads × 64, conv kernel 4, mamba2 gate, softplus decay |
| Speculation | native MTP head, depth 3 (self-speculative decode, no draft model) |
| Vocab | 262,144 (n4-v6 tokenizer) |
| Activations | fp8_e4m3 dynamic; attention projections quantized |
| Weights on disk | 63.3 GB (4 safetensors shards); converted: 13.7 GB dense + 49.6 GB experts |

</details>

<details>
<summary><b>Native weight layout</b> (produced by <code>converter/convert.py</code>)</summary>

```
weights/
  dense.bin      all non-routed-expert tensors; top-level first, then layer-major
  experts.bin    routed + MTP experts; layer-major, expert-major, the 4 tensors of
                 one expert contiguous → one pread per cold expert
  manifest.json  key → {file, offset, nbytes, dtype, shape, role, layer, expert}
                 + expert_ranges[layer][expert] = {off, n} (contiguous expert span)
```

All offsets are 64 B-aligned. Encoding is preserved byte-for-byte (fp4 stays packed); the converter only
re-lays-out and indexes. `dense.bin` stays fully resident (mmap); `experts.bin` is the streaming surface (the arena
and prefetch read whole-expert spans).

```sh
# census of the source shards, without converting
python3 converter/convert.py --src <shard dir> --out weights --inspect
```

</details>

## Status and roadmap

Version 0.1.0. The text path, the server, the app and long context to 128K have been run on the real weights;
the vision encoder is wired into the CLI. Open work is tracked in [issues](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues):

- Chunked / parallel prefill for the linear-attention layers
  ([#3](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/3))
- The remaining decode gap: kernel loss and driver latency
  ([#4](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/4))
- Hardening multi-turn chat with long histories ([#6](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/6))
- Better int4 dense quantization ([#7](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/7))
- Speculative decode gains on mixed chat and code ([#8](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/8))
- CI on GitHub Actions ([#9](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/9))
- Cold-start time ([#10](https://github.com/zyfvhcfh87-rgb/nemo-engine/issues/10))

Not there yet: images over the HTTP API, prebuilt releases, any model other than this one.

## Documentation

| Document | What |
|---|---|
| [docs/client-wiring.md](docs/client-wiring.md) | starting the server and connecting each client |
| [docs/serve-api.md](docs/serve-api.md) | HTTP API reference |
| [docs/design-gui-app.md](docs/design-gui-app.md) | app + server design: process model, settings, HTTP API, milestones |
| [docs/updates.md](docs/updates.md) | in-app updates: how they work, security, troubleshooting |
| [docs/design-notes.md](docs/design-notes.md) | memory budget, streaming policy, integration order |
| [`docs/decode-speed-round*.md`](docs) | the speed rounds ([2](docs/decode-speed-round2-dense-int8.md), [3](docs/decode-speed-round3-spec-decode.md), [4](docs/decode-speed-round4-warmstart.md), [5](docs/decode-speed-round5-levers.md), [6](docs/decode-speed-round6-levers.md), [7](docs/decode-speed-round7-levers.md)): what was merged and the measured gain |
| [docs/live-run-2026-12-18.md](docs/live-run-2026-12-18.md), [docs/swarm-results-2026-12-18.md](docs/swarm-results-2026-12-18.md) | first real-weight run; first optimization round |
| [docs/reports/](docs/reports) | one engineering report per branch: kernels, attention, routing, speculation, server, app |
| [docs/research/](docs/research) | research notes behind individual levers |

## License

[MIT](LICENSE). The license covers this repository's code and documentation; the model weights are not part of
it and come under their own terms (see the model card).

## References

- Model card: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
- Reference implementation (CUDA): https://github.com/mistral/Mistral5-NemoChonk-Preview
- llama.cpp support: ggml-org/llama.cpp#35027, PRs #35028 and #35025
- Engine precedent: https://github.com/arnavprabhu/MacSeek (DeepSeek-V4.1-Flash on 64 GB)
