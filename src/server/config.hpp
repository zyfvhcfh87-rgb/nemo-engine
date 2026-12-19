// `nemo serve` settings: command-line flags + the GUI's config.json (design §4), with
// precedence flags > config file > serve defaults. Unknown keys are ignored (and preserved in
// the document GET /admin/config returns); tools.* is ignored in P1.
//
// Serve defaults that differ from the chat CLI (design §4 / §10.1): backend metal, ctx 1048576,
// arena auto (min(24 GiB, floor(0.60 RAM - dense.bin - planned(ctx))), floor 8 GiB; opt-in
// "auto-max": up to 38 GiB clamped to the measured headroom at load, docs/serve-api.md), sampling
// temperature 1.0 / top_p 1.0 / min_p 0.005 / seed random per request, max_tokens 4096,
// reasoning effort high, reasoning.history splice, port 6366 on 127.0.0.1, queue 4.
//
// Tiers (PUT /admin/config): live = gen.*, reasoning.*, network.{cors_origins, max_body_mb,
// queue_depth}, idle.*; reload = model.* (incl. model.advanced.*, model.slots,
// model.respect_dev_lock); restart = network.{host, port, api_key_enabled}, app.*,
// model.advanced.tekken (the tokenizer is loaded once at startup).
//
// app.updates.{check, channel, auto_download, skipped_version} (design §11, P5) belong to the GUI's
// update checker: the server validates them, keeps them (restart tier like every app.* key) and
// writes them back in config_json, but never acts on them.
//
// model.advanced.{kernels_dir, tekken, arena_warm_file}: "" = the startup value (the flag given
// on the command line, else the engine default), so the GUI's "" never clobbers the bundle's
// --kernels-dir on a reload.
//
// P4 process settings (not config keys): --lock-file / env NEMO_LOCK_FILE (server.lock),
// --dev-lock-dir / env NEMO_DEV_LOCK_DIR (the real-run lockdir); flag > env > default.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "app/engine_host.hpp"
#include "server/api_openai.hpp"
#include "server/json.hpp"

namespace nemo {
namespace server {

extern const char* const kCanonicalModel;   // "nemochonk-nano"
extern const char* const kArenaAutoMax;     // "auto-max" (model.arena_mb / --arena-mb)

// app.updates.* (GUI-side; validated + round-tripped only).
struct AppUpdates {
    std::string check = "launch";        // off | launch | daily
    std::string channel = "main";        // releases | main (v1: source checkout -> main)
    bool auto_download = false;          // ignored in v1
    bool skipped_set = false;            // skipped_version: null when false
    std::string skipped_version;         // a commit sha or release tag (1..128 printable, no spaces)
};

struct ServeConfig {
    app::Opts eng;                       // engine options (cmd "serve")
    bool arena_auto = true;              // --arena-mb auto (auto-max: eng.arena_size_policy == "auto-max")
    // network
    std::string host = "127.0.0.1";
    int port = 6366;
    int64_t max_body_mb = 64;
    int queue = 4;
    std::vector<std::string> cors_origins;
    std::string api_key;                 // --api-key / env NEMO_API_KEY ("" = auth off)
    std::string config_path;
    // model names
    std::vector<std::string> aliases = {"mistral-5-nano", "nemo"};
    bool accept_any_model = true;
    // generation defaults + reasoning (live)
    GenDefaults gen;
    std::string expose = "separate";     // separate | inline | hidden
    std::string history = "splice";      // splice | verbatim
    // idle (design §3; live)
    double idle_min = 15;                // 0 = never; config: integer 0..720; --idle-min also takes
                                         // fractions >= 0.016 (~1 s, a test aid)
    bool autoload = true;                // a generation request while unloaded loads the model
    std::string load_on_start = "eager"; // eager | lazy
    bool on_memory_pressure = true;      // perf2-pressure-guard: sustained critical host memory
                                         // pressure unloads the idle model (core.hpp); the GUI's
                                         // own critical-pressure unload reads the same key
    // app (restart tier)
    AppUpdates updates;                  // app.updates.* (GUI-side)
    // model (reload tier)
    int slots = 1;                       // KV slots (1..2; 2 needs ctx <= 262144)
    bool respect_dev_lock = true;        // hold the dev real-run lockdir while loaded (§10.5)
    // process (restart tier; not config keys)
    std::string lock_file;               // server.lock path ("" until resolved by parse_serve_args)
    std::string dev_lock_dir;            // the real-run lockdir
    // startup values of the path knobs (flag or ""), what a "" in model.advanced.* maps to
    std::string start_kernels_dir, start_tekken, start_arena_warm_file;
    json::Value doc = json::Value::object();   // last config document (unknown keys preserved)

    std::vector<std::string> model_ids() const;   // canonical + aliases
    bool known_model(const std::string& m) const;
};

ServeConfig serve_defaults();

// Parses `nemo serve` argv (argv[1] == "serve"), reading --config first. Throws app::UsageError
// (the partially filled config keeps log flags usable for the error path).
void parse_serve_args(int argc, char** argv, ServeConfig* c);
extern const char* const kServeUsage;

struct ConfigReport {
    std::vector<std::string> applied, needs_reload, needs_restart;
    std::vector<std::pair<std::string, std::string>> errors;   // key, message
    json::Value to_json() const;
};
// Validates a config.json document and applies every known key present onto *c (any tier).
// Errors are collected per key; *c is only meaningful when report.errors is empty. cross: also
// check the cross-key rules (check_cross) on the result.
ConfigReport apply_config_doc(const json::Value& doc, ServeConfig* c, bool cross = true);
// Rules spanning keys: 2 slots need ctx <= 262144; lookup_ngram >= lookup_min_ngram; spec mtp
// needs spec_depth <= 3.
void check_cross(const ServeConfig& c, ConfigReport* r);
// PUT /admin/config: validate `doc` on a copy of `cur`; when valid, copy the live fields into
// *cur and report which changed keys apply live / need a reload / need a restart. `next` gets
// the full validated config (its reload-tier fields are what the next /admin/load uses).
ConfigReport put_config(const json::Value& doc, ServeConfig* cur, ServeConfig* next);
// The effective configuration in the config.json shape (no secrets).
json::Value config_json(const ServeConfig& c);

// --arena-mb auto (design §4) is resolved by the engine at load (EngineConfig::arena_auto,
// nemo::auto_arena_bytes): exact GPU dense + planned caches + prefill staging (perf2-budget-exact).
constexpr int64_t kMaxCtxTwoSlots = 262144;   // design §5.4.9: 2 slots offered up to 256K
std::string expand_home(const std::string& p);

}  // namespace server
}  // namespace nemo
