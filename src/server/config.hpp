// `nemo serve` settings: command-line flags + the GUI's config.json (design §4), with
// precedence flags > config file > serve defaults. Unknown keys are ignored (and preserved in
// the document GET /admin/config returns); tools.* is ignored in P1.
//
// Serve defaults that differ from the chat CLI (design §4 / §10.1): backend metal, ctx 1048576,
// arena auto (min(24 GiB, floor(0.60 RAM - dense.bin - planned(ctx))), floor 8 GiB), sampling
// temperature 1.0 / top_p 1.0 / min_p 0.005 / seed random per request, max_tokens 4096,
// reasoning effort high, reasoning.history splice, port 6366 on 127.0.0.1, queue 4.
//
// Tiers (PUT /admin/config): live = gen.*, reasoning.*, network.{cors_origins, max_body_mb,
// queue_depth}, idle.*; reload = model.*; restart = network.{host, port, api_key_enabled}, app.*.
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

struct ServeConfig {
    app::Opts eng;                       // engine options (cmd "serve")
    bool arena_auto = true;              // --arena-mb auto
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
    // idle (accepted; the timer is P4)
    int idle_min = 15;
    bool autoload = true;
    std::string load_on_start = "eager"; // eager | lazy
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
// Errors are collected per key; *c is only meaningful when report.errors is empty.
ConfigReport apply_config_doc(const json::Value& doc, ServeConfig* c);
// PUT /admin/config: validate `doc` on a copy of `cur`; when valid, copy the live fields into
// *cur and report which changed keys apply live / need a reload / need a restart. `next` gets
// the full validated config (its reload-tier fields are what the next /admin/load uses).
ConfigReport put_config(const json::Value& doc, ServeConfig* cur, ServeConfig* next);
// The effective configuration in the config.json shape (no secrets).
json::Value config_json(const ServeConfig& c);

// Arena budget for --arena-mb auto (design §4): MiB.
int64_t auto_arena_mb(const std::string& weights_dir, int64_t ctx);
std::string expand_home(const std::string& p);

}  // namespace server
}  // namespace nemo
