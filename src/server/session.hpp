// Engine mapping of one generation request (design §5.4), shared by the HTTP layer and the
// synthetic-model unit tests.
//
//   build_chat_prompt   (connection thread; tokenizer + template are const / thread-safe)
//                       chat::Request -> ChatTemplate::encode; with history = splice, a request that
//                       continues the last generated turn reuses that turn's exact prompt + sampled
//                       ids (reasoning included) and appends the template's rendering of the rest.
//   Job                 one queued request: its spec (prompt ids, sampling, max_tokens, stops),
//                       cancellation flag (client gone / admin / shutdown), progress atomics for
//                       keep-alives and /admin/status, and the bounded output channel (deltas,
//                       1 MB: a client that stops reading cannot stall decode -- overflow cancels).
//   Session::run        (engine thread) a fresh Generator + Sampler per request; Generator::start
//                       does prefix reuse A (strict extension of the cached ids) or B (rollback to
//                       the snapshot of the previous prefill: truncate + restore_gdp, then the rest)
//                       or C (reset); every sampled token is inspected before it is forwarded, so
//                       EOS / a stop string / max_tokens / cancel leave the slot reusable. Output
//                       through OutputStream (UTF-8 assembly, [THINK] channel, stop hold-back).
//                       Cancel during prefill: the tracer stop hook (forward boundaries) throws
//                       diag::Interrupted; the cached ids are cut to what the KV really holds
//                       (spec off and auto; auto: KV / GDP / MTP rows aligned, the next auto
//                       start still resets the slot until auto reuses prefixes). The result
//                       and the "cancelled_prefill" prefix event carry the work done so far.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "app/engine_host.hpp"
#include "server/api_openai.hpp"
#include "server/textstream.hpp"

namespace nemo {
namespace server {

using Clock = std::chrono::steady_clock;

enum class Api : uint8_t { Chat, Completion, Messages };   // OpenAI chat / completions, Anthropic messages
const char* api_name(Api a);   // openai.chat | openai.completions | anthropic.messages
const char* cancel_name(int reason);   // Job::Cancel -> none | client | admin | shutdown | unload | overflow | reload

struct PromptBuild {
    std::vector<int32_t> ids;
    bool spliced = false;       // stored reasoning re-inserted
    bool substituted = false;   // assistant segment replaced by the sampled ids
    std::vector<int64_t> ckpt_hints;   // checkpoint_hints(tok, ids)
};
// Renders ids with special tokens marked ("\xFF<id>\xFF"; valid UTF-8 text cannot contain 0xFF).
std::string canon_ids(const NemoTokenizer& tok, const std::vector<int32_t>& ids);
// Prefix-checkpoint hints (perf-prefix-ckpt) for a rendered prompt, read from its structure
// tokens, so they hold for spliced prompts too: message starts are the positions of
// [SYSTEM_PROMPT] [AVAILABLE_TOOLS] [MODEL_SETTINGS] [INST] [TOOL_RESULTS] and the positions
// right after [/INST] [/TOOL_RESULTS] </s> (an assistant turn or the next message begins).
// Returned, ascending and unique, all in (0, ids.size()): the first [INST] (the end of the
// system prompt + tools + settings head that new tasks share) and the last two message starts
// (an edited / re-rendered last message keeps everything before it). Empty when none.
std::vector<int64_t> checkpoint_hints(const NemoTokenizer& tok, const std::vector<int32_t>& ids);
// Throws std::invalid_argument (template rule violations). tools_json: the [AVAILABLE_TOOLS]
// payload (pyjson.hpp; "" = none).
PromptBuild build_chat_prompt(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                              const std::string& effort, const std::string& json_schema, bool splice, const TurnRecord& rec,
                              const std::string& tools_json = "");
// The same against several turn records (one per KV slot, most recently used first): the first
// record the request continues is spliced in.
PromptBuild build_chat_prompt(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                              const std::string& effort, const std::string& json_schema, bool splice,
                              const std::vector<TurnRecord>& recs, const std::string& tools_json = "");
SpecialIds special_ids(const NemoTokenizer& tok);

struct JobSpec {
    std::string id;             // chatcmpl-… / cmpl-…
    std::string request_id;     // req_… (x-request-id)
    Api api = Api::Chat;
    std::string model;          // echoed back
    bool stream = false;
    std::vector<int32_t> prompt;
    SamplerParams sp;
    uint64_t seed = 0;
    int64_t max_tokens = 1;     // already clamped to the context
    std::vector<std::string> stop;
    bool record_turn = false;   // chat: remember this turn for the reasoning splice
    std::vector<chat::Message> msgs;   // chat: the client's messages + template settings (splice record)
    std::string effort, json_schema;
    std::string tools_json;     // chat / messages: the request's tools ("" = none)
    bool tools = false;         // parse [TOOL_CALLS] name [ARGS] json into tool calls
    bool spliced = false, substituted = false;
    std::vector<int64_t> ckpt_hints;   // prefix-checkpoint positions (checkpoint_hints; used iff enabled)
    int64_t created = 0;        // unix seconds
    Clock::time_point t_received = Clock::now();
};

struct JobResult {
    bool ok = false;
    ApiError error;             // !ok
    bool cancelled = false;
    int cancel_reason = 0;      // Job::Cancel (cancel_name: client | admin | shutdown | unload | overflow | reload)
    const char* cancel_phase = "";   // cancelled: queued | prefill | decode
    std::string finish;         // stop | length | tool_calls (EOS after at least one tool call)
    std::string stop_sequence;  // the stop string that ended the turn ("" otherwise)
    std::string content, reasoning;
    std::vector<OutputStream::Block> blocks;   // reasoning / text / tool calls in order
    int tool_calls = 0;
    Usage usage;
    std::vector<int32_t> gen;   // sampled ids (EOS excluded)
    char path = '-';            // prefix reuse path a | b | c | s (also set for a cancelled prefill)
    int64_t prefilled = 0;      // prompt tokens this request forwarded (prompt - cached; a cancelled
                                // prefill: what was forwarded before the cancel)
    int slot = 0;               // the KV slot it ran in
    double queue_ms = 0, ttft_ms = 0, prefill_ms = 0, prefill_tok_s = 0, decode_ms = 0, decode_tok_s = 0, total_ms = 0;
    double host_us = 0;         // host-side text + channel time (serve overhead)
};

class Job {
public:
    enum Cancel : int { kNone = 0, kClient = 1, kAdmin = 2, kShutdown = 3, kUnload = 4, kOverflow = 5, kReload = 6 };
    enum Phase : int { kQueued = 0, kPrefill = 1, kGenerating = 2, kDone = 3 };
    explicit Job(JobSpec s) : spec(std::move(s)) {}
    JobSpec spec;

    std::atomic<int> cancel{kNone};
    std::atomic<int> phase{kQueued};
    std::atomic<int64_t> prefill_pos{0}, generated{0}, cached{0};
    std::atomic<int64_t> tok_s_milli{0};    // decode tok/s * 1000

    void request_cancel(int reason) {
        int z = kNone;
        cancel.compare_exchange_strong(z, reason);
    }
    // engine thread
    void push(OutputStream::Delta d);
    void finish(JobResult r);
    // connection thread: waits up to timeout_ms for deltas or the end. Returns the deltas taken.
    std::vector<OutputStream::Delta> wait(int timeout_ms, bool* done);
    bool done() const;
    const JobResult& result() const { return res_; }   // valid once done

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<OutputStream::Delta> q_;
    size_t bytes_ = 0;
    bool done_ = false;
    JobResult res_;
};

struct SlotInfo {
    int slot = 0;
    int64_t tokens = 0;          // ids cached in the slot
    int64_t requests = 0;        // requests routed there since the load
    int64_t last_used_unix = 0;  // 0 = never
};

// Engine-thread executor (owns the reasoning-splice records and the KV slots).
//
// Slots (model.slots = 2, design §5.4.9): the model holds n KV slots (independent KV, indexer,
// GDP state, MTP rows, rollback snapshot). The active slot's cached ids / overrides / snapshot
// live in app::Engine (what Generator reads); the others are kept here and swapped in when a
// request is routed to them. Routing: the slot with the longest reusable prefix (path a: its
// cached ids are a proper prefix of the prompt; path b: its snapshot prompt is a prefix), else
// the least recently used one. Each slot has its own splice record, so a side request (title,
// summary) in the other slot leaves the main conversation's cache and record alone.
class Session {
public:
    explicit Session(app::Engine& E);
    // Runs the job to the end (deltas, finish). Never throws.
    void run(Job& job);
    TurnRecord record() const;                 // the most recently used slot's record
    std::vector<TurnRecord> records() const;   // every valid record, most recently used first
    void clear_record();                       // all slots
    // Engine thread: n empty slots (after a load: the model's slots; after an unload: 1).
    void reset_slots(int n);
    // Engine thread: drop every slot's cache (KV + GDP + ids + snapshot).
    void reset_all();
    std::vector<SlotInfo> slot_info() const;   // engine thread
    int slots() const { return int(slots_.size()); }
    // Engine thread: where a prompt would run (exposed for tests).
    int route(const std::vector<int32_t>& prompt) const;
    // The active job's cancel flag for the tracer stop hook (engine thread).
    static bool stop_predicate();

    // ---- prefix persistence (model.advanced.prefix_persist; REPORT-perf-prefix-persist.md) ----
    // Engine thread, model loaded. save_prefix: every slot whose cache is persistable (non-empty,
    // spec off, no embedding overrides, ids == model position) is written to
    // app::prefix_state_path(E.o, k) with its splice record; the files of the other slots
    // (k < kMaxPersistSlots) are removed. restore_prefix: right after reset_slots(n) on a fresh
    // load, restores each slot k < n that has a valid file (ids, KV / indexer / GDP / MTP rows,
    // rollback snapshot, splice record); every file is removed afterwards whether it was restored
    // or rejected (consume-once: prompt ids are on disk only while the model is unloaded).
    // remove_prefix_files: /admin/reset-cache. Each slot logs one "prefix_persist" event.
    static constexpr int kMaxPersistSlots = 2;   // model.slots range
    struct PersistReport {
        int saved = 0, restored = 0, rejected = 0, removed = 0;
        uint64_t bytes = 0;
        int64_t tokens = 0;
        double ms = 0;
    };
    PersistReport save_prefix(const char* trigger);
    PersistReport restore_prefix();
    int remove_prefix_files();
    // The splice record as the persisted aux blob (JSON; "" when invalid / not encodable) and back.
    static std::string record_to_aux(const TurnRecord& r);
    static bool record_from_aux(const std::string& aux, TurnRecord* r);

private:
    void activate(int k);
    struct Slot {
        std::vector<int32_t> cached;
        std::vector<const float*> cached_emb;
        app::Engine::Snapshot snap;
        app::Engine::CachedMtp cached_mtp;   // --spec auto: the MTP side of `cached` (parked rows)
        int64_t requests = 0;
        uint64_t used = 0;          // use sequence (LRU)
        int64_t used_unix = 0;
    };
    app::Engine& E_;
    std::vector<Slot> slots_;       // slots_[active_]'s cached / emb / snap / cached_mtp are held by E_
    int active_ = 0;
    uint64_t use_seq_ = 0;
    mutable std::mutex rec_mu_;     // guards recs_ / mru_ (connection threads read them)
    std::vector<TurnRecord> recs_;  // per slot
    int mru_ = 0;
};

}  // namespace server
}  // namespace nemo
