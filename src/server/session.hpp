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
//                       diag::Interrupted; the cached ids are cut to what the KV really holds.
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

struct PromptBuild {
    std::vector<int32_t> ids;
    bool spliced = false;       // stored reasoning re-inserted
    bool substituted = false;   // assistant segment replaced by the sampled ids
};
// Renders ids with special tokens marked ("\xFF<id>\xFF"; valid UTF-8 text cannot contain 0xFF).
std::string canon_ids(const NemoTokenizer& tok, const std::vector<int32_t>& ids);
// Throws std::invalid_argument (template rule violations). tools_json: the [AVAILABLE_TOOLS]
// payload (pyjson.hpp; "" = none).
PromptBuild build_chat_prompt(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                              const std::string& effort, const std::string& json_schema, bool splice, const TurnRecord& rec,
                              const std::string& tools_json = "");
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
    int64_t created = 0;        // unix seconds
    Clock::time_point t_received = Clock::now();
};

struct JobResult {
    bool ok = false;
    ApiError error;             // !ok
    bool cancelled = false;
    int cancel_reason = 0;
    std::string finish;         // stop | length | tool_calls (EOS after at least one tool call)
    std::string stop_sequence;  // the stop string that ended the turn ("" otherwise)
    std::string content, reasoning;
    std::vector<OutputStream::Block> blocks;   // reasoning / text / tool calls in order
    int tool_calls = 0;
    Usage usage;
    std::vector<int32_t> gen;   // sampled ids (EOS excluded)
    char path = '-';            // prefix reuse path a | b | c | s
    double queue_ms = 0, ttft_ms = 0, prefill_ms = 0, prefill_tok_s = 0, decode_ms = 0, decode_tok_s = 0, total_ms = 0;
    double host_us = 0;         // host-side text + channel time (serve overhead)
};

class Job {
public:
    enum Cancel : int { kNone = 0, kClient = 1, kAdmin = 2, kShutdown = 3, kUnload = 4, kOverflow = 5 };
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

// Engine-thread executor (owns the reasoning-splice record).
class Session {
public:
    explicit Session(app::Engine& E) : E_(E) {}
    // Runs the job to the end (deltas, finish). Never throws.
    void run(Job& job);
    TurnRecord record() const;
    void clear_record();
    // The active job's cancel flag for the tracer stop hook (engine thread).
    static bool stop_predicate();

private:
    app::Engine& E_;
    mutable std::mutex rec_mu_;
    TurnRecord rec_;
};

}  // namespace server
}  // namespace nemo
