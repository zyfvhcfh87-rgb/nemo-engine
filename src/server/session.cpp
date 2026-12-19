#include "server/session.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <ctime>

#include "server/json.hpp"
#include "server/pyjson.hpp"

namespace nemo {
namespace server {

namespace {
std::atomic<std::atomic<int>*> g_active_cancel{nullptr};
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
}  // namespace

const char* api_name(Api a) {
    switch (a) {
        case Api::Chat: return "openai.chat";
        case Api::Completion: return "openai.completions";
        case Api::Messages: return "anthropic.messages";
    }
    return "?";
}

const char* cancel_name(int reason) {
    switch (reason) {
        case Job::kNone: return "none";
        case Job::kClient: return "client";
        case Job::kAdmin: return "admin";
        case Job::kShutdown: return "shutdown";
        case Job::kUnload: return "unload";
        case Job::kOverflow: return "overflow";
        case Job::kReload: return "reload";
    }
    return "?";
}

bool Session::stop_predicate() {
    std::atomic<int>* c = g_active_cancel.load();
    return (app::g_stop.load() > 0 || (c && c->load() != Job::kNone)) && std::strcmp(app::g_phase, "prefill") == 0;
}

std::string canon_ids(const NemoTokenizer& tok, const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) {
        if (id < 0 || uint32_t(id) >= tok.vocab_size()) {
            s += "\xFF?" + std::to_string(id) + "\xFF";
        } else if (tok.is_special(uint32_t(id))) {
            s += "\xFF" + std::to_string(id) + "\xFF";
        } else {
            s += tok.token_bytes(uint32_t(id));
        }
    }
    return s;
}

SpecialIds special_ids(const NemoTokenizer& tok) {
    SpecialIds s;
    uint32_t v = 0;
    if (tok.special_id("[THINK]", &v)) s.think = int32_t(v);
    if (tok.special_id("[/THINK]", &v)) s.end_think = int32_t(v);
    s.eos = int32_t(tok.eos_id());
    if (tok.special_id("[TOOL_CALLS]", &v)) s.tool_calls = int32_t(v);
    if (tok.special_id("[ARGS]", &v)) s.args = int32_t(v);
    return s;
}

std::vector<int64_t> checkpoint_hints(const NemoTokenizer& tok, const std::vector<int32_t>& ids) {
    auto sid = [&tok](const char* name) {
        uint32_t v = 0;
        return tok.special_id(name, &v) ? int32_t(v) : int32_t(-1);
    };
    const int32_t inst = sid("[INST]"), opens[] = {sid("[SYSTEM_PROMPT]"), sid("[AVAILABLE_TOOLS]"), sid("[MODEL_SETTINGS]"),
                                                   inst, sid("[TOOL_RESULTS]")};
    const int32_t closes[] = {sid("[/INST]"), sid("[/TOOL_RESULTS]"), int32_t(tok.eos_id())};
    const int64_t n = int64_t(ids.size());
    int64_t head = -1, last = -1, prev = -1;   // the first [INST]; the last two message starts
    auto start_at = [&](int64_t p) {
        if (p <= 0 || p >= n || p == last) return;
        prev = last;
        last = p;
    };
    for (int64_t p = 0; p < n; ++p) {
        const int32_t t = ids[size_t(p)];
        if (t < 0) continue;
        if (t == inst && head < 0 && p > 0) head = p;
        for (int32_t o : opens)
            if (t == o) start_at(p);
        for (int32_t c : closes)
            if (t == c) start_at(p + 1);
    }
    std::vector<int64_t> h;
    for (int64_t p : {head, prev, last})
        if (p > 0) h.push_back(p);
    std::sort(h.begin(), h.end());
    h.erase(std::unique(h.begin(), h.end()), h.end());
    return h;
}

namespace {
PromptBuild build_ids(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                      const std::string& effort, const std::string& json_schema, bool splice,
                      const std::vector<const TurnRecord*>& recs, const std::string& tools_json) {
    PromptBuild pb;
    auto encode = [&](std::vector<chat::Message> m) {
        chat::Request r;
        r.messages = std::move(m);
        r.reasoning_effort = effort;
        r.json_schema = json_schema;
        r.tools_json = tools_json;
        const chat::Encoded e = tmpl.encode(r, true);
        return std::vector<int32_t>(e.ids.begin(), e.ids.end());
    };
    pb.ids = encode(msgs);   // also validates the request (throws std::invalid_argument)
    if (!splice) return pb;
    for (const TurnRecord* rp : recs) {
        const TurnRecord& rec = *rp;
        // Tools sit in the first user message ([AVAILABLE_TOOLS], V13+), so encode(head) is a prefix of
        // encode(msgs) with tools too; splice_ids verifies that on the ids and falls back otherwise.
        const int k = match_last_turn(msgs, effort, json_schema, rec, tools_json);
        if (k < 0) continue;
        std::vector<int32_t> head;
        try {
            head = encode(std::vector<chat::Message>(msgs.begin(), msgs.begin() + k));
        } catch (const std::exception&) {
            continue;
        }
        std::vector<int32_t> out;
        if (!splice_ids(head, pb.ids, rec, int32_t(tok.eos_id()), &out)) continue;
        pb.substituted = out != pb.ids;
        pb.spliced = rec.has_think;
        pb.ids.swap(out);
        return pb;
    }
    return pb;
}

PromptBuild build_prompt_any(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                             const std::string& effort, const std::string& json_schema, bool splice,
                             const std::vector<const TurnRecord*>& recs, const std::string& tools_json) {
    PromptBuild pb = build_ids(tmpl, tok, msgs, effort, json_schema, splice, recs, tools_json);
    pb.ckpt_hints = checkpoint_hints(tok, pb.ids);   // from the final (possibly spliced) ids
    return pb;
}
}  // namespace

PromptBuild build_chat_prompt(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                              const std::string& effort, const std::string& json_schema, bool splice, const TurnRecord& rec,
                              const std::string& tools_json) {
    return build_prompt_any(tmpl, tok, msgs, effort, json_schema, splice, {&rec}, tools_json);
}

PromptBuild build_chat_prompt(const chat::ChatTemplate& tmpl, const NemoTokenizer& tok, const std::vector<chat::Message>& msgs,
                              const std::string& effort, const std::string& json_schema, bool splice,
                              const std::vector<TurnRecord>& recs, const std::string& tools_json) {
    std::vector<const TurnRecord*> rp;
    for (const TurnRecord& r : recs) rp.push_back(&r);
    return build_prompt_any(tmpl, tok, msgs, effort, json_schema, splice, rp, tools_json);
}

// ---- Job ---------------------------------------------------------------------------
void Job::push(OutputStream::Delta d) {
    if (!spec.stream || d.empty()) return;
    std::lock_guard<std::mutex> g(mu_);
    bytes_ += d.bytes();
    if (bytes_ > (size_t(1) << 20)) {   // the client stopped reading: give up on it
        request_cancel(kOverflow);
        return;
    }
    q_.push_back(std::move(d));
    cv_.notify_all();
}

void Job::finish(JobResult r) {
    std::lock_guard<std::mutex> g(mu_);
    res_ = std::move(r);
    done_ = true;
    phase.store(kDone);
    cv_.notify_all();
}

bool Job::done() const {
    std::lock_guard<std::mutex> g(mu_);
    return done_;
}

std::vector<OutputStream::Delta> Job::wait(int timeout_ms, bool* done) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty() || done_; });
    std::vector<OutputStream::Delta> out;
    out.swap(q_);
    bytes_ = 0;
    *done = done_;
    return out;
}

// ---- Session -----------------------------------------------------------------------
Session::Session(app::Engine& E) : E_(E), slots_(1), recs_(1) {}

TurnRecord Session::record() const {
    std::lock_guard<std::mutex> g(rec_mu_);
    return mru_ < int(recs_.size()) ? recs_[size_t(mru_)] : TurnRecord{};
}

std::vector<TurnRecord> Session::records() const {
    std::lock_guard<std::mutex> g(rec_mu_);
    std::vector<TurnRecord> out;
    if (mru_ < int(recs_.size()) && recs_[size_t(mru_)].valid) out.push_back(recs_[size_t(mru_)]);
    for (size_t k = 0; k < recs_.size(); ++k)
        if (int(k) != mru_ && recs_[k].valid) out.push_back(recs_[k]);
    return out;
}

void Session::clear_record() {
    std::lock_guard<std::mutex> g(rec_mu_);
    for (TurnRecord& r : recs_) r = TurnRecord{};
}

void Session::reset_slots(int n) {
    n = std::max(1, n);
    slots_.assign(size_t(n), Slot{});
    active_ = 0;
    use_seq_ = 0;
    E_.slot = 0;
    E_.cached.clear();
    E_.cached_emb.clear();
    E_.snap = app::Engine::Snapshot{};
    E_.cached_mtp = app::Engine::CachedMtp{};
    std::lock_guard<std::mutex> g(rec_mu_);
    recs_.assign(size_t(n), TurnRecord{});
    mru_ = 0;
}

void Session::reset_all() {
    for (int k = 0; k < int(slots_.size()); ++k) {
        if (k == active_) continue;
        if (E_.m) E_.m->reset(k);
        Slot& s = slots_[size_t(k)];
        s.cached.clear();
        s.cached_emb.clear();
        s.snap = app::Engine::Snapshot{};
        s.cached_mtp = app::Engine::CachedMtp{};
    }
    E_.reset_cache();   // the active slot
}

std::vector<SlotInfo> Session::slot_info() const {
    std::vector<SlotInfo> v;
    for (int k = 0; k < int(slots_.size()); ++k) {
        const Slot& s = slots_[size_t(k)];
        SlotInfo i;
        i.slot = k;
        i.tokens = int64_t(k == active_ ? E_.cached.size() : s.cached.size());
        i.requests = s.requests;
        i.last_used_unix = s.used_unix;
        v.push_back(i);
    }
    return v;
}

int Session::route(const std::vector<int32_t>& prompt) const {
    const int n = int(slots_.size());
    if (n <= 1 || !E_.m) return active_;
    int best = -1;
    size_t best_reuse = 0;
    for (int k = 0; k < n; ++k) {
        const std::vector<int32_t>& C = k == active_ ? E_.cached : slots_[size_t(k)].cached;
        const app::Engine::Snapshot& S = k == active_ ? E_.snap : slots_[size_t(k)].snap;
        size_t reuse = 0;
        if (!C.empty() && C.size() < prompt.size() && std::equal(C.begin(), C.end(), prompt.begin())) {
            reuse = C.size();   // path a: strict extension of what the slot holds
        } else if (E_.prefix_rollback && S.valid && !S.ids.empty() && S.ids.size() <= prompt.size() && C.size() >= S.ids.size() &&
                   E_.m->pos(k) >= int64_t(S.ids.size()) && std::equal(S.ids.begin(), S.ids.end(), prompt.begin())) {
            reuse = S.ids.size();   // path b: rollback to the slot's last prompt
        }
        if (reuse > best_reuse || (reuse > 0 && reuse == best_reuse && slots_[size_t(k)].used > slots_[size_t(best)].used)) {
            best = k;
            best_reuse = reuse;
        }
    }
    if (best >= 0) return best;
    int lru = 0;   // nothing reusable: the least recently used slot (an empty one first)
    for (int k = 1; k < n; ++k)
        if (slots_[size_t(k)].used < slots_[size_t(lru)].used) lru = k;
    return lru;
}

void Session::activate(int k) {
    if (k == active_ || k < 0 || k >= int(slots_.size())) return;
    Slot& a = slots_[size_t(active_)];
    a.cached = std::move(E_.cached);
    a.cached_emb = std::move(E_.cached_emb);
    a.snap = std::move(E_.snap);
    a.cached_mtp = std::move(E_.cached_mtp);
    Slot& b = slots_[size_t(k)];
    E_.cached = std::move(b.cached);
    E_.cached_emb = std::move(b.cached_emb);
    E_.snap = std::move(b.snap);
    E_.cached_mtp = std::move(b.cached_mtp);
    b.cached.clear();
    b.cached_emb.clear();
    b.snap = app::Engine::Snapshot{};
    b.cached_mtp = app::Engine::CachedMtp{};
    E_.slot = k;
    active_ = k;
}

void Session::run(Job& job) {
    app::Engine& E = E_;
    const JobSpec& s = job.spec;
    JobResult res;
    const Clock::time_point t0 = Clock::now();
    res.queue_ms = ms_between(s.t_received, t0);
    res.usage.prompt = int64_t(s.prompt.size());   // known now: every exit reports it
    auto done = [&](JobResult& r) {
        r.total_ms = ms_between(s.t_received, Clock::now());
        g_active_cancel.store(nullptr);
        job.finish(std::move(r));
    };
    // The error message stays per class (API compatibility); cancel_reason tells client
    // disconnect / admin cancel / overflow apart (request event, /admin/events request_end).
    auto cancelled = [&](JobResult& r, const char* phase) {
        r.ok = false;
        r.cancelled = true;
        r.cancel_phase = phase;
        r.cancel_reason = job.cancel.load();
        r.error = r.cancel_reason == Job::kShutdown ? api_error(503, "server shutting down: generation cancelled", "cancelled")
                  : r.cancel_reason == Job::kUnload ? api_error(503, "model unloaded: generation cancelled", "cancelled")
                  : r.cancel_reason == Job::kReload ? api_error(503, "model reloading: generation cancelled", "cancelled")
                                                     : api_error(500, "generation cancelled", "cancelled", "", "server_error");
    };
    if (job.cancel.load() != Job::kNone) {
        cancelled(res, "queued");
        done(res);
        return;
    }
    if (!E.m || !E.tok) {
        res.error = api_error(503, "model not loaded", "model_not_loaded");
        done(res);
        return;
    }
    // KV slot: the one holding the longest reusable prefix, else the least recently used
    const int slot = route(s.prompt);
    activate(slot);
    res.slot = slot;
    {
        Slot& sl = slots_[size_t(slot)];
        ++sl.requests;
        sl.used = ++use_seq_;
        sl.used_unix = int64_t(std::time(nullptr));
    }
    if (int64_t(s.prompt.size()) + kMaxDraft + 1 >= E.o.ctx) {   // ctx may have changed since admission
        res.error = api_error(400, "prompt does not fit the loaded context window", "context_length_exceeded", "messages");
        done(res);
        return;
    }
    // max_tokens was clamped at admission; clamp again against the context actually loaded
    const int64_t max_tokens = std::max<int64_t>(1, std::min<int64_t>(s.max_tokens, E.o.ctx - int64_t(s.prompt.size()) - (kMaxDraft + 1)));
    const NemoTokenizer& tok = *E.tok;
    SpecialIds ids = special_ids(tok);
    if (!s.tools) ids.tool_calls = ids.args = -1;   // no tools: [TOOL_CALLS] stays a hidden control token
    const int32_t V = int32_t(tok.vocab_size());
    OutputStream os(s.api == Api::Completion ? OutputStream::Mode::Raw : OutputStream::Mode::Chat, ids,
                    [&tok, V](int32_t id) { return id >= 0 && id < V ? tok.token_bytes(uint32_t(id)) : std::string(); },
                    [&tok, V](int32_t id) { return id >= 0 && id < V && tok.is_control(uint32_t(id)); }, s.stop);
    g_active_cancel.store(&job.cancel);
    job.phase.store(Job::kPrefill);
    job.prefill_pos.store(0);
    app::Generator g(E);
    g.set_sampling(s.sp, s.seed);
    g.set_checkpoint_hints(s.ckpt_hints);   // read only with --prefix-checkpoints N (spec off / auto)
    int32_t first = 0;
    try {
        first = g.start(s.prompt);
    } catch (const diag::Interrupted&) {
        if (job.cancel.load() == Job::kNone) job.request_cancel(Job::kShutdown);   // SIGTERM / SIGINT
        // KV holds the forwarded prefix of the prompt: keep it reusable. spec off: path a/b
        // continue from it. spec auto: Generator::start already cut `cached` to the forwarded
        // prefix and kept it only when its MTP rows cover it (E.cached_mtp.valid); otherwise
        // nothing of the slot is reusable. mtp / lookup: dropped.
        const int64_t p = E.m ? E.m->pos(E.slot) : 0;
        if (E.spec == "off" && p >= 0 && size_t(p) <= s.prompt.size()) {
            E.cached.assign(s.prompt.begin(), s.prompt.begin() + std::ptrdiff_t(p));
            E.cached_emb.clear();   // serve prompts carry no embedding overrides (images: not in P1)
            E.snap.valid = E.snap.valid && E.spec == "off";
        } else if (E.spec == "auto" && E.cached_mtp.valid && p >= 0 && int64_t(E.cached.size()) == p) {
            // kept as Generator::start left it
        } else {
            E.reset_cache();
        }
        // the prefill work done before the cancel (was: zeros / path "-")
        const size_t reuse = g.last_reuse();
        const double pus = g.last_prefill_us();
        res.path = g.last_path();
        res.prefill_ms = pus / 1e3;
        res.prefilled = g.last_forwarded();
        res.prefill_tok_s = pus > 0 ? double(res.prefilled) / (pus / 1e6) : 0.0;
        res.usage.cached = int64_t(reuse);
        job.cached.store(int64_t(reuse));
        cancelled(res, "prefill");
        diag::Json ev;
        ev.i64("cached", int64_t(E.cached.size())).str("action", "cancelled_prefill").str("id", s.request_id)
            .i64("prompt_tokens", int64_t(s.prompt.size())).i64("reused", int64_t(reuse)).i64("common", int64_t(g.last_common()))
            .i64("tokens", res.prefilled).i64("us", int64_t(pus)).num("tok_s", res.prefill_tok_s)
            .str("path", std::string(1, res.path)).str("reason", cancel_name(res.cancel_reason)).str("spec", E.spec);
        if (E.m && E.spec == "auto" && E.m->has_mtp()) ev.i64("mtp_rows", E.m->mtp_len(E.slot));
        E.log.emit(diag::Level::Info, "prefix", ev);
        done(res);
        return;
    } catch (const std::exception& e) {
        E.log.error(std::string("generation failed in prefill: ") + e.what(), diag::Json().str("id", s.id));
        try {
            E.reset_cache();
        } catch (...) {
        }
        res.error = api_error(500, std::string("generation failed: ") + e.what(), "server_error");
        done(res);
        return;
    }
    const Clock::time_point t_first = Clock::now();
    res.path = g.last_path();
    res.prefill_ms = g.last_prefill_us() / 1e3;
    const size_t reuse = g.last_reuse();
    res.prefill_tok_s = g.last_prefill_us() > 0 ? double(s.prompt.size() - reuse) / (g.last_prefill_us() / 1e6) : 0.0;
    res.ttft_ms = ms_between(s.t_received, t_first);
    res.prefilled = int64_t(s.prompt.size() - reuse);
    res.usage.cached = int64_t(reuse);
    job.cached.store(int64_t(reuse));
    job.prefill_pos.store(int64_t(s.prompt.size()));
    job.phase.store(Job::kGenerating);
    std::vector<int32_t> gen;
    std::string finish;
    double host_us = 0;
    auto handle = [&](int32_t id) -> bool {
        if (id == ids.eos) {
            finish = "stop";
            return true;
        }
        gen.push_back(id);
        if (os.feed(id)) {
            finish = "stop";
            return true;
        }
        if (int64_t(gen.size()) >= max_tokens) {
            finish = "length";
            return true;
        }
        return false;
    };
    auto flush_step = [&]() {
        OutputStream::Delta d = os.take();
        if (!d.empty()) job.push(std::move(d));
        job.generated.store(int64_t(gen.size()));
    };
    Clock::time_point th = Clock::now();
    bool stop = handle(first);
    flush_step();
    host_us += std::chrono::duration<double, std::micro>(Clock::now() - th).count();
    bool was_cancelled = false;
    std::string step_error;
    while (!stop) {
        if (job.cancel.load() != Job::kNone || app::g_stop.load() > 0) {
            if (job.cancel.load() == Job::kNone) job.request_cancel(Job::kShutdown);
            was_cancelled = true;
            break;
        }
        std::vector<int32_t> out;
        try {
            out = g.step();
        } catch (const std::exception& e) {
            step_error = e.what();
            break;
        }
        th = Clock::now();
        for (int32_t id : out)
            if (handle(id)) {
                stop = true;
                break;
            }
        flush_step();
        const double dec_s = ms_between(t_first, Clock::now()) / 1e3;
        if (dec_s > 0) job.tok_s_milli.store(int64_t(1000.0 * double(gen.size() > 1 ? gen.size() - 1 : 0) / dec_s));
        host_us += std::chrono::duration<double, std::micro>(Clock::now() - th).count();
    }
    th = Clock::now();
    os.finish();
    flush_step();
    host_us += std::chrono::duration<double, std::micro>(Clock::now() - th).count();
    const Clock::time_point t_end = Clock::now();
    res.decode_ms = ms_between(t_first, t_end);
    res.decode_tok_s = res.decode_ms > 0 && gen.size() > 1 ? double(gen.size() - 1) / (res.decode_ms / 1e3) : 0.0;
    res.host_us = host_us;
    res.content = os.content();
    res.reasoning = os.reasoning();
    res.blocks = os.blocks();
    res.tool_calls = os.tool_calls();
    if (os.stopped()) res.stop_sequence = os.stop_matched();
    res.usage.prompt = int64_t(s.prompt.size());
    res.usage.cached = int64_t(reuse);
    res.usage.completion = int64_t(gen.size());
    res.usage.reasoning = os.reasoning_tokens();
    E.st.turns += 1;
    E.st.generated += int64_t(gen.size());
    if (!step_error.empty()) {
        E.log.error("generation failed in decode: " + step_error, diag::Json().str("id", s.id).i64("generated", int64_t(gen.size())));
        try {
            E.reset_cache();
        } catch (...) {
        }
        res.error = api_error(500, "generation failed: " + step_error, "server_error");
        res.gen = std::move(gen);
        done(res);
        return;
    }
    if (was_cancelled) {
        cancelled(res, "decode");
        res.gen = std::move(gen);
        done(res);
        return;
    }
    res.ok = true;
    res.finish = finish.empty() ? "length" : finish;
    if (res.finish == "stop" && !os.stopped() && os.tool_calls() > 0) res.finish = "tool_calls";
    // Remember the turn for the reasoning splice -- not after a stop-string cut: the sampled ids
    // then carry text the client never received.
    if (s.record_turn && !os.stopped()) {
        TurnRecord r;
        r.valid = true;
        r.msgs = s.msgs;
        r.effort = s.effort;
        r.json_schema = s.json_schema;
        r.prompt = s.prompt;
        r.gen = gen;
        r.has_think = std::find(gen.begin(), gen.end(), ids.think) != gen.end();
        r.reasoning = os.reasoning();
        r.content = os.content();
        r.tools_json = s.tools_json;
        for (const OutputStream::Block& b : os.blocks())
            if (b.kind == OutputStream::Block::Kind::Tool) {
                chat::ToolCall tc;
                tc.name = b.name;
                tc.arguments_json = py_arguments(std::string_view(b.args));   // what the client echoes, canonical
                r.tool_calls.push_back(std::move(tc));
            }
        std::lock_guard<std::mutex> lk(rec_mu_);
        if (size_t(slot) < recs_.size()) recs_[size_t(slot)] = std::move(r);
        mru_ = slot;
    } else if (s.record_turn) {
        std::lock_guard<std::mutex> lk(rec_mu_);
        if (size_t(slot) < recs_.size()) recs_[size_t(slot)] = TurnRecord{};
        mru_ = slot;
    }
    res.gen = std::move(gen);
    done(res);
}

// ---- prefix persistence -------------------------------------------------------------
namespace {
using json::Value;

Value ids_json(const std::vector<int32_t>& v) {
    Value a = Value::array();
    for (int32_t x : v) a.push(int64_t(x));
    return a;
}
bool ids_from(const Value* v, std::vector<int32_t>* out) {
    if (!v || !v->is_array()) return false;
    out->clear();
    for (const Value& x : v->items()) {
        if (!x.is_int() || x.as_int() < INT32_MIN || x.as_int() > INT32_MAX) return false;
        out->push_back(int32_t(x.as_int()));
    }
    return true;
}
bool str_from(const Value* v, std::string* out) {
    if (!v || !v->is_string()) return false;
    *out = v->as_string();
    return true;
}
bool int_from(const Value* v, int64_t lo, int64_t hi, int64_t* out) {
    if (!v || !v->is_int() || v->as_int() < lo || v->as_int() > hi) return false;
    *out = v->as_int();
    return true;
}
Value calls_json(const std::vector<chat::ToolCall>& c) {
    Value a = Value::array();
    for (const chat::ToolCall& t : c) {
        Value o = Value::object();
        o.set("id", t.id);
        o.set("name", t.name);
        o.set("arguments", t.arguments_json);
        a.push(std::move(o));
    }
    return a;
}
bool calls_from(const Value* v, std::vector<chat::ToolCall>* out) {
    if (!v || !v->is_array()) return false;
    for (const Value& o : v->items()) {
        chat::ToolCall t;
        if (!o.is_object() || !str_from(o.find("id"), &t.id) || !str_from(o.find("name"), &t.name) ||
            !str_from(o.find("arguments"), &t.arguments_json))
            return false;
        out->push_back(std::move(t));
    }
    return true;
}
// every string of the record is valid UTF-8 (the JSON writer would otherwise change it)
bool record_utf8(const TurnRecord& r) {
    auto ok = [](const std::string& s) { return json::valid_utf8(s); };
    bool good = ok(r.effort) && ok(r.json_schema) && ok(r.tools_json) && ok(r.reasoning) && ok(r.content);
    for (const chat::ToolCall& t : r.tool_calls) good = good && ok(t.id) && ok(t.name) && ok(t.arguments_json);
    for (const chat::Message& m : r.msgs) {
        good = good && ok(m.tool_call_id);
        for (const chat::Chunk& c : m.content) good = good && ok(c.text);
        for (const chat::ToolCall& t : m.tool_calls) good = good && ok(t.id) && ok(t.name) && ok(t.arguments_json);
    }
    return good;
}
}  // namespace

std::string Session::record_to_aux(const TurnRecord& r) {
    if (!r.valid || !record_utf8(r)) return "";
    Value o = Value::object();
    o.set("v", int64_t(1));
    Value msgs = Value::array();
    for (const chat::Message& m : r.msgs) {
        Value mo = Value::object();
        mo.set("role", int64_t(m.role));
        Value ch = Value::array();
        for (const chat::Chunk& c : m.content) {
            Value co = Value::object();
            co.set("kind", int64_t(c.kind));
            co.set("text", c.text);
            co.set("width", int64_t(c.width));
            co.set("height", int64_t(c.height));
            co.set("closed", c.closed);
            ch.push(std::move(co));
        }
        mo.set("content", std::move(ch));
        mo.set("tool_calls", calls_json(m.tool_calls));
        mo.set("tool_call_id", m.tool_call_id);
        mo.set("prefix", m.prefix);
        msgs.push(std::move(mo));
    }
    o.set("msgs", std::move(msgs));
    o.set("effort", r.effort);
    o.set("json_schema", r.json_schema);
    o.set("tools_json", r.tools_json);
    o.set("prompt", ids_json(r.prompt));
    o.set("gen", ids_json(r.gen));
    o.set("has_think", r.has_think);
    o.set("reasoning", r.reasoning);
    o.set("content", r.content);
    o.set("tool_calls", calls_json(r.tool_calls));
    return json::dump(o);
}

bool Session::record_from_aux(const std::string& aux, TurnRecord* out) {
    if (aux.empty()) return false;
    Value o;
    if (!json::parse(aux, &o) || !o.is_object()) return false;
    int64_t v = 0;
    if (!int_from(o.find("v"), 1, 1, &v)) return false;
    TurnRecord r;
    const Value* msgs = o.find("msgs");
    if (!msgs || !msgs->is_array()) return false;
    for (const Value& mo : msgs->items()) {
        if (!mo.is_object()) return false;
        chat::Message m;
        int64_t role = 0;
        if (!int_from(mo.find("role"), 0, 3, &role)) return false;
        m.role = chat::Role(role);
        const Value* ch = mo.find("content");
        if (!ch || !ch->is_array()) return false;
        for (const Value& co : ch->items()) {
            chat::Chunk c;
            int64_t kind = 0, w = 0, h = 0;
            if (!co.is_object() || !int_from(co.find("kind"), 0, 2, &kind) || !str_from(co.find("text"), &c.text) ||
                !int_from(co.find("width"), 0, INT32_MAX, &w) || !int_from(co.find("height"), 0, INT32_MAX, &h))
                return false;
            const Value* cl = co.find("closed");
            if (!cl || !cl->is_bool()) return false;
            c.kind = chat::Chunk::Kind(kind);
            c.width = int(w);
            c.height = int(h);
            c.closed = cl->as_bool();
            m.content.push_back(std::move(c));
        }
        if (!calls_from(mo.find("tool_calls"), &m.tool_calls) || !str_from(mo.find("tool_call_id"), &m.tool_call_id)) return false;
        const Value* px = mo.find("prefix");
        if (!px || !px->is_bool()) return false;
        m.prefix = px->as_bool();
        r.msgs.push_back(std::move(m));
    }
    const Value* ht = o.find("has_think");
    if (!str_from(o.find("effort"), &r.effort) || !str_from(o.find("json_schema"), &r.json_schema) ||
        !str_from(o.find("tools_json"), &r.tools_json) || !ids_from(o.find("prompt"), &r.prompt) || !ids_from(o.find("gen"), &r.gen) ||
        !ht || !ht->is_bool() || !str_from(o.find("reasoning"), &r.reasoning) || !str_from(o.find("content"), &r.content) ||
        !calls_from(o.find("tool_calls"), &r.tool_calls))
        return false;
    r.has_think = ht->as_bool();
    r.valid = true;
    *out = std::move(r);
    return true;
}

Session::PersistReport Session::save_prefix(const char* trigger) {
    PersistReport rep;
    const Clock::time_point t0 = Clock::now();
    const int n = int(slots_.size());
    for (int k = 0; k < kMaxPersistSlots; ++k) {
        const std::string path = app::prefix_state_path(E_.o, k);
        std::string skip;
        const std::vector<int32_t>* C = nullptr;
        if (k >= n || !E_.m) {
            skip = "no slot";
        } else {
            C = k == active_ ? &E_.cached : &slots_[size_t(k)].cached;
            const std::vector<const float*>& emb = k == active_ ? E_.cached_emb : slots_[size_t(k)].cached_emb;
            if (C->empty()) skip = "empty";
            else if (E_.spec != "off") skip = "spec " + E_.spec;
            for (const float* e : emb)
                if (e && skip.empty()) skip = "embedding overrides";
        }
        if (!skip.empty()) {
            if (remove_prefix_state(path)) ++rep.removed;
            if (C && !C->empty())
                E_.log.emit(diag::Level::Info, "prefix_persist", diag::Json().str("action", "skip").str("trigger", trigger).i64("slot", k)
                                                                    .i64("tokens", int64_t(C->size())).str("reason", skip));
            continue;
        }
        app::PrefixSlot ps;
        ps.cached = *C;
        ps.snap = k == active_ ? E_.snap : slots_[size_t(k)].snap;
        {
            std::lock_guard<std::mutex> g(rec_mu_);
            if (size_t(k) < recs_.size()) ps.aux = record_to_aux(recs_[size_t(k)]);
        }
        const app::PrefixPersistResult r = app::save_prefix_state(E_, k, ps, path);
        E_.log.emit(r.ok ? diag::Level::Info : diag::Level::Warn, "prefix_persist",
                    diag::Json().str("action", "save").str("trigger", trigger).i64("slot", k).b("ok", r.ok).i64("tokens", r.tokens)
                        .i64("snap_tokens", r.snap_tokens).i64("mtp_rows", r.mtp_rows).u64("bytes", r.bytes).num("ms", r.ms)
                        .num("hash_ms", r.hash_ms).b("record", !ps.aux.empty()).str("path", r.path).str("error", r.error));
        if (r.ok) {
            ++rep.saved;
            rep.bytes += r.bytes;
            rep.tokens += r.tokens;
        } else if (remove_prefix_state(path)) {   // never leave an older state behind a failed save
            ++rep.removed;
        }
    }
    rep.ms = ms_between(t0, Clock::now());
    return rep;
}

Session::PersistReport Session::restore_prefix() {
    PersistReport rep;
    const Clock::time_point t0 = Clock::now();
    const int n = int(slots_.size());
    std::vector<std::pair<uint64_t, int>> order;   // (saved at, slot): LRU order of the restored slots
    for (int k = 0; k < kMaxPersistSlots; ++k) {
        const std::string path = app::prefix_state_path(E_.o, k);
        if (k >= n || !E_.m) {
            rep.removed += remove_prefix_temps(path);
            if (remove_prefix_state(path)) {
                ++rep.removed;
                ++rep.rejected;
                E_.log.emit(diag::Level::Warn, "prefix_persist", diag::Json().str("action", "reject").i64("slot", k)
                                                                    .str("error", "slot not loaded (model.slots)").str("path", path));
            }
            continue;
        }
        rep.removed += remove_prefix_temps(path);   // a writer killed before its rename
        app::PrefixSlot ps;
        const app::PrefixPersistResult r = app::load_prefix_state(E_, k, path, &ps);
        if (r.missing) continue;
        if (remove_prefix_state(path)) ++rep.removed;   // consumed: restored or rejected
        if (!r.ok) {
            ++rep.rejected;
            E_.log.emit(diag::Level::Warn, "prefix_persist", diag::Json().str("action", "reject").i64("slot", k).u64("bytes", r.bytes)
                                                                .num("ms", r.ms).str("error", r.error).str("path", path));
            continue;
        }
        TurnRecord rec;
        const bool has_rec = record_from_aux(ps.aux, &rec);
        Slot& sl = slots_[size_t(k)];
        if (k == active_) {
            E_.cached = std::move(ps.cached);
            E_.cached_emb.clear();
            E_.snap = std::move(ps.snap);
        } else {
            sl.cached = std::move(ps.cached);
            sl.cached_emb.clear();
            sl.snap = std::move(ps.snap);
        }
        sl.used_unix = int64_t(ps.created_unix_us / 1000000);
        order.emplace_back(ps.created_unix_us, k);
        if (has_rec) {
            std::lock_guard<std::mutex> g(rec_mu_);
            recs_[size_t(k)] = std::move(rec);
        }
        ++rep.restored;
        rep.bytes += r.bytes;
        rep.tokens += r.tokens;
        E_.log.emit(diag::Level::Info, "prefix_persist",
                    diag::Json().str("action", "restore").i64("slot", k).b("ok", true).i64("tokens", r.tokens).i64("snap_tokens", r.snap_tokens)
                        .i64("mtp_rows", r.mtp_rows).u64("bytes", r.bytes).num("ms", r.ms).num("hash_ms", r.hash_ms).b("record", has_rec)
                        .num("age_s", double(std::max<int64_t>(0, int64_t(std::time(nullptr)) - sl.used_unix))).str("path", path));
    }
    std::sort(order.begin(), order.end());
    for (const auto& o : order) slots_[size_t(o.second)].used = ++use_seq_;
    if (!order.empty()) {
        std::lock_guard<std::mutex> g(rec_mu_);
        mru_ = order.back().second;
    }
    rep.ms = ms_between(t0, Clock::now());
    return rep;
}

int Session::remove_prefix_files() {
    int removed = 0;
    for (int k = 0; k < kMaxPersistSlots; ++k) {
        const std::string path = app::prefix_state_path(E_.o, k);
        removed += (remove_prefix_state(path) ? 1 : 0) + remove_prefix_temps(path);
    }
    return removed;
}

}  // namespace server
}  // namespace nemo
