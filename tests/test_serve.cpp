// `nemo serve` unit tests (docs/design-gui-app.md P1 + P2). SYNTHETIC data only: the engine tests
// write a random mini-model + tekken.json (tests/orch_synth.hpp) under the scratch dir and
// never open weights/**, ~/Downloads/** or the real tekken.json / params.json / manifest.json.
//
//   json        round-trips, numbers, escapes / UTF-8, malformed input, depth limit, dump_python
//   sse         framing
//   textstream  UTF-8 assembly (split mid-codepoint), stop hold-back, [THINK] state machine
//   splice      reasoning.history = splice: matching, multi-turn chaining, negatives
//   openai      request mapping + response goldens + errors
//   config      flags > config > defaults, PUT tiers + validation
//   http        parser edge cases (chunked, 100-continue, limits, smuggling, pipelining), Conn
//   engine      prefix reuse B bitwise (rollback + prefill logits == fresh prefill logits),
//               Generator paths a / b / c, Session: usage, stop strings, cancel (decode and
//               prefill), regenerate == cold run, output channel cap
//   P2          pyjson (json.loads / json.dumps forms), tool goldens (OpenAI + Anthropic requests ->
//               template == mistral-common renders, tests/tool_goldens.hpp from tests/tool_oracle.py),
//               Anthropic mapper / errors / responses / SSE event sequences, the tool-call state
//               machine (+ malformed JSON), OpenAI tool_calls deltas, splice with tools, Session
//               multi-turn tool conversations on reuse path A
//   P4          config_p4 (model.advanced.* / slots / respect_dev_lock / idle keys: GUI default doc,
//               round trip, tiers, validation + cross rules, new flags, lock paths flag > env >
//               default), locks (server.lock flock contention / 0600 / stale takeover / release
//               only if ours; dev lockdir held / stale pid / signal cleanup), core_idle (Core on
//               the synthetic model: idle unload -> autoload -> timer restart, autoload off, timer
//               off, lazy, dev lock fail-fast + backoff), slots (2 KV slots: routing, paths a/b
//               across switches, bitwise equal to one-slot engines, LRU, reset), fuzz (request
//               parser + JSON / pyjson + API mappers on 6000 deterministic random / mutated inputs)
//
// usage: test_serve <scratch dir> [test name ...]     (tests/run_serve.sh passes build/serve/<tag>/unit)
#include <sys/socket.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "app/engine_host.hpp"
#include "core/chat_template.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/weights.hpp"
#include "orch_synth.hpp"
#include "server/api_anthropic.hpp"
#include "server/api_openai.hpp"
#include "server/config.hpp"
#include "server/core.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/locks.hpp"
#include "server/pyjson.hpp"
#include "server/session.hpp"
#include "server/sse.hpp"
#include "server/textstream.hpp"
#include "tokenizer/nemo_tokenizer.hpp"
#include "tool_goldens.hpp"

using namespace nemo;
using namespace nemo::server;
using json::Value;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                              \
    do {                                                                                                      \
        ++g_checks;                                                                                           \
        if (!(c)) { ++g_failed; std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); } \
    } while (0)
#define CHECK_EQ(a, b)                                                                                        \
    do {                                                                                                      \
        ++g_checks;                                                                                           \
        const auto va_ = (a);                                                                                 \
        const auto vb_ = (b);                                                                                 \
        if (!(va_ == vb_)) {                                                                                  \
            ++g_failed;                                                                                       \
            std::fprintf(stderr, "    CHECK FAILED %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);          \
        }                                                                                                     \
    } while (0)
#define CHECK_STR(a, b)                                                                                       \
    do {                                                                                                      \
        ++g_checks;                                                                                           \
        const std::string va_ = (a);                                                                          \
        const std::string vb_ = (b);                                                                          \
        if (va_ != vb_) {                                                                                     \
            ++g_failed;                                                                                       \
            std::fprintf(stderr, "    CHECK FAILED %s:%d: %s\n      got:  %s\n      want: %s\n", __FILE__,   \
                         __LINE__, #a, va_.c_str(), vb_.c_str());                                             \
        }                                                                                                     \
    } while (0)

static std::string g_dir;
static std::string model_dir() { return g_dir + "/model"; }

static Value P(const std::string& text) {
    Value v;
    std::string err;
    if (!json::parse(text, &v, &err)) std::fprintf(stderr, "    (test JSON did not parse: %s: %s)\n", err.c_str(), text.c_str());
    return v;
}

// =====================================================================================
// json
// =====================================================================================
static void test_json() {
    Value v;
    std::string err;
    CHECK(json::parse(R"({"a":1,"b":[true,false,null],"c":"x\u00e9\ud83d\ude00\n\"\\\/","d":-12.5e3,"e":{},"f":[]})", &v, &err));
    CHECK_STR(json::dump(v), "{\"a\":1,\"b\":[true,false,null],\"c\":\"x\xC3\xA9\xF0\x9F\x98\x80\\n\\\"\\\\/\",\"d\":-12500,\"e\":{},\"f\":[]}");
    Value back;
    CHECK(json::parse(json::dump(v), &back));
    CHECK(back == v);
    // whitespace everywhere
    CHECK(json::parse(" \t\r\n{ \"k\" : [ 1 , 2 ] } \n", &v));
    CHECK_STR(json::dump(v), "{\"k\":[1,2]}");
    // numbers
    CHECK(json::parse("9223372036854775807", &v) && v.is_int() && v.as_int() == INT64_MAX);
    CHECK(json::parse("-9223372036854775808", &v) && v.is_int() && v.as_int() == INT64_MIN);
    CHECK(json::parse("9223372036854775808", &v) && v.type() == Value::Type::Double);
    CHECK(json::parse("0.1", &v) && json::dump(v) == "0.1");
    CHECK(json::parse("1e300", &v) && json::dump(v) == "1e+300");
    CHECK(json::parse("-0", &v) && v.is_number());
    CHECK(json::parse("2.0", &v) && v.is_integral() && v.as_int() == 2);
    CHECK(json::parse("2.5", &v) && !v.is_integral());
    CHECK_STR(json::number(1.0 / 3.0), "0.3333333333333333");
    CHECK_STR(json::dump(Value(std::nan(""))), "null");
    // escapes on output
    CHECK_STR(json::quote(std::string("a\x01" "b\tc\"\\", 7)), "\"a\\u0001b\\tc\\\"\\\\\"");
    // lone surrogates -> U+FFFD; surrogate pair -> 4-byte UTF-8
    CHECK(json::parse(R"("\ud800x")", &v) && v.as_string() == "\xEF\xBF\xBDx");
    CHECK(json::parse(R"("\udc00")", &v) && v.as_string() == "\xEF\xBF\xBD");
    CHECK(json::parse(R"("\uD83D\uDE00")", &v) && v.as_string() == "\xF0\x9F\x98\x80");
    // invalid UTF-8 inside a value is replaced on output
    CHECK_STR(json::dump(Value(std::string("a\xFF" "b"))), "\"a\xEF\xBF\xBD" "b\"");
    CHECK_STR(json::dump(Value(std::string("\xE2\x82"))), "\"\xEF\xBF\xBD\"");            // one per maximal subpart
    CHECK_STR(json::sanitize_utf8("\xF0\x9F\x98" "a\xC0\xAF"), "\xEF\xBF\xBD" "a\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK_STR(json::sanitize_utf8("\xED\xA0\x80"), "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD");
    CHECK_STR(json::number(12500), "12500");
    CHECK_STR(json::number(-0.000001), "-0.000001");
    CHECK_STR(json::number(1e-7), "1e-7");
    CHECK_STR(json::number(1e21), "1e+21");
    CHECK_STR(json::number(123456789012345680000.0), "123456789012345680000");
    CHECK_STR(json::number(0.5), "0.5");
    CHECK(json::valid_utf8("\xE2\x82\xAC"));
    CHECK(!json::valid_utf8("\xC0\xAF"));          // overlong
    CHECK(!json::valid_utf8("\xED\xA0\x80"));      // UTF-16 surrogate encoded
    CHECK(!json::valid_utf8("\xF4\x90\x80\x80"));  // > U+10FFFF
    // malformed documents
    const char* bad[] = {"", " ", "{", "}", "[1,]", "{\"a\":1,}", "{'a':1}", "{a:1}", "01", "-01", "1.", ".5", "+1",
                         "NaN", "Infinity", "[1] x", "\"abc", "\"\\x\"", "\"a\tb\"", "\"a\nb\"", "tru", "nul", "[1 2]",
                         "{\"a\" 1}", "{\"a\":}", "\"\\u12\"", "\"\\u12G4\"", "[", "1e", "1e+", "--1", "{\"a\":1 \"b\":2}"};
    for (const char* b : bad) {
        const bool ok = json::parse(b, &v, &err);
        CHECK(!ok);
        if (ok) std::fprintf(stderr, "      accepted: %s\n", b);
    }
    // raw invalid UTF-8 in a document
    CHECK(!json::parse(std::string("\"a\xFF\""), &v));
    CHECK(!json::parse(std::string("\"\xC0\xAF\""), &v));
    CHECK(!json::parse(std::string("\"\xED\xA0\x80\""), &v));
    CHECK(!json::parse(std::string("[1]\0", 4), &v));
    // depth limit (64 nested containers allowed, 65 not)
    {
        std::string ok64 = std::string(64, '[') + std::string(64, ']');
        std::string bad65 = std::string(65, '[') + std::string(65, ']');
        CHECK(json::parse(ok64, &v));
        CHECK(!json::parse(bad65, &v, &err));
        CHECK(err.find("deep") != std::string::npos);
        std::string objs;
        for (int i = 0; i < 65; ++i) objs += "{\"a\":";
        objs += "1" + std::string(65, '}');
        CHECK(!json::parse(objs, &v));
        CHECK(!json::parse(std::string(100000, '['), &v));   // no recursion blow-up
    }
    // duplicate keys: the last wins
    CHECK(json::parse(R"({"a":1,"a":2})", &v) && v.find("a")->as_int() == 2);
    // build + mutate
    Value o = Value::object();
    o.set("x", 1);
    o.set("y", "s");
    o.set("x", 3);
    CHECK_STR(json::dump(o), "{\"x\":3,\"y\":\"s\"}");
    CHECK(o.erase("x") && !o.find("x"));
    // Python json.dumps form (template json_schema / settings)
    CHECK(json::parse(R"({"type":"object","properties":{"x":{"type":"number","minimum":1.5}},"n":[1,2],"t":true,"z":null,"u":"é"})", &v));
    CHECK_STR(json::dump_python(v), "{\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"number\", \"minimum\": 1.5}}, \"n\": [1, 2], \"t\": true, \"z\": null, \"u\": \"\xC3\xA9\"}");
    CHECK_STR(json::dump_python(Value(1.0)), "1.0");
    CHECK_STR(json::dump_python(Value(1e-05)), "1e-05");
    CHECK_STR(json::dump_python(Value(0.0001)), "0.0001");
    CHECK_STR(json::dump_python(Value(1e16)), "1e+16");
    CHECK_STR(json::dump_python(Value(1234567890123456.0)), "1234567890123456.0");
    CHECK_STR(json::dump_python(Value(0.1)), "0.1");
    CHECK_STR(json::dump_python(Value::array()), "[]");
    CHECK_STR(json::dump_python(Value::object()), "{}");
}

// =====================================================================================
// sse
// =====================================================================================
static void test_sse() {
    CHECK_STR(sse_data("{\"a\":1}"), "data: {\"a\":1}\n\n");
    CHECK_STR(sse_data("a\nb"), "data: a\ndata: b\n\n");
    CHECK_STR(sse_event("state", "{}"), "event: state\ndata: {}\n\n");
    CHECK_STR(sse_comment("prefill 1/2"), ": prefill 1/2\n\n");
    CHECK_STR(kSseDone, "data: [DONE]\n\n");
    // a JSON payload never contains a raw newline (dump escapes it), so one data line per frame
    Value v = Value::object();
    v.set("t", "a\nb");
    CHECK(sse_data(json::dump(v)).find("\ndata:") == std::string::npos);
    CHECK_STR(http::chunk("abc"), "3\r\nabc\r\n");
    CHECK_STR(http::chunk(""), "");
    CHECK_STR(http::chunk(std::string(17, 'x')), "11\r\n" + std::string(17, 'x') + "\r\n");
    CHECK_STR(http::kLastChunk, "0\r\n\r\n");
}

// =====================================================================================
// textstream
// =====================================================================================
static void test_textstream() {
    CHECK_EQ(utf8_incomplete_tail("abc"), size_t(0));
    CHECK_EQ(utf8_incomplete_tail("a\xE2\x82"), size_t(2));
    CHECK_EQ(utf8_incomplete_tail("a\xE2\x82\xAC"), size_t(0));
    CHECK_EQ(utf8_incomplete_tail("\xF0\x9F\x98"), size_t(3));
    CHECK_EQ(utf8_incomplete_tail("\xF0"), size_t(1));
    {
        Utf8Assembler a;
        CHECK_STR(a.push("x\xE2"), "x");
        CHECK_STR(a.push("\x82"), "");
        CHECK_STR(a.push("\xAC" "y"), "\xE2\x82\xAC" "y");
        CHECK(a.empty());
        CHECK_STR(a.push("\xF0\x9F"), "");
        CHECK_STR(a.flush(), "\xF0\x9F");   // incomplete at the end: released as is
        // a 4-byte character split over 4 tokens
        std::string got;
        for (char ch : std::string("\xF0\x9F\x98\x80")) got += a.push(std::string(1, ch));
        CHECK_STR(got, "\xF0\x9F\x98\x80");
    }
    {
        StopMatcher m({"END", "##"});
        CHECK_EQ(m.hold(), size_t(2));
        CHECK_STR(m.push("abcE"), "abc");     // "E" could start "END": held back
        CHECK_STR(m.push("N"), "");           // "EN" held back
        CHECK_STR(m.push("D tail"), "");      // match: nothing more
        CHECK(m.hit());
        CHECK_STR(m.matched(), "END");
        CHECK_STR(m.push("more"), "");
    }
    {
        StopMatcher m({"\xC3\xA9!"});         // "é!" (3 bytes): bound 2
        CHECK_EQ(m.hold(), size_t(2));
        CHECK_STR(m.push("ab\xC3\xA9"), "ab");   // "é" held
        CHECK_STR(m.push("x"), "\xC3\xA9x");     // no longer a stop prefix
        CHECK_STR(m.push("\xC3\xA9"), "");
        CHECK_STR(m.flush(), "\xC3\xA9");        // end of stream: released
        CHECK(!m.hit());
        StopMatcher sp({"</s>", "\n\n"});
        CHECK_STR(sp.push("a<"), "a");
        CHECK_STR(sp.push("/x\n"), "</x");
        CHECK_STR(sp.push("\n"), "");
        CHECK(sp.hit() && sp.matched() == "\n\n");
        StopMatcher none;
        CHECK_STR(none.push("abc"), "abc");
        StopMatcher early({"bc", "abcd"});
        CHECK_STR(early.push("xabcd"), "x");  // earliest match wins
        CHECK_STR(early.matched(), "abcd");
    }
    // OutputStream over a fake vocabulary
    const int32_t TH = 34, ETH = 35, EOSID = 2, CTL = 7;
    auto bytes = [](int32_t id) -> std::string {
        switch (id) {
            case 34: return "[THINK]";
            case 35: return "[/THINK]";
            case 7: return "[CTL]";
            case 100: return "Hel";
            case 101: return "lo";
            case 102: return "\xE2\x82";
            case 103: return "\xAC";
            case 104: return " wor";
            case 105: return "ld";
            case 106: return "\xFF";
            case 107: return "ST";
            case 108: return "OP";
        }
        return "?";
    };
    auto is_ctl = [](int32_t id) { return id == 7 || id == 2; };
    SpecialIds ids{TH, ETH, EOSID};
    {
        OutputStream os(OutputStream::Mode::Chat, ids, bytes, is_ctl, {});
        for (int32_t t : {TH, 100, 101, ETH, 102, 103, CTL, 104, 105}) CHECK(!os.feed(t));
        os.finish();
        CHECK_STR(os.reasoning(), "Hello");
        CHECK_STR(os.content(), "\xE2\x82\xAC world");
        CHECK_EQ(os.tokens(), int64_t(9));
        CHECK_EQ(os.reasoning_tokens(), int64_t(4));   // [THINK] Hel lo [/THINK]
        CHECK(os.saw_think() && !os.in_reasoning());
        const OutputStream::Delta d = os.take();
        CHECK_STR(d.reasoning, "Hello");
        CHECK_STR(d.content, "\xE2\x82\xAC world");
        CHECK(os.take().empty());
    }
    {   // deltas per token: the split character comes out whole, once
        OutputStream os(OutputStream::Mode::Chat, ids, bytes, is_ctl, {});
        std::vector<std::string> parts;
        for (int32_t t : {100, 102, 103, 101}) {
            os.feed(t);
            parts.push_back(os.take().content);
        }
        CHECK(parts.size() == 4 && parts[0] == "Hel" && parts[1].empty() && parts[2] == "\xE2\x82\xAC" && parts[3] == "lo");
    }
    {   // stop strings apply to content only, across tokens, never emitted
        OutputStream os(OutputStream::Mode::Chat, ids, bytes, is_ctl, {"STOP"});
        CHECK(!os.feed(TH));
        CHECK(!os.feed(107));   // "ST" in reasoning: no stop
        CHECK(!os.feed(108));
        CHECK(!os.feed(ETH));
        CHECK(!os.feed(100));
        CHECK(!os.feed(107));
        CHECK(os.feed(108));    // "STOP" completes
        CHECK(os.stopped());
        CHECK_STR(os.stop_matched(), "STOP");
        os.finish();
        CHECK_STR(os.reasoning(), "STOP");
        CHECK_STR(os.content(), "Hel");
        CHECK(os.feed(100));    // after a stop every feed reports it
    }
    {   // content before [THINK]: the content run is closed (hold-back released) first
        OutputStream os(OutputStream::Mode::Chat, ids, bytes, is_ctl, {"lZZ"});
        os.feed(100);
        CHECK_STR(os.take().content, "He");     // "l" could start "lZZ"
        os.feed(TH);
        CHECK_STR(os.take().content, "l");
        os.feed(101);
        os.finish();
        CHECK_STR(os.reasoning(), "lo");
        CHECK(os.in_reasoning());                // unclosed reasoning
    }
    {   // raw mode: one channel, [THINK] shown as text, control hidden, invalid bytes -> U+FFFD
        OutputStream os(OutputStream::Mode::Raw, ids, bytes, is_ctl, {});
        for (int32_t t : {TH, 100, ETH, CTL, 106}) os.feed(t);
        os.finish();
        CHECK_STR(os.content(), "[THINK]Hel[/THINK]\xEF\xBF\xBD");
        CHECK_EQ(os.reasoning_tokens(), int64_t(0));
    }
}

// =====================================================================================
// splice (reasoning.history = splice) on the synthetic tokenizer + template
// =====================================================================================
static std::vector<int32_t> enc(const NemoTokenizer& tok, const std::string& s) {
    std::vector<int32_t> out;
    for (uint32_t t : tok.encode(s)) out.push_back(int32_t(t));
    return out;
}
static std::vector<int32_t> plain(const chat::ChatTemplate& t, const std::vector<chat::Message>& m, const std::string& effort = "high",
                                  const std::string& tools_json = "") {
    chat::Request r;
    r.messages = m;
    r.reasoning_effort = effort;
    r.tools_json = tools_json;
    const chat::Encoded e = t.encode(r, true);
    return std::vector<int32_t>(e.ids.begin(), e.ids.end());
}
static bool starts_with(const std::vector<int32_t>& a, const std::vector<int32_t>& p) {
    return a.size() >= p.size() && std::equal(p.begin(), p.end(), a.begin());
}

static void test_splice() {
    NemoTokenizer tok(model_dir() + "/tekken.json");
    chat::TemplateConfig tc;
    tc.default_reasoning_effort = "high";
    tc.allowed_reasoning_efforts = {"low", "high", "max"};
    chat::ChatTemplate tmpl(tok, tc);
    const SpecialIds sid = special_ids(tok);
    CHECK(sid.think == 34 && sid.end_think == 35 && sid.eos == 2);
    const int32_t eos = sid.eos;

    using chat::Message;
    std::vector<Message> m1 = {Message::system("be brief"), Message::user("hi")};
    TurnRecord none;
    PromptBuild b1 = build_chat_prompt(tmpl, tok, m1, "high", "", true, none);
    CHECK(!b1.spliced && !b1.substituted);
    CHECK(b1.ids == plain(tmpl, m1));
    // the turn the server generated: [THINK] reasoning [/THINK] visible
    std::vector<int32_t> g1 = {sid.think};
    for (int32_t t : enc(tok, "think hard")) g1.push_back(t);
    g1.push_back(sid.end_think);
    for (int32_t t : enc(tok, "Hello there")) g1.push_back(t);
    TurnRecord r1;
    r1.valid = true;
    r1.msgs = m1;
    r1.effort = "high";
    r1.prompt = b1.ids;
    r1.gen = g1;
    r1.has_think = true;
    r1.reasoning = "think hard";
    r1.content = "Hello there";

    // turn 2: the client sends the visible text back without reasoning
    std::vector<Message> m2 = m1;
    m2.push_back(Message::assistant("Hello there"));
    m2.push_back(Message::user("more"));
    const std::vector<int32_t> p2 = plain(tmpl, m2);
    PromptBuild b2 = build_chat_prompt(tmpl, tok, m2, "high", "", true, r1);
    CHECK(b2.spliced && b2.substituted);
    std::vector<int32_t> want = b1.ids;
    want.insert(want.end(), g1.begin(), g1.end());
    CHECK(starts_with(b2.ids, want));
    CHECK(b2.ids.size() > want.size() && b2.ids[want.size()] == eos);
    {   // the rest is the template's own rendering after the assistant's </s>
        size_t e = b1.ids.size();
        while (p2[e] != eos) ++e;
        std::vector<int32_t> tail(p2.begin() + std::ptrdiff_t(e), p2.end());
        std::vector<int32_t> full = want;
        full.insert(full.end(), tail.begin(), tail.end());
        CHECK(b2.ids == full);
        CHECK(starts_with(p2, b1.ids));          // the encoding is prefix-stable
    }
    // turn 3 chains: the previous prompt was itself spliced
    std::vector<int32_t> g2 = {sid.think};
    for (int32_t t : enc(tok, "again")) g2.push_back(t);
    g2.push_back(sid.end_think);
    for (int32_t t : enc(tok, "Second")) g2.push_back(t);
    TurnRecord r2 = r1;
    r2.msgs = m2;
    r2.prompt = b2.ids;
    r2.gen = g2;
    r2.content = "Second";
    std::vector<Message> m3 = m2;
    m3.push_back(Message::assistant("Second"));
    m3.push_back(Message::user("third"));
    PromptBuild b3 = build_chat_prompt(tmpl, tok, m3, "high", "", true, r2);
    CHECK(b3.spliced);
    std::vector<int32_t> want3 = b2.ids;
    want3.insert(want3.end(), g2.begin(), g2.end());
    want3.push_back(eos);
    CHECK(starts_with(b3.ids, want3));
    // the server's reasoning of turn 1 is still in the prompt of turn 3
    CHECK(std::search(b3.ids.begin(), b3.ids.end(), g1.begin(), g1.end()) != b3.ids.end());

    // negatives: every mismatch falls back to the plain encoding
    auto same_as_plain = [&](const std::vector<Message>& m, const TurnRecord& r, const std::string& effort, bool splice) {
        const PromptBuild b = build_chat_prompt(tmpl, tok, m, effort, "", splice, r);
        return !b.spliced && !b.substituted && b.ids == plain(tmpl, m, effort);
    };
    CHECK(same_as_plain(m2, r1, "high", false));                     // history = verbatim
    CHECK(same_as_plain(m2, r1, "low", true));                       // other effort
    {
        std::vector<Message> m = m2;
        m[2] = Message::assistant("Hello there!");                     // edited reply
        CHECK(same_as_plain(m, r1, "high", true));
        m = m2;
        m[1] = Message::user("HI");                                    // other conversation, same reply text
        CHECK(same_as_plain(m, r1, "high", true));
        m = m2;
        m[2].content.insert(m[2].content.begin(), chat::Chunk::think("client reasoning"));   // client's own reasoning
        CHECK(same_as_plain(m, r1, "high", true));
        m = m1;
        m.push_back(Message::assistant("Hello there"));
        m.back().prefix = true;                                        // continuation, not a new turn
        CHECK(same_as_plain(m, r1, "high", true));
        m = m2;
        m.insert(m.begin(), Message::system("extra"));                 // history changed before the turn
        CHECK(same_as_plain(m, r1, "high", true));
        CHECK(same_as_plain(m2, TurnRecord{}, "high", true));          // nothing remembered
    }
    // a turn without reasoning still gets token-exact ids (substituted, not "spliced")
    {
        TurnRecord r = r1;
        r.gen = enc(tok, "Hello there");
        r.has_think = false;
        const PromptBuild b = build_chat_prompt(tmpl, tok, m2, "high", "", true, r);
        CHECK(!b.spliced);
        CHECK(b.ids == p2 || b.substituted);
        CHECK(starts_with(b.ids, b1.ids));
    }
    // template rule violations still throw (-> 400)
    bool threw = false;
    try {
        build_chat_prompt(tmpl, tok, {Message::assistant("x")}, "high", "", true, r1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    // canonical id rendering: specials are marked, text is not
    CHECK(canon_ids(tok, {sid.think}) != canon_ids(tok, enc(tok, "[THINK]")));
}

// =====================================================================================
// OpenAI request / response mapping
// =====================================================================================
static ApiError chat_err(const std::string& body, const GenDefaults& d = GenDefaults{}) {
    ChatPlan p;
    ApiError e;
    e.status = 0;
    if (parse_chat_request(P(body), d, &p, &e)) e.status = 0;
    return e;
}

static void test_openai() {
    GenDefaults d;
    ChatPlan p;
    ApiError e;
    CHECK(parse_chat_request(P(R"({"model":"gpt-4o","messages":[{"role":"system","content":"S"},{"role":"developer","content":"D"},
        {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
        {"role":"assistant","content":"R","reasoning_content":"why"},{"role":"assistant","content":""},
        {"role":"user","content":"q"}],
        "temperature":0.3,"top_p":0.9,"min_p":0.1,"seed":7,"max_completion_tokens":100,"stop":"END",
        "reasoning_effort":"medium","stream":true,"stream_options":{"include_usage":true},"top_k":5,"user":"u",
        "response_format":{"type":"json_object"},"tool_choice":"none","tools":[],"return_token_ids":true})"),
                             d, &p, &e));
    CHECK_STR(p.model, "gpt-4o");
    CHECK(p.stream && p.include_usage && p.return_ids);
    CHECK_EQ(p.messages.size(), size_t(5));   // the empty assistant message is dropped
    if (p.messages.size() == 5) {
        CHECK(p.messages[0].role == chat::Role::System && p.messages[1].role == chat::Role::System);
        CHECK(p.messages[2].role == chat::Role::User);
        std::string t;
        for (const auto& c : p.messages[2].content) t += c.text;
        CHECK_STR(t, "ab");
        CHECK(p.messages[3].role == chat::Role::Assistant && !p.messages[3].prefix);
        CHECK(p.messages[3].content.size() == 2 && p.messages[3].content[0].kind == chat::Chunk::Kind::Think &&
              p.messages[3].content[0].text == "why" && p.messages[3].content[1].text == "R");
    }
    CHECK_STR(p.effort, "high");
    CHECK_STR(p.json_schema, "{\"type\": \"object\"}");
    CHECK(std::fabs(p.s.sp.temperature - 0.3f) < 1e-7f && std::fabs(p.s.sp.top_p - 0.9f) < 1e-7f &&
          std::fabs(p.s.sp.min_p - 0.1f) < 1e-7f);
    CHECK(p.s.seed_set && p.s.seed == 7);
    CHECK_EQ(p.s.max_tokens, int64_t(100));
    CHECK(p.s.stop.size() == 1 && p.s.stop[0] == "END");
    auto has = [&](const std::string& k) { return std::find(p.ignored.begin(), p.ignored.end(), k) != p.ignored.end(); };
    CHECK(has("top_k") && has("user") && has("tool_choice"));
    // defaults
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}]})"), d, &p, &e));
    CHECK(!p.stream && p.s.max_tokens == 4096 && !p.s.seed_set && p.effort == "high" && p.ignored.empty());
    CHECK(std::fabs(p.s.sp.temperature - 1.0f) < 1e-7f && std::fabs(p.s.sp.min_p - 0.005f) < 1e-7f);
    // json_schema response format: the schema in Python json.dumps form
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema",
        "json_schema":{"name":"n","schema":{"type":"object","properties":{"a":{"type":"integer"}}}}}})"), d, &p, &e));
    CHECK_STR(p.json_schema, "{\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}}}");
    // trailing assistant message = prefix
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"The answer is"}]})"), d, &p, &e));
    CHECK(p.messages.back().prefix);
    // reasoning effort mapping
    const char* map[][2] = {{"none", "low"}, {"minimal", "low"}, {"low", "low"}, {"medium", "high"}, {"high", "high"},
                            {"xhigh", "max"}, {"max", "max"}};
    for (auto& m : map) {
        CHECK_STR(map_reasoning_effort(m[0]), m[1]);
        CHECK(parse_chat_request(P(std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"") + m[0] + "\"}"), d, &p, &e));
        CHECK_STR(p.effort, m[1]);
    }
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"reasoning":{"effort":"max"}})"), d, &p, &e));
    CHECK_STR(p.effort, "max");
    CHECK_STR(map_reasoning_effort("bogus"), "");
    // errors
    struct Bad {
        const char* body;
        int status;
        const char* code;
    };
    const Bad bads[] = {
        // P2: tools / tool_calls / tool messages are accepted (see test_openai_tools); legacy functions stay 400
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}]})", 0, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"functions":[{"name":"f"}]})", 400, "tools_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", 0, ""},
        {R"({"messages":[{"role":"tool","tool_call_id":"c","content":"r"}]})", 400, "invalid_tool_message"},
        {R"({"messages":[{"role":"user","content":"x"}],"n":2})", 400, "n_not_supported"},
        {R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}]})", 400, "unsupported_content"},
        {R"({"messages":[]})", 400, ""},
        {R"({})", 400, ""},
        {R"({"messages":"x"})", 400, ""},
        {R"({"messages":[{"role":"wizard","content":"x"}]})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"temperature":2.5})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"temperature":"hot"})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"top_p":0})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"seed":1.5})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"stop":["1","2","3","4","5","6","7","8","9"]})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"extreme"})", 400, ""},
        {R"({"messages":[{"role":"user","content":"x"}],"stream":"yes"})", 400, ""},
    };
    for (const Bad& b : bads) {
        const ApiError er = chat_err(b.body);
        CHECK_EQ(er.status, b.status);
        if (er.status != b.status) std::fprintf(stderr, "      body: %s\n", b.body);
        if (*b.code) CHECK_STR(er.code, b.code);
        CHECK(!er.message.empty() || er.status == 0);
    }
    // sampling policy force: the client's sampling fields are ignored (and reported)
    {
        GenDefaults f;
        f.force_sampling = true;
        f.temperature = 0.2;
        CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"temperature":1.5,"seed":3})"), f, &p, &e));
        CHECK(std::fabs(p.s.sp.temperature - 0.2f) < 1e-7f && !p.s.seed_set);
        CHECK(std::find(p.ignored.begin(), p.ignored.end(), "temperature") != p.ignored.end());
        GenDefaults fe;
        fe.force_effort = true;
        fe.effort = "low";
        CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"max"})"), fe, &p, &e));
        CHECK_STR(p.effort, "low");
    }
    // /v1/completions
    {
        CompletionPlan c;
        CHECK(parse_completion_request(P(R"({"prompt":"abc","max_tokens":3,"stream":true})"), d, &c, &e));
        CHECK(!c.has_ids && c.prompt == "abc" && c.s.max_tokens == 3 && c.stream);
        CHECK(parse_completion_request(P(R"({"prompt":[1,5,9]})"), d, &c, &e));
        CHECK(c.has_ids && c.prompt_ids == std::vector<int32_t>({1, 5, 9}));
        CHECK(parse_completion_request(P(R"({"prompt":[[1,5]]})"), d, &c, &e));
        CHECK(c.has_ids && c.prompt_ids == std::vector<int32_t>({1, 5}));
        CHECK(parse_completion_request(P(R"({"prompt":["only"]})"), d, &c, &e) && c.prompt == "only");
        CHECK(!parse_completion_request(P(R"({"prompt":["a","b"]})"), d, &c, &e));
        CHECK(!parse_completion_request(P(R"({"prompt":"a","echo":true})"), d, &c, &e));
        CHECK(!parse_completion_request(P(R"({"prompt":"a","best_of":2})"), d, &c, &e));
        CHECK(!parse_completion_request(P(R"({"prompt":"a","suffix":"z"})"), d, &c, &e));
        CHECK(!parse_completion_request(P(R"({"max_tokens":3})"), d, &c, &e));
        CHECK(!parse_completion_request(P(R"({"prompt":[-1]})"), d, &c, &e));
    }
    // response goldens
    CHECK_STR(json::dump(openai_error(api_error(400, "bad", "context_length_exceeded", "messages"))),
              R"({"error":{"message":"bad","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}})");
    CHECK_STR(json::dump(openai_error(api_error(429, "full", "rate_limit_exceeded"))),
              R"({"error":{"message":"full","type":"rate_limit_error","param":null,"code":"rate_limit_exceeded"}})");
    CHECK_STR(json::dump(openai_error(api_error(503, "nl", "model_not_loaded"))),
              R"({"error":{"message":"nl","type":"server_error","param":null,"code":"model_not_loaded"}})");
    Usage u;
    u.prompt = 10;
    u.completion = 5;
    u.cached = 3;
    u.reasoning = 2;
    CHECK_STR(json::dump(chat_completion_json("chatcmpl-1", 1766090000, "m", "Hi", "why", "stop", u)),
              R"({"id":"chatcmpl-1","object":"chat.completion","created":1766090000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hi","reasoning_content":"why"},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":2}}})");
    CHECK(json::dump(chat_completion_json("chatcmpl-1", 1, "m", "Hi", "", "length", u)).find("reasoning_content") == std::string::npos);
    Value delta = Value::object();
    delta.set("content", "Hello");
    CHECK_STR(json::dump(chat_chunk_json("chatcmpl-1", 1766090000, "nemochonk-nano", delta, "")),
              R"({"id":"chatcmpl-1","object":"chat.completion.chunk","created":1766090000,"model":"nemochonk-nano","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}]})");
    CHECK_STR(json::dump(chat_chunk_json("c", 1, "m", Value::object(), "stop")),
              R"({"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]})");
    CHECK_STR(json::dump(chat_usage_chunk_json("c", 1, "m", u)),
              R"({"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":3},"completion_tokens_details":{"reasoning_tokens":2}}})");
    const std::string tc = json::dump(text_completion_json("cmpl-1", 1, "m", "abc", "length", u));
    CHECK(tc.find(R"("object":"text_completion")") != std::string::npos && tc.find(R"("text":"abc")") != std::string::npos &&
          tc.find(R"("finish_reason":"length")") != std::string::npos && tc.find(R"("total_tokens":15)") != std::string::npos);
    const std::string tch = json::dump(text_chunk_json("cmpl-1", 1, "m", "x", ""));
    CHECK(tch.find(R"("finish_reason":null)") != std::string::npos && tch.find(R"("text":"x")") != std::string::npos);
    const Value ml = models_json({"nemochonk-nano", "nemo"}, 131072, 1766016000, "NemoChonk Nano 95B-A7B");
    CHECK_STR(json::dump(*ml.find("data")->items()[0].find("created_at")), "\"2025-12-18T00:00:00Z\"");
    CHECK_STR(ml.find("first_id")->as_string(), "nemochonk-nano");
    CHECK_STR(ml.find("last_id")->as_string(), "nemo");
    CHECK_EQ(ml.find("data")->items()[1].find("context_window")->as_int(), int64_t(131072));
    CHECK_EQ(random_alnum(24).size(), size_t(24));
    CHECK(random_alnum(24) != random_alnum(24));
}

// =====================================================================================
// config: flags > config file > serve defaults; PUT /admin/config tiers
// =====================================================================================
static void parse_args(std::vector<std::string> a, ServeConfig* c) {
    a.insert(a.begin(), {"nemo", "serve"});
    std::vector<char*> argv;
    for (auto& s : a) argv.push_back(&s[0]);
    parse_serve_args(int(argv.size()), argv.data(), c);
}

static void test_config() {
    ServeConfig c = serve_defaults();
    CHECK(c.eng.backend == "metal" && c.eng.ctx == 1048576 && c.port == 6366 && c.host == "127.0.0.1" && c.queue == 4);
    CHECK(c.gen.temperature == 1.0 && c.gen.top_p == 1.0 && c.gen.min_p == 0.005 && !c.gen.seed_set && c.gen.max_tokens == 4096);
    CHECK(c.gen.effort == "high" && c.history == "splice" && c.accept_any_model);
    CHECK(!c.arena_auto && c.eng.arena_size_policy == "auto-max" && c.eng.arena_mb == kArenaMaxMB);
    CHECK(c.eng.prefix_persist && c.eng.prefix_checkpoints == 4 && c.eng.prefix_spill);
    CHECK(c.known_model("gpt-4o"));   // accept_any_model_name (default on)
    {
        ServeConfig strict = c;
        strict.accept_any_model = false;
        CHECK(strict.known_model("nemochonk-nano") && strict.known_model("nemo") && strict.known_model("mistral-5-nano"));
        CHECK(!strict.known_model("gpt-4o"));
    }
    const std::string cfgp = g_dir + "/config.json";
    {
        std::ofstream f(cfgp);
        f << R"({"version":1,"network":{"port":7000,"queue_depth":2,"cors_origins":["http://localhost:3000"]},
                "model":{"weights_dir":"/tmp/w","backend":"cpu","ctx":4096,"arena_mb":8192,"chunk":32,"spec":"off","slots":1,
                         "advanced":{"io_threads":2}},
                "gen":{"temperature":0.5,"seed":42,"max_tokens_default":100,"stop":["###"]},
                "reasoning":{"default":"max","expose":"inline","history":"verbatim"},
                "tools":{"enabled":true},"future_section":{"x":1},"idle":{"minutes":30,"load_on_start":"lazy"}})";
    }
    parse_args({"--config", cfgp, "--port", "7001", "--temp", "0.7"}, &c);
    CHECK_EQ(c.port, 7001);                       // flag beats config
    CHECK_EQ(c.eng.ctx, int64_t(4096));           // config beats default
    CHECK(c.eng.backend == "cpu" && c.eng.weights_dir == "/tmp/w" && c.eng.chunk == 32 && c.eng.io_threads == 2);
    CHECK(!c.arena_auto && c.eng.arena_mb == 8192);
    CHECK(std::fabs(c.gen.temperature - 0.7) < 1e-9 && c.gen.seed_set && c.gen.seed == 42 && c.gen.max_tokens == 100);
    CHECK(c.gen.stop.size() == 1 && c.gen.effort == "max" && c.expose == "inline" && c.history == "verbatim");
    CHECK(c.queue == 2 && c.cors_origins.size() == 1 && c.idle_min == 30 && c.load_on_start == "lazy");
    CHECK(c.doc.find("future_section") != nullptr);   // unknown keys preserved
    // bad values in a config file are usage errors with the key named
    {
        std::ofstream f(cfgp);
        f << R"({"gen":{"temperature":9}})";
    }
    bool threw = false;
    try {
        parse_args({"--config", cfgp}, &c);
    } catch (const app::UsageError& e) {
        threw = std::string(e.what()).find("gen.temperature") != std::string::npos;
    }
    CHECK(threw);
    threw = false;
    try {
        parse_args({"--port", "70000"}, &c);
    } catch (const app::UsageError&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        parse_args({"--reasoning-history", "sometimes"}, &c);
    } catch (const app::UsageError&) {
        threw = true;
    }
    CHECK(threw);
    // common engine flags keep their chat names and semantics
    parse_args({"--weights-dir", "/x", "--backend", "cpu", "--ctx", "2048", "--arena-mb", "64", "--chunk", "16", "--spec", "off",
                "--max-tokens", "77", "--reasoning-effort", "low", "--queue", "0", "--host", "127.0.0.1", "--seed", "5"},
               &c);
    CHECK(c.eng.weights_dir == "/x" && c.eng.ctx == 2048 && c.eng.arena_mb == 64 && !c.arena_auto && c.eng.chunk == 16);
    CHECK(c.gen.max_tokens == 77 && c.gen.effort == "low" && c.queue == 0 && c.gen.seed_set && c.gen.seed == 5);
    // PUT tiers
    ServeConfig cur = serve_defaults(), next;
    ConfigReport r = put_config(P(R"({"gen":{"temperature":0.25},"model":{"ctx":8192},"network":{"port":7002,"queue_depth":3},
                                     "reasoning":{"default":"low"},"tools":{"enabled":false},"unknown":{"a":1}})"),
                                &cur, &next);
    auto in = [](const std::vector<std::string>& v, const char* k) { return std::find(v.begin(), v.end(), k) != v.end(); };
    CHECK(r.errors.empty());
    CHECK(in(r.applied, "gen.temperature") && in(r.applied, "network.queue_depth") && in(r.applied, "reasoning.default"));
    CHECK(in(r.needs_reload, "model.ctx"));
    CHECK(in(r.needs_restart, "network.port"));
    CHECK(std::fabs(cur.gen.temperature - 0.25) < 1e-12 && cur.queue == 3 && cur.gen.effort == "low");
    CHECK(cur.eng.ctx == 1048576 && next.eng.ctx == 8192 && cur.port == 6366);   // reload / restart fields wait
    const std::string rj = json::dump(r.to_json());
    CHECK(rj.find("\"applied\":[") == 1 && rj.find("\"needs_reload\":[\"model.ctx\"]") != std::string::npos);
    // validation: all errors reported, nothing applied
    ServeConfig before = cur;
    r = put_config(P(R"({"gen":{"temperature":5,"top_p":"x"},"model":{"slots":3},"network":{"queue_depth":-1}})"), &cur, &next);
    CHECK(r.errors.size() >= 4);
    CHECK(cur.gen.temperature == before.gen.temperature && cur.queue == before.queue);
    bool keyed = false;
    for (const auto& kv : r.errors) keyed |= kv.first == "gen.temperature";
    CHECK(keyed);
    const std::string ej = json::dump(r.to_json());
    CHECK(ej.find("\"errors\":[{\"key\":") != std::string::npos);
    // config_json never contains the API key
    cur.api_key = "sk-secret";
    CHECK(json::dump(config_json(cur)).find("sk-secret") == std::string::npos);
    CHECK_STR(expand_home("/abs"), "/abs");
    // "auto" is resolved by the engine at load (perf2-budget-exact): 8..24 GiB, 24 GiB when RAM is unknown
    CHECK(auto_arena_bytes(0, 0, 0, 0) == kArenaLegacyMaxBytes);
    CHECK(auto_arena_bytes(1ull << 30, 0, 0, 0) == (8ull << 30));
}

// =====================================================================================
// HTTP
// =====================================================================================
struct Parsed {
    int status = 0;   // 0 = ok
    bool done = false;
    size_t used = 0;
    http::Request rq;
};
static Parsed parse_http(const std::string& in, http::Limits lim = http::Limits{}, bool bytewise = false) {
    http::RequestParser p(lim);
    Parsed r;
    if (bytewise) {
        for (size_t i = 0; i < in.size() && !p.done() && !p.error(); ++i) r.used += p.feed(in.data() + i, 1);
    } else {
        r.used = p.feed(in.data(), in.size());
    }
    r.done = p.done();
    r.status = p.error() ? p.error_status() : 0;
    r.rq = p.request();
    return r;
}

static void test_http() {
    {
        const Parsed r = parse_http("GET /v1/models?a=1&b=x%20y+z HTTP/1.1\r\nHost: 127.0.0.1:6366\r\nX-Thing:  v  \r\n\r\n");
        CHECK(r.done && r.status == 0);
        CHECK(r.rq.method == "GET" && r.rq.path == "/v1/models" && r.rq.query == "a=1&b=x%20y+z" && r.rq.version == "HTTP/1.1");
        CHECK_STR(r.rq.query_param("b"), "x y z");
        CHECK_STR(r.rq.query_param("a"), "1");
        CHECK_STR(r.rq.query_param("c"), "");
        CHECK(r.rq.header("host") && *r.rq.header("host") == "127.0.0.1:6366");
        CHECK(r.rq.header("x-thing") && *r.rq.header("x-thing") == "v");
        CHECK(r.rq.keep_alive && !r.rq.expect_continue);
    }
    const std::string post = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 11\r\n\r\nhello world";
    for (bool bytewise : {false, true}) {
        const Parsed r = parse_http(post, http::Limits{}, bytewise);
        CHECK(r.done && r.status == 0 && r.rq.body == "hello world" && r.used == post.size());
    }
    // chunked with extensions and trailers, also byte by byte
    const std::string ch = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-T: 1\r\n\r\n";
    for (bool bytewise : {false, true}) {
        const Parsed r = parse_http(ch, http::Limits{}, bytewise);
        CHECK(r.done && r.status == 0 && r.rq.body == "hello world" && r.used == ch.size());
    }
    CHECK(parse_http("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nA\r\n0123456789\r\n0\r\n\r\n").rq.body == "0123456789");
    // Expect: 100-continue
    CHECK(parse_http("POST / HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 0\r\n\r\n").rq.expect_continue);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nHost: x\r\nExpect: something\r\nContent-Length: 0\r\n\r\n").status, 417);
    // keep-alive rules
    CHECK(!parse_http("GET / HTTP/1.0\r\n\r\n").rq.keep_alive);
    CHECK(parse_http("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n").rq.keep_alive);
    CHECK(!parse_http("GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").rq.keep_alive);
    // pipelining: one request at a time, the rest stays unconsumed
    {
        const std::string two = "GET /a HTTP/1.1\r\nHost: x\r\n\r\nGET /b HTTP/1.1\r\nHost: x\r\n\r\n";
        http::RequestParser p{http::Limits{}};
        const size_t n = p.feed(two.data(), two.size());
        CHECK(p.done() && p.request().path == "/a" && n == two.size() / 2);
        p.reset();
        const size_t n2 = p.feed(two.data() + n, two.size() - n);
        CHECK(p.done() && p.request().path == "/b" && n2 == two.size() - n);
    }
    // errors
    CHECK_EQ(parse_http("GARBAGE\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("GET / HTTP/2.0\r\n\r\n").status, 505);
    CHECK_EQ(parse_http("GET / HTTP/1.1\r\nHost: x\r\n  folded\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("GET / HTTP/1.1\r\nBad Header: x\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: 1x\r\n\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n").status, 501);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n").status, 400);
    CHECK_EQ(parse_http("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcX\r\n").status, 400);
    {
        http::Limits small;
        small.max_header = 1024;
        small.max_body = 10;
        CHECK_EQ(parse_http("GET / HTTP/1.1\r\nX: " + std::string(2000, 'a') + "\r\n\r\n", small).status, 431);
        CHECK_EQ(parse_http("GET / HTTP/1.1\r\nX: " + std::string(2000, 'a'), small).status, 431);   // before the end
        CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n", small).status, 413);
        CHECK_EQ(parse_http("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n12345678\r\n8\r\n12345678\r\n0\r\n\r\n", small).status, 413);
        CHECK_EQ(parse_http("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n0123456789", small).status, 0);
    }
    CHECK_EQ(parse_http("GET / HTTP/1.1\r\nX: " + std::string(70 * 1024, 'a') + "\r\n\r\n").status, 431);   // default 64 KB
    // incomplete: neither done nor an error
    {
        const Parsed r = parse_http("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab");
        CHECK(!r.done && r.status == 0);
    }
    // response heads
    CHECK_STR(http::head(200, {{"a", "b"}}, true, 5), "HTTP/1.1 200 OK\r\na: b\r\nConnection: keep-alive\r\nContent-Length: 5\r\n\r\n");
    CHECK_STR(http::head(404, {}, false, -1), "HTTP/1.1 404 Not Found\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n");
    CHECK_STR(http::reason_phrase(429), "Too Many Requests");
    CHECK_STR(http::reason_phrase(413), "Payload Too Large");
    CHECK(http::iequals("Content-Length", "content-length") && !http::iequals("a", "ab"));
    CHECK_STR(http::url_decode("a%2Fb%zz+c"), "a/b%zz c");

    // Conn over a socketpair: 100-continue is answered before the body is read
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        std::string got100;
        std::thread client([&] {
            const std::string h = "POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\nExpect: 100-continue\r\n\r\n";
            (void)!write(sv[1], h.data(), h.size());
            char buf[64];
            const ssize_t n = read(sv[1], buf, sizeof buf);
            if (n > 0) got100.assign(buf, size_t(n));
            (void)!write(sv[1], "abc", 3);
        });
        http::Conn c(sv[0]);
        http::Request rq;
        std::atomic<bool> stop{false};
        CHECK_EQ(c.read_request(rq, http::Limits{}, stop), int(http::Conn::kOk));
        client.join();
        CHECK_STR(got100, "HTTP/1.1 100 Continue\r\n\r\n");
        CHECK_STR(rq.body, "abc");
        CHECK(!c.peer_closed());
        ::close(sv[1]);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(c.peer_closed());
    }
    // incomplete request -> 408 after the read timeout; nothing sent -> closed
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        const std::string partial = "POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nab";
        (void)!write(sv[1], partial.data(), partial.size());
        http::Conn c(sv[0]);
        http::Request rq;
        std::atomic<bool> stop{false};
        http::Limits lim;
        lim.read_timeout_ms = 300;
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_EQ(c.read_request(rq, lim, stop), 408);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
        ::close(sv[1]);
        int sv2[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv2) == 0);
        http::Conn c2(sv2[0]);
        stop.store(true);   // server stopping, idle connection: closed without a response
        CHECK_EQ(c2.read_request(rq, lim, stop), int(http::Conn::kClosed));
        ::close(sv2[1]);
    }
    // two pipelined requests through one Conn
    {
        int sv[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        const std::string two = "GET /a HTTP/1.1\r\nHost: x\r\n\r\nPOST /b HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nok";
        (void)!write(sv[1], two.data(), two.size());
        http::Conn c(sv[0]);
        std::atomic<bool> stop{false};
        http::Request a, b;
        CHECK_EQ(c.read_request(a, http::Limits{}, stop), int(http::Conn::kOk));
        CHECK_EQ(c.read_request(b, http::Limits{}, stop), int(http::Conn::kOk));
        CHECK(a.path == "/a" && b.path == "/b" && b.body == "ok");
        ::close(sv[1]);
    }
}

// =====================================================================================
// engine: prefix reuse B bitwise + Session on the synthetic CPU model
// =====================================================================================
static std::vector<int32_t> ids_range(uint64_t seed, int n) {
    std::vector<int32_t> v;
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v.push_back(int32_t(1000 + (s >> 33) % 1048));   // plain (non-special) ranks
    }
    return v;
}
static std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

static void test_reuse_b_bitwise() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    EngineConfig cfg;
    cfg.n_slots = 1;
    cfg.capacity = 256;
    cfg.prefill_chunk = 16;
    cfg.arena_budget = 40ull * 16384;
    NemoModel m(ws, model_dir(), p, cfg);
    const std::vector<int32_t> P1 = ids_range(1, 40), ext = ids_range(2, 12), reply = ids_range(3, 7);
    const size_t V = size_t(m.vocab());
    // previous request: prefill + snapshot right after it, then its reply decoded into the slot
    const std::vector<float> l1 = m.prefill(P1, 0);
    m.snapshot_gdp(0);
    for (int32_t t : reply) m.decode_step(0, t);
    CHECK_EQ(m.pos(0), int64_t(P1.size() + reply.size()));
    // path B: roll back to the previous prompt and prefill the new rest
    m.truncate(0, int64_t(P1.size()));
    m.restore_gdp(0);
    CHECK_EQ(m.pos(0), int64_t(P1.size()));
    const std::vector<float> lb = m.prefill(ext, 0);
    std::vector<float> db;
    for (int32_t t : ids_range(4, 3)) {
        const std::vector<float>& l = m.decode_step(0, t);
        db.insert(db.end(), l.begin(), l.end());
    }
    // reference: a fresh full prefill of the same ids
    m.reset(0);
    const std::vector<float> lf = m.prefill(cat(P1, ext), 0);
    std::vector<float> df;
    for (int32_t t : ids_range(4, 3)) {
        const std::vector<float>& l = m.decode_step(0, t);
        df.insert(df.end(), l.begin(), l.end());
    }
    CHECK(lb.size() == V && lf.size() == V);
    CHECK(std::memcmp(lb.data(), lf.data(), V * sizeof(float)) == 0);           // bitwise
    CHECK(db.size() == df.size() && std::memcmp(db.data(), df.data(), db.size() * sizeof(float)) == 0);
    // regenerate (rest empty): the kept logits of the previous prefill == a fresh prefill
    m.reset(0);
    const std::vector<float> l1b = m.prefill(P1, 0);
    CHECK(std::memcmp(l1.data(), l1b.data(), V * sizeof(float)) == 0);
    // without the GDP restore the state differs (the test can see a broken rollback)
    m.reset(0);
    m.prefill(P1, 0);
    for (int32_t t : reply) m.decode_step(0, t);
    m.truncate(0, int64_t(P1.size()));
    const std::vector<float> lbad = m.prefill(ext, 0);
    CHECK(std::memcmp(lbad.data(), lf.data(), V * sizeof(float)) != 0);
}

static void init_engine(app::Engine& E, int64_t ctx = 256, int prefix_checkpoints = 0) {
    E.o.cmd = "serve";
    E.o.weights_dir = model_dir();
    E.o.backend = "cpu";
    E.o.ctx = ctx;
    E.o.prefix_checkpoints = prefix_checkpoints;
    E.o.arena_mb = 1;
    E.o.chunk = 16;
    E.o.arena_warm = false;
    E.o.warm_threads = 0;
    E.stop_pred = &Session::stop_predicate;
    app::load(E);
    E.prefix_rollback = E.spec == "off";
    E.token_level = diag::Level::Debug;
}

static std::shared_ptr<Job> mkjob(const std::vector<int32_t>& prompt, int64_t max_tokens, Api api = Api::Completion,
                                  std::vector<std::string> stop = {}, bool stream = false) {
    JobSpec s;
    s.id = "t";
    s.request_id = "req_t";
    s.api = api;
    s.stream = stream;
    s.prompt = prompt;
    s.sp.temperature = 0.f;   // greedy
    s.seed = 1;
    s.max_tokens = max_tokens;
    s.stop = std::move(stop);
    return std::make_shared<Job>(std::move(s));
}

static void test_session() {
    app::Engine E;
    init_engine(E);
    CHECK(E.m && E.tok && E.prefix_rollback);
    Session S(E);
    const std::vector<int32_t> P1 = cat({1}, ids_range(11, 30));
    // cold
    auto j1 = mkjob(P1, 6);
    S.run(*j1);
    const JobResult r1 = j1->result();
    CHECK(r1.ok && r1.finish == "length" && r1.path == 'c');
    CHECK(r1.usage.prompt == int64_t(P1.size()) && r1.usage.completion == 6 && r1.usage.cached == 0);
    CHECK_EQ(r1.gen.size(), size_t(6));
    CHECK_EQ(E.cached.size(), P1.size() + 5);   // the last sampled token is not forwarded
    // path A: strict extension of what the slot holds
    const std::vector<int32_t> P2 = cat(cat(P1, std::vector<int32_t>(r1.gen.begin(), r1.gen.end())), ids_range(12, 5));
    auto j2 = mkjob(P2, 4);
    S.run(*j2);
    CHECK(j2->result().ok && j2->result().path == 'a' && j2->result().usage.cached == int64_t(P1.size() + 5));
    // path B: extends the previous prompt (P2) but not its reply -> rollback to P2's snapshot
    const std::vector<int32_t> P3 = cat(P2, ids_range(13, 4));
    auto j3 = mkjob(P3, 5);
    S.run(*j3);
    CHECK(j3->result().ok && j3->result().path == 'b' && j3->result().usage.cached == int64_t(P2.size()));
    // again after P3's reply: rollback to P3's snapshot
    const std::vector<int32_t> P4 = cat(P3, ids_range(14, 6));
    auto j4 = mkjob(P4, 5);
    S.run(*j4);
    CHECK(j4->result().ok && j4->result().path == 'b' && j4->result().usage.cached == int64_t(P3.size()));
    // regenerate: the same prompt again -> rollback, the kept logits; greedy output identical
    auto j5 = mkjob(P4, 5);
    S.run(*j5);
    CHECK(j5->result().ok && j5->result().path == 'b' && j5->result().usage.cached == int64_t(P4.size()));
    CHECK(j5->result().gen == j4->result().gen);
    // ... and identical to a cold engine on the same prompt (bitwise logits -> same greedy ids)
    {
        app::Engine E2;
        init_engine(E2);
        Session S2(E2);
        auto c4 = mkjob(P4, 5);
        S2.run(*c4);
        CHECK(c4->result().ok && c4->result().path == 'c' && c4->result().gen == j4->result().gen);
        auto c3 = mkjob(P3, 5);
        S2.run(*c3);
        CHECK(c3->result().gen == j3->result().gen);
    }
    // unrelated prompt: reset
    auto j6 = mkjob(cat({1}, ids_range(15, 20)), 3);
    S.run(*j6);
    CHECK(j6->result().ok && j6->result().path == 'c' && j6->result().usage.cached == 0);

    // stop strings: cut before the match, finish "stop", the stop text not returned
    {
        auto full = mkjob(P1, 24);
        S.run(*full);
        const std::string T = full->result().content;
        std::string stop;
        for (size_t i = 1; i + 2 <= T.size() && stop.empty(); ++i)
            if (json::valid_utf8(T.substr(i, 2)) && T.substr(i, 2).find('\xEF') == std::string::npos) stop = T.substr(i, 2);
        if (!stop.empty()) {
            auto js = mkjob(P1, 24, Api::Completion, {stop});
            S.run(*js);
            const JobResult& rs = js->result();
            CHECK(rs.ok && rs.finish == "stop");
            CHECK_STR(rs.content, T.substr(0, T.find(stop)));
            CHECK(rs.usage.completion <= full->result().usage.completion);
        } else {
            std::fprintf(stderr, "    (stop-string check skipped: synthetic text has no 2-byte ASCII run)\n");
        }
    }
    // streaming deltas reassemble to the full text
    {
        auto js = mkjob(P1, 12, Api::Completion, {}, true);
        S.run(*js);
        bool done = false;
        std::string acc;
        for (const auto& d : js->wait(0, &done)) acc += d.reasoning + d.content;
        CHECK(done);
        CHECK_STR(acc, js->result().content);
    }
    // cancel before it runs
    {
        auto jc = mkjob(P1, 10);
        jc->request_cancel(Job::kAdmin);
        S.run(*jc);
        CHECK(!jc->result().ok && jc->result().cancelled && jc->result().error.code == "cancelled");
    }
    // cancel mid-decode (client gone): the slot stays consistent, the next request reuses it
    {
        auto jc = mkjob(P1, 200);
        std::thread t([&] { S.run(*jc); });
        while (!jc->done() && jc->generated.load() < 3) std::this_thread::sleep_for(std::chrono::microseconds(200));
        jc->request_cancel(Job::kClient);
        t.join();
        const JobResult& rc = jc->result();
        CHECK(rc.cancelled && rc.cancel_reason == Job::kClient && !rc.ok);
        CHECK(rc.gen.size() >= 3 && rc.gen.size() < 200);
        CHECK_EQ(E.cached.size(), P1.size() + rc.gen.size() - 1);
        CHECK_EQ(E.m->pos(0), int64_t(E.cached.size()));
        auto jn = mkjob(cat(E.cached, ids_range(16, 3)), 3);
        S.run(*jn);
        CHECK(jn->result().ok && jn->result().path == 'a');
    }
    // max_tokens re-clamped against the loaded context
    {
        auto jl = mkjob(P1, 100000);
        S.run(*jl);
        CHECK(jl->result().ok && jl->result().finish == "length");
        CHECK_EQ(jl->result().usage.completion, int64_t(256 - int64_t(P1.size()) - (kMaxDraft + 1)));
    }
    // prompt that does not fit -> 400 context_length_exceeded (no model work)
    {
        auto jo = mkjob(cat({1}, ids_range(17, 250)), 4);
        S.run(*jo);
        CHECK(!jo->result().ok && jo->result().error.status == 400 && jo->result().error.code == "context_length_exceeded");
    }
    // chat turn records only for clean chat turns
    {
        CHECK(!S.record().valid);
        auto jr = mkjob(P1, 4, Api::Chat);
        jr->spec.record_turn = true;
        jr->spec.msgs = {chat::Message::user("x")};
        jr->spec.effort = "high";
        S.run(*jr);
        const TurnRecord rec = S.record();
        CHECK(rec.valid && rec.prompt == P1 && rec.gen == jr->result().gen && rec.content == jr->result().content);
        S.clear_record();
        CHECK(!S.record().valid);
    }
    // the output channel is bounded: a reader that never drains is cancelled (overflow)
    {
        Job j(JobSpec{});
        j.spec.stream = true;
        OutputStream::Delta d;
        d.content.assign(600 * 1024, 'x');
        j.push(d);
        CHECK_EQ(j.cancel.load(), int(Job::kNone));
        j.push(d);
        CHECK_EQ(j.cancel.load(), int(Job::kOverflow));
        bool done = false;
        CHECK_EQ(j.wait(0, &done).size(), size_t(1));
        CHECK(!done);
    }
}

// cancel during prefill: the tracer stop hook interrupts at a forward boundary; the cached ids
// are cut to what the KV holds and the next request continues from there.
static void test_prefill_cancel() {
    app::Engine E;
    std::shared_ptr<Job> cur;
    std::atomic<int64_t> hits{0};
    int64_t at = 32;                  // the tracer copies the hook at load: one hook, these knobs
    int reason = Job::kClient;
    E.on_forward_end = [&](int, int64_t pos) {
        if (cur && pos >= at && cur->phase.load() == Job::kPrefill) {
            ++hits;
            cur->request_cancel(reason);
        }
    };
    init_engine(E);
    Session S(E);
    const std::vector<int32_t> P = cat({1}, ids_range(21, 120));
    cur = mkjob(P, 4);
    S.run(*cur);
    const JobResult& r = cur->result();
    CHECK(hits.load() >= 1);
    CHECK(r.cancelled && !r.ok);
    CHECK(E.cached.size() >= 32 && E.cached.size() < P.size());
    CHECK_EQ(int64_t(E.cached.size()), E.m->pos(0));
    CHECK(std::equal(E.cached.begin(), E.cached.end(), P.begin()));
    const size_t kept = E.cached.size();
    // perf-cancel-metrics: the result carries the prefill work done before the cancel (was zeros / "-")
    CHECK(r.cancel_reason == Job::kClient && std::string(r.cancel_phase) == "prefill");
    CHECK(r.error.code == "cancelled" && r.error.message == "generation cancelled");   // API text unchanged
    CHECK(r.usage.prompt == int64_t(P.size()) && r.usage.cached == 0 && r.usage.completion == 0);
    CHECK(r.path == 'c' && r.prefilled == int64_t(kept) && r.prefill_ms > 0 && r.prefill_tok_s > 0);
    CHECK(r.ttft_ms == 0 && r.decode_ms == 0);   // no token was produced
    CHECK(E.st.cancelled_prefills == 1 && E.st.cancelled_prefilled == int64_t(kept) && E.st.cancelled_prefill_us > 0);
    CHECK(E.st.prefilled == 0 && E.st.prefill_us == 0);   // completed-phase totals unchanged by the cancel
    cur.reset();
    auto again = mkjob(P, 4);
    S.run(*again);
    CHECK(again->result().ok && again->result().path == 'a' && again->result().usage.cached == int64_t(kept));
    CHECK(again->result().prefilled == int64_t(P.size() - kept));
    CHECK(E.st.prefilled == int64_t(P.size() - kept) && E.st.cancelled_prefills == 1);
    app::Engine E2;
    init_engine(E2);
    Session S2(E2);
    auto cold = mkjob(P, 4);
    S2.run(*cold);
    CHECK(cold->result().gen == again->result().gen);   // resumed prefill == cold prefill
    CHECK(cold->result().prefilled == int64_t(P.size()) && cold->result().usage.cached == 0);

    // admin cancel of a path-a prefill (extension of the cache): reuse + forwarded tokens reported,
    // the partial extension kept, the telemetry event names the reason; the retry continues from it
    std::vector<std::string> prefix_lines;
    E.log.set_sink([&](diag::Level, const char* ev, const std::string& l) {
        if (std::strcmp(ev, "prefix") == 0) prefix_lines.push_back(l);
    }, diag::Level::Info);
    const size_t held = E.cached.size();   // P + 3 generated (the last sampled one is not forwarded)
    const std::vector<int32_t> Q = cat(E.cached, ids_range(22, 90));
    at = int64_t(held) + 32;
    reason = Job::kAdmin;
    cur = mkjob(Q, 4);
    S.run(*cur);
    const JobResult ra = cur->result();
    CHECK(ra.cancelled && ra.cancel_reason == Job::kAdmin && std::string(ra.cancel_phase) == "prefill");
    CHECK(ra.path == 'a' && ra.usage.cached == int64_t(held) && ra.usage.prompt == int64_t(Q.size()));
    CHECK(ra.prefilled >= 32 && ra.prefilled == E.m->pos(0) - int64_t(held) && ra.prefill_ms > 0);
    CHECK_EQ(int64_t(E.cached.size()), E.m->pos(0));
    CHECK(std::equal(E.cached.begin(), E.cached.end(), Q.begin()));
    CHECK(E.st.cancelled_prefills == 2 && E.st.cancelled_prefilled == int64_t(kept) + ra.prefilled);
    CHECK(!prefix_lines.empty());
    const std::string pl = prefix_lines.empty() ? "" : prefix_lines.back();
    CHECK(pl.find("\"action\":\"cancelled_prefill\"") != std::string::npos && pl.find("\"reason\":\"admin\"") != std::string::npos);
    CHECK(pl.find("\"path\":\"a\"") != std::string::npos && pl.find("\"spec\":\"off\"") != std::string::npos);
    CHECK(pl.find("\"reused\":" + std::to_string(held) + ",") != std::string::npos);
    CHECK(pl.find("\"common\":" + std::to_string(held) + ",") != std::string::npos);
    CHECK(pl.find("\"tokens\":" + std::to_string(ra.prefilled) + ",") != std::string::npos);
    CHECK(pl.find("\"cached\":" + std::to_string(E.cached.size()) + ",") != std::string::npos);
    CHECK(pl.find("\"prompt_tokens\":" + std::to_string(Q.size()) + ",") != std::string::npos);
    const std::string ss = app::summary_json(E).text();
    CHECK(ss.find("\"cancelled_prefills\":2") != std::string::npos);
    CHECK(ss.find("\"cancelled_prefilled_tokens\":" + std::to_string(kept + size_t(ra.prefilled))) != std::string::npos);
    const size_t kept2 = E.cached.size();
    cur.reset();
    auto again2 = mkjob(Q, 4);
    S.run(*again2);
    CHECK(again2->result().ok && again2->result().path == 'a' && again2->result().usage.cached == int64_t(kept2));
    app::Engine E3;
    init_engine(E3);
    Session S3(E3);
    auto cold2 = mkjob(Q, 4);
    S3.run(*cold2);
    CHECK(cold2->result().gen == again2->result().gen);   // twice-resumed prefill == cold prefill
    // a different prompt after the cancel: reset (path c), common reported, output == cold
    auto other = mkjob(cat({1}, ids_range(23, 40)), 4);
    S.run(*other);
    CHECK(other->result().ok && other->result().path == 'c');
    E.log.set_sink(nullptr, diag::Level::Info);
}

// perf-cancel-metrics: cancel during an spec=auto prefill (AutoSession, MTP rows) keeps the
// partial slot state with KV / GDP / MTP rows aligned, reports the work done, and the next auto
// request reuses the kept prefix (path a) with the same transcript as a cold engine.
static void test_prefill_cancel_auto_metrics() {
    auto init_auto = [](app::Engine& E) {
        E.o.spec = "auto";
        init_engine(E);
    };
    app::Engine E;
    std::shared_ptr<Job> cur;
    int64_t at = 48;                  // the tracer copies the hook at load: one hook, these knobs
    int reason = Job::kClient;
    E.on_forward_end = [&](int, int64_t pos) {
        if (cur && pos >= at && cur->phase.load() == Job::kPrefill) cur->request_cancel(reason);
    };
    init_auto(E);
    CHECK(E.spec == "auto" && !E.prefix_rollback && E.m->has_mtp());
    std::vector<std::string> prefix_lines;
    E.log.set_sink([&](diag::Level, const char* ev, const std::string& l) {
        if (std::strcmp(ev, "prefix") == 0) prefix_lines.push_back(l);
    }, diag::Level::Info);
    Session S(E);
    const std::vector<int32_t> P = cat({1}, ids_range(24, 130));
    cur = mkjob(P, 6);
    S.run(*cur);
    const JobResult r = cur->result();
    CHECK(r.cancelled && r.cancel_reason == Job::kClient && std::string(r.cancel_phase) == "prefill");
    CHECK(r.path == 'c' && r.usage.prompt == int64_t(P.size()) && r.usage.cached == 0);
    const int64_t p = E.m->pos(0);
    CHECK(p >= 48 && p < int64_t(P.size()));
    CHECK(r.prefilled == p && r.prefill_ms > 0);
    // kept (was: reset_cache under auto): ids == what the KV holds, MTP rows aligned with the KV
    CHECK_EQ(int64_t(E.cached.size()), p);
    CHECK(std::equal(E.cached.begin(), E.cached.end(), P.begin()));
    CHECK_EQ(E.m->mtp_len(0), p);
    CHECK(E.cached_mtp.valid);
    CHECK(!E.snap.valid);
    CHECK(E.st.cancelled_prefills == 1 && E.st.cancelled_prefilled == p);
    const std::string pl = prefix_lines.empty() ? "" : prefix_lines.back();
    CHECK(pl.find("\"action\":\"cancelled_prefill\"") != std::string::npos && pl.find("\"spec\":\"auto\"") != std::string::npos);
    CHECK(pl.find("\"cached\":" + std::to_string(p) + ",") != std::string::npos);
    CHECK(pl.find("\"mtp_rows\":" + std::to_string(p)) != std::string::npos && pl.find("\"reason\":\"client\"") != std::string::npos);
    CHECK(pl.find("\"path\":\"c\"") != std::string::npos);
    cur.reset();
    // retry: the kept prefix + MTP rows are reused (path a); the transcript == a cold auto engine
    const size_t nprefix = prefix_lines.size();
    auto again = mkjob(P, 6);
    S.run(*again);
    CHECK(again->result().ok && again->result().path == 'a' && again->result().usage.cached == int64_t(p));
    CHECK(again->result().prefilled == int64_t(P.size()) - p);
    CHECK(prefix_lines.size() == nprefix);   // path a reuses silently (only rollbacks/resets log)
    app::Engine E2;
    init_auto(E2);
    Session S2(E2);
    auto cold = mkjob(P, 6);
    S2.run(*cold);
    CHECK(cold->result().ok && cold->result().gen == again->result().gen);
    // cancel again (admin), then an unrelated prompt: the partial state never corrupts the next run
    at = 32;
    reason = Job::kAdmin;
    cur = mkjob(P, 6);
    S.run(*cur);
    CHECK(cur->result().cancelled && cur->result().cancel_reason == Job::kAdmin);
    CHECK_EQ(E.m->mtp_len(0), E.m->pos(0));
    cur.reset();
    const std::vector<int32_t> O = cat({1}, ids_range(25, 60));
    auto other = mkjob(O, 6);
    S.run(*other);
    auto cold_o = mkjob(O, 6);
    S2.run(*cold_o);
    CHECK(other->result().ok && other->result().gen == cold_o->result().gen);
    CHECK(E.st.cancelled_prefills == 2);
    E.log.set_sink(nullptr, diag::Level::Info);
}

// Embedding overrides (vision merge) through Generator::start's reuse paths: the forwarded
// tail gets emb[reuse..] on path a (extension), b (rollback to the snapshot) and c (cold), and
// every reused state is bitwise the cold prefill with the same overrides. A different image at
// the same [IMG] ids must not reuse the cached rows (override identity, not ids alone).
static void test_generator_overrides() {
    app::Engine E;
    init_engine(E);   // serve-like: plain decoding, prefix_rollback (path b) on
    CHECK(E.m && E.prefix_rollback && E.spec == "off");
    NemoModel& m = *E.m;
    const size_t D = size_t(m.params().dim), V = size_t(m.vocab());
    const int K = 6;   // image rows
    auto rows_of = [&](uint64_t seed) {
        std::vector<float> r(size_t(K) * D);
        uint64_t s = seed * 0x9E3779B97F4A7C15ull + 7;
        for (float& x : r) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            x = float(int((s >> 40) % 2001) - 1000) * 1e-3f;   // embedding-scale values in [-1, 1]
        }
        return r;
    };
    const std::vector<float> img1 = rows_of(1), img2 = rows_of(2);
    const std::vector<int32_t> head = cat({1}, ids_range(31, 9));   // 10 text ids
    const std::vector<int32_t> img_ids(size_t(K), 1500);           // one id at every image position
    // overrides for `prompt`: img's rows at [at, at + K), null elsewhere
    auto rows_at = [&](const std::vector<int32_t>& prompt, const std::vector<float>& img, size_t at) {
        std::vector<const float*> e(prompt.size(), nullptr);
        for (int k = 0; k < K; ++k) e[at + size_t(k)] = img.data() + size_t(k) * D;
        return e;
    };
    app::Generator g(E);
    SamplerParams sp;
    sp.temperature = 0.f;
    g.set_sampling(sp, 1);
    auto same = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == V && b.size() == V && std::memcmp(a.data(), b.data(), V * sizeof(float)) == 0;
    };
    auto cold = [&](const std::vector<int32_t>& prompt, const std::vector<const float*>& emb) {
        E.reset_cache();
        g.start(prompt, emb);
        CHECK(g.last_path() == 'c' && g.last_reuse() == 0);
        return m.last_logits();
    };
    const std::vector<int32_t> P1 = cat(cat(head, img_ids), ids_range(32, 8));   // image inside
    const std::vector<int32_t> P2 = cat(P1, ids_range(33, 5));                    // extension
    const std::vector<int32_t> Q = cat(cat(head, img_ids), ids_range(34, 6));     // image after `head`
    const std::vector<const float*> e1 = rows_at(P1, img1, head.size()), e2 = rows_at(P2, img1, head.size()),
                                    e2b = rows_at(P2, img2, head.size()), eq = rows_at(Q, img1, head.size());
    // references (cold, overrides applied from 0)
    const std::vector<float> c_text = cold(P1, {});
    const std::vector<float> c1 = cold(P1, e1);
    CHECK(!same(c_text, c1));   // the overrides reach the forward
    const std::vector<float> c2 = cold(P2, e2), c2b = cold(P2, e2b), cq = cold(Q, eq);
    CHECK(!same(c2, c2b));

    // path a, tail without image rows: prefix (with the image) reused, emb[|P1|..] all null
    cold(P1, e1);
    g.start(P2, e2);
    CHECK(g.last_path() == 'a' && g.last_reuse() == P1.size());
    CHECK(same(m.last_logits(), c2));
    CHECK(E.cached_emb.size() == E.cached.size() && E.cached_emb == e2);
    // path a, the image rows in the tail: emb[|head|..] starts with the image
    cold(head, {});
    g.start(Q, eq);
    CHECK(g.last_path() == 'a' && g.last_reuse() == head.size());
    CHECK(same(m.last_logits(), cq));
    // a different image at the same ids: no reuse past the text head, then nothing to roll
    // back to (the snapshot's rows differ) -> cold, bitwise the cold reference
    cold(P1, e1);
    g.start(P2, e2b);
    CHECK(g.last_path() == 'c' && g.last_reuse() == 0);
    CHECK(same(m.last_logits(), c2b));
    // decoded tokens extend the overrides with nulls (cached_emb stays aligned with cached)
    cold(P1, e1);
    for (int i = 0; i < 3; ++i) g.step();
    CHECK(E.cached.size() == P1.size() + 3 && E.cached_emb.size() == E.cached.size());
    CHECK(E.cached_emb[P1.size()] == nullptr && E.cached_emb[head.size()] == img1.data());
    {
        const std::vector<int32_t> P3 = cat(E.cached, ids_range(35, 4));
        const std::vector<const float*> e3 = rows_at(P3, img1, head.size());
        g.start(P3, e3);
        CHECK(g.last_path() == 'a' && g.last_reuse() == P1.size() + 3);
    }
    // path b: the previous reply decoded into the slot; the next prompt diverges after the
    // snapshot (|P1|) -> truncate + restore_gdp + prefill emb[|P1|..]
    cold(P1, e1);
    for (int i = 0; i < 3; ++i) g.step();
    g.start(P2, e2);
    CHECK(g.last_path() == 'b' && g.last_reuse() == P1.size());
    CHECK(same(m.last_logits(), c2));
    // path b with the image rows in the re-prefilled tail: snapshot = text head only
    cold(head, {});
    for (int i = 0; i < 3; ++i) g.step();
    g.start(Q, eq);
    CHECK(g.last_path() == 'b' && g.last_reuse() == head.size());
    CHECK(same(m.last_logits(), cq));
    // path b refused when the snapshot's rows differ from the request's: cold instead
    cold(P1, e1);
    for (int i = 0; i < 3; ++i) g.step();
    g.start(P2, e2b);
    CHECK(g.last_path() == 'c' && g.last_reuse() == 0);
    CHECK(same(m.last_logits(), c2b));
    // misuse: overrides need one entry per token and plain decoding
    bool threw = false;
    try {
        g.start(P1, std::vector<const float*>(P1.size() - 1, nullptr));
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);
    E.spec = "lookup";
    threw = false;
    try {
        g.start(P1, e1);
    } catch (const std::logic_error&) {
        threw = true;
    }
    E.spec = "off";
    CHECK(threw);
    // text-only after an image conversation: the image positions do not match null -> no
    // reuse of the image rows; the result is the text-only cold reference
    cold(P1, e1);
    g.start(P1, {});
    CHECK(g.last_reuse() <= head.size());
    CHECK(same(m.last_logits(), c_text));
    E.reset_cache();
    CHECK(E.cached.empty() && E.cached_emb.empty() && !E.snap.valid);
}

// =====================================================================================
// --spec auto prefix reuse through Generator + Session (perf-prefix-auto)
// =====================================================================================
// serve + auto: load() gives the model the GDP prefix bank; path b follows server/core.cpp's rule.
static void init_engine_auto(app::Engine& E, int64_t ctx = 256, int prefix_checkpoints = 0) {
    E.o.spec = "auto";
    init_engine(E, ctx, prefix_checkpoints);
    E.prefix_rollback = E.spec == "off" || (E.spec == "auto" && E.m->prefix_snapshots());
}

static std::shared_ptr<Job> mkjob_sampled(const std::vector<int32_t>& prompt, int64_t max_tokens, uint64_t seed) {
    auto j = mkjob(prompt, max_tokens);
    j->spec.sp = SamplerParams{};   // temperature 1
    j->spec.seed = seed;
    return j;
}

// Paths a / b / c and regenerate under auto, each request's output == a cold auto engine's and
// (greedy) == a plain engine's on the same prompts; sampled requests deterministic per seed
// through a resume; cancel mid-decode keeps the slot resumable (parked MTP rows).
static void test_session_auto() {
    app::Engine E;
    init_engine_auto(E);
    CHECK(E.m && E.spec == "auto" && E.m->has_mtp() && E.m->prefix_snapshots() && E.prefix_rollback);
    Session S(E);
    const std::vector<int32_t> P1 = cat({1}, ids_range(11, 30));
    auto j1 = mkjob(P1, 6);
    S.run(*j1);
    const JobResult r1 = j1->result();
    CHECK(r1.ok && r1.path == 'c' && r1.usage.cached == 0 && r1.gen.size() == 6);
    // the slot holds the prompt + the forwarded reply (an auto step emits 1..n tokens: when the
    // last one overshoots max_tokens the slot holds more than the reply minus its last token)
    CHECK(E.cached.size() >= P1.size() + 5 && E.m->pos(0) == int64_t(E.cached.size()) && E.cached_mtp.valid);
    CHECK(std::equal(P1.begin(), P1.end(), E.cached.begin()) && E.snap.valid && E.snap.prefix_bank && E.snap.ids == P1);
    const size_t parked = E.cached_mtp.pend_tok.size();
    CHECK(E.m->mtp_len(0) + int64_t(parked) == int64_t(E.cached.size()) - 1);
    // path a: strict extension of what the slot holds (parked MTP rows appended first)
    const std::vector<int32_t> P2 = cat(E.cached, ids_range(12, 5));
    const size_t c1 = E.cached.size();
    auto j2 = mkjob(P2, 4);
    S.run(*j2);
    CHECK(j2->result().ok && j2->result().path == 'a' && j2->result().usage.cached == int64_t(c1));
    // path b: extends P2 but not its reply -> rollback to P2's prefix snapshot (verify ran since)
    const std::vector<int32_t> P3 = cat(P2, ids_range(13, 4));
    auto j3 = mkjob(P3, 5);
    S.run(*j3);
    CHECK(j3->result().ok && j3->result().path == 'b' && j3->result().usage.cached == int64_t(P2.size()));
    const std::vector<int32_t> P4 = cat(P3, ids_range(14, 6));
    auto j4 = mkjob(P4, 5);
    S.run(*j4);
    CHECK(j4->result().ok && j4->result().path == 'b' && j4->result().usage.cached == int64_t(P3.size()));
    // regenerate: same prompt -> rollback to its snapshot, kept logits; greedy output identical
    auto j5 = mkjob(P4, 5);
    S.run(*j5);
    CHECK(j5->result().ok && j5->result().path == 'b' && j5->result().usage.cached == int64_t(P4.size()));
    CHECK(j5->result().gen == j4->result().gen);
    // == a cold auto engine (bitwise state -> same greedy ids), == a plain engine (greedy identity)
    {
        app::Engine E2;
        init_engine_auto(E2);
        Session S2(E2);
        for (const auto& [P, j] : {std::make_pair(P4, j4), std::make_pair(P3, j3), std::make_pair(P2, j2), std::make_pair(P1, j1)}) {
            auto c = mkjob(P, int64_t(j->result().gen.size()));
            S2.run(*c);
            CHECK(c->result().ok && c->result().path == 'c' && c->result().gen == j->result().gen);
        }
        app::Engine E3;
        init_engine(E3);
        CHECK(E3.spec == "off");
        Session S3(E3);
        for (const auto& [P, j] : {std::make_pair(P1, j1), std::make_pair(P2, j2), std::make_pair(P3, j3), std::make_pair(P4, j4)}) {
            auto c = mkjob(P, int64_t(j->result().gen.size()));
            S3.run(*c);
            CHECK(c->result().ok && c->result().gen == j->result().gen);
        }
    }
    // sampled: a resumed request == the same request on a cold engine (same seed); seeds differ
    {
        const std::vector<int32_t> Q = cat(E.cached, ids_range(17, 4));
        auto js = mkjob_sampled(Q, 10, 99);
        S.run(*js);
        CHECK(js->result().ok && js->result().path == 'a');
        app::Engine E4;
        init_engine_auto(E4);
        Session S4(E4);
        auto cs = mkjob_sampled(Q, 10, 99), cd = mkjob_sampled(Q, 10, 100);
        S4.run(*cs);
        S4.run(*cd);
        CHECK(cs->result().path == 'c' && cs->result().gen == js->result().gen && cd->result().gen != cs->result().gen);
    }
    // unrelated prompt: reset
    auto j6 = mkjob(cat({1}, ids_range(15, 20)), 3);
    S.run(*j6);
    CHECK(j6->result().ok && j6->result().path == 'c' && j6->result().usage.cached == 0);
    // cancel mid-decode (client gone): the slot stays consistent and resumable
    {
        auto jc = mkjob(P1, 200);
        std::thread t([&] { S.run(*jc); });
        while (!jc->done() && jc->generated.load() < 3) std::this_thread::sleep_for(std::chrono::microseconds(200));
        jc->request_cancel(Job::kClient);
        t.join();
        const JobResult& rc = jc->result();
        CHECK(rc.cancelled && !rc.ok && rc.gen.size() >= 3 && rc.gen.size() < 200);
        CHECK_EQ(E.cached.size(), P1.size() + rc.gen.size() - 1);
        CHECK_EQ(E.m->pos(0), int64_t(E.cached.size()));
        CHECK(E.cached_mtp.valid && E.m->mtp_len(0) + int64_t(E.cached_mtp.pend_tok.size()) == int64_t(E.cached.size()) - 1);
        const std::vector<int32_t> N = cat(E.cached, ids_range(16, 3));
        auto jn = mkjob(N, 4);
        S.run(*jn);
        CHECK(jn->result().ok && jn->result().path == 'a' && jn->result().usage.cached == int64_t(N.size() - 3));
        app::Engine E5;
        init_engine_auto(E5);
        Session S5(E5);
        auto cn = mkjob(N, 4);
        S5.run(*cn);
        CHECK(cn->result().gen == jn->result().gen);
    }
    std::printf("    auto: c -> a (reuse %zu, %zu parked MTP rows) -> b -> b -> regenerate b; == cold auto, == plain greedy;\n"
                "    sampled resume == cold per seed; cancel mid-decode -> path a == cold\n",
                c1, parked);
}

// cancel during an auto prefill: the completed chunks (+ their MTP rows) stay cached and the
// next request continues from there (path a), == a cold run.
static void test_prefill_cancel_auto() {
    app::Engine E;
    std::shared_ptr<Job> cur;
    std::atomic<int64_t> hits{0};
    E.on_forward_end = [&](int, int64_t pos) {
        if (cur && pos >= 32 && cur->phase.load() == Job::kPrefill) {
            ++hits;
            cur->request_cancel(Job::kClient);
        }
    };
    init_engine_auto(E);
    Session S(E);
    const std::vector<int32_t> P = cat({1}, ids_range(21, 120));
    cur = mkjob(P, 4);
    S.run(*cur);
    const JobResult& r = cur->result();
    CHECK(hits.load() >= 1);
    CHECK(r.cancelled && !r.ok);
    CHECK(E.cached.size() >= 32 && E.cached.size() < P.size() && E.cached_mtp.valid);
    CHECK_EQ(int64_t(E.cached.size()), E.m->pos(0));
    CHECK(E.m->mtp_len(0) >= int64_t(E.cached.size()) - 1);
    CHECK(std::equal(E.cached.begin(), E.cached.end(), P.begin()));
    const size_t kept = E.cached.size();
    cur.reset();
    auto again = mkjob(P, 4);
    S.run(*again);
    CHECK(again->result().ok && again->result().path == 'a' && again->result().usage.cached == int64_t(kept));
    app::Engine E2;
    init_engine_auto(E2);
    Session S2(E2);
    auto cold = mkjob(P, 4);
    S2.run(*cold);
    CHECK(cold->result().gen == again->result().gen);   // resumed prefill == cold prefill
    std::printf("    auto prefill cancelled at %zu of %zu tokens; next request path a (reuse %zu) == cold\n", kept, P.size(), kept);
}

// Mode changes on one slot (Generator level; serve fixes the mode per load, this guards the
// state rules): auto never resumes a slot it did not fill (no MTP rows -> cold), plain reuses
// an auto slot (path a; path b from the auto snapshot via restore_prefix), mtp / lookup drop
// the cache. Every result is bitwise the cold start of the same mode.
static void test_generator_auto_modes() {
    app::Engine E;
    init_engine_auto(E);
    NemoModel& m = *E.m;
    const size_t V = size_t(m.vocab());
    app::Generator g(E);
    SamplerParams sp;
    sp.temperature = 0.f;
    g.set_sampling(sp, 1);
    auto same = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == V && b.size() == V && std::memcmp(a.data(), b.data(), V * sizeof(float)) == 0;
    };
    auto mode = [&](const char* md) {   // as load() derives them
        E.spec = md;
        E.mtp_on = E.spec != "off";
    };
    auto cold = [&](const char* md, const std::vector<int32_t>& prompt) {
        mode(md);
        E.reset_cache();
        g.start(prompt);
        CHECK(g.last_path() == 'c' && g.last_reuse() == 0);
        return m.last_logits();
    };
    const std::vector<int32_t> P1 = cat({1}, ids_range(51, 20));
    // plain -> auto: the slot has no MTP rows for its prefix -> auto starts cold
    cold("off", P1);
    for (int i = 0; i < 3; ++i) g.step();
    CHECK(!E.cached_mtp.valid && E.cached.size() == P1.size() + 3);
    const std::vector<int32_t> A = cat(E.cached, ids_range(52, 6));
    mode("auto");
    g.start(A);
    CHECK(g.last_path() == 'c' && g.last_reuse() == 0);
    const std::vector<float> la = m.last_logits();
    CHECK(same(la, cold("auto", A)));
    // auto -> plain, path a: target state is mode-independent
    cold("auto", P1);
    for (int i = 0; i < 4; ++i) g.step();
    CHECK(E.cached_mtp.valid && E.snap.prefix_bank);
    const std::vector<int32_t> B = cat(E.cached, ids_range(53, 5));
    mode("off");
    g.start(B);
    CHECK(g.last_path() == 'a' && g.last_reuse() == B.size() - 5 && !E.cached_mtp.valid);
    const std::vector<float> lb = m.last_logits();
    CHECK(same(lb, cold("off", B)));
    // ... and plain path b from the auto snapshot (prefix bank: the verify scratch is stale)
    cold("auto", P1);
    for (int i = 0; i < 4; ++i) g.step();
    const std::vector<int32_t> C = cat(P1, ids_range(54, 7));
    mode("off");
    g.start(C);
    CHECK(g.last_path() == 'b' && g.last_reuse() == P1.size() && !E.snap.prefix_bank);
    const std::vector<float> lc = m.last_logits();
    CHECK(same(lc, cold("off", C)));
    // after a plain start auto cannot resume (no MTP rows past the snapshot) -> cold
    mode("auto");
    g.start(cat(E.cached, ids_range(55, 3)));
    CHECK(g.last_path() == 'c');
    // auto path b, then a lookup session: the cache is dropped (lookup resets the slot)
    cold("auto", P1);
    for (int i = 0; i < 2; ++i) g.step();
    g.start(cat(P1, ids_range(56, 4)));
    CHECK(g.last_path() == 'b' && g.last_reuse() == P1.size());
    mode("lookup");
    g.start(P1);
    CHECK(E.cached.empty() && !E.snap.valid && !E.cached_mtp.valid);
    mode("off");
    g.start(cat(P1, ids_range(57, 2)));
    CHECK(g.last_path() == 'c');   // before: a stale `cached` let plain "reuse" a slot lookup had reset
    mode("auto");
    E.reset_cache();
    CHECK(E.cached.empty() && !E.snap.valid && !E.cached_mtp.valid && E.cached_mtp.pend_tok.empty());
    std::printf("    plain->auto cold, auto->plain a/b (restore_prefix) == cold plain, lookup drops the cache\n");
}

// Two slots under auto: each slot's cached / snapshot / parked MTP rows travel with it.
static void test_slots_auto() {
    const std::vector<int32_t> A1 = cat({1}, ids_range(61, 24));
    const std::vector<int32_t> B1 = cat({1}, ids_range(62, 20));
    app::Engine E;
    E.n_slots = 2;
    init_engine_auto(E);
    Session S(E);
    S.reset_slots(2);
    auto a1 = mkjob(A1, 6);
    S.run(*a1);
    CHECK(a1->result().ok && a1->result().slot == 0 && a1->result().path == 'c');
    const std::vector<int32_t> C0 = E.cached;   // slot 0's prefix, read while it is active
    const size_t parked0 = E.cached_mtp.pend_tok.size();
    auto b1 = mkjob(B1, 6);
    S.run(*b1);
    CHECK(b1->result().ok && b1->result().slot == 1 && b1->result().path == 'c' && E.slot == 1);
    const std::vector<int32_t> A2 = cat(C0, ids_range(63, 5));
    CHECK(S.route(A2) == 0);
    auto a2 = mkjob(A2, 5);
    S.run(*a2);
    CHECK(a2->result().ok && a2->result().slot == 0 && a2->result().path == 'a' && a2->result().usage.cached == int64_t(C0.size()));
    const std::vector<int32_t> B2 = cat(B1, ids_range(64, 3));   // path b in slot 1 (its own snapshot)
    auto b2 = mkjob(B2, 5);
    S.run(*b2);
    CHECK(b2->result().ok && b2->result().slot == 1 && b2->result().path == 'b' && b2->result().usage.cached == int64_t(B1.size()));
    app::Engine Ea;
    init_engine_auto(Ea);
    Session Sa(Ea);
    auto x1 = mkjob(A1, 6), x2 = mkjob(A2, 5);
    Sa.run(*x1);
    Sa.run(*x2);
    CHECK(x2->result().path == 'a' && x1->result().gen == a1->result().gen && x2->result().gen == a2->result().gen);
    auto y2 = mkjob(B2, 5);
    Sa.run(*y2);
    CHECK(y2->result().gen == b2->result().gen);
    std::printf("    two slots under auto: slot 0 path a after slot 1 ran (%zu parked MTP rows moved with it), slot 1 path b\n", parked0);
}

// =====================================================================================
// P2: tool calling + the Anthropic Messages API
// =====================================================================================
// The tools of tests/tool_oracle.py (READ_FILE, GREP, NOARGS) in OpenAI and Anthropic form.
static const std::string kReadFileOA =
    R"({"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to read"}},"required":["path"]}}})";
static const std::string kGrepOA =
    R"({"function":{"parameters":{"required":["pattern"],"type":"object","properties":{"pattern":{"type":"string"},"max":{"type":"number","default":1.0,"maximum":1e+16},"flags":{"type":"array","items":{"enum":["i","m"]}}}},"strict":true,"name":"grep","description":"Grep \u2014 fast\nsearch"},"type":"function"})";
static const std::string kNowOA = R"({"type":"function","function":{"name":"now"}})";
static const std::string kReadFileA =
    R"({"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string","description":"Path to read"}},"required":["path"]}})";
static const std::string kGrepA =
    R"({"name":"grep","description":"Grep \u2014 fast\nsearch","cache_control":{"type":"ephemeral"},"input_schema":{"required":["pattern"],"type":"object","properties":{"pattern":{"type":"string"},"max":{"type":"number","default":1.0,"maximum":1e+16},"flags":{"type":"array","items":{"enum":["i","m"]}}}}})";
static const std::string kNowA = R"({"name":"now","input_schema":{}})";

static const char* golden_render(const char* name) {
    for (const ToolGolden& g : kToolGoldens)
        if (std::strcmp(g.name, name) == 0) return g.render;
    return "<no such golden>";
}

static std::string render_of(const chat::ChatTemplate& t, const std::vector<chat::Message>& msgs, const std::string& effort,
                             const std::string& tools_json, const std::string& schema = "") {
    chat::Request r;
    r.messages = msgs;
    r.reasoning_effort = effort;
    r.tools_json = tools_json;
    r.json_schema = schema;
    try {
        return t.render(t.encode(r, true).ids);
    } catch (const std::exception& e) {
        return std::string("EXCEPTION: ") + e.what();
    }
}

static bool has_item(const std::vector<std::string>& v, const std::string& k) { return std::find(v.begin(), v.end(), k) != v.end(); }

// ---- pyjson: Python json.loads / json.dumps forms ----------------------------------------
static void test_pyjson() {
    Value v;
    // integers beyond int64 keep every digit (Python int), in both parsers
    CHECK(json::parse_python("123456789012345678901234", &v) && v.type() == Value::Type::Double);
    CHECK_STR(v.big_int_literal(), "123456789012345678901234");
    CHECK_STR(json::dump_python(v), "123456789012345678901234");
    CHECK(json::parse("[-98765432109876543210,9223372036854775807,-9223372036854775808]", &v));
    CHECK_STR(json::dump_python(v), "[-98765432109876543210, 9223372036854775807, -9223372036854775808]");
    CHECK(json::parse("1.5", &v) && v.big_int_literal().empty());
    // float forms: Python repr
    const char* nums[][2] = {{"1E2", "100.0"}, {"-0.0", "-0.0"}, {"-0", "0"},   {"1e-7", "1e-07"},  {"0.1", "0.1"},
                             {"1.5e300", "1.5e+300"}, {"2.50", "2.5"}, {"1e16", "1e+16"}, {"10", "10"}, {"1.0", "1.0"}};
    for (auto& n : nums) {
        CHECK(json::parse_python(n[0], &v));
        CHECK_STR(json::dump_python(v), n[1]);
    }
    // json.loads extras: NaN / Infinity literals, overflow to infinity
    const char* lits[][2] = {{"NaN", "NaN"}, {"Infinity", "Infinity"}, {"-Infinity", "-Infinity"}, {"1e400", "Infinity"},
                             {"-1e400", "-Infinity"}, {"[NaN, -Infinity]", "[NaN, -Infinity]"}};
    for (auto& l : lits) {
        CHECK(json::parse_python(l[0], &v));
        CHECK_STR(json::dump_python(v), l[1]);
    }
    CHECK(!json::parse("NaN", &v) && !json::parse("-Infinity", &v) && !json::parse("[Infinity]", &v));   // strict: still rejected
    CHECK(!json::parse_python("nan", &v) && !json::parse_python("+Infinity", &v) && !json::parse_python("Inf", &v));
    // CPython's int digit limit (4300)
    CHECK(json::parse_python(std::string(4300, '7'), &v));
    CHECK(!json::parse_python(std::string(4301, '7'), &v));
    CHECK(json::parse_python("1" + std::string(5000, '0') + ".5", &v));   // a float: no digit limit (-> inf)
    // duplicate keys collapse like a dict: first position, last value (nested too)
    CHECK(json::parse_python(R"({"a":1,"b":{"x":1,"x":[2]},"a":{"y":true}})", &v));
    CHECK_STR(json::dump_python(v), R"({"a": {"y": true}, "b": {"x": [2]}})");
    // escapes: \t \" \\ and other C0 as \u00XX; U+2028 and non-ASCII raw (ensure_ascii=False)
    CHECK_STR(json::dump_python(Value(std::string("\t\x01\xE2\x80\xA8\"/\\\xC3\xA9"))), "\"\\t\\u0001\xE2\x80\xA8\\\"/\\\\\xC3\xA9\"");

    // tool-call arguments (MC _normalize_json_content + _parse_json_content)
    CHECK_STR(py_arguments(std::string_view("")), "{}");
    CHECK_STR(py_arguments(std::string_view("{}")), "{}");
    CHECK_STR(py_arguments(std::string_view(R"({"path":"a.txt","n":[1,2.0]})")), R"({"path": "a.txt", "n": [1, 2.0]})");
    CHECK_STR(py_arguments(std::string_view(" [1,2] ")), "[1, 2]");
    CHECK_STR(py_arguments(std::string_view("\"s\"")), "\"s\"");
    CHECK_STR(py_arguments(std::string_view("not json")), "\"not json\"");      // stays a string, dumped as one
    CHECK_STR(py_arguments(std::string_view("  ")), "\"  \"");
    CHECK_STR(py_arguments(std::string_view("{\"a\":1} x")), "\"{\\\"a\\\":1} x\"");
    CHECK_STR(py_arguments(std::string_view("{\"a\":NaN}")), "{\"a\": NaN}");
    CHECK_STR(py_arguments(Value()), "{}");
    CHECK_STR(py_arguments(P(R"({"b":1,"a":{"c":null}})")), R"({"b": 1, "a": {"c": null}})");
    CHECK_STR(py_arguments(Value(std::string("{\"a\":1}"))), "{\"a\": 1}");   // an OpenAI arguments string
    CHECK_STR(py_arguments(Value(std::string(""))), "{}");
    std::string out = "keep";
    CHECK(!py_canonical("{bad", &out) && out == "keep");
    CHECK(py_canonical(" {\"x\" : -0.0} ", &out) && out == "{\"x\": -0.0}");

    // the [AVAILABLE_TOOLS] payload (golden from the oracle)
    CHECK_STR(py_tools_json({}), "");
    std::vector<ToolDef> three(3);
    three[0].name = "read_file";
    three[0].description = "Read a file";
    three[0].parameters = P(R"({"type":"object","properties":{"path":{"type":"string","description":"Path to read"}},"required":["path"]})");
    three[1].name = "grep";
    three[1].description = "Grep \xE2\x80\x94 fast\nsearch";
    three[1].parameters = P(R"({"required":["pattern"],"type":"object","properties":{"pattern":{"type":"string"},"max":{"type":"number","default":1.0,"maximum":1e+16},"flags":{"type":"array","items":{"enum":["i","m"]}}}})");
    three[2].name = "now";   // description / parameters absent -> "" / {}
    CHECK_STR(py_tools_json(three), kToolsJsonThree);
    // ... and the same list through both request mappers
    GenDefaults d;
    ChatPlan cp;
    ApiError e;
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + kReadFileOA + "," + kGrepOA + "," + kNowOA + "]}"),
                             d, &cp, &e));
    CHECK_STR(cp.tools_json, kToolsJsonThree);
    CHECK_EQ(cp.n_tools, 3);
    CHECK(has_item(cp.ignored, "strict"));
    MessagesPlan mp;
    CHECK(parse_messages_request(P(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"tools":[)" + kReadFileA + "," + kGrepA + "," +
                                   kNowA + R"(,{"type":"web_search_20250305","name":"web_search","max_uses":5}]})"),
                                 d, false, &mp, &e));
    CHECK_STR(mp.tools_json, kToolsJsonThree);
    CHECK_EQ(mp.n_tools, 3);
    CHECK(has_item(mp.ignored, "tools:web_search_20250305") && has_item(mp.ignored, "cache_control"));
}

// ---- golden renders: OpenAI + Anthropic requests -> template == mistral-common -------------
static void test_tool_goldens() {
    NemoTokenizer tok(model_dir() + "/tekken.json");
    chat::TemplateConfig tc;
    tc.default_reasoning_effort = "high";
    tc.allowed_reasoning_efforts = {"low", "high", "max"};
    chat::ChatTemplate tmpl(tok, tc);
    GenDefaults d;
    int n = 0;
    for (const ToolGolden& g : kToolGoldens) {
        ChatPlan p;
        ApiError e;
        const bool ok = parse_chat_request(P(g.request), d, &p, &e);
        CHECK(ok);
        if (!ok) {
            std::fprintf(stderr, "      %s: %s\n", g.name, e.message.c_str());
            continue;
        }
        const std::string got = render_of(tmpl, p.messages, p.effort, p.tools_json, p.json_schema);
        CHECK_STR(got, g.render);
        if (got != g.render) std::fprintf(stderr, "      (golden %s)\n", g.name);
        // the server's prompt builder (no record) renders the same ids
        const PromptBuild b = build_chat_prompt(tmpl, tok, p.messages, p.effort, p.json_schema, true, TurnRecord{}, p.tools_json);
        CHECK_STR(tmpl.render(std::vector<uint32_t>(b.ids.begin(), b.ids.end())), g.render);
        ++n;
    }
    CHECK_EQ(n, int(sizeof kToolGoldens / sizeof kToolGoldens[0]));
    CHECK_EQ(n, 12);

    // the same conversations as Anthropic requests -> the same renders
    struct AG {
        const char* golden;
        std::string body;
    };
    const AG ags[] = {
        {"tools_simple", R"({"max_tokens":8,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA + R"(],"messages":[{"role":"user","content":"hi"}]})"},
        {"tools_two", R"({"max_tokens":8,"output_config":{"effort":"high"},"tools":[)" + kGrepA + "," + kNowA +
                          R"(],"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]})"},
        {"tools_system", R"({"max_tokens":8,"thinking":{"type":"enabled","budget_tokens":10000},"system":[{"type":"text","text":"You are terse."}],"tools":[)" +
                             kReadFileA + R"(],"messages":[{"role":"user","content":"hi"}]})"},
        {"tool_call", R"({"max_tokens":8,"thinking":{"type":"enabled","budget_tokens":8000},"tools":[)" + kReadFileA + R"(],"messages":[
            {"role":"user","content":"read a.txt"},
            {"role":"assistant","content":[{"type":"tool_use","id":"toolu_01","name":"read_file","input":{"path":"a.txt"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"hello world"}]}]})"},
        {"tool_result_text_parts", R"({"max_tokens":8,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA + R"(],"messages":[
            {"role":"user","content":"read"},
            {"role":"assistant","content":[{"type":"text","text":"Reading."},{"type":"tool_use","id":"t1","name":"read_file","input":{"path":"b"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"part1"},{"type":"text","text":"part2"}]}]}]})"},
        {"multi_turn", R"({"max_tokens":8,"output_config":{"effort":"medium"},"system":"S","tools":[)" + kReadFileA + R"(],"messages":[
            {"role":"user","content":"read a"},
            {"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"read_file","input":{"path":"a"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"A"}]},
            {"role":"assistant","content":"It says A."},
            {"role":"user","content":"now b"},
            {"role":"assistant","content":[{"type":"tool_use","id":"c2","name":"read_file","input":{"path":"b"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c2","content":[{"type":"text","text":"B"}]}]}]})"},
        {"parallel_calls", R"({"max_tokens":8,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA + "," + kGrepA + R"(],"messages":[
            {"role":"user","content":"both"},
            {"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"read_file","input":{"path":"a"}},
                                           {"type":"tool_use","id":"c2","name":"grep","input":{"pattern":"x","max":2.50,"flags":["i"],"u":"\u00e9\u00e9"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c2","content":"G"},{"type":"tool_result","tool_use_id":"c1","content":"R"}]}]})"},
        {"think_then_call", R"({"max_tokens":8,"thinking":{"type":"enabled","budget_tokens":1024},"tools":[)" + kNowA + R"(],"messages":[
            {"role":"user","content":"q"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"plan","signature":"nemo:1:msg_x"},{"type":"tool_use","id":"c1","name":"now","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"12:00"}]}]})"},
        {"tools_two_users", R"({"max_tokens":8,"thinking":{"type":"adaptive"},"tools":[)" + kNowA + R"(],"messages":[
            {"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}]})"},
        {"think_text_calls_prefix", R"({"max_tokens":8,"thinking":{"type":"adaptive"},"tools":[)" + kNowA + R"(],"messages":[
            {"role":"user","content":"go"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"s"},{"type":"text","text":"Let me check."},
                                           {"type":"tool_use","id":"c1","name":"now","input":{}},{"type":"tool_use","id":"c2","name":"now","input":{"z":0}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"1"},{"type":"tool_result","tool_use_id":"c2","content":"2"}]},
            {"role":"assistant","content":"Done: "}]})"},
    };
    for (const AG& a : ags) {
        for (bool count : {false, true}) {
            MessagesPlan p;
            ApiError e;
            const bool ok = parse_messages_request(P(a.body), d, count, &p, &e);
            CHECK(ok);
            if (!ok) {
                std::fprintf(stderr, "      anthropic %s: %s\n", a.golden, e.message.c_str());
                continue;
            }
            const std::string got = render_of(tmpl, p.messages, p.effort, p.tools_json, p.json_schema);
            CHECK_STR(got, golden_render(a.golden));
            if (got != golden_render(a.golden)) std::fprintf(stderr, "      (anthropic golden %s)\n", a.golden);
        }
    }
}

// ---- Anthropic request mapping -------------------------------------------------------------
static ApiError msg_err(const std::string& body, bool count = false) {
    MessagesPlan p;
    ApiError e;
    e.status = 0;
    if (parse_messages_request(P(body), GenDefaults{}, count, &p, &e)) e.status = 0;
    return e;
}

static void test_anthropic() {
    GenDefaults d;
    MessagesPlan p;
    ApiError e;
    CHECK(parse_messages_request(P(R"({"model":"claude-sonnet-4-5","max_tokens":1024,"stream":true,
        "system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},{"type":"text","text":"B"}],
        "messages":[{"role":"user","content":[{"type":"text","text":"u1"},{"type":"text","text":"u2"}]},
                    {"role":"assistant","content":[{"type":"thinking","thinking":"why","signature":"nemo:1:msg_x"},
                                                   {"type":"redacted_thinking","data":"zzz"},{"type":"text","text":"R"}]},
                    {"role":"system","content":"mid"},
                    {"role":"user","content":"q"}],
        "temperature":0.5,"top_p":0.9,"top_k":40,"stop_sequences":["END","\n\nHuman:"],"metadata":{"user_id":"u"},
        "thinking":{"type":"enabled","budget_tokens":2048},"service_tier":"auto"})"),
                                 d, false, &p, &e));
    CHECK_STR(p.model, "claude-sonnet-4-5");
    CHECK(p.stream && p.thinking);
    CHECK_EQ(p.messages.size(), size_t(5));
    if (p.messages.size() == 5) {
        CHECK(p.messages[0].role == chat::Role::System && p.messages[0].content.size() == 1 && p.messages[0].content[0].text == "A\n\nB");
        CHECK(p.messages[1].role == chat::Role::User && p.messages[1].content.size() == 2 && p.messages[1].content[1].text == "u2");
        CHECK(p.messages[2].role == chat::Role::Assistant && p.messages[2].content.size() == 2 &&
              p.messages[2].content[0].kind == chat::Chunk::Kind::Think && p.messages[2].content[0].text == "why" &&
              p.messages[2].content[1].text == "R" && !p.messages[2].prefix);
        CHECK(p.messages[3].role == chat::Role::System && p.messages[3].content[0].text == "mid");   // kept in place
        CHECK(p.messages[4].role == chat::Role::User && p.messages[4].content[0].text == "q");
    }
    CHECK_STR(p.effort, "low");   // budget 2048 < 4096
    CHECK_EQ(p.s.max_tokens, int64_t(1024));
    CHECK(std::fabs(p.s.sp.temperature - 0.5f) < 1e-7f && std::fabs(p.s.sp.top_p - 0.9f) < 1e-7f);
    CHECK(p.s.stop.size() == 2 && p.s.stop[1] == "\n\nHuman:");
    CHECK(has_item(p.ignored, "top_k") && has_item(p.ignored, "metadata") && has_item(p.ignored, "cache_control") &&
          has_item(p.ignored, "service_tier"));
    CHECK(p.tools_json.empty() && p.n_tools == 0 && p.json_schema.empty());
    // defaults; a trailing assistant message is a prefix; string content
    CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"The answer is"}]})"),
                                 d, false, &p, &e));
    CHECK(p.messages.back().prefix && !p.stream && !p.thinking && p.ignored.empty());
    CHECK(std::fabs(p.s.sp.temperature - 1.0f) < 1e-7f && p.s.stop.empty());
    // output_config.format json_schema -> the template's json_schema
    CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}],
        "output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}}}}}})"),
                                 d, false, &p, &e));
    CHECK_STR(p.json_schema, "{\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}}}");
    // effort: output_config.effort > thinking budget > adaptive / enabled (default) > absent / disabled (low)
    struct EF {
        const char* extra;
        const char* effort;
        bool thinking;
    };
    const EF efs[] = {
        {"", "low", false},
        {R"(,"thinking":{"type":"disabled"})", "low", false},
        {R"(,"thinking":{"type":"enabled","budget_tokens":1024})", "low", true},
        {R"(,"thinking":{"type":"enabled","budget_tokens":4095})", "low", true},
        {R"(,"thinking":{"type":"enabled","budget_tokens":4096})", "high", true},
        {R"(,"thinking":{"type":"enabled","budget_tokens":31999})", "high", true},
        {R"(,"thinking":{"type":"enabled","budget_tokens":32000})", "max", true},
        {R"(,"thinking":{"type":"enabled"})", "max", true},    // reasoning.default (max below)
        {R"(,"thinking":{"type":"adaptive"})", "max", true},
        {R"(,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"})", "low", true},
        {R"(,"output_config":{"effort":"medium"})", "high", false},
        {R"(,"output_config":{"effort":"high"})", "high", false},
        {R"(,"output_config":{"effort":"xhigh"})", "max", false},
        {R"(,"output_config":{"effort":"max"},"thinking":{"type":"enabled","budget_tokens":1024})", "max", true},
        {R"(,"output_config":{"effort":"low"},"thinking":{"type":"disabled"})", "low", false},
    };
    GenDefaults dmax;
    dmax.effort = "max";
    for (const EF& f : efs) {
        const bool ok = parse_messages_request(P(std::string(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}])") + f.extra + "}"),
                                               dmax, false, &p, &e);
        CHECK(ok);
        CHECK_STR(p.effort, f.effort);
        CHECK(p.thinking == f.thinking);
        if (!ok || p.effort != f.effort) std::fprintf(stderr, "      effort case: %s\n", f.extra);
    }
    // reasoning.policy = force: the client's level is ignored and listed
    {
        GenDefaults fe;
        fe.force_effort = true;
        fe.effort = "max";
        CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"low"}})"), fe, false, &p, &e));
        CHECK(p.effort == "max" && has_item(p.ignored, "output_config.effort"));
        CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"enabled","budget_tokens":1024}})"), fe, false, &p, &e));
        CHECK(p.effort == "max" && has_item(p.ignored, "thinking.budget_tokens") && p.thinking);
        CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"disabled"}})"), fe, false, &p, &e));
        CHECK(p.effort == "max" && has_item(p.ignored, "thinking"));
        CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}]})"), fe, false, &p, &e));
        CHECK(p.effort == "max" && p.ignored.empty());   // thinking absent is not a client choice
        GenDefaults fs;
        fs.force_sampling = true;
        fs.temperature = 0.2;
        CHECK(parse_messages_request(P(R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}],"temperature":1.5,"top_p":0.5})"), fs, false, &p, &e));
        CHECK(std::fabs(p.s.sp.temperature - 0.2f) < 1e-7f && has_item(p.ignored, "temperature") && has_item(p.ignored, "top_p"));
    }
    // tools, tool_use / tool_result, is_error, server-tool blocks
    CHECK(parse_messages_request(P(R"({"max_tokens":5,"tools":[)" + kReadFileA + R"(,{"type":"bash_20250124","name":"bash"}],
        "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
        "messages":[{"role":"user","content":"read"},
                    {"role":"assistant","content":[{"type":"text","text":"ok"},
                        {"type":"server_tool_use","id":"srv","name":"web_search","input":{}},
                        {"type":"web_search_tool_result","tool_use_id":"srv","content":[]},
                        {"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":"a","n":1.0}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"boom","is_error":true},
                                              {"type":"text","text":"and?"}]}]})"),
                                 d, false, &p, &e));
    CHECK_EQ(p.n_tools, 1);
    CHECK(has_item(p.ignored, "tools:bash_20250124") && has_item(p.ignored, "tool_choice.disable_parallel_tool_use"));
    CHECK_EQ(p.messages.size(), size_t(4));
    if (p.messages.size() == 4) {
        const chat::Message& a = p.messages[1];
        CHECK(a.role == chat::Role::Assistant && a.content.size() == 1 && a.content[0].text == "ok" && a.tool_calls.size() == 1);
        if (a.tool_calls.size() == 1) {
            CHECK_STR(a.tool_calls[0].id, "toolu_1");
            CHECK_STR(a.tool_calls[0].name, "read_file");
            CHECK_STR(a.tool_calls[0].arguments_json, "{\"path\": \"a\", \"n\": 1.0}");
        }
        CHECK(p.messages[2].role == chat::Role::Tool && p.messages[2].tool_call_id == "toolu_1" &&
              p.messages[2].content.size() == 1 && p.messages[2].content[0].text == "Error: boom");
        CHECK(p.messages[3].role == chat::Role::User && p.messages[3].content[0].text == "and?");   // after the results
    }
    // is_error without content; a tool_use without input -> {}
    CHECK(parse_messages_request(P(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"},
        {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"now"}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","is_error":true}]}]})"), d, false, &p, &e));
    CHECK(p.messages.size() == 3 && p.messages[1].tool_calls.size() == 1 && p.messages[1].tool_calls[0].arguments_json == "{}" &&
          p.messages[2].content.size() == 1 && p.messages[2].content[0].text == "Error: ");
    // tool_choice none drops the tools; without tools tool_choice is ignored (listed)
    CHECK(parse_messages_request(P(R"({"max_tokens":5,"tools":[)" + kNowA + R"(],"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"x"}]})"), d, false, &p, &e));
    CHECK(p.tools_json.empty() && p.n_tools == 0);
    CHECK(parse_messages_request(P(R"({"max_tokens":5,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]})"), d, false, &p, &e));
    CHECK(has_item(p.ignored, "tool_choice"));
    // count_tokens: max_tokens not required, sampling not read
    CHECK(parse_messages_request(P(R"({"messages":[{"role":"user","content":"x"}],"temperature":9})"), d, true, &p, &e));
    // errors
    struct Bad {
        std::string body;
        int status;
        const char* code;
    };
    const Bad bads[] = {
        {R"({"messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":0,"messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":1.5,"messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":5,"messages":[]})", 400, ""},
        {R"({"max_tokens":5})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"system","content":"s"}]})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}}]}]})", 400, "unsupported_content"},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"text","data":"d"}}]}]})", 400, "unsupported_content"},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{}}]}]}]})", 400, "unsupported_content"},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":"r"}]}]})", 400, "invalid_tool_message"},
        {R"({"max_tokens":5,"tools":[)" + kNowA + R"(],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]})", 400, "tool_choice_not_supported"},
        {R"({"max_tokens":5,"tools":[)" + kNowA + R"(],"tool_choice":{"type":"tool","name":"now"},"messages":[{"role":"user","content":"x"}]})", 400, "tool_choice_not_supported"},
        {R"({"max_tokens":5,"tools":[)" + kNowA + R"(],"tool_choice":"auto","messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":5,"tools":[{"name":"f"}],"messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":5,"tools":[{"input_schema":{}}],"messages":[{"role":"user","content":"x"}]})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"temperature":2.5})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"top_p":0})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"stop_sequences":"END"})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"tool","content":"x"}]})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"on"}})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"none"}})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"stream":"yes"})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"video"}]}]})", 400, ""},
        {R"({"max_tokens":5,"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","name":"f","input":{}}]}]})", 400, ""},
    };
    for (const Bad& b : bads) {
        const ApiError er = msg_err(b.body);
        CHECK_EQ(er.status, b.status);
        if (er.status != b.status) std::fprintf(stderr, "      body: %s\n", b.body.c_str());
        if (*b.code) CHECK_STR(er.code, b.code);
        CHECK(!er.message.empty() || er.status == 0);
    }
    CHECK_STR(msg_err(R"({"messages":[{"role":"user","content":"x"}]})").message, "max_tokens: Field required");
    CHECK_EQ(msg_err(R"({"messages":[{"role":"user","content":"x"}]})", true).status, 0);   // count_tokens

    // error shapes
    const int st[] = {400, 401, 403, 404, 413, 429, 500, 503, 529};
    const char* ty[] = {"invalid_request_error", "authentication_error", "permission_error", "not_found_error", "request_too_large",
                        "rate_limit_error", "api_error", "api_error", "overloaded_error"};
    for (size_t i = 0; i < 9; ++i) CHECK_STR(anthropic_error_type(st[i]), ty[i]);
    CHECK_STR(json::dump(anthropic_error(api_error(400, "max_tokens: Field required"), "req_1")),
              R"({"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: Field required"},"request_id":"req_1"})");
    CHECK_STR(json::dump(anthropic_error(api_error(529, "Overloaded"), "req_2")),
              R"({"type":"error","error":{"type":"overloaded_error","message":"Overloaded"},"request_id":"req_2"})");
    CHECK_STR(prompt_too_long_message(140000, 131061), "prompt is too long: 140000 tokens > 131061 maximum");
    CHECK_STR(anthropic_stop_reason("stop", ""), "end_turn");
    CHECK_STR(anthropic_stop_reason("length", ""), "max_tokens");
    CHECK_STR(anthropic_stop_reason("stop", "END"), "stop_sequence");
    CHECK_STR(anthropic_stop_reason("tool_calls", ""), "tool_use");
    CHECK_STR(thinking_signature("msg_1"), "nemo:1:msg_1");
}

// ---- Anthropic non-streaming response ------------------------------------------------------
static OutputStream::Block blk(OutputStream::Block::Kind k, const std::string& text, const std::string& name = "", const std::string& args = "") {
    OutputStream::Block b;
    b.kind = k;
    b.text = text;
    b.name = name;
    b.args = args;
    return b;
}

static void test_anthropic_response() {
    using K = OutputStream::Block::Kind;
    Usage u;
    u.prompt = 10;
    u.completion = 5;
    u.cached = 3;
    CHECK_STR(json::dump(anthropic_usage_json(u)),
              R"({"input_tokens":7,"cache_creation_input_tokens":0,"cache_read_input_tokens":3,"output_tokens":5})");
    Value v;
    ApiError e;
    // text only: the §5.2 shape
    CHECK(messages_response_json("msg_1", "m", {blk(K::Text, "Hi")}, true, "stop", "", u, &v, &e));
    CHECK_STR(json::dump(v),
              R"({"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"Hi"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":7,"cache_creation_input_tokens":0,"cache_read_input_tokens":3,"output_tokens":5}})");
    // thinking + whitespace-only text (dropped) + a tool call + text
    const std::vector<OutputStream::Block> bl = {blk(K::Reasoning, "why"), blk(K::Text, "\n\n"), blk(K::Tool, "", "read_file", "{\"path\": \"a\"}"),
                                                 blk(K::Text, "done"), blk(K::Tool, "", "now", "{}")};
    CHECK(messages_response_json("msg_2", "m", bl, true, "tool_calls", "", u, &v, &e));
    const Value* c = v.find("content");
    CHECK(c && c->items().size() == 4);
    if (c && c->items().size() == 4) {
        CHECK_STR(json::dump(c->items()[0]), R"({"type":"thinking","thinking":"why","signature":"nemo:1:msg_2"})");
        const Value& t1 = c->items()[1];
        const std::string id1 = t1.find("id")->as_string(), id2 = c->items()[3].find("id")->as_string();
        CHECK(id1.size() == 30 && id1.rfind("toolu_", 0) == 0 && id1 != id2);
        Value t1c = t1;
        t1c.set("id", "X");
        CHECK_STR(json::dump(t1c), R"({"type":"tool_use","id":"X","name":"read_file","input":{"path":"a"}})");
        CHECK_STR(json::dump(c->items()[2]), R"({"type":"text","text":"done"})");
        CHECK_STR(json::dump(*c->items()[3].find("input")), "{}");
    }
    CHECK_STR(v.find("stop_reason")->as_string(), "tool_use");
    // thinking not requested: no thinking block
    CHECK(messages_response_json("msg_3", "m", bl, false, "tool_calls", "", u, &v, &e));
    CHECK(v.find("content")->items().size() == 3 && v.find("content")->items()[0].find("type")->as_string() == "tool_use");
    // hidden reasoning does not split text (as in the stream); a whitespace-only block after shown thinking is dropped
    const std::vector<OutputStream::Block> split = {blk(K::Text, "abc"), blk(K::Reasoning, "r"), blk(K::Text, "  ")};
    CHECK(messages_response_json("msg_7", "m", split, false, "stop", "", u, &v, &e));
    CHECK_STR(json::dump(*v.find("content")), R"([{"type":"text","text":"abc  "}])");
    CHECK(messages_response_json("msg_7", "m", split, true, "stop", "", u, &v, &e));
    CHECK_STR(json::dump(*v.find("content")), R"([{"type":"text","text":"abc"},{"type":"thinking","thinking":"r","signature":"nemo:1:msg_7"}])");
    // stop sequence; length; empty output
    CHECK(messages_response_json("msg_4", "m", {blk(K::Text, "a")}, false, "stop", "END", u, &v, &e));
    CHECK(v.find("stop_reason")->as_string() == "stop_sequence" && v.find("stop_sequence")->as_string() == "END");
    CHECK(messages_response_json("msg_5", "m", {}, false, "length", "", u, &v, &e));
    CHECK(v.find("content")->items().empty() && v.find("stop_reason")->as_string() == "max_tokens");
    // invalid tool arguments: 500 api_error (the client retries)
    for (const char* bad : {"{\"path\":", "[1]", "\"s\"", "{\"a\":NaN}", "not json"}) {
        e = ApiError{};
        CHECK(!messages_response_json("msg_6", "m", {blk(K::Text, "x"), blk(K::Tool, "", "f", bad)}, false, "tool_calls", "", u, &v, &e));
        CHECK(e.status == 500 && e.code == "invalid_tool_arguments" && anthropic_error_type(e.status) == "api_error");
    }
}

// ---- scripted generation: a fake vocabulary through OutputStream ----------------------------
// Script tokens: "<TC>" [TOOL_CALLS], "<ARGS>" [ARGS], "<THINK>", "</THINK>"; anything else is
// one text token with exactly those bytes. One Delta per token (as the engine's flush_step).
struct ScriptRun {
    std::vector<OutputStream::Delta> deltas;
    std::vector<OutputStream::Block> blocks;
    int calls = 0;
    bool stopped = false;
    std::string content, reasoning, stop;
};

static ScriptRun run_script(const std::vector<std::string>& script, bool tools, std::vector<std::string> stops = {}) {
    std::vector<std::string> words;
    std::vector<int32_t> ids;
    for (const std::string& s : script) {
        if (s == "<TC>") ids.push_back(9);
        else if (s == "<ARGS>") ids.push_back(32);
        else if (s == "<THINK>") ids.push_back(34);
        else if (s == "</THINK>") ids.push_back(35);
        else {
            words.push_back(s);
            ids.push_back(int32_t(1000 + words.size() - 1));
        }
    }
    auto bytes = [&words](int32_t id) -> std::string {
        if (id >= 1000) return words[size_t(id - 1000)];
        switch (id) {
            case 9: return "[TOOL_CALLS]";
            case 32: return "[ARGS]";
            case 34: return "[THINK]";
            case 35: return "[/THINK]";
        }
        return "";
    };
    auto is_ctl = [](int32_t id) { return id < 1000 && id != 34 && id != 35; };
    SpecialIds sid;
    sid.think = 34;
    sid.end_think = 35;
    sid.eos = 2;
    if (tools) {
        sid.tool_calls = 9;
        sid.args = 32;
    }
    OutputStream os(OutputStream::Mode::Chat, sid, bytes, is_ctl, std::move(stops));
    ScriptRun r;
    for (int32_t id : ids) {
        const bool stop = os.feed(id);
        OutputStream::Delta d = os.take();
        if (!d.empty()) r.deltas.push_back(std::move(d));
        if (stop) break;
    }
    os.finish();
    OutputStream::Delta d = os.take();
    if (!d.empty()) r.deltas.push_back(std::move(d));
    r.blocks = os.blocks();
    r.calls = os.tool_calls();
    r.stopped = os.stopped();
    r.content = os.content();
    r.reasoning = os.reasoning();
    r.stop = os.stop_matched();
    return r;
}

static std::string blocks_str(const std::vector<OutputStream::Block>& bl) {
    std::string s;
    for (const auto& b : bl) {
        if (!s.empty()) s += " | ";
        if (b.kind == OutputStream::Block::Kind::Reasoning) s += "R:" + b.text;
        else if (b.kind == OutputStream::Block::Kind::Text) s += "T:" + b.text;
        else s += "C:" + b.name + "(" + b.args + ")";
    }
    return s;
}

static void test_tool_stream() {
    using PK = OutputStream::Piece::Kind;
    // text, then one call whose arguments arrive in pieces
    {
        const ScriptRun r = run_script({"Let me check.", "<TC>", "read_", "file", "<ARGS>", "{\"path\": ", "\"a.txt\"}"}, true);
        CHECK_STR(blocks_str(r.blocks), "T:Let me check. | C:read_file({\"path\": \"a.txt\"})");
        CHECK_EQ(r.calls, 1);
        CHECK_STR(r.content, "Let me check.");
        std::string kinds, args;
        for (const auto& d : r.deltas)
            for (const auto& p : d.seq) {
                kinds += p.kind == PK::Content ? "c" : p.kind == PK::ToolStart ? "S" : p.kind == PK::ToolArgs ? "a" : p.kind == PK::ToolEnd ? "E" : "r";
                if (p.kind == PK::ToolArgs) args += p.text;
                if (p.kind == PK::ToolStart) CHECK(p.text == "read_file" && p.tool == 0);
            }
        CHECK_STR(kinds, "cSaaE");   // the name is held until [ARGS]; the end comes with the end of generation
        CHECK_STR(args, "{\"path\": \"a.txt\"}");
    }
    // two calls; no [ARGS] -> "{}"; empty arguments -> "{}"
    CHECK_STR(blocks_str(run_script({"<TC>", "now", "<ARGS>", "{}", "<TC>", "now", "<ARGS>", "{\"z\": 0}"}, true).blocks),
              "C:now({}) | C:now({\"z\": 0})");
    CHECK_STR(blocks_str(run_script({"<TC>", "now"}, true).blocks), "C:now({})");
    CHECK_STR(blocks_str(run_script({"<TC>", "now", "<ARGS>", " "}, true).blocks), "C:now( {})");
    CHECK_STR(blocks_str(run_script({"<TC>", "now", "<ARGS>", "<TC>", "f", "<ARGS>", "[1,", "2]"}, true).blocks), "C:now({}) | C:f([1,2])");
    // after a balanced value: whitespace dropped, other text is content again (leading whitespace trimmed)
    CHECK_STR(blocks_str(run_script({"<TC>", "a", "<ARGS>", "{\"x\":\"}{\"}", "\n\n"}, true).blocks), "C:a({\"x\":\"}{\"})");
    CHECK_STR(blocks_str(run_script({"<TC>", "a", "<ARGS>", "{\"x\":1}", " then", "<TC>", "b", "<ARGS>", "[1]"}, true).blocks),
              "C:a({\"x\":1}) | T:then | C:b([1])");
    CHECK_STR(blocks_str(run_script({"<TC>", "a", "<ARGS>", "{\"x\":1} more"}, true).blocks), "C:a({\"x\":1}) | T:more");
    CHECK_STR(blocks_str(run_script({"<TC>", "a", "<ARGS>", "\"s\\\"}\"", "x"}, true).blocks), "C:a(\"s\\\"}\") | T:x");
    // a bare scalar runs to the end
    CHECK_STR(blocks_str(run_script({"<TC>", "a", "<ARGS>", "42", " x"}, true).blocks), "C:a(42 x)");
    // malformed / truncated arguments stream through unchanged
    CHECK_STR(blocks_str(run_script({"<TC>", "f", "<ARGS>", "{\"a\":"}, true).blocks), "C:f({\"a\":)");
    // reasoning, then a call ([TOOL_CALLS] closes an unterminated reasoning run); [THINK] ends a call
    CHECK_STR(blocks_str(run_script({"<THINK>", "plan", "</THINK>", "<TC>", "f", "<ARGS>", "{}"}, true).blocks), "R:plan | C:f({})");
    CHECK_STR(blocks_str(run_script({"<THINK>", "plan", "<TC>", "f", "<ARGS>", "{}"}, true).blocks), "R:plan | C:f({})");
    CHECK_STR(blocks_str(run_script({"<TC>", "f", "<ARGS>", "{\"a\"", "<THINK>", "hm", "</THINK>", "ok"}, true).blocks), "C:f({\"a\") | R:hm | T:ok");
    // UTF-8 split across tokens inside a name and the arguments
    CHECK_STR(blocks_str(run_script({"<TC>", "caf\xC3", "\xA9", "<ARGS>", "{\"u\":\"\xE2\x82", "\xAC\"}"}, true).blocks),
              "C:caf\xC3\xA9({\"u\":\"\xE2\x82\xAC\"})");
    // stop strings apply to content only, not to the arguments
    {
        const ScriptRun r = run_script({"<TC>", "f", "<ARGS>", "{\"q\":\"STOP\"}", "STOP", "x"}, true, {"STOP"});
        CHECK_STR(blocks_str(r.blocks), "C:f({\"q\":\"STOP\"})");
        CHECK(r.stopped && r.stop == "STOP");
    }
    // tools off (request without tools): P1 behaviour, the specials are hidden control tokens
    {
        const ScriptRun r = run_script({"<TC>", "now", "<ARGS>", "{}"}, false);
        CHECK_STR(blocks_str(r.blocks), "T:now{}");
        CHECK_EQ(r.calls, 0);
    }
    // JsonEnd alone
    {
        JsonEnd j;
        CHECK_EQ(j.feed("  {\"a\":[1,{\"b\":\"]}\\\"\"}]}x"), size_t(24));
        CHECK(j.done() && j.started());
        JsonEnd k;
        CHECK_EQ(k.feed("{\"a\""), size_t(4));
        CHECK(!k.done());
        CHECK_EQ(k.feed(":1}  "), size_t(3));
        CHECK(k.done());
        JsonEnd s;
        CHECK_EQ(s.feed("123 "), size_t(4));
        CHECK(!s.done() && s.started());
    }
}

// ---- Anthropic SSE ---------------------------------------------------------------------
struct Ev {
    std::string type;
    Value data;
};

static std::vector<Ev> parse_events(const std::string& s) {
    std::vector<Ev> out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t e = s.find("\n\n", i);
        if (e == std::string::npos) {
            out.push_back({"<torn>", Value()});
            break;
        }
        const std::string fr = s.substr(i, e - i);
        i = e + 2;
        Ev ev;
        const size_t nl = fr.find('\n');
        if (fr.rfind("event: ", 0) == 0 && nl != std::string::npos && fr.compare(nl + 1, 6, "data: ") == 0 &&
            fr.find('\n', nl + 1) == std::string::npos) {
            ev.type = fr.substr(7, nl - 7);
            if (!json::parse(fr.substr(nl + 7), &ev.data)) ev.type += "<bad json>";
            else if (!ev.data.find("type") || ev.data.find("type")->as_string() != ev.type) ev.type += "<type mismatch>";
        } else {
            ev.type = "<bad frame>";
        }
        out.push_back(std::move(ev));
    }
    return out;
}

// "ms p start:text text_delta stop md:end_turn end"
static std::string ev_seq(const std::vector<Ev>& evs) {
    std::string s;
    for (const Ev& e : evs) {
        if (!s.empty()) s += " ";
        if (e.type == "message_start") s += "ms";
        else if (e.type == "ping") s += "p";
        else if (e.type == "content_block_start") s += "start:" + e.data.find("content_block")->find("type")->as_string();
        else if (e.type == "content_block_delta") s += e.data.find("delta")->find("type")->as_string();
        else if (e.type == "content_block_stop") s += "stop";
        else if (e.type == "message_delta") s += "md:" + e.data.find("delta")->find("stop_reason")->as_string();
        else if (e.type == "message_stop") s += "end";
        else s += e.type;
    }
    return s;
}

// The blocks as a client assembles them (index order checked): "text:Hello", "tool_use:f:{...}", ...
static std::vector<std::string> ev_blocks(const std::vector<Ev>& evs, std::vector<std::string>* ids = nullptr) {
    std::vector<std::string> b;
    int open = -1;
    for (const Ev& e : evs) {
        if (e.type == "content_block_start") {
            const int idx = int(e.data.find("index")->as_int());
            if (idx != int(b.size()) || open != -1) b.push_back("<index/order error>");
            open = idx;
            const Value& cb = *e.data.find("content_block");
            const std::string t = cb.find("type")->as_string();
            if (t == "tool_use") {
                b.push_back("tool_use:" + cb.find("name")->as_string() + ":");
                if (ids) ids->push_back(cb.find("id")->as_string());
                if (json::dump(*cb.find("input")) != "{}") b.back() += "<input not {}>";
            } else {
                b.push_back(t + ":");
                const Value* init = cb.find(t == "text" ? "text" : "thinking");
                if (!init || init->as_string() != "") b.back() += "<initial not empty>";
            }
        } else if (e.type == "content_block_delta") {
            const int idx = int(e.data.find("index")->as_int());
            if (idx != open || idx < 0 || idx >= int(b.size())) {
                b.push_back("<delta outside its block>");
                continue;
            }
            const Value& dl = *e.data.find("delta");
            const std::string t = dl.find("type")->as_string();
            if (t == "text_delta") b[size_t(idx)] += dl.find("text")->as_string();
            else if (t == "thinking_delta") b[size_t(idx)] += dl.find("thinking")->as_string();
            else if (t == "input_json_delta") b[size_t(idx)] += dl.find("partial_json")->as_string();
            else if (t == "signature_delta") b[size_t(idx)] += "|sig=" + dl.find("signature")->as_string();
        } else if (e.type == "content_block_stop") {
            if (int(e.data.find("index")->as_int()) != open) b.push_back("<stop of a closed block>");
            open = -1;
        }
    }
    if (open != -1) b.push_back("<block left open>");
    return b;
}

static std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : " | ") + x;
    return s;
}

static std::string sse_of(const ScriptRun& r, bool thinking, const std::string& finish, const std::string& stop_seq = "",
                          std::vector<std::string>* ids = nullptr) {
    MessagesSse f("msg_t", "m", thinking);
    std::string s = f.start(10);
    for (const auto& d : r.deltas) s += f.delta(d);
    Usage u;
    u.prompt = 10;
    u.cached = 4;
    u.completion = 7;
    s += f.finish(anthropic_stop_reason(finish, stop_seq), stop_seq, u);
    if (ids) *ids = f.tool_ids();
    return s;
}

static void test_messages_sse() {
    // framing + message_start / message_delta payloads
    {
        const ScriptRun r = run_script({"Hel", "lo"}, true);
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "stop"));
        CHECK_STR(ev_seq(evs), "ms p start:text text_delta text_delta stop md:end_turn end");
        CHECK_STR(join(ev_blocks(evs)), "text:Hello");
        CHECK_STR(json::dump(evs[0].data),
                  R"({"type":"message_start","message":{"id":"msg_t","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":0}}})");
        CHECK_STR(json::dump(evs[evs.size() - 2].data),
                  R"({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":7}})");
        CHECK_STR(json::dump(evs.back().data), R"({"type":"message_stop"})");
        CHECK_STR(json::dump(evs[2].data), R"({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})");
        CHECK_STR(json::dump(evs[3].data), R"({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}})");
        CHECK_STR(MessagesSse::ping(), "event: ping\ndata: {\"type\":\"ping\"}\n\n");
        CHECK_STR(MessagesSse::error(api_error(529, "Overloaded"), "req_1"),
                  "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"Overloaded\"},\"request_id\":\"req_1\"}\n\n");
    }
    // thinking + text: the signature closes the thinking block
    {
        const ScriptRun r = run_script({"<THINK>", "pl", "an", "</THINK>", "Answer"}, true);
        std::vector<Ev> evs = parse_events(sse_of(r, true, "stop"));
        CHECK_STR(ev_seq(evs), "ms p start:thinking thinking_delta thinking_delta signature_delta stop start:text text_delta stop md:end_turn end");
        CHECK_STR(join(ev_blocks(evs)), "thinking:plan|sig=nemo:1:msg_t | text:Answer");
        CHECK_STR(json::dump(evs[2].data), R"({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}})");
        // thinking not requested (or reasoning.expose = hidden): no thinking block
        evs = parse_events(sse_of(r, false, "stop"));
        CHECK_STR(ev_seq(evs), "ms p start:text text_delta stop md:end_turn end");
        CHECK_STR(join(ev_blocks(evs)), "text:Answer");
    }
    // text then one tool call
    {
        const ScriptRun r = run_script({"Let me check.", "<TC>", "read_file", "<ARGS>", "{\"path\": ", "\"a.txt\"}"}, true);
        std::vector<std::string> ids;
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "tool_calls", "", &ids));
        CHECK_STR(ev_seq(evs), "ms p start:text text_delta stop start:tool_use input_json_delta input_json_delta stop md:tool_use end");
        std::vector<std::string> bids;
        CHECK_STR(join(ev_blocks(evs, &bids)), "text:Let me check. | tool_use:read_file:{\"path\": \"a.txt\"}");
        CHECK(bids.size() == 1 && bids[0].size() == 30 && bids[0].rfind("toolu_", 0) == 0 && ids == bids);
    }
    // whitespace before a call: no text block
    {
        const ScriptRun r = run_script({"\n\n", "<TC>", "now", "<ARGS>", "{}"}, true);
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "tool_calls"));
        CHECK_STR(ev_seq(evs), "ms p start:tool_use input_json_delta stop md:tool_use end");
        CHECK_STR(join(ev_blocks(evs)), "tool_use:now:{}");
        // ... but leading whitespace before real text is kept
        const ScriptRun t = run_script({"\n\n", "Hi"}, true);
        CHECK_STR(join(ev_blocks(parse_events(sse_of(t, true, "stop")))), "text:\n\nHi");
    }
    // thinking, two calls: consecutive indices, distinct ids
    {
        const ScriptRun r = run_script({"<THINK>", "t", "</THINK>", "<TC>", "now", "<ARGS>", "{}", "<TC>", "now", "<ARGS>", "{\"z\": 0}"}, true);
        std::vector<std::string> ids;
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "tool_calls", "", &ids));
        CHECK_STR(join(ev_blocks(evs)), "thinking:t|sig=nemo:1:msg_t | tool_use:now:{} | tool_use:now:{\"z\": 0}");
        CHECK(ids.size() == 2 && ids[0] != ids[1]);
    }
    // text between calls; a call without [ARGS]
    {
        const ScriptRun r = run_script({"<TC>", "a", "<ARGS>", "{\"x\":1}", " then", "<TC>", "b"}, true);
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "tool_calls"));
        CHECK_STR(join(ev_blocks(evs)), "tool_use:a:{\"x\":1} | text:then | tool_use:b:{}");
    }
    // malformed arguments: streamed through as they are (non-streaming -> 500, above)
    {
        const ScriptRun r = run_script({"<TC>", "f", "<ARGS>", "{\"a\":"}, true);
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "tool_calls"));
        CHECK_STR(join(ev_blocks(evs)), "tool_use:f:{\"a\":");
        CHECK_STR(ev_seq(evs), "ms p start:tool_use input_json_delta stop md:tool_use end");
    }
    // stop sequence
    {
        const ScriptRun r = run_script({"abc", "ST", "OP", "x"}, true, {"STOP"});
        CHECK(r.stopped);
        const std::vector<Ev> evs = parse_events(sse_of(r, true, "stop", r.stop));
        CHECK_STR(ev_seq(evs), "ms p start:text text_delta stop md:stop_sequence end");
        CHECK_STR(json::dump(*evs[evs.size() - 2].data.find("delta")), R"({"stop_reason":"stop_sequence","stop_sequence":"STOP"})");
        CHECK_STR(join(ev_blocks(evs)), "text:abc");
    }
    // nothing generated: no content block at all
    {
        ScriptRun r;
        CHECK_STR(ev_seq(parse_events(sse_of(r, true, "length"))), "ms p md:max_tokens end");
    }
}

// ---- OpenAI tool calls ---------------------------------------------------------------------
static ApiError chat_err2(const std::string& body) {
    ChatPlan p;
    ApiError e;
    e.status = 0;
    if (parse_chat_request(P(body), GenDefaults{}, &p, &e)) e.status = 0;
    return e;
}

static void test_openai_tools() {
    GenDefaults d;
    ChatPlan p;
    ApiError e;
    // request mapping: tools, tool_choice auto, assistant tool_calls (string / object / null arguments), tool messages
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"},
        {"role":"assistant","content":null,"tool_calls":[
            {"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a\"}"}},
            {"id":"c2","type":"function","function":{"name":"now","arguments":{"b":1,"a":[true]}}},
            {"id":"c3","type":"function","function":{"name":"now","arguments":null}}]},
        {"role":"tool","tool_call_id":"c1","content":"A"},
        {"role":"tool","tool_call_id":"c2","content":[{"type":"text","text":"B1"},{"type":"text","text":"B2"}]},
        {"role":"tool","tool_call_id":"c3","content":""}],
        "tools":[)" + kReadFileOA + "," + kNowOA + R"(],"tool_choice":"auto","parallel_tool_calls":true})"),
                             d, &p, &e));
    CHECK_EQ(p.n_tools, 2);
    CHECK_EQ(p.messages.size(), size_t(5));
    if (p.messages.size() == 5) {
        const chat::Message& a = p.messages[1];
        CHECK(a.role == chat::Role::Assistant && a.content.empty() && a.tool_calls.size() == 3);
        if (a.tool_calls.size() == 3) {
            CHECK(a.tool_calls[0].id == "c1" && a.tool_calls[0].name == "read_file" && a.tool_calls[0].arguments_json == "{\"path\": \"a\"}");
            CHECK_STR(a.tool_calls[1].arguments_json, "{\"b\": 1, \"a\": [true]}");
            CHECK_STR(a.tool_calls[2].arguments_json, "{}");
        }
        CHECK(p.messages[2].role == chat::Role::Tool && p.messages[2].tool_call_id == "c1" && p.messages[2].content[0].text == "A");
        CHECK(p.messages[3].content.size() == 2 && p.messages[3].content[1].text == "B2");
    }
    CHECK(has_item(p.ignored, "parallel_tool_calls") && !has_item(p.ignored, "tool_choice"));
    // tool_choice none drops the tools; an object tool_choice / required -> 400
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + kNowOA + R"(],"tool_choice":"none"})"), d, &p, &e));
    CHECK(p.tools_json.empty() && p.n_tools == 0);
    struct Bad {
        std::string body;
        const char* code;
    };
    const Bad bads[] = {
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + kNowOA + R"(],"tool_choice":"required"})", "tool_choice_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + kNowOA + R"(],"tool_choice":{"type":"function","function":{"name":"now"}}})", "tool_choice_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + kNowOA + R"(],"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[]}}})", "tool_choice_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"web_search"}]})", "unsupported_tool_type"},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"custom","custom":{"name":"x"}}]})", "unsupported_tool_type"},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"description":"no name"}}]})", ""},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":[1]}}]})", ""},
        {R"({"messages":[{"role":"user","content":"x"}],"tools":{"a":1}})", ""},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","function_call":{"name":"f","arguments":"{}"}}]})", "tools_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"function","name":"f","content":"r"}]})", "tools_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"tool","tool_call_id":"c","content":"r"}]})", "invalid_tool_message"},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"r"}]})", ""},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", ""},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", ""},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}]})", "unsupported_content"},
    };
    for (const Bad& b : bads) {
        const ApiError er = chat_err2(b.body);
        CHECK_EQ(er.status, 400);
        if (er.status != 400) std::fprintf(stderr, "      body: %s\n", b.body.c_str());
        if (*b.code) CHECK_STR(er.code, b.code);
    }
    // ids: unique, prefixed
    {
        std::vector<std::string> used;
        for (int i = 0; i < 200; ++i) new_tool_id("call_", 9, &used);
        std::vector<std::string> s = used;
        std::sort(s.begin(), s.end());
        CHECK(std::unique(s.begin(), s.end()) == s.end() && used.size() == 200);
        CHECK(used[0].size() == 14 && used[0].rfind("call_", 0) == 0);
    }
    // non-streaming response
    using K = OutputStream::Block::Kind;
    const std::vector<ToolCallOut> calls = openai_tool_calls({blk(K::Text, "x"), blk(K::Tool, "", "f", "{\"a\": 1}"), blk(K::Tool, "", "g", "{}")});
    CHECK(calls.size() == 2 && calls[0].name == "f" && calls[0].arguments == "{\"a\": 1}" && calls[0].id != calls[1].id &&
          calls[0].id.rfind("call_", 0) == 0 && calls[0].id.size() == 14);
    Usage u;
    u.prompt = 4;
    u.completion = 2;
    const std::vector<ToolCallOut> one = {{"call_1", "f", "{\"a\": 1}"}};
    CHECK_STR(json::dump(chat_completion_json("c", 1, "m", "", "", "tool_calls", u, one)),
              R"({"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\": 1}"}}]},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}})");
    CHECK(json::dump(chat_completion_json("c", 1, "m", "Sure.", "", "tool_calls", u, one)).find(R"("content":"Sure.","tool_calls")") != std::string::npos);
    CHECK(json::dump(chat_completion_json("c", 1, "m", "Hi", "", "stop", u)).find("tool_calls") == std::string::npos);
    // streaming deltas: the first frame of a call carries id / type / name, later frames argument fragments
    {
        const ScriptRun r = run_script({"<THINK>", "t", "</THINK>", "Let me check.", "<TC>", "read_file", "<ARGS>", "{\"path\": ",
                                        "\"a\"}", "<TC>", "now", "<ARGS>", "{}"}, true);
        ChatSseState st;
        std::string all;
        for (const auto& dl : r.deltas) all += chat_delta_sse("c", 1, "m", "separate", dl, &st);
        CHECK_EQ(st.tool_ids.size(), size_t(2));
        std::string reasoning, content;
        std::vector<std::string> ids, names, args;
        int frames = 0;
        size_t i = 0;
        bool first_tool_frame_checked = false;
        while (i < all.size()) {
            const size_t e2 = all.find("\n\n", i);
            if (e2 == std::string::npos) break;
            const std::string fr = all.substr(i, e2 - i);
            i = e2 + 2;
            ++frames;
            CHECK(fr.rfind("data: ", 0) == 0);
            Value v;
            CHECK(json::parse(fr.substr(6), &v));
            const Value& dl = *v.find("choices")->items()[0].find("delta");
            if (const Value* x = dl.find("reasoning_content")) reasoning += x->as_string();
            if (const Value* x = dl.find("content")) content += x->as_string();
            if (const Value* tc = dl.find("tool_calls")) {
                for (const Value& t : tc->items()) {
                    const size_t idx = size_t(t.find("index")->as_int());
                    if (idx >= ids.size()) {
                        CHECK(idx == ids.size() && t.find("id") && t.find("type") && t.find("function")->find("name"));
                        ids.push_back(t.find("id")->as_string());
                        names.push_back(t.find("function")->find("name")->as_string());
                        args.push_back(t.find("function")->find("arguments")->as_string());
                        if (!first_tool_frame_checked) {
                            Value tt = t;
                            tt.set("id", "X");
                            CHECK_STR(json::dump(tt), R"({"index":0,"id":"X","type":"function","function":{"name":"read_file","arguments":""}})");
                            first_tool_frame_checked = true;
                        }
                    } else {
                        CHECK(!t.find("id") && !t.find("function")->find("name"));
                        args[idx] += t.find("function")->find("arguments")->as_string();
                    }
                }
            }
        }
        CHECK(frames >= 6);
        CHECK_STR(reasoning, "t");
        CHECK_STR(content, "Let me check.");
        CHECK(ids.size() == 2 && ids == st.tool_ids && ids[0] != ids[1]);
        CHECK(names.size() == 2 && names[0] == "read_file" && names[1] == "now");
        CHECK(args.size() == 2 && args[0] == "{\"path\": \"a\"}" && args[1] == "{}");
    }
}

// ---- splice with tools: the server's own tool-call ids stay in the prompt (reuse path A) -----
static void test_splice_tools() {
    NemoTokenizer tok(model_dir() + "/tekken.json");
    chat::TemplateConfig tc;
    tc.default_reasoning_effort = "high";
    tc.allowed_reasoning_efforts = {"low", "high", "max"};
    chat::ChatTemplate tmpl(tok, tc);
    const SpecialIds sid = special_ids(tok);
    CHECK(sid.tool_calls == 9 && sid.args == 32);
    const int32_t eos = sid.eos;
    GenDefaults d;
    ApiError e;
    // turn 1 (OpenAI): user + tools
    ChatPlan p1;
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"read a.txt"}],"tools":[)" + kReadFileOA + "]}"), d, &p1, &e));
    const PromptBuild b1 = build_chat_prompt(tmpl, tok, p1.messages, p1.effort, "", true, TurnRecord{}, p1.tools_json);
    CHECK(!b1.spliced && !b1.substituted);
    // what the server sampled: [THINK]plan[/THINK][TOOL_CALLS]read_file[ARGS]{"path":"a.txt"} -- note the
    // model's own JSON spacing, which differs from the client's json.dumps echo
    std::vector<int32_t> g1 = {sid.think};
    g1 = cat(g1, enc(tok, "plan"));
    g1.push_back(sid.end_think);
    g1.push_back(sid.tool_calls);
    g1 = cat(g1, enc(tok, "read_file"));
    g1.push_back(sid.args);
    g1 = cat(g1, enc(tok, "{\"path\":\"a.txt\"}"));
    TurnRecord r1;
    r1.valid = true;
    r1.msgs = p1.messages;
    r1.effort = p1.effort;
    r1.tools_json = p1.tools_json;
    r1.prompt = b1.ids;
    r1.gen = g1;
    r1.has_think = true;
    r1.reasoning = "plan";
    r1.content = "";
    {
        chat::ToolCall c;
        c.name = "read_file";
        c.arguments_json = py_arguments(std::string_view("{\"path\":\"a.txt\"}"));
        r1.tool_calls.push_back(c);
    }
    const std::vector<int32_t> head = cat(b1.ids, g1);
    // turn 2 (OpenAI): the client echoes the call (its own id, arguments as returned) + the result
    const std::string t2 = R"({"messages":[{"role":"user","content":"read a.txt"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"call_abc","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.txt\"}"}}]},
        {"role":"tool","tool_call_id":"call_abc","content":"hello"}],"tools":[)" + kReadFileOA + "]}";
    ChatPlan p2;
    CHECK(parse_chat_request(P(t2), d, &p2, &e));
    const PromptBuild b2 = build_chat_prompt(tmpl, tok, p2.messages, p2.effort, "", true, r1, p2.tools_json);
    CHECK(b2.spliced && b2.substituted);
    CHECK(starts_with(b2.ids, head));                        // strict extension of prompt + sampled ids: path A
    CHECK(b2.ids.size() > head.size() && b2.ids[head.size()] == eos);
    {
        const std::vector<int32_t> plain2 = plain(tmpl, p2.messages, p2.effort, p2.tools_json);   // the rest is the template's own rendering
        size_t k = b1.ids.size();
        while (k < plain2.size() && plain2[k] != eos) ++k;
        CHECK(b2.ids == cat(head, std::vector<int32_t>(plain2.begin() + std::ptrdiff_t(k), plain2.end())));
        CHECK(!starts_with(plain2, head));   // the client's view alone would have broken the prefix
    }
    // the same turn as an Anthropic request (thinking echoed unchanged, tool_use input object)
    {
        MessagesPlan m2;
        CHECK(parse_messages_request(P(R"({"max_tokens":9,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA + R"(],"messages":[
            {"role":"user","content":"read a.txt"},
            {"role":"assistant","content":[{"type":"thinking","thinking":"plan","signature":"nemo:1:msg_1"},
                                           {"type":"tool_use","id":"toolu_x","name":"read_file","input":{"path":"a.txt"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_x","content":"hello"}]}]})"),
                                     d, false, &m2, &e));
        TurnRecord ra = r1;   // a turn the Anthropic API recorded (same tools / settings)
        ra.msgs = m2.messages;
        ra.msgs.resize(1);
        ra.tools_json = m2.tools_json;
        ra.effort = m2.effort;
        const PromptBuild bA = build_chat_prompt(tmpl, tok, m2.messages, m2.effort, "", true, ra, m2.tools_json);
        CHECK(bA.spliced);
        CHECK(starts_with(bA.ids, head));
        // reasoning echoed as several thinking blocks (several [THINK] runs): compared concatenated
        std::vector<chat::Message> ms = m2.messages;
        ms[1].content = {chat::Chunk::think("pl"), chat::Chunk::think("an")};
        CHECK(build_chat_prompt(tmpl, tok, ms, m2.effort, "", true, ra, m2.tools_json).spliced);
        ms[1].content = {chat::Chunk::think("plan!")};   // edited reasoning: the client's, honoured
        const PromptBuild bE = build_chat_prompt(tmpl, tok, ms, m2.effort, "", true, ra, m2.tools_json);
        CHECK(!bE.spliced && !bE.substituted);
    }
    // turn 3 chains: the model answered the result with text, the client sends it back + a new question
    std::vector<int32_t> g2 = enc(tok, "It says hello.");
    TurnRecord r2;
    r2.valid = true;
    r2.msgs = p2.messages;
    r2.effort = p2.effort;
    r2.tools_json = p2.tools_json;
    r2.prompt = b2.ids;
    r2.gen = g2;
    r2.content = "It says hello.";
    const std::string t3 = t2.substr(0, t2.find(R"(],"tools")")) +
                           R"(,{"role":"assistant","content":"It says hello."},{"role":"user","content":"thanks"}],"tools":[)" + kReadFileOA + "]}";
    ChatPlan p3;
    CHECK(parse_chat_request(P(t3), d, &p3, &e));
    const PromptBuild b3 = build_chat_prompt(tmpl, tok, p3.messages, p3.effort, "", true, r2, p3.tools_json);
    CHECK(b3.substituted);
    CHECK(starts_with(b3.ids, cat(b2.ids, g2)));
    CHECK(std::search(b3.ids.begin(), b3.ids.end(), g1.begin(), g1.end()) != b3.ids.end());   // turn 1's ids still there

    // negatives: any mismatch -> the plain encoding
    auto plain_of = [&](const std::string& body, const TurnRecord& r) {
        ChatPlan p;
        ApiError er;
        if (!parse_chat_request(P(body), d, &p, &er)) return false;
        const PromptBuild b = build_chat_prompt(tmpl, tok, p.messages, p.effort, "", true, r, p.tools_json);
        return !b.spliced && !b.substituted && b.ids == plain(tmpl, p.messages, p.effort, p.tools_json);
    };
    auto replace = [](std::string s, const std::string& a, const std::string& b) {
        const size_t i = s.find(a);
        if (i != std::string::npos) s.replace(i, a.size(), b);
        return s;
    };
    CHECK(plain_of(replace(t2, R"(\"a.txt\"})", R"(\"b.txt\"})"), r1));                       // other arguments
    CHECK(plain_of(replace(t2, R"("name":"read_file","arguments")", R"("name":"read","arguments")"), r1));   // other name
    CHECK(plain_of(replace(t2, R"("content":null,"tool_calls")", R"("content":"Sure.","tool_calls")"), r1));   // other text
    CHECK(plain_of(t2.substr(0, t2.rfind("]}")) + "," + kNowOA + "]}", r1));                 // other tool list
    {
        TurnRecord r = r1;
        r.tool_calls.push_back(r.tool_calls[0]);                                                // the model made two calls
        CHECK(plain_of(t2, r));
        r = r1;
        r.tool_calls.clear();
        CHECK(plain_of(t2, r));
    }
    // the client echoes the arguments re-serialized (key order kept): still the same call
    {
        ChatPlan p;
        CHECK(parse_chat_request(P(replace(t2, R"("arguments":"{\"path\":\"a.txt\"}")", R"("arguments":{"path":"a.txt"})")), d, &p, &e));
        CHECK(build_chat_prompt(tmpl, tok, p.messages, p.effort, "", true, r1, p.tools_json).spliced);
    }
}

// ---- engine level: tool requests through Session, multi-turn reuse path A -------------------
static void test_session_tools() {
    app::Engine E;
    init_engine(E, 512);
    Session S(E);
    const NemoTokenizer& tok = *E.tok;
    chat::TemplateConfig tc;
    tc.default_reasoning_effort = "high";
    tc.allowed_reasoning_efforts = {"low", "high", "max"};
    chat::ChatTemplate tmpl(tok, tc);
    GenDefaults d;
    ApiError e;
    auto job_for = [&](Api api, const std::vector<chat::Message>& msgs, const std::string& effort, const std::string& tools_json,
                       const PromptBuild& b) {
        auto j = mkjob(b.ids, 16, api);
        j->spec.record_turn = true;
        j->spec.msgs = msgs;
        j->spec.effort = effort;
        j->spec.tools_json = tools_json;
        j->spec.tools = !tools_json.empty();
        return j;
    };
    // OpenAI: turn 1 with tools; the record carries the tools and the turn's calls
    ChatPlan p1;
    CHECK(parse_chat_request(P(R"({"messages":[{"role":"user","content":"read a.txt"}],"tools":[)" + kReadFileOA + "]}"), d, &p1, &e));
    const PromptBuild b1 = build_chat_prompt(tmpl, tok, p1.messages, p1.effort, "", true, S.record(), p1.tools_json);
    CHECK(std::find(b1.ids.begin(), b1.ids.end(), 5) != b1.ids.end());   // [AVAILABLE_TOOLS]
    auto j1 = job_for(Api::Chat, p1.messages, p1.effort, p1.tools_json, b1);
    S.run(*j1);
    const JobResult r1 = j1->result();
    CHECK(r1.ok);
    const TurnRecord rec1 = S.record();
    CHECK(rec1.valid && rec1.tools_json == p1.tools_json && int(rec1.tool_calls.size()) == r1.tool_calls);
    CHECK(r1.finish != "tool_calls" || r1.tool_calls > 0);
    std::fprintf(stderr, "    (turn 1: %d tool calls, %zu blocks, finish %s)\n", r1.tool_calls, r1.blocks.size(), r1.finish.c_str());
    // turn 2: echo the response as an OpenAI client does (content + tool_calls, no reasoning) + results
    Value msg = *chat_completion_json("c1", 1, "m", r1.content, "", r1.finish, r1.usage, openai_tool_calls(r1.blocks))
                     .find("choices")->items()[0].find("message");
    std::string body = R"({"messages":[{"role":"user","content":"read a.txt"},)" + json::dump(msg);
    if (const Value* tcs = msg.find("tool_calls")) {
        for (const Value& t : tcs->items()) body += R"(,{"role":"tool","tool_call_id":)" + json::dump(*t.find("id")) + R"(,"content":"result"})";
    } else {
        body += R"(,{"role":"user","content":"more"})";
    }
    body += R"(],"tools":[)" + kReadFileOA + "]}";
    ChatPlan p2;
    CHECK(parse_chat_request(P(body), d, &p2, &e));
    const PromptBuild b2 = build_chat_prompt(tmpl, tok, p2.messages, p2.effort, "", true, S.record(), p2.tools_json);
    const bool echoable = !r1.content.empty() || r1.tool_calls > 0;   // an empty reply is dropped by the mapper
    if (echoable) {
        CHECK(b2.spliced || b2.substituted);
        CHECK(starts_with(b2.ids, cat(rec1.prompt, rec1.gen)));
        auto j2 = job_for(Api::Chat, p2.messages, p2.effort, p2.tools_json, b2);
        S.run(*j2);
        CHECK(j2->result().ok && j2->result().path == 'a');
        CHECK_EQ(j2->result().usage.cached, int64_t(rec1.prompt.size() + rec1.gen.size() - 1));
    } else {
        std::fprintf(stderr, "    (turn-1 reply empty: OpenAI echo check skipped)\n");
    }
    // Anthropic: two turns with thinking blocks echoed back
    S.clear_record();
    MessagesPlan m1;
    const std::string a1 = R"({"max_tokens":16,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA + R"(],"messages":[{"role":"user","content":"read b.txt please"}]})";
    CHECK(parse_messages_request(P(a1), d, false, &m1, &e));
    const PromptBuild c1 = build_chat_prompt(tmpl, tok, m1.messages, m1.effort, "", true, S.record(), m1.tools_json);
    auto k1 = job_for(Api::Messages, m1.messages, m1.effort, m1.tools_json, c1);
    S.run(*k1);
    const JobResult q1 = k1->result();
    CHECK(q1.ok);
    Value resp;
    ApiError re;
    if (messages_response_json("msg_1", "m", q1.blocks, true, q1.finish, q1.stop_sequence, q1.usage, &resp, &re) &&
        !resp.find("content")->items().empty()) {
        std::string ab = R"({"max_tokens":16,"thinking":{"type":"adaptive"},"tools":[)" + kReadFileA +
                         R"(],"messages":[{"role":"user","content":"read b.txt please"},{"role":"assistant","content":)" +
                         json::dump(*resp.find("content")) + "},";
        std::string results;
        for (const Value& b : resp.find("content")->items())
            if (b.find("type")->as_string() == "tool_use")
                results += std::string(results.empty() ? "" : ",") + R"({"type":"tool_result","tool_use_id":)" + json::dump(*b.find("id")) + R"(,"content":"ok"})";
        ab += results.empty() ? R"({"role":"user","content":"more"}]})" : R"({"role":"user","content":[)" + results + "]}]}";
        MessagesPlan m2;
        CHECK(parse_messages_request(P(ab), d, false, &m2, &e));
        const TurnRecord rq = S.record();
        const PromptBuild c2 = build_chat_prompt(tmpl, tok, m2.messages, m2.effort, "", true, rq, m2.tools_json);
        CHECK(c2.spliced || c2.substituted);
        CHECK(starts_with(c2.ids, cat(rq.prompt, rq.gen)));
        auto k2 = job_for(Api::Messages, m2.messages, m2.effort, m2.tools_json, c2);
        S.run(*k2);
        CHECK(k2->result().ok && k2->result().path == 'a');
    } else {
        std::fprintf(stderr, "    (anthropic turn 1 not echoable: %s)\n", re.message.c_str());
    }
    // a request without tools never parses tool calls (P1 behaviour), even if the model emits them
    {
        auto j = mkjob(cat({1}, ids_range(21, 20)), 24, Api::Chat);
        S.run(*j);
        CHECK(j->result().ok && j->result().tool_calls == 0 && j->result().finish != "tool_calls");
    }
}

// =====================================================================================
// P4: config (model.advanced.*, slots, respect_dev_lock, idle, new flags), server.lock + dev
// lock, the idle timer / autoload / dev lock in Core, KV slots, a deterministic parser fuzz
// =====================================================================================
static Value P4J(const std::string& s) {
    Value v;
    std::string err;
    if (!json::parse(s, &v, &err)) throw std::runtime_error("test JSON: " + err);
    return v;
}

// Equal JSON values, object members in any order.
static bool same_json(const Value& a, const Value& b) {
    if (a.is_object() != b.is_object()) return false;
    if (!a.is_object()) return json::dump(a) == json::dump(b);
    if (a.members().size() != b.members().size()) return false;
    for (const auto& m : a.members()) {
        const Value* o = b.find(m.first);
        if (!o || !same_json(m.second, *o)) return false;
    }
    return true;
}

static bool has_err(const ConfigReport& r, const std::string& key) {
    for (const auto& e : r.errors)
        if (e.first == key) return true;
    return false;
}

static bool contains(const std::vector<std::string>& v, const std::string& s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static void spit(const std::string& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << s;
}

static bool exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0;
}

static void rm_lockdir(const std::string& d) {
    ::unlink((d + "/owner").c_str());
    ::rmdir(d.c_str());
}

// The document gui/Sources/NemoKit/Config.swift writes for NemoConfig() (key names + order).
static const char* const kGuiDefaultDoc = R"({"version":1,
  "network":{"host":"127.0.0.1","port":6366,"api_key_enabled":false,"cors_origins":[],"max_body_mb":64,"queue_depth":4},
  "model":{"weights_dir":"~/nemo-engine/weights","backend":"metal","ctx":1048576,"arena_mb":"auto-max",
           "memory_target_gb":0,"memory_reserve_gb":6,"dense":"int8",
           "lm_head":"int8","spec":"off","chunk":64,"warm_start":true,"slots":1,"aliases":["mistral-5-nano","nemo"],
           "accept_any_model_name":true,
           "advanced":{"io_threads":4,"prefetch":true,"prefetch_depth":1,"prefetch_width":0,"dense_skip":"router,idx_k",
                       "dense_warm_threads":8,"resident_at_load":true,"sw_dense":"multi","mma_dense":16,"mma_xs":false,
                       "spec_depth":0,"lookup_ngram":3,"lookup_min_ngram":2,"mtp2_thresh":0.6,"mtp2_q2_thresh":0.35,
                       "arena_warm_file":"","arena_warm_interval":60.0,"kernels_dir":"","tekken":"","stall_factor":3.0,
                       "prefix_persist":true,"prefix_persist_file":"","prefix_checkpoints":4,
                       "prefix_spill":true,"prefix_spill_file":"","prefix_spill_min_tokens":1024},
           "respect_dev_lock":true},
  "gen":{"temperature":1.0,"top_p":1.0,"min_p":0.005,"seed":null,"max_tokens_default":4096,"stop":[],"sampling_policy":"client"},
  "reasoning":{"default":"high","policy":"client","expose":"separate","history":"splice"},
  "tools":{"enabled":true},
  "idle":{"minutes":15,"autoload":true,"load_on_start":"eager","on_memory_pressure":true},
  "app":{"launch_at_login":false,"start_server_on_launch":true,"log_level":"info","log_retention_days":7,"log_prompts":false,
         "notifications":{"crash":true,"load_failed":true,"port_busy":true,"clamped":true,"idle_unload":false},
         "updates":{"check":"launch","channel":"main","auto_download":false,"skipped_version":null},
         "engine_path":""}})";

static void test_config_p4() {
    // 1. the GUI's default document: no errors, and the engine options keep their defaults
    {
        ServeConfig c = serve_defaults();
        const app::Opts d0 = c.eng;
        const ConfigReport r = apply_config_doc(P4J(kGuiDefaultDoc), &c);
        CHECK(r.errors.empty());
        for (const auto& e : r.errors) std::fprintf(stderr, "      %s: %s\n", e.first.c_str(), e.second.c_str());
        CHECK(c.slots == 1 && c.respect_dev_lock && c.idle_min == 15 && c.autoload && c.load_on_start == "eager");
        CHECK(c.eng.io_threads == d0.io_threads && c.eng.prefetch == d0.prefetch && c.eng.prefetch_depth == d0.prefetch_depth);
        CHECK(c.eng.prefetch_width == d0.prefetch_width && c.eng.dense_skip == d0.dense_skip && c.eng.warm_threads == d0.warm_threads);
        CHECK(c.eng.resident_at_load == d0.resident_at_load && c.eng.sw_dense == d0.sw_dense && c.eng.mma_dense == d0.mma_dense);
        CHECK(c.eng.mma_xs == d0.mma_xs && c.eng.spec_depth == d0.spec_depth && c.eng.lookup_ngram == d0.lookup_ngram);
        CHECK(c.eng.lookup_min_ngram == d0.lookup_min_ngram && c.eng.mtp2_thresh == d0.mtp2_thresh &&
              c.eng.mtp2_q2_thresh == d0.mtp2_q2_thresh && c.eng.stall_factor == d0.stall_factor);
        CHECK(c.eng.kernels_dir == d0.kernels_dir && c.eng.tekken == d0.tekken && c.eng.arena_warm_file == d0.arena_warm_file);
        CHECK(c.eng.arena_warm_interval == 60.0 && c.eng.arena_warm_interval_set);
        CHECK(c.eng.arena_restore_pct == 50);
        // config_json writes the GUI's values back (floats in their shortest form)
        const Value j = config_json(c);
        const Value& a = *j.find("model")->find("advanced");
        CHECK_STR(json::dump(*a.find("mtp2_thresh")), "0.6");
        CHECK_STR(json::dump(*a.find("mtp2_q2_thresh")), "0.35");
        CHECK(a.find("kernels_dir")->as_string().empty() && a.find("tekken")->as_string().empty() &&
              a.find("arena_warm_file")->as_string().empty());
        CHECK(j.find("model")->find("slots")->as_int() == 1 && j.find("model")->find("respect_dev_lock")->as_bool());
        CHECK(j.find("idle")->find("minutes")->is_integral() && j.find("idle")->find("minutes")->as_int() == 15);
        // unknown GUI keys survive (app.*, idle.on_memory_pressure, tools)
        CHECK(j.find("app")->find("notifications") && j.find("idle")->find("on_memory_pressure") && j.find("tools"));
    }
    // 2. every advanced key maps onto the engine options and round-trips through config_json
    const std::string adv = R"({"model":{"ctx":65536,"slots":2,"respect_dev_lock":false,"advanced":{
        "io_threads":2,"prefetch":false,"prefetch_depth":2,"prefetch_width":16,"dense_skip":"none","dense_warm_threads":0,
        "resident_at_load":false,"sw_dense":"all","mma_dense":0,"mma_xs":true,"spec_depth":5,"lookup_ngram":5,
        "lookup_min_ngram":3,"mtp2_thresh":0.7,"mtp2_q2_thresh":0.25,"arena_warm_file":"/tmp/p4w.bin",
        "arena_warm_interval":5,"arena_restore_pct":25,"kernels_dir":"~/p4k","tekken":"/tmp/p4t.json","stall_factor":4.5,
        "arena_policy":"slru","arena_slru_protected":0.5}},
        "idle":{"minutes":0,"autoload":false,"load_on_start":"lazy"}})";
    const char* home = std::getenv("HOME");
    const std::string H = home ? home : "";
    {
        ServeConfig c = serve_defaults();
        c.eng.weights_dir = "/w";
        const ConfigReport r = apply_config_doc(P4J(adv), &c);
        CHECK(r.errors.empty());
        const app::Opts& e = c.eng;
        CHECK(c.slots == 2 && !c.respect_dev_lock && c.eng.ctx == 65536);
        CHECK(e.io_threads == 2 && !e.prefetch && e.prefetch_depth == 2 && e.prefetch_width == 16 && e.dense_skip == "none");
        CHECK(e.warm_threads == 0 && !e.resident_at_load && e.sw_dense == "all" && e.mma_dense == 0 && e.mma_xs);
        CHECK(e.spec_depth == 5 && e.lookup_ngram == 5 && e.lookup_min_ngram == 3);
        CHECK(e.mtp2_thresh == 0.7f && e.mtp2_q2_thresh == 0.25f && e.stall_factor == 4.5);
        CHECK(e.arena_warm_file == "/tmp/p4w.bin" && e.arena_warm_interval == 5 && e.arena_warm_interval_set);
        CHECK(e.arena_policy == "slru" && e.arena_slru_protected == 0.5);
        CHECK(serve_defaults().eng.arena_policy == "lru");   // default policy unchanged
        CHECK_STR(e.kernels_dir, H + "/p4k");   // ~ expanded
        CHECK(e.tekken == "/tmp/p4t.json");
        CHECK(c.idle_min == 0 && !c.autoload && c.load_on_start == "lazy");
        // round trip: config_json -> a fresh config -> the same options
        const Value j = config_json(c);
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(j, &c2).errors.empty());
        const app::Opts& f = c2.eng;
        CHECK(c2.slots == 2 && !c2.respect_dev_lock && f.io_threads == 2 && !f.prefetch && f.prefetch_depth == 2);
        CHECK(f.prefetch_width == 16 && f.dense_skip == "none" && f.warm_threads == 0 && !f.resident_at_load);
        CHECK(e.arena_restore_pct == 25 && f.arena_restore_pct == 25);
        CHECK(f.sw_dense == "all" && f.mma_dense == 0 && f.mma_xs && f.spec_depth == 5 && f.lookup_ngram == 5);
        CHECK(f.lookup_min_ngram == 3 && f.mtp2_thresh == 0.7f && f.mtp2_q2_thresh == 0.25f && f.stall_factor == 4.5);
        CHECK(f.arena_warm_file == e.arena_warm_file && f.kernels_dir == e.kernels_dir && f.tekken == e.tekken);
        CHECK(f.arena_policy == "slru" && f.arena_slru_protected == 0.5);
        CHECK(c2.idle_min == 0 && !c2.autoload && c2.load_on_start == "lazy");
        CHECK(same_json(config_json(c2), j));
        CHECK_STR(json::dump(*j.find("model")->find("advanced")->find("mtp2_thresh")), "0.7");
    }
    // 3. "" path knobs = the startup value (the flag), so the GUI's "" never clobbers --kernels-dir
    {
        ServeConfig c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--kernels-dir", "/bundle/Resources", "--tekken", "/bundle/tekken.json"}, &c);
        CHECK(c.start_kernels_dir == "/bundle/Resources" && c.eng.kernels_dir == "/bundle/Resources");
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"kernels_dir":"","tekken":""}}})"), &c).errors.empty());
        CHECK(c.eng.kernels_dir == "/bundle/Resources" && c.eng.tekken == "/bundle/tekken.json");
        Value j = config_json(c);
        CHECK(j.find("model")->find("advanced")->find("kernels_dir")->as_string().empty());
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"kernels_dir":"/other/k"}}})"), &c).errors.empty());
        CHECK(c.eng.kernels_dir == "/other/k");
        j = config_json(c);
        CHECK(j.find("model")->find("advanced")->find("kernels_dir")->as_string() == "/other/k");
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"kernels_dir":""}}})"), &c).errors.empty());
        CHECK(c.eng.kernels_dir == "/bundle/Resources");   // back to the startup value
    }
    // 4. tiers: model.advanced.* / slots / respect_dev_lock reload, tekken restart, idle.* live
    {
        ServeConfig cur = serve_defaults();
        cur.eng.ctx = 65536;
        ServeConfig next;
        ConfigReport r = put_config(P4J(R"({"model":{"slots":2,"respect_dev_lock":false,
            "advanced":{"io_threads":2,"mtp2_thresh":0.5,"tekken":"/tmp/x.json","stall_factor":2}},
            "idle":{"minutes":30,"autoload":false}})"), &cur, &next);
        CHECK(r.errors.empty());
        CHECK(contains(r.needs_reload, "model.slots") && contains(r.needs_reload, "model.respect_dev_lock"));
        CHECK(contains(r.needs_reload, "model.advanced.io_threads") && contains(r.needs_reload, "model.advanced.mtp2_thresh"));
        CHECK(contains(r.needs_reload, "model.advanced.stall_factor"));
        CHECK(contains(r.needs_restart, "model.advanced.tekken") && !contains(r.needs_reload, "model.advanced.tekken"));
        CHECK(contains(r.applied, "idle.minutes") && contains(r.applied, "idle.autoload"));
        // live fields land in cur at once; reload fields wait in next
        CHECK(cur.idle_min == 30 && !cur.autoload && cur.slots == 1 && cur.respect_dev_lock && cur.eng.io_threads == 4);
        CHECK(next.slots == 2 && !next.respect_dev_lock && next.eng.io_threads == 2 && next.eng.mtp2_thresh == 0.5f);
        // an unchanged value is not reported
        ServeConfig n2;
        r = put_config(P4J(R"({"model":{"advanced":{"io_threads":4}},"idle":{"minutes":30}})"), &cur, &n2);
        CHECK(r.errors.empty() && r.needs_reload.empty() && r.applied.empty());
    }
    // 5. validation, incl. the cross-key rules
    {
        ServeConfig c = serve_defaults();
        ConfigReport r = apply_config_doc(P4J(R"({"model":{"slots":3,"respect_dev_lock":"yes","advanced":{
            "io_threads":65,"prefetch":1,"prefetch_depth":3,"prefetch_width":-1,"dense_skip":7,"dense_warm_threads":65,
            "sw_dense":"wide","mma_dense":-1,"spec_depth":99,"lookup_ngram":0,"mtp2_thresh":1.5,"mtp2_q2_thresh":"x",
            "arena_warm_file":3,"arena_restore_pct":101,"arena_warm_interval":-1,"kernels_dir":false,"stall_factor":0.5,
            "arena_policy":"arc","arena_slru_protected":1.0}},
            "idle":{"minutes":721,"autoload":"on","load_on_start":"later"}})"), &c);
        for (const char* k : {"model.slots", "model.respect_dev_lock", "model.advanced.io_threads", "model.advanced.prefetch",
                              "model.advanced.prefetch_depth", "model.advanced.prefetch_width", "model.advanced.dense_skip",
                              "model.advanced.dense_warm_threads", "model.advanced.sw_dense", "model.advanced.mma_dense",
                              "model.advanced.spec_depth", "model.advanced.lookup_ngram", "model.advanced.mtp2_thresh",
                              "model.advanced.mtp2_q2_thresh", "model.advanced.arena_warm_file",
                              "model.advanced.arena_restore_pct", "model.advanced.arena_warm_interval", "model.advanced.kernels_dir", "model.advanced.stall_factor",
                              "model.advanced.arena_policy", "model.advanced.arena_slru_protected",
                              "idle.minutes", "idle.autoload", "idle.load_on_start"}) {
            if (!has_err(r, k)) std::fprintf(stderr, "      missing error for %s\n", k);
            CHECK(has_err(r, k));
        }
        c = serve_defaults();   // ctx 1048576
        r = apply_config_doc(P4J(R"({"model":{"slots":2}})"), &c);
        CHECK(has_err(r, "model.slots") && r.errors.size() == 1);
        c = serve_defaults();
        CHECK(apply_config_doc(P4J(R"({"model":{"slots":2,"ctx":262144}})"), &c).errors.empty());
        c = serve_defaults();
        r = apply_config_doc(P4J(R"({"model":{"advanced":{"lookup_ngram":2,"lookup_min_ngram":3}}})"), &c);
        CHECK(has_err(r, "model.advanced.lookup_ngram"));
        c = serve_defaults();
        r = apply_config_doc(P4J(R"({"model":{"spec":"mtp","advanced":{"spec_depth":5}}})"), &c);
        CHECK(has_err(r, "model.advanced.spec_depth"));
        c = serve_defaults();
        CHECK(apply_config_doc(P4J(R"({"model":{"spec":"lookup","advanced":{"spec_depth":5}}})"), &c).errors.empty());
        c = serve_defaults();
        CHECK(has_err(apply_config_doc(P4J(R"({"idle":{"minutes":1.5}})"), &c), "idle.minutes"));   // config: integer minutes
        c = serve_defaults();
        CHECK(apply_config_doc(P4J(R"({"idle":{"minutes":720}})"), &c).errors.empty() && c.idle_min == 720);
        // PUT: a cross error rejects the whole document (nothing applied)
        ServeConfig cur = serve_defaults(), next;
        r = put_config(P4J(R"({"model":{"slots":2},"idle":{"minutes":5}})"), &cur, &next);
        CHECK(has_err(r, "model.slots") && cur.idle_min == 15);
    }
    // 6. flags: --idle-min (fractions for tests), --slots, --respect-dev-lock, lock paths (flag > env > default)
    {
        const char* old_lock = std::getenv("NEMO_LOCK_FILE");
        const char* old_dev = std::getenv("NEMO_DEV_LOCK_DIR");
        const std::string save_lock = old_lock ? old_lock : "", save_dev = old_dev ? old_dev : "";
        ::unsetenv("NEMO_LOCK_FILE");
        ::unsetenv("NEMO_DEV_LOCK_DIR");
        ServeConfig c = serve_defaults();
        parse_args({"--weights-dir", "/w"}, &c);
        CHECK_STR(c.lock_file, H + "/Library/Application Support/NemoEngine/server.lock");
        CHECK_STR(c.dev_lock_dir, H + "/nemo-engine/.realrun.lockdir");
        CHECK_STR(default_server_lock_path(), c.lock_file);
        CHECK_STR(default_dev_lock_dir(), c.dev_lock_dir);
        CHECK(c.idle_min == 15 && c.autoload && c.slots == 1 && c.respect_dev_lock);
        ::setenv("NEMO_LOCK_FILE", "/tmp/env.lock", 1);
        ::setenv("NEMO_DEV_LOCK_DIR", "~/env.lockdir", 1);
        c = serve_defaults();
        parse_args({"--weights-dir", "/w"}, &c);
        CHECK(c.lock_file == "/tmp/env.lock");
        CHECK_STR(c.dev_lock_dir, H + "/env.lockdir");
        c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--lock-file", "/tmp/flag.lock", "--dev-lock-dir", "/tmp/flag.lockdir", "--idle-min", "0.02",
                    "--autoload", "off", "--slots", "2", "--ctx", "4096", "--respect-dev-lock", "off"}, &c);
        CHECK(c.lock_file == "/tmp/flag.lock" && c.dev_lock_dir == "/tmp/flag.lockdir");
        CHECK(c.idle_min == 0.02 && !c.autoload && c.slots == 2 && !c.respect_dev_lock);
        CHECK(std::fabs(Core::idle_seconds(c) - 1.2) < 1e-9);
        const Value j = config_json(c);
        CHECK(j.find("idle")->find("minutes")->is_number() && !j.find("idle")->find("minutes")->is_integral());
        ::unsetenv("NEMO_LOCK_FILE");
        ::unsetenv("NEMO_DEV_LOCK_DIR");
        if (old_lock) ::setenv("NEMO_LOCK_FILE", save_lock.c_str(), 1);
        if (old_dev) ::setenv("NEMO_DEV_LOCK_DIR", save_dev.c_str(), 1);
        c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--idle-min", "0"}, &c);
        CHECK(c.idle_min == 0 && Core::idle_seconds(c) == 0);
        auto usage = [](std::vector<std::string> a) {
            a.insert(a.begin(), {"--weights-dir", "/w"});
            ServeConfig x = serve_defaults();
            try {
                parse_args(std::move(a), &x);
            } catch (const app::UsageError&) {
                return true;
            }
            return false;
        };
        CHECK(usage({"--idle-min", "0.01"}) && usage({"--idle-min", "721"}) && usage({"--idle-min", "x"}));
        CHECK(usage({"--slots", "3"}) && usage({"--slots", "0"}));
        CHECK(usage({"--slots", "2"}));                         // default ctx 1048576 > 262144
        CHECK(!usage({"--slots", "2", "--ctx", "262144"}));
        CHECK(usage({"--respect-dev-lock", "maybe"}));
        // the config file's cross rules are checked after the flags: file slots 2 + flag --ctx works
        const std::string cfgp = g_dir + "/p4_config.json";
        spit(cfgp, R"({"model":{"slots":2},"idle":{"minutes":7}})");
        CHECK(usage({"--config", cfgp}));
        c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--config", cfgp, "--ctx", "8192"}, &c);
        CHECK(c.slots == 2 && c.eng.ctx == 8192 && c.idle_min == 7);
        c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--config", cfgp, "--ctx", "8192", "--slots", "1", "--idle-min", "3"}, &c);   // flags > file
        CHECK(c.slots == 1 && c.idle_min == 3);
    }
    // 7. arena auto plans one context window per slot (exact planned bytes: see test_arena_automax)
    CHECK(auto_arena_bytes(64ull << 30, 4800000000ull, 2 * 5599789056ull, 0) <= auto_arena_bytes(64ull << 30, 4800000000ull, 5599789056ull, 0));
}

// P5 (design §11): app.updates.* are GUI keys the server validates, keeps (restart tier) and writes back.
static void test_config_p5() {
    auto has_err = [](const ConfigReport& r, const char* k) {
        for (const auto& e : r.errors)
            if (e.first == k) return true;
        return false;
    };
    auto contains = [](const std::vector<std::string>& v, const char* k) { return std::find(v.begin(), v.end(), k) != v.end(); };
    // 1. the GUI default document: defaults, and config_json writes them back in the same shape
    {
        ServeConfig c = serve_defaults();
        CHECK(c.updates.check == "launch" && c.updates.channel == "main" && !c.updates.auto_download && !c.updates.skipped_set);
        const ConfigReport r = apply_config_doc(P4J(kGuiDefaultDoc), &c);
        CHECK(r.errors.empty());
        const Value j = config_json(c);
        const Value* u = j.find("app") ? j.find("app")->find("updates") : nullptr;
        CHECK(u != nullptr && u->is_object());
        if (u) {
            CHECK_STR(json::dump(*u), R"({"check":"launch","channel":"main","auto_download":false,"skipped_version":null})");
        }
        // a document without app.updates (the design §4 example of P1-P4) gets the defaults written back
        ServeConfig d = serve_defaults();
        CHECK(apply_config_doc(P4J(R"({"app":{"log_level":"warn"}})"), &d).errors.empty());
        const Value dj = config_json(d);
        const Value* du = dj.find("app")->find("updates");
        CHECK(du && du->find("check")->as_string() == "launch" && du->find("skipped_version")->is_null());
    }
    // 2. every value round-trips (config_json -> a fresh config -> the same document)
    {
        ServeConfig c = serve_defaults();
        c.eng.weights_dir = "/w";   // config_json writes it; "" is not a valid model.weights_dir
        const ConfigReport r = apply_config_doc(P4J(R"({"app":{"updates":{"check":"daily","channel":"releases",
            "auto_download":true,"skipped_version":"0123456789abcdef0123456789abcdef01234567","future_key":1}}})"), &c);
        CHECK(r.errors.empty());
        CHECK(c.updates.check == "daily" && c.updates.channel == "releases" && c.updates.auto_download);
        CHECK(c.updates.skipped_set && c.updates.skipped_version == "0123456789abcdef0123456789abcdef01234567");
        const Value j = config_json(c);
        CHECK(j.find("app")->find("updates")->find("future_key") != nullptr);   // unknown keys kept
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(j, &c2).errors.empty());
        CHECK(c2.updates.check == "daily" && c2.updates.channel == "releases" && c2.updates.auto_download);
        CHECK(c2.updates.skipped_set && c2.updates.skipped_version == c.updates.skipped_version);
        CHECK(same_json(config_json(c2), j));
        // clearing the skip (null) round-trips too
        CHECK(apply_config_doc(P4J(R"({"app":{"updates":{"skipped_version":null}}})"), &c2).errors.empty());
        CHECK(!c2.updates.skipped_set && config_json(c2).find("app")->find("updates")->find("skipped_version")->is_null());
        // a release tag is a valid skipped_version
        CHECK(apply_config_doc(P4J(R"({"app":{"updates":{"skipped_version":"v0.2.0"}}})"), &c2).errors.empty());
        CHECK(c2.updates.skipped_version == "v0.2.0");
    }
    // 3. validation: every key named, nothing applied on error
    {
        ServeConfig c = serve_defaults();
        ConfigReport r = apply_config_doc(P4J(R"({"app":{"updates":{"check":"hourly","channel":"beta","auto_download":"yes",
            "skipped_version":""}}})"), &c);
        for (const char* k : {"app.updates.check", "app.updates.channel", "app.updates.auto_download", "app.updates.skipped_version"}) {
            if (!has_err(r, k)) std::fprintf(stderr, "      missing error for %s\n", k);
            CHECK(has_err(r, k));
        }
        CHECK(has_err(apply_config_doc(P4J(R"({"app":{"updates":{"skipped_version":"has space"}}})"), &c), "app.updates.skipped_version"));
        CHECK(has_err(apply_config_doc(P4J(R"({"app":{"updates":{"skipped_version":7}}})"), &c), "app.updates.skipped_version"));
        CHECK(has_err(apply_config_doc(P4J(("{\"app\":{\"updates\":{\"skipped_version\":\"" + std::string(129, 'a') + "\"}}}").c_str()), &c),
                      "app.updates.skipped_version"));
        CHECK(apply_config_doc(P4J(("{\"app\":{\"updates\":{\"skipped_version\":\"" + std::string(128, 'a') + "\"}}}").c_str()), &c).errors.empty());
        CHECK(has_err(apply_config_doc(P4J(R"({"app":{"updates":[1]}})"), &c), "app.updates"));
        CHECK(apply_config_doc(P4J(R"({"app":{"updates":null}})"), &c).errors.empty());
    }
    // 4. PUT: app.updates.* are restart tier (the GUI does not show a restart banner for app.* keys);
    //    nothing changes live, and the validated values wait in `next`
    {
        ServeConfig cur = serve_defaults(), next;
        ConfigReport r = put_config(P4J(R"({"app":{"updates":{"check":"off","skipped_version":"abc1234"}},"gen":{"temperature":0.5}})"),
                                    &cur, &next);
        CHECK(r.errors.empty());
        CHECK(contains(r.needs_restart, "app.updates.check") && contains(r.needs_restart, "app.updates.skipped_version"));
        CHECK(!contains(r.applied, "app.updates.check") && !contains(r.needs_reload, "app.updates.check"));
        CHECK(contains(r.applied, "gen.temperature"));
        CHECK(cur.updates.check == "launch" && next.updates.check == "off" && next.updates.skipped_version == "abc1234");
        // a bad update key rejects the whole PUT
        r = put_config(P4J(R"({"app":{"updates":{"channel":"nightly"}},"gen":{"temperature":0.25}})"), &cur, &next);
        CHECK(has_err(r, "app.updates.channel") && cur.gen.temperature == 0.5);
    }
    // 5. --config file: a bad update key is a usage error naming it
    {
        const std::string cfgp = g_dir + "/p5_config.json";
        spit(cfgp, R"({"app":{"updates":{"check":"weekly"}}})");
        ServeConfig c = serve_defaults();
        bool named = false;
        try {
            parse_args({"--weights-dir", "/w", "--config", cfgp}, &c);
        } catch (const app::UsageError& e) {
            named = std::string(e.what()).find("app.updates.check") != std::string::npos;
        }
        CHECK(named);
        spit(cfgp, R"({"app":{"updates":{"check":"daily","channel":"main","auto_download":false,"skipped_version":null}}})");
        c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--config", cfgp}, &c);
        CHECK(c.updates.check == "daily");
    }
}

static void test_locks() {
    const std::string base = g_dir + "/locks";
    const std::string p = base + "/sub/server.lock";
    ::unlink(p.c_str());
    std::string err;
    {
        ServerLock a;
        Value h;
        CHECK(a.acquire(p, &h, &err) == ServerLock::kOk && a.held());
        struct stat st;
        CHECK(::stat(p.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
        CHECK(::stat((base + "/sub").c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
        const std::string txt = server_lock_json(int(getpid()), "127.0.0.1", 6366, 1700000000, "0.1.0", "tok-1", "abc123");
        CHECK(a.write(txt, &err));
        Value j;
        CHECK(json::parse(slurp(p), &j));
        std::vector<std::string> keys;
        for (const auto& m : j.members()) keys.push_back(m.first);
        const std::vector<std::string> want = {"pid", "host", "port", "started_at", "version", "admin_token", "build"};
        CHECK(keys == want);
        CHECK(j.find("pid")->as_int() == getpid() && j.find("host")->as_string() == "127.0.0.1" && j.find("port")->as_int() == 6366);
        CHECK(j.find("started_at")->as_int() == 1700000000 && j.find("version")->as_string() == "0.1.0");
        CHECK(j.find("admin_token")->as_string() == "tok-1");
        // contention: flock belongs to the open file description, so a second open in this process conflicts
        ServerLock b;
        Value h2;
        CHECK(b.acquire(p, &h2, &err) == ServerLock::kHeld && !b.held());
        CHECK(h2.is_object() && h2.find("pid") && h2.find("pid")->as_int() == getpid() && h2.find("port")->as_int() == 6366);
        // a shorter rewrite leaves no tail of the old text; the lock moved to the new inode with it
        struct stat s0;
        CHECK(::stat(p.c_str(), &s0) == 0);
        CHECK(a.write(server_lock_json(int(getpid()), "127.0.0.1", 1, 1, "0", "", "b"), &err));
        CHECK(json::parse(slurp(p), &j) && j.find("port")->as_int() == 1 && j.find("admin_token")->as_string().empty());
        CHECK(::stat(p.c_str(), &st) == 0 && st.st_ino != s0.st_ino && (st.st_mode & 0777) == 0600);   // renamed over
        CHECK(b.acquire(p, &h2, &err) == ServerLock::kHeld && h2.find("port")->as_int() == 1);
        CHECK(!exists(p + ".tmp." + std::to_string(getpid())));
        a.release();
        CHECK(!exists(p) && !a.held());
        // released -> the second one gets it
        CHECK(b.acquire(p, &h2, &err) == ServerLock::kOk);
        b.release();
    }
    {
        // stale: a file left behind by a dead holder (no flock on it) is taken over, mode reset to 0600
        spit(p, R"({"pid":999999,"host":"127.0.0.1","port":1})");
        ::chmod(p.c_str(), 0644);
        ServerLock c;
        Value h;
        CHECK(c.acquire(p, &h, &err) == ServerLock::kOk);
        struct stat st;
        CHECK(::stat(p.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
        CHECK(c.write(server_lock_json(int(getpid()), "127.0.0.1", 7, 1, "0", "", "b"), &err));
        Value j;
        CHECK(json::parse(slurp(p), &j) && j.find("pid")->as_int() == getpid());
        // release removes the path only while it is still our inode
        spit(p + ".new", "{\"pid\":1}");
        CHECK(::rename((p + ".new").c_str(), p.c_str()) == 0);
        c.release();
        CHECK(exists(p) && slurp(p) == "{\"pid\":1}");
        ::unlink(p.c_str());
    }
    {
        // a lock path under a regular file cannot be created
        spit(base + "/plain", "x");
        ServerLock d;
        Value h;
        CHECK(d.acquire(base + "/plain/server.lock", &h, &err) == ServerLock::kError && !err.empty());
    }
    // ---- dev lock (tools/realrun_lock.sh protocol) ----
    const std::string dd = base + "/dev/.realrun.lockdir";
    rm_lockdir(dd);
    const std::string line = dev_lock_owner_line("nemo serve (port 6366)");
    CHECK(line.size() > 9 && line[2] == ':' && line[5] == ':' && line[8] == ' ');
    CHECK(line.find(" pid=" + std::to_string(getpid()) + " nemo serve (port 6366)") == 8);
    CHECK(owner_pid(line) == getpid() && owner_pid("12:00:00 pid=42 x") == 42 && owner_pid("no pid") == 0);
    std::string owner;
    {
        DevLock x;
        CHECK(x.acquire(dd, line, &owner, &err) == DevLock::kOk && x.held());
        CHECK(slurp(dd + "/owner") == line + "\n");
        DevLock y;
        CHECK(y.acquire(dd, dev_lock_owner_line("other"), &owner, &err) == DevLock::kHeld && !y.held());
        CHECK(owner == line);
        x.release();
        CHECK(!exists(dd));
    }
    {
        // a held lock owned by a live process (pid 1 = launchd) is respected
        ::mkdir((base + "/dev").c_str(), 0755);
        ::mkdir(dd.c_str(), 0755);
        spit(dd + "/owner", "10:00:00 pid=1 bench_real.sh\n");
        DevLock y;
        CHECK(y.acquire(dd, line, &owner, &err) == DevLock::kHeld && owner == "10:00:00 pid=1 bench_real.sh");
        CHECK(slurp(dd + "/owner") == "10:00:00 pid=1 bench_real.sh\n");
        rm_lockdir(dd);
    }
    {
        // stale: the owner's pid is gone (SIGKILL / crash) -> taken over
        const pid_t k = ::fork();
        if (k == 0) ::_exit(0);
        int wst = 0;
        ::waitpid(k, &wst, 0);
        ::mkdir(dd.c_str(), 0755);
        spit(dd + "/owner", "10:00:00 pid=" + std::to_string(k) + " bench_real.sh\n");
        DevLock y;
        CHECK(y.acquire(dd, line, &owner, &err) == DevLock::kOk && y.held());
        CHECK(slurp(dd + "/owner") == line + "\n");
        // release only while it is ours: someone replaced the owner -> left alone
        spit(dd + "/owner", "10:00:01 pid=1 someone else\n");
        y.release();
        CHECK(exists(dd) && !y.held());
        rm_lockdir(dd);
    }
    {
        // the async-signal-safe cleanup (second signal / crash path) removes a held lockdir
        DevLock z;
        CHECK(z.acquire(dd, line, &owner, &err) == DevLock::kOk);
        DevLock::signal_cleanup();
        CHECK(!exists(dd));
        DevLock::signal_cleanup();   // idempotent
        z.release();                 // harmless after the cleanup
        CHECK(!exists(dd));
    }
    {
        // an empty owner file (the holder between its mkdir and its write) counts as held
        ::mkdir(dd.c_str(), 0755);
        DevLock y;
        CHECK(y.acquire(dd, line, &owner, &err) == DevLock::kHeld && owner.empty());
        rm_lockdir(dd);
    }
}

namespace {
struct Captured {
    std::mutex mu;
    std::vector<std::string> lines;   // "<ev> <json line>"
    void add(const char* ev, const std::string& l) {
        std::lock_guard<std::mutex> g(mu);
        lines.push_back(std::string(ev) + " " + l);
    }
    // the first line of event ev containing all of `needles`
    std::string find(const char* ev, std::initializer_list<const char*> needles = {}) {
        std::lock_guard<std::mutex> g(mu);
        for (const std::string& l : lines) {
            if (l.compare(0, std::strlen(ev) + 1, std::string(ev) + " ") != 0) continue;
            bool all = true;
            for (const char* n : needles) all = all && l.find(n) != std::string::npos;
            if (all) return l;
        }
        return "";
    }
    int count(const char* ev) {
        std::lock_guard<std::mutex> g(mu);
        int n = 0;
        for (const std::string& l : lines) n += l.compare(0, std::strlen(ev) + 1, std::string(ev) + " ") == 0;
        return n;
    }
    // index of the first line of event ev containing all of `needles` (-1: none)
    int pos(const char* ev, std::initializer_list<const char*> needles = {}) {
        std::lock_guard<std::mutex> g(mu);
        for (size_t i = 0; i < lines.size(); ++i) {
            const std::string& l = lines[i];
            if (l.compare(0, std::strlen(ev) + 1, std::string(ev) + " ") != 0) continue;
            bool all = true;
            for (const char* n : needles) all = all && l.find(n) != std::string::npos;
            if (all) return int(i);
        }
        return -1;
    }
};

template <class F>
bool wait_for(F f, double secs) {
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
        if (f()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return f();
}

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// A Core over the synthetic model, set up the way serve_main does (tokenizer + template first,
// the diag sink captured).
struct CoreRig {
    app::Engine E;
    Captured cap;
    // perf2-pressure-guard: every rig gets a scripted memory-pressure probe (never the host's: a
    // real critical level must not unload the model under unrelated tests), sampled every 25 ms so
    // the idle timer and the pressure watch share the engine thread's wait in every Core test
    std::atomic<int> mem_level{int(MemPressure::Normal)};
    std::atomic<int> mem_pattern{0};   // 1: critical, critical, normal, ... (never 3 critical in a row)
    std::atomic<int> mem_calls{0};
    std::unique_ptr<Core> core;
    CoreRig(double idle_min, bool autoload, const std::string& devdir, bool respect = true, int slots = 1,
            const std::function<void(ServeConfig&)>& tweak = nullptr, int mem_interval_ms = 25) {
        E.log.set_stderr_mirror(false);
        E.tok = std::make_shared<NemoTokenizer>(model_dir() + "/tekken.json");
        chat::TemplateConfig tc;
        E.tmpl = std::make_shared<chat::ChatTemplate>(*E.tok, tc);
        ServeConfig c = serve_defaults();
        c.eng.cmd = "serve";
        c.eng.weights_dir = model_dir();
        c.eng.backend = "cpu";
        c.eng.ctx = 256;
        c.eng.arena_mb = 1;
        c.eng.chunk = 16;
        c.eng.arena_warm = false;
        c.eng.warm_threads = 0;
        c.arena_auto = false;
        c.eng.arena_size_policy.clear();
        c.eng.prefix_persist = false;
        c.eng.prefix_persist_file.clear();
        c.eng.prefix_checkpoints = 0;
        c.eng.prefix_spill = false;
        c.eng.prefix_spill_file.clear();
        c.idle_min = idle_min;
        c.autoload = autoload;
        c.respect_dev_lock = respect;
        c.dev_lock_dir = devdir;
        c.slots = slots;
        if (tweak) tweak(c);
        E.o = c.eng;
        core.reset(new Core(c, E));
        core->tok = E.tok;
        core->tmpl = E.tmpl;
        core->set_memory_probe(
            [this] {
                const int n = mem_calls.fetch_add(1);
                MemSample s;
                s.level = mem_pattern.load() == 1 ? (n % 3 == 2 ? MemPressure::Normal : MemPressure::Critical)
                                                  : MemPressure(mem_level.load());
                s.avail_bytes = 3ull << 30;
                s.avail_ok = true;
                return s;
            },
            mem_interval_ms);
        E.log.set_sink([this](diag::Level, const char* ev, const std::string& l) { cap.add(ev, l); }, diag::Level::Info);
    }
    ~CoreRig() {
        core.reset();
        E.log.set_sink(nullptr, diag::Level::Info);
    }
    bool wait_state(State s, double secs = 30) {
        return wait_for([&] { return core->state() == s; }, secs);
    }
    std::shared_ptr<Job> run(uint64_t seed, int max_tokens = 4) {
        auto j = mkjob(cat({1}, ids_range(seed, 12)), max_tokens);
        int ahead = 0;
        bool autoload = false;
        if (core->submit(j, &ahead, &autoload) != Core::kAdmitted) return nullptr;
        if (!wait_for([&] { return j->done(); }, 60)) return nullptr;
        return j;
    }
};
}  // namespace

static void test_core_idle() {
    const std::string dl = g_dir + "/core_dev/.realrun.lockdir";
    rm_lockdir(dl);
    const std::string me = "pid=" + std::to_string(getpid()) + " ";
    // ---- idle unload -> autoload -> the timer restarts at the end of each request ----
    {
        CoreRig R(0.005, true, dl);   // 0.3 s
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        Value st = R.core->status_json();
        const Value* id = st.find("idle");
        CHECK(id && id->find("timer")->as_string() == "active" && id->find("autoload")->as_bool());
        CHECK(id->find("unload_at")->is_integral() && id->find("unload_at")->as_int() >= int64_t(std::time(nullptr)));
        CHECK(std::fabs(id->find("seconds")->as_number() - 0.3) < 1e-9 && id->find("minutes")->as_int() == 1);
        const Value* dv = st.find("dev_lock");
        CHECK(dv && dv->find("held")->as_bool() && dv->find("respect")->as_bool() && dv->find("path")->as_string() == dl);
        CHECK(dv->find("owner")->is_string() && dv->find("owner")->as_string().find(me + "nemo serve") != std::string::npos);
        CHECK(slurp(dl + "/owner").find(me + "nemo serve") != std::string::npos);
        // status reads do not move the deadline
        const int64_t u1 = id->find("unload_at")->as_int();
        for (int i = 0; i < 5; ++i) R.core->status_json();
        const int64_t u2 = R.core->status_json().find("idle")->find("unload_at")->as_int();
        CHECK(u2 - u1 <= 1 && u2 >= u1);
        // expiry: unloaded (reason idle), dev lock released, tokenizer kept
        CHECK(R.wait_state(State::Unloaded, 10));
        st = R.core->status_json();
        CHECK(st.find("reason")->as_string() == "idle" && !st.find("model")->find("loaded")->as_bool());
        CHECK(st.find("idle")->find("unload_at")->is_null() && st.find("idle")->find("timer")->as_string() == "active");
        CHECK(!st.find("dev_lock")->find("held")->as_bool() && !exists(dl));
        CHECK(!R.E.m && R.E.tok && R.E.tmpl);
        const std::string iu = R.cap.find("idle_unload", {"\"snapshot\":\"off\"", "\"minutes\":0.005"});
        CHECK(!iu.empty());
        CHECK(!R.cap.find("dev_lock", {"\"action\":\"released\""}).empty());
        // autoload: the request starts the load and waits for it
        auto j = mkjob(cat({1}, ids_range(31, 12)), 4);
        int ahead = -1;
        bool autoload = false;
        ApiError e;
        CHECK(R.core->admissible(&e));
        CHECK(R.core->submit(j, &ahead, &autoload) == Core::kAdmitted && autoload && ahead == 0);
        CHECK(wait_for([&] { return j->done(); }, 60));
        CHECK(j->result().ok && j->result().usage.completion == 4);
        CHECK(!R.cap.find("model_load", {"\"trigger\":\"request\"", "\"waiting\":1"}).empty());
        CHECK(R.core->status_json().find("dev_lock")->find("held")->as_bool());
        // a request in the middle of the idle period postpones the unload to a full period after it
        CHECK(R.wait_state(State::Ready, 10));
        std::this_thread::sleep_for(std::chrono::milliseconds(180));
        CHECK(R.core->state() == State::Ready);
        auto t_mid = std::chrono::steady_clock::now();
        auto k = R.run(32);
        CHECK(k && k->result().ok);
        const auto t_end = std::chrono::steady_clock::now();
        // (the synthetic unload takes well under a millisecond: watch for leaving ready)
        CHECK(wait_for([&] { const State x = R.core->state(); return x == State::Unloading || x == State::Unloaded; }, 10));
        const double after_end = since(t_end), after_mid = since(t_mid);
        CHECK(after_end >= 0.27);
        CHECK(after_mid >= 0.27);
        if (after_end < 0.27) std::fprintf(stderr, "      unload %.3f s after the request end\n", after_end);
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(R.cap.count("idle_unload") == 2);
        R.core->stop();
    }
    CHECK(!exists(dl));
    // ---- autoload off: 503 model_not_loaded; an admin load still works ----
    {
        CoreRig R(0.005, false, dl);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(R.wait_state(State::Unloaded, 10));
        auto j = mkjob(cat({1}, ids_range(33, 12)), 2);
        int ahead = 0;
        bool autoload = true;
        CHECK(R.core->submit(j, &ahead, &autoload) == Core::kNotLoaded && !autoload);
        ApiError e;
        CHECK(!R.core->admissible(&e) && e.status == 503 && e.code == "model_not_loaded");
        CHECK(e.message.find("autoload is off") != std::string::npos);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK(R.core->state() == State::Unloaded);   // no load was started
        std::string msg;
        CHECK(R.core->request_load(&msg) == 202);
        CHECK(R.wait_state(State::Ready));
        R.core->stop();
    }
    // ---- idle.minutes 0: timer off ----
    {
        CoreRig R(0, true, dl);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        const Value st = R.core->status_json();
        CHECK(st.find("idle")->find("timer")->as_string() == "off" && st.find("idle")->find("unload_at")->is_null());
        CHECK(st.find("idle")->find("minutes")->as_int() == 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK(R.core->state() == State::Ready);
        // a live PUT turns it on: the engine thread picks up the new deadline
        CHECK(R.core->put_config(P4J(R"({"idle":{"minutes":1}})")).errors.empty());
        const Value s2 = R.core->status_json();
        CHECK(s2.find("idle")->find("timer")->as_string() == "active" && s2.find("idle")->find("unload_at")->is_integral());
        R.core->stop();
    }
    // ---- lazy start: unloaded (startup); the first request loads ----
    {
        CoreRig R(0, true, dl);
        R.core->start(false);
        CHECK(R.wait_state(State::Unloaded, 5));
        CHECK(R.core->status_json().find("reason")->as_string() == "startup" && !exists(dl));
        auto j = R.run(34);
        CHECK(j && j->result().ok);
        CHECK(R.core->loaded() && exists(dl));
        R.core->stop();
    }
    CHECK(!exists(dl));
    // ---- dev lock held by another run: the load fails fast with the owner; autoload backs off ----
    {
        ::mkdir((g_dir + "/core_dev").c_str(), 0755);
        ::mkdir(dl.c_str(), 0755);
        const std::string foreign = "09:30:00 " + me + "bench_real.sh --long";
        spit(dl + "/owner", foreign + "\n");
        CoreRig R(0.005, true, dl);
        const auto t0 = std::chrono::steady_clock::now();
        R.core->start(true);
        CHECK(R.wait_state(State::Error, 10));
        CHECK(since(t0) < 2.0);
        Value st = R.core->status_json();
        CHECK(st.find("reason")->as_string() == "dev_lock");
        const std::string merr = st.find("model")->find("error")->as_string();
        CHECK(merr.find("dev lock held by '" + foreign + "'") == 0 && merr.find("respect_dev_lock") != std::string::npos);
        CHECK(!st.find("dev_lock")->find("held")->as_bool() && st.find("dev_lock")->find("owner")->as_string() == foreign);
        CHECK(!R.cap.find("dev_lock", {"\"action\":\"refused\""}).empty());
        CHECK(slurp(dl + "/owner") == foreign + "\n");   // not touched
        // autoload within the 5 s backoff -> 503 with the load error (no load storm)
        auto j = mkjob(cat({1}, ids_range(35, 12)), 2);
        int ahead = 0;
        CHECK(R.core->submit(j, &ahead) == Core::kNotLoaded);
        ApiError e = R.core->not_loaded_error();
        CHECK(e.status == 503 && e.message.find("dev lock held") != std::string::npos);
        // the dev run ends -> an admin load succeeds and takes the lock
        rm_lockdir(dl);
        std::string msg;
        CHECK(R.core->request_load(&msg) == 202);
        CHECK(R.wait_state(State::Ready));
        st = R.core->status_json();
        CHECK(st.find("dev_lock")->find("held")->as_bool() && st.find("model")->find("error")->is_null());
        CHECK(slurp(dl + "/owner").find(me + "nemo serve") != std::string::npos);
        // admin unload releases it
        CHECK(R.core->request_unload(false, &msg) == 202);
        CHECK(R.wait_state(State::Unloaded));
        CHECK(!exists(dl) && R.core->status_json().find("reason")->as_string() == "manual");
        R.core->stop();
    }
    // ---- respect_dev_lock off: a held lockdir does not block the load ----
    {
        ::mkdir(dl.c_str(), 0755);
        spit(dl + "/owner", "09:30:00 " + me + "bench_real.sh\n");
        CoreRig R(0, true, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(!R.core->status_json().find("dev_lock")->find("held")->as_bool());
        R.core->stop();
        CHECK(exists(dl));   // someone else's: left alone
        rm_lockdir(dl);
    }
    // ---- the lock is held until the Core goes away (shutdown releases it) ----
    {
        {
            CoreRig R(0, true, dl);
            R.core->start(true);
            CHECK(R.wait_state(State::Ready));
            CHECK(exists(dl));
            R.core->stop();
            app::unload(R.E, false);
        }
        CHECK(!exists(dl));
    }
}

// perf-cancel-metrics: cancels during prefill through the Core (admin cancel, client
// disconnect): the request event carries prompt / cached / prefilled tokens, prefill_ms, path and
// the cancel reason; status totals and the summary count the cancelled prefill; the retry reuses
// the kept prefix (spec off).
static void test_core_cancel() {
    setenv("NEMO_TEST_PREFILL_DELAY_MS", "15", 1);   // read by the Core constructor
    {
        CoreRig R(0, true, g_dir + "/core_cancel/.realrun.lockdir", false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        const std::vector<int32_t> P = cat({1}, ids_range(51, 150));
        int64_t kept = 0;
        for (int pass = 0; pass < 2; ++pass) {   // 0: POST /admin/cancel, 1: client gone
            auto j = mkjob(P, 4);
            j->spec.request_id = pass == 0 ? "req_admin" : "req_client";
            int ahead = 0;
            bool autoload = false;
            CHECK(R.core->submit(j, &ahead, &autoload) == Core::kAdmitted);
            const int64_t want = kept + 32;
            CHECK(wait_for([&] { return j->done() || (j->phase.load() == Job::kPrefill && j->prefill_pos.load() >= want); }, 30));
            if (pass == 0)
                CHECK_STR(R.core->cancel_active(), "req_admin");
            else
                j->request_cancel(Job::kClient);
            CHECK(wait_for([&] { return j->done(); }, 30));
            const JobResult& r = j->result();
            CHECK(r.cancelled && std::string(r.cancel_phase) == "prefill");
            CHECK(r.cancel_reason == (pass == 0 ? Job::kAdmin : Job::kClient));
            CHECK(r.error.message == "generation cancelled");
            CHECK(r.usage.prompt == int64_t(P.size()) && r.usage.cached == kept && r.prefilled > 0 && r.prefill_ms > 0);
            CHECK(r.path == (pass == 0 ? 'c' : 'a'));
            const std::string id = pass == 0 ? "\"id\":\"req_admin\"" : "\"id\":\"req_client\"";
            CHECK(wait_for([&] { return !R.cap.find("request", {id.c_str()}).empty(); }, 10));
            const std::string ev = R.cap.find("request", {id.c_str()});
            CHECK(ev.find("\"finish\":\"cancelled\"") != std::string::npos);
            CHECK(ev.find(pass == 0 ? "\"cancel_reason\":\"admin\"" : "\"cancel_reason\":\"client\"") != std::string::npos);
            CHECK(ev.find("\"cancel_phase\":\"prefill\"") != std::string::npos);
            CHECK(ev.find("\"prompt_tokens\":" + std::to_string(P.size()) + ",") != std::string::npos);
            CHECK(ev.find("\"cached_tokens\":" + std::to_string(kept) + ",") != std::string::npos);
            CHECK(ev.find("\"prefilled_tokens\":" + std::to_string(r.prefilled)) != std::string::npos);
            CHECK(ev.find(pass == 0 ? "\"path\":\"c\"" : "\"path\":\"a\"") != std::string::npos);
            CHECK(ev.find("\"prefill_ms\":0,") == std::string::npos);
            CHECK(ev.find("\"error\":\"generation cancelled\"") != std::string::npos);
            CHECK(!R.cap.find("prefix", {"\"action\":\"cancelled_prefill\"", id.c_str(),
                                         pass == 0 ? "\"reason\":\"admin\"" : "\"reason\":\"client\""}).empty());
            kept += r.prefilled;
            CHECK(wait_for([&] { return R.core->state() == State::Ready; }, 10));
        }
        // the retry continues from the kept prefix
        auto j = mkjob(P, 4);
        j->spec.request_id = "req_retry";
        int ahead = 0;
        bool autoload = false;
        CHECK(R.core->submit(j, &ahead, &autoload) == Core::kAdmitted);
        CHECK(wait_for([&] { return j->done(); }, 60));
        CHECK(j->result().ok && j->result().path == 'a' && j->result().usage.cached == kept);
        CHECK(j->result().prefilled == int64_t(P.size()) - kept);
        CHECK(wait_for([&] { return !R.cap.find("request", {"\"id\":\"req_retry\""}).empty(); }, 10));
        const std::string ok = R.cap.find("request", {"\"id\":\"req_retry\""});
        CHECK(ok.find("cancel_reason") == std::string::npos && ok.find("\"finish\":\"length\"") != std::string::npos);
        const Value st = R.core->status_json();
        const Value* t = st.find("totals");
        CHECK(t && t->find("requests")->as_int() == 3 && t->find("cancelled")->as_int() == 2 && t->find("errors")->as_int() == 0);
        CHECK(t && t->find("cancelled_prefill_ms")->as_number() > 0);
        R.core->stop();
        const std::string ss = app::summary_json(R.E).text();
        CHECK(ss.find("\"cancelled_prefills\":2,") != std::string::npos);
        CHECK(ss.find("\"cancelled_prefilled_tokens\":" + std::to_string(kept) + ",") != std::string::npos);
    }
    unsetenv("NEMO_TEST_PREFILL_DELAY_MS");
}

static void test_slots() {
    const std::vector<int32_t> A1 = cat({1}, ids_range(41, 24));
    const std::vector<int32_t> B1 = cat({1}, ids_range(42, 20));
    app::Engine E;
    E.n_slots = 2;
    init_engine(E);
    CHECK(E.m && E.m->config().n_slots == 2);
    Session S(E);
    S.reset_slots(2);
    CHECK(S.slots() == 2 && E.slot == 0);
    // A1 cold in slot 0 (both empty: LRU picks 0)
    CHECK(S.route(A1) == 0);
    auto a1 = mkjob(A1, 5);
    S.run(*a1);
    CHECK(a1->result().ok && a1->result().slot == 0 && a1->result().path == 'c');
    // a side request (unrelated) goes to the empty slot and leaves slot 0 alone
    CHECK(S.route(B1) == 1);
    auto b1 = mkjob(B1, 5);
    S.run(*b1);
    CHECK(b1->result().ok && b1->result().slot == 1 && b1->result().path == 'c' && E.slot == 1);
    // the main conversation continues on path a in slot 0
    const std::vector<int32_t> A2 = cat(cat(A1, a1->result().gen), ids_range(43, 6));
    CHECK(S.route(A2) == 0);
    auto a2 = mkjob(A2, 5);
    S.run(*a2);
    CHECK(a2->result().ok && a2->result().slot == 0 && a2->result().path == 'a' &&
          a2->result().usage.cached == int64_t(A1.size() + 4));
    const std::vector<int32_t> B2 = cat(cat(B1, b1->result().gen), ids_range(44, 6));
    CHECK(S.route(B2) == 1);
    auto b2 = mkjob(B2, 5);
    S.run(*b2);
    CHECK(b2->result().ok && b2->result().slot == 1 && b2->result().path == 'a');
    // path b (rollback to the slot's last prompt) in the slot that is not active
    const std::vector<int32_t> A3 = cat(A2, ids_range(45, 3));
    CHECK(S.route(A3) == 0);
    auto a3 = mkjob(A3, 5);
    S.run(*a3);
    CHECK(a3->result().ok && a3->result().slot == 0 && a3->result().path == 'b' && a3->result().usage.cached == int64_t(A2.size()));
    const std::vector<int32_t> B3 = cat(B2, ids_range(46, 3));
    auto b3 = mkjob(B3, 5);
    S.run(*b3);
    CHECK(b3->result().ok && b3->result().slot == 1 && b3->result().path == 'b');
    // independent state: each slot's greedy output equals a one-slot engine running only that conversation
    {
        app::Engine Ea;
        init_engine(Ea);
        Session Sa(Ea);
        auto x1 = mkjob(A1, 5), x2 = mkjob(A2, 5), x3 = mkjob(A3, 5);
        Sa.run(*x1);
        Sa.run(*x2);
        Sa.run(*x3);
        CHECK(x1->result().gen == a1->result().gen && x2->result().gen == a2->result().gen && x3->result().gen == a3->result().gen);
        CHECK(x2->result().path == 'a' && x3->result().path == 'b');
        // ... while one slot loses the main conversation to the side request (path c)
        auto y1 = mkjob(B1, 5), y2 = mkjob(A3, 5);
        Sa.run(*y1);
        Sa.run(*y2);
        CHECK(y2->result().path == 'c' && y2->result().gen == a3->result().gen);
    }
    {
        app::Engine Eb;
        init_engine(Eb);
        Session Sb(Eb);
        auto x1 = mkjob(B1, 5), x2 = mkjob(B2, 5), x3 = mkjob(B3, 5);
        Sb.run(*x1);
        Sb.run(*x2);
        Sb.run(*x3);
        CHECK(x1->result().gen == b1->result().gen && x2->result().gen == b2->result().gen && x3->result().gen == b3->result().gen);
    }
    // slot info: requests per slot, cached tokens, last use
    std::vector<SlotInfo> si = S.slot_info();
    CHECK(si.size() == 2 && si[0].requests == 3 && si[1].requests == 3);
    CHECK(si[0].tokens == int64_t(A3.size() + 4) && si[1].tokens == int64_t(B3.size() + 4));
    CHECK(si[0].last_used_unix > 0 && si[1].last_used_unix > 0);
    CHECK(E.kv_bytes() > 0);
    // nothing reusable: the least recently used slot (0: last used before B3)
    const std::vector<int32_t> C = cat({1}, ids_range(47, 10));
    CHECK(S.route(C) == 0);
    auto c = mkjob(C, 3);
    S.run(*c);
    CHECK(c->result().slot == 0 && c->result().path == 'c');
    CHECK(S.route(cat(B3, ids_range(48, 2))) == 1);   // B is still there
    // reset_all drops every slot
    S.reset_all();
    si = S.slot_info();
    CHECK(si[0].tokens == 0 && si[1].tokens == 0);
    auto b4 = mkjob(cat(B3, ids_range(48, 2)), 3);
    S.run(*b4);
    CHECK(b4->result().ok && b4->result().path == 'c');
    // splice records are per slot, most recently used first
    CHECK(S.records().empty());
    // reset_slots(1) (unload) -> one slot, slot 0 active
    S.reset_slots(1);
    CHECK(S.slots() == 1 && E.slot == 0 && E.cached.empty());
}

// Deterministic fuzz of the request parser + JSON / pyjson parsers + the API request mappers:
// random bytes and mutations of valid inputs; nothing may crash (ASan/UBSan in the san build),
// hang, or accept a request beyond the limits.
static void test_fuzz() {
    uint64_t s = 0x5EEDF00Dull;
    auto rnd = [&s]() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    const char* const seeds[] = {
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 17\r\n\r\n{\"messages\":[]}\r\n",
        "POST /v1/messages HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"a\":\r\n3\r\n1}\n\r\n0\r\nX-T: 1\r\n\r\n",
        "POST /x HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}",
        "GET /admin/logs?tail=5&x=%41%zz+ HTTP/1.0\r\n\r\n",
    };
    const char* const json_seeds[] = {
        R"({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true,"temperature":0.5})",
        R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"text","text":"x"}]}],
            "tools":[{"name":"f","input_schema":{"type":"object"}}],"thinking":{"type":"enabled","budget_tokens":1024}})",
        R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function",
            "function":{"name":"f","arguments":"{\"x\":1}"}}]},{"role":"tool","tool_call_id":"a","content":"ok"}]})",
        R"([1,2.5e3,-0,"\ud83d\ude00\u0000",true,false,null,{"a":{"b":[[]]}}])",
        R"({'a': True, "b": None, "c": [1, 2,], "d": 1e400})",
    };
    http::Limits lim;
    lim.max_header = 2048;
    lim.max_body = 4096;
    const std::string alphabet = "\r\n :/{}[]\",0123456789aZ%+-\\\x00\xff\xc3\xa9";
    int parsed = 0, errors = 0, json_ok = 0, bad = 0;
    // per-case invariants are counted here (one CHECK at the end, not 100k)
#define FZ(c)                                                                                       \
    do {                                                                                            \
        if (!(c) && ++bad <= 5) std::fprintf(stderr, "    FUZZ CHECK FAILED line %d: %s\n", __LINE__, #c); \
    } while (0)
    for (int it = 0; it < 6000; ++it) {
        std::string in;
        const int kind = int(rnd() % 3);
        if (kind == 0) {   // random bytes
            const size_t n = rnd() % 300;
            for (size_t i = 0; i < n; ++i) in.push_back(char(rnd() & 0xff));
        } else {           // mutated seed
            in = seeds[rnd() % (sizeof seeds / sizeof *seeds)];
            const int muts = 1 + int(rnd() % 8);
            for (int m = 0; m < muts && !in.empty(); ++m) {
                const size_t at = rnd() % in.size();
                switch (rnd() % 5) {
                    case 0: in[at] = alphabet[rnd() % alphabet.size()]; break;
                    case 1: in.insert(at, 1, alphabet[rnd() % alphabet.size()]); break;
                    case 2: in.erase(at, 1 + rnd() % 4); break;
                    case 3: in.insert(at, std::string(rnd() % 3000, char('0' + rnd() % 10))); break;
                    default: in.insert(at, in.substr(0, std::min<size_t>(in.size(), 64))); break;
                }
            }
        }
        // feed in random slices; a done request may be followed by more (pipelining -> reset)
        http::RequestParser rp(lim);
        size_t off = 0;
        int guard = 0;
        while (off < in.size() && ++guard < 100000) {
            const size_t n = std::min(in.size() - off, size_t(1 + rnd() % 64));
            const size_t used = rp.feed(in.data() + off, n);
            FZ(used <= n);
            off += used;
            if (rp.error()) {
                ++errors;
                FZ(rp.error_status() >= 400 && rp.error_status() < 600);
                break;
            }
            if (rp.done()) {
                ++parsed;
                FZ(rp.request().body.size() <= lim.max_body);
                rp.reset();
            } else if (used == 0) {
                break;
            }
        }
        FZ(guard < 100000);
        // the JSON parsers on mutated documents
        std::string js = json_seeds[rnd() % (sizeof json_seeds / sizeof *json_seeds)];
        const int jm = int(rnd() % 6);
        for (int m = 0; m < jm && !js.empty(); ++m) {
            const size_t at = rnd() % js.size();
            switch (rnd() % 4) {
                case 0: js[at] = alphabet[rnd() % alphabet.size()]; break;
                case 1: js.insert(at, std::string(1 + rnd() % 80, "[{\"\\"[rnd() % 4])); break;
                case 2: js.erase(at, 1 + rnd() % 8); break;
                default: js.insert(at, "\\u" + std::to_string(rnd() % 10000)); break;
            }
        }
        Value v;
        std::string err;
        if (json::parse(js, &v, &err)) {
            ++json_ok;
            Value back;
            FZ(json::parse(json::dump(v), &back));   // dump output always parses
            FZ(json::dump(back) == json::dump(v));
            GenDefaults d;
            ChatPlan cp;
            ApiError ae;
            (void)parse_chat_request(v, d, &cp, &ae);
            MessagesPlan mp;
            (void)parse_messages_request(v, d, false, &mp, &ae);
            (void)parse_messages_request(v, d, true, &mp, &ae);
        } else {
            FZ(!err.empty());
        }
        Value pv;
        (void)json::parse_python(js, &pv);
        const std::string clean = json::sanitize_utf8(in);
        FZ(json::valid_utf8(clean));
        (void)py_arguments(std::string_view(js));
    }
    // depth bombs are rejected, not recursed into
    Value v;
    CHECK(!json::parse(std::string(100000, '['), &v));
    CHECK(!json::parse_python(std::string(100000, '{'), &v));
    std::printf("    fuzz: 6000 cases, %d requests parsed, %d rejected, %d JSON docs valid\n", parsed, errors, json_ok);
    CHECK(bad == 0);
    CHECK(parsed > 0 && errors > 0 && json_ok > 0);
#undef FZ
}

// =====================================================================================
// perf-arena-automax: arena_mb "auto-max", 38 GiB cap, extended clamp arithmetic, MTP caches
// (pure arithmetic + the synthetic model; nothing here reserves more than 2 GiB of address space)
// =====================================================================================
static bool throws_usage(std::vector<std::string> a, const char* needle) {
    ServeConfig c;
    try {
        parse_args(std::move(a), &c);
    } catch (const app::UsageError& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

static void test_arena_automax() {
    constexpr uint64_t G = 1ull << 30;
    // ---- legacy clamp: byte-identical rule (6 GiB reserve, 8 GiB floor, exact bytes) ----
    bool cl = true;
    CHECK_EQ(clamp_arena_budget(24 * G, 44381208576ull, 2831548416ull, true, &cl), 24 * G);   // live 512K: not clamped
    CHECK(!cl);
    CHECK_EQ(clamp_arena_budget(24 * G, 20 * G, 2 * G, true, &cl), 12 * G);
    CHECK(cl);
    CHECK_EQ(clamp_arena_budget(24 * G, 10 * G, 2 * G, true, &cl), 8 * G);    // floor 8 GiB (can over-commit)
    CHECK_EQ(clamp_arena_budget(24 * G, 0, 0, false, &cl), 24 * G);
    CHECK(!cl);
    // ---- prefill scratch bound (perf2-budget-exact), released dims, every term in bytes ----
    {
        constexpr uint64_t M = 1ull << 20;
        const StagingBound b = prefill_staging_bound(released_staging_shape(64, 1048576));
        CHECK_EQ(b.shared_demand, uint64_t(2191360));        // 8 lse + 28 MoE call tables + 4 KiB per layer
        CHECK_EQ(b.readout, uint64_t(64) * 262144 * 4);       // eval-style readout of every row: 64 MiB
        CHECK_EQ(b.shared, 2 * uint64_t(2191360) + 128 * M);
        CHECK_EQ(b.gdp, 12 * M);          // 64 x 18,528 x 4 = 4.7 MB -> 8 MiB (+ 4 MiB transient)
        CHECK_EQ(b.experts, 24 * M);      // 640 x 4096 x 4 = 10.5 MB -> 16 MiB (+ 8)
        CHECK_EQ(b.dsa_scores, 96 * M);   // capped 64 MiB passes (+ 32)
        CHECK_EQ(b.dsa_topk, 1 * M);
        CHECK_EQ(b.mqa, 48 * M);          // 64 rows x 16 splits x 16 heads x 257 x 4 = 16.1 MB -> 32 MiB (+ 16)
        CHECK_EQ(b.mma, 16 * M);
        CHECK_EQ(b.margin, 32 * M);
        CHECK_EQ(b.total, uint64_t(378724352));               // 0.353 GiB (was 8 x 64 x 1M x 4 = 2 GiB)
        // ctx-independent once the scores passes hit the 64 MiB cap (>= 256K keys at chunk 64)
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 524288)), uint64_t(378724352));   // was 1 GiB
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 262144)), uint64_t(378724352));   // was 0.5 GiB
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 131072)), uint64_t(328392704));   // scores 32 MiB
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(128, 1048576)), uint64_t(554483712)); // was 4 GiB
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(256, 1048576)), uint64_t(906002432)); // was 8 GiB
        // short contexts: the old formula UNDER-counted (GDP planes + expert hidden were staged, ~0.45 GB)
        CHECK(prefill_staging_bytes(released_staging_shape(64, 32768)) > 8ull * 64 * 32768 * 4);
        // block prefill: the terms above + a workspace and larger expert tables; off (0) or below two
        // chunks = exactly as before (the GUI mirrors these bytes: MemoryEstimatorTests)
        CHECK_EQ(b.workspace, uint64_t(0));
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 1048576, 127)), uint64_t(378724352));
        const StagingBound b2k = prefill_staging_bound(released_staging_shape(64, 1048576, 2048));   // <= 2303 rows
        CHECK_EQ(b2k.workspace, uint64_t(225181696));
        CHECK_EQ(b2k.shared_demand, uint64_t(10513920));
        CHECK_EQ(b2k.experts, 48 * M);                                                               // 2048 calls per op
        CHECK_EQ(b2k.total, uint64_t(645716992));
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 1048576, 512)), uint64_t(495197184));
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(64, 1048576, 4096)), uint64_t(846404608));
        // serve reads out one row: the readout term shrinks to 1 MiB
        StagingShape one = released_staging_shape(64, 1048576);
        one.logits_rows = 1;
        CHECK_EQ(prefill_staging_bound(one).readout, uint64_t(1) * M);
        CHECK(prefill_staging_bytes(one) < prefill_staging_bytes(released_staging_shape(64, 1048576)));
        // monotone in chunk and ctx; degenerate shapes are 0
        CHECK(prefill_staging_bytes(released_staging_shape(64, 65536)) <= prefill_staging_bytes(released_staging_shape(64, 131072)));
        CHECK(prefill_staging_bytes(released_staging_shape(128, 131072)) <= prefill_staging_bytes(released_staging_shape(256, 131072)));
        CHECK_EQ(prefill_staging_bytes(released_staging_shape(0, 1048576)), uint64_t(0));
        CHECK_EQ(prefill_staging_bytes(StagingShape{}), uint64_t(0));
        // no indexer / no MoE / no split-K: those terms vanish
        StagingShape bare = released_staging_shape(64, 1048576);
        bare.indexer = false;
        bare.mqa_split_keys = 0;
        bare.n_moe = 0;
        const StagingBound bb = prefill_staging_bound(bare);
        CHECK(bb.dsa_scores == 0 && bb.dsa_topk == 0 && bb.mqa == 0 && bb.experts == 0 && bb.gdp == 12 * M);
    }
    // ---- legacy "auto": the 60 % rule on exact GPU dense + planned caches + staging (perf2-budget-exact) ----
    {
        const uint64_t ram = 64 * G, int8_dense = 4800000000ull, bf16_dense = 13656862016ull;
        const uint64_t st = prefill_staging_bytes(released_staging_shape(64, 1048576));
        // planned = slots x (ctx x (KV 4224 + indexer 1056 [+ MTP 660]) + GDP slots x 31,653,888)
        auto planned = [](int64_t ctx, uint64_t slots, bool spec_auto, int ckpt) {
            return slots * (uint64_t(ctx) * (4224 + 1056 + (spec_auto ? 660 : 0)) +
                            uint64_t(2 + ckpt + (spec_auto ? 1 : 0)) * 31653888ull);
        };
        CHECK_EQ(planned(524288, 1, false, 0), uint64_t(2831548416));   // == live init planned_bytes (2.64 GiB)
        CHECK_EQ(planned(1048576, 1, false, 0), uint64_t(5599789056));  // == live init at 1M
        // int8 dense (default): 24 GiB everywhere with one slot (was 24 / 22 / 19 at 256K / 512K / 1M)
        for (const int64_t ctx : {int64_t(262144), int64_t(524288), int64_t(1048576)})
            for (const bool sa : {false, true}) CHECK_EQ(auto_arena_bytes(ram, int8_dense, planned(ctx, 1, sa, 0), st), 24 * G);
        CHECK_EQ(auto_arena_bytes(ram, int8_dense, planned(262144, 2, false, 0), st), 24 * G);   // was 22
        CHECK_EQ(auto_arena_bytes(ram, int8_dense, planned(1048576, 2, false, 0), st), 23 * G);  // was 13
        CHECK_EQ(auto_arena_bytes(ram, int8_dense, planned(1048576, 2, true, 0), st), 21 * G);
        CHECK_EQ(auto_arena_bytes(ram, int8_dense, planned(1048576, 2, false, 8), st), 22 * G);  // + 16 checkpoints (0.47 GiB)
        // bf16 dense: dense.bin really is GPU-bound (the old rule's case): 22 / 20 at 512K / 1M
        CHECK_EQ(auto_arena_bytes(ram, bf16_dense, planned(524288, 1, false, 0), st), 22 * G);
        CHECK_EQ(auto_arena_bytes(ram, bf16_dense, planned(1048576, 1, false, 0), st), 20 * G);
        // the 24 GiB cap and the 8 GiB floor hold; unknown RAM keeps 24 GiB
        CHECK_EQ(auto_arena_bytes(128 * G, 0, 0, 0), 24 * G);
        CHECK_EQ(auto_arena_bytes(16 * G, int8_dense, planned(1048576, 1, false, 0), st), 8 * G);
        CHECK_EQ(auto_arena_bytes(0, int8_dense, 0, 0), kArenaLegacyMaxBytes);
        // auto never selects the extended (no-floor) clamp: always <= the legacy maximum
        CHECK(auto_arena_bytes(1024 * G, 0, 0, 0) <= kArenaLegacyMaxBytes);
    }
    // ---- auto-max request ----
    const uint64_t planned512 = 2831548416ull + 2 * 1 * 524288ull * 330ull;   // kv+idx+gdp + MTP rows (660 B/tok)
    CHECK_EQ(auto_max_request_bytes(0, planned512), 38 * G);
    CHECK_EQ(auto_max_request_bytes(48, planned512), 38 * G);                // 48 - 2.96 -> 45 -> cap 38
    CHECK_EQ(auto_max_request_bytes(30, 6292271104ull), 24 * G);             // 30 - 5.86 -> 24
    CHECK_EQ(auto_max_request_bytes(8, 9 * G), uint64_t(0));                 // target below planned
    // ---- extended clamp: memory REPORT §5.2 (B = other apps 10 / 15 / 22 GiB) ----
    const uint64_t staging512 = prefill_staging_bytes(released_staging_shape(64, 524288)),
                   staging1m = prefill_staging_bytes(released_staging_shape(64, 1048576));
    const uint64_t planned1m = 6292271104ull;   // kv 4.125 + idx 1.031 + MTP 0.645 + gdp 0.059 GiB
    ArenaExtClamp e = clamp_arena_budget_ext(38 * G, uint64_t(49.2 * double(G)), planned512, staging512, 6 * G, true);
    CHECK(e.effective == 38 * G && !e.clamped && !e.fail && !e.low && e.reason.empty());   // quiet box, 512K
    e = clamp_arena_budget_ext(38 * G, uint64_t(44.2 * double(G)), planned512, staging512, 6 * G, true);
    CHECK(e.effective == 34 * G && e.clamped && e.reason == "headroom");                     // typical
    e = clamp_arena_budget_ext(38 * G, uint64_t(37.2 * double(G)), planned512, staging512, 6 * G, true);
    CHECK(e.effective == 27 * G && e.clamped);                                               // heavy
    e = clamp_arena_budget_ext(38 * G, uint64_t(37.2 * double(G)), planned1m, staging1m, 6 * G, true);
    CHECK(e.effective == 24 * G && e.clamped);                                  // heavy, 1M (was 23 with the 2 GiB staging)
    CHECK(e.headroom == uint64_t(37.2 * double(G)) - planned1m - staging1m - 6 * G);
    e = clamp_arena_budget_ext(38 * G, 13 * G, planned512, staging512, 6 * G, true);         // 5.04 GiB headroom
    CHECK(e.effective == 3 * G && e.low && !e.fail);
    e = clamp_arena_budget_ext(38 * G, 9 * G, planned512, staging512, 6 * G, true);          // < 2 GiB: refuse
    CHECK(e.fail && e.effective < 2 * G && e.reason == "headroom_below_min");
    e = clamp_arena_budget_ext(30 * G, 0, 0, 0, 6 * G, false);                                // not sampled: request stands
    CHECK(e.effective == 30 * G && !e.clamped && !e.fail);
    e = clamp_arena_budget_ext(1 * G, 100 * G, 0, 0, 6 * G, true);
    CHECK(e.fail && e.reason == "request_below_min");
    e = clamp_arena_budget_ext(40 * G, 100 * G, 0, 0, 6 * G, true);                           // never above 38 GiB
    CHECK(e.effective == 38 * G && e.clamped && e.reason == "max_buffer");
    // ---- config document ----
    ServeConfig c = serve_defaults();
    c.eng.weights_dir = "/w";   // config_json round trips need a non-empty weights_dir
    CHECK(!c.arena_auto && c.eng.arena_size_policy == "auto-max" && c.eng.arena_mb == kArenaMaxMB && c.eng.memory_target_gb == 0 && c.eng.memory_reserve_gb == 6);
    ConfigReport r = apply_config_doc(P(R"({"model":{"arena_mb":"auto-max","memory_target_gb":48,"memory_reserve_gb":8}})"), &c);
    CHECK(r.errors.empty());
    CHECK(!c.arena_auto && c.eng.arena_size_policy == "auto-max" && c.eng.arena_mb == kArenaMaxMB);
    CHECK(c.eng.memory_target_gb == 48 && c.eng.memory_reserve_gb == 8);
    Value cj = config_json(c);
    CHECK_STR(cj.find("model")->find("arena_mb")->as_string(), "auto-max");
    CHECK(cj.find("model")->find("memory_target_gb")->as_number() == 48);
    {   // round trip
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(cj, &c2).errors.empty());
        CHECK(!c2.arena_auto && c2.eng.arena_size_policy == "auto-max" && c2.eng.memory_reserve_gb == 8);
    }
    r = apply_config_doc(P(R"({"model":{"arena_mb":"auto"}})"), &c);
    CHECK(r.errors.empty() && c.arena_auto && c.eng.arena_size_policy.empty());
    CHECK_STR(config_json(c).find("model")->find("arena_mb")->as_string(), "auto");
    r = apply_config_doc(P(R"({"model":{"arena_mb":38912}})"), &c);
    CHECK(r.errors.empty() && !c.arena_auto && c.eng.arena_mb == 38912 && c.eng.arena_size_policy.empty());
    r = apply_config_doc(P(R"({"model":{"arena_mb":24576}})"), &c);
    CHECK(r.errors.empty() && c.eng.arena_mb == 24576);
    r = apply_config_doc(P(R"({"model":{"arena_mb":38913}})"), &c);
    CHECK(r.errors.size() == 1 && r.errors[0].first == "model.arena_mb" &&
          r.errors[0].second.find("38.88 GiB") != std::string::npos);
    r = apply_config_doc(P(R"({"model":{"arena_mb":8191}})"), &c);
    CHECK(r.errors.size() == 1 && r.errors[0].second.find("auto-max") != std::string::npos);
    r = apply_config_doc(P(R"({"model":{"arena_mb":"max","memory_target_gb":5,"memory_reserve_gb":3}})"), &c);
    CHECK(r.errors.size() == 3);
    r = apply_config_doc(P(R"({"model":{"memory_target_gb":0,"memory_reserve_gb":16}})"), &c);
    CHECK(r.errors.empty());
    // the GUI's §4 document without the new keys still parses to the defaults
    {
        ServeConfig d = serve_defaults();
        CHECK(apply_config_doc(P(R"({"model":{"arena_mb":"auto","ctx":524288}})"), &d).errors.empty());
        CHECK(d.arena_auto && d.eng.memory_target_gb == 0 && d.eng.memory_reserve_gb == 6);
    }
    // ---- argv: serve + common parser ----
    parse_args({"--weights-dir", "/x", "--arena-mb", "auto-max", "--memory-target-gb", "40"}, &c);
    CHECK(!c.arena_auto && c.eng.arena_size_policy == "auto-max" && c.eng.arena_mb == kArenaMaxMB && c.eng.memory_target_gb == 40);
    parse_args({"--weights-dir", "/x", "--arena-mb", "auto"}, &c);
    CHECK(c.arena_auto && c.eng.arena_size_policy.empty());
    parse_args({"--weights-dir", "/x", "--arena-mb", "38912"}, &c);
    CHECK(!c.arena_auto && c.eng.arena_mb == 38912);
    parse_args({"--weights-dir", "/x", "--arena-mb", "1", "--ctx", "64"}, &c);   // tiny synthetic sizes stay legal
    CHECK(c.eng.arena_mb == 1 && c.eng.ctx == 64);
    CHECK(throws_usage({"--weights-dir", "/x", "--arena-mb", "38913"}, "38.88 GiB"));
    CHECK(throws_usage({"--weights-dir", "/x", "--ctx", "2097152"}, "1048576"));
    CHECK(throws_usage({"--weights-dir", "/x", "--memory-target-gb", "4"}, "--memory-target-gb"));
    CHECK(throws_usage({"--weights-dir", "/x", "--memory-reserve-gb", "2"}, "--memory-reserve-gb"));
    {
        app::Opts o;
        o.weights_dir = "/x";
        bool took = app::parse_common_option("--arena-mb", [] { return std::string("auto-max"); }, o);
        CHECK(took && o.arena_size_policy == "auto-max" && o.arena_mb == kArenaMaxMB);
        app::parse_common_option("--arena-mb", [] { return std::string("2048"); }, o);
        CHECK(o.arena_size_policy.empty() && o.arena_mb == 2048);
        app::parse_common_option("--arena-mb", [] { return std::string("auto"); }, o);   // CLI parity with serve
        CHECK(o.arena_size_policy == "auto" && o.arena_mb == 24576);
    }
    // ---- the synthetic model: extended path end to end (CPU; no staging) ----
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    auto base = [] {
        EngineConfig cfg;
        cfg.n_slots = 1;
        cfg.capacity = 256;
        cfg.prefill_chunk = 16;
        cfg.warm_threads = 0;
        return cfg;
    };
    {   // auto-max with a target below the planned caches: refused before the arena exists
        EngineConfig cfg = base();
        cfg.arena_auto_max = true;
        cfg.memory_target_gb = 1e-6;
        std::string what;
        try {
            NemoModel m(ws, model_dir(), p, cfg);
        } catch (const std::runtime_error& ex) {
            what = ex.what();
        }
        CHECK(what.find("target_below_planned") != std::string::npos && what.find("< 2 GiB") != std::string::npos);
    }
#ifdef __APPLE__
    {   // a reserve no machine has: headroom 0 -> refused with the numbers
        EngineConfig cfg = base();
        cfg.arena_budget = 25 * G;
        cfg.memory_reserve_bytes = uint64_t(1) << 50;
        std::string what;
        try {
            NemoModel m(ws, model_dir(), p, cfg);
        } catch (const std::runtime_error& ex) {
            what = ex.what();
        }
        CHECK(what.find("headroom_below_min") != std::string::npos && what.find("reserve") != std::string::npos);
    }
#endif
    {   // auto-max sized by the target to exactly 2 GiB (reserve 0: any machine has the headroom)
        EngineConfig cfg = base();
        cfg.arena_auto_max = true;
        cfg.memory_reserve_bytes = 0;
        cfg.mtp_caches = false;
        EngineConfig pc = base();
        pc.mtp_caches = false;
        NemoModel probe_planned(ws, model_dir(), p, pc);   // legacy path: the same planned set (no MTP caches)
        const uint64_t planned = probe_planned.arena_budget_info().planned_bytes;
        cfg.memory_target_gb = double(planned + 2 * G + (G >> 1)) / double(G);   // floor(target - planned) = 2 GiB
        NemoModel m(ws, model_dir(), p, cfg);
        const ArenaBudgetInfo& bi = m.arena_budget_info();
        CHECK(bi.extended && bi.policy == "auto-max" && bi.requested_bytes == 2 * G);
        CHECK(bi.planned_bytes == planned && bi.mtp_bytes == 0 && bi.staging_bytes == 0 && bi.reserve_bytes == 0);
        CHECK(bi.target_bytes > planned + 2 * G);
#ifdef __APPLE__
        CHECK(bi.sampled);
        CHECK(bi.effective_bytes == 2 * G && !bi.clamped);
        CHECK(m.arena().capacity_bytes() <= 2 * G && m.arena().capacity_bytes() > 2 * G - m.arena().slot_bytes());
#endif
        CHECK(m.has_mtp() == p.has_mtp && !m.has_mtp_caches());
        CHECK(m.backend().bound_in_place(m.arena().base(), size_t(m.arena().capacity_bytes())));   // CPU: always
        // spec off decodes without MTP caches; an MTP step says why it cannot run
        m.prefill(ids_range(9, 20), 0);
        m.decode_step(0, 1001);
        m.reset(0);
        if (m.has_mtp()) {
            std::vector<float> h(size_t(p.dim), 0.f), lg(size_t(m.vocab()));
            bool threw = false;
            try {
                m.mtp_step(0, h.data(), 1001, lg.data(), nullptr, nullptr);
            } catch (const std::logic_error& ex) {
                threw = std::string(ex.what()).find("mtp_caches") != std::string::npos;
            }
            CHECK(threw);
        }
    }
    {   // default library config keeps the MTP caches (fixtures unchanged) and the legacy budget info
        NemoModel m(ws, model_dir(), p, base());
        CHECK(m.has_mtp_caches() == m.has_mtp());
        const ArenaBudgetInfo& bi = m.arena_budget_info();
        CHECK(!bi.extended && bi.policy == "manual" && bi.reserve_bytes == 6 * G && bi.staging_bytes == 0);   // CPU
        CHECK(m.gpu_dense_bytes() > 0 && bi.dense_bytes == m.gpu_dense_bytes());
    }
    {   // one planned set on every path: MTP caches, prefix checkpoints and the prefix bank all count
        EngineConfig c0 = base();
        c0.n_slots = 2;
        c0.mtp_caches = false;
        NemoModel m0(ws, model_dir(), p, c0);
        const ArenaBudgetInfo b0 = m0.arena_budget_info();
        const uint64_t stride = m0.gdp_state().slot_stride();
        CHECK_EQ(b0.planned_bytes, m0.kv().reserved_bytes() + m0.indexer().reserved_bytes() + m0.gdp_state().reserved_bytes());
        CHECK_EQ(m0.gdp_state().reserved_bytes(), (2ull * 2 * stride + 16383) / 16384 * 16384);
        EngineConfig c1 = c0;
        c1.mtp_caches = true;
        c1.gdp_prefix_bank = true;
        c1.prefix_checkpoints = 3;
        NemoModel m1(ws, model_dir(), p, c1);
        const ArenaBudgetInfo b1 = m1.arena_budget_info();
        if (m1.has_mtp()) CHECK(b1.mtp_bytes == m1.mtp_kv().reserved_bytes() + m1.mtp_indexer().reserved_bytes() && b1.mtp_bytes > 0);
        CHECK_EQ(m1.gdp_state().reserved_bytes(), ((2ull + 3 + 1) * 2 * stride + 16383) / 16384 * 16384);
        CHECK_EQ(b1.planned_bytes, m1.kv().reserved_bytes() + m1.indexer().reserved_bytes() + m1.gdp_state().reserved_bytes() + b1.mtp_bytes);
        CHECK(b1.planned_bytes > b0.planned_bytes + 4 * 2 * stride - 16384);
    }
    {   // "auto" resolved at load (CPU: the arena is a lazy reservation, never written here). A 1 GiB
        // "machine": 0.6 GiB - dense - planned < 8 GiB -> the 8 GiB floor; legacy clamp, not extended.
        EngineConfig cfg = base();
        cfg.arena_auto = true;
        cfg.auto_ram_bytes = 1 * G;
        NemoModel m(ws, model_dir(), p, cfg);
        const ArenaBudgetInfo& bi = m.arena_budget_info();
        CHECK(bi.policy == "auto" && !bi.extended && bi.ram_bytes == 1 * G && bi.staging_bytes == 0);
        CHECK(bi.dense_bytes == m.gpu_dense_bytes());
        CHECK_EQ(bi.requested_bytes, auto_arena_bytes(bi.ram_bytes, bi.dense_bytes, bi.planned_bytes, bi.staging_bytes));
        CHECK_EQ(bi.requested_bytes, 8 * G);
        CHECK(bi.effective_bytes == 8 * G && bi.reserve_bytes == 6 * G);   // the legacy floor: never below 8 GiB
        CHECK(m.arena().capacity_bytes() <= 8 * G);
    }
    // ---- engine host: spec off -> no MTP caches; summary carries the new budget fields ----
    {
        app::Engine E;
        init_engine(E);
        CHECK(E.spec == "off" && !E.m->has_mtp_caches());
        const app::GpuMemory gm = app::gpu_memory(E);
        CHECK(gm.gpu_bound == gm.gpu_dense + gm.arena + gm.caches && gm.staging == 0 && gm.unbound_regions == 0);
        const std::string sj = app::summary_json(E).text();
        CHECK(sj.find("\"gpu_memory\":{") != std::string::npos && sj.find("\"policy\":\"manual\"") != std::string::npos);
    }
}

// =====================================================================================
// perf-prefix-persist (item 7c): prefix state across unload / reload. Synthetic only.
// =====================================================================================
static uint64_t le64(const std::string& b, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(uint8_t(b[off + size_t(i)])) << (8 * i);
    return v;
}
static void set_le64(std::string& b, size_t off, uint64_t v) {
    for (int i = 0; i < 8; ++i) b[off + size_t(i)] = char((v >> (8 * i)) & 0xFF);
}
static void set_le32(std::string& b, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) b[off + size_t(i)] = char((v >> (8 * i)) & 0xFF);
}
static void rehash_header(std::string& b) {   // a crafted header with a valid header hash
    set_le64(b, 120, fnv1a64(reinterpret_cast<const uint8_t*>(b.data()), 120));
}
static std::string open_err(const std::string& path) {
    PrefixStateReader rd;
    std::string err;
    return rd.open(path, &err) ? std::string("OK") : err;
}
static bool has(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }
static std::vector<std::string> ls(const std::string& dir) {
    std::vector<std::string> v;
    if (DIR* d = ::opendir(dir.c_str())) {
        while (dirent* e = ::readdir(d))
            if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) v.push_back(e->d_name);
        ::closedir(d);
    }
    std::sort(v.begin(), v.end());
    return v;
}

static void test_prefix_format() {
    const std::string dir = g_dir + "/pp_format";
    mkdir(dir.c_str(), 0755);
    // hash: split-invariant streaming, sensitive to one bit and to length
    std::vector<uint8_t> blob(100003);
    uint64_t z = 7;
    for (uint8_t& b : blob) b = uint8_t((z = z * 6364136223846793005ull + 1442695040888963407ull) >> 56);
    const uint64_t h0 = prefix_hash(blob.data(), blob.size());
    {
        PrefixHasher hs;
        size_t o = 0;
        for (size_t step : {size_t(1), size_t(3), size_t(31), size_t(32), size_t(33), size_t(4096), size_t(7)}) {
            const size_t n = std::min(step, blob.size() - o);
            hs.update(blob.data() + o, n);
            o += n;
        }
        hs.update(blob.data() + o, blob.size() - o);
        CHECK_EQ(hs.digest(), h0);
        blob[50000] ^= 1;
        CHECK(prefix_hash(blob.data(), blob.size()) != h0);
        blob[50000] ^= 1;
        CHECK(prefix_hash(blob.data(), blob.size() - 1) != h0);
        std::vector<uint8_t> zeros(64, 0);
        CHECK(prefix_hash(zeros.data(), 32) != prefix_hash(zeros.data(), 64));   // length is part of the digest
    }
    // round trip
    std::vector<std::vector<uint8_t>> src = {std::vector<uint8_t>(), std::vector<uint8_t>(1000), std::vector<uint8_t>(37),
                                             std::vector<uint8_t>((1 << 16) + 5)};
    for (auto& r : src)
        for (uint8_t& b : r) b = uint8_t((z = z * 6364136223846793005ull + 1442695040888963407ull) >> 56);
    std::vector<ByteRegion> regions;
    for (auto& r : src) regions.push_back({r.data(), r.size()});
    PrefixStateMeta meta;
    meta.manifest_hash = 0x1234abcdull;
    meta.slot = 1;
    meta.capacity = 4096;
    meta.ids = ids_range(77, 100);
    meta.snap_len = 40;
    meta.mtp_len = 0;
    meta.vocab = 64;
    meta.dim = 16;
    for (int i = 0; i < 64; ++i) meta.snap_logits.push_back(float(i) * 0.25f - 3.f);
    meta.config = "format=test\nctx=4096\n";
    meta.aux = "{\"x\":1}";
    const std::string A = dir + "/sub/dir/a.bin";
    std::string err;
    PrefixIoStats st;
    CHECK(write_prefix_state(A, meta, regions, &err, &st));
    CHECK_STR(err, "");
    struct stat sb {}, sd {};
    CHECK(::stat(A.c_str(), &sb) == 0 && (sb.st_mode & 0777) == 0600);
    CHECK(::stat((dir + "/sub/dir").c_str(), &sd) == 0 && (sd.st_mode & 0777) == 0700);
    CHECK(ls(dir + "/sub/dir") == std::vector<std::string>{"a.bin"});   // no temp file left
    CHECK_EQ(st.bytes, uint64_t(sb.st_size));
    CHECK_EQ(st.state_bytes, uint64_t(1000 + 37 + (1 << 16) + 5));
    {
        PrefixStateReader rd;
        CHECK(rd.open(A, &err));
        const PrefixStateMeta& m = rd.meta();
        CHECK(m.manifest_hash == meta.manifest_hash && m.slot == 1 && m.capacity == 4096 && m.ids == meta.ids);
        CHECK(m.snap_len == 40 && m.mtp_len == 0 && m.vocab == 64 && m.dim == 16 && m.config == meta.config && m.aux == meta.aux);
        CHECK(m.snap_logits == meta.snap_logits && m.created_unix_us > 0);
        CHECK((m.region_bytes == std::vector<uint64_t>{0, 1000, 37, (1 << 16) + 5}));
        std::vector<std::vector<uint8_t>> dst;
        std::vector<ByteRegion> dr;
        for (uint64_t b : m.region_bytes) dst.emplace_back(size_t(b), 0);
        for (auto& d : dst) dr.push_back({d.data(), d.size()});
        CHECK(rd.read_state(dr, &err));
        CHECK(dst == src);
        // region sizes must match exactly
        dr[2].n = 36;
        CHECK(!rd.read_state(dr, &err) && has(err, "size mismatch"));
    }
    // writer validation (nothing written)
    {
        const std::string W = dir + "/w.bin";
        PrefixStateMeta bad = meta;
        bad.ids.clear();
        CHECK(!write_prefix_state(W, bad, regions, &err) && has(err, "token count"));
        bad = meta;
        bad.snap_logits.pop_back();
        CHECK(!write_prefix_state(W, bad, regions, &err) && has(err, "snapshot logits"));
        bad = meta;
        bad.snap_len = 101;
        CHECK(!write_prefix_state(W, bad, regions, &err) && has(err, "out of range"));
        bad = meta;
        bad.capacity = 50;
        CHECK(!write_prefix_state(W, bad, regions, &err) && has(err, "token count"));
        CHECK(!exists(W) && !write_prefix_state("", meta, regions, &err));
    }
    // corruption / truncation / crafted headers: all rejected, never a crash
    const std::string good = slurp(A);
    const std::string B = dir + "/b.bin";
    auto with = [&](const std::string& bytes) {
        spit(B, bytes);
        return B;
    };
    const size_t state_off = good.size() - (1000 + 37 + (1 << 16) + 5);
    {
        std::string b = good;
        b[state_off + 500] ^= 0x10;   // state block bit flip: header + meta fine, state hash fails
        PrefixStateReader rd;
        CHECK(rd.open(with(b), &err));
        std::vector<std::vector<uint8_t>> dst;
        std::vector<ByteRegion> dr;
        for (uint64_t n : rd.meta().region_bytes) dst.emplace_back(size_t(n), 0);
        for (auto& d : dst) dr.push_back({d.data(), d.size()});
        CHECK(!rd.read_state(dr, &err) && has(err, "state hash mismatch"));
    }
    {
        std::string b = good;
        b[kPrefixHeaderBytes + 3] ^= 1;   // config text
        CHECK(has(open_err(with(b)), "meta hash mismatch"));
        b = good;
        b[48] ^= 1;   // n_tokens, header hash not updated
        CHECK(has(open_err(with(b)), "header hash mismatch"));
        b = good;
        b[0] = 'X';
        CHECK(has(open_err(with(b)), "bad magic"));
        b = good;
        set_le32(b, 8, 2);
        rehash_header(b);
        CHECK(has(open_err(with(b)), "unsupported version"));
        CHECK(has(open_err(with(good.substr(0, good.size() - 1))), "file size"));     // truncated by one byte
        CHECK(has(open_err(with(good.substr(0, 50))), "truncated header"));
        CHECK(has(open_err(with(good + "x")), "file size"));                          // trailing garbage
        CHECK(has(open_err(with("")), "truncated header"));
        // crafted header claiming huge counts (valid header hash): rejected before any allocation
        b = good;
        set_le64(b, 48, uint64_t(1) << 40);
        rehash_header(b);
        CHECK(has(open_err(with(b)), "token count out of range"));
        b = good;
        set_le64(b, 88, uint64_t(1) << 62);   // aux bytes
        rehash_header(b);
        CHECK(has(open_err(with(b)), "out of range"));
        b = good;
        set_le64(b, 112, uint64_t(good.size()) + 8);   // total lies about the size
        rehash_header(b);
        CHECK(has(open_err(with(b)), "file size"));
        b = good;
        set_le32(b, 36, 3);   // unknown flag bit
        rehash_header(b);
        CHECK(has(open_err(with(b)), "unknown flags"));
        b = good;
        set_le64(b, 56, 0);   // snap flag set but snap_len 0
        rehash_header(b);
        CHECK(has(open_err(with(b)), "snapshot length"));
        // region sizes that do not add up to the file (meta hash recomputed by a crafted writer)
        b = good;
        const size_t reg_off = kPrefixHeaderBytes + ((meta.config.size() + 7) & ~size_t(7));
        set_le64(b, reg_off + 8, 999);
        const uint64_t meta_bytes = state_off - kPrefixHeaderBytes;
        set_le64(b, 96, fnv1a64(reinterpret_cast<const uint8_t*>(b.data()) + kPrefixHeaderBytes, size_t(meta_bytes)));
        rehash_header(b);
        CHECK(has(open_err(with(b)), "state size != file size"));
        PrefixStateReader rd;
        CHECK(!rd.open(dir + "/none.bin", &err) && rd.missing() && err == "missing");
        CHECK(!rd.open(dir, &err) && !rd.missing());   // a directory
    }
    // atomic replace: a failed write leaves the previous file untouched and no temp file
    {
        const std::string RO = dir + "/ro";
        ::rmdir((RO + "/d.bin").c_str());   // a previous run's leftovers
        ::unlink((RO + "/x.bin").c_str());
        mkdir(RO.c_str(), 0700);
        CHECK(write_prefix_state(RO + "/x.bin", meta, regions, &err));
        const std::string before = slurp(RO + "/x.bin");
        ::chmod(RO.c_str(), 0500);
        PrefixStateMeta m2 = meta;
        m2.aux = "changed";
        const bool w = write_prefix_state(RO + "/x.bin", m2, regions, &err);
        ::chmod(RO.c_str(), 0700);
        CHECK(!w && has(err, "open tmp"));
        CHECK(slurp(RO + "/x.bin") == before);
        CHECK(ls(RO) == std::vector<std::string>{"x.bin"});
        // rename onto a directory fails after the temp was written: the temp is removed
        mkdir((RO + "/d.bin").c_str(), 0700);
        CHECK(!write_prefix_state(RO + "/d.bin", meta, regions, &err) && has(err, "rename"));
        CHECK((ls(RO) == std::vector<std::string>{"d.bin", "x.bin"}));
        // parent is a regular file: cannot create the directory
        CHECK(!write_prefix_state(RO + "/x.bin/y.bin", meta, regions, &err));
        CHECK(remove_prefix_state(RO + "/x.bin") && !exists(RO + "/x.bin") && !remove_prefix_state(RO + "/x.bin"));
        spit(RO + "/x.bin.tmp.1", "t");
        spit(RO + "/x.bin.tmp.22", "t");
        spit(RO + "/x.bin.tmpX", "keep");
        CHECK(remove_prefix_temps(RO + "/x.bin") == 2 && exists(RO + "/x.bin.tmpX"));
        ::unlink((RO + "/x.bin.tmpX").c_str());
        ::rmdir((RO + "/d.bin").c_str());
    }
}

// NemoModel level: export -> file -> import into a FRESH model; continuing there is bitwise
// the uninterrupted model and a fresh full prefill (paths a and b, decode, MTP rows).
static void test_prefix_model() {
    WeightStore ws(model_dir());
    const ModelParams p = ModelParams::load(model_dir() + "/params.json");
    EngineConfig cfg;
    cfg.n_slots = 1;
    cfg.capacity = 256;
    cfg.prefill_chunk = 16;
    cfg.arena_budget = 40ull * 16384;
    const std::string dir = g_dir + "/pp_model";
    mkdir(dir.c_str(), 0755);
    const std::vector<int32_t> P1 = ids_range(51, 37), reply = ids_range(52, 6), ext = ids_range(53, 11), ext2 = ids_range(54, 9),
                               dec = ids_range(55, 4);
    const size_t V = size_t(p.vocab_size);
    auto same = [&](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    auto decode = [&](NemoModel& m) {
        std::vector<float> all;
        for (int32_t t : dec) {
            const std::vector<float>& l = m.decode_step(0, t);
            all.insert(all.end(), l.begin(), l.end());
        }
        return all;
    };
    auto save = [&](NemoModel& m, const std::string& path, const std::vector<int32_t>& ids, int64_t snap_len,
                    const std::vector<float>& snap_logits, int64_t mtp_len) {
        PrefixStateMeta meta;
        meta.manifest_hash = m.manifest_hash();
        meta.capacity = 256;
        meta.ids = ids;
        meta.snap_len = snap_len;
        meta.snap_logits = snap_logits;
        meta.mtp_len = mtp_len;
        meta.vocab = uint32_t(V);
        meta.dim = uint32_t(p.dim);
        meta.config = m.prefix_state_config();
        std::string err;
        const bool ok = write_prefix_state(path, meta, m.export_slot_state(0, int64_t(ids.size()), mtp_len, snap_len > 0), &err);
        if (!ok) std::fprintf(stderr, "      save: %s\n", err.c_str());
        return ok;
    };
    auto load = [&](NemoModel& m, const std::string& path) {
        PrefixStateReader rd;
        std::string err;
        if (!rd.open(path, &err)) return std::string("open: ") + err;
        const PrefixStateMeta& mt = rd.meta();
        if (mt.config != m.prefix_state_config() || mt.manifest_hash != m.manifest_hash()) return std::string("config");
        if (mt.region_bytes != m.slot_state_layout(mt.n_tokens(), mt.mtp_len, mt.snap_len > 0)) return std::string("layout");
        if (!rd.read_state(m.import_slot_state(0, mt.n_tokens(), mt.mtp_len, mt.snap_len > 0), &err)) {
            m.reset(0);
            return err;
        }
        return std::string("OK");
    };
    NemoModel m1(ws, model_dir(), p, cfg);
    CHECK(m1.manifest_hash_ok());
    // layout = what export returns; the descriptor names the cache geometry
    CHECK(m1.prefix_state_config().find("capacity=256\n") != std::string::npos);
    CHECK(m1.prefix_state_config().find("backend=cpu\n") != std::string::npos);
    // ---- path a: prefill P1 (+ snapshot) + decoded reply, persisted, then continued ----
    const std::vector<float> l1 = m1.prefill(P1, 0);
    m1.snapshot_gdp(0);
    for (int32_t t : reply) m1.decode_step(0, t);
    const std::vector<int32_t> cached = cat(P1, reply);
    CHECK_EQ(m1.pos(0), int64_t(cached.size()));
    {
        const std::vector<ByteRegion> r = m1.export_slot_state(0, int64_t(cached.size()), 0, true);
        const std::vector<uint64_t> lay = m1.slot_state_layout(int64_t(cached.size()), 0, true);
        CHECK_EQ(r.size(), lay.size());
        uint64_t sum = 0;
        for (size_t i = 0; i < r.size() && i < lay.size(); ++i) {
            CHECK_EQ(uint64_t(r[i].n), lay[i]);
            sum += r[i].n;
        }
        CHECK(sum > uint64_t(cached.size()) * 8);
        bool threw = false;
        try {
            m1.export_slot_state(0, int64_t(cached.size()) - 1, 0, false);   // the GDP state is at pos only
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    const std::string F = dir + "/a.bin";
    CHECK(save(m1, F, cached, int64_t(P1.size()), l1, 0));
    // the uninterrupted reference: m1 continues
    const std::vector<float> la_ref = m1.prefill(ext, 0);
    const std::vector<float> da_ref = decode(m1);
    {
        NemoModel m2(ws, model_dir(), p, cfg);   // a fresh load
        CHECK_STR(load(m2, F), "OK");
        CHECK_EQ(m2.pos(0), int64_t(cached.size()));
        CHECK(m2.kv().seq_len(0) == int64_t(cached.size()) && m2.indexer().seq_len(0) == int64_t(cached.size()));
        const std::vector<float> la = m2.prefill(ext, 0);
        CHECK(same(la, la_ref));
        CHECK(same(decode(m2), da_ref));
        // path b on the restored snapshot: rollback to P1, prefill ext2
        m2.truncate(0, int64_t(P1.size()));
        m2.restore_gdp(0);
        const std::vector<float> lb = m2.prefill(ext2, 0);
        NemoModel m3(ws, model_dir(), p, cfg);
        const std::vector<float> lb_fresh = m3.prefill(cat(P1, ext2), 0);   // fresh full prefill
        CHECK(same(lb, lb_fresh) && lb.size() == V);
        CHECK(same(decode(m2), decode(m3)));
    }
    // ---- prefill-only persisted prefix == fresh full prefill of prefix + tail ----
    {
        NemoModel ma(ws, model_dir(), p, cfg);
        const std::vector<float> lp = ma.prefill(P1, 0);
        const std::string G = dir + "/g.bin";
        CHECK(save(ma, G, P1, 0, {}, 0));
        NemoModel mb(ws, model_dir(), p, cfg);
        CHECK_STR(load(mb, G), "OK");
        const std::vector<float> lt = mb.prefill(ext, 0);
        NemoModel mc(ws, model_dir(), p, cfg);
        CHECK(same(lt, mc.prefill(cat(P1, ext), 0)));
        CHECK(same(decode(mb), decode(mc)));
        (void)lp;
    }
    // ---- MTP rows (synthetic head): bytes round-trip and the next MTP step is bitwise ----
    if (m1.has_mtp()) {
        NemoModel ma(ws, model_dir(), p, cfg);
        std::vector<float> hidden;
        ma.forward(P1.data(), int(P1.size()), 0, nullptr, &hidden);
        ma.mtp_append(0, hidden.data(), P1.data() + 1, int(P1.size()) - 1);
        const int64_t ml = ma.mtp_len(0);
        CHECK_EQ(ml, int64_t(P1.size()) - 1);
        const std::string M = dir + "/m.bin";
        CHECK(save(ma, M, P1, 0, {}, ml));
        NemoModel mb(ws, model_dir(), p, cfg);
        CHECK_STR(load(mb, M), "OK");
        CHECK_EQ(mb.mtp_len(0), ml);
        const KVView va = ma.mtp_kv().view(0, 0, {0, ml}), vb = mb.mtp_kv().view(0, 0, {0, ml});
        CHECK(std::memcmp(va.k, vb.k, size_t(ml) * va.row_bytes) == 0 && std::memcmp(va.v, vb.v, size_t(ml) * va.row_bytes) == 0);
        CHECK(same(ma.last_hidden(0), mb.last_hidden(0)));
        std::vector<float> lga(V), lgb(V), hoa(size_t(p.dim)), hob(size_t(p.dim));
        ma.mtp_step(0, ma.last_hidden(0).data(), 7, lga.data(), hoa.data());
        mb.mtp_step(0, mb.last_hidden(0).data(), 7, lgb.data(), hob.data());
        CHECK(same(lga, lgb) && same(hoa, hob));
    }
    // ---- a corrupt state block resets the slot (cold), and the model stays usable ----
    {
        std::string b = slurp(F);
        b[b.size() - 100] ^= 0x40;
        const std::string C = dir + "/c.bin";
        spit(C, b);
        NemoModel m4(ws, model_dir(), p, cfg);
        CHECK(has(load(m4, C), "state hash mismatch"));
        CHECK(m4.pos(0) == 0 && m4.kv().seq_len(0) == 0);
        NemoModel m5(ws, model_dir(), p, cfg);
        CHECK(same(m4.prefill(P1, 0), m5.prefill(P1, 0)));
    }
    // ---- another expert kernel route (--mma-experts) rounds differently: a different descriptor ----
    {
        EngineConfig c2 = cfg;
        c2.backend_opts.mma_experts_min = 16;
        NemoModel m6(ws, model_dir(), p, c2);
        CHECK_STR(load(m6, F), "config");
        EngineConfig c3 = cfg;   // --mma-dense-small: likewise
        c3.backend_opts.mma_dense_small = 5;
        NemoModel m7(ws, model_dir(), p, c3);
        CHECK_STR(load(m7, F), "config");
    }
    // ---- another geometry (capacity) is a different descriptor ----
    {
        EngineConfig c2 = cfg;
        c2.capacity = 512;
        NemoModel m6(ws, model_dir(), p, c2);
        CHECK_STR(load(m6, F), "config");
        CHECK(m6.pos(0) == 0);
        bool threw = false;
        try {
            m6.import_slot_state(0, 513, 0, false);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        CHECK(threw);
    }
}

// Engine + Session: save at "unload", a real unload + load, restore; the resumed conversation is
// greedy-identical to one that never unloaded (path a, path b, regenerate), the splice record
// comes back, and every bad file is rejected + removed with a cold (still correct) fallback.
static void test_prefix_session() {
    const std::string dir = g_dir + "/pp_session";
    mkdir(dir.c_str(), 0755);
    const std::string base = dir + "/state.bin";
    auto setup = [&](app::Engine& E, int64_t ctx = 256) {
        E.o.prefix_persist = true;
        E.o.prefix_persist_file = base;
        init_engine(E, ctx);
    };
    auto reload = [&](app::Engine& E, Session& S, int64_t ctx = 256) {
        app::unload(E, false);
        S.reset_slots(1);
        E.o.ctx = ctx;
        app::load(E);
        E.prefix_rollback = E.spec == "off";
        S.reset_slots(1);
        return S.restore_prefix();
    };
    const std::string F0 = app::prefix_state_path([&] { app::Opts o; o.prefix_persist_file = base; return o; }(), 0);
    CHECK_STR(F0, base + ".slot0");
    {
        app::Opts o;
        CHECK(has(app::prefix_state_path(o, 1), "/.cache/nemo-engine/prefix-state.bin.slot1"));
    }
    app::Engine E, R;   // E: persisted across reloads; R: the reference that never unloads
    setup(E);
    init_engine(R);
    Session S(E), SR(R);
    const std::vector<int32_t> P1 = cat({1}, ids_range(61, 30));
    auto run = [](Session& s, const std::vector<int32_t>& prompt, int n, bool record = false) {
        auto j = mkjob(prompt, n, record ? Api::Chat : Api::Completion);
        if (record) {
            j->spec.record_turn = true;
            j->spec.msgs = {chat::Message::system("sys"), chat::Message::user("hi \xc3\xa9")};
            j->spec.effort = "high";
            j->spec.tools_json = "[{\"type\":\"function\"}]";
        }
        s.run(*j);
        return j;
    };
    auto j1 = run(S, P1, 6, true), r1 = run(SR, P1, 6, true);
    CHECK(j1->result().ok && j1->result().gen == r1->result().gen);
    const std::vector<int32_t> cached1 = E.cached;
    const TurnRecord rec1 = S.record();
    CHECK(rec1.valid);
    // save (as do_unload does) -> one file, slot 1 absent
    Session::PersistReport pr = S.save_prefix("test");
    CHECK(pr.saved == 1 && pr.tokens == int64_t(cached1.size()) && pr.bytes > 0);
    CHECK(exists(F0) && !exists(base + ".slot1"));
    // aux round trip of the splice record
    {
        TurnRecord back;
        CHECK(Session::record_from_aux(Session::record_to_aux(rec1), &back));
        CHECK(back.valid && back.prompt == rec1.prompt && back.gen == rec1.gen && back.content == rec1.content &&
              back.reasoning == rec1.reasoning && back.msgs.size() == rec1.msgs.size() && back.tools_json == rec1.tools_json &&
              back.effort == rec1.effort && back.has_think == rec1.has_think);
        CHECK(match_last_turn(back.msgs, back.effort, back.json_schema, rec1, back.tools_json) ==
              match_last_turn(rec1.msgs, rec1.effort, rec1.json_schema, rec1, rec1.tools_json));
        CHECK(!Session::record_from_aux("", &back) && !Session::record_from_aux("{\"v\":2}", &back) &&
              !Session::record_from_aux("[1,2", &back));
        TurnRecord bad = rec1;
        bad.content = "\xff\xfe";
        CHECK(Session::record_to_aux(bad).empty());   // not UTF-8: no record (the KV is still persisted)
    }
    spit(F0 + ".tmp.99999", "a killed writer's leftover");
    pr = reload(E, S);
    CHECK(pr.restored == 1 && pr.rejected == 0 && pr.removed == 2);
    CHECK(!exists(F0) && !exists(F0 + ".tmp.99999"));   // consumed; stale temp removed
    CHECK(E.cached == cached1 && E.snap.valid && E.snap.ids == P1 && E.m->pos(0) == int64_t(cached1.size()));
    {
        const TurnRecord rr = S.record();
        CHECK(rr.valid && rr.prompt == rec1.prompt && rr.gen == rec1.gen && rr.content == rec1.content);
        CHECK(S.slot_info().size() == 1 && S.slot_info()[0].tokens == int64_t(cached1.size()));
    }
    // path a after the reload: reused, greedy-identical to the reference
    const std::vector<int32_t> P2 = cat(cat(P1, j1->result().gen), ids_range(62, 5));
    auto j2 = run(S, P2, 5), r2 = run(SR, P2, 5);
    CHECK(j2->result().ok && j2->result().path == 'a' && j2->result().usage.cached == int64_t(cached1.size()));
    CHECK(r2->result().path == 'a' && j2->result().gen == r2->result().gen);
    // persist again; path b (extends P2 but not its reply) after the reload
    CHECK(S.save_prefix("test").saved == 1);
    CHECK(reload(E, S).restored == 1);
    const std::vector<int32_t> P3 = cat(P2, ids_range(63, 4));
    auto j3 = run(S, P3, 5), r3 = run(SR, P3, 5);
    CHECK(j3->result().path == 'b' && j3->result().usage.cached == int64_t(P2.size()) && r3->result().path == 'b');
    CHECK(j3->result().gen == r3->result().gen);
    // regenerate (the same prompt) after a reload: the persisted snapshot logits
    CHECK(S.save_prefix("test").saved == 1);
    CHECK(reload(E, S).restored == 1);
    auto j4 = run(S, P3, 5), r4 = run(SR, P3, 5);
    CHECK(j4->result().path == 'b' && j4->result().usage.cached == int64_t(P3.size()) && j4->result().gen == r4->result().gen);
    CHECK(j4->result().gen == j3->result().gen);
    // the cold reference: same ids as a fresh engine
    {
        app::Engine C;
        init_engine(C);
        Session SC(C);
        auto c3 = run(SC, P3, 5);
        CHECK(c3->result().path == 'c' && c3->result().gen == j3->result().gen);
    }

    // ---- rejections: each file is removed and the slot starts cold (path c, correct output) ----
    const std::vector<int32_t> P5 = cat(E.cached, ids_range(64, 3));
    auto cold_ok = [&](const char* what) {
        auto j = run(S, P5, 4);
        app::Engine C;
        init_engine(C);
        Session SC(C);
        auto c = run(SC, P5, 4);
        const bool ok = j->result().ok && j->result().path == 'c' && j->result().usage.cached == 0 && j->result().gen == c->result().gen;
        if (!ok) std::fprintf(stderr, "      cold fallback failed after: %s\n", what);
        return ok;
    };
    auto reject = [&](const std::function<void(std::string&)>& corrupt, const char* needle, int64_t ctx = 256) {
        if (E.cached.empty()) run(S, P1, 4);   // a rejected reload left the slot cold: fill it again
        if (S.save_prefix("test").saved != 1) return false;
        std::string b = slurp(F0);
        corrupt(b);
        spit(F0, b);
        std::vector<std::string> lines;
        E.log.set_sink([&](diag::Level, const char* ev, const std::string& l) {
            if (std::strcmp(ev, "prefix_persist") == 0) lines.push_back(l);
        }, diag::Level::Info);
        const Session::PersistReport rp = reload(E, S, ctx);
        E.log.set_sink(nullptr, diag::Level::Info);
        bool logged = false;
        for (const std::string& l : lines) logged = logged || (has(l, "\"reject\"") && has(l, needle));
        if (!logged) std::fprintf(stderr, "      no reject event with '%s'\n", needle);
        return rp.restored == 0 && rp.rejected == 1 && !exists(F0) && E.cached.empty() && !E.snap.valid && E.m->pos(0) == 0 && logged;
    };
    const size_t hdr = kPrefixHeaderBytes;
    CHECK(reject([&](std::string& b) { b[b.size() - 7] ^= 1; }, "state hash mismatch"));
    CHECK(cold_ok("state flip"));
    CHECK(reject([&](std::string& b) { b.resize(b.size() / 2); }, "file size"));
    CHECK(cold_ok("truncated"));
    CHECK(reject([&](std::string& b) { b[hdr + 2] ^= 1; }, "meta hash mismatch"));
    CHECK(reject([&](std::string& b) { b[30] ^= 1; }, "header hash mismatch"));
    CHECK(reject([&](std::string& b) { set_le64(b, 16, le64(b, 16) ^ 1); rehash_header(b); }, "manifest hash mismatch"));
    CHECK(reject([&](std::string&) {}, "config mismatch: file 'capacity=256' vs model 'capacity=512'", 512));
    CHECK(cold_ok("ctx change"));
    E.o.ctx = 256;
    CHECK(reject([&](std::string& b) { b = "garbage"; }, "truncated header"));
    // a file for a slot the load does not have (model.slots 2 -> 1) is removed
    {
        run(S, P1, 4);
        spit(base + ".slot1", "whatever");
        CHECK(S.save_prefix("test").saved == 1);
        CHECK(!exists(base + ".slot1"));   // save removes the files of the slots it does not write
        spit(base + ".slot1", "whatever");
        const Session::PersistReport rp = reload(E, S);
        CHECK(rp.restored == 1 && rp.rejected == 1 && !exists(base + ".slot1") && !exists(F0));
    }
    // not persistable: embedding overrides, an empty slot, spec != off -> skipped (old file removed)
    {
        static const float row[1] = {0.f};
        E.cached_emb.assign(E.cached.size(), nullptr);
        E.cached_emb[3] = row;
        spit(F0, "old");
        CHECK(S.save_prefix("test").saved == 0 && !exists(F0));
        E.cached_emb.clear();
        E.spec = "lookup";
        CHECK(S.save_prefix("test").saved == 0 && !exists(F0));
        E.spec = "off";
        CHECK(S.save_prefix("test").saved == 1 && exists(F0));
        E.spec = "auto";   // a load in another decoding mode: rejected
        CHECK(!app::load_prefix_state(E, 0, F0, nullptr).ok);
        E.spec = "off";
        E.reset_cache();
        CHECK(S.save_prefix("test").saved == 0 && !exists(F0));   // empty slot
        // ids out of step with the model position: refused
        E.cached = P1;
        CHECK(!app::save_prefix_state(E, 0, app::PrefixSlot{P1, {}, "", 0}, F0).ok && !exists(F0));
        E.cached.clear();
    }
    // two slots: both persisted (each with its own snapshot), LRU order + MRU record restored
    {
        app::Engine E2;
        E2.n_slots = 2;
        setup(E2);
        Session S2(E2);
        S2.reset_slots(2);
        const std::vector<int32_t> A = cat({1}, ids_range(65, 24)), B = cat({1}, ids_range(66, 20));
        auto ja = run(S2, A, 4, true);
        auto jb = run(S2, B, 4);
        CHECK(ja->result().slot == 0 && jb->result().slot == 1);
        const std::vector<int32_t> ca = E2.cached;   // slot 1 is active now
        const Session::PersistReport sp = S2.save_prefix("test");
        CHECK(sp.saved == 2 && exists(base + ".slot0") && exists(base + ".slot1"));
        app::unload(E2, false);
        S2.reset_slots(1);
        app::load(E2);
        E2.prefix_rollback = true;
        S2.reset_slots(2);
        const Session::PersistReport rp = S2.restore_prefix();
        CHECK(rp.restored == 2 && !exists(base + ".slot0") && !exists(base + ".slot1"));
        CHECK(S2.route(cat(A, ids_range(67, 2))) == 0 && S2.route(cat(B, ids_range(67, 2))) == 1);
        const std::vector<int32_t> A2 = cat(cat(A, std::vector<int32_t>(ja->result().gen.begin(), ja->result().gen.end() - 1)), ids_range(68, 3));
        auto ja2 = run(S2, A2, 4);
        CHECK(ja2->result().slot == 0 && ja2->result().path == 'a' && ja2->result().usage.cached == int64_t(A.size() + 3));
        const std::vector<int32_t> B2 = cat(B, ids_range(69, 3));
        auto jb2 = run(S2, B2, 4);
        CHECK(jb2->result().slot == 1 && jb2->result().path == 'b' && jb2->result().usage.cached == int64_t(B.size()));
        // reference without unload
        app::Engine R2;
        R2.n_slots = 2;
        init_engine(R2);
        Session SR2(R2);
        SR2.reset_slots(2);
        run(SR2, A, 4, true);
        run(SR2, B, 4);
        auto ra2 = run(SR2, A2, 4);
        auto rb2 = run(SR2, B2, 4);
        CHECK(ja2->result().gen == ra2->result().gen && jb2->result().gen == rb2->result().gen);
        (void)ca;
    }
}

// The Core on the synthetic model: idle unload saves, the autoloaded request resumes from the
// persisted prefix (path a) with the same greedy output as a server that never persisted;
// /admin/reset-cache while unloaded forgets the files; feature off writes nothing.
static void test_prefix_core() {
    const std::string dl = g_dir + "/pp_core_dev/.realrun.lockdir";
    const std::string dir = g_dir + "/pp_core";
    mkdir(dir.c_str(), 0755);
    const std::string base = dir + "/state.bin";
    auto on = [&](ServeConfig& c) {
        c.eng.prefix_persist = true;
        c.eng.prefix_persist_file = base;
    };
    const std::vector<int32_t> A = cat({1}, ids_range(71, 40));
    auto submit = [](CoreRig& R, const std::vector<int32_t>& prompt, int n) -> std::shared_ptr<Job> {
        auto j = mkjob(prompt, n);
        int ahead = 0;
        bool autoload = false;
        if (R.core->submit(j, &ahead, &autoload) != Core::kAdmitted) return nullptr;
        if (!wait_for([&] { return j->done(); }, 60)) return nullptr;
        return j;
    };
    std::vector<int32_t> gen_persist, gen_ref;
    int64_t cached_persist = -1, cached_ref = -1;
    char path_persist = '?', path_ref = '?';
    for (int pass = 0; pass < 2; ++pass) {
        const bool persist = pass == 0;
        rm_lockdir(dl);
        CoreRig R(0.005, true, dl, true, 1, persist ? std::function<void(ServeConfig&)>(on) : nullptr);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto ja = submit(R, A, 4);
        CHECK(ja && ja->result().ok && ja->result().path == 'c');
        if (!ja) return;
        CHECK(R.wait_state(State::Unloaded, 10));
        const std::string iu = R.cap.find("idle_unload");
        CHECK(has(iu, persist ? "\"prefix\":\"saved\"" : "\"prefix\":\"off\""));
        CHECK(exists(base + ".slot0") == persist);
        if (persist) CHECK(!R.cap.find("prefix_persist", {"\"action\":\"save\"", "\"trigger\":\"idle\"", "\"ok\":true"}).empty());
        // the conversation resumes: the previous prompt + the forwarded reply + a new tail
        const std::vector<int32_t> B =
            cat(cat(A, std::vector<int32_t>(ja->result().gen.begin(), ja->result().gen.end() - 1)), ids_range(72, 6));
        auto jb = submit(R, B, 5);
        CHECK(jb && jb->result().ok);
        if (!jb) return;
        (persist ? gen_persist : gen_ref) = jb->result().gen;
        (persist ? cached_persist : cached_ref) = jb->result().usage.cached;
        (persist ? path_persist : path_ref) = jb->result().path;
        if (persist) {
            CHECK(!exists(base + ".slot0"));   // consumed at the load
            CHECK(!R.cap.find("prefix_restore", {"\"restored\":1", "\"rejected\":0"}).empty());
            CHECK(!R.cap.find("prefix_persist", {"\"action\":\"restore\"", "\"record\":false"}).empty());
            // next idle unload saves again; reset-cache while unloaded removes the file
            CHECK(R.wait_state(State::Unloaded, 10));
            CHECK(exists(base + ".slot0"));
            std::string msg;
            CHECK(R.core->reset_cache(&msg) && has(msg, "1 files"));
            CHECK(!exists(base + ".slot0"));
            // shutdown while loaded saves too ("exit")
            auto jc = submit(R, A, 2);
            CHECK(jc && jc->result().ok && jc->result().path == 'c');
            R.core->stop();
            CHECK(exists(base + ".slot0"));
            CHECK(!R.cap.find("prefix_persist", {"\"trigger\":\"exit\"", "\"ok\":true"}).empty());
            remove_prefix_state(base + ".slot0");
        } else {
            CHECK(R.wait_state(State::Unloaded, 10));
            std::string msg;
            CHECK(!R.core->reset_cache(&msg) && msg == "model not loaded");   // unchanged without the feature
            R.core->stop();
            CHECK(ls(dir).empty());
        }
    }
    CHECK(path_persist == 'a' && cached_persist == int64_t(A.size() + 3));
    CHECK(path_ref == 'c' && cached_ref == 0);
    CHECK(!gen_persist.empty() && gen_persist == gen_ref);
    rm_lockdir(dl);
    // config keys: off by default, round-trip, type errors
    {
        ServeConfig c = serve_defaults();
        CHECK(c.eng.prefix_persist && c.eng.prefix_persist_file.empty());
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_persist":false,"prefix_persist_file":"~/pp/x.bin"}}})"), &c).errors.empty());
        const char* home = std::getenv("HOME");
        const std::string pp_home = home ? home : "";
        CHECK(!c.eng.prefix_persist && c.eng.prefix_persist_file == pp_home + "/pp/x.bin");
        const Value j = config_json(c);
        CHECK(!j.find("model")->find("advanced")->find("prefix_persist")->as_bool());
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_persist_file":""}}})"), &c).errors.empty() && c.eng.prefix_persist_file.empty());
        const ConfigReport r = apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_persist":1,"prefix_persist_file":3}}})"), &c);
        CHECK(has_err(r, "model.advanced.prefix_persist") && has_err(r, "model.advanced.prefix_persist_file"));
        ServeConfig cur = serve_defaults(), next;
        cur.eng.prefix_persist = false;
        const ConfigReport t = put_config(P4J(R"({"model":{"advanced":{"prefix_persist":true}}})"), &cur, &next);
        CHECK(contains(t.needs_reload, "model.advanced.prefix_persist"));
    }
}

// perf-prefix-ckpt: GDP prefix checkpoints through Session (path 'k') vs the plain engine
// =====================================================================================
// Runs `prompt` on E (checkpoints on) and R (off) with the same hints. Both are greedy, so equal
// prefill logits (E.snap.logits: the kept first-token logits) and equal transcripts are the
// bitwise claim; path / cached are E's reuse decision.
static bool run_pair(Session& S, app::Engine& E, Session& SR, app::Engine& R, const std::vector<int32_t>& prompt,
                     const std::vector<int64_t>& hints, char path_e, int64_t cached_e, char path_r, JobResult* out = nullptr) {
    auto je = mkjob(prompt, 5), jr = mkjob(prompt, 5);
    je->spec.ckpt_hints = hints;
    jr->spec.ckpt_hints = hints;
    S.run(*je);
    SR.run(*jr);
    const JobResult &a = je->result(), &b = jr->result();
    const bool logits = E.snap.valid && R.snap.valid && E.snap.logits.size() == R.snap.logits.size() &&
                        std::memcmp(E.snap.logits.data(), R.snap.logits.data(), E.snap.logits.size() * sizeof(float)) == 0;
    const bool ok = a.ok && b.ok && a.path == path_e && a.usage.cached == cached_e && b.path == path_r && a.gen == b.gen && logits;
    if (!ok)
        std::fprintf(stderr, "      prompt %zu: E path %c cached %lld (want %c %lld), R path %c (want %c), gen %s, logits %s\n",
                     prompt.size(), a.path, (long long)a.usage.cached, path_e, (long long)cached_e, b.path, path_r,
                     a.gen == b.gen ? "==" : "!=", logits ? "bitwise" : "DIFFER");
    if (out) *out = a;
    return ok;
}

static void test_prefix_ckpt_session() {
    app::Engine E, R;
    init_engine(E, 256, 3);
    init_engine(R);
    CHECK(E.prefix_rollback && E.m->prefix_checkpoint_capacity() == 3 && R.m->prefix_checkpoint_capacity() == 0);
    CHECK(E.m->gdp_state().n_slots() == 2 + 3 && R.m->gdp_state().n_slots() == 2);   // 1 slot: live + scratch (+ 3)
    Session S(E), SR(R);
    using V64 = std::vector<int64_t>;
    // a conversation: system + tools head (40 ids, hint 40) + one message (30)
    const std::vector<int32_t> H = cat({1}, ids_range(21, 39)), T1 = ids_range(22, 30), T2 = ids_range(23, 30);
    const std::vector<int32_t> Y = ids_range(25, 8);
    CHECK(T1[0] != T2[0] && Y[0] != T2[20]);
    const V64 hint{40};
    // 1. cold: plan(0, 70, chunk 16, hints {40}, tail 8): split at 40, saves {40, 56 (tail)}
    const std::vector<int32_t> Q1 = cat(H, T1);
    CHECK(run_pair(S, E, SR, R, Q1, hint, 'c', 0, 'c'));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{40, 56}));
    // 2. the live log's template tail: the next prompt shares all but the last 2 ids of the
    //    previous one -> plain engine: reset; checkpoints: the tail checkpoint at 56
    const std::vector<int32_t> Q2 = cat(std::vector<int32_t>(Q1.begin(), Q1.end() - 2), ids_range(24, 6));
    CHECK(run_pair(S, E, SR, R, Q2, hint, 'k', 56, 'c'));
    // 3. same head, another message: back to the head checkpoint (the tail one is dropped)
    const std::vector<int32_t> Q3 = cat(H, T2);
    CHECK(run_pair(S, E, SR, R, Q3, hint, 'k', 40, 'c'));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{40, 56}));   // 56 again: Q3's own tail
    // 4. divergence in the middle of the message (at 60): the tail checkpoint inside it
    const std::vector<int32_t> Q4 = cat(cat(H, std::vector<int32_t>(T2.begin(), T2.begin() + 20)), Y);
    CHECK(run_pair(S, E, SR, R, Q4, hint, 'k', 56, 'c'));
    // 5. an extension of the previous prompt (not of its reply): path b is deeper than any
    //    checkpoint and stays preferred, on both engines
    const std::vector<int32_t> Q5 = cat(Q4, ids_range(26, 5));
    CHECK(run_pair(S, E, SR, R, Q5, hint, 'b', int64_t(Q4.size()), 'b'));
    // 6. unrelated prompt (shares only <s>): no checkpoint below the common prefix -> the
    //    unchanged reset path
    CHECK(run_pair(S, E, SR, R, cat({1}, ids_range(27, 30)), hint, 'c', 0, 'c'));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{16}));   // the reset dropped all; Q6's tail
    const NemoModel::PrefixCkptStats& st = E.m->prefix_checkpoint_stats();
    CHECK(st.restores == 3 && E.st.ckpt_reused == 56 + 40 + 56);
    std::printf("    6 requests, E (N=3) vs R (off): paths c k k k b c vs c c c c b c; prefill logits bitwise + greedy "
                "transcripts equal; restored %llu x (%lld tokens not re-prefilled), %llu saves, %llu refreshes\n",
                (unsigned long long)st.restores, (long long)E.st.ckpt_reused, (unsigned long long)st.saves,
                (unsigned long long)st.refreshes);
    // 7. hints from the server's own prompt builder: chat history through the synthetic template
    {
        NemoTokenizer tok(model_dir() + "/tekken.json");
        chat::TemplateConfig tc;
        tc.default_reasoning_effort = "high";
        tc.allowed_reasoning_efforts = {"low", "high", "max"};
        chat::ChatTemplate tmpl(tok, tc);
        using chat::Message;
        const std::vector<Message> m2 = {Message::system("be brief"), Message::user("hi"), Message::assistant("Hello there"),
                                         Message::user("more")};
        TurnRecord none;
        const PromptBuild b = build_chat_prompt(tmpl, tok, m2, "high", "", false, none);
        uint32_t inst = 0;
        CHECK(tok.special_id("[INST]", &inst));
        int64_t first = -1, lastp = -1;
        for (size_t i = 0; i < b.ids.size(); ++i)
            if (b.ids[i] == int32_t(inst)) {
                if (first < 0) first = int64_t(i);
                lastp = int64_t(i);
            }
        const V64& h = b.ckpt_hints;
        CHECK(h == checkpoint_hints(tok, b.ids));
        CHECK(h.size() == 3 && std::is_sorted(h.begin(), h.end()) && h.front() == first && h.back() == lastp);
        CHECK(h.front() > 0 && h.back() < int64_t(b.ids.size()));
        // the next turn's prompt keeps this one's ids up to every hint (prefix-stable encoding)
        std::vector<Message> m3 = m2;
        m3.push_back(Message::assistant("ok"));
        m3.push_back(Message::user("again"));
        const PromptBuild b3 = build_chat_prompt(tmpl, tok, m3, "high", "", false, none);
        CHECK(b3.ids.size() > b.ids.size() && std::equal(b.ids.begin(), b.ids.begin() + h[1], b3.ids.begin()));
        CHECK(b3.ckpt_hints.front() == first && b3.ckpt_hints.back() > h.back());
        // no structure tokens: no hints
        CHECK(checkpoint_hints(tok, ids_range(28, 40)).empty() && checkpoint_hints(tok, {}).empty());
        std::printf("    chat hints (system + 2 user turns, %zu ids): {%lld, %lld, %lld}; next turn keeps the head hint\n",
                    b.ids.size(), (long long)h[0], (long long)h[1], (long long)h[2]);
    }
}

// A scaled long shared prefix (the live log's ~19.8K system + tools head, 1/20 scale on the
// synthetic CPU model): the head checkpoint skips re-prefilling it.
static void test_prefix_ckpt_long() {
    app::Engine E, R;
    init_engine(E, 2048, 2);
    init_engine(R, 2048);
    Session S(E), SR(R);
    const std::vector<int32_t> H = cat({1}, ids_range(31, 991));   // 992 = 62 chunks of 16
    const std::vector<int64_t> hint{int64_t(H.size())};
    JobResult a1, a2;
    CHECK(run_pair(S, E, SR, R, cat(H, ids_range(32, 40)), hint, 'c', 0, 'c', &a1));
    CHECK(run_pair(S, E, SR, R, cat(H, ids_range(33, 40)), hint, 'k', int64_t(H.size()), 'c', &a2));
    std::printf("    shared head %zu + 40-id message: path k cached %lld, prefill %.1f ms vs cold %.1f ms (synthetic CPU); "
                "logits bitwise == plain engine\n",
                H.size(), (long long)a2.usage.cached, a2.prefill_ms, a1.prefill_ms);
}

// perf2-prefetch-budget: the prefetch-selection keys (model.advanced.prefetch_vote / _vote_min_n /
// _top_b / _budget / _first_moe, demote_unused_prefetch, mtp_append_kv_only) and their flags.
// Defaults = the server's previous behaviour (demote on, everything else off); config_json
// round-trips them; out-of-range values are errors; flags > config; --spec auto honours an
// explicit demote off; the engine library default (EngineConfig) is untouched.
static void test_prefetch_config() {
    ServeConfig c = serve_defaults();
    const app::Opts& e0 = c.eng;
    CHECK(e0.prefetch_vote == 0 && e0.prefetch_vote_min_n == 16 && e0.prefetch_top_b == 0 && e0.prefetch_budget == 0);
    CHECK(!e0.prefetch_first_moe && e0.demote_unused && e0.mtp_append == "full");
    CHECK(!EngineConfig{}.demote_unused_prefetch && EngineConfig{}.prefetch_budget == 0);   // library default unchanged
    {
        const Value j = config_json(c);
        const Value* a = j.find("model")->find("advanced");
        CHECK(a->find("prefetch_vote")->as_int() == 0 && a->find("prefetch_vote_min_n")->as_int() == 16);
        CHECK(a->find("prefetch_top_b")->as_int() == 0 && a->find("prefetch_budget")->as_int() == 0);
        CHECK(!a->find("prefetch_first_moe")->as_bool() && a->find("demote_unused_prefetch")->as_bool());
        CHECK(!a->find("mtp_append_kv_only")->as_bool());
        // emitted after prefix_checkpoints, in the GUI's order (EngineArgs.advancedConfigKeys)
        std::vector<std::string> keys;
        for (const auto& kv : a->members()) keys.push_back(kv.first);
        const std::vector<std::string> tail = {"prefix_checkpoints", "prefix_spill", "prefix_spill_file",
                                               "prefix_spill_min_tokens", "prefetch_vote", "prefetch_vote_min_n",
                                               "prefetch_top_b", "prefetch_budget", "prefetch_first_moe",
                                               "demote_unused_prefetch", "mtp_append_kv_only", "prefill_block",
                                               "mma_experts", "mma_experts_xs", "mma_dense_small"};
        CHECK(keys.size() >= tail.size() && std::vector<std::string>(keys.end() - long(tail.size()), keys.end()) == tail);
    }
    // block prefill (REPORT-prefill-block.md): 1024 by default (the engine library: off), key and flag, 0..8192, reload tier
    {
        ServeConfig b = serve_defaults();
        CHECK(b.eng.prefill_block == 1024 && EngineConfig{}.prefill_block == 0);
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefill_block":2048}}})"), &b).errors.empty());
        CHECK(b.eng.prefill_block == 2048 && config_json(b).find("model")->find("advanced")->find("prefill_block")->as_int() == 2048);
        ServeConfig cur = serve_defaults(), next;
        CHECK(contains(put_config(P4J(R"({"model":{"advanced":{"prefill_block":0}}})"), &cur, &next).needs_reload, "model.advanced.prefill_block"));
        CHECK(next.eng.prefill_block == 0 && cur.eng.prefill_block == 1024);
        ServeConfig f = serve_defaults();
        parse_args({"--weights-dir", "/w", "--prefill-block", "4096"}, &f);
        CHECK(f.eng.prefill_block == 4096);
        // tensor-unit experts (REPORT-perf-expert-mma.md): 16 by default (the engine library: off), 0 = off
        ServeConfig em = serve_defaults();
        em.eng.weights_dir = "/w";
        CHECK(em.eng.mma_experts == 16 && !em.eng.mma_experts_xs && BackendOptions{}.mma_experts_min == 0);
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"mma_experts":0,"mma_experts_xs":true}}})"), &em).errors.empty());
        CHECK(em.eng.mma_experts == 0 && em.eng.mma_experts_xs);
        ServeConfig rt = serve_defaults();
        CHECK(apply_config_doc(config_json(em), &rt).errors.empty());
        CHECK(rt.eng.mma_experts == 0 && rt.eng.mma_experts_xs);
        CHECK(contains(put_config(P4J(R"({"model":{"advanced":{"mma_experts":0}}})"), &cur, &next).needs_reload, "model.advanced.mma_experts"));
        ServeConfig off = serve_defaults();
        parse_args({"--weights-dir", "/w", "--mma-experts", "off"}, &off);
        CHECK(off.eng.mma_experts == 0);
        // Defaults, the measured opt-in pair, config round trip and reload classification.
        ServeConfig sv = serve_defaults();
        sv.eng.weights_dir = "/w";
        CHECK(sv.eng.spec.empty() && sv.eng.mtp == "off" && sv.eng.arena_restore_pct == 50);
        CHECK(sv.eng.mma_dense == 16 && sv.eng.mma_experts == 16);
        CHECK(sv.eng.mma_dense_small == 0 && BackendOptions{}.mma_dense_small == 0);
        CHECK(apply_config_doc(P4J(R"({"model":{"spec":"auto","advanced":{"mma_experts":5,"mma_dense_small":6}}})"), &sv).errors.empty());
        ServeConfig sr = serve_defaults();
        CHECK(apply_config_doc(config_json(sv), &sr).errors.empty());
        CHECK(sr.eng.spec == "auto" && sr.eng.mma_dense == 16 && sr.eng.mma_experts == 5 && sr.eng.mma_dense_small == 6);
        CHECK(contains(put_config(P4J(R"({"model":{"advanced":{"mma_dense_small":6}}})"), &cur, &next).needs_reload,
                       "model.advanced.mma_dense_small"));
        ServeConfig sf = serve_defaults();
        parse_args({"--weights-dir", "/w", "--mma-experts", "5", "--mma-dense-small", "6"}, &sf);
        CHECK(sf.eng.mma_dense_small == 6 && sf.eng.mma_experts == 5 && sf.eng.mma_dense == 16);
        parse_args({"--weights-dir", "/w", "--mma-dense-small", "off"}, &sf);
        CHECK(sf.eng.mma_dense_small == 0);
        for (const char* v : {"-1", "17", "4294967302"}) {
            ServeConfig x = serve_defaults();
            bool threw = false;
            try {
                parse_args({"--weights-dir", "/w", "--mma-dense-small", v}, &x);
            } catch (const app::UsageError&) { threw = true; }
            CHECK(threw);
        }
        for (const char* v : {"-1", "8193"}) {
            ServeConfig x = serve_defaults();
            bool threw = false;
            try {
                parse_args({"--weights-dir", "/w", "--prefill-block", v}, &x);
            } catch (const app::UsageError&) { threw = true; }
            CHECK(threw);
        }
    }
    // the GUI default document (keys absent) keeps every default
    CHECK(apply_config_doc(P4J(kGuiDefaultDoc), &c).errors.empty());
    CHECK(c.eng.prefill_block == 1024 && c.eng.prefetch_budget == 0 && c.eng.demote_unused && c.eng.mtp_append == "full" && c.eng.prefetch_vote_min_n == 16);
    // every key maps onto the engine options and round-trips
    const char* doc = R"({"model":{"advanced":{"prefetch_vote":3,"prefetch_vote_min_n":32,"prefetch_top_b":64,
        "prefetch_budget":48,"prefetch_first_moe":true,"demote_unused_prefetch":false,"mtp_append_kv_only":true}}})";
    CHECK(apply_config_doc(P4J(doc), &c).errors.empty());
    const app::Opts& e = c.eng;
    CHECK(e.prefetch_vote == 3 && e.prefetch_vote_min_n == 32 && e.prefetch_top_b == 64 && e.prefetch_budget == 48);
    CHECK(e.prefetch_first_moe && !e.demote_unused && e.mtp_append == "kv");
    {
        const Value j = config_json(c);
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(j, &c2).errors.empty());
        const app::Opts& f = c2.eng;
        CHECK(f.prefetch_vote == 3 && f.prefetch_vote_min_n == 32 && f.prefetch_top_b == 64 && f.prefetch_budget == 48);
        CHECK(f.prefetch_first_moe && !f.demote_unused && f.mtp_append == "kv");
        CHECK(same_json(config_json(c2), j));
    }
    CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"mtp_append_kv_only":false,"demote_unused_prefetch":true}}})"), &c).errors.empty());
    CHECK(c.eng.mtp_append == "full" && c.eng.demote_unused);
    // validation: range / type errors, nothing applied
    const std::pair<const char*, const char*> bad[] = {
        {"prefetch_vote", "513"},        {"prefetch_vote", "-1"},          {"prefetch_vote", "\"2\""},
        {"prefetch_vote_min_n", "0"},    {"prefetch_vote_min_n", "65537"}, {"prefetch_top_b", "513"},
        {"prefetch_top_b", "-1"},        {"prefetch_budget", "513"},       {"prefetch_budget", "-1"},
        {"prefetch_budget", "1.5"},      {"prefetch_budget", "true"},      {"prefetch_first_moe", "1"},
        {"demote_unused_prefetch", "\"off\""}, {"mtp_append_kv_only", "\"kv\""},
        {"prefill_block", "8193"},       {"prefill_block", "-1"},          {"prefill_block", "\"2048\""},
        {"mma_experts", "-1"},           {"mma_experts", "\"off\""},        {"mma_experts_xs", "1"},
        {"mma_dense_small", "17"},       {"mma_dense_small", "-1"},
    };
    for (const auto& [k, v] : bad) {
        ServeConfig x = serve_defaults();
        const ConfigReport r = apply_config_doc(
            P4J(std::string(R"({"model":{"advanced":{")") + k + "\":" + v + "}}}"), &x);
        const bool ok = has_err(r, std::string("model.advanced.") + k) && x.eng.prefetch_budget == 0 && x.eng.prefetch_vote == 0 &&
                        x.eng.demote_unused && x.eng.mtp_append == "full";
        if (!ok) std::fprintf(stderr, "      missing error / applied for %s = %s\n", k, v);
        CHECK(ok);
    }
    // reload tier
    {
        ServeConfig cur = serve_defaults(), next;
        const ConfigReport r = put_config(P4J(R"({"model":{"advanced":{"prefetch_budget":32,"demote_unused_prefetch":false}}})"), &cur, &next);
        CHECK(r.errors.empty() && contains(r.needs_reload, "model.advanced.prefetch_budget") &&
              contains(r.needs_reload, "model.advanced.demote_unused_prefetch"));
        CHECK(next.eng.prefetch_budget == 32 && !next.eng.demote_unused && cur.eng.prefetch_budget == 0 && cur.eng.demote_unused);
    }
    // flags (common options) and their validation; flags > config
    c = serve_defaults();
    parse_args({"--weights-dir", "/w", "--prefetch-budget", "64", "--demote-unused-prefetch", "off", "--prefetch-vote", "2",
                "--prefetch-top-b", "96", "--prefetch-vote-min-n", "8", "--prefetch-first-moe", "on", "--mtp-append", "kv"},
               &c);
    CHECK(c.eng.prefetch_budget == 64 && !c.eng.demote_unused && c.eng.prefetch_vote == 2 && c.eng.prefetch_top_b == 96);
    CHECK(c.eng.prefetch_vote_min_n == 8 && c.eng.prefetch_first_moe && c.eng.mtp_append == "kv");
    c = serve_defaults();
    parse_args({"--weights-dir", "/w", "--demote-unused-prefetch", "on"}, &c);
    CHECK(c.eng.demote_unused);
    auto usage = [](std::vector<std::string> a) {
        a.insert(a.begin(), {"--weights-dir", "/w"});
        ServeConfig x = serve_defaults();
        try {
            parse_args(std::move(a), &x);
        } catch (const app::UsageError&) {
            return true;
        }
        return false;
    };
    CHECK(usage({"--prefetch-budget", "513"}) && usage({"--prefetch-budget", "-1"}) && !usage({"--prefetch-budget", "0"}) &&
          !usage({"--prefetch-budget", "512"}));
    CHECK(usage({"--prefetch-vote", "513"}) && usage({"--prefetch-top-b", "513"}) && usage({"--prefetch-vote-min-n", "0"}));
    CHECK(usage({"--demote-unused-prefetch", "maybe"}) && usage({"--demote-unused-prefetch"}));
    {   // flags > config file
        const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/pfbudget-cfg.json";
        {
            std::ofstream o(path);
            o << R"({"model":{"advanced":{"prefetch_budget":16,"demote_unused_prefetch":false,"mtp_append_kv_only":true}}})";
        }
        ServeConfig x = serve_defaults();
        parse_args({"--config", path, "--weights-dir", "/w", "--prefetch-budget", "24"}, &x);
        CHECK(x.eng.prefetch_budget == 24 && !x.eng.demote_unused && x.eng.mtp_append == "kv");
        std::remove(path.c_str());
    }
    // demote under --spec auto: default on (as before, when auto forced it); an explicit off wins
    {
        app::Opts o;
        o.spec = "auto";
        CHECK(app::effective_demote_unused(o));
        o.demote_unused = false;
        CHECK(!app::effective_demote_unused(o));
        o.spec = "off";
        CHECK(!app::effective_demote_unused(o));
        o.demote_unused = true;
        CHECK(app::effective_demote_unused(o));
    }
}

// The key, the flag, their validation; off by default everywhere.
static void test_prefix_ckpt_config() {
    ServeConfig c = serve_defaults();
    CHECK(c.eng.prefix_checkpoints == 4);
    CHECK(config_json(c).find("model")->find("advanced")->find("prefix_checkpoints")->as_int() == 4);
    CHECK(apply_config_doc(P4J(kGuiDefaultDoc), &c).errors.empty() && c.eng.prefix_checkpoints == 4);
    CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_checkpoints":6}}})"), &c).errors.empty());
    CHECK(c.eng.prefix_checkpoints == 6);
    {
        const Value j = config_json(c);
        CHECK(j.find("model")->find("advanced")->find("prefix_checkpoints")->as_int() == 6);
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(j, &c2).errors.empty() && c2.eng.prefix_checkpoints == 6);
    }
    for (const char* bad : {"65", "-1", "\"4\"", "1.5", "true"}) {
        ServeConfig x = serve_defaults();
        const ConfigReport r = apply_config_doc(P4J(std::string(R"({"model":{"advanced":{"prefix_checkpoints":)") + bad + "}}}"), &x);
        CHECK(has_err(r, "model.advanced.prefix_checkpoints") && x.eng.prefix_checkpoints == 4);
    }
    {   // a model.* key: reload tier
        ServeConfig cur = serve_defaults(), next;
        const ConfigReport r = put_config(P4J(R"({"model":{"advanced":{"prefix_checkpoints":8}}})"), &cur, &next);
        CHECK(r.errors.empty() && contains(r.needs_reload, "model.advanced.prefix_checkpoints") && next.eng.prefix_checkpoints == 8);
        CHECK(cur.eng.prefix_checkpoints == 4);
    }
    // the flag
    c = serve_defaults();
    parse_args({"--weights-dir", "/w", "--prefix-checkpoints", "6"}, &c);
    CHECK(c.eng.prefix_checkpoints == 6);
    auto usage = [](std::vector<std::string> a) {
        a.insert(a.begin(), {"--weights-dir", "/w"});
        ServeConfig x = serve_defaults();
        try {
            parse_args(std::move(a), &x);
        } catch (const app::UsageError&) {
            return true;
        }
        return false;
    };
    CHECK(usage({"--prefix-checkpoints", "65"}) && usage({"--prefix-checkpoints", "-1"}) && !usage({"--prefix-checkpoints", "0"}));
    // serve only: another command with it is a usage error
    app::Opts o;
    o.cmd = "bench";
    o.weights_dir = "/w";
    bool threw = false;
    try {
        app::validate_opts(o);
        o.prefix_checkpoints = 2;
        app::validate_opts(o);
    } catch (const app::UsageError& e) {
        threw = o.prefix_checkpoints == 2 && std::string(e.what()).find("prefix-checkpoints") != std::string::npos;
    }
    CHECK(threw);
    // a speculative engine ignores it (no GDP checkpoint slots allocated)
    {
        app::Engine E;
        E.o.spec = "lookup";
        init_engine(E, 256, 4);
        CHECK(E.spec == "lookup" && E.m->prefix_checkpoint_capacity() == 0 && E.m->gdp_state().n_slots() == 2);
    }
}

// perf2-pressure-guard: the host sampler (read-only sysctl + host_statistics64), the
// NEMO_TEST_MEM_PRESSURE override forms, and idle.on_memory_pressure in the config (default on,
// parsed, written back, live tier).
static void test_pressure_unit() {
    CHECK_STR(mem_pressure_name(MemPressure::Normal), "normal");
    CHECK_STR(mem_pressure_name(MemPressure::Warning), "warning");
    CHECK_STR(mem_pressure_name(MemPressure::Critical), "critical");
    CHECK_STR(mem_pressure_name(MemPressure::Unknown), "unknown");
    CHECK(parse_mem_pressure("normal") == MemPressure::Normal && parse_mem_pressure("1") == MemPressure::Normal);
    CHECK(parse_mem_pressure("warning") == MemPressure::Warning && parse_mem_pressure("warn") == MemPressure::Warning &&
          parse_mem_pressure("2") == MemPressure::Warning);
    CHECK(parse_mem_pressure("critical") == MemPressure::Critical && parse_mem_pressure("4") == MemPressure::Critical);
    CHECK(parse_mem_pressure("") == MemPressure::Unknown && parse_mem_pressure("0") == MemPressure::Unknown &&
          parse_mem_pressure("3") == MemPressure::Unknown && parse_mem_pressure("Critical") == MemPressure::Unknown);
    // the host: whatever the level is right now, it is one of the three, and memory is available
    const MemSample h = sample_host_memory();
#ifdef __APPLE__
    CHECK(h.level == MemPressure::Normal || h.level == MemPressure::Warning || h.level == MemPressure::Critical);
    CHECK(h.avail_ok && h.avail_bytes > (64ull << 20));
#else
    CHECK(h.level == MemPressure::Unknown && !h.avail_ok);
#endif
    // the override: a level name, or a file holding one (re-read per sample); available bytes stay the host's
    CHECK(sample_host_memory("critical").level == MemPressure::Critical);
    CHECK(sample_host_memory("warning").level == MemPressure::Warning);
    CHECK(sample_host_memory("normal").level == MemPressure::Normal);
    CHECK(sample_host_memory("bogus").level == MemPressure::Unknown);
#ifdef __APPLE__
    CHECK(sample_host_memory("critical").avail_ok);
#endif
    const std::string f = g_dir + "/mem_pressure_level";
    spit(f, "warning\n");
    CHECK(sample_host_memory(f).level == MemPressure::Warning);
    spit(f, "  critical  extra\n");
    CHECK(sample_host_memory(f).level == MemPressure::Critical);
    spit(f, "");
    CHECK(sample_host_memory(f).level == MemPressure::Unknown);
    ::unlink(f.c_str());
    CHECK(sample_host_memory(f).level == MemPressure::Unknown);   // missing file
    // config: idle.on_memory_pressure (design default on) is parsed, written back and live
    ServeConfig c = serve_defaults();
    CHECK(c.on_memory_pressure);
    CHECK(config_json(c).find("idle")->find("on_memory_pressure")->as_bool());
    CHECK(apply_config_doc(P4J(R"({"idle":{"on_memory_pressure":false}})"), &c).errors.empty() && !c.on_memory_pressure);
    CHECK(!config_json(c).find("idle")->find("on_memory_pressure")->as_bool());
    CHECK(has_err(apply_config_doc(P4J(R"({"idle":{"on_memory_pressure":"yes"}})"), &c), "idle.on_memory_pressure"));
    ServeConfig cur = serve_defaults(), next;
    ConfigReport r = put_config(P4J(R"({"idle":{"on_memory_pressure":false}})"), &cur, &next);
    CHECK(r.errors.empty() && contains(r.applied, "idle.on_memory_pressure") && r.needs_reload.empty() && r.needs_restart.empty());
    CHECK(!cur.on_memory_pressure && !next.on_memory_pressure);
    r = put_config(P4J(R"({"idle":{"minutes":5}})"), &cur, &next);   // absent: kept
    CHECK(r.errors.empty() && !cur.on_memory_pressure && !contains(r.applied, "idle.on_memory_pressure"));
}

namespace {
Value mem_status(CoreRig& R) {
    const Value st = R.core->status_json();
    const Value* id = st.find("idle");
    const Value* mp = id ? id->find("memory_pressure") : nullptr;
    return mp ? *mp : Value();
}
}  // namespace

// perf2-pressure-guard: the engine-side memory-pressure guard on the synthetic model (scripted
// probe, 25 ms period unless stated): sustained critical unloads an idle model (reason pressure)
// and autoload brings it back; warning / transients / the key off / unloaded / loading / admin
// actions never unload; a request that runs under critical pressure finishes (never cancelled)
// and the unload waits until the engine is idle again; the prefix caches are persisted.
static void test_core_pressure() {
    const std::string dl = g_dir + "/core_pressure/.realrun.lockdir";
    ::mkdir((g_dir + "/core_pressure").c_str(), 0755);
    rm_lockdir(dl);
    const int K = Core::kPressureCriticalSamples;
    // ---- normal -> warning -> transients -> sustained critical -> unload -> autoload ----
    {
        CoreRig R(0, true, dl);   // idle timer off: only the pressure guard can unload
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(wait_for([&] { return R.mem_calls.load() >= 4; }, 10));
        Value m = mem_status(R);
        CHECK(m.find("enabled") && m.find("enabled")->as_bool() && m.find("watching")->as_bool());
        CHECK(m.find("source")->as_string() == "test" && m.find("level")->as_string() == "normal");
        CHECK(m.find("available_bytes")->as_int() == int64_t(3ull << 30));
        CHECK(m.find("checked_at")->is_integral() && m.find("checked_at")->as_int() >= int64_t(std::time(nullptr)) - 5);
        CHECK(m.find("unload_after")->as_int() == K && m.find("unloads")->as_int() == 0 && m.find("deferred")->as_int() == 0);
        CHECK(std::fabs(m.find("interval_s")->as_number() - 0.025) < 1e-9 && m.find("samples")->as_int() >= 4);
        CHECK(m.find("last_unload_at")->is_null() && m.find("critical_samples")->as_int() == 0);
        CHECK(!R.cap.find("memory_pressure", {"\"level\":\"normal\"", "\"previous\":\"unknown\"", "\"action\":\"watch\""}).empty());
        CHECK(R.cap.count("memory_pressure") == 1);   // transitions only
        // warning, sustained: logged once, never unloads
        R.mem_level.store(int(MemPressure::Warning));
        int c0 = R.mem_calls.load();
        CHECK(wait_for([&] { return R.mem_calls.load() >= c0 + 10; }, 10));
        CHECK(R.core->state() == State::Ready && mem_status(R).find("level")->as_string() == "warning");
        CHECK(!R.cap.find("memory_pressure", {"\"level\":\"warning\"", "\"previous\":\"normal\""}).empty());
        CHECK(R.cap.count("memory_pressure") == 2);
        // transient critical samples (at most K - 1 in a row): no unload
        R.mem_pattern.store(1);
        c0 = R.mem_calls.load();
        CHECK(wait_for([&] { return R.mem_calls.load() >= c0 + 5 * K; }, 10));
        CHECK(R.core->state() == State::Ready && R.cap.count("pressure_unload") == 0);
        CHECK(mem_status(R).find("critical_samples")->as_int() < K);
        // back to normal (the streak is gone), then sustained critical: unloaded after K samples
        R.mem_level.store(int(MemPressure::Normal));
        R.mem_pattern.store(0);
        c0 = R.mem_calls.load();
        CHECK(wait_for([&] { return R.mem_calls.load() >= c0 + 2; }, 10));
        const auto t0 = std::chrono::steady_clock::now();
        R.mem_level.store(int(MemPressure::Critical));
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(since(t0) >= 0.025 * (K - 1) * 0.8);   // K samples one period apart, not one
        Value st = R.core->status_json();
        CHECK(st.find("reason")->as_string() == "pressure" && !st.find("model")->find("loaded")->as_bool());
        CHECK(!st.find("dev_lock")->find("held")->as_bool() && !exists(dl));
        CHECK(!R.E.m && R.E.tok && R.E.tmpl);
        CHECK(st.find("idle")->find("unload_at")->is_null());
        m = mem_status(R);
        CHECK(m.find("unloads")->as_int() == 1 && m.find("last_unload_at")->is_integral() && !m.find("watching")->as_bool());
        CHECK(m.find("level")->as_string() == "critical");
        CHECK(R.cap.count("pressure_unload") == 1 && R.cap.count("idle_unload") == 0);
        const std::string ks = "\"samples\":" + std::to_string(K);
        CHECK(!R.cap.find("pressure_unload", {"\"level\":\"critical\"", ks.c_str(), "\"avail_bytes\":3221225472",
                                               "\"interval_ms\":25", "\"snapshot\":\"off\"", "\"prefix\":\"off\""}).empty());
        CHECK(!R.cap.find("memory_pressure", {"\"level\":\"critical\"", "\"action\":\"unload\""}).empty());
        CHECK(!R.cap.find("dev_lock", {"\"action\":\"released\""}).empty());
        // unloaded: nothing is sampled
        c0 = R.mem_calls.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        CHECK(R.mem_calls.load() == c0 && R.core->state() == State::Unloaded);
        // autoload: the next request loads; with the pressure gone the model stays
        R.mem_level.store(int(MemPressure::Normal));
        auto j = R.run(61);
        CHECK(j && j->result().ok && j->result().usage.completion == 4);
        CHECK(!R.cap.find("model_load", {"\"trigger\":\"request\"", "\"waiting\":1"}).empty());
        CHECK(R.core->status_json().find("dev_lock")->find("held")->as_bool());
        CHECK(R.wait_state(State::Ready, 10));
        c0 = R.mem_calls.load();
        CHECK(wait_for([&] { return R.mem_calls.load() >= c0 + 4; }, 10));
        CHECK(R.core->state() == State::Ready && R.cap.count("pressure_unload") == 1);
        R.core->stop();
    }
    CHECK(!exists(dl));
    // ---- critical while requests run: both finish (never cancelled); the unload waits for idle ----
    setenv("NEMO_TEST_PREFILL_DELAY_MS", "40", 1);   // read by the Core constructor
    {
        CoreRig R(0, true, dl);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto a = mkjob(cat({1}, ids_range(62, 150)), 4);   // ~10 prefill forwards x 40 ms
        a->spec.request_id = "req_long";
        auto b = mkjob(cat({1}, ids_range(63, 12)), 4);
        b->spec.request_id = "req_queued";
        int ahead = 0;
        CHECK(R.core->submit(a, &ahead) == Core::kAdmitted);
        CHECK(wait_for([&] { return a->done() || a->phase.load() == Job::kPrefill; }, 30));
        R.mem_level.store(int(MemPressure::Critical));
        CHECK(R.core->submit(b, &ahead) == Core::kAdmitted && ahead == 1);
        const int c0 = R.mem_calls.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));   // 4 periods
        const int c1 = R.mem_calls.load();
        if (!a->done()) CHECK(c1 == c0);   // a still running (b not started): no sampling at all
        CHECK(wait_for([&] { return a->done() && b->done(); }, 60));
        CHECK(a->result().ok && !a->result().cancelled && a->result().usage.completion == 4);
        CHECK(b->result().ok && !b->result().cancelled && b->result().usage.completion == 4);
        // b started under critical pressure: logged as deferred, not cancelled
        CHECK(!R.cap.find("memory_pressure", {"\"action\":\"deferred\"", "\"id\":\"req_queued\"", "\"level\":\"critical\""}).empty());
        // idle again and still critical: unloaded after the debounce, after both requests ended
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(R.core->status_json().find("reason")->as_string() == "pressure");
        const Value m = mem_status(R);
        CHECK(m.find("deferred")->as_int() == 1 && m.find("unloads")->as_int() == 1);
        const int pa = R.cap.pos("request", {"\"id\":\"req_long\""}), pb = R.cap.pos("request", {"\"id\":\"req_queued\""});
        const int pu = R.cap.pos("pressure_unload");
        CHECK(pa >= 0 && pb > pa && pu > pb);
        CHECK(R.cap.find("request", {"\"finish\":\"cancelled\""}).empty());
        R.core->stop();
    }
    unsetenv("NEMO_TEST_PREFILL_DELAY_MS");
    // ---- idle.on_memory_pressure off: never sampled; a live PUT turns it on ----
    {
        CoreRig R(0, true, dl, true, 1, [](ServeConfig& c) { c.on_memory_pressure = false; });
        R.mem_level.store(int(MemPressure::Critical));
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j = R.run(64);
        CHECK(j && j->result().ok);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));   // 10 periods
        CHECK(R.core->state() == State::Ready && R.mem_calls.load() == 0);
        const Value m = mem_status(R);
        CHECK(!m.find("enabled")->as_bool() && !m.find("watching")->as_bool() && m.find("level")->is_null());
        CHECK(m.find("samples")->as_int() == 0 && m.find("checked_at")->is_null() && m.find("available_bytes")->is_null());
        CHECK(R.cap.count("memory_pressure") == 0 && R.cap.count("pressure_unload") == 0);
        const ConfigReport r = R.core->put_config(P4J(R"({"idle":{"on_memory_pressure":true}})"));
        CHECK(r.errors.empty() && contains(r.applied, "idle.on_memory_pressure"));
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(R.core->status_json().find("reason")->as_string() == "pressure");
        R.core->stop();
    }
    // ---- loading: not sampled; after the load the idle model unloads; autoload under critical
    //      pressure still answers the request, then unloads again ----
    setenv("NEMO_TEST_LOAD_DELAY_MS", "300", 1);
    {
        CoreRig R(0, true, dl);
        R.mem_level.store(int(MemPressure::Critical));
        R.core->start(true);
        CHECK(R.wait_state(State::Loading, 5));
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(R.core->state() == State::Loading && R.mem_calls.load() == 0);
        CHECK(R.wait_state(State::Unloaded, 20));
        CHECK(R.cap.count("pressure_unload") == 1 && R.cap.pos("model_load") >= 0 && R.cap.pos("model_load") < R.cap.pos("pressure_unload"));
        auto j = R.run(65);
        CHECK(j && j->result().ok && j->result().usage.completion == 4);
        CHECK(R.cap.count("model_load") == 2);
        CHECK(wait_for([&] { return R.cap.count("pressure_unload") == 2; }, 10));
        CHECK(R.wait_state(State::Unloaded, 10));
        R.core->stop();
    }
    unsetenv("NEMO_TEST_LOAD_DELAY_MS");
    // ---- admin actions restart the debounce: reset-cache every 30 ms keeps the model (150 ms period) ----
    {
        CoreRig R(0, true, dl, true, 1, nullptr, 150);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        R.mem_level.store(int(MemPressure::Critical));
        const auto t0 = std::chrono::steady_clock::now();
        std::string msg;
        int resets = 0;
        bool all_ok = true;   // one CHECK (a fixed check count whatever the timing)
        while (since(t0) < 0.6) {
            all_ok = R.core->reset_cache(&msg) && all_ok;
            ++resets;
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
        }
        CHECK(all_ok && resets >= 5);
        CHECK(R.core->state() == State::Ready && R.cap.count("pressure_unload") == 0);
        CHECK(mem_status(R).find("critical_samples")->as_int() < K);
        CHECK(R.wait_state(State::Unloaded, 10));   // left alone: K samples later
        R.core->stop();
    }
    // ---- prefix persistence: the pressure unload saves the slot's cache; the autoload restores it ----
    {
        const std::string dir = g_dir + "/core_pressure_pp";
        ::mkdir(dir.c_str(), 0755);
        const std::string base = dir + "/state.bin";
        remove_prefix_state(base + ".slot0");
        CoreRig R(0, true, dl, true, 1, [&](ServeConfig& c) {
            c.eng.prefix_persist = true;
            c.eng.prefix_persist_file = base;
        });
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j = R.run(66);
        CHECK(j && j->result().ok);
        R.mem_level.store(int(MemPressure::Critical));
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(!R.cap.find("pressure_unload", {"\"prefix\":\"saved\""}).empty());
        CHECK(!R.cap.find("prefix_persist", {"\"action\":\"save\"", "\"trigger\":\"pressure\"", "\"ok\":true"}).empty());
        CHECK(exists(base + ".slot0"));
        R.mem_level.store(int(MemPressure::Normal));
        auto k = R.run(66);
        CHECK(k && k->result().ok && k->result().usage.cached > 0);
        CHECK(!R.cap.find("prefix_restore", {"\"restored\":1", "\"rejected\":0"}).empty());
        R.core->stop();
        remove_prefix_state(base + ".slot0");   // the clean stop saved it again ("exit")
    }
    CHECK(!exists(dl));
}

// =====================================================================================
// perf2-ckpt-auto: prefix checkpoints under --spec auto through Session (path 'k')
// =====================================================================================
// One request on each engine (same hints, same sampling): E auto with checkpoints, R auto
// without, P plain with checkpoints. E and R: equal kept prefill logits (bitwise; both auto
// snapshots) and transcripts; P: equal transcript (greedy: auto == plain) and path.
struct TrioWant {
    char e, r, p;
    int64_t cached_e;
};
static bool run_trio(Session& SE, app::Engine& E, Session& SR, app::Engine& R, Session& SP, app::Engine& P,
                     const std::vector<int32_t>& prompt, const std::vector<int64_t>& hints, TrioWant w, JobResult* out = nullptr) {
    auto je = mkjob(prompt, 5), jr = mkjob(prompt, 5), jp = mkjob(prompt, 5);
    for (auto* j : {&je, &jr, &jp}) (*j)->spec.ckpt_hints = hints;
    SE.run(*je);
    SR.run(*jr);
    SP.run(*jp);
    const JobResult &a = je->result(), &b = jr->result(), &c = jp->result();
    const bool logits = E.snap.valid && R.snap.valid && E.snap.logits.size() == R.snap.logits.size() &&
                        std::memcmp(E.snap.logits.data(), R.snap.logits.data(), E.snap.logits.size() * sizeof(float)) == 0;
    // plain prefill == auto prefill on CPU (same trunk forwards; auto also reads the hiddens)
    const bool logits_p = P.snap.valid && P.snap.logits.size() == E.snap.logits.size() &&
                          std::memcmp(E.snap.logits.data(), P.snap.logits.data(), E.snap.logits.size() * sizeof(float)) == 0;
    const bool ok = a.ok && b.ok && c.ok && a.path == w.e && a.usage.cached == w.cached_e && b.path == w.r && c.path == w.p &&
                    (w.p != 'k' || c.usage.cached == w.cached_e) && a.gen == b.gen && a.gen == c.gen && logits && logits_p;
    if (!ok)
        std::fprintf(stderr, "      prompt %zu: E path %c cached %lld (want %c %lld), R path %c (want %c), P path %c cached %lld (want %c), "
                     "gen E%sR E%sP, logits E-R %s E-P %s\n", prompt.size(), a.path, (long long)a.usage.cached, w.e, (long long)w.cached_e,
                     b.path, w.r, c.path, (long long)c.usage.cached, w.p, a.gen == b.gen ? "==" : "!=", a.gen == c.gen ? "==" : "!=",
                     logits ? "bitwise" : "DIFFER", logits_p ? "bitwise" : "DIFFER");
    if (out) *out = a;
    return ok;
}

static void test_prefix_ckpt_auto_session() {
    app::Engine E, R, P;
    init_engine_auto(E, 256, 3);
    init_engine_auto(R);
    init_engine(P, 256, 3);
    CHECK(E.spec == "auto" && E.prefix_rollback && E.m->prefix_snapshots() && E.m->prefix_checkpoint_capacity() == 3);
    CHECK(R.spec == "auto" && R.m->prefix_checkpoint_capacity() == 0 && P.spec == "off" && P.m->prefix_checkpoint_capacity() == 3);
    // 1 slot: live + verify scratch + 3 checkpoints + the prefix bank (auto); R: no checkpoint slots
    CHECK(E.m->gdp_state().n_slots() == 2 + 3 + 1 && R.m->gdp_state().n_slots() == 2 + 1 && P.m->gdp_state().n_slots() == 2 + 3);
    Session S(E), SR(R), SP(P);
    using V64 = std::vector<int64_t>;
    // the plain suite's conversation (test_prefix_ckpt_session): system + tools head (40 ids, hint
    // 40) + one message (30). The first message repeats a 10-id block 3 times (repeated 6-gram
    // coverage 0.29 >= 0.25): auto starts with lookup drafts, so verifies (scratch bank, rollbacks)
    // run between the first saves and the later restores.
    const std::vector<int32_t> X = ids_range(22, 10), T2 = ids_range(23, 30);
    const std::vector<int32_t> H = cat({1}, ids_range(21, 39)), T1 = cat(cat(X, X), X);
    const std::vector<int32_t> Y = ids_range(25, 8);
    const V64 hint{40};
    // 1. cold: plan(0, 70, chunk 16, hints {40}, tail 8): split at 40, saves {40, 56}
    const std::vector<int32_t> Q1 = cat(H, T1);
    CHECK(run_trio(S, E, SR, R, SP, P, Q1, hint, {'c', 'c', 'c', 0}));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{40, 56}));
    for (int i = 0; i < 3; ++i) CHECK(E.m->prefix_checkpoint_pos(0, i) < 0 || E.m->prefix_checkpoint_resumable(0, i));
    // 2. the template tail: all but the last 2 ids shared -> the tail checkpoint at 56
    const std::vector<int32_t> Q2 = cat(std::vector<int32_t>(Q1.begin(), Q1.end() - 2), ids_range(24, 6));
    CHECK(run_trio(S, E, SR, R, SP, P, Q2, hint, {'k', 'c', 'k', 56}));
    // 3. same head, another message: the head checkpoint (it survived two drafted decodes)
    const std::vector<int32_t> Q3 = cat(H, T2);
    CHECK(run_trio(S, E, SR, R, SP, P, Q3, hint, {'k', 'c', 'k', 40}));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{40, 56}));
    // 4. divergence in the middle of the message (at 60): the tail checkpoint inside it
    const std::vector<int32_t> Q4 = cat(cat(H, std::vector<int32_t>(T2.begin(), T2.begin() + 20)), Y);
    CHECK(run_trio(S, E, SR, R, SP, P, Q4, hint, {'k', 'c', 'k', 56}));
    // 5. an extension of the previous prompt (not of its reply): path b (deeper) on all three
    const std::vector<int32_t> Q5 = cat(Q4, ids_range(26, 5));
    CHECK(run_trio(S, E, SR, R, SP, P, Q5, hint, {'b', 'b', 'b', int64_t(Q4.size())}));
    // 6. regenerate (same prompt): path b, the kept logits, no prefill and no checkpoint event
    CHECK(run_trio(S, E, SR, R, SP, P, Q5, hint, {'b', 'b', 'b', int64_t(Q5.size())}));
    // 7. unrelated prompt: no checkpoint below the common prefix -> reset (all dropped; Q7's tail)
    CHECK(run_trio(S, E, SR, R, SP, P, cat({1}, ids_range(27, 30)), hint, {'c', 'c', 'c', 0}));
    CHECK(E.m->prefix_checkpoint_positions(0) == (V64{16}));
    const NemoModel::PrefixCkptStats& st = E.m->prefix_checkpoint_stats();
    CHECK(st.restores == 3 && E.st.ckpt_reused == 56 + 40 + 56);
    CHECK(P.m->prefix_checkpoint_stats().restores == 3 && P.st.ckpt_reused == E.st.ckpt_reused);
    // sampled: path k (head) == the same request on the cold auto engine, per seed; seeds differ
    {
        auto jh = mkjob(Q1, 4);   // the head + its checkpoint again
        jh->spec.ckpt_hints = hint;
        S.run(*jh);
        CHECK(jh->result().ok && jh->result().path == 'c' && E.m->prefix_checkpoint_positions(0) == (V64{40, 56}));
        const std::vector<int32_t> Q8 = cat(H, ids_range(29, 30));
        auto js = mkjob_sampled(Q8, 10, 77);
        js->spec.ckpt_hints = hint;
        S.run(*js);
        CHECK(js->result().ok && js->result().path == 'k' && js->result().usage.cached == 40);
        app::Engine C;
        init_engine_auto(C);
        Session SC(C);
        auto cs = mkjob_sampled(Q8, 10, 77), cd = mkjob_sampled(Q8, 10, 78);
        SC.run(*cs);
        SC.run(*cd);
        CHECK(cs->result().path == 'c' && cs->result().gen == js->result().gen && cd->result().gen != cs->result().gen);
    }
    const uint64_t drafted = E.mtp_total.drafted;
    std::printf("    7 requests, E (auto, N=3) / R (auto, off) / P (plain, N=3): paths c k k k b b c / c c c c b b c / "
                "c k k k b b c;\n    prefill logits E == R bitwise, greedy transcripts E == R == P; restored %llu x (%lld tokens "
                "not re-prefilled); sampled path k == cold per seed; %llu drafted tokens on E\n",
                (unsigned long long)st.restores, (long long)E.st.ckpt_reused, (unsigned long long)drafted);
    CHECK(drafted > 0);   // verifies ran between the saves and the restores
}

// Cancel inside a path-k prefill (spec off and auto, N = 3): the checkpoints saved before the
// interrupt stay usable, a retry continues from the forwarded prefix (path a), and -- the
// rollback snapshot of the previous prompt is gone with the rows the restore gave up: a prompt
// extending that OLD prompt must not take path b (it would pair the old GDP state with the new
// prompt's KV rows [common, L)). Every result == a cold engine of the same mode.
static void test_prefix_ckpt_auto_cancel() {
    for (const char* mode : {"off", "auto"}) {
        const bool autom = std::string(mode) == "auto";
        auto init = [&](app::Engine& X, int n) {
            if (autom) init_engine_auto(X, 256, n);
            else init_engine(X, 256, n);
        };
        // H 40 (hint), Q1 = H + 80 (plan: split 40, saves {40, 104}); Q2 = H + 100 with a message
        // start at 88 (plan from 40: split 88, saves {40, 88, 120}); cancelled at the forward that
        // ends past 128 (pos 136 > |Q1|)
        const std::vector<int32_t> H = cat({1}, ids_range(41, 39));
        const std::vector<int32_t> Q1 = cat(H, ids_range(42, 80)), Q2 = cat(H, ids_range(43, 100));
        const std::vector<int64_t> h1{40}, h2{40, 88};
        auto job = [](const std::vector<int32_t>& p, const std::vector<int64_t>& h, int64_t mt = 5) {
            auto j = mkjob(p, mt);
            j->spec.ckpt_hints = h;
            return j;
        };
        auto cold = [&](const std::vector<int32_t>& p, const std::vector<int64_t>& h, JobResult* r, std::vector<float>* lg) {
            app::Engine C;
            init(C, 0);
            Session SC(C);
            auto j = job(p, h);
            SC.run(*j);
            *r = j->result();
            *lg = C.snap.logits;
        };
        auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        for (int variant = 0; variant < 2; ++variant) {   // 0: retry the cancelled prompt; 1: extend the OLD prompt
            app::Engine E;
            std::shared_ptr<Job> cur;
            E.on_forward_end = [&](int, int64_t pos) {
                if (cur && pos >= 128 && cur->phase.load() == Job::kPrefill) cur->request_cancel(Job::kClient);
            };
            init(E, 3);
            Session S(E);
            auto j1 = job(Q1, h1);
            S.run(*j1);
            CHECK(j1->result().ok && j1->result().path == 'c' && E.snap.valid);
            CHECK(E.m->prefix_checkpoint_positions(0) == (std::vector<int64_t>{40, 104}));
            cur = job(Q2, h2);
            S.run(*cur);
            const JobResult rc = cur->result();
            cur.reset();
            CHECK(rc.cancelled && rc.path == 'k' && rc.usage.cached == 40);
            CHECK(E.cached.size() == 136 && E.m->pos(0) == 136 && std::equal(E.cached.begin(), E.cached.end(), Q2.begin()));
            CHECK(!E.snap.valid);   // the restore to 40 < |Q1| gave up the snapshot's rows
            CHECK(E.m->prefix_checkpoint_positions(0) == (std::vector<int64_t>{40, 88, 120}));   // saved before the cancel
            for (int i = 0; i < 3; ++i) CHECK(!autom || E.m->prefix_checkpoint_resumable(0, i));
            JobResult rf;
            std::vector<float> lf;
            if (variant == 0) {
                // retry: continues from the forwarded prefix; then a divergence at 100 -> the
                // checkpoint at 88 the cancelled request saved
                auto jr = job(Q2, h2);
                S.run(*jr);
                cold(Q2, h2, &rf, &lf);
                CHECK(jr->result().ok && jr->result().path == 'a' && jr->result().usage.cached == 136);
                CHECK(jr->result().gen == rf.gen && same(E.snap.logits, lf));
                const std::vector<int32_t> Q4 = cat(std::vector<int32_t>(Q2.begin(), Q2.begin() + 100), ids_range(44, 12));
                auto j4 = job(Q4, h2);
                S.run(*j4);
                cold(Q4, h2, &rf, &lf);
                CHECK(j4->result().ok && j4->result().path == 'k' && j4->result().usage.cached == 88);
                CHECK(j4->result().gen == rf.gen && same(E.snap.logits, lf));
            } else {
                // the old prompt again, extended: before this round path b (the stale snapshot);
                // now the head checkpoint (common 40 with the cancelled prompt's rows)
                const std::vector<int32_t> Q3 = cat(Q1, ids_range(45, 5));
                auto j3 = job(Q3, h1);
                S.run(*j3);
                cold(Q3, h1, &rf, &lf);
                CHECK(j3->result().ok && j3->result().path == 'k' && j3->result().usage.cached == 40);
                CHECK(j3->result().gen == rf.gen && same(E.snap.logits, lf));
            }
        }
        std::printf("    %s: path k cancelled at 136 of 140 (> |previous prompt| 120): snapshot dropped, checkpoints {40, 88, 120} "
                    "kept;\n      retry -> a (136) == cold, divergence at 100 -> k (88) == cold; old prompt + 5 -> k (40), not b, == cold\n",
                    mode);
    }
}

// Under --spec auto the flag reserves the checkpoint slots too; mtp / lookup still ignore it.
static void test_prefix_ckpt_auto_config() {
    {
        app::Engine E;
        init_engine_auto(E, 256, 4);
        CHECK(E.spec == "auto" && E.m->prefix_checkpoint_capacity() == 4 && E.prefix_rollback);
        CHECK(E.m->gdp_state().n_slots() == 2 + 4 + 1);   // live + scratch + 4 + prefix bank
        CHECK(E.m->prefix_checkpoint_bytes() == uint64_t(4) * E.m->gdp_state().slot_stride());
        CHECK(E.gdp_bytes() == uint64_t(7) * E.m->gdp_state().slot_stride());
        // gpu_memory / the load-time arena clamp count the store's reserved bytes: checkpoints included
        CHECK(app::gpu_memory(E).caches >= E.gdp_bytes());
    }
    for (const char* sp : {"mtp", "lookup"}) {
        app::Engine E;
        E.o.spec = sp;
        init_engine(E, 256, 4);
        CHECK(E.spec == sp && E.m->prefix_checkpoint_capacity() == 0);
    }
    std::printf("    spec auto N=4: 7 GDP store slots per KV slot (live, scratch, 4 checkpoints, prefix bank); mtp / lookup: 0\n");
}

// perf2-reload-drain: graceful admin unload / reload through the Core on the synthetic model.
// NEMO_TEST_PREFILL_DELAY_MS / NEMO_TEST_DECODE_DELAY_MS stretch the forwards so the admin
// action lands mid-prefill / mid-generation. Covers: reload during prefill drains (no cancel, the
// request completes, the reload applies the pending config, later admissions wait behind it);
// unload during generation drains (prefix persist saves after the drain; autoload reloads);
// autoload off: 503 while an unload is pending; load turns a pending unload into a reload; last
// request wins; force keeps the immediate cancel; idle = immediate; a withdrawn queued request
// releases the barrier; shutdown drops a pending drain without waiting.
static void test_core_drain() {
    setenv("NEMO_TEST_PREFILL_DELAY_MS", "15", 1);   // read by the Core constructor
    setenv("NEMO_TEST_DECODE_DELAY_MS", "5", 1);
    const std::string dl = g_dir + "/core_drain/.realrun.lockdir";
    const std::vector<int32_t> P = cat({1}, ids_range(81, 150));   // ~10 prefill forwards (chunk 16) x 15 ms
    auto sub = [](CoreRig& R, const std::vector<int32_t>& prompt, int n, const char* id) -> std::shared_ptr<Job> {
        auto j = mkjob(prompt, n);
        j->spec.request_id = id;
        int ahead = 0;
        bool autoload = false;
        if (R.core->submit(j, &ahead, &autoload) != Core::kAdmitted) return nullptr;
        return j;
    };
    auto in_prefill = [](const std::shared_ptr<Job>& j, int64_t pos) {
        return wait_for([&] { return j->done() || (j->phase.load() == Job::kPrefill && j->prefill_pos.load() >= pos); }, 30) &&
               !j->done();
    };
    auto generating = [](const std::shared_ptr<Job>& j, int64_t n) {
        return wait_for([&] { return j->done() || (j->phase.load() == Job::kGenerating && j->generated.load() >= n); }, 30) &&
               !j->done();
    };
    // index of the first captured line of event ev containing all needles (-1: none)
    auto at = [](CoreRig& R, const char* ev, std::initializer_list<const char*> needles = {}) {
        std::lock_guard<std::mutex> g(R.cap.mu);
        for (size_t i = 0; i < R.cap.lines.size(); ++i) {
            const std::string& l = R.cap.lines[i];
            if (l.compare(0, std::strlen(ev) + 1, std::string(ev) + " ") != 0) continue;
            bool all = true;
            for (const char* n : needles) all = all && l.find(n) != std::string::npos;
            if (all) return int(i);
        }
        return -1;
    };
    auto field = [](const Value& v, const char* k) -> const Value* { return v.is_object() ? v.find(k) : nullptr; };
    // ---- 1. reload during an active prefill: drains, then reloads with the pending config ----
    {
        rm_lockdir(dl);
        CoreRig R(1.0, true, dl, false);   // idle timer on (60 s): unload_at must vanish while draining
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(R.core->status_json().find("drain")->is_null());
        CHECK(R.core->status_json().find("idle")->find("unload_at")->is_integral());
        CHECK(R.core->put_config(P4J(R"({"model":{"ctx":2048}})")).needs_reload == std::vector<std::string>{"model.ctx"});
        auto j1 = sub(R, P, 4, "req_long");
        CHECK(j1 && in_prefill(j1, 32));
        if (!j1) return;
        Core::AdminAnswer a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "draining" && field(a.body, "action")->as_string() == "reload");
        CHECK(field(a.body, "draining")->as_bool() && !field(a.body, "forced")->as_bool() && field(a.body, "replaced")->is_null());
        CHECK(field(a.body, "waiting")->find("active")->as_string() == "req_long" && field(a.body, "waiting")->find("ahead")->as_int() == 1);
        CHECK(has(field(a.body, "message")->as_string(), "nothing is cancelled"));
        Value st = R.core->status_json();
        const Value* d = st.find("drain");
        CHECK(d && d->is_object() && d->find("action")->as_string() == "reload" && d->find("waiting_for")->as_string() == "req_long");
        CHECK(d && d->find("ahead")->as_int() == 1 && d->find("queued_behind")->as_int() == 0 && d->find("since")->is_integral());
        CHECK(st.find("idle")->find("unload_at")->is_null());   // no idle unload while a drain is pending
        CHECK(st.find("state")->as_string() == "busy");
        // a request admitted while draining waits behind the reload (no 503) and runs on the new model
        ApiError e;
        CHECK(R.core->admissible(&e));
        auto j2 = sub(R, cat({1}, ids_range(82, 12)), 3, "req_after");
        CHECK(j2 != nullptr);
        CHECK(R.core->status_json().find("drain")->find("queued_behind")->as_int() == 1);
        // a repeated reload folds into the pending one
        a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "draining" && field(a.body, "replaced")->is_null());
        CHECK(wait_for([&] { return j1->done(); }, 60));
        const JobResult& r1 = j1->result();
        CHECK(r1.ok && !r1.cancelled && r1.usage.prompt == int64_t(P.size()) && r1.usage.completion > 0 && r1.prefill_ms > 0);
        CHECK(j2 && wait_for([&] { return j2->done(); }, 60));
        CHECK(j2 && j2->result().ok && j2->result().usage.completion > 0);
        CHECK(R.wait_state(State::Ready));
        st = R.core->status_json();
        CHECK(st.find("model")->find("ctx")->as_int() == 2048 && st.find("drain")->is_null());
        CHECK(st.find("config_pending")->find("needs_reload")->items().empty());
        CHECK(st.find("totals")->find("cancelled")->as_int() == 0 && st.find("totals")->find("drains")->as_int() == 1);
        CHECK(st.find("idle")->find("unload_at")->is_integral());   // the timer runs again after the reload
        // log order: drain pending -> req_long ends (not cancelled) -> drain complete -> unload -> load -> req_after
        const int i_pend = at(R, "admin_drain", {"\"action\":\"reload\"", "\"phase\":\"pending\"", "\"active\":\"req_long\""});
        const int i_long = at(R, "request", {"\"id\":\"req_long\""});
        const int i_done = at(R, "admin_drain", {"\"action\":\"reload\"", "\"phase\":\"complete\"", "\"waited_for\":\"req_long\"",
                                                 "\"ran\":1", "\"requests\":2", "\"queued_behind\":1"});
        const int i_unl = at(R, "unload");
        const int i_load = at(R, "model_load", {"\"trigger\":\"admin\"", "\"waiting\":1"});
        const int i_after = at(R, "request", {"\"id\":\"req_after\""});
        CHECK(i_pend >= 0 && i_long > i_pend && i_done > i_long && i_unl > i_done && i_load > i_unl && i_after > i_load);
        CHECK(at(R, "admin_drain", {"\"phase\":\"repeat\""}) > i_pend);
        CHECK(R.cap.find("request", {"\"id\":\"req_long\""}).find("cancel_reason") == std::string::npos);
        CHECK(R.cap.find("prefix", {"\"action\":\"cancelled_prefill\""}).empty());
        CHECK(R.cap.count("idle_unload") == 0);
        R.core->stop();
    }
    // ---- 2. unload during generation (prefix persist on): drains, saves, autoload brings it back ----
    {
        rm_lockdir(dl);
        const std::string dir = g_dir + "/core_drain_pp";
        mkdir(dir.c_str(), 0755);
        const std::string base = dir + "/state.bin";
        CoreRig R(0, true, dl, false, 1, [&](ServeConfig& c) {
            c.eng.prefix_persist = true;
            c.eng.prefix_persist_file = base;
        });
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j = sub(R, cat({1}, ids_range(83, 12)), 40, "req_gen");
        CHECK(j && generating(j, 2));
        if (!j) return;
        Core::AdminAnswer a = R.core->admin_unload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "draining" && field(a.body, "action")->as_string() == "unload");
        CHECK(field(a.body, "waiting")->find("active")->as_string() == "req_gen");
        CHECK(R.core->state() == State::Busy && R.core->loaded());
        CHECK(wait_for([&] { return j->done(); }, 60));
        CHECK(j->result().ok && !j->result().cancelled && j->result().usage.completion > 2);
        CHECK(R.wait_state(State::Unloaded));
        Value st = R.core->status_json();
        CHECK(st.find("reason")->as_string() == "manual" && !st.find("model")->find("loaded")->as_bool() && st.find("drain")->is_null());
        CHECK(exists(base + ".slot0"));
        const int i_req = at(R, "request", {"\"id\":\"req_gen\""});
        const int i_done = at(R, "admin_drain", {"\"action\":\"unload\"", "\"phase\":\"complete\"", "\"ran\":1"});
        const int i_save = at(R, "prefix_persist", {"\"action\":\"save\"", "\"trigger\":\"manual\"", "\"ok\":true"});
        CHECK(i_req >= 0 && i_done > i_req && i_save > i_done);
        // autoload: the next request loads again (and restores the saved prefix)
        auto k = R.run(84);
        CHECK(k && k->result().ok);
        CHECK(R.core->loaded() && !R.cap.find("model_load", {"\"trigger\":\"request\""}).empty());
        CHECK(!R.cap.find("prefix_restore", {"\"restored\":1"}).empty());
        R.core->stop();
        remove_prefix_state(base + ".slot0");
    }
    // ---- 3. autoload off: 503 while an unload drains; load turns it into a reload; last wins ----
    {
        rm_lockdir(dl);
        CoreRig R(0, false, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j = sub(R, P, 4, "req_a");
        CHECK(j && in_prefill(j, 32));
        if (!j) return;
        std::string msg;
        CHECK(R.core->request_unload(false, &msg) == 202 && has(msg, "unload pending"));
        auto x = mkjob(cat({1}, ids_range(85, 12)), 2);
        int ahead = 0;
        CHECK(R.core->submit(x, &ahead) == Core::kNotLoaded);
        ApiError e;
        CHECK(!R.core->admissible(&e) && e.status == 503 && e.code == "model_not_loaded");
        CHECK(has(e.message, "unload pending") && has(e.message, "autoload is off"));
        CHECK(R.core->status_json().find("drain")->find("action")->as_string() == "unload");   // not corrupted by the 503
        // POST /admin/load while the unload is pending: it becomes a reload
        Core::AdminAnswer a = R.core->admin_load();
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "draining" && field(a.body, "action")->as_string() == "reload");
        CHECK(field(a.body, "replaced")->as_string() == "unload");
        CHECK(R.core->status_json().find("drain")->find("action")->as_string() == "reload");
        CHECK(R.core->admissible(&e));   // a pending reload admits (the request waits behind it)
        // an unload after it: last request wins
        a = R.core->admin_unload(false);
        CHECK(a.status == 202 && field(a.body, "action")->as_string() == "unload" && field(a.body, "replaced")->as_string() == "reload");
        a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "action")->as_string() == "reload" && field(a.body, "replaced")->as_string() == "unload");
        CHECK(wait_for([&] { return j->done(); }, 60));
        CHECK(j->result().ok && !j->result().cancelled);
        CHECK(wait_for([&] { return R.cap.count("model_load") == 2; }, 30));
        CHECK(R.wait_state(State::Ready));
        CHECK(!R.cap.find("admin_drain", {"\"action\":\"reload\"", "\"phase\":\"complete\"", "\"requests\":4"}).empty());
        CHECK(R.core->status_json().find("drain")->is_null());
        // a request admitted behind a pending reload that an unload then replaced: 503 (nothing
        // loads the model again with autoload off)
        auto j2 = sub(R, P, 4, "req_b");
        CHECK(j2 && in_prefill(j2, 32));
        if (!j2) return;
        CHECK(R.core->admin_reload(false).status == 202);
        auto y = sub(R, cat({1}, ids_range(89, 12)), 2, "req_behind");
        CHECK(y != nullptr);
        if (!y) return;
        a = R.core->admin_unload(false);
        CHECK(a.status == 202 && field(a.body, "replaced")->as_string() == "reload");
        CHECK(wait_for([&] { return y->done(); }, 60));
        CHECK(j2->done() && j2->result().ok);
        CHECK(!y->result().ok && y->result().error.status == 503 && y->result().error.code == "model_not_loaded");
        CHECK(R.wait_state(State::Unloaded));
        CHECK(R.cap.count("model_load") == 2);
        R.core->stop();
    }
    // ---- 4. force: the immediate cancel (unchanged), also over a pending drain ----
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        // force reload: cancels (reason reload), then unload + load
        auto j = sub(R, P, 4, "req_force");
        CHECK(j && in_prefill(j, 32));
        if (!j) return;
        Core::AdminAnswer a = R.core->admin_reload(true);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "reloading" && field(a.body, "forced")->as_bool());
        CHECK(field(a.body, "cancelled")->as_string() == "req_force" && field(a.body, "cancelled_queued")->as_int() == 0);
        CHECK(wait_for([&] { return j->done(); }, 30));
        CHECK(j->result().cancelled && j->result().cancel_reason == Job::kReload && std::string(j->result().cancel_phase) == "prefill");
        CHECK(j->result().error.status == 503 && j->result().error.message == "model reloading: generation cancelled");
        CHECK(j->result().usage.prompt == int64_t(P.size()) && j->result().prefilled > 0);
        CHECK(wait_for([&] { return R.cap.count("model_load") == 2; }, 30));
        CHECK(R.wait_state(State::Ready));
        CHECK(has(R.cap.find("request", {"\"id\":\"req_force\""}), "\"cancel_reason\":\"reload\""));
        CHECK(!R.cap.find("admin_action", {"\"action\":\"reload\"", "\"mode\":\"forced\"", "\"cancelled\":\"req_force\""}).empty());
        // a drain pending, then force unload: the drain is dropped, the request cancelled (reason unload)
        auto j2 = sub(R, P, 4, "req_force2");
        CHECK(j2 && in_prefill(j2, 32));
        if (!j2) return;
        a = R.core->admin_unload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "draining");
        a = R.core->admin_unload(true);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "unloading" && field(a.body, "forced")->as_bool());
        CHECK(wait_for([&] { return j2->done(); }, 30));
        CHECK(j2->result().cancelled && j2->result().cancel_reason == Job::kUnload);
        CHECK(j2->result().error.message == "model unloaded: generation cancelled");
        CHECK(R.wait_state(State::Unloaded));
        CHECK(R.core->status_json().find("drain")->is_null() && R.core->status_json().find("reason")->as_string() == "manual");
        CHECK(!R.cap.find("admin_drain", {"\"action\":\"unload\"", "\"phase\":\"forced\""}).empty());
        CHECK(R.core->status_json().find("totals")->find("drains")->as_int() == 0);
        R.core->stop();
    }
    // ---- 5. idle: reload / unload act at once (unchanged), reload while unloaded = load ----
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        Core::AdminAnswer a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "reloading" && !field(a.body, "draining")->as_bool());
        CHECK(wait_for([&] { return R.cap.count("model_load") == 2; }, 30));
        CHECK(R.wait_state(State::Ready));
        CHECK(!R.cap.find("admin_action", {"\"action\":\"reload\"", "\"mode\":\"immediate\""}).empty());
        CHECK(R.cap.find("admin_drain").empty());
        a = R.core->admin_unload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "unloading" && field(a.body, "message")->as_string() == "unloading");
        CHECK(!field(a.body, "draining")->as_bool() && !field(a.body, "forced")->as_bool());
        CHECK(R.wait_state(State::Unloaded));
        std::string msg;
        CHECK(R.core->request_unload(false, &msg) == 200 && msg == "not loaded");
        a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "status")->as_string() == "loading");
        CHECK(R.wait_state(State::Ready));
        CHECK(R.cap.count("model_load") == 3);
        R.core->stop();
    }
    // ---- 6. queued requests ahead of the drain run first; a withdrawn one releases the barrier ----
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j1 = sub(R, P, 4, "req_q1");
        CHECK(j1 && in_prefill(j1, 16));
        auto j2 = sub(R, cat({1}, ids_range(86, 12)), 3, "req_q2");
        auto j3 = sub(R, cat({1}, ids_range(87, 12)), 3, "req_q3");
        CHECK(j1 && j2 && j3);
        if (!j1 || !j2 || !j3) return;
        Core::AdminAnswer a = R.core->admin_reload(false);
        CHECK(a.status == 202 && field(a.body, "waiting")->find("ahead")->as_int() == 3);
        auto j4 = sub(R, cat({1}, ids_range(88, 12)), 3, "req_q4");
        CHECK(j4 != nullptr);
        CHECK(R.core->withdraw(j3));   // the client of a request ahead of the drain went away
        Value st = R.core->status_json();
        CHECK(st.find("drain")->find("ahead")->as_int() == 2 && st.find("drain")->find("queued_behind")->as_int() == 1);
        CHECK(j4 && wait_for([&] { return j4->done(); }, 60));
        CHECK(j1->done() && j2->done() && j1->result().ok && j2->result().ok && j4->result().ok);
        const int i2 = at(R, "request", {"\"id\":\"req_q2\""});
        const int i_done = at(R, "admin_drain", {"\"phase\":\"complete\"", "\"ran\":2"});
        const int i_load = at(R, "model_load", {"\"waiting\":1"});
        const int i4 = at(R, "request", {"\"id\":\"req_q4\""});
        CHECK(at(R, "request", {"\"id\":\"req_q1\""}) < i2 && i2 < i_done && i_done < i_load && i_load < i4);
        CHECK(at(R, "request", {"\"id\":\"req_q3\""}) < 0);
        R.core->stop();
    }
    // ---- 7. shutdown with a drain pending: no wait, the drain is dropped ----
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, false);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        auto j = sub(R, P, 4, "req_shut");
        CHECK(j && in_prefill(j, 16));
        if (!j) return;
        CHECK(R.core->admin_reload(false).status == 202);
        const auto t0 = std::chrono::steady_clock::now();
        R.core->stop();
        CHECK(since(t0) < 5.0);
        CHECK(j->done() && j->result().cancelled && j->result().cancel_reason == Job::kShutdown);
        CHECK(!R.cap.find("admin_drain", {"\"action\":\"reload\"", "\"phase\":\"dropped\"", "\"reason\":\"shutdown\""}).empty());
        std::string msg;
        CHECK(R.core->request_reload(false, &msg) == 409 && msg == "server is stopping");
        CHECK(R.cap.count("model_load") == 1);
        app::unload(R.E, false);
    }
    unsetenv("NEMO_TEST_PREFILL_DELAY_MS");
    unsetenv("NEMO_TEST_DECODE_DELAY_MS");
}

// =====================================================================================
// perf2-prefix-spill: a long slot cache dropped by a request is written to disk first and
// restored when its prompt returns (model.advanced.prefix_spill). Synthetic only.
// =====================================================================================
namespace {
// lines of event `ev` holding every needle
int count_ev(Captured& c, const char* ev, std::initializer_list<const char*> needles = {}) {
    std::lock_guard<std::mutex> g(c.mu);
    int n = 0;
    for (const std::string& l : c.lines) {
        if (l.compare(0, std::strlen(ev) + 1, std::string(ev) + " ") != 0) continue;
        bool all = true;
        for (const char* x : needles) all = all && l.find(x) != std::string::npos;
        n += all ? 1 : 0;
    }
    return n;
}
void clear_ev(Captured& c) {
    std::lock_guard<std::mutex> g(c.mu);
    c.lines.clear();
}
void rm_dir_files(const std::string& dir) {   // the files of dir, and its sub-directories (re-runs)
    for (const std::string& f : ls(dir)) {
        const std::string p = dir + "/" + f;
        struct stat st;
        if (::lstat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            ::chmod(p.c_str(), 0700);
            rm_dir_files(p);
            ::rmdir(p.c_str());
        } else {
            ::unlink(p.c_str());
        }
    }
}
// An engine + session on the synthetic model (ctx 256, chunk 16) with the spill bank on at
// min_tokens 32 (or off), events captured.
struct SpillRig {
    app::Engine E;
    std::unique_ptr<Session> S;
    Captured cap;
    SpillRig(const std::string& base, bool spill = true, int ckpts = 0, int slots = 1,
             const std::function<void(app::Engine&)>& tweak = nullptr) {
        E.o.prefix_spill = spill;
        E.o.prefix_spill_file = base;
        E.o.prefix_spill_min_tokens = 32;
        E.n_slots = slots;
        if (tweak) tweak(E);
        E.log.set_stderr_mirror(false);
        init_engine(E, 256, ckpts);
        E.log.set_sink([this](diag::Level, const char* ev, const std::string& l) { cap.add(ev, l); }, diag::Level::Info);
        S.reset(new Session(E));
        S->reset_slots(slots);
        S->spill_load();
    }
    ~SpillRig() {
        S.reset();
        E.log.set_sink(nullptr, diag::Level::Info);
    }
    JobResult run(const std::vector<int32_t>& prompt, int n, bool record = false, const std::vector<int64_t>& hints = {}) {
        auto j = mkjob(prompt, n, record ? Api::Chat : Api::Completion);
        if (record) {
            j->spec.record_turn = true;
            j->spec.msgs = {chat::Message::user("turn")};
            j->spec.effort = "high";
        }
        j->spec.ckpt_hints = hints;
        S->run(*j);
        return j->result();
    }
    Session::SpillInfo entry(int k) const { return S->spill_info().at(size_t(k)); }
};
JobResult run_plain(Session& s, const std::vector<int32_t>& prompt, int n, const std::vector<int64_t>& hints = {}) {
    auto j = mkjob(prompt, n);
    j->spec.ckpt_hints = hints;
    s.run(*j);
    return j->result();
}
uint32_t file_mode(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 ? uint32_t(st.st_mode & 0777) : 0;
}
}  // namespace

static void test_prefix_spill_session() {
    const std::string dir = g_dir + "/spill_session";
    mkdir(dir.c_str(), 0700);
    rm_dir_files(dir);
    const std::string base = dir + "/spill.bin", F0 = base + ".0", F1 = base + ".1";
    {
        app::Opts o;
        CHECK(has(app::prefix_spill_path(o, 1), "/.cache/nemo-engine/prefix-spill.bin.1"));
        o.prefix_spill_file = base;
        CHECK_STR(app::prefix_spill_path(o, 0), F0);
    }
    SpillRig X(base);                       // spill on
    SpillRig D(dir + "/off.bin", false);    // spill off: the old behaviour, side requests included
    app::Engine R;                          // the main conversation alone (never a side request)
    init_engine(R);
    Session SR(R);
    CHECK(X.S->spill_active() && !D.S->spill_active() && X.S->spill_info().size() == size_t(Session::kSpillBank));
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"load\"", "\"enabled\":true", "\"entries\":0"}) == 1);
    const std::vector<int32_t> A = cat({1}, ids_range(81, 80));      // 81 tokens: 6 prefill chunks
    const std::vector<int32_t> side = cat({1}, ids_range(82, 12));   // 13 tokens: below min_tokens
    // 1. the main turn: cold everywhere
    const JobResult x1 = X.run(A, 6, true), d1 = D.run(A, 6, true), r1 = run_plain(SR, A, 6);
    CHECK(x1.ok && x1.path == 'c' && d1.path == 'c' && r1.path == 'c' && x1.gen == d1.gen && x1.gen == r1.gen);
    CHECK_EQ(X.E.cached.size(), A.size() + 5);
    // 2. a side request (it records its own turn): X spills the main cache before the reset
    const JobResult x2 = X.run(side, 4, true), d2 = D.run(side, 4, true);
    CHECK(x2.ok && x2.path == 'c' && d2.path == 'c' && x2.gen == d2.gen);
    CHECK(exists(F0) && !exists(F1) && file_mode(F0) == 0600);
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"save\"", "\"trigger\":\"reset\"", "\"entry\":0", "\"reason\":\"empty\"",
                                            "\"tokens\":86", "\"keep\":0", "\"snap_tokens\":81", "\"record\":true"}) == 1);
    CHECK(X.entry(0).valid && X.entry(0).tokens == 86 && X.entry(0).snap_tokens == 81 && !X.entry(1).valid);
    CHECK(ls(dir) == std::vector<std::string>{"spill.bin.0"});   // no temp left, nothing for D
    {   // the main record survives in the bank (offered after the slot's own); D lost it
        const std::vector<TurnRecord> rx = X.S->records(), rd = D.S->records();
        CHECK(rx.size() == 2 && rx[0].prompt == side && rx[1].prompt == A && rx[1].gen == x1.gen);
        CHECK(rd.size() == 1 && rd[0].prompt == side);
    }
    // 3. the conversation continues (A + its reply + a new message): restore + path a, tail only
    const std::vector<int32_t> A2 = cat(cat(A, x1.gen), ids_range(83, 9));
    const JobResult x3 = X.run(A2, 5), d3 = D.run(A2, 5), r3 = run_plain(SR, A2, 5);
    CHECK(x3.ok && x3.path == 'a' && x3.usage.cached == 86 && x3.prefilled == int64_t(A2.size()) - 86);
    CHECK(d3.path == 'c' && d3.usage.cached == 0 && r3.path == 'a' && r3.usage.cached == 86);
    CHECK(x3.gen == r3.gen && x3.gen == d3.gen);   // == the uninterrupted engine == a cold prefill
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"restore\"", "\"entry\":0", "\"tokens\":86", "\"snap_tokens\":81", "\"reuse\":86",
                                            "\"prev_reuse\":0", "\"record\":true", "\"kept\":true"}) == 1);
    CHECK(exists(F0) && X.entry(0).valid);   // kept: the conversation may come back again
    CHECK(X.S->record().valid && X.S->record().prompt == A);   // the restored slot's record
    // 4. the side request again: the extended main cache replaces its older entry ("extends")
    clear_ev(X.cap);
    CHECK(X.run(side, 4, true).gen == x2.gen && D.run(side, 4, true).gen == x2.gen);
    const int64_t n4 = int64_t(A2.size()) + 4;
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"save\"", "\"entry\":0", "\"reason\":\"extends\"", "\"replaced\":86"}) == 1);
    CHECK(X.entry(0).tokens == n4 && X.entry(0).snap_tokens == int64_t(A2.size()) && !X.entry(1).valid);
    // 5. regenerate: the prompt equals the entry's snapshot -> restore + path b from the kept logits
    const JobResult x5 = X.run(A2, 5), d5 = D.run(A2, 5);
    CHECK(x5.ok && x5.path == 'b' && x5.usage.cached == int64_t(A2.size()) && x5.prefilled == 0 && x5.gen == x3.gen);
    CHECK(d5.path == 'c' && d5.gen == x3.gen);
    // 6. an edited follow-up (A + another message): nothing of the bank applies -> path c, and the
    //    slot's cache (== entry 0) is not written again ("unchanged")
    clear_ev(X.cap);
    const std::vector<int32_t> B = cat(A, ids_range(84, 7));
    const JobResult x6 = X.run(B, 5), d6 = D.run(B, 5);
    CHECK(x6.path == 'c' && x6.gen == d6.gen);
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"skip\"", "\"reason\":\"unchanged\""}) == 1);
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"restore\""}) == 0);
    // ... then a side request spills it into the free entry, and its non-spliced follow-up (B + a
    //    message) restores it through its snapshot: path b
    CHECK(X.run(side, 4).ok && D.run(side, 4).ok);
    CHECK(X.entry(1).valid && X.entry(1).tokens == int64_t(B.size()) + 4 && X.entry(1).snap_tokens == int64_t(B.size()));
    const std::vector<int32_t> B2 = cat(B, ids_range(85, 5));
    const JobResult x7 = X.run(B2, 4), d7 = D.run(B2, 4);
    CHECK(x7.path == 'b' && x7.usage.cached == int64_t(B.size()) && x7.gen == d7.gen && d7.path == 'c');
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"restore\"", "\"entry\":1", "\"reuse\":88"}) == 1);
    // 7. a full bank: the entry with the fewest tokens goes, never one > 2x the evicted cache
    clear_ev(X.cap);
    const std::vector<int32_t> N = cat({1}, ids_range(86, 39));   // 40 tokens
    CHECK(X.run(N, 4).path == 'c');   // evicts B2's cache (96): entry 1 (92) < entry 0 (100)
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"save\"", "\"entry\":1", "\"reason\":\"smallest\"", "\"tokens\":96",
                                            "\"replaced\":92"}) == 1);
    CHECK(X.run(side, 4).ok);         // evicts N (43): entry 1 holds 96 > 2 x 43 -> kept
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"skip\"", "\"reason\":\"keep_larger\"", "\"tokens\":43"}) == 1);
    CHECK(X.entry(0).tokens == n4 && X.entry(1).tokens == 96);
    const std::vector<int32_t> M = cat({1}, ids_range(87, 54));   // 55 tokens
    CHECK(X.run(M, 4).path == 'c' && X.run(side, 4).ok);   // evicts M (58): 96 <= 116 -> replaced
    CHECK(count_ev(X.cap, "prefix_spill", {"\"action\":\"save\"", "\"entry\":1", "\"reason\":\"smallest\"", "\"tokens\":58"}) == 1);
    CHECK(X.entry(1).tokens == 58);
    // below min_tokens nothing is ever logged or written (the side cache: 16 tokens)
    CHECK(count_ev(X.cap, "prefix_spill", {"\"tokens\":16"}) == 0);
    // the spill-off engine never logged a prefix_spill event nor wrote a file
    CHECK(D.cap.count("prefix_spill") == 0 && !exists(dir + "/off.bin.0") && !exists(dir + "/off.bin.1"));
    // the records follow the bank: clear_record() drops them too
    X.S->clear_record();
    CHECK(X.S->records().empty());

    // ---- rejections: fail closed (entry + file dropped), the request runs on what the slot has ----
    {
        SpillRig Y(dir + "/rej.bin");
        const std::string G0 = dir + "/rej.bin.0";
        auto respill = [&] {   // entry 0 = A's cache, the slot holds the side request
            if (!Y.entry(0).valid) Y.run(A, 6);
            if (Y.E.cached.size() != side.size() + 3) Y.run(side, 4);
            return Y.entry(0).valid && exists(G0);
        };
        auto rejected = [&](const std::function<void()>& corrupt, const char* stage, const char* needle) {
            if (!respill()) return false;
            corrupt();
            clear_ev(Y.cap);
            const JobResult r = Y.run(A2, 5);
            const bool logged = count_ev(Y.cap, "prefix_spill", {"\"action\":\"reject\"", stage, needle}) == 1;
            const bool ok = r.ok && r.path == 'c' && r.usage.cached == 0 && r.gen == x3.gen && !Y.entry(0).valid && !exists(G0) && logged;
            if (!ok) std::fprintf(stderr, "      spill reject (%s / %s): path %c logged %d\n", stage, needle, r.path, int(logged));
            Y.run(side, 4);   // A2's cache goes to the bank: drop it, the next case starts from A again
            Y.S->spill_remove("test");
            return ok;
        };
        auto flip = [&](size_t off_from_end) {
            std::string b = slurp(G0);
            b[b.size() - off_from_end] ^= 1;
            spit(G0, b);
        };
        CHECK(rejected([&] { flip(7); }, "\"stage\":\"import\"", "state hash mismatch"));
        CHECK(rejected([&] { std::string b = slurp(G0); b[30] ^= 1; spit(G0, b); }, "\"stage\":\"check\"", "header hash mismatch"));
        CHECK(rejected([&] { std::string b = slurp(G0); b.resize(b.size() / 2); spit(G0, b); }, "\"stage\":\"check\"", "file size"));
        CHECK(rejected([&] { std::string b = slurp(G0); b[kPrefixHeaderBytes + 2] ^= 1; spit(G0, b); }, "\"stage\":\"check\"",
                       "meta hash mismatch"));
        CHECK(rejected([&] { ::unlink(G0.c_str()); }, "\"stage\":\"check\"", "missing"));
        {   // a valid file for another context size (the same ids): descriptor mismatch
            app::Engine Z;
            Z.log.set_stderr_mirror(false);
            init_engine(Z, 512);
            Session SZ(Z);
            run_plain(SZ, A, 6);
            CHECK(Z.cached == std::vector<int32_t>(A2.begin(), A2.begin() + 86));
            CHECK(rejected([&] { CHECK(app::save_prefix_state(Z, 0, app::PrefixSlot{Z.cached, Z.snap, "", 0}, G0).ok); },
                           "\"stage\":\"check\"", "config mismatch: file 'capacity=512' vs model 'capacity=256'"));
        }
        {   // a valid file of this model holding other ids than the entry: content changed
            app::Engine Z;
            Z.log.set_stderr_mirror(false);
            init_engine(Z);
            Session SZ(Z);
            run_plain(SZ, B, 6);
            CHECK(rejected([&] { CHECK(app::save_prefix_state(Z, 0, app::PrefixSlot{Z.cached, Z.snap, "", 0}, G0).ok); },
                           "\"stage\":\"check\"", "file content changed"));
        }
        // after all that the bank works again
        CHECK(respill());
        const JobResult ok = Y.run(A2, 5);
        CHECK(ok.path == 'a' && ok.usage.cached == 86 && ok.gen == x3.gen);
    }

    // ---- a failed write never fails the request ----
    {
        const std::string blocker = dir + "/blocker";
        spit(blocker, "a file, not a directory");
        SpillRig W(blocker + "/spill.bin");
        CHECK(W.run(A, 6).gen == x1.gen);
        const JobResult w2 = W.run(side, 4);
        CHECK(w2.ok && w2.path == 'c' && w2.gen == x2.gen);
        CHECK(count_ev(W.cap, "prefix_spill", {"\"action\":\"save_failed\"", "\"error\":\"open tmp: Not a directory\""}) == 1);
        CHECK(!W.entry(0).valid && !W.entry(1).valid);
        const JobResult w3 = W.run(A2, 5);
        CHECK(w3.ok && w3.path == 'c' && w3.gen == x3.gen);
        // a read-only directory: the temp file cannot be created; nothing is left behind
        const std::string ro = dir + "/ro";
        mkdir(ro.c_str(), 0700);
        SpillRig W2(ro + "/spill.bin");
        ::chmod(ro.c_str(), 0500);
        W2.run(A, 6);
        const JobResult q = W2.run(side, 4);
        ::chmod(ro.c_str(), 0700);
        CHECK(q.ok && q.path == 'c' && q.gen == x2.gen);
        CHECK(count_ev(W2.cap, "prefix_spill", {"\"action\":\"save_failed\"", "open tmp"}) == 1);
        CHECK(ls(ro).empty());
    }

    // ---- spec != off: disabled at load (stale bank files removed), nothing spilled ----
    {
        const std::string lb = dir + "/lookup.bin";
        spit(lb + ".0", "stale");
        SpillRig L(lb, true, 0, 1, [](app::Engine& e) { e.o.spec = "lookup"; });
        CHECK(L.E.spec == "lookup" && !L.S->spill_active() && !exists(lb + ".0"));
        CHECK(count_ev(L.cap, "prefix_spill", {"\"action\":\"load\"", "\"enabled\":false", "spec lookup"}) == 1);
        L.run(A, 4);
        L.run(side, 3);
        CHECK(!exists(lb + ".0") && !exists(lb + ".1") && count_ev(L.cap, "prefix_spill") == 1);
    }

    // ---- prefix checkpoints: a side task behind the same head rolls back to the head (path k);
    //      the dropped part of the main cache is spilled and comes back ----
    {
        SpillRig K(dir + "/ck.bin", true, 3);
        app::Engine RK;
        init_engine(RK, 256, 3);
        Session SRK(RK);
        const std::vector<int32_t> head = cat({1}, ids_range(88, 39));   // 40 tokens
        const std::vector<int32_t> Mn = cat(head, ids_range(89, 50)), T = cat(head, ids_range(90, 6));
        const std::vector<int64_t> h = {40};
        const JobResult k1 = K.run(Mn, 6, false, h), rk1 = run_plain(SRK, Mn, 6, h);
        CHECK(k1.path == 'c' && k1.gen == rk1.gen);
        const JobResult k2 = K.run(T, 3, false, h), rk2 = run_plain(SRK, T, 3, h);
        CHECK(k2.path == 'k' && k2.usage.cached == 40 && rk2.path == 'k' && k2.gen == rk2.gen);
        CHECK(count_ev(K.cap, "prefix_spill", {"\"action\":\"save\"", "\"trigger\":\"checkpoint\"", "\"keep\":40", "\"tokens\":95"}) == 1);
        const std::vector<int32_t> M2 = cat(cat(Mn, k1.gen), ids_range(91, 6));
        const JobResult k3 = K.run(M2, 5, false, h), rk3 = run_plain(SRK, M2, 5, h);
        CHECK(k3.path == 'a' && k3.usage.cached == 95 && k3.gen == rk3.gen);
        CHECK(count_ev(K.cap, "prefix_spill", {"\"action\":\"restore\"", "\"reuse\":95", "\"prev_reuse\":40"}) == 1);
        // a path-k rollback that drops < min_tokens writes nothing: M3 (path a) leaves a tail
        // checkpoint near its end; a prompt diverging a few tokens later rolls back to it
        clear_ev(K.cap);
        const std::vector<int32_t> M3 = cat(cat(M2, k3.gen), ids_range(92, 30));
        const JobResult k4 = K.run(M3, 5, false, h);
        CHECK(k4.path == 'a');
        const int64_t held = int64_t(K.E.cached.size());
        const std::vector<int32_t> M3e = cat(std::vector<int32_t>(M3.begin(), M3.begin() + 125), ids_range(99, 3));
        const JobResult k5 = K.run(M3e, 2, false, h);
        CHECK(k5.ok && k5.path == 'k' && held - k5.usage.cached < 32);
        CHECK(count_ev(K.cap, "prefix_spill", {"\"action\":\"save\""}) == 0 && count_ev(K.cap, "prefix_spill", {"\"action\":\"restore\""}) == 0);
    }

    // ---- two slots: a restore lands in the routed (LRU) slot; the swap reuses the consumed entry ----
    {
        SpillRig T2(dir + "/two.bin", true, 0, 2);
        app::Engine R2;
        R2.n_slots = 2;
        init_engine(R2);
        Session SR2(R2);
        SR2.reset_slots(2);
        const std::vector<int32_t> P = cat({1}, ids_range(93, 50)), Q = cat({1}, ids_range(94, 45)), U = cat({1}, ids_range(95, 40));
        const JobResult p1 = T2.run(P, 4), q1 = T2.run(Q, 4), u1 = T2.run(U, 4);
        CHECK(p1.slot == 0 && q1.slot == 1 && u1.slot == 0 && u1.path == 'c');
        CHECK(T2.entry(0).valid && T2.entry(0).tokens == 54 && T2.entry(0).from_slot == 0 && !T2.entry(1).valid);
        run_plain(SR2, P, 4);
        run_plain(SR2, Q, 4);
        run_plain(SR2, U, 4);
        const std::vector<int32_t> P2 = cat(cat(P, p1.gen), ids_range(96, 4)), Q2 = cat(cat(Q, q1.gen), ids_range(97, 4));
        const JobResult p2 = T2.run(P2, 4), rp2 = run_plain(SR2, P2, 4);
        CHECK(p2.slot == 1 && p2.path == 'a' && p2.usage.cached == 54 && p2.gen == rp2.gen);
        CHECK(count_ev(T2.cap, "prefix_spill", {"\"action\":\"save\"", "\"trigger\":\"restore\"", "\"slot\":1", "\"entry\":1",
                                                 "\"reason\":\"empty\"", "\"tokens\":49"}) == 1);
        const JobResult q2 = T2.run(Q2, 4), rq2 = run_plain(SR2, Q2, 4);
        CHECK(q2.slot == 0 && q2.path == 'a' && q2.usage.cached == 49 && q2.gen == rq2.gen);
        // U (slot 0) took over the entry Q was restored from: the reader held the old file open
        CHECK(count_ev(T2.cap, "prefix_spill", {"\"action\":\"save\"", "\"trigger\":\"restore\"", "\"slot\":0", "\"entry\":1",
                                                 "\"reason\":\"consumed\"", "\"tokens\":44"}) == 1);
        CHECK(count_ev(T2.cap, "prefix_spill", {"\"action\":\"restore\"", "\"slot\":0", "\"entry\":1", "\"kept\":false"}) == 1);
        CHECK(T2.entry(1).tokens == 44 && T2.entry(0).tokens == 54);
        const JobResult u2 = T2.run(cat(cat(U, u1.gen), ids_range(98, 3)), 4);
        CHECK(u2.path == 'a' && u2.usage.cached == 44);
    }
}

// The Core on the synthetic model: bank lifetime (reset-cache, unload, exit), the prefix_persist
// alignment (kept across unload / exit, re-validated at load), feature off; config keys and flags.
static void test_prefix_spill_core() {
    const std::string dl = g_dir + "/spill_core_dev/.realrun.lockdir";
    const std::string dir = g_dir + "/spill_core";
    mkdir(dir.c_str(), 0700);
    rm_dir_files(dir);
    const std::string base = dir + "/spill.bin", pbase = dir + "/state.bin", S0 = base + ".0";
    auto spill_on = [&](ServeConfig& c) {
        c.eng.prefix_spill = true;
        c.eng.prefix_spill_file = base;
        c.eng.prefix_spill_min_tokens = 32;
    };
    auto both_on = [&](ServeConfig& c) {
        spill_on(c);
        c.eng.prefix_persist = true;
        c.eng.prefix_persist_file = pbase;
    };
    const std::vector<int32_t> A = cat({1}, ids_range(101, 60)), side = cat({1}, ids_range(102, 10));
    auto submit = [](CoreRig& R, const std::vector<int32_t>& prompt, int n) -> JobResult {
        auto j = mkjob(prompt, n);
        int ahead = 0;
        bool autoload = false;
        if (R.core->submit(j, &ahead, &autoload) != Core::kAdmitted) return JobResult{};
        if (!wait_for([&] { return j->done(); }, 60)) return JobResult{};
        return j->result();
    };
    // the reference: the main conversation on a plain engine (cold A, then A2 on path a)
    app::Engine RE;
    RE.log.set_stderr_mirror(false);
    RE.o.dense_skip = serve_defaults().eng.dense_skip;   // the Core runs the serve defaults
    init_engine(RE);
    Session RS(RE);
    const JobResult ra = run_plain(RS, A, 4);
    const std::vector<int32_t> A2 = cat(cat(A, ra.gen), ids_range(103, 5));
    const JobResult ra2 = run_plain(RS, A2, 4);
    CHECK(ra.ok && ra2.ok && ra2.path == 'a');
    // 1. spill on, persist off: the bank files go with reset-cache, unload and exit
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, true, 1, spill_on);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(!R.cap.find("prefix_spill", {"\"action\":\"load\"", "\"enabled\":true", "\"min_tokens\":32"}).empty());
        CHECK(submit(R, A, 4).gen == ra.gen && submit(R, side, 2).ok && exists(S0));
        const JobResult b = submit(R, A2, 4);
        CHECK(b.ok && b.path == 'a' && b.usage.cached == 64 && b.gen == ra2.gen);
        std::string msg;
        CHECK(R.core->reset_cache(&msg) && !exists(S0));
        CHECK(!R.cap.find("prefix_spill", {"\"action\":\"remove\"", "\"trigger\":\"admin\"", "\"files\":1"}).empty());
        CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok && exists(S0));
        CHECK(R.core->request_unload(false, &msg) == 202 && R.wait_state(State::Unloaded));
        CHECK(!exists(S0) && !R.cap.find("prefix_spill", {"\"action\":\"remove\"", "\"trigger\":\"manual\"", "\"files\":1"}).empty());
        CHECK(R.core->reset_cache(&msg) && has(msg, "0 files"));   // unloaded, spill on: 200, nothing left
        CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok && exists(S0));   // autoload
        R.core->stop();
        CHECK(!exists(S0) && !R.cap.find("prefix_spill", {"\"action\":\"remove\"", "\"trigger\":\"exit\""}).empty());
        CHECK(ls(dir).empty());
    }
    // 2. with prefix_persist the bank stays across unload / exit and the next load re-validates it
    {
        rm_lockdir(dl);
        CoreRig R(0.005, true, dl, true, 1, both_on);   // idle unload after 0.3 s
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(submit(R, A, 4).gen == ra.gen && submit(R, side, 2).ok && exists(S0));
        CHECK(R.wait_state(State::Unloaded, 10));
        CHECK(exists(S0) && exists(pbase + ".slot0"));
        CHECK(!R.cap.find("prefix_spill", {"\"action\":\"keep\"", "\"trigger\":\"idle\"", "\"entries\":1"}).empty());
        const JobResult b = submit(R, A2, 4);   // autoload: persist restores the side cache, the bank comes back
        CHECK(b.ok && b.path == 'a' && b.usage.cached == 64 && b.gen == ra2.gen);
        CHECK(!R.cap.find("prefix_spill", {"\"action\":\"load\"", "\"entries\":1", "\"persist\":true"}).empty());
        CHECK(!R.cap.find("prefix_spill", {"\"action\":\"restore\"", "\"reuse\":64"}).empty());
        CHECK(R.wait_state(State::Unloaded, 10));
        std::string msg;
        CHECK(exists(S0) && R.core->reset_cache(&msg) && has(msg, "files") && !exists(S0) && !exists(pbase + ".slot0"));
        CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok && exists(S0));
        R.core->stop();
        CHECK(exists(S0) && !R.cap.find("prefix_spill", {"\"action\":\"keep\"", "\"trigger\":\"exit\""}).empty());
        rm_dir_files(dir);
    }
    // 2b. a pending config that would not read the bank back (persist off, spill off, another
    // file) makes the unload remove it instead of orphaning it on disk
    for (const std::string& doc : {std::string(R"({"model":{"advanced":{"prefix_persist":false}}})"),
                                   std::string(R"({"model":{"advanced":{"prefix_spill":false}}})"),
                                   R"({"model":{"advanced":{"prefix_spill_file":")" + dir + R"(/elsewhere.bin"}}})"}) {
        rm_lockdir(dl);
        CoreRig R(0, true, dl, true, 1, both_on);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok && exists(S0));
        CHECK(R.core->put_config(P4J(doc)).errors.empty());
        std::string msg;
        CHECK(R.core->request_unload(false, &msg) == 202 && R.wait_state(State::Unloaded));
        CHECK(!exists(S0) && !R.cap.find("prefix_spill", {"\"action\":\"remove\"", "\"trigger\":\"manual\"", "\"files\":1"}).empty());
        R.core->stop();
        rm_dir_files(dir);
    }
    // 3. a corrupt kept file is rejected (and removed) at the next load
    {
        rm_lockdir(dl);
        {
            CoreRig R(0, true, dl, true, 1, both_on);
            R.core->start(true);
            CHECK(R.wait_state(State::Ready));
            CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok);
            R.core->stop();
        }
        std::string b = slurp(S0);
        CHECK(b.size() > 200);
        b[100] ^= 1;
        spit(S0, b);
        rm_lockdir(dl);
        CoreRig R(0, true, dl, true, 1, both_on);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(!exists(S0) && !R.cap.find("prefix_spill", {"\"action\":\"reject\"", "\"stage\":\"load\""}).empty());
        const JobResult c = submit(R, A2, 4);
        CHECK(c.ok && c.path == 'c' && c.gen == ra2.gen);
        R.core->stop();
        rm_dir_files(dir);
    }
    // 4. off: no bank, no events, no files (the old behaviour)
    {
        rm_lockdir(dl);
        CoreRig R(0, true, dl);
        R.core->start(true);
        CHECK(R.wait_state(State::Ready));
        CHECK(submit(R, A, 4).ok && submit(R, side, 2).ok);
        const JobResult c = submit(R, A2, 4);
        CHECK(c.ok && c.path == 'c' && c.gen == ra2.gen);
        R.core->stop();
        CHECK(R.cap.count("prefix_spill") == 0 && ls(dir).empty());
    }
    rm_lockdir(dl);
    // config keys: off by default, round trip, ~ expansion, type / range errors, reload tier
    {
        ServeConfig c = serve_defaults();
        CHECK(c.eng.prefix_spill && c.eng.prefix_spill_file.empty() && c.eng.prefix_spill_min_tokens == 1024);
        CHECK(apply_config_doc(P4J(kGuiDefaultDoc), &c).errors.empty() && c.eng.prefix_spill);
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_spill":false,"prefix_spill_file":"~/sp/x.bin",
                                       "prefix_spill_min_tokens":2048}}})"), &c).errors.empty());
        const char* home = std::getenv("HOME");
        CHECK(!c.eng.prefix_spill && c.eng.prefix_spill_file == std::string(home ? home : "") + "/sp/x.bin" &&
              c.eng.prefix_spill_min_tokens == 2048);
        const Value j = config_json(c);
        const Value* adv = j.find("model")->find("advanced");
        CHECK(!adv->find("prefix_spill")->as_bool() && adv->find("prefix_spill_min_tokens")->as_int() == 2048 &&
              adv->find("prefix_spill_file")->as_string() == c.eng.prefix_spill_file);
        ServeConfig c2 = serve_defaults();
        CHECK(apply_config_doc(j, &c2).errors.empty() && !c2.eng.prefix_spill && c2.eng.prefix_spill_min_tokens == 2048);
        CHECK(apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_spill_file":""}}})"), &c).errors.empty() && c.eng.prefix_spill_file.empty());
        const ConfigReport r = apply_config_doc(P4J(R"({"model":{"advanced":{"prefix_spill":1,"prefix_spill_file":3}}})"), &c);
        CHECK(has_err(r, "model.advanced.prefix_spill") && has_err(r, "model.advanced.prefix_spill_file"));
        for (const char* bad : {"0", "-1", "1048577", "\"64\"", "1.5", "true"}) {
            ServeConfig x = serve_defaults();
            const ConfigReport e = apply_config_doc(P4J(std::string(R"({"model":{"advanced":{"prefix_spill_min_tokens":)") + bad + "}}}"), &x);
            CHECK(has_err(e, "model.advanced.prefix_spill_min_tokens") && x.eng.prefix_spill_min_tokens == 1024);
        }
        ServeConfig cur = serve_defaults(), next;
        cur.eng.prefix_spill = false;
        const ConfigReport t = put_config(P4J(R"({"model":{"advanced":{"prefix_spill":true,"prefix_spill_file":"/x",
                                              "prefix_spill_min_tokens":64}}})"), &cur, &next);
        CHECK(contains(t.needs_reload, "model.advanced.prefix_spill") && contains(t.needs_reload, "model.advanced.prefix_spill_file") &&
              contains(t.needs_reload, "model.advanced.prefix_spill_min_tokens") && !cur.eng.prefix_spill && next.eng.prefix_spill);
    }
    // the flags (serve only)
    {
        ServeConfig c = serve_defaults();
        parse_args({"--weights-dir", "/w", "--prefix-spill", "on", "--prefix-spill-file", "/s/b.bin", "--prefix-spill-min-tokens", "4096"}, &c);
        CHECK(c.eng.prefix_spill && c.eng.prefix_spill_file == "/s/b.bin" && c.eng.prefix_spill_min_tokens == 4096);
        auto usage = [](std::vector<std::string> a) {
            a.insert(a.begin(), {"--weights-dir", "/w"});
            ServeConfig x = serve_defaults();
            try {
                parse_args(std::move(a), &x);
            } catch (const app::UsageError&) {
                return true;
            }
            return false;
        };
        CHECK(usage({"--prefix-spill", "maybe"}) && usage({"--prefix-spill-min-tokens", "0"}) &&
              usage({"--prefix-spill-min-tokens", "1048577"}) && !usage({"--prefix-spill", "off"}) &&
              !usage({"--prefix-spill-min-tokens", "1"}));
        for (const char* cmd : {"chat", "bench"}) {
            for (int which = 0; which < 3; ++which) {
                app::Opts o;
                o.cmd = cmd;
                o.weights_dir = "/w";
                if (which == 0) o.prefix_spill = true;
                if (which == 1) o.prefix_spill_file = "/s";
                if (which == 2) o.prefix_spill_min_tokens = 64;
                bool threw = false;
                try {
                    app::validate_opts(o);
                } catch (const app::UsageError& e) {
                    threw = std::string(e.what()).find("prefix-spill") != std::string::npos;
                }
                CHECK(threw);
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_serve <scratch dir> [test name ...]\n");
        return 2;
    }
    g_dir = argv[1];
    for (size_t i = 1; i <= g_dir.size(); ++i)   // mkdir -p
        if (i == g_dir.size() || g_dir[i] == '/') mkdir(g_dir.substr(0, i).c_str(), 0755);
    mkdir(model_dir().c_str(), 0755);
    synth::MiniDims d;
    synth::write_synth_model(model_dir(), d, 1234);
    synth::write_synth_tekken(model_dir() + "/tekken.json");
    struct T {
        const char* name;
        void (*fn)();
    } tests[] = {
        {"json", test_json},       {"sse", test_sse},     {"textstream", test_textstream},
        {"splice", test_splice},   {"openai", test_openai}, {"config", test_config},
        {"http", test_http},       {"reuse_b_bitwise", test_reuse_b_bitwise},
        {"session", test_session}, {"prefill_cancel", test_prefill_cancel},
        {"prefill_cancel_auto_metrics", test_prefill_cancel_auto_metrics}, {"core_cancel", test_core_cancel},
        {"generator_overrides", test_generator_overrides},
        // perf-prefix-auto: --spec auto prefix reuse
        {"session_auto", test_session_auto}, {"prefill_cancel_auto", test_prefill_cancel_auto},
        {"generator_auto_modes", test_generator_auto_modes}, {"slots_auto", test_slots_auto},
        // P2: tools + Anthropic
        {"pyjson", test_pyjson},   {"tool_goldens", test_tool_goldens}, {"anthropic", test_anthropic},
        {"anthropic_response", test_anthropic_response}, {"tool_stream", test_tool_stream},
        {"messages_sse", test_messages_sse}, {"openai_tools", test_openai_tools}, {"splice_tools", test_splice_tools},
        {"session_tools", test_session_tools},
        // P4: auto-idle, locks, config advanced, slots, fuzz
        {"config_p4", test_config_p4}, {"locks", test_locks}, {"core_idle", test_core_idle},
        {"slots", test_slots},     {"fuzz", test_fuzz},
        // P5: app.updates.* config keys
        {"config_p5", test_config_p5},
        // perf-arena-automax
        {"arena_automax", test_arena_automax},
        // perf-prefix-persist (item 7c): prefix state across unload / reload
        {"prefix_format", test_prefix_format}, {"prefix_model", test_prefix_model},
        {"prefix_session", test_prefix_session}, {"prefix_core", test_prefix_core},
        // perf-prefix-ckpt: GDP prefix checkpoints (path k)
        {"prefix_ckpt_session", test_prefix_ckpt_session}, {"prefix_ckpt_long", test_prefix_ckpt_long},
        {"prefix_ckpt_config", test_prefix_ckpt_config},
        // perf2-prefetch-budget: prefetch selection keys / flags
        {"prefetch_config", test_prefetch_config},
        // perf2-pressure-guard: engine-side idle.on_memory_pressure
        {"pressure_unit", test_pressure_unit}, {"core_pressure", test_core_pressure},
        // perf2-ckpt-auto: prefix checkpoints under --spec auto
        {"prefix_ckpt_auto_session", test_prefix_ckpt_auto_session}, {"prefix_ckpt_auto_cancel", test_prefix_ckpt_auto_cancel},
        {"prefix_ckpt_auto_config", test_prefix_ckpt_auto_config},
        // perf2-reload-drain: graceful admin unload / reload
        {"core_drain", test_core_drain},
        // perf2-prefix-spill: prefix cache spilled to disk across in-serve slot replacement
        {"prefix_spill_session", test_prefix_spill_session}, {"prefix_spill_core", test_prefix_spill_core},
    };
    int failed_tests = 0;
    int ran = 0;
    for (const T& t : tests) {
        bool selected = argc == 2;
        for (int a = 2; a < argc; ++a) selected = selected || std::strcmp(argv[a], t.name) == 0;
        if (!selected) continue;
        ++ran;
        const int before = g_failed;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            t.fn();
        } catch (const std::exception& e) {
            ++g_failed;
            std::fprintf(stderr, "    EXCEPTION: %s\n", e.what());
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%-18s %s (%.0f ms)\n", t.name, g_failed == before ? "ok" : "FAILED", ms);
        if (g_failed != before) ++failed_tests;
    }
    std::printf("test_serve: %d tests, %d checks, %d failed\n", ran, g_checks, g_failed);
    return failed_tests ? 1 : 0;
}
