// `nemo serve` unit tests (docs/design-gui-app.md P1). SYNTHETIC data only: the engine tests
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
//
// usage: test_serve <scratch dir>     (tests/run_serve.sh passes build/serve)
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "app/engine_host.hpp"
#include "core/chat_template.hpp"
#include "core/model.hpp"
#include "core/mtp.hpp"
#include "core/weights.hpp"
#include "orch_synth.hpp"
#include "server/api_openai.hpp"
#include "server/config.hpp"
#include "server/http.hpp"
#include "server/json.hpp"
#include "server/session.hpp"
#include "server/sse.hpp"
#include "server/textstream.hpp"
#include "tokenizer/nemo_tokenizer.hpp"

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
static std::vector<int32_t> plain(const chat::ChatTemplate& t, const std::vector<chat::Message>& m, const std::string& effort = "high") {
    chat::Request r;
    r.messages = m;
    r.reasoning_effort = effort;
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
        {R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}]})", 400, "tools_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"}],"functions":[{"name":"f"}]})", 400, "tools_not_supported"},
        {R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", 400, "tools_not_supported"},
        {R"({"messages":[{"role":"tool","tool_call_id":"c","content":"r"}]})", 400, "tools_not_supported"},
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
    CHECK(c.gen.effort == "high" && c.history == "splice" && c.accept_any_model && c.arena_auto);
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
    r = put_config(P(R"({"gen":{"temperature":5,"top_p":"x"},"model":{"slots":2},"network":{"queue_depth":-1}})"), &cur, &next);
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
    CHECK(auto_arena_mb(g_dir + "/nope", 131072) >= 8192 && auto_arena_mb(g_dir + "/nope", 131072) <= 24576);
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

static void init_engine(app::Engine& E, int64_t ctx = 256) {
    E.o.cmd = "serve";
    E.o.weights_dir = model_dir();
    E.o.backend = "cpu";
    E.o.ctx = ctx;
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
    E.on_forward_end = [&](int, int64_t pos) {
        if (cur && pos >= 32 && cur->phase.load() == Job::kPrefill) {
            ++hits;
            cur->request_cancel(Job::kClient);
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
    cur.reset();
    auto again = mkjob(P, 4);
    S.run(*again);
    CHECK(again->result().ok && again->result().path == 'a' && again->result().usage.cached == int64_t(kept));
    app::Engine E2;
    init_engine(E2);
    Session S2(E2);
    auto cold = mkjob(P, 4);
    S2.run(*cold);
    CHECK(cold->result().gen == again->result().gen);   // resumed prefill == cold prefill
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

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_serve <scratch dir>\n");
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
        {"generator_overrides", test_generator_overrides},
    };
    int failed_tests = 0;
    for (const T& t : tests) {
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
    std::printf("test_serve: %d tests, %d checks, %d failed\n", int(sizeof tests / sizeof tests[0]), g_checks, g_failed);
    return failed_tests ? 1 : 0;
}
