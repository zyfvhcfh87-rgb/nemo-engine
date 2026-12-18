// Unit tests for the pure helpers of `nemo eval` (src/app/eval.hpp): window planning,
// the stable NLL / top-1 math, threaded row scoring, MCQ JSONL parsing, prompt rendering
// and the tie rule. No model, no weights, no files. Built by tests/eval.mk (opt + ASan/UBSan),
// run by tests/run_eval.sh.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "app/eval.hpp"

using namespace nemo::eval;

static int g_checks = 0, g_failed = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_failed;                                                 \
            std::printf("    CHECK FAILED (%s:%d): ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                                   \
            std::printf("\n");                                          \
        }                                                               \
    } while (0)

template <class F>
static bool throws(F f, const char* needle = nullptr) {
    try {
        f();
    } catch (const std::exception& e) {
        return !needle || std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

static bool same(const Window& w, int64_t b, int64_t e, int64_t s) { return w.begin == b && w.end == e && w.score_from == s; }

static void test_windows_disjoint() {
    const auto w = plan_windows(10, 4, 4, 0);
    CHECK(w.size() == 3, "10 tokens / ctx 4: 3 windows (got %zu)", w.size());
    CHECK(w.size() == 3 && same(w[0], 0, 4, 0) && same(w[1], 4, 8, 4) && same(w[2], 8, 10, 8), "disjoint windows");
    CHECK(w.size() == 3 && w[2].input() == 2 && w[2].scored() == 2, "short last window: input 2, scored 2");
    const auto one = plan_windows(3, 8, 8, 0);
    CHECK(one.size() == 1 && same(one[0], 0, 3, 0), "corpus shorter than ctx: one window");
    const auto ex = plan_windows(8, 4, 4, 0);
    CHECK(ex.size() == 2 && same(ex[1], 4, 8, 4), "exact multiple: no empty trailing window");
}

static void test_windows_sliding() {
    const auto w = plan_windows(10, 4, 2, 0);
    CHECK(w.size() == 4, "10 tokens / ctx 4 / stride 2: 4 windows (got %zu)", w.size());
    CHECK(w.size() == 4 && same(w[0], 0, 4, 0) && same(w[1], 2, 6, 4) && same(w[2], 4, 8, 6) && same(w[3], 6, 10, 8),
          "sliding windows: each scores only the targets past the previous end");
    const auto s1 = plan_windows(5, 3, 1, 0);
    CHECK(s1.size() == 3 && same(s1[0], 0, 3, 0) && same(s1[1], 1, 4, 3) && same(s1[2], 2, 5, 4), "stride 1");
}

static void test_windows_max_and_errors() {
    const auto w = plan_windows(100, 10, 10, 2);
    CHECK(w.size() == 2 && same(w[1], 10, 20, 10), "--max-windows 2 keeps the first 2");
    CHECK(throws([] { plan_windows(0, 4, 4, 0); }), "0 tokens throws");
    CHECK(throws([] { plan_windows(10, 0, 1, 0); }), "ctx 0 throws");
    CHECK(throws([] { plan_windows(10, 4, 0, 0); }), "stride 0 throws");
    CHECK(throws([] { plan_windows(10, 4, 5, 0); }), "stride > ctx throws (would leave gaps)");
    CHECK(throws([] { plan_windows(10, 4, 4, -1); }), "negative max_windows throws");
}

static void test_windows_property() {
    std::mt19937 r(7);
    for (int it = 0; it < 2000; ++it) {
        const int64_t n = 1 + int64_t(r() % 300), c = 1 + int64_t(r() % 40), s = 1 + int64_t(r() % uint64_t(c));
        const auto w = plan_windows(n, c, s, 0);
        int64_t next = 0;
        bool ok = !w.empty();
        for (size_t i = 0; i < w.size() && ok; ++i) {
            ok = w[i].score_from == next && w[i].begin <= w[i].score_from && w[i].score_from < w[i].end &&
                 w[i].input() <= c && w[i].begin == int64_t(i) * s;
            next = w[i].end;
        }
        ok = ok && next == n;
        CHECK(ok, "n %lld ctx %lld stride %lld: scored ranges tile [0, n) exactly once", (long long)n, (long long)c, (long long)s);
        if (!ok) return;
    }
}

static double naive_nll(const std::vector<float>& x, int t) {
    long double s = 0;
    for (float v : x) s += std::exp((long double)v);
    return double(std::log(s) - (long double)x[size_t(t)]);
}

static void test_nll_math() {
    std::vector<float> u(8, 0.5f);
    int am = -1;
    CHECK(std::fabs(token_nll(u.data(), 8, 3, &am) - std::log(8.0)) < 1e-12, "uniform: ln V");
    CHECK(am == 0, "argmax: first maximal index on ties (got %d)", am);
    std::mt19937 r(11);
    std::normal_distribution<float> nd(0.f, 3.f);
    double worst = 0;
    for (int it = 0; it < 200; ++it) {
        std::vector<float> x(257);
        for (float& v : x) v = nd(r);
        const int t = int(r() % 257);
        worst = std::max(worst, std::fabs(token_nll(x.data(), 257, t) - naive_nll(x, t)));
    }
    CHECK(worst < 1e-9, "random logits: matches the long-double reference (max |d| %.3g)", worst);
    // stability: huge / tiny logits where a naive f32 exp overflows / underflows
    std::vector<float> big = {10000.f, 10000.f, -10000.f};
    CHECK(std::fabs(token_nll(big.data(), 3, 0) - std::log(2.0)) < 1e-9, "logits 1e4: ln 2");
    CHECK(std::fabs(token_nll(big.data(), 3, 2) - (20000.0 + std::log(2.0))) < 1e-6, "logit -1e4 target: 2e4 + ln 2");
    std::vector<float> sh = {1.f, 2.f, 3.f}, sh2 = {1001.f, 1002.f, 1003.f};
    CHECK(std::fabs(token_nll(sh.data(), 3, 1) - token_nll(sh2.data(), 3, 1)) < 1e-9, "shift invariant");
    int a2 = -1;
    token_nll(sh.data(), 3, 0, &a2);
    CHECK(a2 == 2, "argmax of [1,2,3] = 2");
    std::vector<float> bad = {0.f, std::numeric_limits<float>::quiet_NaN(), 1.f};
    CHECK(!std::isfinite(token_nll(bad.data(), 3, 0)), "NaN logit -> non-finite NLL");
    std::vector<float> inf = {0.f, std::numeric_limits<float>::infinity(), 1.f};
    CHECK(!std::isfinite(token_nll(inf.data(), 3, 0)), "+inf logit -> non-finite NLL");
    std::vector<float> ninf = {0.f, -std::numeric_limits<float>::infinity(), 1.f};
    CHECK(!std::isfinite(token_nll(ninf.data(), 3, 1)), "-inf target logit -> non-finite NLL");
}

static void test_score_rows() {
    const int n = 37, V = 1000;
    std::mt19937 r(5);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> lg(size_t(n) * V);
    for (float& v : lg) v = nd(r);
    std::vector<int32_t> tg(n);
    for (int i = 0; i < n; ++i) tg[size_t(i)] = i % 5 == 0 ? -1 : int32_t(r() % V);
    // make row 3's target its argmax
    tg[3] = 0;
    lg[size_t(3) * V] = 100.f;
    std::vector<double> a(n), b(n);
    std::vector<uint8_t> ta(n), tb(n);
    score_rows(lg.data(), n, V, tg.data(), a.data(), ta.data(), 1);
    score_rows(lg.data(), n, V, tg.data(), b.data(), tb.data(), 6);
    bool eq = true, skip = true, ref = true;
    for (int i = 0; i < n; ++i) {
        eq = eq && a[size_t(i)] == b[size_t(i)] && ta[size_t(i)] == tb[size_t(i)];
        if (tg[size_t(i)] < 0) skip = skip && a[size_t(i)] == 0.0 && ta[size_t(i)] == 0;
        else ref = ref && a[size_t(i)] == token_nll(lg.data() + size_t(i) * V, V, tg[size_t(i)]);
    }
    CHECK(eq, "1 thread == 6 threads, bitwise");
    CHECK(skip, "target -1 rows skipped (nll 0, top1 0)");
    CHECK(ref, "row nll == token_nll");
    CHECK(ta[3] == 1 && ta[1] == 0, "top1 flags (row 3 hit)");
}

static void test_median() {
    CHECK(median({}) == 0.0, "median of nothing = 0");
    CHECK(median({3.0}) == 3.0, "median of one");
    CHECK(median({5.0, 1.0, 3.0}) == 3.0, "median odd");
    CHECK(median({4.0, 1.0, 3.0, 2.0}) == 2.5, "median even = mean of the middle two");
}

static void test_mcq_parse() {
    const std::string ok =
        "{\"question\": \"2+2?\", \"choices\": [\"3\", \"4\", \"5\"], \"answer\": 1}\n"
        "\n"
        "   \n"
        "{\"question\": \"Caf\\u00e9?\", \"choices\": [\"x\", \"y\"], \"answer\": \"b\", \"id\": 7, \"subject\": \"misc\"}\r\n"
        "{\"choices\": [\"p\", \"q\", \"r\", \"s\"], \"answer\": \"D\", \"question\": \"last\"}";
    std::vector<McqItem> it;
    CHECK(!throws([&] { it = parse_mcq_jsonl(ok, "t.jsonl"); }), "valid file parses");
    CHECK(it.size() == 3, "3 items (blank lines skipped; got %zu)", it.size());
    if (it.size() == 3) {
        CHECK(it[0].question == "2+2?" && it[0].choices.size() == 3 && it[0].answer == 1 && it[0].line == 1, "item 1");
        CHECK(it[1].question == "Caf\xc3\xa9?" && it[1].answer == 1 && it[1].line == 4, "item 2: \\u escape, letter b, CRLF, line 4");
        CHECK(it[2].answer == 3 && it[2].line == 5, "item 3: letter D, key order free");
    }
    struct Bad { const char* line; const char* needle; };
    const Bad bad[] = {
        {"not json", "invalid JSON"},
        {"[1,2]", "object"},
        {"{\"choices\": [\"a\", \"b\"], \"answer\": 0}", "question"},
        {"{\"question\": \"q\", \"choices\": [\"a\"], \"answer\": 0}", "choices"},
        {"{\"question\": \"q\", \"choices\": \"ab\", \"answer\": 0}", "choices"},
        {"{\"question\": \"q\", \"choices\": [\"a\", 2], \"answer\": 0}", "choices"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"]}", "answer"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"], \"answer\": 2}", "answer"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"], \"answer\": -1}", "answer"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"], \"answer\": 0.5}", "answer"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"], \"answer\": \"C\"}", "answer"},
        {"{\"question\": \"q\", \"choices\": [\"a\", \"b\"], \"answer\": \"AB\"}", "answer"},
        {"{\"question\": 5, \"choices\": [\"a\", \"b\"], \"answer\": 0}", "question"},
    };
    for (const Bad& b : bad) {
        const std::string text = std::string("{\"question\": \"fine\", \"choices\": [\"a\", \"b\"], \"answer\": 0}\n") + b.line + "\n";
        CHECK(throws([&] { parse_mcq_jsonl(text, "t.jsonl"); }, b.needle), "rejects %s (message has '%s')", b.line, b.needle);
        CHECK(throws([&] { parse_mcq_jsonl(text, "t.jsonl"); }, "t.jsonl:2"), "error names line 2: %s", b.line);
    }
    std::string many = "{\"question\": \"q\", \"choices\": [";
    for (int i = 0; i < 27; ++i) many += std::string(i ? "," : "") + "\"c\"";
    many += "], \"answer\": 0}";
    CHECK(throws([&] { parse_mcq_jsonl(many, "t.jsonl"); }, "choices"), "27 choices rejected (letters A..Z)");
}

static void test_mcq_render() {
    McqItem a;
    a.question = "Capital of France?";
    a.choices = {"Paris", "Rome"};
    a.answer = 0;
    McqItem s;
    s.question = "1+1?";
    s.choices = {"3", "2"};
    s.answer = 1;
    McqPrompt p = render_mcq(a, {}, McqFormat::Cloze);
    CHECK(p.context == "Question: Capital of France?\nAnswer:", "cloze context: [%s]", p.context.c_str());
    CHECK(p.continuations == std::vector<std::string>({" Paris", " Rome"}), "cloze continuations");
    p = render_mcq(a, {s}, McqFormat::Cloze);
    CHECK(p.context == "Question: 1+1?\nAnswer: 2\n\nQuestion: Capital of France?\nAnswer:", "cloze 1-shot: [%s]", p.context.c_str());
    p = render_mcq(a, {}, McqFormat::Letters);
    CHECK(p.context == "Question: Capital of France?\nA. Paris\nB. Rome\nAnswer:", "letters context: [%s]", p.context.c_str());
    CHECK(p.continuations == std::vector<std::string>({" A", " B"}), "letters continuations");
    p = render_mcq(a, {s, s}, McqFormat::Letters);
    CHECK(p.context == "Question: 1+1?\nA. 3\nB. 2\nAnswer: B\n\nQuestion: 1+1?\nA. 3\nB. 2\nAnswer: B\n\n"
                       "Question: Capital of France?\nA. Paris\nB. Rome\nAnswer:",
          "letters 2-shot: [%s]", p.context.c_str());
    McqFormat f;
    CHECK(mcq_format_of("cloze", &f) && f == McqFormat::Cloze && mcq_format_of("letters", &f) && f == McqFormat::Letters &&
              !mcq_format_of("mmlu", &f),
          "mcq_format_of");
    CHECK(std::string(mcq_format_name(McqFormat::Letters)) == "letters", "mcq_format_name");
}

static void test_pick() {
    McqPick p = pick_choice({3.0, 1.0, 2.0});
    CHECK(p.pred == 1 && !p.tie, "argmin, no tie");
    p = pick_choice({2.0, 1.0, 1.0});
    CHECK(p.pred == 1 && p.tie, "exact tie -> lowest index, tie flagged");
    p = pick_choice({1.0, 1.0 + 1e-12});
    CHECK(p.pred == 0 && !p.tie, "near tie is not a tie");
    p = pick_choice({0.5, 0.5, 0.5, 0.5});
    CHECK(p.pred == 0 && p.tie, "all equal -> 0, tie");
}

int main() {
    struct T { const char* name; void (*fn)(); };
    const T tests[] = {
        {"plan_windows: disjoint (default stride)", test_windows_disjoint},
        {"plan_windows: sliding (stride < ctx-len)", test_windows_sliding},
        {"plan_windows: --max-windows + invalid args", test_windows_max_and_errors},
        {"plan_windows: every token scored once (random)", test_windows_property},
        {"token_nll: stable log-softmax, argmax, non-finite", test_nll_math},
        {"score_rows: threads bitwise, skipped rows", test_score_rows},
        {"median", test_median},
        {"parse_mcq_jsonl: valid / malformed lines", test_mcq_parse},
        {"render_mcq: cloze / letters / n-shot", test_mcq_render},
        {"pick_choice: argmin + exact-tie rule", test_pick},
    };
    int passed = 0;
    for (const T& t : tests) {
        const int before = g_failed;
        t.fn();
        const bool ok = g_failed == before;
        passed += ok;
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", t.name);
    }
    const int n = int(sizeof tests / sizeof tests[0]);
    std::printf("%d/%d tests passed, %d checks, %d failed\n", passed, n, g_checks, g_failed);
    return g_failed ? 1 : 0;
}
