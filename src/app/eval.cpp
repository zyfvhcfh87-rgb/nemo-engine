// nemo eval: teacher-forced perplexity + multiple-choice scoring. Protocol: eval.hpp.
#include "app/eval.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>

#include "server/json.hpp"

namespace nemo {
namespace eval {

std::vector<Window> plan_windows(int64_t n, int64_t ctx, int64_t stride, int64_t max_windows) {
    if (n < 1) throw std::invalid_argument("plan_windows: no tokens");
    if (ctx < 1) throw std::invalid_argument("plan_windows: ctx_len must be >= 1");
    if (stride < 1 || stride > ctx) throw std::invalid_argument("plan_windows: stride must be 1..ctx_len");
    if (max_windows < 0) throw std::invalid_argument("plan_windows: max_windows must be >= 0");
    std::vector<Window> out;
    int64_t prev_end = 0;
    for (int64_t a = 0;; a += stride) {
        Window w;
        w.begin = a;
        w.end = std::min(a + ctx, n);
        w.score_from = std::max(a, prev_end);
        out.push_back(w);
        prev_end = w.end;
        if (w.end >= n || (max_windows > 0 && int64_t(out.size()) == max_windows)) break;
    }
    return out;
}

double token_nll(const float* x, int V, int target, int* argmax) {
    int am = 0;
    float mx = x[0];
    bool finite = true;
    for (int i = 0; i < V; ++i) {
        const float v = x[i];
        if (!std::isfinite(v)) finite = false;
        if (v > mx) {
            mx = v;
            am = i;
        }
    }
    if (argmax) *argmax = am;
    if (!finite || target < 0 || target >= V) return std::numeric_limits<double>::quiet_NaN();
    const double m = double(mx);
    double s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(double(x[i]) - m);
    return m + std::log(s) - double(x[target]);
}

void score_rows(const float* lg, int n, int V, const int32_t* tg, double* nll, uint8_t* top1, int threads) {
    auto work = [=](int r0, int r1) {
        for (int i = r0; i < r1; ++i) {
            if (tg[i] < 0) {
                nll[i] = 0.0;
                top1[i] = 0;
                continue;
            }
            int am = -1;
            nll[i] = token_nll(lg + size_t(i) * size_t(V), V, tg[i], &am);
            top1[i] = am == tg[i] ? 1 : 0;
        }
    };
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        work(0, n);
        return;
    }
    const int per = (n + threads - 1) / threads;
    std::vector<std::thread> ts;
    for (int k = 1; k < threads && k * per < n; ++k) ts.emplace_back(work, k * per, std::min(n, (k + 1) * per));
    work(0, std::min(n, per));
    for (std::thread& t : ts) t.join();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

std::vector<McqItem> parse_mcq_jsonl(const std::string& text, const std::string& name) {
    std::vector<McqItem> out;
    size_t pos = 0;
    int line_no = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") == std::string::npos) continue;
        auto fail = [&](const std::string& what) -> std::runtime_error {
            return std::runtime_error(name + ":" + std::to_string(line_no) + ": " + what);
        };
        json::Value v;
        std::string err;
        if (!json::parse(line, &v, &err)) throw fail("invalid JSON (" + err + ")");
        if (!v.is_object()) throw fail("expected a JSON object per line");
        McqItem it;
        it.line = line_no;
        const json::Value* q = v.find("question");
        if (!q || !q->is_string()) throw fail("\"question\" must be a string");
        it.question = q->as_string();
        const json::Value* c = v.find("choices");
        if (!c || !c->is_array() || c->size() < 2 || c->size() > 26) throw fail("\"choices\" must be an array of 2..26 strings");
        for (const json::Value& ch : c->items()) {
            if (!ch.is_string()) throw fail("\"choices\" must be an array of 2..26 strings");
            it.choices.push_back(ch.as_string());
        }
        const int nc = int(it.choices.size());
        const json::Value* a = v.find("answer");
        const std::string range = "\"answer\" must be an index 0.." + std::to_string(nc - 1) + " or a letter A.." + std::string(1, char('A' + nc - 1));
        if (!a) throw fail(range + " (missing)");
        if (a->is_number()) {
            if (!a->is_integral() || a->as_int() < 0 || a->as_int() >= nc) throw fail(range);
            it.answer = int(a->as_int());
        } else if (a->is_string()) {
            const std::string& s = a->as_string();
            const char ch = s.size() == 1 ? s[0] : '\0';
            const int k = ch >= 'A' && ch <= 'Z' ? ch - 'A' : ch >= 'a' && ch <= 'z' ? ch - 'a' : -1;
            if (k < 0 || k >= nc) throw fail(range);
            it.answer = k;
        } else {
            throw fail(range);
        }
        out.push_back(std::move(it));
    }
    return out;
}

bool mcq_format_of(const std::string& s, McqFormat* out) {
    if (s == "cloze") *out = McqFormat::Cloze;
    else if (s == "letters") *out = McqFormat::Letters;
    else return false;
    return true;
}

const char* mcq_format_name(McqFormat f) { return f == McqFormat::Letters ? "letters" : "cloze"; }

static std::string mcq_block(const McqItem& it, McqFormat f) {
    std::string s = "Question: " + it.question;
    if (f == McqFormat::Letters)
        for (size_t k = 0; k < it.choices.size(); ++k) s += "\n" + std::string(1, char('A' + k)) + ". " + it.choices[k];
    return s + "\nAnswer:";
}

static std::string mcq_cont(const McqItem& it, size_t k, McqFormat f) {
    return f == McqFormat::Letters ? " " + std::string(1, char('A' + k)) : " " + it.choices[k];
}

McqPrompt render_mcq(const McqItem& item, const std::vector<McqItem>& shots, McqFormat f) {
    McqPrompt p;
    for (const McqItem& s : shots) p.context += mcq_block(s, f) + mcq_cont(s, size_t(s.answer), f) + "\n\n";
    p.context += mcq_block(item, f);
    for (size_t k = 0; k < item.choices.size(); ++k) p.continuations.push_back(mcq_cont(item, k, f));
    return p;
}

McqPick pick_choice(const std::vector<double>& score) {
    McqPick p;
    for (size_t k = 0; k < score.size(); ++k)
        if (p.pred < 0 || score[k] < score[size_t(p.pred)]) p.pred = int(k);
    if (p.pred >= 0)
        p.tie = std::count(score.begin(), score.end(), score[size_t(p.pred)]) > 1;
    return p;
}

}  // namespace eval

// =====================================================================================
// the command
// =====================================================================================
namespace app {

using diag::Json;
using diag::Level;
using namespace eval;

namespace {

std::string fnum(double v) {
    if (!std::isfinite(v)) return "null";
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}
std::string farr(const std::vector<double>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + fnum(v[i]);
    return s + "]";
}
std::string iarr(const std::vector<int64_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

std::string read_input(const std::string& path, const char* flag) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) throw std::runtime_error(std::string(flag) + ": cannot read " + path);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string(flag) + ": cannot read " + path);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) throw std::runtime_error(std::string(flag) + ": read error on " + path);
    return s;
}

std::string tekken_path(const Opts& o) { return o.tekken.empty() ? o.weights_dir + "/tekken.json" : o.tekken; }

// The tokenizer alone, before the weights (bad input fails fast); load() then keeps it.
void load_tokenizer(Engine& E) {
    struct stat sd {};
    if (stat(E.o.weights_dir.c_str(), &sd) != 0 || !S_ISDIR(sd.st_mode))
        throw std::runtime_error("weights dir '" + E.o.weights_dir + "' does not exist or is not a directory");
    const std::string tk = tekken_path(E.o);
    if (file_size(tk) == 0) throw std::runtime_error("eval needs the tokenizer: cannot read " + tk + " (--tekken)");
    E.tok = std::make_shared<NemoTokenizer>(tk);
    if (E.tok->bos_id() == UINT32_MAX) throw std::runtime_error("eval: the tokenizer defines no <s> (BOS) token");
}

std::vector<int32_t> encode(const Engine& E, const std::string& text) {
    const std::vector<uint32_t> ids = E.tok->encode(text, false);
    return std::vector<int32_t>(ids.begin(), ids.end());
}

// Threads for the log-softmax rows: worth it only for a real vocabulary.
int score_threads(int V, int rows) {
    if (int64_t(V) * rows < (int64_t(1) << 20)) return 1;
    return int(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
}

void check_ids(const Engine& E, const std::vector<int32_t>& ids, const char* what) {
    const int V = E.m->vocab();
    for (const int32_t t : ids)
        if (t < 0 || t >= V)
            throw std::runtime_error(std::string("eval: ") + what + " token id " + std::to_string(t) + " is outside the model vocabulary (" +
                                     std::to_string(V) + "): tokenizer / weights mismatch");
}

double secs(double us) { return us / 1e6; }

// Before load (the KV reservation is sized from these): positions vs params.json max_seq_len.
void check_max_seq_len(const Engine& E, int64_t positions, const char* what) {
    const ModelParams p = ModelParams::load(E.o.weights_dir + "/params.json");
    if (positions > p.max_seq_len)
        throw std::runtime_error(std::string(what) + " " + std::to_string(positions) + " exceeds the model's max_seq_len " +
                                 std::to_string(p.max_seq_len));
}

// =====================================================================================
// perplexity
// =====================================================================================
struct Ppl {
    std::string text;
    std::vector<int32_t> T;
    std::vector<uint32_t> tbytes;          // UTF-8 bytes of each token
    uint64_t token_bytes = 0;
    int64_t ctx_len = 0, stride = 0;
    std::vector<Window> plan;
    int64_t windows = 0, scored = 0, bytes = 0, forwarded = 0, top1 = 0;
    double nll = 0, eval_us = 0;
    std::vector<double> wppl;
};

void publish_ppl(Engine& E, const Ppl& r) {
    const double mean = r.scored ? r.nll / double(r.scored) : std::numeric_limits<double>::quiet_NaN();
    Json wp;
    wp.raw("min", fnum(r.wppl.empty() ? NAN : *std::min_element(r.wppl.begin(), r.wppl.end())))
        .raw("median", fnum(r.wppl.empty() ? NAN : median(r.wppl)))
        .raw("max", fnum(r.wppl.empty() ? NAN : *std::max_element(r.wppl.begin(), r.wppl.end())));
    Json j;
    j.str("mode", "ppl").str("corpus", E.o.corpus).u64("corpus_bytes", r.text.size()).i64("corpus_tokens", int64_t(r.T.size()))
        .u64("token_bytes", r.token_bytes).i64("bos_id", E.tok ? int64_t(E.tok->bos_id()) : -1)
        .i64("ctx_len", r.ctx_len).i64("stride", r.stride).i64("max_windows", E.o.max_windows)
        .i64("windows_planned", int64_t(r.plan.size())).i64("windows", r.windows)
        .i64("tokens_scored", r.scored).i64("bytes_scored", r.bytes).i64("forwarded_tokens", r.forwarded)
        .raw("nll_sum", fnum(r.nll)).raw("mean_nll", fnum(mean)).raw("ppl", fnum(std::exp(mean)))
        .raw("bpb", fnum(r.bytes ? r.nll / std::log(2.0) / double(r.bytes) : NAN))
        .i64("top1", r.top1).raw("top1_acc", fnum(r.scored ? double(r.top1) / double(r.scored) : NAN)).obj("window_ppl", wp)
        .num("eval_ms", r.eval_us / 1e3).num("tok_s", r.eval_us > 0 ? double(r.forwarded) / secs(r.eval_us) : 0.0)
        .num("scored_tok_s", r.eval_us > 0 ? double(r.scored) / secs(r.eval_us) : 0.0);
    E.eval_out = j;
}

void prepare_ppl(Engine& E, Ppl& r) {
    Opts& o = E.o;
    r.text = read_input(o.corpus, "--corpus");
    if (r.text.empty()) throw std::runtime_error("--corpus: empty corpus " + o.corpus);
    r.ctx_len = o.ctx_len;
    r.stride = o.stride > 0 ? o.stride : o.ctx_len;
    publish_ppl(E, r);
    load_tokenizer(E);
    r.T = encode(E, r.text);
    if (r.T.empty()) throw std::runtime_error("--corpus: no tokens in " + o.corpus);
    r.tbytes.reserve(r.T.size());
    for (const int32_t t : r.T) {
        r.tbytes.push_back(uint32_t(E.tok->token_bytes(uint32_t(t)).size()));
        r.token_bytes += r.tbytes.back();
    }
    check_max_seq_len(E, r.ctx_len, "--ctx-len");
    r.plan = plan_windows(int64_t(r.T.size()), r.ctx_len, r.stride, o.max_windows);
    // KV capacity = the longest window actually forwarded (a usage error if --ctx was smaller than --ctx-len)
    if (!o.ctx_set) o.ctx = std::min<int64_t>(r.ctx_len, int64_t(r.T.size()));
    if (r.token_bytes != r.text.size())
        E.log.warn("eval: token bytes != corpus bytes (tokenizer round trip)",
                   Json().u64("token_bytes", r.token_bytes).u64("corpus_bytes", r.text.size()));
    publish_ppl(E, r);
}

void run_ppl(Engine& E, Ppl& r) {
    NemoModel& m = *E.m;
    const int V = m.vocab();
    const int chunk = m.config().prefill_chunk;
    const int32_t bos = int32_t(E.tok->bos_id());
    check_ids(E, r.T, "corpus");
    const int thr = score_threads(V, chunk);
    const bool human = !E.o.json;
    E.log.emit(Level::Info, "eval",
               Json().str("mode", "ppl").str("corpus", E.o.corpus).u64("corpus_bytes", r.text.size())
                   .i64("corpus_tokens", int64_t(r.T.size())).i64("ctx_len", r.ctx_len).i64("stride", r.stride)
                   .i64("windows", int64_t(r.plan.size())).i64("chunk", chunk).i64("score_threads", thr));
    if (human) {
        int64_t fwd = 0, sc = 0;
        for (const Window& w : r.plan) fwd += w.input(), sc += w.scored();
        std::printf("eval: corpus %s | %zu bytes -> %zu tokens (+ BOS per window) | ctx-len %lld, stride %lld -> %zu window(s), "
                    "%lld tokens forwarded, %lld scored\n",
                    E.o.corpus.c_str(), r.text.size(), r.T.size(), (long long)r.ctx_len, (long long)r.stride, r.plan.size(),
                    (long long)fwd, (long long)sc);
        std::fflush(stdout);
    }
    std::vector<float> lg;
    std::vector<int32_t> in, tg;
    std::vector<double> nll;
    std::vector<uint8_t> t1;
    E.phase("eval");
    const Clock::time_point t_all = Clock::now();
    try {
        for (size_t wi = 0; wi < r.plan.size(); ++wi) {
            if (g_stop.load()) { E.status = "interrupted"; break; }
            const Window& w = r.plan[wi];
            const Clock::time_point t0 = Clock::now();
            in.assign(1, bos);
            in.insert(in.end(), r.T.begin() + std::ptrdiff_t(w.begin), r.T.begin() + std::ptrdiff_t(w.end - 1));
            m.reset(0);
            double wnll = 0;
            int64_t wtop = 0, wbytes = 0;
            bool stopped = false;
            for (const TokenRange& cr : chunk_ranges(0, int64_t(in.size()), chunk)) {
                if (g_stop.load()) { stopped = true; break; }
                const int n = int(cr.n());
                // input position p predicts T[w.begin + p]; scored iff w.begin + p >= w.score_from
                const bool any = w.begin + cr.end - 1 >= w.score_from;
                m.forward(in.data() + cr.begin, n, 0, any ? &lg : nullptr, nullptr);
                if (!any) continue;
                tg.assign(size_t(n), -1);
                for (int i = 0; i < n; ++i) {
                    const int64_t t = w.begin + cr.begin + i;
                    if (t >= w.score_from) tg[size_t(i)] = r.T[size_t(t)];
                }
                nll.resize(size_t(n));
                t1.resize(size_t(n));
                score_rows(lg.data(), n, V, tg.data(), nll.data(), t1.data(), thr);
                for (int i = 0; i < n; ++i) {
                    if (tg[size_t(i)] < 0) continue;
                    if (!std::isfinite(nll[size_t(i)]))
                        throw std::runtime_error("eval: non-finite logits at window " + std::to_string(wi) + ", position " +
                                                 std::to_string(cr.begin + i) + " (corpus token " + std::to_string(w.begin + cr.begin + i) + ")");
                    wnll += nll[size_t(i)];
                    wtop += t1[size_t(i)];
                    wbytes += r.tbytes[size_t(w.begin + cr.begin + i)];
                }
            }
            if (stopped) { E.status = "interrupted"; break; }   // a partial window is not counted
            const double us = us_since(t0);
            ++r.windows;
            r.nll += wnll;
            r.top1 += wtop;
            r.scored += w.scored();
            r.bytes += wbytes;
            r.forwarded += w.input();
            const double wp = std::exp(wnll / double(w.scored()));
            r.wppl.push_back(wp);
            r.eval_us = us_since(t_all);
            sample_mem(E);
            E.log.emit(Level::Info, "eval_window",
                       Json().i64("w", int64_t(wi)).i64("begin", w.begin).i64("end", w.end).i64("score_from", w.score_from)
                           .i64("input", w.input()).i64("scored", w.scored()).raw("nll_sum", fnum(wnll)).raw("ppl", fnum(wp))
                           .i64("top1", wtop).num("ms", us / 1e3).num("tok_s", us > 0 ? double(w.input()) / secs(us) : 0.0));
            E.log.flush();
            if (human) {
                std::printf("[ppl] window %zu/%zu: tokens %lld..%lld (input %lld, scored %lld) | mean nll %.5f | ppl %.4f | top1 %.4f | %.2f s, %.1f tok/s\n",
                            wi + 1, r.plan.size(), (long long)w.begin, (long long)w.end, (long long)w.input(), (long long)w.scored(),
                            wnll / double(w.scored()), wp, double(wtop) / double(w.scored()), secs(us),
                            us > 0 ? double(w.input()) / secs(us) : 0.0);
                std::fflush(stdout);
            }
            publish_ppl(E, r);
        }
    } catch (...) {
        r.eval_us = us_since(t_all);
        publish_ppl(E, r);
        throw;
    }
    r.eval_us = us_since(t_all);
    publish_ppl(E, r);
    if (human && r.scored) {
        const double mean = r.nll / double(r.scored);
        std::printf("eval: ppl %.4f | mean nll %.6f nats/token | bpb %.4f | top1 %.4f | %lld tokens / %lld bytes scored in %lld window(s) "
                    "(ctx-len %lld, stride %lld) | %.2f s, %.1f tok/s\n",
                    std::exp(mean), mean, r.nll / std::log(2.0) / double(r.bytes), double(r.top1) / double(r.scored), (long long)r.scored,
                    (long long)r.bytes, (long long)r.windows, (long long)r.ctx_len, (long long)r.stride, secs(r.eval_us),
                    r.eval_us > 0 ? double(r.forwarded) / secs(r.eval_us) : 0.0);
        std::fflush(stdout);
    }
}

// =====================================================================================
// multiple choice
// =====================================================================================
struct McqTok {
    std::vector<int32_t> ctx;                 // [BOS] + enc(context)
    std::vector<std::vector<int32_t>> cont;   // enc(continuation_k)
    std::vector<int64_t> cont_bytes;
};

struct Mcq {
    std::vector<McqItem> all, shots, items;
    McqFormat fmt = McqFormat::Cloze;
    std::vector<McqTok> tok;
    int max_choices = 0;
    int64_t done = 0, correct = 0, correct_norm = 0, ties = 0, forwarded = 0;
    double nll_correct = 0, nll_correct_tok = 0, margin = 0, eval_us = 0;
    std::vector<int64_t> pred_hist, answer_hist;
    std::vector<std::vector<int64_t>> conf;
};

void publish_mcq(Engine& E, const Mcq& r) {
    const double n = double(r.done);
    std::string cm = "[";
    for (size_t a = 0; a < r.conf.size(); ++a) cm += (a ? "," : "") + iarr(r.conf[a]);
    cm += "]";
    Json j;
    j.str("mode", "mcq").str("mcq", E.o.mcq).str("format", mcq_format_name(r.fmt)).i64("n_shot", E.o.n_shot).b("reuse", E.o.mcq_reuse)
        .i64("max_items", E.o.max_items).i64("items_total", int64_t(r.all.size())).i64("items_planned", int64_t(r.items.size()))
        .i64("items", r.done).i64("correct", r.correct).raw("accuracy", fnum(r.done ? double(r.correct) / n : NAN))
        .i64("correct_norm", r.correct_norm).raw("accuracy_norm", fnum(r.done ? double(r.correct_norm) / n : NAN)).i64("ties", r.ties)
        .raw("mean_nll_correct", fnum(r.done ? r.nll_correct / n : NAN))
        .raw("mean_nll_correct_tok", fnum(r.done ? r.nll_correct_tok / n : NAN)).raw("mean_margin", fnum(r.done ? r.margin / n : NAN))
        .raw("pred_hist", iarr(r.pred_hist)).raw("answer_hist", iarr(r.answer_hist)).raw("confusion", cm)
        .i64("forwarded_tokens", r.forwarded).num("eval_ms", r.eval_us / 1e3)
        .num("tok_s", r.eval_us > 0 ? double(r.forwarded) / secs(r.eval_us) : 0.0);
    E.eval_out = j;
}

void prepare_mcq(Engine& E, Mcq& r) {
    Opts& o = E.o;
    mcq_format_of(o.mcq_format, &r.fmt);   // validated at parse time
    publish_mcq(E, r);
    const std::string text = read_input(o.mcq, "--mcq");
    const size_t slash = o.mcq.find_last_of('/');
    r.all = parse_mcq_jsonl(text, slash == std::string::npos ? o.mcq : o.mcq.substr(slash + 1));
    if (r.all.empty()) throw std::runtime_error("--mcq: no items in " + o.mcq);
    if (o.n_shot >= int64_t(r.all.size()))
        throw std::runtime_error("--n-shot " + std::to_string(o.n_shot) + " leaves no items to score (" + std::to_string(r.all.size()) +
                                 " in " + o.mcq + ")");
    r.shots.assign(r.all.begin(), r.all.begin() + std::ptrdiff_t(o.n_shot));
    const size_t first = size_t(o.n_shot);
    const size_t last = o.max_items > 0 ? std::min(r.all.size(), first + size_t(o.max_items)) : r.all.size();
    r.items.assign(r.all.begin() + std::ptrdiff_t(first), r.all.begin() + std::ptrdiff_t(last));
    load_tokenizer(E);
    const int32_t bos = int32_t(E.tok->bos_id());
    int64_t need = 0, need_line = 0;
    for (const McqItem& it : r.items) {
        const McqPrompt p = render_mcq(it, r.shots, r.fmt);
        McqTok t;
        t.ctx.assign(1, bos);
        const std::vector<int32_t> c = encode(E, p.context);
        t.ctx.insert(t.ctx.end(), c.begin(), c.end());
        size_t longest = 0;
        for (const std::string& s : p.continuations) {
            t.cont.push_back(encode(E, s));
            t.cont_bytes.push_back(int64_t(s.size()));
            if (t.cont.back().empty()) throw std::runtime_error("--mcq: line " + std::to_string(it.line) + ": empty continuation");
            longest = std::max(longest, t.cont.back().size());
        }
        // forwarded positions: the context + each continuation but its last token
        const int64_t len = int64_t(t.ctx.size() + longest - 1);
        if (len > need) need = len, need_line = it.line;
        r.max_choices = std::max(r.max_choices, int(it.choices.size()));
        r.tok.push_back(std::move(t));
    }
    if (o.ctx_set && need > o.ctx)
        throw std::runtime_error("--mcq: the item on line " + std::to_string(need_line) + " needs " + std::to_string(need) +
                                 " positions > --ctx " + std::to_string(o.ctx) + " (raise --ctx or omit it: eval sizes it)");
    check_max_seq_len(E, need, "--mcq: positions per item");
    if (!o.ctx_set) o.ctx = std::max<int64_t>(need, 1);
    r.pred_hist.assign(size_t(r.max_choices), 0);
    r.answer_hist.assign(size_t(r.max_choices), 0);
    r.conf.assign(size_t(r.max_choices), std::vector<int64_t>(size_t(r.max_choices), 0));
    publish_mcq(E, r);
}

// Teacher-forced NLL of `cont` after the slot's current state. lg0: the logits that predict
// cont[0] (the last context position). Forwards cont[0 .. n-1) from the slot position.
double score_cont(NemoModel& m, const std::vector<float>& lg0, const std::vector<int32_t>& cont, int chunk,
                  std::vector<float>& lg, int64_t* forwarded) {
    const int V = m.vocab();
    double s = token_nll(lg0.data(), V, cont[0]);
    const int64_t nf = int64_t(cont.size()) - 1;
    for (const TokenRange& cr : chunk_ranges(0, nf, chunk)) {
        m.forward(cont.data() + cr.begin, int(cr.n()), 0, &lg, nullptr);
        for (int64_t i = 0; i < cr.n(); ++i) s += token_nll(lg.data() + size_t(i) * size_t(V), V, cont[size_t(cr.begin + i + 1)]);
    }
    *forwarded += nf;
    return s;
}

// --mcq-reuse off: the whole [ctx + cont[0..n-1)] from a reset slot.
double score_full(NemoModel& m, const std::vector<int32_t>& ctx, const std::vector<int32_t>& cont, int chunk,
                  std::vector<float>& lg, int64_t* forwarded) {
    const int V = m.vocab();
    std::vector<int32_t> seq(ctx);
    seq.insert(seq.end(), cont.begin(), cont.end());
    const int64_t nf = int64_t(seq.size()) - 1, first = int64_t(ctx.size()) - 1;   // rows >= first predict cont
    m.reset(0);
    double s = 0;
    for (const TokenRange& cr : chunk_ranges(0, nf, chunk)) {
        const bool any = cr.end - 1 >= first;
        m.forward(seq.data() + cr.begin, int(cr.n()), 0, any ? &lg : nullptr, nullptr);
        if (!any) continue;
        for (int64_t i = 0; i < cr.n(); ++i)
            if (cr.begin + i >= first) s += token_nll(lg.data() + size_t(i) * size_t(V), V, seq[size_t(cr.begin + i + 1)]);
    }
    *forwarded += nf;
    return s;
}

void run_mcq(Engine& E, Mcq& r) {
    NemoModel& m = *E.m;
    const int chunk = m.config().prefill_chunk;
    const bool human = !E.o.json;
    for (const McqTok& t : r.tok) {
        check_ids(E, t.ctx, "mcq");
        for (const auto& c : t.cont) check_ids(E, c, "mcq");
    }
    E.log.emit(Level::Info, "eval",
               Json().str("mode", "mcq").str("mcq", E.o.mcq).str("format", mcq_format_name(r.fmt)).i64("n_shot", E.o.n_shot)
                   .b("reuse", E.o.mcq_reuse).i64("items", int64_t(r.items.size())).i64("items_total", int64_t(r.all.size()))
                   .i64("chunk", chunk).i64("ctx", E.o.ctx));
    if (human) {
        std::printf("eval: mcq %s | %zu items (%zu in the file, %lld-shot, %s format, prefix reuse %s)\n", E.o.mcq.c_str(), r.items.size(),
                    r.all.size(), (long long)E.o.n_shot, mcq_format_name(r.fmt), E.o.mcq_reuse ? "on" : "off");
        std::fflush(stdout);
    }
    std::vector<float> lg, lg0;
    E.phase("eval");
    const Clock::time_point t_all = Clock::now();
    try {
        for (size_t ii = 0; ii < r.items.size(); ++ii) {
            if (g_stop.load()) { E.status = "interrupted"; break; }
            const McqItem& it = r.items[ii];
            const McqTok& t = r.tok[ii];
            const Clock::time_point t0 = Clock::now();
            const size_t nc = t.cont.size();
            std::vector<double> sc(nc), norm(nc);
            int64_t fwd = 0;
            if (E.o.mcq_reuse) {
                m.reset(0);
                for (const TokenRange& cr : chunk_ranges(0, int64_t(t.ctx.size()), chunk))
                    m.forward(t.ctx.data() + cr.begin, int(cr.n()), 0, nullptr, nullptr);
                fwd += int64_t(t.ctx.size());
                lg0 = m.last_logits();
                m.snapshot_gdp(0);
                for (size_t k = 0; k < nc; ++k) {
                    if (k > 0) {
                        m.truncate(0, int64_t(t.ctx.size()));
                        m.restore_gdp(0);
                    }
                    sc[k] = score_cont(m, lg0, t.cont[k], chunk, lg, &fwd);
                }
            } else {
                for (size_t k = 0; k < nc; ++k) sc[k] = score_full(m, t.ctx, t.cont[k], chunk, lg, &fwd);
            }
            for (size_t k = 0; k < nc; ++k) {
                if (!std::isfinite(sc[k]))
                    throw std::runtime_error("eval: non-finite logits scoring line " + std::to_string(it.line) + ", choice " + std::to_string(k));
                norm[k] = sc[k] / double(t.cont_bytes[k]);
            }
            const McqPick pk = pick_choice(sc);
            const int pn = pick_choice(norm).pred;
            const int ans = it.answer;
            double best_wrong = std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < nc; ++k)
                if (int(k) != ans) best_wrong = std::min(best_wrong, sc[k]);
            ++r.done;
            r.correct += pk.pred == ans;
            r.correct_norm += pn == ans;
            r.ties += pk.tie;
            r.nll_correct += sc[size_t(ans)];
            r.nll_correct_tok += sc[size_t(ans)] / double(t.cont[size_t(ans)].size());
            r.margin += best_wrong - sc[size_t(ans)];
            ++r.pred_hist[size_t(pk.pred)];
            ++r.answer_hist[size_t(ans)];
            ++r.conf[size_t(ans)][size_t(pk.pred)];
            r.forwarded += fwd;
            const double us = us_since(t0);
            r.eval_us = us_since(t_all);
            sample_mem(E);
            std::vector<int64_t> ntok;
            for (const auto& c : t.cont) ntok.push_back(int64_t(c.size()));
            E.log.emit(Level::Info, "eval_item",
                       Json().i64("i", int64_t(ii)).i64("line", it.line).i64("answer", ans).i64("pred", pk.pred).i64("pred_norm", pn)
                           .b("correct", pk.pred == ans).b("tie", pk.tie).raw("nll", farr(sc)).raw("tokens", iarr(ntok))
                           .i64("ctx_tokens", int64_t(t.ctx.size())).i64("forwarded", fwd).num("ms", us / 1e3));
            E.log.flush();
            if (human) {
                std::printf("[mcq] item %zu/%zu (line %d): pred %c, answer %c  %s%s |", ii + 1, r.items.size(), it.line, char('A' + pk.pred),
                            char('A' + ans), pk.pred == ans ? "right" : "wrong", pk.tie ? " (tie)" : "");
                for (size_t k = 0; k < nc; ++k) std::printf(" %c %.4f", char('A' + k), sc[k]);
                std::printf(" | %.1f ms\n", us / 1e3);
                std::fflush(stdout);
            }
            publish_mcq(E, r);
        }
    } catch (...) {
        r.eval_us = us_since(t_all);
        publish_mcq(E, r);
        throw;
    }
    r.eval_us = us_since(t_all);
    publish_mcq(E, r);
    if (human && r.done) {
        const double n = double(r.done);
        std::printf("eval: accuracy %.4f (%lld/%lld) | accuracy_norm %.4f | ties %lld | mean nll (correct) %.4f (%.4f/token) | "
                    "mean margin %+.4f | %.2f s, %.1f tok/s\n",
                    double(r.correct) / n, (long long)r.correct, (long long)r.done, double(r.correct_norm) / n, (long long)r.ties,
                    r.nll_correct / n, r.nll_correct_tok / n, r.margin / n, secs(r.eval_us),
                    r.eval_us > 0 ? double(r.forwarded) / secs(r.eval_us) : 0.0);
        std::fflush(stdout);
    }
}

}  // namespace

void run_eval(Engine& E) {
    E.phase("eval_input");
    if (E.o.eval_mode == "ppl") {
        Ppl r;
        prepare_ppl(E, r);
        load(E);
        run_ppl(E, r);
    } else {
        Mcq r;
        prepare_mcq(E, r);
        load(E);
        run_mcq(E, r);
    }
}

}  // namespace app
}  // namespace nemo
