// nemo eval -- quality evaluation through the engine (GitHub issue #1).
//
//   nemo eval --weights-dir W --corpus FILE [--ctx-len N] [--stride N] [--max-windows N] [--json]
//   nemo eval --weights-dir W --mcq FILE.jsonl [--n-shot K] [--max-items N]
//             [--mcq-format cloze|letters] [--mcq-reuse on|off] [--json]
//
// Both modes are TEACHER-FORCED and deterministic: no sampling anywhere (the sampling flags
// have no effect), every logit row comes from NemoModel::forward(.., logits_all, ..) over
// prefill-sized chunks (EngineConfig::prefill_chunk = --chunk), and every score is the
// negative log-likelihood of the NEXT token under the f32 logits:
//   nll = logsumexp(x) - x[target],  logsumexp = max + log(sum exp(x - max)) accumulated in f64.
// top-1 = (argmax x == target), argmax = the FIRST maximal index.
//
// ---- perplexity (--corpus) -----------------------------------------------------------------
// Tokenization: the corpus file's raw bytes (no newline / CRLF / Unicode normalization) are
// encoded ONCE with the same tokenizer as bench / chat (--tekken, default
// <weights-dir>/tekken.json; NemoTokenizer::encode(text, add_special = false): special-token
// strings in the text are plain text, as in mistral-common). Call the result T[0, N).
// Windows (plan_windows): window w covers the TARGETS T[begin, end) with
//   begin = w * stride, end = min(begin + ctx_len, N),
// and forwards the INPUT [BOS] + T[begin, end - 1) -- end - begin <= ctx_len positions, a fresh
// sequence (slot reset) per window, BOS at position 0 of every window. Input position p
// predicts target T[begin + p]: the first target of a window is predicted from BOS alone.
// Each token is SCORED EXACTLY ONCE: a window scores T[score_from, end) with score_from =
// the previous window's end (0 for the first); with --stride < --ctx-len the targets before
// score_from are context only (the Hugging Face sliding-window protocol), with the default
// stride == ctx-len windows are disjoint and every target is scored. Windows continue until
// T is covered (or --max-windows). Reported: tokens scored, mean NLL (nats/token),
// perplexity = exp(mean NLL), bits-per-byte = sum NLL / ln 2 / UTF-8 bytes of the scored
// tokens (token byte lengths; the tokenizer round-trips, so a full run scores the file's
// bytes), top-1 accuracy, per-window perplexity min / median / max, wall time and tok/s.
//
// ---- multiple choice (--mcq) ---------------------------------------------------------------
// One JSON object per non-blank line: {"question": str, "choices": [str, ...] (2..26),
// "answer": int index | "A".."Z" letter (either case)}; other keys are ignored.
// Rendering (render_mcq), cloze (default):
//   context      = SHOTS + "Question: " + question + "\nAnswer:"
//   continuation = " " + choice_i
// letters:
//   context      = SHOTS + "Question: " + question + "\nA. " + c0 + "\nB. " + c1 ... + "\nAnswer:"
//   continuation = " A", " B", ...
// SHOTS (--n-shot K): the first K items of the file, each rendered the same way followed by
// its correct continuation and "\n\n"; they are not scored. The context and each
// continuation are tokenized SEPARATELY (the lm-evaluation-harness convention: the
// separator space belongs to the continuation) into [BOS] + enc(context) and enc(cont_i).
// Score_i = sum of the continuation tokens' NLL given the context (teacher-forced);
// prediction = argmin score (pick_choice: exact ties -> the lowest index, counted as a tie).
// Also reported: accuracy_norm (argmin of score / UTF-8 bytes of the continuation),
// mean NLL of the correct continuation (total and per token), mean margin (best wrong
// score - correct score, > 0 = correct preferred), predicted / answer histograms and the
// answer x prediction confusion matrix. --mcq-reuse on (default): the context is forwarded
// once, then each choice restarts from it (KV truncate + GDP snapshot restore); off: every
// choice re-forwards context + continuation from a reset slot (a diagnostic; same scores up
// to the chunking of the forwards).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "app/engine_host.hpp"

namespace nemo {
namespace eval {

// One perplexity window: targets T[begin, end) from input [BOS] + T[begin, end - 1);
// scored targets T[score_from, end).
struct Window {
    int64_t begin = 0, end = 0, score_from = 0;
    int64_t input() const { return end - begin; }     // forwarded positions (BOS included)
    int64_t scored() const { return end - score_from; }
};

// n_tokens >= 1, 1 <= stride <= ctx_len, max_windows 0 = all. Throws std::invalid_argument.
std::vector<Window> plan_windows(int64_t n_tokens, int64_t ctx_len, int64_t stride, int64_t max_windows);

// NLL (nats) of `target` under softmax(logits[0, V)); *argmax (optional) = first maximal index.
// Non-finite logits give a non-finite result (callers treat that as an error).
double token_nll(const float* logits, int V, int target, int* argmax = nullptr);

// Rows [0, n) of a row-major [n, V] logits block: nll[i] and top1[i] (argmax == targets[i]).
// targets[i] < 0: row skipped (nll 0, top1 0). Up to `threads` worker threads (rows are
// independent, so the result does not depend on the thread count).
void score_rows(const float* logits, int n, int V, const int32_t* targets, double* nll, uint8_t* top1, int threads);

// Median (mean of the two middle values for an even count); 0 for an empty vector.
double median(std::vector<double> v);

struct McqItem {
    std::string question;
    std::vector<std::string> choices;
    int answer = 0;
    int line = 0;        // 1-based line in the file
};
// Throws std::runtime_error("<name>:<line>: <what>") on a malformed line.
std::vector<McqItem> parse_mcq_jsonl(const std::string& text, const std::string& name);

enum class McqFormat : uint8_t { Cloze, Letters };
bool mcq_format_of(const std::string& s, McqFormat* out);
const char* mcq_format_name(McqFormat f);

struct McqPrompt {
    std::string context;
    std::vector<std::string> continuations;
};
McqPrompt render_mcq(const McqItem& item, const std::vector<McqItem>& shots, McqFormat f);

struct McqPick {
    int pred = -1;       // argmin score (lowest index among exact ties)
    bool tie = false;    // the minimum is shared by >= 2 choices
};
McqPick pick_choice(const std::vector<double>& score);

}  // namespace eval

namespace app {
// The eval command: validates + tokenizes its input with the tokenizer alone (bad input fails
// before the weights load), checks the positions against params.json max_seq_len, sizes --ctx
// when not given (perplexity: min(--ctx-len, corpus tokens); mcq: the longest item's forwarded
// positions), then load(E) and the scoring loop.
// Results go to E.eval_out (merged into the exit summary) and, without --json, to stdout.
void run_eval(Engine& E);
}  // namespace app
}  // namespace nemo
