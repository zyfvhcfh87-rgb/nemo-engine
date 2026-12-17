// n4-v6 ("tekken") tokenizer -- implementation. See nemo_tokenizer.hpp.
#include "nemo_tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <functional>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace nemo {
namespace {

// ===========================================================================
// Pre-tokenizer pattern (tekken.json config.pattern, n4-v6 / "v15" config).
// The constructor refuses any file whose pattern differs from this string,
// because the matcher below is a hand-compilation of exactly this regex.
// ===========================================================================
constexpr const char* kPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})))"
    R"(|\p{N}{1,2})"
    R"(| ?[^\s\p{L}\p{N}]+[\r\n/]*)"
    R"(|\s*[\r\n]+)"
    R"(|\s+(?!\S))"
    R"(|\s+)";

// ===========================================================================
// Unicode class tables (generated from tiktoken's own regex engine).
// ===========================================================================
struct UcRange {
    uint32_t lo, hi;
    uint8_t flags;
};
#include "unicode_tables.inc"

enum : uint8_t {
    kLu = 0x01, kLl = 0x02, kLt = 0x04, kLm = 0x08, kLo = 0x10,
    kM = 0x20, kN = 0x40, kWS = 0x80,
    kL = kLu | kLl | kLt | kLm | kLo,
    kUpperish = kLu | kLt | kLm | kLo | kM,  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    kLowerish = kLl | kLm | kLo | kM,        // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
};

uint8_t uc_flags(uint32_t cp) {
    static const auto ascii = [] {
        std::vector<uint8_t> t(128, 0);
        for (const UcRange& r : kUcRanges)
            for (uint32_t c = r.lo; c <= r.hi && c < 128; ++c) t[c] = r.flags;
        return t;
    }();
    if (cp < 128) return ascii[cp];
    size_t lo = 0, hi = sizeof(kUcRanges) / sizeof(kUcRanges[0]);
    while (lo < hi) {  // first range with r.hi >= cp
        size_t mid = (lo + hi) / 2;
        if (kUcRanges[mid].hi < cp) lo = mid + 1; else hi = mid;
    }
    if (lo < sizeof(kUcRanges) / sizeof(kUcRanges[0]) && kUcRanges[lo].lo <= cp) return kUcRanges[lo].flags;
    return 0;
}

// Strict UTF-8 decode of one scalar at s[i]. Returns byte length (>=1). An
// invalid/truncated sequence consumes exactly 1 byte and yields cp = kBadByte.
constexpr uint32_t kBadByte = 0xFFFFFFFFu;
size_t utf8_next(std::string_view s, size_t i, uint32_t* cp) {
    const auto b = [&](size_t k) { return static_cast<uint8_t>(s[i + k]); };
    const size_t avail = s.size() - i;
    const uint8_t c0 = b(0);
    *cp = kBadByte;
    if (c0 < 0x80) { *cp = c0; return 1; }
    auto cont = [&](size_t k) { return k < avail && (b(k) & 0xC0) == 0x80; };
    if (c0 >= 0xC2 && c0 <= 0xDF) {
        if (cont(1)) { *cp = ((c0 & 0x1Fu) << 6) | (b(1) & 0x3Fu); return 2; }
        return 1;
    }
    if (c0 >= 0xE0 && c0 <= 0xEF) {
        if (!cont(1) || !cont(2)) return 1;
        const uint8_t c1 = b(1);
        if (c0 == 0xE0 && c1 < 0xA0) return 1;  // overlong
        if (c0 == 0xED && c1 > 0x9F) return 1;  // surrogate
        *cp = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (b(2) & 0x3Fu);
        return 3;
    }
    if (c0 >= 0xF0 && c0 <= 0xF4) {
        if (!cont(1) || !cont(2) || !cont(3)) return 1;
        const uint8_t c1 = b(1);
        if (c0 == 0xF0 && c1 < 0x90) return 1;  // overlong
        if (c0 == 0xF4 && c1 > 0x8F) return 1;  // > U+10FFFF
        *cp = ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
        return 4;
    }
    return 1;
}

// ===========================================================================
// Hand-compiled matcher for kPattern.
//
// Semantics reproduced: leftmost-first alternation + greedy quantifiers with
// backtracking (fancy-regex / PCRE / Python `regex`), applied find_iter-style.
// Every character is matched by some alternative (letters by 1/2, digits by 3,
// whitespace by 6-8, everything else by 5), so no input byte is ever skipped
// and the pieces tile the input exactly. Positions are character indices.
// ===========================================================================
class Matcher {
public:
    explicit Matcher(std::string_view text) {
        cp_.reserve(text.size());
        fl_.reserve(text.size());
        off_.reserve(text.size() + 1);
        for (size_t i = 0; i < text.size();) {
            uint32_t cp;
            size_t len = utf8_next(text, i, &cp);
            cp_.push_back(cp);
            fl_.push_back(cp == kBadByte ? 0 : uc_flags(cp));  // bad byte: "other"
            off_.push_back(static_cast<uint32_t>(i));
            i += len;
        }
        off_.push_back(static_cast<uint32_t>(text.size()));
        n_ = cp_.size();
    }

    template <class F>
    void for_each_piece(F&& emit) {
        size_t p = 0;
        while (p < n_) {
            size_t e = match_at(p);
            emit(off_[p], off_[e]);
            p = e;
        }
    }

private:
    bool has(size_t i, uint8_t m) const { return i < n_ && (fl_[i] & m); }
    bool crlf(size_t i) const { return i < n_ && (cp_[i] == '\r' || cp_[i] == '\n'); }
    // [^\r\n\p{L}\p{N}]
    bool pre(size_t i) const { return i < n_ && !crlf(i) && !(fl_[i] & (kL | kN)); }
    // [^\s\p{L}\p{N}]
    bool punct(size_t i) const { return i < n_ && !(fl_[i] & (kWS | kL | kN)); }
    size_t run(size_t i, uint8_t m) const { size_t j = i; while (has(j, m)) ++j; return j - i; }

    // [Upperish]*[Lowerish]+ at s (greedy * with backtracking). 0 = no match.
    size_t alt1_body(size_t s) const {
        const size_t a = run(s, kUpperish);
        for (size_t k = a + 1; k-- > 0;)
            if (has(s + k, kLowerish)) return s + k + run(s + k, kLowerish);
        return 0;
    }
    // [Upperish]+[Lowerish]* at s. 0 = no match.
    size_t alt2_body(size_t s) const {
        const size_t a = run(s, kUpperish);
        return a ? s + a + run(s + a, kLowerish) : 0;
    }

    size_t match_at(size_t p) {
        size_t e;
        // 1: [^\r\n\p{L}\p{N}]?[Upperish]*[Lowerish]+   (optional prefix greedy: try with, then without)
        if (pre(p) && (e = alt1_body(p + 1))) return e;
        if ((e = alt1_body(p))) return e;
        // 2: [^\r\n\p{L}\p{N}]?[Upperish]+[Lowerish]*
        if (pre(p) && (e = alt2_body(p + 1))) return e;
        if ((e = alt2_body(p))) return e;
        // 3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  -- take k in {3,2,1} (greedy
        //    order) such that the rest of the digit run is a multiple of 3; one
        //    always exists, so alternative 4 (\p{N}{1,2}) is unreachable.
        if (has(p, kN)) {
            if (p >= num_run_end_) num_run_end_ = p + run(p, kN);  // memo: O(n) on long digit runs
            const size_t len = num_run_end_ - p;
            return p + (len - 1) % 3 + 1;
        }
        // 5: ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t s = (cp_[p] == ' ' && punct(p + 1)) ? p + 1 : p;
            if (punct(s)) {
                size_t j = s + run_punct(s);
                while (j < n_ && (cp_[j] == '\r' || cp_[j] == '\n' || cp_[j] == '/')) ++j;
                return j;
            }
        }
        // Remaining alternatives all start with \s.
        const size_t w = run(p, kWS);
        if (w) {
            // 6: \s*[\r\n]+  -- backtrack \s* to the last CR/LF inside the run
            for (size_t k = w; k-- > 0;)
                if (crlf(p + k)) return p + k + 1 + run_crlf(p + k + 1);
            // 7: \s+(?!\S)  -- whole run at end of text, else all but the last
            if (p + w == n_) return p + w;
            if (w >= 2) return p + w - 1;
            // 8: \s+
            return p + w;
        }
        // Unreachable for this pattern (every char class is covered above);
        // defensively consume one character so we always make progress.
        return p + 1;
    }
    size_t run_punct(size_t i) const { size_t j = i; while (punct(j)) ++j; return j - i; }
    size_t run_crlf(size_t i) const { size_t j = i; while (crlf(j)) ++j; return j - i; }

    std::vector<uint32_t> cp_;
    std::vector<uint8_t> fl_;
    std::vector<uint32_t> off_;  // char index -> byte offset (size n_+1)
    size_t n_ = 0;
    size_t num_run_end_ = 0;
};

// ===========================================================================
// Minimal JSON reader (only what tekken.json needs; skips everything else).
// ===========================================================================
class Json {
public:
    explicit Json(const std::string& s) : s_(s) {}

    void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_; }
    [[noreturn]] void fail(const char* what) const {
        std::ostringstream os;
        os << "tekken.json parse error at byte " << i_ << ": " << what;
        throw std::runtime_error(os.str());
    }
    char peek() { ws(); if (i_ >= s_.size()) fail("unexpected end"); return s_[i_]; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); ++i_; }

    template <class F> void object(F&& on_key) {
        expect('{');
        if (peek() == '}') { ++i_; return; }
        for (;;) {
            std::string k = string();
            expect(':');
            on_key(k);
            char c = peek(); ++i_;
            if (c == '}') return;
            if (c != ',') fail("expected , or }");
        }
    }
    template <class F> void array(F&& on_elem) {
        expect('[');
        if (peek() == ']') { ++i_; return; }
        for (;;) {
            on_elem();
            char c = peek(); ++i_;
            if (c == ']') return;
            if (c != ',') fail("expected , or ]");
        }
    }
    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            if (i_ >= s_.size()) fail("unterminated string");
            char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (i_ >= s_.size()) fail("bad escape");
            char e = s_[i_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && i_ + 1 < s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        size_t save = i_;
                        i_ += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else i_ = save;
                    }
                    put_utf8(out, cp);  // lone surrogates encoded as-is (WTF-8); irrelevant here
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    long long integer() {
        ws();
        size_t st = i_;
        if (i_ < s_.size() && (s_[i_] == '-' || s_[i_] == '+')) ++i_;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        if (i_ == st) fail("expected integer");
        if (i_ < s_.size() && (s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E')) fail("expected integer, got float");
        return std::stoll(s_.substr(st, i_ - st));
    }
    bool boolean() {
        ws();
        if (s_.compare(i_, 4, "true") == 0) { i_ += 4; return true; }
        if (s_.compare(i_, 5, "false") == 0) { i_ += 5; return false; }
        fail("expected boolean");
    }
    void skip() {
        char c = peek();
        if (c == '{') { object([&](const std::string&) { skip(); }); return; }
        if (c == '[') { array([&] { skip(); }); return; }
        if (c == '"') { string(); return; }
        // number / true / false / null
        while (i_ < s_.size() && !std::strchr(",}] \n\r\t", s_[i_])) ++i_;
    }

private:
    uint32_t hex4() {
        if (i_ + 4 > s_.size()) fail("bad \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad hex digit");
        }
        return v;
    }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o.push_back(char(cp));
        else if (cp < 0x800) { o.push_back(char(0xC0 | (cp >> 6))); o.push_back(char(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) { o.push_back(char(0xE0 | (cp >> 12))); o.push_back(char(0x80 | ((cp >> 6) & 0x3F))); o.push_back(char(0x80 | (cp & 0x3F))); }
        else { o.push_back(char(0xF0 | (cp >> 18))); o.push_back(char(0x80 | ((cp >> 12) & 0x3F))); o.push_back(char(0x80 | ((cp >> 6) & 0x3F))); o.push_back(char(0x80 | (cp & 0x3F))); }
    }

    const std::string& s_;
    size_t i_ = 0;
};

bool base64_decode(const std::string& in, std::string& out) {
    static const auto tbl = [] {
        std::vector<int8_t> t(256, -1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int k = 0; k < 64; ++k) t[static_cast<uint8_t>(a[k])] = static_cast<int8_t>(k);
        return t;
    }();
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=') break;
        int v = tbl[static_cast<uint8_t>(c)];
        if (v < 0) return false;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back(char((acc >> bits) & 0xFF)); }
    }
    return true;
}

}  // namespace

// ===========================================================================
// NemoTokenizer
// ===========================================================================
NemoTokenizer::NemoTokenizer(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open tokenizer file: " + path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    std::string pattern;
    long long n_special = -1, vocab_size = -1;
    std::vector<std::string> vocab;  // index = rank
    struct Special { long long rank = -1; std::string str; bool control = true; };
    std::vector<Special> specials;

    Json js(text);
    js.object([&](const std::string& key) {
        if (key == "config") {
            js.object([&](const std::string& k) {
                if (k == "pattern") pattern = js.string();
                else if (k == "default_num_special_tokens") n_special = js.integer();
                else if (k == "default_vocab_size") vocab_size = js.integer();
                else js.skip();
            });
        } else if (key == "vocab") {
            js.array([&] {
                long long rank = -1;
                std::string b64;
                js.object([&](const std::string& k) {
                    if (k == "rank") rank = js.integer();
                    else if (k == "token_bytes") b64 = js.string();
                    else js.skip();
                });
                if (rank < 0 || rank > 0x7FFFFFFF) js.fail("vocab entry without valid rank");
                if (size_t(rank) >= vocab.size()) vocab.resize(size_t(rank) + 1);
                if (!base64_decode(b64, vocab[size_t(rank)])) js.fail("bad base64 in token_bytes");
            });
        } else if (key == "special_tokens") {
            js.array([&] {
                Special s;
                js.object([&](const std::string& k) {
                    if (k == "rank") s.rank = js.integer();
                    else if (k == "token_str") s.str = js.string();
                    else if (k == "is_control") s.control = js.boolean();
                    else js.skip();
                });
                specials.push_back(std::move(s));
            });
        } else {
            js.skip();
        }
    });

    if (pattern != kPattern)
        throw std::runtime_error("tekken.json config.pattern differs from the n4-v6 pattern this build implements");
    if (n_special < 0 || vocab_size <= n_special) throw std::runtime_error("tekken.json: missing/invalid special/vocab sizes");
    const size_t inner = size_t(vocab_size - n_special);
    if (vocab.size() < inner) throw std::runtime_error("tekken.json: vocab shorter than default_vocab_size - num_special");
    vocab.resize(inner);  // mistral-common truncates the rank table to vocab_size - n_special
    for (int b = 0; b < 256; ++b)
        if (vocab[size_t(b)] != std::string(1, char(b)))
            throw std::runtime_error("tekken.json: ranks 0..255 are not the 256 single bytes");

    n_special_ = uint32_t(n_special);
    n_vocab_ = uint32_t(inner);

    size_t total = 0;
    for (const auto& v : vocab) total += v.size();
    blob_.reserve(total);
    offs_.reserve(inner + 1);
    for (const auto& v : vocab) { offs_.push_back(uint32_t(blob_.size())); blob_ += v; }
    offs_.push_back(uint32_t(blob_.size()));
    std::vector<std::string>().swap(vocab);

    rank_.reserve(inner * 2);
    for (uint32_t r = 0; r < n_vocab_; ++r) {
        std::string_view sv(blob_.data() + offs_[r], offs_[r + 1] - offs_[r]);
        if (!rank_.emplace(sv, r).second) throw std::runtime_error("tekken.json: duplicate token bytes in vocab");
    }

    special_str_.assign(n_special_, std::string());
    special_is_control_.assign(n_special_, true);
    for (auto& s : specials) {
        if (s.rank < 0 || s.rank >= n_special) continue;
        special_str_[size_t(s.rank)] = s.str;
        special_is_control_[size_t(s.rank)] = s.control;
        special_ids_.emplace(s.str, uint32_t(s.rank));
    }
    auto find = [&](const char* name) {
        auto it = special_ids_.find(name);
        return it == special_ids_.end() ? UINT32_MAX : it->second;
    };
    unk_id_ = find("<unk>");
    bos_id_ = find("<s>");
    eos_id_ = find("</s>");
    pad_id_ = find("<pad>");
}

bool NemoTokenizer::rank_of(std::string_view bytes, uint32_t* rank) const {
    auto it = rank_.find(bytes);
    if (it == rank_.end()) return false;
    *rank = it->second;
    return true;
}

bool NemoTokenizer::special_id(std::string_view name, uint32_t* out) const {
    auto it = special_ids_.find(std::string(name));
    if (it == special_ids_.end()) return false;
    *out = it->second;
    return true;
}

// tiktoken byte_pair_merge, O(n log n): repeatedly merge the adjacent pair
// whose concatenation has the lowest rank, leftmost on ties. A min-heap keyed
// on (rank, start) with lazy invalidation picks the same pair as tiktoken's
// linear scan at every step, so results are identical.
void NemoTokenizer::bpe_piece(std::string_view piece, std::vector<uint32_t>& out) const {
    const uint32_t n = uint32_t(piece.size());
    uint32_t r;
    if (rank_of(piece, &r)) { out.push_back(r + n_special_); return; }  // whole-piece fast path

    // Parts are identified by their start byte; nxt[i] = start of following part.
    std::vector<uint32_t> nxt(n), prv(n);
    for (uint32_t i = 0; i < n; ++i) { nxt[i] = i + 1; prv[i] = i - 1; }  // prv[0] wraps; guarded by i>0
    std::vector<uint8_t> alive(n, 1);

    struct Cand { uint32_t rank, start, mid, end; };  // pair = [start, mid) + [mid, end)
    auto cmp = [](const Cand& a, const Cand& b) { return a.rank != b.rank ? a.rank > b.rank : a.start > b.start; };
    std::priority_queue<Cand, std::vector<Cand>, decltype(cmp)> heap(cmp);
    auto push = [&](uint32_t i) {
        const uint32_t m = nxt[i];
        if (m >= n) return;
        const uint32_t e = nxt[m];
        uint32_t rk;
        if (rank_of(piece.substr(i, e - i), &rk)) heap.push({rk, i, m, e});
    };
    for (uint32_t i = 0; i + 1 < n; ++i) push(i);

    while (!heap.empty()) {
        const Cand c = heap.top();
        heap.pop();
        if (!alive[c.start] || nxt[c.start] != c.mid || c.mid >= n || nxt[c.mid] != c.end) continue;  // stale
        // merge part c.mid into c.start
        alive[c.mid] = 0;
        nxt[c.start] = c.end;
        if (c.end < n) prv[c.end] = c.start;
        push(c.start);
        if (c.start > 0) push(prv[c.start]);
    }
    for (uint32_t i = 0; i < n; i = nxt[i]) {
        if (!rank_of(piece.substr(i, nxt[i] - i), &r)) throw std::logic_error("bpe: unmergeable part (corrupt vocab?)");
        out.push_back(r + n_special_);
    }
}

std::vector<std::string_view> NemoTokenizer::pretokenize(std::string_view text) const {
    std::vector<std::string_view> pieces;
    Matcher m(text);
    m.for_each_piece([&](uint32_t b, uint32_t e) { pieces.push_back(text.substr(b, e - b)); });
    return pieces;
}

std::vector<uint32_t> NemoTokenizer::encode(std::string_view text, bool add_special) const {
    std::vector<uint32_t> ids;
    ids.reserve(text.size() / 3 + 2);
    if (add_special) {
        if (bos_id_ == UINT32_MAX) throw std::runtime_error("tokenizer defines no <s> token");
        ids.push_back(bos_id_);
    }
    Matcher m(text);
    m.for_each_piece([&](uint32_t b, uint32_t e) { bpe_piece(text.substr(b, e - b), ids); });
    return ids;
}

std::string NemoTokenizer::token_bytes(uint32_t id) const {
    if (id >= vocab_size()) throw std::out_of_range("token id out of range");
    if (id < n_special_) return special_str_[id];
    const uint32_t r = id - n_special_;
    return std::string(blob_.data() + offs_[r], offs_[r + 1] - offs_[r]);
}

std::string NemoTokenizer::decode(const std::vector<uint32_t>& ids, bool keep_special) const {
    std::string out;
    for (uint32_t id : ids) {
        if (id >= vocab_size()) throw std::out_of_range("token id out of range");
        if (id < n_special_) {
            if (keep_special) out += special_str_[id];
            continue;
        }
        const uint32_t r = id - n_special_;
        out.append(blob_.data() + offs_[r], offs_[r + 1] - offs_[r]);
    }
    return out;
}

}  // namespace nemo
