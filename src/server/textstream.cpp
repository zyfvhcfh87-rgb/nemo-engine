#include "server/textstream.hpp"

#include <algorithm>

#include "server/json.hpp"

namespace nemo {
namespace server {

size_t utf8_incomplete_tail(std::string_view s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0) == 0x80) continue;            // continuation byte: keep looking for the lead
        const int need = json::utf8_seq_len(c);
        if (need <= 1) return 0;                     // ASCII or an invalid lead: nothing to wait for
        return size_t(need) > back ? back : 0;       // lead + (back-1) continuations, still short?
    }
    return 0;
}

// ---- Utf8Assembler -----------------------------------------------------------------
std::string Utf8Assembler::push(std::string_view bytes) {
    pend_.append(bytes.data(), bytes.size());
    const size_t keep = utf8_incomplete_tail(pend_);
    std::string out = pend_.substr(0, pend_.size() - keep);
    pend_.erase(0, pend_.size() - keep);
    return out;
}

std::string Utf8Assembler::flush() {
    std::string out;
    out.swap(pend_);
    return out;
}

// ---- StopMatcher -------------------------------------------------------------------
StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (std::string& s : stops)
        if (!s.empty()) {
            hold_ = std::max(hold_, s.size() - 1);
            stops_.push_back(std::move(s));
        }
}

std::string StopMatcher::push(std::string_view text) {
    if (hit_) return std::string();
    if (stops_.empty()) return std::string(text);
    buf_.append(text.data(), text.size());
    size_t best = std::string::npos;
    const std::string* which = nullptr;
    for (const std::string& s : stops_) {
        const size_t at = buf_.find(s);
        if (at != std::string::npos && (best == std::string::npos || at < best || (at == best && s.size() > which->size()))) {
            best = at;
            which = &s;
        }
    }
    if (which) {
        hit_ = true;
        matched_ = *which;
        std::string out = buf_.substr(0, best);
        buf_.clear();
        return out;
    }
    // hold back only a tail that could still become a stop string: the longest suffix of the
    // buffer that is a proper prefix of some stop (<= max(len) - 1 bytes; starts at a character
    // boundary because stops are valid UTF-8)
    size_t keep = 0;
    for (const std::string& s : stops_) {
        const size_t lim = std::min(buf_.size(), s.size() - 1);
        for (size_t k = lim; k > keep; --k)
            if (buf_.compare(buf_.size() - k, k, s, 0, k) == 0) {
                keep = k;
                break;
            }
    }
    std::string out = buf_.substr(0, buf_.size() - keep);
    buf_.erase(0, buf_.size() - keep);
    return out;
}

std::string StopMatcher::flush() {
    std::string out;
    out.swap(buf_);
    return out;
}

// ---- JsonEnd -----------------------------------------------------------------------
size_t JsonEnd::feed(std::string_view b) {
    for (size_t i = 0; i < b.size(); ++i) {
        if (done_) return i;
        const char c = b[i];
        if (!started_) {
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
            started_ = true;
            if (c == '{' || c == '[') depth_ = 1;
            else if (c == '"') in_str_ = true;
            else scalar_ = true;   // a number / literal: no end marker
            continue;
        }
        if (scalar_) continue;
        if (in_str_) {
            if (esc_) esc_ = false;
            else if (c == '\\') esc_ = true;
            else if (c == '"') {
                in_str_ = false;
                if (depth_ == 0) {
                    done_ = true;
                    return i + 1;
                }
            }
            continue;
        }
        if (c == '"') {
            in_str_ = true;
        } else if (c == '{' || c == '[') {
            ++depth_;
        } else if (c == '}' || c == ']') {
            if (--depth_ <= 0) {
                done_ = true;
                return i + 1;
            }
        }
    }
    return b.size();
}

// ---- OutputStream ------------------------------------------------------------------
size_t OutputStream::Delta::bytes() const {
    size_t n = reasoning.size() + content.size();
    for (const Piece& p : seq)
        if (p.kind == Piece::Kind::ToolStart || p.kind == Piece::Kind::ToolArgs) n += p.text.size();
    return n;
}

bool OutputStream::Delta::has_tools() const {
    for (const Piece& p : seq)
        if (p.kind != Piece::Kind::Reasoning && p.kind != Piece::Kind::Content) return true;
    return false;
}

OutputStream::OutputStream(Mode mode, SpecialIds ids, BytesOf bytes, IsControl is_control, std::vector<std::string> stops)
    : mode_(mode), ids_(ids), bytes_(std::move(bytes)), ctl_(std::move(is_control)), stop_(std::move(stops)) {}

void OutputStream::push_piece(Piece::Kind k, int tool, const std::string& text) {
    std::vector<Piece>& q = pending_.seq;
    const bool mergeable = k == Piece::Kind::Reasoning || k == Piece::Kind::Content || k == Piece::Kind::ToolArgs;
    if (mergeable && !q.empty() && q.back().kind == k && q.back().tool == tool) {
        q.back().text += text;
        return;
    }
    Piece p;
    p.kind = k;
    p.tool = tool;
    p.text = text;
    q.push_back(std::move(p));
}

void OutputStream::emit_content(const std::string& s) {
    if (s.empty()) return;
    const std::string v = json::sanitize_utf8(s);
    content_ += v;
    pending_.content += v;
    push_piece(Piece::Kind::Content, -1, v);
    if (blocks_.empty() || blocks_.back().kind != Block::Kind::Text) {
        Block b;
        b.kind = Block::Kind::Text;
        blocks_.push_back(std::move(b));
    }
    blocks_.back().text += v;
}

void OutputStream::emit_reasoning(const std::string& s) {
    if (s.empty()) return;
    const std::string v = json::sanitize_utf8(s);
    reasoning_ += v;
    pending_.reasoning += v;
    push_piece(Piece::Kind::Reasoning, -1, v);
    if (blocks_.empty() || blocks_.back().kind != Block::Kind::Reasoning) {
        Block b;
        b.kind = Block::Kind::Reasoning;
        blocks_.push_back(std::move(b));
    }
    blocks_.back().text += v;
}

void OutputStream::close_content_run() {
    const std::string tail = ca_.flush();
    emit_content(stop_.push(tail));
    if (!stop_.hit()) emit_content(stop_.flush());
}

bool OutputStream::content_bytes(const std::string& b) {
    emit_content(stop_.push(ca_.push(b)));
    return stop_.hit();
}

// ---- tool calls --------------------------------------------------------------------
static std::string trim_ws(const std::string& s) {
    size_t a = 0, e = s.size();
    while (a < e && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (e > a && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(a, e - a);
}

void OutputStream::begin_call() {
    tstate_ = TState::Name;
    name_.clear();
    na_.flush();
    aa_.flush();
    started_ = false;
    args_any_ = false;
    jend_ = JsonEnd();
    ++ncalls_;
}

void OutputStream::start_args() {
    name_ += na_.flush();
    const std::string name = trim_ws(json::sanitize_utf8(name_));
    started_ = true;
    tstate_ = TState::Args;
    jend_ = JsonEnd();
    push_piece(Piece::Kind::ToolStart, ncalls_ - 1, name);
    Block b;
    b.kind = Block::Kind::Tool;
    b.name = name;
    blocks_.push_back(std::move(b));
}

void OutputStream::args_text(const std::string& s) {
    if (s.empty()) return;
    const std::string v = json::sanitize_utf8(s);
    for (char c : v)
        if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r')) {
            args_any_ = true;
            break;
        }
    push_piece(Piece::Kind::ToolArgs, ncalls_ - 1, v);
    blocks_.back().args += v;
}

void OutputStream::end_call() {
    if (tstate_ == TState::None) return;
    if (!started_) start_args();   // [TOOL_CALLS] name without [ARGS]
    if (tstate_ == TState::Args) args_text(aa_.flush());
    if (!args_any_) args_text("{}");
    push_piece(Piece::Kind::ToolEnd, ncalls_ - 1, "");
    tstate_ = TState::None;
}

void OutputStream::call_bytes(const std::string& b) {
    if (tstate_ == TState::Name) {
        name_ += na_.push(b);
        return;
    }
    std::string rest;
    if (tstate_ == TState::Args) {
        const std::string s = aa_.push(b);
        const size_t n = jend_.feed(s);
        args_text(s.substr(0, n));
        if (!jend_.done()) return;
        tstate_ = TState::After;                 // the arguments value is complete
        rest = s.substr(n) + aa_.flush();
    } else {
        rest = b;                                // After
    }
    size_t i = 0;
    while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t' || rest[i] == '\n' || rest[i] == '\r')) ++i;
    if (i == rest.size()) return;                // whitespace after the arguments: dropped
    end_call();                                  // other text: content again
    content_bytes(rest.substr(i));
}

bool OutputStream::feed(int32_t id) {
    if (stop_.hit()) return true;
    ++tokens_;
    if (tools_on() && id == ids_.tool_calls) {
        if (in_reasoning_) {
            emit_reasoning(ra_.flush());
            in_reasoning_ = false;
        } else if (tstate_ == TState::None) {
            close_content_run();
            if (stop_.hit()) return true;
        }
        end_call();
        begin_call();
        return false;
    }
    if (mode_ == Mode::Chat && id == ids_.think) {
        ++reasoning_tokens_;
        if (tstate_ != TState::None) end_call();
        else if (!in_reasoning_) close_content_run();
        if (stop_.hit()) return true;
        in_reasoning_ = true;
        saw_think_ = true;
        return false;
    }
    if (mode_ == Mode::Chat && id == ids_.end_think) {
        if (in_reasoning_) {
            ++reasoning_tokens_;
            emit_reasoning(ra_.flush());
            in_reasoning_ = false;
        }
        return false;
    }
    if (in_reasoning_) ++reasoning_tokens_;
    if (tools_on() && id == ids_.args && tstate_ == TState::Name) {
        start_args();
        return false;
    }
    if (ctl_ && ctl_(id)) return false;   // other control specials: hidden
    const std::string b = bytes_ ? bytes_(id) : std::string();
    if (in_reasoning_) {
        emit_reasoning(ra_.push(b));
        return false;
    }
    if (tstate_ != TState::None) {
        call_bytes(b);
        return stop_.hit();
    }
    return content_bytes(b);
}

void OutputStream::finish() {
    if (in_reasoning_) emit_reasoning(ra_.flush());
    if (tstate_ != TState::None) end_call();
    if (!stop_.hit()) close_content_run();
}

OutputStream::Delta OutputStream::take() {
    Delta d;
    std::swap(d, pending_);
    return d;
}

// ---- splice ------------------------------------------------------------------------
namespace {
bool same_chunk(const chat::Chunk& a, const chat::Chunk& b) {
    return a.kind == b.kind && a.text == b.text && a.closed == b.closed && a.width == b.width && a.height == b.height;
}
}  // namespace

bool same_message(const chat::Message& a, const chat::Message& b) {
    if (a.role != b.role || a.prefix != b.prefix || a.tool_call_id != b.tool_call_id) return false;
    if (a.content.size() != b.content.size() || a.tool_calls.size() != b.tool_calls.size()) return false;
    for (size_t i = 0; i < a.content.size(); ++i)
        if (!same_chunk(a.content[i], b.content[i])) return false;
    for (size_t i = 0; i < a.tool_calls.size(); ++i) {
        const chat::ToolCall& x = a.tool_calls[i];
        const chat::ToolCall& y = b.tool_calls[i];
        if (x.id != y.id || x.name != y.name || x.arguments_json != y.arguments_json) return false;
    }
    return true;
}

int match_last_turn(const std::vector<chat::Message>& msgs, const std::string& effort, const std::string& json_schema,
                    const TurnRecord& rec, const std::string& tools_json) {
    if (!rec.valid || rec.prompt.empty() || rec.gen.empty() || rec.msgs.empty()) return -1;
    if (effort != rec.effort || json_schema != rec.json_schema || tools_json != rec.tools_json) return -1;
    const size_t k = rec.msgs.size();
    if (msgs.size() <= k + 1) return -1;   // the turn plus at least one new message
    for (size_t i = 0; i < k; ++i)
        if (!same_message(msgs[i], rec.msgs[i])) return -1;
    const chat::Message& m = msgs[k];
    if (m.role != chat::Role::Assistant || m.prefix) return -1;
    if (msgs[k + 1].role == chat::Role::Assistant) return -1;   // the template would merge it into msgs[k]
    if (m.tool_calls.size() != rec.tool_calls.size()) return -1;
    for (size_t i = 0; i < m.tool_calls.size(); ++i)
        if (m.tool_calls[i].name != rec.tool_calls[i].name || m.tool_calls[i].arguments_json != rec.tool_calls[i].arguments_json)
            return -1;
    std::string text, think;
    bool thinks = false;
    for (const chat::Chunk& c : m.content) {
        if (c.kind == chat::Chunk::Kind::Text) {
            text += c.text;
        } else if (c.kind == chat::Chunk::Kind::Think) {
            think += c.text;
            thinks = true;
        } else {
            return -1;   // an image
        }
    }
    // the server's own reasoning echoed back unchanged (one or several thinking blocks) is still the
    // server's; any other client-supplied reasoning is honoured (plain encoding)
    if (thinks && (!rec.has_think || think != rec.reasoning)) return -1;
    if (trim_ws(text) != trim_ws(rec.content)) return -1;
    return int(k);
}

bool splice_ids(const std::vector<int32_t>& head_ids, const std::vector<int32_t>& full_ids, const TurnRecord& rec,
                int32_t eos, std::vector<int32_t>* out) {
    const size_t h = head_ids.size();
    if (full_ids.size() <= h || !std::equal(head_ids.begin(), head_ids.end(), full_ids.begin())) return false;
    size_t e = h;
    while (e < full_ids.size() && full_ids[e] != eos) ++e;
    if (e == full_ids.size()) return false;   // the assistant turn is not closed by </s>
    std::vector<int32_t> ids(rec.prompt);
    ids.insert(ids.end(), rec.gen.begin(), rec.gen.end());
    ids.insert(ids.end(), full_ids.begin() + std::ptrdiff_t(e), full_ids.end());
    out->swap(ids);
    return true;
}

}  // namespace server
}  // namespace nemo
