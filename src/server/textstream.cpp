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

// ---- OutputStream ------------------------------------------------------------------
OutputStream::OutputStream(Mode mode, SpecialIds ids, BytesOf bytes, IsControl is_control, std::vector<std::string> stops)
    : mode_(mode), ids_(ids), bytes_(std::move(bytes)), ctl_(std::move(is_control)), stop_(std::move(stops)) {}

void OutputStream::emit_content(const std::string& s) {
    if (s.empty()) return;
    const std::string v = json::sanitize_utf8(s);
    content_ += v;
    pending_.content += v;
}

void OutputStream::emit_reasoning(const std::string& s) {
    if (s.empty()) return;
    const std::string v = json::sanitize_utf8(s);
    reasoning_ += v;
    pending_.reasoning += v;
}

void OutputStream::close_content_run() {
    const std::string tail = ca_.flush();
    emit_content(stop_.push(tail));
    if (!stop_.hit()) emit_content(stop_.flush());
}

bool OutputStream::feed(int32_t id) {
    if (stop_.hit()) return true;
    ++tokens_;
    if (mode_ == Mode::Chat && id == ids_.think) {
        ++reasoning_tokens_;
        if (!in_reasoning_) close_content_run();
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
    if (ctl_ && ctl_(id)) return false;   // other control specials: hidden
    const std::string b = bytes_ ? bytes_(id) : std::string();
    if (in_reasoning_) {
        emit_reasoning(ra_.push(b));
        return false;
    }
    emit_content(stop_.push(ca_.push(b)));
    return stop_.hit();
}

void OutputStream::finish() {
    if (in_reasoning_) emit_reasoning(ra_.flush());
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
                    const TurnRecord& rec) {
    if (!rec.valid || rec.prompt.empty() || rec.gen.empty() || rec.msgs.empty()) return -1;
    if (effort != rec.effort || json_schema != rec.json_schema) return -1;
    const size_t k = rec.msgs.size();
    if (msgs.size() <= k + 1) return -1;   // the turn plus at least one new message
    for (size_t i = 0; i < k; ++i)
        if (!same_message(msgs[i], rec.msgs[i])) return -1;
    const chat::Message& m = msgs[k];
    if (m.role != chat::Role::Assistant || m.prefix || !m.tool_calls.empty()) return -1;
    std::string text;
    for (const chat::Chunk& c : m.content) {
        if (c.kind != chat::Chunk::Kind::Text) return -1;   // client-supplied reasoning (or an image): honour it
        text += c.text;
    }
    if (text != rec.content) return -1;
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
