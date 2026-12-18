// Host-side text handling of generated tokens (design §5.4.5-7 and §10.3):
//
//   Utf8Assembler   token_bytes() can end mid-character: holds an incomplete trailing UTF-8
//                   sequence back until the next bytes complete it (flush() at the end).
//   StopMatcher     stop strings on decoded text: holds back the tail that is a proper prefix
//                   of a stop string (at most max(len(stop)) - 1 bytes, always at a character
//                   boundary) so a stop split across tokens is still found and text that cannot
//                   start a stop is not delayed; the stop text itself is never emitted.
//   OutputStream    the per-request state machine on sampled ids (specials looked up by name):
//                     chat mode: [THINK] -> reasoning channel, [/THINK] -> content channel,
//                     other control tokens dropped; stop strings apply to the content channel.
//                     raw mode (/v1/completions): one channel, [THINK]/[/THINK] shown as text
//                     (they are not control tokens), control tokens dropped, stops on all text.
//                   Output text is valid UTF-8 (invalid bytes -> U+FFFD). EOS is the caller's.
//   TurnRecord + match_last_turn + splice_ids
//                   reasoning.history = splice (§10.3): the session remembers its last turn (the
//                   client's messages, template settings, the ids it prefilled, the ids it sampled,
//                   the visible text). When the next request is exactly that conversation plus the
//                   returned assistant text (without reasoning) plus new messages, the prompt is
//                   built as remembered prompt + sampled ids (reasoning included, token-exact: BPE
//                   re-encoding of generated text is not always the same ids) + the template's
//                   rendering of the rest. The prompt then strictly extends the cached prefix
//                   (reuse path A), turn after turn. Client-supplied reasoning is never replaced;
//                   any mismatch falls back to the plain encoding (path B / C).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/chat_template.hpp"

namespace nemo {
namespace server {

// Trailing bytes of s that start a UTF-8 sequence not yet complete (0..3).
size_t utf8_incomplete_tail(std::string_view s);

class Utf8Assembler {
public:
    // Appends bytes; returns the longest prefix not ending in an incomplete sequence.
    std::string push(std::string_view bytes);
    // Whatever is still held (an incomplete fragment).
    std::string flush();
    bool empty() const { return pend_.empty(); }

private:
    std::string pend_;
};

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops = {});
    // Feeds complete UTF-8 text; returns the text that is safe to emit now. After a match,
    // hit() is true, the returned text ends right before the match and later pushes return "".
    std::string push(std::string_view text);
    // Releases the held-back tail (end of stream / channel switch); the matcher stays usable.
    std::string flush();
    bool hit() const { return hit_; }
    const std::string& matched() const { return matched_; }
    size_t hold() const { return hold_; }   // the bound: max(len(stop)) - 1

private:
    std::vector<std::string> stops_;
    size_t hold_ = 0;
    std::string buf_;
    bool hit_ = false;
    std::string matched_;
};

struct SpecialIds {
    int32_t think = -1, end_think = -1, eos = -1;
};

class OutputStream {
public:
    enum class Mode { Chat, Raw };
    struct Delta {
        std::string reasoning, content;
        bool empty() const { return reasoning.empty() && content.empty(); }
    };
    using BytesOf = std::function<std::string(int32_t)>;   // token bytes
    using IsControl = std::function<bool(int32_t)>;        // control special (hidden)
    OutputStream(Mode mode, SpecialIds ids, BytesOf bytes, IsControl is_control, std::vector<std::string> stops);

    // One sampled token that is not EOS. Returns true when a stop string matched (stop).
    bool feed(int32_t id);
    // End of generation (EOS / length / cancel): releases held bytes and the stop hold-back.
    void finish();
    // Text produced since the last take() (valid UTF-8).
    Delta take();

    int64_t tokens() const { return tokens_; }
    int64_t reasoning_tokens() const { return reasoning_tokens_; }
    const std::string& content() const { return content_; }
    const std::string& reasoning() const { return reasoning_; }
    bool saw_think() const { return saw_think_; }
    bool in_reasoning() const { return in_reasoning_; }
    bool stopped() const { return stop_.hit(); }
    const std::string& stop_matched() const { return stop_.matched(); }

private:
    void emit_content(const std::string& s);
    void emit_reasoning(const std::string& s);
    void close_content_run();   // flush content assembler + stop hold-back
    Mode mode_;
    SpecialIds ids_;
    BytesOf bytes_;
    IsControl ctl_;
    Utf8Assembler ca_, ra_;
    StopMatcher stop_;
    bool in_reasoning_ = false, saw_think_ = false;
    int64_t tokens_ = 0, reasoning_tokens_ = 0;
    std::string content_, reasoning_;      // totals (what the client receives)
    Delta pending_;
};

// ---- reasoning splice (reasoning.history = splice) ---------------------------------------
struct TurnRecord {
    bool valid = false;
    std::vector<chat::Message> msgs;   // the request's messages as the client sent them
    std::string effort, json_schema;   // its template settings
    std::vector<int32_t> prompt;       // the ids the server prefilled for it (itself possibly spliced)
    std::vector<int32_t> gen;          // the sampled ids (EOS excluded)
    bool has_think = false;            // gen carries [THINK]
    std::string reasoning;             // reasoning text as produced
    std::string content;               // visible text returned to the client
};

bool same_message(const chat::Message& a, const chat::Message& b);

// The index k of the assistant message that replays rec, or -1: msgs[0..k) equal rec.msgs
// exactly (structure + text), the same effort / json_schema, msgs[k] is a plain assistant
// message (text only: no think chunk, no tool calls, not a prefix) whose text equals
// rec.content, and at least one message follows it.
int match_last_turn(const std::vector<chat::Message>& msgs, const std::string& effort, const std::string& json_schema,
                    const TurnRecord& rec);

// head_ids = encode(msgs[0..k)), full_ids = encode(msgs) (client view). The template encoding is
// prefix-stable here (settings live in the first user message; nothing follows the last
// [/INST]), so full_ids = head_ids + <assistant segment> + </s> + rest. Builds
// rec.prompt + rec.gen + (</s> + rest): the server's own ids for every earlier turn, its
// reasoning included. Returns false (no change) if the shapes do not line up.
bool splice_ids(const std::vector<int32_t>& head_ids, const std::vector<int32_t>& full_ids, const TurnRecord& rec,
                int32_t eos, std::vector<int32_t>* out);

}  // namespace server
}  // namespace nemo
