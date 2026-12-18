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
//                     With tool parsing on (the request has tools: SpecialIds.tool_calls/args
//                     set), [TOOL_CALLS] name [ARGS] arguments (repeated) are tool calls
//                     (design §5.4.5): [TOOL_CALLS] closes the reasoning / content run, the
//                     name is buffered until [ARGS], then the argument bytes stream as
//                     fragments. The arguments end at the next [TOOL_CALLS] / [THINK] / EOS,
//                     or where a balanced JSON object / array / string closes: whitespace
//                     after it is dropped and any other text is content again (text between
//                     tool calls is kept). A call without argument text gets "{}". Without
//                     tools the ids stay hidden control tokens (P1 behaviour).
//                     raw mode (/v1/completions): one channel, [THINK]/[/THINK] shown as text
//                     (they are not control tokens), control tokens dropped, stops on all text.
//                   Output text is valid UTF-8 (invalid bytes -> U+FFFD). EOS is the caller's.
//                   Deltas carry the per-channel text (reasoning / content, as in P1) and the
//                   ordered event sequence (seq: reasoning, content, tool start / args / end)
//                   the Anthropic framer needs; blocks() is the same in finished form.
//   TurnRecord + match_last_turn + splice_ids
//                   reasoning.history = splice (§10.3): the session remembers its last turn (the
//                   client's messages, template settings, the ids it prefilled, the ids it sampled,
//                   the visible text). When the next request is exactly that conversation plus the
//                   returned assistant text (without reasoning) plus new messages, the prompt is
//                   built as remembered prompt + sampled ids (reasoning included, token-exact: BPE
//                   re-encoding of generated text is not always the same ids) + the template's
//                   rendering of the rest. The prompt then strictly extends the cached prefix
//                   (reuse path A), turn after turn. Client-supplied reasoning is never replaced
//                   (reasoning the client echoes back unchanged -- an Anthropic thinking block,
//                   an OpenAI reasoning_content -- is the server's own and still matches); the
//                   turn's tool calls must come back with the same names and arguments (ids are
//                   not encoded) and the tool list must be the same; any mismatch falls back to
//                   the plain encoding (path B / C).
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
    int32_t tool_calls = -1, args = -1;   // [TOOL_CALLS] / [ARGS]: tool-call parsing when both >= 0
};

// Incremental end-of-value finder for streamed tool arguments: it only tracks strings and
// bracket depth (no validation). done() once a top-level object / array / string closes; a
// bare number or literal never completes (it runs to the next special token).
class JsonEnd {
public:
    // Consumes bytes up to and including the one that completes the value; returns how many.
    size_t feed(std::string_view bytes);
    bool done() const { return done_; }
    bool started() const { return started_; }

private:
    bool started_ = false, done_ = false, in_str_ = false, esc_ = false, scalar_ = false;
    int depth_ = 0;
};

class OutputStream {
public:
    enum class Mode { Chat, Raw };
    // One output event, in emission order.
    struct Piece {
        enum class Kind : uint8_t { Reasoning, Content, ToolStart, ToolArgs, ToolEnd };
        Kind kind = Kind::Content;
        int tool = -1;       // tool-call index (ToolStart / ToolArgs / ToolEnd)
        std::string text;    // text; the call's name (ToolStart); an argument fragment (ToolArgs)
    };
    struct Delta {
        std::string reasoning, content;   // per channel
        std::vector<Piece> seq;           // every event in order (reasoning, content, tool events)
        bool empty() const { return reasoning.empty() && content.empty() && seq.empty(); }
        size_t bytes() const;             // text volume (channel accounting)
        bool has_tools() const;
    };
    // The finished output in order: reasoning runs, text runs, tool calls.
    struct Block {
        enum class Kind : uint8_t { Reasoning, Text, Tool };
        Kind kind = Kind::Text;
        std::string text;                 // Reasoning / Text
        std::string name, args;           // Tool: name, raw argument text ("{}" when none)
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
    const std::vector<Block>& blocks() const { return blocks_; }
    int tool_calls() const { return ncalls_; }
    bool in_tool_call() const { return tstate_ != TState::None; }

private:
    enum class TState { None, Name, Args, After };
    void emit_content(const std::string& s);
    void emit_reasoning(const std::string& s);
    void close_content_run();   // flush content assembler + stop hold-back
    void push_piece(Piece::Kind k, int tool, const std::string& text);
    void begin_call();                     // [TOOL_CALLS]
    void start_args();                     // [ARGS]: the call's start event
    void call_bytes(const std::string& b); // bytes while in a call
    void args_text(const std::string& s);  // argument fragment (valid UTF-8)
    void end_call();                       // closes the open call (if any)
    bool tools_on() const { return mode_ == Mode::Chat && ids_.tool_calls >= 0 && ids_.args >= 0; }
    bool content_bytes(const std::string& b);   // content path (stop matching); true on a stop
    Mode mode_;
    SpecialIds ids_;
    BytesOf bytes_;
    IsControl ctl_;
    Utf8Assembler ca_, ra_, aa_, na_;
    StopMatcher stop_;
    bool in_reasoning_ = false, saw_think_ = false;
    int64_t tokens_ = 0, reasoning_tokens_ = 0;
    std::string content_, reasoning_;      // totals (what the client receives)
    Delta pending_;
    std::vector<Block> blocks_;
    // tool calls
    TState tstate_ = TState::None;
    int ncalls_ = 0;
    std::string name_;
    bool started_ = false;   // start event sent for the open call
    bool args_any_ = false;  // non-whitespace argument text seen
    JsonEnd jend_;
};

// ---- reasoning splice (reasoning.history = splice) ---------------------------------------
struct TurnRecord {
    bool valid = false;
    std::vector<chat::Message> msgs;   // the request's messages as the client sent them
    std::string effort, json_schema;   // its template settings
    std::string tools_json;            // its [AVAILABLE_TOOLS] payload ("" = none)
    std::vector<int32_t> prompt;       // the ids the server prefilled for it (itself possibly spliced)
    std::vector<int32_t> gen;          // the sampled ids (EOS excluded)
    bool has_think = false;            // gen carries [THINK]
    std::string reasoning;             // reasoning text as produced
    std::string content;               // visible text returned to the client
    std::vector<chat::ToolCall> tool_calls;   // the turn's calls: name + canonical (py) arguments
};

bool same_message(const chat::Message& a, const chat::Message& b);

// The index k of the assistant message that replays rec, or -1: msgs[0..k) equal rec.msgs
// exactly (structure + text), the same effort / json_schema / tools, msgs[k] is an assistant
// message (not a prefix) whose text equals rec.content (surrounding whitespace aside), whose
// tool calls equal rec.tool_calls (names + canonical arguments; ids are not encoded) and
// whose think chunk, if any, is the server's own reasoning (rec.reasoning, the turn had one),
// and at least one non-assistant message follows it (an assistant one would be merged into it).
int match_last_turn(const std::vector<chat::Message>& msgs, const std::string& effort, const std::string& json_schema,
                    const TurnRecord& rec, const std::string& tools_json = "");

// head_ids = encode(msgs[0..k)), full_ids = encode(msgs) (client view). The template encoding is
// prefix-stable here (settings live in the first user message; nothing follows the last
// [/INST]), so full_ids = head_ids + <assistant segment> + </s> + rest. Builds
// rec.prompt + rec.gen + (</s> + rest): the server's own ids for every earlier turn, its
// reasoning included. Returns false (no change) if the shapes do not line up.
bool splice_ids(const std::vector<int32_t>& head_ids, const std::vector<int32_t>& full_ids, const TurnRecord& rec,
                int32_t eos, std::vector<int32_t>* out);

}  // namespace server
}  // namespace nemo
