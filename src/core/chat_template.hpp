// Mistral v5 (tekken "v15") chat template: messages -> token ids.
//
// Source of truth. The reference vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview
// @ 16916ca8) does no templating itself: vllm/tokenizers/mistral.py:8-33, 407-441 hands the
// request to mistral-common's encode_chat_completion, pinned at requirements/common.txt:38
// (mistral_common >= 2.0.0rc1). This file ports that encoder, mistral-common v2.0.0rc1
// @ c248fdd74e853aef67227b1e5c542168c2f6fb8a ("MC" below):
//   call chain   MC tokens/tokenizers/mistral.py:384-442 encode_chat_completion
//                -> MC protocol/instruct/normalize.py:610-688 InstructRequestNormalizerV15
//                -> MC tokens/tokenizers/instruct.py:1496-1546 InstructTokenizerV15
//                   (inherits V13 -> V11 -> V7 -> V3 -> V2)
//
// Layout (each rule cites MC):
//   <s>                         once, at the start                     instruct.py:90-96, 264
//   messages in original order (no hoisting of the system prompt)     instruct.py:225-255
//   system      [SYSTEM_PROMPT] text [/SYSTEM_PROMPT]; each system message is its own
//               block, never merged                                    instruct.py:1004-1020,
//                                                                     normalize.py:512-523
//   user        [AVAILABLE_TOOLS] json [/AVAILABLE_TOOLS]  (first user message, if tools)
//               [MODEL_SETTINGS]  json [/MODEL_SETTINGS]   (first user message, if any setting)
//               [INST] content [/INST]                                 instruct.py:542-575, 1405
//   assistant   [THINK] t [/THINK] (kept in history; no [/THINK] if !closed)  instruct.py:1467-1481
//               content, then per tool call [TOOL_CALLS] name [ARGS] json(args)  instruct.py:1425-1438
//               </s> unless prefix (continue_final_message)        instruct.py:1265-1294
//   tool        [TOOL_RESULTS] content [/TOOL_RESULTS] (no call id)   instruct.py:1440-1465
//   generation prompt: nothing is appended after the last [/INST]; the model emits
//               [THINK] itself                                         instruct.py:264-276
// Normalization (normalize.py:34-94, 375-419, 593-602, 623): consecutive user (or
//   assistant) messages merge, text from different messages joined with "\n\n", text
//   chunks within a message joined with "" (V15 _chunk_join_str); tool messages in a run
//   are re-sorted into the order of the preceding assistant tool calls.
// Model settings (instruct.py:1520-1539): json.dumps of the non-None settings with only
//   the top-level keys sorted ("json_schema" < "reasoning_effort"), Python default
//   separators (", " / ": "), ensure_ascii=False. Example:
//   [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]. The effort comes from
//   the request or the tokenizer's model_settings_builder default (always present for this
//   model: model_settings_builder.py:92-95, 195-202), so every request carries the block.
// Images (tokens/tokenizers/image.py:279-320): ratio = max(w, h) / max_image_size; if
//   ratio > 1, w = max(round(w/ratio), 1), h likewise (Python round: half-to-even). Grid
//   Wt = (w-1)//(patch*merge)+1, Ht likewise; tokens ([IMG]*Wt + [IMG_BREAK])*Ht with the
//   last token replaced by [IMG_END]: Ht*(Wt+1) tokens. A user content of text chunks
//   followed by ONE trailing image puts the image first (instruct.py:843-852).
//
// Special tokens are looked up BY NAME in the tokenizer (REPORT-tokenizer: <s>=1, </s>=2,
// [INST]=3, [/INST]=4, ..., [THINK]=34, [/THINK]=35); ranks of [MODEL_SETTINGS] etc. are
// whatever tekken.json says. A missing special token needed by a request throws.
//
// Not ported: audio chunks, the JSON re-serialization of user-supplied schemas/arguments
// (callers pass them already in Python json.dumps format), tool-call id validation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tokenizer/nemo_tokenizer.hpp"

namespace nemo {
namespace chat {

enum class Role { System, User, Assistant, Tool };

struct Chunk {
    enum class Kind { Text, Image, Think } kind = Kind::Text;
    std::string text;          // Text / Think
    int width = 0, height = 0; // Image, in pixels
    bool closed = true;        // Think: emit [/THINK]
    static Chunk text_(std::string t) { Chunk c; c.text = std::move(t); return c; }
    static Chunk image(int w, int h) { Chunk c; c.kind = Kind::Image; c.width = w; c.height = h; return c; }
    static Chunk think(std::string t, bool closed = true) { Chunk c; c.kind = Kind::Think; c.text = std::move(t); c.closed = closed; return c; }
};

struct ToolCall {
    std::string id;              // required by MC for ordering; not encoded
    std::string name;
    std::string arguments_json;  // already json.dumps-formatted; "" -> "{}"
};

struct Message {
    Role role = Role::User;
    std::vector<Chunk> content;
    std::vector<ToolCall> tool_calls;  // assistant
    std::string tool_call_id;          // tool
    bool prefix = false;               // assistant: continue_final_message (no </s>)
    static Message system(std::string t) { Message m; m.role = Role::System; m.content.push_back(Chunk::text_(std::move(t))); return m; }
    static Message user(std::string t) { Message m; m.role = Role::User; m.content.push_back(Chunk::text_(std::move(t))); return m; }
    static Message assistant(std::string t) { Message m; m.role = Role::Assistant; if (!t.empty()) m.content.push_back(Chunk::text_(std::move(t))); return m; }
    static Message tool(std::string id, std::string t) { Message m; m.role = Role::Tool; m.tool_call_id = std::move(id); m.content.push_back(Chunk::text_(std::move(t))); return m; }
};

struct ImageConfig {           // tekken.json "image" (REPORT-tokenizer section 1: patch 14, max 1540, merge 2)
    int patch_size = 14;
    int max_image_size = 1540;
    int spatial_merge_size = 2;
};

struct TemplateConfig {
    ImageConfig image;
    // tekken.json model_settings_builder.reasoning_effort: default + allowed values
    // (REPORT-tokenizer: enum low/high/max). Empty default = no settings block unless the
    // request sets one.
    std::string default_reasoning_effort;
    std::vector<std::string> allowed_reasoning_efforts;
};

struct Request {
    std::vector<Message> messages;
    std::string tools_json;          // json.dumps([...tools]) or "" for none
    std::string reasoning_effort;    // "" -> TemplateConfig default
    std::string json_schema;         // json.dumps(schema) or ""
};

struct ImagePlacement {
    size_t offset = 0;               // index of the first [IMG] token in ids
    int width_tokens = 0, height_tokens = 0;
    int resized_width = 0, resized_height = 0;  // pixels the vision encoder must receive
};

struct Encoded {
    std::vector<uint32_t> ids;
    std::vector<ImagePlacement> images;
};

class ChatTemplate {
public:
    ChatTemplate(const NemoTokenizer& tok, TemplateConfig cfg);
    // generation=true enforces the serving rule (MC validator.py:460-492): the last message
    // is user or tool, or an assistant prefix.
    Encoded encode(const Request& r, bool generation = true) const;
    // ids -> text with special tokens spelled out (debugging / golden strings).
    std::string render(const std::vector<uint32_t>& ids) const;
    // The [MODEL_SETTINGS] JSON payload for a request ("" if no settings).
    std::string settings_json(const Request& r) const;
    // Image token grid (Wt, Ht) and resized pixel size, per MC image.py:279-320.
    static void image_grid(const ImageConfig& c, int w, int h, int* wt, int* ht, int* rw, int* rh);
    // Normalized messages (merging + tool reordering), exposed for tests.
    std::vector<Message> normalize(const std::vector<Message>& in) const;

private:
    uint32_t sp(const char* name) const;
    void encode_text(const std::string& s, std::vector<uint32_t>& out) const;
    void encode_chunks(std::vector<Chunk> content, bool img_first, Encoded& e) const;
    const NemoTokenizer& tok_;
    TemplateConfig cfg_;
};

}  // namespace chat
}  // namespace nemo
