#include "core/chat_template.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace nemo {
namespace chat {

ChatTemplate::ChatTemplate(const NemoTokenizer& tok, TemplateConfig cfg) : tok_(tok), cfg_(std::move(cfg)) {
    if (!cfg_.default_reasoning_effort.empty() && !cfg_.allowed_reasoning_efforts.empty() &&
        std::find(cfg_.allowed_reasoning_efforts.begin(), cfg_.allowed_reasoning_efforts.end(),
                  cfg_.default_reasoning_effort) == cfg_.allowed_reasoning_efforts.end())
        throw std::invalid_argument("chat: default reasoning_effort not in the allowed values");
}

uint32_t ChatTemplate::sp(const char* name) const {
    uint32_t id = 0;
    if (!tok_.special_id(name, &id)) throw std::runtime_error(std::string("chat: tokenizer has no special token ") + name);
    return id;
}

void ChatTemplate::encode_text(const std::string& s, std::vector<uint32_t>& out) const {
    if (s.empty()) return;
    const std::vector<uint32_t> ids = tok_.encode(s, false);
    out.insert(out.end(), ids.begin(), ids.end());
}

void ChatTemplate::image_grid(const ImageConfig& c, int w, int h, int* wt, int* ht, int* rw, int* rh) {
    if (w <= 0 || h <= 0) throw std::invalid_argument("chat: image size must be positive");
    double fw = w, fh = h;
    const double ratio = std::max(fh / c.max_image_size, fw / c.max_image_size);
    if (ratio > 1) {
        // Python round(): half-to-even (std::nearbyint under the default rounding mode).
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    const int step = c.patch_size * c.spatial_merge_size;
    *wt = (int(fw) - 1) / step + 1;
    *ht = (int(fh) - 1) / step + 1;
    if (rw) *rw = *wt * step;
    if (rh) *rh = *ht * step;
}

// MC normalize.py:34-94 (_aggregate_content_chunks_impl): text from different messages is
// joined with "\n\n", adjacent text chunks within one message with "" (V15), non-text
// chunks break the text run. Empty text is skipped.
static std::vector<Chunk> aggregate(const std::vector<const Message*>& msgs) {
    std::vector<Chunk> out;
    std::string cur;
    bool have = false;
    for (const Message* m : msgs) {
        bool new_msg = have;
        for (const Chunk& c : m->content) {
            if (c.kind == Chunk::Kind::Text) {
                if (c.text.empty()) continue;
                if (have) cur += new_msg ? "\n\n" : "";
                cur += c.text;
                have = true;
                new_msg = false;
            } else {
                if (have) { out.push_back(Chunk::text_(cur)); cur.clear(); have = false; }
                out.push_back(c);
            }
        }
    }
    if (have) out.push_back(Chunk::text_(cur));
    return out;
}

std::vector<Message> ChatTemplate::normalize(const std::vector<Message>& in) const {
    std::vector<Message> out;
    std::vector<std::string> latest_call_ids;
    size_t i = 0;
    while (i < in.size()) {
        size_t j = i;
        while (j < in.size() && in[j].role == in[i].role) ++j;
        const Role role = in[i].role;
        if (role == Role::System) {
            for (size_t k = i; k < j; ++k) {          // never merged (normalize.py:512-523)
                Message m;
                m.role = Role::System;
                m.content = aggregate({&in[k]});
                out.push_back(m);
            }
        } else if (role == Role::Tool) {
            std::vector<Message> tools;
            for (size_t k = i; k < j; ++k) {
                Message m = in[k];
                m.content = aggregate({&in[k]});
                tools.push_back(m);
            }
            // normalize.py:593-602: order by the preceding assistant's tool-call order, then
            // by result order.
            std::map<std::string, size_t> call_idx, res_idx;
            for (size_t k = 0; k < latest_call_ids.size(); ++k) call_idx.emplace(latest_call_ids[k], k);
            for (size_t k = 0; k < tools.size(); ++k) res_idx.emplace(tools[k].tool_call_id, k);
            std::stable_sort(tools.begin(), tools.end(), [&](const Message& a, const Message& b) {
                auto key = [&](const Message& m) {
                    auto it = call_idx.find(m.tool_call_id);
                    return std::make_pair(it == call_idx.end() ? std::numeric_limits<size_t>::max() : it->second,
                                          res_idx[m.tool_call_id]);
                };
                return key(a) < key(b);
            });
            out.insert(out.end(), tools.begin(), tools.end());
            latest_call_ids.clear();
        } else {
            std::vector<const Message*> group;
            Message m;
            m.role = role;
            for (size_t k = i; k < j; ++k) {
                group.push_back(&in[k]);
                m.tool_calls.insert(m.tool_calls.end(), in[k].tool_calls.begin(), in[k].tool_calls.end());
                m.prefix = m.prefix || in[k].prefix;
            }
            m.content = aggregate(group);
            if (role == Role::Assistant)
                for (const ToolCall& tc : m.tool_calls) latest_call_ids.push_back(tc.id);
            out.push_back(m);
        }
        i = j;
    }
    return out;
}

std::string ChatTemplate::settings_json(const Request& r) const {
    const std::string effort = r.reasoning_effort.empty() ? cfg_.default_reasoning_effort : r.reasoning_effort;
    if (!r.reasoning_effort.empty() && !cfg_.allowed_reasoning_efforts.empty() &&
        std::find(cfg_.allowed_reasoning_efforts.begin(), cfg_.allowed_reasoning_efforts.end(), effort) ==
            cfg_.allowed_reasoning_efforts.end())
        throw std::invalid_argument("chat: reasoning_effort '" + effort + "' not allowed by model_settings_builder");
    // top-level keys sorted: json_schema < reasoning_effort (instruct.py:1529-1532)
    std::string body;
    if (!r.json_schema.empty()) body += "\"json_schema\": " + r.json_schema;
    if (!effort.empty()) body += std::string(body.empty() ? "" : ", ") + "\"reasoning_effort\": \"" + effort + "\"";
    return body.empty() ? std::string() : "{" + body + "}";
}

void ChatTemplate::encode_chunks(std::vector<Chunk> content, bool img_first, Encoded& e) const {
    // instruct.py:843-852 _maybe_put_image_first
    if (img_first && content.size() >= 2 && content.back().kind == Chunk::Kind::Image &&
        std::all_of(content.begin(), content.end() - 1, [](const Chunk& c) { return c.kind == Chunk::Kind::Text; }))
        std::rotate(content.begin(), content.end() - 1, content.end());
    for (const Chunk& c : content) {
        switch (c.kind) {
            case Chunk::Kind::Text: encode_text(c.text, e.ids); break;
            case Chunk::Kind::Think:
                e.ids.push_back(sp("[THINK]"));
                encode_text(c.text, e.ids);
                if (c.closed) e.ids.push_back(sp("[/THINK]"));
                break;
            case Chunk::Kind::Image: {
                ImagePlacement pl;
                image_grid(cfg_.image, c.width, c.height, &pl.width_tokens, &pl.height_tokens, &pl.resized_width, &pl.resized_height);
                pl.offset = e.ids.size();
                const uint32_t img = sp("[IMG]"), brk = sp("[IMG_BREAK]");
                for (int y = 0; y < pl.height_tokens; ++y) {
                    for (int x = 0; x < pl.width_tokens; ++x) e.ids.push_back(img);
                    e.ids.push_back(brk);
                }
                e.ids.back() = sp("[IMG_END]");
                e.images.push_back(pl);
                break;
            }
        }
    }
}

Encoded ChatTemplate::encode(const Request& r, bool generation) const {
    const std::vector<Message> msgs = normalize(r.messages);
    if (msgs.empty()) throw std::invalid_argument("chat: empty conversation");
    if (generation) {
        const Message& last = msgs.back();
        if (!(last.role == Role::User || last.role == Role::Tool || (last.role == Role::Assistant && last.prefix)))
            throw std::invalid_argument("chat: for generation the last message must be user/tool or an assistant prefix");
    }
    Encoded e;
    e.ids.push_back(tok_.bos_id());
    bool first_user = true;
    for (const Message& m : msgs) {
        switch (m.role) {
            case Role::System:
                for (const Chunk& c : m.content)
                    if (c.kind != Chunk::Kind::Text) throw std::invalid_argument("chat: system messages take text only");
                e.ids.push_back(sp("[SYSTEM_PROMPT]"));
                encode_chunks(m.content, true, e);
                e.ids.push_back(sp("[/SYSTEM_PROMPT]"));
                break;
            case Role::User:
                if (first_user) {
                    if (!r.tools_json.empty()) {
                        e.ids.push_back(sp("[AVAILABLE_TOOLS]"));
                        encode_text(r.tools_json, e.ids);
                        e.ids.push_back(sp("[/AVAILABLE_TOOLS]"));
                    }
                    const std::string s = settings_json(r);
                    if (!s.empty()) {
                        e.ids.push_back(sp("[MODEL_SETTINGS]"));
                        encode_text(s, e.ids);
                        e.ids.push_back(sp("[/MODEL_SETTINGS]"));
                    }
                    first_user = false;
                }
                for (const Chunk& c : m.content)
                    if (c.kind == Chunk::Kind::Think) throw std::invalid_argument("chat: think chunks are assistant-only");
                e.ids.push_back(sp("[INST]"));
                encode_chunks(m.content, true, e);
                e.ids.push_back(sp("[/INST]"));
                break;
            case Role::Assistant: {
                if (m.content.empty() && m.tool_calls.empty())
                    throw std::invalid_argument("chat: assistant message needs content or tool calls");
                std::vector<Chunk> content = m.content;
                for (const Chunk& c : content)
                    if (c.kind == Chunk::Kind::Image) throw std::invalid_argument("chat: assistant messages cannot contain images");
                // instruct.py:640: a prefix (string content) loses its trailing spaces only.
                if (m.prefix && content.size() == 1 && content[0].kind == Chunk::Kind::Text) {
                    std::string& t = content[0].text;
                    while (!t.empty() && t.back() == ' ') t.pop_back();
                }
                encode_chunks(content, true, e);
                for (const ToolCall& tc : m.tool_calls) {
                    e.ids.push_back(sp("[TOOL_CALLS]"));
                    encode_text(tc.name, e.ids);
                    e.ids.push_back(sp("[ARGS]"));
                    encode_text(tc.arguments_json.empty() ? "{}" : tc.arguments_json, e.ids);
                }
                if (!m.prefix) e.ids.push_back(tok_.eos_id());
                break;
            }
            case Role::Tool:
                e.ids.push_back(sp("[TOOL_RESULTS]"));
                encode_chunks(m.content, true, e);
                e.ids.push_back(sp("[/TOOL_RESULTS]"));
                break;
        }
    }
    return e;
}

std::string ChatTemplate::render(const std::vector<uint32_t>& ids) const { return tok_.decode(ids, /*keep_special=*/true); }

}  // namespace chat
}  // namespace nemo
