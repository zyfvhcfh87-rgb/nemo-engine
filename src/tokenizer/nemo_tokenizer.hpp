// n4-v6 ("tekken") tokenizer for Mistral 5 Nano / NemoChonk-Nano-95B-A7B.
//
// C++17, std-only. Loads tekken.json at runtime. Behaviour matches
// mistral-common's Tekkenizer (tiktoken under the hood):
//   * id space: [0, n_special) special/control tokens, then vocab rank r -> id
//     r + n_special.  vocab_size() == 262144 for n4-v6.
//   * encode: pre-tokenize with config.pattern (hand-compiled matcher, see
//     .cpp), then per piece: whole-piece lookup, else tiktoken byte-pair merge.
//   * special-token strings appearing in input text are encoded as plain text
//     (mistral-common builds its tiktoken Encoding with special_tokens={}).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nemo {

class NemoTokenizer {
public:
    // Throws std::runtime_error on I/O / format errors, or if config.pattern is
    // not the pattern the built-in pre-tokenizer implements.
    explicit NemoTokenizer(const std::string& tekken_json_path);

    // UTF-8 text -> token ids. add_special prepends <s> (BOS), the usual prompt
    // prefix. Invalid UTF-8 is tolerated: each bad byte is its own "other"
    // (non-letter, non-digit, non-space) character, so round-trip still holds.
    std::vector<uint32_t> encode(std::string_view text, bool add_special = false) const;

    // ids -> raw bytes (std::string, not validated as UTF-8: a token sequence cut
    // mid-character yields partial UTF-8). Special ids are dropped unless
    // keep_special, in which case their literal string ("[INST]") is emitted.
    // Throws std::out_of_range for id >= vocab_size().
    std::string decode(const std::vector<uint32_t>& ids, bool keep_special = false) const;

    // Bytes of a single token (special tokens: their literal string).
    std::string token_bytes(uint32_t id) const;

    uint32_t vocab_size() const { return n_special_ + n_vocab_; }
    uint32_t num_special_tokens() const { return n_special_; }
    bool is_special(uint32_t id) const { return id < n_special_; }
    bool is_control(uint32_t id) const { return id < n_special_ && special_is_control_[id]; }

    // Special token ids (looked up by name in the file; -1 cast if absent).
    uint32_t unk_id() const { return unk_id_; }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    uint32_t pad_id() const { return pad_id_; }
    // Any special token by literal, e.g. "[INST]", "[THINK]". Returns false if absent.
    bool special_id(std::string_view name, uint32_t* out) const;
    const std::vector<std::string>& special_tokens() const { return special_str_; }

    // Exposed for testing/diagnostics: the pre-tokenizer split, as byte ranges.
    std::vector<std::string_view> pretokenize(std::string_view text) const;

private:
    void bpe_piece(std::string_view piece, std::vector<uint32_t>& out) const;
    bool rank_of(std::string_view bytes, uint32_t* rank) const;

    uint32_t n_special_ = 0;
    uint32_t n_vocab_ = 0;  // number of non-special (rank) tokens
    std::string blob_;              // all vocab token bytes, concatenated
    std::vector<uint32_t> offs_;    // rank r -> blob_[offs_[r], offs_[r+1])
    std::unordered_map<std::string_view, uint32_t> rank_;  // views into blob_
    std::vector<std::string> special_str_;
    std::vector<bool> special_is_control_;
    std::unordered_map<std::string, uint32_t> special_ids_;
    uint32_t unk_id_ = UINT32_MAX, bos_id_ = UINT32_MAX, eos_id_ = UINT32_MAX, pad_id_ = UINT32_MAX;
};

}  // namespace nemo
