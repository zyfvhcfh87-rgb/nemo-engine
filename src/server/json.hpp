// Full JSON for the HTTP server (src/core/json_min.hpp only covers the manifest subset).
//
// Parse (RFC 8259, strict): UTF-8 validated (invalid bytes -> error), \uXXXX escapes with
// surrogate pairs (a lone surrogate decodes to U+FFFD), control characters must be escaped,
// numbers per the JSON grammar (integers that fit int64 stay exact, everything else is a
// double), nesting depth capped (default 64: design §8), no trailing garbage, duplicate keys
// keep the LAST value on lookup (Python json.loads semantics) while members() keeps all.
//
// Serialize: dump() is compact (",", ":"), raw UTF-8 out (ensure_ascii = false), invalid
// UTF-8 inside strings replaced by U+FFFD so the output is always valid JSON. dump_python()
// is Python's json.dumps(v, ensure_ascii=False) layout (", " / ": ", repr floats) -- the
// form the chat template expects for json_schema, tools and tool-call arguments (pinned
// against mistral-common goldens: tests/test_serve.cpp test_pyjson / test_tool_goldens).
// It renders a value the way Python would after json.loads: duplicate object keys collapse
// like a dict (first position, last value) and an integer literal outside int64 (a Python
// int) is written back digit for digit (the parser keeps its literal next to the double).
// parse_python() is Python's json.loads: strict JSON plus the NaN / Infinity / -Infinity
// literals and numbers that overflow a double (-> +-Infinity), as Python accepts them.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nemo {
namespace json {

class Value {
public:
    enum class Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    using Member = std::pair<std::string, Value>;

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool v) : t_(Type::Bool), b_(v) {}
    Value(int v) : t_(Type::Int), i_(v) {}
    Value(int64_t v) : t_(Type::Int), i_(v) {}
    Value(uint64_t v);
    Value(double v) : t_(Type::Double), d_(v) {}
    Value(const char* s) : t_(Type::String), s_(s) {}
    Value(std::string s) : t_(Type::String), s_(std::move(s)) {}
    Value(std::string_view s) : t_(Type::String), s_(s) {}
    static Value array() { Value v; v.t_ = Type::Array; return v; }
    static Value object() { Value v; v.t_ = Type::Object; return v; }

    Type type() const { return t_; }
    bool is_null() const { return t_ == Type::Null; }
    bool is_bool() const { return t_ == Type::Bool; }
    bool is_int() const { return t_ == Type::Int; }
    bool is_number() const { return t_ == Type::Int || t_ == Type::Double; }
    bool is_string() const { return t_ == Type::String; }
    bool is_array() const { return t_ == Type::Array; }
    bool is_object() const { return t_ == Type::Object; }
    // An integral value: Int, or a Double with no fractional part inside the int64 range.
    bool is_integral() const;

    // The literal of an integer outside int64 (kept by the parser for dump_python), else "".
    const std::string& big_int_literal() const { return t_ == Type::Double ? s_ : kEmpty(); }
    static Value big_int(double d, std::string literal) { Value v(d); v.s_ = std::move(literal); return v; }

    bool as_bool() const { return b_; }
    int64_t as_int() const;          // Int, or an integral Double
    double as_number() const { return t_ == Type::Int ? double(i_) : d_; }
    const std::string& as_string() const { return s_; }

    const std::vector<Value>& items() const { return a_; }
    std::vector<Value>& items() { return a_; }
    const std::vector<Member>& members() const { return o_; }
    std::vector<Member>& members() { return o_; }
    size_t size() const { return t_ == Type::Array ? a_.size() : t_ == Type::Object ? o_.size() : 0; }

    // Object lookup (last duplicate wins); nullptr if absent or not an object.
    const Value* find(std::string_view key) const;
    Value* find(std::string_view key);
    // Object: replace the (last) member `key` or append it. Returns the stored value.
    Value& set(std::string key, Value v);
    bool erase(std::string_view key);
    // Array append. Returns the stored value.
    Value& push(Value v);

    bool operator==(const Value& o) const;
    bool operator!=(const Value& o) const { return !(*this == o); }

private:
    static const std::string& kEmpty() { static const std::string e; return e; }
    Type t_ = Type::Null;
    bool b_ = false;
    int64_t i_ = 0;
    double d_ = 0;
    std::string s_;
    std::vector<Value> a_;
    std::vector<Member> o_;
};

// Returns false with *err = "<message> at offset N" on malformed input.
bool parse(std::string_view text, Value* out, std::string* err = nullptr, int max_depth = 64);
// Python json.loads acceptance (see above); used for tool-call arguments.
bool parse_python(std::string_view text, Value* out, std::string* err = nullptr, int max_depth = 64);

std::string dump(const Value& v);
std::string dump_python(const Value& v);
// A JSON string literal (quotes included) of s; invalid UTF-8 -> U+FFFD.
std::string quote(std::string_view s);
// Appends quote(s) to out.
void quote_to(std::string& out, std::string_view s);
// Shortest decimal that round-trips the double (JSON form, e.g. 0.1, 1e-07, 100).
std::string number(double v);

// UTF-8 helpers (shared with the text stream).
bool valid_utf8(std::string_view s);
// s with every invalid byte sequence replaced by U+FFFD.
std::string sanitize_utf8(std::string_view s);
// Length of the complete UTF-8 sequence starting at lead byte c (1..4), 0 if c cannot start one.
int utf8_seq_len(unsigned char c);

}  // namespace json
}  // namespace nemo
