#include "server/json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace nemo {
namespace json {

// ---- Value -------------------------------------------------------------------------
Value::Value(uint64_t v) {
    if (v <= uint64_t(std::numeric_limits<int64_t>::max())) {
        t_ = Type::Int;
        i_ = int64_t(v);
    } else {
        t_ = Type::Double;
        d_ = double(v);
    }
}

bool Value::is_integral() const {
    if (t_ == Type::Int) return true;
    if (t_ != Type::Double || !std::isfinite(d_)) return false;
    return std::floor(d_) == d_ && d_ >= -9.2233720368547758e18 && d_ < 9.2233720368547758e18;
}

int64_t Value::as_int() const {
    if (t_ == Type::Int) return i_;
    if (is_integral()) return int64_t(d_);
    return 0;
}

const Value* Value::find(std::string_view key) const {
    if (t_ != Type::Object) return nullptr;
    for (size_t i = o_.size(); i-- > 0;)
        if (o_[i].first == key) return &o_[i].second;
    return nullptr;
}

Value* Value::find(std::string_view key) {
    return const_cast<Value*>(static_cast<const Value*>(this)->find(key));
}

Value& Value::set(std::string key, Value v) {
    if (t_ != Type::Object) {
        *this = object();
    }
    for (size_t i = o_.size(); i-- > 0;)
        if (o_[i].first == key) {
            o_[i].second = std::move(v);
            return o_[i].second;
        }
    o_.emplace_back(std::move(key), std::move(v));
    return o_.back().second;
}

bool Value::erase(std::string_view key) {
    if (t_ != Type::Object) return false;
    bool any = false;
    for (size_t i = o_.size(); i-- > 0;)
        if (o_[i].first == key) {
            o_.erase(o_.begin() + std::ptrdiff_t(i));
            any = true;
        }
    return any;
}

Value& Value::push(Value v) {
    if (t_ != Type::Array) *this = array();
    a_.push_back(std::move(v));
    return a_.back();
}

bool Value::operator==(const Value& o) const {
    if (is_number() && o.is_number()) {
        if (t_ == Type::Int && o.t_ == Type::Int) return i_ == o.i_;
        return as_number() == o.as_number();
    }
    if (t_ != o.t_) return false;
    switch (t_) {
        case Type::Null: return true;
        case Type::Bool: return b_ == o.b_;
        case Type::String: return s_ == o.s_;
        case Type::Array: return a_ == o.a_;
        case Type::Object: return o_ == o.o_;
        default: return false;
    }
}

// ---- UTF-8 -------------------------------------------------------------------------
int utf8_seq_len(unsigned char c) {
    if (c < 0x80) return 1;
    if (c >= 0xC2 && c <= 0xDF) return 2;
    if (c >= 0xE0 && c <= 0xEF) return 3;
    if (c >= 0xF0 && c <= 0xF4) return 4;
    return 0;
}

// Length of the valid UTF-8 sequence at s[i] (RFC 3629: no overlongs, no surrogates,
// <= U+10FFFF), or 0 if the bytes there are not a complete valid sequence.
static size_t valid_seq_at(std::string_view s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const int n = utf8_seq_len(c);
    if (n == 0 || i + size_t(n) > s.size()) return 0;
    if (n == 1) return 1;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    unsigned char lo = 0x80, hi = 0xBF;
    if (c == 0xE0) lo = 0xA0;
    else if (c == 0xED) hi = 0x9F;
    else if (c == 0xF0) lo = 0x90;
    else if (c == 0xF4) hi = 0x8F;
    if (c1 < lo || c1 > hi) return 0;
    for (int k = 2; k < n; ++k) {
        const unsigned char ck = static_cast<unsigned char>(s[i + size_t(k)]);
        if (ck < 0x80 || ck > 0xBF) return 0;
    }
    return size_t(n);
}

// Length of the maximal subpart of an ill-formed sequence at s[i] (Unicode 15 §3.9, the
// WHATWG decoder / Python 'replace' behaviour: one U+FFFD per maximal subpart): a valid lead
// byte followed by the continuation bytes that still fit its ranges; >= 1.
static size_t bad_subpart_at(std::string_view s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const int n = utf8_seq_len(c);
    if (n <= 1) return 1;
    size_t k = 1;
    unsigned char lo = 0x80, hi = 0xBF;
    if (c == 0xE0) lo = 0xA0;
    else if (c == 0xED) hi = 0x9F;
    else if (c == 0xF0) lo = 0x90;
    else if (c == 0xF4) hi = 0x8F;
    while (k < size_t(n) && i + k < s.size()) {
        const unsigned char ck = static_cast<unsigned char>(s[i + k]);
        if (ck < lo || ck > hi) break;
        lo = 0x80;
        hi = 0xBF;
        ++k;
    }
    return k;
}

bool valid_utf8(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        const size_t n = valid_seq_at(s, i);
        if (!n) return false;
        i += n;
    }
    return true;
}

static const char kReplacement[] = "\xEF\xBF\xBD";

std::string sanitize_utf8(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const size_t n = valid_seq_at(s, i);
        if (n) {
            o.append(s.data() + i, n);
            i += n;
        } else {
            o += kReplacement;
            i += bad_subpart_at(s, i);
        }
    }
    return o;
}

static void put_utf8(std::string& o, uint32_t cp) {
    if (cp < 0x80) {
        o += char(cp);
    } else if (cp < 0x800) {
        o += char(0xC0 | (cp >> 6));
        o += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        o += char(0xE0 | (cp >> 12));
        o += char(0x80 | ((cp >> 6) & 0x3F));
        o += char(0x80 | (cp & 0x3F));
    } else {
        o += char(0xF0 | (cp >> 18));
        o += char(0x80 | ((cp >> 12) & 0x3F));
        o += char(0x80 | ((cp >> 6) & 0x3F));
        o += char(0x80 | (cp & 0x3F));
    }
}

// ---- serialize ---------------------------------------------------------------------
void quote_to(std::string& o, std::string_view s) {
    o += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                case '\b': o += "\\b"; break;
                case '\f': o += "\\f"; break;
                default:
                    if (c < 0x20) {
                        char b[8];
                        std::snprintf(b, sizeof b, "\\u%04x", c);
                        o += b;
                    } else {
                        o += char(c);
                    }
            }
            ++i;
            continue;
        }
        const size_t n = valid_seq_at(s, i);
        if (n) {
            o.append(s.data() + i, n);
            i += n;
        } else {
            o += kReplacement;
            i += bad_subpart_at(s, i);
        }
    }
    o += '"';
}

std::string quote(std::string_view s) {
    std::string o;
    o.reserve(s.size() + 2);
    quote_to(o, s);
    return o;
}

// Shortest "%.*e" digits that round-trip: mantissa digits (no dot) + decimal exponent of
// the first digit.
static void shortest_digits(double v, std::string* digits, int* exp10) {
    char buf[64];
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p - 1, v);
        if (std::strtod(buf, nullptr) == v || p == 17) break;
    }
    // buf: [-]d[.ddd]e[+-]XX
    const char* q = buf;
    if (*q == '-') ++q;
    digits->clear();
    while (*q && *q != 'e') {
        if (*q != '.') *digits += *q;
        ++q;
    }
    *exp10 = *q == 'e' ? std::atoi(q + 1) : 0;
    while (digits->size() > 1 && digits->back() == '0') digits->pop_back();
}

std::string number(double v) {
    if (!std::isfinite(v)) return "null";
    if (v == 0) return "0";
    // shortest round-trip digits, then ECMAScript Number::toString layout (fixed notation for
    // decimal exponents -6 .. 20, else d.ddde+X)
    char buf[64];
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(buf, sizeof buf, "%.*e", p - 1, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    std::string m(buf);
    const bool neg = m[0] == '-';
    if (neg) m.erase(0, 1);
    const size_t e = m.find('e');
    const int exp10 = std::atoi(m.c_str() + e + 1);
    std::string digits;
    for (size_t i = 0; i < e; ++i)
        if (m[i] != '.') digits += m[i];
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int n = int(digits.size()), k = exp10 + 1;   // value = 0.<digits> * 10^k
    std::string out;
    if (k > 0 && k <= 21) {
        out = n <= k ? digits + std::string(size_t(k - n), '0') : digits.substr(0, size_t(k)) + "." + digits.substr(size_t(k));
    } else if (k <= 0 && k > -6) {
        out = "0." + std::string(size_t(-k), '0') + digits;
    } else {
        out = digits.substr(0, 1);
        if (n > 1) out += "." + digits.substr(1);
        out += k - 1 >= 0 ? "e+" : "e-";
        out += std::to_string(std::abs(k - 1));
    }
    return neg ? "-" + out : out;
}

// Python repr(float) (float_repr_style 'short'): exponent form iff decpt <= -4 or > 16.
static std::string py_float(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
    std::string digits;
    int e = 0;
    shortest_digits(v, &digits, &e);
    std::string o = std::signbit(v) ? "-" : "";
    if (v == 0) return o + "0.0";
    const int decpt = e + 1;
    if (decpt <= -4 || decpt > 16) {
        o += digits[0];
        if (digits.size() > 1) o += "." + digits.substr(1);
        char b[16];
        std::snprintf(b, sizeof b, "e%c%02d", e < 0 ? '-' : '+', e < 0 ? -e : e);
        return o + b;
    }
    if (decpt <= 0) return o + "0." + std::string(size_t(-decpt), '0') + digits;
    if (size_t(decpt) >= digits.size()) return o + digits + std::string(size_t(decpt) - digits.size(), '0') + ".0";
    return o + digits.substr(0, size_t(decpt)) + "." + digits.substr(size_t(decpt));
}

static void dump_to(std::string& o, const Value& v, bool py) {
    switch (v.type()) {
        case Value::Type::Null: o += "null"; break;
        case Value::Type::Bool: o += v.as_bool() ? "true" : "false"; break;
        case Value::Type::Int: o += std::to_string(v.as_int()); break;
        case Value::Type::Double:
            if (py && !v.big_int_literal().empty()) o += v.big_int_literal();   // a Python int
            else o += py ? py_float(v.as_number()) : number(v.as_number());
            break;
        case Value::Type::String: quote_to(o, v.as_string()); break;
        case Value::Type::Array: {
            o += '[';
            bool first = true;
            for (const Value& x : v.items()) {
                if (!first) o += py ? ", " : ",";
                first = false;
                dump_to(o, x, py);
            }
            o += ']';
            break;
        }
        case Value::Type::Object: {
            o += '{';
            bool first = true;
            const std::vector<Value::Member>& ms = v.members();
            for (size_t i = 0; i < ms.size(); ++i) {
                const Value::Member& m = ms[i];
                const Value* val = &m.second;
                if (py) {
                    // a Python dict: a repeated key keeps its first position and its last value
                    bool seen = false;
                    for (size_t j = 0; j < i && !seen; ++j) seen = ms[j].first == m.first;
                    if (seen) continue;
                    for (size_t j = ms.size(); j-- > i + 1;)
                        if (ms[j].first == m.first) {
                            val = &ms[j].second;
                            break;
                        }
                }
                if (!first) o += py ? ", " : ",";
                first = false;
                quote_to(o, m.first);
                o += py ? ": " : ":";
                dump_to(o, *val, py);
            }
            o += '}';
            break;
        }
    }
}

std::string dump(const Value& v) {
    std::string o;
    dump_to(o, v, false);
    return o;
}

std::string dump_python(const Value& v) {
    std::string o;
    dump_to(o, v, true);
    return o;
}

// ---- parse -------------------------------------------------------------------------
namespace {

struct Parser {
    std::string_view s;
    size_t i = 0;
    int max_depth;
    std::string err;
    bool py = false;   // Python json.loads extras (NaN / Infinity / -Infinity, overflow -> inf)

    bool fail(const char* msg) {
        if (err.empty()) err = std::string(msg) + " at offset " + std::to_string(i);
        return false;
    }
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool lit(const char* w) {
        const size_t n = std::strlen(w);
        if (s.substr(i, n) != w) return fail("invalid literal");
        i += n;
        return true;
    }
    bool hex4(uint32_t* out) {
        if (i + 4 > s.size()) return fail("truncated \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i + size_t(k)];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else return fail("bad hex digit in \\u escape");
        }
        i += 4;
        *out = v;
        return true;
    }
    bool string(std::string* out) {
        // at '"'
        ++i;
        out->clear();
        for (;;) {
            if (i >= s.size()) return fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '"') {
                ++i;
                return true;
            }
            if (c == '\\') {
                ++i;
                if (i >= s.size()) return fail("unterminated escape");
                const char e = s[i++];
                switch (e) {
                    case '"': *out += '"'; break;
                    case '\\': *out += '\\'; break;
                    case '/': *out += '/'; break;
                    case 'b': *out += '\b'; break;
                    case 'f': *out += '\f'; break;
                    case 'n': *out += '\n'; break;
                    case 'r': *out += '\r'; break;
                    case 't': *out += '\t'; break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!hex4(&cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            uint32_t lo = 0;
                            if (i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                                const size_t save = i;
                                i += 2;
                                if (!hex4(&lo)) return false;
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    i = save;          // not a pair: the high half is lone
                                    cp = 0xFFFD;
                                }
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;               // lone low surrogate
                        }
                        put_utf8(*out, cp);
                        break;
                    }
                    default: --i; return fail("invalid escape");
                }
                continue;
            }
            if (c < 0x20) return fail("unescaped control character in string");
            if (c < 0x80) {
                *out += char(c);
                ++i;
                continue;
            }
            const size_t n = valid_seq_at(s, i);
            if (!n) return fail("invalid UTF-8 in string");
            out->append(s.data() + i, n);
            i += n;
        }
    }
    bool num(Value* out) {
        const size_t b = i;
        if (s[i] == '-') ++i;
        if (i >= s.size()) return fail("truncated number");
        if (py && s.substr(i, 8) == "Infinity") {
            i += 8;
            *out = Value(s[b] == '-' ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
            return true;
        }
        if (s[i] == '0') {
            ++i;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return fail("invalid number");
        }
        bool integral = true;
        if (i < s.size() && s[i] == '.') {
            integral = false;
            ++i;
            if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return fail("invalid fraction");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            integral = false;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || !(s[i] >= '0' && s[i] <= '9')) return fail("invalid exponent");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        const std::string t(s.substr(b, i - b));
        if (integral) {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(t.c_str(), &end, 10);
            if (errno == 0 && end && *end == 0) {
                *out = Value(int64_t(v));
                return true;
            }
        }
        errno = 0;
        const double d = std::strtod(t.c_str(), nullptr);
        if (!std::isfinite(d) && !py) {
            i = b;
            return fail("number out of range");
        }
        if (integral) {
            // outside int64: a double for arithmetic, the literal for dump_python (a Python int).
            // CPython refuses int literals over 4300 digits (ValueError).
            if (py && t.size() - (t[0] == '-' ? 1 : 0) > 4300) {
                i = b;
                return fail("integer literal too long");
            }
            *out = Value::big_int(d, t);
            return true;
        }
        *out = Value(d);
        return true;
    }
    bool value(Value* out, int depth) {
        ws();
        if (i >= s.size()) return fail("unexpected end of input");
        const char c = s[i];
        if (c == '{') {
            if (depth >= max_depth) return fail("nesting too deep");
            ++i;
            *out = Value::object();
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            for (;;) {
                ws();
                if (i >= s.size() || s[i] != '"') return fail("expected object key");
                std::string k;
                if (!string(&k)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                Value v;
                if (!value(&v, depth + 1)) return false;
                out->members().emplace_back(std::move(k), std::move(v));
                ws();
                if (i >= s.size()) return fail("unterminated object");
                if (s[i] == ',') { ++i; continue; }
                if (s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            if (depth >= max_depth) return fail("nesting too deep");
            ++i;
            *out = Value::array();
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            for (;;) {
                Value v;
                if (!value(&v, depth + 1)) return false;
                out->items().push_back(std::move(v));
                ws();
                if (i >= s.size()) return fail("unterminated array");
                if (s[i] == ',') { ++i; continue; }
                if (s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            std::string str;
            if (!string(&str)) return false;
            *out = Value(std::move(str));
            return true;
        }
        if (c == 't') { if (!lit("true")) return false; *out = Value(true); return true; }
        if (c == 'f') { if (!lit("false")) return false; *out = Value(false); return true; }
        if (c == 'n') { if (!lit("null")) return false; *out = Value(); return true; }
        if (py && c == 'N') { if (!lit("NaN")) return false; *out = Value(std::numeric_limits<double>::quiet_NaN()); return true; }
        if (py && c == 'I') { if (!lit("Infinity")) return false; *out = Value(std::numeric_limits<double>::infinity()); return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return num(out);
        return fail("unexpected character");
    }
};

}  // namespace

static bool parse_impl(std::string_view text, Value* out, std::string* err, int max_depth, bool py) {
    Parser p{text, 0, max_depth, {}, py};
    Value v;
    bool ok = p.value(&v, 0);
    if (ok) {
        p.ws();
        if (p.i != text.size()) ok = p.fail("trailing characters after the JSON value");
    }
    if (!ok) {
        if (err) *err = p.err;
        return false;
    }
    *out = std::move(v);
    return true;
}

bool parse(std::string_view text, Value* out, std::string* err, int max_depth) {
    return parse_impl(text, out, err, max_depth, false);
}

bool parse_python(std::string_view text, Value* out, std::string* err, int max_depth) {
    return parse_impl(text, out, err, max_depth, true);
}

}  // namespace json
}  // namespace nemo
