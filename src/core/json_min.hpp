// Minimal JSON parser for the nemo-engine manifest (std only, no deps).
// Hand-rolled tagged Value so arrays/objects can recurse without std::variant
// incomplete-type problems. Supports the subset manifest.json uses.
#pragma once
#include <cctype>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemo {

struct Value;
struct Object;
struct Array;

struct Object {
    std::map<std::string, Value> m;
    const Value& at(const std::string& k) const;
};

struct Array {
    std::vector<Value> v;
};

struct Value {
    enum class T { Null, Bool, Num, Str, Arr, Obj };
    T t = T::Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::unique_ptr<Array> arr;
    std::unique_ptr<Object> obj;

    const Object& as_obj() const { if (t != T::Obj) throw std::runtime_error("json: not object"); return *obj; }
    const Array& as_arr() const { if (t != T::Arr) throw std::runtime_error("json: not array"); return *arr; }
    const std::string& as_str() const { if (t != T::Str) throw std::runtime_error("json: not string"); return str; }
    double as_num() const { if (t != T::Num) throw std::runtime_error("json: not number"); return num; }
    bool as_bool() const { if (t != T::Bool) throw std::runtime_error("json: not bool"); return b; }
};

inline const Value& Object::at(const std::string& k) const {
    auto it = m.find(k);
    if (it == m.end()) throw std::runtime_error("json: missing key " + k);
    return it->second;
}

class Json {
public:
    static Value parse(const std::string& text) {
        Json p(text);
        p.ws();
        Value v = p.value();
        p.ws();
        if (p.i != p.s.size()) throw std::runtime_error("json: trailing chars");
        return v;
    }
    static Value parse_object(const std::string& text) {
        Value v = parse(text);
        if (v.t != Value::T::Obj) throw std::runtime_error("json: not an object");
        return v;
    }

private:
    explicit Json(const std::string& s) : s(s) {}
    const std::string& s;
    size_t i = 0;

    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
    char peek() { if (i >= s.size()) throw std::runtime_error("json: eof"); return s[i]; }
    void expect(char c) { ws(); if (peek() != c) throw std::runtime_error(std::string("json: expected ") + c); ++i; }

    Value value() {
        ws();
        switch (peek()) {
            case '{': return object();
            case '[': return array();
            case '"': return parse_string();
            case 't': lit("true"); { Value v; v.t = Value::T::Bool; v.b = true; return v; }
            case 'f': lit("false"); { Value v; v.t = Value::T::Bool; v.b = false; return v; }
            case 'n': lit("null"); return Value{};
            default: return number();
        }
    }
    void lit(const char* t) {
        size_t n = std::string(t).size();
        if (s.compare(i, n, t) != 0) throw std::runtime_error("json: literal");
        i += n;
    }
    Value object() {
        expect('{');
        Value v;
        v.t = Value::T::Obj;
        v.obj = std::make_unique<Object>();
        ws();
        if (peek() == '}') { ++i; return v; }
        for (;;) {
            ws();
            std::string k = parse_string().as_str();
            expect(':');
            v.obj->m[k] = value();
            ws();
            if (peek() == ',') { ++i; continue; }
            expect('}');
            break;
        }
        return v;
    }
    Value array() {
        expect('[');
        Value v;
        v.t = Value::T::Arr;
        v.arr = std::make_unique<Array>();
        ws();
        if (peek() == ']') { ++i; return v; }
        for (;;) {
            v.arr->v.push_back(value());
            ws();
            if (peek() == ',') { ++i; continue; }
            expect(']');
            break;
        }
        return v;
    }
    Value parse_string() {
        expect('"');
        Value v;
        v.t = Value::T::Str;
        while (peek() != '"') {
            char c = s[i++];
            if (c == '\\') {
                char e = s[i++];
                switch (e) {
                    case '"': v.str += '"'; break;
                    case '\\': v.str += '\\'; break;
                    case '/': v.str += '/'; break;
                    case 'b': v.str += '\b'; break;
                    case 'f': v.str += '\f'; break;
                    case 'n': v.str += '\n'; break;
                    case 'r': v.str += '\r'; break;
                    case 't': v.str += '\t'; break;
                    case 'u': {
                        unsigned cp = std::stoul(s.substr(i, 4), nullptr, 16);
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            unsigned lo = std::stoul(s.substr(i + 2, 4), nullptr, 16);
                            i += 6;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        if (cp < 0x80) v.str += char(cp);
                        else if (cp < 0x800) { v.str += char(0xC0 | (cp >> 6)); v.str += char(0x80 | (cp & 0x3F)); }
                        else if (cp < 0x10000) { v.str += char(0xE0 | (cp >> 12)); v.str += char(0x80 | ((cp >> 6) & 0x3F)); v.str += char(0x80 | (cp & 0x3F)); }
                        else { v.str += char(0xF0 | (cp >> 18)); v.str += char(0x80 | ((cp >> 12) & 0x3F)); v.str += char(0x80 | ((cp >> 6) & 0x3F)); v.str += char(0x80 | (cp & 0x3F)); }
                        break;
                    }
                    default: throw std::runtime_error("json: bad escape");
                }
            } else {
                v.str += c;
            }
        }
        ++i;
        return v;
    }
    Value number() {
        Value v;
        v.t = Value::T::Num;
        size_t start = i;
        if (peek() == '-' || peek() == '+') ++i;
        while (i < s.size() && (std::isdigit(s[i]) || s[i] == '.' || s[i] == 'e' || s[i] == 'E' || s[i] == '-' || s[i] == '+')) ++i;
        v.num = std::stod(s.substr(start, i - start));
        return v;
    }
};

}  // namespace nemo