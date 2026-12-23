// A small JSON reader and writer. Numbers keep the text that Python would print, because the chat template formats
// tool definitions and arguments with Python's json.dumps.
#pragma once
#include "utf8.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace json {
struct Value;
using Array = std::vector<Value>;
using Object = std::vector<std::pair<std::string, Value>>; // in the order of the text, without duplicates

struct Number {
    std::string text;
};

// Python's repr(float), without inf and nan.
inline std::string repr(double d) {
    if (!std::isfinite(d)) throw std::runtime_error("JSON: number out of range");
    char b[40];
    const double a = std::abs(d);
    const bool plain = a == 0 || (a >= 1e-4 && a < 1e16);
    const auto r = std::to_chars(b, b + sizeof b, d, plain ? std::chars_format::fixed : std::chars_format::scientific);
    std::string s(b, r.ptr);
    if (plain && s.find('.') == std::string::npos) s += ".0";
    return s;
}

struct Value {
    std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> v = nullptr;

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : v(b) {}
    Value(double d) : v(Number{repr(d)}) {}
    Value(std::integral auto i) : v(Number{std::to_string(i)}) {}
    Value(Number n) : v(std::move(n)) {}
    Value(std::string s) : v(std::move(s)) {}
    Value(std::string_view s) : v(std::string(s)) {}
    Value(const char* s) : v(std::string(s)) {}
    Value(Array a) : v(std::move(a)) {}
    Value(Object o) : v(std::move(o)) {}

    template <class T> const T* as() const { return std::get_if<T>(&v); }
    template <class T> const T& get(const char* what) const {
        if (const T* p = as<T>()) return *p;
        throw std::runtime_error(std::string(what) + " has the wrong type");
    }
    // The member `key`, or nullptr when it is missing or this is not an object.
    const Value* find(std::string_view key) const {
        if (const Object* o = as<Object>())
            for (const auto& [k, x] : *o)
                if (k == key) return &x;
        return nullptr;
    }
    const Value& at(const char* key) const {
        if (const Value* x = find(key)) return *x;
        throw std::runtime_error(std::string(key) + " is missing");
    }
    bool null() const { return as<std::nullptr_t>() != nullptr; }
    double number(const char* what) const { return std::strtod(get<Number>(what).text.c_str(), nullptr); }
    // Truth as in Python, which the chat template relies on.
    bool truthy() const {
        if (const bool* b = as<bool>()) return *b;
        if (const Number* n = as<Number>()) return std::strtod(n->text.c_str(), nullptr) != 0;
        if (const std::string* s = as<std::string>()) return !s->empty();
        if (const Array* a = as<Array>()) return !a->empty();
        if (const Object* o = as<Object>()) return !o->empty();
        return false;
    }
};

class Parser {
public:
    explicit Parser(std::string_view text) : p_(text.data()), end_(p_ + text.size()) {}
    Value document() {
        Value v = value(0);
        space();
        if (p_ != end_) fail("unexpected text after the value");
        return v;
    }

private:
    [[noreturn]] static void fail(const char* why) { throw std::runtime_error(std::string("JSON: ") + why); }
    char peek() const { return p_ == end_ ? '\0' : *p_; }
    void space() {
        while (p_ != end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\t' || *p_ == '\r')) p_++;
    }
    bool take(char c) {
        space();
        if (peek() != c) return false;
        p_++;
        return true;
    }
    void word(std::string_view w) {
        if (!std::string_view(p_, end_).starts_with(w)) fail("unexpected character");
        p_ += w.size();
    }

    uint32_t hex4() {
        uint32_t u = 0;
        if (end_ - p_ < 4 || std::from_chars(p_, p_ + 4, u, 16).ptr != p_ + 4) fail("bad \\u escape");
        p_ += 4;
        return u;
    }
    void escape(std::string& out) {
        const char c = peek();
        p_ += p_ != end_;
        if (c == 'u') {
            uint32_t u = hex4();
            if (u >> 10 == 0x36 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                const char* mark = p_;
                p_ += 2;
                if (const uint32_t low = hex4(); low >> 10 == 0x37)
                    u = 0x10000 + ((u & 0x3FF) << 10) + (low & 0x3FF);
                else
                    p_ = mark;
            }
            utf8::append(out, u >> 11 == 0x1B ? 0xFFFD : u);
            return;
        }
        constexpr std::string_view from = "\"\\/bfnrt", to = "\"\\/\b\f\n\r\t";
        const size_t k = c ? from.find(c) : from.npos;
        if (k == from.npos) fail("bad escape");
        out += to[k];
    }
    // Raw control characters are accepted: models sometimes write a line break inside a string.
    std::string string() {
        if (!take('"')) fail("string expected");
        std::string out;
        for (;;) {
            const char* from = p_;
            while (p_ != end_ && *p_ != '"' && *p_ != '\\') p_++;
            out.append(from, p_);
            if (p_ == end_) fail("unfinished string");
            if (*p_++ == '"') return out;
            escape(out);
        }
    }
    void digits() {
        if (peek() < '0' || peek() > '9') fail("bad number");
        while (peek() >= '0' && peek() <= '9') p_++;
    }
    Number number() {
        const char* from = p_;
        bool real = false;
        if (peek() == '-') p_++;
        if (peek() == '0')
            p_++;
        else
            digits();
        if (peek() == '.') {
            real = true;
            p_++;
            digits();
        }
        if (peek() == 'e' || peek() == 'E') {
            real = true;
            p_++;
            if (peek() == '+' || peek() == '-') p_++;
            digits();
        }
        std::string text(from, p_);
        if (real) return {repr(std::strtod(text.c_str(), nullptr))};
        return {text == "-0" ? "0" : std::move(text)};
    }
    // The last of several equal keys wins, in the place of the first, as in a Python dict.
    static void drop_duplicates(Object& o) {
        std::vector<uint32_t> order(o.size());
        for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
        std::ranges::stable_sort(order, {}, [&](uint32_t i) -> const std::string& { return o[i].first; });
        std::vector<bool> drop(o.size());
        bool any = false;
        for (size_t i = 0, first = 0; i < order.size(); i++) {
            if (o[order[i]].first != o[order[first]].first) first = i;
            if (i == first) continue;
            std::swap(o[order[first]].second, o[order[i]].second);
            drop[order[i]] = any = true;
        }
        if (!any) return;
        size_t kept = 0;
        for (size_t i = 0; i < o.size(); i++)
            if (!drop[i]) {
                if (kept != i) o[kept] = std::move(o[i]);
                kept++;
            }
        o.resize(kept);
    }
    Value value(int depth) { // NOLINT(misc-no-recursion): bounded by the depth limit
        if (depth > 200) fail("nested too deeply");
        space();
        switch (peek()) {
        case '{': {
            Object o;
            p_++;
            if (take('}')) return o;
            do {
                std::string key = string();
                if (!take(':')) fail("':' expected");
                o.emplace_back(std::move(key), value(depth + 1));
            } while (take(','));
            if (!take('}')) fail("',' or '}' expected");
            drop_duplicates(o);
            return o;
        }
        case '[': {
            Array a;
            p_++;
            if (take(']')) return a;
            do a.push_back(value(depth + 1));
            while (take(','));
            if (!take(']')) fail("',' or ']' expected");
            return a;
        }
        case '"':
            return string();
        case 't':
            word("true");
            return true;
        case 'f':
            word("false");
            return false;
        case 'n':
            word("null");
            return nullptr;
        default:
            return number();
        }
    }

    const char* p_;
    const char* end_;
};
inline Value parse(std::string_view text) {
    return Parser(text).document();
}

// The text of Python's json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=sorted).
inline void quote(std::string& out, std::string_view s) {
    out += '"';
    for (const char c : s) {
        constexpr std::string_view from = "\"\\\b\f\n\r\t", to = "\"\\bfnrt";
        if (const size_t k = from.find(c); k != from.npos)
            (out += '\\') += to[k];
        else if (static_cast<uint8_t>(c) >= 0x20)
            out += c;
        else
            ((out += "\\u00") += c < 0x10 ? '0' : '1') += "0123456789abcdef"[c & 15];
    }
    out += '"';
}
inline void dump(std::string& out, const Value& value, bool sorted = false) { // NOLINT(misc-no-recursion): see parse
    if (const Object* o = value.as<Object>()) {
        std::vector<const Object::value_type*> members;
        members.reserve(o->size());
        for (const auto& m : *o) members.push_back(&m);
        if (sorted) std::ranges::sort(members, {}, [](const auto* m) -> const std::string& { return m->first; });
        out += '{';
        for (const auto* m : members) {
            if (m != members.front()) out += ',';
            quote(out, m->first);
            out += ':';
            dump(out, m->second, sorted);
        }
        out += '}';
    } else if (const Array* a = value.as<Array>()) {
        out += '[';
        for (const Value& x : *a) {
            if (&x != a->data()) out += ',';
            dump(out, x, sorted);
        }
        out += ']';
    } else if (const std::string* s = value.as<std::string>())
        quote(out, *s);
    else if (const Number* n = value.as<Number>())
        out += n->text;
    else if (const bool* b = value.as<bool>())
        out += *b ? "true" : "false";
    else
        out += "null";
}
inline std::string dump(const Value& value, bool sorted = false) {
    std::string out;
    dump(out, value, sorted);
    return out;
}
} // namespace json
