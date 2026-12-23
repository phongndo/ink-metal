#pragma once
#include <cstdint>
#include <string>
#include <string_view>

namespace utf8 {
inline void append(std::string& out, uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
        return;
    }
    const int extra = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
    out += static_cast<char>((0xFF80 >> extra & 0xFF) | c >> 6 * extra);
    for (int k = extra - 1; k >= 0; k--) out += static_cast<char>(0x80 | (c >> 6 * k & 0x3F));
}

// The character at the start of `s`: its length, and whether it is valid. An invalid length covers the longest prefix
// of a character, which Python and Rust replace by one U+FFFD. `cut` means that more bytes could still complete it.
struct Char {
    uint32_t code = 0xFFFD;
    uint32_t size = 1;
    bool valid = false, cut = false;
};
inline Char decode(std::string_view s) {
    const auto byte = [&](size_t i) { return static_cast<uint8_t>(s[i]); };
    const uint32_t b = byte(0);
    if (b < 0x80) return {b, 1, true};
    if (b < 0xC2 || b > 0xF4) return {};
    const uint32_t n = b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    // The second byte excludes overlong forms, surrogates and anything above U+10FFFF.
    const uint32_t low = b == 0xE0 ? 0xA0 : b == 0xF0 ? 0x90 : 0x80, high = b == 0xED ? 0x9F : b == 0xF4 ? 0x8F : 0xBF;
    uint32_t code = b & (0x7Fu >> n);
    for (uint32_t i = 1; i < n; i++) {
        if (i == s.size()) return {0xFFFD, i, false, true};
        if (byte(i) < (i == 1 ? low : 0x80) || byte(i) > (i == 1 ? high : 0xBF)) return {0xFFFD, i};
        code = code << 6 | (byte(i) & 0x3F);
    }
    return {code, n, true};
}

inline bool valid(std::string_view s) {
    for (size_t i = 0; i < s.size();) {
        const Char c = decode(s.substr(i, 4));
        if (!c.valid) return false;
        i += c.size;
    }
    return true;
}

// Appends `in` to `out` with invalid bytes replaced by U+FFFD, and returns how many bytes it used. It leaves an
// unfinished last character unless `end` is set.
inline size_t clean(std::string_view in, std::string& out, bool end = true) {
    size_t i = 0;
    while (i < in.size()) {
        const Char c = decode(in.substr(i, 4));
        if (c.cut && !end) break;
        if (c.valid)
            out.append(in, i, c.size);
        else
            append(out, 0xFFFD);
        i += c.size;
    }
    return i;
}
} // namespace utf8
