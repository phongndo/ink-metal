// Finds where the last tokens occurred before, to draft what followed them there.
#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

struct Copy {
    std::vector<uint32_t> token; // what follows if the text goes on as it did there
    uint32_t length = 0;         // how many tokens before it are the same, up to a limit; 0 without a match
};

// An index over the committed tokens.
class CopyIndex {
public:
    [[nodiscard]] size_t size() const { return past_.size(); }
    void add(std::span<const uint32_t> tokens) {
        for (const uint32_t t : tokens) {
            const size_t n = past_.size();
            const uint32_t slot = n < 2 ? 0 : hash(past_[n - 2].token, past_[n - 1].token, t);
            past_.push_back({t, slot, last_[slot]});
            last_[slot] = uint32_t(n) + 1;
        }
    }
    // Forgets all but the first `size` tokens.
    void cut(size_t size) {
        for (; past_.size() > size; past_.pop_back()) last_[past_.back().slot] = past_.back().before;
    }

    // The `count` tokens that came after the longest earlier occurrence of the text's end, which is `tail` after the
    // committed tokens. Of several equally long ones the latest counts.
    [[nodiscard]] Copy find(std::span<const uint32_t> tail, uint32_t count) const {
        const size_t committed = past_.size(), all = committed + tail.size();
        const auto text = [&](size_t i) { return i < committed ? past_[i].token : tail[i - committed]; };
        Copy best;
        if (all < SHORTEST) return best;
        size_t from = 0;
        uint32_t at = last_[hash(text(all - 3), text(all - 2), text(all - 1))]; // one past the occurrence
        for (int tries = 0; at != 0 && tries < 64 && best.length < LONGEST; at = past_[at - 1].before, tries++) {
            uint32_t length = 0;
            while (length < LONGEST && length < at && past_[at - 1 - length].token == text(all - 1 - length)) length++;
            if (length >= SHORTEST && length > best.length) {
                best.length = length;
                from = at;
            }
        }
        // Past the end of the text it copies its own tokens: a pattern repeats.
        for (size_t i = from; best.length != 0 && best.token.size() < count; i++)
            best.token.push_back(i < all ? text(i) : best.token[i - all]);
        return best;
    }

private:
    static constexpr uint32_t SHORTEST = 3, LONGEST = 64, BITS = 16;
    static uint32_t hash(uint32_t a, uint32_t b, uint32_t c) {
        return (((a * 0x9E3779B1U + b) * 0x85EBCA77U + c) * 0xC2B2AE3DU) >> (32 - BITS);
    }
    struct Token {
        uint32_t token, slot; // the hash of this token and the two before it
        uint32_t before;      // one past where that hash occurred last, 0 if nowhere
    };
    std::vector<Token> past_;
    std::vector<uint32_t> last_ = std::vector<uint32_t>(1U << BITS); // the same for the next token
};
