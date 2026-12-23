// The checkpoint's byte-level BPE tokenizer.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

class Tokenizer {
public:
    // Reads tokenizer.json. Throws if its settings are not the ones implemented here.
    explicit Tokenizer(const std::string& model_dir);

    // Appends the tokens of `text`. Never makes a special token, whatever the text says. Invalid UTF-8 becomes U+FFFD.
    void encode(std::string_view text, std::vector<uint32_t>& out) const;
    // Also turns the text of special tokens into those tokens. Only for text that the user or a program wrote as a
    // whole prompt, never for message content.
    std::vector<uint32_t> encode_prompt(std::string_view text) const;

    uint32_t special(std::string_view text) const;
    bool is_special(uint32_t id) const { return id >= first_special_; }
    // The bytes of a token, or the text of a special one. Empty for ids without a meaning. May be part of a character.
    std::string_view bytes(uint32_t id) const;

private:
    static constexpr uint32_t NONE = ~0u;
    struct Slot {
        uint32_t hash, id = NONE;
    };
    uint32_t find(std::string_view word) const;
    uint32_t add(std::string_view word);
    void merge(std::string_view piece, std::vector<uint32_t>& out) const;

    std::string text_;              // the bytes of all tokens, one after the other
    std::vector<uint32_t> offsets_; // where each token starts in text_, and the end
    std::vector<Slot> slots_;       // hash table from bytes to normal tokens
    std::array<uint32_t, 256> byte_ids_{};
    size_t longest_ = 0; // bytes in the longest normal token
    uint32_t first_special_ = 0;
};

// Joins tokens to text while they arrive. Holds back a character until all its bytes are there.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}
    std::string feed(uint32_t id);
    std::string finish(); // what is left, as U+FFFD

private:
    const Tokenizer& tokenizer_;
    std::string held_;
};
