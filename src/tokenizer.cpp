#include "tokenizer.hpp"
#include "json.hpp"
#include "unicode.hpp"
#include "utf8.hpp"
#include <bit>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace {
// Splits text as the regular expression in tokenizer.json does, one alternative after the other:
constexpr const char* PATTERN =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
    R"(\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

using namespace unicode;
constexpr uint8_t NEWLINE = 128; // CR and LF, which the table counts as SPACE; the end of the text has no class at all
constexpr uint8_t CAPITALS = UPPER | UNCASED | MARK, SMALLS = LOWER | UNCASED | MARK, SYMBOLS = OTHER | MARK;

const std::vector<uint8_t>& classes() {
    static const std::vector<uint8_t> table = [] {
        std::vector<uint8_t> t(0x110000);
        for (size_t i = 0; i < std::size(RUNS); i++) {
            const uint32_t end = i + 1 < std::size(RUNS) ? RUNS[i + 1] >> 8 : 0x110000;
            std::fill(t.begin() + (RUNS[i] >> 8), t.begin() + end, static_cast<uint8_t>(RUNS[i]));
        }
        t['\r'] = t['\n'] = NEWLINE;
        return t;
    }();
    return table;
}

class Splitter {
public:
    explicit Splitter(std::string_view text) : text_(text) {}
    // The end of the piece that starts at `i`.
    size_t next(size_t i) const {
        const Char c = at(i);
        if (c.kind & (CAPITALS | SMALLS | SYMBOLS | SPACE)) {
            // A word may take one leading character that is no letter. A mark can be that character or part of the
            // word.
            const bool lead = c.kind & (SYMBOLS | SPACE);
            Word w = word(lead ? c.end : i);
            if (lead && !w.mixed && c.kind == MARK) w.mixed = word(i).mixed;
            if (const size_t e = w.mixed ? w.mixed : w.capitals) return suffix(e);
        }
        if (c.kind == NUMBER) {
            size_t e = c.end;
            for (int k = 0; k < 2 && at(e).kind == NUMBER; k++) e = at(e).end;
            return e;
        }
        const size_t from = text_[i] == ' ' ? i + 1 : i;
        if (size_t e = run(from, SYMBOLS); e > from) {
            while (e < text_.size() && (text_[e] == '\r' || text_[e] == '\n' || text_[e] == '/')) e++;
            return e;
        }
        size_t e = i, last = i, line = 0; // the end, the last character, and the end of the last line break
        for (Char s = c; s.kind & (SPACE | NEWLINE); s = at(e)) {
            last = e;
            e = s.end;
            if (s.kind == NEWLINE) line = e;
        }
        // The last space before a word goes with that word.
        return line ? line : e == text_.size() || last == i ? e : last;
    }

private:
    struct Char {
        uint8_t kind;
        size_t end;
    };
    Char at(size_t i) const {
        if (i >= text_.size()) return {0, i};
        const auto b = static_cast<uint8_t>(text_[i]);
        if (b < 0x80) return {table_[b], i + 1};
        const utf8::Char c = utf8::decode(text_.substr(i, 4));
        return {table_[c.code], i + c.size};
    }
    size_t run(size_t i, uint8_t kinds) const {
        for (Char c = at(i); c.kind & kinds; c = at(i)) i = c.end;
        return i;
    }
    // Where a word from `i` ends by the first alternative, which needs one of SMALLS at the end, and by the second.
    // 0 means no match.
    struct Word {
        size_t mixed = 0, capitals = 0;
    };
    Word word(size_t i) const {
        size_t e = i;
        Word w;
        for (Char c = at(e); c.kind & CAPITALS; c = at(e)) {
            e = c.end;
            if (c.kind & SMALLS) w.mixed = e;
        }
        if (e > i) w.capitals = e;
        if (at(e).kind == LOWER) w.mixed = run(e, SMALLS);
        return w;
    }
    size_t suffix(size_t i) const {
        const std::string_view s = text_.substr(i, 3);
        if (s.size() < 2 || s[0] != '\'') return i;
        const auto low = [&](size_t k) { return k < s.size() ? static_cast<char>(s[k] | 0x20) : '\0'; };
        const char a = low(1), b = low(2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
        return s == "'\u017F" ? i + s.size() : i; // the long s is an s when case is ignored
    }

    std::string_view text_;
    const uint8_t* table_ = classes().data();
};

uint32_t hash(std::string_view s) {
    uint64_t h = s.size();
    const auto mix = [&](uint64_t x) { h = (std::rotl(h, 23) ^ x) * 0x9E3779B97F4A7C15; };
    size_t i = 0;
    for (uint64_t x; i + 8 <= s.size(); i += 8) {
        std::memcpy(&x, s.data() + i, 8);
        mix(x);
    }
    if (i < s.size()) {
        uint64_t x = 0;
        std::memcpy(&x, s.data() + i, s.size() - i);
        mix(x);
    }
    return static_cast<uint32_t>(h >> 32);
}

void expect(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("tokenizer.json is not supported: ") + what);
}
bool is(const json::Value& v, const char* key, const json::Value& want) {
    const json::Value* x = v.find(key);
    return json::dump(x ? *x : json::Value()) == json::dump(want);
}
} // namespace

Tokenizer::Tokenizer(const std::string& model_dir) {
    const std::string path = model_dir + "/tokenizer.json";
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    std::string text(file ? static_cast<size_t>(file.tellg()) : 0, '\0');
    file.seekg(0);
    if (!file.read(text.data(), static_cast<std::streamsize>(text.size())))
        throw std::runtime_error("cannot read " + path);
    const json::Value root = json::parse(text);

    expect(is(root, "normalizer", nullptr), "normalizer");
    const auto& steps = root.at("pre_tokenizer").at("pretokenizers").get<json::Array>("pretokenizers");
    expect(steps.size() == 2 && is(steps[0], "type", "Split") && is(steps[0], "behavior", "Isolated") &&
               is(steps[0], "invert", false) && is(steps[0].at("pattern"), "Regex", PATTERN),
           "split pattern");
    expect(is(steps[1], "type", "ByteLevel") && is(steps[1], "add_prefix_space", false) &&
               is(steps[1], "use_regex", false),
           "byte level");
    expect(is(root.at("decoder"), "type", "ByteLevel"), "decoder");
    const json::Value& model = root.at("model");
    expect(is(model, "type", "BPE") && is(model, "ignore_merges", true) && is(model, "byte_fallback", false), "model");
    for (const char* key : {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix"})
        expect(is(model, key, nullptr), key);

    // The vocabulary spells each byte as a printable character: itself if it is one in Latin-1, else the next one from
    // U+0100.
    std::array<uint8_t, 0x144> byte_of{};
    for (uint32_t b = 0, next = 0x100; b < 256; b++) {
        const bool printable = (b > 0x20 && b < 0x7F) || (b > 0xA0 && b != 0xAD);
        byte_of[printable ? b : next++] = static_cast<uint8_t>(b);
    }
    const auto& vocab = model.at("vocab").get<json::Object>("vocab");
    std::vector<std::string_view> words(vocab.size());
    for (const auto& [word, id] : vocab) {
        const auto i = static_cast<size_t>(id.number("token id"));
        expect(i < words.size() && words[i].empty() && !word.empty(), "token ids");
        words[i] = word;
    }
    slots_.resize(std::bit_ceil(words.size() * 2));
    offsets_.push_back(0);
    std::string bytes;
    for (const std::string_view word : words) {
        bytes.clear();
        for (size_t i = 0; i < word.size();) {
            const utf8::Char c = utf8::decode(word.substr(i, 4));
            expect(c.valid && c.code < byte_of.size(), "vocabulary");
            bytes += static_cast<char>(byte_of[c.code]);
            i += c.size;
        }
        const uint32_t id = add(bytes);
        size_t s = hash(bytes) & (slots_.size() - 1);
        while (slots_[s].id != NONE) s = (s + 1) & (slots_.size() - 1);
        slots_[s] = {hash(bytes), id};
        longest_ = std::max(longest_, bytes.size());
    }
    for (int b = 0; b < 256; b++) {
        const char c = static_cast<char>(b);
        byte_ids_[b] = find({&c, 1});
        expect(byte_ids_[b] != NONE, "a byte has no token");
    }
    // `merges` holds every way to split a token in two tokens, ordered by the ids of the token, its left and its right
    // part (tools/tokenizer_check.py verifies this). So the vocabulary alone gives the merges and their order.

    first_special_ = static_cast<uint32_t>(words.size());
    for (const json::Value& t : root.at("added_tokens").get<json::Array>("added_tokens")) {
        for (const char* key : {"single_word", "lstrip", "rstrip", "normalized"}) expect(is(t, key, false), key);
        expect(is(t, "special", true) && is(t, "id", offsets_.size() - 1), "added tokens");
        const auto& name = t.at("content").get<std::string>("content");
        expect(name.starts_with("<|") && name.ends_with("|>"), "added tokens");
        add(name);
    }
}

uint32_t Tokenizer::add(std::string_view word) {
    text_ += word;
    offsets_.push_back(static_cast<uint32_t>(text_.size()));
    return static_cast<uint32_t>(offsets_.size() - 2);
}

std::string_view Tokenizer::bytes(uint32_t id) const {
    if (id + size_t{1} >= offsets_.size()) return {};
    return std::string_view(text_).substr(offsets_[id], offsets_[id + 1] - offsets_[id]);
}

uint32_t Tokenizer::find(std::string_view word) const {
    if (word.size() > longest_) return NONE;
    const uint32_t h = hash(word);
    for (size_t s = h & (slots_.size() - 1); slots_[s].id != NONE; s = (s + 1) & (slots_.size() - 1))
        if (slots_[s].hash == h && bytes(slots_[s].id) == word) return slots_[s].id;
    return NONE;
}

uint32_t Tokenizer::special(std::string_view text) const {
    for (uint32_t id = first_special_; id + 1 < offsets_.size(); id++)
        if (bytes(id) == text) return id;
    throw std::runtime_error("the tokenizer has no " + std::string(text));
}

// Joins the pair with the lowest order until none is left, the leftmost first among equals.
void Tokenizer::merge(std::string_view piece, std::vector<uint32_t>& out) const {
    struct Part {
        uint32_t id, prev, next; // `next` is also the offset where this part ends
        uint32_t joined;         // the token that this part and the next one make
    };
    struct Pair {
        uint64_t order;
        uint32_t at;
        bool operator>(const Pair& o) const { return order != o.order ? order > o.order : at > o.at; }
    };
    const auto n = static_cast<uint32_t>(piece.size());
    std::vector<Part> parts(n);
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> queue;
    const auto consider = [&](uint32_t i) {
        Part& p = parts[i];
        p.joined = p.next < n ? find(piece.substr(i, parts[p.next].next - i)) : NONE;
        if (p.joined != NONE) queue.push({uint64_t{p.joined} << 32 | p.id, i});
    };
    for (uint32_t i = 0; i < n; i++) parts[i] = {byte_ids_[static_cast<uint8_t>(piece[i])], i - 1, i + 1, NONE};
    for (uint32_t i = 0; i + 1 < n; i++) consider(i);
    while (!queue.empty()) {
        const auto [order, i] = queue.top();
        queue.pop();
        Part& p = parts[i];
        if (p.joined == NONE || (uint64_t{p.joined} << 32 | p.id) != order) continue; // out of date
        Part& gone = parts[p.next];
        gone.joined = NONE;
        p.id = p.joined;
        p.next = gone.next;
        if (p.next < n) parts[p.next].prev = i;
        consider(i);
        if (i > 0) consider(p.prev);
    }
    for (uint32_t i = 0; i < n; i = parts[i].next) out.push_back(parts[i].id);
}

void Tokenizer::encode(std::string_view text, std::vector<uint32_t>& out) const {
    std::string cleaned;
    if (!utf8::valid(text)) {
        utf8::clean(text, cleaned);
        text = cleaned;
    }
    const Splitter split(text);
    for (size_t i = 0; i < text.size();) {
        const size_t end = split.next(i);
        const std::string_view piece = text.substr(i, end - i);
        if (const uint32_t id = find(piece); id != NONE)
            out.push_back(id);
        else
            merge(piece, out);
        i = end;
    }
}

std::vector<uint32_t> Tokenizer::encode_prompt(std::string_view text) const {
    std::vector<uint32_t> out;
    size_t start = 0;
    for (size_t i = 0; (i = text.find("<|", i)) != std::string_view::npos;) {
        uint32_t id = first_special_;
        while (!bytes(id).empty() && !text.substr(i).starts_with(bytes(id))) id++;
        if (bytes(id).empty()) {
            i++;
            continue;
        }
        encode(text.substr(start, i - start), out);
        out.push_back(id);
        start = i += bytes(id).size();
    }
    encode(text.substr(start), out);
    return out;
}

std::string StreamDecoder::feed(uint32_t id) {
    held_ += tokenizer_.bytes(id);
    std::string out;
    held_.erase(0, utf8::clean(held_, out, false));
    return out;
}

std::string StreamDecoder::finish() {
    std::string out;
    utf8::clean(held_, out);
    held_.clear();
    return out;
}
