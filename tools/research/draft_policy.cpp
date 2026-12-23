// Replays the engine's src/tree.hpp and src/copy.hpp on recorded texts for draft_policy.py.
#include "copy.hpp"
#include "tree.hpp"

struct Texts {
    int count;
    const int64_t *begin, *row;  // where each text starts in ids, and its first anchor in the tables
    const int32_t *prompt, *ids; // the first anchor is the token at `prompt`
    const uint32_t* tokens;      // [anchors][7][16]
    const uint8_t* table;        // [anchors][7][16][16], steps of 1/16 below the best; 255 where unreachable
    const uint8_t* warm;         // recorded at temperature 1
};

// Milliseconds of a step, as measured in the engine (draft and CPU included).
static float step_ms(uint32_t rows) {
    constexpr float AT[] = {1, 4, 8, 16}, MS[] = {19.2F, 25.7F, 30.3F, 35.6F};
    int i = 0;
    while (i < 2 && float(rows) > AT[i + 1]) i++;
    return MS[i] + (MS[i + 1] - MS[i]) * (float(rows) - AT[i]) / (AT[i + 1] - AT[i]);
}

// out [texts][5]: tokens, steps, rows, ms, accepted drafts past depth 7, over walks from each text's first 4 positions.
extern "C" void replay(const Texts* t, int chain, int copy, double* out) {
    std::vector<float> scores(1792);
    for (int i = 0; i < t->count; i++, out += 5) {
        const std::vector<uint32_t> ids(t->ids + t->begin[i], t->ids + t->begin[i + 1]);
        const int length = int(ids.size()), first = t->prompt[i];
        CopyIndex copies;
        for (int start = 0; start < 4; start++) {
            Pace pace;
            copies.cut(size_t(first) / 2); // as after a rewind
            for (int at = first + start; at < length - 1;) {
                const int64_t anchor = t->row[i] + at - first;
                for (int j = 0; j < 1792; j++) scores[size_t(j)] = -float(t->table[anchor * 1792 + j]) / 16;
                if (copy) copies.add(std::span(ids).first(size_t(at)).subspan(copies.size()));
                const TreeLimits limits{SAVE_ROWS, float(t->warm[i]), 1234, uint32_t(at), chain != 0};
                const Tree tree = grow(ids[size_t(at)], t->tokens + anchor * 112, scores.data(), limits, pace, copies);
                const auto size = int(tree.token.size());
                int row = 0, n = 1;
                while (at + n < length - 1) {
                    int child = row + 1;
                    while (child < size && (tree.parent[child] != row || tree.token[child] != ids[size_t(at + n)]))
                        child++;
                    if (child == size) break;
                    row = child;
                    n++;
                }
                const float ms = step_ms(uint32_t(size));
                pace.add(uint32_t(size), ms, uint32_t(n));
                const double add[] = {double(n), 1, double(size), ms, double(std::max(n - 8, 0))};
                for (int j = 0; j < 5; j++) out[j] += add[j];
                at += n;
            }
        }
    }
}

// What the index finds at each position when the tokens from `behind` before it are not committed yet:
// how many tokens agree, and the `count` that followed.
extern "C" void copies(const int32_t* ids, int length, int first, int behind, int count, int32_t* agree,
                       int32_t* token) {
    CopyIndex index;
    const std::vector<uint32_t> text(ids, ids + length);
    for (int at = first; at < length; at++, agree++, token += count) {
        const auto known = std::span(text).first(size_t(at));
        index.add(known.first(size_t(at - behind)).subspan(index.size()));
        const Copy copy = index.find(known.last(size_t(behind)), uint32_t(count));
        *agree = int32_t(copy.length);
        std::ranges::copy(copy.token, token);
    }
}
