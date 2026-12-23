// Which drafted tokens are worth verifying.
#pragma once
#include "copy.hpp"
#include "noise.hpp"
#include "shaders/types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <vector>

struct Tree {
    std::vector<uint32_t> token; // row 0 is the anchor
    std::vector<int32_t> parent; // -1 for the anchor
};

// How long steps take and how many tokens they bring, learned while decoding.
class Pace {
public:
    // Milliseconds of a step that verifies `rows` tokens. The curve was measured with a short context: each further row
    // costs less, because it needs fewer experts that no other row has loaded. `slower_` adapts it to the context and
    // to the clock rate.
    [[nodiscard]] float ms(uint32_t rows) const { return slower_ * curve(rows); }
    [[nodiscard]] float tokens_per_ms() const { return tokens_ / ms_; }
    void add(uint32_t rows, float ms, uint32_t tokens) {
        const float slower = std::clamp(ms / curve(rows), 0.5F, 3.0F); // the process may have been stopped for a while
        slower_ += (slower - slower_) / 16;
        tokens_ += (float(tokens) - tokens_) / 64;
        ms_ += (slower * curve(rows) - ms_) / 64;
    }

private:
    static float curve(uint32_t rows) { return 8.8F + 10.4F * std::pow(float(rows), 0.35F); }
    float slower_ = 1, tokens_ = 3.4F, ms_ = 28;
};

struct TreeLimits {
    uint32_t rows = SAVE_ROWS; // including the anchor
    float temperature = 0;
    uint32_t seed = 0, position = 0; // of the anchor
    bool chain = false;              // one branch only
};

// Turns the drafter's scores into the chance that the target takes a token, given that it took those before it.
// Logistic fits for temperatures 0 and 1, on recorded texts that share no prompt with bench/. The method is in
// draft_refit.py and draft_policy.py in tools/research, whose own constants are those of the drafter used before.
struct Calibration {
    float score, noise, inside, inside_top, inside_first; // the token is among the candidates, and is this one
    float odds, path, first, depth, offset;               // correction for how easy the text before it was
    float copy, copy_length; // past the drafter's reach, for a token copied from earlier text: how long the match is
    static Calibration at(float temperature) {
        constexpr std::array<float, 12> COLD = {1.1001F, 0.5729F,  2.9330F, 1.8126F, 2.2554F,  1.0696F,
                                                0.1217F, -0.2335F, 0.0074F, 0.3091F, -1.5340F, 1.4810F},
                                        WARM = {1.0582F, 0.5729F,  2.9215F, 2.0511F, 1.6874F,  1.0658F,
                                                0.1335F, -0.1324F, 0.0452F, 0.1683F, -1.6280F, 1.4760F};
        const float warm = std::min(temperature, 1.0F), scale = 1 / std::max(temperature, 1.0F);
        std::array<float, 12> v{};
        for (size_t i = 0; i < v.size(); i++) v[i] = COLD[i] + (WARM[i] - COLD[i]) * warm;
        return {v[0] * scale, v[1] * temperature * scale, v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]};
    }
};

// What followed the last time the text was like this is evidence too, the more tokens before it are the same. Logistic
// fits on the steps of 40 answers that share no prompt with bench/ (copy_odds.py in tools/research).
struct Evidence {
    float offset, odds, match;
    [[nodiscard]] float adjust(float u, float log_match) const { return offset + odds * u + match * log_match; }
};
constexpr Evidence REPEATED = {-0.515F, 0.664F, 1.098F}, // a candidate that followed then
    UNLIKE = {0.483F, 0.726F, -0.691F},                  // one that did not, while another candidate did
    UNLIKE_NEW = {0.972F, 0.807F, -0.928F},              // or while none of the candidates did
    NEW = {-3.975F, 0, 1.179F};                          // what followed then, if it is not a candidate

// Candidates and scores as Drafter returns them; `copies` holds the text before the anchor. Takes the likeliest
// branches, as many as bring more tokens than the time they need would bring at the present pace.
inline Tree grow(uint32_t anchor, const uint32_t* tokens, const float* scores, const TreeLimits& limits,
                 const Pace& pace, const CopyIndex& copies) {
    struct Leaf {
        float odds, path; // that the target takes every token down to this one; the drafter's own log-probability of it
        int32_t parent;
        uint32_t depth, rank; // among the drafter's candidates, or how far into `copied[copy]`
        int32_t copy;         // -1 for a candidate of the drafter
    };
    std::vector<Copy> copied;
    const Calibration c = Calibration::at(limits.temperature);
    const auto worse = [](const Leaf& a, const Leaf& b) { return a.odds < b.odds; };
    const auto chance = [](float u) { return 1 / (1 + std::exp(-u)); };
    Tree tree{{anchor}, {-1}};
    std::vector<Leaf> leaves;
    const auto push = [&](const Leaf& leaf) {
        if (leaf.odds < 0.02F && leaf.copy < 0) return;
        leaves.push_back(leaf);
        std::push_heap(leaves.begin(), leaves.end(), worse);
    };
    const auto open = [&](float odds, float path, int32_t parent, uint32_t depth, uint32_t from, int32_t copy) {
        if (copy >= 0) { // goes on as the text did there
            const Copy& there = copied[size_t(copy)];
            if (from + 1 == there.token.size()) return;
            const float u = c.copy + c.copy_length * std::log(float(there.length + from + 1));
            push({odds * chance(u), path, parent, depth, from + 1, copy});
            return;
        }
        // The text may have been like this before. Within its reach the drafter knows that by itself.
        Copy before;
        if (depth == DRAFT_DEPTH || copies.size() > DRAFT_WINDOW) {
            std::array<uint32_t, DRAFT_DEPTH + 1> branch{};
            for (int32_t row = parent, i = int32_t(depth); row >= 0; row = tree.parent[size_t(row)])
                branch[size_t(i--)] = tree.token[size_t(row)];
            before = copies.find(std::span(branch).first(depth + 1), SAVE_ROWS);
        }
        const float match = before.length ? std::log(float(before.length)) : 0;
        if (depth == DRAFT_DEPTH) { // the drafter ends here
            if (before.length == 0) return;
            copied.push_back(std::move(before));
            push({odds * chance(c.copy + c.copy_length * match), path, parent, depth, 0, int32_t(copied.size()) - 1});
            return;
        }
        const uint32_t* names = tokens + size_t(depth) * DRAFT_TOP;
        const float* s = scores + (size_t(depth) * DRAFT_TOP + from) * DRAFT_TOP;
        float share[DRAFT_TOP], top = -INFINITY, sum = 0;
        bool among = false;
        for (uint32_t i = 0; i < DRAFT_TOP; i++) {
            share[i] = c.score * s[i];
            if (limits.temperature > 0)
                share[i] += c.noise * gumbel(limits.seed, limits.position + 1 + depth, names[i]);
            top = std::max(top, share[i]);
            among |= before.length && names[i] == before.token[0];
        }
        for (const float x : share) sum += std::exp(x - top);
        const float first = depth == 0, inside = c.inside - c.inside_top * std::log(sum) + c.inside_first * first;
        Leaf best{0, 0, parent, depth, 0, -1};
        for (uint32_t i = 0; i < DRAFT_TOP; i++) {
            const float p = std::min(share[i] - top - std::log(sum) - std::log1p(std::exp(-inside)), -1e-4F);
            float u = c.odds * (p - std::log(-std::expm1(p))) + c.path * path + c.first * first +
                      c.depth * float(depth + 1) + c.offset;
            if (before.length)
                u = (names[i] == before.token[0] ? REPEATED : among ? UNLIKE : UNLIKE_NEW).adjust(u, match);
            const Leaf leaf{odds * chance(u), path + p, parent, depth, i, -1};
            if (leaf.odds > best.odds) best = leaf;
            if (!limits.chain) push(leaf);
        }
        if (before.length && !among) {
            copied.push_back(std::move(before));
            const Leaf leaf{odds * chance(NEW.adjust(0, match)), path, parent, depth, 0, int32_t(copied.size()) - 1};
            if (!limits.chain)
                push(leaf);
            else if (leaf.odds > best.odds)
                best = leaf;
        }
        if (limits.chain) push(best);
    };
    open(1, 0, 0, 0, 0, -1);
    float expected = 0, best = 0;
    size_t keep = 1;
    while (!leaves.empty() && tree.token.size() < limits.rows) {
        std::pop_heap(leaves.begin(), leaves.end(), worse);
        const Leaf leaf = leaves.back();
        leaves.pop_back();
        expected += leaf.odds;
        tree.token.push_back(leaf.copy < 0 ? tokens[size_t(leaf.depth) * DRAFT_TOP + leaf.rank]
                                           : copied[size_t(leaf.copy)].token[leaf.rank]);
        tree.parent.push_back(leaf.parent);
        const auto rows = uint32_t(tree.token.size());
        if (const float gain = expected - pace.tokens_per_ms() * (pace.ms(rows) - pace.ms(1)); gain > best) {
            best = gain;
            keep = rows;
        }
        open(leaf.odds, leaf.path, int32_t(rows) - 1, leaf.depth + 1, leaf.rank, leaf.copy);
    }
    tree.token.resize(keep);
    tree.parent.resize(keep);
    return tree;
}
