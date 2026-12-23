#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

struct Sampling {
    float temperature = 1, top_p = 1;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    bool repeat = false; // the same seed must give the same answer: drafts chains instead of trees
};

struct Stats {
    double prefill_s, decode_s;
    uint32_t prompt, reused, output, steps;
    uint32_t rows;            // tokens verified, over all steps
    double draft_ms, pass_ms; // GPU time of all drafts and of all target passes
};

// How tokens are drafted. Trees are fastest. Their sums run in another order than one token at a time, so rounding can
// tip a tie the other way; chains (one draft without alternatives) repeat plain decoding bit for bit.
enum class Draft : uint8_t { NONE, CHAIN, TREE };

class Engine {
public:
    // `model_dir` holds the original checkpoint, and the drafter in a folder "draft" beside it.
    Engine(const std::string& model_dir, uint32_t ctx, Draft draft);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    uint32_t capacity() const;
    // Keeps the longest reusable prefix of what it already holds, reads the rest, then calls `emit` with each batch of
    // new tokens until it returns false, `max_tokens` is reached or the context is full.
    Stats generate(std::span<const uint32_t> prompt, uint32_t max_tokens, const Sampling&,
                   const std::function<bool(std::span<const uint32_t>)>& emit);

private:
    struct State;
    std::unique_ptr<State> s_;
};
