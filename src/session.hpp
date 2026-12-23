#pragma once
#include "chat.hpp"
#include "engine.hpp"

struct Reply {
    uint32_t tokens = 0, reasoning_tokens = 0;
    bool ended = false; // by the model, not by a limit or the caller
    Stats stats{};
};

// Generates one answer to a rendered prompt. `go_on` is asked after each batch of tokens.
inline Reply answer(Engine& engine, const Tokenizer& tokenizer, std::span<const uint32_t> prompt, uint32_t max_tokens,
                    const Sampling& sampling, const std::function<void(const Event&)>& on_event,
                    const std::function<bool()>& go_on) {
    Reply reply;
    OutputParser parser(tokenizer, on_event);
    reply.stats = engine.generate(prompt, max_tokens, sampling, [&](std::span<const uint32_t> batch) {
        for (const uint32_t id : batch) {
            reply.tokens++;
            reply.reasoning_tokens += parser.reasoning();
            reply.ended = !parser.feed(id);
            if (reply.ended) return false; // a batch can hold tokens after the end
        }
        return go_on();
    });
    parser.finish();
    return reply;
}
