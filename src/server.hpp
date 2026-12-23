#pragma once
#include "engine.hpp"
#include "tokenizer.hpp"
#include <optional>
#include <string>

// What a request gets when it does not ask for something else.
struct ServeOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    Sampling sampling;
    std::optional<uint64_t> seed; // random for each request by default
    double effort = 0.9;
    uint32_t max_tokens = UINT32_MAX;
};

// Serves GET /v1/models and POST /v1/chat/completions as the OpenAI API does, one answer at a time. If INK_API_KEY is
// set, requests need it as a bearer token; an address that other computers can reach requires it. Throws if it cannot
// listen, else does not return.
[[noreturn]] void serve(Engine& engine, const Tokenizer& tokenizer, const ServeOptions& options);
