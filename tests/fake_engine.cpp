// Engine without a model. The last user message decides what it "generates":
//   RAW <text>   the text, with special tokens written out
//   PARAMS       the sampling parameters it was given
//   THROW        nothing, it fails
//   SLOW <n>     n words with a pause before each
//   other        some reasoning, then the message itself
#include "engine.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
std::unique_ptr<Tokenizer> tokenizer;
std::vector<uint32_t> held;
uint32_t limit;
std::atomic<bool> busy;

std::string last_user_message(std::span<const uint32_t> prompt) {
    const uint32_t user = tokenizer->special("<|message_user|>");
    const auto at = std::find(prompt.rbegin(), prompt.rend(), user);
    std::string text;
    for (auto i = prompt.end() - (at - prompt.rbegin()) + 1; i < prompt.end() && !tokenizer->is_special(*i); ++i)
        text += tokenizer->bytes(*i);
    return text;
}
} // namespace

struct Engine::State {};
Engine::Engine(const std::string& model_dir, uint32_t ctx, Draft) {
    tokenizer = std::make_unique<Tokenizer>(model_dir);
    limit = ctx;
}
Engine::~Engine() = default;
uint32_t Engine::capacity() const {
    return limit;
}

Stats Engine::generate(std::span<const uint32_t> prompt, uint32_t max_tokens, const Sampling& s,
                       const std::function<bool(std::span<const uint32_t>)>& emit) {
    if (busy.exchange(true)) std::abort(); // two answers at once
    const std::unique_ptr<std::atomic<bool>, void (*)(std::atomic<bool>*)> done(&busy, [](auto* b) { *b = false; });
    const std::string message = last_user_message(prompt);
    const auto same = std::ranges::mismatch(prompt, held).in1 - prompt.begin();
    Stats stats{};
    stats.prefill_s = stats.decode_s = 0.01;
    stats.prompt = static_cast<uint32_t>(prompt.size());
    stats.reused = static_cast<uint32_t>(std::min<size_t>(same, prompt.size() - 1));
    held.assign(prompt.begin(), prompt.end());
    if (message == "THROW") throw std::runtime_error("the fake engine failed");
    const bool raw = message.starts_with("RAW "), slow = message.starts_with("SLOW "), params = message == "PARAMS";
    std::string text = message;
    if (slow) {
        text.clear();
        for (int i = 0; i < std::stoi(message.substr(5)); i++) text += " word";
    }
    if (params) {
        char b[200];
        snprintf(b, sizeof b, "temperature=%g top_p=%g top_k=%u seed=%llu max_tokens=%u", s.temperature, s.top_p,
                 s.top_k, static_cast<unsigned long long>(s.seed), max_tokens);
        text = b;
    }
    std::vector<uint32_t> ids;
    if (raw)
        ids = tokenizer->encode_prompt(message.substr(4));
    else {
        const std::string thought = "<|message_model|><|content_thinking|>Let me repeat that.<|end_message|>";
        ids = tokenizer->encode_prompt((slow || params ? "" : thought) + "<|message_model|><|content_text|>");
        tokenizer->encode(text, ids); // the text of a special token stays text
        for (const char* end : {"<|end_message|>", "<|content_model_end_sampling|>"})
            ids.push_back(tokenizer->special(end));
    }
    const size_t n = std::min<size_t>({ids.size(), max_tokens, limit - prompt.size()});
    for (size_t i = 0; i < n;) { // in batches of 1 to 5, as with speculation
        const size_t k = slow ? 1 : std::min<size_t>(n - i, 1 + stats.steps % 5);
        if (slow) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        held.insert(held.end(), ids.begin() + i, ids.begin() + i + k);
        stats.steps++;
        stats.output += k;
        const std::vector<uint32_t> batch(ids.begin() + i, ids.begin() + i + k);
        if (!emit(batch)) break;
        i += k;
    }
    return stats;
}
