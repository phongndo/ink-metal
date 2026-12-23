// Lets the Python tests call the tokenizer and the chat template: probe MODEL_DIR MODE. Reads and writes blocks of
// bytes, each after its 32-bit length.
#include "chat.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>

namespace {
bool read(std::string& block) {
    uint32_t n;
    if (fread(&n, sizeof n, 1, stdin) != 1) return false;
    block.resize(n);
    return fread(block.data(), 1, n, stdin) == n;
}
void write(const void* data, size_t bytes) {
    const auto n = static_cast<uint32_t>(bytes);
    fwrite(&n, sizeof n, 1, stdout);
    fwrite(data, 1, bytes, stdout);
}
void write(const std::string& s) {
    write(s.data(), s.size());
}
void write(const std::vector<uint32_t>& ids) {
    write(ids.data(), ids.size() * sizeof ids[0]);
}

std::vector<uint32_t> ids_of(const std::string& block) {
    std::vector<uint32_t> ids(block.size() / sizeof(uint32_t));
    if (!ids.empty()) std::memcpy(ids.data(), block.data(), block.size());
    return ids;
}

// The events of an answer as JSON, with neighbors of one kind joined.
std::string parse(const Tokenizer& tokenizer, const std::vector<uint32_t>& ids) {
    json::Array events;
    Event last{Event::Text, ""};
    const auto flush = [&] {
        if (!last.text.empty())
            events.push_back(json::Array{last.kind == Event::Text ? "text" : "reasoning", last.text});
        last.text.clear();
    };
    OutputParser parser(tokenizer, [&](const Event& e) {
        if (!utf8::valid(e.text) || e.text.empty()) throw std::logic_error("bad event");
        if (e.kind != last.kind) flush();
        if (e.kind == Event::Call)
            events.push_back(json::Array{"call", e.call.name, e.call.args});
        else
            last = {e.kind, last.text + e.text};
    });
    bool ended = false;
    for (size_t i = 0; i < ids.size() && !ended; i++) ended = !parser.feed(ids[i]);
    parser.finish();
    flush();
    return json::dump(json::Object{{"ended", ended}, {"events", events}});
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: probe MODEL_DIR MODE");
        const Tokenizer tokenizer(argv[1]);
        const std::string_view mode = argv[2];
        for (std::string block; read(block);) {
            if (mode == "encode") {
                std::vector<uint32_t> ids;
                tokenizer.encode(block, ids);
                write(ids);
            } else if (mode == "prompt")
                write(tokenizer.encode_prompt(block));
            else if (mode == "decode") {
                StreamDecoder decoder(tokenizer);
                std::string text;
                for (const uint32_t id : ids_of(block)) {
                    const std::string piece = decoder.feed(id);
                    if (!utf8::valid(piece)) throw std::logic_error("the decoder split a character");
                    text += piece;
                }
                write(text + decoder.finish());
            } else if (mode == "json")
                write(json::dump(json::parse(block)));
            else if (mode == "render" || mode == "json-error") {
                // Tokens, or the reason why there are none.
                try {
                    if (mode == "json-error")
                        write(json::dump(json::parse(block)));
                    else
                        write(render(tokenizer, parse_chat(json::parse(block))));
                } catch (const std::runtime_error& e) {
                    write("error: " + std::string(e.what()));
                }
            } else if (mode == "parse")
                write(parse(tokenizer, ids_of(block)));
            else if (mode == "speed") {
                double best = 1e9;
                size_t n = 0;
                for (int i = 0; i < 5; i++) {
                    std::vector<uint32_t> ids;
                    const auto start = std::chrono::steady_clock::now();
                    tokenizer.encode(block, ids);
                    best =
                        std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                    n = ids.size();
                }
                char line[100];
                snprintf(line, sizeof line, "%.1f MB/s, %.1f M tokens/s", block.size() / best / 1e6, n / best / 1e6);
                write(std::string(line));
            } else
                throw std::runtime_error("unknown mode");
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "probe: %s\n", e.what());
        return 1;
    }
}
