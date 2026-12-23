// Speed of the whole engine on the prompts and lengths of bench/omlx.py, greedy, as raw rates.
// usage: engine MODEL_DIR {plain|chain|spec} [--tokens N] [--rounds N] [--only short|long|idle|copy] [--save FILE]
// [--rest SECONDS]
// The set "copy" is not part of the score: whole answers that repeat much of their prompt.
#include "engine.hpp"
#include "chat.hpp"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>

static std::string read(const char* path) {
    const std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("missing ") + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) try {
    if (argc < 3) throw std::runtime_error("usage: engine MODEL_DIR {plain|chain|spec} [--tokens N] [--rounds N] ...");
    uint32_t tokens = 0, rounds = 2, rest = 0;
    std::string only, save;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--tokens") tokens = uint32_t(std::stoul(argv[i + 1]));
        if (k == "--rounds") rounds = uint32_t(std::stoul(argv[i + 1]));
        if (k == "--rest") rest = uint32_t(std::stoul(argv[i + 1])); // before each request, to stay cool
        if (k == "--only") only = argv[i + 1];
        if (k == "--save") save = argv[i + 1];
    }
    const Tokenizer tokenizer(argv[1]);
    const std::string mode = argv[2];
    Engine engine(argv[1], 32768, mode == "spec" ? Draft::TREE : mode == "chain" ? Draft::CHAIN : Draft::NONE);
    Sampling greedy;
    greedy.temperature = 0;
    std::string answers;
    auto ask = [&](const std::string& text, uint32_t most, std::vector<uint32_t>* out = nullptr) {
        std::this_thread::sleep_for(std::chrono::seconds(rest));
        Chat chat;
        Message m;
        m.role = "user";
        m.content = {text};
        chat.messages.push_back(m);
        return engine.generate(render(tokenizer, chat), most, greedy, [&](std::span<const uint32_t> batch) {
            if (out) out->insert(out->end(), batch.begin(), batch.end());
            return std::ranges::find(batch, 200006U) == batch.end();
        });
    };
    ask("Say hello.", 32);
    if (only == "idle") { // how long a short prompt takes after the GPU had nothing to do
        for (const int ms : {0, 0, 100, 300, 1000, 3000, 10000, 0}) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            const Stats s = ask("Say hello after " + std::to_string(ms) + " ms.", 2);
            printf("  idle %5d ms: %u tokens in %.1f ms\n", ms, s.prompt - s.reused, 1e3 * s.prefill_s);
        }
        return 0;
    }
    const bool copy = only == "copy";
    if (tokens == 0) tokens = copy ? 4096 : 384;
    const json::Value prompts = json::parse(read(copy ? "bench/copy.json" : "bench/prompts.json"));
    double inverse = 0;
    size_t n = 0;
    if (only != "long")
        for (const auto& [name, text] : prompts.get<json::Object>("prompts")) {
            std::vector<double> rate;
            Stats s{};
            std::vector<uint32_t> out;
            for (uint32_t r = 0; r < rounds; r++) {
                out.clear();
                s = ask(text.get<std::string>("a prompt"), tokens, &out);
                rate.push_back((s.output - 1) / s.decode_s);
            }
            std::sort(rate.begin(), rate.end());
            const double median = (rate[(rate.size() - 1) / 2] + rate[rate.size() / 2]) / 2;
            printf("  %-12s %4u tokens  %7.2f tok/s  %4.2f tokens and %4.1f rows a step  draft %5.2f ms  pass %5.2f ms "
                   " other "
                   "%4.2f ms\n",
                   name.c_str(), s.output, median, double(s.output - 1) / s.steps, double(s.rows) / s.steps,
                   s.draft_ms / s.steps, s.pass_ms / s.steps, (1e3 * s.decode_s - s.draft_ms - s.pass_ms) / s.steps);
            fflush(stdout);
            inverse += 1 / median;
            n++;
            answers += name;
            for (const uint32_t t : out) answers += " " + std::to_string(t);
            answers += "\n";
        }
    if (n) printf("%s aggregate %.2f tok/s\n", argv[2], double(n) / inverse);
    if (only != "short" && !copy) {
        const std::string corpus = read("bench/corpus.txt");
        for (const size_t chars : {7000, 20000}) {
            double rate = 0;
            uint32_t length = 0;
            for (int i = 0; i < 2; i++) {
                const Stats s = ask("[" + std::to_string(i) + "] Summarise this code.\n" + corpus.substr(0, chars), 24);
                rate += (s.prompt - s.reused) / s.prefill_s / 2;
                length = s.prompt;
            }
            printf("  prefill %u tokens: %.1f tok/s\n", length, rate);
        }
        const Stats s = ask("Summarise this code.\n" + corpus.substr(0, 20000), 192);
        printf("  decode after %u tokens: %.2f tok/s, %.2f tokens a step, draft %.2f ms, pass %.2f ms\n", s.prompt,
               (s.output - 1) / s.decode_s, double(s.output - 1) / s.steps, s.draft_ms / s.steps, s.pass_ms / s.steps);
    }
    if (!save.empty()) std::ofstream(save) << answers;
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
