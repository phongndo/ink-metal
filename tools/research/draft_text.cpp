// Writes the engine's own answers as token ids, one line per text: name, prompt length, prompt and answer.
// Texts already in the output file are skipped, so the job can be repeated until all are done.
// Build it like build/engine in the Makefile, with this file in place of bench/engine.cpp.
// usage: draft_text MODEL_DIR PROMPTS.json OUTPUT SECONDS [TOKENS]
#include "chat.hpp"
#include "engine.hpp"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>

int main(int argc, char** argv) try {
    if (argc < 5) throw std::runtime_error("usage: draft_text MODEL_DIR PROMPTS.json OUTPUT SECONDS [TOKENS]");
    std::set<std::string> done;
    std::ifstream old(argv[3]);
    for (std::string line; std::getline(old, line);) done.insert(line.substr(0, line.find(' ')));
    std::ofstream out(argv[3], std::ios::app);
    std::stringstream text;
    text << std::ifstream(argv[2]).rdbuf();
    const json::Value prompts = json::parse(text.str());
    const Tokenizer tokenizer(argv[1]);
    Engine engine(argv[1], 8192, Draft::TREE);
    const auto start = std::chrono::steady_clock::now();
    for (const auto& [name, prompt] : prompts.get<json::Object>("prompts")) {
        const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - start;
        if (done.contains(name) || spent.count() > std::stod(argv[4])) continue;
        Sampling s;
        s.temperature = name.back() == '1' ? 1 : 0;
        s.seed = 1234; // draft_common.py uses the same
        Message m;
        m.role = "user";
        m.content = {prompt.get<std::string>("a prompt")};
        Chat chat;
        chat.messages.push_back(m);
        std::vector<uint32_t> ids = render(tokenizer, chat);
        const size_t length = ids.size();
        const std::vector<uint32_t> question = ids;
        const Stats got = engine.generate(question, uint32_t(argc > 5 ? std::stoul(argv[5]) : 900), s, [&](auto batch) {
            ids.insert(ids.end(), batch.begin(), batch.end());
            return std::ranges::find(batch, 200006U) == batch.end();
        });
        out << name << ' ' << length;
        for (const uint32_t t : ids) out << ' ' << t;
        out << std::endl;
        printf("%-20s %5zu + %4zu tokens  %.2f per step, %.1f rows, draft %.2f ms, pass %.2f ms, %.1f tok/s\n",
               name.c_str(), length, ids.size() - length, double(got.output - 1) / got.steps,
               double(got.rows) / got.steps, got.draft_ms / got.steps, got.pass_ms / got.steps,
               (got.output - 1) / got.decode_s);
        fflush(stdout);
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
